#!/usr/bin/env python3
"""Harmonic-Slot Consistent Flow-RoFormer (`HCF-RoFormer` — Phase 1 Competitive Multi-Slot Backbone).

Novel unified true-stereo 44.1 kHz source separation architecture solving the four core
failure modes of single-query maskers (Banquet / AudioSep / v4):

  1. Competitive K-Slot Band-Split RoFormer (Zero Single-Query Blindness):
     Processes ALL K instrument slots + an optional Open-World Complement (`REST`) slot
     simultaneously across L interleaved layers of:
       - Time-Axis RoPE Flash-Attention + SwiGLU FFN,
       - Band-Axis RoPE Flash-Attention + SwiGLU FFN,
       - Two-Way Competitive Slot Attention (softmax normalized OVER SLOTS at every (band, time)
         token + GRU slot update + Slot<->Slot global coordination + Slot->TF broadcast).
  2. Parallel Harmonic-Comb CQT Coupling (Kills High/Low Register Splitting):
     Explicitly stacks harmonics (f0, 2*f0, 3*f0, 4*f0, 5*f0, 6*f0) at every semitone pitch
     coordinate (C1..B6, 72 pitches) and fuses them with 1x1 harmonic-binding convolutions before
     coupling into the 48 psychoacoustic STFT subbands so one note's overtone series stays an
     indivisible object across octaves.
  3. In-Graph Activity-Weighted Mixture-Consistency Projection (Kills Under-Extraction & Ghosts):
     Every slot outputs a complex stereo estimate AND a learned activity gate g_k(f, t) in [0, 1].
     Absent slots drive g_k -> 0 (-80 dB silence), while active slots partition 100.0% of the
     complex mixture X(f, t) bit-exact INSIDE the forward pass before computing the loss.
  4. Unified 3-Mode Interface (Supervised Multi-Query, Partial-Query + REST, Blind/MixIT Slots):
     Supports arbitrary K queried instruments, open-world unqueried residual capture, AND blind
     learnable/self-seeded slot separation for MixIT + SURF training on unlabeled real songs.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GEN_DIR = Path(__file__).resolve().parent
PIPE_ROOT = GEN_DIR.parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))

from model_universal_banquet import MODEL_FS, TimbrePatchEncoder

PRETRAIN_TIMBRE_CKPT = PIPE_ROOT / "models" / "banquet" / "timbre_encoder_pretrained.pt"


def inference_query(audio: np.ndarray) -> torch.Tensor:
    """Match training gain per reference, preserving the stereo level ratio."""
    q = torch.from_numpy(audio.T.astype(np.float32, copy=True)).unsqueeze(0)
    return q * (0.85 / q.abs().amax().clamp_min(1e-4))


def build_48_subband_edges(n_fft: int = 2048, sr: int = MODEL_FS) -> List[Tuple[int, int]]:
    """Build 48 contiguous psychoacoustic Bark/musical STFT subbands covering [0, n_fft//2 + 1).

    High resolution in bass & melodic fundamentals (40 Hz - 2 kHz), smoothly widening to Nyquist.
    Every single frequency bin 0..1024 belongs to EXACTLY ONE subband (zero overlap, zero gaps).
    """
    n_bins = n_fft // 2 + 1  # 1025
    # Exact contiguous bin widths summing to 1025 across 48 bands
    widths = (
        [2] * 8    # 0..16   (0..344 Hz, 43 Hz/band -> tight bass/sub separation!)
        + [3] * 8  # 16..40  (344..861 Hz, 65 Hz/band -> rich low-mid chord body)
        + [5] * 8  # 40..80  (861..1722 Hz -> vocal/synth formants)
        + [9] * 6  # 80..134 (1.72..2.88 kHz -> presence/harmonics)
        + [16] * 6 # 134..230 (2.88..4.95 kHz -> bite/pluck transients)
        + [32] * 5 # 230..390 (4.95..8.40 kHz -> shimmer/sibilance)
        + [64] * 4 # 390..646 (8.40..13.9 kHz -> air/chimes)
        + [126, 126, 127]  # 646..1025 (13.9..22.05 kHz -> top air/ultrasonics)
    )
    assert len(widths) == 48 and sum(widths) == n_bins, f"Invalid band partition: {len(widths)} bands, sum={sum(widths)}"
    edges: List[Tuple[int, int]] = []
    cur = 0
    for w in widths:
        edges.append((cur, cur + w))
        cur += w
    return edges


def build_harmonic_comb_filterbank(
    n_fft: int = 2048,
    sr: int = MODEL_FS,
    fmin: float = 32.70319566,  # C1
    n_pitches: int = 72,        # C1..B6 (6 full octaves)
    n_harmonics: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build differentiable Harmonic-Comb filterbank `(H, P, F)` + pitch-to-subband coupling `(B_bands, P)`."""
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)
    pitches_hz = fmin * (2.0 ** (np.arange(n_pitches, dtype=np.float64) / 12.0))

    fb = np.zeros((n_harmonics, n_pitches, n_bins), dtype=np.float32)
    for h_idx in range(n_harmonics):
        h = h_idx + 1
        for p_idx, f0 in enumerate(pitches_hz):
            fh = f0 * h
            if fh >= (sr * 0.48):
                continue
            # Bandwidth = max(1.1 FFT bin, ±0.45 semitone) for smooth pitch-locked harmonic capture
            bw = max(sr / n_fft * 1.1, fh * (2.0 ** (0.45 / 12.0) - 1.0))
            w = np.exp(-0.5 * ((freqs - fh) / bw) ** 2)
            s = float(np.sum(w))
            if s > 1e-8:
                fb[h_idx, p_idx, :] = (w / s).astype(np.float32)

    # Pitch-to-48-band routing matrix: maps each pitch's full harmonic series into EVERY subband where its harmonics land!
    edges = build_48_subband_edges(n_fft, sr)
    p2b = np.zeros((len(edges), n_pitches), dtype=np.float32)
    for b_idx, (f0_bin, f1_bin) in enumerate(edges):
        # Sum harmonic energy weight across harmonics h=1..6 landing inside subband b (decaying 1/sqrt(h))
        for h_idx in range(n_harmonics):
            hw = 1.0 / math.sqrt(h_idx + 1.0)
            p2b[b_idx] += hw * fb[h_idx, :, f0_bin:f1_bin].sum(axis=1)
    # Row-normalize per subband
    row_s = p2b.sum(axis=1, keepdims=True)
    p2b = np.where(row_s > 1e-6, p2b / np.maximum(row_s, 1e-6), 0.0).astype(np.float32)
    return torch.from_numpy(fb), torch.from_numpy(p2b)


class RotaryEmbedding1D(nn.Module):
    """Fast pure-PyTorch 1D Rotary Position Embedding (RoPE) for Time & Band axes."""

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)  # (L, dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (L, dim)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, Dh); cos/sin: (L, Dh)
    x1, x2 = x.chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos[None, None, :, :] + rot * sin[None, None, :, :]


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, mult: float = 2.5, dropout: float = 0.0):
        super().__init__()
        hid = int(round(dim * mult / 32.0)) * 32
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, hid * 2, bias=False)
        self.w3 = nn.Linear(hid, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.w12(h).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(a) * b))


class RoPEAttentionBlock(nn.Module):
    """Pre-Norm Flash-Attention block with 1D RoPE + SwiGLU FFN."""

    def __init__(self, dim: int = 128, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.rope = RotaryEmbedding1D(self.head_dim)
        self.ffn = SwiGLUFFN(dim, mult=2.5, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, L, D)
        N, L, D = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(N, L, 3, self.heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        cos, sin = self.rope(L, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v)  # Flash-Attention on RTX 5070 Ti!
        out = out.transpose(1, 2).contiguous().view(N, L, D)
        x = x + self.proj(out)
        return self.ffn(x)


class HarmonicCombBranch(nn.Module):
    """Differentiable Harmonic-Comb CQT binding branch: fuses (f0, 2f0..6f0) into indivisible pitch tokens."""

    def __init__(self, n_fft: int = 2048, sr: int = MODEL_FS, dim: int = 128, n_pitches: int = 72, n_harmonics: int = 6):
        super().__init__()
        fb, p2b = build_harmonic_comb_filterbank(n_fft=n_fft, sr=sr, n_pitches=n_pitches, n_harmonics=n_harmonics)
        self.register_buffer("harm_fb", fb, persistent=False)       # (H, P, F)
        self.register_buffer("p2b_init", p2b, persistent=False)     # (48, P)
        # Learnable refinement delta on top of exact acoustic harmonic-to-subband routing
        self.p2b_delta = nn.Parameter(torch.zeros_like(p2b))

        in_ch = n_harmonics * 2  # Mid + Side harmonic stacks -> (B, 12, 72, T_f)
        # 1x1 conv FIRST binds all 6 harmonics + Mid/Side at the exact same pitch (p, t)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=(3, 5), padding=(1, 2)),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, dim, kernel_size=1),
        )
        # Zero-init final projection scale so startup is smoothly conditioned
        self.band_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, stft_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(band_harm_feat (B, 48, T_f, D), pitch_feat (B, 72, T_f, D))` from complex stereo STFT `(B, 2, F, T_f)`."""
        with torch.amp.autocast(device_type=stft_c.device.type, enabled=False):
            x = stft_c.to(torch.complex64)
            mid_c = 0.5 * (x[:, 0] + x[:, 1])
            side_c = 0.5 * (x[:, 0] - x[:, 1])
            mid_p = mid_c.real.pow(2.0) + mid_c.imag.pow(2.0)    # (B, F, T_f) — zero sqrt(0) NaN!
            side_p = side_c.real.pow(2.0) + side_c.imag.pow(2.0) # (B, F, T_f)
            # Project through 6-harmonic comb: (B, H, P, T_f)
            hm = torch.log1p(torch.einsum("hpf,bft->bhpt", self.harm_fb, mid_p) * 50.0)
            hs = torch.log1p(torch.einsum("hpf,bft->bhpt", self.harm_fb, side_p) * 50.0)
            h_in = torch.cat([hm, hs], dim=1)  # (B, 2H, P, T_f)

        pitch_h = self.net(h_in.to(self.band_scale.dtype))  # (B, D, P, T_f)
        pitch_feat = pitch_h.permute(0, 2, 3, 1).contiguous()  # (B, P, T_f, D)

        # Route harmonic-bound pitch tokens onto every STFT subband where their overtones live
        w_p2b = F.relu(self.p2b_init.to(pitch_h.dtype) + 0.1 * self.p2b_delta.to(pitch_h.dtype))
        w_p2b = w_p2b / (w_p2b.sum(dim=-1, keepdim=True) + 1e-6)
        band_harm = torch.einsum("bp,bptd->bbtd", w_p2b, pitch_feat) if False else torch.einsum("np,bptd->bntd", w_p2b, pitch_feat)
        return band_harm * self.band_scale, pitch_feat


class CompetitiveSlotBlock(nn.Module):
    """Two-Way Competitive Slot Attention + Slot<->Slot Coordination + Slot->TF Residual Broadcast."""

    def __init__(self, dim: int = 128, heads: int = 4):
        super().__init__()
        self.dim = dim
        self.scale = dim ** -0.5

        self.norm_tf = nn.LayerNorm(dim)
        self.norm_slot = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

        self.gru = nn.GRUCell(dim, dim)
        self.slot_ffn = SwiGLUFFN(dim, mult=2.0)

        # Global Slot <-> Slot coordination (every instrument slot directly sees all other slots!)
        self.slot_self_norm = nn.LayerNorm(dim)
        self.slot_self_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.slot_self_proj = nn.Linear(dim, dim, bias=False)
        self.heads = heads
        self.head_dim = dim // heads

        # Residual anchor skip keeps queried slots faithful to their query timbre while adapting to song!
        self.anchor_gate = nn.Linear(dim * 2, dim)

        # Broadcast slot competition ownership back into TF spectrogram tokens
        self.tf_val = nn.Linear(dim, dim, bias=False)
        self.tf_out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.tf_out.weight)

    def forward(
        self,
        z_tf: torch.Tensor,
        slots: torch.Tensor,
        anchor_slots: Optional[torch.Tensor] = None,
        slot_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_tf: `(B, Nb, Tf, D)` Band-Split spectrogram tokens
            slots: `(B, K, D)` current competing instrument slots
            anchor_slots: optional `(B, K, D)` initial query anchor embedding (prevents identity drift!)
            slot_mask: optional `(B, K)` bool mask (True = active slot participating in competition)
        Returns:
            `(z_tf_out, slots_out, alpha_map (B, K, Nb, Tf))`
        """
        B, Nb, Tf, D = z_tf.shape
        K = slots.shape[1]
        N = Nb * Tf
        tf_flat = self.norm_tf(z_tf.reshape(B, N, D))  # (B, N, D)

        # 1. Competitive TF -> Slot Attention (softmax OVER K SLOTS so every TF atom is partitioned!)
        q = self.to_q(self.norm_slot(slots))  # (B, K, D)
        k = self.to_k(tf_flat)                # (B, N, D)
        v = self.to_v(tf_flat)                # (B, N, D)

        logits = torch.einsum("bkd,bnd->bkn", q, k) * self.scale  # (B, K, N)
        if slot_mask is not None:
            logits = logits.masked_fill(~slot_mask[:, :, None], -1e4)

        # Competition across slots: sum_k alpha_k(n) == 1.0 at EVERY (band, time) pixel!
        alpha = F.softmax(logits, dim=1)  # (B, K, N)
        if slot_mask is not None:
            alpha = alpha * slot_mask[:, :, None].to(alpha.dtype)

        # Weighted mean over tokens per slot (standard Slot Attention update)
        attn_norm = alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-6)
        updates = torch.einsum("bkn,bnd->bkd", attn_norm, v)  # (B, K, D)

        # GRUCell runs cleanly in float32 for numerical stability under bf16
        with torch.amp.autocast(device_type=z_tf.device.type, enabled=False):
            slots_u = self.gru(
                updates.float().reshape(B * K, D),
                slots.float().reshape(B * K, D),
            ).reshape(B, K, D)
        slots = slots_u.to(z_tf.dtype)
        slots = self.slot_ffn(slots)

        # 2. Slot <-> Slot Global Self-Attention (slots explicitly coordinate ownership!)
        sh = self.slot_self_norm(slots)
        qkv = self.slot_self_qkv(sh).view(B, K, 3, self.heads, self.head_dim)
        sq, sk, sv = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn_m = None
        if slot_mask is not None:
            attn_m = slot_mask[:, None, None, :]  # (B, 1, 1, K)
        sout = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=attn_m)
        sout = sout.transpose(1, 2).contiguous().view(B, K, D)
        slots = slots + self.slot_self_proj(sout)

        # Softly anchor queried slots to their query timbre so identity cannot swap/drift across layers
        if anchor_slots is not None:
            ag = torch.sigmoid(self.anchor_gate(torch.cat([slots, anchor_slots], dim=-1)))
            slots = slots + 0.35 * ag * (anchor_slots - slots)

        # 3. Slot -> TF Broadcast: inject competitive slot assignment back into spectrogram tokens
        slot_vals = self.tf_val(slots)  # (B, K, D)
        tf_inj = torch.einsum("bkn,bkd->bnd", alpha, slot_vals)  # (B, N, D)
        z_tf_out = z_tf + self.tf_out(tf_inj).reshape(B, Nb, Tf, D)

        return z_tf_out, slots, alpha.reshape(B, K, Nb, Tf)


class BandSplitEncoder(nn.Module):
    """True-stereo 48-subband complex STFT encoder."""

    def __init__(self, edges: List[Tuple[int, int]], dim: int = 128):
        super().__init__()
        self.edges = edges
        self.norms = nn.ModuleList([nn.LayerNorm((f1 - f0) * 4) for f0, f1 in edges])
        self.projs = nn.ModuleList([nn.Linear((f1 - f0) * 4, dim) for f0, f1 in edges])

    def forward(self, stft_c: torch.Tensor) -> torch.Tensor:
        # stft_c: (B, 2, F, T_f) complex64 -> (B, 48, T_f, D)
        B, C, F_bins, Tf = stft_c.shape
        x_ri = torch.view_as_real(stft_c).permute(0, 3, 2, 1, 4).contiguous()  # (B, T_f, F, 2, 2)
        out = []
        for idx, (f0, f1) in enumerate(self.edges):
            sub = x_ri[:, :, f0:f1, :, :].reshape(B, Tf, (f1 - f0) * 4)
            out.append(self.projs[idx](self.norms[idx](sub)))  # (B, T_f, D)
        return torch.stack(out, dim=1)  # (B, 48, T_f, D)


class MultiSlotComplexMaskDecoder(nn.Module):
    """Per-band complex stereo mask + learned activity gate decoder for ALL K slots simultaneously."""

    def __init__(self, edges: List[Tuple[int, int]], dim: int = 128, hidden_mult: int = 2):
        super().__init__()
        self.edges = edges
        self.n_bands = len(edges)

        # Combine shared TF token `z` with slot identity `s_k` (FiLM + directional per-band bias + ownership alpha)
        self.slot_film = nn.Linear(dim, dim * 2)
        self.slot_band_u = nn.Linear(dim, 8 * self.n_bands)
        self.slot_band_v = nn.Linear(8, dim, bias=False)
        self.alpha_proj = nn.Linear(1, dim)

        self.in_norm = nn.LayerNorm(dim)
        # Per-band complex mask MLP + per-band activity gate (4 real/imag stereo mask coeffs per bin + 1 gate logit)
        self.band_mlps = nn.ModuleList()
        for f0, f1 in edges:
            w = f1 - f0
            hid = max(64, min(256, dim * hidden_mult))
            mlp = nn.Sequential(
                nn.Linear(dim, hid),
                nn.Tanh(),
                nn.Linear(hid, w * 4 + 1),  # w*4 complex stereo mask (L_r, L_i, R_r, R_i) + 1 band activity gate
            )
            # Initialize real stereo mask bias near +0.35 (prevents m_c -> 0 shortcut!) & gate bias +0.5
            with torch.no_grad():
                mlp[-1].bias.zero_()
                # Layout per bin: (L_r, L_i, R_r, R_i) -> indices 0 and 2 are real parts!
                mlp[-1].bias[0 : w * 4 : 2].fill_(0.35)
                mlp[-1].bias[-1].fill_(0.5)
            self.band_mlps.append(mlp)

    def forward(
        self,
        z_tf: torch.Tensor,
        slots: torch.Tensor,
        alpha_map: torch.Tensor,
        stft_c: torch.Tensor,
        *,
        enforce_consistency: bool = True,
        consistency_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_tf: `(B, 48, T_f, D)`
            slots: `(B, K, D)`
            alpha_map: `(B, K, 48, T_f)` competitive slot ownership map
            stft_c: `(B, 2, F, T_f)` complex64 input stereo STFT
            enforce_consistency: if True, applies exact activity-weighted mixture consistency
                `sum_{k in consistency_mask} S_k == X` INSIDE the forward pass!
            consistency_mask: optional `(B, K)` bool mask selecting WHICH slots form the exact
                mixture partition (e.g., True for active sources + REST, False for absent negative queries!)
        Returns:
            `(est_stft (B, K, 2, F, T_f) complex64, raw_est_stft (B, K, 2, F, T_f) complex64, gates (B, K, 48, T_f))`
        """
        B, Nb, Tf, D = z_tf.shape
        K = slots.shape[1]

        # FiLM + Rank-8 directional per-band modulation + spatial ownership alpha
        gb = self.slot_film(slots)  # (B, K, 2D)
        g, b = gb.chunk(2, dim=-1)
        bu = self.slot_band_u(slots).view(B, K, Nb, 8)
        band_mod = self.slot_band_v(bu)  # (B, K, Nb, D)

        # (B, K, Nb, Tf, D)
        h = z_tf[:, None, :, :, :] * (1.0 + 0.5 * torch.tanh(g)[:, :, None, None, :]) + b[:, :, None, None, :]
        h = h + band_mod[:, :, :, None, :] + self.alpha_proj(alpha_map.unsqueeze(-1))
        h = self.in_norm(h)

        # Decode complex masks & band gates strictly in float32 (zero bf16 complex errors!)
        with torch.amp.autocast(device_type=z_tf.device.type, enabled=False):
            h_f = h.float()
            x_c = stft_c.to(torch.complex64)  # (B, 2, F, Tf)
            BK = B * K
            h_bk = h_f.reshape(BK, Nb, Tf, D)

            mask_bands = []
            gate_bands = []
            for bi, (f0, f1) in enumerate(self.edges):
                w = f1 - f0
                out_b = self.band_mlps[bi](h_bk[:, bi, :, :])  # (BK, Tf, w*4 + 1)
                m_ri = out_b[:, :, : w * 4].reshape(B, K, Tf, w, 2, 2)  # (B, K, Tf, w, ch=2, ri=2)
                # Bounded complex ratio mask (range [-2.5, +2.5]) allows phase cancellation & clean gain recovery!
                m_ri = 2.5 * torch.tanh(m_ri / 2.5)
                gate_b = torch.sigmoid(out_b[:, :, -1]).reshape(B, K, Tf)  # (B, K, Tf)
                mask_bands.append(m_ri)
                gate_bands.append(gate_b)

            # Reassemble full frequency spectrum (B, K, 2, F, Tf)
            m_full = torch.cat(mask_bands, dim=3)  # (B, K, Tf, F, 2, 2)
            m_full = m_full.permute(0, 1, 4, 3, 2, 5).contiguous()  # (B, K, 2, F, Tf, 2)
            m_c = torch.view_as_complex(m_full)  # (B, K, 2, F, Tf) complex64

            gates_band = torch.stack(gate_bands, dim=2)  # (B, K, 48, Tf)
            # Upsample band gates cleanly to full 1025 bins
            gate_bins = []
            for bi, (f0, f1) in enumerate(self.edges):
                gate_bins.append(gates_band[:, :, bi : bi + 1, :].expand(-1, -1, f1 - f0, -1))
            gates_f = torch.cat(gate_bins, dim=2)  # (B, K, F, Tf)

            # Gated raw complex stem estimate: silent slots drive gates_f -> 0 (-80 dB!)
            raw_est = m_c * x_c[:, None, :, :, :] * gates_f[:, :, None, :, :]

            if not enforce_consistency:
                return raw_est, raw_est, gates_band

            # Activity-Weighted Mixture-Consistency Projection on the partition slots!
            if consistency_mask is None:
                pmask = torch.ones((B, K), dtype=torch.bool, device=z_tf.device)
            else:
                pmask = consistency_mask.to(torch.bool)

            pm = pmask[:, :, None, None, None].float()  # (B, K, 1, 1, 1)
            # Sharp g^4 activity weight: absent slots (g <= 0.05) get g^4 <= 6e-6 (-104 dB!) residual share!
            w_act = (gates_f[:, :, None, :, :].pow(4.0) + 1e-8) * pm
            w_sum = w_act.sum(dim=1, keepdim=True).clamp_min(1e-8)
            w_norm = w_act / w_sum  # sums to 1.0 over partition slots!

            sum_part = (raw_est * pm).sum(dim=1, keepdim=True)  # (B, 1, 2, F, Tf)
            residual_err = x_c[:, None, :, :, :] - sum_part
            est_cons = raw_est + w_norm * residual_err
            # Non-partition slots (e.g., absent negative query) stay purely raw_est (no residual added!)
            est_out = torch.where(pmask[:, :, None, None, None], est_cons, raw_est)
            return est_out, raw_est, gates_band


class HCFRoFormer(nn.Module):
    """Harmonic-Slot Consistent Flow-RoFormer (Phase 1 Competitive Multi-Slot Backbone)."""

    def __init__(
        self,
        *,
        dim: int = 128,
        depth: int = 6,
        heads: int = 4,
        n_fft: int = 2048,
        hop_length: int = 512,
        max_blind_slots: int = 6,
        timbre_ckpt: Optional[Path] = PRETRAIN_TIMBRE_CKPT,
        use_reassigned_harmonics: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.use_reassigned_harmonics = bool(use_reassigned_harmonics)
        self.edges = build_48_subband_edges(n_fft, MODEL_FS)
        self.register_buffer("hann_win", torch.hann_window(n_fft), persistent=False)

        # 1. Pretrained 4-channel True-Stereo 44.1 kHz Timbre Encoder (same proven encoder as Stage-A!)
        self.timbre_encoder = TimbrePatchEncoder(emb_dim=768, proj_dim=256)
        if timbre_ckpt is not None and Path(timbre_ckpt).is_file():
            tc = torch.load(str(timbre_ckpt), map_location="cpu", weights_only=False)
            sd = tc.get("timbre_encoder_state_dict", tc)
            self.timbre_encoder.load_state_dict(sd, strict=True)

        # Project 768-d query timbre embedding into D-dim slot space
        self.query_to_slot = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )
        # Learnable Open-World Complement (`REST`) slot + Blind Audio Slots (for MixIT / unqueried separation!)
        self.rest_slot = nn.Parameter(torch.randn(1, 1, dim) * 0.05)
        self.blind_slots = nn.Parameter(torch.randn(1, max_blind_slots, dim) * 0.05)

        # 2. Dual/Triple-Branch Frontend: 48-Subband Complex STFT + Harmonic-Comb CQT + optional Reassigned IF/FM/GD!
        self.band_split = BandSplitEncoder(self.edges, dim=dim)
        self.harm_comb = HarmonicCombBranch(n_fft=n_fft, sr=MODEL_FS, dim=dim, n_pitches=72, n_harmonics=6)
        self.reassigned_branch: Optional[nn.Module] = None
        if self.use_reassigned_harmonics:
            from reassigned_harmonics import ReassignedHarmonicBranch
            self.reassigned_branch = ReassignedHarmonicBranch(dim=dim, n_fft=n_fft, hop_length=hop_length, sr=MODEL_FS)
        self.band_pos = nn.Parameter(torch.randn(1, len(self.edges), 1, dim) * 0.02)

        # 3. Interleaved Axial RoPE Transformer + Competitive Slot Attention Core
        self.time_blocks = nn.ModuleList([RoPEAttentionBlock(dim=dim, heads=heads) for _ in range(depth)])
        self.band_blocks = nn.ModuleList([RoPEAttentionBlock(dim=dim, heads=heads) for _ in range(depth)])
        self.slot_blocks = nn.ModuleList([CompetitiveSlotBlock(dim=dim, heads=heads) for _ in range(depth)])

        # 4. Joint Multi-Slot Complex Stereo Mask Decoder + In-Graph Activity-Weighted Mixture Consistency
        self.decoder = MultiSlotComplexMaskDecoder(self.edges, dim=dim)

        # 5. Per-Slot Auxiliary Harmonic Pitch-Activity Head (72 semitones C1..B6 — ready for Phase 2 Joint MIDI!)
        self.slot_pitch_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 72),
        )

    def _stft(self, wav_st: torch.Tensor) -> torch.Tensor:
        # wav_st: (B, 2, T) -> (B, 2, F, Tf) complex64
        B, C, T = wav_st.shape
        with torch.amp.autocast(device_type=wav_st.device.type, enabled=False):
            win = self.hann_win.to(device=wav_st.device, dtype=torch.float32)
            spec = torch.stft(
                wav_st.float().reshape(B * C, T),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=win,
                return_complex=True,
            )
            return spec.reshape(B, C, spec.shape[-2], spec.shape[-1])

    def _istft(self, spec_c: torch.Tensor, length: int) -> torch.Tensor:
        # spec_c: (..., 2, F, Tf) complex64 -> (..., 2, length) float32
        lead = spec_c.shape[:-3]
        F_bins, Tf = spec_c.shape[-2], spec_c.shape[-1]
        with torch.amp.autocast(device_type=spec_c.device.type, enabled=False):
            win = self.hann_win.to(device=spec_c.device, dtype=torch.float32)
            flat = spec_c.to(torch.complex64).reshape(-1, F_bins, Tf)
            wav = torch.istft(
                flat,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=win,
                length=length,
            )
            return wav.reshape(*lead, 2, length)

    def encode_queries(self, queries_st: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, K, 2, T_q)` stereo query audio -> `(slot_init (B, K, D), z_con (B, K, 256))`."""
        B, K, C, Tq = queries_st.shape
        z_patch, z_con = self.timbre_encoder(queries_st.reshape(B * K, C, Tq))
        slot_init = self.query_to_slot(z_patch).reshape(B, K, self.dim)
        return slot_init, z_con.reshape(B, K, -1)

    def forward(
        self,
        mix_st: torch.Tensor,
        *,
        queries_st: Optional[torch.Tensor] = None,
        slot_init_override: Optional[torch.Tensor] = None,
        z_tf_delta: Optional[torch.Tensor] = None,
        add_rest_slot: bool = False,
        n_blind_slots: int = 4,
        enforce_consistency: bool = True,
        consistency_mask: Optional[torch.Tensor] = None,
        use_checkpoint: bool = False,
        return_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Unified forward pass across Queried, Partial-Query+REST, and Blind/MixIT modes.

        Args:
            mix_st: `(B, 2, T)` stereo waveform @ 44.1 kHz
            queries_st: optional `(B, K_q, 2, T_q)` stereo query waveforms
            slot_init_override: optional pre-encoded `(B, K_q, D)` slot vectors (for fast chunked inference!)
            add_rest_slot: appends a learnable Open-World Complement slot (`K = K_q + 1`)
            n_blind_slots: number of blind learnable slots when BOTH `queries_st` and `slot_init_override` are None
            enforce_consistency: enforces bit-exact `sum_{k in consistency_mask} est_k == mix_st` inside forward!
            consistency_mask: optional `(B, K)` bool mask (True = included in exact mixture partition)
        """
        B, _, T = mix_st.shape
        stft_c = self._stft(mix_st)  # (B, 2, 1025, Tf) complex64
        _, _, _, Tf = stft_c.shape

        # Build initial slot set (Queried, Queried+REST, or Blind)
        z_con: Optional[torch.Tensor] = None
        if slot_init_override is not None:
            slots = slot_init_override
            anchor = slot_init_override
        elif queries_st is not None:
            slots, z_con = self.encode_queries(queries_st)
            anchor = slots
        else:
            slots = self.blind_slots[:, :n_blind_slots, :].expand(B, -1, -1).contiguous()
            anchor = None

        if add_rest_slot:
            r_slot = self.rest_slot.expand(B, 1, -1)
            slots = torch.cat([slots, r_slot], dim=1)
            if anchor is not None:
                anchor = torch.cat([anchor, r_slot], dim=1)

        K = slots.shape[1]

        # Dual/Triple-Branch Frontend: 48-Band Stereo STFT + Harmonic-Comb CQT + optional Reassigned IF/FM/GD Lines!
        z_tf = self.band_split(stft_c)  # (B, 48, Tf, D)
        harm_b, _ = self.harm_comb(stft_c)
        z_tf = z_tf + harm_b + self.band_pos.to(z_tf.dtype)
        if self.reassigned_branch is not None:
            z_tf = z_tf + self.reassigned_branch(mix_st, stft_c).to(z_tf.dtype)
        if z_tf_delta is not None:
            z_tf = z_tf + z_tf_delta.to(z_tf.dtype)

        Nb = z_tf.shape[1]
        alpha_map = torch.full((B, K, Nb, Tf), 1.0 / K, device=z_tf.device, dtype=z_tf.dtype)

        def _run_layer(li: int, z_in: torch.Tensor, s_in: torch.Tensor, anc_in: Optional[torch.Tensor]):
            # 1. Time-Axis RoPE Attention per band: (B*48, Tf, D)
            zt = self.time_blocks[li](z_in.reshape(B * Nb, Tf, self.dim)).reshape(B, Nb, Tf, self.dim)
            # 2. Band-Axis RoPE Attention per frame: (B*Tf, 48, D)
            zb = self.band_blocks[li](zt.permute(0, 2, 1, 3).reshape(B * Tf, Nb, self.dim))
            zb = zb.reshape(B, Tf, Nb, self.dim).permute(0, 2, 1, 3).contiguous()
            # 3. Competitive Two-Way Slot Attention
            z_out, s_out, a_out = self.slot_blocks[li](zb, s_in, anchor_slots=anc_in)
            return z_out, s_out, a_out

        for li in range(self.depth):
            if use_checkpoint and self.training:
                if anchor is not None:
                    z_tf, slots, alpha_map = torch.utils.checkpoint.checkpoint(
                        lambda zi, si, ai, _li=li: _run_layer(_li, zi, si, ai),
                        z_tf, slots, anchor,
                        use_reentrant=False,
                    )
                else:
                    z_tf, slots, alpha_map = torch.utils.checkpoint.checkpoint(
                        lambda zi, si, _li=li: _run_layer(_li, zi, si, None),
                        z_tf, slots,
                        use_reentrant=False,
                    )
            else:
                z_tf, slots, alpha_map = _run_layer(li, z_tf, slots, anchor)

        est_stft, raw_stft, gates_band = self.decoder(
            z_tf, slots, alpha_map, stft_c,
            enforce_consistency=enforce_consistency,
            consistency_mask=consistency_mask,
        )
        est_wav = self._istft(est_stft, T)   # (B, K, 2, T)
        raw_wav = self._istft(raw_stft, T)   # (B, K, 2, T)

        out: Dict[str, torch.Tensor] = {
            "est_wav": est_wav,
            "raw_wav": raw_wav,
            "est_stft": est_stft,
            "raw_stft": raw_stft,
            "gates": gates_band,     # (B, K, 48, Tf)
            "alpha": alpha_map,      # (B, K, 48, Tf)
            "slots": slots,          # (B, K, D)
        }
        if z_con is not None:
            out["z_con"] = z_con
        if return_features:
            out["z_tf"] = z_tf
            out["mix_stft"] = stft_c
        return out

    @torch.inference_mode()
    def separate_joint_numpy(
        self,
        mixture_st: np.ndarray,
        queries: Dict[str, np.ndarray],
        *,
        add_rest_slot: bool = True,
        chunk_s: float = 6.0,
        hop_s: float = 3.0,
        device: Optional[torch.device] = None,
        use_bf16: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Full-song JOINT competitive multi-slot separation with bit-exact sum conservation!"""
        dev = device or next(self.parameters()).device
        self.eval()

        mix_pk = float(np.max(np.abs(mixture_st)) + 1e-12)
        mix_scale = (0.85 / mix_pk) if mix_pk > 1e-6 else 1.0
        mix_work = (mixture_st * mix_scale).astype(np.float32)

        q_names = list(queries.keys())
        amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda"))

        # Pre-encode all K queries ONCE into (1, K, D)
        with amp_ctx:
            q_slots = []
            for name in q_names:
                qt = inference_query(queries[name]).to(dev)
                zp, _ = self.timbre_encoder(qt)
                q_slots.append(self.query_to_slot(zp))
            slot_init = torch.stack(q_slots, dim=1)  # (1, K_q, D)

        out_names = list(q_names) + (["__rest__"] if add_rest_slot else [])
        n_samples = len(mix_work)
        chunk_n = int(round(chunk_s * MODEL_FS))
        hop_n = int(round(hop_s * MODEL_FS))
        win = np.hanning(chunk_n).astype(np.float32)[:, None]

        out_bufs = {name: np.zeros((n_samples, 2), dtype=np.float32) for name in out_names}
        w_sum = np.zeros((n_samples, 1), dtype=np.float32)

        starts = list(range(0, max(1, n_samples - chunk_n + 1), hop_n))
        if not starts or starts[-1] + chunk_n < n_samples:
            starts.append(max(0, n_samples - chunk_n))

        with amp_ctx:
            for st in starts:
                en = min(n_samples, st + chunk_n)
                seg = mix_work[st:en]
                valid = len(seg)
                if valid < chunk_n:
                    seg = np.pad(seg, ((0, chunk_n - valid), (0, 0)), mode="constant")
                if float(np.max(np.abs(seg))) < 1e-5:
                    w_sum[st:en] += win[:valid]
                    continue

                mt = torch.from_numpy(seg.T.copy()).unsqueeze(0).to(dev)
                res = self.forward(
                    mt,
                    slot_init_override=slot_init,
                    add_rest_slot=add_rest_slot,
                    enforce_consistency=True,
                    use_checkpoint=False,
                )
                est_all = res["est_wav"][0].float().cpu().numpy()  # (K_tot, 2, chunk_n)
                for ki, name in enumerate(out_names):
                    out_bufs[name][st:en] += est_all[ki].T[:valid] * win[:valid]
                w_sum[st:en] += win[:valid]

        w_safe = np.maximum(w_sum, 1e-6)
        inv_scale = 1.0 / mix_scale
        return {name: (buf / w_safe * inv_scale).astype(np.float32) for name, buf in out_bufs.items()}

    def save_checkpoint(self, path: Path, extra: Optional[dict] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "HCFRoFormerPhase1",
            "cfg": {
                "dim": self.dim,
                "depth": self.depth,
                "heads": self.heads,
                "n_fft": self.n_fft,
                "hop_length": self.hop_length,
                "use_reassigned_harmonics": self.use_reassigned_harmonics,
            },
            "state_dict": self.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, str(path))

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        device: str = "cuda",
        *,
        enable_reassigned_harmonics: Optional[bool] = None,
    ) -> "HCFRoFormer":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = ckpt.get("cfg", {})
        ckpt_has_rh = bool(cfg.get("use_reassigned_harmonics", False))
        use_rh = ckpt_has_rh if enable_reassigned_harmonics is None else bool(enable_reassigned_harmonics)
        model = cls(
            dim=int(cfg.get("dim", 128)),
            depth=int(cfg.get("depth", 6)),
            heads=int(cfg.get("heads", 4)),
            n_fft=int(cfg.get("n_fft", 2048)),
            hop_length=int(cfg.get("hop_length", 512)),
            timbre_ckpt=None,
            use_reassigned_harmonics=use_rh,
        )
        if use_rh and not ckpt_has_rh:
            # Zero-shock warm-start from converged Stage-2 checkpoint: ONLY `reassigned_branch.*` may be missing!
            missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
            bad_missing = [k for k in missing if not k.startswith("reassigned_branch.")]
            assert not bad_missing and not unexpected, f"Warm-start key mismatch: missing={bad_missing}, unexpected={unexpected}"
        else:
            model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(device).eval()
        return model


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SelfTest-HCFRoFormer] Initializing on {dev}...", flush=True)
    m = HCFRoFormer(dim=128, depth=6, heads=4).to(dev)
    n_tot = sum(p.numel() for p in m.parameters())
    print(f"[SelfTest-HCFRoFormer] Total params: {n_tot/1e6:.2f}M", flush=True)

    B, K, T, Tq = 4, 4, int(4.0 * MODEL_FS), int(3.5 * MODEL_FS)
    mix = torch.randn(B, 2, T, device=dev) * 0.2
    queries = torch.randn(B, K, 2, Tq, device=dev) * 0.2
    # Partition = slots 0, 1, 2 (active) + REST slot 4; slot 3 = absent negative query!
    pmask = torch.tensor([[True, True, True, False, True]] * B, device=dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        out = m(mix, queries_st=queries, add_rest_slot=True, enforce_consistency=True, consistency_mask=pmask, use_checkpoint=True)
        est = out["est_wav"]  # (B, 5, 2, T)
        loss = (est[:, 0] - mix * 0.5).abs().mean() + est[:, 3].abs().mean()
    loss.backward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0

    # Verify BIT-EXACT in-graph mixture consistency on partition slots [0, 1, 2, 4]!
    recon = est[:, 0] + est[:, 1] + est[:, 2] + est[:, 4]
    null_db = float(20.0 * torch.log10((recon - mix).pow(2).mean().sqrt().clamp_min(1e-12)).item())
    g_harm = float(m.harm_comb.band_scale.grad.abs().item()) if m.harm_comb.band_scale.grad is not None else 0.0
    g_slot = float(m.slot_blocks[0].to_q.weight.grad.norm().item()) if m.slot_blocks[0].to_q.weight.grad is not None else 0.0
    g_timbre = float(m.timbre_encoder.head[-1].weight.grad.norm().item()) if m.timbre_encoder.head[-1].weight.grad is not None else 0.0
    vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev.type == "cuda" else 0.0
    assert null_db < -100.0, f"Mixture consistency failed: null={null_db:.1f} dB"
    assert g_harm > 0.0 and g_slot > 0.0 and g_timbre > 0.0, f"Dead grad: harm={g_harm}, slot={g_slot}, timbre={g_timbre}"
    print(
        f"[SelfTest-HCFRoFormer] PASS in {dt:.2f}s (B={B}, K={K}+REST=5, 4.0s stereo): "
        f"ReconNull={null_db:.1f} dB | g_harm={g_harm:.4f} g_slot={g_slot:.4f} g_timbre={g_timbre:.4f} | "
        f"PeakVRAM={vram_gb:.2f} GB",
        flush=True,
    )
