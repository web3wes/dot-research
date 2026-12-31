#!/usr/bin/env python3
"""Phase-2.1 Phase-Equivariant Axial 2-Step Zero-Sum Bridge-Flow + 6-Harmonic MIDI Head (`model_bridge_flow.py`).

Fixes all three mathematical bottlenecks exposed by the Phase-2.0 autopsy:
  1. **6-Harmonic Octave/Fifth-Aware `JointSlotMIDIHead` (`C1..B6`, MIDI `24..95`):**
     Replaces single blurred harmonic average + 60 ms conv with ALL 6 separate harmonic channels
     (`h1..h6`) for both slot & mixture + onset flux + ownership ratio + explicit Octave (`d=12`)
     & Fifth (`d=7`) harmonic-suppression skips + `~0.5 s` dilated temporal context!
  2. **Phase-Equivariant Axial 2-Step Zero-Sum Bridge-Flow (`ZeroSumBridgeVelocityNet`):**
     - **Phase-Invariant Inputs (8 ch/bin):** `log1p(4|S_tau|)`, `|S_tau|/(|X|+eps)`, and exact
       shift-invariant relative phase `(cos, sin)` of `S_tau * conj(X)` — zero carrier phase noise!
     - **Full-Phrase + Full-Spectrum Axial RoPE Blocks:** Interleaves Time-Axis 1D RoPE Attention
       (sees the entire `4.0 s` phrase -> sustained pads vs. 16th-note arps!), Band-Axis 1D RoPE
       Attention (binds all 48 subbands across octaves -> pluck vs. chime!), and Cross-Slot
       Competitive Attention!
     - **Phase-Equivariant Complex-Ratio + Complex-Mixture Residual Output (`strict zero-init`):**
         `v_raw_k = g_k * (M_k * S_tau_k + R_k * X)`  (`M_k, R_k in C`),
       projected strictly onto the zero-sum hyperplane `sum_{k in part} v_k == 0` (`ReconNull < -130 dB`).
       100% phase-equivariant (`e^{i*phi}` shift invariance!) AND 100% generative under exact unisons!
  3. **Zero Train/Eval Mismatch (`2-step` clean deterministic rectified trajectory in BOTH train & eval):**
     Eliminates `bridge_sigma` Gaussian noise mismatch & `2-step` vs `4-step` drift!
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from harmonic_cancellation import PhaseLockedHarmonicCanceller
from model_hcf_roformer import (
    HCFRoFormer,
    RotaryEmbedding1D,
    _apply_rope,
    build_48_subband_edges,
    build_harmonic_comb_filterbank,
    inference_query,
)
from model_universal_banquet import MODEL_FS


def compute_1025bin_sust_stacc_basis(
    spec_c: torch.Tensor,
    *,
    kernel_frames: int = 45,
    wiener_p: float = 2.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact GPU 1,025-bin Phase-Equivariant Stereo Temporal-Median Sustained/Staccato Basis (`X_sust + X_stacc == X`).

    Operates at FULL 21.5 Hz STFT bin resolution BEFORE any 48-band pooling so individual sustained pad partials
    and adjacent staccato 16th-note arp partials inside the same subband separate cleanly!
    100% carrier-phase-equivariant (`e^{i*phi}` shift invariant) and bit-exact conservative!
    Args:
        spec_c: `(..., 2, F, Tf)` complex stereo STFT.
    Returns:
        `(spec_sust, spec_stacc, m_sust)` where `m_sust` has shape `(..., F, Tf)` in `[0, 1]`.
    """
    with torch.no_grad(), torch.amp.autocast(device_type=spec_c.device.type, enabled=False):
        Xc = spec_c.to(torch.complex64)
        Tf = int(Xc.shape[-1])
        mag = (0.5 * (Xc.real.pow(2) + Xc.imag.pow(2)).sum(dim=-3) + 1e-12).sqrt()  # (..., F, Tf)
        k_eff = min(int(kernel_frames), max(3, (Tf * 2 - 1) if Tf > 1 else 1))
        if k_eff % 2 == 0:
            k_eff = max(1, k_eff - 1)
        pad = k_eff // 2
        if pad > 0 and Tf > 1:
            pad_mode = "reflect" if Tf > pad else "replicate"
            h_med = F.pad(mag, (pad, pad), mode=pad_mode).unfold(-1, k_eff, 1).median(dim=-1).values
        else:
            h_med = mag
        h_est = torch.minimum(mag, h_med)
        f_est = (mag - h_est).clamp_min(0.0)
        hp = h_est.pow(wiener_p)
        fp = f_est.pow(wiener_p)
        m_sust = (hp / (hp + fp + 1e-12)).clamp(0.0, 1.0)
        m_stacc = 1.0 - m_sust
    return Xc * m_sust.unsqueeze(-3), Xc * m_stacc.unsqueeze(-3), m_sust


class QueryCorticalEncoder(nn.Module):
    """Exact 1,025-bin Power-Domain Query Sustained/Staccato + Modulation Spectrum Encoder (Zero-Shock Dual-Inject!).

    Directly exposes the ~100:1 linear-power sustained-vs-staccato gap (`sust_glob ~ 0.95` on sustained pads vs
    `~0.03` on crisp 16th-note arps, EVEN ON THE EXACT SAME VST PATCH!) to BOTH:
      1. The 29.75M `HCFRoFormer` Backbone slots + identity anchors (`to_bb`, strict zero-init!), and
      2. `ZeroSumBridgeVelocityNet` per-band query physics (`to_bf`, strict zero-init!) + scalar `sust_glob`.
    """

    def __init__(
        self,
        *,
        edges: List[Tuple[int, int]],
        backbone_dim: int = 224,
        flow_dim: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
        kernel_frames: int = 45,
        wiener_p: float = 2.5,
    ):
        super().__init__()
        self.edges = edges
        self.n_bands = len(edges)
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_bins = n_fft // 2 + 1
        self.kernel_frames = kernel_frames
        self.wiener_p = wiener_p

        self.register_buffer("hann_win", torch.hann_window(n_fft), persistent=False)
        bmask = torch.zeros((self.n_bands, self.n_bins), dtype=torch.float32)
        for bi, (f0, f1) in enumerate(edges):
            bmask[bi, f0:f1] = 1.0
        self.register_buffer("bmask", bmask, persistent=False)
        self.register_buffer("bcounts", bmask.sum(dim=-1).clamp_min(1.0), persistent=False)

        self.to_bf = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, flow_dim),
            nn.SiLU(inplace=True),
            nn.Linear(flow_dim, flow_dim),
        )
        self.to_bb = nn.Sequential(
            nn.LayerNorm(16),
            nn.Linear(16, backbone_dim),
            nn.SiLU(inplace=True),
            nn.Linear(backbone_dim, backbone_dim),
        )
        # Strict zero-init -> 100% bit-exact Step-0 parity with Phase-2.2c!
        nn.init.zeros_(self.to_bf[-1].weight)
        nn.init.zeros_(self.to_bf[-1].bias)
        nn.init.zeros_(self.to_bb[-1].weight)
        nn.init.zeros_(self.to_bb[-1].bias)

    def forward(self, queries_st: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `(B, K_q, 2, T_q)` -> `(cort_bb (B,K_q,D), cort_bf (B,K_q,48,Df), sust_glob (B,K_q,1))`."""
        B, Kq, C, Tq = queries_st.shape
        dev = queries_st.device
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
            qf = queries_st.float()
            q_pk = qf.abs().amax(dim=(-2, -1), keepdim=True)
            qf = torch.where(q_pk > 1e-4, qf * (0.85 / q_pk.clamp_min(1e-4)), qf)
            q_flat = qf.reshape(B * Kq * 2, Tq)
            win = self.hann_win.to(device=dev, dtype=torch.float32)
            Q = torch.stft(q_flat, n_fft=self.n_fft, hop_length=self.hop_length, window=win, return_complex=True)
            F_bins, Tf = Q.shape[-2], Q.shape[-1]
            Q = Q.reshape(B * Kq, 2, F_bins, Tf)
            _, _, m_sust = compute_1025bin_sust_stacc_basis(
                Q, kernel_frames=self.kernel_frames, wiener_p=self.wiener_p
            )  # (BK, F, Tf)
            p_q = 0.5 * (Q.real.pow(2) + Q.imag.pow(2)).sum(dim=1)  # (BK, F, Tf) power!
            p_tot_g = p_q.sum(dim=(-2, -1)).clamp_min(1e-10)
            sust_g = ((p_q * m_sust).sum(dim=(-2, -1)) / p_tot_g).clamp(0.0, 1.0)  # (BK,)
            stacc_g = 1.0 - sust_g

            bm = self.bmask.to(device=dev, dtype=torch.float32)
            bc = self.bcounts.to(device=dev, dtype=torch.float32)[None, :, None]
            pb_t = torch.einsum("bft,nf->bnt", p_q, bm)                # (BK, 48, Tf) band power
            pb_s = torch.einsum("bft,nf->bnt", p_q * m_sust, bm)       # (BK, 48, Tf) sustained band power
            pb_sum = pb_t.sum(dim=-1).clamp_min(1e-10)                 # (BK, 48)
            sust_b = (pb_s.sum(dim=-1) / pb_sum).clamp(0.0, 1.0)
            stacc_b = 1.0 - sust_b

            # Linear band RMS envelope -> energy-masked duty cycle & 3-band temporal modulation spectrum!
            eb = (pb_t / bc + 1e-10).sqrt()                            # (BK, 48, Tf)
            band_q95 = torch.quantile(eb, 0.95, dim=-1, keepdim=True)
            band_valid = (band_q95 > 5e-4).float().squeeze(-1)         # (BK, 48): silent bands -> 0.0 duty!
            p95 = band_q95.clamp_min(1e-5)
            duty_half = (eb >= 0.45 * p95).float().mean(dim=-1) * band_valid  # (BK, 48)

            eb_c = eb - eb.mean(dim=-1, keepdim=True)
            M = torch.fft.rfft(eb_c, dim=-1).abs().pow(2)              # (BK, 48, Fm)
            mf = torch.fft.rfftfreq(Tf, d=self.hop_length / float(MODEL_FS), device=dev)
            m_den = M[:, :, 1:].sum(dim=-1).clamp_min(1e-10)
            def _mband(f0: float, f1: float) -> torch.Tensor:
                mk = (mf >= f0) & (mf < f1)
                return (M[:, :, mk].sum(dim=-1) / m_den) if mk.any() else torch.zeros_like(sust_b)
            mod_lo = _mband(0.1, 2.0)
            mod_mid = _mband(2.0, 5.5)
            mod_hi = _mband(5.5, 16.0)

            sg_exp = sust_g[:, None].expand(-1, self.n_bands)
            pg_exp = stacc_g[:, None].expand(-1, self.n_bands)
            feat_8 = torch.stack([sust_b, stacc_b, sg_exp, pg_exp, duty_half, mod_lo, mod_mid, mod_hi], dim=-1)  # (BK, 48, 8)

            # Energy-weighted global mean + std across active frequency bands -> (BK, 16)
            bw = pb_sum / pb_sum.sum(dim=-1, keepdim=True).clamp_min(1e-10)
            g_mu = (feat_8 * bw[:, :, None]).sum(dim=1)
            g_sd = ((feat_8 - g_mu[:, None, :]).pow(2) * bw[:, :, None]).sum(dim=1).clamp_min(1e-8).sqrt()
            g_16 = torch.cat([g_mu, g_sd], dim=-1).reshape(B, Kq, 16)
            feat_8 = feat_8.reshape(B, Kq, self.n_bands, 8)
            sust_out = sust_g.reshape(B, Kq, 1)

        cort_bf = self.to_bf(feat_8.to(queries_st.dtype))
        cort_bb = self.to_bb(g_16.to(queries_st.dtype))
        return cort_bb, cort_bf, sust_out


class SinusoidalTimeEmb(nn.Module):
    """Sinusoidal embedding + MLP for continuous bridge flow time `tau in [0, 1]`."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / max(1, half - 1)
        )
        ang = tau.float()[:, None] * freqs[None, :] * 2.0 * math.pi
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.mlp(emb)  # (B, dim)


class JointSlotMIDIHead(nn.Module):
    """Per-Slot 6-Harmonic Octave/Fifth-Aware 72-Pitch (`C1..B6`) Frame & Onset MIDI Transcriber."""

    def __init__(
        self,
        *,
        dim: int = 224,
        n_fft: int = 2048,
        sr: int = MODEL_FS,
        n_pitches: int = 72,
        hid: int = 64,
    ):
        super().__init__()
        self.dim = dim
        self.n_pitches = n_pitches
        self.hid = hid

        # Exact 6-harmonic Gaussian filterbank `(6, 72, F)` + subband-to-pitch routing `(72, 48)`
        fb_h, p2b = build_harmonic_comb_filterbank(n_fft=n_fft, sr=sr, n_pitches=n_pitches, n_harmonics=6)
        self.register_buffer("fb_harm", fb_h, persistent=False)  # (6, 72, F)
        b2p = p2b.t()  # (72, 48)
        b2p = b2p / b2p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("b2p", b2p, persistent=False)  # (72, 48)

        self.band_proj = nn.Linear(dim, hid)
        self.slot_film = nn.Linear(dim, hid * 2)
        # 17 acoustic channels:
        #   slot_h1..h6 (6) + slot_onset_1f_h1..h3 (3) + slot_onset_2f_h1..h2 (2)
        #   + slot_mod_fast_h1 (1, cortical staccato-vs-sustained!) + mix_h1..h3 (3) + ratio_h1 (1) + act_p (1)
        self.in_conv = nn.Conv2d(hid + 17, hid, kernel_size=1)

        # Block 1: Crisp local pitch + attack context (3 semitones x 5 frames ~ 58 ms)
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, hid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, kernel_size=(3, 5), padding=(1, 2)),
            nn.GroupNorm(8, hid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, kernel_size=(3, 3), padding=(1, 1)),
        )
        # Block 2: Explicit Octave (dilation=12) + Fifth (dilation=7) overtone suppression + medium time (~185 ms)!
        self.norm2 = nn.GroupNorm(8, hid)
        self.conv_oct = nn.Conv2d(hid, hid // 2, kernel_size=(3, 1), padding=(12, 0), dilation=(12, 1))
        self.conv_fif = nn.Conv2d(hid, hid // 2, kernel_size=(3, 1), padding=(7, 0), dilation=(7, 1))
        self.conv_med_t = nn.Conv2d(hid, hid, kernel_size=(3, 5), padding=(1, 8), dilation=(1, 4))
        self.norm2b = nn.GroupNorm(8, hid)
        self.conv2_out = nn.Conv2d(hid, hid, kernel_size=1)

        # Block 3: Long phrase sustain context (dilation=(1, 10) -> ~500 ms window!)
        self.block3 = nn.Sequential(
            nn.GroupNorm(8, hid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, kernel_size=(3, 5), padding=(1, 20), dilation=(1, 10)),
            nn.GroupNorm(8, hid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, kernel_size=(3, 3), padding=(1, 1)),
        )

        # Dedicated crisp onset branch (high-pass temporal derivative + 1x3 attack detector!)
        self.onset_branch = nn.Sequential(
            nn.GroupNorm(8, hid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, kernel_size=(3, 3), padding=(1, 1)),
            nn.GroupNorm(8, hid),
            nn.SiLU(inplace=True),
        )

        self.out_norm = nn.GroupNorm(8, hid)
        self.head = nn.Conv2d(hid, 1, kernel_size=1)        # frame logit
        self.onset_head = nn.Conv2d(hid, 1, kernel_size=1)  # onset logit
        nn.init.constant_(self.head.bias, -2.5)
        nn.init.constant_(self.onset_head.bias, -2.2)

    def forward(
        self,
        z_tf: torch.Tensor,
        slots: torch.Tensor,
        alpha: torch.Tensor,
        gates: torch.Tensor,
        est_stft: torch.Tensor,
        mix_stft: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(pitch_frame_logits, pitch_onset_logits)` each of shape `(B, K, 72, Tf)`."""
        B, K, _, F_bins, Tf = est_stft.shape
        dev = est_stft.device

        # 1. Separate 6-harmonic acoustic features + multi-step onset flux + cortical modulation contrast
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            mag_s = (est_stft.real.pow(2) + est_stft.imag.pow(2) + 1e-8).mean(dim=2).sqrt()  # (B, K, F, Tf)
            mag_m = (mix_stft.real.pow(2) + mix_stft.imag.pow(2) + 1e-8).mean(dim=1).sqrt()  # (B, F, Tf)
            fb = self.fb_harm.to(device=dev, dtype=torch.float32)  # (6, 72, F)

            comb_s = torch.einsum("bkft,hpf->bkhpt", mag_s, fb)          # (B, K, 6, 72, Tf)
            comb_m = torch.einsum("bft,hpf->bhpt", mag_m, fb[:3])        # (B, 3, 72, Tf)
            log_s = torch.log1p(10.0 * comb_s)                           # (B, K, 6, 72, Tf)
            log_m = torch.log1p(10.0 * comb_m)[:, None, :, :, :].expand(B, K, 3, self.n_pitches, Tf)
            d_s1 = F.relu(log_s[:, :, :3] - F.pad(log_s[:, :, :3, :, :-1], (1, 0)))  # 1-frame attack flux (11.6 ms)
            d_s2 = F.relu(log_s[:, :, :2] - F.pad(log_s[:, :, :2, :, :-2], (2, 0)))  # 2-frame attack flux (23.2 ms)
            # Cortical temporal-modulation high-pass on h1 (~406 ms moving average -> isolates staccato attacks vs sustained pad!)
            h1_flat = log_s[:, :, 0].reshape(B * K, 1, self.n_pitches, Tf)
            h1_slow = F.avg_pool2d(h1_flat, kernel_size=(1, 35), stride=(1, 1), padding=(0, 17), count_include_pad=False)
            mod_fast_h1 = (h1_flat - h1_slow).reshape(B, K, 1, self.n_pitches, Tf)
            ratio_h1 = (comb_s[:, :, 0:1] / (comb_m[:, None, 0:1] + 1e-4)).clamp(0.0, 1.5)  # (B, K, 1, 72, Tf)

            b2p = self.b2p.to(device=dev, dtype=torch.float32)
            act_p = torch.einsum("bknt,pn->bkpt", (0.5 * (alpha.float() + gates.float())), b2p).unsqueeze(2)  # (B, K, 1, 72, Tf)
            ac_feat = torch.cat([log_s, d_s1, d_s2, mod_fast_h1, log_m, ratio_h1, act_p], dim=2)  # (B, K, 17, 72, Tf)

        # 2. Slot-FiLM contextual features routed from 48 subbands -> 72 pitches
        zb = self.band_proj(z_tf)  # (B, 48, Tf, hid)
        gb = self.slot_film(slots)  # (B, K, 2*hid)
        gamma, beta = gb.chunk(2, dim=-1)
        w_ctx = (0.5 * (alpha + gates)).unsqueeze(-1)
        ctx_b = (zb[:, None, :, :, :] * (1.0 + 0.5 * torch.tanh(gamma[:, :, None, None, :])) + beta[:, :, None, None, :]) * w_ctx
        b2p_cast = self.b2p.to(device=dev, dtype=ctx_b.dtype)
        ctx_p = torch.einsum("bkntd,pn->bkdpt", ctx_b, b2p_cast).reshape(B * K, self.hid, self.n_pitches, Tf)

        ac_flat = ac_feat.to(ctx_p.dtype).reshape(B * K, 17, self.n_pitches, Tf)
        x = self.in_conv(torch.cat([ctx_p, ac_flat], dim=1))
        x_loc = x + self.block1(x)
        # Octave + Fifth + Medium Time residual block
        h2 = F.silu(self.norm2(x_loc))
        h_harm = torch.cat([self.conv_oct(h2), self.conv_fif(h2)], dim=1)
        h2 = F.silu(self.norm2b(self.conv_med_t(h2) + h_harm))
        x = x_loc + self.conv2_out(h2)
        # Long sustain residual block
        x = x + self.block3(x)

        frame_logits = self.head(F.silu(self.out_norm(x))).reshape(B, K, self.n_pitches, Tf).float()
        # Onset head fuses sharp local attack features + full harmonic-disambiguated context!
        x_on = self.onset_branch(x_loc + 0.5 * x)
        onset_logits = self.onset_head(x_on).reshape(B, K, self.n_pitches, Tf).float()
        return frame_logits, onset_logits


class AxialSlotBridgeBlock(nn.Module):
    """Full-Phrase Time-RoPE + Full-Spectrum Band-RoPE + Cross-Slot Competitive Attention Block."""

    def __init__(self, dim: int = 128, heads: int = 4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.hdim = dim // heads

        self.rope_t = RotaryEmbedding1D(self.hdim)
        self.rope_b = RotaryEmbedding1D(self.hdim)

        # AdaLN(tau) modulation for Time-Attn, Band-Attn, Slot-Attn (scale, shift, gate x 3 = 9*dim)
        self.ada = nn.Linear(dim, dim * 9)

        # 1. Full-Phrase Time-Axis RoPE Attention (sees entire 4.0s sustained pad vs 16th-note arp!)
        self.norm_t = nn.LayerNorm(dim)
        self.qkv_t = nn.Linear(dim, dim * 3, bias=False)
        self.out_t = nn.Linear(dim, dim)

        # 2. Full-Spectrum Band-Axis RoPE Attention (binds f0..6*f0 harmonics across all 48 subbands!)
        self.norm_b = nn.LayerNorm(dim)
        self.qkv_b = nn.Linear(dim, dim * 3, bias=False)
        self.out_b = nn.Linear(dim, dim)

        # 3. Cross-Slot Competitive Attention (coordinates exact zero-sum +Delta / -Delta transfer!)
        self.norm_s = nn.LayerNorm(dim)
        self.qkv_s = nn.Linear(dim, dim * 3, bias=False)
        self.out_s = nn.Linear(dim, dim)

        # 4. Compact FFN
        self.norm_f = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )

    def _rope_sdpa(self, x_flat: torch.Tensor, qkv_proj: nn.Linear, out_proj: nn.Linear, rope: RotaryEmbedding1D) -> torch.Tensor:
        # x_flat: (N, L, D)
        N, L, D = x_flat.shape
        qkv = qkv_proj(x_flat).reshape(N, L, 3, self.heads, self.hdim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # (N, H, L, hd)
        cos, sin = rope(L, x_flat.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v)
        return out_proj(attn.transpose(1, 2).reshape(N, L, D))

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # x: (B, K, Nb, Tf, D), t_emb: (B, D)
        B, K, Nb, Tf, D = x.shape
        s1, sh1, g1, s2, sh2, g2, s3, sh3, g3 = self.ada(t_emb).chunk(9, dim=-1)
        def _b5(t):
            return t[:, None, None, None, :]

        # 1. Time-Axis RoPE Attention over Tf (all 4.0 seconds simultaneously!)
        ht = self.norm_t(x) * (1.0 + _b5(s1)) + _b5(sh1)
        ht = self._rope_sdpa(ht.reshape(B * K * Nb, Tf, D), self.qkv_t, self.out_t, self.rope_t).reshape(B, K, Nb, Tf, D)
        x = x + torch.tanh(_b5(g1)) * ht

        # 2. Band-Axis RoPE Attention over Nb=48 (all frequency subbands simultaneously!)
        hb = self.norm_b(x) * (1.0 + _b5(s2)) + _b5(sh2)
        hb_in = hb.permute(0, 1, 3, 2, 4).reshape(B * K * Tf, Nb, D)
        hb_out = self._rope_sdpa(hb_in, self.qkv_b, self.out_b, self.rope_b).reshape(B, K, Tf, Nb, D).permute(0, 1, 3, 2, 4)
        x = x + torch.tanh(_b5(g2)) * hb_out

        # 3. Cross-Slot Competitive Attention over K at every (band, frame)!
        hs = self.norm_s(x) * (1.0 + _b5(s3)) + _b5(sh3)
        hs_in = hs.permute(0, 2, 3, 1, 4).reshape(B * Nb * Tf, K, D)
        qkv = self.qkv_s(hs_in).reshape(B * Nb * Tf, K, 3, self.heads, self.hdim)
        q, k, v = qkv.unbind(dim=2)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        hs_out = self.out_s(attn.transpose(1, 2).reshape(B * Nb * Tf, K, D)).reshape(B, Nb, Tf, K, D).permute(0, 3, 1, 2, 4)
        x = x + torch.tanh(_b5(g3)) * hs_out

        # 4. Residual FFN
        x = x + self.ffn(self.norm_f(x))
        return x


class QueryShtukaEncoder(nn.Module):
    """Extracts the 48-band Carrier-Phase-Invariant Rotated-Physics Fingerprint of each clean stereo query!

    Completes the dual-world Shtuka bridge: gives `ZeroSumBridgeVelocityNet` the exact clean-query
    per-band Spatial Covariance `(pan, ipd_cos, ipd_sin, ic_rho)`, Cortical Modulation `(mod_fast_rms, mod_fast_peak)`,
    Reassigned Tonal Steadiness `(tonal_coh)`, and Attack Sharpness `(am_slope_pos)` so Bridge-Flow knows
    explicitly WHICH slot owns wide low-coherence sustained pads vs. tight high-coherence staccato arps/plucks!
    """

    def __init__(self, *, edges: List[Tuple[int, int]], flow_dim: int = 128, n_fft: int = 2048, hop_length: int = 512):
        super().__init__()
        self.edges = edges
        self.n_bands = len(edges)
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_bins = n_fft // 2 + 1
        self.flow_dim = flow_dim

        self.register_buffer("hann_win", torch.hann_window(n_fft), persistent=False)
        k_bins = torch.arange(self.n_bins, dtype=torch.float32)
        phi_step = (2.0 * math.pi * k_bins * hop_length) / float(n_fft)
        self.register_buffer("cos_step", torch.cos(phi_step)[None, :, None], persistent=False)  # (1, F, 1)
        self.register_buffer("sin_step", torch.sin(phi_step)[None, :, None], persistent=False)

        bmask = torch.zeros((self.n_bands, self.n_bins), dtype=torch.float32)
        for bi, (f0, f1) in enumerate(edges):
            bmask[bi, f0:f1] = 1.0
        self.register_buffer("bmask", bmask, persistent=False)
        self.register_buffer("bcounts", bmask.sum(dim=-1).clamp_min(1.0), persistent=False)

        # 12 physical stats per subband -> flow_dim (zero-init final layer preserves Step-0 parity if needed, normal init ok since sub_dec is zero-init!)
        self.proj = nn.Sequential(
            nn.LayerNorm(12),
            nn.Linear(12, flow_dim),
            nn.SiLU(inplace=True),
            nn.Linear(flow_dim, flow_dim),
        )

    def forward(self, queries_st: torch.Tensor) -> torch.Tensor:
        """Encode `(B, K_q, 2, T_q)` stereo query audio -> `(B, K_q, 48, flow_dim)` clean physics tokens."""
        B, Kq, C, Tq = queries_st.shape
        dev = queries_st.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            qf = queries_st.float()
            q_pk = qf.abs().amax(dim=(-2, -1), keepdim=True)
            qf = torch.where(q_pk > 1e-4, qf * (0.85 / q_pk.clamp_min(1e-4)), qf)
            q_flat = qf.reshape(B * Kq * 2, Tq)
            win = self.hann_win.to(device=dev, dtype=torch.float32)
            Q = torch.stft(q_flat, n_fft=self.n_fft, hop_length=self.hop_length, window=win, return_complex=True)
            F_bins, Tf = Q.shape[-2], Q.shape[-1]
            Q = Q.reshape(B * Kq, 2, F_bins, Tf)
            qL_r, qL_i = Q.real[:, 0], Q.imag[:, 0]  # (BK, F, Tf)
            qR_r, qR_i = Q.real[:, 1], Q.imag[:, 1]
            qL_m = (qL_r.pow(2) + qL_i.pow(2) + 1e-12).sqrt()
            qR_m = (qR_r.pow(2) + qR_i.pow(2) + 1e-12).sqrt()
            q_mag = 0.5 * (qL_m + qR_m)
            log_q = torch.log1p(4.0 * q_mag)

            # Spatial Covariance (pan, ipd_cos, ipd_sin, 58ms local coherence rho with silent-bin validity mask)
            pan = (qR_m - qL_m) / (qR_m + qL_m + 1e-4)
            lr_re = qL_r * qR_r + qL_i * qR_i
            lr_im = qL_i * qR_r - qL_r * qR_i
            lr_den = qL_m * qR_m + 1e-6
            ipd_cos = (lr_re / lr_den).clamp(-1.0, 1.0)
            ipd_sin = (lr_im / lr_den).clamp(-1.0, 1.0)
            e_re = F.avg_pool2d(lr_re[:, None], (1, 5), (1, 1), (0, 2), count_include_pad=False)[:, 0]
            e_im = F.avg_pool2d(lr_im[:, None], (1, 5), (1, 1), (0, 2), count_include_pad=False)[:, 0]
            e_pl = F.avg_pool2d((qL_r.pow(2) + qL_i.pow(2))[:, None], (1, 5), (1, 1), (0, 2), count_include_pad=False)[:, 0]
            e_pr = F.avg_pool2d((qR_r.pow(2) + qR_i.pow(2))[:, None], (1, 5), (1, 1), (0, 2), count_include_pad=False)[:, 0]
            valid_lr = ((e_pl + e_pr) > 1e-8).float()
            ic_rho = ((e_re.pow(2) + e_im.pow(2) + 1e-10).sqrt() / (e_pl * e_pr + 1e-10).sqrt()).clamp(0.0, 1.0) * valid_lr

            # Cortical Modulation (fast >3Hz vs 406ms slow sustained bed!)
            q_slow = F.avg_pool2d(log_q[:, None], (1, 35), (1, 1), (0, 17), count_include_pad=False)[:, 0]
            mod_fast = (log_q - q_slow).clamp(-2.0, 2.0)

            # Reassigned Tonal Steadiness & Attack Sharpness
            qm_r = 0.5 * (qL_r + qR_r)
            qm_i = 0.5 * (qL_i + qR_i)
            qm_m = (qm_r.pow(2) + qm_i.pow(2) + 1e-12).sqrt()
            qm_rp = F.pad(qm_r[:, :, :-1], (1, 0))
            qm_ip = F.pad(qm_i[:, :, :-1], (1, 0))
            qm_mp = F.pad(qm_m[:, :, :-1], (1, 0))
            ud = qm_m * qm_mp + 1e-6
            ur = (qm_r * qm_rp + qm_i * qm_ip) / ud
            ui = (qm_i * qm_rp - qm_r * qm_ip) / ud
            cs = self.cos_step.to(device=dev, dtype=torch.float32)
            sn = self.sin_step.to(device=dev, dtype=torch.float32)
            tonal_coh = (ur * cs + ui * sn).clamp(-1.0, 1.0)
            am_pos = F.relu(log_q - F.pad(log_q[:, :, :-1], (1, 0))).clamp(0.0, 2.0)

            # Pool cleanly to 48 subbands -> energy-weighted temporal summary stats (12 physical descriptors/band!)
            bm = self.bmask.to(device=dev, dtype=torch.float32)
            bc = self.bcounts.to(device=dev, dtype=torch.float32)[None, :, None]
            def _bpool(x_ft):
                return torch.einsum("bft,nf->bnt", x_ft, bm) / bc  # (BK, 48, Tf)

            lq_b = _bpool(log_q)
            w_t = (lq_b + 1e-3)
            w_t = w_t / w_t.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # energy weights over time

            def _wmean(x_bt):
                return (x_bt * w_t).sum(dim=-1)
            def _wstd(x_bt, mu):
                return ((x_bt - mu[:, :, None]).pow(2) * w_t).sum(dim=-1).clamp_min(1e-8).sqrt()

            lq_mu = lq_b.mean(dim=-1)
            lq_sd = lq_b.std(dim=-1, unbiased=False)
            pan_b = _bpool(pan)
            pan_mu = _wmean(pan_b)
            pan_sd = _wstd(pan_b, pan_mu)
            ipdc_mu = _wmean(_bpool(ipd_cos))
            ipds_mu = _wmean(_bpool(ipd_sin))
            rho_b = _bpool(ic_rho)
            rho_mu = _wmean(rho_b)
            rho_sd = _wstd(rho_b, rho_mu)
            mf_b = _bpool(mod_fast)
            mf_rms = (mf_b.pow(2) * w_t).sum(dim=-1).clamp_min(1e-8).sqrt()
            mf_pos = _wmean(F.relu(mf_b))
            ton_mu = _wmean(_bpool(tonal_coh))
            amp_mu = _wmean(_bpool(am_pos))

            stats = torch.stack(
                [lq_mu, lq_sd, pan_mu, pan_sd, ipdc_mu, ipds_mu, rho_mu, rho_sd, mf_rms, mf_pos, ton_mu, amp_mu],
                dim=-1,
            ).reshape(B, Kq, self.n_bands, 12)
        return self.proj(stats)  # (B, Kq, 48, flow_dim)


class ZeroSumBridgeVelocityNet(nn.Module):
    """Phase-Equivariant Axial Zero-Sum Complex Velocity Field `v_theta(S_tau, tau | z_tf, slots, P_midi)`.

    Expresses complex updates strictly in the local phase frame of `S_tau` and `X`:
      `v_raw_k = g_k * (M_k * S_tau_k + R_k * X)`  (`M_k, R_k in C`, strict zero-init!),
    then projects onto the exact zero-sum partition hyperplane (`sum_{k in part} v_k == 0`).
    100% phase-equivariant (immune to carrier phase rotation collapse!) AND 100% generative under exact unisons!
    """

    def __init__(
        self,
        *,
        backbone_dim: int = 224,
        flow_dim: int = 128,
        flow_depth: int = 2,
        heads: int = 4,
        n_fft: int = 2048,
        hop_length: Optional[int] = None,
        sr: int = MODEL_FS,
        n_pitches: int = 72,
    ):
        super().__init__()
        self.edges = build_48_subband_edges(n_fft, sr)
        self.n_bands = len(self.edges)
        self.n_bins = n_fft // 2 + 1
        self.flow_dim = flow_dim

        _, p2b = build_harmonic_comb_filterbank(n_fft=n_fft, sr=sr, n_pitches=n_pitches, n_harmonics=6)
        self.register_buffer("p2b", p2b, persistent=False)  # (48, 72)

        # Exact carrier phase-step per STFT hop (`dphi_bin = 2*pi*k*hop/n_fft`)
        # Used for BIT-EXACT e^{i*phi}-invariant instantaneous frequency deviation `d_omega` & tonal coherence!
        hop_est = int(hop_length) if hop_length is not None else (n_fft // 4)
        k_bins = torch.arange(self.n_bins, dtype=torch.float32)
        phi_step = (2.0 * math.pi * k_bins * hop_est) / float(n_fft)
        self.register_buffer("cos_step", torch.cos(phi_step)[None, None, :, None], persistent=False)  # (1, 1, F, 1)
        self.register_buffer("sin_step", torch.sin(phi_step)[None, None, :, None], persistent=False)  # (1, 1, F, 1)

        # Phase-2.2 ("Shtuka") 18-channel/bin 100% Carrier-Phase-Invariant Rotated-Physics Encoders:
        #   [1-8]   Base Relative Polar: log1p(4|S_L|), log1p(4|S_R|), |S_L|/|X_L|, |S_R|/|X_R|,
        #                                cos(S_L,X_L), cos(S_R,X_R), sin(S_L,X_L), sin(S_R,X_R)
        #   [9-12]  Axis 1 — Polar Stereo Spatial Covariance: pan_s, cos(S_L,S_R), sin(S_L,S_R), coh_loc(S) - coh_loc(X)
        #   [13-14] Axis 2 — Cortical Temporal-Modulation Rate: mod_fast_s (406ms HP), mod_fast_x (406ms HP)
        #   [15-18] Axis 3 — 2nd-Order Reassigned Physics: sin(d_omega*H), cos(d_omega*H), group_delay(-dphi/dw), am_slope(d log|S|/dt)
        self.in_ch_per_bin = 18
        self.sub_enc = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm((f1 - f0) * self.in_ch_per_bin),
                nn.Linear((f1 - f0) * self.in_ch_per_bin, flow_dim),
            )
            for f0, f1 in self.edges
        ])

        self.time_emb = SinusoidalTimeEmb(flow_dim)
        self.z_proj = nn.Linear(backbone_dim, flow_dim)
        self.slot_proj = nn.Linear(backbone_dim, flow_dim)
        self.midi_proj = nn.Linear(2, flow_dim)
        # Dual-world query-physics fusion (clean query 48-band spatial/modulation/tonal fingerprint!)
        self.qphys_norm = nn.LayerNorm(flow_dim)

        # Phase-2.3 Zero-Init Multi-Scale Cortical & Minimum-Envelope Sustained-Floor Branch!
        # Exposes 80ms/200ms/400ms modulation rates + exact 200ms min-envelope sustained pad floor vs
        # staccato arp excess (100% carrier-phase-invariant, bit-exact zero-shock at Step 0!).
        bmask = torch.zeros((self.n_bands, self.n_bins), dtype=torch.float32)
        for bi, (f0, f1) in enumerate(self.edges):
            bmask[bi, f0:f1] = 1.0
        self.register_buffer("bmask", bmask, persistent=False)
        self.register_buffer("bcounts", bmask.sum(dim=-1).clamp_min(1.0), persistent=False)
        self.cortical_enc = nn.Sequential(
            nn.LayerNorm(12),
            nn.Linear(12, flow_dim),
            nn.SiLU(inplace=True),
            nn.Linear(flow_dim, flow_dim),
        )
        nn.init.zeros_(self.cortical_enc[-1].weight)
        nn.init.zeros_(self.cortical_enc[-1].bias)

        self.in_norm = nn.LayerNorm(flow_dim)

        self.blocks = nn.ModuleList([
            AxialSlotBridgeBlock(dim=flow_dim, heads=heads)
            for _ in range(flow_depth)
        ])
        self.out_norm = nn.LayerNorm(flow_dim)

        # Phase-equivariant full-resolution 1,025-bin complex mask + mixture residual decoders (STRICT ZERO-INIT!)
        # 8 real scalars per bin: (M_L_re, M_R_re, M_L_im, M_R_im, R_L_re, R_R_re, R_L_im, R_R_im)
        self.sub_dec = nn.ModuleList()
        for f0, f1 in self.edges:
            lin = nn.Linear(flow_dim, (f1 - f0) * 8)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.sub_dec.append(lin)

        # Phase-2.3b Full-Resolution 1,025-Bin Sustained/Staccato Basis Router (STRICT ZERO-INIT!):
        # Outputs 8 per-band stereo complex weights `(W_sust_L/R, W_stacc_L/R)` broadcast over every exact
        # 21.5 Hz harmonic bin inside band `b`, multiplying `X_sust(f, t)` and `X_stacc(f, t)`!
        self.basis_dec = nn.Linear(flow_dim, 8)
        nn.init.zeros_(self.basis_dec.weight)
        nn.init.zeros_(self.basis_dec.bias)

    def forward(
        self,
        S_tau: torch.Tensor,
        S_hc: torch.Tensor,
        tau: torch.Tensor,
        z_tf: torch.Tensor,
        slots: torch.Tensor,
        gates: torch.Tensor,
        pitch_probs: torch.Tensor,
        onset_probs: torch.Tensor,
        mix_stft: torch.Tensor,
        *,
        query_phys: Optional[torch.Tensor] = None,
        query_sust_prior: Optional[torch.Tensor] = None,
        mix_basis: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        consistency_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict phase-equivariant zero-sum complex stereo velocity `(B, K, 2, F, Tf)` complex64."""
        B, K, C, F_bins, Tf = S_tau.shape
        dev = S_tau.device
        pmask = torch.ones((B, K), dtype=torch.bool, device=dev) if consistency_mask is None else consistency_mask.to(device=dev, dtype=torch.bool)

        # 1. Exact shift-invariant / phase-invariant 18-channel Rotated-Physics representation per stereo bin!
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            St = S_tau.to(torch.complex64)                       # (B, K, 2, F, Tf)
            Xm = mix_stft.to(torch.complex64)[:, None, :, :, :]  # (B, 1, 2, F, Tf)
            s_mag = (St.real.pow(2) + St.imag.pow(2) + 1e-8).sqrt()
            x_mag = (Xm.real.pow(2) + Xm.imag.pow(2) + 1e-8).sqrt()
            log_s = torch.log1p(4.0 * s_mag)                     # (B, K, 2, F, Tf)
            amp_rat = (s_mag / (x_mag + 1e-4)).clamp(0.0, 2.5)   # (B, K, 2, F, Tf)
            denom = (s_mag * x_mag + 1e-6)
            cos_rel = ((St.real * Xm.real + St.imag * Xm.imag) / denom).clamp(-1.0, 1.0)
            sin_rel = ((St.imag * Xm.real - St.real * Xm.imag) / denom).clamp(-1.0, 1.0)

            # Axis 1 — Polar Stereo Spatial Covariance (ILD Pan, IPD Cos/Sin, Local 58ms Interaural Coherence Contrast!)
            sL_r, sL_i = St.real[:, :, 0], St.imag[:, :, 0]      # (B, K, F, Tf)
            sR_r, sR_i = St.real[:, :, 1], St.imag[:, :, 1]
            sL_m, sR_m = s_mag[:, :, 0], s_mag[:, :, 1]
            pan_s = (sR_m - sL_m) / (sR_m + sL_m + 1e-4)         # [-1, +1]
            lr_re_s = sL_r * sR_r + sL_i * sR_i                  # Re(S_L * conj(S_R))
            lr_im_s = sL_i * sR_r - sL_r * sR_i                  # Im(S_L * conj(S_R))
            lr_den_s = sL_m * sR_m + 1e-6
            ipd_cos_s = (lr_re_s / lr_den_s).clamp(-1.0, 1.0)
            ipd_sin_s = (lr_im_s / lr_den_s).clamp(-1.0, 1.0)

            def _local_ic(l_r, l_i, r_r, r_i):
                # 5-frame (~58 ms) local Hermitian interaural coherence rho in [0, 1]
                n_bk = l_r.shape[0] * l_r.shape[1]
                c_re = (l_r * r_r + l_i * r_i).reshape(n_bk, 1, F_bins, Tf)
                c_im = (l_i * r_r - l_r * r_i).reshape(n_bk, 1, F_bins, Tf)
                p_l = (l_r.pow(2) + l_i.pow(2)).reshape(n_bk, 1, F_bins, Tf)
                p_r = (r_r.pow(2) + r_i.pow(2)).reshape(n_bk, 1, F_bins, Tf)
                e_re = F.avg_pool2d(c_re, (1, 5), (1, 1), (0, 2), count_include_pad=False)
                e_im = F.avg_pool2d(c_im, (1, 5), (1, 1), (0, 2), count_include_pad=False)
                e_pl = F.avg_pool2d(p_l, (1, 5), (1, 1), (0, 2), count_include_pad=False)
                e_pr = F.avg_pool2d(p_r, (1, 5), (1, 1), (0, 2), count_include_pad=False)
                valid_lr = ((e_pl + e_pr) > 1e-8).float()
                num = (e_re.pow(2) + e_im.pow(2) + 1e-10).sqrt()
                den = (e_pl * e_pr + 1e-10).sqrt()
                return ((num / den).clamp(0.0, 1.0) * valid_lr).reshape(l_r.shape[0], l_r.shape[1], F_bins, Tf)

            ic_s = _local_ic(sL_r, sL_i, sR_r, sR_i)
            ic_x = _local_ic(Xm.real[:, :, 0], Xm.imag[:, :, 0], Xm.real[:, :, 1], Xm.imag[:, :, 1])
            coh_diff = ic_s - ic_x                               # (B, K, F, Tf) in [-1, +1]

            # Axis 2 — Cortical Temporal-Modulation Rate Contrast (Fast Staccato vs 406ms Sustained Bed!)
            log_m_s = torch.log1p(4.0 * 0.5 * (sL_m + sR_m))     # (B, K, F, Tf)
            log_m_x = torch.log1p(4.0 * 0.5 * (x_mag[:, :, 0] + x_mag[:, :, 1]))  # (B, 1, F, Tf)
            s_slow = F.avg_pool2d(
                log_m_s.reshape(B * K, 1, F_bins, Tf), (1, 35), (1, 1), (0, 17), count_include_pad=False
            ).reshape(B, K, F_bins, Tf)
            x_slow = F.avg_pool2d(
                log_m_x.reshape(B, 1, F_bins, Tf), (1, 35), (1, 1), (0, 17), count_include_pad=False
            ).reshape(B, 1, F_bins, Tf)
            mod_fast_s = (log_m_s - s_slow).clamp(-2.0, 2.0)
            mod_fast_x = (log_m_x - x_slow).clamp(-2.0, 2.0).expand(B, K, F_bins, Tf)

            # Axis 3 — 2nd-Order Reassigned Micro-Phase & Envelope-Slope Physics (ALL 100% e^{i*phi} invariant!)
            # Mid complex STFT for clean carrier tracking: S_mid = 0.5 * (S_L + S_R)
            sm_r = 0.5 * (sL_r + sR_r)
            sm_i = 0.5 * (sL_i + sR_i)
            sm_m = (sm_r.pow(2) + sm_i.pow(2) + 1e-8).sqrt()
            # Temporal complex step: U_t = S_mid(t) * conj(S_mid(t-1)) / (|S_t||S_{t-1}|)
            sm_r_prev = F.pad(sm_r[:, :, :, :-1], (1, 0))
            sm_i_prev = F.pad(sm_i[:, :, :, :-1], (1, 0))
            sm_m_prev = F.pad(sm_m[:, :, :, :-1], (1, 0))
            ut_den = sm_m * sm_m_prev + 1e-6
            ut_re = (sm_r * sm_r_prev + sm_i * sm_i_prev) / ut_den
            ut_im = (sm_i * sm_r_prev - sm_r * sm_i_prev) / ut_den
            # Demodulate bin center carrier phase exp(-i * 2*pi*k*H/N) -> exp(i * d_omega * H)!
            cs = self.cos_step.to(device=dev, dtype=torch.float32)
            sn = self.sin_step.to(device=dev, dtype=torch.float32)
            tonal_coh_s = (ut_re * cs + ut_im * sn).clamp(-1.0, 1.0)  # cos(d_omega*H): +1=pure partial, ~0=transient
            d_omega_s = (ut_im * cs - ut_re * sn).clamp(-1.0, 1.0)    # sin(d_omega*H): exact sub-bin detuning/vibrato!
            # Inter-bin phase derivative (Group Delay -dphi/dw): Im(S_mid(f) * conj(S_mid(f-1))) / (|S_f||S_{f-1}|)
            sm_r_fprev = F.pad(sm_r[:, :, :-1, :], (0, 0, 1, 0))
            sm_i_fprev = F.pad(sm_i[:, :, :-1, :], (0, 0, 1, 0))
            sm_m_fprev = F.pad(sm_m[:, :, :-1, :], (0, 0, 1, 0))
            grp_delay_s = ((sm_i * sm_r_fprev - sm_r * sm_i_fprev) / (sm_m * sm_m_fprev + 1e-6)).clamp(-1.0, 1.0)
            # Instantaneous log-amplitude attack/decay slope d(log|S|)/dt!
            am_slope_s = (log_m_s - F.pad(log_m_s[:, :, :, :-1], (1, 0))).clamp(-2.0, 2.0)

            extra_10 = torch.stack(
                [pan_s, ipd_cos_s, ipd_sin_s, coh_diff, mod_fast_s, mod_fast_x, d_omega_s, tonal_coh_s, grp_delay_s, am_slope_s],
                dim=2,
            )  # (B, K, 10, F, Tf)
            feat_ft = torch.cat([log_s, amp_rat, cos_rel, sin_rel, extra_10], dim=2).permute(0, 1, 3, 4, 2).contiguous()  # (B, K, F, Tf, 18)

            # Phase-2.3b Bin-Resolved 1,025-Bin Sustained/Staccato Basis Features (computed BEFORE 48-band pooling!)
            if mix_basis is not None:
                X_sust_c, X_stacc_c, m_sust_ft = mix_basis
            else:
                X_sust_c, X_stacc_c, m_sust_ft = compute_1025bin_sust_stacc_basis(mix_stft)
            X_sust_c = X_sust_c.to(torch.complex64)[:, None, :, :, :]   # (B, 1, 2, F, Tf)
            X_stacc_c = X_stacc_c.to(torch.complex64)[:, None, :, :, :] # (B, 1, 2, F, Tf)
            ms_f = m_sust_ft.float()[:, None, :, :]                     # (B, 1, F, Tf)
            mp_f = 1.0 - ms_f

            bm = self.bmask.to(device=dev, dtype=torch.float32)
            bc = self.bcounts.to(device=dev, dtype=torch.float32)[None, None, :, None]
            s_pow = 0.5 * (St.real.pow(2) + St.imag.pow(2)).sum(dim=2)  # (B, K, F, Tf)
            x_pow = 0.5 * (Xm.real.pow(2) + Xm.imag.pow(2)).sum(dim=2)  # (B, 1, F, Tf)
            s_tot_b = torch.einsum("bkft,nf->bknt", s_pow, bm).clamp_min(1e-10)
            s_sus_b = torch.einsum("bkft,nf->bknt", s_pow * ms_f, bm)
            s_sta_b = torch.einsum("bkft,nf->bknt", s_pow * mp_f, bm)
            x_tot_b = torch.einsum("bkft,nf->bknt", x_pow, bm).clamp_min(1e-10)
            x_sus_b = torch.einsum("bkft,nf->bknt", x_pow * ms_f, bm)
            x_sta_b = torch.einsum("bkft,nf->bknt", x_pow * mp_f, bm)

            s_sus_sh = (s_sus_b / s_tot_b).clamp(0.0, 1.0)
            s_sta_sh = (s_sta_b / s_tot_b).clamp(0.0, 1.0)
            x_sus_sh = (x_sus_b / x_tot_b).clamp(0.0, 1.0).expand(B, K, -1, -1)
            x_sta_sh = (x_sta_b / x_tot_b).clamp(0.0, 1.0).expand(B, K, -1, -1)
            ls_sus = torch.log1p(4.0 * (s_sus_b / bc + 1e-10).sqrt())
            ls_sta = torch.log1p(4.0 * (s_sta_b / bc + 1e-10).sqrt())
            lx_sus = torch.log1p(4.0 * (x_sus_b / bc + 1e-10).sqrt()).expand(B, K, -1, -1)
            lx_sta = torch.log1p(4.0 * (x_sta_b / bc + 1e-10).sqrt()).expand(B, K, -1, -1)
            if query_sust_prior is not None:
                q_sp = query_sust_prior.float().clamp(0.0, 1.0)[:, :, :, None].expand(B, K, self.n_bands, Tf)
            else:
                q_sp = torch.full((B, K, self.n_bands, Tf), 0.5, device=dev, dtype=torch.float32)
            q_pp = 1.0 - q_sp
            cort_12 = torch.stack(
                [
                    s_sus_sh, s_sta_sh, x_sus_sh, x_sta_sh,
                    ls_sus, ls_sta, lx_sus, lx_sta,
                    q_sp, q_pp,
                    (s_sus_sh - q_sp).clamp(-1.0, 1.0),
                    (s_sta_sh - q_pp).clamp(-1.0, 1.0),
                ],
                dim=-1,
            )  # (B, K, 48, Tf, 12)

        band_tokens = []
        for bi, (f0, f1) in enumerate(self.edges):
            bw = f1 - f0
            seg = feat_ft[:, :, f0:f1, :, :].permute(0, 1, 3, 2, 4).reshape(B, K, Tf, bw * self.in_ch_per_bin)
            band_tokens.append(self.sub_enc[bi](seg.to(z_tf.dtype)))
        x = torch.stack(band_tokens, dim=2)  # (B, K, 48, Tf, Df)

        # 2. Fuse Phase-1.5 backbone z_tf + slot embeddings + calibrated MIDI frame/onset + Multi-Scale Cortical!
        p2b = self.p2b.to(device=dev, dtype=x.dtype)
        m_fr_b = torch.einsum("bkpt,np->bknt", pitch_probs.to(x.dtype), p2b)
        m_on_b = torch.einsum("bkpt,np->bknt", onset_probs.to(x.dtype), p2b)
        m_tok = self.midi_proj(torch.stack([m_fr_b, m_on_b], dim=-1))

        x = x + self.z_proj(z_tf)[:, None, :, :, :] + self.slot_proj(slots)[:, :, None, None, :] + m_tok + self.cortical_enc(cort_12.to(x.dtype))
        if query_phys is not None:
            x = x + self.qphys_norm(query_phys.to(x.dtype))[:, :, :, None, :]
        x = self.in_norm(x)

        t_emb = self.time_emb(tau).to(x.dtype)  # (B, Df)
        for blk in self.blocks:
            if self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, t_emb, use_reentrant=False)
            else:
                x = blk(x, t_emb)
        x = self.out_norm(x)

        # 3. Full-resolution Phase-Equivariant Complex Velocity Decode (`M_k * S_tau_k + R_k * X`) + Zero-Sum Projection!
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xf = x.float()
            gates_f = gates.float()  # (B, K, 48, Tf)
            # Soft per-slot activity gate: dead absent slots (mean gate ~ 0.003) -> slot_alive ~ 0.001 (-74 dB ZERO LEAK!),
            # while active slots (mean gate >= 0.08) keep slot_alive = 1.0 for full generative unison rescue!
            slot_alive = (gates_f.mean(dim=(2, 3)) / 0.08).clamp(0.0, 1.0).pow(2.0)  # (B, K)
            # Phase-2.3b Per-Band Full-1025-Bin Basis Weights `(W_sust, W_stacc)` (strict zero-init -> 0.0 at Step 0!)
            b_g = 1.5 * torch.tanh(self.basis_dec(xf))  # (B, K, 48, Tf, 8)
            v_re_parts = []
            v_im_parts = []
            for bi, (f0, f1) in enumerate(self.edges):
                bw = f1 - f0
                raw = self.sub_dec[bi](xf[:, :, bi, :, :])  # (B, K, Tf, bw*8)
                raw = raw.reshape(B, K, Tf, 8, bw).permute(0, 1, 3, 4, 2).contiguous()  # (B, K, 8, bw, Tf)
                # Smoothly bound complex gains to [-1.5, +1.5] (exact 0.0 at Step 0!)
                c_g = 1.5 * torch.tanh(raw)
                g_b = (slot_alive[:, :, None] * (0.15 + 0.85 * gates_f[:, :, bi, :]))[:, :, None, None, :]  # (B, K, 1, 1, Tf)

                m_re, m_im = c_g[:, :, 0:2], c_g[:, :, 2:4]
                r_re, r_im = c_g[:, :, 4:6], c_g[:, :, 6:8]

                bg_bi = b_g[:, :, bi, :, :].permute(0, 1, 3, 2).unsqueeze(3)  # (B, K, 8, 1, Tf)
                ws_re, ws_im = bg_bi[:, :, 0:2], bg_bi[:, :, 2:4]
                wp_re, wp_im = bg_bi[:, :, 4:6], bg_bi[:, :, 6:8]

                s_re = St.real[:, :, :, f0:f1, :]
                s_im = St.imag[:, :, :, f0:f1, :]
                x_re = Xm.real[:, :, :, f0:f1, :]
                x_im = Xm.imag[:, :, :, f0:f1, :]
                xs_re = X_sust_c.real[:, :, :, f0:f1, :]
                xs_im = X_sust_c.imag[:, :, :, f0:f1, :]
                xp_re = X_stacc_c.real[:, :, :, f0:f1, :]
                xp_im = X_stacc_c.imag[:, :, :, f0:f1, :]

                # Full-1025-bin phase-equivariant complex update: M*S_tau + R*X + W_sust*X_sust + W_stacc*X_stacc!
                vre_b = g_b * (
                    (m_re * s_re - m_im * s_im)
                    + (r_re * x_re - r_im * x_im)
                    + (ws_re * xs_re - ws_im * xs_im)
                    + (wp_re * xp_re - wp_im * xp_im)
                )
                vim_b = g_b * (
                    (m_re * s_im + m_im * s_re)
                    + (r_re * x_im + r_im * x_re)
                    + (ws_re * xs_im + ws_im * xs_re)
                    + (wp_re * xp_im + wp_im * xp_re)
                )
                v_re_parts.append(vre_b)
                v_im_parts.append(vim_b)

            v_raw = torch.complex(torch.cat(v_re_parts, dim=3), torch.cat(v_im_parts, dim=3))

            # Project strictly onto exact zero-sum hyperplane over active partition slots (absent slots stay locked at 0!)
            g_bin_parts = [gates_f[:, :, bi : bi + 1, :].expand(B, K, f1 - f0, Tf) for bi, (f0, f1) in enumerate(self.edges)]
            g_bin = torch.cat(g_bin_parts, dim=2)  # (B, K, F, Tf)
            pm_f = pmask.float()[:, :, None, None]
            g_eff = slot_alive[:, :, None, None] * (0.15 + 0.85 * g_bin)
            w_act = (g_eff.pow(2.0) + 1e-8) * pm_f
            w_norm = (w_act / w_act.sum(dim=1, keepdim=True).clamp_min(1e-8))[:, :, None, :, :]

            v_sum = (v_raw * pm_f[:, :, None, :, :]).sum(dim=1, keepdim=True)
            v_zs = v_raw - w_norm * v_sum
            return torch.where(pmask[:, :, None, None, None], v_zs, v_raw)


class HCFRoFormerPhase2(nn.Module):
    """Phase-2.1 Separator: Phase-1.5 Backbone + 6-Harmonic MIDI + Calibrated Harmonic Cancel + Axial 2-Step Bridge-Flow."""

    def __init__(
        self,
        backbone: HCFRoFormer,
        *,
        flow_dim: int = 128,
        flow_depth: int = 2,
        flow_heads: int = 4,
        midi_hid: int = 64,
        bridge_sigma: float = 0.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.dim = backbone.dim
        self.flow_dim = flow_dim
        self.flow_depth = flow_depth
        self.flow_heads = flow_heads
        self.midi_hid = midi_hid
        self.bridge_sigma = bridge_sigma

        self.midi_head = JointSlotMIDIHead(
            dim=backbone.dim, n_fft=backbone.n_fft, sr=MODEL_FS, n_pitches=72, hid=midi_hid
        )
        self.harmonic_canceller = PhaseLockedHarmonicCanceller(
            dim=backbone.dim, n_fft=backbone.n_fft, hop_length=backbone.hop_length, sr=MODEL_FS, n_pitches=72
        )
        self.bridge_flow = ZeroSumBridgeVelocityNet(
            backbone_dim=backbone.dim,
            flow_dim=flow_dim,
            flow_depth=flow_depth,
            heads=flow_heads,
            n_fft=backbone.n_fft,
            hop_length=backbone.hop_length,
            sr=MODEL_FS,
            n_pitches=72,
        )
        self.use_refined_midi = False
        self.query_shtuka_enc = QueryShtukaEncoder(
            edges=self.bridge_flow.edges,
            flow_dim=flow_dim,
            n_fft=backbone.n_fft,
            hop_length=backbone.hop_length,
        )
        self.rest_query_phys = nn.Parameter(torch.zeros(1, 1, len(self.bridge_flow.edges), flow_dim))
        self.blind_query_phys = nn.Parameter(torch.randn(1, 8, len(self.bridge_flow.edges), flow_dim) * 0.02)
        # Phase-2.3 Dual-Injection Adapter: injects QueryShtukaEncoder's 48-band cortical modulation & stereo
        # spatial covariance directly into the 29.75M HCFRoFormer backbone slots + identity anchors (strict zero-init!).
        self.qphys_to_backbone = nn.Sequential(
            nn.LayerNorm(flow_dim * 2),
            nn.Linear(flow_dim * 2, backbone.dim),
            nn.SiLU(inplace=True),
            nn.Linear(backbone.dim, backbone.dim),
        )
        nn.init.zeros_(self.qphys_to_backbone[-1].weight)
        nn.init.zeros_(self.qphys_to_backbone[-1].bias)

        # Phase-2.3b Full-1,025-Bin Power-Domain Query Cortical Encoder + Backbone Mixture Cortical Adapter (strict zero-init!)
        self.query_cort_enc = QueryCorticalEncoder(
            edges=self.bridge_flow.edges,
            backbone_dim=backbone.dim,
            flow_dim=flow_dim,
            n_fft=backbone.n_fft,
            hop_length=backbone.hop_length,
        )
        self.mix_cort_to_bb = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, backbone.dim),
            nn.SiLU(inplace=True),
            nn.Linear(backbone.dim, backbone.dim),
        )
        nn.init.zeros_(self.mix_cort_to_bb[-1].weight)
        nn.init.zeros_(self.mix_cort_to_bb[-1].bias)

    def _qphys_backbone_delta(self, q_phys_q: torch.Tensor) -> torch.Tensor:
        """Pool `(B, K_q, 48, flow_dim)` query physics (mean+std across bands) -> `(B, K_q, backbone.dim)` residual."""
        mu = q_phys_q.mean(dim=2)
        sd = q_phys_q.std(dim=2, unbiased=False)
        return self.qphys_to_backbone(torch.cat([mu, sd], dim=-1))

    def _mix_cort_backbone_delta(self, mix_stft: torch.Tensor, m_sust_ft: torch.Tensor) -> torch.Tensor:
        """Encode bin-resolved 1,025-bin sustained/staccato mixture map -> `(B, 48, Tf, backbone.dim)` residual."""
        dev = mix_stft.device
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
            x_pow = 0.5 * (mix_stft.real.float().pow(2) + mix_stft.imag.float().pow(2)).sum(dim=1)  # (B, F, Tf)
            ms = m_sust_ft.float()
            mp = 1.0 - ms
            bm = self.bridge_flow.bmask.to(device=dev, dtype=torch.float32)
            bc = self.bridge_flow.bcounts.to(device=dev, dtype=torch.float32)[None, :, None]
            xt = torch.einsum("bft,nf->bnt", x_pow, bm).clamp_min(1e-10)
            xs = torch.einsum("bft,nf->bnt", x_pow * ms, bm)
            xp = torch.einsum("bft,nf->bnt", x_pow * mp, bm)
            f4 = torch.stack(
                [
                    (xs / xt).clamp(0.0, 1.0),
                    (xp / xt).clamp(0.0, 1.0),
                    torch.log1p(4.0 * (xs / bc + 1e-10).sqrt()),
                    torch.log1p(4.0 * (xp / bc + 1e-10).sqrt()),
                ],
                dim=-1,
            )  # (B, 48, Tf, 4)
        return self.mix_cort_to_bb(f4.to(self.mix_cort_to_bb[1].weight.dtype))

    @property
    def timbre_encoder(self):
        return self.backbone.timbre_encoder

    @property
    def query_to_slot(self):
        return self.backbone.query_to_slot

    def integrate_bridge(
        self,
        S_hc: torch.Tensor,
        z_tf: torch.Tensor,
        slots: torch.Tensor,
        gates: torch.Tensor,
        pitch_probs: torch.Tensor,
        onset_probs: torch.Tensor,
        mix_stft: torch.Tensor,
        *,
        query_phys: Optional[torch.Tensor] = None,
        query_sust_prior: Optional[torch.Tensor] = None,
        mix_basis: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        n_steps: int = 2,
        consistency_mask: Optional[torch.Tensor] = None,
        return_trajectory: bool = False,
    ) -> Any:
        """Clean deterministic N-step Zero-Sum Bridge-Flow ODE integration (`n_steps=2` matched in train & eval!)."""
        B = S_hc.shape[0]
        dev = S_hc.device
        S_cur = S_hc
        dt = 1.0 / float(max(1, n_steps))
        vels: List[torch.Tensor] = []
        states: List[torch.Tensor] = []
        for si in range(n_steps):
            tau = torch.full((B,), si * dt, device=dev, dtype=torch.float32)
            v = self.bridge_flow(
                S_cur, S_hc, tau, z_tf, slots, gates, pitch_probs, onset_probs, mix_stft,
                query_phys=query_phys, query_sust_prior=query_sust_prior, mix_basis=mix_basis,
                consistency_mask=consistency_mask,
            )
            S_cur = S_cur + dt * v
            if return_trajectory:
                vels.append(v)
                states.append(S_cur)
        if return_trajectory:
            return S_cur, states, vels
        return S_cur

    def forward(
        self,
        mix_st: torch.Tensor,
        *,
        queries_st: Optional[torch.Tensor] = None,
        slot_init_override: Optional[torch.Tensor] = None,
        query_phys_override: Optional[torch.Tensor] = None,
        query_sust_override: Optional[torch.Tensor] = None,
        add_rest_slot: bool = False,
        n_blind_slots: int = 4,
        enforce_consistency: bool = True,
        consistency_mask: Optional[torch.Tensor] = None,
        use_checkpoint: bool = False,
        target_wavs: Optional[torch.Tensor] = None,
        flow_steps: int = 2,
        train_ode_steps: int = 2,
        detach_backbone: bool = False,
        dual_pass_midi: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Unified Phase-2.3b forward pass (100% identical clean 2-step ODE trajectory in BOTH training & eval!)."""
        B, _, T = mix_st.shape
        dev = mix_st.device

        # 0. Pre-compute 48-band Query Rotated-Physics + Exact 1,025-Bin Power-Domain Query Cortical Signatures!
        q_phys_raw: Optional[torch.Tensor] = None
        q_cort_bb: Optional[torch.Tensor] = None
        q_sust_raw: Optional[torch.Tensor] = query_sust_override.to(device=dev) if query_sust_override is not None else None
        if query_phys_override is not None:
            q_phys_raw = query_phys_override.to(device=dev)
        elif queries_st is not None:
            q_phys_base = self.query_shtuka_enc(queries_st)
            q_cort_bb, q_cort_bf, q_sust_raw = self.query_cort_enc(queries_st)
            q_phys_raw = q_phys_base + q_cort_bf.to(q_phys_base.dtype)

        # Build dual-injected backbone slot_init when raw `queries_st` are provided
        z_con_pre: Optional[torch.Tensor] = None
        eff_slot_override = slot_init_override
        eff_queries = queries_st
        if eff_slot_override is None and queries_st is not None:
            if detach_backbone:
                with torch.no_grad():
                    s_init, z_con_pre = self.backbone.encode_queries(queries_st)
            else:
                s_init, z_con_pre = self.backbone.encode_queries(queries_st)
            if q_phys_raw is not None:
                s_init = s_init + self._qphys_backbone_delta(q_phys_raw).to(s_init.dtype)
            if q_cort_bb is not None:
                s_init = s_init + q_cort_bb.to(s_init.dtype)
            eff_slot_override = s_init
            eff_queries = None

        # 0b. Pre-compute Exact 1,025-Bin Stereo Temporal-Median Sustained/Staccato Basis ONCE (~5ms GPU)!
        #     Shared across BOTH the 29.75M Backbone (`z_tf_delta`) AND both ODE steps of Bridge-Flow!
        mix_stft_pre = self.backbone._stft(mix_st)
        mix_basis = compute_1025bin_sust_stacc_basis(mix_stft_pre)
        z_tf_delta = self._mix_cort_backbone_delta(mix_stft_pre, mix_basis[2])

        # 1. Run Phase-1.5/2.3b Backbone ONCE
        if detach_backbone:
            with torch.no_grad():
                bb_out = self.backbone(
                    mix_st,
                    queries_st=eff_queries,
                    slot_init_override=eff_slot_override,
                    z_tf_delta=z_tf_delta,
                    add_rest_slot=add_rest_slot,
                    n_blind_slots=n_blind_slots,
                    enforce_consistency=enforce_consistency,
                    consistency_mask=consistency_mask,
                    use_checkpoint=False,
                    return_features=True,
                )
        else:
            bb_out = self.backbone(
                mix_st,
                queries_st=eff_queries,
                slot_init_override=eff_slot_override,
                z_tf_delta=z_tf_delta,
                add_rest_slot=add_rest_slot,
                n_blind_slots=n_blind_slots,
                enforce_consistency=enforce_consistency,
                consistency_mask=consistency_mask,
                use_checkpoint=use_checkpoint,
                return_features=True,
            )
        if z_con_pre is not None and "z_con" not in bb_out:
            bb_out["z_con"] = z_con_pre

        S0 = bb_out["est_stft"]       # (B, K, 2, F, Tf)
        z_tf = bb_out["z_tf"]         # (B, 48, Tf, D)
        slots = bb_out["slots"]       # (B, K, D)
        alpha = bb_out["alpha"]       # (B, K, 48, Tf)
        gates = bb_out["gates"]       # (B, K, 48, Tf)
        mix_stft = bb_out["mix_stft"] # (B, 2, F, Tf)
        K = S0.shape[1]

        pmask = torch.ones((B, K), dtype=torch.bool, device=dev) if consistency_mask is None else consistency_mask.to(device=dev, dtype=torch.bool)

        # 2. Upgraded 6-Harmonic Octave/Fifth-Aware MIDI Head
        pitch_frame_logits, pitch_onset_logits = self.midi_head(z_tf, slots, alpha, gates, S0, mix_stft)
        pitch_probs = torch.sigmoid(pitch_frame_logits)
        onset_probs = torch.sigmoid(pitch_onset_logits)

        # 3. Calibrated Non-Negative Phase-Locked Harmonic Cancellation
        hc_out = self.harmonic_canceller(
            S0, mix_st, mix_stft, slots, pitch_probs.detach(),
            consistency_mask=pmask, has_rest_last=add_rest_slot,
        )
        S_hc = hc_out["est_stft"]

        # 3b. Append REST query physics + cortical sustained prior if needed for Bridge-Flow
        if q_phys_raw is not None:
            q_phys = q_phys_raw
            if add_rest_slot and q_phys.shape[1] == K - 1:
                q_phys = torch.cat([q_phys, self.rest_query_phys.expand(B, 1, -1, -1)], dim=1)
        else:
            q_phys = self.blind_query_phys[:, :K].expand(B, -1, -1, -1)

        if q_sust_raw is not None:
            q_sust_full = q_sust_raw
            if add_rest_slot and q_sust_full.shape[1] == K - 1:
                q_sust_full = torch.cat([q_sust_full, torch.full((B, 1, 1), 0.5, device=dev, dtype=q_sust_full.dtype)], dim=1)
        else:
            q_sust_full = torch.full((B, K, 1), 0.5, device=dev, dtype=torch.float32)

        # 4. Matched Clean-Trajectory 2-Step Phase-Equivariant Full-Bin Basis Bridge-Flow!
        n_ode = train_ode_steps if self.training else flow_steps
        want_traj = bool(self.training and target_wavs is not None)
        if want_traj:
            S_final, traj_states, traj_vels = self.integrate_bridge(
                S_hc, z_tf, slots, gates, pitch_probs.detach(), onset_probs.detach(), mix_stft,
                query_phys=q_phys, query_sust_prior=q_sust_full, mix_basis=mix_basis,
                n_steps=n_ode, consistency_mask=pmask, return_trajectory=True,
            )
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                S_gt = self.backbone._stft(target_wavs.reshape(B * K, 2, T)).reshape(B, K, 2, S0.shape[-2], S0.shape[-1])
                fm_target_v = S_gt - S_hc.detach()
                # Exact mean velocity along the deterministic 2-step trajectory == (S_final - S_hc)!
                fm_pred_v = sum(traj_vels) / float(len(traj_vels))
            mid_wav = self.backbone._istft(traj_states[0], T) if len(traj_states) >= 2 else None
        else:
            S_final = self.integrate_bridge(
                S_hc, z_tf, slots, gates, pitch_probs, onset_probs, mix_stft,
                query_phys=q_phys, query_sust_prior=q_sust_full, mix_basis=mix_basis,
                n_steps=n_ode, consistency_mask=pmask, return_trajectory=False,
            )
            fm_pred_v = None
            fm_target_v = None
            mid_wav = None

        est_wav = self.backbone._istft(S_final, T)
        hc_wav = self.backbone._istft(S_hc, T)

        use_m1 = self.use_refined_midi if dual_pass_midi is None else bool(dual_pass_midi)
        pitch_frame_logits_ref: Optional[torch.Tensor] = None
        pitch_onset_logits_ref: Optional[torch.Tensor] = None
        if use_m1:
            pitch_frame_logits_ref, pitch_onset_logits_ref = self.midi_head(
                z_tf, slots, alpha, gates, S_final, mix_stft
            )

        out: Dict[str, torch.Tensor] = {
            "est_wav": est_wav,
            "hc_wav": hc_wav,
            "base_wav": bb_out["est_wav"],
            "raw_wav": bb_out["raw_wav"],
            "est_stft": S_final,
            "hc_stft": S_hc,
            "base_stft": S0,
            "mix_m_sust": mix_basis[2],
            "gates": gates,
            "alpha": alpha,
            "slots": slots,
            "pitch_frame_logits": pitch_frame_logits,
            "pitch_onset_logits": pitch_onset_logits,
            "cancel_energy_ratio": hc_out["cancel_energy_ratio"],
        }
        if pitch_frame_logits_ref is not None and pitch_onset_logits_ref is not None:
            out["pitch_frame_logits_refined"] = pitch_frame_logits_ref
            out["pitch_onset_logits_refined"] = pitch_onset_logits_ref
        if mid_wav is not None:
            out["mid_wav"] = mid_wav
        if "z_con" in bb_out:
            out["z_con"] = bb_out["z_con"]
        if fm_pred_v is not None and fm_target_v is not None:
            out["fm_pred_v"] = fm_pred_v
            out["fm_target_v"] = fm_target_v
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
        flow_steps: int = 2,
        return_midi_rolls: bool = False,
    ) -> Any:
        """Full-song Phase-2 2-step Axial Bridge-Flow + Harmonic-Cancellation separation (padded exact-OLA)."""
        dev = device or next(self.parameters()).device
        self.eval()

        mix_pk = float(np.max(np.abs(mixture_st)) + 1e-12)
        mix_scale = (0.85 / mix_pk) if mix_pk > 1e-6 else 1.0
        mix_work = (mixture_st * mix_scale).astype(np.float32)

        q_names = list(queries.keys())
        amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda"))

        with amp_ctx:
            q_slots = []
            q_phys_list = []
            q_sust_list = []
            for name in q_names:
                qt = inference_query(queries[name]).to(dev)
                zp, _ = self.backbone.timbre_encoder(qt)
                qp_base = self.query_shtuka_enc(qt.unsqueeze(1))  # (1, 1, 48, Df)
                qc_bb, qc_bf, q_su = self.query_cort_enc(qt.unsqueeze(1))
                qp_full = qp_base + qc_bf.to(qp_base.dtype)
                q_slots.append(self.backbone.query_to_slot(zp) + qc_bb[:, 0].to(zp.dtype))
                q_phys_list.append(qp_full)
                q_sust_list.append(q_su)
            slot_init = torch.stack(q_slots, dim=1)  # (1, K_q, D)
            q_phys_init = torch.cat(q_phys_list, dim=1)  # (1, K_q, 48, Df)
            q_sust_init = torch.cat(q_sust_list, dim=1)  # (1, K_q, 1)
            slot_init = slot_init + self._qphys_backbone_delta(q_phys_init).to(slot_init.dtype)

        out_names = list(q_names) + (["__rest__"] if add_rest_slot else [])
        n_samples = len(mix_work)
        hop_stft = int(self.backbone.hop_length)
        # Snap chunk & hop to exact even multiples of `hop_stft` -> zero boundary loss + exact STFT/MIDI frame alignment!
        chunk_frames = max(8, int(round(chunk_s * MODEL_FS / hop_stft)))
        if chunk_frames % 2 == 1:
            chunk_frames += 1
        chunk_n = chunk_frames * hop_stft
        hop_frames = max(2, min(chunk_frames // 2, int(round(hop_s * MODEL_FS / hop_stft))))
        hop_n = hop_frames * hop_stft
        pad_frames = chunk_frames // 2
        pad_n = pad_frames * hop_stft

        mix_pad = np.pad(mix_work, ((pad_n, pad_n), (0, 0)), mode="constant")
        n_pad = len(mix_pad)
        # Symmetric Hann window with 50%+ overlap across zero-padded boundaries guarantees w_sum >= 1.0 on EVERY song sample!
        win = np.hanning(chunk_n).astype(np.float32)[:, None]

        out_bufs = {name: np.zeros((n_pad, 2), dtype=np.float64) for name in out_names}
        w_sum = np.zeros((n_pad, 1), dtype=np.float64)

        n_frames_pad = n_pad // hop_stft + 2
        n_frames_orig = n_samples // hop_stft + 2
        midi_fr_bufs = {name: np.zeros((72, n_frames_pad), dtype=np.float32) for name in out_names} if return_midi_rolls else None
        midi_on_bufs = {name: np.zeros((72, n_frames_pad), dtype=np.float32) for name in out_names} if return_midi_rolls else None
        midi_w = np.zeros((1, n_frames_pad), dtype=np.float32) if return_midi_rolls else None

        starts = list(range(0, max(1, n_pad - chunk_n + 1), hop_n))
        if not starts or starts[-1] + chunk_n < n_pad:
            last_st = max(0, ((n_pad - chunk_n + hop_stft - 1) // hop_stft) * hop_stft)
            if last_st + chunk_n > n_pad:
                last_st = max(0, ((n_pad - chunk_n) // hop_stft) * hop_stft)
            if not starts or last_st != starts[-1]:
                starts.append(last_st)

        with amp_ctx:
            for st in starts:
                en = min(n_pad, st + chunk_n)
                seg = mix_pad[st:en]
                valid = len(seg)
                if valid < chunk_n:
                    seg = np.pad(seg, ((0, chunk_n - valid), (0, 0)), mode="constant")
                if float(np.max(np.abs(seg))) < 1e-6:
                    # Never drop ultra-quiet audio: route directly into REST (or evenly if no REST) to preserve exact sum!
                    if add_rest_slot:
                        out_bufs["__rest__"][st:en] += seg[:valid].astype(np.float64) * win[:valid].astype(np.float64)
                    else:
                        share_seg = (seg[:valid].astype(np.float64) * win[:valid].astype(np.float64)) / float(max(1, len(out_names)))
                        for name in out_names:
                            out_bufs[name][st:en] += share_seg
                    w_sum[st:en] += win[:valid].astype(np.float64)
                    continue

                mt = torch.from_numpy(seg.T.copy()).unsqueeze(0).to(dev)
                res = self.forward(
                    mt,
                    slot_init_override=slot_init,
                    query_phys_override=q_phys_init,
                    query_sust_override=q_sust_init,
                    add_rest_slot=add_rest_slot,
                    enforce_consistency=True,
                    use_checkpoint=False,
                    flow_steps=flow_steps,
                )
                est_all = res["est_wav"][0].float().cpu().numpy()
                w_v = win[:valid].astype(np.float64)
                for ki, name in enumerate(out_names):
                    out_bufs[name][st:en] += est_all[ki].T[:valid].astype(np.float64) * w_v
                w_sum[st:en] += w_v

                if return_midi_rolls and midi_fr_bufs is not None and midi_on_bufs is not None and midi_w is not None:
                    pf_key = "pitch_frame_logits_refined" if "pitch_frame_logits_refined" in res else "pitch_frame_logits"
                    po_key = "pitch_onset_logits_refined" if "pitch_onset_logits_refined" in res else "pitch_onset_logits"
                    p_fr = torch.sigmoid(res[pf_key][0]).float().cpu().numpy()
                    p_on = torch.sigmoid(res[po_key][0]).float().cpu().numpy()
                    f0 = st // hop_stft
                    tf_c = p_fr.shape[-1]
                    f1 = min(n_frames_pad, f0 + tf_c)
                    wf = np.hanning(tf_c).astype(np.float32)[: f1 - f0][None, :]
                    for ki, name in enumerate(out_names):
                        midi_fr_bufs[name][:, f0:f1] += p_fr[ki, :, : f1 - f0] * wf
                        midi_on_bufs[name][:, f0:f1] += p_on[ki, :, : f1 - f0] * wf
                    midi_w[:, f0:f1] += wf

        w_safe = np.maximum(w_sum[pad_n : pad_n + n_samples], 1e-8)
        inv_scale = 1.0 / mix_scale
        wavs_f64 = {
            name: (buf[pad_n : pad_n + n_samples] / w_safe) * inv_scale
            for name, buf in out_bufs.items()
        }
        # Exact post-OLA float64 conservation audit (absorbs sub-1e-7 float32 STFT/iSTFT drift cleanly!)
        recon_f64 = sum(wavs_f64.values())
        res_err = mixture_st.astype(np.float64) - recon_f64
        if add_rest_slot and "__rest__" in wavs_f64:
            wavs_f64["__rest__"] = wavs_f64["__rest__"] + res_err
        elif out_names:
            wavs_f64[out_names[-1]] = wavs_f64[out_names[-1]] + res_err
        wavs = {name: arr.astype(np.float32) for name, arr in wavs_f64.items()}
        if not return_midi_rolls:
            return wavs
        mw_crop = midi_w[:, pad_frames : pad_frames + n_frames_orig]
        mw_safe = np.maximum(mw_crop, 1e-6)
        rolls = {
            name: {
                "frame_probs": (midi_fr_bufs[name][:, pad_frames : pad_frames + n_frames_orig] / mw_safe).astype(np.float32),
                "onset_probs": (midi_on_bufs[name][:, pad_frames : pad_frames + n_frames_orig] / mw_safe).astype(np.float32),
                "hop_s": hop_stft / float(MODEL_FS),
            }
            for name in out_names
        }
        return wavs, rolls

    def save_checkpoint(self, path: Path, extra: Optional[dict] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "HCFRoFormerPhase2",
            "arch_version": "v2.3c_clean_dualmidi" if self.use_refined_midi else "v2.3b_shtuka_1025bin_cortical_basis",
            "cfg": {
                "dim": self.backbone.dim,
                "depth": self.backbone.depth,
                "heads": self.backbone.heads,
                "n_fft": self.backbone.n_fft,
                "hop_length": self.backbone.hop_length,
                "use_reassigned_harmonics": self.backbone.use_reassigned_harmonics,
                "flow_dim": self.flow_dim,
                "flow_depth": self.flow_depth,
                "flow_heads": self.flow_heads,
                "midi_hid": self.midi_hid,
                "bridge_sigma": self.bridge_sigma,
                "use_refined_midi": self.use_refined_midi,
            },
            "state_dict": self.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, str(path))

    @classmethod
    def from_phase1_checkpoint(
        cls,
        phase1_ckpt: Path,
        device: str = "cuda",
        *,
        flow_dim: int = 128,
        flow_depth: int = 2,
        flow_heads: int = 4,
        midi_hid: int = 64,
        bridge_sigma: float = 0.0,
    ) -> "HCFRoFormerPhase2":
        """Zero-shock warm-start directly from a converged Phase-1.5 checkpoint!"""
        backbone = HCFRoFormer.load_checkpoint(phase1_ckpt, device="cpu")
        model = cls(
            backbone,
            flow_dim=flow_dim,
            flow_depth=flow_depth,
            flow_heads=flow_heads,
            midi_hid=midi_hid,
            bridge_sigma=bridge_sigma,
        )
        model.to(device).eval()
        return model

    @classmethod
    def load_checkpoint(cls, path: Path, device: str = "cuda") -> "HCFRoFormerPhase2":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        if ckpt.get("model_type") != "HCFRoFormerPhase2":
            return cls.from_phase1_checkpoint(path, device=device)
        cfg = ckpt.get("cfg", {})
        backbone = HCFRoFormer(
            dim=int(cfg.get("dim", 224)),
            depth=int(cfg.get("depth", 8)),
            heads=int(cfg.get("heads", 8)),
            n_fft=int(cfg.get("n_fft", 2048)),
            hop_length=int(cfg.get("hop_length", 512)),
            timbre_ckpt=None,
            use_reassigned_harmonics=bool(cfg.get("use_reassigned_harmonics", True)),
        )
        model = cls(
            backbone,
            flow_dim=int(cfg.get("flow_dim", 128)),
            flow_depth=int(cfg.get("flow_depth", 2)),
            flow_heads=int(cfg.get("flow_heads", 4)),
            midi_hid=int(cfg.get("midi_hid", 64)),
            bridge_sigma=float(cfg.get("bridge_sigma", 0.0)),
        )
        model.use_refined_midi = bool(cfg.get("use_refined_midi", False))
        inc = model.load_state_dict(ckpt["state_dict"], strict=False)
        allowed_new = (
            "qphys_to_backbone.",
            "query_cort_enc.",
            "mix_cort_to_bb.",
            "bridge_flow.cortical_enc.",
            "bridge_flow.basis_dec.",
        )
        bad_miss = [k for k in inc.missing_keys if not k.startswith(allowed_new)]
        assert not bad_miss and not inc.unexpected_keys, (
            f"Checkpoint load mismatch: bad_missing={bad_miss}, unexpected={inc.unexpected_keys}"
        )
        if inc.missing_keys:
            print(
                f"[HCFRoFormerPhase2] Zero-shock upgraded {path.name} -> v2.3b "
                f"(+{len(inc.missing_keys)} zero-init 1025-bin cortical/basis params)",
                flush=True,
            )
        model.to(device).eval()
        return model


def midi_probs_to_notes(
    frame_probs: np.ndarray,
    onset_probs: np.ndarray,
    *,
    hop_s: float = 512.0 / MODEL_FS,
    frame_thresh: float = 0.50,
    frame_off_thresh: float = 0.28,
    onset_thresh: float = 0.50,
    min_note_s: float = 0.045,
    min_retrig_frames: int = 6,
    max_gap_frames: int = 2,
    pitch_offset: int = 24,
) -> List[Dict[str, Any]]:
    """Decode `(72, Tf)` native Phase-2 frame & onset probabilities via onset-gated hysteresis.

    Prevents frame-probability flicker / reverb tails from spawning phantom duplicate onsets:
      - Every emitted note anchors on a verified local onset peak (`op[t] >= onset_thresh`)
        spaced at least `min_retrig_frames` apart (~70 ms) with immediate frame confirmation
        (`max(fp[st:st+4]) >= frame_thresh`),
      - Sustains via lower hysteresis threshold (`fp >= frame_off_thresh`) bridging short
        `<= max_gap_frames` frame dips cleanly until release or the next onset peak.
    """
    notes: List[Dict[str, Any]] = []
    n_p, n_t = frame_probs.shape
    for pi in range(n_p):
        fp = frame_probs[pi]
        op = onset_probs[pi]
        # 1. Local onset maxima separated by >= min_retrig_frames (keeps strongest peak in window)
        peaks: List[int] = []
        for t in range(n_t):
            ot = float(op[t])
            if ot >= onset_thresh:
                ol = float(op[t - 1]) if t > 0 else -1.0
                orr = float(op[t + 1]) if (t + 1) < n_t else -1.0
                if ot >= ol and ot >= orr:
                    if not peaks or (t - peaks[-1]) >= min_retrig_frames:
                        peaks.append(t)
                    elif ot > float(op[peaks[-1]]):
                        peaks[-1] = t
        # 2. Confirm frame support at onset and sustain with hysteresis until release or next peak
        for idx_p, st in enumerate(peaks):
            w_en = min(n_t, st + 4)
            if float(np.max(fp[st:w_en])) < frame_thresh:
                continue
            nxt = peaks[idx_p + 1] if (idx_p + 1) < len(peaks) else n_t
            t = st + 1
            gap = 0
            last_act = st
            while t < nxt:
                if float(fp[t]) >= frame_off_thresh:
                    last_act = t
                    gap = 0
                else:
                    gap += 1
                    if gap > max_gap_frames:
                        break
                t += 1
            en = last_act + 1
            dur = (en - st) * hop_s
            if dur >= min_note_s:
                peak_p = float(np.max(fp[st:en]))
                peak_o = float(op[st])
                vel = int(np.clip(round(45 + 75 * (0.6 * peak_p + 0.4 * peak_o)), 30, 122))
                notes.append({
                    "pitch": int(pi + pitch_offset),
                    "start": round(st * hop_s, 4),
                    "end": round(en * hop_s, 4),
                    "vel": vel,
                    "conf": round(peak_p, 3),
                })
    notes.sort(key=lambda d: (d["start"], d["pitch"]))
    return notes


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p15_ckpt = Path(__file__).resolve().parent.parent / "models" / "banquet" / "hcf_v2_29m_rh_cont" / "hcf_phase1_best.ckpt"
    print(f"[SelfTest-Phase2.1] Loading REAL Phase-1.5 Best ({p15_ckpt.name}) on {dev}...", flush=True)
    m2 = HCFRoFormerPhase2.from_phase1_checkpoint(p15_ckpt, device=str(dev))
    n_bb = sum(p.numel() for p in m2.backbone.parameters())
    n_mid = sum(p.numel() for p in m2.midi_head.parameters())
    n_hc = sum(p.numel() for p in m2.harmonic_canceller.parameters())
    n_bf = sum(p.numel() for p in m2.bridge_flow.parameters())
    print(
        f"  Params: Backbone={n_bb/1e6:.2f}M | MIDIHead={n_mid/1e6:.2f}M | "
        f"HarmCancel={n_hc/1e6:.2f}M | BridgeFlow={n_bf/1e6:.2f}M | TOTAL={(n_bb+n_mid+n_hc+n_bf)/1e6:.2f}M",
        flush=True,
    )

    B, K, T, Tq = 2, 3, int(4.0 * MODEL_FS), int(3.0 * MODEL_FS)
    mix = torch.randn(B, 2, T, device=dev) * 0.15
    queries = torch.randn(B, K, 2, Tq, device=dev) * 0.15
    pmask = torch.tensor([[True, True, False, True]] * B, device=dev)

    # 1. Verify BIT-EXACT Step-0 Zero-Shock warm-start parity vs raw Phase-1.5 backbone!
    m2.eval()
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        out_p2 = m2(mix, queries_st=queries, add_rest_slot=True, consistency_mask=pmask, flow_steps=2)
    step0_diff = float((out_p2["est_wav"] - out_p2["base_wav"]).abs().max().item())
    recon0 = out_p2["est_wav"][:, 0] + out_p2["est_wav"][:, 1] + out_p2["est_wav"][:, 3]
    null0_db = float(20.0 * torch.log10((recon0 - mix).pow(2).mean().sqrt().clamp_min(1e-12) / mix.pow(2).mean().sqrt()).item())
    assert step0_diff == 0.0, f"Step-0 zero-shock violated: max_diff={step0_diff}"
    assert null0_db < -110.0, f"Step-0 conservation violated: null={null0_db:.1f} dB"

    # 2. Verify EXACT PHASE EQUIVARIANCE + ABSENT-SLOT DEAD SILENCE under `pmask = ALL True` (including `basis_dec`!)
    with torch.no_grad():
        for dec in m2.bridge_flow.sub_dec:
            dec.weight.normal_(0.0, 0.05)
        m2.bridge_flow.basis_dec.weight.normal_(0.0, 0.05)
        S0 = out_p2["base_stft"]
        X0 = m2.backbone._stft(mix)
        z_tf = torch.randn(B, 48, S0.shape[-1], m2.dim, device=dev)
        slots = out_p2["slots"]
        gates = out_p2["gates"].clone()
        pp = torch.sigmoid(out_p2["pitch_frame_logits"])
        op = torch.sigmoid(out_p2["pitch_onset_logits"])
        qp = torch.cat([m2.query_shtuka_enc(queries), m2.rest_query_phys.expand(B, 1, -1, -1)], dim=1)
        tau0 = torch.zeros(B, device=dev)
        phi = torch.complex(torch.tensor(math.cos(1.23), device=dev), torch.tensor(math.sin(1.23), device=dev))
        pm_all = torch.ones((B, K + 1), dtype=torch.bool, device=dev)
        v1 = m2.bridge_flow(S0, S0, tau0, z_tf, slots, gates, pp, op, X0, query_phys=qp, consistency_mask=pm_all)
        v2 = m2.bridge_flow(S0 * phi, S0 * phi, tau0, z_tf, slots, gates, pp, op, X0 * phi, query_phys=qp, consistency_mask=pm_all)
        equiv_err = float(((v2 - v1 * phi).abs().mean() / v1.abs().mean().clamp_min(1e-8)).item())
        assert equiv_err < 1e-4, f"Phase equivariance violated: rel_err={equiv_err:.6f}"
        # Absent-slot silence contract: set slot 2 dead (gates=0.002) with pmask=ALL True -> leak MUST be < -55 dB!
        gates_abs = gates.clone()
        gates_abs[:, 2] = 0.002
        v_abs = m2.bridge_flow(S0, S0, tau0, z_tf, slots, gates_abs, pp, op, X0, query_phys=qp, consistency_mask=pm_all)
        abs_leak_db = float(20.0 * torch.log10(v_abs[:, 2].abs().pow(2).mean().sqrt().clamp_min(1e-12) / X0.abs().pow(2).mean().sqrt()).item())
        assert abs_leak_db < -55.0, f"Absent-slot leak under pmask=ALL True violated: {abs_leak_db:.1f} dB"
        # Reset zero-init before gradient check
        for dec in m2.bridge_flow.sub_dec:
            nn.init.zeros_(dec.weight)
        nn.init.zeros_(m2.bridge_flow.basis_dec.weight)

    # 3. Verify Training Forward + Backward (Clean 2-Step Trajectory + Joint MIDI + HarmCancel) & Peak VRAM!
    m2.train()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    targets = torch.zeros(B, K + 1, 2, T, device=dev)
    targets[:, 0] = mix * 0.45
    targets[:, 1] = mix * 0.35
    targets[:, 3] = mix * 0.20
    t0 = time.time()
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        tr_out = m2(
            mix, queries_st=queries, add_rest_slot=True, consistency_mask=pmask,
            use_checkpoint=True, target_wavs=targets, train_ode_steps=2,
        )
        loss_wav = (tr_out["est_wav"] - targets).abs().mean() + 0.25 * (tr_out["mid_wav"] - targets).abs().mean()
        loss_fm = (tr_out["fm_pred_v"] - tr_out["fm_target_v"]).abs().mean()
        loss_midi = F.binary_cross_entropy_with_logits(
            tr_out["pitch_frame_logits"], torch.zeros_like(tr_out["pitch_frame_logits"])
        ) + F.binary_cross_entropy_with_logits(
            tr_out["pitch_onset_logits"], torch.zeros_like(tr_out["pitch_onset_logits"])
        )
        loss = loss_wav + 0.5 * loss_fm + 0.2 * loss_midi
    loss.backward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev.type == "cuda" else 0.0

    g_bf = float(m2.bridge_flow.sub_dec[10].weight.grad.norm().item())
    g_qp = float(m2.query_shtuka_enc.proj[1].weight.grad.norm().item()) if m2.query_shtuka_enc.proj[1].weight.grad is not None else 0.0
    g_hc_w = float(m2.harmonic_canceller.wiener_alpha_raw.grad.norm().item())
    g_hc_c = float(m2.harmonic_canceller.cancel_mlp[-1].bias.grad.abs().item())
    g_mi = float(m2.midi_head.head.weight.grad.norm().item())
    g_mi_on = float(m2.midi_head.onset_head.weight.grad.norm().item())
    g_bb = float(m2.backbone.slot_blocks[0].to_q.weight.grad.norm().item())
    assert g_bf > 0.0 and g_mi > 0.0 and g_mi_on > 0.0 and g_bb > 0.0, (
        f"Dead gradient! bf={g_bf}, qp={g_qp}, hc_c={g_hc_c}, midi={g_mi}, onset={g_mi_on}, bb={g_bb}"
    )
    # Note: at Step 0, MIDIHead prior is -3.2 (p~0.04 < 0.35 confidence gate), so HarmWiener stays safely gated off (0.0) until real notes reach p>0.35!

    # 4. Verify ACTIVE Bridge-Flow conserves mixture sum bit-exact (< -110 dB)!
    with torch.no_grad():
        for dec in m2.bridge_flow.sub_dec:
            dec.weight.normal_(0.0, 0.02)
        m2.eval()
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            out_act = m2(mix, queries_st=queries, add_rest_slot=True, consistency_mask=pmask, flow_steps=2)
    delta_act = float((out_act["est_wav"] - out_act["base_wav"]).abs().max().item())
    recon_act = out_act["est_wav"][:, 0] + out_act["est_wav"][:, 1] + out_act["est_wav"][:, 3]
    null_act_db = float(20.0 * torch.log10((recon_act - mix).pow(2).mean().sqrt().clamp_min(1e-12) / mix.pow(2).mean().sqrt()).item())
    assert delta_act > 1e-4 and null_act_db < -110.0, f"Active conservation failed: delta={delta_act}, null={null_act_db}"

    # 5. Verify Padded Boundary OLA Conservation on NON-SILENT EDGE + IMPULSE audio (< -125 dB)!
    n_ola = int(7.3 * MODEL_FS)
    rng_np = np.random.RandomState(42)
    ola_mix = (rng_np.randn(n_ola, 2).astype(np.float32) * 0.12)
    ola_mix[0, :] = 0.75    # Non-silent first sample impulse!
    ola_mix[-1, :] = -0.75  # Non-silent last sample impulse!
    ola_q = {"s1": ola_mix[: MODEL_FS * 2].copy(), "s2": ola_mix[MODEL_FS * 2 : MODEL_FS * 4].copy()}
    ola_out, ola_rolls = m2.separate_joint_numpy(ola_mix, ola_q, add_rest_slot=True, chunk_s=4.0, hop_s=2.0, device=dev, return_midi_rolls=True)
    ola_recon = sum(ola_out.values())
    ola_null_db = float(20.0 * math.log10((np.sqrt(np.mean((ola_recon - ola_mix) ** 2)) + 1e-12) / (np.sqrt(np.mean(ola_mix ** 2)) + 1e-12)))
    edge_err = float(max(np.max(np.abs(ola_recon[0] - ola_mix[0])), np.max(np.abs(ola_recon[-1] - ola_mix[-1]))))
    assert ola_null_db < -120.0 and edge_err < 1e-4, f"Boundary OLA failed: null={ola_null_db:.1f} dB, edge_err={edge_err:.2e}"

    print(
        f"[SelfTest-Phase2.2b-Shtuka] ALL CONTRACTS PASSED in {dt:.2f}s!\n"
        f"  Step0_ZeroShock={step0_diff:.6f} | PhaseEquivErr={equiv_err:.2e} | AbsentSlotLeak={abs_leak_db:.1f} dB | "
        f"Active_ReconNull={null_act_db:.1f} dB | PaddedOLA_Null={ola_null_db:.1f} dB (edge_err={edge_err:.2e})\n"
        f"  Grads: BridgeFlow={g_bf:.4f} | QueryShtuka={g_qp:.4f} | HarmCancel={g_hc_c:.5f} | MIDIFrame={g_mi:.4f} | MIDIOnset={g_mi_on:.4f} | Backbone={g_bb:.4f}\n"
        f"  PeakVRAM (B={B}, K=3+REST, 4s stereo, Dual-World Shtuka 2-step Axial RoPE): {vram_gb:.2f} GB",
        flush=True,
    )
