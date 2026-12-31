#!/usr/bin/env python3
"""`H1-StereoHarmNet` (`Option 2A+2B Hybrid`) — Exact-Symmetry Joint Stereo-SCM Scene Transcriber.

Architecture invariants (`EVIDENCE_PRESERVATION.md` + `METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md`):
1. Zero mono collapse: preserves all `4` Hermitian `2x2` SCM channels across `3` scales (`23/93/372 ms`),
   `3` bins/semitone fine pitch resolution, per-bin onset/release flux (`[D-S3X-F2]`), and phase coherence.
2. Exact `c^0` global gain invariance (`0.5x == 2.0x` to float precision; digital silence -> exact `[]`).
3. Exact `L <-> R` Siamese equivariance by algebra:
   - Pitch/onset/offset/frame heads read strictly `z_sym = 0.5 * (z_pos + z_neg)` -> `0.0` `L <-> R` diff!
   - Track embedding concatenates `e_sym(H_joint)` and bias-free `e_anti(z_anti)` -> exact `L <-> R`
     distance invariance (`||emb_i(R, L) - emb_j(R, L)|| == ||emb_i(L, R) - emb_j(L, R)||`)!
4. Joint 2D Axial Pitch x Time backbone (`4` blocks): Pitch-Axis Multi-Head Self-Attention across all
   `88` keys simultaneously (solving `ST-9c` tertian harmonic collisions jointly!) alternating with
   dilated temporal ConvNeXt and Bidirectional GRU (solving slow attacks, reverb rests, & AM tremolo).
5. High-resolution continuous sub-frame onset/offset/frame decoding + Principle-8 separable
   `measured` vs `inferred` physics-SNR verification layer (`measured_only` vs `measured + inferred`).
"""
from __future__ import annotations

import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from stereo_frontend import (
    BINS_PER_SEMITONE,
    HOP_S,
    MIDI_LO,
    N_KEYS,
    N_LOG_BINS,
    SR_DEFAULT,
    StereoSCMFrontend,
    gather_harmonic_stack,
)


class AxialPitchTimeBlock(nn.Module):
    """Joint Pitch-Axis Self-Attention (88 keys simultaneously) + Temporal ConvNeXt / BiGRU."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, use_gru: bool = False, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        self.use_gru = bool(use_gru)
        # 1. Pitch-Axis Joint Multi-Head Self-Attention (`K = 88` keys attend jointly at every frame `t`)
        self.norm_p = nn.LayerNorm(d_model)
        self.attn_p = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        # 2. Time-Axis Sequence Context (per-key across continuous time `T`)
        self.norm_t = nn.LayerNorm(d_model)
        if self.use_gru:
            self.gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.t_proj = nn.Linear(d_model, d_model)
        else:
            pad = 3 * int(dilation)
            self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=7, padding=pad, dilation=dilation, groups=d_model)
            self.pw1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
            self.pw2 = nn.Conv1d(d_model * 2, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, K=88, D)
        B, T, K, D = x.shape

        # Pitch-Axis Joint Attention across all `88` keys simultaneously
        xp = self.norm_p(x).reshape(B * T, K, D)
        ap, _ = self.attn_p(xp, xp, xp, need_weights=False)
        x = x + ap.view(B, T, K, D)

        # Time-Axis Context across full clip duration per key
        xt = self.norm_t(x).permute(0, 2, 1, 3).reshape(B * K, T, D)
        if self.use_gru:
            yt, _ = self.gru(xt)
            yt = self.t_proj(yt)
        else:
            xc = xt.transpose(1, 2)  # (B*K, D, T)
            yt = self.pw2(F.gelu(self.pw1(self.dw_conv(xc)))).transpose(1, 2)
        x = x + yt.view(B, K, T, D).permute(0, 2, 1, 3)

        # Feed-forward
        x = x + self.ffn(self.norm_ffn(x))
        return x


class StereoHarmNet(nn.Module):
    """Exact-Symmetry Complex-Stereo Harmonic-Stack 2D Axial Scene Transcriber (`Option 2A+2B Hybrid`)."""

    def __init__(self, d_model: int = 160, n_emb_sym: int = 10, n_emb_anti: int = 8, sr: int = SR_DEFAULT) -> None:
        super().__init__()
        self.sr = int(sr)
        self.d_model = int(d_model)
        self.n_emb_sym = int(n_emb_sym)
        self.n_emb_anti = int(n_emb_anti)
        self.frontend = StereoSCMFrontend(sr=sr, hop_s=HOP_S)

        in_ch = (15 + 6) * 9  # 189 harmonic-stacked complex-stereo channels on `(T, 264)`
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=(3, 5), stride=(1, 1), padding=(1, 2), bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, d_model, kernel_size=(3, 3), stride=(1, BINS_PER_SEMITONE), padding=(1, 0), bias=False),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        # Learnable absolute pitch embedding so Pitch-Attention knows exact semitone intervals (`+4, +7, +12, +19, +24`)
        self.pitch_pos = nn.Parameter(torch.randn(1, 1, N_KEYS, d_model) * 0.02)

        # 4 alternating Joint Pitch-Attention + Temporal (Dilated ConvNeXt / BiGRU) Axial Blocks
        self.blocks = nn.ModuleList([
            AxialPitchTimeBlock(d_model=d_model, n_heads=4, use_gru=False, dilation=1),
            AxialPitchTimeBlock(d_model=d_model, n_heads=4, use_gru=True, dilation=1),
            AxialPitchTimeBlock(d_model=d_model, n_heads=4, use_gru=False, dilation=4),
            AxialPitchTimeBlock(d_model=d_model, n_heads=4, use_gru=True, dilation=1),
        ])
        self.out_norm = nn.LayerNorm(d_model)

        # High-Resolution Continuous Note Heads (strictly from `L <-> R` symmetric `h_joint`)
        self.head_on = nn.Linear(d_model, 1)
        self.head_off = nn.Linear(d_model, 1)
        self.head_fr = nn.Linear(d_model, 1)
        # Sparse-prior bias init prevents early gradient thrashing on `~0.3%` active cells
        nn.init.constant_(self.head_on.bias, -4.0)
        nn.init.constant_(self.head_off.bias, -4.0)
        nn.init.constant_(self.head_fr.bias, -2.5)

        # Exact `L <-> R` Distance-Invariant Track Separation Embedding:
        # `e_sym` from bias-free `h_joint` (timbre/register/envelope) + Unbottlenecked Even-Gated Odd
        # Temporal+Channel Context on `z_anti` (`RMS`-scaled exact odd: `f(-x) == -f(x)` and `f(0) == 0`,
        # giving `||e_anti|| ~ O(1)` on panned tracks while staying strictly `0` on mono/center tracks!).
        self.anti_conv1 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=4, dilation=1, groups=d_model, bias=False)
        self.anti_gate1 = nn.Linear(d_model, d_model)
        self.anti_conv2 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=16, dilation=4, groups=d_model, bias=False)
        self.anti_gate2 = nn.Linear(d_model, d_model)
        self.anti_mix = nn.Linear(d_model, d_model, bias=False)
        self.head_emb_sym = nn.Linear(d_model, n_emb_sym, bias=False)
        self.head_emb_anti = nn.Linear(d_model, n_emb_anti, bias=False)

    def forward_features(self, x_sym: torch.Tensor, x_anti: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass from pre-extracted `(x_sym, x_anti)` with exact `L <-> R` Siamese symmetry."""
        h_sym = gather_harmonic_stack(x_sym)    # (B, 135, T, 264)
        h_anti = gather_harmonic_stack(x_anti)  # (B, 54, T, 264)

        # Exact Siamese pass `(H_sym, +H_anti)` and `(H_sym, -H_anti)` -> guaranteed `0.0` `L <-> R` drift!
        inp_pos = torch.cat([h_sym, h_anti], dim=1)
        inp_neg = torch.cat([h_sym, -h_anti], dim=1)
        B = inp_pos.shape[0]
        inp_both = torch.cat([inp_pos, inp_neg], dim=0)
        if self.training and torch.is_grad_enabled():
            z_both = torch.utils.checkpoint.checkpoint(self.stem, inp_both, use_reentrant=False)
        else:
            z_both = self.stem(inp_both)  # (2*B, D, T, 88)
        z_pos, z_neg = z_both[:B], z_both[B:]

        z_sym = 0.5 * (z_pos + z_neg)    # Strictly `L <-> R` INVARIANT
        z_anti = 0.5 * (z_pos - z_neg)   # Strictly `L <-> R` ANTISYMMETRIC (`z_anti(R, L) == -z_anti(L, R)`)

        x = z_sym.permute(0, 2, 3, 1) + self.pitch_pos  # (B, T, 88, D)
        for blk in self.blocks:
            x = blk(x)
        h = self.out_norm(x)  # (B, T, 88, D)

        on_logit = self.head_on(h).squeeze(-1)    # (B, T, 88)
        off_logit = self.head_off(h).squeeze(-1)  # (B, T, 88)
        fr_logit = self.head_fr(h).squeeze(-1)    # (B, T, 88)

        # Unbottlenecked Even-Gated Odd Temporal + Channel Context on `z_anti` (`f(-x) == -f(x)`, `f(0) == 0`!)
        B_, T_, K_, D_ = h.shape
        za_c = z_anti.permute(0, 3, 1, 2).reshape(B_ * K_, D_, T_)  # (B*88, D, T)
        g1 = torch.sigmoid(self.anti_gate1(h)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g1 * self.anti_conv1(za_c)
        g2 = torch.sigmoid(self.anti_gate2(h)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g2 * self.anti_conv2(za_c)
        za = za_c.view(B_, K_, D_, T_).permute(0, 3, 1, 2)  # (B, T, 88, D), strictly odd!
        # Exact odd RMS normalization (amplifies clean stereo cues to O(1) while leaving exact 0 at 0!)
        za_rms = torch.sqrt(torch.mean(za * za, dim=-1, keepdim=True) + 1e-4)
        za = self.anti_mix(za / za_rms)
        za = za / torch.sqrt(1.0 + 0.25 * za * za)  # smooth odd nonlinearity

        e_sym = self.head_emb_sym(h)              # (B, T, 88, n_emb_sym), strictly symmetric
        e_anti = self.head_emb_anti(za)           # (B, T, 88, n_emb_anti), strictly antisymmetric!
        emb = F.normalize(torch.cat([e_sym, e_anti], dim=-1), p=2.0, dim=-1, eps=1e-6)

        return {
            "onset_logit": on_logit,
            "offset_logit": off_logit,
            "frame_logit": fr_logit,
            "track_emb": emb,
        }

    def forward(self, wav: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_sym, x_anti, s0_all = self.frontend.extract(wav)
        out = self.forward_features(x_sym, x_anti)
        out["s0_all"] = s0_all
        return out


# =============================================================================
# High-Resolution Sub-Frame Note Decoder + Contrastive Track Clusterer + P8 Tagging
# =============================================================================
def _parabolic_peak_offset(y_m1: float, y_0: float, y_p1: float) -> float:
    den = (y_m1 - 2.0 * y_0 + y_p1)
    if abs(den) < 1e-9:
        return 0.0
    delta = 0.5 * (y_m1 - y_p1) / den
    return float(max(-0.5, min(0.5, delta)))


def _cluster_track_embeddings(
    embs: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
    max_k: int = 6,
    dist_thr: float = 0.45,
) -> List[int]:
    """Deterministic `L <-> R`-invariant agglomerative cosine clustering of learned track embeddings."""
    n = len(embs)
    if n <= 1:
        return [1] * n
    # Cosine similarity matrix (`L <-> R` invariant by construction!)
    sim = np.clip(embs @ embs.T, -1.0, 1.0)
    dist = np.maximum(0.0, 1.0 - sim)  # in [0, 2]

    # Deterministic average-linkage agglomerative clustering stopping at `dist_thr` (`cos_sim = 1 - dist_thr`)
    clusters: List[List[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best_d = 1e9
        best_pair: Optional[Tuple[int, int]] = None
        for i in range(len(clusters)):
            ci = clusters[i]
            for j in range(i + 1, len(clusters)):
                cj = clusters[j]
                d_ij = float(np.mean(dist[np.ix_(ci, cj)]))
                if d_ij < best_d - 1e-12:
                    best_d = d_ij
                    best_pair = (i, j)
        if best_pair is None or (best_d > dist_thr and len(clusters) <= max_k):
            break
        i, j = best_pair
        clusters[i] = sorted(clusters[i] + clusters[j])
        clusters.pop(j)

    # Canonical track ID ordering by earliest note onset (exact `L <-> R` & permutation invariance!)
    clusters.sort(key=lambda cl: (min(float(onsets[idx]) for idx in cl), min(cl)))
    out_ids = [1] * n
    for tid, cl in enumerate(clusters, 1):
        for idx in cl:
            out_ids[idx] = tid
    return out_ids


def _compute_p8_acoustic_snr_db(
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    ki: int,
    f_on: int,
    f_off: int,
) -> float:
    """Direct unaltered-spectrum physical SNR (`h = 1..3`) for Principle-8 `measured` vs `inferred` tagging."""
    T, F = s0_med.shape
    s0 = s0_long if (MIDI_LO + ki) < 48 else s0_med
    t0 = max(0, f_on)
    t1 = min(T, max(f_on + 2, min(f_off, f_on + 8)))
    if t1 <= t0:
        return -20.0
    seg = np.mean(s0[t0:t1], axis=0)  # (336,)
    snrs = []
    for h in (1, 2, 3):
        b = int(round((ki + 12.0 * math.log2(h)) * BINS_PER_SEMITONE)) + 1
        if b < 2 or b >= F - 2:
            continue
        p_sig = float(np.max(seg[b - 1 : b + 2]))
        # Local off-harmonic background ring `±4..8` bins (~1.3..2.7 semitones away)
        bg_idx = [j for j in list(range(max(0, b - 8), max(0, b - 3))) + list(range(min(F, b + 4), min(F, b + 9)))]
        if not bg_idx:
            continue
        p_bg = float(np.median(seg[bg_idx])) + 1e-12
        snrs.append(10.0 * math.log10((p_sig + 1e-12) / p_bg))
    return float(max(snrs)) if snrs else -20.0


@torch.no_grad()
def transcribe_waveform_h1(
    model: StereoHarmNet,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: Optional[int] = None,
    on_thr: float = 0.55,
    fr_thr: float = 0.38,
    off_thr: float = 0.50,
    min_dur_s: float = 0.040,
    include_inferred: bool = True,
    chunk_s: float = 12.0,
    dist_thr: float = 0.45,
) -> List[Dict[str, Any]]:
    """Transcribe arbitrary-length stereo audio `(N, 2)` at any native `sr` with exact symmetries."""
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128:
        return []
    if float(np.max(np.abs(w))) <= 1e-10:
        return []

    model.eval()
    sr_use = int(sr) if sr is not None else int(model.sr)
    if sr_use == int(model.sr):
        fe = model.frontend
    else:
        cache = getattr(model, "_sr_fe_cache", None)
        if cache is None:
            cache = {}
            setattr(model, "_sr_fe_cache", cache)
        fe_key = (sr_use, str(device))
        if fe_key not in cache:
            cache[fe_key] = StereoSCMFrontend(sr=sr_use, hop_s=HOP_S).to(device).eval()
        fe = cache[fe_key]

    # Normalize entire recording globally once for exact `c^0` across chunks!
    rms = math.sqrt(float(np.mean(w * w)))
    if rms <= 1e-10:
        return []
    w_norm = (w / rms).astype(np.float32)

    # Extract full-song front-end once (exact global `c^0`, native `sr_use`, no chunk STFT boundary!)
    w_t = torch.from_numpy(w_norm).unsqueeze(0).to(device)
    x_sym, x_anti, s0_all = fe.extract(w_t)  # (1, 15, T, 336), (1, 6, T, 336)
    T = int(x_sym.shape[2])

    # Run backbone in overlapping chunks if song > `chunk_s` (`1200` frames) for bounded memory
    chunk_f = int(round(chunk_s / HOP_S))
    overlap_f = 100  # 1.0 s overlap on each side
    if T <= chunk_f:
        out = model.forward_features(x_sym, x_anti)
        p_on = torch.sigmoid(out["onset_logit"][0]).cpu().numpy()
        p_off = torch.sigmoid(out["offset_logit"][0]).cpu().numpy()
        p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()
        emb_t = out["track_emb"][0].cpu().numpy()
    else:
        p_on = np.zeros((T, N_KEYS), dtype=np.float32)
        p_off = np.zeros((T, N_KEYS), dtype=np.float32)
        p_fr = np.zeros((T, N_KEYS), dtype=np.float32)
        emb_t = np.zeros((T, N_KEYS, model.n_emb_sym + model.n_emb_anti), dtype=np.float32)
        wt = np.zeros((T, 1), dtype=np.float32)
        step_f = max(100, chunk_f - 2 * overlap_f)
        s_idx = 0
        while s_idx < T:
            e_idx = min(T, s_idx + chunk_f)
            out_c = model.forward_features(x_sym[:, :, s_idx:e_idx, :], x_anti[:, :, s_idx:e_idx, :])
            L_c = e_idx - s_idx
            # Smooth raised-cosine blend in overlap zones
            w_c = np.ones((L_c, 1), dtype=np.float32)
            if s_idx > 0:
                ramp = min(overlap_f, L_c // 2)
                w_c[:ramp, 0] = np.linspace(0.05, 1.0, ramp, dtype=np.float32)
            if e_idx < T:
                ramp = min(overlap_f, L_c // 2)
                w_c[-ramp:, 0] = np.linspace(1.0, 0.05, ramp, dtype=np.float32)
            p_on[s_idx:e_idx] += w_c * torch.sigmoid(out_c["onset_logit"][0]).cpu().numpy()
            p_off[s_idx:e_idx] += w_c * torch.sigmoid(out_c["offset_logit"][0]).cpu().numpy()
            p_fr[s_idx:e_idx] += w_c * torch.sigmoid(out_c["frame_logit"][0]).cpu().numpy()
            emb_t[s_idx:e_idx] += w_c[:, :, None] * out_c["track_emb"][0].cpu().numpy()
            wt[s_idx:e_idx] += w_c
            if e_idx >= T:
                break
            s_idx += step_f
        p_on /= np.maximum(wt, 1e-6)
        p_off /= np.maximum(wt, 1e-6)
        p_fr /= np.maximum(wt, 1e-6)
        emb_t /= np.maximum(wt[:, :, None], 1e-6)
        nrm = np.linalg.norm(emb_t, axis=-1, keepdims=True)
        emb_t /= np.maximum(nrm, 1e-6)

    s0_med = s0_all[0, 1].cpu().numpy()
    s0_long = s0_all[0, 2].cpu().numpy()
    dur_clip = float(w.shape[0]) / float(sr_use)

    raw_events: List[Dict[str, Any]] = []
    ev_embs: List[np.ndarray] = []

    for ki in range(N_KEYS):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        # Detect local maxima of `on_k >= on_thr` with trough-verified NMS (blocks slow-attack plateau ripples!)
        peaks: List[int] = []
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
                # Confirm frame support near onset `[t..min(T, t+5)]`
                if float(np.max(fr_k[t : min(T, t + 5)])) >= fr_thr * 0.75:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        has_real_sep = (dt_p >= 6 and trough < 0.45 * min(v, float(on_k[peaks[-1]])))
                        if has_real_sep:
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        # Frame-emergence fallback for slow-attack swells (e.g., 200-350 ms pads/strings where `p_fr`
        # rises cleanly from `< 0.20` to a sustained `>= 0.72` plateau >= 100 ms but `p_on` is spread below `on_thr`)
        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= 0.55 and (t_scan == 0 or float(fr_k[t_scan - 1]) < 0.55):
                # Measure sustained plateau length and max frame prob
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= 0.45:
                    t_end += 1
                if (t_end - t_scan) >= 10 and float(np.max(fr_k[t_scan:t_end])) >= 0.75:
                    has_pk = any(t_scan - 12 <= pk <= min(t_end, t_scan + 16) for pk in peaks)
                    if not has_pk:
                        w0 = max(0, t_scan - 10)
                        w1 = min(T, min(t_end, t_scan + 14))
                        pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                        pk_pick = pk_sub if float(on_k[pk_sub]) >= 0.22 else t_scan
                        peaks.append(pk_pick)
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1
        peaks.sort()

        for pi, t_on in enumerate(peaks):
            # Sub-frame parabolic onset refinement (`< 5 ms` precision!)
            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if 0 < t_on < T - 1 else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            t_lim = peaks[pi + 1] if (pi + 1 < len(peaks)) else T

            # Decode note offset using BOTH `offset_head` peaks AND `frame_prob` drop
            t_off = t_lim
            min_f = min(t_lim, t_on + max(3, int(round(min_dur_s / HOP_S))))
            low_run = 0
            for t in range(min_f, t_lim):
                vo = float(off_k[t])
                vf = float(fr_k[t])
                vo_l = float(off_k[t - 1]) if t > 0 else -1.0
                vo_r = float(off_k[t + 1]) if t + 1 < T else -1.0
                # Crisp offset-head peak paired with dropping frame probability
                if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < 0.65:
                    dt_off = _parabolic_peak_offset(vo_l, vo, vo_r) if 0 < t < T - 1 else 0.0
                    t_off = t
                    off_s = min(dur_clip, (float(t) + dt_off) * HOP_S)
                    break
                if vf < fr_thr:
                    low_run += 1
                    if low_run >= 2:
                        t_off = max(min_f, t - 1)
                        off_s = min(dur_clip, float(t_off) * HOP_S)
                        break
                else:
                    low_run = 0
            else:
                off_s = min(dur_clip, float(t_lim) * HOP_S)

            if off_s - on_s < min_dur_s - 1e-4:
                continue

            # Frame-confidence-weighted mean track embedding over `[t_on .. t_off]`
            sl = slice(t_on, max(t_on + 1, min(T, t_off)))
            w_e = np.maximum(fr_k[sl], 0.05)[:, None]
            e_vec = np.sum(emb_t[sl, ki, :] * w_e, axis=0)
            e_nrm = float(np.linalg.norm(e_vec))
            if e_nrm > 1e-8:
                e_vec = e_vec / e_nrm

            # Principle-8 direct physical SNR verification (`measured` vs `inferred` separable layer!)
            snr_db = _compute_p8_acoustic_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
            layer = "measured" if snr_db >= 2.5 else "inferred"
            if (not include_inferred) and layer == "inferred":
                continue

            raw_events.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": round(float(on_s), 4),
                "offset_s": round(float(off_s), 4),
                "conf": round(float(on_k[t_on]), 4),
                "p8_layer": layer,
                "p8_snr_db": round(float(snr_db), 2),
                "track_id": 1,
            })
            ev_embs.append(e_vec)

    if not raw_events:
        return []

    # Sort canonically BEFORE clustering for exact permutation invariance
    order = sorted(range(len(raw_events)), key=lambda i: (raw_events[i]["onset_s"], raw_events[i]["pitch_midi"], raw_events[i]["offset_s"]))
    raw_events = [raw_events[i] for i in order]
    embs_mat = np.stack([ev_embs[i] for i in order], axis=0)
    on_arr = np.array([e["onset_s"] for e in raw_events], dtype=np.float64)
    off_arr = np.array([e["offset_s"] for e in raw_events], dtype=np.float64)
    tids = _cluster_track_embeddings(embs_mat, on_arr, off_arr, dist_thr=dist_thr)
    for e, tid in zip(raw_events, tids):
        e["track_id"] = int(tid)
    return raw_events


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = StereoHarmNet(d_model=128).to(dev).eval()
    n_par = sum(p.numel() for p in net.parameters())
    print(f"StereoHarmNet params: {n_par:,} ({n_par / 1e6:.2f}M) on {dev}")
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.25, size=(44100 * 4, 2)).astype(np.float32)
    t_w = torch.from_numpy(w).unsqueeze(0).to(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        o1 = net(t_w)
        t_fwd = time.perf_counter() - t0
        o2 = net(t_w * 2.0)
        osw = net(t_w[:, :, [1, 0]])
    d_scale = float(torch.max(torch.abs(o1["onset_logit"] - o2["onset_logit"])))
    d_swap_on = float(torch.max(torch.abs(o1["onset_logit"] - osw["onset_logit"])))
    d_swap_fr = float(torch.max(torch.abs(o1["frame_logit"] - osw["frame_logit"])))
    # Check pairwise cosine similarity matrix invariance under L <-> R swap!
    e1 = o1["track_emb"][0, 50]    # (88, 16)
    esw = osw["track_emb"][0, 50]  # (88, 16)
    d_emb_sim = float(torch.max(torch.abs((e1 @ e1.T) - (esw @ esw.T))))
    print(f"4.0s fwd time: {t_fwd:.3f}s | Exact symmetries: scale_2x={d_scale:.2e} swap_on={d_swap_on:.2e} swap_fr={d_swap_fr:.2e} swap_emb_sim={d_emb_sim:.2e}")
