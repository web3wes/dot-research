#!/usr/bin/env python3
"""`H1-StereoHarmNet v3` — Scaled Exact-Symmetry Joint Stereo-SCM Scene Transcriber (`E105-R1..R3`).

Upgrades over v2 (`h1_stereo_harmnet.py`), directly mapped to `E105-R6` & Entry 105 `E105-R1..R3`:
1. Wide `-70 dB` + Local-Prominence + `13`-Harmonic (`h = 0.5, 1..12`) Front-End (`StereoSCMFrontendV3`,
   `312` harmonic-stacked complex-stereo channels on `(T, 264)`).
2. Scaled `6`-block 2D Axial Pitch-Attention x Multi-Scale Temporal backbone (`d_model = 224, n_heads = 8`,
   `~4.4M` params): `[Conv(d=1), BiGRU, Conv(d=4), BiGRU, Conv(d=12), BiGRU]` giving `+-360 ms` local
   ConvNeXt receptive field + `3` full-clip Bidirectional GRUs for slow-attack key-down backtracking and
   dense `poly_7plus` joint chord separation.
3. Exact `L <-> R` Siamese equivariance & `c^0` gain invariance by algebra (`0.0` diff, digital silence -> `[]`).
4. `E105-R1` Structural Invariants (deterministic, post-rounding): `same_pitch_overlaps == 0`,
   `short_lt_40ms == 0`, `nonpos_dur == 0` guaranteed by construction + decoupled re-attack peak decoding.
5. `E105-R2` Explicit Deterministic Merge / `K`-Estimation Stage (`cluster_embeddings_v3`):
   supports exact `1`-factor `EMB_RAW` (`use_merge=False`) vs `EMB_MERGED` (`use_merge=True`, identical
   notes `0.0` drift!) with small outlier-cluster absorption + normalized centroid-cosine merging.
6. `E105-R3` Principle-8 Cut-Out: ships strictly measured-only (`0` inferred-layer hallucinations).
"""
from __future__ import annotations

import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from stereo_frontend_v3 import (
    BINS_PER_SEMITONE,
    HOP_S,
    MIDI_LO,
    N_ANTI_CH,
    N_HARM,
    N_KEYS,
    N_SYM_CH,
    SR_DEFAULT,
    StereoSCMFrontendV3,
    gather_harmonic_stack_v3,
)


class AxialPitchTimeBlockV3(nn.Module):
    """Joint Pitch-Axis Self-Attention (88 keys simultaneously) + Temporal ConvNeXt / BiGRU."""

    def __init__(
        self,
        d_model: int = 224,
        n_heads: int = 8,
        use_gru: bool = False,
        dilation: int = 1,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.use_gru = bool(use_gru)
        self.norm_p = nn.LayerNorm(d_model)
        self.attn_p = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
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
        B, T, K, D = x.shape
        xp = self.norm_p(x).reshape(B * T, K, D)
        ap, _ = self.attn_p(xp, xp, xp, need_weights=False)
        x = x + ap.view(B, T, K, D)

        xt = self.norm_t(x).permute(0, 2, 1, 3).reshape(B * K, T, D)
        if self.use_gru:
            yt, _ = self.gru(xt)
            yt = self.t_proj(yt)
        else:
            xc = xt.transpose(1, 2)
            yt = self.pw2(F.gelu(self.pw1(self.dw_conv(xc)))).transpose(1, 2)
        x = x + yt.view(B, K, T, D).permute(0, 2, 1, 3)

        x = x + self.ffn(self.norm_ffn(x))
        return x


class StereoHarmNetV3(nn.Module):
    """Exact-Symmetry Wide-Range 13-Harmonic 6-Block 2D Axial Stereo Scene Transcriber."""

    def __init__(
        self,
        d_model: int = 224,
        n_heads: int = 8,
        n_emb_sym: int = 12,
        n_emb_anti: int = 12,
        sr: int = SR_DEFAULT,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_emb_sym = int(n_emb_sym)
        self.n_emb_anti = int(n_emb_anti)
        self.frontend = StereoSCMFrontendV3(sr=sr, hop_s=HOP_S)

        in_ch = (N_SYM_CH + N_ANTI_CH) * N_HARM  # (18 + 6) * 13 = 312
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 96, kernel_size=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 128, kernel_size=(3, 5), stride=(1, 1), padding=(1, 2), bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, d_model, kernel_size=(3, 3), stride=(1, BINS_PER_SEMITONE), padding=(1, 0), bias=False),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        self.pitch_pos = nn.Parameter(torch.randn(1, 1, N_KEYS, d_model) * 0.02)

        # 6 alternating Joint Pitch-Attention + Multi-Scale Temporal blocks (dilations 1, 4, 12 + 3 BiGRUs)
        self.blocks = nn.ModuleList([
            AxialPitchTimeBlockV3(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=1),
            AxialPitchTimeBlockV3(d_model=d_model, n_heads=n_heads, use_gru=True, dilation=1),
            AxialPitchTimeBlockV3(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=4),
            AxialPitchTimeBlockV3(d_model=d_model, n_heads=n_heads, use_gru=True, dilation=1),
            AxialPitchTimeBlockV3(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=12),
            AxialPitchTimeBlockV3(d_model=d_model, n_heads=n_heads, use_gru=True, dilation=1),
        ])
        self.out_norm = nn.LayerNorm(d_model)

        self.head_on = nn.Linear(d_model, 1)
        self.head_off = nn.Linear(d_model, 1)
        self.head_fr = nn.Linear(d_model, 1)
        nn.init.constant_(self.head_on.bias, -4.0)
        nn.init.constant_(self.head_off.bias, -4.0)
        nn.init.constant_(self.head_fr.bias, -2.5)

        # Unbottlenecked Even-Gated Odd Temporal+Channel Stereo Context (`f(-x) == -f(x)`, `f(0) == 0`)
        self.anti_conv1 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=4, dilation=1, groups=d_model, bias=False)
        self.anti_gate1 = nn.Linear(d_model, d_model)
        self.anti_conv2 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=16, dilation=4, groups=d_model, bias=False)
        self.anti_gate2 = nn.Linear(d_model, d_model)
        self.anti_mix = nn.Linear(d_model, d_model, bias=False)
        self.head_emb_sym = nn.Linear(d_model, n_emb_sym, bias=False)
        self.head_emb_anti = nn.Linear(d_model, n_emb_anti, bias=False)

    def forward_features(self, x_sym: torch.Tensor, x_anti: torch.Tensor) -> Dict[str, torch.Tensor]:
        h_sym = gather_harmonic_stack_v3(x_sym)    # (B, 234, T, 264)
        h_anti = gather_harmonic_stack_v3(x_anti)  # (B, 78, T, 264)

        inp_pos = torch.cat([h_sym, h_anti], dim=1)
        inp_neg = torch.cat([h_sym, -h_anti], dim=1)
        B = inp_pos.shape[0]
        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt:
            inp_both = torch.cat([inp_pos, inp_neg], dim=0)
            z_both = torch.utils.checkpoint.checkpoint(self.stem, inp_both, use_reentrant=False)
            z_pos, z_neg = z_both[:B], z_both[B:]
        else:
            # Separate identical-shape `(B, ...)` stem calls -> BIT-EXACT `0.00e+00` `L <-> R` symmetry!
            z_pos = self.stem(inp_pos)
            z_neg = self.stem(inp_neg)

        z_sym = 0.5 * (z_pos + z_neg)
        z_anti = 0.5 * (z_pos - z_neg)

        x = z_sym.permute(0, 2, 3, 1) + self.pitch_pos  # (B, T, 88, D)
        for bi, blk in enumerate(self.blocks):
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        h = self.out_norm(x)

        on_logit = self.head_on(h).squeeze(-1)
        off_logit = self.head_off(h).squeeze(-1)
        fr_logit = self.head_fr(h).squeeze(-1)

        B_, T_, K_, D_ = h.shape
        za_c = z_anti.permute(0, 3, 1, 2).reshape(B_ * K_, D_, T_)
        g1 = torch.sigmoid(self.anti_gate1(h)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g1 * self.anti_conv1(za_c)
        g2 = torch.sigmoid(self.anti_gate2(h)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g2 * self.anti_conv2(za_c)
        za = za_c.view(B_, K_, D_, T_).permute(0, 3, 1, 2)
        za_rms = torch.sqrt(torch.mean(za * za, dim=-1, keepdim=True) + 1e-4)
        za = self.anti_mix(za / za_rms)
        za = za / torch.sqrt(1.0 + 0.25 * za * za)

        e_sym = self.head_emb_sym(h)
        e_anti = self.head_emb_anti(za)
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
# E105-R1 Structural-Invariant Decoder & E105-R2 Explicit Merge / K-Estimator
# =============================================================================
def _parabolic_peak_offset(y_m1: float, y_0: float, y_p1: float) -> float:
    den = (y_m1 - 2.0 * y_0 + y_p1)
    if abs(den) < 1e-9:
        return 0.0
    delta = 0.5 * (y_m1 - y_p1) / den
    return float(max(-0.5, min(0.5, delta)))


def cluster_embeddings_v3(
    embs: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
    max_k: int = 6,
    dist_thr: float = 0.45,
    use_merge: bool = True,
    min_cluster_frac: float = 0.05,
    min_cluster_abs: int = 3,
    merge_cos_thr: float = 0.78,
) -> List[int]:
    """Deterministic `L <-> R`-invariant clustering with explicit `E105-R2` merge / `K`-estimation stage.

    `use_merge=False`: raw average-linkage agglomerative cosine clustering (`EMB_RAW` control).
    `use_merge=True`: (`EMB_MERGED`, exact `1`-factor contrast on identical notes):
      1. Average-linkage agglomerative cosine clustering at `dist_thr`.
      2. Small outlier-cluster absorption: when `n >= 8`, any cluster smaller than
         `max(min_cluster_abs, ceil(min_cluster_frac * n))` is dissolved and each of its notes is
         re-attached to the surviving major cluster with highest mean cosine similarity.
      3. Normalized centroid-cosine merge pass: while `len(clusters) > 1`, merges the closest pair
         whose normalized centroid cosine similarity `>= merge_cos_thr`.
    """
    n = len(embs)
    if n <= 1:
        return [1] * n
    sim = np.clip(embs @ embs.T, -1.0, 1.0)
    dist = np.maximum(0.0, 1.0 - sim)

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

    if use_merge and len(clusters) > 1:
        # Stage 2: Deterministic small outlier-cluster absorption (fixes v2's 1-5 note singleton fragments!)
        if n >= 8:
            min_sz = max(int(min_cluster_abs), int(math.ceil(float(min_cluster_frac) * n)))
            majors = [list(cl) for cl in clusters if len(cl) >= min_sz]
            minors = [list(cl) for cl in clusters if len(cl) < min_sz]
            if majors and minors:
                # Re-attach every outlier note to the major cluster with highest mean cosine similarity
                # (evaluated against fixed original major sets for exact order independence!)
                orig_majors = [list(cl) for cl in majors]
                for cl_m in minors:
                    for idx_n in cl_m:
                        best_m = 0
                        best_s = -1e9
                        for mi, om in enumerate(orig_majors):
                            s_val = float(np.mean(sim[idx_n, om]))
                            if s_val > best_s + 1e-12:
                                best_s = s_val
                                best_m = mi
                        majors[best_m].append(idx_n)
                clusters = [sorted(cl) for cl in majors]

        # Stage 3: Deterministic normalized centroid-cosine merge pass (`K` calibration!)
        while len(clusters) > 1:
            cents = []
            for cl in clusters:
                c_vec = np.mean(embs[cl], axis=0)
                c_nrm = float(np.linalg.norm(c_vec))
                cents.append(c_vec / max(c_nrm, 1e-8))
            best_s = -1e9
            best_pair_m: Optional[Tuple[int, int]] = None
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    s_ij = float(np.dot(cents[i], cents[j]))
                    if s_ij > best_s + 1e-12:
                        best_s = s_ij
                        best_pair_m = (i, j)
            if best_pair_m is None or best_s < float(merge_cos_thr):
                break
            i, j = best_pair_m
            clusters[i] = sorted(clusters[i] + clusters[j])
            clusters.pop(j)

    clusters.sort(key=lambda cl: (min(float(onsets[idx]) for idx in cl), min(cl)))
    out_ids = [1] * n
    for tid, cl in enumerate(clusters, 1):
        for idx in cl:
            out_ids[idx] = tid
    return out_ids


def _enforce_structural_invariants_r1(
    events: List[Dict[str, Any]],
    embs: List[np.ndarray],
    min_dur_s: float = 0.040,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
    """`E105-R1` Deterministic Post-Rounding Guarantee: `0` overlaps, `0` `<40 ms`, `0` non-positive."""
    by_p: Dict[int, List[int]] = {}
    for idx, e in enumerate(events):
        by_p.setdefault(int(e["pitch_midi"]), []).append(idx)

    keep_ev: List[Dict[str, Any]] = []
    keep_emb: List[np.ndarray] = []

    for p, idxs in by_p.items():
        idxs.sort(key=lambda i: (float(events[i]["onset_s"]), float(events[i]["offset_s"])))
        # Round first, then clamp adjacent same-pitch offsets strictly before next onset (`-0.001 s`)
        rounded = []
        for i in idxs:
            on_r = round(float(events[i]["onset_s"]), 4)
            off_r = round(float(events[i]["offset_s"]), 4)
            rounded.append([i, on_r, off_r])

        # Drop exact duplicate same-pitch onsets keeping higher confidence
        dedup: List[List[Any]] = []
        for item in rounded:
            if dedup and item[1] <= dedup[-1][1] + 0.002:
                if float(events[item[0]].get("conf", 0.0)) > float(events[dedup[-1][0]].get("conf", 0.0)):
                    dedup[-1] = item
                continue
            dedup.append(item)

        # Strictly trim earlier note's offset before next same-pitch onset (`same_pitch_overlaps == 0`)
        for k in range(len(dedup) - 1):
            nxt_on = dedup[k + 1][1]
            if dedup[k][2] >= nxt_on:
                dedup[k][2] = round(nxt_on - 0.001, 4)

        # Enforce `offset_s - onset_s >= min_dur_s` strictly AFTER rounding & trimming (`short_lt_40ms == 0`)
        for i, on_r, off_r in dedup:
            if round(off_r - on_r, 4) < float(min_dur_s) - 1e-9:
                continue
            ev_clean = dict(events[i])
            ev_clean["onset_s"] = on_r
            ev_clean["offset_s"] = off_r
            keep_ev.append(ev_clean)
            keep_emb.append(embs[i])

    return keep_ev, keep_emb


@torch.no_grad()
def transcribe_waveform_v3(
    model: StereoHarmNetV3,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: Optional[int] = None,
    on_thr: float = 0.50,
    fr_thr: float = 0.36,
    off_thr: float = 0.50,
    min_dur_s: float = 0.040,
    chunk_s: float = 12.0,
    dist_thr: float = 0.45,
    use_merge: bool = True,
    merge_cos_thr: float = 0.78,
    return_both_clust: bool = False,
) -> Any:
    """Transcribe arbitrary-length stereo audio `(N, 2)` at native `sr` (strictly `E105-R1..R3`).

    If `return_both_clust=True`, returns `(events_merged, events_raw)` with bit-identical notes
    (`0.0` drift) for the exact `E105-R2` 1-factor contrast!
    """
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
        return ([], []) if return_both_clust else []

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
            cache[fe_key] = StereoSCMFrontendV3(sr=sr_use, hop_s=HOP_S).to(device).eval()
        fe = cache[fe_key]

    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] * w[:, 0])) + float(np.mean(w[:, 1] * w[:, 1]))))
    if rms <= 1e-10:
        return ([], []) if return_both_clust else []
    w_norm = (w / rms).astype(np.float32)

    w_t = torch.from_numpy(w_norm).unsqueeze(0).to(device)
    x_sym, x_anti, _ = fe.extract(w_t)
    T = int(x_sym.shape[2])

    chunk_f = int(round(chunk_s / HOP_S))
    overlap_f = 150  # 1.5 s overlap for smooth slow-attack chunk stitching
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
        step_f = max(120, chunk_f - 2 * overlap_f)
        s_idx = 0
        while s_idx < T:
            e_idx = min(T, s_idx + chunk_f)
            out_c = model.forward_features(x_sym[:, :, s_idx:e_idx, :], x_anti[:, :, s_idx:e_idx, :])
            L_c = e_idx - s_idx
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

    dur_clip = float(w.shape[0]) / float(sr_use)
    raw_events: List[Dict[str, Any]] = []
    ev_embs: List[np.ndarray] = []

    for ki in range(N_KEYS):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        # Decoupled re-attack peak detection (allows crisp repeated-chord re-strikes >= 40 ms apart!)
        peaks: List[int] = []
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
                # Confirm frame support within `[t..min(T, t+8)]` (wider window accommodates slow swells!)
                if float(np.max(fr_k[t : min(T, t + 8)])) >= fr_thr * 0.70:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        has_real_sep = (dt_p >= 4 and trough < 0.65 * min(v, float(on_k[peaks[-1]])))
                        if has_real_sep:
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        # Frame-emergence fallback for extreme slow-attack swells where `p_on` stays spread below `on_thr`
        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= 0.55 and (t_scan == 0 or float(fr_k[t_scan - 1]) < 0.55):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= 0.42:
                    t_end += 1
                if (t_end - t_scan) >= 10 and float(np.max(fr_k[t_scan:t_end])) >= 0.72:
                    has_pk = any(t_scan - 25 <= pk <= min(t_end, t_scan + 16) for pk in peaks)
                    if not has_pk:
                        w0 = max(0, t_scan - 25)
                        w1 = min(T, min(t_end, t_scan + 10))
                        pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                        pk_pick = pk_sub if float(on_k[pk_sub]) >= 0.18 else t_scan
                        peaks.append(pk_pick)
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1
        peaks.sort()

        for pi, t_on in enumerate(peaks):
            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if 0 < t_on < T - 1 else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            t_lim = peaks[pi + 1] if (pi + 1 < len(peaks)) else T

            t_off = t_lim
            min_f = min(t_lim, t_on + max(4, int(round(min_dur_s / HOP_S))))
            low_run = 0
            for t in range(min_f, t_lim):
                vo = float(off_k[t])
                vf = float(fr_k[t])
                vo_l = float(off_k[t - 1]) if t > 0 else -1.0
                vo_r = float(off_k[t + 1]) if t + 1 < T else -1.0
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

            sl = slice(t_on, max(t_on + 1, min(T, t_off)))
            w_e = np.maximum(fr_k[sl], 0.05)[:, None]
            e_vec = np.sum(emb_t[sl, ki, :] * w_e, axis=0)
            e_nrm = float(np.linalg.norm(e_vec))
            if e_nrm > 1e-8:
                e_vec = e_vec / e_nrm

            raw_events.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(on_k[t_on]), 4),
                "track_id": 1,
            })
            ev_embs.append(e_vec)

    if not raw_events:
        return ([], []) if return_both_clust else []

    # `E105-R1` Deterministic Post-Rounding Structural Invariant Enforcement!
    raw_events, ev_embs = _enforce_structural_invariants_r1(raw_events, ev_embs, min_dur_s=min_dur_s)
    if not raw_events:
        return ([], []) if return_both_clust else []

    order = sorted(range(len(raw_events)), key=lambda i: (raw_events[i]["onset_s"], raw_events[i]["pitch_midi"], raw_events[i]["offset_s"]))
    raw_events = [raw_events[i] for i in order]
    embs_mat = np.stack([ev_embs[i] for i in order], axis=0)
    on_arr = np.array([e["onset_s"] for e in raw_events], dtype=np.float64)
    off_arr = np.array([e["offset_s"] for e in raw_events], dtype=np.float64)

    if return_both_clust:
        tids_m = cluster_embeddings_v3(embs_mat, on_arr, off_arr, dist_thr=dist_thr, use_merge=True, merge_cos_thr=merge_cos_thr)
        tids_r = cluster_embeddings_v3(embs_mat, on_arr, off_arr, dist_thr=dist_thr, use_merge=False)
        ev_m = [{**e, "track_id": int(t)} for e, t in zip(raw_events, tids_m)]
        ev_r = [{**e, "track_id": int(t)} for e, t in zip(raw_events, tids_r)]
        return ev_m, ev_r

    tids = cluster_embeddings_v3(embs_mat, on_arr, off_arr, dist_thr=dist_thr, use_merge=use_merge, merge_cos_thr=merge_cos_thr)
    for e, tid in zip(raw_events, tids):
        e["track_id"] = int(tid)
    return raw_events


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = StereoHarmNetV3().to(dev).eval()
    n_par = sum(p.numel() for p in net.parameters())
    print(f"StereoHarmNetV3 params: {n_par:,} ({n_par / 1e6:.2f}M) on {dev}")
    rng = np.random.default_rng(105)
    w = rng.normal(0.0, 0.25, size=(44100 * 6, 2)).astype(np.float32)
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
    e1 = o1["track_emb"][0, 50]
    esw = osw["track_emb"][0, 50]
    d_emb_sim = float(torch.max(torch.abs((e1 @ e1.T) - (esw @ esw.T))))
    print(f"6.0s fwd: {t_fwd:.3f}s | scale_2x={d_scale:.2e} swap_on={d_swap_on:.2e} swap_fr={d_swap_fr:.2e} swap_emb_sim={d_emb_sim:.2e}")
