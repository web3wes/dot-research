#!/usr/bin/env python3
"""`H1-StereoHarmNet v3.1` — Strict `1`-Factor Clean Bridge (`v2` Precision/ARI + Proven `v3` Wins).

Exact surgical combination derived from Entry 105/107 evidence:
1. Retains `v2`'s proven `-40 dB` `336`-bin `9`-harmonic front-end (`StereoSCMFrontendV31`, exact `0.0`
   IEEE-754 `2x` & `L <-> R` symmetries), crisp `4`-block Axial backbone (`d_model=192`, `~2.35M` params ->
   fast GPU training & low-RAM CPU inference), and `v2`'s crisp trough-verified decoder (`on_thr=0.55`,
   `fr_thr=0.38`, `off_thr=0.50`, `dt_p >= 6`, `trough < 0.45`, PLUS `v2`'s exact physical `h=1..3`
   `SNR >= 2.5 dB` measured-only gate per `E105-R3`).
2. Stacks ONLY the three proven `v3` wins:
   - `E105-R1`: Post-rounding deterministic clamps (`same_pitch_overlaps == 0`, `short_lt_40ms == 0`, `nonpos_dur == 0`).
   - `E105-R2`: Deterministic outlier absorption + normalized centroid-cosine merge/`K`-estimator
     (`return_both_clust=True` -> exact `1`-factor `MERGED` vs `RAW` contrast on identical notes).
   - Trained on `synth_lab_v3.py` (`0 ms` true key-down onset clock + calibrated `8%` weak-fund + `16` families
     + `poly 1..14`) with ALL `4` of `v2`'s restored anti-retrigger / anti-tail / `4x`-harmonic / `[-0.10, 0.88]`
     embedding loss guards!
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

from stereo_frontend_v31 import (
    BINS_PER_SEMITONE,
    HOP_S,
    MIDI_LO,
    N_ANTI_CH,
    N_HARM,
    N_KEYS,
    N_SYM_CH,
    SR_DEFAULT,
    StereoSCMFrontendV31,
    gather_harmonic_stack_v31,
)


class AxialPitchTimeBlockV31(nn.Module):
    """Joint 88-Key Pitch Self-Attention + Temporal ConvNeXt / BiGRU."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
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


class StereoHarmNetV31(nn.Module):
    """Exact-Symmetry `v2`-Range `4`-Block 2D Axial Stereo Scene Transcriber (`~2.35M` params)."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        n_emb_sym: int = 10,
        n_emb_anti: int = 8,
        sr: int = SR_DEFAULT,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_emb_sym = int(n_emb_sym)
        self.n_emb_anti = int(n_emb_anti)
        self.frontend = StereoSCMFrontendV31(sr=sr, hop_s=HOP_S)

        in_ch = (N_SYM_CH + N_ANTI_CH) * N_HARM  # (15 + 6) * 9 = 189
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 80, kernel_size=1, bias=False),
            nn.GroupNorm(8, 80),
            nn.SiLU(),
            nn.Conv2d(80, 112, kernel_size=(3, 5), stride=(1, 1), padding=(1, 2), bias=False),
            nn.GroupNorm(8, 112),
            nn.SiLU(),
            nn.Conv2d(112, d_model, kernel_size=(3, 3), stride=(1, BINS_PER_SEMITONE), padding=(1, 0), bias=False),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        self.pitch_pos = nn.Parameter(torch.randn(1, 1, N_KEYS, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=1),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=True, dilation=1),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=4),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=True, dilation=1),
        ])
        self.out_norm = nn.LayerNorm(d_model)

        self.head_on = nn.Linear(d_model, 1)
        self.head_off = nn.Linear(d_model, 1)
        self.head_fr = nn.Linear(d_model, 1)
        nn.init.constant_(self.head_on.bias, -4.0)
        nn.init.constant_(self.head_off.bias, -4.0)
        nn.init.constant_(self.head_fr.bias, -2.5)

        self.anti_conv1 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=4, dilation=1, groups=d_model, bias=False)
        self.anti_gate1 = nn.Linear(d_model, d_model)
        self.anti_conv2 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=16, dilation=4, groups=d_model, bias=False)
        self.anti_gate2 = nn.Linear(d_model, d_model)
        self.anti_mix = nn.Linear(d_model, d_model, bias=False)
        self.head_emb_sym = nn.Linear(d_model, n_emb_sym, bias=False)
        self.head_emb_anti = nn.Linear(d_model, n_emb_anti, bias=False)

    def forward_features(self, x_sym: torch.Tensor, x_anti: torch.Tensor) -> Dict[str, torch.Tensor]:
        h_sym = gather_harmonic_stack_v31(x_sym)
        h_anti = gather_harmonic_stack_v31(x_anti)

        inp_pos = torch.cat([h_sym, h_anti], dim=1)
        inp_neg = torch.cat([h_sym, -h_anti], dim=1)
        B = inp_pos.shape[0]
        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt:
            inp_both = torch.cat([inp_pos, inp_neg], dim=0)
            z_both = torch.utils.checkpoint.checkpoint(self.stem, inp_both, use_reentrant=False)
            z_pos, z_neg = z_both[:B], z_both[B:]
        else:
            z_pos = self.stem(inp_pos)
            z_neg = self.stem(inp_neg)

        z_sym = 0.5 * (z_pos + z_neg)
        z_anti = 0.5 * (z_pos - z_neg)

        x = z_sym.permute(0, 2, 3, 1) + self.pitch_pos
        for blk in self.blocks:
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
        return {"onset_logit": on_logit, "offset_logit": off_logit, "frame_logit": fr_logit, "track_emb": emb}

    def forward(self, wav: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_sym, x_anti, s0_all = self.frontend.extract(wav)
        out = self.forward_features(x_sym, x_anti)
        out["s0_all"] = s0_all
        return out


def _parabolic_peak_offset(y_m1: float, y_0: float, y_p1: float) -> float:
    den = (y_m1 - 2.0 * y_0 + y_p1)
    if abs(den) < 1e-9:
        return 0.0
    delta = 0.5 * (y_m1 - y_p1) / den
    return float(max(-0.5, min(0.5, delta)))


def _compute_measured_snr_db(s0_med: np.ndarray, s0_long: np.ndarray, ki: int, f_on: int, f_off: int) -> float:
    """Exact `v2` direct unaltered-spectrum physical SNR (`h = 1..3`) enforcing `E105-R3` measured-only."""
    T, F_b = s0_med.shape
    s0 = s0_long if (MIDI_LO + ki) < 48 else s0_med
    t0 = max(0, f_on)
    t1 = min(T, max(f_on + 2, min(f_off, f_on + 8)))
    if t1 <= t0:
        return -20.0
    seg = np.mean(s0[t0:t1], axis=0)
    snrs = []
    for h in (1, 2, 3):
        b = int(round((ki + 12.0 * math.log2(h)) * BINS_PER_SEMITONE)) + 1
        if b < 2 or b >= F_b - 2:
            continue
        p_sig = float(np.max(seg[b - 1 : b + 2]))
        bg_idx = list(range(max(0, b - 8), max(0, b - 3))) + list(range(min(F_b, b + 4), min(F_b, b + 9)))
        if not bg_idx:
            continue
        p_bg = float(np.median(seg[bg_idx])) + 1e-12
        snrs.append(10.0 * math.log10((p_sig + 1e-12) / p_bg))
    return float(max(snrs)) if snrs else -20.0


def cluster_embeddings_v31(
    embs: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
    max_k: int = 6,
    dist_thr: float = 0.45,
    use_merge: bool = True,
    min_cluster_frac: float = 0.05,
    min_cluster_abs: int = 3,
    merge_cos_thr: float = 0.72,
) -> List[int]:
    """Deterministic `L <-> R`-invariant clustering with explicit `E105-R2` merge/`K`-estimator."""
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
        if n >= 8:
            min_sz = max(int(min_cluster_abs), int(math.ceil(float(min_cluster_frac) * n)))
            majors = [list(cl) for cl in clusters if len(cl) >= min_sz]
            minors = [list(cl) for cl in clusters if len(cl) < min_sz]
            if majors and minors:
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

    for _, idxs in by_p.items():
        idxs.sort(key=lambda i: (float(events[i]["onset_s"]), float(events[i]["offset_s"])))
        rounded = [[i, round(float(events[i]["onset_s"]), 4), round(float(events[i]["offset_s"]), 4)] for i in idxs]

        dedup: List[List[Any]] = []
        for item in rounded:
            if dedup and item[1] <= dedup[-1][1] + 0.002:
                if float(events[item[0]].get("conf", 0.0)) > float(events[dedup[-1][0]].get("conf", 0.0)):
                    dedup[-1] = item
                continue
            dedup.append(item)

        for k in range(len(dedup) - 1):
            nxt_on = dedup[k + 1][1]
            if dedup[k][2] >= nxt_on:
                dedup[k][2] = round(nxt_on - 0.001, 4)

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
def transcribe_waveform_v31(
    model: StereoHarmNetV31,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: Optional[int] = None,
    on_thr: float = 0.55,
    fr_thr: float = 0.38,
    off_thr: float = 0.50,
    min_dur_s: float = 0.040,
    snr_gate_db: float = 2.5,
    chunk_s: float = 12.0,
    dist_thr: float = 0.45,
    use_merge: bool = True,
    merge_cos_thr: float = 0.72,
    return_both_clust: bool = False,
) -> Any:
    """Transcribe stereo audio `(N, 2)` with `v2` crisp decoder + `E105-R1..R3` guarantees."""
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
            cache[fe_key] = StereoSCMFrontendV31(sr=sr_use, hop_s=HOP_S).to(device).eval()
        fe = cache[fe_key]

    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] * w[:, 0])) + float(np.mean(w[:, 1] * w[:, 1]))))
    if rms <= 1e-10:
        return ([], []) if return_both_clust else []
    w_norm = (w / rms).astype(np.float32)

    w_t = torch.from_numpy(w_norm).unsqueeze(0).to(device)
    x_sym, x_anti, s0_all = fe.extract(w_t)
    T = int(x_sym.shape[2])

    chunk_f = int(round(chunk_s / HOP_S))
    overlap_f = 150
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

    s0_med = s0_all[0, 1].cpu().numpy()
    s0_long = s0_all[0, 2].cpu().numpy()
    dur_clip = float(w.shape[0]) / float(sr_use)
    raw_events: List[Dict[str, Any]] = []
    ev_embs: List[np.ndarray] = []

    for ki in range(N_KEYS):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        # Exact `v2` crisp trough-verified NMS (`dt_p >= 6` = 60 ms, `trough < 0.45` — blocks vibrato retriggers!)
        peaks: List[int] = []
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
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

        # Exact `v2` conservative frame-emergence fallback for extreme slow-attack swells
        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= 0.55 and (t_scan == 0 or float(fr_k[t_scan - 1]) < 0.55):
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

            # `E105-R3` exact `v2` measured-only physical acoustic SNR verification (`>= 2.5 dB`)!
            if snr_gate_db > -99.0:
                snr_db = _compute_measured_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                if snr_db < float(snr_gate_db):
                    continue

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

    raw_events, ev_embs = _enforce_structural_invariants_r1(raw_events, ev_embs, min_dur_s=min_dur_s)
    if not raw_events:
        return ([], []) if return_both_clust else []

    order = sorted(range(len(raw_events)), key=lambda i: (raw_events[i]["onset_s"], raw_events[i]["pitch_midi"], raw_events[i]["offset_s"]))
    raw_events = [raw_events[i] for i in order]
    embs_mat = np.stack([ev_embs[i] for i in order], axis=0)
    on_arr = np.array([e["onset_s"] for e in raw_events], dtype=np.float64)
    off_arr = np.array([e["offset_s"] for e in raw_events], dtype=np.float64)

    if return_both_clust:
        tids_m = cluster_embeddings_v31(embs_mat, on_arr, off_arr, dist_thr=dist_thr, use_merge=True, merge_cos_thr=merge_cos_thr)
        tids_r = cluster_embeddings_v31(embs_mat, on_arr, off_arr, dist_thr=dist_thr, use_merge=False)
        ev_m = [{**e, "track_id": int(t)} for e, t in zip(raw_events, tids_m)]
        ev_r = [{**e, "track_id": int(t)} for e, t in zip(raw_events, tids_r)]
        return ev_m, ev_r

    tids = cluster_embeddings_v31(embs_mat, on_arr, off_arr, dist_thr=dist_thr, use_merge=use_merge, merge_cos_thr=merge_cos_thr)
    for e, tid in zip(raw_events, tids):
        e["track_id"] = int(tid)
    return raw_events


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = StereoHarmNetV31().to(dev).eval()
    n_par = sum(p.numel() for p in net.parameters())
    print(f"StereoHarmNetV31 params: {n_par:,} ({n_par / 1e6:.2f}M) on {dev}")
    rng = np.random.default_rng(107)
    w = rng.normal(0.0, 0.25, size=(44100 * 6, 2)).astype(np.float32)
    tw = torch.from_numpy(w).unsqueeze(0).to(dev)
    with torch.no_grad():
        o1 = net(tw)
        o2 = net(tw * 2.0)
        osw = net(tw[:, :, [1, 0]])
    print(f"scale_2x={float((o1['onset_logit']-o2['onset_logit']).abs().max()):.2e} swap_on={float((o1['onset_logit']-osw['onset_logit']).abs().max()):.2e}")
