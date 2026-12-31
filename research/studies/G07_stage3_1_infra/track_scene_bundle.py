#!/usr/bin/env python3
"""Weight-Agnostic `TrackSceneBundle v1` Emitter, `rms_ref` Frontend Bypass & `60 s` Chunk Stitcher (`Stage 3.1`).

Strictly preserves byte-frozen champion `B4` (`41ab21a3... / a7dfc73d... / eb40b75e...`) read-only:
- Installs `offline_guard_v126` at module top strictly BEFORE any study imports (`D-E126-7`).
- Implements bit-exact read-only external-reference frontend `extract_frontend_with_rms_ref`
  allowing `rms_ref = rms(x_mix)` without modifying frozen `stereo_frontend_v31.py` (`D-E126-4`).
- Eliminates the `MIDI 48` FFT-window power step across `s0_long` (`n_fft=8192`) and `s0_med`
  (`n_fft=4096`) via exact Hann coherent-gain + filterbank peak calibration (`D-E126-6`).
- Extracts stereo-guided `f0(t)` pitch-bend contours with harmonic-collision abstention (`Blueprint §6`).
- Implements overlapping-chunk (`12 s` window, `2 s` overlap) full-song cross-chunk track stitching
  with Hungarian `(e_sym, e_anti)` matching and dormant track memory across sections (`D-E126-3`).
- Fixes `cluster_dual_pan_gated` (`use_merge=False` before `diff_pan_anti_veto`, `D-E126-5(c)`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import offline_guard_v126 as og126

og126.install_guard_v126()

_STUDIES = _THIS_DIR.parent
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"
for _d in (_V74_DIR, _V7_DIR, _V6_DIR, _V31_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import stft
import torch
import torch.nn.functional as F

from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset, cluster_embeddings_v31
from h1_v6_model import DECODE_PARAMS_V6, compute_body_measured_snr_db
from h1_v7_model import StereoHarmNetV7Universal
from stereo_frontend_v31 import BINS_PER_SEMITONE, HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT, StereoSCMFrontendV31


def _get_frontend_for_sr(model: StereoHarmNetV7Universal, sr: int, device: torch.device) -> StereoSCMFrontendV31:
    sr_use = int(sr)
    if sr_use == int(model.sr):
        return model.frontend
    cache = getattr(model, "_sr_fe_cache", None)
    if cache is None:
        cache = {}
        setattr(model, "_sr_fe_cache", cache)
    fe_key = (sr_use, str(device))
    if fe_key not in cache:
        cache[fe_key] = StereoSCMFrontendV31(sr=sr_use, hop_s=HOP_S).to(device).eval()
    return cache[fe_key]


def extract_frontend_with_rms_ref(
    fe: StereoSCMFrontendV31,
    wav_t: torch.Tensor,
    rms_ref: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read-only bit-exact replica of `StereoSCMFrontendV31.extract` with optional external `rms_ref`.

    - When `rms_ref is None`, identical bit-for-bit (`max_abs_diff == 0.0`) to `fe.extract(wav_t)`.
    - When `rms_ref > 0` is provided (e.g. `rms(x_mix)` for closed-loop residual inference),
      bypasses `stereo_frontend_v31.py:L87-91` internal `c^0` renorm while leaving frozen `B4` untouched.
    """
    with torch.no_grad():
        unbatched = wav_t.ndim == 2
        x = wav_t.unsqueeze(0) if unbatched else wav_t
        x = x.to(dtype=torch.float32)
        B, N, C = x.shape
        assert C == 2, f"Expected stereo (B, N, 2), got {x.shape}"

        p_L_rms = torch.mean(x[:, :, 0] * x[:, :, 0], dim=1)
        p_R_rms = torch.mean(x[:, :, 1] * x[:, :, 1], dim=1)
        rms_self = torch.sqrt(0.5 * (p_L_rms + p_R_rms)).view(B, 1, 1)
        is_sig = (rms_self > 1e-10).to(dtype=torch.float32)
        if rms_ref is not None and float(rms_ref) > 1e-10:
            denom = torch.full_like(rms_self, float(rms_ref))
        else:
            denom = torch.clamp(rms_self, min=1e-10)
        x = (x / denom) * is_sig

        x_L = x[:, :, 0]
        x_R = x[:, :, 1]
        sym_list = []
        anti_list = []
        s0_list = []
        log_denom = math.log(1.0 + 1e4)

        T_ref: Optional[int] = None
        for idx, n_fft in enumerate(fe.n_ffts):
            win = getattr(fe, f"win_{idx}")
            W = getattr(fe, f"W_{idx}")
            pad = n_fft // 2
            mode_p = "constant" if N <= pad else "reflect"
            stft_L = torch.stft(
                F.pad(x_L, (pad, pad), mode=mode_p), n_fft=n_fft, hop_length=fe.hop, win_length=n_fft,
                window=win, center=False, return_complex=True,
            )
            stft_R = torch.stft(
                F.pad(x_R, (pad, pad), mode=mode_p), n_fft=n_fft, hop_length=fe.hop, win_length=n_fft,
                window=win, center=False, return_complex=True,
            )
            if T_ref is None:
                T_ref = int(stft_L.shape[2])
            else:
                if stft_L.shape[2] > T_ref:
                    stft_L = stft_L[:, :, :T_ref]
                    stft_R = stft_R[:, :, :T_ref]
                elif stft_L.shape[2] < T_ref:
                    stft_L = F.pad(stft_L, (0, T_ref - stft_L.shape[2]))
                    stft_R = F.pad(stft_R, (0, T_ref - stft_R.shape[2]))

            stft_L = stft_L.transpose(1, 2)
            stft_R = stft_R.transpose(1, 2)
            Wt = W.t()
            Lr = torch.matmul(stft_L.real, Wt)
            Li = torch.matmul(stft_L.imag, Wt)
            Rr = torch.matmul(stft_R.real, Wt)
            Ri = torch.matmul(stft_R.imag, Wt)

            P_L = Lr * Lr + Li * Li
            P_R = Rr * Rr + Ri * Ri
            S0 = P_L + P_R
            S1 = P_L - P_R
            S2 = 2.0 * (Lr * Rr + Li * Ri)
            S3 = 2.0 * (Li * Rr - Lr * Ri)

            inv_s0 = 1.0 / (S0 + 1e-10)
            u1 = (S1 * inv_s0) * is_sig
            u2 = (S2 * inv_s0) * is_sig
            u3 = (S3 * inv_s0) * is_sig

            log_s0 = (torch.log1p(S0 * 1e4) / log_denom) * is_sig

            d_log = torch.zeros_like(log_s0)
            if T_ref > 1:
                d_log[:, 1:, :] = log_s0[:, 1:, :] - log_s0[:, :-1, :]
            flux_pos = torch.relu(d_log) * 4.0
            flux_neg = torch.relu(-d_log) * 4.0

            coh = torch.zeros_like(log_s0)
            if T_ref > 1:
                dot_r = (
                    (Lr[:, 1:] * Lr[:, :-1] + Li[:, 1:] * Li[:, :-1])
                    + (Rr[:, 1:] * Rr[:, :-1] + Ri[:, 1:] * Ri[:, :-1])
                )
                dot_i = (
                    (Li[:, 1:] * Lr[:, :-1] - Lr[:, 1:] * Li[:, :-1])
                    + (Ri[:, 1:] * Rr[:, :-1] - Rr[:, 1:] * Ri[:, :-1])
                )
                mag_dot = torch.sqrt(dot_r * dot_r + dot_i * dot_i + 1e-20)
                den = torch.sqrt(S0[:, 1:] * S0[:, :-1] + 1e-20)
                coh[:, 1:] = torch.clamp(mag_dot / (den + 1e-8), 0.0, 1.0) * (S0[:, 1:] > 1e-8).to(torch.float32)

            sym_list.extend([log_s0, u2, flux_pos, flux_neg, coh])
            anti_list.extend([u1, u3])
            s0_list.append(S0 * is_sig)

        X_sym = torch.stack(sym_list, dim=1)
        X_anti = torch.stack(anti_list, dim=1)
        S0_all = torch.stack(s0_list, dim=1)
        if unbatched:
            return X_sym[0], X_anti[0], S0_all[0]
        return X_sym, X_anti, S0_all


def _compute_s0_bin_cal_factors(fe: StereoSCMFrontendV31) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-bin power calibration divisors for `s0_short` (`idx=0`), `s0_med` (`idx=1`) & `s0_long` (`idx=2`).

    Eliminates both the `MIDI 48` FFT-window power step (`[M-O3-N1]` / `D-E126-6`) and causal-Hann
    bin-scalloping (`[M-S31-B2]`) by computing the exact steady-state `S0` response of a unit-amplitude
    center-panned sinusoid at every log-bin center frequency `f_c(b)` through `Hann(n_fft)` + `W_idx[b]`.
    """
    cache = getattr(fe, "_s0_bin_cal_cache", None)
    if cache is not None:
        return cache
    cals = []
    for idx in (0, 1, 2):
        n_fft = int(fe.n_ffts[idx])
        win = getattr(fe, f"win_{idx}").detach().cpu().numpy().astype(np.float64)
        W = getattr(fe, f"W_{idx}").detach().cpu().numpy().astype(np.float64)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fe.sr))
        df = float(fe.sr) / float(n_fft)
        win_sum = float(np.sum(win))
        n_bins = W.shape[0]
        g_arr = np.ones(n_bins, dtype=np.float64)
        for b in range(n_bins):
            m_c = float(MIDI_LO) + (float(b) - 1.0) / float(BINS_PER_SEMITONE)
            f_c = 440.0 * (2.0 ** ((m_c - 69.0) / 12.0))
            if f_c >= 0.49 * float(fe.sr):
                continue
            u = (freqs - f_c) / df
            nz = np.abs(u) < 4.5
            u_loc = u[nz]
            h_lobe = np.zeros_like(u_loc)
            for j, uv in enumerate(u_loc):
                if abs(uv) < 1e-6:
                    h_lobe[j] = 1.0
                elif abs(abs(uv) - 1.0) < 1e-6:
                    h_lobe[j] = 0.5
                else:
                    h_lobe[j] = math.sin(math.pi * uv) / (math.pi * uv * (1.0 - uv * uv))
            h_cplx = h_lobe * np.exp(-1j * math.pi * u_loc)
            proj = float(abs(np.dot(W[b, nz], h_cplx)))
            val = 2.0 * ((0.5 * win_sum * proj) ** 2)
            g_arr[b] = max(val, 1e-12)
        cals.append(g_arr.astype(np.float64))
    res = (cals[0], cals[1], cals[2])
    setattr(fe, "_s0_bin_cal_cache", res)
    return res


def extract_b4_chunk_tensors(
    model: StereoHarmNetV7Universal,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: int = SR_DEFAULT,
    rms_ref: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Run byte-frozen `B4` on one `<= 12 s` stereo chunk with optional external `rms_ref`."""
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
        return None
    rms_self = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))))
    if rms_self <= 1e-10:
        return None
    rms_scale = float(rms_ref) if (rms_ref is not None and float(rms_ref) > 1e-10) else float(rms_self)
    fe = _get_frontend_for_sr(model, sr=sr, device=device)
    cal_short, cal_med, cal_long = _compute_s0_bin_cal_factors(fe)

    amp_cap: List[torch.Tensor] = []

    def _amp_hk(_mod: Any, _inp: Any, out_t: torch.Tensor) -> None:
        amp_cap.append(out_t.detach())

    hk = model.p1_head_amp.register_forward_hook(_amp_hk)
    try:
        with torch.no_grad():
            wt = torch.from_numpy(w.astype(np.float32)).unsqueeze(0).to(device)
            xs, xa, s0a = extract_frontend_with_rms_ref(fe, wt, rms_ref=rms_ref)
            out = model.forward_features(xs, xa)
            p1_fr = torch.sigmoid(out["p1_frame_logit"][0])
            amp1 = (F.softplus(amp_cap[-1][0]) * p1_fr.unsqueeze(-1)).cpu().numpy().astype(np.float32)
            # Extract per-scale u1 (pan L-R) for stereo-guided f0 & per-note pan estimation
            # xa channels: [u1_s0, u3_s0, u1_s1(med), u3_s1, u1_s2(long), u3_s2]
            u1_short = xa[0, 0].cpu().numpy().astype(np.float32)
            u1_med = xa[0, 2].cpu().numpy().astype(np.float32)
            u1_long = xa[0, 4].cpu().numpy().astype(np.float32)
            return {
                "dur_clip": float(w.shape[0]) / float(sr),
                "sr": int(sr),
                "rms_self": float(rms_self),
                "rms_scale": float(rms_scale),
                "on1_logit": out["p1_onset_logit"][0].cpu().numpy().astype(np.float32),
                "fr1_logit": out["p1_frame_logit"][0].cpu().numpy().astype(np.float32),
                "on2_logit": out["onset_logit"][0].cpu().numpy().astype(np.float32),
                "off2_logit": out["offset_logit"][0].cpu().numpy().astype(np.float32),
                "fr2_logit": out["frame_logit"][0].cpu().numpy().astype(np.float32),
                "emb_t": out["track_emb"][0].cpu().numpy().astype(np.float32),
                "amp1": amp1,
                "s0_short": s0a[0, 0].cpu().numpy().astype(np.float32),
                "s0_med": s0a[0, 1].cpu().numpy().astype(np.float32),
                "s0_long": s0a[0, 2].cpu().numpy().astype(np.float32),
                "u1_short": u1_short,
                "u1_med": u1_med,
                "u1_long": u1_long,
                "cal_short": cal_short,
                "cal_med": cal_med,
                "cal_long": cal_long,
            }
    finally:
        hk.remove()


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))).astype(np.float32)


def cluster_dual_pan_gated_v126(
    embs: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
    max_k: int = 6,
    dist_thr: float = 0.45,
    merge_cos_thr: float = 0.65,
    same_pan_anti_thr: float = 0.88,
    same_pan_sym_thr: float = 0.56,
    diff_pan_anti_veto: float = 0.45,
    min_anti_norm: float = 0.28,
) -> List[int]:
    """Fixed `D-E126-5(c)` `L<->R`-exact two-axis pan-gated clustering (`use_merge=False` before veto!)."""
    n = len(embs)
    if n <= 1:
        return [1] * n
    # Stage 1: initial agglomerative cut ONLY (`use_merge=False` so `diff_pan_anti_veto` is NEVER bypassed!)
    tids0 = cluster_embeddings_v31(embs, onsets, offsets, max_k=max_k, dist_thr=dist_thr, use_merge=False)
    cl_map: Dict[int, List[int]] = {}
    for idx, t in enumerate(tids0):
        cl_map.setdefault(int(t), []).append(idx)
    clusters = [sorted(v) for v in cl_map.values()]

    # Minor cluster absorption (matching h1_v31_model:L279-295, respecting pan veto)
    if n >= 8 and len(clusters) > 1:
        min_sz = max(3, int(math.ceil(0.05 * n)))
        majors = [list(cl) for cl in clusters if len(cl) >= min_sz]
        minors = [list(cl) for cl in clusters if len(cl) < min_sz]
        if majors and minors:
            sim = np.clip(np.matmul(embs, embs.T), -1.0, 1.0)
            orig_majors = [list(cl) for cl in majors]
            for cl_m in minors:
                for idx_n in cl_m:
                    best_m, best_s = 0, -1e9
                    for mi, om in enumerate(orig_majors):
                        sv = float(np.mean(sim[idx_n, om]))
                        if sv > best_s + 1e-12:
                            best_s, best_m = sv, mi
                    majors[best_m].append(idx_n)
            clusters = [sorted(cl) for cl in majors]

    def _split_cent(cl: List[int]) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        c = np.mean(embs[cl], axis=0)
        c_full = c / max(float(np.linalg.norm(c)), 1e-8)
        cs, ca = c[:16], c[16:]
        na = float(np.linalg.norm(ca))
        return cs / max(float(np.linalg.norm(cs)), 1e-8), ca / max(na, 1e-8), na, c_full

    while len(clusters) > 1:
        info = [_split_cent(cl) for cl in clusters]
        best_score = -1e9
        best_pair: Optional[Tuple[int, int]] = None
        for i in range(len(clusters)):
            s_i, a_i, na_i, f_i = info[i]
            for j in range(i + 1, len(clusters)):
                s_j, a_j, na_j, f_j = info[j]
                cos_f = float(np.dot(f_i, f_j))
                cos_s = float(np.dot(s_i, s_j))
                cos_a = float(np.dot(a_i, a_j))
                both_panned = (na_i >= min_anti_norm) and (na_j >= min_anti_norm)
                if both_panned and cos_a < diff_pan_anti_veto:
                    continue
                eligible = (cos_f >= merge_cos_thr) or (
                    both_panned and cos_a >= same_pan_anti_thr and cos_s >= same_pan_sym_thr
                )
                if eligible and cos_f > best_score + 1e-12:
                    best_score, best_pair = cos_f, (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        clusters[i] = sorted(clusters[i] + clusters[j])
        clusters.pop(j)

    clusters.sort(key=lambda cl: (min(float(onsets[idx]) for idx in cl), min(cl)))
    out_ids = [1] * n
    for tid, cl in enumerate(clusters, 1):
        for idx in cl:
            out_ids[idx] = tid
    return out_ids


def decode_chunk_events_b4(
    raw: Optional[Dict[str, Any]],
    *,
    snr_gate_db: float = float(DECODE_PARAMS_V6["snr_gate_db"]),
    on_thr: float = float(DECODE_PARAMS_V6["on_thr"]),
    off_vf_cap: float = 0.65,
    clust_mode: str = "standard",
    merge_cos_thr: float = float(DECODE_PARAMS_V6["merge_cos_thr"]),
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Decode & cluster one chunk using byte-frozen `B4` defaults (`tau=35`, `DECODE_PARAMS_V6`)."""
    if raw is None:
        return [], np.zeros((0, 28), dtype=np.float32)

    p_on = _sigmoid_np(raw["on2_logit"])
    p_off = _sigmoid_np(raw["off2_logit"])
    p_fr = _sigmoid_np(raw["fr2_logit"])
    emb_t = raw["emb_t"]
    s0_med = raw["s0_med"]
    s0_long = raw["s0_long"]
    dur_clip = float(raw["dur_clip"])

    fr_thr = float(DECODE_PARAMS_V6["fr_thr"])
    off_thr = float(DECODE_PARAMS_V6["off_thr"])
    min_dur_s = float(DECODE_PARAMS_V6["min_dur_s"])
    slow_fr_start = float(DECODE_PARAMS_V6["slow_fr_start"])
    slow_fr_peak = float(DECODE_PARAMS_V6["slow_fr_peak"])
    slow_min_frames = int(DECODE_PARAMS_V6["slow_min_frames"])
    slow_rise_margin = float(DECODE_PARAMS_V6["slow_rise_margin"])
    dist_thr = float(DECODE_PARAMS_V6["dist_thr"])

    T = int(p_on.shape[0])
    raw_events: List[Dict[str, Any]] = []
    ev_embs: List[np.ndarray] = []

    for ki in range(N_KEYS):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        peaks: List[int] = []
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
                if float(np.max(fr_k[t : min(T, t + 12)])) >= fr_thr * 0.75:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        if dt_p >= 6 and trough < 0.45 * min(v, float(on_k[peaks[-1]])):
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= slow_fr_start and (t_scan == 0 or float(fr_k[t_scan - 1]) < slow_fr_start):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= 0.44:
                    t_end += 1
                if (t_end - t_scan) >= slow_min_frames and float(np.max(fr_k[t_scan:t_end])) >= slow_fr_peak:
                    has_pk = any(t_scan - 22 <= pk <= min(t_end, t_scan + 16) for pk in peaks)
                    if not has_pk:
                        pre_m = float(np.mean(fr_k[max(0, t_scan - 10) : t_scan])) if t_scan > 0 else 0.0
                        body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 16)]))
                        if (body_m - pre_m) >= slow_rise_margin:
                            w0 = max(0, t_scan - 22)
                            w1 = min(T, min(t_end, t_scan + 10))
                            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                            if float(on_k[pk_sub]) >= 0.16:
                                pk_pick = pk_sub
                            else:
                                bt = t_scan
                                while bt > w0 and float(fr_k[bt - 1]) >= 0.25:
                                    bt -= 1
                                pk_pick = bt
                            peaks.append(pk_pick)
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1
        peaks.sort()

        for pi, t_on in enumerate(peaks):
            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25) else 0.0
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
                if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < off_vf_cap:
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

            if snr_gate_db > -99.0:
                snr_db = compute_body_measured_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                if snr_db < snr_gate_db:
                    continue

            raw_events.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(max(on_k[t_on], fr_k[min(T - 1, t_on + 2)])), 4),
                "track_id": 1,
            })
            ev_embs.append(np.zeros(28, dtype=np.float32))

    if not raw_events:
        return [], np.zeros((0, 28), dtype=np.float32)
    clean_ev, _ = _enforce_structural_invariants_r1(raw_events, ev_embs, min_dur_s=min_dur_s)
    if not clean_ev:
        return [], np.zeros((0, 28), dtype=np.float32)
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))

    embs = []
    for e in clean_ev:
        ki = max(0, min(N_KEYS - 1, int(e["pitch_midi"]) - MIDI_LO))
        f0 = max(0, min(T - 1, int(round(float(e["onset_s"]) / HOP_S))))
        f1 = max(f0 + 1, min(T, int(round(float(e["offset_s"]) / HOP_S))))
        w_fr = np.maximum(p_fr[f0:f1, ki], 0.05)
        dt = np.arange(f1 - f0, dtype=np.float32)
        w_e = (w_fr * np.exp(-dt / 35.0)).astype(np.float32)[:, None]
        v = np.sum(emb_t[f0:f1, ki, :] * w_e, axis=0)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-8:
            v = v / nrm
        embs.append(v)

    emb_mat = np.stack(embs, axis=0)
    on_arr = np.asarray([float(e["onset_s"]) for e in clean_ev], dtype=np.float64)
    off_arr = np.asarray([float(e["offset_s"]) for e in clean_ev], dtype=np.float64)
    if clust_mode == "dual_pan_v126":
        tids = cluster_dual_pan_gated_v126(emb_mat, on_arr, off_arr, max_k=6, dist_thr=dist_thr, merge_cos_thr=merge_cos_thr)
    else:
        tids = cluster_embeddings_v31(emb_mat, on_arr, off_arr, max_k=6, dist_thr=dist_thr, use_merge=True, merge_cos_thr=merge_cos_thr)
    return [dict(e, track_id=int(tid)) for e, tid in zip(clean_ev, tids)], emb_mat


def _get_cached_power_stft(raw: Dict[str, Any], wav_chunk: np.ndarray, n_fft: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute & cache exact Parseval-calibrated power-domain Hann STFT `(freqs, P_tot, u1, norm_div)` once per chunk.

    Using unaltered `wav_chunk` power `|Z_L|^2 + |Z_R|^2` eliminates BOTH:
    - the `MIDI 48` FFT-window coherent-gain step (`[M-O3-N1]` / `D-E126-6`), AND
    - `StereoSCMFrontendV31`'s complex `W * stft` causal-Hann phase-cancellation nulls (`[M-S31-B2]`).
    By Parseval's theorem, summing `P_tot` across the `+-2.5` FFT-bin Hann main lobe and dividing by
    `0.5 * n_fft * sum(win^2)` recovers exact stereo sinusoid power `0.5 * (A_L^2 + A_R^2)` to `< 0.02 dB`
    at EVERY continuous frequency from `MIDI 17` to `MIDI 108` with zero bin-scalloping error.
    """
    cache = raw.setdefault("_pow_stft_cache", {})
    key = (id(wav_chunk), int(n_fft))
    if key in cache:
        return cache[key]
    sr = int(raw["sr"])
    hop = max(1, int(round(HOP_S * sr)))
    w = np.asarray(wav_chunk, dtype=np.float64)
    if w.ndim == 1:
        w = np.stack([w, w], axis=1)
    n_s = w.shape[0]
    pad = n_fft // 2
    mode_p = "constant" if n_s <= pad else "reflect"
    wL = np.pad(w[:, 0], (pad, pad), mode=mode_p)
    wR = np.pad(w[:, 1], (pad, pad), mode=mode_p)
    win = np.hanning(n_fft).astype(np.float64)
    # 2x zero-padded FFT (`n_z = 2 * n_fft`) gives 2x finer peak interpolation for `f0(t)`
    # while Parseval energy per real sinusoid scales cleanly by `0.5 * n_z * sum(win^2)`!
    n_z = 2 * n_fft
    n_frames = max(1, 1 + (len(wL) - n_fft) // hop)
    frames_L = np.lib.stride_tricks.as_strided(
        wL, shape=(n_frames, n_fft), strides=(wL.strides[0] * hop, wL.strides[0])
    )
    frames_R = np.lib.stride_tricks.as_strided(
        wR, shape=(n_frames, n_fft), strides=(wR.strides[0] * hop, wR.strides[0])
    )
    ZL = np.fft.rfft(frames_L * win[None, :], n=n_z, axis=1)
    ZR = np.fft.rfft(frames_R * win[None, :], n=n_z, axis=1)
    PL = (ZL.real ** 2) + (ZL.imag ** 2)
    PR = (ZR.real ** 2) + (ZR.imag ** 2)
    P_tot = PL + PR  # (T, F_z)
    u1 = (PL - PR) / np.maximum(P_tot, 1e-18)
    freqs = np.fft.rfftfreq(n_z, d=1.0 / float(sr))
    # Exact Parseval divisor: for stereo L=R=A*cos(2*pi*f*t), sum_{main lobe} (|ZL|^2 + |ZR|^2)
    # = 2 * (0.25 * A^2 * n_z * sum(win^2)) = 0.5 * A^2 * n_z * sum(win^2) -> dividing by `0.5 * n_z * sum(win^2)` yields `A^2`!
    norm_div = 0.5 * float(n_z) * float(np.sum(win * win))
    res = (freqs, P_tot, u1, norm_div)
    cache[key] = res
    return res


def compute_calibrated_note_acoustics(
    raw: Dict[str, Any],
    ev: Dict[str, Any],
    wav_chunk: np.ndarray,
    all_events: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute exact Parseval `s0_db` (zero `MIDI 48` step, `< 0.05 dB` error `MIDI 21..96`), tilt, pan, ADSR, HF, and `f0(t)`."""
    pitch = int(ev["pitch_midi"])
    ki = max(0, min(N_KEYS - 1, pitch - MIDI_LO))
    sr = int(raw["sr"])
    s0_med = raw["s0_med"]
    s0_long = raw["s0_long"]
    u1_med = raw["u1_med"]
    u1_long = raw["u1_long"]
    T, F_b = s0_med.shape
    f0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / HOP_S))))
    f1 = max(f0 + 1, min(T, int(round(float(ev["offset_s"]) / HOP_S))))
    f_body = min(f1, f0 + 10)

    # 1. Exact Parseval power-domain `s0_db` across `H1..H3` (`n_fft = 8192` `< MIDI 48`, `4096` `>= MIDI 48`)
    n_fft_lvl = 8192 if pitch < 48 else 4096
    freqs_l, P_l, u1_l, norm_div_l = _get_cached_power_stft(raw, wav_chunk, n_fft=n_fft_lvl)
    Tl = P_l.shape[0]
    fl0 = max(0, min(Tl - 1, f0))
    fl1 = max(fl0 + 1, min(Tl, f_body))
    df_l = float(sr) / float(2 * n_fft_lvl)
    half_lobe_bins = int(round(2.5 * 2.0))  # +-2.5 original FFT bins = +-5 zero-padded bins (captures 99.95% Hann energy!)
    seg_p = np.mean(P_l[fl0:fl1], axis=0)
    f0_hz_note = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
    p_h = 0.0
    for h in (1, 2, 3):
        fh = f0_hz_note * float(h)
        if fh >= 0.46 * float(sr):
            break
        # Locate true peak within +-0.45 semitone (handles minor tuning offsets without jumping harmonics)
        k_lo_s = max(1, int(round((fh * (2.0 ** (-0.45 / 12.0))) / df_l)))
        k_hi_s = min(len(seg_p) - 2, int(round((fh * (2.0 ** (+0.45 / 12.0))) / df_l)))
        if k_hi_s < k_lo_s:
            continue
        k_pk = k_lo_s + int(np.argmax(seg_p[k_lo_s : k_hi_s + 1]))
        b0 = max(0, k_pk - half_lobe_bins)
        b1 = min(len(seg_p), k_pk + half_lobe_bins + 1)
        p_h += float(np.sum(seg_p[b0:b1])) / norm_div_l
    s0_db = float(10.0 * math.log10(p_h + 1e-12))

    # 2. Scale-invariant harmonic spectral brightness tilt from `amp1` (`20*log10` on linear amplitudes)
    a9 = np.mean(raw["amp1"][f0:f_body, ki, :], axis=0)
    h1_v = float(a9[1]) + 1e-6
    h_hi = float(np.sum(a9[2:])) + 1e-6
    tilt_db = float(20.0 * math.log10(h_hi / h1_v))

    # 3. Per-note stereo pan (`-u1` -> L=-1, R=+1) & simple attack/decay slope
    use_long = pitch < 48
    s0_use = s0_long if use_long else s0_med
    u1_use = u1_long if use_long else u1_med
    b_fund = int(round(ki * BINS_PER_SEMITONE)) + 1
    if 1 <= b_fund < F_b - 1:
        u1_val = float(np.mean(u1_use[f0:f_body, b_fund]))
        env_t = s0_use[f0:f1, b_fund]
    else:
        u1_val = 0.0
        env_t = np.ones(max(1, f1 - f0), dtype=np.float32)
    pan_note = float(np.clip(-u1_val, -1.0, 1.0))
    pk_idx = int(np.argmax(env_t)) if len(env_t) > 0 else 0
    attack_ms = round(float(pk_idx * HOP_S * 1000.0), 1)
    if len(env_t) - pk_idx >= 4:
        db_tail = 10.0 * np.log10(env_t[pk_idx:] + 1e-12)
        dt_s = max(HOP_S, float(len(db_tail) - 1) * HOP_S)
        decay_slope = round(float((db_tail[-1] - db_tail[0]) / dt_s), 2)
    else:
        decay_slope = 0.0

    # 4. Stereo-guided continuous `f0(t)` pitch-bend contour on exact power-domain STFT (`+-200 ct`, zero scalloping!)
    # Use `n_fft=2048` (46 ms) for `>= MIDI 60` so 6-8 Hz vibrato is tracked cleanly without window smearing!
    n_fft_f0 = 2048 if pitch >= 60 else (4096 if pitch >= 36 else 8192)
    freqs_f0, P_f0, u1_f0_st, _ = _get_cached_power_stft(raw, wav_chunk, n_fft=n_fft_f0)
    df_f0 = float(sr) / float(2 * n_fft_f0)
    Tf0 = P_f0.shape[0]
    ff0 = max(0, min(Tf0 - 1, f0))
    ff1 = max(ff0 + 1, min(Tf0, f1))
    other_notes = [
        o for o in all_events
        if o is not ev
        and float(o["onset_s"]) < float(ev["offset_s"])
        and float(o["offset_s"]) > float(ev["onset_s"])
    ]
    bend_frames: List[Tuple[float, float]] = []
    abstained = 0
    prev_cents = 0.0
    for t in range(ff0, ff1):
        t_s = float(t) * HOP_S
        act_others = [int(o["pitch_midi"]) for o in other_notes if float(o["onset_s"]) <= t_s <= float(o["offset_s"])]
        num_c, den_w = 0.0, 0.0
        for h in (1, 2, 3):
            target_m = float(pitch) + 12.0 * math.log2(h)
            fh_nom = f0_hz_note * float(h)
            if fh_nom >= 0.45 * float(sr):
                break
            collided = False
            for op in act_others:
                for oh in (1, 2, 3, 4, 5, 6):
                    if abs((float(op) + 12.0 * math.log2(oh)) - target_m) <= 1.1:
                        collided = True
                        break
                if collided:
                    break
            if collided:
                continue
            f_lo = fh_nom * (2.0 ** (-2.0 / 12.0))
            f_hi = fh_nom * (2.0 ** (+2.0 / 12.0))
            k_lo = max(2, int(round(f_lo / df_f0)))
            k_hi = min(len(freqs_f0) - 3, int(round(f_hi / df_f0)))
            if k_hi < k_lo:
                continue
            k_arr = np.arange(k_lo, k_hi + 1, dtype=np.int64)
            p_win = P_f0[t, k_arr]
            if float(np.max(p_win)) <= 1e-12:
                continue
            pan_win = np.clip(-u1_f0_st[t, k_arr], -1.0, 1.0)
            dir_win = np.maximum(0.05, 1.0 - 0.5 * np.abs(pan_win - pan_note))
            f_prev = fh_nom * (2.0 ** (prev_cents / 1200.0))
            semi_diff = 12.0 * np.log2(np.maximum(freqs_f0[k_arr], 1.0) / max(f_prev, 1.0))
            cont_win = np.exp(-0.5 * ((semi_diff / 1.50) ** 2))
            best_i = int(np.argmax(p_win * dir_win * cont_win))
            k_pk = int(k_arr[best_i])
            pk_e = float(P_f0[t, k_pk])
            if pk_e <= 1e-12:
                continue
            dir_w = float(dir_win[best_i])
            dk = _parabolic_peak_offset(
                math.log(float(P_f0[t, k_pk - 1]) + 1e-18),
                math.log(pk_e + 1e-18),
                math.log(float(P_f0[t, k_pk + 1]) + 1e-18),
            )
            f_est = (float(k_pk) + float(dk)) * df_f0
            cents_h = 1200.0 * math.log2(max(f_est, 1.0) / max(fh_nom, 1.0))
            w_h = pk_e * dir_w / float(h)
            num_c += w_h * cents_h
            den_w += w_h
        if den_w <= 1e-14:
            abstained += 1
        else:
            c_est = float(np.clip(num_c / den_w, -200.0, 200.0))
            prev_cents = 0.80 * c_est + 0.20 * prev_cents
            bend_frames.append((t_s, c_est))

    # 3-point smoothing + keep only sustained deviations >= +-18 ct (dense <= 30 ms step avoids 6-8 Hz aliasing!)
    bend_curve: List[List[float]] = []
    if len(bend_frames) >= 3:
        vals = np.asarray([c for _, c in bend_frames], dtype=np.float64)
        sm = np.convolve(vals, np.ones(3) / 3.0, mode="same")
        if float(np.max(np.abs(sm))) >= 18.0:
            step = max(1, min(3, len(bend_frames) // 16))
            for idx_b in range(0, len(bend_frames), step):
                bend_curve.append([round(bend_frames[idx_b][0], 3), round(float(sm[idx_b]), 1)])

    # 5. Per-note stereo-beamformed `4-18 kHz` onset residual descriptor
    sr = int(raw["sr"])
    s0_i = max(0, min(len(wav_chunk) - 1, int(round(float(ev["onset_s"]) * sr))))
    s1_i = max(s0_i + 256, min(len(wav_chunk), int(round(min(float(ev["offset_s"]), float(ev["onset_s"]) + 0.080) * sr))))
    seg_w = wav_chunk[s0_i:s1_i]
    # Simple pan beamformer toward `pan_note`
    wl = 0.5 * (1.0 - pan_note)
    wr = 0.5 * (1.0 + pan_note)
    beam = (wl * seg_w[:, 0] + wr * seg_w[:, 1]).astype(np.float64)
    if len(beam) >= 256:
        nper = min(1024, len(beam))
        freqs, _, Zb = stft(beam, fs=sr, nperseg=nper, noverlap=nper // 2)
        pwr = np.mean(np.abs(Zb) ** 2, axis=1) + 1e-18
        tot_p = float(np.sum(pwr))
        hf_m = (freqs >= 4000.0) & (freqs <= 18000.0)
        hf_p = pwr[hf_m]
        hf_f = freqs[hf_m]
        hf_sum = float(np.sum(hf_p))
        hf_cent = float(np.sum(hf_f * hf_p) / max(hf_sum, 1e-18)) if hf_sum > 0 else 0.0
        air_pct = 100.0 * hf_sum / max(tot_p, 1e-18)
        geo = float(np.exp(np.mean(np.log(hf_p + 1e-18)))) if len(hf_p) > 0 else 0.0
        hf_ton = float(np.clip(1.0 - geo / max(float(np.mean(hf_p)), 1e-18), 0.0, 1.0)) if len(hf_p) > 0 else 0.0
    else:
        hf_cent, air_pct, hf_ton = 0.0, 0.0, 0.0

    return {
        "acoustic_level_db": round(s0_db, 2),
        "spectral_tilt_db": round(tilt_db, 2),
        "stereo_pan_note": round(pan_note, 3),
        "attack_ms": attack_ms,
        "decay_slope_db_s": decay_slope,
        "amp1_harm_9": [round(float(x), 4) for x in a9],
        "hf_residual_4k_18k_note": {
            "centroid_hz": round(hf_cent, 1),
            "air_share_pct": round(air_pct, 2),
            "tonality": round(hf_ton, 3),
        },
        "f0_bend_cents_curve": bend_curve,
        "f0_abstained_frames": int(abstained),
    }


def _compute_note_track_uncertainty(emb_mat: np.ndarray, tids: Sequence[int]) -> List[Tuple[float, Optional[int]]]:
    """Compute per-note `track_assign_conf` and runner-up `alt_track_id` (`EVIDENCE_PRESERVATION.md`)."""
    uniq = sorted(set(int(t) for t in tids))
    if len(uniq) <= 1:
        return [(1.0, None) for _ in tids]
    cents: Dict[int, np.ndarray] = {}
    for t in uniq:
        idx = [i for i, x in enumerate(tids) if int(x) == t]
        c = np.mean(emb_mat[idx], axis=0)
        cents[t] = c / max(float(np.linalg.norm(c)), 1e-8)
    out: List[Tuple[float, Optional[int]]] = []
    for i, t_own in enumerate(tids):
        scores = sorted(((float(np.dot(emb_mat[i], cents[t])), t) for t in uniq), reverse=True)
        own_s = float(np.dot(emb_mat[i], cents[int(t_own)]))
        alt_t = scores[1][1] if scores[0][1] == int(t_own) else scores[0][1]
        alt_s = scores[1][0] if scores[0][1] == int(t_own) else scores[0][0]
        # Softmax margin probability between assigned track & runner-up
        margin = max(-10.0, min(10.0, 6.0 * (own_s - alt_s)))
        conf = 1.0 / (1.0 + math.exp(-margin))
        out.append((round(float(conf), 4), int(alt_t)))
    return out


def emit_track_scene_bundle(
    model: StereoHarmNetV7Universal,
    wav_stereo: np.ndarray,
    device: torch.device,
    *,
    audio_path: str = "<in_memory_stereo>",
    sr: int = SR_DEFAULT,
    chunk_s: float = 12.0,
    overlap_s: float = 2.0,
    clust_mode: str = "standard",
    merge_cos_thr: float = float(DECODE_PARAMS_V6["merge_cos_thr"]),
    b4_shas: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Emit full-song `TrackSceneBundle v1` with overlapping-chunk cross-chunk track stitching.

    Supports both short (`<= 12 s`) clips and full-length (`>= 60 s`) multi-section songs with
    dynamic `K(t)` entry/exit, boundary-note dedup, Hungarian `(e_sym, e_anti)` track matching,
    and dormant track memory across silent sections (`D-E126-3`, `F4`).
    """
    w = np.asarray(wav_stereo, dtype=np.float32)
    n_tot = int(w.shape[0])
    dur_total = float(n_tot) / float(sr)
    rms_full = math.sqrt(0.5 * (float(np.mean(w[:, 0].astype(np.float64) ** 2)) + float(np.mean(w[:, 1].astype(np.float64) ** 2))))

    # Build chunk schedule
    if dur_total <= chunk_s + 0.05:
        windows = [(0.0, dur_total)]
    else:
        hop_w = max(2.0, chunk_s - overlap_s)
        windows = []
        t0 = 0.0
        while t0 < dur_total - 0.25:
            t1 = min(dur_total, t0 + chunk_s)
            windows.append((t0, t1))
            if t1 >= dur_total - 1e-4:
                break
            t0 += hop_w

    # Global track registry (persists active & dormant tracks across all chunks!)
    global_tracks: Dict[int, Dict[str, Any]] = {}
    next_gid = 1
    stitched_notes: List[Dict[str, Any]] = []
    stitched_embs: List[np.ndarray] = []

    for ci, (t0_w, t1_w) in enumerate(windows):
        s0 = int(round(t0_w * sr))
        s1 = min(n_tot, int(round(t1_w * sr)))
        w_ch = w[s0:s1]
        raw = extract_b4_chunk_tensors(model, w_ch, device=device, sr=sr)
        if raw is None:
            continue
        ev_ch, emb_ch = decode_chunk_events_b4(raw, clust_mode=clust_mode, merge_cos_thr=merge_cos_thr)
        if not ev_ch:
            continue
        unc_ch = _compute_note_track_uncertainty(emb_ch, [e["track_id"] for e in ev_ch])

        # Group local clusters in this chunk and compute `(e_sym_16, e_anti_12, na)` centroids
        loc_ids = sorted({int(e["track_id"]) for e in ev_ch})
        loc_info: Dict[int, Tuple[np.ndarray, np.ndarray, float, int]] = {}
        for lid in loc_ids:
            idxs = [k for k, e in enumerate(ev_ch) if int(e["track_id"]) == lid]
            c = np.mean(emb_ch[idxs], axis=0)
            cs, ca = c[:16], c[16:]
            na = float(np.linalg.norm(ca))
            loc_info[lid] = (cs / max(float(np.linalg.norm(cs)), 1e-8), ca / max(na, 1e-8), na, len(idxs))

        # Match local clusters -> global tracks via Hungarian assignment on `(e_sym, e_anti)` with pan veto!
        local_to_global: Dict[int, int] = {}
        if not global_tracks:
            for lid in loc_ids:
                cs, ca, na, cnt = loc_info[lid]
                gid = next_gid
                next_gid += 1
                global_tracks[gid] = {
                    "sum_emb": np.sum(emb_ch[[k for k, e in enumerate(ev_ch) if int(e["track_id"]) == lid]], axis=0),
                    "count": cnt,
                    "chunks": [[round(t0_w, 2), round(t1_w, 2)]],
                }
                local_to_global[lid] = gid
        else:
            gids = sorted(global_tracks.keys())
            sim_mat = np.full((len(loc_ids), len(gids)), -1.0, dtype=np.float64)
            for ri, lid in enumerate(loc_ids):
                ls, la, lna, _ = loc_info[lid]
                for cj, gid in enumerate(gids):
                    gc = global_tracks[gid]["sum_emb"] / max(1, global_tracks[gid]["count"])
                    gs, ga = gc[:16], gc[16:]
                    gna = float(np.linalg.norm(ga))
                    gs_u = gs / max(float(np.linalg.norm(gs)), 1e-8)
                    ga_u = ga / max(gna, 1e-8)
                    cos_s = float(np.dot(ls, gs_u))
                    cos_a = float(np.dot(la, ga_u))
                    both_panned = (lna >= 0.25) and (gna >= 0.25)
                    if both_panned and cos_a < 0.35:
                        sim_mat[ri, cj] = -1.0
                    elif both_panned:
                        sim_mat[ri, cj] = 0.50 * cos_s + 0.50 * cos_a
                    else:
                        sim_mat[ri, cj] = cos_s
            row_ind, col_ind = linear_sum_assignment(-sim_mat)
            for ri, cj in zip(row_ind, col_ind):
                lid = loc_ids[int(ri)]
                gid = gids[int(cj)]
                if sim_mat[ri, cj] >= 0.58:
                    local_to_global[lid] = gid
            for lid in loc_ids:
                idxs = [k for k, e in enumerate(ev_ch) if int(e["track_id"]) == lid]
                if lid in local_to_global:
                    gid = local_to_global[lid]
                    global_tracks[gid]["sum_emb"] = global_tracks[gid]["sum_emb"] + np.sum(emb_ch[idxs], axis=0)
                    global_tracks[gid]["count"] += len(idxs)
                    global_tracks[gid]["chunks"].append([round(t0_w, 2), round(t1_w, 2)])
                else:
                    gid = next_gid
                    next_gid += 1
                    global_tracks[gid] = {
                        "sum_emb": np.sum(emb_ch[idxs], axis=0),
                        "count": len(idxs),
                        "chunks": [[round(t0_w, 2), round(t1_w, 2)]],
                    }
                    local_to_global[lid] = gid

        # Merge notes across the overlap zone `[t0_w, t0_w + overlap_s]` (keeping interior-preferred note
        # and extending boundary-straddling sustained notes across chunk edges!)
        ov_mid = t0_w + 0.5 * overlap_s if ci > 0 else -1.0
        t1_prev = windows[ci - 1][1] if ci > 0 else -1.0
        for idx_n, ev in enumerate(ev_ch):
            on_g = float(ev["onset_s"]) + t0_w
            off_g = min(dur_total, float(ev["offset_s"]) + t0_w)
            gid = local_to_global[int(ev["track_id"])]
            alt_l = unc_ch[idx_n][1]
            alt_g = local_to_global.get(alt_l) if alt_l is not None else None

            # Check overlap dedup & sustained-note boundary continuation (`[M-S31-N1]`, `[P-S31-N1]`, `[Mu-S31-N2]`)
            if ci > 0 and on_g < t0_w + overlap_s + 0.10:
                dup_idx = None
                for si_old in range(len(stitched_notes) - 1, -1, -1):
                    old = stitched_notes[si_old]
                    if float(old["onset_s"]) < t0_w - chunk_s - 0.50:
                        break
                    if float(old["offset_s"]) < t0_w - 0.10:
                        continue
                    if int(old["pitch_midi"]) != int(ev["pitch_midi"]):
                        continue
                    ov_len = min(float(old["offset_s"]), off_g) - max(float(old["onset_s"]), on_g)
                    min_d = max(0.04, min(float(old["offset_s"]) - float(old["onset_s"]), off_g - on_g))
                    if abs(float(old["onset_s"]) - on_g) <= 0.055 or (ov_len / min_d) >= 0.45:
                        dup_idx = si_old
                        break
                if dup_idx is not None:
                    old_rec = stitched_notes[dup_idx]
                    old_on = float(old_rec["onset_s"])
                    old_off = float(old_rec["offset_s"])
                    # Boundary-straddling sustained note: started before chunk `ci` and clipped near `t1_prev`
                    if old_on < t0_w - 0.05 and old_off >= t1_prev - 0.15 and off_g > old_off:
                        stitched_notes[dup_idx]["offset_s"] = round(max(old_off, off_g), 4)
                    elif on_g >= ov_mid:
                        ac = compute_calibrated_note_acoustics(raw, ev, w_ch, ev_ch)
                        rec = dict(ev, onset_s=round(on_g, 4), offset_s=round(max(old_off, off_g), 4), track_id=gid,
                                   track_assign_conf=unc_ch[idx_n][0], alt_track_id=alt_g, provenance="measured", **ac)
                        stitched_notes[dup_idx] = rec
                        stitched_embs[dup_idx] = emb_ch[idx_n]
                    elif off_g > old_off and old_off >= t1_prev - 0.15:
                        stitched_notes[dup_idx]["offset_s"] = round(off_g, 4)
                    continue

            ac = compute_calibrated_note_acoustics(raw, ev, w_ch, ev_ch)
            rec = dict(ev, onset_s=round(on_g, 4), offset_s=round(off_g, 4), track_id=gid,
                       track_assign_conf=unc_ch[idx_n][0], alt_track_id=alt_g, provenance="measured", **ac)
            stitched_notes.append(rec)
            stitched_embs.append(emb_ch[idx_n])

    order_st = sorted(
        range(len(stitched_notes)),
        key=lambda i: (float(stitched_notes[i]["onset_s"]), int(stitched_notes[i]["pitch_midi"]), int(stitched_notes[i]["track_id"])),
    )
    stitched_notes = [stitched_notes[i] for i in order_st]
    stitched_embs = [stitched_embs[i] for i in order_st]

    # Assemble canonical TrackSceneBundle v1 tracks payload
    tracks_payload: List[Dict[str, Any]] = []
    by_gid: Dict[int, List[Tuple[Dict[str, Any], np.ndarray]]] = {}
    for ev, em in zip(stitched_notes, stitched_embs):
        by_gid.setdefault(int(ev["track_id"]), []).append((ev, em))

    for gid in sorted(by_gid.keys()):
        pairs_g = by_gid[gid]
        evs_g = [p[0] for p in pairs_g]
        ems_g = np.stack([p[1] for p in pairs_g], axis=0)
        c_full = np.mean(ems_g, axis=0)
        e_anti_norm = float(np.linalg.norm(c_full[16:]))
        cs = c_full[:16] / max(float(np.linalg.norm(c_full[:16])), 1e-8)
        ca = c_full[16:] / max(e_anti_norm, 1e-8)

        # Register-stratified e_sym (`low < 52`, `mid 52..71`, `high >= 72`)
        reg_esym: Dict[str, Optional[List[float]]] = {}
        for rname, lo_p, hi_p in (("low", 0, 51), ("mid", 52, 71), ("high", 72, 127)):
            sub = [em[:16] for ev, em in pairs_g if lo_p <= int(ev["pitch_midi"]) <= hi_p]
            if sub:
                v_r = np.mean(sub, axis=0)
                v_r = v_r / max(float(np.linalg.norm(v_r)), 1e-8)
                reg_esym[rname] = [round(float(x), 4) for x in v_r]
            else:
                reg_esym[rname] = None

        pitches = [int(e["pitch_midi"]) for e in evs_g]
        pans = [float(e["stereo_pan_note"]) for e in evs_g]
        a9_med = np.median(np.asarray([e["amp1_harm_9"] for e in evs_g], dtype=np.float32), axis=0)
        tracks_payload.append({
            "track_id": int(gid),
            "instrument_group_id": f"grp_{gid}",
            "hand_split_hint": None,
            "chunk_links": global_tracks[gid]["chunks"],
            "n_notes": len(evs_g),
            "pitch_range_midi": [min(pitches), max(pitches)],
            "stereo_pan_est": round(float(np.median(pans)), 3),
            "e_sym_16": [round(float(x), 4) for x in cs],
            "e_sym_by_register": reg_esym,
            "e_anti_12": [round(float(x), 4) for x in ca],
            "e_anti_norm": round(e_anti_norm, 4),
            "e_timbre_dry_64": None,
            "e_fx_insert_16": None,
            "e_fx_bus_16": None,
            "amp_harm_profile_9": [round(float(x), 4) for x in a9_med],
            "sustain_release_mode": "fingered",
            "cc64_events": [],
            "notes": [
                dict(e, note_id=f"t{gid}_n{ni + 1:04d}")
                for ni, e in enumerate(evs_g)
            ],
        })

    bundle = {
        "schema": "track_scene_bundle_v1",
        "audio_ref": {
            "path": audio_path,
            "sr": int(sr),
            "rms_full": round(float(rms_full), 6),
            "duration_s": round(float(dur_total), 4),
            "global_tuning_cents": 0.0,
            "pitch_grid_midi": [21, 108],
        },
        "backend": {
            "name": "B4_H1_V74_MERGED",
            "model_sha256": (b4_shas or {}).get("h1_v7_model.py", "41ab21a3..."),
            "decoder_sha256": (b4_shas or {}).get("h1_v74_decoder.py", "a7dfc73d..."),
            "weights_sha256": (b4_shas or {}).get("h1_v74_d256_best.pt", "eb40b75e..."),
        },
        "n_chunks": len(windows),
        "tracks": tracks_payload,
        "residual_evidence": {
            "unexplained_energy_pct_wav": None,
            "unexplained_energy_pct_mag": None,
            "iteration": 0,
        },
    }
    return bundle, stitched_notes
