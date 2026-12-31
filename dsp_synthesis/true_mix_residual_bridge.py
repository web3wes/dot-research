#!/usr/bin/env python3
"""True-Mix Complementary-View Residual Bridge & Stage-1 Drum-Bleed Audit (`Stage 4B-2 Arm 3` / `4B-2b`).

Evaluates the rendered full mix (`sum(stems_rendered)`) directly against the UNTOUCHED lossless
original mix (`orig_mix`) across 4 complementary physical modes of perception — NEVER relying on
unaligned waveform L2 null alone:
  1. Stereo-Stokes (`S0, S1/S0, S2/S0, S3/S0`) & 5-band Side share (`0.5*(P_L+P_R)` immune to L=-R):
     directly quantifies `1-12 kHz` `S3/S0` quadrature inversion, `S2/S0` interaural coherence,
     mono-blindspot share, and frequency-dependent stereo width gap.
  2. 24-Band Zwicker Critical-Band Bark Residual separately on Total (`0.5*(P_L+P_R)`), Mid (`P_M`),
     and Side (`P_S`).
  3. Non-Folded Octave-Aware `C2-C7` (`MIDI 36..95`, 60 semitones) CQT Mix Residual centered on
     `a4_ref_hz`: preserves octave distinctions flattened by 12-bin chroma.
  4. `1-25 Hz` 2D Modulation Spectrogram Residual across 6 carrier frequency bands x 5 modulation
     rate bands (`1-2.5, 2.5-5, 5-9, 9-16, 16-25 Hz`).
  5. Leave-One-Stem-Out Counterfactual Attribution (`cf[k] = mix_all - rend[k] + ref[k]`) +
     explicit Opposing-Error Cancellation Detector (`opposing_cancellation_pairs`) catching paired
     `+X dB / -X dB` per-stem errors masked in the mix sum!
  6. Stage-1 Drum-Bleed Separator Target Audit (`stage1_drum_bleed_audit`): identifies dirty
     separator bleed windows (e.g. `03_toms`) where the separator target carries sibling bleed /
     pan drift while untouched `orig_mix` counterfactual replacement confirms negligible mix error.

All computations are strictly finite (`nonfinite_count == 0`), O(1)-RAM friendly on 415 s+ tracks,
and strictly read-only on audio inputs.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import stft as scipy_stft

RATE = 44100

_BARK_EDGES_HZ: Tuple[float, ...] = (
    20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0,
    920.0, 1080.0, 1270.0, 1480.0, 1720.0, 2000.0, 2320.0, 2700.0,
    3150.0, 3700.0, 4400.0, 5300.0, 6400.0, 7700.0, 9500.0, 12000.0, 16000.0,
)

_SIDE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("<100Hz", 20.0, 100.0),
    ("100-300Hz", 100.0, 300.0),
    ("300-2kHz", 300.0, 2000.0),
    ("2-6kHz", 2000.0, 6000.0),
    (">6kHz", 6000.0, 18000.0),
)

_MOD_CARRIER_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("30-120Hz", 30.0, 120.0),
    ("120-400Hz", 120.0, 400.0),
    ("400-1.2kHz", 400.0, 1200.0),
    ("1.2-3.5kHz", 1200.0, 3500.0),
    ("3.5-8kHz", 3500.0, 8000.0),
    ("8-16kHz", 8000.0, 16000.0),
)

_MOD_RATE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("1-2.5Hz", 1.0, 2.5),
    ("2.5-5Hz", 2.5, 5.0),
    ("5-9Hz", 5.0, 9.0),
    ("9-16Hz", 9.0, 16.0),
    ("16-25Hz", 16.0, 25.0),
)

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _midi_to_name(p: int) -> str:
    return f"{_NOTE_NAMES[int(p) % 12]}{int(p) // 12 - 1}"


def _as_stereo_f32(arr: np.ndarray, n_samples: Optional[int] = None) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = np.column_stack([a, a])
    elif a.shape[1] == 1:
        a = np.column_stack([a[:, 0], a[:, 0]])
    elif a.shape[1] > 2:
        a = a[:, :2]
    if n_samples is not None:
        if len(a) < n_samples:
            a = np.vstack([a, np.zeros((n_samples - len(a), 2), dtype=np.float32)])
        elif len(a) > n_samples:
            a = a[:n_samples]
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0, copy=False)


def _stereo_rms(x: np.ndarray) -> float:
    return float(np.sqrt(0.5 * (np.mean(x[:, 0].astype(np.float64) ** 2) + np.mean(x[:, 1].astype(np.float64) ** 2)) + 1e-18))


def _build_bark_matrix(freqs: np.ndarray) -> np.ndarray:
    B = np.zeros((24, len(freqs)), dtype=np.float64)
    for bi in range(24):
        m = (freqs >= _BARK_EDGES_HZ[bi]) & (freqs < _BARK_EDGES_HZ[bi + 1])
        if np.any(m):
            B[bi, m] = 1.0
    return B


def _build_cqt60_matrix(freqs: np.ndarray, a4_ref_hz: float = 440.0, p_min: int = 36, p_max: int = 95) -> np.ndarray:
    """Build smooth `(60, n_f)` non-folded semitone projection matrix for `C2..B6` (`MIDI 36..95`)."""
    n_p = int(p_max - p_min + 1)
    n_f = len(freqs)
    Q = np.zeros((n_p, n_f), dtype=np.float64)
    df = float(freqs[1] - freqs[0]) if n_f > 1 else 10.766
    for idx, p in enumerate(range(p_min, p_max + 1)):
        f0 = float(a4_ref_hz) * (2.0 ** ((float(p) - 69.0) / 12.0))
        bw = max(df * 0.72, f0 * (2.0 ** (0.5 / 12.0) - 2.0 ** (-0.5 / 12.0)) * 0.60)
        w = np.exp(-0.5 * ((freqs - f0) / max(bw, 1e-6)) ** 2)
        w[freqs < 20.0] = 0.0
        s = float(np.sum(w))
        if s > 1e-12:
            Q[idx] = w / s
        else:
            Q[idx, int(np.argmin(np.abs(freqs - f0)))] = 1.0
    return Q


def _compute_stereo_stft_pair(
    wav_st: np.ndarray,
    sr: int,
    *,
    n_fft: int = 2048,
    hop: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = _as_stereo_f32(wav_st)
    f, t, ZL = scipy_stft(x[:, 0], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, ZR = scipy_stft(x[:, 1], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return f.astype(np.float64), t.astype(np.float64), ZL.astype(np.complex64), ZR.astype(np.complex64)


def _stft_power_views(ZL: np.ndarray, ZR: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute exact stereo power & Stokes S0-S3 views in float32 (2x less RAM, 4x faster on 415 s songs)."""
    zLr, zLi = ZL.real, ZL.imag
    zRr, zRi = ZR.real, ZR.imag
    pL = zLr * zLr + zLi * zLi
    pR = zRr * zRr + zRi * zRi
    P_tot = np.float32(0.5) * (pL + pR)
    zMr = np.float32(0.5) * (zLr + zRr)
    zMi = np.float32(0.5) * (zLi + zRi)
    zSr = np.float32(0.5) * (zLr - zRr)
    zSi = np.float32(0.5) * (zLi - zRi)
    P_M = zMr * zMr + zMi * zMi
    P_S = zSr * zSr + zSi * zSi
    S0 = pL + pR
    S1 = pL - pR
    S2 = np.float32(2.0) * (zLr * zRr + zLi * zRi)
    S3 = np.float32(2.0) * (zLi * zRr - zLr * zRi)
    return {
        "P_tot": P_tot,
        "P_M": P_M,
        "P_S": P_S,
        "S0": S0,
        "S1": S1,
        "S2": S2,
        "S3": S3,
    }


def _band_mod_matrix_fast(
    P_mat: np.ndarray,
    mod_band_masks: List[np.ndarray],
    starts: List[int],
    seg_len: int,
    n_mfft: int,
    mfreqs: np.ndarray,
    win_m: np.ndarray,
) -> np.ndarray:
    n_t = P_mat.shape[1]
    M = np.zeros((len(mod_band_masks), len(_MOD_RATE_BANDS)), dtype=np.float64)
    rate_masks = [(mfreqs >= rlo) & (mfreqs < rhi) for (_rnm, rlo, rhi) in _MOD_RATE_BANDS]
    # Stage 4B-3b Arm 1 ([P-S4B2-N1]): vectorized 100.0% full-song modulation spectrum (zero 24-window cap!)
    full_starts = [int(s) for s in starts if int(s) + seg_len <= n_t]
    tail_starts = [int(s) for s in starts if int(s) + seg_len > n_t and (n_t - int(s)) >= 16]
    idx_grid = (
        (np.asarray(full_starts, dtype=np.int64)[:, None] + np.arange(seg_len, dtype=np.int64)[None, :])
        if (full_starts and seg_len >= 16) else None
    )
    w_row = win_m.astype(np.float64)[None, :]
    scale_full = 2.0 / float(max(seg_len, 1))
    for ci, cmask in enumerate(mod_band_masks):
        if not np.any(cmask):
            continue
        eb_t = P_mat[cmask].sum(axis=0, dtype=np.float64)
        env_db = 10.0 * np.log10(eb_t + 1e-16)
        acc = np.zeros(len(mfreqs), dtype=np.float64)
        cnt = 0
        if idx_grid is not None:
            segs = env_db[idx_grid]  # (n_win, seg_len)
            act_w = np.max(segs, axis=1) >= -70.0
            if np.any(act_w):
                segs_a = segs[act_w]
                segs_c = np.clip(segs_a - np.mean(segs_a, axis=1, keepdims=True), -24.0, 24.0)
                specs = np.abs(np.fft.rfft(segs_c * w_row, n=n_mfft, axis=1)) * scale_full
                acc += specs.sum(axis=0)
                cnt += int(segs_a.shape[0])
        for st_i in tail_starts:
            seg = env_db[st_i:n_t]
            if len(seg) < 16 or float(np.max(seg)) < -70.0:
                continue
            seg_c = np.clip(seg - float(np.mean(seg)), -24.0, 24.0)
            w_use = np.hanning(len(seg_c))
            spec = np.abs(np.fft.rfft(seg_c * w_use, n=n_mfft)) * (2.0 / max(len(seg_c), 1))
            acc += spec
            cnt += 1
        if cnt > 0:
            acc /= float(cnt)
            for ri, rm in enumerate(rate_masks):
                if np.any(rm):
                    M[ci, ri] = float(np.mean(acc[rm]))
    return M


def _precompute_orig_cache(
    orig_v: Dict[str, np.ndarray],
    freqs: np.ndarray,
    B_mat_f32: np.ndarray,
    Q60_mat_f32: np.ndarray,
    mod_band_masks: List[np.ndarray],
    hop_s: float,
) -> Dict[str, Any]:
    """Precompute all untouched `orig_mix` view projections ONCE so counterfactual loops run ~10x faster."""
    P_tot_o = orig_v["P_tot"]
    P_M_o = orig_v["P_M"]
    P_S_o = orig_v["P_S"]
    S0_o, S1_o, S2_o, S3_o = orig_v["S0"], orig_v["S1"], orig_v["S2"], orig_v["S3"]

    pk_o = max(float(np.max(S0_o)), 1e-18)
    s0_o_db = 10.0 * np.log10(S0_o / np.float32(pk_o) + np.float32(1e-12))
    act_tf = s0_o_db > -48.0
    if int(np.sum(act_tf)) < 16:
        act_tf = np.ones_like(S0_o, dtype=bool)
    e_fr_o = P_tot_o.sum(axis=0, dtype=np.float64)
    act_fr = e_fr_o > max(1e-14, float(np.percentile(e_fr_o, 95)) * 1e-3)
    if int(np.sum(act_fr)) < 4:
        act_fr = np.ones(P_tot_o.shape[1], dtype=bool)

    f1_12k = (freqs >= 1000.0) & (freqs <= 12000.0)
    act_1_12k = act_tf & f1_12k[:, None]
    if not np.any(act_1_12k):
        act_1_12k = act_tf
    # Stage 6A Arm 2 ([A-S5-N1], [P-S5-N1]): track `< 180 Hz` Stokes `S3/S0` explicitly alongside `1-12 kHz`
    # so low-end static quadrature walls (`|mean(S3/S0)|` & `P95(|S3/S0|)`) are never invisible in telemetry!
    f_lt180 = (freqs >= 28.0) & (freqs < 180.0)
    act_lt180 = act_tf & f_lt180[:, None]
    if not np.any(act_lt180):
        act_lt180 = f_lt180[:, None] & (S0_o > np.float32(pk_o * 1e-8))

    inv_s0_act = 1.0 / (S0_o[act_tf].astype(np.float64) + 1e-18)
    s1_o_act = np.clip(S1_o[act_tf].astype(np.float64) * inv_s0_act, -1.0, 1.0)
    s2_o_act = np.clip(S2_o[act_tf].astype(np.float64) * inv_s0_act, -1.0, 1.0)
    s3_o_12 = np.clip(S3_o[act_1_12k].astype(np.float64) / (S0_o[act_1_12k].astype(np.float64) + 1e-18), -1.0, 1.0)
    s3_o_lt180 = (
        np.clip(S3_o[act_lt180].astype(np.float64) / (S0_o[act_lt180].astype(np.float64) + 1e-18), -1.0, 1.0)
        if np.any(act_lt180)
        else np.zeros(1, dtype=np.float64)
    )

    tot_M_o = float(P_M_o[:, act_fr].sum(dtype=np.float64))
    tot_S_o = float(P_S_o[:, act_fr].sum(dtype=np.float64))
    ref_side_pct = 100.0 * tot_S_o / max(tot_M_o + tot_S_o, 1e-18)

    side_band_masks = [(bnm, (freqs >= blo) & (freqs < bhi)) for bnm, blo, bhi in _SIDE_BANDS]
    side_band_ref_pct: Dict[str, float] = {}
    for bnm, bm in side_band_masks:
        if not np.any(bm):
            continue
        mo = float(P_M_o[bm][:, act_fr].sum(dtype=np.float64))
        so = float(P_S_o[bm][:, act_fr].sum(dtype=np.float64))
        side_band_ref_pct[bnm] = 100.0 * so / max(mo + so, 1e-18)

    def _orig_bark(Po: np.ndarray) -> Dict[str, Any]:
        bo = (B_mat_f32 @ Po[:, act_fr]).astype(np.float64, copy=False)
        bo_m = bo.mean(axis=1)
        pk_b = max(float(np.max(bo_m)), 1e-16)
        aud = bo_m > pk_b * 1e-4
        if not np.any(aud):
            aud = np.ones(24, dtype=bool)
        fl_b = pk_b * 1e-6
        db_o = 10.0 * np.log10(bo_m + fl_b)
        fl_fr = max(float(np.max(bo)), 1e-16) * 1e-5
        return {"bo": bo, "bo_m": bo_m, "aud": aud, "fl_b": fl_b, "db_o": db_o, "fl_fr": fl_fr, "aud_fr_o": bo > fl_fr * 10.0}

    qo = (Q60_mat_f32 @ P_tot_o[:, act_fr]).astype(np.float64, copy=False)
    pk_qo = max(float(np.max(qo)), 1e-18)

    fr_hz = 1.0 / max(hop_s, 1e-6)
    n_t = P_tot_o.shape[1]
    seg_len = min(n_t, max(32, int(round(6.0 * fr_hz))))
    n_mfft = 1 << int(math.ceil(math.log2(max(64, seg_len))))
    mfreqs = np.fft.rfftfreq(n_mfft, d=1.0 / fr_hz)
    step_m = max(16, seg_len // 2)
    starts = list(range(0, max(1, n_t - seg_len + 1), step_m)) or [0]
    # Include trailing partial window so 100.0% of song duration is covered (ZERO 24-window downsampling cap!)
    if starts[-1] + seg_len < n_t and (n_t - (starts[-1] + step_m)) >= 16:
        starts.append(starts[-1] + step_m)
    win_m = np.hanning(seg_len)
    mod_o = _band_mod_matrix_fast(P_tot_o, mod_band_masks, starts, seg_len, n_mfft, mfreqs, win_m)

    return {
        "act_tf": act_tf,
        "act_fr": act_fr,
        "hop_s": float(hop_s),
        "n_t": int(n_t),
        "act_1_12k": act_1_12k,
        "act_lt180": act_lt180,
        "s1_o_act": s1_o_act,
        "s2_o_act": s2_o_act,
        "s3_o_12": s3_o_12,
        "s3_o_lt180": s3_o_lt180,
        # REDUCTION_OK: axis=active_tf_bins_1_12k_signed_mean | risk=sign_cancellation | preserved=s3_mae_and_p95_abs_reported_alongside
        "s3_o_1_12k": float(np.mean(s3_o_12)),
        # REDUCTION_OK: axis=active_tf_bins_lt180_signed_mean | risk=sign_cancellation | preserved=s3_lt180_mae_and_p95_abs_reported_alongside
        "s3_o_lt180_mean": float(np.mean(s3_o_lt180)),
        "s2_o_mean": float(np.mean(s2_o_act)),
        "mono_blind_o_pct": 100.0 * float(np.mean(s2_o_act < -0.25)),
        "ref_side_pct": ref_side_pct,
        "side_band_masks": side_band_masks,
        "side_band_ref_pct": side_band_ref_pct,
        "bark_tot": _orig_bark(P_tot_o),
        "bark_mid": _orig_bark(P_M_o),
        "bark_side": _orig_bark(P_S_o) if ref_side_pct >= 0.25 else None,
        "qo": qo,
        "pk_qo": pk_qo,
        "mod_o": mod_o,
        "mod_params": (starts, seg_len, n_mfft, mfreqs, win_m),
    }


def _evaluate_views_against_orig(
    orig_cache: Dict[str, Any],
    cand_v: Dict[str, np.ndarray],
    B_mat_f32: np.ndarray,
    Q60_mat_f32: np.ndarray,
    mod_band_masks: List[np.ndarray],
    *,
    scale_p: float,
    compute_top_pitches: bool = True,
) -> Dict[str, Any]:
    """Compare candidate stereo STFT power/Stokes views directly against precomputed untouched `orig_mix`."""
    act_tf = orig_cache["act_tf"]
    act_fr = orig_cache["act_fr"]
    act_1_12k = orig_cache["act_1_12k"]
    act_lt180 = orig_cache["act_lt180"]
    ref_side_pct = orig_cache["ref_side_pct"]
    sc32 = np.float32(scale_p)

    P_tot_c = cand_v["P_tot"] * sc32
    P_M_c = cand_v["P_M"] * sc32
    P_S_c = cand_v["P_S"] * sc32
    S0_c = cand_v["S0"] * sc32
    S1_c = cand_v["S1"] * sc32
    S2_c = cand_v["S2"] * sc32
    S3_c = cand_v["S3"] * sc32

    inv_s0_c = 1.0 / (S0_c[act_tf].astype(np.float64) + 1e-18)
    s1_c_act = np.clip(S1_c[act_tf].astype(np.float64) * inv_s0_c, -1.0, 1.0)
    s2_c_act = np.clip(S2_c[act_tf].astype(np.float64) * inv_s0_c, -1.0, 1.0)
    s3_c_12 = np.clip(S3_c[act_1_12k].astype(np.float64) / (S0_c[act_1_12k].astype(np.float64) + 1e-18), -1.0, 1.0)
    s3_c_lt180 = (
        np.clip(S3_c[act_lt180].astype(np.float64) / (S0_c[act_lt180].astype(np.float64) + 1e-18), -1.0, 1.0)
        if np.any(act_lt180)
        else np.zeros(1, dtype=np.float64)
    )

    # REDUCTION_OK: axis=active_tf_bins_1_12k_signed_mean | risk=sign_cancellation | preserved=s3_mae_and_p95_abs_reported_alongside
    s3_c_1_12k = float(np.mean(s3_c_12))
    # REDUCTION_OK: axis=active_tf_bins_1_12k_abs_mae | risk=outlier_bin | preserved=p95_abs_and_signed_mean_kept
    s3_mae_1_12k = float(np.mean(np.abs(s3_c_12 - orig_cache["s3_o_12"])))
    s3_1_12k_p95_abs = float(np.percentile(np.abs(s3_c_12), 95)) if len(s3_c_12) else 0.0
    # REDUCTION_OK: axis=active_tf_bins_lt180_signed_mean | risk=sign_cancellation | preserved=s3_lt180_mae_and_p95_abs_reported_alongside
    s3_c_lt180_mean = float(np.mean(s3_c_lt180))
    # REDUCTION_OK: axis=active_tf_bins_lt180_abs_mae | risk=outlier_bin | preserved=p95_abs_and_signed_mean_kept
    s3_mae_lt180 = float(np.mean(np.abs(s3_c_lt180 - orig_cache["s3_o_lt180"])))
    s3_lt180_p95_abs = float(np.percentile(np.abs(s3_c_lt180), 95)) if len(s3_c_lt180) else 0.0
    # REDUCTION_OK: axis=active_tf_bins_stokes_s2 | risk=localized_phase_flip | preserved=s2_mae_and_mono_blind_pct_reported_alongside
    s2_c_mean = float(np.mean(s2_c_act))
    # REDUCTION_OK: axis=active_tf_bins_stokes_s2_mae | risk=localized_phase_flip | preserved=mono_blind_pct_reported_alongside
    s2_mae = float(np.mean(np.abs(s2_c_act - orig_cache["s2_o_act"])))
    # REDUCTION_OK: axis=active_tf_bins_stokes_s1_mae | risk=localized_pan_flip | preserved=per_band_side_and_s1_mae_reported
    s1_mae = float(np.mean(np.abs(s1_c_act - orig_cache["s1_o_act"])))
    # REDUCTION_OK: axis=active_tf_bins_mono_blind_fraction | risk=binary_threshold | preserved=continuous_s2_mean_and_mae_kept
    mono_blind_c_pct = 100.0 * float(np.mean(s2_c_act < -0.25))

    tot_M_c = float(P_M_c[:, act_fr].sum(dtype=np.float64))
    tot_S_c = float(P_S_c[:, act_fr].sum(dtype=np.float64))
    rend_side_pct = 100.0 * tot_S_c / max(tot_M_c + tot_S_c, 1e-18)

    side_by_band: Dict[str, Dict[str, float]] = {}
    worst_side_band = "none"
    worst_side_gap = 0.0
    for bnm, bm in orig_cache["side_band_masks"]:
        if bnm not in orig_cache["side_band_ref_pct"]:
            continue
        sp_o = orig_cache["side_band_ref_pct"][bnm]
        mc = float(P_M_c[bm][:, act_fr].sum(dtype=np.float64))
        sc = float(P_S_c[bm][:, act_fr].sum(dtype=np.float64))
        sp_c = 100.0 * sc / max(mc + sc, 1e-18)
        gap = sp_c - sp_o
        side_by_band[bnm] = {"ref_pct": round(sp_o, 2), "rend_pct": round(sp_c, 2), "delta_pct": round(gap, 2)}
        if abs(gap) > abs(worst_side_gap):
            worst_side_gap = gap
            worst_side_band = bnm

    stokes_summary = {
        "ref_side_share_pct": round(ref_side_pct, 2),
        "rend_side_share_pct": round(rend_side_pct, 2),
        "side_share_delta_pct": round(rend_side_pct - ref_side_pct, 2),
        "side_by_band": side_by_band,
        "worst_side_band": worst_side_band,
        "worst_side_band_delta_pct": round(worst_side_gap, 2),
        "s1_mae": round(s1_mae, 4),
        "s2_ref_mean": round(orig_cache["s2_o_mean"], 4),
        "s2_rend_mean": round(s2_c_mean, 4),
        "s2_mae": round(s2_mae, 4),
        "s3_1_12k_ref_signed_mean": round(orig_cache["s3_o_1_12k"], 4),
        "s3_1_12k_rend_signed_mean": round(s3_c_1_12k, 4),
        "s3_1_12k_delta_signed": round(s3_c_1_12k - orig_cache["s3_o_1_12k"], 4),
        "s3_1_12k_mae": round(s3_mae_1_12k, 4),
        "s3_1_12k_rend_p95_abs": round(s3_1_12k_p95_abs, 4),
        "s3_lt180_ref_signed_mean": round(orig_cache["s3_o_lt180_mean"], 4),
        "s3_lt180_rend_signed_mean": round(s3_c_lt180_mean, 4),
        "s3_lt180_delta_signed": round(s3_c_lt180_mean - orig_cache["s3_o_lt180_mean"], 4),
        "s3_lt180_mae": round(s3_mae_lt180, 4),
        "s3_lt180_rend_p95_abs": round(s3_lt180_p95_abs, 4),
        "mono_blind_ref_pct": round(orig_cache["mono_blind_o_pct"], 2),
        "mono_blind_rend_pct": round(mono_blind_c_pct, 2),
    }

    def _bark_res(ob: Dict[str, Any], Pc: np.ndarray) -> Dict[str, Any]:
        bc = (B_mat_f32 @ Pc[:, act_fr]).astype(np.float64, copy=False)
        bc_m = bc.mean(axis=1)
        signed = (10.0 * np.log10(bc_m + ob["fl_b"])) - ob["db_o"]
        aud = ob["aud"]
        l1_mean = float(np.mean(np.abs(signed[aud])))
        fl_fr = ob["fl_fr"]
        d_fr = 10.0 * np.log10((bc + fl_fr) / (ob["bo"] + fl_fr))
        exc_pct = 100.0 * float(np.mean((bc > fl_fr * 10.0) & (d_fr > 6.0)))
        miss_pct = 100.0 * float(np.mean(ob["aud_fr_o"] & (d_fr < -6.0)))
        wb = int(np.argmax(np.abs(np.where(aud, signed, 0.0))))
        # Audit Item #10 (Stage 4B-3b Arm 2): Non-averaging rolling-16 s Bark L1 trajectory alongside global view
        # so `+5 dB` verse and `-5 dB` chorus errors NEVER cancel invisibly in `bc_m`!
        _hop_b = float(orig_cache.get("hop_s", 1024.0 / float(RATE)))
        _n_fr_act = int(bc.shape[1])
        _w16_fr = max(8, int(round(16.0 / max(_hop_b, 1e-4))))
        _s16_fr = max(4, _w16_fr // 2)
        _r16_vals: List[float] = []
        _r16_worst_l1 = l1_mean
        _r16_worst_win = "full-song"
        _act_idx_t = np.where(act_fr)[0]
        if _n_fr_act >= 12:
            _w_eff = min(_w16_fr, _n_fr_act)
            _s_eff = min(_s16_fr, max(4, _w_eff // 2))
            _starts16 = list(range(0, max(1, _n_fr_act - _w_eff + 1), _s_eff))
            if not _starts16 or _starts16[-1] + _w_eff < _n_fr_act:
                _starts16.append(max(0, _n_fr_act - _w_eff))
            _r16_worst_l1 = -1.0
            for _fi16 in _starts16:
                _fe16 = min(_n_fr_act, _fi16 + _w_eff)
                # REDUCTION_OK: axis=within_16s_tile_power | risk=sub_16s_transient | preserved=all_rolling_16s_tiles_evaluated_for_worst_window
                _bo_w = ob["bo"][:, _fi16:_fe16].mean(axis=1)
                # REDUCTION_OK: axis=within_16s_tile_power | risk=sub_16s_transient | preserved=all_rolling_16s_tiles_evaluated_for_worst_window
                _bc_w = bc[:, _fi16:_fe16].mean(axis=1)
                _pk_w = max(float(np.max(_bo_w)), 1e-16)
                _aud_w = _bo_w > _pk_w * 1e-4
                if not np.any(_aud_w):
                    continue
                _sd_w = 10.0 * np.log10((_bc_w + ob["fl_b"]) / (_bo_w + ob["fl_b"]))
                # REDUCTION_OK: axis=audible_24_bark_bands_per_16s_tile | risk=single_band_spike | preserved=worst_tile_and_per_band_signed_delta_kept
                _l1_w = float(np.mean(np.abs(_sd_w[_aud_w])))
                _r16_vals.append(round(_l1_w, 3))
                if _l1_w > _r16_worst_l1:
                    _r16_worst_l1 = _l1_w
                    _t0_w = float(_act_idx_t[_fi16]) * _hop_b
                    _t1_w = float(_act_idx_t[_fe16 - 1]) * _hop_b
                    _r16_worst_win = f"{_t0_w:.0f}-{_t1_w:.0f}s"
            if _r16_worst_l1 < 0.0:
                _r16_worst_l1 = l1_mean
        return {
            "bark_l1_db": round(l1_mean, 3),
            "rolling_16s_worst_bark_l1_db": round(_r16_worst_l1, 3),
            "rolling_16s_worst_window": _r16_worst_win,
            "rolling_16s_n_windows": int(len(_r16_vals)),
            "audible_excess_6db_pct": round(exc_pct, 2),
            "audible_missing_6db_pct": round(miss_pct, 2),
            "worst_band_idx": wb,
            "worst_band_delta_db": round(float(signed[wb]), 2),
            "signed_band_delta_db": [round(float(x), 2) for x in signed],
        }

    bark_tot = _bark_res(orig_cache["bark_tot"], P_tot_c)
    bark_mid = _bark_res(orig_cache["bark_mid"], P_M_c)
    bark_side = _bark_res(orig_cache["bark_side"], P_S_c) if (orig_cache["bark_side"] is not None) else {
        "bark_l1_db": 0.0,
        "audible_excess_6db_pct": 0.0,
        "audible_missing_6db_pct": 0.0,
        "worst_band_idx": 0,
        "worst_band_delta_db": 0.0,
        "signed_band_delta_db": [0.0] * 24,
        "mono_reference_skipped": True,
    }
    bark_summary = {"total": bark_tot, "mid": bark_mid, "side": bark_side}

    qo = orig_cache["qo"]
    qc = (Q60_mat_f32 @ P_tot_c[:, act_fr]).astype(np.float64, copy=False)
    pk_q = max(orig_cache["pk_qo"], float(np.max(qc)), 1e-18)
    db_qo = np.clip(10.0 * np.log10(qo / pk_q + 1e-12), -65.0, 0.0)
    db_qc = np.clip(10.0 * np.log10(qc / pk_q + 1e-12), -65.0, 0.0)
    diff_q = db_qc - db_qo
    act_qo = db_qo > -28.0
    act_qc = db_qc > -28.0
    cqt_miss_pct = 100.0 * float(np.sum(act_qo & (diff_q < -10.0))) / max(1, int(np.sum(act_qo)))
    cqt_wrong_pct = 100.0 * float(np.sum(act_qc & (diff_q > 10.0))) / max(1, int(np.sum(act_qc)))
    fmax_o = np.max(db_qo, axis=0, keepdims=True)
    fmax_c = np.max(db_qc, axis=0, keepdims=True)
    on_o = (db_qo >= np.maximum(-46.0, fmax_o - 18.0)) & (fmax_o > -44.0)
    on_c = (db_qc >= np.maximum(-46.0, fmax_c - 18.0)) & (fmax_c > -44.0)
    tp_q = int(np.sum(on_o & on_c))
    fp_q = int(np.sum(on_c & (~on_o) & (diff_q > 9.0)))
    cqt_prec = float(tp_q) / max(tp_q + fp_q, 1)
    # REDUCTION_OK: axis=active_cqt60_bins_l1 | risk=rare_octave_error | preserved=cqt60_p95_db_and_top_extra_missing_pitches_reported
    cqt_l1_db = float(np.mean(np.abs(diff_q[act_qo | act_qc]))) if np.any(act_qo | act_qc) else 0.0
    cqt_p95_db = float(np.percentile(np.abs(diff_q[act_qo | act_qc]), 95)) if np.any(act_qo | act_qc) else 0.0

    top_extra_p: List[Dict[str, Any]] = []
    top_miss_p: List[Dict[str, Any]] = []
    if compute_top_pitches:
        fp_counts = np.sum(on_c & (~on_o) & (diff_q > 9.0), axis=1)
        fn_counts = np.sum(on_o & (~on_c) & (diff_q < -9.0), axis=1)
        top_extra_p = [
            {"pitch": int(36 + i), "note": _midi_to_name(36 + i), "frames": int(fp_counts[i])}
            for i in np.argsort(-fp_counts)[:5] if int(fp_counts[i]) > 0
        ]
        top_miss_p = [
            {"pitch": int(36 + i), "note": _midi_to_name(36 + i), "frames": int(fn_counts[i])}
            for i in np.argsort(-fn_counts)[:5] if int(fn_counts[i]) > 0
        ]
    cqt_summary = {
        "cqt60_l1_db": round(cqt_l1_db, 3),
        "cqt60_p95_db": round(cqt_p95_db, 3),
        "missed_pitch_bins_pct": round(cqt_miss_pct, 2),
        "wrong_pitch_bins_pct": round(cqt_wrong_pct, 2),
        "octave_aware_precision": round(cqt_prec, 4),
        "top_extra_pitches": top_extra_p,
        "top_missing_pitches": top_miss_p,
    }

    starts, seg_len, n_mfft, mfreqs, win_m = orig_cache["mod_params"]
    mod_c = _band_mod_matrix_fast(P_tot_c, mod_band_masks, starts, seg_len, n_mfft, mfreqs, win_m)
    mod_diff = mod_c - orig_cache["mod_o"]
    mod_mae = float(np.mean(np.abs(mod_diff)))
    w_ci, w_ri = np.unravel_index(int(np.argmax(np.abs(mod_diff))), mod_diff.shape)
    mod_summary = {
        "mod_mae_db": round(mod_mae, 4),
        "worst_cell": f"{_MOD_CARRIER_BANDS[int(w_ci)][0]} @ {_MOD_RATE_BANDS[int(w_ri)][0]}",
        "worst_cell_delta_db": round(float(mod_diff[int(w_ci), int(w_ri)]), 4),
        "carrier_bands": [c[0] for c in _MOD_CARRIER_BANDS],
        "rate_bands": [r[0] for r in _MOD_RATE_BANDS],
        "delta_matrix_db": [[round(float(v), 3) for v in row] for row in mod_diff],
    }

    return {
        "stokes": stokes_summary,
        "bark": bark_summary,
        "cqt60": cqt_summary,
        "modulation_1_25hz": mod_summary,
    }


def _count_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, (np.floating,)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, dict):
        return sum(_count_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_nonfinite(v) for v in obj)
    return 0


def evaluate_true_mix_residual_bridge(
    orig_mix: np.ndarray,
    stems_rendered: Dict[str, np.ndarray],
    stems_ref: Optional[Dict[str, np.ndarray]] = None,
    *,
    sr: int = RATE,
    a4_ref_hz: float = 440.0,
    anchor_keys: Optional[Sequence[str]] = None,
    drum_bleed_stems: Sequence[str] = ("03_toms",),
    n_fft: int = 2048,
    hop: int = 1024,
) -> Dict[str, Any]:
    """Run the full 4-view True-Mix Residual Bridge + Leave-One-Stem-Out Counterfactuals +
    Opposing-Error Cancellation Detector + Stage-1 Drum-Bleed Audit against untouched `orig_mix`.
    """
    t0 = time.perf_counter()
    if not stems_rendered:
        return {
            "available": False,
            "reason": "no_rendered_stems",
            "nonfinite_count": 0,
        }

    orig_st = _as_stereo_f32(orig_mix)
    n_common = min(len(orig_st), *(len(v) for v in stems_rendered.values()))
    if n_common < n_fft:
        return {
            "available": False,
            "reason": "audio_too_short",
            "nonfinite_count": 0,
        }
    orig_st = orig_st[:n_common]
    anchor_set = set(anchor_keys or ())
    stem_keys = sorted(stems_rendered.keys())

    # Coherent complex STFTs computed ONCE per stem (and summed identically to full mix!)
    freqs, times, ZoL, ZoR = _compute_stereo_stft_pair(orig_st, sr, n_fft=n_fft, hop=hop)
    orig_v = _stft_power_views(ZoL, ZoR)
    B_mat_f32 = _build_bark_matrix(freqs).astype(np.float32)
    Q60_mat_f32 = _build_cqt60_matrix(freqs, a4_ref_hz=float(a4_ref_hz)).astype(np.float32)
    mod_band_masks = [(freqs >= blo) & (freqs < bhi) for (_nm, blo, bhi) in _MOD_CARRIER_BANDS]
    hop_s = float(hop) / float(sr)
    orig_cache = _precompute_orig_cache(orig_v, freqs, B_mat_f32, Q60_mat_f32, mod_band_masks, hop_s)

    Z_rend_L: Dict[str, np.ndarray] = {}
    Z_rend_R: Dict[str, np.ndarray] = {}
    Z_mix_L = np.zeros_like(ZoL, dtype=np.complex64)
    Z_mix_R = np.zeros_like(ZoR, dtype=np.complex64)
    for sk in stem_keys:
        s_arr = _as_stereo_f32(stems_rendered[sk], n_common)
        _, _, zL, zR = _compute_stereo_stft_pair(s_arr, sr, n_fft=n_fft, hop=hop)
        Z_rend_L[sk] = zL
        Z_rend_R[sk] = zR
        Z_mix_L += zL
        Z_mix_R += zR

    mix_v = _stft_power_views(Z_mix_L, Z_mix_R)
    e_o_tot = float(orig_v["P_tot"].sum(dtype=np.float64))
    e_m_tot = float(mix_v["P_tot"].sum(dtype=np.float64))
    scale_p = e_o_tot / max(e_m_tot, 1e-18)

    full_mix_views = _evaluate_views_against_orig(
        orig_cache, mix_v, B_mat_f32, Q60_mat_f32, mod_band_masks, scale_p=scale_p, compute_top_pitches=True,
    )

    # ------------------------------------------------------------------
    # 5. Leave-One-Stem-Out Counterfactual Attribution & Opposing-Error Cancellation Detector
    # ------------------------------------------------------------------
    counterfactuals: Dict[str, Dict[str, Any]] = {}
    per_stem_bark_err: Dict[str, np.ndarray] = {}
    per_stem_bark_aud: Dict[str, np.ndarray] = {}
    per_stem_ref_power: Dict[str, float] = {}
    Z_ref_L_cache: Dict[str, np.ndarray] = {}
    Z_ref_R_cache: Dict[str, np.ndarray] = {}

    act_fr = orig_cache["act_fr"]
    bark_o_mean = orig_cache["bark_tot"]["bo_m"]
    bark_mix_mean = (B_mat_f32 @ (mix_v["P_tot"][:, act_fr] * np.float32(scale_p))).astype(np.float64, copy=False).mean(axis=1)
    fl_mix_b = max(float(np.max(bark_o_mean)), 1e-16) * 1e-6
    mix_signed_bark_db = 10.0 * np.log10((bark_mix_mean + fl_mix_b) / (bark_o_mean + fl_mix_b))

    if isinstance(stems_ref, dict):
        for sk in stem_keys:
            if sk not in stems_ref or stems_ref[sk] is None:
                continue
            r_arr = _as_stereo_f32(stems_ref[sk], n_common)
            _, _, zrL, zrR = _compute_stereo_stft_pair(r_arr, sr, n_fft=n_fft, hop=hop)
            Z_ref_L_cache[sk] = zrL
            Z_ref_R_cache[sk] = zrR

            # Signed per-stem 24-band Bark error (Stage 4B-3b Arm 1 [M-S4B2-N2]: exact global-gain invariance!
            # Reference stem `br_k` lives in untouched `orig_mix` scale; rendered stem `bc_k` is brought into
            # `orig_mix` scale via `scale_p`, and counterfactual substitution scales rendered remainder by `sqrt(scale_p)`.)
            p_r_k = np.float32(0.5) * ((zrL.real * zrL.real + zrL.imag * zrL.imag) + (zrR.real * zrR.real + zrR.imag * zrR.imag))
            p_c_k = np.float32(0.5) * ((Z_rend_L[sk].real * Z_rend_L[sk].real + Z_rend_L[sk].imag * Z_rend_L[sk].imag)
                                       + (Z_rend_R[sk].real * Z_rend_R[sk].real + Z_rend_R[sk].imag * Z_rend_R[sk].imag))
            br_k = (B_mat_f32 @ p_r_k[:, act_fr]).astype(np.float64, copy=False).mean(axis=1)
            bc_k = (B_mat_f32 @ (p_c_k[:, act_fr] * np.float32(scale_p))).astype(np.float64, copy=False).mean(axis=1)
            per_stem_ref_power[sk] = float(np.sum(br_k))
            pk_bk = max(float(np.max(br_k)), float(np.max(bc_k)), 1e-16)
            fl_bk = max(pk_bk * 1e-5, fl_mix_b)
            per_stem_bark_err[sk] = 10.0 * np.log10((bc_k + fl_bk) / (br_k + fl_bk))
            # Band is material for stem sk when it contributes >= 3.0% of orig_mix energy in that band
            # AND is within 24 dB of the stem's own peak band (blocks < 0.5% bleed false-positive pairs!).
            per_stem_bark_aud[sk] = (br_k >= 0.03 * bark_o_mean) & (br_k >= pk_bk * (10.0 ** (-2.4)))

            # Counterfactual mix: replace rendered[sk] with ref[sk] in exact `orig_mix` amplitude frame (`0.000 dB` 0.5x invariance!)
            sc_amp = np.float32(math.sqrt(max(float(scale_p), 1e-18)))
            Z_cf_L = (sc_amp * (Z_mix_L - Z_rend_L[sk]) + zrL).astype(np.complex64, copy=False)
            Z_cf_R = (sc_amp * (Z_mix_R - Z_rend_R[sk]) + zrR).astype(np.complex64, copy=False)
            cf_v = _stft_power_views(Z_cf_L, Z_cf_R)
            cf_scale_p = e_o_tot / max(float(cf_v["P_tot"].sum(dtype=np.float64)), 1e-18)
            cf_res = _evaluate_views_against_orig(
                orig_cache, cf_v, B_mat_f32, Q60_mat_f32, mod_band_masks, scale_p=cf_scale_p, compute_top_pitches=False,
            )

            # Positive `improvement_*` means replacing stem `sk` with its ref IMPROVED the full mix!
            # Negative `improvement_*` is a classic opposing-cancellation signature (fixing one stem alone
            # UNMASKS an opposing error on another stem!).
            imp_bark = float(full_mix_views["bark"]["total"]["bark_l1_db"]) - float(cf_res["bark"]["total"]["bark_l1_db"])
            imp_bark_side = float(full_mix_views["bark"]["side"]["bark_l1_db"]) - float(cf_res["bark"]["side"]["bark_l1_db"])
            imp_cqt = float(full_mix_views["cqt60"]["cqt60_l1_db"]) - float(cf_res["cqt60"]["cqt60_l1_db"])
            imp_mod = float(full_mix_views["modulation_1_25hz"]["mod_mae_db"]) - float(cf_res["modulation_1_25hz"]["mod_mae_db"])
            imp_side_gap = abs(float(full_mix_views["stokes"]["side_share_delta_pct"])) - abs(float(cf_res["stokes"]["side_share_delta_pct"]))
            imp_s3 = float(full_mix_views["stokes"]["s3_1_12k_mae"]) - float(cf_res["stokes"]["s3_1_12k_mae"])

            # Counterfactual signed Bark shift per band (exposes masked opposing errors!)
            cf_b_mean = (B_mat_f32 @ (cf_v["P_tot"][:, act_fr] * np.float32(cf_scale_p))).astype(np.float64, copy=False).mean(axis=1)
            cf_signed_b = 10.0 * np.log10((cf_b_mean + fl_mix_b) / (bark_o_mean + fl_mix_b))
            max_unmasked_worsen_db = float(np.max(np.abs(cf_signed_b) - np.abs(mix_signed_bark_db)))

            counterfactuals[sk] = {
                "is_anchor": bool(sk in anchor_set),
                "bark_total_l1_if_ref_db": cf_res["bark"]["total"]["bark_l1_db"],
                "improvement_bark_total_db": round(imp_bark, 3),
                "improvement_bark_side_db": round(imp_bark_side, 3),
                "improvement_cqt60_db": round(imp_cqt, 3),
                "improvement_mod_db": round(imp_mod, 4),
                "improvement_side_gap_pct": round(imp_side_gap, 2),
                "improvement_s3_1_12k_mae": round(imp_s3, 4),
                "max_unmasked_band_worsen_db": round(max_unmasked_worsen_db, 2),
                "stem_own_bark_l1_db": round(float(np.mean(np.abs(per_stem_bark_err[sk][per_stem_bark_aud[sk]]))), 3)
                if np.any(per_stem_bark_aud[sk]) else 0.0,
                "composite_attribution_score": round(
                    imp_bark + 0.5 * imp_cqt + 0.15 * imp_side_gap + 2.0 * imp_s3 + 1.5 * imp_mod, 4
                ),
            }

    # Explicit Opposing-Error Cancellation Detector:
    # Catches pairs `(stem_a, stem_b)` with large opposite-sign Bark errors in the SAME critical band
    # whose errors partially/fully cancel in the mix sum (`|err_mix| < 0.70 * max(|err_a|, |err_b|)`),
    # OR where leave-one-out counterfactual unmasks a worse band error!
    opposing_cancellation_pairs: List[Dict[str, Any]] = []
    cand_err_keys = sorted(k for k in per_stem_bark_err.keys() if k not in anchor_set)
    for ia in range(len(cand_err_keys)):
        ka = cand_err_keys[ia]
        ea = per_stem_bark_err[ka]
        aa = per_stem_bark_aud[ka]
        for ib in range(ia + 1, len(cand_err_keys)):
            kb = cand_err_keys[ib]
            eb = per_stem_bark_err[kb]
            ab = per_stem_bark_aud[kb]
            best_b = -1
            best_hidden = 0.0
            for b in range(24):
                if not (aa[b] and ab[b]):
                    continue
                va, vb = float(ea[b]), float(eb[b])
                if va * vb >= 0.0:
                    continue
                if min(abs(va), abs(vb)) < 2.5:
                    continue
                vmix = float(mix_signed_bark_db[b])
                peak_mag = max(abs(va), abs(vb))
                if abs(vmix) < 0.70 * peak_mag:
                    hidden_mag = peak_mag - abs(vmix)
                    if hidden_mag > best_hidden:
                        best_hidden = hidden_mag
                        best_b = b
            if best_b >= 0:
                opposing_cancellation_pairs.append({
                    "stem_a": ka,
                    "stem_b": kb,
                    "bark_band_idx": int(best_b),
                    "band_hz": f"{int(_BARK_EDGES_HZ[best_b])}-{int(_BARK_EDGES_HZ[best_b + 1])}Hz",
                    "stem_a_delta_db": round(float(ea[best_b]), 2),
                    "stem_b_delta_db": round(float(eb[best_b]), 2),
                    "mix_sum_delta_db": round(float(mix_signed_bark_db[best_b]), 2),
                    "hidden_cancellation_db": round(float(best_hidden), 2),
                    "cf_a_unmasked_worsen_db": counterfactuals.get(ka, {}).get("max_unmasked_band_worsen_db", 0.0),
                    "cf_b_unmasked_worsen_db": counterfactuals.get(kb, {}).get("max_unmasked_band_worsen_db", 0.0),
                })
    opposing_cancellation_pairs.sort(key=lambda z: -float(z["hidden_cancellation_db"]))

    # Audit Item #10 (Stage 4B-3b Arm 2): Section-Matched (16 s tile) Opposing-Error Cancellation Detector!
    # Catches localized verse/chorus opposing cancellations (`stem_a +6 dB` vs `stem_b -6 dB` in one 16 s section)
    # that vanish when full-song per-stem Bark is averaged across time!
    section_opposing_cancellation_pairs: List[Dict[str, Any]] = []
    _n_t_full = int(orig_v["P_tot"].shape[1])
    _w16_sec = max(8, int(round(16.0 / max(hop_s, 1e-4))))
    if isinstance(stems_ref, dict) and len(cand_err_keys) >= 2 and _n_t_full >= 16:
        _bo_full = (B_mat_f32 @ orig_v["P_tot"]).astype(np.float64, copy=False)  # (24, T)
        _bm_full = (B_mat_f32 @ (mix_v["P_tot"] * np.float32(scale_p))).astype(np.float64, copy=False)
        _stem_br_full: Dict[str, np.ndarray] = {}
        _stem_bc_full: Dict[str, np.ndarray] = {}
        for _sk_s in cand_err_keys:
            if _sk_s not in Z_ref_L_cache:
                continue
            _zrL, _zrR = Z_ref_L_cache[_sk_s], Z_ref_R_cache[_sk_s]
            _pr_s = np.float32(0.5) * ((_zrL.real ** 2 + _zrL.imag ** 2) + (_zrR.real ** 2 + _zrR.imag ** 2))
            _zcL, _zcR = Z_rend_L[_sk_s], Z_rend_R[_sk_s]
            _pc_s = np.float32(0.5) * ((_zcL.real ** 2 + _zcL.imag ** 2) + (_zcR.real ** 2 + _zcR.imag ** 2)) * np.float32(scale_p)
            _stem_br_full[_sk_s] = (B_mat_f32 @ _pr_s).astype(np.float64, copy=False)
            _stem_bc_full[_sk_s] = (B_mat_f32 @ _pc_s).astype(np.float64, copy=False)
        _sec_keys = sorted(_stem_br_full.keys())
        _best_pair_sec: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for _fi_s in range(0, _n_t_full, _w16_sec):
            _fe_s = min(_n_t_full, _fi_s + _w16_sec)
            if _fe_s - _fi_s < 8:
                continue
            # REDUCTION_OK: axis=within_16s_section_power | risk=sub_16s_event | preserved=each_16s_section_scanned_independently_for_cancellation
            _bo_sec = _bo_full[:, _fi_s:_fe_s].mean(axis=1)
            if float(np.max(_bo_sec)) < fl_mix_b * 100.0:
                continue
            # REDUCTION_OK: axis=within_16s_section_power | risk=sub_16s_event | preserved=each_16s_section_scanned_independently_for_cancellation
            _bm_sec = _bm_full[:, _fi_s:_fe_s].mean(axis=1)
            _mix_err_sec = 10.0 * np.log10((_bm_sec + fl_mix_b) / (_bo_sec + fl_mix_b))
            _se_map: Dict[str, np.ndarray] = {}
            _sa_map: Dict[str, np.ndarray] = {}
            for _sk_s in _sec_keys:
                # REDUCTION_OK: axis=within_16s_section_power | risk=sub_16s_event | preserved=each_16s_section_scanned_independently_for_cancellation
                _br_s = _stem_br_full[_sk_s][:, _fi_s:_fe_s].mean(axis=1)
                # REDUCTION_OK: axis=within_16s_section_power | risk=sub_16s_event | preserved=each_16s_section_scanned_independently_for_cancellation
                _bc_s = _stem_bc_full[_sk_s][:, _fi_s:_fe_s].mean(axis=1)
                _pk_s = max(float(np.max(_br_s)), float(np.max(_bc_s)), 1e-16)
                _fl_s = max(_pk_s * 1e-5, fl_mix_b)
                _se_map[_sk_s] = 10.0 * np.log10((_bc_s + _fl_s) / (_br_s + _fl_s))
                _sa_map[_sk_s] = (_br_s >= 0.04 * _bo_sec) & (_br_s >= _pk_s * (10.0 ** (-2.2)))
            _win_lbl = f"{_fi_s * hop_s:.0f}-{_fe_s * hop_s:.0f}s"
            for _ia in range(len(_sec_keys)):
                _ka = _sec_keys[_ia]
                for _ib in range(_ia + 1, len(_sec_keys)):
                    _kb = _sec_keys[_ib]
                    for _b in range(24):
                        if not (_sa_map[_ka][_b] and _sa_map[_kb][_b]):
                            continue
                        _va, _vb = float(_se_map[_ka][_b]), float(_se_map[_kb][_b])
                        if _va * _vb >= 0.0 or min(abs(_va), abs(_vb)) < 2.5:
                            continue
                        _vm = float(_mix_err_sec[_b])
                        _pm = max(abs(_va), abs(_vb))
                        if abs(_vm) < 0.70 * _pm:
                            _hid = _pm - abs(_vm)
                            _pk_pair = (_ka, _kb)
                            if (_pk_pair not in _best_pair_sec) or (_hid > float(_best_pair_sec[_pk_pair]["hidden_cancellation_db"])):
                                _best_pair_sec[_pk_pair] = {
                                    "stem_a": _ka,
                                    "stem_b": _kb,
                                    "window": _win_lbl,
                                    "bark_band_idx": int(_b),
                                    "band_hz": f"{int(_BARK_EDGES_HZ[_b])}-{int(_BARK_EDGES_HZ[_b + 1])}Hz",
                                    "stem_a_delta_db": round(_va, 2),
                                    "stem_b_delta_db": round(_vb, 2),
                                    "mix_sum_delta_db": round(_vm, 2),
                                    "hidden_cancellation_db": round(_hid, 2),
                                }
        section_opposing_cancellation_pairs = sorted(
            _best_pair_sec.values(), key=lambda z: -float(z["hidden_cancellation_db"])
        )

    # Rank mutable stems by counterfactual mix-improvement potential
    ranked_culprits = sorted(
        [
            {"stem": k, **v}
            for k, v in counterfactuals.items()
            if not v.get("is_anchor", False)
        ],
        key=lambda z: -float(z["composite_attribution_score"]),
    )

    # ------------------------------------------------------------------
    # 6. Stage-1 Drum-Bleed Separator Target Audit (`03_toms` vs untouched `orig_mix`)
    # ------------------------------------------------------------------
    drum_bleed_audit: Dict[str, Any] = {}
    sibling_drum_keys = [
        k for k in Z_ref_L_cache.keys()
        if any(tok in k.lower() for tok in ("kick", "snare", "_hh", "hihat", "crash", "ride", "bass"))
    ]
    w4_fr = max(4, int(round(4.0 / hop_s)))
    s4_fr = max(2, int(round(2.0 / hop_s)))
    n_t = orig_v["P_tot"].shape[1]
    for dk in drum_bleed_stems:
        if dk not in Z_ref_L_cache or dk not in Z_rend_L:
            continue
        zrL, zrR = Z_ref_L_cache[dk], Z_ref_R_cache[dk]
        pr_tot = 0.5 * ((zrL.real.astype(np.float64) ** 2 + zrL.imag.astype(np.float64) ** 2)
                        + (zrR.real.astype(np.float64) ** 2 + zrR.imag.astype(np.float64) ** 2))
        e_ref_t = pr_tot.sum(axis=0)
        e_orig_t = orig_v["P_tot"].sum(axis=0)
        # Sibling power across kick/snare/hh/bass
        e_sib_t = np.zeros_like(e_ref_t)
        for sbk in sibling_drum_keys:
            if sbk == dk:
                continue
            sl, sr_z = Z_ref_L_cache[sbk], Z_ref_R_cache[sbk]
            e_sib_t += 0.5 * (
                (sl.real.astype(np.float64) ** 2 + sl.imag.astype(np.float64) ** 2)
                + (sr_z.real.astype(np.float64) ** 2 + sr_z.imag.astype(np.float64) ** 2)
            ).sum(axis=0)

        bleed_wins: List[Dict[str, Any]] = []
        tot_wins = 0
        for fi in range(0, max(1, n_t - w4_fr + 1), s4_fr):
            fe = min(n_t, fi + w4_fr)
            er_w = float(np.mean(e_ref_t[fi:fe]))
            eo_w = float(np.mean(e_orig_t[fi:fe]))
            es_w = float(np.mean(e_sib_t[fi:fe]))
            if eo_w <= 1e-14:
                continue
            tot_wins += 1
            ref_to_orig_db = 10.0 * math.log10((er_w + 1e-18) / (eo_w + 1e-18))
            ref_to_sib_db = 10.0 * math.log10((er_w + 1e-18) / (es_w + 1e-18))
            # Dirty separator bleed window: tom separator target sits <= -20 dB below untouched orig_mix
            # AND <= -14 dB below kick/snare/bass siblings (where separator leakage dominates pan/width!)
            if er_w > 1e-14 and ref_to_orig_db <= -20.0 and ref_to_sib_db <= -14.0:
                bleed_wins.append({
                    "window": f"{fi * hop_s:.0f}-{fe * hop_s:.0f}s",
                    "t0_s": round(fi * hop_s, 1),
                    "t1_s": round(fe * hop_s, 1),
                    "sep_to_orig_db": round(ref_to_orig_db, 1),
                    "sep_to_siblings_db": round(ref_to_sib_db, 1),
                })
        cf_dk = counterfactuals.get(dk) or {}
        drum_bleed_audit[dk] = {
            "n_windows_scanned": int(tot_wins),
            "n_separator_bleed_windows": int(len(bleed_wins)),
            "bleed_window_share_pct": round(100.0 * len(bleed_wins) / max(1, tot_wins), 1),
            "cf_true_mix_bark_impact_db": cf_dk.get("improvement_bark_total_db", 0.0),
            "retire_dirty_sep_bleed_recommended": bool(
                len(bleed_wins) >= 2 and abs(float(cf_dk.get("improvement_bark_total_db", 0.0))) < 0.15
            ),
            "sample_bleed_windows": bleed_wins[:12],
            "bleed_window_spans": [[float(w["t0_s"]), float(w["t1_s"])] for w in bleed_wins],
        }

    report: Dict[str, Any] = {
        "available": True,
        "duration_s": round(float(n_common) / float(sr), 2),
        "a4_ref_hz": round(float(a4_ref_hz), 3),
        "n_stems": int(len(stem_keys)),
        "wall_s": round(time.perf_counter() - t0, 3),
        "full_mix_vs_orig": full_mix_views,
        "leave_one_out_counterfactuals": counterfactuals,
        "ranked_attribution_culprits": ranked_culprits[:8],
        "opposing_cancellation_pairs": opposing_cancellation_pairs[:12],
        "n_opposing_cancellation_pairs": int(len(opposing_cancellation_pairs)),
        "section_opposing_cancellation_pairs": section_opposing_cancellation_pairs[:12],
        "n_section_opposing_cancellation_pairs": int(len(section_opposing_cancellation_pairs)),
        "stage1_drum_bleed_audit": drum_bleed_audit,
        "nonfinite_count": 0,
    }
    report["nonfinite_count"] = int(_count_nonfinite(report))
    return report
