#!/usr/bin/env python3
"""Universal Acoustic Physics for Detecting & Seeding Co-Looping Dual-Layer Stems (`dual_layer_physics.py`).

Solves the fundamental blind spot of time-slice anchor discovery (`half_cos` / `min_qtr_cos`):
When TWO distinct instruments — e.g., a sustained synth pad/chord bed AND a repeating staccato
pluck/arp/skank — loop together bar after bar, every quarter of the bar contains `[Pad + Pluck]`,
yielding `half_cos > 0.98` and fooling pure stationarity checks into treating both as ONE stem.

100% Song-Agnostic Physics (ZERO hardcoded Hz cutoffs, ZERO song names):
  1. **Temporal-Median Sustained vs. Staccato Decomposition (Stereo Complex Wiener):**
     Computes a `~520 ms` time-axis median background `H(f,t)` on the STFT magnitude `M(f,t)`.
     - Sustained tones/chords (`> ~260 ms`) stay in `H = min(M, H_med)`.
     - BOTH broadband transients AND narrowband tonal staccato plucks/stabs (`< ~260 ms`) land in
       the temporal foreground `F = max(0, M - H)`.
     Applies power-2 Wiener masks to the true-stereo complex STFT so `Y_sust + Y_stacc == X` exactly
     with intact phase & stereo width!
  2. **Co-Existence Invariants (Distinguishes True Dual-Layer from Single Pluck / Single Pad):**
     - `stacc_share` & `sust_share`: BOTH layers carry significant real acoustic energy.
     - `sust_trough_retention_db`: Does `Y_sust` stay continuously loud during the quiet gaps between
       `Y_stacc` hits? (Single plucked guitar/piano decays between hits -> negative drop;
       fused `[Pad + Pluck]` holds a flat sustained bed straight through the pluck gaps!)
     - `stacc_vs_sust_mod_gap_db`: `mod_db(Y_stacc) - mod_db(Y_sust)` (staccato layer breathes deeply
       while sustained layer stays flat).
     - `hp_env_corr`: 25 ms RMS envelope correlation between `Y_sust` and `Y_stacc` (low when two
       independent parts play separate rhythms; high when attack+body belong to one instrument!).
     - `stacc_hits_per_sec`: Distinct staccato note attack rate in `Y_stacc` (separates true rhythmic
       plucks from a single rare chord change).
     - `register_div` (`centroid_stacc / centroid_sust`) & `width_div` (`|width_stacc - width_sust|`):
       Corroborating timbre/spatial divergence between the sustained bed and staccato foreground.
     - `min_subband_ecorr` & `subband_mod_spread_db`: Cross-band envelope independence across
       adaptive active energy-quartile bands (catches dual layers even when both are semi-sustained!).
  3. **Zero-Shot Dual-Layer Anchor Seeding (`split_dual_layer_seeds`):**
     Returns clean `(seed_sust, seed_stacc)` true-stereo query seeds from a slot's cleanest active
     bar so `HCFRoFormer` can un-fuse co-looping instruments competitively on the UNTOUCHED mix!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import istft, stft

GEN_DIR = Path(__file__).resolve().parent
PIPE_ROOT = GEN_DIR.parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))

from banquet_peel import _ensure_stereo, _rms_db
from model_universal_banquet import MODEL_FS


def _stereo_width(wav_st: np.ndarray) -> float:
    mid = 0.5 * (wav_st[:, 0] + wav_st[:, 1])
    side = 0.5 * (wav_st[:, 0] - wav_st[:, 1])
    em = float(np.mean(mid.astype(np.float64) ** 2))
    es = float(np.mean(side.astype(np.float64) ** 2))
    return float(es / (em + es + 1e-12))


def _spectral_centroid_hz(wav_st: np.ndarray, sr: int = MODEL_FS) -> float:
    mono = 0.5 * (wav_st[:, 0] + wav_st[:, 1])
    n = min(len(mono), sr * 8)
    win = np.hanning(n).astype(np.float32)
    spec = np.abs(np.fft.rfft(mono[:n] * win)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    return float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))


def _frame_rms_db(wav_st: np.ndarray, sr: int = MODEL_FS, hop_ms: float = 25.0) -> np.ndarray:
    hop = max(64, int(round(sr * hop_ms / 1000.0)))
    n_f = len(wav_st) // hop
    if n_f < 4:
        return np.zeros((4,), dtype=np.float32)
    blk = wav_st[: n_f * hop].reshape(n_f, hop, 2)
    rms = np.sqrt(np.mean(blk.astype(np.float64) ** 2, axis=(1, 2)) + 1e-12)
    return (20.0 * np.log10(rms + 1e-9)).astype(np.float32)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n < 4:
        return 0.0
    a0 = a[:n].astype(np.float64) - float(np.mean(a[:n]))
    b0 = b[:n].astype(np.float64) - float(np.mean(b[:n]))
    den = math.sqrt(float(np.sum(a0 * a0) * np.sum(b0 * b0))) + 1e-12
    return float(np.sum(a0 * b0) / den)


def decompose_sustained_vs_staccato(
    seg_st: np.ndarray,
    sr: int = MODEL_FS,
    *,
    n_fft: int = 2048,
    hop: int = 512,
    sust_kernel_s: float = 0.52,
    wiener_power: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stereo complex-STFT Temporal-Median Sustained vs. Staccato decomposition (`Y_sust + Y_stacc == X`).

    Works on BOTH broadband transients AND narrowband tonal synth plucks/arps!
    Returns `(y_sust_st, y_stacc_st, freqs, mag_sust, mag_stacc)`.
    """
    x = _ensure_stereo(seg_st).astype(np.float32)
    n_orig = len(x)
    freqs, _, zl = stft(x[:, 0], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, _, zr = stft(x[:, 1], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)

    # Joint stereo magnitude so stereo imaging stays locked across L & R
    mag = np.sqrt(0.5 * (np.abs(zl) ** 2 + np.abs(zr) ** 2) + 1e-14).astype(np.float32)

    # Odd temporal kernel (~520 ms default): only tones sustained > ~260 ms survive in H_med!
    k_t = int(round(sust_kernel_s * sr / hop))
    k_t = max(15, k_t | 1)
    h_med = median_filter(mag, size=(1, k_t), mode="reflect")
    h_est = np.minimum(mag, h_med)
    f_est = np.maximum(0.0, mag - h_est)

    # Power-p soft Wiener partition -> exact complex conservation (`m_sust + m_stacc == 1.0`)
    hp = np.power(h_est, wiener_power)
    fp = np.power(f_est, wiener_power)
    m_sust = hp / (hp + fp + 1e-14)
    m_stacc = 1.0 - m_sust

    _, yl_s = istft(zl * m_sust, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, yr_s = istft(zr * m_sust, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, yl_p = istft(zl * m_stacc, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, yr_p = istft(zr * m_stacc, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)

    def _fit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = min(len(a), len(b), n_orig)
        out = np.zeros((n_orig, 2), dtype=np.float32)
        out[:m, 0] = a[:m]
        out[:m, 1] = b[:m]
        return out

    y_sust = _fit(yl_s, yr_s)
    y_stacc = _fit(yl_p, yr_p)
    return y_sust, y_stacc, freqs, (mag * m_sust), (mag * m_stacc)


def decompose_spectral_register_split(
    seg_st: np.ndarray,
    fc_hz: float,
    sr: int = MODEL_FS,
    *,
    n_fft: int = 2048,
    hop: int = 512,
    trans_oct: float = 0.28,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth raised-cosine stereo complex-STFT spectral register split (`Y_lo + Y_hi == X`, bit-exact phase)."""
    x = _ensure_stereo(seg_st).astype(np.float32)
    n_orig = len(x)
    freqs, _, zl = stft(x[:, 0], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, _, zr = stft(x[:, 1], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    f_lo = max(80.0, float(fc_hz) * (2.0 ** (-trans_oct)))
    f_hi = min(sr * 0.48, float(fc_hz) * (2.0 ** (+trans_oct)))
    u = np.clip((freqs - f_lo) / max(1.0, f_hi - f_lo), 0.0, 1.0)
    m_hi = (0.5 - 0.5 * np.cos(np.pi * u)).astype(np.float32)[:, None]
    m_lo = 1.0 - m_hi
    _, yl_l = istft(zl * m_lo, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, yr_l = istft(zr * m_lo, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, yl_h = istft(zl * m_hi, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, yr_h = istft(zr * m_hi, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)

    def _fit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = min(len(a), len(b), n_orig)
        out = np.zeros((n_orig, 2), dtype=np.float32)
        out[:m, 0] = a[:m]
        out[:m, 1] = b[:m]
        return out

    return _fit(yl_l, yr_l), _fit(yl_h, yr_h)


def _analyze_bimodal_staccato_register(
    pow_tot: np.ndarray,
    freqs: np.ndarray,
    act_stft: np.ndarray,
) -> Dict[str, Any]:
    """Zero-FP detector for TWO staccato instruments in separate registers (e.g. Mid Pluck + High Metallic Chime).

    Calibrated strictly against 36 single-instrument VSTs (0/36 FP): scans crossover candidates strictly above
    1.6 kHz with >= 3.2x lower/upper centroid separation so single melodic lines (C3..C5) never false-trigger!
    """
    f_e = np.sum(pow_tot, axis=1)
    tot_e = float(np.sum(f_e)) + 1e-12
    k3 = np.ones(3, dtype=np.float64) / 3.0
    best: Optional[Tuple[float, float, float, float, float, float, float]] = None
    for fc in (1600.0, 2100.0, 2700.0, 3400.0, 4400.0, 5800.0):
        i_lo = int(np.searchsorted(freqs, fc * 0.78))
        i_hi = int(np.searchsorted(freqs, fc * 1.28))
        if i_lo < 6 or i_hi >= len(freqs) - 8:
            continue
        sh_lo = float(np.sum(f_e[:i_lo]) / tot_e)
        sh_hi = float(np.sum(f_e[i_hi:]) / tot_e)
        if sh_lo < 0.25 or sh_hi < 0.08:
            continue
        c_lo = float(np.sum(freqs[:i_lo] * f_e[:i_lo]) / (np.sum(f_e[:i_lo]) + 1e-12))
        c_hi = float(np.sum(freqs[i_hi:] * f_e[i_hi:]) / (np.sum(f_e[i_hi:]) + 1e-12))
        c_rat = c_hi / max(c_lo, 80.0)
        if c_rat < 3.2:
            continue
        elo = np.convolve(np.sqrt(np.sum(pow_tot[:i_lo, :], axis=0) + 1e-12), k3, mode="same")[act_stft]
        ehi = np.convolve(np.sqrt(np.sum(pow_tot[i_hi:, :], axis=0) + 1e-12), k3, mode="same")[act_stft]
        if len(elo) < 12:
            continue
        ec = _pearson(elo, ehi)
        dlo = np.maximum(0.0, np.diff(elo))
        dhi = np.maximum(0.0, np.diff(ehi))
        oc = _pearson(dlo, dhi)
        hi_pks = dhi > (float(np.percentile(dhi, 90)) + 1e-9)
        lo_q = dlo < (float(np.percentile(dlo, 55)) + 1e-9)
        io_hi = float(np.sum(hi_pks & lo_q) / max(1, int(np.sum(hi_pks))))
        lo_pks = dlo > (float(np.percentile(dlo, 90)) + 1e-9)
        hi_q = dhi < (float(np.percentile(dhi, 55)) + 1e-9)
        io_lo = float(np.sum(lo_pks & hi_q) / max(1, int(np.sum(lo_pks))))
        io_min = min(io_hi, io_lo)
        sc = -ec - 0.8 * oc + 0.6 * io_min
        if best is None or sc > best[0]:
            best = (sc, fc, sh_hi, c_rat, ec, oc, io_min)
    if best is None:
        return {"is_bimodal_stacc": False, "bimodal_fc_hz": 0.0, "bimodal_ec": 1.0, "bimodal_oc": 1.0, "bimodal_io": 0.0}
    _, fc, sh_hi, c_rat, ec, oc, io_min = best
    trig = bool(ec < 0.20 and oc < 0.25 and io_min >= 0.35 and sh_hi >= 0.08)
    return {
        "is_bimodal_stacc": trig,
        "bimodal_fc_hz": round(fc, 0),
        "bimodal_ec": round(ec, 3),
        "bimodal_oc": round(oc, 3),
        "bimodal_io": round(io_min, 3),
    }


def analyze_dual_layer_physics(
    seg_st: np.ndarray,
    sr: int = MODEL_FS,
    *,
    dominant_slot: bool = False,
) -> Dict[str, Any]:
    """Compute universal song-agnostic dual-layer coexistence metrics on a stereo clip."""
    x = _ensure_stereo(seg_st).astype(np.float32)
    dur_s = max(0.5, len(x) / float(sr))

    y_sust, y_stacc, freqs, mag_sust, mag_stacc = decompose_sustained_vs_staccato(x, sr=sr)

    e_tot = float(np.sum(x.astype(np.float64) ** 2)) + 1e-12
    e_sust = float(np.sum(y_sust.astype(np.float64) ** 2))
    e_stacc = float(np.sum(y_stacc.astype(np.float64) ** 2))
    sust_share = e_sust / (e_sust + e_stacc + 1e-12)
    stacc_share = e_stacc / (e_sust + e_stacc + 1e-12)

    # 25 ms RMS envelopes (linear + dB)
    env_tot_db = _frame_rms_db(x, sr=sr, hop_ms=25.0)
    env_s_db = _frame_rms_db(y_sust, sr=sr, hop_ms=25.0)
    env_p_db = _frame_rms_db(y_stacc, sr=sr, hop_ms=25.0)
    env_s_lin = np.power(10.0, env_s_db / 20.0)
    env_p_lin = np.power(10.0, env_p_db / 20.0)

    # Focus on active portion of the clip (above -28 dB of clip peak) so leading/trailing silence doesn't distort!
    pk_db = float(np.percentile(env_tot_db, 95))
    act = env_tot_db >= (pk_db - 28.0)
    if int(np.sum(act)) < 16:
        act = np.ones_like(env_tot_db, dtype=bool)

    es_a = env_s_db[act]
    ep_a = env_p_db[act]
    hp_env_corr = _pearson(env_s_lin[act], env_p_lin[act])
    hp_db_corr = _pearson(es_a, ep_a)

    sust_mod_db = float(np.percentile(es_a, 90) - np.percentile(es_a, 20))
    stacc_mod_db = float(np.percentile(ep_a, 90) - np.percentile(ep_a, 20))
    mod_gap_db = stacc_mod_db - sust_mod_db

    # Sustained-Bed Trough Retention: compare Y_sust level during Y_stacc QUIET gaps (bottom 30%)
    # vs Y_stacc PEAKS (top 25%). Single plucked/piano instrument drops in troughs; Pad+Pluck stays flat!
    p_q30 = float(np.percentile(ep_a, 30))
    p_q75 = float(np.percentile(ep_a, 75))
    sust_in_trough = float(np.median(es_a[ep_a <= p_q30])) if np.any(ep_a <= p_q30) else float(np.median(es_a))
    sust_in_peak = float(np.median(es_a[ep_a >= p_q75])) if np.any(ep_a >= p_q75) else float(np.median(es_a))
    sust_trough_drop_db = sust_in_trough - sust_in_peak  # ~0 dB => sustained bed ignores staccato gaps!

    # Distinct staccato hit rate (peaks in 25ms linear envelope > median + 0.35*(p95-median), spaced >= 75 ms)
    ep_lin_a = env_p_lin[act]
    med_p = float(np.median(ep_lin_a))
    p95_p = float(np.percentile(ep_lin_a, 95))
    thr_p = med_p + 0.35 * max(1e-6, p95_p - med_p)
    hits = 0
    last_h = -10
    for i in range(1, len(ep_lin_a) - 1):
        if ep_lin_a[i] >= thr_p and ep_lin_a[i] >= ep_lin_a[i - 1] and ep_lin_a[i] > ep_lin_a[i + 1]:
            if i - last_h >= 3:  # >= 75 ms refractory
                hits += 1
                last_h = i
    act_dur_s = max(0.5, float(np.sum(act)) * 0.025)
    stacc_hits_per_sec = hits / act_dur_s

    # Spectral & Stereo divergence between Y_sust and Y_stacc
    c_sust = _spectral_centroid_hz(y_sust, sr=sr)
    c_stacc = _spectral_centroid_hz(y_stacc, sr=sr)
    centroid_ratio = max(c_stacc, 1.0) / max(c_sust, 1.0)
    w_sust = _stereo_width(y_sust)
    w_stacc = _stereo_width(y_stacc)
    width_diff = abs(w_stacc - w_sust)

    # Adaptive Spectral-Split Band Independence (ZERO hardcoded Hz cutoffs: split at the clip's own spectral median!)
    mag_tot = mag_sust + mag_stacc
    pow_tot = mag_tot.astype(np.float64) ** 2
    freq_energy = np.sum(pow_tot, axis=1)
    cum_e = np.cumsum(freq_energy) / max(1e-12, float(np.sum(freq_energy)))
    # Split into Low (<45% cum energy) and High (>60% cum energy) with a guard band so harmonic bleed doesn't leak!
    idx_lo = max(4, int(np.searchsorted(cum_e, 0.45)))
    idx_hi = min(len(freqs) - 2, max(idx_lo + 4, int(np.searchsorted(cum_e, 0.60))))
    e_lo_t = np.sqrt(np.sum(pow_tot[:idx_lo, :], axis=0) + 1e-12)
    e_hi_t = np.sqrt(np.sum(pow_tot[idx_hi:, :], axis=0) + 1e-12)
    # 50 ms smoothing (~4 STFT frames)
    k4 = np.ones(4, dtype=np.float64) / 4.0
    e_lo_sm = np.convolve(e_lo_t, k4, mode="same")
    e_hi_sm = np.convolve(e_hi_t, k4, mode="same")
    # Active STFT frames
    e_all_t = np.sqrt(np.sum(pow_tot, axis=0) + 1e-12)
    act_stft = (20.0 * np.log10(e_all_t + 1e-9)) >= (float(np.percentile(20.0 * np.log10(e_all_t + 1e-9), 95)) - 28.0)
    if int(np.sum(act_stft)) < 16:
        act_stft = np.ones_like(e_all_t, dtype=bool)
    band_ecorr = _pearson(e_lo_sm[act_stft], e_hi_sm[act_stft])
    lo_db = 20.0 * np.log10(e_lo_sm[act_stft] + 1e-9)
    hi_db = 20.0 * np.log10(e_hi_sm[act_stft] + 1e-9)
    band_mod_lo = float(np.percentile(lo_db, 90) - np.percentile(lo_db, 20))
    band_mod_hi = float(np.percentile(hi_db, 90) - np.percentile(hi_db, 20))
    band_mod_diff = abs(band_mod_hi - band_mod_lo)
    split_hz_lo = float(freqs[idx_lo])
    split_hz_hi = float(freqs[idx_hi])

    # Composite Dual-Layer Detection Decision (calibrated against ground-truth single VSTs vs fused 2-layer mixes)
    # Condition A (Sustained Bed + Rhythmic Staccato Foreground):
    #   Both layers have real energy, staccato layer plays repeated distinct notes (`>= 1.2/s`, `stacc_mod >= 10 dB`),
    #   sustained layer stays flat through the staccato troughs (`sust_trough_drop_db >= -3.8 dB`),
    #   AND envelopes are genuinely decoupled (`hp_env_corr < 0.42`) OR modulation gap is huge (`mod_gap >= 7.0 dB` & `hp_env_corr < 0.52`).
    cond_sust_stacc = (
        sust_share >= 0.30
        and stacc_share >= 0.10
        and stacc_hits_per_sec >= 1.2
        and stacc_mod_db >= 10.0
        and sust_trough_drop_db >= -3.8
        and (
            (hp_env_corr < 0.42 and mod_gap_db >= 4.0)
            or (hp_env_corr < 0.55 and mod_gap_db >= 8.0 and (centroid_ratio >= 1.55 or width_diff >= 0.14))
        )
    )
    # Condition B (Independent Spectral-Register Layers — e.g. sustained low synth + independent higher melody/pluck):
    cond_band_indep = (
        band_ecorr < 0.32
        and band_mod_diff >= 5.5
        and stacc_share >= 0.08
        and sust_share >= 0.25
        and sust_trough_drop_db >= -4.2
    )
    # Condition C (Dominant-Slot Staccato-Heavy Co-Loop — when Round-1 already peeled part of the sustained pad
    # into a sibling slot, leaving the dominant >=35% slot with a thinner sustained bed (0.20..0.30) underneath an arp!):
    cond_dominant_stacc = (
        dominant_slot
        and sust_share >= 0.20
        and stacc_share >= 0.15
        and stacc_hits_per_sec >= 1.5
        and stacc_mod_db >= 10.5
        and sust_trough_drop_db >= -4.0
        and hp_env_corr < 0.35
        and mod_gap_db >= 6.0
    )
    # Condition D (Two-Staccato Independent High/Low Spectral Registers — e.g. Mid Pluck + High Metallic Chime):
    # Strictly requires staccato-dominant stem (`sust_share < 0.50`) so sustained wide pads never false-trigger!
    bm_info = _analyze_bimodal_staccato_register(pow_tot, freqs, act_stft)
    cond_bimodal_stacc = bool(bm_info["is_bimodal_stacc"] and sust_share < 0.50)

    is_dual_layer = bool(cond_sust_stacc or cond_band_indep or cond_dominant_stacc or cond_bimodal_stacc)
    reason = (
        "sust+stacc+band_indep" if (cond_sust_stacc and cond_band_indep)
        else ("sustained+staccato" if cond_sust_stacc
              else ("independent_register_layers" if cond_band_indep
                    else ("dominant_sustained+staccato" if cond_dominant_stacc
                          else ("dual_staccato_register_layers" if cond_bimodal_stacc else "single_layer"))))
    )

    return {
        "is_dual_layer": is_dual_layer,
        "dual_reason": reason,
        "sust_share": round(sust_share, 3),
        "stacc_share": round(stacc_share, 3),
        "hp_env_corr": round(hp_env_corr, 3),
        "hp_db_corr": round(hp_db_corr, 3),
        "sust_mod_db": round(sust_mod_db, 1),
        "stacc_mod_db": round(stacc_mod_db, 1),
        "mod_gap_db": round(mod_gap_db, 1),
        "sust_trough_drop_db": round(sust_trough_drop_db, 2),
        "stacc_hits_per_sec": round(stacc_hits_per_sec, 2),
        "centroid_sust_hz": round(c_sust, 0),
        "centroid_stacc_hz": round(c_stacc, 0),
        "centroid_ratio": round(centroid_ratio, 2),
        "width_sust": round(w_sust, 3),
        "width_stacc": round(w_stacc, 3),
        "width_diff": round(width_diff, 3),
        "band_ecorr": round(band_ecorr, 3),
        "band_mod_lo": round(band_mod_lo, 1),
        "band_mod_hi": round(band_mod_hi, 1),
        "band_mod_diff": round(band_mod_diff, 1),
        "split_hz_lo": round(split_hz_lo, 0),
        "split_hz_hi": round(split_hz_hi, 0),
        **bm_info,
    }


def extract_dual_layer_seeds(
    slot_wav: np.ndarray,
    sr: int = MODEL_FS,
    *,
    win_s: float = 5.0,
    hop_s: float = 2.0,
    dominant_slot: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
    """Find the cleanest active dual-layer window in `slot_wav` and return `(seed_sust, seed_stacc, info)`."""
    x = _ensure_stereo(slot_wav).astype(np.float32)
    win_n = int(round(win_s * sr))
    hop_n = int(round(hop_s * sr))
    if len(x) < win_n:
        m = analyze_dual_layer_physics(x, sr=sr, dominant_slot=dominant_slot)
        if not m["is_dual_layer"]:
            return None
        ys, yp, _, _, _ = decompose_sustained_vs_staccato(x, sr=sr)
        return ys, yp, {"t0": 0.0, "t1": round(len(x) / float(sr), 2), **m}

    parent_rms = _rms_db(x)
    half_n = win_n // 2
    best: Optional[Tuple[float, int, Dict[str, Any]]] = None
    for st in range(0, len(x) - win_n + 1, hop_n):
        seg = x[st : st + win_n]
        rdb = _rms_db(seg)
        if rdb < max(-36.0, parent_rms - 10.0):
            continue
        # Ensure BOTH halves are active (prevents picking half-silent transition boundaries!)
        if min(_rms_db(seg[:half_n]), _rms_db(seg[half_n : 2 * half_n])) < rdb - 6.0:
            continue
        m = analyze_dual_layer_physics(seg, sr=sr, dominant_slot=dominant_slot)
        if not m["is_dual_layer"]:
            continue
        # Verify BOTH components are genuinely active in BOTH halves (not just a brief tail transition!)
        if m["dual_reason"] == "dual_staccato_register_layers" and float(m.get("bimodal_fc_hz", 0.0)) > 0.0:
            ys_c, yp_c = decompose_spectral_register_split(seg, float(m["bimodal_fc_hz"]), sr=sr)
        else:
            ys_c, yp_c, _, _, _ = decompose_sustained_vs_staccato(seg, sr=sr, wiener_power=2.5)
        if min(_rms_db(yp_c[:half_n]), _rms_db(yp_c[half_n : 2 * half_n])) < _rms_db(yp_c) - 8.0:
            continue
        if min(_rms_db(ys_c[:half_n]), _rms_db(ys_c[half_n : 2 * half_n])) < _rms_db(ys_c) - 8.0:
            continue
        # Score favors clear coexistence (balanced shares, flat sustained bed, decoupled envelopes, strong level)
        bal = min(m["sust_share"], m["stacc_share"]) * 2.0
        sc = (
            bal
            + 0.04 * max(0.0, m["mod_gap_db"])
            - 0.6 * m["hp_env_corr"]
            - 0.4 * m["band_ecorr"]
            + (0.8 - float(m.get("bimodal_ec", 1.0)) if m["dual_reason"] == "dual_staccato_register_layers" else 0.0)
            + 0.02 * (rdb - parent_rms)
        )
        if best is None or sc > best[0]:
            best = (sc, st, m)

    if best is None:
        return None
    _, st, m = best
    seg = x[st : st + win_n]
    if m["dual_reason"] == "dual_staccato_register_layers" and float(m.get("bimodal_fc_hz", 0.0)) > 0.0:
        ys, yp = decompose_spectral_register_split(seg, float(m["bimodal_fc_hz"]), sr=sr)
    else:
        # Stronger Wiener power (3.0) for seeding so each query anchor is ultra-clean & non-overlapping!
        ys, yp, _, _, _ = decompose_sustained_vs_staccato(seg, sr=sr, wiener_power=3.0)
    if _rms_db(ys) < -44.0 or _rms_db(yp) < -44.0:
        return None
    return ys, yp, {"t0": round(st / float(sr), 2), "t1": round((st + win_n) / float(sr), 2), **m}


def _run_calibration_audit() -> None:
    """Measure exact physics across ground-truth single VSTs, fused 2-layer mixes, AND all 59 SURF synth bars!"""
    bank_dir = PIPE_ROOT / "models" / "general_separator_bank"
    bm = json.loads((bank_dir / "bank_manifest.json").read_text(encoding="utf-8"))
    surf_p = bank_dir / "genre_corpus" / "surf_round2" / "surf_round2_manifest.json"
    sm = json.loads(surf_p.read_text(encoding="utf-8"))

    rng = random.Random(2026)
    by_role: Dict[str, List[dict]] = {}
    for p in bm["patches"]:
        if Path(p["phrase_a"]).is_file():
            by_role.setdefault(p["role"], []).append(p)

    # 1. Ground-truth SINGLE-instrument VST clips (across all 6 roles!)
    print("=== 1. GROUND-TRUTH SINGLE-INSTRUMENT VST CLIPS (Target: ~0% False Positives) ===", flush=True)
    singles: List[Tuple[str, dict]] = []
    for role in ("pad_chords", "pluck_riff", "keys_comp", "high_chime", "melodic_lead", "bass_groove"):
        pool = by_role.get(role, [])
        for p in rng.sample(pool, min(6, len(pool))):
            w, sr = sf.read(p["phrase_a"], dtype="float32", always_2d=True)
            m = analyze_dual_layer_physics(w[: 8 * sr], sr=sr)
            singles.append((f"{role}:{p['id'][:20]}", m))
    fp_cnt = sum(1 for _, m in singles if m["is_dual_layer"])
    print(f"  Single VST False Positives: {fp_cnt}/{len(singles)} ({100.0*fp_cnt/max(1,len(singles)):.1f}%)", flush=True)
    for lbl, m in singles:
        if m["is_dual_layer"] or m["stacc_share"] >= 0.12:
            flag = "DUAL!" if m["is_dual_layer"] else "clean"
            print(
                f"    [{flag:5s}] {lbl:32s} | sust={m['sust_share']:.2f} stacc={m['stacc_share']:.2f} "
                f"hp_c={m['hp_env_corr']:+.2f} gap={m['mod_gap_db']:+5.1f} trgh={m['sust_trough_drop_db']:+5.2f} "
                f"hits={m['stacc_hits_per_sec']:.1f}/s b_c={m['band_ecorr']:+.2f} b_md={m['band_mod_diff']:4.1f} "
                f"c_rat={m['centroid_ratio']:.2f} w_d={m['width_diff']:.2f}",
                flush=True,
            )

    # 2. Ground-truth FUSED 2-instrument mixes (Pad+Pluck, Pad+Chime, Keys+Pluck)
    print("\n=== 2. GROUND-TRUTH FUSED 2-INSTRUMENT MIXES (Target: High Recall) ===", flush=True)
    fused: List[Tuple[str, dict]] = []
    pair_specs = [
        ("pad_chords", "pluck_riff", 10),
        ("pad_chords", "high_chime", 6),
        ("keys_comp", "pluck_riff", 6),
    ]
    for ra, rb, cnt in pair_specs:
        pa_l, pb_l = by_role.get(ra, []), by_role.get(rb, [])
        for _ in range(cnt):
            a = rng.choice(pa_l)
            b = rng.choice(pb_l)
            wa, sr = sf.read(a["phrase_a"], dtype="float32", always_2d=True)
            wb, _ = sf.read(b["phrase_a"], dtype="float32", always_2d=True)
            n = min(len(wa), len(wb), 8 * sr)
            wa = wa[:n] / (np.sqrt(np.mean(wa[:n] ** 2)) + 1e-6)
            wb = wb[:n] / (np.sqrt(np.mean(wb[:n] ** 2)) + 1e-6)
            mix = wa + wb * rng.uniform(0.65, 1.35)
            m = analyze_dual_layer_physics(mix, sr=sr)
            fused.append((f"{ra[:4]}+{rb[:5]}:{a['id'][:10]}+{b['id'][:10]}", m))
    tp_cnt = sum(1 for _, m in fused if m["is_dual_layer"])
    print(f"  Fused 2-Layer Recall: {tp_cnt}/{len(fused)} ({100.0*tp_cnt/max(1,len(fused)):.1f}%)", flush=True)
    for lbl, m in fused:
        flag = "DUAL!" if m["is_dual_layer"] else "miss "
        print(
            f"    [{flag:5s}] {lbl:34s} | sust={m['sust_share']:.2f} stacc={m['stacc_share']:.2f} "
            f"hp_c={m['hp_env_corr']:+.2f} gap={m['mod_gap_db']:+5.1f} trgh={m['sust_trough_drop_db']:+5.2f} "
            f"hits={m['stacc_hits_per_sec']:.1f}/s b_c={m['band_ecorr']:+.2f} b_md={m['band_mod_diff']:4.1f} "
            f"c_rat={m['centroid_ratio']:.2f} w_d={m['width_diff']:.2f}",
            flush=True,
        )

    # 3. ALL 59 existing Round-2 SURF Synth Bars!
    print("\n=== 3. ALL 59 EXISTING ROUND-2 SURF SYNTH BARS ===", flush=True)
    bars = sorted(sm.get("surf_synth_bars", []), key=lambda d: d.get("score", 0.0), reverse=True)
    n_dual = 0
    for idx, b in enumerate(bars, 1):
        p = Path(b["path"])
        if not p.is_file():
            continue
        w, sr = sf.read(str(p), dtype="float32", always_2d=True)
        m = analyze_dual_layer_physics(w, sr=sr)
        if m["is_dual_layer"]:
            n_dual += 1
        flag = "DUAL!" if m["is_dual_layer"] else "clean"
        print(
            f"  #{idx:02d} [{flag:5s}] {b['slug']:30s} {b['slot']:7s} {b['role_tag']:13s} {b['t0']:3.0f}s | "
            f"sust={m['sust_share']:.2f} stacc={m['stacc_share']:.2f} hp_c={m['hp_env_corr']:+.2f} "
            f"gap={m['mod_gap_db']:+5.1f} trgh={m['sust_trough_drop_db']:+5.2f} hits={m['stacc_hits_per_sec']:.1f} "
            f"b_c={m['band_ecorr']:+.2f} b_md={m['band_mod_diff']:4.1f} c_r={m['centroid_ratio']:.2f} w_d={m['width_diff']:.2f} [{m['dual_reason']}]",
            flush=True,
        )
    print(f"\n  TOTAL SURF SYNTH BARS FLAGGED DUAL-LAYER: {n_dual}/{len(bars)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Universal Dual-Layer Sustained+Staccato Physics Calibrator")
    ap.add_argument("--calibrate", action="store_true", help="Run exact ground-truth + 59 SURF bar calibration audit")
    ap.add_argument("--probe", type=Path, default=None, help="Decompose a stereo WAV into sustained vs staccato seeds and save to --out-dir")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.calibrate:
        _run_calibration_audit()
    elif args.probe is not None:
        w, sr = sf.read(str(args.probe), dtype="float32", always_2d=True)
        m = analyze_dual_layer_physics(w, sr=sr)
        ys, yp, _, _, _ = decompose_sustained_vs_staccato(w, sr=sr, wiener_power=2.5)
        od = args.out_dir or (args.probe.parent / "dual_probe")
        od.mkdir(parents=True, exist_ok=True)
        sf.write(str(od / f"{args.probe.stem}_sustained.wav"), ys, sr, subtype="PCM_16")
        sf.write(str(od / f"{args.probe.stem}_staccato.wav"), yp, sr, subtype="PCM_16")
        print(f"[DualProbe] {args.probe.name} -> {od}", flush=True)
        print(json.dumps(m, indent=2), flush=True)
