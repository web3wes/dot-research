"""
Endgame System 2: Zero-Search 5 ms Neural Inverse-Synth (`audio -> Surge XT params`).

Self-contained dual-environment module:
  - `--generate` (runs in `agent-sound-search/.venv` with `pedalboard`, `mido`, `numpy`, `scipy`):
    Synthesizes diverse Surge XT `__INIT__` clips across multiprocessing workers, extracts
    104-dim phase-aware acoustic features + 14 normalized Surge XT parameters, and saves
    `data/surge_inverse_dataset.npz`.
  - `--train` (runs in `<PYTHON_VENV>` with PyTorch + CUDA RTX 5070 Ti):
    Trains a 3-block Residual-MLP (`104 -> 384 -> ResBlock(384)x3 -> 192 -> 14 -> Sigmoid`)
    with LayerNorm, SiLU, Dropout(0.08), AdamW, CosineAnnealingLR, SmoothL1Loss, plus
    regularized Mahalanobis + whitened-L2 OOD distribution statistics, and saves
    `data/surge_inverse_model.pt`.
  - `--predict` / `predict_surge_params_from_audio(...)`:
    Runs in PyTorch (CUDA/CPU) when `torch` is installed, OR falls back transparently to a
    bit-identical pure-NumPy forward pass (reading `data/surge_inverse_model.pt` directly via
    Python's stdlib `zipfile` + `pickle` with ZERO `torch` or `pedalboard` dependency!).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import pickle
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parent
DATA_DIR = REPO / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "surge_inverse_dataset.npz"
DEFAULT_MODEL_PATH = DATA_DIR / "surge_inverse_model.pt"

TARGET_SR = 44100
CLIP_DUR_S = 1.20
GATE_DUR_S = 0.65
FEATURE_DIM = 104

# Fixed clean Surge XT `__INIT__` routing & engine config applied before the 14 continuous knobs.
# NOTE: Surge XT `__INIT__` defaults `a_filter_configuration="Wide"` (F1=Left, F2=Right),
# `a_waveshaper_type="Off"`, and `a_filter_eg_sustain=1.0`. Setting `Serial 1`, `Soft` waveshaper,
# and a dynamic Filter EG makes all 14 continuous knobs stereo-balanced and acoustically observable.
SURGE_STATIC_BASE_PARAMS: dict[str, Any] = {
    "a_filter_configuration": "Serial 1",
    "a_osc_1_route": "Filter 1",
    "a_noise_route": "Filter 2",
    "a_osc_1_type": "Classic",
    "a_osc_1_unison_voices": "3 voices",
    "a_filter_1_type": "LP 12 dB",
    "a_waveshaper_type": "Medium",
    "a_noise_mute": 0.0,
    "a_osc_drift": 0.0,
    "b_osc_drift": 0.0,
    "a_filter_eg_attack": 0.0,
    "a_filter_eg_decay": 0.42,
    "a_filter_eg_sustain": 0.15,
    "a_filter_eg_release": 0.30,
    "a_pitch_bend_up_range": "2 semitones",
    "a_pitch_bend_down_range": "2 semitones",
    "b_pitch_bend_up_range": "2 semitones",
    "b_pitch_bend_down_range": "2 semitones",
}

# Exact 14 continuous Surge XT parameters and their Surge raw_value bounds [lo, hi].
# Note: `a_osc_1_shape` spans [-100%, +100%] ([-1, 1]) over Surge raw_value [0.0, 1.0].
SURGE_PARAM_SPECS: list[tuple[str, float, float]] = [
    ("a_osc_1_shape", 0.00, 1.00),
    ("a_osc_1_width_1", 0.05, 0.95),
    ("a_osc_1_unison_detune", 0.00, 0.40),
    ("a_osc_1_sub_mix", 0.00, 0.90),
    ("a_noise_volume", 0.00, 0.70),
    ("a_noise_color", 0.10, 0.90),
    ("a_filter_1_cutoff", 0.12, 0.92),
    ("a_filter_1_resonance", 0.00, 0.65),
    ("a_filter_1_feg_mod_amount", 0.00, 0.85),
    ("a_waveshaper_drive", 0.00, 0.85),
    ("a_amp_eg_attack", 0.00, 0.72),
    ("a_amp_eg_decay", 0.08, 0.85),
    ("a_amp_eg_sustain", 0.05, 0.95),
    ("a_amp_eg_release", 0.06, 0.80),
]

PARAM_NAMES: list[str] = [s[0] for s in SURGE_PARAM_SPECS]
PARAM_LO = np.array([s[1] for s in SURGE_PARAM_SPECS], dtype=np.float32)
PARAM_HI = np.array([s[2] for s in SURGE_PARAM_SPECS], dtype=np.float32)
NUM_PARAMS = len(SURGE_PARAM_SPECS)

AUTOMATION_PARAMS: dict[str, dict[str, float]] = {
    "a_filter_1_cutoff": {"min_span": 0.055, "eps": 0.015},
    "a_waveshaper_drive": {"min_span": 0.075, "eps": 0.016},
    "a_noise_volume": {"min_span": 0.070, "eps": 0.016},
}

CHORD_TEMPLATES: list[tuple[int, ...]] = [
    (0, 4, 7),        # Major triad
    (0, 3, 7),        # Minor triad
    (0, 2, 7),        # Sus2
    (0, 5, 7),        # Sus4
    (0, 3, 6),        # Diminished
    (0, 4, 8),        # Augmented
    (0, 4, 7, 11),    # Maj7
    (0, 3, 7, 10),    # Min7
    (0, 4, 7, 10),    # Dom7
    (0, 3, 7, 14),    # Min add9
    (0, 4, 7, 14),    # Maj add9
    (0, 7, 12),       # Open 5th + octave
]


def norm_to_raw(y_norm: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] parameter vector(s) to Surge XT raw_value ranges."""
    y = np.clip(np.asarray(y_norm, dtype=np.float32), 0.0, 1.0)
    return PARAM_LO + y * (PARAM_HI - PARAM_LO)


def raw_to_norm(y_raw: np.ndarray) -> np.ndarray:
    """Map Surge XT raw_value parameter vector(s) to normalized [0, 1] targets."""
    y = np.asarray(y_raw, dtype=np.float32)
    return np.clip((y - PARAM_LO) / np.maximum(PARAM_HI - PARAM_LO, 1e-8), 0.0, 1.0)


def raw_vec_to_overrides(raw_vec: np.ndarray) -> dict[str, Any]:
    """Build a complete Surge XT `__INIT__` `param_overrides` recipe dict from a 14-dim raw vector."""
    ov: dict[str, Any] = dict(SURGE_STATIC_BASE_PARAMS)
    rv = np.asarray(raw_vec, dtype=np.float64)
    for i, (name, lo, hi) in enumerate(SURGE_PARAM_SPECS):
        ov[name] = round(float(np.clip(rv[i], lo, hi)), 4)
    return ov


# =============================================================================
# 1. PURE-NUMPY 104-DIM PHASE-AWARE ACOUSTIC FEATURE EXTRACTOR (< 2 ms/clip)
# =============================================================================
_FB_CACHE: dict[tuple[int, int], dict[str, Any]] = {}


def _build_log_filterbank(freqs: np.ndarray, n_bands: int, f_lo: float, f_hi: float) -> np.ndarray:
    """Triangular log-frequency filterbank matrix of shape `(n_bins, n_bands)` with unit-sum columns."""
    edges = np.geomspace(f_lo, min(f_hi, float(freqs[-1]) * 0.995), n_bands + 2)
    fb = np.zeros((len(freqs), n_bands), dtype=np.float32)
    for b in range(n_bands):
        left, center, right = edges[b], edges[b + 1], edges[b + 2]
        up = (freqs >= left) & (freqs <= center)
        dn = (freqs > center) & (freqs <= right)
        if np.any(up):
            fb[up, b] = (freqs[up] - left) / max(center - left, 1e-6)
        if np.any(dn):
            fb[dn, b] = (right - freqs[dn]) / max(right - center, 1e-6)
        # Ensure narrow low-frequency bands always capture at least the nearest FFT bin
        s = float(np.sum(fb[:, b]))
        if s < 1e-6:
            idx = int(np.argmin(np.abs(freqs - center)))
            fb[idx, b] = 1.0
        else:
            fb[:, b] /= s
    return fb


def _get_dsp_tables(sr: int, nfft: int = 4096) -> dict[str, Any]:
    key = (int(sr), int(nfft))
    cached = _FB_CACHE.get(key)
    if cached is not None:
        return cached
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sr)).astype(np.float32)
    fb32 = _build_log_filterbank(freqs, 32, 35.0, min(18000.0, sr * 0.45))
    fb16 = _build_log_filterbank(freqs, 16, 35.0, min(16000.0, sr * 0.45))
    hann_4096 = np.hanning(nfft).astype(np.float32)
    hann_1024 = np.hanning(1024).astype(np.float32)
    freqs_f0 = np.fft.rfftfreq(8192, 1.0 / float(sr)).astype(np.float32)
    hann_8192 = np.hanning(8192).astype(np.float32)
    mask_bb = (freqs >= 35.0) & (freqs <= min(18000.0, sr * 0.45))
    mask_grit = (freqs >= 1400.0) & (freqs <= 6500.0)
    mask_hf = (freqs >= 6000.0) & (freqs <= min(16000.0, sr * 0.45))
    f0_lo_bin = int(np.searchsorted(freqs_f0, 52.0))
    f0_hi_bin = int(np.searchsorted(freqs_f0, 1760.0))
    tbl = {
        "nfft": nfft,
        "freqs": freqs,
        "fb32": fb32,
        "fb16": fb16,
        "hann_4096": hann_4096,
        "hann_1024": hann_1024,
        "freqs_f0": freqs_f0,
        "hann_8192": hann_8192,
        "mask_bb": mask_bb,
        "mask_grit": mask_grit,
        "mask_hf": mask_hf,
        "f0_lo_bin": f0_lo_bin,
        "f0_hi_bin": f0_hi_bin,
        "df_f0": float(sr) / 8192.0,
        "log2_freqs_bb": np.log2(np.maximum(freqs[mask_bb], 20.0)).astype(np.float32),
    }
    _FB_CACHE[key] = tbl
    return tbl


def _region_power_spectrum(seg: np.ndarray, nfft: int, win: np.ndarray, max_frames: int = 4) -> np.ndarray:
    """Fast averaged power spectrum for a mono audio segment using `float32` rfft."""
    n = len(seg)
    if n <= 0:
        return np.full(nfft // 2 + 1, 1e-12, dtype=np.float32)
    if n <= nfft:
        buf = np.zeros(nfft, dtype=np.float32)
        if n == nfft:
            buf[:] = seg * win
        else:
            w = np.hanning(n).astype(np.float32) if n >= 4 else np.ones(n, dtype=np.float32)
            buf[:n] = seg * w
        spec = np.fft.rfft(buf)
        return (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32) / float(max(n, 1))
    # Evenly spaced overlapping frames across the segment
    starts = np.linspace(0, n - nfft, max_frames, dtype=np.int64)
    idx = starts[:, None] + np.arange(nfft, dtype=np.int64)[None, :]
    frames = seg[idx] * win[None, :]
    specs = np.fft.rfft(frames, axis=1)
    pwr = (specs.real * specs.real + specs.imag * specs.imag).mean(axis=0).astype(np.float32)
    return pwr / float(nfft)


def _estimate_f0_harmonics_and_poly(
    sus_seg: np.ndarray, tbl: dict[str, Any], sr: int
) -> tuple[float, np.ndarray, float]:
    """
    Estimate fundamental `f0` (Hz), 6 harmonic ratios `[H1/tot, H2/H1..H6/H1]` (dB-scaled),
    and continuous polyphony score in `[0, 1]` from the sustain segment.
    """
    nfft_f0 = 8192
    n = len(sus_seg)
    if n <= 0:
        return 220.0, np.zeros(6, dtype=np.float32), 0.0

    # Take up to 2 centered 8192-sample frames from sustain
    if n >= nfft_f0:
        s0 = max(0, (n - nfft_f0) // 2)
        buf = sus_seg[s0 : s0 + nfft_f0] * tbl["hann_8192"]
    else:
        buf = np.zeros(nfft_f0, dtype=np.float32)
        w = np.hanning(n).astype(np.float32) if n >= 4 else np.ones(n, dtype=np.float32)
        buf[:n] = sus_seg * w

    spec = np.fft.rfft(buf)
    pwr = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    tot_p = float(np.sum(pwr)) + 1e-12

    # Harmonic Sum Spectrum (HSS) over 52..1760 Hz with mild sub-octave bias check
    lo_b = tbl["f0_lo_bin"]
    hi_b = tbl["f0_hi_bin"]
    n_bins = len(pwr)
    cand_bins = np.arange(lo_b, hi_b, dtype=np.int64)
    log_p = np.log1p(pwr / (tot_p / n_bins + 1e-12))

    # Weighted sum of harmonics 1..5 in log-power domain (robust to filtered-out fundamentals and chords)
    hss = log_p[cand_bins].copy()
    for h, w_h in ((2, 0.72), (3, 0.55), (4, 0.40), (5, 0.28)):
        hb = cand_bins * h
        valid = hb < n_bins
        hss[valid] += w_h * log_p[hb[valid]]

    best_rel = int(np.argmax(hss))
    f0_bin = int(cand_bins[best_rel])

    # Only step down to half_bin when sub-octave is genuinely dominant (avoids sub-oscillator
    # hijacking f0 and scrambling Osc 1 harmonic ratios H2..H6/H1!)
    half_bin = f0_bin // 2
    if half_bin >= lo_b:
        p_full = float(np.max(pwr[max(1, f0_bin - 2) : min(n_bins, f0_bin + 3)]))
        p_half = float(np.max(pwr[max(1, half_bin - 2) : min(n_bins, half_bin + 3)]))
        half_rel = half_bin - lo_b
        if p_half > p_full * 0.90 and (0 <= half_rel < len(hss) and float(hss[half_rel]) > float(hss[best_rel]) * 0.92):
            f0_bin = half_bin

    # Parabolic peak refinement around f0_bin
    if 1 <= f0_bin < n_bins - 1:
        y0, y1, y2 = float(pwr[f0_bin - 1]), float(pwr[f0_bin]), float(pwr[f0_bin + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0
    f0_hz = float(np.clip((f0_bin + delta) * tbl["df_f0"], 45.0, 2200.0))

    # Measure harmonic energies H1..H6 in a +-2.5% window around k*f0
    h_energies = np.zeros(6, dtype=np.float32)
    harm_mask = np.zeros(n_bins, dtype=bool)
    df = tbl["df_f0"]
    for k in range(1, 7):
        fc = k * f0_hz
        if fc >= sr * 0.47:
            h_energies[k - 1] = 1e-12
            continue
        bw = max(2.2 * df, fc * 0.030)
        b0 = max(1, int(math.floor((fc - bw) / df)))
        b1 = min(n_bins, int(math.ceil((fc + bw) / df)) + 1)
        h_energies[k - 1] = float(np.sum(pwr[b0:b1])) + 1e-12
        harm_mask[b0:b1] = True

    # Also mask harmonics 7..12 for clean polyphony residual estimation
    for k in range(7, 13):
        fc = k * f0_hz
        if fc >= sr * 0.45:
            break
        bw = max(2.0 * df, fc * 0.025)
        b0 = max(1, int(math.floor((fc - bw) / df)))
        b1 = min(n_bins, int(math.ceil((fc + bw) / df)) + 1)
        harm_mask[b0:b1] = True

    # 6 harmonic features (dB / 30 for clean [-2, 1] dynamic range):
    # [0]: H1 / total_energy (dB); [1..5]: H2/H1 .. H6/H1 (dB)
    h_feats = np.zeros(6, dtype=np.float32)
    h_feats[0] = float(np.clip(10.0 * math.log10(float(h_energies[0]) / tot_p + 1e-12), -60.0, 0.0)) / 30.0
    h1 = float(h_energies[0])
    for k in range(1, 6):
        ratio_db = 10.0 * math.log10(float(h_energies[k]) / h1 + 1e-12)
        h_feats[k] = float(np.clip(ratio_db, -60.0, 30.0)) / 30.0

    # Continuous polyphony score: tonal peaks NOT belonging to f0's harmonic series in [f0*1.15 .. 3500 Hz]
    p_lo = max(lo_b, int(math.ceil(f0_hz * 1.12 / df)))
    p_hi = min(n_bins, int(math.floor(3500.0 / df)))
    if p_hi > p_lo + 4:
        sub_p = pwr[p_lo:p_hi]
        sub_nh = ~harm_mask[p_lo:p_hi]
        # Ignore broadband noise by counting only strong tonal peaks (> 6x local median)
        med_p = float(np.median(sub_p)) + 1e-12
        tonal_nh = sub_p[sub_nh & (sub_p > med_p * 6.0)]
        in_harm = float(np.sum(pwr[lo_b:p_hi][harm_mask[lo_b:p_hi]])) + 1e-12
        poly_ratio = float(np.sum(tonal_nh)) / (in_harm + float(np.sum(tonal_nh)) + 1e-12)
        poly_score = float(np.clip(poly_ratio * 2.2, 0.0, 1.0))
    else:
        poly_score = 0.0

    return f0_hz, h_feats, poly_score


def extract_inverse_synth_features(audio_stereo: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Extract exact 104-dim scale-invariant phase-aware acoustic feature vector in pure NumPy (< 2 ms):
      [0:32]   32-band log-spaced spectral power on attack (`0-80 ms`), relative dB
      [32:64]  32-band log-spaced spectral power on sustain (`80-450 ms`), relative dB
      [64:80]  16-band log-spaced spectral power on release/tail (`450 ms+`), relative dB
      [80:86]  6 harmonic ratios (`H1/tot`, `H2/H1..H6/H1`)
      [86]     Attack rise time `log1p(t_10_90_ms)`
      [87]     Peak-to-sustain RMS ratio (dB)
      [88]     Release decay slope (`dB/s`)
      [89]     Crest factor (`dB`)
      [90]     Broadband spectral centroid (`log2 Hz`)
      [91]     Spectral bandwidth (`octaves`)
      [92]     Spectral flatness (`dB`)
      [93]     Spectral rolloff85 (`log2 Hz`)
      [94]     Spectral rolloff95 (`log2 Hz`)
      [95]     Upper-mid grit share (`1.4-6.5 kHz`, dB)
      [96]     HF noise share (`6-16 kHz`, dB)
      [97]     Stereo side share (`E_side / (E_mid + E_side)`)
      [98]     Log fundamental pitch `log2(f0 / 440.0)`
      [99]     Polyphony flag / chordal density (`[0, 1]`)
      [100:104] 4 spectral-flux & temporal modulation stats:
                (flux_mean, decay_slope_gate_db_s, flux_atk_vs_sus_log_ratio, mod_depth_2_15hz)
    """
    arr = np.asarray(audio_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    n = arr.shape[0]
    if n < 64:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    # Remove DC and RMS-normalize cleanly for scale invariance across real stems vs VST renders
    arr = arr - np.mean(arr, axis=0, keepdims=True)
    mid = 0.5 * (arr[:, 0] + arr[:, 1])
    side = 0.5 * (arr[:, 0] - arr[:, 1])
    e_mid = float(np.mean(mid * mid))
    e_side = float(np.mean(side * side))
    rms_tot = math.sqrt(e_mid + e_side + 1e-16)
    if rms_tot < 1e-7:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    inv_rms = np.float32(1.0 / rms_tot)
    mid_n = mid * inv_rms
    stereo_side_share = float(e_side / (e_mid + e_side + 1e-16))

    tbl = _get_dsp_tables(sr, nfft=4096)
    nfft = tbl["nfft"]

    # Phase boundaries: attack 0..80 ms, sustain 80..450 ms, release/tail 450 ms..end
    i_atk = min(n, max(64, int(round(0.080 * sr))))
    i_sus = min(n, max(i_atk + 64, int(round(0.450 * sr))))
    seg_atk = mid_n[:i_atk]
    seg_sus = mid_n[i_atk:i_sus] if i_sus > i_atk else mid_n[:i_atk]
    seg_rel = mid_n[i_sus:] if n > i_sus + 64 else mid_n[max(0, n - i_atk) :]

    # 1. 32 + 32 + 16 log-spaced spectral power bands (relative dB vs normalized total energy)
    p_atk = _region_power_spectrum(seg_atk, nfft, tbl["hann_4096"], max_frames=1)
    p_sus = _region_power_spectrum(seg_sus, nfft, tbl["hann_4096"], max_frames=4)
    p_rel = _region_power_spectrum(seg_rel, nfft, tbl["hann_4096"], max_frames=5)

    # Weight each region spectrum by its actual mean-square energy (already normalized by global RMS^2 = 1)
    e_atk = float(np.mean(seg_atk * seg_atk)) + 1e-12
    e_sus = float(np.mean(seg_sus * seg_sus)) + 1e-12
    e_rel = float(np.mean(seg_rel * seg_rel)) + 1e-12
    p_atk_cal = p_atk * (e_atk / (float(np.sum(p_atk)) + 1e-12))
    p_sus_cal = p_sus * (e_sus / (float(np.sum(p_sus)) + 1e-12))
    p_rel_cal = p_rel * (e_rel / (float(np.sum(p_rel)) + 1e-12))

    b_atk = np.clip(10.0 * np.log10(p_atk_cal @ tbl["fb32"] + 1e-10), -90.0, 10.0).astype(np.float32) / 30.0
    b_sus = np.clip(10.0 * np.log10(p_sus_cal @ tbl["fb32"] + 1e-10), -90.0, 10.0).astype(np.float32) / 30.0
    b_rel = np.clip(10.0 * np.log10(p_rel_cal @ tbl["fb16"] + 1e-10), -90.0, 10.0).astype(np.float32) / 30.0

    # 2. Harmonics H1..H6, f0, polyphony on sustain segment
    f0_hz, h_feats, poly_score = _estimate_f0_harmonics_and_poly(seg_sus, tbl, sr)
    log_f0 = float(math.log2(max(f0_hz, 30.0) / 440.0))

    # 3. Fast 10 ms RMS envelope for attack rise, peak-to-sustain, release slope, and 2-15 Hz modulation
    hop_env = max(64, int(round(0.010 * sr)))  # 10 ms hop -> 100 Hz envelope rate
    n_env = max(4, n // hop_env)
    env_blocks = mid_n[: n_env * hop_env].reshape(n_env, hop_env)
    env_rms = np.sqrt(np.mean(env_blocks * env_blocks, axis=1) + 1e-12).astype(np.float32)
    env_db = 20.0 * np.log10(env_rms + 1e-6)

    # Attack rise time t_10_90_ms (within first 650 ms gate window)
    gate_frames = min(n_env, max(4, int(round(0.650 / 0.010))))
    env_gate = env_rms[:gate_frames]
    pk_idx = int(np.argmax(env_gate))
    pk_val = float(env_gate[pk_idx]) + 1e-9
    above10 = np.where(env_gate[: pk_idx + 1] >= 0.10 * pk_val)[0]
    above90 = np.where(env_gate[: pk_idx + 1] >= 0.90 * pk_val)[0]
    i10 = int(above10[0]) if len(above10) else 0
    i90 = int(above90[0]) if len(above90) else pk_idx
    t_10_90_ms = max(0.0, float(i90 - i10) * (hop_env / float(sr)) * 1000.0)
    # Finer sub-10ms refinement if peak occurs in first 20 ms
    if i90 <= 2:
        sub_n = min(n, int(round(0.030 * sr)))
        abs_sub = np.abs(mid_n[:sub_n])
        # Smooth with 1 ms moving average
        k_sm = max(4, int(round(0.001 * sr)))
        sm = np.convolve(abs_sub, np.ones(k_sm, dtype=np.float32) / k_sm, mode="same")
        p_sm = float(np.max(sm)) + 1e-9
        a10 = np.where(sm >= 0.10 * p_sm)[0]
        a90 = np.where(sm >= 0.90 * p_sm)[0]
        if len(a10) and len(a90):
            t_10_90_ms = max(0.0, float(int(a90[0]) - int(a10[0])) / float(sr) * 1000.0)
    attack_feat = float(math.log1p(t_10_90_ms))

    # Peak-to-sustain ratio (dB): peak during gate vs late-gate sustain (500..640 ms) -> isolates a_amp_eg_sustain
    s_s0 = min(n_env - 1, max(pk_idx + 1, int(round(0.500 / 0.010))))
    s_s1 = min(n_env, max(s_s0 + 1, int(round(0.640 / 0.010))))
    sus_rms_val = float(np.median(env_rms[s_s0:s_s1])) + 1e-7
    peak_to_sustain_db = float(np.clip(20.0 * math.log10(pk_val / sus_rms_val), -12.0, 48.0)) / 20.0

    # Within-gate post-peak decay slope (dB/s) from pk_idx to min(640ms, pk_idx+240ms) -> isolates a_amp_eg_decay
    d_end = min(gate_frames, max(pk_idx + 3, pk_idx + int(round(0.240 / 0.010))))
    if d_end - pk_idx >= 3:
        y_dec = env_db[pk_idx:d_end]
        t_dec = np.arange(len(y_dec), dtype=np.float32) * (hop_env / float(sr))
        t_dc = t_dec - float(np.mean(t_dec))
        decay_slope_gate_db_s = float(np.sum(t_dc * (y_dec - float(np.mean(y_dec)))) / (float(np.sum(t_dc * t_dc)) + 1e-9))
        decay_slope_gate_db_s = float(np.clip(decay_slope_gate_db_s, -180.0, 40.0)) / 50.0
    else:
        decay_slope_gate_db_s = 0.0

    # Release decay slope (dB/s) after gate release (650 ms..end, or post-peak tail on shorter windows)
    rel_start = min(n_env - 3, max(pk_idx + 1, int(round(0.660 / 0.010))))
    rel_db = env_db[rel_start:]
    if len(rel_db) >= 3:
        # Fit slope only while above noise floor (-55 dB relative to peak) to measure true exponential decay rate
        floor_db = float(np.max(env_db)) - 55.0
        active_rel = np.where(rel_db > floor_db)[0]
        if len(active_rel) >= 3:
            end_r = int(active_rel[-1]) + 1
            y_r = rel_db[:end_r]
        else:
            y_r = rel_db[: min(len(rel_db), 8)]
        t_r = np.arange(len(y_r), dtype=np.float32) * (hop_env / float(sr))
        t_c = t_r - float(np.mean(t_r))
        denom_t = float(np.sum(t_c * t_c)) + 1e-9
        slope_db_s = float(np.sum(t_c * (y_r - float(np.mean(y_r)))) / denom_t)
        slope_db_s = float(np.clip(slope_db_s, -220.0, 40.0)) / 60.0
    else:
        slope_db_s = 0.0

    # Crest factor (dB) on active normalized waveform
    peak_amp = float(np.max(np.abs(mid_n))) + 1e-9
    rms_mid_n = float(np.sqrt(np.mean(mid_n * mid_n) + 1e-12))
    crest_db = float(np.clip(20.0 * math.log10(peak_amp / (rms_mid_n + 1e-9)), 0.0, 36.0)) / 12.0

    # 4. Broadband spectral descriptors (combined across whole active clip)
    p_bb_full = 0.25 * p_atk_cal + 0.55 * p_sus_cal + 0.20 * p_rel_cal
    m_bb = tbl["mask_bb"]
    p_bb = p_bb_full[m_bb] + 1e-14
    f_bb = tbl["freqs"][m_bb]
    log2_f = tbl["log2_freqs_bb"]
    sum_bb = float(np.sum(p_bb)) + 1e-14
    probs = p_bb / sum_bb

    cent_log2 = float(np.sum(probs * log2_f))
    bw_oct = float(math.sqrt(max(0.0, float(np.sum(probs * ((log2_f - cent_log2) ** 2))))))
    # Spectral flatness (geometric mean / arithmetic mean in dB)
    flatness_db = float(
        np.clip(10.0 * (float(np.mean(np.log10(p_bb))) - math.log10(float(np.mean(p_bb)) + 1e-14)), -60.0, 0.0)
    ) / 30.0
    csum = np.cumsum(probs)
    r85_idx = min(len(f_bb) - 1, int(np.searchsorted(csum, 0.85)))
    r95_idx = min(len(f_bb) - 1, int(np.searchsorted(csum, 0.95)))
    roll85_log2 = float(math.log2(max(float(f_bb[r85_idx]), 35.0)))
    roll95_log2 = float(math.log2(max(float(f_bb[r95_idx]), 35.0)))

    e_grit = float(np.sum(p_bb_full[tbl["mask_grit"]])) + 1e-14
    e_hf = float(np.sum(p_bb_full[tbl["mask_hf"]])) + 1e-14
    grit_share_db = float(np.clip(10.0 * math.log10(e_grit / sum_bb + 1e-12), -60.0, 0.0)) / 30.0
    hf_share_db = float(np.clip(10.0 * math.log10(e_hf / sum_bb + 1e-12), -70.0, 0.0)) / 30.0

    # 5. 4 spectral-flux & temporal modulation stats (fast 1024-pt STFT at 512 hop ~11.6 ms)
    nfft_fl = 1024
    hop_fl = 512
    if n >= nfft_fl + hop_fl:
        n_fl = (n - nfft_fl) // hop_fl + 1
        starts_fl = np.arange(n_fl, dtype=np.int64) * hop_fl
        idx_fl = starts_fl[:, None] + np.arange(nfft_fl, dtype=np.int64)[None, :]
        fr_fl = mid_n[idx_fl] * tbl["hann_1024"][None, :]
        sp_fl = np.abs(np.fft.rfft(fr_fl, axis=1)).astype(np.float32)
        # Normalize each frame's spectrum by its L2 norm so flux captures TIMBRAL motion (FEG sweep + unison phasing)
        norms = np.sqrt(np.sum(sp_fl * sp_fl, axis=1, keepdims=True) + 1e-10)
        sp_norm = sp_fl / norms
        diff_fl = np.maximum(0.0, sp_norm[1:] - sp_norm[:-1])
        flux = np.sqrt(np.mean(diff_fl * diff_fl, axis=1) + 1e-12)
        flux_mean = float(np.mean(flux))
        flux_std = float(np.std(flux))
        # Attack (0..120 ms) vs sustain (120..450 ms) spectral flux ratio -> FEG sweep detector
        f_atk_end = min(len(flux), max(2, int(round(0.120 * sr / hop_fl))))
        f_sus_end = min(len(flux), max(f_atk_end + 2, int(round(0.450 * sr / hop_fl))))
        fl_atk = float(np.mean(flux[:f_atk_end])) + 1e-5
        fl_sus = float(np.mean(flux[f_atk_end:f_sus_end])) + 1e-5 if f_sus_end > f_atk_end else fl_atk
        flux_atk_vs_sus = float(np.clip(math.log(fl_atk / fl_sus), -4.0, 4.0))
    else:
        flux_mean, flux_std, flux_atk_vs_sus = 0.0, 0.0, 0.0

    # 2-15 Hz envelope modulation depth during sustain (unison detune beating!)
    m_s0 = min(n_env - 4, max(0, int(round(0.080 / 0.010))))
    m_s1 = min(n_env, max(m_s0 + 8, int(round(0.650 / 0.010))))
    env_sus = env_rms[m_s0:m_s1]
    if len(env_sus) >= 12:
        env_sus_c = env_sus - float(np.mean(env_sus))
        dc_p = float(np.mean(env_sus) ** 2) + 1e-10
        mod_spec = np.abs(np.fft.rfft(env_sus_c * np.hanning(len(env_sus_c)).astype(np.float32))) ** 2
        mod_freqs = np.fft.rfftfreq(len(env_sus_c), hop_env / float(sr))
        m_band = (mod_freqs >= 2.0) & (mod_freqs <= 15.0)
        mod_e = float(np.sum(mod_spec[m_band])) / (float(len(env_sus_c)) ** 2 * dc_p + 1e-10)
        mod_depth = float(np.clip(math.log1p(mod_e * 100.0), 0.0, 6.0))
    else:
        mod_depth = 0.0

    scalars = np.array(
        [
            attack_feat,
            peak_to_sustain_db,
            slope_db_s,
            crest_db,
            (cent_log2 - 9.0) / 3.0,
            bw_oct,
            flatness_db,
            (roll85_log2 - 10.0) / 3.0,
            (roll95_log2 - 11.0) / 3.0,
            grit_share_db,
            hf_share_db,
            stereo_side_share,
            log_f0,
            poly_score,
            flux_mean * 10.0,
            decay_slope_gate_db_s,
            flux_atk_vs_sus,
            mod_depth,
        ],
        dtype=np.float32,
    )
    feat = np.concatenate([b_atk, b_sus, b_rel, h_feats, scalars], axis=0)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    assert feat.shape == (FEATURE_DIM,), f"Expected {FEATURE_DIM} features, got {feat.shape}"
    return feat


# =============================================================================
# 2. SYNTHETIC SURGE XT DATASET GENERATOR (MULTIPROCESSING IN PEDALBOARD VENV)
# =============================================================================
def _sample_latin_hypercube(n_samples: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified Latin Hypercube samples in [0, 1]^(n_samples, dim) for uniform 14D coverage."""
    out = np.empty((n_samples, dim), dtype=np.float32)
    edges = np.arange(n_samples, dtype=np.float64)
    for d in range(dim):
        u = (edges + rng.random(n_samples)) / float(n_samples)
        rng.shuffle(u)
        out[:, d] = u.astype(np.float32)
    return out


def _generate_worker_shard(args_tuple: tuple[int, np.ndarray, int]) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Worker process: loads ONE Surge XT VST3 instance, snapshots pristine __INIT__ state,
    and renders its assigned shard of random-parameter clips.
    """
    worker_id, y_norm_shard, seed = args_tuple
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import mido
    import vst_host

    rng = np.random.default_rng(seed)
    vst3_path = vst_host.find_vst3(["Surge XT.vst3", "Surge XT"])
    if vst3_path is None:
        raise FileNotFoundError("Surge XT.vst3 not found.")
    plugin = vst_host.load_vst3_plugin(vst3_path)
    _ = plugin([], duration=0.04, sample_rate=TARGET_SR, num_channels=2, reset=False, buffer_size=512)
    init_state = bytes(plugin.raw_state)

    flush_cc = [
        (bytes(mido.Message("control_change", channel=0, control=120, value=0).bytes()), 0.002),
        (bytes(mido.Message("control_change", channel=0, control=123, value=0).bytes()), 0.004),
    ]

    n_clips = len(y_norm_shard)
    n_samples_clip = int(round(CLIP_DUR_S * TARGET_SR))
    preroll_s = 0.015
    start_idx = int(round(preroll_s * TARGET_SR))
    render_dur_s = preroll_s + CLIP_DUR_S + 0.02

    X_out = np.zeros((n_clips, FEATURE_DIM), dtype=np.float32)
    Y_out = np.zeros((n_clips, NUM_PARAMS), dtype=np.float32)
    retries_total = 0

    for idx in range(n_clips):
        y_n = y_norm_shard[idx].copy()
        for attempt in range(4):
            raw_v = norm_to_raw(y_n)
            plugin.raw_state = init_state
            _ = plugin(flush_cc, duration=0.015, sample_rate=TARGET_SR, num_channels=2, reset=False, buffer_size=512)

            # Apply fixed clean __INIT__ base routing/mode
            for pname, val in SURGE_STATIC_BASE_PARAMS.items():
                if pname in plugin.parameters:
                    if isinstance(val, str):
                        setattr(plugin, pname, val)
                    else:
                        plugin.parameters[pname].raw_value = float(val)

            # Apply sampled 14 continuous knobs
            for p_i, (pname, lo, hi) in enumerate(SURGE_PARAM_SPECS):
                plugin.parameters[pname].raw_value = float(np.clip(raw_v[p_i], lo, hi))

            # Random single note (MIDI 36..84) OR random triad / 7th chord
            is_chord = bool(rng.random() < 0.50)
            if is_chord:
                tmpl = CHORD_TEMPLATES[int(rng.integers(0, len(CHORD_TEMPLATES)))]
                root = int(rng.integers(36, 73))
                notes = [min(84, root + iv) for iv in tmpl]
                vel = int(rng.integers(72, 108))
            else:
                notes = [int(rng.integers(36, 85))]
                vel = int(rng.integers(80, 122))

            msgs: list[tuple[bytes, float]] = []
            for note in notes:
                msgs.append((bytes(mido.Message("note_on", channel=0, note=note, velocity=vel).bytes()), preroll_s))
                msgs.append(
                    (bytes(mido.Message("note_off", channel=0, note=note, velocity=0).bytes()), preroll_s + GATE_DUR_S)
                )

            audio = plugin(
                msgs,
                duration=render_dur_s,
                sample_rate=TARGET_SR,
                num_channels=2,
                reset=False,
                buffer_size=512,
            )
            y = np.nan_to_num(audio.T[start_idx : start_idx + n_samples_clip].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            if len(y) < n_samples_clip:
                y = np.vstack([y, np.zeros((n_samples_clip - len(y), 2), dtype=np.float32)])

            rms = float(np.sqrt(np.mean(y * y)))
            if np.isfinite(y).all() and rms > 8e-5:
                X_out[idx] = extract_inverse_synth_features(y, sr=TARGET_SR)
                Y_out[idx] = y_n
                break

            # Resample silent extreme combinations (e.g. cutoff=34 Hz + note=C6 + negative FEG)
            retries_total += 1
            y_n = rng.random(NUM_PARAMS, dtype=np.float32)
            # Nudge cutoff up gently on retry to guarantee audible waveform
            y_n[PARAM_NAMES.index("a_filter_1_cutoff")] = float(rng.uniform(0.20, 1.0))
        else:
            X_out[idx] = extract_inverse_synth_features(y, sr=TARGET_SR)
            Y_out[idx] = y_n

    return X_out, Y_out, retries_total


def generate_dataset(
    n_samples: int = 3200,
    workers: int = 6,
    out_path: str | Path = DEFAULT_DATASET_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate `n_samples` diverse Surge XT clips in parallel and save `surge_inverse_dataset.npz`."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_samples = int(n_samples)
    workers = max(1, min(int(workers), os.cpu_count() or 1, n_samples))

    # Stratified Latin-Hypercube sampling across the entire 14D continuous parameter space
    Y_plan = _sample_latin_hypercube(n_samples, NUM_PARAMS, rng)
    perm = rng.permutation(n_samples)
    Y_plan = Y_plan[perm]

    # Split into shards for multiprocessing workers
    shards = np.array_split(Y_plan, workers)
    jobs = [(w_idx, shard, int(seed + 1009 * (w_idx + 1))) for w_idx, shard in enumerate(shards) if len(shard) > 0]

    print(
        f"[inverse_synth_surge] Generating {n_samples} Surge XT clips ({CLIP_DUR_S:.2f}s @ {TARGET_SR} Hz) "
        f"across {len(jobs)} workers...",
        flush=True,
    )

    X_parts: list[np.ndarray] = [None] * len(jobs)  # type: ignore[list-item]
    Y_parts: list[np.ndarray] = [None] * len(jobs)  # type: ignore[list-item]
    total_retries = 0

    if len(jobs) == 1:
        x0, y0, r0 = _generate_worker_shard(jobs[0])
        X_parts[0], Y_parts[0], total_retries = x0, y0, r0
    else:
        with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
            fut_to_idx = {ex.submit(_generate_worker_shard, j): j[0] for j in jobs}
            done_clips = 0
            for fut in as_completed(fut_to_idx):
                w_idx = fut_to_idx[fut]
                xw, yw, rw = fut.result()
                X_parts[w_idx] = xw
                Y_parts[w_idx] = yw
                total_retries += rw
                done_clips += len(xw)
                print(
                    f"  [worker {w_idx + 1}/{len(jobs)}] finished {len(xw)} clips "
                    f"({done_clips}/{n_samples}, {time.perf_counter() - t0:.1f}s elapsed, retries={rw})",
                    flush=True,
                )

    X = np.vstack(X_parts).astype(np.float32)
    Y = np.vstack(Y_parts).astype(np.float32)

    # Deterministic 90/10 train/validation split
    n_total = len(X)
    idx_perm = np.random.default_rng(seed + 777).permutation(n_total)
    n_val = max(64, int(round(n_total * 0.10)))
    val_idx = np.sort(idx_perm[:n_val]).astype(np.int64)
    train_idx = np.sort(idx_perm[n_val:]).astype(np.int64)

    feat_mean = X[train_idx].mean(axis=0).astype(np.float32)
    raw_std = X[train_idx].std(axis=0).astype(np.float32)
    # Never divide by tiny epsilon on constant training dims (e.g. mono synth side share -> real stereo stems!)
    feat_std = np.where(raw_std < 1e-3, 1.0, raw_std).astype(np.float32)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        X=X,
        Y=Y,
        train_idx=train_idx,
        val_idx=val_idx,
        feat_mean=feat_mean,
        feat_std=feat_std,
        param_names=np.array(PARAM_NAMES, dtype="U64"),
        param_lo=PARAM_LO,
        param_hi=PARAM_HI,
        sr=np.int32(TARGET_SR),
        clip_dur_s=np.float32(CLIP_DUR_S),
        gate_dur_s=np.float32(GATE_DUR_S),
    )
    elapsed_s = time.perf_counter() - t0
    summary = {
        "dataset_path": str(out_p.resolve()),
        "n_samples": int(n_total),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "feature_dim": int(X.shape[1]),
        "num_params": int(Y.shape[1]),
        "retries": int(total_retries),
        "elapsed_s": round(elapsed_s, 2),
        "ms_per_clip_wall": round(elapsed_s / max(1, n_total) * 1000.0, 2),
        "size_mb": round(out_p.stat().st_size / (1024 * 1024), 3),
    }
    print(f"[inverse_synth_surge] Saved dataset: {json.dumps(summary, indent=2)}", flush=True)
    return summary


# =============================================================================
# 3. PYTORCH RESIDUAL-MLP + GPU TRAINING + OOD MAHALANOBIS STATS
# =============================================================================
def _build_torch_model(in_dim: int = FEATURE_DIM, hidden_dim: int = 384, out_dim: int = NUM_PARAMS, dropout: float = 0.08):
    import torch
    import torch.nn as nn

    class ResidualBlock(nn.Module):
        def __init__(self, dim: int, drop: float):
            super().__init__()
            self.fc1 = nn.Linear(dim, dim)
            self.ln1 = nn.LayerNorm(dim)
            self.act1 = nn.SiLU()
            self.drop = nn.Dropout(drop)
            self.fc2 = nn.Linear(dim, dim)
            self.ln2 = nn.LayerNorm(dim)
            self.act2 = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.drop(self.act1(self.ln1(self.fc1(x))))
            h = self.ln2(self.fc2(h))
            return self.act2(x + h)

    class SurgeInverseMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_fc = nn.Linear(in_dim, hidden_dim)
            self.in_ln = nn.LayerNorm(hidden_dim)
            self.in_act = nn.SiLU()
            self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout) for _ in range(3)])
            self.head_fc1 = nn.Linear(hidden_dim, 192)
            self.head_ln1 = nn.LayerNorm(192)
            self.head_act1 = nn.SiLU()
            self.head_drop = nn.Dropout(dropout)
            self.head_fc2 = nn.Linear(192, out_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_act(self.in_ln(self.in_fc(x)))
            for blk in self.blocks:
                h = blk(h)
            h = self.head_drop(self.head_act1(self.head_ln1(self.head_fc1(h))))
            return torch.sigmoid(self.head_fc2(h))

    return SurgeInverseMLP()


def _compute_ood_distances_np(
    x_white: np.ndarray, prec_z: np.ndarray
) -> np.ndarray:
    """
    Compute regularized whitened Mahalanobis + L2 RMS distance per sample (`shape (N,)`).
    Combining regularized Mahalanobis (60%) and whitened L2 (40%) guards against both
    off-manifold covariance violations and large single-axis excursions.
    """
    xw = np.asarray(x_white, dtype=np.float32)
    if xw.ndim == 1:
        xw = xw[None, :]
    d = float(xw.shape[1])
    maha_sq = np.sum((xw @ prec_z) * xw, axis=1)
    maha = np.sqrt(np.maximum(maha_sq, 0.0) / d)
    l2 = np.sqrt(np.mean(xw * xw, axis=1))
    return (0.60 * maha + 0.40 * l2).astype(np.float32)


def train_model(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    epochs: int = 120,
    batch_size: int = 128,
    lr: float = 8.0e-4,
    weight_decay: float = 2.0e-2,
    seed: int = 42,
) -> dict[str, Any]:
    """Train the Surge XT Inverse-Synth Residual-MLP on RTX 5070 Ti GPU (or CPU fallback)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds_p = Path(dataset_path)
    if not ds_p.exists():
        raise FileNotFoundError(f"Dataset not found: {ds_p}. Run `--generate` first.")

    data = np.load(ds_p)
    X = data["X"].astype(np.float32)
    Y = data["Y"].astype(np.float32)
    train_idx = data["train_idx"].astype(np.int64)
    val_idx = data["val_idx"].astype(np.int64)

    X_tr_raw, Y_tr = X[train_idx], Y[train_idx]
    X_va_raw, Y_va = X[val_idx], Y[val_idx]

    feat_mean = X_tr_raw.mean(axis=0).astype(np.float32)
    raw_std = X_tr_raw.std(axis=0).astype(np.float32)
    # Guard constant/near-constant training dims (e.g. stereo_side_share on mono __INIT__) so real stereo stems never explode
    const_mask = raw_std < 1e-3
    feat_std = np.where(const_mask, 1.0, raw_std).astype(np.float32)

    X_tr = (X_tr_raw - feat_mean) / feat_std
    X_va = (X_va_raw - feat_mean) / feat_std
    # Zero any constant dim in training/val so network weights stay unbiased on unseen real-world stereo width
    if np.any(const_mask):
        X_tr[:, const_mask] = 0.0
        X_va[:, const_mask] = 0.0

    # Regularized precision matrix in whitened feature space for Mahalanobis OOD detection
    cov_z = np.cov(X_tr, rowvar=False).astype(np.float64)
    cov_reg = cov_z + 0.05 * np.eye(FEATURE_DIM, dtype=np.float64)
    prec_z = np.linalg.inv(cov_reg).astype(np.float32)
    if np.any(const_mask):
        prec_z[const_mask, :] = 0.0
        prec_z[:, const_mask] = 0.0
    val_dists = _compute_ood_distances_np(X_va, prec_z)
    val_dist_p50 = float(np.percentile(val_dists, 50))
    val_dist_p95 = float(np.percentile(val_dists, 95))
    val_dist_p99 = float(np.percentile(val_dists, 99))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"[inverse_synth_surge] Training Residual-MLP on {device} ({dev_name}) | "
        f"train={len(X_tr)}, val={len(X_va)}, epochs={epochs}, batch={batch_size}",
        flush=True,
    )

    model = _build_torch_model(FEATURE_DIM, 384, NUM_PARAMS, dropout=0.08).to(device)
    n_params_total = sum(p.numel() for p in model.parameters())

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    X_va_t = torch.from_numpy(X_va).to(device)
    Y_va_t = torch.from_numpy(Y_va).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.SmoothL1Loss(beta=0.15)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    best_val_mae = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_seen = 0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            # Mild Gaussian feature jitter improves robustness to real-audio domain shift
            xb_noisy = xb + 0.04 * torch.randn_like(xb)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb_noisy)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema_state[k].mul_(0.985).add_(v.detach(), alpha=0.015)
            tr_loss_sum += float(loss.item()) * len(xb)
            n_seen += len(xb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_pred_raw_m = model(X_va_t)
            va_mae_raw_m = float(torch.mean(torch.abs(va_pred_raw_m - Y_va_t)).item())
            va_loss = float(criterion(va_pred_raw_m, Y_va_t).item())

            if epoch >= 8:
                orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state)
                va_pred_ema = model(X_va_t)
                va_mae_ema = float(torch.mean(torch.abs(va_pred_ema - Y_va_t)).item())
                model.load_state_dict(orig_sd)
            else:
                va_mae_ema = float("inf")

            if va_mae_ema < va_mae_raw_m and va_mae_ema < best_val_mae:
                best_val_mae = va_mae_ema
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
            elif va_mae_raw_m < best_val_mae:
                best_val_mae = va_mae_raw_m
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            va_mae = min(va_mae_raw_m, va_mae_ema)

        if epoch in (1, 20, 40, 60, 80, 100, epochs):
            print(
                f"  epoch {epoch:3d}/{epochs} | train_loss={tr_loss_sum / max(1, n_seen):.5f} "
                f"| val_loss={va_loss:.5f} | val_mae={va_mae:.4f} (best={best_val_mae:.4f} @ ep {best_epoch})",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_pred_np = model(X_va_t).detach().cpu().numpy().astype(np.float32)

    # Detailed per-parameter held-out validation metrics
    abs_err_norm = np.abs(va_pred_np - Y_va)
    va_pred_raw = norm_to_raw(va_pred_np)
    va_true_raw = norm_to_raw(Y_va)
    abs_err_raw = np.abs(va_pred_raw - va_true_raw)

    per_param_metrics: dict[str, dict[str, float]] = {}
    noise_vol_idx = PARAM_NAMES.index("a_noise_volume")
    audible_noise_mask = va_true_raw[:, noise_vol_idx] >= 0.35

    for i, (pname, lo, hi) in enumerate(SURGE_PARAM_SPECS):
        mae_n = float(np.mean(abs_err_norm[:, i]))
        mae_r = float(np.mean(abs_err_raw[:, i]))
        # Pearson correlation & R^2
        yt = Y_va[:, i]
        yp = va_pred_np[:, i]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        corr = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-6 else 0.0
        entry = {
            "mae_norm": round(mae_n, 4),
            "mae_raw": round(mae_r, 4),
            "r2": round(r2, 4),
            "corr": round(corr, 4),
            "range": [round(lo, 2), round(hi, 2)],
        }
        if pname == "a_noise_color" and int(np.sum(audible_noise_mask)) >= 10:
            entry["mae_norm_audible_noise"] = round(float(np.mean(abs_err_norm[audible_noise_mask, i])), 4)
            entry["mae_raw_audible_noise"] = round(float(np.mean(abs_err_raw[audible_noise_mask, i])), 4)
        per_param_metrics[pname] = entry

    train_time_s = time.perf_counter() - t0

    # Save checkpoint with clean tensor state_dict + NumPy/Python OOD stats (readable by both PyTorch & pure-NumPy!)
    ckpt = {
        "arch": {
            "in_dim": FEATURE_DIM,
            "hidden_dim": 384,
            "num_blocks": 3,
            "mid_dim": 192,
            "out_dim": NUM_PARAMS,
            "dropout": 0.08,
        },
        "state_dict": best_state,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "const_mask": const_mask.astype(np.bool_),
        "prec_z": prec_z,
        "val_dist_p50": val_dist_p50,
        "val_dist_p95": val_dist_p95,
        "val_dist_p99": val_dist_p99,
        "param_specs": SURGE_PARAM_SPECS,
        "static_base_params": SURGE_STATIC_BASE_PARAMS,
        "metrics": {
            "best_epoch": best_epoch,
            "val_mae_norm_mean": round(best_val_mae, 4),
            "val_mae_raw_mean": round(float(np.mean(abs_err_raw)), 4),
            "per_param": per_param_metrics,
            "n_train": int(len(X_tr)),
            "n_val": int(len(X_va)),
            "n_model_params": int(n_params_total),
            "device": dev_name,
            "train_time_s": round(train_time_s, 2),
        },
    }

    out_p = Path(model_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_p)

    # Clear cache so subsequent in-process calls load the newly trained checkpoint
    _MODEL_CACHE.clear()

    summary = {
        "model_path": str(out_p.resolve()),
        "size_mb": round(out_p.stat().st_size / (1024 * 1024), 3),
        "device": dev_name,
        "train_time_s": round(train_time_s, 2),
        "best_epoch": best_epoch,
        "n_model_params": int(n_params_total),
        "val_mae_norm_mean": round(best_val_mae, 4),
        "val_mae_raw_mean": round(float(np.mean(abs_err_raw)), 4),
        "val_dist_p50": round(val_dist_p50, 4),
        "val_dist_p95": round(val_dist_p95, 4),
        "val_dist_p99": round(val_dist_p99, 4),
        "per_param": per_param_metrics,
    }
    print(f"[inverse_synth_surge] Saved model: {json.dumps(summary, indent=2)}", flush=True)
    return summary


# =============================================================================
# 4. PURE-NUMPY CHECKPOINT LOADER & FORWARD PASS (ZERO TORCH DEPENDENCY FALLBACK)
# =============================================================================
def _load_pt_checkpoint_pure_numpy(model_path: Path) -> dict[str, Any]:
    """
    Read a PyTorch ZIP `.pt` checkpoint directly using Python's stdlib `zipfile` + `pickle` + `numpy`,
    requiring ZERO `torch` installation! Reconstructs all saved tensors as contiguous `np.ndarray`s.
    """
    dtype_map = {
        "FloatStorage": np.float32,
        "DoubleStorage": np.float64,
        "HalfStorage": np.float16,
        "LongStorage": np.int64,
        "IntStorage": np.int32,
        "ShortStorage": np.int16,
        "ByteStorage": np.uint8,
        "BoolStorage": np.bool_,
    }

    with zipfile.ZipFile(model_path, "r") as zf:
        names = zf.namelist()
        pkl_name = next(n for n in names if n.endswith("data.pkl"))
        root_prefix = pkl_name[: -len("data.pkl")]
        storage_cache: dict[str, np.ndarray] = {}

        class _NumpyStorage:
            def __init__(self, key: str, dtype: Any, numel: int):
                self.key = key
                self.dtype = dtype
                self.numel = numel

        def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
            if storage.key not in storage_cache:
                raw = zf.read(f"{root_prefix}data/{storage.key}")
                storage_cache[storage.key] = np.frombuffer(raw, dtype=storage.dtype).copy()
            buf = storage_cache[storage.key]
            count = int(np.prod(size)) if len(size) > 0 else 1
            arr = buf[storage_offset : storage_offset + count]
            return arr.reshape(size) if len(size) > 0 else arr.reshape(())

        class _StorageType:
            def __init__(self, name: str):
                self.name = name

        class _TorchFreeUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in dtype_map:
                    return _StorageType(name)
                if module == "collections" and name == "OrderedDict":
                    return dict
                return super().find_class(module, name)

            def persistent_load(self, pid):
                # PyTorch format: ('storage', storage_type, key, location, numel)
                if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                    st_type, key, _loc, numel = pid[1], str(pid[2]), pid[3], int(pid[4])
                    dt = dtype_map.get(getattr(st_type, "name", "FloatStorage"), np.float32)
                    return _NumpyStorage(key, dt, numel)
                raise pickle.UnpicklingError(f"Unsupported persistent id: {pid}")

        raw_pkl = zf.read(pkl_name)
        ckpt = _TorchFreeUnpickler(io.BytesIO(raw_pkl)).load()
        return ckpt


def _np_layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _numpy_forward(x_white: np.ndarray, sd: dict[str, np.ndarray]) -> np.ndarray:
    """Bit-identical pure-NumPy forward pass for SurgeInverseMLP (`float32` BLAS matmul)."""
    h = np.asarray(x_white, dtype=np.float32)
    if h.ndim == 1:
        h = h[None, :]
    h = h @ sd["in_fc.weight"].T + sd["in_fc.bias"]
    h = _np_silu(_np_layernorm(h, sd["in_ln.weight"], sd["in_ln.bias"]))
    for b in range(3):
        p = f"blocks.{b}."
        z = h @ sd[p + "fc1.weight"].T + sd[p + "fc1.bias"]
        z = _np_silu(_np_layernorm(z, sd[p + "ln1.weight"], sd[p + "ln1.bias"]))
        z = z @ sd[p + "fc2.weight"].T + sd[p + "fc2.bias"]
        z = _np_layernorm(z, sd[p + "ln2.weight"], sd[p + "ln2.bias"])
        h = _np_silu(h + z)
    h = h @ sd["head_fc1.weight"].T + sd["head_fc1.bias"]
    h = _np_silu(_np_layernorm(h, sd["head_ln1.weight"], sd["head_ln1.bias"]))
    logits = h @ sd["head_fc2.weight"].T + sd["head_fc2.bias"]
    return _np_sigmoid(logits).astype(np.float32)


# =============================================================================
# 5. PRODUCTION 5 ms INFERENCE API + TIME-VARYING AUTOMATION CURVES
# =============================================================================
_MODEL_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def load_inverse_synth_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str | None = None,
) -> dict[str, Any]:
    """Load and cache the trained Surge XT Inverse-Synth model (PyTorch CUDA/CPU or pure-NumPy fallback)."""
    mp = Path(model_path).resolve()
    if not mp.exists():
        raise FileNotFoundError(f"Trained inverse-synth model not found: {mp}")

    req_dev = (device or "auto").lower()
    cache_key = (str(mp), req_dev)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    use_torch = req_dev != "numpy"
    torch_mod = None
    if use_torch:
        try:
            import torch as torch_mod  # type: ignore
        except ImportError:
            torch_mod = None

    if torch_mod is not None:
        if req_dev == "auto":
            t_dev = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
        else:
            t_dev = torch_mod.device(req_dev)
        ckpt = torch_mod.load(mp, map_location="cpu", weights_only=False)
        arch = ckpt["arch"]
        model = _build_torch_model(
            in_dim=int(arch["in_dim"]),
            hidden_dim=int(arch["hidden_dim"]),
            out_dim=int(arch["out_dim"]),
            dropout=float(arch.get("dropout", 0.08)),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(t_dev)
        model.eval()
        # One-time CUDA/CPU kernel warmup so subsequent forward latency reflects steady-state (< 1 ms)
        with torch_mod.no_grad():
            _ = model(torch_mod.zeros((1, int(arch["in_dim"])), dtype=torch_mod.float32, device=t_dev))
            if t_dev.type == "cuda":
                torch_mod.cuda.synchronize()
        bundle = {
            "backend": f"torch-{t_dev.type}",
            "torch": torch_mod,
            "device": t_dev,
            "model": model,
            "state_dict_np": None,
            "feat_mean": np.asarray(ckpt["feat_mean"], dtype=np.float32),
            "feat_std": np.asarray(ckpt["feat_std"], dtype=np.float32),
            "const_mask": np.asarray(ckpt.get("const_mask", np.zeros(FEATURE_DIM, dtype=bool)), dtype=bool),
            "prec_z": np.asarray(ckpt["prec_z"], dtype=np.float32),
            "val_dist_p50": float(ckpt["val_dist_p50"]),
            "val_dist_p95": float(ckpt["val_dist_p95"]),
            "val_dist_p99": float(ckpt["val_dist_p99"]),
            "metrics": ckpt.get("metrics", {}),
        }
    else:
        ckpt = _load_pt_checkpoint_pure_numpy(mp)
        sd_np = {k: np.asarray(v, dtype=np.float32) for k, v in ckpt["state_dict"].items()}
        bundle = {
            "backend": "numpy",
            "torch": None,
            "device": "cpu",
            "model": None,
            "state_dict_np": sd_np,
            "feat_mean": np.asarray(ckpt["feat_mean"], dtype=np.float32),
            "feat_std": np.asarray(ckpt["feat_std"], dtype=np.float32),
            "const_mask": np.asarray(ckpt.get("const_mask", np.zeros(FEATURE_DIM, dtype=bool)), dtype=bool),
            "prec_z": np.asarray(ckpt["prec_z"], dtype=np.float32),
            "val_dist_p50": float(ckpt["val_dist_p50"]),
            "val_dist_p95": float(ckpt["val_dist_p95"]),
            "val_dist_p99": float(ckpt["val_dist_p99"]),
            "metrics": ckpt.get("metrics", {}),
        }

    _MODEL_CACHE[cache_key] = bundle
    return bundle


def _run_model_batch(bundle: dict[str, Any], X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Run batched forward pass `(N, 104) -> (N, 14)` and return `(y_norm, ood_scores, forward_ms)`."""
    X_arr = np.asarray(X_raw, dtype=np.float32)
    if X_arr.ndim == 1:
        X_arr = X_arr[None, :]
    X_w = (X_arr - bundle["feat_mean"]) / bundle["feat_std"]
    cm = bundle.get("const_mask")
    if cm is not None and np.any(cm):
        X_w = X_w.copy()
        X_w[:, cm] = 0.0
    dists = _compute_ood_distances_np(X_w, bundle["prec_z"])
    ood_scores = dists / max(bundle["val_dist_p95"], 1e-6)
    # Smoothly bound extreme single-axis outliers before MLP while keeping unclipped X_w for honest OOD scoring
    X_w_net = (6.0 * np.tanh(X_w / 6.0)).astype(np.float32)

    t_fwd0 = time.perf_counter()
    if bundle["model"] is not None:
        torch_mod = bundle["torch"]
        dev = bundle["device"]
        with torch_mod.no_grad():
            xt = torch_mod.from_numpy(X_w_net).to(dev)
            yt = bundle["model"](xt)
            if dev.type == "cuda":
                torch_mod.cuda.synchronize()
            y_norm = yt.detach().cpu().numpy().astype(np.float32)
    else:
        y_norm = _numpy_forward(X_w_net, bundle["state_dict_np"])
    fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0
    return y_norm, ood_scores, fwd_ms


def _rdp_decimate_curve(
    pts: list[tuple[float, float]],
    eps: float = 0.016,
    max_pts: int = 24,
) -> list[list[float]]:
    """Deterministic Ramer-Douglas-Peucker simplification preserving start, end, and musical inflections."""
    if len(pts) <= 2:
        return [[round(float(t), 2), round(float(v), 4)] for t, v in pts]

    def _vdist(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        if abs(b[0] - a[0]) < 1e-9:
            return abs(p[1] - a[1])
        frac = (p[0] - a[0]) / (b[0] - a[0])
        return abs(p[1] - (a[1] + frac * (b[1] - a[1])))

    def _rdp(sub: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
        if len(sub) <= 2:
            return sub
        a, b = sub[0], sub[-1]
        max_d, idx = -1.0, 0
        for i in range(1, len(sub) - 1):
            d = _vdist(sub[i], a, b)
            if d > max_d:
                max_d, idx = d, i
        if max_d > tol:
            left = _rdp(sub[: idx + 1], tol)
            right = _rdp(sub[idx:], tol)
            return left[:-1] + right
        return [a, b]

    tol = float(eps)
    out = _rdp(pts, tol)
    while len(out) > max_pts:
        tol *= 1.25
        out = _rdp(pts, tol)
    return [[round(float(t), 2), round(float(v), 4)] for t, v in out]


def _ensure_stereo_44k(audio_stereo: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Ensure shape `(N, 2)` float32 at `TARGET_SR` (resamples cleanly only when `sr != 44100`)."""
    arr = np.asarray(audio_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if int(sr) != TARGET_SR and len(arr) > 0:
        g = math.gcd(int(sr), TARGET_SR)
        arr = resample_poly(arr, TARGET_SR // g, int(sr) // g, axis=0).astype(np.float32)
        sr = TARGET_SR
    return arr, int(sr)


def _find_onset_aligned_windows(
    mono: np.ndarray, sr: int, win_n: int, max_windows: int = 24
) -> list[int]:
    """
    Locate up to `max_windows` representative note-onset-aligned start sample indices spread
    across 100% of an audio stem so attack (`0-80 ms`), sustain (`80-450 ms`), and release
    (`450 ms+`) align cleanly with actual musical notes.
    """
    n = len(mono)
    if n <= win_n + int(0.10 * sr):
        return [0]

    hop = max(256, int(round(0.020 * sr)))  # 20 ms blocks
    n_blk = n // hop
    if n_blk < 4:
        return [0]
    rms = np.sqrt(np.mean(mono[: n_blk * hop].reshape(n_blk, hop) ** 2, axis=1) + 1e-12)
    # Use non-silent blocks to set threshold cleanly even on sparse chorus-only stems
    nz = rms[rms > 1e-5]
    if len(nz) == 0:
        return [0]
    ref_rms = float(np.percentile(nz, 90))
    if ref_rms < 1e-5:
        return [0]

    # Positive energy rise = fast musical onset detector
    rise = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    max_start_blk = max(1, (n - win_n) // hop)
    act_blks = np.where(rms[:max_start_blk] >= ref_rms * 0.14)[0]
    if len(act_blks) == 0:
        best_blk = int(np.argmax(rms[:max_start_blk]))
        return [min(n - win_n, best_blk * hop)]

    # Stratify evenly across ACTIVE blocks (so sparse pads/drones still get full multi-window coverage!)
    n_pick = min(max_windows, max(1, len(act_blks) // 25))
    if n_pick <= 1:
        n_pick = min(max_windows, len(act_blks))
    groups = np.array_split(act_blks, n_pick)
    starts: list[int] = []
    min_sep = max(1, int(round(0.60 * sr)) // hop)
    for g in groups:
        if len(g) == 0:
            continue
        seg_sc = rise[g]
        best_blk = int(g[int(np.argmax(seg_sc))]) if float(np.max(seg_sc)) > 1e-6 else int(g[int(np.argmax(rms[g]))])
        # Step back 1 block (20 ms) before rise peak so 0-80 ms captures the real onset edge
        s_blk = max(0, best_blk - 1)
        if starts and abs(s_blk * hop - starts[-1]) < min_sep * hop:
            continue
        starts.append(int(min(n - win_n, s_blk * hop)))

    if not starts:
        best_blk = int(act_blks[int(np.argmax(rms[act_blks]))])
        starts = [min(n - win_n, best_blk * hop)]
    return starts


def predict_surge_params_from_audio(
    audio_stereo: np.ndarray,
    sr: int = TARGET_SR,
    *,
    time_varying: bool = True,
    hop_s: float = 1.0,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str | None = None,
    ood_refine_threshold: float = 1.00,
) -> dict[str, Any]:
    """
    Zero-search neural inverse-synth inference (`audio -> Surge XT __INIT__ params`).

    - On a short note/clip (`<= 2.5 s`): extracts 104-dim features + runs a single forward pass in `< 5 ms`.
    - On a full song stem (`> 2.5 s`):
        * Base `param_overrides` are estimated from onset-aligned active windows across 100% of the stem.
        * When `time_varying=True`, runs batched sliding-window inference at `hop_s` resolution across
          100% of the song and emits smooth RDP-decimated piecewise-linear `param_automation` curves for
          `a_filter_1_cutoff`, `a_waveshaper_drive`, and `a_noise_volume` whenever real cross-section
          evolution exceeds threshold.
    """
    bundle = load_inverse_synth_model(model_path=model_path, device=device)

    t0 = time.perf_counter()
    arr, sr = _ensure_stereo_44k(audio_stereo, sr)
    n = len(arr)
    dur_s = n / float(sr)
    win_n = int(round(CLIP_DUR_S * sr))

    # Fast single-clip path (<= 2.5 s or time_varying=False on short clips)
    if n <= int(round(2.5 * sr)):
        feat = extract_inverse_synth_features(arr, sr=sr)
        y_norm_b, ood_b, fwd_ms = _run_model_batch(bundle, feat[None, :])
        y_norm = y_norm_b[0]
        raw_vec = norm_to_raw(y_norm)
        ood_score = float(ood_b[0])
        confidence = float(math.exp(-0.5 * max(0.0, ood_score - 0.85) ** 2))
        needs_ref = bool(ood_score > ood_refine_threshold)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "param_overrides": raw_vec_to_overrides(raw_vec),
            "continuous_params": {PARAM_NAMES[i]: round(float(raw_vec[i]), 4) for i in range(NUM_PARAMS)},
            "normalized_params": {PARAM_NAMES[i]: round(float(y_norm[i]), 4) for i in range(NUM_PARAMS)},
            "param_automation": {},
            "confidence": round(confidence, 4),
            "ood_score": round(ood_score, 4),
            "needs_refinement": needs_ref,
            "latency_ms": round(total_ms, 3),
            "model_forward_ms": round(fwd_ms, 3),
            "diagnostics": {
                "backend": bundle["backend"],
                "dur_s": round(dur_s, 3),
                "active_windows": 1,
                "total_windows": 1,
                "automation_spans": {},
            },
        }

    # Full-stem path: 1) onset-aligned representative windows for accurate ADSR/osc/filter base params
    mono = 0.5 * (arr[:, 0] + arr[:, 1])
    onset_starts = _find_onset_aligned_windows(mono, sr, win_n, max_windows=24)
    X_onsets = np.stack(
        [extract_inverse_synth_features(arr[s : s + win_n], sr=sr) for s in onset_starts],
        axis=0,
    )
    onset_rms = np.array(
        [float(np.sqrt(np.mean(mono[s : s + win_n] ** 2) + 1e-12)) for s in onset_starts],
        dtype=np.float32,
    )

    param_automation: dict[str, list[list[float]]] = {}
    auto_spans: dict[str, float] = {}
    n_active_win = len(onset_starts)
    n_total_win = len(onset_starts)

    if time_varying and dur_s >= 3.0:
        hop_n = max(512, int(round(float(hop_s) * sr)))
        n_fr = max(2, (n - win_n) // hop_n + 1)
        n_total_win = n_fr

        # Instant vectorized window RMS to skip silent passages
        starts_sw = np.arange(n_fr, dtype=np.int64) * hop_n
        t_grid = np.minimum(dur_s, (starts_sw + 0.5 * win_n) / float(sr))
        # Compute fast strided RMS via subsampled 20 ms block averages
        blk = max(64, int(round(0.020 * sr)))
        n_blk = n // blk
        blk_e = np.mean(mono[: n_blk * blk].reshape(n_blk, blk) ** 2, axis=1)
        cs_e = np.concatenate([[0.0], np.cumsum(blk_e)])
        b0 = np.clip(starts_sw // blk, 0, n_blk - 1)
        b1 = np.clip((starts_sw + win_n) // blk, b0 + 1, n_blk)
        win_rms = np.sqrt(np.maximum(0.0, (cs_e[b1] - cs_e[b0]) / np.maximum(b1 - b0, 1)))
        nz_w = win_rms[win_rms > 1e-5]
        ref_w = float(np.percentile(nz_w, 90)) if len(nz_w) >= 4 else (float(np.max(win_rms)) if len(win_rms) else 0.0)
        act_mask = win_rms >= max(1e-4, ref_w * 0.10)
        act_indices = np.where(act_mask)[0]
        n_active_win = int(len(act_indices))

        if n_active_win >= 4:
            X_sw_act = np.stack(
                [extract_inverse_synth_features(arr[int(starts_sw[i]) : int(starts_sw[i]) + win_n], sr=sr) for i in act_indices],
                axis=0,
            )
            # Single batched GPU/CPU forward pass for BOTH onset windows + all active song windows!
            X_all = np.vstack([X_onsets, X_sw_act])
            Y_all_norm, ood_all, fwd_ms = _run_model_batch(bundle, X_all)
            n_on = len(X_onsets)
            Y_on_norm = Y_all_norm[:n_on]
            ood_on = ood_all[:n_on]
            Y_sw_raw = norm_to_raw(Y_all_norm[n_on:])
        else:
            Y_on_norm, ood_on, fwd_ms = _run_model_batch(bundle, X_onsets)
            Y_sw_raw = None
    else:
        Y_on_norm, ood_on, fwd_ms = _run_model_batch(bundle, X_onsets)
        Y_sw_raw = None

    # Robust energy-weighted aggregation across onset-aligned windows for base recipe params
    w_on = onset_rms / (float(np.sum(onset_rms)) + 1e-9)
    # Blend weighted mean (50%) + median (50%) so transient outliers never skew base knobs
    y_norm_base = 0.50 * np.sum(Y_on_norm * w_on[:, None], axis=0) + 0.50 * np.median(Y_on_norm, axis=0)
    raw_base = norm_to_raw(y_norm_base)
    ood_score = float(np.median(ood_on))
    confidence = float(math.exp(-0.5 * max(0.0, ood_score - 0.85) ** 2))
    needs_ref = bool(ood_score > ood_refine_threshold)

    # Extract smooth cross-section param_automation curves for cutoff, waveshaper drive, and noise volume
    if Y_sw_raw is not None and len(act_indices) >= 4:
        idx_all = np.arange(n_total_win, dtype=np.float64)
        idx_act = act_indices.astype(np.float64)
        sigma_f = max(1.5, 2.5 / max(0.10, float(hop_s)))

        for pname, cfg in AUTOMATION_PARAMS.items():
            p_idx = PARAM_NAMES.index(pname)
            lo, hi = float(PARAM_LO[p_idx]), float(PARAM_HI[p_idx])
            vals_act = Y_sw_raw[:, p_idx].astype(np.float64)
            interp_full = np.interp(idx_all, idx_act, vals_act)
            sm_full = gaussian_filter1d(interp_full, sigma=sigma_f, mode="nearest")
            span = float(np.percentile(sm_full[act_indices], 95) - np.percentile(sm_full[act_indices], 5))
            auto_spans[pname] = round(span, 4)

            if span >= cfg["min_span"]:
                # Anchor curve median cleanly to base predicted parameter while preserving real evolution delta
                centered = sm_full - float(np.median(sm_full[act_indices]))
                curve = np.clip(float(raw_base[p_idx]) + centered, lo, hi)
                pts: list[tuple[float, float]] = [(0.0, float(curve[0]))]
                for tk, cv in zip(t_grid, curve):
                    if 0.05 < float(tk) < dur_s - 0.05:
                        pts.append((float(tk), float(cv)))
                pts.append((float(dur_s), float(curve[-1])))
                param_automation[pname] = _rdp_decimate_curve(pts, eps=cfg["eps"], max_pts=24)

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "param_overrides": raw_vec_to_overrides(raw_base),
        "continuous_params": {PARAM_NAMES[i]: round(float(raw_base[i]), 4) for i in range(NUM_PARAMS)},
        "normalized_params": {PARAM_NAMES[i]: round(float(y_norm_base[i]), 4) for i in range(NUM_PARAMS)},
        "param_automation": param_automation,
        "confidence": round(confidence, 4),
        "ood_score": round(ood_score, 4),
        "needs_refinement": needs_ref,
        "latency_ms": round(total_ms, 3),
        "model_forward_ms": round(fwd_ms, 3),
        "diagnostics": {
            "backend": bundle["backend"],
            "dur_s": round(dur_s, 2),
            "onset_windows": len(onset_starts),
            "active_windows": int(n_active_win),
            "total_windows": int(n_total_win),
            "automation_spans": auto_spans,
        },
    }


def calibrate_surge_timbre_and_noise_to_ref(
    layer_cfg: dict[str, Any],
    ref_audio: np.ndarray,
    sr: int = 44100,
) -> dict[str, Any]:
    """
    Neural Surge XT parameter predictor (retires all legacy handwritten knob formulas!).

    Delegates strictly to the trained PyTorch neural inverse-synth model (`data/surge_inverse_model.pt`
    via `predict_surge_params_from_audio`), preserving caller pitch-bend and routing invariants.
    """
    if isinstance(layer_cfg, dict) and "param_overrides" in layer_cfg:
        ov: dict[str, Any] = dict(layer_cfg.get("param_overrides") or {})
    elif isinstance(layer_cfg, dict) and any(str(k).startswith(("a_", "b_")) for k in layer_cfg):
        ov = dict(layer_cfg)
    else:
        ov = {}

    _PROTECTED_KEYS = {
        "a_pitch_bend_up_range",
        "a_pitch_bend_down_range",
        "b_pitch_bend_up_range",
        "b_pitch_bend_down_range",
    }
    protected_snapshot = {k: ov[k] for k in _PROTECTED_KEYS if k in ov}
    pred = predict_surge_params_from_audio(ref_audio, sr=int(sr), time_varying=False)
    out = dict(pred.get("param_overrides") or {})
    for k, v in protected_snapshot.items():
        out[k] = v
    return out


def _read_wav_audio(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read WAV audio via `soundfile` if available, falling back cleanly to `scipy.io.wavfile`."""
    try:
        import soundfile as sf

        y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        return y, int(sr)
    except ImportError:
        from scipy.io import wavfile

        sr, raw = wavfile.read(str(wav_path))
        if np.issubdtype(raw.dtype, np.integer):
            scale = float(np.iinfo(raw.dtype).max)
            y = raw.astype(np.float32) / scale
        else:
            y = raw.astype(np.float32)
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        return y, int(sr)


def benchmark_latency(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str | None = None,
    n_iters: int = 50,
) -> dict[str, Any]:
    """Measure steady-state single-clip (1.2 s) end-to-end and neural forward latency in ms."""
    bundle = load_inverse_synth_model(model_path=model_path, device=device)
    rng = np.random.default_rng(123)
    t = np.arange(int(round(CLIP_DUR_S * TARGET_SR)), dtype=np.float32) / float(TARGET_SR)
    env = np.exp(-t * 2.5).astype(np.float32)
    sig = (0.4 * np.sin(2 * np.pi * 220.0 * t) + 0.2 * np.sin(2 * np.pi * 440.0 * t) + 0.05 * rng.standard_normal(len(t)).astype(np.float32)) * env
    clip = np.stack([sig, sig * 0.98], axis=1)

    # Warmup
    _ = predict_surge_params_from_audio(clip, TARGET_SR, time_varying=False, model_path=model_path, device=device)

    tot_times: list[float] = []
    fwd_times: list[float] = []
    for _ in range(n_iters):
        res = predict_surge_params_from_audio(clip, TARGET_SR, time_varying=False, model_path=model_path, device=device)
        tot_times.append(float(res["latency_ms"]))
        fwd_times.append(float(res["model_forward_ms"]))

    # Also measure batched 256-window neural forward pass (representing a 4-minute song!)
    X_256 = np.tile(extract_inverse_synth_features(clip, TARGET_SR)[None, :], (256, 1))
    batch_times: list[float] = []
    for _ in range(n_iters):
        _, _, bms = _run_model_batch(bundle, X_256)
        batch_times.append(bms)

    return {
        "backend": bundle["backend"],
        "single_clip_total_median_ms": round(float(np.median(tot_times)), 3),
        "single_clip_total_p95_ms": round(float(np.percentile(tot_times, 95)), 3),
        "single_clip_forward_median_ms": round(float(np.median(fwd_times)), 3),
        "batch_256_forward_median_ms": round(float(np.median(batch_times)), 3),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Endgame System 2: Zero-Search 5 ms Neural Inverse-Synth (Surge XT)")
    ap.add_argument("--generate", action="store_true", help="Generate Surge XT synthetic dataset via pedalboard")
    ap.add_argument("--train", action="store_true", help="Train Residual-MLP on GPU/CPU with PyTorch")
    ap.add_argument("--predict", nargs="+", default=None, help="Predict Surge XT params (+ automation) for WAV file(s)")
    ap.add_argument("--benchmark", action="store_true", help="Benchmark steady-state single-clip & 256-window latency")
    ap.add_argument("--n-samples", type=int, default=3200, help="Number of synthetic Surge XT clips to generate")
    ap.add_argument("--workers", type=int, default=6, help="Multiprocessing workers for `--generate`")
    ap.add_argument("--epochs", type=int, default=120, help="Training epochs for `--train`")
    ap.add_argument("--batch-size", type=int, default=128, help="Batch size for `--train`")
    ap.add_argument("--lr", type=float, default=8.0e-4, help="Initial learning rate for `--train`")
    ap.add_argument("--hop-s", type=float, default=1.0, help="Sliding-window hop in seconds for `--predict`")
    ap.add_argument("--no-time-varying", action="store_true", help="Disable sliding-window param_automation")
    ap.add_argument("--device", default="auto", help="Inference device: auto, cuda, cpu, or numpy")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to surge_inverse_dataset.npz")
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to surge_inverse_model.pt")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args(argv)

    did_any = False
    if args.generate:
        did_any = True
        generate_dataset(
            n_samples=args.n_samples,
            workers=args.workers,
            out_path=args.dataset,
            seed=args.seed,
        )
    if args.train:
        did_any = True
        train_model(
            dataset_path=args.dataset,
            model_path=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
    if args.benchmark:
        did_any = True
        bench = benchmark_latency(model_path=args.model, device=args.device)
        print(json.dumps({"benchmark": bench}, indent=2), flush=True)
    if args.predict:
        did_any = True
        results: dict[str, Any] = {}
        # Pre-load once so per-file latency reflects real runtime inference without cold disk load
        load_inverse_synth_model(model_path=args.model, device=args.device)
        for p_str in args.predict:
            wp = Path(p_str)
            audio, sr = _read_wav_audio(wp)
            pred = predict_surge_params_from_audio(
                audio,
                sr,
                time_varying=not args.no_time_varying,
                hop_s=args.hop_s,
                model_path=args.model,
                device=args.device,
            )
            results[wp.name] = pred
        print(json.dumps(results, indent=2), flush=True)

    if not did_any:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
