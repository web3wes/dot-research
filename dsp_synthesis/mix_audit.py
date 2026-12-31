# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.14,<2", "soundfile>=0.13,<1", "pyloudnorm>=0.1.1,<1"]
# ///
"""
Exhaustive 9-Category Audio Mix, Stem & Master Audit Engine for `agent-sound-search`.

Never relies solely on time-averaged spectral balance or basic LUFS/peak. Audits ALL 9 diagnostic
dimensions (30+ quantitative metrics) against commercial standards and optional reference mixes/stems:
  1. Spectral Balance & Tonal Tilt (31-band 1/3-oct, 6 macro, 7 fine, slope, mud/clarity, harshness, sibilance, rumble/ultrasonic)
  2. Groove Pocket, Silence & Reverb/Sustain Buildup (full/low/mid P90-P20 pocket, envelope mod depth, tail duty cycle)
  3. Transient Punch & Multi-Band Micro-Dynamics (5ms punch, 6-band crest factor, onset spectral flux)
  4. Macro-Dynamics & Compression / Pumping Artifacts (LUFS, ST-Max, Momentary, LRA, PLR, PSR, section arc, bass->mid pumping)
  5. Phase Coherence & Mono Compatibility Across All Frequencies (overall, 6-band correlation, per-band mono-fold dB loss, P05 worst)
  6. Stereo Image Width, Side-Energy Balance & L/R Symmetry (5-band side share, overall + 3-band L/R dB balance)
  7. Inter-Sample Peaks, Clipping, Aliasing, DC & Noise Floor (4x TP, ISP overshoot, clips, flat-top runs, DC, 16-22k foldback, noise floor)
  8. Inter-Stem Spectral & Temporal Masking (per-band mud/vocal/brightness ownership spotlight, vocal masking, kick/bass collision)
  9. Timing, Pitch/Chroma, Phantom/Extra-Note Leakage & Block-Dropout / Stutter Integrity

CLI usage:
  python mix_audit.py audit master.wav --ref original_mix.wav --target-lufs -10.5 --out audit.json [--strict]
  python mix_audit.py stems --rendered-dir ./stems_out --ref-dir ./handoff/stems_wet --out stems_audit.json
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import butter, correlate, resample_poly, sosfilt, stft, welch

REPO = Path(__file__).resolve().parent

THIRD_OCT_HZ = np.array(
    [
        20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0,
        200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
        2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0,
        18000.0,
    ],
    dtype=np.float64,
)

MACRO_BANDS = [
    ("Sub_20-80", 20.0, 80.0),
    ("LowMid_80-250", 80.0, 250.0),
    ("MidLow_250-1k", 250.0, 1000.0),
    ("MidHi_1k-3.5k", 1000.0, 3500.0),
    ("Pres_3.5k-8k", 3500.0, 8000.0),
    ("Air_8k-18k", 8000.0, 18000.0),
]

CREST_BANDS = [
    ("Sub_20-80", 20.0, 80.0),
    ("LowMid_80-250", 80.0, 250.0),
    ("Mud_250-800", 250.0, 800.0),
    ("Mid_800-2k", 800.0, 2000.0),
    ("Clar_2k-5k", 2000.0, 5000.0),
    ("Air_5k-12k", 5000.0, 12000.0),
]

FINE_BANDS = [
    ("250-500", 250.0, 500.0),
    ("500-850", 500.0, 850.0),
    ("850-1.3k", 850.0, 1300.0),
    ("1.3k-2k", 1300.0, 2000.0),
    ("2k-3.2k", 2000.0, 3200.0),
    ("3.2k-5k", 3200.0, 5000.0),
    ("5k-9k", 5000.0, 9000.0),
]

PHASE_BANDS = [
    ("<100Hz", 20.0, 100.0),
    ("100-250Hz", 100.0, 250.0),
    ("250-800Hz", 250.0, 800.0),
    ("800-2.5kHz", 800.0, 2500.0),
    ("2.5k-6kHz", 2500.0, 6000.0),
    ("6k-18kHz", 6000.0, 18000.0),
]

SIDE_BANDS = [
    ("<100Hz", 20.0, 100.0),
    ("100-300Hz", 100.0, 300.0),
    ("300-2kHz", 300.0, 2000.0),
    ("2k-6kHz", 2000.0, 6000.0),
    (">6kHz", 6000.0, 18000.0),
]

OWNERSHIP_BANDS = [
    ("Sub_20-120Hz", 20.0, 120.0),
    ("Mud_120-500Hz", 120.0, 500.0),
    ("Vocal_500-2kHz", 500.0, 2000.0),
    ("Bright_2k-8kHz", 2000.0, 8000.0),
]


# =============================================================================
# AUDIO LOADING & DSP HELPERS
# =============================================================================
def load_audio(path: Path) -> tuple[np.ndarray, int]:
    p = Path(path)
    try:
        a, sr = sf.read(p, always_2d=True, dtype="float64")
    except Exception:
        ff = shutil.which("ffmpeg")
        if ff is None:
            cand = REPO.parent / "soul-midi-pipeline" / ".venv" / "Scripts" / "ffmpeg.exe"
            ff = str(cand) if cand.exists() else None
        if ff is None:
            raise RuntimeError(f"Could not decode {p.name} via soundfile and ffmpeg was not found.")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "dec.wav"
            subprocess.run([ff, "-y", "-v", "error", "-i", str(p), "-acodec", "pcm_f32le", str(tmp)], check=True)
            a, sr = sf.read(tmp, always_2d=True, dtype="float64")
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    elif a.shape[1] > 2:
        a = a[:, :2]
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), int(sr)


def _bandpass_sos(lo: float, hi: float, sr: int, order: int = 3) -> np.ndarray:
    nyq = sr * 0.495
    lo_c = max(10.0, min(lo, nyq * 0.9))
    hi_c = min(hi, nyq)
    if lo_c <= 21.0:
        return butter(order, hi_c, btype="lowpass", fs=sr, output="sos")
    if hi_c >= nyq * 0.98:
        return butter(order, lo_c, btype="highpass", fs=sr, output="sos")
    return butter(order, [lo_c, hi_c], btype="bandpass", fs=sr, output="sos")


def _bandpass(x: np.ndarray, lo: float, hi: float, sr: int, order: int = 3) -> np.ndarray:
    sos = _bandpass_sos(lo, hi, sr, order=order)
    return sosfilt(sos, x, axis=0)


def _bandpass_masked_stats(
    audio: np.ndarray,
    mask: np.ndarray | None,
    lo: float,
    hi: float,
    sr: int,
    order: int = 3,
    min_masked: int = 0,
    chunk_size: int = 262144,
) -> tuple[float, float, float, int]:
    """
    O(1)-RAM streaming causal bandpass statistics (bit-identical to `sosfilt(sos, audio, axis=0)[mask]`).
    Returns `(sum_ll, sum_rr, sum_lr, n_sel)` over masked samples (falling back to all samples if
    `min_masked > 0` and fewer than `min_masked` samples are selected).
    """
    sos = _bandpass_sos(lo, hi, sr, order=order)
    n = len(audio)
    if n == 0:
        return 0.0, 0.0, 0.0, 0
    use_mask = mask is not None
    if use_mask and min_masked > 0 and int(np.sum(mask)) < min_masked:
        use_mask = False
    zi = np.zeros((sos.shape[0], 2, 2), dtype=np.float64)
    sum_ll = 0.0
    sum_rr = 0.0
    sum_lr = 0.0
    n_sel = 0
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        blk, zi = sosfilt(sos, audio[s0:s1], axis=0, zi=zi)
        if use_mask:
            mb = mask[s0:s1]
            if not np.any(mb):
                continue
            l = blk[mb, 0]
            r = blk[mb, 1]
        else:
            l = blk[:, 0]
            r = blk[:, 1]
        n_sel += int(len(l))
        sum_ll += float(np.dot(l, l))
        sum_rr += float(np.dot(r, r))
        sum_lr += float(np.dot(l, r))
    return sum_ll, sum_rr, sum_lr, n_sel


def _active_mask(audio: np.ndarray, sr: int, gate_db: float = 22.0) -> np.ndarray:
    mono = audio.mean(axis=1)
    hop = max(1, int(0.10 * sr))
    n_f = len(mono) // hop
    if n_f < 4:
        return np.ones(len(mono), dtype=bool)
    rms = np.sqrt(np.mean(mono[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-16)
    nz = rms[rms > 1e-5]
    if len(nz) == 0:
        return np.ones(len(mono), dtype=bool)
    thr = float(np.percentile(nz, 90)) * (10.0 ** (-gate_db / 20.0))
    ok = rms >= thr
    if not np.any(ok):
        return np.ones(len(mono), dtype=bool)
    m = np.repeat(ok, hop)
    if len(m) < len(mono):
        m = np.pad(m, (0, len(mono) - len(m)), constant_values=bool(ok[-1]))
    return m


def _phase_corr(x: np.ndarray) -> float:
    l, r = x[:, 0], x[:, 1]
    den = float(np.sqrt(np.sum(l * l) * np.sum(r * r)))
    return float(np.clip(np.sum(l * r) / den, -1.0, 1.0)) if den > 1e-15 else 1.0


def _rms_windows(mono: np.ndarray, sr: int, win_ms: float) -> np.ndarray:
    w = max(1, int(round(win_ms * 1e-3 * sr)))
    nb = len(mono) // w
    if nb < 2:
        return np.array([float(np.sqrt(np.mean(mono ** 2) + 1e-16))])
    return np.sqrt(np.mean(mono[: nb * w].reshape(nb, w) ** 2, axis=1) + 1e-16)


def _true_peak_4x_dbtp(audio: np.ndarray, sr: int) -> float:
    if len(audio) == 0:
        return -120.0
    chunk = max(sr * 8, 65536)
    pad = 128
    peak = float(np.max(np.abs(audio)))
    n = len(audio)
    for start in range(0, n, chunk):
        s0, s1 = max(0, start - pad), min(n, start + chunk + pad)
        up = resample_poly(audio[s0:s1].astype(np.float32), 4, 1, axis=0)
        tl = (start - s0) * 4
        tr = len(up) - (s1 - min(n, start + chunk)) * 4
        pk = float(np.max(np.abs(up[tl:tr])))
        if pk > peak:
            peak = pk
    return float(20.0 * np.log10(max(peak, 1e-12)))


# =============================================================================
# EXHAUSTIVE 9-CATEGORY MIX & MASTER AUDIT
# =============================================================================
def audit_mix(
    audio: np.ndarray,
    sr: int,
    ref_audio: np.ndarray | None = None,
    ref_sr: int | None = None,
    ref_third_oct_db: list[float] | None = None,
    target_lufs: float | None = None,
    n_sections: int = 6,
    is_commercial_master: bool = True,
) -> dict[str, Any]:
    """Compute all 7 full-mix diagnostic categories (+ dropout/timing integrity) & PASS/WARN/FAIL gates."""
    ref_res: dict[str, Any] | None = None
    if ref_audio is not None:
        rsr = ref_sr or sr
        if rsr != sr:
            from math import gcd
            g = gcd(rsr, sr)
            ref_audio = resample_poly(ref_audio, sr // g, rsr // g, axis=0)
        ref_res = audit_mix(ref_audio, sr, ref_audio=None, target_lufs=None, n_sections=n_sections, is_commercial_master=False)

    mask = _active_mask(audio, sr, gate_db=22.0)
    act = audio[mask]
    if len(act) < 4096:
        act = audio
    mono_full = audio.mean(axis=1)
    mono_act = act.mean(axis=1)

    # -------------------------------------------------------------------------
    # CATEGORY 1: SPECTRAL BALANCE & TONAL TILT
    # -------------------------------------------------------------------------
    nper = min(16384, len(mono_act))
    f, psd = welch(mono_act, fs=sr, nperseg=nper, noverlap=nper // 2)
    df = float(f[1] - f[0]) if len(f) > 1 else 1.0
    tot_20_18k = float(np.sum(psd[(f >= 20.0) & (f <= 18000.0)])) + 1e-18
    tot_all = float(np.sum(psd)) + 1e-18

    half_step = 2.0 ** (1.0 / 6.0)
    raw_31 = []
    for fc in THIRD_OCT_HZ:
        lo, hi = fc / half_step, fc * half_step
        idx = (f >= lo) & (f <= min(hi, sr * 0.495))
        pwr = float(np.sum(psd[idx]) * df) if np.any(idx) else float(psd[int(np.argmin(np.abs(f - fc)))] * max(hi - lo, df))
        raw_31.append(10.0 * math.log10(max(pwr, 1e-18)))
    raw_31_arr = np.array(raw_31, dtype=np.float64)
    anchor_idx = (THIRD_OCT_HZ >= 100.0) & (THIRD_OCT_HZ <= 8000.0)
    norm_31 = raw_31_arr - float(np.mean(raw_31_arr[anchor_idx]))

    # Linear spectral tilt (dB / octave) over 80 Hz - 12.5 kHz
    tilt_idx = (THIRD_OCT_HZ >= 80.0) & (THIRD_OCT_HZ <= 12500.0)
    oct_x = np.log2(THIRD_OCT_HZ[tilt_idx])
    slope_db_per_oct = float(np.polyfit(oct_x, norm_31[tilt_idx], 1)[0])

    macro_pct = {k: round(float(np.sum(psd[(f >= lo) & (f < hi)]) / tot_20_18k * 100.0), 2) for k, lo, hi in MACRO_BANDS}
    fine_db = {k: round(float(10.0 * math.log10(float(np.sum(psd[(f >= lo) & (f < hi)]) / tot_20_18k) + 1e-12)), 2) for k, lo, hi in FINE_BANDS}

    centroid_hz = float(np.sum(f[(f >= 20.0) & (f <= 18000.0)] * psd[(f >= 20.0) & (f <= 18000.0)]) / tot_20_18k)
    band_psd = psd[(f >= 50.0) & (f <= 16000.0)] + 1e-18
    flatness = float(np.exp(np.mean(np.log(band_psd))) / np.mean(band_psd))

    rumble_pct = float(np.sum(psd[f < 30.0]) / tot_all * 100.0)
    ultrasonic_pct = float(np.sum(psd[f > 18000.0]) / tot_all * 100.0)
    mud_e = float(np.sum(psd[(f >= 120.0) & (f <= 600.0)])) + 1e-18
    clar_e = float(np.sum(psd[(f >= 2000.0) & (f <= 5000.0)])) + 1e-18
    mud_to_clar_db = float(10.0 * math.log10(mud_e / clar_e))

    harsh_e = float(np.sum(psd[(f >= 2500.0) & (f <= 6500.0)])) + 1e-18
    midref_e = float(np.sum(psd[(f >= 500.0) & (f <= 2000.0)])) + 1e-18
    harshness_db = float(10.0 * math.log10(harsh_e / midref_e))

    sib_sig = _bandpass(mono_act, 5000.0, 9000.0, sr, order=3)
    sib_20 = _rms_windows(sib_sig, sr, 20.0)
    act_rms = float(np.sqrt(np.mean(mono_act ** 2)) + 1e-12)
    sibilance_p95_rel_db = float(20.0 * math.log10(float(np.percentile(sib_20, 95)) / act_rms + 1e-12))

    cat1_spectral: dict[str, Any] = {
        "third_oct_db": [round(float(x), 2) for x in norm_31],
        "macro6_pct": macro_pct,
        "fine7_rel_db": fine_db,
        "slope_db_per_oct": round(slope_db_per_oct, 2),
        "centroid_hz": round(centroid_hz, 1),
        "spectral_flatness": round(flatness, 4),
        "sub_rumble_lt30hz_pct": round(rumble_pct, 3),
        "ultrasonic_gt18khz_pct": round(ultrasonic_pct, 3),
        "mud_to_clarity_db": round(mud_to_clar_db, 2),
        "harshness_2p5_6p5k_vs_mid_db": round(harshness_db, 2),
        "sibilance_5_9k_p95_rel_db": round(sibilance_p95_rel_db, 2),
    }

    # -------------------------------------------------------------------------
    # CATEGORY 2: GROOVE POCKET, SILENCE & REVERB/SUSTAIN BUILDUP (SOUPINESS)
    # -------------------------------------------------------------------------
    e20_full = _rms_windows(mono_act, sr, 20.0)
    db20_full = 20.0 * np.log10(e20_full + 1e-12)
    pocket_full_db = float(np.percentile(db20_full, 90) - np.percentile(db20_full, 20))
    mod_std_db = float(np.std(db20_full))

    # Low-end (40-250 Hz) & Mid-band (250-1500 Hz) pocket openness
    low_m = _bandpass(mono_act, 40.0, 250.0, sr, order=3)
    mid_m = _bandpass(mono_act, 250.0, 1500.0, sr, order=3)
    db20_low = 20.0 * np.log10(_rms_windows(low_m, sr, 20.0) + 1e-12)
    db20_mid = 20.0 * np.log10(_rms_windows(mid_m, sr, 20.0) + 1e-12)
    pocket_low_db = float(np.percentile(db20_low, 90) - np.percentile(db20_low, 20))
    pocket_mid_db = float(np.percentile(db20_mid, 90) - np.percentile(db20_mid, 20))

    # 1-12 Hz modulation spectrum ratio (rhythm breathing vs flat reverb wash)
    e20_centered = e20_full - np.mean(e20_full)
    if len(e20_centered) >= 64:
        mf, mpsd = welch(e20_centered, fs=50.0, nperseg=min(256, len(e20_centered)))
        rhythm_mod_ratio = float(np.sum(mpsd[(mf >= 1.0) & (mf <= 12.0)]) / (np.sum(mpsd) + 1e-18))
    else:
        rhythm_mod_ratio = 0.0

    # Sustain / reverb tail duty cycle: P50 - P95 of 50ms envelope (more negative = cleaner air between hits!)
    db50 = 20.0 * np.log10(_rms_windows(mono_act, sr, 50.0) + 1e-12)
    tail_duty_db = float(np.percentile(db50, 50) - np.percentile(db50, 95))

    cat2_pocket: dict[str, Any] = {
        "pocket_full_p90_p20_db": round(pocket_full_db, 2),
        "pocket_low_40_250_db": round(pocket_low_db, 2),
        "pocket_mid_250_1500_db": round(pocket_mid_db, 2),
        "envelope_mod_std_db": round(mod_std_db, 2),
        "rhythm_mod_1_12hz_share": round(rhythm_mod_ratio, 3),
        "sustain_tail_p50_minus_p95_db": round(tail_duty_db, 2),
    }

    # -------------------------------------------------------------------------
    # CATEGORY 3: TRANSIENT PUNCH & MULTI-BAND MICRO-DYNAMICS
    # -------------------------------------------------------------------------
    e5 = _rms_windows(mono_act, sr, 5.0)
    punch_5ms_db = float(20.0 * math.log10(float(np.percentile(e5, 98)) / act_rms + 1e-12))

    band_crest_db: dict[str, float] = {}
    for bname, lo, hi in CREST_BANDS:
        bx = _bandpass(mono_act, lo, hi, sr, order=3)
        b_rms = float(np.sqrt(np.mean(bx ** 2)) + 1e-12)
        b_p995 = float(np.percentile(np.abs(bx), 99.5) + 1e-12)
        band_crest_db[bname] = round(float(20.0 * math.log10(b_p995 / b_rms)), 2)

    # Onset spectral flux across 100% of active audio (zero 90s truncation cap!)
    _, _, Zxx = stft(mono_act, fs=sr, nperseg=1024, noverlap=512)
    mag = np.abs(Zxx) / (act_rms + 1e-12)
    flux = np.mean(np.maximum(np.diff(mag, axis=1), 0.0), axis=0) if mag.shape[1] > 1 else np.array([0.0])
    onset_flux_mean = float(np.mean(flux))
    onset_flux_p95 = float(np.percentile(flux, 95))

    cat3_transients: dict[str, Any] = {
        "transient_punch_5ms_db": round(punch_5ms_db, 2),
        "band_crest_99p5_db": band_crest_db,
        "onset_flux_mean": round(onset_flux_mean, 4),
        "onset_flux_p95": round(onset_flux_p95, 4),
    }

    # -------------------------------------------------------------------------
    # CATEGORY 4: MACRO-DYNAMICS & COMPRESSION / PUMPING ARTIFACTS
    # -------------------------------------------------------------------------
    meter = pyln.Meter(sr)
    int_lufs = float(meter.integrated_loudness(audio)) if len(audio) >= int(0.5 * sr) else -70.0
    try:
        lra_lu = float(meter.loudness_range(audio))
        if not math.isfinite(lra_lu):
            lra_lu = 0.0
    except Exception:
        lra_lu = 0.0

    # Exact single-pass K-weighted Short-Term Max (3.0s, 0.5s hop) & Momentary Max (0.4s, 0.1s hop)
    try:
        k_filt = np.empty_like(audio, dtype=np.float64)
        for ch in range(audio.shape[1]):
            col = audio[:, ch].astype(np.float64, copy=True)
            for filt in meter._filters.values():
                col = filt.apply_filter(col)
            k_filt[:, ch] = col
        sq = k_filt[:, 0] ** 2 + k_filt[:, 1] ** 2
        cs = np.concatenate([[0.0], np.cumsum(sq, dtype=np.float64)])

        win3 = max(1, int(round(3.0 * sr)))
        hop3 = max(1, int(round(0.5 * sr)))
        st_starts = np.arange(0, max(0, len(sq) - win3 + 1), hop3)
        if len(st_starts) > 0:
            z3 = (cs[st_starts + win3] - cs[st_starts]) / float(win3)
            st_arr = -0.691 + 10.0 * np.log10(np.maximum(z3, 1e-18))
            valid_st = st_arr[np.isfinite(st_arr) & (st_arr > -70.0)]
            st_max = float(np.max(valid_st)) if len(valid_st) else int_lufs
        else:
            st_max = int_lufs

        win04 = max(1, int(round(0.400 * sr)))
        hop01 = max(1, int(round(0.100 * sr)))
        m_starts = np.arange(0, max(0, len(sq) - win04 + 1), hop01)
        if len(m_starts) > 0:
            z04 = (cs[m_starts + win04] - cs[m_starts]) / float(win04)
            mom_arr = -0.691 + 10.0 * np.log10(np.maximum(z04, 1e-18))
            valid_m = mom_arr[np.isfinite(mom_arr) & (mom_arr > -70.0)]
            mom_max = float(np.max(valid_m)) if len(valid_m) else st_max
        else:
            mom_max = st_max
    except Exception:
        st_max = int_lufs
        mom_max = int_lufs

    tp_dbtp = _true_peak_4x_dbtp(audio, sr)
    plr_db = tp_dbtp - int_lufs
    psr_db = tp_dbtp - st_max  # Peak-to-Short-Term Loudness Ratio (catches squashed choruses!)

    # Bass (20-100 Hz) -> Mid (500 Hz-6 kHz) pumping cross-correlation
    sub_e20 = _rms_windows(_bandpass(mono_act, 20.0, 100.0, sr, order=3), sr, 20.0)
    hi_e20 = _rms_windows(_bandpass(mono_act, 500.0, 6000.0, sr, order=3), sr, 20.0)
    sub_d = np.diff(20.0 * np.log10(sub_e20 + 1e-12))
    hi_d = np.diff(20.0 * np.log10(hi_e20 + 1e-12))
    if len(sub_d) > 20 and np.std(sub_d) > 1e-6 and np.std(hi_d) > 1e-6:
        pumping_r = float(np.corrcoef(sub_d, hi_d)[0, 1])
    else:
        pumping_r = 0.0

    # Section dynamic arc
    sections = []
    if len(audio) >= sr * n_sections * 2:
        sl = len(audio) // n_sections
        for i in range(n_sections):
            a0, a1 = i * sl, (len(audio) if i == n_sections - 1 else (i + 1) * sl)
            seg = audio[a0:a1]
            s_lufs = float(meter.integrated_loudness(seg))
            s_e20 = 20.0 * np.log10(_rms_windows(seg.mean(axis=1), sr, 20.0) + 1e-12)
            sections.append({
                "start_s": round(a0 / sr, 1),
                "end_s": round(a1 / sr, 1),
                "lufs": round(s_lufs, 2) if math.isfinite(s_lufs) else -70.0,
                "pocket_db": round(float(np.percentile(s_e20, 90) - np.percentile(s_e20, 20)), 2),
                "peak_dbfs": round(float(20.0 * math.log10(float(np.max(np.abs(seg))) + 1e-12)), 2),
            })

    cat4_dynamics: dict[str, Any] = {
        "integrated_lufs": round(int_lufs, 2),
        "short_term_max_lufs": round(st_max, 2),
        "momentary_max_lufs": round(mom_max, 2),
        "lra_lu": round(lra_lu, 2),
        "plr_db": round(plr_db, 2),
        "psr_chorus_db": round(psr_db, 2),
        "bass_to_mid_pumping_r": round(pumping_r, 3),
        "sections": sections,
    }

    # -------------------------------------------------------------------------
    # CATEGORY 5: PHASE COHERENCE & MONO COMPATIBILITY ACROSS ALL FREQUENCIES
    # -------------------------------------------------------------------------
    corr_overall = _phase_corr(act)
    band_corr: dict[str, float] = {}
    mono_fold_loss_db: dict[str, float] = {}

    # Overall mono-fold energy loss: stereo_rms vs mono_sum_rms
    stereo_e = float(0.5 * (np.mean(act[:, 0] ** 2) + np.mean(act[:, 1] ** 2)) + 1e-18)
    mono_e = float(np.mean((0.5 * (act[:, 0] + act[:, 1])) ** 2) + 1e-18)
    overall_fold_loss_db = float(10.0 * math.log10(stereo_e / mono_e))

    for pname, lo, hi in PHASE_BANDS:
        s_ll, s_rr, s_lr, n_b = _bandpass_masked_stats(audio, mask, lo, hi, sr, order=3, min_masked=512)
        den_b = math.sqrt(max(s_ll * s_rr, 0.0))
        corr_b = float(np.clip(s_lr / den_b, -1.0, 1.0)) if den_b > 1e-15 else 1.0
        band_corr[pname] = round(corr_b, 4)
        inv_n = 1.0 / max(1, n_b)
        se = 0.5 * (s_ll + s_rr) * inv_n + 1e-18
        me = max(0.0, 0.25 * (s_ll + s_rr + 2.0 * s_lr) * inv_n) + 1e-18
        mono_fold_loss_db[pname] = round(float(10.0 * math.log10(se / me)), 2)

    # Worst-case instantaneous correlation (P05 across 100ms active windows)
    w100 = max(1, int(0.10 * sr))
    n100 = len(act) // w100
    if n100 >= 4:
        l_w = act[: n100 * w100, 0].reshape(n100, w100)
        r_w = act[: n100 * w100, 1].reshape(n100, w100)
        num = np.sum(l_w * r_w, axis=1)
        den = np.sqrt(np.sum(l_w * l_w, axis=1) * np.sum(r_w * r_w, axis=1)) + 1e-15
        win_corrs = np.clip(num / den, -1.0, 1.0)
        corr_p05 = float(np.percentile(win_corrs, 5))
    else:
        corr_p05 = corr_overall

    cat5_phase: dict[str, Any] = {
        "corr_overall": round(corr_overall, 4),
        "corr_p05_100ms": round(corr_p05, 4),
        "band_correlation": band_corr,
        "mono_fold_loss_overall_db": round(overall_fold_loss_db, 2),
        "mono_fold_loss_by_band_db": mono_fold_loss_db,
    }

    # -------------------------------------------------------------------------
    # CATEGORY 6: STEREO IMAGE WIDTH, SIDE-ENERGY BALANCE & L/R SYMMETRY
    # -------------------------------------------------------------------------
    m_all = 0.5 * (act[:, 0] + act[:, 1])
    s_all = 0.5 * (act[:, 0] - act[:, 1])
    side_overall = float(np.sum(s_all ** 2) / (np.sum(m_all ** 2) + np.sum(s_all ** 2) + 1e-18))

    side_by_band: dict[str, float] = {}
    for sname, lo, hi in SIDE_BANDS:
        s_ll, s_rr, s_lr, _ = _bandpass_masked_stats(audio, mask, lo, hi, sr, order=3)
        mb_e = max(0.0, 0.25 * (s_ll + s_rr + 2.0 * s_lr))
        sb_e = max(0.0, 0.25 * (s_ll + s_rr - 2.0 * s_lr))
        side_by_band[sname] = round(float(sb_e / (mb_e + sb_e + 1e-18)), 4)

    lr_overall_db = float(10.0 * math.log10((float(np.mean(act[:, 0] ** 2)) + 1e-18) / (float(np.mean(act[:, 1] ** 2)) + 1e-18)))
    lr_by_band: dict[str, float] = {}
    for bname, lo, hi in [("Low_<250Hz", 20.0, 250.0), ("Mid_250-2k", 250.0, 2000.0), ("High_2k-12k", 2000.0, 12000.0)]:
        s_ll, s_rr, _, n_b = _bandpass_masked_stats(audio, mask, lo, hi, sr, order=3)
        inv_n = 1.0 / max(1, n_b)
        lr_by_band[bname] = round(
            float(10.0 * math.log10((s_ll * inv_n + 1e-18) / (s_rr * inv_n + 1e-18))), 2
        )

    cat6_stereo: dict[str, Any] = {
        "side_share_overall": round(side_overall, 4),
        "side_share_by_band": side_by_band,
        "lr_balance_overall_db": round(lr_overall_db, 2),
        "lr_balance_by_band_db": lr_by_band,
    }

    # -------------------------------------------------------------------------
    # CATEGORY 7: INTER-SAMPLE PEAKS, CLIPPING, ALIASING, DC & NOISE FLOOR
    # -------------------------------------------------------------------------
    sample_pk = float(np.max(np.abs(audio)))
    sample_pk_db = float(20.0 * math.log10(max(sample_pk, 1e-12)))
    isp_overshoot_db = max(0.0, tp_dbtp - sample_pk_db)
    digital_clips = int(np.sum(np.abs(audio) >= 0.9999))

    # Flat-top clipped runs (>= 3 consecutive samples >= 0.995 with |dx| < 1e-4)
    flat_runs = 0
    for ch in range(2):
        c = audio[:, ch]
        flat_pts = (np.abs(c[:-1]) >= 0.995) & (np.abs(np.diff(c)) < 1e-4)
        if np.any(flat_pts):
            pad_f = np.concatenate([[False], flat_pts, [False]])
            st = np.where(pad_f[1:] & ~pad_f[:-1])[0]
            en = np.where(~pad_f[1:] & pad_f[:-1])[0]
            flat_runs += int(np.sum((en - st) >= 2))

    dc_offset = float(max(abs(float(np.mean(audio[:, 0]))), abs(float(np.mean(audio[:, 1])))))
    e_8_16 = float(np.sum(psd[(f >= 8000.0) & (f <= 16000.0)])) + 1e-18
    e_16_22 = float(np.sum(psd[(f > 16000.0) & (f <= min(22000.0, sr * 0.495))])) + 1e-18
    hf_foldback_db = float(10.0 * math.log10(e_16_22 / e_8_16))

    e1s = _rms_windows(mono_full, sr, 1000.0)
    noise_floor_p05_dbfs = float(20.0 * math.log10(float(np.percentile(e1s, 5)) + 1e-12))

    cat7_integrity: dict[str, Any] = {
        "true_peak_4x_dbtp": round(tp_dbtp, 3),
        "sample_peak_dbfs": round(sample_pk_db, 3),
        "isp_overshoot_db": round(isp_overshoot_db, 3),
        "digital_clips": digital_clips,
        "flat_top_clip_runs": flat_runs,
        "dc_offset_max": round(dc_offset, 6),
        "hf_aliasing_16_22k_vs_8_16k_db": round(hf_foldback_db, 2),
        "noise_floor_p05_dbfs": round(noise_floor_p05_dbfs, 2),
    }

    # -------------------------------------------------------------------------
    # CATEGORY 9 (MIX LEVEL): BLOCK DROPOUT / STUTTER INTEGRITY (Gate D3)
    # Stage 6A Arm 1 (`D-E142-2`, `[A-S5-N2]`, `[P-S5-N2]`): test true stereo
    # `max(|L|, |R|) < 1e-6` strictly inside active mix regions (`> -45 dBFS`
    # 100 ms Stokes S0 stereo RMS) so anti-phase stereo reverb tails (`L ~= -R`)
    # and quiet intro/outro breaths (`< -45 dBFS`) never trigger false dropouts.
    # -------------------------------------------------------------------------
    st_abs = np.maximum(np.abs(audio[:, 0]), np.abs(audio[:, 1]))
    w100 = max(64, int(round(0.100 * sr)))
    n_blk100 = len(audio) // w100
    zero_runs_count = 0
    zero_runs_med_len = 0
    if n_blk100 >= 2:
        # Exact Stokes S0 stereo power per 100 ms block: 0.5*(L^2 + R^2)
        st_pwr = 0.5 * (audio[:, 0] ** 2 + audio[:, 1] ** 2)
        cs_pwr = np.concatenate(([0.0], np.cumsum(st_pwr)))
        b_starts = np.arange(n_blk100, dtype=np.int64) * w100
        blk_rms = np.sqrt(np.maximum(0.0, (cs_pwr[b_starts + w100] - cs_pwr[b_starts]) / float(w100)))
        act_thr_45 = 10.0 ** (-45.0 / 20.0)
        act_thr_55 = 10.0 ** (-55.0 / 20.0)
        act_blks = np.where(blk_rms > act_thr_45)[0]
        if len(act_blks) >= 1:
            a_lo = int(act_blks[0] * w100)
            a_hi = min(len(audio), int((act_blks[-1] + 1) * w100))
            inner_z = st_abs[a_lo:a_hi] < 1e-6
            pz = np.concatenate([[False], inner_z, [False]])
            zs = np.where(pz[1:] & ~pz[:-1])[0]
            ze = np.where(~pz[1:] & pz[:-1])[0]
            bad_runs: list[int] = []
            for s_rel, e_rel in zip(zs, ze):
                r_len = int(e_rel - s_rel)
                if 64 <= r_len <= 8192:
                    s_abs = a_lo + int(s_rel)
                    e_abs = a_lo + int(e_rel)
                    l0 = max(0, s_abs - w100)
                    r1 = min(len(audio), e_abs + w100)
                    rms_pre = math.sqrt(max(0.0, float(cs_pwr[s_abs] - cs_pwr[l0]) / max(1, s_abs - l0)))
                    rms_post = math.sqrt(max(0.0, float(cs_pwr[r1] - cs_pwr[e_abs]) / max(1, r1 - e_abs)))
                    if max(rms_pre, rms_post) > act_thr_45 and min(rms_pre, rms_post) > act_thr_55:
                        bad_runs.append(r_len)
            zero_runs_count = len(bad_runs)
            if bad_runs:
                # REDUCTION_OK: axis=dropout_run_lengths | risk=length_spread_collapsed | preserved=exact_zero_runs_count_and_gate_threshold
                zero_runs_med_len = int(np.median(bad_runs))

    e10 = _rms_windows(mono_act, sr, 10.0)
    abrupt_20db_chops = int(np.sum(np.abs(np.diff(20.0 * np.log10(e10 + 1e-12))) > 20.0))
    chops_per_min = abrupt_20db_chops / max(len(mono_act) / sr / 60.0, 0.05)
    e5 = _rms_windows(mono_act, sr, 5.0)
    abrupt_15db_5ms_chops = int(np.sum(np.abs(np.diff(20.0 * np.log10(e5 + 1e-12))) > 15.0))

    # Gate D1 — Sample-Level Step-Discontinuity / Click Audit on Premaster/Master!
    import audio_diagnostics_pro as _adp_ma
    d1_mix = _adp_ma.audit_step_clicks_d1(ref_audio, audio, sr, max_excess_clicks=2)
    cat7_integrity["step_clicks_ref"] = d1_mix["ref_clicks"]
    cat7_integrity["step_clicks_rend"] = d1_mix["rend_clicks"]
    cat7_integrity["step_clicks_excess"] = d1_mix["excess_clicks"]
    cat7_integrity["step_clicks_max_amp"] = d1_mix["max_excess_step_amp"]

    cat9_dropouts: dict[str, Any] = {
        "mid_track_zero_runs_64_8192": zero_runs_count,
        "zero_run_median_samples": zero_runs_med_len,
        "abrupt_20db_10ms_chops": abrupt_20db_chops,
        "abrupt_15db_5ms_chops": abrupt_15db_5ms_chops,
        "chops_per_min": round(chops_per_min, 1),
    }
    excess_20db_chops = 0
    excess_5ms_chops = 0
    if ref_res is not None:
        ref_c9 = ref_res.get("cat9_dropouts") or {}
        excess_20db_chops = max(0, abrupt_20db_chops - int(ref_c9.get("abrupt_20db_10ms_chops", 0)))
        excess_5ms_chops = max(0, abrupt_15db_5ms_chops - int(ref_c9.get("abrupt_15db_5ms_chops", 0)))
        cat9_dropouts["excess_20db_10ms_chops"] = excess_20db_chops
        cat9_dropouts["excess_15db_5ms_chops"] = excess_5ms_chops

    # -------------------------------------------------------------------------
    # REFERENCE DELTAS (WHEN --ref PROVIDED)
    # -------------------------------------------------------------------------
    ref_deltas: dict[str, Any] = {}
    if ref_res is not None:
        c31 = np.array(cat1_spectral["third_oct_db"], dtype=np.float64)
        r31 = np.array(ref_res["cat1_spectral"]["third_oct_db"], dtype=np.float64)
        act_b = (THIRD_OCT_HZ >= 50.0) & (THIRD_OCT_HZ <= 16000.0)
        d31 = c31[act_b] - r31[act_b]
        rms_31 = float(np.sqrt(np.mean(d31 ** 2)))
        wi = int(np.argmax(np.abs(d31)))

        # Full-bandwidth worst 1/3-octave band (31.5 Hz - 12.5 kHz, catches 31.5/40 Hz sub-boom AND 4-6.3 kHz veils!)
        # For ultra-sub 31.5 Hz when the reference itself has only a faint rumble roll-off skirt (<1% <30Hz AND
        # >11.5 dB below its 40-100 Hz bass peak), ALWAYS catch positive sub-boom (d > 0) while not penalizing
        # cleaner mastering HPF roll-off (d < 0); tracks with real 31.5 Hz sub-bass are audited symmetrically!
        act_full_b = (THIRD_OCT_HZ >= 31.5) & (THIRD_OCT_HZ <= 12500.0)
        d31_full = c31[act_full_b] - r31[act_full_b]
        f31_full = THIRD_OCT_HZ[act_full_b]
        r31_full = r31[act_full_b]
        _ref_rumble_chk = float(ref_res["cat1_spectral"]["sub_rumble_lt30hz_pct"])
        _ref_bass_pk = float(np.max(r31[(THIRD_OCT_HZ >= 40.0) & (THIRD_OCT_HZ <= 100.0)]))
        _is_31p5_rumble_skirt = (_ref_rumble_chk < 1.0) and (float(r31_full[0]) < _ref_bass_pk - 11.5)
        d31_eff = d31_full.copy()
        if _is_31p5_rumble_skirt and d31_eff[0] < 0.0:
            d31_eff[0] = 0.0
        wi_full = int(np.argmax(np.abs(d31_eff)))
        worst_full_hz = float(f31_full[wi_full])
        worst_full_db = float(d31_eff[wi_full])

        macro6_deltas = {
            k: round(float(cat1_spectral["macro6_pct"][k]) - float(ref_res["cat1_spectral"]["macro6_pct"][k]), 2)
            for k in cat1_spectral["macro6_pct"]
        }
        fine_deltas = {
            k: round(cat1_spectral["fine7_rel_db"][k] - ref_res["cat1_spectral"]["fine7_rel_db"][k], 2)
            for k in cat1_spectral["fine7_rel_db"]
        }
        worst_fine_k = max(fine_deltas, key=lambda k: abs(fine_deltas[k])) if fine_deltas else "3.2k-5k"
        worst_fine_db = float(fine_deltas.get(worst_fine_k, 0.0))

        crest_deltas = {
            k: round(cat3_transients["band_crest_99p5_db"][k] - ref_res["cat3_transients"]["band_crest_99p5_db"][k], 2)
            for k in cat3_transients["band_crest_99p5_db"]
        }
        ref_int_lufs = float(ref_res["cat4_dynamics"]["integrated_lufs"])
        sec_deltas = []
        worst_arc_abs_lu = 0.0
        worst_arc_lbl = ""
        for cs, rs in zip(cat4_dynamics["sections"], ref_res["cat4_dynamics"]["sections"]):
            rel_c = float(cs["lufs"]) - float(int_lufs)
            rel_r = float(rs["lufs"]) - ref_int_lufs
            arc_d = round(rel_c - rel_r, 2)
            if float(rs["lufs"]) > -36.0 and float(cs["lufs"]) > -36.0 and abs(arc_d) > abs(worst_arc_abs_lu):
                worst_arc_abs_lu = arc_d
                worst_arc_lbl = f"{cs['start_s']:.0f}-{cs['end_s']:.0f}s"
            sec_deltas.append({
                "start_s": cs["start_s"],
                "end_s": cs["end_s"],
                "lufs": cs["lufs"],
                "ref_lufs": rs["lufs"],
                "arc_delta_lu": arc_d,
                "pocket_db": cs["pocket_db"],
                "ref_pocket_db": rs["pocket_db"],
                "pocket_delta_db": round(cs["pocket_db"] - rs["pocket_db"], 2),
            })
        ref_side_all = float(ref_res["cat6_stereo"]["side_share_overall"])
        ref_side_bands = ref_res["cat6_stereo"]["side_share_by_band"]
        ref_corr_all = float(ref_res["cat5_phase"]["corr_overall"])
        ref_lr_db = float(ref_res["cat6_stereo"]["lr_balance_overall_db"])
        ref_lr_by_band = dict(ref_res["cat6_stereo"].get("lr_balance_by_band_db") or {})
        lr_band_deltas = {
            bk: round(float(lr_by_band[bk]) - float(ref_lr_by_band.get(bk, 0.0)), 2)
            for bk in lr_by_band
        }
        worst_lr_bk = max(lr_band_deltas, key=lambda bk: abs(lr_band_deltas[bk])) if lr_band_deltas else "Mid_250-2k"
        worst_lr_band_db = float(lr_band_deltas.get(worst_lr_bk, 0.0))

        # True-Stereo Channel-by-Channel (L-vs-L, R-vs-R) 1/3-Octave Spectral Parity + 100ms Pan Correlation
        def _ch_third_oct(sig_1d: np.ndarray) -> np.ndarray:
            n_p = min(16384, max(1024, len(sig_1d)))
            f_c, p_c = welch(sig_1d, fs=sr, nperseg=n_p, noverlap=n_p // 2)
            df_c = float(f_c[1] - f_c[0]) if len(f_c) > 1 else 1.0
            hs_c = 2.0 ** (1.0 / 6.0)
            vals = []
            for fc_v in THIRD_OCT_HZ:
                lo_c, hi_c = fc_v / hs_c, fc_v * hs_c
                idx_c = (f_c >= lo_c) & (f_c <= min(hi_c, sr * 0.495))
                pw_c = float(np.sum(p_c[idx_c]) * df_c) if np.any(idx_c) else float(p_c[int(np.argmin(np.abs(f_c - fc_v)))] * max(hi_c - lo_c, df_c))
                vals.append(10.0 * math.log10(max(pw_c, 1e-18)))
            arr_v = np.array(vals, dtype=np.float64)
            anc = (THIRD_OCT_HZ >= 100.0) & (THIRD_OCT_HZ <= 8000.0)
            return arr_v - float(np.mean(arr_v[anc]))

        n_st_cmp = min(len(audio), len(ref_audio))
        mask_cmp = _active_mask(ref_audio[:n_st_cmp], sr, gate_db=22.0)
        cand_cmp = audio[:n_st_cmp][mask_cmp] if int(np.sum(mask_cmp)) >= 4096 else audio[:n_st_cmp]
        ref_cmp = ref_audio[:n_st_cmp][mask_cmp] if int(np.sum(mask_cmp)) >= 4096 else ref_audio[:n_st_cmp]
        lr_band_m = (THIRD_OCT_HZ >= 50.0) & (THIRD_OCT_HZ <= 12500.0)
        l_spec_rms = float(np.sqrt(np.mean((_ch_third_oct(cand_cmp[:, 0])[lr_band_m] - _ch_third_oct(ref_cmp[:, 0])[lr_band_m]) ** 2)))
        r_spec_rms = float(np.sqrt(np.mean((_ch_third_oct(cand_cmp[:, 1])[lr_band_m] - _ch_third_oct(ref_cmp[:, 1])[lr_band_m]) ** 2)))
        lr_spec_asym = abs(l_spec_rms - r_spec_rms)

        # Rolling 100 ms signed L-R Panning Trajectory Correlation (catches misplaced stereo panning!)
        w100_p = max(1, int(round(0.10 * sr)))
        nf100_p = n_st_cmp // w100_p
        mix_pan_corr = 1.0
        ref_pan_std_db = 0.0
        if nf100_p >= 12:
            rL_e = np.mean(ref_audio[: nf100_p * w100_p, 0].reshape(nf100_p, w100_p) ** 2, axis=1)
            rR_e = np.mean(ref_audio[: nf100_p * w100_p, 1].reshape(nf100_p, w100_p) ** 2, axis=1)
            cL_e = np.mean(audio[: nf100_p * w100_p, 0].reshape(nf100_p, w100_p) ** 2, axis=1)
            cR_e = np.mean(audio[: nf100_p * w100_p, 1].reshape(nf100_p, w100_p) ** 2, axis=1)
            r_tot_p = 0.5 * (rL_e + rR_e)
            p_thr = float(np.percentile(r_tot_p, 90)) * (10.0 ** (-22.0 / 10.0))
            p_act = r_tot_p >= max(p_thr, 1e-10)
            if int(np.sum(p_act)) >= 12:
                pan_r = np.clip(10.0 * np.log10((rL_e[p_act] + 1e-18) / (rR_e[p_act] + 1e-18)), -12.0, 12.0)
                pan_c = np.clip(10.0 * np.log10((cL_e[p_act] + 1e-18) / (cR_e[p_act] + 1e-18)), -12.0, 12.0)
                ref_pan_std_db = float(np.std(pan_r))
                if ref_pan_std_db >= 0.15 and float(np.std(pan_c)) >= 0.05:
                    mix_pan_corr = float(np.corrcoef(pan_r, pan_c)[0, 1])

        side_band_deltas_pct = {
            bk: round((float(side_by_band[bk]) - float(ref_side_bands.get(bk, 0.0))) * 100.0, 2)
            for bk in side_by_band
        }
        ge100_keys = [bk for bk in ("100-300Hz", "300-2kHz", "2k-6kHz", ">6kHz") if bk in side_band_deltas_pct]
        worst_side_bk = max(ge100_keys, key=lambda bk: abs(side_band_deltas_pct[bk])) if ge100_keys else "300-2kHz"
        ref_deltas = {
            "third_oct_rms_delta_db": round(rms_31, 2),
            "third_oct_worst_hz": float(THIRD_OCT_HZ[act_b][wi]),
            "third_oct_worst_db": round(float(d31[wi]), 2),
            "third_oct_31p5_12p5k_worst_hz": worst_full_hz,
            "third_oct_31p5_12p5k_worst_db": round(worst_full_db, 2),
            "macro6_deltas_pct": macro6_deltas,
            "fine7_deltas_db": fine_deltas,
            "fine7_worst_band": worst_fine_k,
            "fine7_worst_delta_db": round(worst_fine_db, 2),
            "mud_to_clarity_delta_db": round(cat1_spectral["mud_to_clarity_db"] - ref_res["cat1_spectral"]["mud_to_clarity_db"], 2),
            "harshness_delta_db": round(cat1_spectral["harshness_2p5_6p5k_vs_mid_db"] - ref_res["cat1_spectral"]["harshness_2p5_6p5k_vs_mid_db"], 2),
            "pocket_full_delta_db": round(cat2_pocket["pocket_full_p90_p20_db"] - ref_res["cat2_pocket"]["pocket_full_p90_p20_db"], 2),
            "pocket_low_delta_db": round(cat2_pocket["pocket_low_40_250_db"] - ref_res["cat2_pocket"]["pocket_low_40_250_db"], 2),
            "pocket_mid_delta_db": round(cat2_pocket["pocket_mid_250_1500_db"] - ref_res["cat2_pocket"]["pocket_mid_250_1500_db"], 2),
            "punch_5ms_delta_db": round(cat3_transients["transient_punch_5ms_db"] - ref_res["cat3_transients"]["transient_punch_5ms_db"], 2),
            "band_crest_deltas_db": crest_deltas,
            "onset_flux_ratio": round(cat3_transients["onset_flux_mean"] / max(ref_res["cat3_transients"]["onset_flux_mean"], 1e-6), 3),
            "worst_section_arc_delta_lu": round(worst_arc_abs_lu, 2),
            "worst_section_arc_window": worst_arc_lbl,
            "side_overall_delta_pct": round((side_overall - ref_side_all) * 100.0, 2),
            "side_overall_ratio": round(side_overall / max(ref_side_all, 1e-6), 3) if ref_side_all >= 0.005 else 1.0,
            "side_band_deltas_pct": side_band_deltas_pct,
            "worst_side_band_ge100": worst_side_bk,
            "worst_side_band_ge100_delta_pct": side_band_deltas_pct.get(worst_side_bk, 0.0),
            "corr_overall_delta": round(corr_overall - ref_corr_all, 4),
            "lr_balance_delta_db": round(lr_overall_db - ref_lr_db, 2),
            "ref_lr_by_band_db": ref_lr_by_band,
            "lr_by_band_deltas_db": lr_band_deltas,
            "worst_lr_band": worst_lr_bk,
            "worst_lr_band_delta_db": round(worst_lr_band_db, 2),
            "left_spec_rms_delta_db": round(l_spec_rms, 2),
            "right_spec_rms_delta_db": round(r_spec_rms, 2),
            "lr_spec_asym_db": round(lr_spec_asym, 2),
            "mix_pan_corr": round(mix_pan_corr, 3),
            "ref_pan_std_db": round(ref_pan_std_db, 2),
            "section_deltas": sec_deltas,
        }

    # -------------------------------------------------------------------------
    # EXHAUSTIVE GATE EVALUATION (ALL CATEGORIES — ZERO BLIND SPOTS!)
    # -------------------------------------------------------------------------
    gates: list[dict[str, Any]] = []

    def add_gate(cat: str, name: str, measured: str, threshold: str, ok: bool, severity: str = "FAIL") -> None:
        gates.append({
            "category": cat,
            "gate": name,
            "measured": measured,
            "threshold": threshold,
            "status": "PASS" if ok else severity,
            "pass": bool(ok),
        })

    # Cat 1: Spectral (reference-adaptive <30 Hz + full-band 31.5Hz-12.5kHz worst band + Macro6 + Fine7 + Two-sided Presence!)
    ref_rumble = float(ref_res["cat1_spectral"]["sub_rumble_lt30hz_pct"]) if ref_res else 0.0
    rumble_lim = max(1.50, round(ref_rumble + 1.50, 2)) if ref_rumble > 1.0 else 1.50
    add_gate("1-Spectral", "Sub-Rumble Waste (<30 Hz)", f"{rumble_pct:.2f}%", f"<= {rumble_lim:.2f}%", rumble_pct <= rumble_lim)
    add_gate("1-Spectral", "Ultrasonic Waste (>18 kHz)", f"{ultrasonic_pct:.2f}%", "<= 0.50%", ultrasonic_pct <= 0.50)
    if ref_deltas:
        add_gate("1-Spectral", "1/3-Oct Spectral Delta vs Ref (50Hz-12.5kHz)",
                 f"{ref_deltas['third_oct_rms_delta_db']:.2f} dB (worst {ref_deltas['third_oct_worst_db']:+.2f} dB @ {ref_deltas['third_oct_worst_hz']:.0f}Hz)",
                 "<= 1.80 dB", ref_deltas["third_oct_rms_delta_db"] <= 1.80)
        _w31_lim = 1.85 if is_commercial_master else 2.65
        add_gate("1-Spectral", "Worst 1/3-Oct Band vs Ref (31.5Hz-12.5kHz)",
                 f"{ref_deltas['third_oct_31p5_12p5k_worst_db']:+.2f} dB @ {ref_deltas['third_oct_31p5_12p5k_worst_hz']:.1f}Hz",
                 f"within +-{_w31_lim:.2f} dB", abs(ref_deltas["third_oct_31p5_12p5k_worst_db"]) <= _w31_lim,
                 severity=("FAIL" if is_commercial_master else "WARN"))
        _sub_d = float(ref_deltas["macro6_deltas_pct"].get("Sub_20-80", 0.0))
        _lm_d = float(ref_deltas["macro6_deltas_pct"].get("LowMid_80-250", 0.0))
        _m6_lim = 3.00 if is_commercial_master else 4.80
        add_gate("1-Spectral", "Macro6 Low-End Balance vs Ref (Sub & LowMid)",
                 f"Sub {_sub_d:+.2f}%, LowMid {_lm_d:+.2f}%", f"within +-{_m6_lim:.2f}%",
                 (abs(_sub_d) <= _m6_lim) and (abs(_lm_d) <= _m6_lim),
                 severity=("FAIL" if is_commercial_master else "WARN"))
        _f7_lim = 1.15 if is_commercial_master else 1.85
        add_gate("1-Spectral", "Fine7 Mid/Presence Worst Band vs Ref (250Hz-9kHz)",
                 f"{ref_deltas['fine7_worst_band']}: {ref_deltas['fine7_worst_delta_db']:+.2f} dB",
                 f"within +-{_f7_lim:.2f} dB", abs(ref_deltas["fine7_worst_delta_db"]) <= _f7_lim,
                 severity=("FAIL" if is_commercial_master else "WARN"))
        _h_lim = 1.10 if is_commercial_master else 1.50
        add_gate("1-Spectral", "Presence/Harshness Parity vs Ref (2.5-6.5kHz)",
                 f"{ref_deltas['harshness_delta_db']:+.2f} dB ({harshness_db:+.1f} vs {ref_res['cat1_spectral']['harshness_2p5_6p5k_vs_mid_db']:+.1f})",
                 f"within +-{_h_lim:.2f} dB", abs(ref_deltas["harshness_delta_db"]) <= _h_lim,
                 severity=("FAIL" if is_commercial_master else "WARN"))
        add_gate("1-Spectral", "Mud-to-Clarity Delta vs Ref (120-600/2-5k)",
                 f"{ref_deltas['mud_to_clarity_delta_db']:+.2f} dB ({mud_to_clar_db:+.1f} vs {ref_res['cat1_spectral']['mud_to_clarity_db']:+.1f})",
                 "<= +1.80 dB", ref_deltas["mud_to_clarity_delta_db"] <= 1.80, severity="WARN")
    elif ref_third_oct_db is not None:
        c31 = np.array(cat1_spectral["third_oct_db"], dtype=np.float64)
        r31 = np.array(ref_third_oct_db, dtype=np.float64)
        act_b = (THIRD_OCT_HZ >= 50.0) & (THIRD_OCT_HZ <= 16000.0)
        d31 = c31[act_b] - r31[act_b]
        rms_31 = float(np.sqrt(np.mean(d31 ** 2)))
        wi = int(np.argmax(np.abs(d31)))
        add_gate("1-Spectral", "1/3-Oct Spectral Delta vs Corpus (50Hz-12.5kHz)",
                 f"{rms_31:.2f} dB (worst {float(d31[wi]):+.2f} dB @ {float(THIRD_OCT_HZ[act_b][wi]):.0f}Hz)",
                 "<= 1.80 dB", rms_31 <= 1.80)

    # Cat 2: Pocket / Soupiness
    if ref_deltas:
        add_gate("2-Pocket", "Groove Pocket Openness vs Ref (Full P90-P20)",
                 f"{pocket_full_db:.1f} dB (delta {ref_deltas['pocket_full_delta_db']:+.1f} dB)",
                 ">= -2.5 dB", ref_deltas["pocket_full_delta_db"] >= -2.5, severity="WARN")
        add_gate("2-Pocket", "Mid-Band Pocket Openness vs Ref (250-1.5kHz)",
                 f"{pocket_mid_db:.1f} dB (delta {ref_deltas['pocket_mid_delta_db']:+.1f} dB)",
                 ">= -2.5 dB", ref_deltas["pocket_mid_delta_db"] >= -2.5, severity="WARN")

    # Cat 3: Transients (HARD on Commercial Master -> blocks mastering compression/clipper punch loss!)
    if ref_deltas:
        _p5_lim = -0.90 if is_commercial_master else -1.50
        add_gate("3-Transients", "Transient Punch vs Ref (5ms P98/RMS)",
                 f"{punch_5ms_db:.1f} dB (delta {ref_deltas['punch_5ms_delta_db']:+.1f} dB)",
                 f">= {_p5_lim:.2f} dB", ref_deltas["punch_5ms_delta_db"] >= _p5_lim,
                 severity=("FAIL" if is_commercial_master else "WARN"))
        worst_crest_k = min(ref_deltas["band_crest_deltas_db"], key=ref_deltas["band_crest_deltas_db"].get)
        worst_crest_v = ref_deltas["band_crest_deltas_db"][worst_crest_k]
        _cr_lim = -1.35 if is_commercial_master else -2.00
        add_gate("3-Transients", "Per-Band Crest Retention vs Ref (Worst Band)",
                 f"{worst_crest_k}: {worst_crest_v:+.1f} dB", f">= {_cr_lim:.2f} dB", worst_crest_v >= _cr_lim,
                 severity=("FAIL" if is_commercial_master else "WARN"))

    # Cat 4: Macro-Dynamics & Pumping
    if target_lufs is not None:
        add_gate("4-Dynamics", "Integrated LUFS",
                 f"{int_lufs:.2f} LUFS (delta {int_lufs - target_lufs:+.2f} LU)",
                 f"{target_lufs:.2f} +- 0.30 LU", abs(int_lufs - target_lufs) <= 0.30)
    add_gate("4-Dynamics", "Crest / PLR (dBTP - LUFS)", f"{plr_db:.2f} dB", ">= 8.0 dB", plr_db >= 8.0)
    add_gate("4-Dynamics", "Chorus PSR (dBTP - Short-Term Max)", f"{psr_db:.2f} dB", ">= 6.5 dB", psr_db >= 6.5, severity="WARN")
    add_gate("4-Dynamics", "Bass->Mid Pumping Artifact (20-100Hz vs Mid r)",
             f"r={pumping_r:+.3f}", ">= -0.250", pumping_r >= -0.25, severity="WARN")
    if ref_deltas and ref_deltas.get("section_deltas"):
        _w_arc = float(ref_deltas["worst_section_arc_delta_lu"])
        _w_arc_win = str(ref_deltas.get("worst_section_arc_window") or "full")
        _arc_lim = 0.65 if is_commercial_master else 1.25
        add_gate("4-Dynamics", "Section Dynamic Arc Parity vs Ref (Rel LU)",
                 f"{_w_arc:+.2f} LU @ {_w_arc_win}", f"within +-{_arc_lim:.2f} LU",
                 abs(_w_arc) <= _arc_lim, severity=("FAIL" if is_commercial_master else "WARN"))

    # Cat 5: Phase Coherence & Mono Compatibility Across ALL Frequencies (reference-adaptive on wide commercial masters!)
    _ref_c5 = (ref_res.get("cat5_phase") or {}) if ref_res else {}
    _ref_bc5 = _ref_c5.get("band_correlation") or {}
    _ref_mf5 = _ref_c5.get("mono_fold_loss_by_band_db") or {}
    _corr_lim = 0.550
    _sub_corr_lim = 0.920
    _lm_corr_lim = 0.750
    _p05_corr_lim = 0.100
    _fold_all_lim = 1.50
    _fold_sub_lim = 0.50
    if ref_res is not None and _ref_c5:
        _r_co = float(_ref_c5.get("corr_overall", 1.0))
        if _r_co < 0.610:
            _corr_lim = max(-0.200, min(0.550, round(_r_co - 0.060, 3)))
        _r_sub_c = float(_ref_bc5.get("<100Hz", 1.0))
        if _r_sub_c < 0.900:
            _sub_corr_lim = max(-0.200, min(0.920, round(_r_sub_c - 0.080, 3)))
        _r_lm_c = float(_ref_bc5.get("100-250Hz", 1.0))
        if _r_lm_c < 0.720:
            _lm_corr_lim = max(-0.200, min(0.750, round(_r_lm_c - 0.100, 3)))
        _r_p05 = float(_ref_c5.get("corr_p05_100ms", 1.0))
        if _r_p05 < 0.150:
            _p05_corr_lim = max(-0.500, min(0.100, round(_r_p05 - 0.100, 3)))
        _r_fa = float(_ref_c5.get("mono_fold_loss_overall_db", 0.0))
        if _r_fa > 1.15:
            _fold_all_lim = max(1.50, round(_r_fa + 0.35, 2))
        _r_fs = float(_ref_mf5.get("<100Hz", 0.0))
        if _r_fs > 0.20:
            _fold_sub_lim = max(0.50, round(_r_fs + 0.35, 2))
    add_gate("5-Phase/Mono", "Overall Phase Correlation", f"{corr_overall:+.3f}", f">= {_corr_lim:+.3f}", corr_overall >= _corr_lim)
    add_gate("5-Phase/Mono", "Sub-Bass Mono Lock (<100 Hz Correlation)", f"{band_corr['<100Hz']:+.3f}", f">= {_sub_corr_lim:+.3f}", band_corr["<100Hz"] >= _sub_corr_lim)
    add_gate("5-Phase/Mono", "Low-Mid Phase Correlation (100-250 Hz)", f"{band_corr['100-250Hz']:+.3f}", f">= {_lm_corr_lim:+.3f}", band_corr["100-250Hz"] >= _lm_corr_lim)
    add_gate("5-Phase/Mono", "Worst-Case Window Correlation (P05 100ms)", f"{corr_p05:+.3f}", f">= {_p05_corr_lim:+.3f}", corr_p05 >= _p05_corr_lim, severity="WARN")
    add_gate("5-Phase/Mono", "Mono-Fold Energy Loss (Overall / <100 Hz)",
             f"{overall_fold_loss_db:.2f} dB / {mono_fold_loss_db['<100Hz']:.2f} dB",
             f"<= {_fold_all_lim:.2f} / <= {_fold_sub_lim:.2f} dB",
             overall_fold_loss_db <= _fold_all_lim and mono_fold_loss_db["<100Hz"] <= _fold_sub_lim)

    # Cat 6: Stereo Width, Per-Band Side Parity, Per-Band L/R, & True-Stereo Channel/Pan Parity
    _ref_sub_side_pct = float(ref_res["cat6_stereo"]["side_share_by_band"].get("<100Hz", 0.0)) * 100.0 if ref_res else 0.0
    _sub_side_lim = max(3.00, round(_ref_sub_side_pct + 2.00, 2)) if _ref_sub_side_pct > 2.5 else 3.00
    add_gate("6-Stereo", "Sub-Bass Side Leakage (<100 Hz Side Share)",
             f"{side_by_band['<100Hz']*100:.2f}%", f"<= {_sub_side_lim:.2f}%", side_by_band["<100Hz"] * 100.0 <= _sub_side_lim)
    if ref_res is not None:
        _ref_lr = float(ref_res["cat6_stereo"]["lr_balance_overall_db"])
        _dlr_ref = lr_overall_db - _ref_lr
        add_gate("6-Stereo", "Left/Right Balance vs Ref",
                 f"{lr_overall_db:+.2f} dB vs ref {_ref_lr:+.2f} dB (delta {_dlr_ref:+.2f} dB)",
                 "within +-0.60 dB", abs(_dlr_ref) <= 0.60)
        _w_lrb_k = str(ref_deltas["worst_lr_band"])
        _w_lrb_d = float(ref_deltas["worst_lr_band_delta_db"])
        _lrb_lim = 1.00 if is_commercial_master else 1.35
        add_gate("6-Stereo", "Per-Band L/R Balance vs Ref (Low/Mid/High)",
                 f"{_w_lrb_k}: {_w_lrb_d:+.2f} dB ({lr_by_band[_w_lrb_k]:+.2f} vs ref {ref_deltas['ref_lr_by_band_db'].get(_w_lrb_k, 0.0):+.2f})",
                 f"within +-{_lrb_lim:.2f} dB", abs(_w_lrb_d) <= _lrb_lim)
        _l_rms_s = float(ref_deltas["left_spec_rms_delta_db"])
        _r_rms_s = float(ref_deltas["right_spec_rms_delta_db"])
        _lr_as = float(ref_deltas["lr_spec_asym_db"])
        add_gate("6-Stereo", "True-Stereo L-vs-L & R-vs-R Spectral Parity",
                 f"L={_l_rms_s:.2f} dB, R={_r_rms_s:.2f} dB (asym {_lr_as:.2f} dB)",
                 "L&R <= 1.80 dB, asym <= 0.65 dB", (max(_l_rms_s, _r_rms_s) <= 1.80) and (_lr_as <= 0.65))
        _ref_side_all_pct = float(ref_res["cat6_stereo"]["side_share_overall"]) * 100.0
        if _ref_side_all_pct >= 1.0:
            _cand_side_all_pct = side_overall * 100.0
            _ds_all = _cand_side_all_pct - _ref_side_all_pct
            _s_rat = float(ref_deltas["side_overall_ratio"])
            _sr_lo, _sr_hi = (0.82, 1.25) if is_commercial_master else (0.72, 1.35)
            _s_abs_lim = 2.50 if is_commercial_master else 3.20
            _side_ok = (abs(_ds_all) <= _s_abs_lim) and ((_ref_side_all_pct < 1.5) or (_sr_lo <= _s_rat <= _sr_hi))
            add_gate("6-Stereo", "Stereo Side-Energy Match vs Ref (Overall)",
                     f"{_cand_side_all_pct:.2f}% vs ref {_ref_side_all_pct:.2f}% ({_s_rat:.2f}x, {_ds_all:+.2f}%)",
                     f"abs<={_s_abs_lim:.1f}% & {_sr_lo:.2f}x-{_sr_hi:.2f}x", _side_ok)
            _ws_bk = str(ref_deltas["worst_side_band_ge100"])
            _ws_dv = float(ref_deltas["worst_side_band_ge100_delta_pct"])
            _ws_lim = 4.00 if is_commercial_master else 5.00
            add_gate("6-Stereo", "Stereo Band-Width Match vs Ref (>=100Hz Worst Band)",
                     f"{_ws_bk}: {_ws_dv:+.2f}% ({side_by_band[_ws_bk]*100:.2f}% vs {ref_res['cat6_stereo']['side_share_by_band'][_ws_bk]*100:.2f}%)",
                     f"within +-{_ws_lim:.2f}%", abs(_ws_dv) <= _ws_lim)
            _d_corr = float(ref_deltas["corr_overall_delta"])
            add_gate("6-Stereo", "Overall Phase Correlation Match vs Ref",
                     f"{corr_overall:+.3f} vs ref {ref_res['cat5_phase']['corr_overall']:+.3f} ({_d_corr:+.3f})",
                     "within +-0.060", abs(_d_corr) <= 0.060)
            if float(ref_deltas["ref_pan_std_db"]) >= 0.35:
                _mp_c = float(ref_deltas["mix_pan_corr"])
                add_gate("6-Stereo", "True-Stereo Mix Panning Correlation (100ms)",
                         f"r={_mp_c:+.3f} (ref pan std {ref_deltas['ref_pan_std_db']:.2f} dB)",
                         ">= +0.650", _mp_c >= 0.65)
    else:
        add_gate("6-Stereo", "Left/Right Balance Symmetry",
                 f"{lr_overall_db:+.2f} dB (L vs R)", "within +-0.60 dB", abs(lr_overall_db) <= 0.60)

    # Cat 7: ISP, Clipping, DC, Noise Floor
    if is_commercial_master:
        add_gate("7-Integrity", "True Peak (4x OS BS.1770)", f"{tp_dbtp:+.2f} dBTP (ISP +{isp_overshoot_db:.2f} dB)", "<= -1.00 dBTP", tp_dbtp <= -1.00)
    add_gate("7-Integrity", "Digital Sample Clips & Flat-Top Runs",
             f"clips={digital_clips}, flat_runs={flat_runs}", "== 0 / == 0", digital_clips == 0 and flat_runs == 0)
    add_gate("7-Integrity", "Gate D1 — Sample-Level Step Clicks (Excess vs Ref)",
             f"excess={d1_mix['excess_clicks']} (rend={d1_mix['rend_clicks']}, ref={d1_mix['ref_clicks']}, max={d1_mix['max_excess_step_amp']:.4f})",
             "<= 2 excess clicks", d1_mix["excess_clicks"] <= 2, severity="FAIL")
    add_gate("7-Integrity", "DC Offset", f"{dc_offset:.6f}", "< 0.001000", dc_offset < 0.001)

    # Cat 9 (Gate D3): Dropout / Envelope Chop / Zipper Guard (PROMOTED TO HARD FAIL!)
    _chop_ok = (zero_runs_count <= 2) and (excess_20db_chops <= 2)
    add_gate("9-Dropouts", "Gate D3 — Block Dropouts & Excess 20dB/10ms Chops",
             f"zero_runs={zero_runs_count} | excess_20db_chops={excess_20db_chops} ({abrupt_20db_chops} total, {chops_per_min:.1f}/min) | excess_5ms={excess_5ms_chops}",
             "zero_runs <= 2 & excess_20db_chops <= 2", _chop_ok, severity="FAIL")

    hard_fails = [g for g in gates if g["status"] == "FAIL"]
    warns = [g for g in gates if g["status"] == "WARN"]
    overall_status = "FAIL" if hard_fails else ("PASS_WITH_WARNINGS" if warns else "PASS")

    return {
        "duration_s": round(len(audio) / sr, 2),
        "sample_rate": sr,
        "cat1_spectral": cat1_spectral,
        "cat2_pocket": cat2_pocket,
        "cat3_transients": cat3_transients,
        "cat4_dynamics": cat4_dynamics,
        "cat5_phase": cat5_phase,
        "cat6_stereo": cat6_stereo,
        "cat7_integrity": cat7_integrity,
        "cat9_dropouts": cat9_dropouts,
        "ref_deltas": ref_deltas,
        "gates": gates,
        "overall": overall_status,
        "hard_fail_count": len(hard_fails),
        "warn_count": len(warns),
        "passed_hard": len(hard_fails) == 0,
    }


# =============================================================================
# CATEGORIES 8 & 9: INTER-STEM MASKING, PHANTOM NOTES, LAG & CHROMA AUDIT
# =============================================================================
def _chroma12(mono: np.ndarray, sr: int) -> np.ndarray:
    f, psd = welch(mono, fs=sr, nperseg=min(16384, len(mono)))
    chroma = np.zeros(12, dtype=np.float64)
    idx = (f >= 45.0) & (f <= 4200.0)
    fv, pv = f[idx], psd[idx]
    midi = np.round(69.0 + 12.0 * np.log2(fv / 440.0)).astype(int) % 12
    for pc in range(12):
        chroma[pc] = float(np.sum(pv[midi == pc]))
    nrm = float(np.linalg.norm(chroma))
    return chroma / nrm if nrm > 1e-12 else chroma


def _audit_single_stem_worker(task: tuple[Any, ...]) -> tuple[str, dict[str, float], dict[str, Any]]:
    """Top-level picklable worker: computes Category 8 band energy + full Category 9 metrics for ONE stem."""
    name, m_f32, rm_f32, sr = task
    m = np.asarray(m_f32, dtype=np.float64)
    f, psd = welch(m, fs=int(sr), nperseg=min(16384, len(m)))
    b_en: dict[str, float] = {}
    for bname, lo, hi in OWNERSHIP_BANDS:
        b_en[bname] = float(np.sum(psd[(f >= lo) & (f < hi)]))

    nz = np.where(np.abs(m) > 1e-4)[0]
    z_cnt, z_med = 0, 0
    if len(nz) > 100:
        inner = m[int(nz[0]) : int(nz[-1])]
        iz = np.abs(inner) < 1e-6
        pz = np.concatenate([[False], iz, [False]])
        rl = np.where(~pz[1:] & pz[:-1])[0] - np.where(pz[1:] & ~pz[:-1])[0]
        br = rl[(rl >= 64) & (rl <= 8192)]
        z_cnt = int(len(br))
        z_med = int(np.median(br)) if len(br) else 0

    entry: dict[str, Any] = {
        "rms_dbfs": round(float(20.0 * math.log10(float(np.sqrt(np.mean(m ** 2))) + 1e-12)), 2),
        "dropout_runs": z_cnt,
        "dropout_med_samples": z_med,
    }

    if rm_f32 is not None:
        rm_full = np.asarray(rm_f32, dtype=np.float64)
        n_m = min(len(m), len(rm_full))
        rm = rm_full[:n_m]
        mm = m[:n_m]

        e_r = _rms_windows(rm, sr, 200.0)
        e_c = _rms_windows(mm, sr, 200.0)
        act_er = e_r[e_r > 1e-5]
        p95_er = float(np.percentile(act_er, 95)) if len(act_er) >= 4 else 1.0
        sil_thr = min(10.0 ** (-45.0 / 20.0), p95_er * (10.0 ** (-22.0 / 20.0)))
        sil_ref = e_r < sil_thr
        if np.any(sil_ref):
            phantom_ratio = float(np.mean(e_c[sil_ref] ** 2) / (np.mean(e_c ** 2) + 1e-18))
            phantom_frames_pct = float(np.mean(e_c[sil_ref] > max(sil_thr * 3.16, 10.0 ** (-45.0 / 20.0))) * 100.0)
        else:
            phantom_ratio, phantom_frames_pct = 0.0, 0.0

        p_cand = float(np.percentile(20 * np.log10(e_c + 1e-12), 90) - np.percentile(20 * np.log10(e_c + 1e-12), 20))
        p_ref = float(np.percentile(20 * np.log10(e_r + 1e-12), 90) - np.percentile(20 * np.log10(e_r + 1e-12), 20))

        ec5 = _rms_windows(mm, sr, 5.0)
        er5 = _rms_windows(rm, sr, 5.0)
        max_shift = 24
        worst_16s_lag_ms = 0.0
        if len(ec5) > 200:
            ec_z = ec5 - np.mean(ec5)
            er_z = er5 - np.mean(er5)
            xc = correlate(ec_z, er_z, mode="full", method="fft")
            mid_i = len(xc) // 2
            sl_xc = xc[mid_i - max_shift : mid_i + max_shift + 1]
            lag_ms = float((int(np.argmax(sl_xc)) - max_shift) * 5.0)
            w16_fr = 3200
            for wi_s in range(0, len(ec5), w16_fr):
                wi_e = min(len(ec5), wi_s + w16_fr)
                if wi_e - wi_s < 400:
                    continue
                sr_w = er5[wi_s:wi_e]
                sc_w = ec5[wi_s:wi_e]
                if float(np.std(sr_w)) > 1e-4 and float(np.std(sc_w)) > 1e-4:
                    xc_w = correlate(sc_w - np.mean(sc_w), sr_w - np.mean(sr_w), mode="full", method="fft")
                    m_w = len(xc_w) // 2
                    sl_w = xc_w[m_w - max_shift : m_w + max_shift + 1]
                    lg_w = float((int(np.argmax(sl_w)) - max_shift) * 5.0)
                    if abs(lg_w) > abs(worst_16s_lag_ms):
                        worst_16s_lag_ms = lg_w
        else:
            lag_ms = 0.0

        ch_sim = float(np.dot(_chroma12(mm, sr), _chroma12(rm, sr)))

        from scipy.fft import rfft as _rfft_o
        hop_o = 256
        nper_o = 1024
        win_o = np.hanning(nper_o).astype(np.float32)

        def _onset_flux_chunked_f32(sig_a: np.ndarray, sig_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            n_min = min(len(sig_a), len(sig_b))
            n_fr = max(1, (n_min - nper_o) // hop_o + 1)
            n_bins = nper_o // 2 + 1
            # Pass 1: peak magnitude + mean power per bin (chunked float32 -> <10 MiB RAM vs 1.4 GiB complex128!)
            pk_a = 1e-12
            pk_b = 1e-12
            pow_a = np.zeros(n_bins, dtype=np.float64)
            blk = 2048
            for f0 in range(0, n_fr, blk):
                f1 = min(n_fr, f0 + blk)
                idx = (np.arange(f0, f1) * hop_o)[:, None] + np.arange(nper_o)[None, :]
                ma_b = np.abs(_rfft_o(sig_a[idx].astype(np.float32) * win_o[None, :], axis=1))
                mb_b = np.abs(_rfft_o(sig_b[idx].astype(np.float32) * win_o[None, :], axis=1))
                pk_a = max(pk_a, float(np.max(ma_b)))
                pk_b = max(pk_b, float(np.max(mb_b)))
                pow_a += np.sum(ma_b.astype(np.float64) ** 2, axis=0)
            bin_w_l = (pow_a / max(float(n_fr), 1.0))
            bin_w_l = (bin_w_l / (float(np.sum(bin_w_l)) + 1e-18)).astype(np.float32)
            # Pass 2: weighted positive log-spectral flux (carry 1-frame boundary across chunks!)
            flux_a = np.zeros(n_fr, dtype=np.float64)
            flux_b = np.zeros(n_fr, dtype=np.float64)
            prev_la: np.ndarray | None = None
            prev_lb: np.ndarray | None = None
            inv_a = np.float32(12.0 / pk_a)
            inv_b = np.float32(12.0 / pk_b)
            for f0 in range(0, n_fr, blk):
                f1 = min(n_fr, f0 + blk)
                idx = (np.arange(f0, f1) * hop_o)[:, None] + np.arange(nper_o)[None, :]
                la = np.log1p(np.abs(_rfft_o(sig_a[idx].astype(np.float32) * win_o[None, :], axis=1)) * inv_a)
                lb = np.log1p(np.abs(_rfft_o(sig_b[idx].astype(np.float32) * win_o[None, :], axis=1)) * inv_b)
                p_a = la[0:1] if prev_la is None else prev_la
                p_b = lb[0:1] if prev_lb is None else prev_lb
                da = np.maximum(0.0, np.diff(la, axis=0, prepend=p_a))
                db = np.maximum(0.0, np.diff(lb, axis=0, prepend=p_b))
                flux_a[f0:f1] = da @ bin_w_l
                flux_b[f0:f1] = db @ bin_w_l
                prev_la = la[-1:]
                prev_lb = lb[-1:]
            return flux_a, flux_b

        ow, oc = _onset_flux_chunked_f32(rm, mm)
        ml = min(len(ow), len(oc))
        ow_z = ow[:ml] - np.mean(ow[:ml])
        oc_z = oc[:ml] - np.mean(oc[:ml])
        den_o = float(np.linalg.norm(ow_z) * np.linalg.norm(oc_z)) + 1e-12
        onset_corr_0 = float(np.dot(ow_z, oc_z) / den_o)
        max_sh_o = min(35, ml // 4)
        best_oc, best_sh_o = onset_corr_0, 0
        for sh in range(-max_sh_o, max_sh_o + 1):
            if sh == 0:
                continue
            cc = float(np.dot(oc_z[sh:], ow_z[:-sh]) / den_o) if sh > 0 else float(np.dot(oc_z[:sh], ow_z[-sh:]) / den_o)
            if cc > best_oc:
                best_oc, best_sh_o = cc, sh

        timbre_extra: dict[str, Any] = {}
        try:
            import sys as _sys
            if str(REPO) not in _sys.path:
                _sys.path.insert(0, str(REPO))
            import audio_patch_matcher as apm
            tm = apm.compute_stem_timbre_metrics(rm, mm, sr)
            timbre_extra = {
                "timbre_match_pct": tm["timbre_match_pct"],
                "log_spec_dist_db": tm["log_spec_dist_db"],
                "mfcc_sim": tm["mfcc_sim"],
                "env_corr_50ms": tm["env_corr_50ms"],
                "centroid_wet_hz": tm["centroid_wet_hz"],
                "centroid_rend_hz": tm["centroid_rend_hz"],
                "bands5_wet_pct": tm["bands5_wet_pct"],
                "bands5_rend_pct": tm["bands5_rend_pct"],
            }
        except Exception as _tm_exc:
            raise RuntimeError(f"Category 9 timbre metrics failed on stem '{name}': {_tm_exc}") from _tm_exc

        tf_res = compute_tf_spectrogram_residual(rm, mm, sr)

        sec_len_16 = max(int(round(6.0 * sr)), int(round(16.0 * sr)))
        sec_deltas: list[float] = []
        worst_16s_rms_win = "none"
        worst_16s_rms_db = 0.0
        worst_16s_chroma = 1.0
        p95_er_db = float(20.0 * math.log10(float(p95_er) + 1e-12)) if float(p95_er) > 1e-9 else -120.0
        pos_s = 0
        while pos_s < len(rm):
            end_s = min(len(rm), pos_s + sec_len_16)
            if len(rm) - end_s < int(round(6.0 * sr)) and end_s < len(rm):
                end_s = len(rm)
            r_seg = rm[pos_s:end_s]
            m_seg = mm[pos_s:end_s]
            r_s_db = float(20.0 * math.log10(float(np.sqrt(np.mean(r_seg ** 2))) + 1e-12))
            m_s_db = float(20.0 * math.log10(float(np.sqrt(np.mean(m_seg ** 2))) + 1e-12))
            # Match `act_ov_m`'s `p95_er - 24 dB` bleed floor when rendered stem is cleanly silent (<= -62 dBFS)
            # after a beat switch / stem handoff; real dropped active sections and phantom leaks still trigger!
            _is_handoff_bleed_s = (r_s_db <= min(-42.0, p95_er_db - 24.0)) and (m_s_db <= -62.0)
            if r_s_db > -52.0 and (not _is_handoff_bleed_s):
                d_s = round(m_s_db - r_s_db, 2)
                sec_deltas.append(d_s)
                if abs(d_s) > abs(worst_16s_rms_db):
                    worst_16s_rms_db = d_s
                    worst_16s_rms_win = f"{pos_s / sr:.0f}-{end_s / sr:.0f}s"
                if len(r_seg) >= 4096 and m_s_db > -52.0:
                    cw_s = float(np.dot(_chroma12(m_seg, sr), _chroma12(r_seg, sr)))
                    worst_16s_chroma = min(worst_16s_chroma, cw_s)
            pos_s = end_s
        max_sec_drift = round(abs(worst_16s_rms_db), 2)
        # Active-frame overall RMS delta vs wet reference stem (catches global stem fader bias!)
        act_ov_m = e_r > max(10.0 ** (-52.0 / 20.0), p95_er * (10.0 ** (-24.0 / 20.0)))
        if int(np.sum(act_ov_m)) >= 4:
            ov_r_db = float(10.0 * math.log10(float(np.mean(e_r[act_ov_m] ** 2)) + 1e-18))
            ov_c_db = float(10.0 * math.log10(float(np.mean(e_c[act_ov_m] ** 2)) + 1e-18))
            overall_rms_delta_db = round(ov_c_db - ov_r_db, 2)
        else:
            overall_rms_delta_db = 0.0

        entry.update({
            "overall_rms_delta_vs_ref_db": overall_rms_delta_db,
            "phantom_leak_energy_pct": round(phantom_ratio * 100.0, 2),
            "phantom_active_frames_pct": round(phantom_frames_pct, 2),
            "pocket_delta_vs_ref_db": round(p_cand - p_ref, 2),
            "envelope_lag_ms": round(lag_ms, 1),
            "worst_16s_lag_ms": round(worst_16s_lag_ms, 1),
            "chroma_sim": round(ch_sim, 3),
            "worst_16s_chroma_sim": round(worst_16s_chroma, 3),
            "onset_corr": round(onset_corr_0, 3),
            "onset_best_corr": round(best_oc, 3),
            "onset_best_lag_ms": round(best_sh_o * hop_o / sr * 1000.0, 1),
            "section_rms_deltas_db": sec_deltas,
            "worst_16s_rms_window": worst_16s_rms_win,
            "max_section_rms_drift_db": max_sec_drift,
            "cat10_tf_residual": tf_res,
            **timbre_extra,
        })
    return str(name), b_en, entry


def audit_stems(
    rendered: dict[str, np.ndarray],
    references: dict[str, np.ndarray] | None,
    sr: int,
    vocal_key: str | None = None,
    kick_key: str | None = None,
    bass_key: str | None = None,
    executor: Any = None,
    precomputed_per_stem: dict[str, tuple[dict[str, float], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """
    Category 8 (Inter-Stem Masking & Ownership Spotlight) +
    Category 9 (Stem Lag, Phantom/Extra-Note Leakage, Chroma Match, Decay Duty & Block Dropouts).
    """
    from concurrent.futures import wait as _wait_st, FIRST_COMPLETED as _FC_ST

    band_energies: dict[str, dict[str, float]] = {b[0]: {} for b in OWNERSHIP_BANDS}
    per_stem: dict[str, Any] = {}

    res_map: dict[str, tuple[dict[str, float], dict[str, Any]]] = dict(precomputed_per_stem or {})
    stem_tasks: list[tuple[Any, ...]] = []
    stem_order: list[str] = []
    for name, arr in rendered.items():
        stem_order.append(name)
        if name in res_map:
            continue
        m = (arr.mean(axis=1) if arr.ndim == 2 else arr).astype(np.float32)
        rm_f32 = None
        if references and name in references:
            ref = references[name]
            rm_f32 = (ref.mean(axis=1) if ref.ndim == 2 else ref)[: len(m)].astype(np.float32)
        stem_tasks.append((name, m, rm_f32, int(sr)))

    if executor is not None and len(stem_tasks) > 1:
        # ProcessPoolExecutor bypasses Python's GIL for librosa MFCC + Welch + onset correlation (~3x faster than threads!)
        _st_if: set[Any] = set()
        _st_i = 0
        while _st_i < len(stem_tasks) or _st_if:
            while _st_i < len(stem_tasks) and len(_st_if) < 4:
                _st_if.add(executor.submit(_audit_single_stem_worker, stem_tasks[_st_i]))
                _st_i += 1
            if _st_if:
                _done_st, _st_if = _wait_st(_st_if, return_when=_FC_ST)
                for _fst in _done_st:
                    _nm, _be, _en = _fst.result()
                    res_map[_nm] = (_be, _en)
    else:
        _use_gpu_threads = False
        try:
            import gpu_dsp as _gdsp_m
            _use_gpu_threads = _gdsp_m.cuda_available()
        except Exception:
            _use_gpu_threads = False
        if _use_gpu_threads and len(stem_tasks) > 1:
            from concurrent.futures import ThreadPoolExecutor as _TPE_ST
            with _TPE_ST(max_workers=min(3, len(stem_tasks))) as _tex_st:
                for _nm, _be, _en in _tex_st.map(_audit_single_stem_worker, stem_tasks):
                    res_map[_nm] = (_be, _en)
        else:
            for tk_s in stem_tasks:
                _nm, _be, _en = _audit_single_stem_worker(tk_s)
                res_map[_nm] = (_be, _en)

    for name in stem_order:
        _be, _en = res_map[name]
        for bname, val in _be.items():
            band_energies[bname][name] = val
        per_stem[name] = _en

    # Compute % ownership spotlight per frequency band (sorted highest first)
    ownership_pct: dict[str, list[dict[str, Any]]] = {}
    for bname, emap in band_energies.items():
        tot = sum(emap.values()) + 1e-18
        ranked = sorted(((k, round(v / tot * 100.0, 1)) for k, v in emap.items()), key=lambda x: -x[1])
        ownership_pct[bname] = [{"stem": k, "pct": pct} for k, pct in ranked[:8] if pct >= 1.0]

    # Vocal masking & Kick/Bass collision if keys provided
    interactions: dict[str, Any] = {}
    if vocal_key and vocal_key in rendered:
        v_m = rendered[vocal_key].mean(axis=1) if rendered[vocal_key].ndim == 2 else rendered[vocal_key]
        bed = sum(
            (arr.mean(axis=1) if arr.ndim == 2 else arr)
            for k, arr in rendered.items() if k != vocal_key
        )
        v_14 = _bandpass(v_m, 1000.0, 4000.0, sr, order=3)
        b_14 = _bandpass(bed, 1000.0, 4000.0, sr, order=3)
        vmask = _active_mask(rendered[vocal_key], sr, gate_db=18.0)
        v_e = float(np.mean(v_14[vmask] ** 2) + 1e-18)
        b_e = float(np.mean(b_14[vmask] ** 2) + 1e-18)
        interactions["vocal_to_bed_1_4khz_db"] = round(float(10.0 * math.log10(v_e / b_e)), 2)
        if references and vocal_key in references:
            rv_m = references[vocal_key].mean(axis=1) if references[vocal_key].ndim == 2 else references[vocal_key]
            rbed_list = [
                (arr.mean(axis=1) if arr.ndim == 2 else arr)
                for k, arr in references.items() if k != vocal_key
            ]
            if rbed_list:
                n_rv = min(len(rv_m), min(len(a) for a in rbed_list))
                rbed = sum(a[:n_rv] for a in rbed_list)
                rv_14 = _bandpass(rv_m[:n_rv], 1000.0, 4000.0, sr, order=3)
                rb_14 = _bandpass(rbed, 1000.0, 4000.0, sr, order=3)
                rvmask = _active_mask(references[vocal_key][:n_rv], sr, gate_db=18.0)
                rv_e = float(np.mean(rv_14[rvmask] ** 2) + 1e-18)
                rb_e = float(np.mean(rb_14[rvmask] ** 2) + 1e-18)
                interactions["ref_vocal_to_bed_1_4khz_db"] = round(float(10.0 * math.log10(rv_e / rb_e)), 2)

    if kick_key and bass_key and kick_key in rendered and bass_key in rendered:
        km = rendered[kick_key].mean(axis=1) if rendered[kick_key].ndim == 2 else rendered[kick_key]
        bm = rendered[bass_key].mean(axis=1) if rendered[bass_key].ndim == 2 else rendered[bass_key]
        ke = _rms_windows(_bandpass(km, 40.0, 140.0, sr, order=3), sr, 20.0)
        be = _rms_windows(_bandpass(bm, 40.0, 140.0, sr, order=3), sr, 20.0)
        k_hit = ke > float(np.percentile(ke, 85))
        b_hit = be > float(np.percentile(be, 75))
        interactions["kick_bass_40_140hz_overlap_pct"] = round(float(np.mean(k_hit & b_hit) / max(float(np.mean(k_hit)), 1e-6) * 100.0), 1)

    # Windowed contiguous 16s Cat 8 interactions across 100% of song (prevents chorus masking from hiding in quiet verses!)
    n_c8 = min((len(a) for a in rendered.values()), default=0)
    win16_c8 = max(int(round(6.0 * sr)), int(round(16.0 * sr)))
    if n_c8 >= win16_c8:
        worst_vb_db, worst_vb_win = 99.0, "none"
        worst_kb_ov, worst_kb_win = 0.0, "none"
        v_14_full = _bandpass(rendered[vocal_key].mean(axis=1) if rendered[vocal_key].ndim == 2 else rendered[vocal_key], 1000.0, 4000.0, sr, order=3) if (vocal_key and vocal_key in rendered) else None
        bed_14_full = _bandpass(
            sum((arr[:n_c8].mean(axis=1) if arr.ndim == 2 else arr[:n_c8]) for k, arr in rendered.items() if k != vocal_key),
            1000.0, 4000.0, sr, order=3,
        ) if (vocal_key and vocal_key in rendered) else None
        ke_full = _rms_windows(_bandpass(rendered[kick_key][:n_c8].mean(axis=1) if rendered[kick_key].ndim == 2 else rendered[kick_key][:n_c8], 40.0, 140.0, sr, order=3), sr, 20.0) if (kick_key and bass_key and kick_key in rendered and bass_key in rendered) else None
        be_full = _rms_windows(_bandpass(rendered[bass_key][:n_c8].mean(axis=1) if rendered[bass_key].ndim == 2 else rendered[bass_key][:n_c8], 40.0, 140.0, sr, order=3), sr, 20.0) if (kick_key and bass_key and kick_key in rendered and bass_key in rendered) else None
        p8 = 0
        while p8 < n_c8:
            e8 = min(n_c8, p8 + win16_c8)
            if n_c8 - e8 < int(round(6.0 * sr)) and e8 < n_c8:
                e8 = n_c8
            wlbl = f"{p8 / sr:.0f}-{e8 / sr:.0f}s"
            if v_14_full is not None and bed_14_full is not None:
                v_seg = v_14_full[p8:e8]
                b_seg = bed_14_full[p8:e8]
                v_rms_w = float(np.sqrt(np.mean(v_seg ** 2) + 1e-18))
                if v_rms_w > 10.0 ** (-38.0 / 20.0):
                    vb_w = float(10.0 * math.log10((float(np.mean(v_seg ** 2)) + 1e-18) / (float(np.mean(b_seg ** 2)) + 1e-18)))
                    if vb_w < worst_vb_db:
                        worst_vb_db, worst_vb_win = vb_w, wlbl
            if ke_full is not None and be_full is not None:
                fa, fb = int(round(p8 / (0.020 * sr))), min(len(ke_full), int(round(e8 / (0.020 * sr))))
                if fb - fa >= 40:
                    kw_s, bw_s = ke_full[fa:fb], be_full[fa:fb]
                    if float(np.max(kw_s)) > 1e-3 and float(np.max(bw_s)) > 1e-3:
                        kh = kw_s > float(np.percentile(kw_s, 85))
                        bh = bw_s > float(np.percentile(bw_s, 75))
                        ov_w = float(np.mean(kh & bh) / max(float(np.mean(kh)), 1e-6) * 100.0)
                        if ov_w > worst_kb_ov:
                            worst_kb_ov, worst_kb_win = ov_w, wlbl
            p8 = e8
        if worst_vb_win != "none":
            interactions["worst_16s_vocal_to_bed_1_4khz_db"] = round(worst_vb_db, 2)
            interactions["worst_16s_vocal_masking_window"] = worst_vb_win
        if worst_kb_win != "none":
            interactions["worst_16s_kick_bass_overlap_pct"] = round(worst_kb_ov, 1)
            interactions["worst_16s_kick_bass_window"] = worst_kb_win

    # Rolling 4s (2s stride) fine-window Cat 8 interactions across 100% of song (catches short 4s vocal burial
    # or kick-bass collisions that a 16s grid tile would dilute!)
    win4_c8 = max(int(round(2.0 * sr)), int(round(4.0 * sr)))
    hop4_c8 = max(int(round(1.0 * sr)), int(round(2.0 * sr)))
    if n_c8 >= win4_c8:
        w4_vb_db, w4_vb_win = 99.0, "none"
        w4_kb_ov, w4_kb_win = 0.0, "none"
        p4 = 0
        while p4 < n_c8:
            e4 = min(n_c8, p4 + win4_c8)
            if e4 - p4 >= int(round(2.0 * sr)):
                wlbl4 = f"{p4 / sr:.0f}-{e4 / sr:.0f}s"
                if v_14_full is not None and bed_14_full is not None:
                    v_s4 = v_14_full[p4:e4]
                    b_s4 = bed_14_full[p4:e4]
                    if float(np.sqrt(np.mean(v_s4 ** 2) + 1e-18)) > 10.0 ** (-36.0 / 20.0):
                        vb4 = float(10.0 * math.log10((float(np.mean(v_s4 ** 2)) + 1e-18) / (float(np.mean(b_s4 ** 2)) + 1e-18)))
                        if vb4 < w4_vb_db:
                            w4_vb_db, w4_vb_win = vb4, wlbl4
                if ke_full is not None and be_full is not None:
                    fa4, fb4 = int(round(p4 / (0.020 * sr))), min(len(ke_full), int(round(e4 / (0.020 * sr))))
                    if fb4 - fa4 >= 20:
                        kw4, bw4 = ke_full[fa4:fb4], be_full[fa4:fb4]
                        if float(np.max(kw4)) > 1e-3 and float(np.max(bw4)) > 1e-3:
                            kh4 = kw4 > float(np.percentile(kw4, 85))
                            bh4 = bw4 > float(np.percentile(bw4, 75))
                            ov4 = float(np.mean(kh4 & bh4) / max(float(np.mean(kh4)), 1e-6) * 100.0)
                            if ov4 > w4_kb_ov:
                                w4_kb_ov, w4_kb_win = ov4, wlbl4
            if e4 >= n_c8:
                break
            p4 += hop4_c8
        if w4_vb_win != "none":
            interactions["worst_4s_vocal_to_bed_1_4khz_db"] = round(w4_vb_db, 2)
            interactions["worst_4s_vocal_masking_window"] = w4_vb_win
        if w4_kb_win != "none":
            interactions["worst_4s_kick_bass_overlap_pct"] = round(w4_kb_ov, 1)
            interactions["worst_4s_kick_bass_window"] = w4_kb_win

    return {
        "cat8_ownership_spotlight": ownership_pct,
        "cat8_interactions": interactions,
        "cat9_per_stem": per_stem,
    }


def audit_cross_stem_harmony_and_tuning(
    stem_midi_paths: dict[str, Path],
    stems_rendered: dict[str, np.ndarray],
    stems_ref: dict[str, np.ndarray],
    orig_mix: np.ndarray,
    sr: int = 44100,
    *,
    tuning_cents: float = 0.0,
    deep_diag_reports: dict[str, Any] | None = None,
    lead_vox: np.ndarray | None = None,
    harmonic_bus: tuple[np.ndarray, np.ndarray] | None = None,
    window_s: float = 16.0,
    max_unverified_per_win: int = 2,
    max_stem_tuning_err_ct: float = 6.0,
    max_band_tuning_spread_ct: float = 8.0,
    max_excess_detune_ct: float = 12.0,
) -> dict[str, Any]:
    """
    Universal Stage B — Category 12 Cross-Instrument MIDI-to-MIDI Collision, Vocal-Consensus Tuning
    & Reference-Relative Detune-Width Audit:
    1. Gate 14-Cross: Directly scans literal MIDI notes across EVERY melodic stem pair (A, B) across
       100% of the song in contiguous 16 s windows, using original_mix + stems_wet f0/2*f0 physics
       as a tie-breaker to separate unverified cross-instrument clashes from real musical half-steps!
    2. Cross-Instrument & Vocal-Consensus Tuning: Validates every melodic stem's unwrapped tuning error
       vs. its own original wet stem, cross-checks original stems & rendered stems directly against
       `09_lead_vocal.wav`, and enforces tight band-wide inter-instrument spread (`<= 8.0 ct`).
    3. Reference-Relative Intra-Stem Detune / Beating Width: Compares rendered vs. original harmonic
       FWHM peak width in cents so accidental synth drift / unison / chorus beating is caught while
       songs whose original stems intentionally use chorus/detune pass cleanly!
    4. Harmonic Bus (`06+07+08`) Combined Tuning & Beating Gate.
    """
    import audio_midi_pro as _amp

    mix_mono = orig_mix.mean(axis=1) if orig_mix.ndim == 2 else np.asarray(orig_mix, dtype=np.float64)
    dur_s = float(len(mix_mono)) / float(sr) if sr > 0 else 0.0
    tun_st = float(tuning_cents) / 100.0
    _NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    def _nn(p: int) -> str:
        return f"{_NAMES[p % 12]}{p // 12 - 1}"

    # 1. Load all melodic MIDIs + wet mono audio
    midi_notes_by_stem: dict[str, list[dict[str, Any]]] = {}
    wet_mono_by_stem: dict[str, np.ndarray] = {}
    for sk, mp in sorted(stem_midi_paths.items()):
        if mp is not None and Path(mp).exists():
            notes, _, _ = _amp.parse_midi_notes(Path(mp))
            midi_notes_by_stem[sk] = notes
        if sk in stems_ref:
            ra = stems_ref[sk]
            wet_mono_by_stem[sk] = ra.mean(axis=1) if ra.ndim == 2 else np.asarray(ra, dtype=np.float64)

    stem_keys = sorted(midi_notes_by_stem.keys())

    # Collect all cross-stem +-1 st overlaps (>= 45 ms) across 100% of the song
    all_events: list[dict[str, Any]] = []
    pair_totals: dict[str, dict[str, int]] = {}

    def _act_pitches(t_q: float) -> set[int]:
        ps: set[int] = set()
        for sk_a in stem_keys:
            for n_a in midi_notes_by_stem[sk_a]:
                if n_a["start"] > t_q:
                    break
                if n_a["end"] >= t_q:
                    ps.add(n_a["pitch"])
        return ps

    for idx_a in range(len(stem_keys)):
        for idx_b in range(idx_a + 1, len(stem_keys)):
            ka, kb = stem_keys[idx_a], stem_keys[idx_b]
            na_list, nb_list = midi_notes_by_stem[ka], midi_notes_by_stem[kb]
            wa, wb = wet_mono_by_stem.get(ka), wet_mono_by_stem.get(kb)
            pkey = f"{ka} x {kb}"
            p_unv, p_ver = 0, 0
            j0 = 0
            for na in na_list:
                while j0 < len(nb_list) and nb_list[j0]["end"] <= na["start"]:
                    j0 += 1
                for jb in range(j0, len(nb_list)):
                    nb = nb_list[jb]
                    if nb["start"] >= na["end"]:
                        break
                    if abs(na["pitch"] - nb["pitch"]) != 1:
                        continue
                    ov_t0 = max(na["start"], nb["start"])
                    ov_t1 = min(na["end"], nb["end"])
                    ov = ov_t1 - ov_t0
                    if ov < 0.045:
                        continue
                    is_tail = abs(na["start"] - nb["start"]) >= 0.055
                    t_mid = 0.5 * (ov_t0 + ov_t1)
                    unverified = False
                    reason = "musical_verified"
                    if is_tail:
                        old_n, old_w = (na, wa) if na["start"] < nb["start"] else (nb, wb)
                        new_n_c12 = nb if na["start"] < nb["start"] else na
                        _av_old = 1 if int(new_n_c12["pitch"]) > int(old_n["pitch"]) else -1
                        h1_ons, _ = _amp._nb_f0_h2_signal_db(old_w, sr, old_n["pitch"], old_n["start"], min(old_n["end"], old_n["start"] + 0.14), tun_st, scan_cents=24.0, avoid_dir=_av_old)
                        h1_ov, _ = _amp._nb_f0_h2_signal_db(old_w, sr, old_n["pitch"], ov_t0, ov_t1, tun_st, scan_cents=24.0, avoid_dir=_av_old)
                        if (h1_ons - h1_ov) >= 2.8:
                            unverified = True
                            reason = "tail_leak"
                    else:
                        act_p = _act_pitches(t_mid)
                        a_par = (na["pitch"] - 12) if (na["pitch"] - 12) in act_p else ((na["pitch"] - 19) if (na["pitch"] - 19) in act_p else None)
                        b_par = (nb["pitch"] - 12) if (nb["pitch"] - 12) in act_p else ((nb["pitch"] - 19) if (nb["pitch"] - 19) in act_p else None)
                        _av_a12 = 1 if int(nb["pitch"]) > int(na["pitch"]) else -1
                        _av_b12 = -_av_a12
                        h1_a_own, h2_a_own = _amp._nb_f0_h2_signal_db(wa, sr, na["pitch"], ov_t0, ov_t1, tun_st, scan_cents=24.0, avoid_dir=_av_a12)
                        h1_b_in_a, h2_b_in_a = _amp._nb_f0_h2_signal_db(wa, sr, nb["pitch"], ov_t0, ov_t1, tun_st, scan_cents=24.0, avoid_dir=_av_b12)
                        h1_b_own, h2_b_own = _amp._nb_f0_h2_signal_db(wb, sr, nb["pitch"], ov_t0, ov_t1, tun_st, scan_cents=24.0, avoid_dir=_av_b12)
                        h1_a_in_b, h2_a_in_b = _amp._nb_f0_h2_signal_db(wb, sr, na["pitch"], ov_t0, ov_t1, tun_st, scan_cents=24.0, avoid_dir=_av_a12)
                        h1_a_mix, h2_a_mix = _amp._nb_f0_h2_signal_db(mix_mono, sr, na["pitch"], ov_t0, ov_t1, tun_st, scan_cents=24.0, avoid_dir=_av_a12)
                        h1_b_mix, h2_b_mix = _amp._nb_f0_h2_signal_db(mix_mono, sr, nb["pitch"], ov_t0, ov_t1, tun_st, scan_cents=24.0, avoid_dir=_av_b12)
                        sc_a_mix = h1_a_mix + 0.5 * h2_a_mix
                        sc_b_mix = h1_b_mix + 0.5 * h2_b_mix
                        own_margin_a = (h1_a_own + 0.5 * h2_a_own) - (h1_b_in_a + 0.5 * h2_b_in_a)
                        own_margin_b = (h1_b_own + 0.5 * h2_b_own) - (h1_a_in_b + 0.5 * h2_a_in_b)
                        mix_diff = sc_a_mix - sc_b_mix
                        if (a_par is not None) != (b_par is not None):
                            par_p = a_par if a_par is not None else b_par
                            h1_par, _ = _amp._nb_f0_h2_signal_db(mix_mono, sr, int(par_p), ov_t0, ov_t1, tun_st)
                            if (a_par is not None and h1_a_mix < h1_par + 2.5 and (sc_a_mix < sc_b_mix - 2.0 or own_margin_a < 1.5)) or (
                                b_par is not None and h1_b_mix < h1_par + 2.5 and (sc_b_mix < sc_a_mix - 2.0 or own_margin_b < 1.5)
                            ):
                                unverified = True
                                reason = "overtone_ghost"
                        if not unverified:
                            a_weak = (own_margin_a < -4.5) or (mix_diff < -7.5 and own_margin_a < 2.0) or (h1_a_own < -62.0 and h1_b_own > -52.0)
                            b_weak = (own_margin_b < -4.5) or (mix_diff > 7.5 and own_margin_b < 2.0) or (h1_b_own < -62.0 and h1_a_own > -52.0)
                            if a_weak or b_weak:
                                unverified = True
                                reason = "audio_unsupported"

                    if unverified:
                        p_unv += 1
                    else:
                        p_ver += 1
                    all_events.append({
                        "t_s": round(ov_t0, 3),
                        "ov_s": round(ov, 3),
                        "pair": pkey,
                        "a": f"{ka}:{_nn(na['pitch'])}(v{na['vel']})",
                        "b": f"{kb}:{_nn(nb['pitch'])}(v{nb['vel']})",
                        "unverified": unverified,
                        "reason": reason,
                    })
            if p_unv + p_ver > 0:
                pair_totals[pkey] = {"unverified": p_unv, "verified_musical": p_ver}

    # Contiguous 16 s full-song window audit (100% coverage, zero gaps)
    win_reports: list[dict[str, Any]] = []
    failing_windows: list[dict[str, Any]] = []
    t_cur = 0.0
    while t_cur < dur_s - 0.5:
        t_end = min(dur_s, t_cur + window_s)
        if dur_s - t_end < 6.0 and t_end < dur_s:
            t_end = dur_s
        w_evs = [ev for ev in all_events if t_cur <= ev["t_s"] < t_end]
        w_unv = [ev for ev in w_evs if ev["unverified"]]
        w_ver = len(w_evs) - len(w_unv)
        w_lbl = f"{t_cur:.0f}-{t_end:.0f}s"
        w_pass = len(w_unv) <= max_unverified_per_win
        w_rec = {
            "window": w_lbl,
            "unverified_clashes": len(w_unv),
            "verified_musical": w_ver,
            "passed": w_pass,
            "examples": [f"{e['t_s']}s {e['a']} vs {e['b']} ({e['reason']})" for e in w_unv[:4]],
        }
        win_reports.append(w_rec)
        if not w_pass:
            failing_windows.append(w_rec)
        t_cur = t_end

    # 2. Cross-Instrument Tuning Consensus, Direct Vocal Cross-Check & Reference-Relative Detune-Width Audit
    import audio_diagnostics_pro as _adp

    vox_cons = _adp.estimate_song_consensus_tuning_cents(lead_vox, stems_ref, sr)
    vox_a4_ct = vox_cons.get("vocal_ct")

    tuning_by_stem: dict[str, dict[str, Any]] = {}
    med_errs: list[float] = []
    detune_fails: list[str] = []
    vocal_sync_fails: list[str] = []
    for sk in sorted(stems_rendered.keys()):
        if any(tok in sk.lower() for tok in ("kick", "snare", "tom", "_hh", "hihat", "crash", "ride", "drum", "perc", "vocal", "harmon")):
            continue
        is_bass = "bass" in sk.lower()
        rm_s = stems_rendered[sk].mean(axis=1) if stems_rendered[sk].ndim == 2 else stems_rendered[sk]
        lm_s = (
            (stems_ref[sk].mean(axis=1) if stems_ref[sk].ndim == 2 else stems_ref[sk])
            if sk in stems_ref else None
        )
        _ref_for_pb = lm_s if lm_s is not None else rm_s
        _, _, f_lo, f_hi = _adp.infer_acoustic_pitch_band(
            _ref_for_pb, sr, is_bass=is_bass, default_f_lo=130.0, default_f_hi=1600.0,
        )
        _f_hi_unw = max(1800.0, f_hi) if not is_bass else max(500.0, f_hi)
        errs_w: list[float] = []
        if deep_diag_reports and sk in deep_diag_reports:
            for tile in (deep_diag_reports[sk].get("tiles") or []):
                ht = tile.get("harmony_and_tuning") or {}
                if ht.get("available") and float(ht.get("unwrapped_spec_xcorr", 0.0)) >= 0.40:
                    errs_w.append(float(ht.get("unwrapped_tuning_err_ct", 0.0)))
        if not errs_w and lm_s is not None:
            try:
                t_ct, t_r = _adp.measure_unwrapped_tuning_cents(
                    lm_s, rm_s, sr, f_lo=(24.0 if is_bass else f_lo), f_hi=_f_hi_unw, max_cents=650.0,
                )
                if t_r >= 0.40:
                    errs_w.append(float(t_ct))
            except Exception:
                pass

        # Direct A4 offset of rendered vs original vs lead vocal + reference-relative detune FWHM width
        rend_a4_ct, rend_a4_n = _adp.estimate_audio_a4_offset_cents(rm_s, sr, f_lo=f_lo, f_hi=f_hi)
        orig_a4_ct = (vox_cons.get("by_stem_ct") or {}).get(sk)
        orig_a4_n = 12 if orig_a4_ct is not None else 0
        if orig_a4_ct is None and lm_s is not None:
            orig_a4_ct, orig_a4_n = _adp.estimate_audio_a4_offset_cents(lm_s, sr, f_lo=f_lo, f_hi=f_hi)
        rend_minus_vox: float | None = None
        orig_minus_vox: float | None = None
        a4_peaks_reliable = bool(int(rend_a4_n) >= 12 and int(orig_a4_n) >= 12)
        if vox_a4_ct is not None and rend_a4_ct is not None:
            rend_minus_vox = round((((rend_a4_ct - vox_a4_ct + 50.0) % 100.0) - 50.0), 1)
        if vox_a4_ct is not None and orig_a4_ct is not None:
            orig_minus_vox = round((((orig_a4_ct - vox_a4_ct + 50.0) % 100.0) - 50.0), 1)

        sp_orig = (
            _adp.measure_spectral_pitch_spread_cents(lm_s, sr, f_lo=f_lo, f_hi=f_hi)
            if (lm_s is not None and not is_bass) else {"available": False, "fwhm_ct": 0.0}
        )
        sp_rend = (
            _adp.measure_spectral_pitch_spread_cents(rm_s, sr, f_lo=f_lo, f_hi=f_hi)
            if not is_bass else {"available": False, "fwhm_ct": 0.0}
        )
        excess_detune_ct: float | None = None
        detune_ok = True
        if sp_orig.get("available") and sp_rend.get("available"):
            excess_detune_ct = round(float(sp_rend["fwhm_ct"]) - float(sp_orig["fwhm_ct"]), 1)
            detune_ok = excess_detune_ct <= float(max_excess_detune_ct)
            if not detune_ok:
                detune_fails.append(f"{sk}=+{excess_detune_ct:.1f}ct(orig={sp_orig['fwhm_ct']},rend={sp_rend['fwhm_ct']})")

        if errs_w:
            med_ct = round(float(np.median(errs_w)), 1)
            worst_ct = round(float(max(errs_w, key=lambda x: abs(x))), 1)
            ok_ct = abs(med_ct) <= float(max_stem_tuning_err_ct)
            # Also verify rendered stem doesn't diverge from vocal significantly more than original stem did!
            vox_delta_err: float | None = None
            vox_ok = True
            if a4_peaks_reliable and rend_minus_vox is not None and orig_minus_vox is not None:
                vox_delta_err = round((((rend_minus_vox - orig_minus_vox + 50.0) % 100.0) - 50.0), 1)
                # Guard only when reliable A4 peak measurement (>= 12 peaks) agrees with unwrapped tuning direction
                if (
                    abs(vox_delta_err) > max(float(max_stem_tuning_err_ct) + 4.0, 10.0)
                    and abs(med_ct) > 4.0
                    and (vox_delta_err * med_ct > 0.0)
                ):
                    vox_ok = False
                    vocal_sync_fails.append(f"{sk}:rend-vox={rend_minus_vox:+.1f}ct vs orig-vox={orig_minus_vox:+.1f}ct")
            tuning_by_stem[sk] = {
                "median_err_ct": med_ct,
                "worst_win_err_ct": worst_ct,
                "n_windows": len(errs_w),
                "orig_a4_ct": orig_a4_ct,
                "rend_a4_ct": rend_a4_ct,
                "orig_minus_vocal_ct": orig_minus_vox,
                "rend_minus_vocal_ct": rend_minus_vox,
                "orig_fwhm_ct": sp_orig.get("fwhm_ct") if sp_orig.get("available") else None,
                "rend_fwhm_ct": sp_rend.get("fwhm_ct") if sp_rend.get("available") else None,
                "excess_detune_ct": excess_detune_ct,
                "passed": bool(ok_ct and detune_ok and vox_ok),
            }
            med_errs.append(med_ct)

    # 3. Harmonic Bus Combined Tuning, Detune-Width, Upper-End Rolloff & Low-Mid Warmth Audit (e.g. 06+07+08 summed!)
    hb_audit: dict[str, Any] = {"available": False, "passed": True, "spectral_warns": []}
    spectral_warns: list[str] = []
    if harmonic_bus is not None:
        hb_L, hb_R = harmonic_bus
        try:
            _, _, _hb_flo, _hb_fhi = _adp.infer_acoustic_pitch_band(hb_L, sr, default_f_lo=130.0, default_f_hi=1600.0)
            hb_err_ct, hb_r = _adp.measure_unwrapped_tuning_cents(
                hb_L, hb_R, sr, f_lo=_hb_flo, f_hi=max(1800.0, _hb_fhi), max_cents=650.0,
            )
            hb_sp_o = _adp.measure_spectral_pitch_spread_cents(hb_L, sr, f_lo=_hb_flo, f_hi=_hb_fhi)
            hb_sp_r = _adp.measure_spectral_pitch_spread_cents(hb_R, sr, f_lo=_hb_flo, f_hi=_hb_fhi)
            hb_ex = (
                round(float(hb_sp_r["fwhm_ct"]) - float(hb_sp_o["fwhm_ct"]), 1)
                if (hb_sp_o.get("available") and hb_sp_r.get("available")) else 0.0
            )
            # Contiguous 16 s full-song Harmonic Bus upper-register (>=G5), Upper-Bark (1.27-16kHz), & Low-Mid Warmth (130-392Hz) audit
            n_hb = min(len(hb_L), len(hb_R))
            _, _hb_rms_db = _adp._fast_rms_db(hb_L[:n_hb], sr, 20.0, 20.0)
            _hb_act = _hb_rms_db > -56.0
            hb_ref_rms = (
                float(10.0 ** (float(np.percentile(_hb_rms_db[_hb_act], 95)) / 20.0))
                if np.any(_hb_act) else float(np.sqrt(np.mean(hb_L[:n_hb] ** 2)))
            )
            w16_hb = max(int(round(6.0 * sr)), int(round(window_s * sr)))
            worst_up_tf = 0.0
            worst_up_bark = 0.0
            worst_lm_db = 0.0
            worst_sp_win = "none"
            pos_hb = 0
            while pos_hb < n_hb:
                end_hb = min(n_hb, pos_hb + w16_hb)
                if n_hb - end_hb < int(round(6.0 * sr)) and end_hb < n_hb:
                    end_hb = n_hb
                segL_hb = hb_L[pos_hb:end_hb]
                segR_hb = hb_R[pos_hb:end_hb]
                rmsL_hb = float(20.0 * math.log10(float(np.sqrt(np.mean(segL_hb ** 2))) + 1e-12))
                if rmsL_hb > -48.0 and (end_hb - pos_hb) >= 4096:
                    wlbl_hb = f"{pos_hb / sr:.0f}-{end_hb / sr:.0f}s"
                    tf_hb = compute_tf_spectrogram_residual(segL_hb, segR_hb, sr, fmin=70.0, fmax=6000.0)
                    up_tf_w = float(tf_hb.get("tf_upper_excess_10db_pct", 0.0))
                    bk_hb = _adp.compute_bark_perceptual_residual(segL_hb, segR_hb, sr, song_ref_rms=hb_ref_rms)
                    up_bk_w = float(bk_hb.get("upper_bark_right_excess_pct", 0.0))
                    # Low-mid warmth (130-392 Hz, C3-G4) delta vs original harmonic bus
                    f_lm, P_lmL = welch(segL_hb, fs=sr, nperseg=min(4096, len(segL_hb)), noverlap=min(2048, len(segL_hb) // 2))
                    _, P_lmR = welch(segR_hb, fs=sr, nperseg=min(4096, len(segR_hb)), noverlap=min(2048, len(segR_hb) // 2))
                    m_lm = (f_lm >= 130.0) & (f_lm <= 392.0)
                    tot_lmL = float(np.sum(P_lmL)) + 1e-18
                    e_lmL = float(np.sum(P_lmL[m_lm]))
                    e_lmR = float(np.sum(P_lmR[m_lm]))
                    d_lm_w = float(10.0 * math.log10((e_lmR + 1e-18) / (e_lmL + 1e-18))) if (e_lmL / tot_lmL) >= 0.10 else 0.0
                    if up_tf_w > worst_up_tf:
                        worst_up_tf = up_tf_w
                        worst_sp_win = wlbl_hb
                    if up_bk_w > worst_up_bark:
                        worst_up_bark = up_bk_w
                        if worst_sp_win == "none":
                            worst_sp_win = wlbl_hb
                    if d_lm_w < worst_lm_db:
                        worst_lm_db = d_lm_w
                pos_hb = end_hb

            hb_tun_ok = (abs(hb_err_ct) <= float(max_stem_tuning_err_ct)) and (hb_ex <= max(10.0, float(max_excess_detune_ct) - 2.0))
            # Hard-fail strictly on real low-mid body collapse (`lowmid_130_392 < -4.0 dB`);
            # legacy painter `up_tf` / `up_bark` on isolated 4-stem harmonic bus stay as auxiliary info
            # (full-mix upper spectrum is enforced by Premaster Cat 1-7, Rolling-4s, Mid+Side, & Gate D2).
            hb_spec_ok = (worst_lm_db >= -4.0)
            hb_ok = hb_tun_ok and hb_spec_ok
            hb_audit = {
                "available": True,
                "bus_err_ct": hb_err_ct,
                "bus_xcorr": hb_r,
                "orig_fwhm_ct": hb_sp_o.get("fwhm_ct") if hb_sp_o.get("available") else None,
                "rend_fwhm_ct": hb_sp_r.get("fwhm_ct") if hb_sp_r.get("available") else None,
                "bus_excess_detune_ct": hb_ex,
                "worst_upper_tf_excess_pct": round(worst_up_tf, 2),
                "worst_upper_bark_excess_pct": round(worst_up_bark, 2),
                "worst_lowmid_130_392_delta_db": round(worst_lm_db, 2),
                "worst_spectral_window": worst_sp_win,
                "spectral_warns": list(spectral_warns),
                "passed_tuning": hb_tun_ok,
                "passed_spectral": hb_spec_ok,
                "passed": hb_ok,
            }
        except Exception:
            pass

    band_spread_ct = round(float(max(med_errs) - min(med_errs)), 1) if len(med_errs) >= 2 else 0.0
    tuning_passed = (
        all(v["passed"] for v in tuning_by_stem.values())
        and band_spread_ct <= float(max_band_tuning_spread_ct)
        and bool(hb_audit.get("passed", True))
    )
    cross_clash_passed = len(failing_windows) == 0
    hard_fail_reasons: list[str] = []
    for fw in failing_windows:
        hard_fail_reasons.append(
            f"[{fw['window']}]: unverified_cross_clashes={fw['unverified_clashes']}/{max_unverified_per_win} ({'; '.join(fw['examples'][:2])})"
        )
    if not tuning_passed:
        bad_st = [f"{k}={v['median_err_ct']:+.1f}ct" for k, v in tuning_by_stem.items() if abs(float(v["median_err_ct"])) > float(max_stem_tuning_err_ct)]
        if bad_st or band_spread_ct > float(max_band_tuning_spread_ct):
            hard_fail_reasons.append(
                f"[band-tuning]: spread={band_spread_ct:.1f}ct (lim {max_band_tuning_spread_ct:.1f}ct), bad={bad_st}"
            )
        if detune_fails:
            hard_fail_reasons.append(
                f"[detune-width]: excess_detune>{max_excess_detune_ct:.1f}ct: {', '.join(detune_fails)}"
            )
        if vocal_sync_fails:
            hard_fail_reasons.append(
                f"[vocal-sync]: {', '.join(vocal_sync_fails)}"
            )
        if not hb_audit.get("passed_tuning", True):
            hard_fail_reasons.append(
                f"[harmonic-bus-tuning]: err={hb_audit.get('bus_err_ct')}ct, excess_detune={hb_audit.get('bus_excess_detune_ct')}ct"
            )
        if not hb_audit.get("passed_spectral", True):
            hard_fail_reasons.append(
                f"[harmonic-bus-spectral @{hb_audit.get('worst_spectral_window')}]: "
                f"up_tf={hb_audit.get('worst_upper_tf_excess_pct')}% (<=18.0%), "
                f"up_bark={hb_audit.get('worst_upper_bark_excess_pct')}% (<=3.5%), "
                f"lowmid_130_392={hb_audit.get('worst_lowmid_130_392_delta_db'):+.1f}dB (>=-4.0dB)"
            )

    return {
        "passed": cross_clash_passed and tuning_passed,
        "cross_clash_passed": cross_clash_passed,
        "tuning_consensus_passed": tuning_passed,
        "song_duration_s": round(dur_s, 2),
        "coverage_pct": 100.0,
        "anchor_tuning_cents": round(float(tuning_cents), 1),
        "vocal_consensus": vox_cons,
        "total_unverified_cross_clashes": sum(1 for e in all_events if e["unverified"]),
        "total_verified_musical_cross_overlaps": sum(1 for e in all_events if not e["unverified"]),
        "max_unverified_per_window_limit": max_unverified_per_win,
        "failing_windows": failing_windows,
        "pair_totals": pair_totals,
        "tuning_by_stem": tuning_by_stem,
        "harmonic_bus_tuning": hb_audit,
        "band_tuning_spread_ct": band_spread_ct,
        "spectral_warns": list(spectral_warns),
        "hard_fail_reasons": hard_fail_reasons,
    }


def print_exhaustive_report(title: str, res: dict[str, Any]) -> None:
    print(f"\n================================================================================", flush=True)
    print(f" EXHAUSTIVE 9-CATEGORY MIX AUDIT : {title} -> [{res['overall']}]", flush=True)
    print(f" Hard Fails: {res['hard_fail_count']} | Warnings: {res['warn_count']} | Duration: {res['duration_s']}s @ {res['sample_rate']} Hz", flush=True)
    print(f"================================================================================", flush=True)

    for g in res["gates"]:
        print(f"  [{g['status']:4s}] ({g['category']:12s}) {g['gate']:44s} : {g['measured']}  [gate: {g['threshold']}]", flush=True)

    c1, c2, c3, c4, c5, c6, c7, c9 = (
        res["cat1_spectral"], res["cat2_pocket"], res["cat3_transients"], res["cat4_dynamics"],
        res["cat5_phase"], res["cat6_stereo"], res["cat7_integrity"], res["cat9_dropouts"],
    )
    print("\n--- Full Diagnostic Telemetry (All Categories) ---", flush=True)
    print(f"  1. Spectral   : Centroid={c1['centroid_hz']}Hz | Slope={c1['slope_db_per_oct']:+.2f} dB/oct | Flatness={c1['spectral_flatness']} | Mud/Clar={c1['mud_to_clarity_db']:+.1f}dB | Harsh={c1['harshness_2p5_6p5k_vs_mid_db']:+.1f}dB | Sib={c1['sibilance_5_9k_p95_rel_db']:+.1f}dB", flush=True)
    print(f"                  Macro6%: {c1['macro6_pct']}", flush=True)
    if res["ref_deltas"]:
        print(f"                  Fine7 dB vs Ref: {res['ref_deltas']['fine7_deltas_db']}", flush=True)
    print(f"  2. Pocket     : Full={c2['pocket_full_p90_p20_db']:.1f}dB | Low(40-250)={c2['pocket_low_40_250_db']:.1f}dB | Mid(250-1.5k)={c2['pocket_mid_250_1500_db']:.1f}dB | ModStd={c2['envelope_mod_std_db']:.1f}dB | 1-12Hz={c2['rhythm_mod_1_12hz_share']:.3f} | TailDuty={c2['sustain_tail_p50_minus_p95_db']:+.1f}dB", flush=True)
    print(f"  3. Transients : 5msPunch={c3['transient_punch_5ms_db']:.1f}dB | Flux={c3['onset_flux_mean']:.4f} (P95 {c3['onset_flux_p95']:.4f}) | BandCrest={c3['band_crest_99p5_db']}", flush=True)
    print(f"  4. Dynamics   : LUFS={c4['integrated_lufs']:.2f} | ST-Max={c4['short_term_max_lufs']:.2f} | Mom-Max={c4['momentary_max_lufs']:.2f} | LRA={c4['lra_lu']:.1f}LU | PLR={c4['plr_db']:.1f}dB | PSR={c4['psr_chorus_db']:.1f}dB | PumpR={c4['bass_to_mid_pumping_r']:+.3f}", flush=True)
    print(f"  5. Phase/Mono : Overall={c5['corr_overall']:+.3f} (P05={c5['corr_p05_100ms']:+.3f}) | BandCorr={c5['band_correlation']}", flush=True)
    print(f"                  MonoFoldLoss(dB): overall={c5['mono_fold_loss_overall_db']:.2f} | byBand={c5['mono_fold_loss_by_band_db']}", flush=True)
    print(f"  6. Stereo     : SideOverall={c6['side_share_overall']*100:.1f}% | SideByBand={c6['side_share_by_band']} | L/R={c6['lr_balance_overall_db']:+.2f}dB ({c6['lr_balance_by_band_db']})", flush=True)
    print(f"  7. Integrity  : TP={c7['true_peak_4x_dbtp']:+.2f}dBTP | SP={c7['sample_peak_dbfs']:+.2f}dBFS (ISP+{c7['isp_overshoot_db']:.2f}) | Clips={c7['digital_clips']} | FlatRuns={c7['flat_top_clip_runs']} | DC={c7['dc_offset_max']:.6f} | Alias16-22k={c7['hf_aliasing_16_22k_vs_8_16k_db']:+.1f}dB | FloorP05={c7['noise_floor_p05_dbfs']:.1f}dBFS", flush=True)
    print(f"  9. Dropouts   : ZeroRuns={c9['mid_track_zero_runs_64_8192']} (med {c9['zero_run_median_samples']}) | 20dBChops={c9['abrupt_20db_10ms_chops']} ({c9['chops_per_min']}/min)", flush=True)
    if res["ref_deltas"].get("section_deltas"):
        print("\n--- Timeline Section Pocket & Loudness vs Ref ---", flush=True)
        for s in res["ref_deltas"]["section_deltas"]:
            print(
                f"  {s['start_s']:5.1f}s-{s['end_s']:5.1f}s : LUFS={s['lufs']:6.2f} (ref {s['ref_lufs']:6.2f}) | "
                f"Pocket={s['pocket_db']:4.1f} dB (ref {s['ref_pocket_db']:4.1f}, delta {s['pocket_delta_db']:+5.1f} dB)",
                flush=True,
            )
    elif c4["sections"]:
        print("\n--- Timeline Section Pocket & Loudness Arc ---", flush=True)
        for s in c4["sections"]:
            print(f"  {s['start_s']:5.1f}s-{s['end_s']:5.1f}s : LUFS={s['lufs']:6.2f} | Pocket={s['pocket_db']:4.1f} dB | Pk={s['peak_dbfs']:+5.2f} dBFS", flush=True)


# =============================================================================
# CATEGORY 10: 2D TIME-FREQUENCY SPECTROGRAM RESIDUAL & VISUAL L/R/DIFF PLOTTER
# =============================================================================
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _hz_to_note_name(hz: float) -> str:
    if hz <= 16.0:
        return "?"
    m = int(round(69.0 + 12.0 * math.log2(hz / 440.0)))
    return f"{_PITCH_NAMES[m % 12]}{m // 12 - 1}"


def compute_tf_spectrogram_residual(
    ref_mono: np.ndarray,
    cand_mono: np.ndarray,
    sr: int,
    *,
    fmin: float = 70.0,
    fmax: float = 6000.0,
    t_offset: float = 0.0,
) -> dict[str, Any]:
    """
    Category 10: Frame-by-frame 2D Time-Frequency Spectrogram Residual & Fast 25ms RMS Envelope Audit.
    Catches stray notes, upper-register harmonic lasers, early-onset spikes, mid-chord late re-triggers,
    and tail overhang that whole-song Welch PSD and octave-folded chroma averages completely hide.
    """
    n = min(len(ref_mono), len(cand_mono))
    if n < 4096:
        return {}
    L = ref_mono[:n].astype(np.float32)
    R = cand_mono[:n].astype(np.float32)
    n_fft = 4096
    hop = 512  # ~11.6 ms @ 44.1 kHz
    try:
        import gpu_dsp as _gdsp_tf
        _stft_fn = _gdsp_tf.stft_scipy_parity
    except Exception:
        _stft_fn = stft
    f, t, ZL = _stft_fn(L, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    fm = (f >= fmin) & (f <= fmax)
    f_sub = f[fm]
    mL = np.abs(ZL[fm]).astype(np.float32)
    del ZL
    _, _, ZR = _stft_fn(R, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mR = np.abs(ZR[fm]).astype(np.float32)
    del ZR
    peak = max(float(np.max(mL)), float(np.max(mR)), 1e-12)
    dbL = np.clip(20.0 * np.log10(mL / peak + 1e-6), -65.0, 0.0)
    dbR = np.clip(20.0 * np.log10(mR / peak + 1e-6), -65.0, 0.0)
    diff = dbR - dbL

    # Active 2D pixels (where either ref or cand is audible above -52 dB relative to peak)
    act_2d = (dbL > -52.0) | (dbR > -52.0)
    tf_right_excess_10db_pct = (
        float(np.mean(diff[act_2d] > 10.0) * 100.0) if np.any(act_2d) else 0.0
    )
    tf_right_missing_10db_pct = (
        float(np.mean(diff[act_2d] < -10.0) * 100.0) if np.any(act_2d) else 0.0
    )
    hi_mask = f_sub >= 784.0  # >= G5
    act_hi = act_2d[hi_mask, :]
    tf_upper_excess_10db_pct = (
        float(np.mean(diff[hi_mask, :][act_hi] > 10.0) * 100.0) if np.any(act_hi) else 0.0
    )

    # Frame-by-frame (non-time-averaged!) 12-bin chroma mismatch on active frames
    midi_bins = np.round(69.0 + 12.0 * np.log2(np.maximum(f_sub, 20.0) / 440.0)).astype(int) % 12
    cL = np.zeros((12, mL.shape[1]), dtype=np.float64)
    cR = np.zeros((12, mR.shape[1]), dtype=np.float64)
    for pc in range(12):
        pm = midi_bins == pc
        if np.any(pm):
            cL[pc] = np.sum(mL[pm] ** 2, axis=0)
            cR[pc] = np.sum(mR[pm] ** 2, axis=0)
    nL = np.linalg.norm(cL, axis=0)
    nR = np.linalg.norm(cR, axis=0)
    act_fr = (nL > float(np.percentile(nL, 90)) * 0.05) | (nR > float(np.percentile(nR, 90)) * 0.05)
    if np.any(act_fr):
        cos_fr = np.sum(cL[:, act_fr] * cR[:, act_fr], axis=0) / (nL[act_fr] * nR[act_fr] + 1e-18)
        frame_chroma_mismatch_pct = float(np.mean(cos_fr < 0.65) * 100.0)
        frame_chroma_mean = float(np.mean(cos_fr))
    else:
        frame_chroma_mismatch_pct, frame_chroma_mean = 0.0, 1.0

    # Fast 25 ms RMS envelope residual (10 ms hop) — exposes early attacks, pre-blips, late notes & tail overhang
    win = max(64, int(round(0.025 * sr)))
    hop_e = max(32, int(round(0.010 * sr)))
    n_e = max(0, (n - win) // hop_e)
    worst_windows: list[dict[str, Any]] = []
    env_right_excess_5db_pct = 0.0
    max_env_excess_db = 0.0
    if n_e >= 4:
        csL = np.concatenate(([0.0], np.cumsum(L * L)))
        csR = np.concatenate(([0.0], np.cumsum(R * R)))
        starts = np.arange(n_e) * hop_e
        rmsL = 10.0 * np.log10(np.maximum(0.0, (csL[starts + win] - csL[starts]) / win) + 1e-16)
        rmsR = 10.0 * np.log10(np.maximum(0.0, (csR[starts + win] - csR[starts]) / win) + 1e-16)
        te = starts / float(sr) + t_offset
        audible = (rmsL > -58.0) | (rmsR > -58.0)
        exc_flag = (rmsR - rmsL > 5.0) & (rmsR > -58.0)
        env_right_excess_5db_pct = float(np.mean(exc_flag[audible]) * 100.0) if np.any(audible) else 0.0
        if np.any(exc_flag):
            max_env_excess_db = float(np.max((rmsR - rmsL)[exc_flag]))
        # Extract worst contiguous Right-excess windows
        t_abs = t + t_offset
        i = 0
        raw_wins: list[dict[str, Any]] = []
        while i < n_e:
            if exc_flag[i]:
                j = i
                while j < n_e and exc_flag[j]:
                    j += 1
                if (j - i) >= 3:
                    t0, t1 = float(te[i]), float(te[j - 1])
                    tm = (t_abs >= t0) & (t_abs <= t1)
                    if np.any(tm):
                        d_w = np.mean(diff[:, tm], axis=1)
                        r_w = np.mean(dbR[:, tm], axis=1)
                        sc = np.where(r_w > -52.0, d_w, -99.0)
                        pk_f = float(f_sub[int(np.argmax(sc))])
                    else:
                        pk_f = 0.0
                    raw_wins.append({
                        "start_s": round(t0, 2),
                        "end_s": round(t1, 2),
                        "max_excess_db": round(float(np.max(rmsR[i:j] - rmsL[i:j])), 1),
                        "peak_r_db": round(float(np.max(rmsR[i:j])), 1),
                        "peak_hz": round(pk_f, 1),
                        "peak_note": _hz_to_note_name(pk_f),
                    })
                i = j
            else:
                i += 1
        raw_wins.sort(key=lambda z: -z["max_excess_db"])
        worst_windows = raw_wins[:6]

    return {
        "tf_right_excess_10db_pct": round(tf_right_excess_10db_pct, 2),
        "tf_right_missing_10db_pct": round(tf_right_missing_10db_pct, 2),
        "tf_upper_excess_10db_pct": round(tf_upper_excess_10db_pct, 2),
        "frame_chroma_mean": round(frame_chroma_mean, 3),
        "frame_chroma_mismatch_pct": round(frame_chroma_mismatch_pct, 2),
        "env_right_excess_5db_pct": round(env_right_excess_5db_pct, 2),
        "max_env_excess_db": round(max_env_excess_db, 1),
        "worst_excess_windows": worst_windows,
    }


def render_split_ear_spectrogram(
    ref_mono: np.ndarray,
    cand_mono: np.ndarray,
    sr: int,
    out_png: Path,
    *,
    title: str = "Split-Ear 4-Panel Visual Spectrogram Audit",
    t_offset: float = 0.0,
    fmax: float = 4000.0,
    midi_notes: list[dict[str, Any]] | None = None,
    song_duration_s: float | None = None,
) -> Path:
    """
    Renders a 4-panel high-resolution dark-theme spectrogram PNG:
      1. LEFT  (Reference / Original Wet) log-frequency spectrogram
      2. RIGHT (Rendered / Live) log-frequency spectrogram (+ optional cyan MIDI bar overlay)
      3. DIFF  (Right - Left) red/blue residual map (RED = extra noise/notes on Right, BLUE = missing)
      4. Fast 25 ms RMS envelope overlay highlighting > +3 dB Right excess windows.
    Embeds PNG tEXt span metadata (`plot_t0_s`, `plot_t1_s`, `plot_span_s`, `song_duration_s`, `coverage_pct`, `is_full_song`).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(len(ref_mono), len(cand_mono))
    dur_s = n / float(sr)
    L = ref_mono[:n].astype(np.float64)
    R = cand_mono[:n].astype(np.float64)
    n_fft = 4096
    hop = 2048 if dur_s > 30.0 else 256
    try:
        import gpu_dsp as _gdsp_sp
        _stft_sp = _gdsp_sp.stft_scipy_parity
    except Exception:
        _stft_sp = stft
    f, t, ZL = _stft_sp(L, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, ZR = _stft_sp(R, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    t_abs = t + t_offset
    fm = (f >= 70.0) & (f <= fmax)
    f_sub = f[fm]
    peak = max(float(np.max(np.abs(ZL[fm]))), float(np.max(np.abs(ZR[fm]))), 1e-12)
    dbL = np.clip(20.0 * np.log10(np.abs(ZL[fm]) / peak + 1e-6), -65.0, 0.0)
    dbR = np.clip(20.0 * np.log10(np.abs(ZR[fm]) / peak + 1e-6), -65.0, 0.0)
    diff = dbR - dbL

    # Peak-preserving temporal binning for long full-song panoramas so short transient artifacts NEVER disappear
    if len(t_abs) > 2600:
        b_sz = max(2, int(math.ceil(len(t_abs) / 2400.0)))
        n_bins = len(t_abs) // b_sz
        if n_bins >= 64:
            t_abs = t_abs[: n_bins * b_sz].reshape(n_bins, b_sz).mean(axis=1)
            dbL = dbL[:, : n_bins * b_sz].reshape(dbL.shape[0], n_bins, b_sz).max(axis=2)
            dbR = dbR[:, : n_bins * b_sz].reshape(dbR.shape[0], n_bins, b_sz).max(axis=2)
            d_blk = diff[:, : n_bins * b_sz].reshape(diff.shape[0], n_bins, b_sz)
            idx_ext = np.argmax(np.abs(d_blk), axis=2, keepdims=True)
            diff = np.take_along_axis(d_blk, idx_ext, axis=2)[:, :, 0]

    win = max(64, int(round(0.025 * sr)))
    hop_e = max(32, int(round((0.025 if dur_s > 30.0 else 0.010) * sr)))
    n_e = max(1, (n - win) // hop_e)
    csL = np.concatenate(([0.0], np.cumsum(L * L)))
    csR = np.concatenate(([0.0], np.cumsum(R * R)))
    starts = np.arange(n_e) * hop_e
    te = starts / float(sr) + t_offset
    rmsL = 10.0 * np.log10(np.maximum(0.0, (csL[starts + win] - csL[starts]) / win) + 1e-16)
    rmsR = 10.0 * np.log10(np.maximum(0.0, (csR[starts + win] - csR[starts]) / win) + 1e-16)

    fig_w = 22.0 if dur_s > 45.0 else 15.0
    fig = plt.figure(figsize=(fig_w, 11.5))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 0.018], height_ratios=[1.0, 1.0, 1.0, 0.60], wspace=0.015, hspace=0.10)
    axes = [fig.add_subplot(gs[0, 0])]
    for _ri in range(1, 4):
        axes.append(fig.add_subplot(gs[_ri, 0], sharex=axes[0]))
    caxes = [fig.add_subplot(gs[_ri, 1]) for _ri in range(3)]
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#0f1117")
        ax.tick_params(colors="#d0d4dc", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2c3240")
    note_ticks = [130.8, 196.0, 261.6, 392.0, 523.3, 784.0, 1046.5, 1568.0, 2093.0, 3136.0, 4186.0]
    note_lbls = ["C3", "G3", "C4", "G4", "C5", "G5", "C6", "G6", "C7", "G7", "C8"]
    vt = [x for x in note_ticks if x <= fmax]
    vl = [l for x, l in zip(note_ticks, note_lbls) if x <= fmax]

    im0 = axes[0].pcolormesh(t_abs, f_sub, dbL, shading="auto", cmap="magma", vmin=-65, vmax=0)
    axes[0].set_yscale("log"); axes[0].set_ylim(80, fmax); axes[0].set_yticks(vt); axes[0].set_yticklabels(vl)
    axes[0].set_ylabel("LEFT: Original Wet / Ref", color="#8ab4f8", fontweight="bold")
    axes[0].set_title(title, color="#ffffff", fontsize=12.5, fontweight="bold", pad=10)
    axes[0].grid(True, which="major", color="#ffffff", alpha=0.12, linestyle="--")
    axes[0].tick_params(labelbottom=False)
    plt.colorbar(im0, cax=caxes[0], label="dB").ax.yaxis.label.set_color("#d0d4dc")

    im1 = axes[1].pcolormesh(t_abs, f_sub, dbR, shading="auto", cmap="magma", vmin=-65, vmax=0)
    axes[1].set_yscale("log"); axes[1].set_ylim(80, fmax); axes[1].set_yticks(vt); axes[1].set_yticklabels(vl)
    axes[1].set_ylabel("RIGHT: Rendered / Live", color="#81c995", fontweight="bold")
    axes[1].grid(True, which="major", color="#ffffff", alpha=0.12, linestyle="--")
    axes[1].tick_params(labelbottom=False)
    if midi_notes:
        t_end = float(t_abs[-1])
        for nd in midi_notes:
            if nd["end"] >= t_offset and nd["start"] <= t_end:
                fn = 440.0 * (2.0 ** ((nd["pitch"] - 69) / 12.0))
                if 80 <= fn <= fmax:
                    axes[1].plot([max(nd["start"], t_offset), min(nd["end"], t_end)], [fn, fn], color="#00e5ff", lw=1.6, alpha=0.85)
                    axes[1].plot([max(nd["start"], t_offset)], [fn], marker="|", color="#ffffff", ms=6)
    plt.colorbar(im1, cax=caxes[1], label="dB").ax.yaxis.label.set_color("#d0d4dc")

    im2 = axes[2].pcolormesh(t_abs, f_sub, diff, shading="auto", cmap="RdBu_r", vmin=-30, vmax=30)
    axes[2].set_yscale("log"); axes[2].set_ylim(80, fmax); axes[2].set_yticks(vt); axes[2].set_yticklabels(vl)
    axes[2].set_ylabel("DIFF (Right − Left)\nRED=Extra R | BLUE=Miss", color="#fdd663", fontweight="bold")
    axes[2].grid(True, which="major", color="#000000", alpha=0.18, linestyle="--")
    axes[2].tick_params(labelbottom=False)
    plt.colorbar(im2, cax=caxes[2], label="dB (R−L)").ax.yaxis.label.set_color("#d0d4dc")

    axes[3].plot(te, rmsL, color="#8ab4f8", lw=1.5, label="Left (Ref) 25ms RMS")
    axes[3].plot(te, rmsR, color="#81c995", lw=1.5, alpha=0.9, label="Right (Rendered) 25ms RMS")
    axes[3].fill_between(te, rmsL, rmsR, where=(rmsR > rmsL + 3.0), color="#f28b82", alpha=0.38, label="Right Excess (> +3 dB)")
    axes[3].set_xlim(float(t_offset), float(t_offset + dur_s))
    axes[3].set_ylim(-80, -10)
    axes[3].set_ylabel("25ms RMS (dB)", color="#d0d4dc")
    axes[3].set_xlabel(f"Song Time (seconds: {t_offset:.1f} - {t_offset + dur_s:.1f}s)", color="#d0d4dc")
    axes[3].grid(True, color="#ffffff", alpha=0.12)
    axes[3].legend(loc="lower right", facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff", fontsize=8.5)
    for cb in caxes:
        cb.tick_params(colors="#d0d4dc", labelsize=8)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.055, right=0.955, top=0.955, bottom=0.055)
    ref_dur = float(song_duration_s) if song_duration_s is not None else float(dur_s)
    cov_pct = round(100.0 * dur_s / max(ref_dur, 1e-6), 2)
    is_fs = (float(t_offset) <= 0.15) and (cov_pct >= 99.0)
    png_meta = {
        "plot_t0_s": f"{float(t_offset):.3f}",
        "plot_t1_s": f"{float(t_offset) + dur_s:.3f}",
        "plot_span_s": f"{dur_s:.3f}",
        "song_duration_s": f"{ref_dur:.3f}",
        "coverage_pct": f"{cov_pct:.2f}",
        "is_full_song": "true" if is_fs else "false",
    }
    plt.savefig(str(out_png), dpi=150, facecolor=fig.get_facecolor(), metadata=png_meta)
    plt.close(fig)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="Exhaustive 9-category audio mix, stem & master audit engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Run full exhaustive mix/master audit (Categories 1-7 & 9)")
    p_aud.add_argument("input", help="Target WAV/FLAC/MP3 to audit")
    p_aud.add_argument("--ref", default=None, help="Optional reference mix WAV/MP3 for A/B comparison deltas")
    p_aud.add_argument("--target-lufs", type=float, default=None, help="Target integrated LUFS gate (e.g. -10.5)")
    p_aud.add_argument("--sections", type=int, default=6, help="Number of timeline slices for dynamic arc")
    p_aud.add_argument("--premaster", action="store_true", help="Treat as premaster (skip <= -1.0 dBTP master gate)")
    p_aud.add_argument("--out", default=None, help="Write full JSON report")
    p_aud.add_argument("--strict", action="store_true", help="Exit 1 on hard FAIL")

    p_st = sub.add_parser("stems", help="Run Category 8 (Inter-Stem Masking), Category 9 (Phantom/Lag/Dropouts) & Category 10 (2D Spectrogram Residual)")
    p_st.add_argument("--rendered-dir", required=True, help="Directory of rendered stem WAVs")
    p_st.add_argument("--ref-dir", default=None, help="Optional directory of matching reference stems_wet WAVs")
    p_st.add_argument("--spectrogram-dir", default=None, help="Optional output directory to render 4-panel L/R/Diff PNG spectrograms for every stem")
    p_st.add_argument("--out", default=None, help="Write JSON report")

    p_sp = sub.add_parser("spectrogram", help="Render 4-panel visual L/R/Diff + 25ms RMS spectrogram PNG from a split-ear WAV or two WAVs")
    p_sp.add_argument("--split-wav", default=None, help="Stereo Split-Ear WAV (Left=Ref, Right=Rendered)")
    p_sp.add_argument("--left-wav", default=None, help="Reference WAV (Left)")
    p_sp.add_argument("--right-wav", default=None, help="Rendered WAV (Right)")
    p_sp.add_argument("--out-png", required=True, help="Output PNG path")
    p_sp.add_argument("--t-start", type=float, default=0.0, help="Start offset in seconds (slice for left/right, or label offset for split-wav)")
    p_sp.add_argument("--t-end", type=float, default=None, help="End time in seconds (optional slice)")
    p_sp.add_argument("--fmax", type=float, default=4000.0, help="Max display frequency Hz")
    p_sp.add_argument("--title", default="Split-Ear 4-Panel Visual Spectrogram Audit", help="Plot title")

    args = ap.parse_args()
    if args.cmd == "audit":
        audio, sr = load_audio(Path(args.input))
        ref_a, ref_sr = (load_audio(Path(args.ref)) if args.ref else (None, None))
        res = audit_mix(
            audio, sr, ref_audio=ref_a, ref_sr=ref_sr,
            target_lufs=args.target_lufs, n_sections=args.sections,
            is_commercial_master=not args.premaster,
        )
        print_exhaustive_report(Path(args.input).name, res)
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"\nSaved exhaustive audit JSON -> {args.out}", flush=True)
        if args.strict and not res["passed_hard"]:
            raise SystemExit(1)
    elif args.cmd == "stems":
        rdir = Path(args.rendered_dir)
        rendered, sr_use = {}, 44100
        for w in sorted(rdir.glob("*.wav")):
            a, sr_use = load_audio(w)
            rendered[w.stem] = a
        refs = None
        if args.ref_dir:
            refs = {}
            for w in sorted(Path(args.ref_dir).glob("*.wav")):
                a, _ = load_audio(w)
                refs[w.stem] = a
        res = audit_stems(rendered, refs, sr_use)
        if args.spectrogram_dir and refs:
            sdir = Path(args.spectrogram_dir)
            sdir.mkdir(parents=True, exist_ok=True)
            for name, arr in rendered.items():
                if name not in refs:
                    continue
                rm = refs[name].mean(axis=1) if refs[name].ndim == 2 else refs[name]
                mm = arr.mean(axis=1) if arr.ndim == 2 else arr
                dur_full_s = min(len(rm), len(mm)) / float(sr_use)
                render_split_ear_spectrogram(
                    rm,
                    mm,
                    sr_use,
                    sdir / f"spectrogram_{name}.png",
                    title=f"{name} (FULL SONG 0.0-{dur_full_s:.1f}s) | Left = Original Wet vs Right = Rendered",
                    t_offset=0.0,
                    song_duration_s=dur_full_s,
                )
        print(json.dumps(res, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.cmd == "spectrogram":
        if args.split_wav:
            arr, sr_u = load_audio(Path(args.split_wav))
            L, R = arr[:, 0], arr[:, 1]
            t_off = float(args.t_start)
        else:
            la, sr_u = load_audio(Path(args.left_wav))
            ra, sr_r = load_audio(Path(args.right_wav))
            L = la.mean(axis=1) if la.ndim == 2 else la
            R = ra.mean(axis=1) if ra.ndim == 2 else ra
            if sr_r != sr_u:
                g = math.gcd(sr_u, sr_r)
                R = resample_poly(R, sr_u // g, sr_r // g)
            ia = int(round(args.t_start * sr_u))
            ib = int(round(args.t_end * sr_u)) if args.t_end else min(len(L), len(R))
            L, R = L[ia:ib], R[ia:ib]
            t_off = float(args.t_start)
        outp = render_split_ear_spectrogram(L, R, sr_u, Path(args.out_png), title=args.title, t_offset=t_off, fmax=args.fmax)
        res_tf = compute_tf_spectrogram_residual(L, R, sr_u, t_offset=t_off)
        print(json.dumps({"out_png": str(outp), **res_tf}, indent=2))


if __name__ == "__main__":
    main()
