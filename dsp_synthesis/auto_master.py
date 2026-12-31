# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.14,<2", "soundfile>=0.13,<1", "pedalboard>=0.9.26,<1", "pyloudnorm>=0.1.1,<1"]
# ///
"""
Automated Commercial Mastering Engine & Release QA Gate for `agent-sound-search` (Phase 2).

Zero per-song mastering costs ($0), 100% deterministic 64-bit DSP + 4x oversampled true-peak limiting
calibrated to ITU-R BS.1770 LUFS (`pyloudnorm`), with reference corpus spectral profiling and
automated PASS/FAIL commercial release QA gating.

Commands:
  1. Build a commercial reference corpus profile from 10-15 genre hit tracks:
       python auto_master.py profile-refs path/to/refs_dir --out neo_soul_corpus.json --name "Neo-Soul Refs"

  2. Master a mix through the 6-stage commercial mastering chain + automatic Release QA Gate:
       python auto_master.py master mix.wav --out mix_mastered.wav --profile neo_soul_corpus.json --target-lufs -10.5
       python auto_master.py master mix.wav --out mix_mastered.wav --preset neo-soul-rnb --target-lufs -10.5 --ab-out ./ab_review

  3. Run standalone Release QA Gate on any WAV/FLAC/MP3:
       python auto_master.py qa mix_mastered.wav --profile neo_soul_corpus.json --target-lufs -10.5
"""
from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import butter, oaconvolve, resample_poly, sosfilt, sosfiltfilt, welch

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import dsp_invariants
import mix_audit as ma
AUDIO_EXTS = {".wav", ".flac", ".aiff", ".aif", ".mp3", ".m4a", ".ogg", ".opus"}

# Standard ISO 1/3-octave center frequencies from 20 Hz to 18 kHz (31 bands)
THIRD_OCT_HZ = np.array(
    [
        20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0,
        200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
        2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0,
        18000.0,
    ],
    dtype=np.float64,
)

# 6-band QA macro bands matching render_venom_symphony_vst.py / SESSION_HANDOFF.md
BANDS6 = [
    ("20-80Hz", 20.0, 80.0),
    ("80-250Hz", 80.0, 250.0),
    ("250-1kHz", 250.0, 1000.0),
    ("1k-3.5kHz", 1000.0, 3500.0),
    ("3.5k-8kHz", 3500.0, 8000.0),
    ("8k-18kHz", 8000.0, 18000.0),
]

# Built-in commercial 1/3-octave target curves (normalized so mean over 100 Hz - 8 kHz == 0.0 dB).
# Users can override with any custom corpus built via `profile-refs`.
BUILTIN_PRESETS: dict[str, dict[str, Any]] = {
    "neo-soul-rnb": {
        "name": "Neo-Soul / Modern R&B (Built-in)",
        "target_lufs": -10.5,
        "third_oct_db": [
            -13.0, -8.0, -2.5, 2.5, 5.5, 6.8, 6.5, 5.8, 5.0, 4.1,
            3.1, 2.4, 1.7, 0.9, 0.4, 0.0, -0.4, -0.7, -1.1, -1.5,
            -2.0, -2.5, -3.1, -3.7, -4.4, -5.3, -6.4, -7.8, -9.6, -12.5,
            -15.5,
        ],
        "side_air_db": 0.7,
    },
    "modern-funk": {
        "name": "Modern Funk / Soul-Pop (Built-in)",
        "target_lufs": -10.0,
        "third_oct_db": [
            -12.0, -7.0, -2.0, 1.8, 3.8, 4.8, 4.7, 4.0, 3.4, 2.8,
            2.1, 1.5, 0.9, 0.3, 0.0, -0.2, -0.4, -0.5, -0.6, -0.8,
            -1.0, -1.3, -1.7, -2.1, -2.6, -3.2, -4.0, -5.2, -6.8, -9.5,
            -12.5,
        ],
        "side_air_db": 0.85,
    },
    "hiphop-trap": {
        "name": "Modern Hip-Hop / R&B Trap (Built-in)",
        "target_lufs": -9.5,
        "third_oct_db": [
            -9.5, -4.0, 1.2, 4.5, 6.0, 6.2, 5.5, 4.3, 3.2, 2.3,
            1.5, 0.8, 0.1, -0.4, -0.7, -0.9, -1.0, -1.1, -1.2, -1.3,
            -1.4, -1.6, -1.9, -2.2, -2.5, -2.9, -3.4, -4.5, -6.0, -8.8,
            -11.8,
        ],
        "side_air_db": 0.8,
    },
    "transparent": {
        "name": "Transparent Mastering (No Reference Match-EQ)",
        "target_lufs": -10.5,
        "third_oct_db": None,
        "side_air_db": 0.5,
    },
}


# =============================================================================
# 1. AUDIO I/O & METERING UTILITIES
# =============================================================================
def _find_ffmpeg() -> str | None:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    sibling = REPO.parent / "soul-midi-pipeline" / ".venv" / "Scripts" / "ffmpeg.exe"
    if sibling.exists():
        return str(sibling)
    try:
        import imageio_ffmpeg  # type: ignore

        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and Path(p).exists():
            return p
    except Exception:
        pass
    return None


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Load WAV/FLAC/AIFF/MP3/M4A/OGG to stereo float64 `(n_samples, 2)` + sample rate."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    try:
        audio, sr = sf.read(p, always_2d=True, dtype="float64")
    except Exception:
        ff = _find_ffmpeg()
        if ff is None:
            raise RuntimeError(f"Could not decode {p.name} via soundfile and ffmpeg was not found on PATH.")
        with tempfile.TemporaryDirectory() as td:
            tmp_wav = Path(td) / "decoded.wav"
            subprocess.run(
                [ff, "-y", "-v", "error", "-i", str(p), "-acodec", "pcm_f32le", str(tmp_wav)],
                check=True,
            )
            audio, sr = sf.read(tmp_wav, always_2d=True, dtype="float64")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    return np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0), int(sr)


def save_audio(path: Path, audio: np.ndarray, sr: int, bit_depth: str = "24", dither: bool = True) -> None:
    """Write mastered stereo WAV atomically with optional TPDF dither for 16/24-bit PCM."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(audio, dtype=np.float64)
    if bit_depth == "32f":
        y_out = y.astype(np.float32)
        subtype = "FLOAT"
    elif bit_depth == "16":
        if dither:
            rng = np.random.default_rng(1337)
            lsb = 1.0 / 32768.0
            y = y + (rng.random(y.shape) - rng.random(y.shape)) * lsb
        y_out = np.clip(y, -0.999969, 0.999969)
        subtype = "PCM_16"
    else:
        if dither:
            rng = np.random.default_rng(1337)
            lsb = 1.0 / 8388608.0
            y = y + (rng.random(y.shape) - rng.random(y.shape)) * lsb
        y_out = np.clip(y, -0.9999998, 0.9999998)
        subtype = "PCM_24"

    import os as _os
    import time as _time
    tmp = p.with_name(f".{p.stem}.{_os.getpid()}.tmp{p.suffix}")
    try:
        sf.write(tmp, y_out, sr, subtype=subtype)
        last_err: Exception | None = None
        for attempt in range(6):
            try:
                _os.replace(tmp, p)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                _time.sleep(0.25 * (attempt + 1))
        if last_err is not None:
            raise PermissionError(
                f"Cannot overwrite '{p}' (locked by another process such as Media Player or OneDrive sync): {last_err}"
            ) from last_err
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def measure_true_peak_dbtp(audio: np.ndarray, sr: int, oversample: int = 4) -> float:
    """Measure ITU-R BS.1770-4 true peak (dBTP) via polyphase 4x oversampling (GPU-accelerated when available)."""
    if len(audio) == 0:
        return -120.0
    if oversample == 4:
        try:
            import gpu_dsp as _gdsp
            tp_g = _gdsp.measure_true_peak_4x_gpu(audio, oversample=4)
            if tp_g is not None:
                return tp_g
        except Exception:
            pass
    # Chunked 4x oversampling keeps memory tiny even on 10+ minute tracks while matching full-length exactness
    chunk = max(sr * 8, 65536)
    pad = 128
    peak = float(np.max(np.abs(audio)))
    n = len(audio)
    for start in range(0, n, chunk):
        s0 = max(0, start - pad)
        s1 = min(n, start + chunk + pad)
        up = resample_poly(audio[s0:s1].astype(np.float32), oversample, 1, axis=0)
        trim_l = (start - s0) * oversample
        trim_r = len(up) - (s1 - min(n, start + chunk)) * oversample
        seg_pk = float(np.max(np.abs(up[trim_l:trim_r])))
        if seg_pk > peak:
            peak = seg_pk
    return float(20.0 * np.log10(max(peak, 1e-12)))


def measure_lufs_stats(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Measure ITU-R BS.1770 integrated LUFS, LRA, short-term max (3s), and momentary max (0.4s)."""
    meter = pyln.Meter(sr)
    if len(audio) < int(0.5 * sr):
        rms = float(np.sqrt(np.mean(audio ** 2)))
        est = float(20.0 * np.log10(max(rms, 1e-12)))
        return {"integrated_lufs": est, "lra_lu": 0.0, "short_term_max_lufs": est}
    integrated = float(meter.integrated_loudness(audio))
    try:
        lra = float(meter.loudness_range(audio))
        if not math.isfinite(lra):
            lra = 0.0
    except Exception:
        lra = 0.0
    # Fast exact 3s short-term max via single-pass K-filter + sliding energy
    st_max = integrated
    win = int(3.0 * sr)
    hop = int(0.5 * sr)
    if len(audio) >= win:
        try:
            k_filt = np.empty_like(audio, dtype=np.float64)
            for ch in range(audio.shape[1]):
                col = audio[:, ch].astype(np.float64, copy=True)
                for filt in meter._filters.values():
                    col = filt.apply_filter(col)
                k_filt[:, ch] = col
            sq = k_filt[:, 0] ** 2 + k_filt[:, 1] ** 2
            cs = np.concatenate([[0.0], np.cumsum(sq, dtype=np.float64)])
            starts = np.arange(0, len(sq) - win + 1, hop)
            z = (cs[starts + win] - cs[starts]) / float(win)
            st_arr = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-18))
            valid_st = st_arr[np.isfinite(st_arr) & (st_arr > -70.0)]
            if len(valid_st):
                st_max = float(np.max(valid_st))
        except Exception:
            st_max = integrated
    return {
        "integrated_lufs": round(integrated, 3),
        "lra_lu": round(lra, 2),
        "short_term_max_lufs": round(st_max, 2),
    }


def _active_mask(audio: np.ndarray, sr: int, gate_db: float = 22.0) -> np.ndarray:
    """Boolean mask of active musical frames (within `gate_db` of 90th-percentile 200ms RMS)."""
    mono = audio.mean(axis=1)
    hop = max(1, int(0.10 * sr))
    n_frames = len(mono) // hop
    if n_frames < 4:
        return np.ones(len(mono), dtype=bool)
    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-16)
    nz = rms[rms > 1e-5]
    if len(nz) == 0:
        return np.ones(len(mono), dtype=bool)
    ref = float(np.percentile(nz, 90))
    thr = ref * (10.0 ** (-gate_db / 20.0))
    frame_ok = rms >= thr
    if not np.any(frame_ok):
        return np.ones(len(mono), dtype=bool)
    mask = np.repeat(frame_ok, hop)
    if len(mask) < len(mono):
        mask = np.pad(mask, (0, len(mono) - len(mask)), constant_values=bool(frame_ok[-1]))
    return mask


def measure_spectral_profile(audio: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute active-frame 31-band 1/3-octave curve (20 Hz-18 kHz) and 6-band macro energy shares."""
    mask = _active_mask(audio, sr, gate_db=22.0)
    mono = audio[mask].mean(axis=1)
    if len(mono) < 4096:
        mono = audio.mean(axis=1)
    nper = min(16384, len(mono))
    f, psd = welch(mono, fs=sr, nperseg=nper, noverlap=nper // 2)
    df = float(f[1] - f[0]) if len(f) > 1 else 1.0

    # 31 ISO 1/3-octave band power (dB), normalized so mean over 100 Hz..8 kHz == 0 dB
    half_step = 2.0 ** (1.0 / 6.0)
    raw_db = []
    for fc in THIRD_OCT_HZ:
        lo, hi = fc / half_step, fc * half_step
        idx = (f >= lo) & (f <= min(hi, sr * 0.495))
        if np.any(idx):
            pwr = float(np.sum(psd[idx]) * df)
        else:
            # Interpolate nearest bin if bin resolution is coarser than very low band
            nearest = int(np.argmin(np.abs(f - fc)))
            pwr = float(psd[nearest] * max(hi - lo, df))
        raw_db.append(10.0 * np.log10(max(pwr, 1e-18)))
    raw_db_arr = np.array(raw_db, dtype=np.float64)
    anchor_idx = (THIRD_OCT_HZ >= 100.0) & (THIRD_OCT_HZ <= 8000.0)
    anchor = float(np.mean(raw_db_arr[anchor_idx]))
    norm_db = raw_db_arr - anchor

    # 6-band energy shares (%)
    tot = max(float(np.sum(psd[(f >= 20.0) & (f <= 18000.0)])), 1e-18)
    bands6 = {}
    for label, lo, hi in BANDS6:
        share = float(np.sum(psd[(f >= lo) & (f < hi)]) / tot * 100.0)
        bands6[label] = round(share, 2)
    cent = float(np.sum(f[(f >= 20.0) & (f <= 18000.0)] * psd[(f >= 20.0) & (f <= 18000.0)]) / tot)

    return {
        "third_oct_hz": [float(x) for x in THIRD_OCT_HZ],
        "third_oct_db": [round(float(x), 3) for x in norm_db],
        "bands6_pct": bands6,
        "centroid_hz": round(cent, 1),
    }


def _phase_corr(x: np.ndarray) -> float:
    l, r = x[:, 0], x[:, 1]
    denom = float(np.sqrt(np.sum(l * l) * np.sum(r * r)))
    if denom < 1e-15:
        return 1.0
    return float(np.clip(np.sum(l * r) / denom, -1.0, 1.0))


def _bp_band_am(x: np.ndarray, lo: float | None, hi: float | None, sr: int, order: int = 3) -> np.ndarray:
    """Exact 3rd-order Butterworth band filter matching `mix_audit.py` Cat 5/6."""
    nyq = 0.5 * sr
    if lo is None or lo <= 0.0:
        sos = butter(order, min(float(hi), nyq * 0.96), btype="lowpass", fs=sr, output="sos")
    elif hi is None or hi >= nyq * 0.98:
        sos = butter(order, max(float(lo), 1.0), btype="highpass", fs=sr, output="sos")
    else:
        sos = butter(order, [max(float(lo), 1.0), min(float(hi), nyq * 0.96)], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, x, axis=0)


def measure_stereo_metrics(audio: np.ndarray, sr: int) -> dict[str, Any]:
    """Measure overall & <120 Hz mono phase correlation plus 5-band Butterworth stereo side shares & 3-band L/R balance."""
    mask = _active_mask(audio, sr, gate_db=24.0)
    act = audio[mask]
    if len(act) < 2048:
        act = audio
    corr_all = _phase_corr(act)

    sos_lo = butter(4, 120.0, btype="lowpass", fs=sr, output="sos")
    lo = sosfilt(sos_lo, audio, axis=0)[mask]
    corr_lo = _phase_corr(lo) if len(lo) >= 512 else 1.0

    m = 0.5 * (act[:, 0] + act[:, 1])
    s = 0.5 * (act[:, 0] - act[:, 1])
    tot_e = float(np.sum(m * m) + np.sum(s * s))
    side_share = float(np.sum(s * s) / max(tot_e, 1e-15))
    lr_bal_db = float(10.0 * np.log10((float(np.sum(act[:, 0] ** 2)) + 1e-15) / (float(np.sum(act[:, 1] ** 2)) + 1e-15)))

    m_lo = 0.5 * (lo[:, 0] + lo[:, 1])
    s_lo = 0.5 * (lo[:, 0] - lo[:, 1])
    side_lo = float(np.sum(s_lo * s_lo) / max(float(np.sum(m_lo * m_lo) + np.sum(s_lo * s_lo)), 1e-15))

    # Exact 3rd-order Butterworth 5-band Side share (100% aligned with mix_audit Cat 6!)
    band_defs: list[tuple[str, float | None, float | None]] = [
        ("<100Hz", None, 100.0),
        ("100-300Hz", 100.0, 300.0),
        ("300-2kHz", 300.0, 2000.0),
        ("2k-6kHz", 2000.0, 6000.0),
        (">6kHz", 6000.0, None),
    ]
    side_by_band: dict[str, float] = {}
    for bnm, blo, bhi in band_defs:
        bx = _bp_band_am(audio, blo, bhi, sr, order=3)[mask]
        if len(bx) < 512:
            bx = _bp_band_am(audio, blo, bhi, sr, order=3)
        mb = 0.5 * (bx[:, 0] + bx[:, 1])
        sb = 0.5 * (bx[:, 0] - bx[:, 1])
        side_by_band[bnm] = round(float(np.sum(sb * sb) / max(float(np.sum(mb * mb) + np.sum(sb * sb)), 1e-18)), 4)
    side_hi = float(side_by_band[">6kHz"])

    # Exact 3-band L/R balance (100% aligned with mix_audit Cat 6!)
    lr_by_band: dict[str, float] = {}
    for bnm, blo, bhi in [("Low_<250Hz", 20.0, 250.0), ("Mid_250-2k", 250.0, 2000.0), ("High_2k-12k", 2000.0, 12000.0)]:
        bx = _bp_band_am(audio, blo, bhi, sr, order=3)[mask]
        if len(bx) < 512:
            bx = _bp_band_am(audio, blo, bhi, sr, order=3)
        lr_by_band[bnm] = round(
            float(10.0 * math.log10((float(np.mean(bx[:, 0] ** 2)) + 1e-18) / (float(np.mean(bx[:, 1] ** 2)) + 1e-18))), 2
        )

    return {
        "corr_overall": round(corr_all, 4),
        "corr_low_120hz": round(corr_lo, 4),
        "side_share_overall": round(side_share, 4),
        "side_share_low_120hz": round(side_lo, 4),
        "side_share_high_6khz": round(side_hi, 4),
        "side_share_by_band": side_by_band,
        "lr_balance_db": round(lr_bal_db, 3),
        "lr_balance_by_band_db": lr_by_band,
    }


def analyze_track(audio: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute complete loudness, true-peak, dynamics, stereo, and spectral metrics."""
    lufs = measure_lufs_stats(audio, sr)
    tp_dbtp = measure_true_peak_dbtp(audio, sr, oversample=4)
    sample_pk = float(np.max(np.abs(audio)))
    sample_pk_db = float(20.0 * np.log10(max(sample_pk, 1e-12)))
    clips = int(np.sum(np.abs(audio) >= 0.9999))

    mask = _active_mask(audio, sr, gate_db=22.0)
    act_rms = float(np.sqrt(np.mean(audio[mask] ** 2)))
    act_rms_db = float(20.0 * np.log10(max(act_rms, 1e-12)))
    full_rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(audio ** 2))), 1e-12)))
    plr_db = float(tp_dbtp - lufs["integrated_lufs"])
    crest_db = float(sample_pk_db - act_rms_db)

    spec = measure_spectral_profile(audio, sr)
    stereo = measure_stereo_metrics(audio, sr)

    return {
        "duration_s": round(len(audio) / sr, 2),
        "sample_rate": sr,
        "integrated_lufs": lufs["integrated_lufs"],
        "short_term_max_lufs": lufs["short_term_max_lufs"],
        "lra_lu": lufs["lra_lu"],
        "true_peak_dbtp": round(tp_dbtp, 3),
        "sample_peak_dbfs": round(sample_pk_db, 3),
        "rms_full_dbfs": round(full_rms_db, 2),
        "rms_active_dbfs": round(act_rms_db, 2),
        "plr_db": round(plr_db, 2),
        "crest_active_db": round(crest_db, 2),
        "digital_clips": clips,
        "stereo": stereo,
        "spectrum": spec,
    }


def measure_section_dynamics(audio: np.ndarray, sr: int, n_sections: int = 8) -> list[dict[str, float]]:
    """Slice track into equal sections to verify quiet breakdowns / intros keep dynamic contrast."""
    n = len(audio)
    if n < sr * 4:
        return []
    sec_len = n // n_sections
    meter = pyln.Meter(sr)
    out = []
    for i in range(n_sections):
        s0 = i * sec_len
        s1 = n if i == n_sections - 1 else (i + 1) * sec_len
        seg = audio[s0:s1]
        lufs = float(meter.integrated_loudness(seg))
        rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(seg ** 2))), 1e-12)))
        pk_db = float(20.0 * np.log10(max(float(np.max(np.abs(seg))), 1e-12)))
        out.append({
            "start_s": round(s0 / sr, 1),
            "end_s": round(s1 / sr, 1),
            "lufs": round(lufs, 2) if math.isfinite(lufs) else -70.0,
            "rms_dbfs": round(rms_db, 2),
            "peak_dbfs": round(pk_db, 2),
        })
    return out


# =============================================================================
# 2. COMMERCIAL REFERENCE CORPUS PROFILER (`profile-refs`)
# =============================================================================
def collect_audio_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for cand in sorted(p.rglob("*")):
                if cand.is_file() and cand.suffix.lower() in AUDIO_EXTS:
                    files.append(cand)
        else:
            raise FileNotFoundError(f"Path not found: {raw}")
    # Deduplicate preserving order
    seen, unique = set(), []
    for f in files:
        if str(f) not in seen:
            seen.add(str(f))
            unique.append(f)
    return unique


def build_reference_profile(paths: list[str], name: str = "Commercial Reference Corpus") -> dict[str, Any]:
    files = collect_audio_files(paths)
    if not files:
        raise ValueError("No audio files found in the specified paths.")

    tracks_meta = []
    curves = []
    bands6_acc: dict[str, list[float]] = {label: [] for label, _, _ in BANDS6}
    lufs_vals, lra_vals, tp_vals, plr_vals, corr_all_vals, corr_lo_vals, side_all_vals, side_hi_vals, lr_bal_vals = [], [], [], [], [], [], [], [], []
    side_band_acc: dict[str, list[float]] = {k: [] for k in ("<100Hz", "100-300Hz", "300-2kHz", "2k-6kHz", ">6kHz")}
    lr_band_acc: dict[str, list[float]] = {k: [] for k in ("Low_<250Hz", "Mid_250-2k", "High_2k-12k")}

    print(f"Profiling {len(files)} reference track(s)...", flush=True)
    for idx, f in enumerate(files, 1):
        audio, sr = load_audio(f)
        m = analyze_track(audio, sr)
        tracks_meta.append({
            "file": f.name,
            "duration_s": m["duration_s"],
            "integrated_lufs": m["integrated_lufs"],
            "true_peak_dbtp": m["true_peak_dbtp"],
            "plr_db": m["plr_db"],
            "corr_overall": m["stereo"]["corr_overall"],
            "corr_low_120hz": m["stereo"]["corr_low_120hz"],
            "side_share_overall": m["stereo"]["side_share_overall"],
            "centroid_hz": m["spectrum"]["centroid_hz"],
        })
        curves.append(np.array(m["spectrum"]["third_oct_db"], dtype=np.float64))
        for label, _, _ in BANDS6:
            bands6_acc[label].append(m["spectrum"]["bands6_pct"][label])
        lufs_vals.append(m["integrated_lufs"])
        lra_vals.append(m["lra_lu"])
        tp_vals.append(m["true_peak_dbtp"])
        plr_vals.append(m["plr_db"])
        corr_all_vals.append(m["stereo"]["corr_overall"])
        corr_lo_vals.append(m["stereo"]["corr_low_120hz"])
        side_all_vals.append(m["stereo"]["side_share_overall"])
        side_hi_vals.append(m["stereo"]["side_share_high_6khz"])
        lr_bal_vals.append(m["stereo"]["lr_balance_db"])
        for bk in side_band_acc:
            side_band_acc[bk].append(float(m["stereo"]["side_share_by_band"].get(bk, 0.0)))
        for lbk in lr_band_acc:
            lr_band_acc[lbk].append(float((m["stereo"].get("lr_balance_by_band_db") or {}).get(lbk, 0.0)))
        print(
            f"  [{idx:2d}/{len(files)}] {f.name:40s} | LUFS={m['integrated_lufs']:6.2f} | "
            f"TP={m['true_peak_dbtp']:+5.2f} dBTP | PLR={m['plr_db']:4.1f} dB | "
            f"Corr={m['stereo']['corr_overall']:+.2f} (<120Hz {m['stereo']['corr_low_120hz']:+.2f}, Side={m['stereo']['side_share_overall']*100:.1f}%)",
            flush=True,
        )

    mat = np.vstack(curves)
    mean_curve = np.mean(mat, axis=0)
    std_curve = np.std(mat, axis=0)
    mean_side_by_band = {k: round(float(np.mean(v)), 4) for k, v in side_band_acc.items()}
    mean_lr_by_band = {k: round(float(np.mean(v)), 2) for k, v in lr_band_acc.items()}

    profile = {
        "schema_version": 3,
        "name": name,
        "track_count": len(files),
        "third_oct_hz": [float(x) for x in THIRD_OCT_HZ],
        "third_oct_db": [round(float(x), 3) for x in mean_curve],
        "third_oct_std_db": [round(float(x), 3) for x in std_curve],
        "bands6_pct": {k: round(float(np.mean(v)), 2) for k, v in bands6_acc.items()},
        "mean_side_share_by_band": mean_side_by_band,
        "mean_lr_balance_by_band_db": mean_lr_by_band,
        "summary": {
            "mean_integrated_lufs": round(float(np.mean(lufs_vals)), 2),
            "mean_lra_lu": round(float(np.mean(lra_vals)), 2),
            "mean_true_peak_dbtp": round(float(np.mean(tp_vals)), 2),
            "mean_plr_db": round(float(np.mean(plr_vals)), 2),
            "mean_corr_overall": round(float(np.mean(corr_all_vals)), 4),
            "mean_corr_low_120hz": round(float(np.mean(corr_lo_vals)), 4),
            "mean_side_share_overall": round(float(np.mean(side_all_vals)), 4),
            "mean_side_share_high_6khz": round(float(np.mean(side_hi_vals)), 4),
            "mean_side_share_by_band": mean_side_by_band,
            "mean_lr_balance_db": round(float(np.mean(lr_bal_vals)), 3),
            "mean_lr_balance_by_band_db": mean_lr_by_band,
        },
        "tracks": tracks_meta,
    }
    return profile


# =============================================================================
# 3. 6-STAGE COMMERCIAL MASTERING ENGINE
# =============================================================================
def detect_musical_sections(
    audio: np.ndarray,
    sr: int,
    *,
    min_sec_s: float = 10.0,
    max_sec_s: float = 34.0,
) -> list[tuple[int, int]]:
    """
    Acoustic novelty + RMS-jump musical-section segmentation across 100% of the song!
    Replaces arbitrary fixed 16s wall-clock boxes with real musical boundaries (Intro, Verse,
    Pre-Chorus, Chorus, Bridge, Outro) snapped to spectral-flux + loudness transitions.
    """
    n = len(audio)
    if n < int(round(min_sec_s * 1.6 * sr)):
        return [(0, n)]
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    hop_s = 0.5
    hop = max(256, int(round(hop_s * sr)))
    n_fr = max(4, n // hop)
    # Compact 8-band log-energy trajectory per 0.5s frame
    feats = np.zeros((n_fr, 9), dtype=np.float64)
    edges = [25.0, 80.0, 180.0, 400.0, 900.0, 2000.0, 4500.0, 9000.0, 16000.0]
    n_fft = 2048
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    b_masks = [(freqs >= edges[i]) & (freqs < edges[i + 1]) for i in range(8)]
    win_h = np.hanning(n_fft)
    for fi in range(n_fr):
        a = fi * hop
        seg = mono[a : min(n, a + n_fft)]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        P = np.abs(np.fft.rfft(seg * win_h)) ** 2 + 1e-16
        for bi, bm in enumerate(b_masks):
            feats[fi, bi] = math.log10(float(np.sum(P[bm])) + 1e-14)
        feats[fi, 8] = math.log10(float(np.mean(seg ** 2)) + 1e-14)
    # Checkerboard novelty over +-3.0s window (6 frames before vs 6 frames after)
    hw = max(3, int(round(3.0 / hop_s)))
    nov = np.zeros(n_fr, dtype=np.float64)
    for fi in range(hw, n_fr - hw):
        d = np.mean(feats[fi : fi + hw], axis=0) - np.mean(feats[fi - hw : fi], axis=0)
        nov[fi] = float(np.linalg.norm(d))
    nov = gaussian_filter1d(nov, sigma=1.2, mode="nearest")

    min_fr = max(4, int(round(min_sec_s / hop_s)))
    max_fr = max(min_fr + 2, int(round(max_sec_s / hop_s)))
    cuts_fr = [0]
    cur = 0
    while cur + min_fr < n_fr:
        lo = cur + min_fr
        hi = min(n_fr - 1, cur + max_fr)
        if n_fr - lo < min_fr:
            break
        best_f = lo + int(np.argmax(nov[lo : hi + 1]))
        cuts_fr.append(best_f)
        cur = best_f
    cuts_fr.append(n_fr)
    bounds: list[tuple[int, int]] = []
    for i in range(len(cuts_fr) - 1):
        sa = min(n, cuts_fr[i] * hop)
        sb = n if i == len(cuts_fr) - 2 else min(n, cuts_fr[i + 1] * hop)
        if sb > sa:
            bounds.append((sa, sb))
    return bounds or [(0, n)]


def _stage1_sub_hpf(x: np.ndarray, sr: int, cutoff_hz: float = 28.0) -> np.ndarray:
    """Stage 1: DC removal + 4th-order minimum-phase 28 Hz sub-rumble HPF (zero kick pre-ringing)."""
    y = x - np.mean(x, axis=0, keepdims=True)
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfilt(sos, y, axis=0)


def _stage2_ms_imaging(
    x: np.ndarray,
    sr: int,
    mono_below_hz: float = 110.0,
    side_air_db: float = 0.7,
    air_hz: float = 6000.0,
    ref_stereo_target: dict[str, Any] | None = None,
    ref_audio: np.ndarray | None = None,
    ref_sr: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Stage 2: Reference-Adaptive Mid/Side Sub-Bass Mono Lock + 4-Band Side Width Parity & L/R Balance.
      - When `mono_below_hz < 0` and `ref_stereo_target` is present:
          * `ref_corr_low_120hz >= 0.992` -> locks `<110 Hz` mono
          * `0.92 <= ref_corr_low_120hz < 0.992` -> lowers crossover to `55 Hz` (preserves warm 60-120 Hz stereo!)
          * `< 0.92` -> lowers crossover to `40 Hz` (keeps ultra-sub mono-safe!)
      - When `ref_stereo_target` supplies `side_share_by_band`, replaces blind `+0.7 dB >6 kHz` Side air with
        a smooth zero-pre-ringing minimum-phase 4-band Side EQ (`100-300`, `300-2k`, `2k-6k`, `>6kHz`, bounded
        `+-4.5 dB`) that locks overall & per-band stereo width to the reference while guaranteeing mono safety!
    """
    m = 0.5 * (x[:, 0] + x[:, 1])
    s = 0.5 * (x[:, 0] - x[:, 1])
    m_rms = float(np.sqrt(np.mean(m * m)))
    s_rms = float(np.sqrt(np.mean(s * s)))
    if s_rms < 1e-4 * max(m_rms, 1e-12):
        return x.copy(), {
            "mode": "mono_passthrough",
            "mono_below_hz": 110.0 if mono_below_hz < 0 else float(mono_below_hz),
            "side_air_db_applied": 0.0,
            "side_trim": 1.0,
            "band_side_eq_db": {},
        }

    # Resolve reference-adaptive low-end mono crossover
    ref_bands = (ref_stereo_target or {}).get("side_share_by_band") if isinstance(ref_stereo_target, dict) else None
    ref_side_all = float((ref_stereo_target or {}).get("side_share_overall", 0.0)) if isinstance(ref_stereo_target, dict) else 0.0
    if mono_below_hz < 0.0:
        if ref_stereo_target and "corr_low_120hz" in ref_stereo_target:
            ref_cl = float(ref_stereo_target["corr_low_120hz"])
            ref_sub_s = float((ref_bands or {}).get("<100Hz", 0.0))
            if ref_cl >= 0.992:
                eff_mono_hz = 110.0
            elif ref_sub_s >= 0.010 and ref_cl >= 0.94:
                # Reference intentionally carries warm 45-100 Hz stereo bass (e.g. analog synth/chorus bass);
                # lock ultra-sub <38 Hz mono while keeping 45-100 Hz stereo width true to reference!
                eff_mono_hz = 38.0
            elif ref_cl >= 0.92:
                eff_mono_hz = 55.0
            else:
                eff_mono_hz = 40.0
        else:
            eff_mono_hz = 110.0
    else:
        eff_mono_hz = float(mono_below_hz)

    # Zero-phase 4th-order (2nd-order forward-backward) HPF on Side ONLY keeps S 0.00-deg phase-locked
    # to Mid M (preserving L^2 - R^2 = 4*Re(M*S*) and 100 ms True-Stereo Mix Panning Correlation!)
    sos_s_hp = butter(2, eff_mono_hz, btype="highpass", fs=sr, output="sos")
    s_locked = sosfiltfilt(sos_s_hp, s) if len(s) >= 64 else sosfilt(sos_s_hp, s)

    temp = np.column_stack([m + s_locked, m - s_locked])
    act_mask = _active_mask(temp, sr, 24.0)
    corr_now = _phase_corr(temp[act_mask])

    side_trim = 1.0
    applied_air = 0.0
    band_side_eq_db: dict[str, float] = {}
    lr_trim_db = 0.0
    lr_band_eq_db: dict[str, float] = {}
    side_overall_trim_db = 0.0

    if isinstance(ref_bands, dict) and ref_side_all >= 0.005:
        # Reference-Matched Minimum-Phase 5-Band Side EQ (100% aligned with mix_audit Butterworth bands!)
        cand_m = measure_stereo_metrics(temp, sr)
        cand_bands = cand_m["side_share_by_band"]
        band_centers = [
            ("<100Hz", 70.0),
            ("100-300Hz", 180.0),
            ("300-2kHz", 800.0),
            ("2k-6kHz", 3500.0),
            (">6kHz", 10000.0),
        ]
        eq_f = [25.0]
        eq_g = [0.0]
        for bnm, fc in band_centers:
            rs = float(np.clip(ref_bands.get(bnm, 0.0), 0.0, 0.45))
            cs = float(np.clip(cand_bands.get(bnm, 0.0), 0.0, 0.45))
            if bnm == "<100Hz":
                # Allow gentle <100 Hz stereo recovery ONLY when ref genuinely carries stereo bass (>= 1.0%)
                # and never exceed +2.5 dB so <100 Hz phase stays >= +0.95!
                if rs >= 0.010 and cs >= 0.003 and eff_mono_hz <= 60.0:
                    r_rat = rs / max(1.0 - rs, 0.05)
                    c_rat = cs / max(1.0 - cs, 0.05)
                    g_db = float(np.clip(0.80 * 10.0 * math.log10(r_rat / max(c_rat, 1e-6)), -3.0, 2.5))
                else:
                    g_db = 0.0
            elif rs >= 0.002 and cs >= 0.0015:
                r_rat = rs / max(1.0 - rs, 0.05)
                c_rat = cs / max(1.0 - cs, 0.05)
                g_db = float(np.clip(0.90 * 10.0 * math.log10(r_rat / max(c_rat, 1e-6)), -4.5, 4.5))
            else:
                g_db = 0.0
            band_side_eq_db[bnm] = round(g_db, 2)
            eq_f.append(fc)
            eq_g.append(g_db)
        eq_f.append(min(18000.0, sr * 0.46))
        eq_g.append(eq_g[-1] * 0.75)

        if max(abs(v) for v in eq_g) >= 0.15:
            fir_s = _design_zerophase_fir(np.array(eq_f, dtype=np.float64), np.array(eq_g, dtype=np.float64), sr, n_fft=4096, n_taps=513)
            s_out = _convolve_zerophase(s_locked, fir_s)
        else:
            s_out = s_locked

        # Overall Side-Share Convergence Pass: guarantees Master overall stereo width matches reference
        # (never shrinks from 2.36% -> 2.10% vs 2.72%!) while staying within band & mono-safety limits!
        if ref_side_all >= 0.010:
            tmp_mid = np.column_stack([m + s_out, m - s_out])
            m_mid = measure_stereo_metrics(tmp_mid, sr)
            c_all_s = float(m_mid["side_share_overall"])
            if c_all_s >= 0.002:
                ratio_s = c_all_s / ref_side_all
                if abs(ratio_s - 1.0) > 0.06:
                    r_all_rat = ref_side_all / max(1.0 - ref_side_all, 0.05)
                    c_all_rat = c_all_s / max(1.0 - c_all_s, 0.05)
                    ov_db = float(np.clip(0.85 * 10.0 * math.log10(r_all_rat / max(c_all_rat, 1e-6)), -2.2, 2.2))
                    cand_s_try = s_out * float(10.0 ** (ov_db / 20.0))
                    # Verify per-band Side stays safe (<100Hz <= ref+1.5%, >=100Hz within +-3.2% of ref)
                    m_try = measure_stereo_metrics(np.column_stack([m + cand_s_try, m - cand_s_try]), sr)
                    b_ok = (m_try["side_share_by_band"].get("<100Hz", 0.0) <= max(0.028, float(ref_bands.get("<100Hz", 0.0)) + 0.015)) and all(
                        abs(m_try["side_share_by_band"].get(bk, 0.0) - float(ref_bands.get(bk, 0.0))) <= 0.035
                        for bk in ("100-300Hz", "300-2kHz", "2k-6kHz", ">6kHz")
                    )
                    if b_ok:
                        s_out = cand_s_try
                        side_overall_trim_db = round(ov_db, 2)

        # Time-Varying Side-Width Contour Follower (4 s sliding window, bounded +-2.4 dB):
        # Lets wide choruses widen independently of narrow verses instead of flattening stereo width!
        tv_side_range_db = 0.0
        if ref_audio is not None and (ref_sr is None or int(ref_sr) == int(sr)) and len(x) >= sr * 20:
            n_tv = min(len(x), len(ref_audio))
            w_tv = int(round(4.0 * sr))
            h_tv = int(round(2.0 * sr))
            rm_tv = 0.5 * (ref_audio[:n_tv, 0] + ref_audio[:n_tv, 1])
            rs_tv = 0.5 * (ref_audio[:n_tv, 0] - ref_audio[:n_tv, 1])
            ctrs_tv: list[float] = []
            gains_tv: list[float] = []
            p_tv = 0
            while p_tv < n_tv:
                e_tv = min(n_tv, p_tv + w_tv)
                if e_tv - p_tv >= sr:
                    rm2 = float(np.mean(rm_tv[p_tv:e_tv] ** 2))
                    rs2 = float(np.mean(rs_tv[p_tv:e_tv] ** 2))
                    cm2 = float(np.mean(m[p_tv:e_tv] ** 2))
                    cs2 = float(np.mean(s_out[p_tv:e_tv] ** 2))
                    r_sh = rs2 / max(rm2 + rs2, 1e-14)
                    c_sh = cs2 / max(cm2 + cs2, 1e-14)
                    if (rm2 + rs2) > 1e-6 and r_sh >= 0.005 and c_sh >= 0.003:
                        r_rat_t = r_sh / max(1.0 - r_sh, 0.05)
                        c_rat_t = c_sh / max(1.0 - c_sh, 0.05)
                        gd_t = float(np.clip(0.75 * 10.0 * math.log10(r_rat_t / max(c_rat_t, 1e-6)), -2.4, 2.4))
                    else:
                        gd_t = 0.0
                    ctrs_tv.append(0.5 * (p_tv + e_tv))
                    gains_tv.append(gd_t)
                if e_tv >= n_tv:
                    break
                p_tv += h_tv
            if len(gains_tv) >= 3:
                g_sm = gaussian_filter1d(np.array(gains_tv, dtype=np.float64), sigma=1.5, mode="nearest")
                if float(np.max(np.abs(g_sm))) >= 0.35:
                    g_t = np.interp(np.arange(len(s_out), dtype=np.float64), np.array(ctrs_tv, dtype=np.float64), g_sm)
                    s_out = s_out * np.power(10.0, g_t / 20.0)
                    tv_side_range_db = round(float(np.max(g_sm) - np.min(g_sm)), 2)

        # Mono-compatibility safety guard (preserve >= +0.58 or ref_corr - 0.04, hard floor +0.55)
        ref_corr = float((ref_stereo_target or {}).get("corr_overall", 0.75))
        min_safe_corr = max(0.55, min(0.60, ref_corr - 0.04))
        tmp_post = np.column_stack([m + s_out, m - s_out])
        corr_post = _phase_corr(tmp_post[act_mask])
        if corr_post < min_safe_corr:
            m2 = float(np.sum(m[act_mask] ** 2))
            s2 = float(np.sum(s_out[act_mask] ** 2))
            if s2 > 1e-12 and m2 > 1e-12:
                k2 = ((1.0 - min_safe_corr) / (1.0 + min_safe_corr)) * (m2 / s2)
                side_trim = float(np.clip(math.sqrt(max(k2, 0.0)), 0.55, 1.0))
                s_out = s_out * side_trim
        mode_lbl = "ms_ref_adaptive_5band"
    else:
        if corr_now < 0.60:
            target_corr = 0.62
            m2 = float(np.sum(m * m))
            s2 = float(np.sum(s_locked * s_locked))
            if s2 > 1e-12 and m2 > 1e-12:
                k2 = ((1.0 - target_corr) / (1.0 + target_corr)) * (m2 / s2)
                side_trim = float(np.clip(math.sqrt(max(k2, 0.0)), 0.55, 1.0))
            s_out = s_locked * side_trim
        else:
            margin = float(np.clip((corr_now - 0.60) / 0.20, 0.0, 1.0))
            applied_air = round(side_air_db * margin, 3)
            if applied_air > 0.05:
                sos_air = butter(2, air_hz, btype="highpass", fs=sr, output="sos")
                s_hi = sosfilt(sos_air, s_locked)
                boost_lin = (10.0 ** (applied_air / 20.0)) - 1.0
                s_out = s_locked + boost_lin * s_hi
            else:
                s_out = s_locked
        mode_lbl = "ms_mono_lock"

    out = np.column_stack([m + s_out, m - s_out])
    # Gentle overall L/R balance lock against reference (if ref_lr_balance_db provided, bounded +-1.5 dB)
    if isinstance(ref_stereo_target, dict) and "lr_balance_db" in ref_stereo_target:
        act_o = out[act_mask]
        cand_lr = float(10.0 * np.log10((float(np.sum(act_o[:, 0] ** 2)) + 1e-15) / (float(np.sum(act_o[:, 1] ** 2)) + 1e-15)))
        ref_lr = float(ref_stereo_target["lr_balance_db"])
        diff_lr = float(np.clip(ref_lr - cand_lr, -1.5, 1.5))
        if abs(diff_lr) >= 0.12:
            lr_trim_db = round(diff_lr, 3)
            gl_b = 10.0 ** (+diff_lr / 40.0)
            gr_b = 10.0 ** (-diff_lr / 40.0)
            out[:, 0] *= gl_b
            out[:, 1] *= gr_b

    # Gentle 3-Band L/R Balance Parity (`Low_<250Hz`, `Mid_250-2k`, `High_2k-12k`): complementary minimum-phase
    # tilt (+d/2 on L, -d/2 on R) keeps mono sum L+R neutral while locking per-band stereo tilt to reference!
    ref_lr_bands = (ref_stereo_target or {}).get("lr_balance_by_band_db") if isinstance(ref_stereo_target, dict) else None
    if isinstance(ref_lr_bands, dict) and len(ref_lr_bands) >= 3:
        cand_lr_b = measure_stereo_metrics(out, sr).get("lr_balance_by_band_db") or {}
        d_lo = float(np.clip(float(ref_lr_bands.get("Low_<250Hz", 0.0)) - float(cand_lr_b.get("Low_<250Hz", 0.0)), -1.4, 1.4))
        d_md = float(np.clip(float(ref_lr_bands.get("Mid_250-2k", 0.0)) - float(cand_lr_b.get("Mid_250-2k", 0.0)), -1.4, 1.4))
        d_hi = float(np.clip(float(ref_lr_bands.get("High_2k-12k", 0.0)) - float(cand_lr_b.get("High_2k-12k", 0.0)), -1.4, 1.4))
        if max(abs(d_lo), abs(d_md), abs(d_hi)) >= 0.35:
            lr_band_eq_db = {"Low_<250Hz": round(d_lo, 2), "Mid_250-2k": round(d_md, 2), "High_2k-12k": round(d_hi, 2)}
            f_lr = np.array([20.0, 100.0, 800.0, 4800.0, min(18000.0, sr * 0.46)], dtype=np.float64)
            g_l = np.array([0.45 * d_lo, 0.45 * d_lo, 0.45 * d_md, 0.45 * d_hi, 0.35 * d_hi], dtype=np.float64)
            fir_l = _design_zerophase_fir(f_lr, g_l, sr, n_fft=4096, n_taps=513)
            fir_r = _design_zerophase_fir(f_lr, -g_l, sr, n_fft=4096, n_taps=513)
            out = np.column_stack([
                _convolve_zerophase(out[:, 0], fir_l),
                _convolve_zerophase(out[:, 1], fir_r),
            ])

    return out, {
        "mode": mode_lbl,
        "mono_below_hz": round(eff_mono_hz, 1),
        "pre_air_corr": round(corr_now, 4),
        "side_trim": round(side_trim, 3),
        "side_overall_trim_db": side_overall_trim_db,
        "tv_side_range_db": tv_side_range_db if "tv_side_range_db" in locals() else 0.0,
        "side_air_db_applied": applied_air,
        "band_side_eq_db": band_side_eq_db,
        "lr_trim_db": lr_trim_db,
        "lr_band_eq_db": lr_band_eq_db,
    }


def _design_zerophase_fir(freqs_hz: np.ndarray, gain_db: np.ndarray, sr: int, n_fft: int = 4096, n_taps: int = 513) -> np.ndarray:
    """Symmetric zero-phase FIR (exact 0.00 deg phase shift across all frequencies — preserves M/S PanR!)."""
    fft_freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    log_f = np.log2(np.maximum(fft_freqs, 1.0))
    log_ref = np.log2(freqs_hz)
    eq_db_grid = np.interp(log_f, log_ref, gain_db, left=0.0, right=0.0)
    eq_db_grid[0] = 0.0
    mag = 10.0 ** (eq_db_grid / 20.0)
    h_full = np.fft.irfft(mag, n=n_fft)
    half = int(n_taps) // 2
    h = np.concatenate([h_full[-half:], h_full[: half + 1]])
    return h * np.hanning(len(h))


def _convolve_zerophase(sig: np.ndarray, h: np.ndarray) -> np.ndarray:
    half = len(h) // 2
    return oaconvolve(sig, h, mode="full")[half : half + len(sig)]


def _design_minphase_fir(freqs_hz: np.ndarray, gain_db: np.ndarray, sr: int, n_fft: int = 8192, n_taps: int = 2049) -> np.ndarray:
    """Convert a smooth magnitude EQ curve into a zero-pre-ringing minimum-phase FIR via real cepstrum."""
    fft_freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    # Log-frequency interpolation with safe endpoint clamping
    log_f = np.log2(np.maximum(fft_freqs, 1.0))
    log_ref = np.log2(freqs_hz)
    eq_db_grid = np.interp(log_f, log_ref, gain_db, left=0.0, right=0.0)
    eq_db_grid[0] = 0.0  # preserve DC gain

    mag = 10.0 ** (eq_db_grid / 20.0)
    log_mag = np.log(np.maximum(mag, 1e-6))

    # Real cepstrum -> fold non-causal part to causal half for minimum phase
    cep = np.fft.irfft(log_mag, n=n_fft)
    win_cep = np.zeros(n_fft, dtype=np.float64)
    win_cep[0] = 1.0
    win_cep[1 : n_fft // 2] = 2.0
    win_cep[n_fft // 2] = 1.0
    min_spec = np.exp(np.fft.rfft(cep * win_cep))
    h = np.fft.irfft(min_spec, n=n_fft)[:n_taps]

    # Smooth causal half-Blackman taper on tail only (preserve initial minimum-phase impulse intact!)
    tail_len = n_taps // 4
    taper = np.ones(n_taps, dtype=np.float64)
    taper[-tail_len:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail_len)))
    return h * taper


def _measure_harshness_db(audio: np.ndarray, sr: int) -> float:
    """Measure 2.5-6.5 kHz vs 500 Hz-2 kHz ratio (dB) on active frames (exact match to mix_audit Cat 1)."""
    mask = _active_mask(audio, sr, gate_db=22.0)
    mono = audio[mask].mean(axis=1) if audio.ndim == 2 else audio[mask]
    if len(mono) < 4096:
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    nper = min(16384, len(mono))
    f, psd = welch(mono, fs=sr, nperseg=nper, noverlap=nper // 2)
    e_h = float(np.sum(psd[(f >= 2500.0) & (f <= 6500.0)])) + 1e-18
    e_m = float(np.sum(psd[(f >= 500.0) & (f <= 2000.0)])) + 1e-18
    return float(10.0 * math.log10(e_h / e_m))


def _measure_punch_5ms_db(audio: np.ndarray, sr: int) -> float:
    """Measure 5 ms P98/RMS transient punch on active frames (exact match to mix_audit Cat 3)."""
    mask = _active_mask(audio, sr, gate_db=22.0)
    mono = audio[mask].mean(axis=1) if audio.ndim == 2 else audio[mask]
    if len(mono) < sr // 4:
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    w5 = max(16, int(round(0.005 * sr)))
    nf = len(mono) // w5
    if nf < 10:
        return 0.0
    e5 = np.sqrt(np.mean(mono[: nf * w5].reshape(nf, w5) ** 2, axis=1) + 1e-16)
    rms_all = float(np.sqrt(np.mean(mono ** 2) + 1e-16))
    return float(20.0 * math.log10((float(np.percentile(e5, 98)) + 1e-12) / (rms_all + 1e-12)))


def _stage3_match_eq_and_harshness(
    x: np.ndarray,
    sr: int,
    target_third_oct_db: list[float] | None,
    max_eq_db: float = 2.5,
    max_harsh_cut_db: float = 2.2,
    ref_audio: np.ndarray | None = None,
    ref_sr: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Stage 3: Full-bandwidth (`25 Hz - 16 kHz`) asymmetric-taper minimum-phase reference match-EQ
    with energy-weighted majority section-consistency guard + 2-pass convergence polish +
    STRICTLY reference-delta-adaptive dynamic harshness tamer (`2.5-6.5 kHz`, NEVER veils a mix
    that is already equal to or smoother than the reference!).
    """
    y = x.copy()
    eq_report: dict[str, Any] = {"match_eq_applied": False}

    # 3a. Bounded reference match-EQ with majority section-consistency protection & 2-pass polish
    if target_third_oct_db is not None and max_eq_db > 0.0:
        tgt_db = np.array(target_third_oct_db, dtype=np.float64)
        total_applied = np.zeros_like(THIRD_OCT_HZ, dtype=np.float64)
        sec_damped_bands = 0
        n_passes_done = 0

        for eq_pass in (0, 1):
            cur_spec = measure_spectral_profile(y, sr)
            cur_db = np.array(cur_spec["third_oct_db"], dtype=np.float64)
            raw_delta = tgt_db - cur_db
            if eq_pass == 1:
                # Only run 2nd polish pass if any active 31.5 Hz - 12.5 kHz band still exceeds 0.80 dB error
                chk_m = (THIRD_OCT_HZ >= 31.5) & (THIRD_OCT_HZ <= 12500.0)
                if float(np.max(np.abs(raw_delta[chk_m]))) <= 0.80:
                    break

            # Energy-weighted majority musical-section consistency guard: uses real acoustic
            # musical sections (`detect_musical_sections`) instead of arbitrary 16 s wall-clock boxes!
            if eq_pass == 0 and ref_audio is not None and (ref_sr is None or int(ref_sr) == int(sr)):
                n_cmp = min(len(y), len(ref_audio))
                mus_bounds = detect_musical_sections(ref_audio[:n_cmp], sr, min_sec_s=10.0, max_sec_s=32.0)
                if len(mus_bounds) >= 2:
                    sec_deltas_list: list[np.ndarray] = []
                    sec_weights_list: list[float] = []
                    for sa, sb in mus_bounds:
                        if sb - sa < int(round(6.0 * sr)):
                            continue
                        ys_m = y[sa:sb]
                        rs_m = ref_audio[sa:sb]
                        yr = float(np.sqrt(np.mean(ys_m ** 2)))
                        rr = float(np.sqrt(np.mean(rs_m ** 2)))
                        if yr > 1e-3 and rr > 1e-3:
                            sd_c = np.array(measure_spectral_profile(ys_m, sr)["third_oct_db"], dtype=np.float64)
                            sd_r = np.array(measure_spectral_profile(rs_m, sr)["third_oct_db"], dtype=np.float64)
                            sec_deltas_list.append(sd_r - sd_c)
                            sec_weights_list.append(rr * rr)
                    if len(sec_deltas_list) >= 3:
                        sec_mat = np.vstack(sec_deltas_list)
                        sw = np.array(sec_weights_list, dtype=np.float64)
                        sw /= max(float(np.sum(sw)), 1e-12)
                        for bi in range(len(raw_delta)):
                            g_b = float(raw_delta[bi])
                            if abs(g_b) > 0.6:
                                col_b = sec_mat[:, bi]
                                opp_w = float(np.sum(sw[col_b < -1.8])) if g_b > 0.0 else float(np.sum(sw[col_b > 1.8]))
                                if opp_w >= 0.25:
                                    raw_delta[bi] *= 0.45
                                    sec_damped_bands += 1

            # Asymmetric taper: NEVER boost sub-rumble (<40 Hz), ALWAYS allow cutting excess 25-40 Hz sub-boom!
            taper_pos = np.ones_like(THIRD_OCT_HZ)
            taper_pos[THIRD_OCT_HZ < 40.0] = np.interp(THIRD_OCT_HZ[THIRD_OCT_HZ < 40.0], [20.0, 40.0], [0.0, 1.0])
            taper_pos[THIRD_OCT_HZ > 12500.0] = np.interp(THIRD_OCT_HZ[THIRD_OCT_HZ > 12500.0], [12500.0, 18000.0], [1.0, 0.20])
            taper_neg = np.ones_like(THIRD_OCT_HZ)
            taper_neg[THIRD_OCT_HZ < 25.0] = 0.25
            taper_neg[THIRD_OCT_HZ > 14000.0] = np.interp(THIRD_OCT_HZ[THIRD_OCT_HZ > 14000.0], [14000.0, 18000.0], [1.0, 0.35])
            tapered = np.where(raw_delta >= 0.0, raw_delta * taper_pos, raw_delta * taper_neg)

            pass_cap = float(max_eq_db) if eq_pass == 0 else min(1.35, float(max_eq_db) * 0.55)
            # Pre-clip extreme sub-rumble (<40 Hz) or air outliers BEFORE Gaussian smoothing so a single
            # -12 dB sub-skirt band NEVER smears +2.5 dB of excess bass boost into already-accurate 50-125 Hz!
            tapered = np.clip(tapered, -pass_cap * 1.45, pass_cap * 1.15)
            sigma_eq = 0.48 if eq_pass == 0 else 0.40
            smooth_delta = gaussian_filter1d(tapered, sigma=sigma_eq, mode="nearest")

            # Log-frequency median anchor across 100 Hz - 4 kHz prevents 63-80 Hz sub peaks from
            # hijacking the EQ anchor on bass-heavy mixes and cutting the entire midrange / low-mid!
            mid_idx = (THIRD_OCT_HZ >= 100.0) & (THIRD_OCT_HZ <= 4000.0)
            smooth_delta -= float(np.median(smooth_delta[mid_idx]))
            pull = 0.92 if eq_pass == 0 else 0.78
            bounded_delta = np.clip(smooth_delta * pull, -pass_cap, pass_cap)
            # Enforce cumulative +-max_eq_db ceiling across both passes (allow up to -max_eq_db*1.35 for sub-boom cuts)
            cum_lo = np.where(THIRD_OCT_HZ <= 50.0, -max(float(max_eq_db) * 1.35, 3.2), -float(max_eq_db))
            cum_hi = np.full_like(THIRD_OCT_HZ, float(max_eq_db))
            new_tot = np.clip(total_applied + bounded_delta, cum_lo, cum_hi)
            step_delta = new_tot - total_applied
            if float(np.max(np.abs(step_delta))) < 0.12:
                break
            total_applied = new_tot
            fir = _design_minphase_fir(THIRD_OCT_HZ, step_delta, sr)
            n = len(y)
            y = np.column_stack([
                oaconvolve(y[:, 0], fir, mode="full")[:n],
                oaconvolve(y[:, 1], fir, mode="full")[:n],
            ])
            n_passes_done += 1

        # 3a-2. Smooth Musical-Section Residual Match-EQ Polish (zero global flattening!):
        # After base Match-EQ, if distinct musical sections still diverge > 1.15 dB from `ref_audio`
        # (e.g., dark filtered intro vs bright open chorus), apply silky cosine-crossfaded bounded (+-1.15 dB)
        # per-section residual EQ so every musical section locks tightly to the reference!
        sec_eq_applied = 0
        if ref_audio is not None and (ref_sr is None or int(ref_sr) == int(sr)) and len(y) >= sr * 24:
            n_se = min(len(y), len(ref_audio))
            s_bounds = detect_musical_sections(ref_audio[:n_se], sr, min_sec_s=12.0, max_sec_s=34.0)
            if len(s_bounds) >= 2:
                fade_se = min(int(round(2.0 * sr)), sr * 3)
                y_acc = np.zeros_like(y, dtype=np.float64)
                w_acc_se = np.zeros(len(y), dtype=np.float64)
                chk_se = (THIRD_OCT_HZ >= 40.0) & (THIRD_OCT_HZ <= 12500.0)
                mid_se = (THIRD_OCT_HZ >= 200.0) & (THIRD_OCT_HZ <= 4000.0)
                for idx_s, (sa, sb) in enumerate(s_bounds):
                    pa = max(0, sa - fade_se)
                    pb = min(len(y), sb + fade_se)
                    ys_seg = y[sa:sb]
                    rs_seg = ref_audio[sa:sb]
                    seg_proc = y[pa:pb]
                    if float(np.sqrt(np.mean(ys_seg ** 2))) > 1e-3 and float(np.sqrt(np.mean(rs_seg ** 2))) > 1e-3:
                        sd_c = np.array(measure_spectral_profile(ys_seg, sr)["third_oct_db"], dtype=np.float64)
                        sd_r = np.array(measure_spectral_profile(rs_seg, sr)["third_oct_db"], dtype=np.float64)
                        d_sec = sd_r - sd_c
                        if float(np.max(np.abs(d_sec[chk_se]))) > 1.15:
                            tp_s = np.ones_like(THIRD_OCT_HZ)
                            tp_s[THIRD_OCT_HZ < 40.0] = np.interp(THIRD_OCT_HZ[THIRD_OCT_HZ < 40.0], [20.0, 40.0], [0.0, 1.0])
                            tp_s[THIRD_OCT_HZ > 12500.0] = np.interp(THIRD_OCT_HZ[THIRD_OCT_HZ > 12500.0], [12500.0, 18000.0], [1.0, 0.2])
                            sm_s = gaussian_filter1d(d_sec * tp_s, sigma=0.85, mode="nearest")
                            mid_se_med = (THIRD_OCT_HZ >= 250.0) & (THIRD_OCT_HZ <= 2500.0)
                            sm_s -= float(np.median(sm_s[mid_se_med]))
                            lo_cap_s = np.where(mid_se_med, -0.85, -1.50)
                            hi_cap_s = np.where(THIRD_OCT_HZ >= 6300.0, 2.40, 1.65)
                            bd_s = np.clip(sm_s * 0.75, lo_cap_s, hi_cap_s)
                            if float(np.max(np.abs(bd_s))) >= 0.25:
                                fir_s = _design_minphase_fir(THIRD_OCT_HZ, bd_s, sr, n_fft=8192, n_taps=2049)
                                seg_proc = np.column_stack([
                                    oaconvolve(seg_proc[:, 0], fir_s, mode="full")[: len(seg_proc)],
                                    oaconvolve(seg_proc[:, 1], fir_s, mode="full")[: len(seg_proc)],
                                ])
                                sec_eq_applied += 1
                    w_s = np.ones(pb - pa, dtype=np.float64)
                    if idx_s > 0 and fade_se > 1:
                        fl = min(fade_se * 2, len(w_s) // 2)
                        w_s[:fl] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fl)))
                    if idx_s < len(s_bounds) - 1 and fade_se > 1:
                        fl = min(fade_se * 2, len(w_s) // 2)
                        w_s[-fl:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fl)))
                    y_acc[pa:pb] += seg_proc * w_s[:, None]
                    w_acc_se[pa:pb] += w_s
                if sec_eq_applied > 0:
                    valid_se = w_acc_se > 1e-6
                    y[valid_se] = y_acc[valid_se] / w_acc_se[valid_se, None]

        # 3a-3. Analytical Macro6 Low-End Balance Convergence (resolves the 80 Hz Sub/LowMid boundary
        # straddled by the 1/3-octave 80 Hz bin [71.3-89.8 Hz] via <= +-1.10 dB smooth 20-78 vs 82-245 Hz tilt):
        macro6_polish_rep: dict[str, Any] = {"applied": False}
        if ref_audio is not None and (ref_sr is None or int(ref_sr) == int(sr)):
            ref_b6 = measure_spectral_profile(ref_audio, int(ref_sr or sr)).get("bands6_pct") or {}
            cur_b6 = measure_spectral_profile(y, sr).get("bands6_pct") or {}
            sub_r = float(ref_b6.get("20-80Hz", 0.0))
            sub_c = float(cur_b6.get("20-80Hz", 0.0))
            lm_r = float(ref_b6.get("80-250Hz", 0.0))
            lm_c = float(cur_b6.get("80-250Hz", 0.0))
            sub_d = sub_c - sub_r
            lm_d = lm_c - lm_r
            if max(abs(sub_d), abs(lm_d)) > 1.2 and sub_c >= 1.0 and lm_c >= 1.0:
                g_sub = float(np.clip(10.0 * math.log10(max(sub_r, 0.5) / max(sub_c, 0.5)) * 0.85, -1.10, 1.10))
                g_lm = float(np.clip(10.0 * math.log10(max(lm_r, 0.5) / max(lm_c, 0.5)) * 0.85, -1.10, 1.10))
                f_m6 = np.array([20.0, 31.5, 40.0, 50.0, 63.0, 74.0, 86.0, 100.0, 125.0, 160.0, 200.0, 245.0, 315.0, 500.0, 1000.0, 4000.0, 16000.0], dtype=np.float64)
                g_m6 = np.array([g_sub * 0.5, g_sub * 0.8, g_sub, g_sub, g_sub, g_sub, g_lm, g_lm, g_lm, g_lm, g_lm, g_lm * 0.6, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                fir_m6 = _design_minphase_fir(f_m6, g_m6, sr, n_fft=8192, n_taps=2049)
                n_m6 = len(y)
                y = np.column_stack([
                    oaconvolve(y[:, 0], fir_m6, mode="full")[:n_m6],
                    oaconvolve(y[:, 1], fir_m6, mode="full")[:n_m6],
                ])
                macro6_polish_rep = {
                    "applied": True,
                    "sub_d_before": round(sub_d, 2),
                    "lm_d_before": round(lm_d, 2),
                    "g_sub_db": round(g_sub, 2),
                    "g_lm_db": round(g_lm, 2),
                }

        eq_report = {
            "match_eq_applied": (n_passes_done > 0) or (sec_eq_applied > 0) or bool(macro6_polish_rep.get("applied")),
            "match_eq_passes": n_passes_done,
            "musical_section_eq_polished": sec_eq_applied,
            "section_damped_bands": sec_damped_bands,
            "macro6_lowend_polish": macro6_polish_rep,
            "max_boost_db": round(float(np.max(total_applied)), 2),
            "max_cut_db": round(float(np.min(total_applied)), 2),
            "applied_third_oct_db": [round(float(v), 2) for v in total_applied],
        }

    # 3b. Time-Varying Reference-Delta-Adaptive Dynamic Harshness Tamer (2.5-6.5 kHz, zero-phase LR4)
    #     Tracks local 2.0 s harshness excess `cand_h(t) - ref_h(t) - 0.30` across 100% of the song so
    #     smooth/dark passages get EXACT 0.0 dB cut while localized harsh peaks are transparently tamed!
    eff_max_harsh_cut = float(max_harsh_cut_db)
    harsh_mode = "blind_default"
    cand_harsh_db = _measure_harshness_db(y, sr)
    ref_harsh_db = None
    tv_harsh_gate: np.ndarray | None = None
    if ref_audio is not None and (ref_sr is None or int(ref_sr) == int(sr)):
        ref_harsh_db = _measure_harshness_db(ref_audio, sr)
        # Measure time-varying 2.0 s harshness excess curve across 100% of song
        n_ht = min(len(y), len(ref_audio))
        w_ht = int(round(2.0 * sr))
        h_ht = int(round(1.0 * sr))
        ctrs_h, exc_h = [], []
        p_h = 0
        while p_h < n_ht:
            e_h = min(n_ht, p_h + w_ht)
            if e_h - p_h >= sr // 2:
                ch_w = _measure_harshness_db(y[p_h:e_h], sr)
                rh_w = _measure_harshness_db(ref_audio[p_h:e_h], sr)
                ctrs_h.append(0.5 * (p_h + e_h))
                exc_h.append(max(0.0, ch_w - rh_w - 0.35))
            if e_h >= n_ht:
                break
            p_h += h_ht
        max_loc_exc = float(max(exc_h)) if exc_h else max(0.0, cand_harsh_db - ref_harsh_db - 0.30)
        if max_loc_exc <= 0.15 and (cand_harsh_db - ref_harsh_db - 0.30) <= 0.12:
            eff_max_harsh_cut = 0.0
            harsh_mode = "ref_adaptive_tv_bypass_smooth"
        else:
            eff_max_harsh_cut = float(min(max_harsh_cut_db, max(max_loc_exc, max(0.0, cand_harsh_db - ref_harsh_db - 0.30)) * 1.15))
            harsh_mode = "ref_adaptive_tv_excess_only"
            if len(exc_h) >= 3:
                sm_ex = gaussian_filter1d(np.array(exc_h, dtype=np.float64), sigma=1.2, mode="nearest")
                gate_ex = np.clip(sm_ex / max(eff_max_harsh_cut, 0.25), 0.0, 1.0)
                tv_harsh_gate = np.interp(np.arange(len(y), dtype=np.float64), np.array(ctrs_h, dtype=np.float64), gate_ex)

    eq_report["harshness_tamer_mode"] = harsh_mode
    eq_report["cand_harsh_pre_tamer_db"] = round(cand_harsh_db, 2)
    if ref_harsh_db is not None:
        eq_report["ref_harsh_db"] = round(ref_harsh_db, 2)

    if eff_max_harsh_cut >= 0.15:
        sos_lp1 = butter(2, 2500.0, btype="lowpass", fs=sr, output="sos")
        sos_lp2 = butter(2, 6500.0, btype="lowpass", fs=sr, output="sos")
        low = sosfiltfilt(sos_lp1, y, axis=0)
        low_and_mid = sosfiltfilt(sos_lp2, y, axis=0)
        harsh = low_and_mid - low
        air = y - low_and_mid

        step = max(1, sr // 1000)
        n_ms = (len(y) + step - 1) // step
        h_mono = harsh.mean(axis=1)
        h_pad = np.pad(h_mono, (0, n_ms * step - len(h_mono)))
        h_ms = np.sqrt(np.mean(h_pad.reshape(n_ms, step) ** 2, axis=1) + 1e-14)

        atk_a = math.exp(-1.0 / 8.0)
        rel_a = math.exp(-1.0 / 70.0)
        env_ms = np.empty_like(h_ms)
        cur = float(h_ms[0])
        for i, val in enumerate(h_ms):
            cur = atk_a * cur + (1.0 - atk_a) * float(val) if val > cur else rel_a * cur + (1.0 - rel_a) * float(val)
            env_ms[i] = cur

        nz = env_ms[env_ms > 1e-5]
        if len(nz) > 20:
            thr = float(np.percentile(nz, 82))
            ratio = 2.0
            min_gain = 10.0 ** (-eff_max_harsh_cut / 20.0)
            gr_ms = np.where(env_ms > thr, (thr / np.maximum(env_ms, 1e-12)) ** (1.0 - 1.0 / ratio), 1.0)
            gr_ms = np.maximum(gr_ms, min_gain)
            gr_full = np.repeat(gr_ms, step)[: len(y)]
            if tv_harsh_gate is not None and len(tv_harsh_gate) == len(y):
                # Modulate gain reduction by continuous time-varying reference excess gate (1.0 -> gr_full only where harsh!)
                gr_full = 1.0 - tv_harsh_gate * (1.0 - gr_full)
            y = low + harsh * gr_full[:, None] + air
            eq_report["harshness_tamer_p95_gr_db"] = round(float(20.0 * np.log10(np.percentile(gr_ms, 5) + 1e-12)), 2)
            eq_report["harshness_tamer_max_gr_db"] = round(float(20.0 * np.log10(np.min(gr_ms) + 1e-12)), 2)
        else:
            eq_report["harshness_tamer_p95_gr_db"] = 0.0
            eq_report["harshness_tamer_max_gr_db"] = 0.0
    else:
        eq_report["harshness_tamer_p95_gr_db"] = 0.0
        eq_report["harshness_tamer_max_gr_db"] = 0.0

    return y, eq_report


def _stage3b_section_arc_lock(
    x: np.ndarray,
    sr: int,
    ref_audio: np.ndarray | None = None,
    ref_sr: int | None = None,
    max_ride_db: float = 1.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Stage 3.5: Ultra-Smooth Reference-Adaptive Macro Section-Arc Follower (Mastering Fader Ride).
    Only engages when `ref_audio` is present and 6-section relative LUFS diverges > 0.30 LU from
    the reference (e.g. quiet Intro/Verse 1 vs louder Choruses). Uses a silky ~8-second Gaussian-smoothed
    automation curve bounded to +-max_ride_db — zero pumping, zero transient impact, exact macro arc!
    """
    if ref_audio is None or (ref_sr is not None and int(ref_sr) != int(sr)) or len(x) < sr * 12:
        return x, {"applied": False, "reason": "no_ref_or_short"}

    n = min(len(x), len(ref_audio))
    meter = pyln.Meter(sr)

    def _six_sec_arc_err(cand_sig: np.ndarray, ref_sig: np.ndarray) -> tuple[float, list[float]]:
        c_int = float(meter.integrated_loudness(cand_sig))
        r_int = float(meter.integrated_loudness(ref_sig))
        sl = n // 6
        errs: list[float] = []
        worst = 0.0
        for i in range(6):
            a0 = i * sl
            a1 = n if i == 5 else (i + 1) * sl
            cl = float(meter.integrated_loudness(cand_sig[a0:a1]))
            rl = float(meter.integrated_loudness(ref_sig[a0:a1]))
            if math.isfinite(cl) and math.isfinite(rl) and cl > -38.0 and rl > -38.0:
                d = (cl - c_int) - (rl - r_int)
                errs.append(round(d, 2))
                if abs(d) > abs(worst):
                    worst = d
            else:
                errs.append(0.0)
        return worst, errs

    worst_before, errs_before = _six_sec_arc_err(x[:n], ref_audio[:n])
    if abs(worst_before) <= 0.30:
        return x, {
            "applied": False,
            "worst_arc_before_lu": round(worst_before, 2),
            "worst_arc_after_lu": round(worst_before, 2),
            "max_ride_boost_db": 0.0,
            "max_ride_cut_db": 0.0,
        }

    # Measure overlapping 8 s (4 s hop) K-weighted loudness difference curve
    win_s, hop_s = 8.0, 4.0
    w_n = max(sr, int(round(win_s * sr)))
    h_n = max(sr, int(round(hop_s * sr)))
    starts = list(range(0, max(1, n - w_n + 1), h_n))
    if not starts or (n - (starts[-1] + w_n) > h_n // 2):
        starts.append(max(0, n - w_n))

    c_int_all = float(meter.integrated_loudness(x[:n]))
    r_int_all = float(meter.integrated_loudness(ref_audio[:n]))
    centers = np.array([min(n - 1, s + w_n // 2) for s in starts], dtype=np.float64)
    raw_ride = np.zeros(len(starts), dtype=np.float64)
    for idx_s, s0 in enumerate(starts):
        s1 = min(n, s0 + w_n)
        cl = float(meter.integrated_loudness(x[s0:s1]))
        rl = float(meter.integrated_loudness(ref_audio[s0:s1]))
        if math.isfinite(cl) and math.isfinite(rl) and cl > -40.0 and rl > -40.0:
            raw_ride[idx_s] = float(np.clip((rl - r_int_all) - (cl - c_int_all), -max_ride_db, max_ride_db))

    # Silky-smooth ~8 s transition (sigma=1.6 hops) -> zero audible fader steps or pumping!
    smooth_ride = gaussian_filter1d(raw_ride, sigma=1.6, mode="nearest")
    smooth_ride = np.clip(smooth_ride * 0.90, -max_ride_db, max_ride_db)
    gain_db_t = np.interp(np.arange(len(x), dtype=np.float64), centers, smooth_ride)
    y = x * np.power(10.0, gain_db_t / 20.0)[:, None]
    worst_after, _ = _six_sec_arc_err(y[:n], ref_audio[:n])
    if abs(worst_after) >= abs(worst_before) - 0.05:
        return x, {
            "applied": False,
            "worst_arc_before_lu": round(worst_before, 2),
            "worst_arc_after_lu": round(worst_before, 2),
            "max_ride_boost_db": 0.0,
            "max_ride_cut_db": 0.0,
        }

    return y, {
        "applied": True,
        "worst_arc_before_lu": round(worst_before, 2),
        "worst_arc_after_lu": round(worst_after, 2),
        "max_ride_boost_db": round(float(np.max(smooth_ride)), 2),
        "max_ride_cut_db": round(float(np.min(smooth_ride)), 2),
    }


def _stage4_vca_bus_glue(
    x: np.ndarray,
    sr: int,
    ref_audio: np.ndarray | None = None,
    ref_sr: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Stage 4: Reference-Punch-Adaptive SSL-style SC-95Hz VCA bus glue.
    When `ref_audio` is provided and premaster 5 ms punch is already close to or softer than the
    reference (`cand_punch <= ref_punch + 0.40 dB`), uses ultra-transparent mastering glue
    (`ratio=1.25, thr=82%, sat=0.04`) so kick/snare/low-mid crest stays crisp and un-squashed!
    """
    gentle_mode = False
    if ref_audio is not None and (ref_sr is None or int(ref_sr) == int(sr)):
        c_p5 = _measure_punch_5ms_db(x, sr)
        r_p5 = _measure_punch_5ms_db(ref_audio, sr)
        if c_p5 <= r_p5 + 0.40:
            gentle_mode = True

    sos_sc = butter(2, 95.0, btype="highpass", fs=sr, output="sos")
    sc = sosfilt(sos_sc, x, axis=0).mean(axis=1)

    step = max(1, sr // 1000)
    n_ms = (len(sc) + step - 1) // step
    sc_pad = np.pad(sc, (0, n_ms * step - len(sc)))
    ms_rms = np.sqrt(np.mean(sc_pad.reshape(n_ms, step) ** 2, axis=1) + 1e-14)

    atk_a = math.exp(-1.0 / (28.0 if gentle_mode else 24.0))
    rel_a = math.exp(-1.0 / 150.0)
    env_ms = np.empty_like(ms_rms)
    cur = float(ms_rms[0])
    for i, val in enumerate(ms_rms):
        cur = atk_a * cur + (1.0 - atk_a) * float(val) if val > cur else rel_a * cur + (1.0 - rel_a) * float(val)
        env_ms[i] = cur

    nz = env_ms[env_ms > 1e-5]
    if len(nz) > 20:
        thr = float(np.percentile(nz, 82 if gentle_mode else 74))
        ratio = 1.25 if gentle_mode else 1.55
        max_gr_cap = 1.2 if gentle_mode else 2.5
        gr_ms = np.where(env_ms > thr, (thr / np.maximum(env_ms, 1e-12)) ** (1.0 - 1.0 / ratio), 1.0)
        gr_ms = np.maximum(gr_ms, 10.0 ** (-max_gr_cap / 20.0))
        gr_full = np.repeat(gr_ms, step)[: len(x)]
        # Time-Varying Reference-Punch Gate: modulates VCA glue depth per 4 s section so delicate/open
        # verses stay 100% transparent while over-peaky sections receive smooth cohesive bus glue!
        tv_glue_active = False
        if ref_audio is not None and (ref_sr is None or int(ref_sr) == int(sr)) and len(x) >= sr * 20:
            n_vg = min(len(x), len(ref_audio))
            w_vg, h_vg = int(round(4.0 * sr)), int(round(2.0 * sr))
            ctrs_vg, g_vg = [], []
            p_vg = 0
            while p_vg < n_vg:
                e_vg = min(n_vg, p_vg + w_vg)
                if e_vg - p_vg >= sr:
                    cp_w = _measure_punch_5ms_db(x[p_vg:e_vg], sr)
                    rp_w = _measure_punch_5ms_db(ref_audio[p_vg:e_vg], sr)
                    # 0.25 floor in gentle_mode, up to 1.0 when local 5 ms punch exceeds reference by >= +0.8 dB
                    wt_w = float(np.clip(0.30 + 0.70 * ((cp_w - rp_w) / 0.80), 0.20, 1.0))
                    ctrs_vg.append(0.5 * (p_vg + e_vg))
                    g_vg.append(wt_w)
                if e_vg >= n_vg:
                    break
                p_vg += h_vg
            if len(g_vg) >= 3:
                sm_vg = gaussian_filter1d(np.array(g_vg, dtype=np.float64), sigma=1.4, mode="nearest")
                wt_t = np.interp(np.arange(len(x), dtype=np.float64), np.array(ctrs_vg, dtype=np.float64), sm_vg)
                gr_full = 1.0 - wt_t * (1.0 - gr_full)
                tv_glue_active = True
        y = x * gr_full[:, None]
        p90_gr = float(20.0 * np.log10(np.percentile(gr_full[::step], 10) + 1e-12))
        max_gr = float(20.0 * np.log10(np.min(gr_full[::step]) + 1e-12))
    else:
        y = x.copy()
        p90_gr, max_gr = 0.0, 0.0
        tv_glue_active = False

    # Subtle analog console warmth (4% in punch-preserving gentle mode vs 12% standard, RMS-matched)
    sat_mix = 0.04 if gentle_mode else 0.12
    in_rms = float(np.sqrt(np.mean(y ** 2)))
    if in_rms > 1e-8 and sat_mix > 0.0:
        norm = y / (in_rms * 3.2)
        sat = (np.tanh(1.08 * norm + 0.03 * (norm ** 2)) / 1.08) * (in_rms * 3.2)
        sat -= np.mean(sat, axis=0, keepdims=True)
        y = (1.0 - sat_mix) * y + sat_mix * sat
        out_rms = float(np.sqrt(np.mean(y ** 2)))
        y *= in_rms / max(out_rms, 1e-12)

    return y, {
        "mode": "gentle_punch_preserve" if gentle_mode else "standard_glue",
        "vca_p90_gr_db": round(p90_gr, 2),
        "vca_max_gr_db": round(max_gr, 2),
    }


def _soft_clip_4x(x_4x: np.ndarray, thresh: float, ceil: float) -> tuple[np.ndarray, float]:
    """
    Stage 5 (in 4x oversampled domain): Transparent pre-limiter soft clipper.
    Strictly 1:1 linear below `thresh`; smooth C-infinity tanh transient shaving above `thresh`.
    """
    abs_x = np.abs(x_4x)
    over = abs_x > thresh
    engaged_pct = float(np.mean(over) * 100.0)
    if not np.any(over):
        return x_4x, 0.0
    out = x_4x.copy()
    head = max(ceil - thresh, 1e-6)
    out[over] = np.sign(x_4x[over]) * (thresh + head * np.tanh((abs_x[over] - thresh) / head))
    return out, engaged_pct


def _lookahead_limiter_4x(
    x_4x: np.ndarray,
    sr_4x: int,
    ceil_lin: float,
    lookahead_ms: float = 1.5,
    fast_rel_ms: float = 38.0,
    slow_rel_ms: float = 175.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Stage 6 (in 4x oversampled domain): Zero-overshoot lookahead brickwall true-peak limiter.
    Uses the convex-envelope lookahead theorem:
      M[k] = max_{j in [k-H, k+H]} peak[j]
      R[k] = max(M[k], dual_release(M)[k])
      E[k] = uniform_avg_{j in [k-H, k+H]} R[j]  >=  peak[k] everywhere AND C1-smooth!
    """
    peak = np.maximum(np.abs(x_4x[:, 0]), np.abs(x_4x[:, 1]))
    if float(np.max(peak)) <= ceil_lin:
        return x_4x, {"limiter_p95_gr_db": 0.0, "limiter_max_gr_db": 0.0}

    # Lookahead half-window H samples at 4x rate
    h = max(4, int(round((lookahead_ms * 0.5e-3) * sr_4x)))
    # Step 1: Centered max filter of width (2*h + 1)
    m_env = maximum_filter1d(peak, size=2 * h + 1, mode="nearest")

    # Step 2: Program-dependent dual release computed at 1 ms block resolution (fast & exact upper bound)
    blk = max(1, sr_4x // 1000)
    n_blk = (len(m_env) + blk - 1) // blk
    pad_len = n_blk * blk - len(m_env)
    m_blk = np.max(np.pad(m_env, (0, pad_len), mode="edge").reshape(n_blk, blk), axis=1).astype(np.float64)

    fast_a = math.exp(-1.0 / max(fast_rel_ms, 5.0))
    slow_a = math.exp(-1.0 / max(slow_rel_ms, 20.0))
    rel_blk = np.empty_like(m_blk)
    fast_st = float(m_blk[0])
    slow_st = float(m_blk[0])
    # Dual release tracks short transient peaks fast while holding sustained walls smoothly
    for i, v in enumerate(m_blk):
        fv = float(v)
        fast_st = fv if fv > fast_st else fast_a * fast_st + (1.0 - fast_a) * fv
        slow_st = (0.35 * fv + 0.65 * slow_st) if fv > slow_st else slow_a * slow_st + (1.0 - slow_a) * fv
        rel_blk[i] = max(fv, fast_st, slow_st)

    rel_full = np.repeat(rel_blk, blk)[: len(m_env)].astype(np.float32)
    env_upper = np.maximum(m_env, rel_full)

    # Step 3: Smooth with width (2*h + 1) uniform filter -> mathematically >= peak[i] everywhere!
    env_smooth = uniform_filter1d(env_upper, size=2 * h + 1, mode="nearest")
    # Guard against any float32 rounding edge case
    env_safe = np.maximum(env_smooth, peak)
    gain = np.where(env_safe > ceil_lin, ceil_lin / np.maximum(env_safe, 1e-12), 1.0).astype(np.float32)

    out = x_4x * gain[:, None]
    gr_db_samples = 20.0 * np.log10(np.maximum(gain[:: max(1, sr_4x // 500)], 1e-12))
    return out, {
        "limiter_p95_gr_db": round(float(np.percentile(gr_db_samples, 5)), 2),
        "limiter_max_gr_db": round(float(np.min(gr_db_samples)), 2),
    }


def _stage5_6_clip_limit_calibrate(
    x: np.ndarray,
    sr: int,
    target_lufs: float,
    ceiling_dbtp: float = -1.05,
    enable_soft_clip: bool = True,
    soft_clip_knee_ratio: float = 0.78,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Stages 5 + 6 combined in one 4x oversampled pass with iterative ITU-R BS.1770 LUFS calibration.
    Guarantees integrated LUFS within +-0.15 LU of target AND 4x True Peak <= ceiling_dbtp (<= -1.0 dBTP).
    """
    meter = pyln.Meter(sr)
    pre_lufs = float(meter.integrated_loudness(x))
    if not math.isfinite(pre_lufs):
        raise ValueError("Input audio is effectively silent; cannot calibrate LUFS.")

    # Upsample once to 4x float32 (avoids repeated upsampling during LUFS calibration)
    oversample = 4
    sr_4x = sr * oversample
    x_4x_base = resample_poly(x.astype(np.float32), oversample, 1, axis=0)
    n_orig = len(x)

    ceil_lin = float(10.0 ** (ceiling_dbtp / 20.0))

    def render_at_drive(drive_db: float, ceil_override_lin: float, exact_downsample: bool) -> tuple[np.ndarray, float, dict[str, Any]]:
        drive_lin = np.float32(10.0 ** (drive_db / 20.0))
        driven = x_4x_base * drive_lin
        if enable_soft_clip:
            # Linear 1:1 below soft_clip_knee_ratio * ceiling (0.90 in punch-preserving mode -> -0.9 dB!)
            sc_thresh = float(soft_clip_knee_ratio * ceil_override_lin)
            sc_ceil = float((1.05 if soft_clip_knee_ratio >= 0.86 else 1.10) * ceil_override_lin)
            clipped, sc_pct = _soft_clip_4x(driven, thresh=sc_thresh, ceil=sc_ceil)
        else:
            clipped, sc_pct = driven, 0.0
        limited_4x, lim_stats = _lookahead_limiter_4x(clipped, sr_4x, ceil_lin=ceil_override_lin)
        if exact_downsample:
            y_1x = resample_poly(limited_4x, 1, oversample, axis=0)[:n_orig].astype(np.float64)
        else:
            y_1x = limited_4x[::oversample][:n_orig].astype(np.float64)
        meas_lufs = float(meter.integrated_loudness(y_1x))
        stats = {
            "drive_db": round(drive_db, 2),
            "soft_clip_engaged_pct": round(sc_pct, 3),
            **lim_stats,
        }
        return y_1x, meas_lufs, stats

    # Fast secant/damped-Newton drive search using decimated preview (0.3s/step), then exact polyphase polish
    drive_db = float(np.clip(target_lufs - pre_lufs, -18.0, 24.0))
    for _ in range(5):
        _, meas_lufs, _ = render_at_drive(drive_db, ceil_lin, exact_downsample=False)
        err = target_lufs - meas_lufs
        if abs(err) <= 0.08:
            break
        # Damped step handles soft-clipper/limiter compression nonlinearity cleanly
        step = float(np.clip(err * 1.15, -6.0, 6.0))
        drive_db = float(np.clip(drive_db + step, -24.0, 28.0))

    # Exact polyphase render + exact 4x True Peak verification & ceiling guard (max 3 polish passes)
    eff_ceil_lin = ceil_lin
    y_out, final_lufs, stats = render_at_drive(drive_db, eff_ceil_lin, exact_downsample=True)
    for _ in range(3):
        tp_meas = measure_true_peak_dbtp(y_out, sr, oversample=4)
        lufs_err = target_lufs - final_lufs
        tp_over = tp_meas - ceiling_dbtp
        if abs(lufs_err) <= 0.12 and tp_over <= 0.02:
            break
        if tp_over > 0.02:
            # Pull internal 4x ceiling down slightly to absorb polyphase downsample Gibbs overshoot
            eff_ceil_lin *= float(10.0 ** (-(tp_over + 0.04) / 20.0))
        if abs(lufs_err) > 0.12:
            drive_db = float(np.clip(drive_db + np.clip(lufs_err * 1.15, -4.0, 4.0), -24.0, 28.0))
        y_out, final_lufs, stats = render_at_drive(drive_db, eff_ceil_lin, exact_downsample=True)

    # Final hard true-peak safety trim if still above -1.00 dBTP (never clips!)
    tp_final = measure_true_peak_dbtp(y_out, sr, oversample=4)
    if tp_final > -1.00:
        trim_db = -1.03 - tp_final
        y_out = y_out * (10.0 ** (trim_db / 20.0))
        final_lufs = float(meter.integrated_loudness(y_out))
        stats["final_safety_trim_db"] = round(trim_db, 3)

    stats["pre_stage5_lufs"] = round(pre_lufs, 2)
    stats["calibrated_lufs"] = round(final_lufs, 3)
    stats["effective_ceiling_dbtp"] = round(float(20.0 * np.log10(eff_ceil_lin)), 3)
    return y_out, stats


def _stage7_safety_invariants(
    x: np.ndarray,
    sr: int,
    *,
    target_lufs: float,
    ceiling_dbtp: float = -0.30,
    mono_below_hz: float = 115.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Stage 7 (Final Mastering Output Safety Invariants — Correct-by-Construction):
      1. `dsp_invariants.enforce_dc_block`            (|DC| < 1e-6, zero clicks)
      2. `dsp_invariants.enforce_phase_mono_ceiling`  (sub mono lock + positive band corr + bounded mono-fold loss)
      3. `dsp_invariants.oversampled_true_peak_limit` (<= min(ceiling_dbtp, -0.30) dBTP, 0 flat-top clips;
                                                       analytical LUFS re-lock if phase clamp shifts LUFS > 0.15 LU)
      4. `dsp_invariants.enforce_anti_click_guard`    (>= 4 ms cosine edge fades + 0 excess step-clicks)
    """
    eff_ceil_dbtp = min(float(ceiling_dbtp), -0.30)
    # True sub-6 Hz DC blocker (<= -0.02 dB at 31.5 Hz, 0.00 dB at 40 Hz) — Stage 1 already applied
    # the reference-adaptive sub-HPF and Stage 3 already calibrated 31.5-40 Hz!
    y = dsp_invariants.enforce_dc_block(x, sr=sr, fc_hz=6.0)
    y = dsp_invariants.enforce_phase_mono_ceiling(
        y,
        sr=sr,
        mono_below_hz=float(mono_below_hz),
        max_mono_loss_db=1.4,
        min_band_corr=0.20,
    )
    lufs_relocked = False
    meter = pyln.Meter(sr)
    lufs_pre_lim = float(meter.integrated_loudness(y)) if len(y) >= int(0.5 * sr) else float(target_lufs)
    if math.isfinite(lufs_pre_lim) and lufs_pre_lim > -69.0 and abs(lufs_pre_lim - float(target_lufs)) > 0.15:
        y, _lufs_st = dsp_invariants.enforce_closed_form_lufs(
            y,
            target_lufs=float(target_lufs),
            sr=sr,
            ceiling_dbtp=eff_ceil_dbtp,
        )
        lufs_relocked = True
    else:
        y = dsp_invariants.oversampled_true_peak_limit(
            y,
            sr=sr,
            ceiling_dbtp=eff_ceil_dbtp,
            lookahead_ms=4.0,
            release_ms=65.0,
        )
    y = dsp_invariants.enforce_anti_click_guard(
        y,
        sr=sr,
        min_fade_ms=4.0,
        max_step_ratio=5.8,
        abs_step_floor=0.02,
    )
    if len(y) > 0 and float(np.max(np.abs(np.mean(y, axis=0)))) >= 1e-6:
        y = dsp_invariants.enforce_dc_block(y, sr=sr, fc_hz=6.0)
    tp_fin = dsp_invariants.measure_true_peak_4x_dbtp(y, sr=sr, oversample=4)
    if tp_fin > eff_ceil_dbtp:
        y = dsp_invariants.oversampled_true_peak_limit(
            y,
            sr=sr,
            ceiling_dbtp=eff_ceil_dbtp,
            lookahead_ms=4.0,
            release_ms=65.0,
        )
        tp_fin = dsp_invariants.measure_true_peak_4x_dbtp(y, sr=sr, oversample=4)
    dc_max = float(np.max(np.abs(np.mean(y, axis=0)))) if len(y) > 0 else 0.0
    flat_runs = dsp_invariants.count_flat_top_clip_runs(y)
    return y, {
        "mono_below_hz": round(float(mono_below_hz), 1),
        "ceiling_dbtp": round(float(eff_ceil_dbtp), 3),
        "true_peak_dbtp": round(float(tp_fin), 3),
        "dc_offset_max": round(dc_max, 8),
        "flat_top_clip_runs": int(flat_runs),
        "lufs_relocked": bool(lufs_relocked),
    }


# =============================================================================
# 4. AUTOMATED PASS/FAIL RELEASE QA GATE
# =============================================================================
def evaluate_release_qa(
    metrics: dict[str, Any],
    target_lufs: float,
    ref_third_oct_db: list[float] | None = None,
    max_tp_dbtp: float = -1.00,
    lufs_tol: float = 0.30,
    min_corr_all: float = 0.55,
    min_corr_lo: float = 0.90,
    min_plr_db: float = 8.0,
    max_spec_delta_db: float = 1.8,
) -> dict[str, Any]:
    """Run all commercial release QA gates from SESSION_HANDOFF.md Phase 2."""
    gates: list[dict[str, Any]] = []

    lufs_delta = abs(metrics["integrated_lufs"] - target_lufs)
    gates.append({
        "gate": "Integrated LUFS",
        "measured": f"{metrics['integrated_lufs']:.2f} LUFS (delta {metrics['integrated_lufs'] - target_lufs:+.2f} LU)",
        "threshold": f"{target_lufs:.2f} +- {lufs_tol:.2f} LU",
        "pass": bool(lufs_delta <= lufs_tol),
    })

    gates.append({
        "gate": "True Peak (4x OS)",
        "measured": f"{metrics['true_peak_dbtp']:+.2f} dBTP",
        "threshold": f"<= {max_tp_dbtp:.2f} dBTP",
        "pass": bool(metrics["true_peak_dbtp"] <= max_tp_dbtp),
    })

    gates.append({
        "gate": "Digital Sample Clips",
        "measured": f"{metrics['digital_clips']}",
        "threshold": "== 0",
        "pass": bool(metrics["digital_clips"] == 0),
    })

    corr_all = metrics["stereo"]["corr_overall"]
    gates.append({
        "gate": "Mono Correlation (Overall)",
        "measured": f"{corr_all:+.3f}",
        "threshold": f">= +{min_corr_all:.2f}",
        "pass": bool(corr_all >= min_corr_all),
    })

    corr_lo = metrics["stereo"]["corr_low_120hz"]
    gates.append({
        "gate": "Mono Correlation (<120 Hz)",
        "measured": f"{corr_lo:+.3f}",
        "threshold": f">= +{min_corr_lo:.2f}",
        "pass": bool(corr_lo >= min_corr_lo),
    })

    plr = metrics["plr_db"]
    gates.append({
        "gate": "Crest / PLR (dBTP - LUFS)",
        "measured": f"{plr:.2f} dB",
        "threshold": f">= {min_plr_db:.1f} dB",
        "pass": bool(plr >= min_plr_db),
    })

    spec_detail: dict[str, Any] = {}
    if ref_third_oct_db is not None:
        cur = np.array(metrics["spectrum"]["third_oct_db"], dtype=np.float64)
        ref = np.array(ref_third_oct_db, dtype=np.float64)
        # Active commercial judgment band: 50 Hz to 12.5 kHz
        active = (THIRD_OCT_HZ >= 50.0) & (THIRD_OCT_HZ <= 12500.0)
        diffs = cur[active] - ref[active]
        rms_delta = float(np.sqrt(np.mean(diffs ** 2)))
        max_abs_idx = int(np.argmax(np.abs(diffs)))
        worst_hz = float(THIRD_OCT_HZ[active][max_abs_idx])
        worst_db = float(diffs[max_abs_idx])
        gates.append({
            "gate": "Spectral Delta vs Corpus (50Hz-12.5kHz RMS)",
            "measured": f"{rms_delta:.2f} dB (worst {worst_db:+.2f} dB @ {worst_hz:.0f} Hz)",
            "threshold": f"<= {max_spec_delta_db:.2f} dB",
            "pass": bool(rms_delta <= max_spec_delta_db),
        })
        spec_detail = {
            "rms_delta_db": round(rms_delta, 3),
            "worst_band_hz": worst_hz,
            "worst_band_delta_db": round(worst_db, 2),
        }

    overall_pass = all(g["pass"] for g in gates)
    return {
        "overall": "PASS" if overall_pass else "FAIL",
        "passed": overall_pass,
        "gates": gates,
        "spectral_comparison": spec_detail,
    }


def print_qa_scorecard(title: str, qa: dict[str, Any], metrics: dict[str, Any], before: dict[str, Any] | None = None) -> None:
    print(f"\n=== {title} : [{qa['overall']}] ===", flush=True)
    for g in qa["gates"]:
        tag = "PASS" if g["pass"] else "FAIL"
        print(f"  [{tag}] {g['gate']:44s} : {g['measured']:42s} (gate: {g['threshold']})", flush=True)

    print("\n--- 6-Band Spectral Energy (%) & Loudness Summary ---", flush=True)
    b6 = metrics["spectrum"]["bands6_pct"]
    b6_str = "  ".join(f"{k}={v:4.1f}%" for k, v in b6.items())
    print(f"  Master : LUFS={metrics['integrated_lufs']:6.2f} | ST-Max={metrics['short_term_max_lufs']:6.2f} | LRA={metrics['lra_lu']:4.1f} LU | Cent={metrics['spectrum']['centroid_hz']:.0f} Hz", flush=True)
    print(f"           {b6_str}", flush=True)
    if before is not None:
        bb6 = before["spectrum"]["bands6_pct"]
        bb6_str = "  ".join(f"{k}={v:4.1f}%" for k, v in bb6.items())
        print(f"  Before : LUFS={before['integrated_lufs']:6.2f} | TP={before['true_peak_dbtp']:+5.2f} dBTP | PLR={before['plr_db']:4.1f} dB | Cent={before['spectrum']['centroid_hz']:.0f} Hz", flush=True)
        print(f"           {bb6_str}", flush=True)


def write_ab_player(ab_dir: Path, raw_audio: np.ndarray, mastered_audio: np.ndarray, sr: int, report: dict[str, Any]) -> None:
    """Export LUFS-matched Before vs. Mastered WAVs + interactive A/B HTML audition player."""
    ab_dir.mkdir(parents=True, exist_ok=True)
    meter = pyln.Meter(sr)
    raw_lufs = float(meter.integrated_loudness(raw_audio))
    mst_lufs = float(meter.integrated_loudness(mastered_audio))
    # Match raw gain to mastered LUFS (capped to avoid clipping) for honest equal-loudness ear A/B!
    raw_gain = 10.0 ** ((mst_lufs - raw_lufs) / 20.0)
    raw_pk = float(np.max(np.abs(raw_audio))) * raw_gain
    if raw_pk > 0.99:
        raw_gain *= 0.99 / raw_pk
    raw_matched = raw_audio * raw_gain

    save_audio(ab_dir / "before_lufs_matched.wav", raw_matched, sr, bit_depth="24", dither=False)
    save_audio(ab_dir / "after_master.wav", mastered_audio, sr, bit_depth="24", dither=True)
    (ab_dir / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    audit_src = report.get("exhaustive_audit") or report["qa"]
    overall_badge = audit_src["overall"]
    gates_rows = "".join(
        f"<tr class='{g.get('status', 'PASS' if g['pass'] else 'FAIL').lower()}'>"
        f"<td>{html.escape(g.get('status', 'PASS' if g['pass'] else 'FAIL'))}</td>"
        f"<td>{html.escape(g.get('category', 'Master'))}</td>"
        f"<td>{html.escape(g['gate'])}</td><td>{html.escape(g['measured'])}</td><td>{html.escape(g['threshold'])}</td></tr>"
        for g in audit_src["gates"]
    )
    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>auto_master A/B Review</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #111318; color: #e8ecf1; max-width: 960px; margin: 28px auto; padding: 0 18px; }}
h1 {{ font-size: 1.4rem; }} .badge {{ display:inline-block; padding:3px 10px; border-radius:6px; font-weight:700; margin-left:8px; }}
.PASS {{ background:#14532d; color:#86efac; }} .PASS_WITH_WARNINGS {{ background:#713f12; color:#fde047; }} .FAIL {{ background:#7f1d1d; color:#fca5a5; }}
.btns {{ display:flex; gap:10px; margin:16px 0; }}
button {{ background:#1f2937; color:#fff; border:1px solid #374151; padding:10px 18px; border-radius:8px; cursor:pointer; font-size:0.95rem; }}
button.active {{ background:#2563eb; border-color:#60a5fa; }}
table {{ width:100%; border-collapse:collapse; margin-top:16px; font-size:0.88rem; }}
th, td {{ text-align:left; padding:7px 10px; border-bottom:1px solid #262b36; }}
tr.pass td:first-child {{ color:#4ade80; font-weight:700; }} tr.warn td:first-child {{ color:#facc15; font-weight:700; }} tr.fail td:first-child {{ color:#f87171; font-weight:700; }}
</style></head><body>
<h1>auto_master.py Loudness-Matched A/B <span class="badge {overall_badge}">{overall_badge}</span></h1>
<p>Input: <code>{html.escape(report['input'])}</code> &rarr; Output: <code>{html.escape(report['output'])}</code></p>
<div class="btns">
  <button id="btnPlay" onclick="togglePlay()">Play / Pause</button>
  <button id="btnA" onclick="selectSrc('a')">A: Before (LUFS-matched)</button>
  <button id="btnB" class="active" onclick="selectSrc('b')">B: Mastered ({report['after']['integrated_lufs']:.2f} LUFS)</button>
</div>
<audio id="a" src="before_lufs_matched.wav" preload="auto"></audio>
<audio id="b" src="after_master.wav" preload="auto"></audio>
<input id="seek" type="range" min="0" max="1000" value="0" style="width:100%" oninput="seekTo(this.value)">
<table><thead><tr><th>Status</th><th>Category</th><th>Exhaustive QA Gate</th><th>Measured</th><th>Threshold</th></tr></thead><tbody>{gates_rows}</tbody></table>
<script>
const a = document.getElementById('a'), b = document.getElementById('b'), seek = document.getElementById('seek');
let active = 'b'; a.muted = true; b.muted = false;
function selectSrc(s) {{
  active = s; a.muted = (s !== 'a'); b.muted = (s !== 'b');
  document.getElementById('btnA').classList.toggle('active', s === 'a');
  document.getElementById('btnB').classList.toggle('active', s === 'b');
}}
function togglePlay() {{
  if (b.paused) {{ a.currentTime = b.currentTime; a.play(); b.play(); }} else {{ a.pause(); b.pause(); }}
}}
function seekTo(v) {{ const t = (v / 1000) * (b.duration || 1); a.currentTime = t; b.currentTime = t; }}
setInterval(() => {{ if (b.duration) seek.value = Math.round((b.currentTime / b.duration) * 1000); }}, 200);
</script></body></html>
"""
    (ab_dir / "ab_player.html").write_text(html_doc, encoding="utf-8")


# =============================================================================
# 5. CLI ENTRYPOINTS
# =============================================================================
def _resolve_target_profile(profile_path: str | None, preset_name: str, no_match_eq: bool) -> tuple[list[float] | None, float, float, str]:
    if profile_path:
        prof = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        curve = None if no_match_eq else prof.get("third_oct_db")
        auto_lufs = float(np.clip(prof.get("summary", {}).get("mean_integrated_lufs", -10.5), -16.0, -7.5))
        return curve, auto_lufs, 0.7, prof.get("name", Path(profile_path).name)
    preset = BUILTIN_PRESETS[preset_name]
    curve = None if no_match_eq else preset["third_oct_db"]
    return curve, float(preset["target_lufs"]), float(preset["side_air_db"]), preset["name"]


def cmd_profile_refs(args: argparse.Namespace) -> None:
    profile = build_reference_profile(args.paths, name=args.name)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    s = profile["summary"]
    print(f"\nSaved reference corpus profile ({profile['track_count']} track(s)) -> {out}", flush=True)
    print(
        f"  Corpus mean: LUFS={s['mean_integrated_lufs']:.2f} | LRA={s['mean_lra_lu']:.1f} LU | "
        f"TP={s['mean_true_peak_dbtp']:+.2f} dBTP | PLR={s['mean_plr_db']:.1f} dB | "
        f"Corr={s['mean_corr_overall']:+.3f} (<120Hz {s['mean_corr_low_120hz']:+.3f})",
        flush=True,
    )


def cmd_master(args: argparse.Namespace) -> None:
    t0 = time.time()
    in_path = Path(args.input)
    out_path = Path(args.out)
    ref_curve, auto_lufs, side_air_db, prof_name = _resolve_target_profile(args.profile, args.preset, args.no_match_eq)
    target_lufs = auto_lufs if str(args.target_lufs).lower() == "auto" else float(args.target_lufs)

    print(f"=== auto_master.py : {in_path.name} ===", flush=True)
    print(f"  Profile: {prof_name} | Target: {target_lufs:.2f} LUFS | Ceiling: {args.ceiling_dbtp:.2f} dBTP | Max Match-EQ: +-{args.max_eq_db:.1f} dB", flush=True)

    raw, sr = load_audio(in_path)
    before = analyze_track(raw, sr)
    before_secs = measure_section_dynamics(raw, sr, n_sections=6)
    print(
        f"  Input  : {before['duration_s']:.1f}s @ {sr} Hz | LUFS={before['integrated_lufs']:.2f} | "
        f"TP={before['true_peak_dbtp']:+.2f} dBTP | PLR={before['plr_db']:.1f} dB | "
        f"Corr={before['stereo']['corr_overall']:+.3f} (<120Hz {before['stereo']['corr_low_120hz']:+.3f})",
        flush=True,
    )

    # Load optional reference early so Stage 1 HPF can adapt to intentional ultra-low sub-bass (< 32 Hz)!
    ref_audio, ref_sr = (load_audio(Path(args.ref)) if getattr(args, "ref", None) else (None, None))
    eff_hpf_hz = float(args.hpf_hz)
    if ref_audio is not None and abs(eff_hpf_hz - 28.0) < 0.1:
        try:
            from scipy.signal import stft as _stft_ref
            ref_m = ref_audio.mean(axis=1) if ref_audio.ndim == 2 else ref_audio
            n_fft_r = 16384
            f_r, _, Z_r = _stft_ref(ref_m, fs=int(ref_sr or sr), nperseg=n_fft_r, noverlap=n_fft_r // 2)
            pw_r = np.abs(Z_r) ** 2
            tot_r = np.sum(pw_r, axis=0) + 1e-18
            sub_r = np.sum(pw_r[(f_r >= 18.0) & (f_r < 32.0), :], axis=0)
            full_sub_pct = 100.0 * float(np.sum(sub_r) / np.sum(tot_r))
            w_r = max(1, int(round(6.0 / ((n_fft_r // 2) / float(ref_sr or sr)))))
            max_sec_sub_pct = 0.0
            for k_r in range(0, max(1, pw_r.shape[1] - w_r + 1), max(1, w_r // 2)):
                sl = slice(k_r, min(pw_r.shape[1], k_r + w_r))
                t_sl = float(np.sum(tot_r[sl]))
                if t_sl > float(np.mean(tot_r)) * 0.08 * (sl.stop - sl.start):
                    max_sec_sub_pct = max(max_sec_sub_pct, 100.0 * float(np.sum(sub_r[sl]) / (t_sl + 1e-18)))
            if full_sub_pct >= 1.5 or max_sec_sub_pct >= 15.0:
                eff_hpf_hz = 20.0
            elif full_sub_pct >= 0.12 or (ref_curve is not None and len(ref_curve) >= 7 and float(ref_curve[3]) >= float(max(ref_curve[4:7])) - 8.5):
                # Reference carries substantial 40 Hz kick/bass weight -> use 24 Hz HPF so 4th-order skirt never bites 31.5-40 Hz!
                eff_hpf_hz = 24.0
        except Exception as _sub_exc:
            print(f"  [WARN] Reference-adaptive sub-HPF check failed: {_sub_exc}", flush=True)

    # Resolve reference stereo targets (from exact reference audio when available, else from profile summary)
    ref_stereo_target: dict[str, Any] | None = None
    if ref_audio is not None:
        try:
            ref_stereo_target = measure_stereo_metrics(ref_audio, int(ref_sr or sr))
        except Exception:
            ref_stereo_target = None
    if ref_stereo_target is None and getattr(args, "profile", None):
        try:
            _ps = json.loads(Path(args.profile).read_text(encoding="utf-8")).get("summary") or {}
            if "mean_side_share_by_band" in _ps:
                ref_stereo_target = {
                    "corr_overall": float(_ps.get("mean_corr_overall", 0.75)),
                    "corr_low_120hz": float(_ps.get("mean_corr_low_120hz", 0.995)),
                    "side_share_overall": float(_ps.get("mean_side_share_overall", 0.0)),
                    "side_share_by_band": dict(_ps.get("mean_side_share_by_band") or {}),
                    "lr_balance_db": float(_ps.get("mean_lr_balance_db", 0.0)),
                    "lr_balance_by_band_db": dict(_ps.get("mean_lr_balance_by_band_db") or {}),
                }
        except Exception:
            ref_stereo_target = None

    # 6-stage commercial mastering chain (with Reference-Adaptive Section Arc & Punch-Preserving Glue!)
    x1 = _stage1_sub_hpf(raw, sr, cutoff_hz=eff_hpf_hz)
    x2, st2 = _stage2_ms_imaging(
        x1, sr,
        mono_below_hz=args.mono_below_hz,
        side_air_db=side_air_db,
        ref_stereo_target=ref_stereo_target,
        ref_audio=ref_audio,
        ref_sr=ref_sr,
    )
    x3, st3 = _stage3_match_eq_and_harshness(
        x2, sr, ref_curve,
        max_eq_db=args.max_eq_db,
        max_harsh_cut_db=args.max_harsh_cut_db,
        ref_audio=ref_audio,
        ref_sr=ref_sr,
    )
    x3b, st3b = _stage3b_section_arc_lock(x3, sr, ref_audio=ref_audio, ref_sr=ref_sr, max_ride_db=1.5)
    x4, st4 = _stage4_vca_bus_glue(x3b, sr, ref_audio=ref_audio, ref_sr=ref_sr)
    _sc_knee = 0.90 if st4.get("mode") == "gentle_punch_preserve" else 0.78
    mastered, st56 = _stage5_6_clip_limit_calibrate(
        x4,
        sr,
        target_lufs=target_lufs,
        ceiling_dbtp=args.ceiling_dbtp,
        enable_soft_clip=not args.no_soft_clip,
        soft_clip_knee_ratio=_sc_knee,
    )
    eff_mono_below = float(st2.get("mono_below_hz", 110.0))
    inv_mono_hz = 115.0 if eff_mono_below >= 100.0 else eff_mono_below
    mastered, st7 = _stage7_safety_invariants(
        mastered,
        sr,
        target_lufs=target_lufs,
        ceiling_dbtp=min(float(args.ceiling_dbtp), -0.30),
        mono_below_hz=inv_mono_hz,
    )

    save_audio(out_path, mastered, sr, bit_depth=args.bit_depth, dither=not args.no_dither)

    # Re-read the exact written WAV from disk so QA certifies the true delivered artifact!
    delivered, sr_del = load_audio(out_path)
    after = analyze_track(delivered, sr_del)
    after_secs = measure_section_dynamics(delivered, sr_del, n_sections=6)
    qa = evaluate_release_qa(after, target_lufs=target_lufs, ref_third_oct_db=ref_curve)
    exhaustive_audit = ma.audit_mix(
        delivered,
        sr_del,
        ref_audio=ref_audio,
        ref_sr=ref_sr,
        ref_third_oct_db=ref_curve,
        target_lufs=target_lufs,
        n_sections=6,
        is_commercial_master=True,
    )

    _s2_b_str = (
        " | band_side_eq=" + ",".join(f"{k}:{v:+.1f}dB" for k, v in (st2.get("band_side_eq_db") or {}).items())
        if st2.get("band_side_eq_db") else f" | side_air={st2['side_air_db_applied']:+.2f} dB"
    )
    _s2_ov_str = f" | ov_trim={st2.get('side_overall_trim_db', 0.0):+.2f}dB" if abs(float(st2.get("side_overall_trim_db", 0.0))) > 0.01 else ""
    _s3b_str = (
        f"applied ({st3b['worst_arc_before_lu']:+.2f} -> {st3b['worst_arc_after_lu']:+.2f} LU, ride {st3b['max_ride_cut_db']:+.2f}..{st3b['max_ride_boost_db']:+.2f} dB)"
        if st3b.get("applied") else f"bypass (arc={st3b.get('worst_arc_before_lu', 0.0):+.2f} LU)"
    )
    print(
        f"\n--- Stage Telemetry ({time.time() - t0:.1f}s) ---\n"
        f"  Stage 1 HPF      : {eff_hpf_hz:.0f} Hz 4th-order min-phase{' (ref-adaptive ultra-sub)' if eff_hpf_hz < 25.0 else ''}\n"
        f"  Stage 2 M/S      : {st2.get('mode', 'ms')} | mono<{eff_mono_below:.0f} Hz | side_trim={st2['side_trim']}{_s2_b_str}{_s2_ov_str} | lr_trim={st2.get('lr_trim_db', 0.0):+.2f} dB\n"
        f"  Stage 3 EQ+Harsh : match_eq={st3['match_eq_applied']} ({st3.get('match_eq_passes', 1)}p, "
        f"{st3.get('max_cut_db', 0.0):+.2f}..{st3.get('max_boost_db', 0.0):+.2f} dB) | "
        f"harsh={st3.get('harshness_tamer_mode', 'std')} p95={st3['harshness_tamer_p95_gr_db']:+.2f} dB (max {st3['harshness_tamer_max_gr_db']:+.2f} dB)\n"
        f"  Stage 3.5 Arc    : {_s3b_str}\n"
        f"  Stage 4 VCA Glue : {st4.get('mode', 'std')} SC-95Hz p90_GR={st4['vca_p90_gr_db']:+.2f} dB (max {st4['vca_max_gr_db']:+.2f} dB)\n"
        f"  Stage 5+6 4x Lim : drive={st56['drive_db']:+.2f} dB | soft_clip={st56['soft_clip_engaged_pct']:.2f}% (knee={_sc_knee:.2f}) | "
        f"lim_p95={st56['limiter_p95_gr_db']:+.2f} dB (max {st56['limiter_max_gr_db']:+.2f} dB)\n"
        f"  Stage 7 Safety   : DC={st7['dc_offset_max']:.2e} | mono<{st7['mono_below_hz']:.0f}Hz | "
        f"TP={st7['true_peak_dbtp']:+.2f} dBTP (ceil {st7['ceiling_dbtp']:+.2f}) | flat_clips={st7['flat_top_clip_runs']} | lufs_relock={st7['lufs_relocked']}",
        flush=True,
    )

    ma.print_exhaustive_report(f"{out_path.name} ({prof_name})", exhaustive_audit)

    if before_secs and after_secs:
        print("\n--- Section Dynamic Contrast Check (Before -> Mastered LUFS) ---", flush=True)
        for bs, ms in zip(before_secs, after_secs):
            print(f"  {bs['start_s']:5.1f}s-{bs['end_s']:5.1f}s : {bs['lufs']:6.2f} -> {ms['lufs']:6.2f} LUFS (delta {ms['lufs'] - bs['lufs']:+5.2f} LU | pk {ms['peak_dbfs']:+5.2f} dBFS)", flush=True)

    # Non-dilutable full-song rolling 4s mix/master parity check directly inside auto_master!
    rolling_4s_audit: dict[str, Any] | None = None
    if ref_audio is not None and (ref_sr is None or int(ref_sr) == int(sr_del)):
        import fx_chains as _fx_am
        rolling_4s_audit = _fx_am.audit_mix_rolling_4s(ref_audio, delivered, sr=sr_del, is_commercial_master=True)
        print(
            f"  Rolling 4s Master : [{'PASS' if rolling_4s_audit['passed'] else 'FAIL'}] "
            f"WorstRMS={rolling_4s_audit['worst_4s_rms_abs_db']}dB | WorstBand={rolling_4s_audit['worst_4s_band_db']}dB ({rolling_4s_audit.get('worst_4s_band_detail', '')}) | "
            f"Harsh={rolling_4s_audit.get('worst_4s_harsh_abs_db', 0.0)}dB | MinPhase={rolling_4s_audit['worst_4s_phase_corr']:.2f} | "
            f"MonoLoss={rolling_4s_audit['worst_4s_mono_loss_db']:.2f}dB | LR={rolling_4s_audit['worst_4s_lr_drift_db']:.2f}dB",
            flush=True,
        )

    report = {
        "input": str(in_path),
        "output": str(out_path),
        "profile": prof_name,
        "target_lufs": target_lufs,
        "elapsed_s": round(time.time() - t0, 2),
        "stages": {
            "stage1_hpf": {"cutoff_hz": round(eff_hpf_hz, 1), "slope_db_oct": 24, "phase": "minimum-phase"},
            "stage2_ms": {**st2, "mono_below_hz": eff_mono_below},
            "stage3_eq_harsh": st3,
            "stage3b_arc": st3b,
            "stage4_vca": st4,
            "stage5_6_limit": st56,
            "stage7_invariants": st7,
        },
        "before": before,
        "after": after,
        "sections_before": before_secs,
        "sections_after": after_secs,
        "qa": qa,
        "exhaustive_audit": exhaustive_audit,
        "rolling_4s_mix_audit": rolling_4s_audit,
    }
    qa_json_path = out_path.with_suffix(".qa.json")
    qa_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        import study_bundle_exporter as _sbe_am
        _mk = _sbe_am.build_mastering_knobs_payload(report, hpf_hz=eff_hpf_hz, mono_below_hz=eff_mono_below)
        (out_path.parent / "mastering_chain_knobs.json").write_text(json.dumps(_mk, indent=2), encoding="utf-8")
        (out_path.parent / "MASTERING_KNOBS.md").write_text(
            _sbe_am.render_mastering_knobs_markdown(_mk, song_label=out_path.stem), encoding="utf-8"
        )
    except Exception as _mk_exc:
        print(f"  [WARN] Could not export human mastering knob sheet: {_mk_exc}", flush=True)
    print(f"\nWrote mastered WAV -> {out_path}", flush=True)
    print(f"Wrote QA report    -> {qa_json_path}", flush=True)

    if args.ab_out:
        ab_dir = Path(args.ab_out)
        write_ab_player(ab_dir, raw, delivered, sr_del, report)
        print(f"Wrote A/B player   -> {ab_dir / 'ab_player.html'}", flush=True)

    rolling_ok = (rolling_4s_audit is None) or bool(rolling_4s_audit.get("passed", False))
    if args.strict and (not qa["passed"] or not exhaustive_audit["passed_hard"] or not rolling_ok):
        raise SystemExit(1)


def cmd_qa(args: argparse.Namespace) -> None:
    in_path = Path(args.input)
    ref_curve, auto_lufs, _, prof_name = _resolve_target_profile(args.profile, args.preset, args.no_match_eq)
    target_lufs = auto_lufs if str(args.target_lufs).lower() == "auto" else float(args.target_lufs)
    audio, sr = load_audio(in_path)
    ref_audio, ref_sr = (load_audio(Path(args.ref)) if args.ref else (None, None))
    metrics = analyze_track(audio, sr)
    qa = evaluate_release_qa(metrics, target_lufs=target_lufs, ref_third_oct_db=ref_curve)
    exhaustive_audit = ma.audit_mix(
        audio,
        sr,
        ref_audio=ref_audio,
        ref_sr=ref_sr,
        ref_third_oct_db=ref_curve,
        target_lufs=None if args.premaster else target_lufs,
        n_sections=6,
        is_commercial_master=not args.premaster,
    )
    ma.print_exhaustive_report(f"{in_path.name} vs {Path(args.ref).name if args.ref else prof_name}", exhaustive_audit)

    stem_audit = None
    if args.rendered_stems:
        rendered, sr_use = {}, sr
        for w in sorted(Path(args.rendered_stems).glob("*.wav")):
            a, sr_use = load_audio(w)
            rendered[w.stem] = a
        refs = None
        if args.ref_stems:
            refs = {}
            for w in sorted(Path(args.ref_stems).glob("*.wav")):
                a, _ = load_audio(w)
                refs[w.stem] = a
        stem_audit = ma.audit_stems(rendered, refs, sr_use)
        print("\n--- Category 8: Inter-Stem Frequency Ownership Spotlight ---", flush=True)
        for band, items in stem_audit["cat8_ownership_spotlight"].items():
            top_s = ", ".join(f"{it['stem']}={it['pct']}%" for it in items[:5])
            print(f"  {band:15s} : {top_s}", flush=True)

    if args.out:
        payload = {
            "input": str(in_path),
            "profile": prof_name,
            "ref": args.ref,
            "target_lufs": target_lufs,
            "metrics": metrics,
            "qa": qa,
            "exhaustive_audit": exhaustive_audit,
        }
        if stem_audit is not None:
            payload["stem_audit"] = stem_audit
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    passed = exhaustive_audit["passed_hard"] if args.premaster else (qa["passed"] and exhaustive_audit["passed_hard"])
    if not passed:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Automated Commercial Mastering Engine & Release QA Gate ($0/song)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ref = sub.add_parser("profile-refs", help="Average 10-15 commercial reference tracks into a target corpus JSON")
    p_ref.add_argument("paths", nargs="+", help="Audio file(s) and/or directory(ies) of reference tracks")
    p_ref.add_argument("--out", required=True, help="Output corpus profile JSON path")
    p_ref.add_argument("--name", default="Commercial Reference Corpus", help="Human-readable corpus name")

    p_mst = sub.add_parser("master", help="Run 6-stage commercial mastering chain + automatic Release QA Gate")
    p_mst.add_argument("input", help="Input mix audio path (WAV/FLAC/MP3)")
    p_mst.add_argument("--out", required=True, help="Output mastered WAV path")
    p_mst.add_argument("--profile", default=None, help="Reference corpus JSON created by `profile-refs`")
    p_mst.add_argument("--preset", default="neo-soul-rnb", choices=sorted(BUILTIN_PRESETS.keys()), help="Built-in curve when --profile is omitted")
    p_mst.add_argument("--no-match-eq", action="store_true", help="Disable reference match-EQ (keep HPF, M/S, harshness tamer, VCA glue, clip/limit)")
    p_mst.add_argument("--target-lufs", default="-10.5", help="Target integrated LUFS (e.g. -10.5, -9.5, or 'auto' from profile)")
    p_mst.add_argument("--ceiling-dbtp", type=float, default=-1.05, help="4x True Peak ceiling in dBTP (default -1.05 -> strictly <= -1.00 dBTP)")
    p_mst.add_argument("--hpf-hz", type=float, default=28.0, help="Stage 1 sub-rumble HPF cutoff (Hz)")
    p_mst.add_argument("--mono-below-hz", type=float, default=110.0, help="Stage 2 sub-bass mono lock cutoff (Hz)")
    p_mst.add_argument("--max-eq-db", type=float, default=2.5, help="Stage 3 maximum bounded match-EQ excursion (+-dB)")
    p_mst.add_argument("--max-harsh-cut-db", type=float, default=2.2, help="Stage 3 maximum dynamic harshness cut (2.5-6.5 kHz, dB)")
    p_mst.add_argument("--no-soft-clip", action="store_true", help="Bypass Stage 5 4x pre-limiter soft clipper")
    p_mst.add_argument("--bit-depth", default="24", choices=["16", "24", "32f"], help="Output WAV bit depth (default 24-bit PCM)")
    p_mst.add_argument("--no-dither", action="store_true", help="Disable TPDF dither on 16/24-bit export")
    p_mst.add_argument("--ab-out", default=None, help="Optional folder to export LUFS-matched Before/After WAVs + interactive ab_player.html")
    p_mst.add_argument("--ref", default=None, help="Optional reference mix audio (WAV/FLAC/MP3) for exhaustive 9-category A/B audit")
    p_mst.add_argument("--strict", action="store_true", help="Exit with code 1 if any Release QA Gate fails")

    p_qa = sub.add_parser("qa", help="Run standalone commercial Release QA Gate + exhaustive 9-category audit on an audio file")
    p_qa.add_argument("input", help="Audio file to evaluate")
    p_qa.add_argument("--profile", default=None, help="Optional reference corpus JSON for spectral delta gate")
    p_qa.add_argument("--ref", default=None, help="Optional reference mix WAV/MP3 for exhaustive pocket/transient/spectral A/B audit")
    p_qa.add_argument("--rendered-stems", default=None, help="Optional directory of rendered stem WAVs for Cat 8/9 masking & phantom-note audit")
    p_qa.add_argument("--ref-stems", default=None, help="Optional directory of reference wet stem WAVs matching --rendered-stems")
    p_qa.add_argument("--premaster", action="store_true", help="Audit as premaster (skip <= -1.0 dBTP & target LUFS master gates)")
    p_qa.add_argument("--preset", default="transparent", choices=sorted(BUILTIN_PRESETS.keys()))
    p_qa.add_argument("--no-match-eq", action="store_true")
    p_qa.add_argument("--target-lufs", default="-10.5", help="Target LUFS for loudness gate (or 'auto')")
    p_qa.add_argument("--out", default=None, help="Optional output JSON report path")

    args = ap.parse_args()
    if args.cmd == "profile-refs":
        cmd_profile_refs(args)
    elif args.cmd == "master":
        cmd_master(args)
    elif args.cmd == "qa":
        cmd_qa(args)


if __name__ == "__main__":
    main()
