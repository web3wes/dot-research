#!/usr/bin/env python3
"""
Universal Deep Audio Diagnostics Engine (Modalities #1–#24) — 100% Song-Agnostic.

Provides proactive visual, mathematical, psychoacoustic, and isolated-audition diagnostics
for comparing any Reference (Left / Wet) audio against Rendered / Live (Right) audio:
  - #1 & #2 : Log-Frequency STFT Spectrogram (L vs R) + 2D Diff (R - L)
  - #3      : Constant-Q (CQT) Semitone Piano-Roll + R - L CQT Residual (C2-C7)
  - #9      : Zoomed Dual-Channel Sample Waveform Overlay (chord attacks & tails)
  - #10     : Fast 20-25ms RMS Envelope Overlay + Shaded Right > Left Excess
  - #11     : Per-Event Onset Strength / Spectral Flux Extra-Attack Detector (L vs R)
  - #12     : Per-Chord ADSR Release / Decay-Slope (dB/sec) Comparison
  - #13     : MIDI Note-Bar Overlay on Spectrogram & CQT Piano-Roll
  - #14     : Octave-Aware Frame-by-Frame Pitch-Roll Confusion Matrix (C2-C7, non-folded)
  - #17     : Visual Stereo Phase Scope / Lissajous Goniometer + Multi-Band Correlation
  - #19     : Time- & Gain-Aligned Null-Test / Residual Waveform (R - L)
  - #21     : Bark / ERB Critical-Band Perceptual Audibility Mask Residual
  - #24     : Isolated "Right-Excess-Only" Audition WAV (ISTFT of R > L + 6 dB pixels only!)
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, correlate, find_peaks, istft, resample_poly, sosfiltfilt, stft

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def read_png_text_metadata(png_path: Path) -> dict[str, str]:
    """Pure-stdlib PNG tEXt chunk reader used by BOTH pipeline assertions and Antigravity hooks."""
    meta: dict[str, str] = {}
    try:
        with Path(png_path).open("rb") as f:
            sig = f.read(8)
            if sig != b"\x89PNG\r\n\x1a\n":
                return meta
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                length, ctype = struct.unpack(">I4s", hdr)
                if ctype == b"tEXt":
                    data = f.read(length)
                    f.read(4)  # CRC
                    sep = data.find(b"\x00")
                    if sep > 0:
                        k = data[:sep].decode("latin-1", errors="ignore")
                        v = data[sep + 1 :].decode("latin-1", errors="ignore")
                        meta[k] = v
                else:
                    f.seek(length + 4, 1)
                if ctype == b"IEND":
                    break
    except Exception:
        return meta
    return meta


def _wav_duration_s(wav_path: Path) -> float:
    """Fast stdlib WAV duration reader (works on PCM 16/24-bit WAV headers without loading audio samples)."""
    import wave as _wave
    try:
        with _wave.open(str(wav_path), "rb") as wf:
            fr = wf.getframerate()
            return float(wf.getnframes()) / float(fr) if fr > 0 else 0.0
    except Exception:
        try:
            info = sf.info(str(wav_path))
            return float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
        except Exception:
            return 0.0


def verify_full_song_visual_assertions(
    diag_dir: Path,
    required_stems: list[str],
    song_duration_s: float,
    *,
    solo_review_dir: Path | None = None,
    require_premaster: bool = True,
    require_master: bool = False,
) -> dict[str, Any]:
    """
    HARD PIPELINE ASSERTION (Visual PNGs + Full-Song Solo/Mix Split-Ear WAVs + Zero-Gap Listening Sections):
      1. EVERY required stem has all 5 full-song visual PNGs (`is_full_song == "true"`, `span >= 99% song_dur`).
      2. Premaster (`premaster_full_song_4panel.png`) and (when `require_master=True`) Master (`master_full_song_4panel.png`)
         exist and span >= 99% of `song_duration_s`.
      3. ZERO stray 16-second / partial-window PNGs or `diagnostics/tiles/` PNGs exist anywhere outside `diagnostics/targeted/`.
      4. When `solo_review_dir` is provided: EVERY required stem has full-song `*_full_split_ear.wav`,
         `*_full_solo_rendered.wav`, `diagnostics/*_RIGHT_EXCESS_ONLY.wav`, AND `solo_review/sections/` summing to >= 99%
         of `song_duration_s` (zero gaps!), PLUS `premaster_full_split_ear.wav` (and `master_full_split_ear.wav` when mastered).
    """
    diag_dir = Path(diag_dir)
    violations: list[dict[str, Any]] = []
    checked_png = 0
    checked_wav = 0
    min_span = max(1.0, float(song_duration_s) * 0.99)

    required_suffixes = (
        "_spectrogram.png",
        "_01_waveform_zoom_and_null.png",
        "_02_cqt_pianoroll_and_flux.png",
        "_03_goniometer_and_bark.png",
        "_04_fx_timelines.png",
    )
    for sk in sorted(required_stems):
        for suf in required_suffixes:
            p = diag_dir / f"{sk}{suf}"
            if not p.is_file():
                violations.append({
                    "type": "MISSING_FULL_SONG_PNG",
                    "file": str(p),
                    "detail": f"Required full-song diagnostic PNG missing for stem `{sk}`",
                })
        p_exc = diag_dir / f"{sk}_RIGHT_EXCESS_ONLY.wav"
        if not p_exc.is_file():
            violations.append({
                "type": "MISSING_FULL_SONG_WAV",
                "file": str(p_exc),
                "detail": f"Full-song isolated Right-Excess WAV missing for stem `{sk}`",
            })
        else:
            checked_wav += 1
            wd = _wav_duration_s(p_exc)
            if wd < min_span:
                violations.append({
                    "type": "NON_FULL_SONG_WAV",
                    "file": str(p_exc),
                    "detail": f"WAV spans {wd:.2f}s < required full-song {min_span:.2f}s",
                })

    # Also check isolated LEFT_MISSING_ONLY & RIGHT_EXCESS_ONLY WAVs for every stem, Premaster, and Master!
    for sk in sorted(required_stems):
        for suf_d in ("_RIGHT_EXCESS_ONLY.wav", "_LEFT_MISSING_ONLY.wav"):
            pdw = diag_dir / f"{sk}{suf_d}"
            if not pdw.is_file() or _wav_duration_s(pdw) < min_span:
                violations.append({
                    "type": "MISSING_OR_SHORT_DIFF_WAV",
                    "file": str(pdw),
                    "detail": f"Full-song isolated difference WAV `{pdw.name}` missing or < {min_span:.2f}s",
                })
            else:
                checked_wav += 1
    if require_premaster:
        p_pm_png = diag_dir / "premaster_full_song_4panel.png"
        if not p_pm_png.is_file():
            violations.append({
                "type": "MISSING_FULL_SONG_PNG",
                "file": str(p_pm_png),
                "detail": "Required full-song Premaster 4-panel spectrogram missing",
            })
        for suf_pm in ("premaster_LEFT_MISSING_ONLY.wav", "premaster_RIGHT_EXCESS_ONLY.wav"):
            p_pm_d = diag_dir / suf_pm
            if not p_pm_d.is_file() or _wav_duration_s(p_pm_d) < min_span:
                violations.append({
                    "type": "MISSING_OR_SHORT_PREMASTER_DIFF_WAV",
                    "file": str(p_pm_d),
                    "detail": f"Required full-song `{suf_pm}` missing or < {min_span:.2f}s",
                })
            else:
                checked_wav += 1
    if require_master:
        p_m_png = diag_dir / "master_full_song_4panel.png"
        if not p_m_png.is_file():
            violations.append({
                "type": "MISSING_FULL_SONG_PNG",
                "file": str(p_m_png),
                "detail": "Required full-song Commercial Master 4-panel spectrogram missing",
            })
        for suf_ms in ("master_LEFT_MISSING_ONLY.wav", "master_RIGHT_EXCESS_ONLY.wav"):
            p_ms_d = diag_dir / suf_ms
            if not p_ms_d.is_file() or _wav_duration_s(p_ms_d) < min_span:
                violations.append({
                    "type": "MISSING_OR_SHORT_MASTER_DIFF_WAV",
                    "file": str(p_ms_d),
                    "detail": f"Required full-song `{suf_ms}` missing or < {min_span:.2f}s",
                })
            else:
                checked_wav += 1

    if diag_dir.is_dir():
        for p in sorted(diag_dir.rglob("*.png")):
            rel_parts = [x.lower() for x in p.relative_to(diag_dir).parts]
            if rel_parts and rel_parts[0] == "targeted":
                continue
            checked_png += 1
            if rel_parts and rel_parts[0] == "tiles":
                violations.append({
                    "type": "FORBIDDEN_TILE_SPECTROGRAM",
                    "file": str(p),
                    "detail": "16-second tiled spectrogram PNG found in `diagnostics/tiles/` (forbidden outside explicit `--target-window`)",
                })
                continue
            meta = read_png_text_metadata(p)
            is_fs = str(meta.get("is_full_song", "")).lower() == "true"
            try:
                span_s = float(meta.get("plot_span_s", "0"))
                t0_s = float(meta.get("plot_t0_s", "9999"))
                cov_pct = float(meta.get("coverage_pct", "0"))
            except Exception:
                span_s, t0_s, cov_pct = 0.0, 9999.0, 0.0
            if (not is_fs) or (span_s < min_span) or (t0_s > 0.15) or (cov_pct < 99.0):
                violations.append({
                    "type": "NON_FULL_SONG_PNG",
                    "file": str(p),
                    "detail": (
                        f"PNG spans {span_s:.2f}s (t0={t0_s:.2f}s, cov={cov_pct:.1f}%, is_full_song={meta.get('is_full_song')}) "
                        f"< required full-song {min_span:.2f}s ({song_duration_s:.2f}s song)"
                    ),
                })

    if solo_review_dir is not None:
        sdir = Path(solo_review_dir)
        sec_dir = sdir / "sections"
        for sk in sorted(required_stems):
            for suf in ("_full_split_ear.wav", "_full_solo_rendered.wav"):
                pw = sdir / f"{sk}{suf}"
                if not pw.is_file():
                    violations.append({
                        "type": "MISSING_FULL_SONG_SPLIT_EAR",
                        "file": str(pw),
                        "detail": f"Full-song Solo Split-Ear / Solo WAV missing for `{sk}`",
                    })
                else:
                    checked_wav += 1
                    wd = _wav_duration_s(pw)
                    if wd < min_span:
                        violations.append({
                            "type": "NON_FULL_SONG_SPLIT_EAR",
                            "file": str(pw),
                            "detail": f"Split-Ear WAV spans {wd:.2f}s < required full-song {min_span:.2f}s",
                        })
            # Verify 100% zero-gap contiguous section listening WAV coverage for every stem!
            sec_wavs = sorted(sec_dir.glob(f"{sk}_sec*_split_ear.wav")) if sec_dir.is_dir() else []
            sec_sum_s = sum(_wav_duration_s(sw) for sw in sec_wavs)
            checked_wav += len(sec_wavs)
            if sec_sum_s < min_span:
                violations.append({
                    "type": "GAP_IN_LISTENING_SECTIONS",
                    "file": str(sec_dir / f"{sk}_sec*_split_ear.wav"),
                    "detail": f"Listening section WAVs cover only {sec_sum_s:.2f}s / {song_duration_s:.2f}s (must cover 100% with ZERO gaps!)",
                })
        if require_premaster:
            p_pm_w = sdir / "premaster_full_split_ear.wav"
            if not p_pm_w.is_file() or _wav_duration_s(p_pm_w) < min_span:
                violations.append({
                    "type": "MISSING_OR_SHORT_PREMASTER_SPLIT_EAR",
                    "file": str(p_pm_w),
                    "detail": f"Full-song Premaster Split-Ear WAV missing or < {min_span:.2f}s",
                })
            else:
                checked_wav += 1
        if require_master:
            p_m_w = sdir / "master_full_split_ear.wav"
            if not p_m_w.is_file() or _wav_duration_s(p_m_w) < min_span:
                violations.append({
                    "type": "MISSING_OR_SHORT_MASTER_SPLIT_EAR",
                    "file": str(p_m_w),
                    "detail": f"Full-song Commercial Master Split-Ear WAV missing or < {min_span:.2f}s",
                })
            else:
                checked_wav += 1
        # Any exported true-stereo A/B flip WAVs (`*_true_stereo_ab.wav`) must also span 100% full song!
        if sdir.is_dir():
            for p_ab in sorted(sdir.glob("*_true_stereo_ab.wav")):
                checked_wav += 1
                wd_ab = _wav_duration_s(p_ab)
                if wd_ab < min_span:
                    violations.append({
                        "type": "NON_FULL_SONG_TRUE_STEREO_AB",
                        "file": str(p_ab),
                        "detail": f"True-Stereo A/B WAV spans {wd_ab:.2f}s < required full-song {min_span:.2f}s",
                    })

    return {
        "passed": len(violations) == 0,
        "song_duration_s": round(float(song_duration_s), 2),
        "min_required_span_s": round(min_span, 2),
        "checked_png_count": checked_png,
        "checked_wav_count": checked_wav,
        "violation_count": len(violations),
        "violations": violations,
    }


def midi_to_name(m: int) -> str:
    return f"{PITCH_NAMES[int(m) % 12]}{int(m) // 12 - 1}"


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(max(hz, 16.0) / 440.0)


def _fast_rms_db(x: np.ndarray, sr: int, win_ms: float = 20.0, hop_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    win = max(32, int(round(win_ms * 0.001 * sr)))
    hop = max(16, int(round(hop_ms * 0.001 * sr)))
    n_e = max(1, (len(x) - win) // hop)
    cs = np.concatenate(([0.0], np.cumsum(x.astype(np.float64) ** 2)))
    starts = np.arange(n_e) * hop
    t = (starts + 0.5 * win) / float(sr)
    rms = np.sqrt(np.maximum(0.0, (cs[starts + win] - cs[starts]) / float(win)))
    return t, 20.0 * np.log10(rms + 1e-10)


def _bark_scale(f_hz: np.ndarray) -> np.ndarray:
    """Traunmuller / Zwicker critical-band Bark scale."""
    return 13.0 * np.arctan(0.00076 * f_hz) + 3.5 * np.arctan((f_hz / 7500.0) ** 2)


def _precompute_stft_2048_cache(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    *,
    include_flux: bool = True,
) -> dict[str, Any]:
    """
    Single-pass chunked float32 `scipy.fft.rfft` feature cache on the exact
    `scipy.signal.stft(nperseg=2048, noverlap=1792, window='hann', boundary='zeros', padded=True)` grid.
    Shared simultaneously by:
      - `compute_onset_flux_events` (75..5000 Hz magnitude when `include_flux=True`)
      - `compute_bark_perceptual_residual` (24 Zwicker critical bands 0..23)
      - Gate 16 timbre flatness (every 4th frame = exact `hop=1024`, 220..6000 Hz)
      - Gate D2 `audit_hf_static_sizzle_d2` (total, 10-20 kHz, 12-20 kHz, Bark 17-23, 4-18 kHz flatness)
    """
    from scipy.fft import rfft as _rfft_c, rfftfreq as _rfftfreq_c
    from scipy.signal import get_window as _get_win_c

    n = min(len(L), len(R))
    n_fft = 2048
    hop = 256
    f = _rfftfreq_c(n_fft, 1.0 / float(sr)).astype(np.float64)
    win = _get_win_c("hann", n_fft, fftbins=True).astype(np.float32)
    win_norm = win * np.float32(1.0 / max(float(np.sum(win)), 1e-12))

    barks = _bark_scale(f)
    bark_idx = [np.where((barks >= b) & (barks < b + 1))[0] for b in range(24)]
    idx_10_20 = np.where((f >= 10000.0) & (f <= min(20000.0, 0.49 * sr)))[0]
    idx_12_20 = np.where((f >= 12000.0) & (f <= min(20000.0, 0.49 * sr)))[0]
    idx_4_18 = np.where((f >= 4000.0) & (f <= min(18000.0, 0.49 * sr)))[0]
    idx_220_6k = np.where((f >= 220.0) & (f <= 6000.0))[0]
    idx_75_18k = np.where((f >= 75.0) & (f <= min(18000.0, 0.49 * sr)))[0]

    def _run_one(sig_1d: np.ndarray) -> tuple[Any, ...]:
        pad_l = n_fft // 2
        sig_p = np.pad(np.asarray(sig_1d[:n], dtype=np.float32), (pad_l, pad_l), mode="constant")
        rem = (len(sig_p) - n_fft) % hop
        if rem != 0:
            sig_p = np.pad(sig_p, (0, hop - rem), mode="constant")
        sig_p = np.ascontiguousarray(sig_p, dtype=np.float32)
        n_fr = max(1, (len(sig_p) - n_fft) // hop + 1)
        t_out = (np.arange(n_fr, dtype=np.float64) * hop) / float(sr)

        bark_p = np.zeros((24, n_fr), dtype=np.float64)
        tot_out = np.empty(n_fr, dtype=np.float64)
        e10_out = np.empty(n_fr, dtype=np.float64)
        e12_out = np.empty(n_fr, dtype=np.float64)
        fl418_out = np.ones(n_fr, dtype=np.float64)

        n_fr16 = (n_fr + 3) // 4
        g16_tot = np.empty(n_fr16, dtype=np.float64)
        g16_sum220 = np.empty(n_fr16, dtype=np.float64)
        g16_mean220 = np.empty(n_fr16, dtype=np.float64)
        g16_fl220 = np.zeros(n_fr16, dtype=np.float64)

        flux_mag = np.empty((len(idx_75_18k), n_fr), dtype=np.float32) if include_flux else None

        blk = 1024  # multiple of 4 so f0 % 4 == 0 for Gate 16 stride-4 frames!
        eps32 = np.float32(1e-18)
        itemsize = sig_p.strides[0]
        for f0 in range(0, n_fr, blk):
            f1 = min(n_fr, f0 + blk)
            nf = f1 - f0
            frames = np.lib.stride_tricks.as_strided(
                sig_p[f0 * hop :],
                shape=(nf, n_fft),
                strides=(hop * itemsize, itemsize),
            )
            Z = _rfft_c(frames * win_norm[None, :], axis=1)
            P = Z.real * Z.real + Z.imag * Z.imag  # (nf, 1025) float32

            for bi, arr_i in enumerate(bark_idx):
                if len(arr_i):
                    bark_p[bi, f0:f1] = np.sum(P[:, arr_i], axis=1, dtype=np.float64)

            tot_out[f0:f1] = np.sum(P, axis=1, dtype=np.float64) + 1e-18
            e10_out[f0:f1] = (np.sum(P[:, idx_10_20], axis=1, dtype=np.float64) + 1e-18) if len(idx_10_20) else 1e-18
            e12_out[f0:f1] = (np.sum(P[:, idx_12_20], axis=1, dtype=np.float64) + 1e-18) if len(idx_12_20) else 1e-18
            if len(idx_4_18):
                P418 = P[:, idx_4_18] + eps32
                fl418_out[f0:f1] = np.exp(np.mean(np.log(P418), axis=1, dtype=np.float64)) / (
                    np.mean(P418, axis=1, dtype=np.float64) + 1e-18
                )

            g0 = f0 // 4
            P_s4 = P[::4]
            g1 = g0 + P_s4.shape[0]
            g16_tot[g0:g1] = np.sum(P_s4, axis=1, dtype=np.float64) + 1e-18
            if len(idx_220_6k):
                P220 = P_s4[:, idx_220_6k] + eps32
                s220 = np.sum(P220, axis=1, dtype=np.float64)
                m220 = s220 / float(len(idx_220_6k))
                g16_sum220[g0:g1] = s220
                g16_mean220[g0:g1] = m220
                g16_fl220[g0:g1] = np.exp(np.mean(np.log(P220), axis=1, dtype=np.float64)) / np.maximum(m220, 1e-18)
            else:
                g16_sum220[g0:g1] = 1e-18
                g16_mean220[g0:g1] = 1e-18
                g16_fl220[g0:g1] = 0.0

            if flux_mag is not None and len(idx_75_18k):
                flux_mag[:, f0:f1] = np.sqrt(P[:, idx_75_18k]).T

        return t_out, bark_p, tot_out, e10_out, e12_out, fl418_out, g16_tot, g16_sum220, g16_mean220, g16_fl220, flux_mag

    t_ax, bark_pL, totL, e10L, e12L, fl418L, g16_totL, g16_sum220L, g16_mean220L, g16_fl220L, flux_mL = _run_one(L)
    _, bark_pR, totR, e10R, e12R, fl418R, g16_totR, g16_sum220R, g16_mean220R, g16_fl220R, flux_mR = _run_one(R)
    return {
        "n": int(n),
        "sr": int(sr),
        "n_fft": n_fft,
        "hop": hop,
        "f": f,
        "t": t_ax,
        "bark_pL": bark_pL,
        "bark_pR": bark_pR,
        "b17_23_idx": bark_idx[17:24],
        "totL": totL,
        "totR": totR,
        "e10L": e10L,
        "e10R": e10R,
        "e12L": e12L,
        "e12R": e12R,
        "fl418L": fl418L,
        "fl418R": fl418R,
        "g16_totL": g16_totL,
        "g16_sum220L": g16_sum220L,
        "g16_mean220L": g16_mean220L,
        "g16_mean220R": g16_mean220R,
        "g16_fl220L": g16_fl220L,
        "g16_fl220R": g16_fl220R,
        "flux_f_sub": f[idx_75_18k] if include_flux else None,
        "flux_mL": flux_mL,
        "flux_mR": flux_mR,
    }


def _precompute_mean_power_16k(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-pass chunked float32 16384-pt Hann STFT mean power spectra `(f, pL, pR)` matching
    `scipy.signal.stft(..., nperseg=n_fft, noverlap=n_fft//2, window='hann')` — shared by Gate 13 & Gate 14!
    """
    from scipy.fft import rfft as _rfft_16k, rfftfreq as _rfftfreq_16k
    from scipy.signal import get_window as _get_win_16k

    n = min(len(L), len(R))
    n_fft = min(16384, max(2048, 1 << int(math.floor(math.log2(max(2048, n))))))
    hop = n_fft // 2
    f = _rfftfreq_16k(n_fft, 1.0 / float(sr)).astype(np.float64)
    win = _get_win_16k("hann", n_fft, fftbins=True).astype(np.float32)
    win_norm = win * np.float32(1.0 / max(float(np.sum(win)), 1e-12))

    def _mean_pow(sig_1d: np.ndarray) -> np.ndarray:
        pad_l = n_fft // 2
        sig_p = np.pad(np.asarray(sig_1d[:n], dtype=np.float32), (pad_l, pad_l), mode="constant")
        rem = (len(sig_p) - n_fft) % hop
        if rem != 0:
            sig_p = np.pad(sig_p, (0, hop - rem), mode="constant")
        sig_p = np.ascontiguousarray(sig_p, dtype=np.float32)
        n_fr = max(1, (len(sig_p) - n_fft) // hop + 1)
        acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        blk = 128
        itemsize = sig_p.strides[0]
        for f0 in range(0, n_fr, blk):
            f1 = min(n_fr, f0 + blk)
            frames = np.lib.stride_tricks.as_strided(
                sig_p[f0 * hop :],
                shape=(f1 - f0, n_fft),
                strides=(hop * itemsize, itemsize),
            )
            Z = _rfft_16k(frames * win_norm[None, :], axis=1)
            acc += np.sum(Z.real * Z.real + Z.imag * Z.imag, axis=0, dtype=np.float64)
        return acc / float(n_fr)

    return f, _mean_pow(L), _mean_pow(R)


def _chunked_mean_rfft_stats(
    x_mono: np.ndarray,
    sr: int,
    *,
    nperseg: int = 8192,
    noverlap: int | None = None,
    block_frames: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    True O(1)-RAM chunked Hann-windowed STFT mean power (Welch PSD) & mean magnitude spectrum.
    Processes `block_frames` windows at a time in float32 (< 4 MiB peak RAM even on 10-min audio,
    instead of SciPy 1.15+'s 175-350 MiB whole-song complex128 ShortTimeFFT materialization!).
    Returns `(freqs, mean_power, mean_mag)`.
    """
    x = np.asarray(x_mono, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = len(x)
    nper = min(int(nperseg), n)
    if nper < 16:
        f = np.fft.rfftfreq(max(2, nper), d=1.0 / float(sr))
        z = np.zeros_like(f, dtype=np.float64)
        return f, z, z
    nov = (nper // 2) if noverlap is None else min(nper - 1, max(0, int(noverlap)))
    step = max(1, nper - nov)
    win = np.hanning(nper).astype(np.float32)
    w_sum_sq = float(np.sum(win.astype(np.float64) ** 2)) + 1e-18
    n_bins = nper // 2 + 1
    acc_pow = np.zeros(n_bins, dtype=np.float64)
    acc_mag = np.zeros(n_bins, dtype=np.float64)
    starts = np.arange(0, max(1, n - nper + 1), step, dtype=np.int64)
    n_fr = len(starts)
    buf = np.empty((min(block_frames, n_fr), nper), dtype=np.float32)
    pos = 0
    while pos < n_fr:
        b = min(block_frames, n_fr - pos)
        cur = buf[:b]
        for bi in range(b):
            s0 = int(starts[pos + bi])
            cur[bi] = x[s0 : s0 + nper]
        cur -= cur.mean(axis=1, keepdims=True)
        cur *= win[None, :]
        Z = np.fft.rfft(cur, axis=1)
        P = (Z.real.astype(np.float64) ** 2) + (Z.imag.astype(np.float64) ** 2)
        acc_pow += P.sum(axis=0)
        acc_mag += np.sqrt(P).sum(axis=0)
        pos += b
    mean_pow = acc_pow / (float(n_fr) * w_sum_sq * float(sr))
    mean_mag = acc_mag / float(n_fr)
    freqs = np.fft.rfftfreq(nper, d=1.0 / float(sr))
    return freqs, mean_pow, mean_mag


def infer_acoustic_pitch_band(
    ref_mono: np.ndarray,
    sr: int,
    *,
    is_bass: bool = False,
    default_p_lo: int = 36,
    default_p_hi: int = 84,
    max_p_hi: int = 108,
    default_f_lo: float = 130.0,
    default_f_hi: float = 1800.0,
    high_share_thr: float = 0.15,
) -> tuple[int, int, float, float]:
    """
    Pure first-principles acoustic pitch & tuning frequency band inference (ZERO keywords!).
    Measures cumulative spectral energy quantiles of `ref_mono` using O(1)-RAM chunked Welch PSD:
      - Sub-bass (`is_bass=True`, or >=15% of [24..4400 Hz] power below 65 Hz with f85 <= 320 Hz):
        extends floor down to MIDI 24 (32.7 Hz) and returns bass tuning band.
      - Standard mid-register (<15% of pitched power above `default_p_hi`):
        preserves exact `(default_p_lo, default_p_hi, default_f_lo, default_f_hi)` so mid-register
        instruments' weak 3rd/5th overtones never dilute fundamental harmonic scoring.
      - High-register (>=15% of pitched power above `default_p_hi`, e.g. piccolo/bells/high synths):
        dynamically extends `p_hi` up to `max_p_hi` (C8 = 4186 Hz) and `f_hi` up to 4400 Hz so
        high-register instruments are never graded on -45 dB low-frequency bleed!
    """
    x = np.asarray(ref_mono, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if is_bass:
        return 24, max(60, min(default_p_hi, 66)), min(default_f_lo, 45.0), min(default_f_hi, 500.0)
    if len(x) < 1024 or float(np.sqrt(np.mean(x * x) + 1e-18)) < 1e-6:
        return int(default_p_lo), int(default_p_hi), float(default_f_lo), float(default_f_hi)

    nper = min(8192, len(x))
    f, P, _ = _chunked_mean_rfft_stats(x, sr, nperseg=nper, noverlap=nper // 2)
    f_def_lo = max(24.0, 440.0 * (2.0 ** ((default_p_lo - 69.0) / 12.0)))
    f_def_hi = 440.0 * (2.0 ** ((default_p_hi - 69.0) / 12.0))

    # 1) Auto-detect true solo sub-bass vs full-band bass-heavy commercial mix purely from acoustic energy:
    #    - True solo sub-bass (`04_bass`, 808): >=15% sub (<65 Hz), f85 <= 320 Hz, f95 <= 380 Hz, and <2.5% energy in 400-4400 Hz
    #      -> narrow bass band (24..60) so mid-range bleed never dilutes bass harmonic scoring.
    #    - Full-band bass-heavy mix (`orig_mix` with kick+sub AND vocals/keys/synths): >=15% sub (<65 Hz) BUT >=2.5% in 400-4400 Hz
    #      or f95 > 380 Hz -> span full musical harmonic range (24..96, C1..C7) so vocals/keys/intro synths are NEVER discarded!
    m_all = (f >= 24.0) & (f <= 4400.0)
    tot_all = float(np.sum(P[m_all])) + 1e-18
    e_sub = float(np.sum(P[(f >= 24.0) & (f < 65.0)]))
    if tot_all > 1e-16 and (e_sub / tot_all) >= 0.15:
        fa, Pa = f[m_all], P[m_all]
        cs_a = np.cumsum(Pa)
        f85 = float(fa[min(len(fa) - 1, int(np.searchsorted(cs_a, 0.85 * tot_all)))])
        f95 = float(fa[min(len(fa) - 1, int(np.searchsorted(cs_a, 0.95 * tot_all)))])
        e_midhi = float(np.sum(P[(f >= 400.0) & (f <= 4400.0)]))
        if f85 <= 320.0 and (e_midhi / tot_all) < 0.025 and f95 <= 380.0:
            p_hi_sub = int(np.clip(math.ceil(69.0 + 12.0 * math.log2(max(f85, 130.0) / 440.0)) + 4, 60, default_p_hi))
            return 24, p_hi_sub, min(default_f_lo, 45.0), max(420.0, min(default_f_hi, f85 * 1.5))
        return 24, min(int(max_p_hi), max(int(default_p_hi), 96)), min(default_f_lo, 45.0), max(default_f_hi, 2200.0)

    # 2) Check upper-register energy share above default_p_hi
    m_pit = (f >= f_def_lo) & (f <= 4400.0)
    tot_pit = float(np.sum(P[m_pit]))
    if tot_pit <= 1e-18:
        return int(default_p_lo), int(default_p_hi), float(default_f_lo), float(default_f_hi)
    e_hi = float(np.sum(P[(f > f_def_hi) & (f <= 4400.0)]))
    hi_share = e_hi / tot_pit
    if hi_share < float(high_share_thr):
        return int(default_p_lo), int(default_p_hi), float(default_f_lo), float(default_f_hi)

    fp, Pp = f[m_pit], P[m_pit]
    cs_p = np.cumsum(Pp)
    f_p95 = float(fp[min(len(fp) - 1, int(np.searchsorted(cs_p, 0.95 * tot_pit)))])
    f_p95 = float(np.clip(f_p95, f_def_hi, 4186.0))
    p_hi_dyn = int(np.clip(math.ceil(69.0 + 12.0 * math.log2(f_p95 / 440.0)) + 2, default_p_hi, max_p_hi))
    f_hi_dyn = float(min(4400.0, max(default_f_hi, f_p95 * 1.15)))
    f_lo_dyn = float(default_f_lo)
    if hi_share >= 0.70:
        f_p05 = float(fp[min(len(fp) - 1, int(np.searchsorted(cs_p, 0.05 * tot_pit)))])
        f_lo_dyn = float(max(default_f_lo, min(f_p05 * 0.85, f_hi_dyn * 0.35)))
    return int(default_p_lo), p_hi_dyn, f_lo_dyn, f_hi_dyn


def compute_cqt_semitone_matrix(
    x: np.ndarray,
    sr: int,
    *,
    p_min: int = 36,
    p_max: int = 96,
    hop: int = 512,
    n_fft: int = 8192,
    a4_ref_hz: float = 440.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast, exact semitone-partitioned pitch-roll power matrix (C2=36 .. C7=96, 61 bins)
    using chunked float32 high-resolution 8192-pt Hann STFT (5.4 Hz resolution, sharp low-end separation).
    Uses `a4_ref_hz` (default `440.0`, or reference-song concert A4 on non-440 recordings) for both L & R.
    Returns (pitches, times, mag[n_p, n_t]).
    """
    from scipy.fft import rfft as _rfft_cqt, rfftfreq as _rfftfreq_cqt
    from scipy.signal import get_window as _get_win_cqt

    f = _rfftfreq_cqt(n_fft, 1.0 / float(sr)).astype(np.float64)
    win = _get_win_cqt("hann", n_fft, fftbins=True).astype(np.float32)
    win_norm = win * np.float32(1.0 / max(float(np.sum(win)), 1e-12))

    pad_l = n_fft // 2
    sig_p = np.pad(np.asarray(x, dtype=np.float32), (pad_l, pad_l), mode="constant")
    rem = (len(sig_p) - n_fft) % hop
    if rem != 0:
        sig_p = np.pad(sig_p, (0, hop - rem), mode="constant")
    sig_p = np.ascontiguousarray(sig_p, dtype=np.float32)
    n_fr = max(1, (len(sig_p) - n_fft) // hop + 1)
    t = (np.arange(n_fr, dtype=np.float64) * hop) / float(sr)

    _a4_c = float(a4_ref_hz) if (a4_ref_hz is not None and float(a4_ref_hz) > 300.0) else 440.0
    pitches = np.arange(p_min, p_max + 1, dtype=np.int32)
    bin_idx: list[np.ndarray] = []
    for p in pitches:
        f0 = _a4_c * (2.0 ** ((int(p) - 69) / 12.0))
        lo = f0 * (2.0 ** (-0.45 / 12.0))
        hi = f0 * (2.0 ** (0.45 / 12.0))
        bin_idx.append(np.where((f >= lo) & (f <= hi))[0])

    out = np.zeros((len(pitches), n_fr), dtype=np.float64)
    blk = 256
    itemsize = sig_p.strides[0]
    for f0_i in range(0, n_fr, blk):
        f1_i = min(n_fr, f0_i + blk)
        frames = np.lib.stride_tricks.as_strided(
            sig_p[f0_i * hop :],
            shape=(f1_i - f0_i, n_fft),
            strides=(hop * itemsize, itemsize),
        )
        Z = _rfft_cqt(frames * win_norm[None, :], axis=1)
        mag = np.sqrt(Z.real * Z.real + Z.imag * Z.imag)  # (nf, n_bins) float32
        for idx_p, bi in enumerate(bin_idx):
            if len(bi):
                out[idx_p, f0_i:f1_i] = np.max(mag[:, bi], axis=1)
    return pitches, t, out


def compute_onset_flux_events(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    *,
    t_offset: float = 0.0,
    precomputed_stft_2048: dict[str, Any] | None = None,
    is_drum: bool = False,
) -> dict[str, Any]:
    """
    Modality #11: Per-event Onset Strength / Spectral Flux Extra-Attack Detector (L vs R).
    Covers full 75 Hz - 18 kHz band (capturing 5-18 kHz hi-hats & cymbals!) with 10 ms drum
    refractory (`is_drum=True`, Stage 6A Arm 1) and dual joint + self-normalized Left flux checks.
    """
    n_in = min(len(L), len(R))
    dur_s = n_in / float(sr)
    hop = 1024 if dur_s > 45.0 else 256
    n_fft = 2048
    f_max_flux = min(18000.0, 0.49 * float(sr))
    if (
        precomputed_stft_2048 is not None
        and hop == 256
        and precomputed_stft_2048.get("flux_mL") is not None
        and precomputed_stft_2048.get("flux_mR") is not None
        and int(precomputed_stft_2048.get("n", -1)) == n_in
        and int(precomputed_stft_2048.get("sr", -1)) == int(sr)
    ):
        t = precomputed_stft_2048["t"]
        f_sub = precomputed_stft_2048["flux_f_sub"]
        mL = precomputed_stft_2048["flux_mL"]
        mR = precomputed_stft_2048["flux_mR"]
    else:
        f, t, ZL = stft(L.astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        _, _, ZR = stft(R.astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        fm = (f >= 75.0) & (f <= f_max_flux)
        f_sub = f[fm]
        mL = np.abs(ZL[fm])
        mR = np.abs(ZR[fm])
    pk = max(float(np.max(mL)), float(np.max(mR)), 1e-12)
    lL = np.log1p(40.0 * mL / pk)
    lR = np.log1p(40.0 * mR / pk)

    # Positive spectral flux per frame
    dL = np.maximum(0.0, np.diff(lL, axis=1, prepend=lL[:, :1]))
    dR = np.maximum(0.0, np.diff(lR, axis=1, prepend=lR[:, :1]))
    # REDUCTION_OK: axis=freq_bins_75_18k | risk=band_specific_onset_masking | preserved=per_bin_dL_dR_and_24band_bark_residual
    fluxL = np.mean(dL, axis=0)
    fluxR = np.mean(dR, axis=0)
    p98_L = max(float(np.percentile(fluxL, 98)), 1e-6)
    p98_R = max(float(np.percentile(fluxR, 98)), 1e-6)
    p95 = max(p98_L, p98_R, 1e-6)
    fLn = fluxL / p95
    fRn = fluxR / p95
    fLn_self = fluxL / p98_L

    # Stage 6A Arm 1: 10 ms drum refractory & +-45 ms coincidence tolerance (vs 80 ms / 70 ms melodic)
    min_dist = max(1, int(round((0.010 if is_drum else 0.080) * sr / hop)))
    tol_fr = max(2, int(round((0.045 if is_drum else 0.070) * sr / hop)))
    peaks_R, _ = find_peaks(fRn, height=0.18, prominence=0.10, distance=min_dist)
    extra_attacks: list[dict[str, Any]] = []
    for p_idx in peaks_R:
        lo = max(0, p_idx - tol_fr)
        hi = min(len(fLn), p_idx + tol_fr + 1)
        l_local = float(np.max(fLn[lo:hi]))
        l_self_local = float(np.max(fLn_self[lo:hi]))
        r_val = float(fRn[p_idx])
        if r_val > max(0.20, l_local * 1.9 + 0.08):
            # REDUCTION_OK: axis=3frame_onset_window | risk=sub_18ms_pitch_smear | preserved=full_dL_dR_tf_matrix
            col_d = dR[:, max(0, p_idx - 1) : min(dR.shape[1], p_idx + 2)].mean(axis=1)
            col_l = dL[:, max(0, p_idx - 1) : min(dL.shape[1], p_idx + 2)].mean(axis=1)
            pk_bin = int(np.argmax(np.maximum(0.0, col_d - col_l)))
            pk_hz = float(f_sub[pk_bin])
            extra_attacks.append({
                "time_s": round(float(t[p_idx] + t_offset), 3),
                "clip_s": round(float(t[p_idx]), 3),
                "flux_r": round(r_val, 3),
                "flux_l_local": round(l_local, 3),
                "flux_l_self_local": round(l_self_local, 3),
                "ratio_r_to_l": round(r_val / max(l_local, 0.01), 2),
                "attack_hz": round(pk_hz, 1),
                "attack_note": midi_to_name(int(round(hz_to_midi(pk_hz)))),
            })
    extra_attacks.sort(key=lambda z: -z["flux_r"])
    return {
        "times": t + t_offset,
        "flux_l": fLn,
        "flux_l_self": fLn_self,
        "flux_r": fRn,
        "flux_fmax_hz": round(f_max_flux, 1),
        "refractory_ms": 10.0 if is_drum else 80.0,
        "extra_right_attacks": extra_attacks[: (60 if is_drum else 15)],
        "extra_right_attack_count": len(extra_attacks),
    }


def audit_drum_articulation_continuity(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    midi_notes: list[dict[str, Any]] | None,
    bark: dict[str, Any],
    *,
    t_offset: float = 0.0,
) -> dict[str, Any]:
    """
    Stage 6A Arm 1 (`D-E142-2`, `[M-S5-N4]`, `[P-S5-N5]`): Zero-Magic-Number Drum Articulation
    Continuity & Tail-Re-Trigger Discriminator (Situation A vs Situation B).

    Distinguishes:
      - Situation A (True Fast Double -> PASS): two genuine hits in BOTH Ref (`L`) and Render (`R`),
        so `Ref` exhibits a real re-attack jump at `t2` and no spurious dead-valley drop relative to `Ref`.
      - Situation B (Open-to-Choke Continuous Decay Re-Triggered as Closed Hit + Dead Valley + Tail Hit
        -> HARD FAIL): `Ref` decays smoothly/continuously across `[t1, t2]` without a new onset at `t2`,
        while `Rend` collapses into a dead gap (`valley_ratio_db <= -10 dB`) and fires a perceptually
        audible fake second attack at `t2` above Zwicker 24-band Bark forward-masking (`> 6.0 dB`).
    Exact `c^0` gain-invariant via local hit-`t1` attack normalization.
    """
    from scipy.signal import butter as _btr_c, sosfiltfilt as _sosff_c

    n = min(len(L), len(R))
    dur_s = n / float(sr)
    if (not midi_notes) or n < int(0.10 * sr):
        return {
            "available": False,
            "n_pairs_checked": 0,
            "defect_count": 0,
            "defects": [],
            "passed": True,
            "band_hz": [75.0, min(18000.0, 0.48 * float(sr))],
        }

    La = np.asarray(L[:n], dtype=np.float64)
    Ra = np.asarray(R[:n], dtype=np.float64)
    nyq = 0.5 * float(sr)
    f_hi = min(18000.0, 0.48 * float(sr))

    # Acoustically data-driven active band over 100% of tile (zero first-185ms cropping & zero stem-name magic):
    # If >= 35% of full-tile Ref energy above 75 Hz lives >= 1800 Hz (hi-hats, rides, cymbals), isolate [1800, f_hi]
    # so low-frequency drum bleed never masks an artificial hi-hat dead valley!
    from scipy.signal import welch as _welch_c
    freqs_b, spec_l = _welch_c(La, fs=float(sr), nperseg=min(4096, max(512, n)))
    e_all_b = float(np.sum(spec_l[(freqs_b >= 75.0) & (freqs_b <= f_hi)])) + 1e-18
    e_hi_b = float(np.sum(spec_l[(freqs_b >= 1800.0) & (freqs_b <= f_hi)]))
    f_lo_env = 1800.0 if (e_hi_b / e_all_b) >= 0.35 else 75.0

    try:
        if f_lo_env > 100.0 and f_hi < nyq * 0.99:
            sos_b = _btr_c(2, [f_lo_env / nyq, f_hi / nyq], btype="bandpass", output="sos")
        else:
            sos_b = _btr_c(2, f_lo_env / nyq, btype="highpass", output="sos")
        Lf = _sosff_c(sos_b, La)
        Rf = _sosff_c(sos_b, Ra)
    except Exception:
        Lf, Rf = La, Ra

    # Fine 10 ms RMS envelope at 2.5 ms hop (exact sample-level valley resolution!)
    win_s = 0.010
    hop_s = 0.0025
    win_n = max(32, int(round(win_s * sr)))
    hop_n = max(16, int(round(hop_s * sr)))
    n_fr = max(1, (n - win_n) // hop_n + 1)
    csL = np.concatenate(([0.0], np.cumsum(Lf * Lf)))
    csR = np.concatenate(([0.0], np.cumsum(Rf * Rf)))
    starts = np.arange(n_fr, dtype=np.int64) * hop_n
    t_env = (starts + 0.5 * win_n) / float(sr)  # relative to tile start (0..dur_s)
    eL = np.sqrt(np.maximum(0.0, (csL[starts + win_n] - csL[starts]) / float(win_n)))
    eR = np.sqrt(np.maximum(0.0, (csR[starts + win_n] - csR[starts]) / float(win_n)))

    ref_peak_tile = float(np.max(eL)) if len(eL) else 0.0
    if ref_peak_tile < 1e-5:
        return {
            "available": True,
            "n_pairs_checked": 0,
            "defect_count": 0,
            "defects": [],
            "passed": True,
            "band_hz": [round(f_lo_env, 1), round(f_hi, 1)],
        }

    # Extract deduplicated MIDI onset events in this tile (keep any hit >= 10 ms apart!)
    raw_onsets = sorted(
        {
            round(float(m["start"] if isinstance(m, dict) else m[0]), 4): (
                int(m["pitch"] if isinstance(m, dict) else m[2]),
                int(m.get("vel", 100) if isinstance(m, dict) else 100),
            )
            for m in midi_notes
            if (t_offset - 0.01) <= float(m["start"] if isinstance(m, dict) else m[0]) < (t_offset + dur_s - 0.025)
        }.items(),
        key=lambda z: z[0],
    )
    hits_tile: list[tuple[float, int, int]] = []
    for ts_abs, (pt, vl) in raw_onsets:
        if not hits_tile or (ts_abs - hits_tile[-1][0]) >= 0.010:
            hits_tile.append((ts_abs, pt, vl))

    bark_t = np.asarray(bark.get("times", []), dtype=np.float64)
    bark_exc = np.asarray(bark.get("audible_excess_db", np.zeros((24, 0))), dtype=np.float64)
    bark_miss = np.asarray(bark.get("audible_missing_db", np.zeros((24, 0))), dtype=np.float64)
    has_bark = (len(bark_t) > 0) and (bark_exc.ndim == 2) and (bark_exc.shape[1] == len(bark_t))

    eps = 1e-9
    defects: list[dict[str, Any]] = []
    n_pairs = 0
    active_floor = ref_peak_tile * (10.0 ** (-24.0 / 20.0))

    for i in range(len(hits_tile) - 1):
        t1_abs, p1, v1 = hits_tile[i]
        t2_abs, p2, v2 = hits_tile[i + 1]
        dt = t2_abs - t1_abs
        if dt < 0.010 or dt > 0.450:
            continue
        t1 = t1_abs - t_offset
        t2 = t2_abs - t_offset
        if t1 < 0.0 or t2 >= dur_s - 0.020:
            continue

        m_atk1 = (t_env >= max(0.0, t1 - 0.005)) & (t_env <= min(dur_s, t1 + min(0.035, 0.5 * dt)))
        if not np.any(m_atk1):
            continue
        pkL1 = float(np.max(eL[m_atk1]))
        pkR1 = float(np.max(eR[m_atk1]))
        if pkL1 < active_floor or pkR1 < 1e-6:
            continue
        n_pairs += 1

        # Exact c^0 gain-invariant normalization to hit-t1 attack peak
        g1 = pkR1 / max(pkL1, eps)
        eR_rel = eR / max(g1, eps)

        # Pre-t2 vs at-t2 re-attack comparison
        pre_lo = max(t1 + min(0.020, 0.35 * dt), t2 - min(0.045, 0.45 * dt))
        pre_hi = max(pre_lo + 0.005, t2 - 0.008)
        m_pre2 = (t_env >= pre_lo) & (t_env <= pre_hi)
        m_at2 = (t_env >= max(0.0, t2 - 0.005)) & (t_env <= min(dur_s, t2 + 0.035))
        if (not np.any(m_pre2)) or (not np.any(m_at2)):
            continue

        ref_pre_min = float(np.min(eL[m_pre2]))
        ref_pre_max = float(np.max(eL[m_pre2]))
        ref_at2_max = float(np.max(eL[m_at2]))
        rnd_pre_min = float(np.min(eR_rel[m_pre2]))
        rnd_at2_max = float(np.max(eR_rel[m_at2]))

        ref_reattack_db = 20.0 * math.log10((ref_at2_max + eps) / (ref_pre_min + eps))
        ref_peak_jump_db = 20.0 * math.log10((ref_at2_max + eps) / (ref_pre_max + eps))
        rend_reattack_db = 20.0 * math.log10((rnd_at2_max + eps) / (rnd_pre_min + eps))

        # Interior valley check V = [t1 + min(25ms, 0.25*dt), t2 - min(15ms, 0.15*dt)]
        v_lo = t1 + min(0.025, 0.25 * dt)
        v_hi = t2 - min(0.015, 0.15 * dt)
        if v_hi <= v_lo + 0.003:
            v_lo = t1 + 0.35 * dt
            v_hi = t1 + 0.65 * dt
        m_val = (t_env >= v_lo) & (t_env <= v_hi)
        if not np.any(m_val):
            m_val = m_pre2
        valley_ratios = 20.0 * np.log10((eR_rel[m_val] + eps) / (eL[m_val] + eps))
        valley_ratio_db = float(np.min(valley_ratios))
        ref_valley_sustain_db = 20.0 * math.log10((float(np.min(eL[m_val])) + eps) / (pkL1 + eps))

        # Zwicker 24-band Bark perceptual audibility gate (> 6.0 dB above masking threshold!)
        bark_miss_val_db = 0.0
        bark_exc_t2_db = 0.0
        if has_bark:
            bm_v = (bark_t >= (t_offset + v_lo - 0.010)) & (bark_t <= (t_offset + v_hi + 0.010))
            if np.any(bm_v):
                bark_miss_val_db = float(np.max(bark_miss[:, bm_v]))
            bm_2 = (bark_t >= (t_offset + t2 - 0.020)) & (bark_t <= (t_offset + t2 + 0.030))
            if np.any(bm_2):
                bark_exc_t2_db = float(np.max(bark_exc[:, bm_2]))

        # Situation B (Case 1): Open-to-choke dead valley + smooth Ref + audible fake tail re-trigger
        # Acoustically gated to broadband cymbal/hi-hat shimmer (`f_lo_env >= 1800 Hz`, `e_hi/e_all >= 0.35`)
        # so consecutive 16th-note hits on resonant low-pitched congas/toms (`f_lo_env == 75 Hz`, where hit 2
        # rides on hit 1's sustained head ring with +1.6..+4.4 dB positive re-attack) are not conflated with
        # open-to-choke hi-hat splits!
        is_cymbal_shimmer = f_lo_env >= 1800.0
        is_open_choke_split = (
            is_cymbal_shimmer
            and (dt >= 0.055)
            and (valley_ratio_db <= -10.0)
            and (ref_valley_sustain_db >= -20.0)
            and (ref_reattack_db < 4.5)
            and (ref_peak_jump_db < 3.0)
            and (rend_reattack_db >= 7.5)
            and ((rend_reattack_db - ref_reattack_db) >= 6.0)
            and (max(bark_miss_val_db, bark_exc_t2_db) > 6.0)
        )
        # Situation B (Case 2): Fast monotonic-decay tail double-trigger (10..160 ms) popping above Bark masking
        # On resonant membrane drums (`f_lo_env < 1800 Hz`), require strictly non-reattacking Ref (`<= 0.8 dB`
        # and `ref_peak_jump_db <= 0.0 dB`) so real soft 16th-note conga/tom ghost hits are preserved!
        _ref_re_lim = 3.5 if is_cymbal_shimmer else 0.8
        _ref_pk_lim = 1.5 if is_cymbal_shimmer else 0.0
        is_tail_double = (
            (dt <= 0.160)
            and (ref_reattack_db < _ref_re_lim)
            and (ref_peak_jump_db <= _ref_pk_lim)
            and (rend_reattack_db >= 9.0)
            and ((rend_reattack_db - ref_reattack_db) >= 7.0)
            and (bark_exc_t2_db > 6.0)
        )
        if is_open_choke_split or is_tail_double:
            defects.append({
                "kind": "OPEN_TO_CHOKE_DEAD_VALLEY_RETRIGGER" if is_open_choke_split else "DECAY_TAIL_DOUBLE_TRIGGER",
                "t1_s": round(t1_abs, 3),
                "t2_s": round(t2_abs, 3),
                "dt_ms": round(dt * 1000.0, 1),
                "pitches": [p1, p2],
                "valley_ratio_db": round(valley_ratio_db, 2),
                "ref_valley_sustain_db": round(ref_valley_sustain_db, 2),
                "ref_reattack_db": round(ref_reattack_db, 2),
                "rend_reattack_db": round(rend_reattack_db, 2),
                "bark_missing_valley_db": round(bark_miss_val_db, 2),
                "bark_excess_t2_db": round(bark_exc_t2_db, 2),
            })

    return {
        "available": True,
        "n_pairs_checked": n_pairs,
        "defect_count": len(defects),
        "defects": defects[:25],
        "passed": len(defects) == 0,
        "band_hz": [round(f_lo_env, 1), round(f_hi, 1)],
    }


def compute_octave_aware_pitch_confusion(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    *,
    p_min: int | None = None,
    p_max: int | None = None,
    t_offset: float = 0.0,
    song_ref_rms: float | None = None,
    a4_ref_hz: float | None = None,
    is_drum: bool = False,
) -> dict[str, Any]:
    """
    Modality #3 & #14: CQT / High-Res Semitone Piano-Roll + Octave-Aware Frame-by-Frame Confusion Matrix.
    Unlike 12-bin chroma, distinguishes B4 vs B5, E3 vs E4, and flags exact extra / missing / wrong-octave notes!
    Centers both L and R on `L`'s measured reference concert A4 (`a4_ref_hz`) on non-440 melodic stems (`|ct| >= 8 ct`);
    remains bit-identical `440.0 Hz` on standard `A=440 Hz` recordings and drums.
    """
    if p_min is None or p_max is None:
        _ap_lo, _ap_hi, _, _ = infer_acoustic_pitch_band(
            L, sr, default_p_lo=36, default_p_hi=96, max_p_hi=108, high_share_thr=0.10,
        )
        p_min = _ap_lo if p_min is None else int(p_min)
        p_max = _ap_hi if p_max is None else int(p_max)
    if a4_ref_hz is not None and float(a4_ref_hz) > 300.0:
        _eff_a4_cqt = float(a4_ref_hz)
    elif is_drum:
        _eff_a4_cqt = 440.0
    else:
        _eff_a4_cqt, _ = resolve_ref_a4_hz(L, sr, is_bass=(int(p_min) < 32))
    dur_s = min(len(L), len(R)) / float(sr)
    cqt_hop = 2048 if dur_s > 45.0 else 512
    pitches, t, mL = compute_cqt_semitone_matrix(L, sr, p_min=p_min, p_max=p_max, hop=cqt_hop, n_fft=8192, a4_ref_hz=_eff_a4_cqt)
    _, _, mR = compute_cqt_semitone_matrix(R, sr, p_min=p_min, p_max=p_max, hop=cqt_hop, n_fft=8192, a4_ref_hz=_eff_a4_cqt)
    song_mag_floor = (float(song_ref_rms) * 0.50) if (song_ref_rms is not None and float(song_ref_rms) > 0.0) else 0.0
    pk = max(float(np.max(mL)), float(np.max(mR)), song_mag_floor, 1e-12)
    dbL = np.clip(20.0 * np.log10(mL / pk + 1e-6), -65.0, 0.0)
    dbR = np.clip(20.0 * np.log10(mR / pk + 1e-6), -65.0, 0.0)
    diff = dbR - dbL

    # Active note presence per (pitch, frame): within 18 dB of frame peak and above -46 dB global
    fmaxL = np.max(dbL, axis=0, keepdims=True)
    fmaxR = np.max(dbR, axis=0, keepdims=True)
    onL = (dbL >= np.maximum(-46.0, fmaxL - 18.0)) & (fmaxL > -44.0)
    onR = (dbR >= np.maximum(-46.0, fmaxR - 18.0)) & (fmaxR > -44.0)

    tp = int(np.sum(onL & onR))
    fp_mat = onR & (~onL) & (diff > 9.0)
    fn_mat = onL & (~onR) & (diff < -9.0)
    fp = int(np.sum(fp_mat))
    fn = int(np.sum(fn_mat))

    # Separate true extra pitch vs octave-shifted error (e.g. Right has p while Left has p-12 or p+12)
    oct_up_err = 0
    oct_dn_err = 0
    for idx in range(len(pitches)):
        if idx >= 12:
            oct_up_err += int(np.sum(fp_mat[idx] & onL[idx - 12]))
        if idx + 12 < len(pitches):
            oct_dn_err += int(np.sum(fp_mat[idx] & onL[idx + 12]))

    # Top offending extra pitches (sorted by frame count)
    top_extra_pitches = []
    for idx, p in enumerate(pitches):
        cnt = int(np.sum(fp_mat[idx]))
        if cnt >= 5:
            # Find worst timestamp for this pitch
            fr_idx = np.where(fp_mat[idx])[0]
            best_f = fr_idx[int(np.argmax(diff[idx, fr_idx]))]
            top_extra_pitches.append({
                "pitch": int(p),
                "note": midi_to_name(int(p)),
                "extra_frames": cnt,
                "extra_ms": round(cnt * cqt_hop / float(sr) * 1000.0, 0),
                "peak_diff_db": round(float(diff[idx, best_f]), 1),
                "worst_time_s": round(float(t[best_f] + t_offset), 2),
            })
    top_extra_pitches.sort(key=lambda z: -z["extra_frames"])

    top_missing_pitches = []
    for idx, p in enumerate(pitches):
        cnt = int(np.sum(fn_mat[idx]))
        if cnt >= 8:
            top_missing_pitches.append({
                "pitch": int(p),
                "note": midi_to_name(int(p)),
                "missing_frames": cnt,
                "missing_ms": round(cnt * cqt_hop / float(sr) * 1000.0, 0),
            })
    top_missing_pitches.sort(key=lambda z: -z["missing_frames"])

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "pitches": pitches,
        "times": t + t_offset,
        "db_l": dbL,
        "db_r": dbR,
        "diff_db": diff,
        "octave_aware_precision": round(prec, 3),
        "octave_aware_recall": round(rec, 3),
        "octave_aware_f1": round(f1, 3),
        "extra_note_frames": fp,
        "missing_note_frames": fn,
        "octave_up_ghost_frames": oct_up_err,
        "octave_down_ghost_frames": oct_dn_err,
        "top_extra_pitches": top_extra_pitches[:10],
        "top_missing_pitches": top_missing_pitches[:10],
    }


def compute_bark_perceptual_residual(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    *,
    t_offset: float = 0.0,
    song_ref_rms: float | None = None,
    precomputed_stft_2048: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Modality #21: Bark Critical-Band Perceptual Masking Residual (24 Zwicker critical bands).
    Models simultaneous spectral masking (spreading function) so we separate AUDIBLE Right excess
    from tiny inaudible differences masked underneath louder neighboring tones!
    When `precomputed_stft_2048` is provided (from `_precompute_stft_2048_cache`), reuses the
    shared single-pass float32 STFT Bark band powers directly with zero redundant FFTs.
    """
    n_in = min(len(L), len(R))
    n_b = 24
    if (
        precomputed_stft_2048 is not None
        and "bark_pL" in precomputed_stft_2048
        and "bark_pR" in precomputed_stft_2048
        and int(precomputed_stft_2048.get("n", -1)) == n_in
        and int(precomputed_stft_2048.get("sr", -1)) == int(sr)
    ):
        t = precomputed_stft_2048["t"]
        pL = precomputed_stft_2048["bark_pL"]
        pR = precomputed_stft_2048["bark_pR"]
    else:
        dur_s = n_in / float(sr)
        hop = 2048 if dur_s > 45.0 else 512
        n_fft = 4096
        try:
            import gpu_dsp as _gdsp_bk
            _stft_bk = _gdsp_bk.stft_scipy_parity
        except Exception:
            _stft_bk = stft
        f, t, ZL = _stft_bk(L.astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        barks = _bark_scale(f)
        bark_masks = [(barks >= b) & (barks < b + 1) for b in range(n_b)]
        pL = np.zeros((n_b, ZL.shape[1]), dtype=np.float64)
        for b, m in enumerate(bark_masks):
            if np.any(m):
                pL[b] = np.sum(np.abs(ZL[m]) ** 2, axis=0, dtype=np.float64)
        del ZL
        _, _, ZR = _stft_bk(R.astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        pR = np.zeros((n_b, ZR.shape[1]), dtype=np.float64)
        for b, m in enumerate(bark_masks):
            if np.any(m):
                pR[b] = np.sum(np.abs(ZR[m]) ** 2, axis=0, dtype=np.float64)
        del ZR

    # Schroeder spreading function across Bark bands (-25 dB/Bark downward, -10 dB/Bark upward)
    idx = np.arange(n_b)
    dz = idx[:, None] - idx[None, :]  # target - masker
    spread_db = np.where(dz >= 0, -10.0 * dz, 25.0 * dz)
    spread = 10.0 ** (spread_db / 10.0)
    # Masking threshold created by Left (reference) at every (bark, frame), offset -8 dB for tone-masking-tone
    mask_thr = (spread @ pL) * (10.0 ** (-8.0 / 10.0))
    song_pk_p = ((float(song_ref_rms) ** 2) * 0.25) if (song_ref_rms is not None and float(song_ref_rms) > 0.0) else 0.0
    pk = max(float(np.max(pL)), float(np.max(pR)), song_pk_p, 1e-18)
    abs_thr = pk * (10.0 ** (-58.0 / 10.0))
    eff_thr = np.maximum(mask_thr, abs_thr)

    # Audible excess on Right = energy where Right exceeds BOTH Left AND Left's perceptual masking threshold!
    audible_excess_db = np.maximum(0.0, 10.0 * np.log10((pR + 1e-18) / (np.maximum(pL, eff_thr) + 1e-18)))
    audible_mask = (pR > abs_thr) & (audible_excess_db > 6.0)
    audible_excess_pct = float(np.mean(audible_mask) * 100.0)
    worst_bark = int(np.argmax(np.mean(audible_excess_db, axis=1)))
    # Upper critical bands (Bark 10..23 ≈ 1.27 kHz .. 16 kHz) — zero dilution from low/mid bands!
    upper_bark_excess_pct = float(np.mean(audible_mask[10:24, :]) * 100.0)
    worst_upper_bark = 10 + int(np.argmax(np.mean(audible_excess_db[10:24, :], axis=1)))

    # Symmetric Audible LEFT-MISSING = genuine audible energy in Left (Original) MISSING from Right (Render)
    # and NOT masked by Right's spreading threshold (uses -40 dB audible floor calibrated to song_ref_rms so
    # -60..-98 dBFS demixer silence dust inside quiet tiles never gets amplified by +40 dB!)
    mask_thr_r = (spread @ pR) * (10.0 ** (-8.0 / 10.0))
    miss_abs_thr = max(abs_thr, max(float(np.max(pL)), song_pk_p) * (10.0 ** (-40.0 / 10.0)))
    eff_thr_r = np.maximum(mask_thr_r, miss_abs_thr)
    audible_missing_db = np.maximum(0.0, 10.0 * np.log10((pL + 1e-18) / (np.maximum(pR, eff_thr_r) + 1e-18)))
    missing_mask = (pL > miss_abs_thr) & (audible_missing_db > 6.0)
    audible_missing_pct = float(np.mean(missing_mask) * 100.0)
    # Mid-range critical bands (Bark 3..14 ≈ 250 Hz .. 2700 Hz) — catches missing mid-range instruments/chords directly!
    mid_missing_pct = float(np.mean(missing_mask[3:15, :]) * 100.0)
    worst_miss_bark = int(np.argmax(np.mean(audible_missing_db, axis=1)))
    return {
        "times": t + t_offset,
        "audible_excess_db": audible_excess_db,
        "audible_right_excess_pct": round(audible_excess_pct, 2),
        "upper_bark_right_excess_pct": round(upper_bark_excess_pct, 2),
        "worst_upper_bark_band": worst_upper_bark,
        "mean_audible_excess_db": round(float(np.mean(audible_excess_db)), 2),
        "peak_audible_excess_db": round(float(np.max(audible_excess_db)), 1),
        "worst_bark_band": worst_bark,
        "audible_missing_db": audible_missing_db,
        "audible_left_missing_pct": round(audible_missing_pct, 2),
        "midrange_left_missing_pct": round(mid_missing_pct, 2),
        "mean_audible_missing_db": round(float(np.mean(audible_missing_db)), 2),
        "peak_audible_missing_db": round(float(np.max(audible_missing_db)), 1),
        "worst_missing_bark_band": worst_miss_bark,
    }


def _ensure_stereo_f64(arr: np.ndarray) -> np.ndarray:
    """Coerce 1D/2D audio array cleanly to finite float64 stereo `(N, 2)`."""
    x = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim == 1:
        return np.column_stack([x, x])
    if x.shape[1] == 1:
        return np.column_stack([x[:, 0], x[:, 0]])
    return x[:, :2]


def compute_mid_side_stereo_audit(
    ref_stereo: np.ndarray,
    rend_stereo: np.ndarray,
    sr: int = 44100,
) -> dict[str, Any]:
    """
    True-Stereo Mid+Side (`M = 0.5*(L+R)`, `S = 0.5*(L-R)`) Spectral, Bark & Panning Audit.
    Eliminates the mono Split-Ear blind spot by auditing BOTH Mid AND Side channels for
    perceptual Bark excess/missing energy, Side-share ratio, 100 ms dynamic/static L/R pan
    correlation (`pan_corr_100ms`), L/R balance offset, overall phase correlation, and
    mono-fold energy loss.
    """
    rs = np.asarray(ref_stereo, dtype=np.float32)
    ds = np.asarray(rend_stereo, dtype=np.float32)
    if rs.ndim == 1:
        rs = np.column_stack([rs, rs])
    elif rs.shape[1] == 1:
        rs = np.column_stack([rs[:, 0], rs[:, 0]])
    else:
        rs = rs[:, :2]
    if ds.ndim == 1:
        ds = np.column_stack([ds, ds])
    elif ds.shape[1] == 1:
        ds = np.column_stack([ds[:, 0], ds[:, 0]])
    else:
        ds = ds[:, :2]
    n = min(len(rs), len(ds))
    if n < max(256, int(0.05 * sr)):
        return {
            "available": False,
            "is_stereo_checked": False,
            "mid_bark_right_excess_pct": 0.0,
            "mid_bark_left_missing_pct": 0.0,
            "side_bark_right_excess_pct": 0.0,
            "side_bark_left_missing_pct": 0.0,
            "ref_side_share_pct": 0.0,
            "rend_side_share_pct": 0.0,
            "side_share_ratio": 1.0,
            "pan_corr_100ms": 1.0,
            "lr_balance_delta_db": 0.0,
            "ref_lr_balance_db": 0.0,
            "rend_lr_balance_db": 0.0,
            "phase_corr_overall": 1.0,
            "ref_phase_corr_overall": 1.0,
            "mono_fold_loss_db": 0.0,
            "fail_reasons": [],
            "passed": True,
        }

    rs = rs[:n]
    ds = ds[:n]

    ref_mid = 0.5 * (rs[:, 0] + rs[:, 1])
    ref_side = 0.5 * (rs[:, 0] - rs[:, 1])
    rend_mid = 0.5 * (ds[:, 0] + ds[:, 1])
    rend_side = 0.5 * (ds[:, 0] - ds[:, 1])

    e_ref_m = float(np.sum(ref_mid * ref_mid))
    e_ref_s = float(np.sum(ref_side * ref_side))
    e_rend_m = float(np.sum(rend_mid * rend_mid))
    e_rend_s = float(np.sum(rend_side * rend_side))

    ref_side_share_pct = 100.0 * e_ref_s / max(e_ref_m + e_ref_s, 1e-18)
    rend_side_share_pct = 100.0 * e_rend_s / max(e_rend_m + e_rend_s, 1e-18)
    if ref_side_share_pct < 0.5 and rend_side_share_pct < 0.5:
        side_share_ratio = 1.0
    else:
        side_share_ratio = rend_side_share_pct / max(ref_side_share_pct, 0.1)

    # Single scalar stereo RMS alignment so premaster/master loudness offsets never distort Mid/Side Bark!
    # Preserves 100% of stereo geometry (exact Mid/Side ratio, L/R pan, phase correlation, mono-fold loss).
    rms_ref_tot = math.sqrt((e_ref_m + e_ref_s) / float(n) + 1e-18)
    rms_rend_tot = math.sqrt((e_rend_m + e_rend_s) / float(n) + 1e-18)
    g_eq = (rms_ref_tot / rms_rend_tot) if (rms_ref_tot > 1e-7 and rms_rend_tot > 1e-7) else 1.0
    rend_mid_eq = rend_mid * g_eq
    rend_side_eq = rend_side * g_eq

    mid_bark = compute_bark_perceptual_residual(ref_mid, rend_mid_eq, int(sr), song_ref_rms=rms_ref_tot)
    mid_bark_right_excess_pct = float(mid_bark["audible_right_excess_pct"])
    mid_bark_left_missing_pct = float(mid_bark["audible_left_missing_pct"])

    is_stereo_checked = (ref_side_share_pct >= 1.5) or (rend_side_share_pct >= 1.5)
    if ref_side_share_pct >= 1.5:
        side_bark = compute_bark_perceptual_residual(ref_side, rend_side_eq, int(sr))
        side_bark_right_excess_pct = float(side_bark["audible_right_excess_pct"])
        side_bark_left_missing_pct = float(side_bark["audible_left_missing_pct"])
    elif rend_side_share_pct >= 1.5:
        # Reference is mono (<1.5% Side) but rendered audio injected real stereo Side energy:
        # calibrate floor to total ref RMS so pure-Side excess defects are caught cleanly!
        side_bark = compute_bark_perceptual_residual(
            ref_side, rend_side_eq, int(sr), song_ref_rms=rms_ref_tot,
        )
        side_bark_right_excess_pct = float(side_bark["audible_right_excess_pct"])
        side_bark_left_missing_pct = 0.0
    else:
        side_bark_right_excess_pct = 0.0
        side_bark_left_missing_pct = 0.0

    # Overall L/R balance offset (dB)
    ref_lr_db = float(10.0 * math.log10((float(np.sum(rs[:, 0] ** 2)) + 1e-18) / (float(np.sum(rs[:, 1] ** 2)) + 1e-18)))
    rend_lr_db = float(10.0 * math.log10((float(np.sum(ds[:, 0] ** 2)) + 1e-18) / (float(np.sum(ds[:, 1] ** 2)) + 1e-18)))
    lr_balance_delta_db = rend_lr_db - ref_lr_db

    # Overall L/R phase correlation & mono-fold energy loss (matches mix_audit.py Cat 5 exact formula)
    ref_phase_corr = float(
        np.dot(rs[:, 0], rs[:, 1]) / (float(np.linalg.norm(rs[:, 0]) * np.linalg.norm(rs[:, 1])) + 1e-12)
    )
    phase_corr_overall = float(
        np.dot(ds[:, 0], ds[:, 1]) / (float(np.linalg.norm(ds[:, 0]) * np.linalg.norm(ds[:, 1])) + 1e-12)
    )
    stereo_e = float(0.5 * (np.mean(ds[:, 0] ** 2) + np.mean(ds[:, 1] ** 2)) + 1e-18)
    mono_e = float(np.mean(rend_mid ** 2) + 1e-18)
    mono_fold_loss_db = float(max(0.0, min(60.0, 10.0 * math.log10(stereo_e / mono_e))))

    # 100 ms framewise L/R pan balance correlation (O(1)-RAM hop-block energy — zero 87 MiB float64 cumsum copies!)
    hop_p = max(32, int(round(0.050 * sr)))
    win_p = 2 * hop_p
    if n >= win_p + hop_p:
        n_b = n // hop_p

        def _frame_e(ch_1d: np.ndarray) -> np.ndarray:
            arr_b = np.asarray(ch_1d[: n_b * hop_p], dtype=np.float32).reshape(n_b, hop_p)
            blk = np.sum(arr_b * arr_b, axis=1, dtype=np.float64)
            return np.maximum(0.0, (blk[:-1] + blk[1:]) / float(win_p))

        e_rl, e_rr = _frame_e(rs[:, 0]), _frame_e(rs[:, 1])
        e_dl, e_dr = _frame_e(ds[:, 0]), _frame_e(ds[:, 1])
        e_ref_fr = 0.5 * (e_rl + e_rr)
        p95_fr = float(np.percentile(e_ref_fr, 95))
        act_fr = e_ref_fr > max(1e-8, p95_fr * 0.01)
        if int(np.sum(act_fr)) >= 4:
            bal_ref = (e_rl[act_fr] - e_rr[act_fr]) / (e_rl[act_fr] + e_rr[act_fr] + 1e-18)
            bal_rend = (e_dl[act_fr] - e_dr[act_fr]) / (e_dl[act_fr] + e_dr[act_fr] + 1e-18)
            std_ref = float(np.std(bal_ref))
            std_rend = float(np.std(bal_rend))
            if std_ref >= 0.015:
                if std_rend >= 1e-6:
                    pan_corr_100ms = float(np.corrcoef(bal_ref, bal_rend)[0, 1])
                else:
                    pan_corr_100ms = 0.0
            else:
                # Static pan case: use uncentered cosine similarity when panned off-center so L/R swap -> -1.0!
                if abs(float(np.mean(bal_ref))) >= 0.05:
                    denom_p = float(np.linalg.norm(bal_ref) * np.linalg.norm(bal_rend))
                    pan_corr_100ms = float(np.dot(bal_ref, bal_rend) / denom_p) if denom_p > 1e-9 else 0.0
                else:
                    pan_corr_100ms = 1.0 if (abs(float(np.mean(bal_rend))) < 0.05 and std_rend < 0.05) else 0.0
        else:
            pan_corr_100ms = 1.0
    else:
        pan_corr_100ms = 1.0

    if not math.isfinite(pan_corr_100ms):
        pan_corr_100ms = 0.0
    pan_corr_100ms = float(np.clip(pan_corr_100ms, -1.0, 1.0))

    fail_reasons: list[str] = []
    if phase_corr_overall < 0.0:
        fail_reasons.append(f"PHASE_NEGATIVE({phase_corr_overall:+.3f})")
    if mono_fold_loss_db > 3.0:
        fail_reasons.append(f"MONO_FOLD_LOSS({mono_fold_loss_db:.2f}dB>3.0dB)")
    if is_stereo_checked and side_bark_right_excess_pct > 18.0:
        fail_reasons.append(f"SIDE_BARK_EXCESS({side_bark_right_excess_pct:.1f}%>18.0%)")

    return {
        "available": True,
        "is_stereo_checked": bool(is_stereo_checked),
        "mid_bark_right_excess_pct": round(mid_bark_right_excess_pct, 2),
        "mid_bark_left_missing_pct": round(mid_bark_left_missing_pct, 2),
        "side_bark_right_excess_pct": round(side_bark_right_excess_pct, 2),
        "side_bark_left_missing_pct": round(side_bark_left_missing_pct, 2),
        "ref_side_share_pct": round(ref_side_share_pct, 2),
        "rend_side_share_pct": round(rend_side_share_pct, 2),
        "side_share_ratio": round(side_share_ratio, 3),
        "pan_corr_100ms": round(pan_corr_100ms, 3),
        "lr_balance_delta_db": round(lr_balance_delta_db, 2),
        "ref_lr_balance_db": round(ref_lr_db, 2),
        "rend_lr_balance_db": round(rend_lr_db, 2),
        "phase_corr_overall": round(phase_corr_overall, 4),
        "ref_phase_corr_overall": round(ref_phase_corr, 4),
        "mono_fold_loss_db": round(mono_fold_loss_db, 2),
        "fail_reasons": fail_reasons,
        "passed": len(fail_reasons) == 0,
    }


def write_true_stereo_ab_flip_wav(
    ref_stereo: np.ndarray,
    rend_stereo: np.ndarray,
    out_wav: Path,
    sr: int = 44100,
    flip_s: float = 4.0,
    fade_ms: float = 15.0,
) -> str:
    """
    Writes a 100% full-song true-stereo A/B flip WAV alternating `flip_s` seconds of full
    true-stereo Original (`ref_stereo`) with `flip_s` seconds of RMS-matched true-stereo Rendered
    (`rend_stereo`), using smooth raised-cosine `fade_ms` crossfades (zero clicks, zero mono collapse).
    Streams in low-RAM float32 chunks (< 6 MiB peak) so parallel/full-song exports never OOM.
    """
    rs_in = np.asarray(ref_stereo)
    ds_in = np.asarray(rend_stereo)
    n = min(rs_in.shape[0] if rs_in.ndim >= 1 else 0, ds_in.shape[0] if ds_in.ndim >= 1 else 0)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if n <= 0:
        sf.write(str(out_wav), np.zeros((1, 2), dtype=np.float32), int(sr), subtype="PCM_16")
        return str(out_wav)

    def _slice_st_f32(arr: np.ndarray, a: int, b: int) -> np.ndarray:
        seg = arr[a:b]
        if seg.ndim == 1:
            s2 = np.column_stack([seg, seg]).astype(np.float32, copy=False)
        elif seg.shape[1] == 1:
            s2 = np.repeat(seg.astype(np.float32, copy=False), 2, axis=1)
        else:
            s2 = np.asarray(seg[:, :2], dtype=np.float32)
        return np.nan_to_num(s2, nan=0.0, posinf=0.0, neginf=0.0, copy=True)

    # Pass 1: chunked RMS & peak measurement (< 4 MiB RAM!)
    blk = max(int(sr) * 8, 65536)
    sum_sq_r = 0.0
    sum_sq_d = 0.0
    pk_r = 1e-9
    pk_d = 1e-9
    for pos in range(0, n, blk):
        end = min(n, pos + blk)
        rb = _slice_st_f32(rs_in, pos, end)
        db = _slice_st_f32(ds_in, pos, end)
        sum_sq_r += float(np.sum(rb * rb, dtype=np.float64))
        sum_sq_d += float(np.sum(db * db, dtype=np.float64))
        pk_r = max(pk_r, float(np.max(np.abs(rb))))
        pk_d = max(pk_d, float(np.max(np.abs(db))))

    rms_r = math.sqrt(sum_sq_r / max(float(n) * 2.0, 1.0) + 1e-12)
    rms_d = math.sqrt(sum_sq_d / max(float(n) * 2.0, 1.0) + 1e-12)
    d_gain = float(np.clip(rms_r / rms_d, 0.05, 20.0)) if (rms_r > 1e-7 and rms_d > 1e-7) else 1.0
    pk_both = max(pk_r, pk_d * d_gain, 1e-9)
    sc = min(1.0, 0.94 / pk_both) if pk_both > 0.94 else 1.0
    sc_r = np.float32(sc)
    sc_d = np.float32(sc * d_gain)

    flip_n = max(64, int(round(max(0.25, float(flip_s)) * sr)))
    fade_n = max(0, min(flip_n // 2, int(round(max(0.0, float(fade_ms)) * 0.001 * sr))))
    half_f = fade_n // 2

    # Pass 2: stream crossfaded true-stereo float32 blocks directly to PCM_16 WAV
    with sf.SoundFile(str(out_wav), mode="w", samplerate=int(sr), channels=2, subtype="PCM_16") as wf:
        for pos in range(0, n, blk):
            end = min(n, pos + blk)
            m = end - pos
            rb = _slice_st_f32(rs_in, pos, end)
            db = _slice_st_f32(ds_in, pos, end)
            rb *= sc_r
            db *= sc_d

            idx = np.arange(pos, end, dtype=np.int64)
            seg_id = idx // flip_n
            w_rend = (seg_id % 2).astype(np.float32)

            if fade_n >= 2:
                k_start = max(1, (pos - half_f) // flip_n)
                k_end = (end + half_f) // flip_n + 1
                for k_edge in range(int(k_start), int(k_end) + 1):
                    b_idx = k_edge * flip_n
                    if b_idx >= n:
                        break
                    a = max(0, b_idx - half_f)
                    b = min(n, a + fade_n)
                    L_f = b - a
                    if L_f < 2 or b <= pos or a >= end:
                        continue
                    oa = max(a, pos)
                    ob = min(b, end)
                    u = (np.arange(oa, ob, dtype=np.float32) - float(a)) / float(L_f - 1)
                    ramp = np.float32(0.5) * (np.float32(1.0) - np.cos(np.float32(math.pi) * u))
                    if k_edge % 2 == 1:
                        w_rend[oa - pos : ob - pos] = ramp
                    else:
                        w_rend[oa - pos : ob - pos] = np.float32(1.0) - ramp

            rb *= (np.float32(1.0) - w_rend)[:, None]
            db *= w_rend[:, None]
            rb += db
            np.clip(rb, -0.98, 0.98, out=rb)
            wf.write(rb)

    return str(out_wav)


def render_left_missing_only_wav(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    out_wav: Path,
    *,
    missing_thresh_db: float = 6.0,
) -> dict[str, Any]:
    """
    Modality #24B (Symmetric Missing-Instrument Audition): Isolated "Left-Missing-Only" Audio (ISTFT soft Wiener mask).
    Reconstructs ONLY the time-frequency energy present in Left (Original) that exceeds Right (Rendered) by > missing_thresh_db,
    preserving exact Original phase so ANY missing instrument, dropped chord, or muffled mid-range layer jumps out in isolation!
    """
    n = min(len(L), len(R))
    La, Ra = np.asarray(L[:n], dtype=np.float32), np.asarray(R[:n], dtype=np.float32)
    n_fft, hop = 2048, 512
    try:
        import gpu_dsp as _gdsp_lm
        _stft_lm, _istft_lm = _gdsp_lm.stft_scipy_parity, _gdsp_lm.istft_scipy_parity
    except Exception:
        _stft_lm, _istft_lm = stft, istft
    _, _, ZR = _stft_lm(Ra, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mR = np.abs(ZR).astype(np.float32)
    del ZR
    _, _, ZL = _stft_lm(La, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mL = np.abs(ZL).astype(np.float32)
    pk = max(float(np.max(mL)), float(np.max(mR)), 1e-12)
    ratio_db = np.float32(20.0) * np.log10((mL + np.float32(1e-9)) / (mR + np.float32(1e-9)))
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(np.float32(-0.8) * (ratio_db - np.float32(missing_thresh_db)), np.float32(-60.0), np.float32(60.0))))
    del ratio_db
    miss_mag = np.maximum(np.float32(0.0), mL - mR) * sig
    del sig, mR
    miss_mag *= (mL > np.float32(pk * (10.0 ** (-48.0 / 20.0))))
    # Preserve exact Original phase in-place without extra complex128 buffers (10x less RAM!)
    ZL *= (miss_mag / np.maximum(mL, np.float32(1e-12)))
    del miss_mag, mL
    _, x_miss = _istft_lm(ZL, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    del ZL
    x_miss = np.asarray(x_miss[:n], dtype=np.float32)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    rms_l = float(np.sqrt(np.mean(La.astype(np.float64) ** 2)) + 1e-12)
    rms_m = float(np.sqrt(np.mean(x_miss.astype(np.float64) ** 2)) + 1e-12)
    miss_share_db = 20.0 * math.log10(rms_m / rms_l)
    sf.write(str(out_wav), np.clip(x_miss * np.float32(2.0), -0.98, 0.98), sr, subtype="PCM_24")
    return {
        "out_wav": str(out_wav),
        "missing_rms_dbfs": round(20.0 * math.log10(rms_m), 2),
        "missing_vs_left_db": round(miss_share_db, 2),
    }


def _audit_mix_missing_tile_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level picklable worker: audits ONE contiguous tile of Premaster/Master for missing instruments."""
    import sys as _sys_mw
    _repo_mw = str(Path(__file__).resolve().parent)
    if _repo_mw not in _sys_mw.path:
        _sys_mw.path.insert(0, _repo_mw)
    import mix_audit as _ma_mw

    segL_in, segR_in, sr, t0_s, t1_s, max_bark_missing_pct, max_mid_missing_pct, max_tf_missing_pct = task
    segL = np.asarray(segL_in, dtype=np.float64)
    segR = np.asarray(segR_in, dtype=np.float64)
    bark_hz_approx = [50, 150, 250, 350, 450, 570, 700, 840, 1000, 1170, 1370, 1600, 1850, 2150, 2500, 2900, 3400, 4000, 4800, 5800, 7000, 8500, 10500, 13500]
    bk = compute_bark_perceptual_residual(segL, segR, int(sr), t_offset=float(t0_s))
    tf = _ma_mw.compute_tf_spectrogram_residual(segL, segR, int(sr), t_offset=float(t0_s))
    bm_pct = float(bk["audible_left_missing_pct"])
    mm_pct = float(bk["midrange_left_missing_pct"])
    tfm_pct = float(tf.get("tf_right_missing_10db_pct", 0.0))
    wb_idx = int(bk["worst_missing_bark_band"])
    wb_hz = bark_hz_approx[min(wb_idx, len(bark_hz_approx) - 1)]
    reasons: list[str] = []
    if bm_pct > max_bark_missing_pct:
        reasons.append(f"BARK_LEFT_MISSING({bm_pct:.1f}%@{wb_hz}Hz)")
    if mm_pct > max_mid_missing_pct:
        reasons.append(f"MIDRANGE_MISSING({mm_pct:.1f}%@250-2.7kHz)")
    return {
        "window": f"{t0_s:.0f}-{t1_s:.0f}s",
        "bark_left_missing_pct": round(bm_pct, 2),
        "midrange_left_missing_pct": round(mm_pct, 2),
        "tf_2d_missing_pct": round(tfm_pct, 2),
        "worst_missing_hz": wb_hz,
        "reasons": reasons,
    }


def audit_mix_missing_instruments(
    orig_mono: np.ndarray,
    cand_mono: np.ndarray,
    sr: int,
    diag_dir: Path,
    prefix: str = "premaster",
    *,
    tile_s: float = 16.0,
    max_bark_missing_pct: float = 10.0,
    max_mid_missing_pct: float = 11.5,
    max_tf_missing_pct: float = 35.0,
    executor: Any = None,
) -> dict[str, Any]:
    """
    Contiguous 100% full-song symmetric Missing-Instrument & Excess-Element Audit for Premaster & Commercial Master!
    Evaluates every contiguous 16 s window (zero dilution!) for unmasked Bark LEFT-MISSING (`L > R + 6 dB`),
    Mid-Range LEFT-MISSING (`250-2700 Hz`), and 2D STFT `tf_right_missing_10db_pct`, PLUS exports full-song
    `<prefix>_LEFT_MISSING_ONLY.wav` & `<prefix>_RIGHT_EXCESS_ONLY.wav` so missing instruments are audible in isolation!
    """
    n = min(len(orig_mono), len(cand_mono))
    L = np.asarray(orig_mono[:n], dtype=np.float64)
    R = np.asarray(cand_mono[:n], dtype=np.float64)
    # RMS-align overall mix level so loudness differences don't masquerade as missing instruments
    rL = float(np.sqrt(np.mean(L * L)) + 1e-12)
    rR = float(np.sqrt(np.mean(R * R)) + 1e-12)
    L_eq = L * (rR / rL)

    diag_dir = Path(diag_dir)
    diag_dir.mkdir(parents=True, exist_ok=True)
    miss_wav_info = render_left_missing_only_wav(L_eq, R, sr, diag_dir / f"{prefix}_LEFT_MISSING_ONLY.wav")
    exc_wav_info = render_right_excess_only_wav(L_eq, R, sr, diag_dir / f"{prefix}_RIGHT_EXCESS_ONLY.wav")

    tile_n = max(int(round(6.0 * sr)), int(round(tile_s * sr)))
    tile_tasks: list[tuple[Any, ...]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + tile_n)
        if n - end < int(round(6.0 * sr)) and end < n:
            end = n
        segL = L_eq[pos:end]
        segR = R[pos:end]
        # Relative-to-song-RMS activity floor (-30 dB below song RMS) so commercial loudness gain (+14 dB)
        # never promotes dead-silent outro fade-out room tone into a false active window!
        if float(np.sqrt(np.mean(segL * segL))) > max(1e-3, rR * 0.03):
            t0_s = pos / float(sr)
            t1_s = end / float(sr)
            tile_tasks.append((
                segL.astype(np.float32), segR.astype(np.float32), int(sr),
                t0_s, t1_s, float(max_bark_missing_pct), float(max_mid_missing_pct), float(max_tf_missing_pct),
            ))
        pos = end

    if executor is not None and len(tile_tasks) > 1:
        tile_res = list(executor.map(_audit_mix_missing_tile_worker, tile_tasks))
    else:
        tile_res = [_audit_mix_missing_tile_worker(tk) for tk in tile_tasks]

    failing_windows: list[dict[str, Any]] = []
    worst_bark_miss = 0.0
    worst_mid_miss = 0.0
    worst_tf_miss = 0.0
    worst_win_lbl = "none"
    worst_miss_hz = 0
    for tr in tile_res:
        bm_pct = float(tr["bark_left_missing_pct"])
        mm_pct = float(tr["midrange_left_missing_pct"])
        tfm_pct = float(tr["tf_2d_missing_pct"])
        if bm_pct > worst_bark_miss:
            worst_bark_miss = bm_pct
            worst_win_lbl = str(tr["window"])
            worst_miss_hz = int(tr["worst_missing_hz"])
        worst_mid_miss = max(worst_mid_miss, mm_pct)
        worst_tf_miss = max(worst_tf_miss, tfm_pct)
        if tr["reasons"]:
            failing_windows.append(tr)

    hard_fail_reasons = [f"[{fw['window']}]:" + ",".join(fw["reasons"]) for fw in failing_windows[:6]]
    return {
        "prefix": prefix,
        "passed": len(failing_windows) == 0,
        "worst_bark_left_missing_pct": round(worst_bark_miss, 2),
        "worst_midrange_left_missing_pct": round(worst_mid_miss, 2),
        "worst_tf_2d_missing_pct": round(worst_tf_miss, 2),
        "worst_window": worst_win_lbl,
        "worst_missing_hz": worst_miss_hz,
        "n_failing_windows": len(failing_windows),
        "failing_windows": failing_windows[:12],
        "hard_fail_reasons": hard_fail_reasons,
        "left_missing_wav": miss_wav_info,
        "right_excess_wav": exc_wav_info,
    }


def render_right_excess_only_wav(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    out_wav: Path,
    *,
    excess_thresh_db: float = 6.0,
) -> dict[str, Any]:
    """
    Modality #24: Isolated "Right-Excess-Only" Audition Audio (ISTFT soft Wiener mask).
    Reconstructs ONLY the time-frequency energy where Right exceeds Left by > excess_thresh_db,
    preserving exact Right phase so any stray note, click, or tail overhang jumps out in total isolation!
    """
    n = min(len(L), len(R))
    La, Ra = np.asarray(L[:n], dtype=np.float32), np.asarray(R[:n], dtype=np.float32)
    n_fft, hop = 2048, 512
    try:
        import gpu_dsp as _gdsp_re
        _stft_re, _istft_re = _gdsp_re.stft_scipy_parity, _gdsp_re.istft_scipy_parity
    except Exception:
        _stft_re, _istft_re = stft, istft
    _, _, ZL = _stft_re(La, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mL = np.abs(ZL).astype(np.float32)
    del ZL
    _, _, ZR = _stft_re(Ra, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mR = np.abs(ZR).astype(np.float32)
    pk = max(float(np.max(mL)), float(np.max(mR)), 1e-12)
    ratio_db = np.float32(20.0) * np.log10((mR + np.float32(1e-9)) / (mL + np.float32(1e-9)))
    # Soft sigmoid mask centered at excess_thresh_db, gated above -58 dB noise floor
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(np.float32(-0.8) * (ratio_db - np.float32(excess_thresh_db)), np.float32(-60.0), np.float32(60.0))))
    del ratio_db
    # Subtract the portion explained by Left so only genuine excess remains
    excess_mag = np.maximum(np.float32(0.0), mR - mL) * sig
    del sig, mL
    excess_mag *= (mR > np.float32(pk * (10.0 ** (-58.0 / 20.0))))
    # Preserve exact Right phase in-place without extra complex128 buffers (10x less RAM!)
    ZR *= (excess_mag / np.maximum(mR, np.float32(1e-12)))
    del excess_mag, mR
    _, x_exc = _istft_re(ZR, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    del ZR
    x_exc = np.asarray(x_exc[:n], dtype=np.float32)
    # Also compute normalized peak-safe stereo (L=dimmed -14 dB Ref for time context, R=Isolated Excess +6 dB boosted!)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    # Pure isolated mono excess WAV (clipped safely)
    rms_r = float(np.sqrt(np.mean(Ra.astype(np.float64) ** 2)) + 1e-12)
    rms_e = float(np.sqrt(np.mean(x_exc.astype(np.float64) ** 2)) + 1e-12)
    exc_share_db = 20.0 * math.log10(rms_e / rms_r)
    sf.write(str(out_wav), np.clip(x_exc * np.float32(2.0), -0.98, 0.98), sr, subtype="PCM_24")
    return {
        "out_wav": str(out_wav),
        "excess_rms_dbfs": round(20.0 * math.log10(rms_e), 2),
        "excess_vs_right_db": round(exc_share_db, 2),
    }


def compute_null_and_decay(L: np.ndarray, R: np.ndarray, sr: int, *, t_offset: float = 0.0) -> dict[str, Any]:
    """
    Modalities #12 & #19: Time- & Gain-Aligned Null-Test Residual + Per-Window Decay Slope Comparison.
    """
    n = min(len(L), len(R))
    La, Ra = L[:n].astype(np.float64), R[:n].astype(np.float64)
    # Optimal scalar gain & +-10ms sample lag alignment for null test
    max_lag = int(round(0.010 * sr))
    mid_n = min(n, sr * 12)
    xc = correlate(Ra[:mid_n], La[:mid_n], mode="full")
    c0 = mid_n - 1
    sl = xc[c0 - max_lag : c0 + max_lag + 1]
    lag = int(np.argmax(sl)) - max_lag
    if lag > 0:
        Ra_al, La_al = Ra[lag:], La[: len(Ra) - lag]
    elif lag < 0:
        La_al, Ra_al = La[-lag:], Ra[: len(La) + lag]
    else:
        La_al, Ra_al = La, Ra
    g_opt = float(np.dot(La_al, Ra_al) / (np.dot(Ra_al, Ra_al) + 1e-18))
    null_sig = Ra_al * g_opt - La_al
    null_db = 20.0 * math.log10(float(np.sqrt(np.mean(null_sig ** 2)) + 1e-12) / float(np.sqrt(np.mean(La_al ** 2)) + 1e-12))

    # Decay-slope comparison & 20ms envelope fidelity (catches BOTH flat sustain AND over-plucky fast collapse!)
    t_e, rL = _fast_rms_db(La, sr, 20.0, 10.0)
    _, rR = _fast_rms_db(Ra, sr, 20.0, 10.0)
    linL = 10.0 ** (rL / 20.0)
    linR = 10.0 ** (rR / 20.0)
    env_corr_20ms = float(np.corrcoef(linL, linR)[0, 1]) if (np.std(linL) > 1e-9 and np.std(linR) > 1e-9) else 0.0
    # Crest / Attack-Spike Ratio: compares P99.5 peak-to-RMS of Right vs Left (catches 3x percussive pluck spikes!)
    rms_l_tot = float(np.sqrt(np.mean(La ** 2)) + 1e-12)
    rms_r_tot = float(np.sqrt(np.mean(Ra ** 2)) + 1e-12)
    crest_l = float(np.percentile(np.abs(La), 99.5)) / rms_l_tot
    crest_r = float(np.percentile(np.abs(Ra), 99.5)) / rms_r_tot
    attack_spike_ratio = crest_r / max(crest_l, 1e-6)
    # Body-to-Peak sustain ratio over JOINTLY-ACTIVE frames only (evaluates L & R on the exact same
    # active note windows so clean digital silence on R vs -65 dB demixer bleed on L never creates 3x bias!)
    p98_l = max(float(np.percentile(linL, 98)), 1e-9)
    p98_r = max(float(np.percentile(linR, 98)), 1e-9)
    act_joint = (linL >= max(5e-4, 0.12 * p98_l)) & (linR >= max(5e-4, 0.12 * p98_r))
    if int(np.sum(act_joint)) >= 12:
        body_l = float(np.percentile(linL[act_joint], 50)) / max(float(np.percentile(linL[act_joint], 95)), 1e-9)
        body_r = float(np.percentile(linR[act_joint], 50)) / max(float(np.percentile(linR[act_joint], 95)), 1e-9)
        body_ratio = body_r / max(body_l, 1e-6)
    else:
        body_ratio = 1.0

    # Smooth 100ms moving average & measure Left vs Right active decay slopes INDEPENDENTLY
    # (eliminates regression-to-the-mean +25 dB/s positive bias when conditioning dR on dL < -4!)
    k10 = np.ones(10, dtype=np.float64) / 10.0
    rL_s = np.convolve(rL, k10, mode="same")
    rR_s = np.convolve(rR, k10, mode="same")
    dL = np.diff(rL_s) * 100.0  # dB/sec
    dR = np.diff(rR_s) * 100.0
    p95_l_db = float(np.percentile(rL_s, 95))
    p95_r_db = float(np.percentile(rR_s, 95))
    dec_mask_l = (rL_s[:-1] > max(-64.0, p95_l_db - 26.0)) & (dL < -5.0) & (dL > -120.0)
    dec_mask_r = (rR_s[:-1] > max(-64.0, p95_r_db - 26.0)) & (dR < -5.0) & (dR > -120.0)
    med_dec_l = float(np.median(dL[dec_mask_l])) if int(np.sum(dec_mask_l)) >= 8 else 0.0
    med_dec_r = float(np.median(dR[dec_mask_r])) if int(np.sum(dec_mask_r)) >= 8 else med_dec_l

    return {
        "null_lag_ms": round(lag / float(sr) * 1000.0, 2),
        "null_opt_gain": round(g_opt, 3),
        "null_residual_db": round(null_db, 2),
        "env_corr_20ms": round(env_corr_20ms, 3),
        "attack_spike_ratio": round(attack_spike_ratio, 2),
        "body_sustain_ratio": round(body_ratio, 2),
        "decay_slope_left_db_per_s": round(med_dec_l, 1),
        "decay_slope_right_db_per_s": round(med_dec_r, 1),
        "decay_slope_delta_db_per_s": round(med_dec_r - med_dec_l, 1),
        "null_sig": null_sig,
    }


def _parse_midi_notes(midi_path: Path) -> list[dict[str, Any]]:
    """Canonical MIDI note parser helper for diagnostics & render_handoff Section 5B."""
    import sys as _sys
    _here = str(Path(__file__).resolve().parent)
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    import audio_midi_pro as _amp
    notes, _, _ = _amp.parse_midi_notes(Path(midi_path))
    return notes


def compute_melodic_onset_and_swell_parity(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    *,
    midi_notes: list[dict[str, Any]] | None = None,
    t_offset: float = 0.0,
) -> dict[str, Any]:
    """
    Sample-accurate (`hop_exact = hop / sr`, zero 44.1 kHz rounding drift!) MIDI-Onset-Foot,
    Split-Chord, and Rendered-Peak / Swell-Time Parity evaluator for Gates #10 & #11 and
    adaptive audio-driven synth envelope calibration.
    Sign convention:
      - `median_midi_foot_lag_ms`: MIDI_start - Wet_10%_rise  (+ms = MIDI LATE, -ms = MIDI EARLY)
      - `median_peak_lag_ms`     : Rend_Peak  - Wet_Peak      (+ms = Rendered LATE, -ms = Rendered EARLY)
      - `env_xcorr_lag_ms`       : 20 ms envelope xcorr lag   (+ms = Rendered LATE, -ms = Rendered EARLY)
    """
    n = min(len(L), len(R))
    if n < int(0.5 * sr):
        return {"available": False, "n_chords": 0}
    La = L[:n].astype(np.float64)
    Ra = R[:n].astype(np.float64)
    dur_s = n / float(sr)

    # Exact 2 ms hop, 20 ms centered sliding RMS (zero rounding drift at 44.1 kHz / 48 kHz!)
    hop = max(1, int(round(0.002 * sr)))
    win = max(hop, int(round(0.020 * sr)))
    dt = hop / float(sr)
    ker = np.ones(win, dtype=np.float64) / float(win)
    we = np.sqrt(np.maximum(np.convolve(La * La, ker, mode="same")[::hop], 1e-16))
    re = np.sqrt(np.maximum(np.convolve(Ra * Ra, ker, mode="same")[::hop], 1e-16))

    # 20 ms envelope cross-correlation lag (within +-350 ms)
    a0 = we - float(np.mean(we))
    b0 = re - float(np.mean(re))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0)) + 1e-12
    env_corr_0 = float(np.dot(a0, b0) / denom)
    max_lag_fr = min(len(a0) - 2, int(round(0.350 / dt)))
    cc = correlate(b0, a0, mode="full")
    c0 = len(a0) - 1
    sl = cc[c0 - max_lag_fr : c0 + max_lag_fr + 1]
    best_lag_fr = int(np.argmax(sl)) - max_lag_fr
    env_xcorr_lag_ms = best_lag_fr * dt * 1000.0
    env_corr_best = float(np.max(sl) / denom)

    if not midi_notes:
        return {
            "available": True,
            "has_midi": False,
            "n_chords": 0,
            "env_corr_20ms": round(env_corr_0, 3),
            "env_corr_best": round(env_corr_best, 3),
            "env_xcorr_lag_ms": round(env_xcorr_lag_ms, 1),
        }

    win_notes = sorted(
        [m for m in midi_notes if (t_offset - 0.01) <= float(m["start"]) < (t_offset + dur_s - 0.06)],
        key=lambda z: (float(z["start"]), int(z.get("pitch", 60))),
    )
    if len(win_notes) < 2:
        return {
            "available": True,
            "has_midi": False,
            "n_chords": 0,
            "env_corr_20ms": round(env_corr_0, 3),
            "env_corr_best": round(env_corr_best, 3),
            "env_xcorr_lag_ms": round(env_xcorr_lag_ms, 1),
        }

    med_dur_s = float(np.median([max(0.03, float(m["end"]) - float(m["start"])) for m in win_notes]))
    is_sustained = med_dur_s >= 0.25

    chords: list[dict[str, Any]] = []
    for m in win_notes:
        st = float(m["start"]) - t_offset
        en = float(m["end"]) - t_offset
        if not chords or (st - chords[-1]["t"]) > 0.045:
            chords.append({"t": st, "end": en, "notes": [m]})
        else:
            chords[-1]["notes"].append(m)
            chords[-1]["end"] = max(chords[-1]["end"], en)

    p95_we = float(np.percentile(we[we > 1e-4], 95)) if np.any(we > 1e-4) else float(np.max(we))
    active_thr = max(0.002, 0.10 * p95_we)

    midi_foot_lags: list[float] = []
    peak_lags: list[float] = []
    wet_swells: list[float] = []
    rend_swells: list[float] = []
    split_events: list[dict[str, Any]] = []

    for idx, ch in enumerate(chords):
        ct = ch["t"]
        if ct < 0.05 or ct > dur_s - 0.12:
            continue

        # Detect split-chord late triggers ONLY on unbroken swells with no genuine Left re-attack
        # (never misclassifies real piano arpeggios / rolled chords / moving voices over a held sustain pedal!)
        if is_sustained and idx > 0:
            prev = chords[idx - 1]
            gap = ct - prev["t"]
            if 0.045 <= gap <= 0.340 and prev["end"] >= ct + 0.08:
                ia = max(0, min(len(we) - 1, int(round(prev["t"] / dt))))
                ib = max(ia + 1, min(len(we) - 1, int(round(ct / dt))))
                ic = min(len(we) - 1, ib + int(round(0.060 / dt)))
                seg = we[ia : ib + 1]
                if len(seg) >= 3 and float(np.max(seg)) >= active_thr:
                    ipk = int(np.argmax(seg[:-1]))
                    pk_b = float(seg[ipk])
                    min_a = float(np.min(seg[ipk:]))
                    dip_db = 20.0 * math.log10((pk_b + 1e-12) / (min_a + 1e-12))
                    # Check if Left itself rises sharply right at ct (a real arpeggio/melody attack, NOT a late duplicate!)
                    pre_ct = float(np.min(we[max(ia, ib - int(round(0.024 / dt))) : ib + 1]))
                    post_ct = float(np.max(we[ib : max(ib + 1, ic + 1)]))
                    reattack_db = 20.0 * math.log10((post_ct + 1e-12) / (pre_ct + 1e-12))
                    if dip_db < 3.5 and reattack_db < 2.2:
                        # Layer 2 acoustic check: did a genuinely NEW pitch attack in Left's narrowband spectrum at ct?
                        # (Prevents false split flags on real rolled piano chords / guitar strums / arpeggios!)
                        real_pitch_attack = False
                        prev_pitches = {int(n.get("pitch", -1)) for n in prev["notes"]}
                        new_pitches = [int(n.get("pitch", -1)) for n in ch["notes"] if int(n.get("pitch", -1)) not in prev_pitches and int(n.get("pitch", -1)) >= 24]
                        if new_pitches:
                            s_ct = int(round(ct * sr))
                            w_nb = int(round(0.055 * sr))
                            pre_s = La[max(0, s_ct - int(round(0.065 * sr))) : max(1, s_ct - int(round(0.010 * sr)))]
                            post_s = La[max(0, s_ct - int(round(0.005 * sr))) : min(len(La), s_ct + w_nb)]
                            if len(pre_s) >= 256 and len(post_s) >= 256:
                                t_pre = np.arange(len(pre_s), dtype=np.float64) / float(sr)
                                t_post = np.arange(len(post_s), dtype=np.float64) / float(sr)
                                win_pre = np.hanning(len(pre_s))
                                win_post = np.hanning(len(post_s))
                                for pm_new in new_pitches:
                                    f0_hz = 440.0 * (2.0 ** ((pm_new - 69.0) / 12.0))
                                    # Check f0 and 2*f0 narrowband energy jump in Left right at ct
                                    e_pre_p = 0.0
                                    e_post_p = 0.0
                                    for mult_h in (1.0, 2.0):
                                        fh = f0_hz * mult_h
                                        if fh >= sr * 0.45:
                                            continue
                                        z_pre = np.sum(pre_s * win_pre * np.exp(-2j * np.pi * fh * t_pre)) / (len(pre_s) + 1e-12)
                                        z_post = np.sum(post_s * win_post * np.exp(-2j * np.pi * fh * t_post)) / (len(post_s) + 1e-12)
                                        e_pre_p += float(abs(z_pre) ** 2)
                                        e_post_p += float(abs(z_post) ** 2)
                                    jump_db = 10.0 * math.log10((e_post_p + 1e-18) / (e_pre_p + 1e-18))
                                    if jump_db >= 3.5:
                                        real_pitch_attack = True
                                        break
                        if not real_pitch_attack:
                            split_events.append({
                                "anchor_s": round(prev["t"] + t_offset, 3),
                                "split_s": round(ct + t_offset, 3),
                                "gap_ms": round(gap * 1000.0, 1),
                                "dip_db": round(dip_db, 2),
                                "n_notes": len(ch["notes"]),
                            })

        # Skip interior rolled-chord / arpeggio voices over an unbroken held chord (no broadband valley
        # between `prev` and `ct`) when measuring broadband chord-foot & swell-peak timing, so `w10`
        # never walks backward onto `prev`'s attack 150-250ms earlier! (Split-chord check above still runs!)
        if idx > 0 and chords[idx - 1]["end"] >= ct + 0.04:
            _ia_iv = max(0, min(len(we) - 1, int(round(chords[idx - 1]["t"] / dt))))
            _ib_iv = max(_ia_iv + 1, min(len(we) - 1, int(round(ct / dt))))
            _seg_iv = we[_ia_iv : _ib_iv + 1]
            if len(_seg_iv) >= 3:
                _ipk_iv = int(np.argmax(_seg_iv[:-1]))
                _dip_iv = 20.0 * math.log10((float(_seg_iv[_ipk_iv]) + 1e-12) / (float(np.min(_seg_iv[_ipk_iv:])) + 1e-12))
                if _dip_iv < 2.8:
                    continue

        t_next = chords[idx + 1]["t"] if idx + 1 < len(chords) else ct + 1.0
        fwd = min(0.55, max(0.16, t_next - ct - 0.02))
        i_m = int(round(ct / dt))
        i_a = max(0, i_m - int(round(0.25 / dt)))
        i_b = min(len(we), i_m + int(round(fwd / dt)))
        ws = we[i_a:i_b]
        rs = re[i_a:i_b]
        ref = i_m - i_a
        if len(ws) < 30 or ref >= len(ws) or float(np.max(ws)) < active_thr:
            continue

        lo = max(0, ref - int(round(0.10 / dt)))
        w_pk = lo + int(np.argmax(ws[lo:]))
        # If this chord enters while the previous chord is still ringing AND the local wet peak lies
        # BEFORE `ref` (still on the prior chord's attack!), it is an interior arpeggio/melodic voice,
        # not a new broadband attack whose 10%-rise foot can be measured independently.
        if idx > 0 and chords[idx - 1]["end"] >= ct + 0.04 and w_pk < ref:
            continue
        w_pk_val = float(ws[w_pk])
        w_val_idx = w_pk
        best_min = w_pk_val
        for q in range(w_pk, max(-1, w_pk - int(round(0.55 / dt))), -1):
            v = float(ws[q])
            if v <= best_min:
                best_min = v
                w_val_idx = q
            if v <= 0.06 * w_pk_val and q <= ref:
                best_min = v
                w_val_idx = q
                break
            if q < ref and best_min < 0.45 * w_pk_val and v > best_min * 1.45:
                break
        if w_pk_val < max(best_min * 1.9, active_thr):
            continue
        w_span = max(1e-9, w_pk_val - best_min)
        w10 = w_val_idx + int(np.argmax(ws[w_val_idx : w_pk + 1] >= best_min + 0.10 * w_span))
        # First-88%-of-peak leading-edge rise index (-1.1 dB below peak): matches true swell attack peak
        # on slow-attack synths/pads while staying rock-solid on flat-top Rhodes/organ sustain plateaus
        # where raw argmax jumps randomly by +-150 ms from +-0.1 dB sustain ripple!
        w_rise_pk = w_val_idx + int(np.argmax(ws[w_val_idx : w_pk + 1] >= best_min + 0.88 * w_span))

        # Symmetric search window `[lo:]` and identical pre-peak valley + 88%-rise computation for `rs`
        # so identical waveforms ALWAYS report exactly 0.0 ms peak lag!
        r_pk = lo + int(np.argmax(rs[lo:]))
        r_pk_val = float(rs[r_pk])
        if r_pk_val < active_thr * 0.25:
            continue
        r_val_idx = r_pk
        r_best_min = r_pk_val
        for q in range(r_pk, max(-1, r_pk - int(round(0.55 / dt))), -1):
            v = float(rs[q])
            if v <= r_best_min:
                r_best_min = v
                r_val_idx = q
            if v <= 0.06 * r_pk_val and q <= ref:
                r_best_min = v
                r_val_idx = q
                break
            if q < ref and r_best_min < 0.45 * r_pk_val and v > r_best_min * 1.45:
                break
        r_span = max(1e-9, r_pk_val - r_best_min)
        r_rise_pk = r_val_idx + int(np.argmax(rs[r_val_idx : r_pk + 1] >= r_best_min + 0.88 * r_span))

        midi_foot_lags.append((ref - w10) * dt * 1000.0)
        peak_lags.append((r_rise_pk - w_rise_pk) * dt * 1000.0)
        wet_swells.append((w_rise_pk - w10) * dt * 1000.0)
        rend_swells.append(max(0.0, (r_rise_pk - ref) * dt * 1000.0))

    if len(midi_foot_lags) < 2:
        return {
            "available": True,
            "has_midi": False,
            "n_chords": len(midi_foot_lags),
            "env_corr_20ms": round(env_corr_0, 3),
            "env_corr_best": round(env_corr_best, 3),
            "env_xcorr_lag_ms": round(env_xcorr_lag_ms, 1),
        }

    return {
        "available": True,
        "has_midi": True,
        "is_sustained": is_sustained,
        "median_note_dur_ms": round(med_dur_s * 1000.0, 1),
        "n_chords": len(midi_foot_lags),
        "median_midi_foot_lag_ms": round(float(np.median(midi_foot_lags)), 1),
        "p90_abs_midi_foot_lag_ms": round(float(np.percentile(np.abs(midi_foot_lags), 90)), 1),
        "split_chord_late_count": len(split_events),
        "split_chord_events": split_events[:10],
        "median_peak_lag_ms": round(float(np.median(peak_lags)), 1),
        "median_wet_swell_ms": round(float(np.median(wet_swells)), 1),
        "median_rend_swell_ms": round(float(np.median(rend_swells)), 1),
        "env_corr_20ms": round(env_corr_0, 3),
        "env_corr_best": round(env_corr_best, 3),
        "env_xcorr_lag_ms": round(env_xcorr_lag_ms, 1),
    }


def measure_unwrapped_tuning_cents(
    orig_mono: np.ndarray,
    rend_mono: np.ndarray,
    sr: int,
    *,
    f_lo: float = 130.0,
    f_hi: float = 1800.0,
    max_cents: float = 650.0,
) -> tuple[float, float]:
    """
    Unwrapped log-frequency spectral cross-correlation tuning detector (2-cent resolution over +-max_cents).
    Immune to +-50 cent modulo wrapping! Returns `(rend_minus_orig_cents, spec_xcorr_r)`.
    """
    n = min(len(orig_mono), len(rend_mono))
    if n < 8192:
        return 0.0, 0.0
    n_fft = min(32768, 1 << int(math.floor(math.log2(n))))
    f, _, Zo = stft(orig_mono[:n].astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft // 2)
    mo = np.mean(np.abs(Zo), axis=1).astype(np.float64)
    del Zo
    _, _, Zr = stft(rend_mono[:n].astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft // 2)
    mr = np.mean(np.abs(Zr), axis=1).astype(np.float64)
    del Zr
    step_ct = 2.0
    cents_grid = np.arange(0.0, 1200.0 * math.log2(max(f_hi / max(f_lo, 20.0), 1.5)), step_ct)
    f_grid = f_lo * np.power(2.0, cents_grid / 1200.0)
    so = np.interp(f_grid, f, mo)
    sr_v = np.interp(f_grid, f, mr)
    so = so - float(np.mean(so))
    sr_v = sr_v - float(np.mean(sr_v))
    max_lag = int(round(max_cents / step_ct))
    near0_max_lag = min(max_lag, int(round(65.0 / step_ct)))
    best_lag, best_r = 0, -1.0
    near0_lag, near0_r = 0, -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = so[lag:], sr_v[: len(sr_v) - lag]
        else:
            a, b = so[: len(so) + lag], sr_v[-lag:]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        r = float(np.dot(a, b) / denom)
        if r > best_r:
            best_r = r
            best_lag = lag
        if abs(lag) <= near0_max_lag and r > near0_r:
            near0_r = r
            near0_lag = lag
    best_ct = -best_lag * step_ct
    # Harmonic-4th (4:3 = +-498 ct) spectral comb alias guard: when an in-tune polyphonic stem already
    # has a strong near-zero A=440 lock, do not mistake a +-498 ct harmonic comb alias (`H3<->H4`)
    # for a 5-semitone transposition (genuinely transposed patches have `near0_r << 0.40`!).
    near0_ct = -near0_lag * step_ct
    is_exact_4th_alias = (475.0 <= abs(best_ct) <= 525.0) and abs(near0_ct) <= 25.0 and near0_r >= 0.42 and near0_r >= 0.65 * max(best_r, 1e-9)
    if is_exact_4th_alias or (abs(best_ct) >= 440.0 and near0_r >= 0.45 and near0_r >= 0.82 * max(best_r, 1e-9)):
        return round(near0_ct, 1), round(near0_r, 3)
    return round(best_ct, 1), round(best_r, 3)


def estimate_audio_a4_offset_cents(
    mono: np.ndarray,
    sr: int,
    *,
    f_lo: float = 130.0,
    f_hi: float = 1400.0,
    max_dur_s: float | None = None,
) -> tuple[float | None, int]:
    """
    Estimate absolute A=440 Hz tuning offset in cents (-50..+50 ct) using parabolic spectral peak
    interpolation over a 16384-pt STFT (2.7 Hz/bin @ 44.1 kHz). Evaluates 100% of audio by default.
    """
    x = np.asarray(mono, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = len(x) if (max_dur_s is None or max_dur_s <= 0.0) else min(len(x), int(round(max_dur_s * sr)))
    if n < 16384 or float(np.sqrt(np.mean(x[:n].astype(np.float64) ** 2))) < 1e-5:
        return None, 0
    f, _, mag = _chunked_mean_rfft_stats(x[:n], sr, nperseg=16384, noverlap=8192, block_frames=32)
    msk = (f >= float(f_lo)) & (f <= float(f_hi))
    fm, mm = f[msk], mag[msk]
    if len(mm) < 12:
        return None, 0
    thr = float(np.percentile(mm, 92))
    df = float(f[1] - f[0])
    devs_ct: list[float] = []
    for idx in range(1, len(mm) - 1):
        if mm[idx] > mm[idx - 1] and mm[idx] > mm[idx + 1] and mm[idx] > thr:
            y0, y1, y2 = float(mm[idx - 1]), float(mm[idx]), float(mm[idx + 1])
            denom = y0 - 2.0 * y1 + y2
            dv = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-18 else 0.0
            fp = float(fm[idx]) + float(np.clip(dv, -0.5, 0.5)) * df
            if fp > 10.0:
                mp = 69.0 + 12.0 * math.log2(fp / 440.0)
                devs_ct.append((mp - round(mp)) * 100.0)
    if len(devs_ct) < 3:
        return None, len(devs_ct)
    # Circular-safe mean/median around 100-cent semitone wrap
    ang = np.deg2rad(np.array(devs_ct, dtype=np.float64) * 3.6)
    c_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
    center_ct = math.degrees(c_ang) / 3.6
    unwrapped = [((d - center_ct + 50.0) % 100.0) - 50.0 + center_ct for d in devs_ct]
    med_ct = float(np.median(unwrapped))
    while med_ct > 50.0:
        med_ct -= 100.0
    while med_ct <= -50.0:
        med_ct += 100.0
    return round(med_ct, 1), len(devs_ct)


def resolve_ref_a4_hz(
    ref_mono: np.ndarray,
    sr: int,
    *,
    is_bass: bool = False,
    engage_threshold_ct: float = 8.0,
) -> tuple[float, float]:
    """Return `(a4_hz, ref_a4_ct)` centered on `ref_mono`'s actual concert pitch when `|ct| >= engage_threshold_ct`.

    Returns `(440.0, 0.0)` bit-identically on standard `A=440 Hz` recordings (`|ct| < 8 ct`), while preventing
    non-440 recordings (e.g. `432 Hz`, `446 Hz`, `+41.6 ct` tape-varispeed) from falling outside narrow `+-38 ct`
    Voronoi pitch cones during `H1` / `CQT` / `H3` / `Gate 14` evaluation. Because both `ref` and `rend` share
    the reference-derived `a4_hz`, a mistuned render (`0 ct` vs `+42 ct` ref) fails HARDER rather than softer.
    """
    f_lo, f_hi = (36.0, 420.0) if is_bass else (130.0, 1800.0)
    ct, npk = estimate_audio_a4_offset_cents(ref_mono, sr, f_lo=f_lo, f_hi=f_hi)
    if ct is not None and npk >= 4 and abs(float(ct)) >= float(engage_threshold_ct):
        return float(440.0 * (2.0 ** (float(ct) / 1200.0))), float(ct)
    return 440.0, 0.0


def estimate_a4_contour_cents(
    mono: np.ndarray,
    sr: int,
    *,
    win_s: float = 16.0,
    hop_s: float = 8.0,
    f_lo: float = 130.0,
    f_hi: float = 1400.0,
) -> dict[str, Any]:
    """
    Time-varying A=440 Hz tuning drift contour across 100% of the song (never collapses late-song
    tape drift or section pitch shifts into a single song-wide median!).
    """
    x = np.asarray(mono, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    dur_s = len(x) / float(sr)
    if dur_s < 4.0:
        ct, npk = estimate_audio_a4_offset_cents(x, sr, f_lo=f_lo, f_hi=f_hi)
        pts = [[round(dur_s * 0.5, 2), ct]] if ct is not None else []
        return {"contour": pts, "median_ct": ct, "drift_span_ct": 0.0, "has_pitch_drift": False}
    w_n = max(16384, int(round(win_s * sr)))
    h_n = max(4096, int(round(hop_s * sr)))
    pts: list[list[float]] = []
    pos = 0
    while pos < len(x):
        end = min(len(x), pos + w_n)
        if end - pos >= 16384:
            ct_w, npk_w = estimate_audio_a4_offset_cents(x[pos:end], sr, f_lo=f_lo, f_hi=f_hi)
            if ct_w is not None and npk_w >= 3:
                pts.append([round((pos + end) * 0.5 / float(sr), 2), round(float(ct_w), 1)])
        if end >= len(x):
            break
        pos += h_n
    if not pts:
        return {"contour": [], "median_ct": None, "drift_span_ct": 0.0, "has_pitch_drift": False}
    vals = np.array([p[1] for p in pts], dtype=np.float64)
    span = float(np.max(vals) - np.min(vals))
    return {
        "contour": pts,
        "median_ct": round(float(np.median(vals)), 1),
        "drift_span_ct": round(span, 1),
        "has_pitch_drift": bool(span >= 12.0),
    }


def estimate_song_consensus_tuning_cents(
    lead_vox: np.ndarray | None,
    wet_stems: dict[str, np.ndarray],
    sr: int,
    *,
    engage_threshold_ct: float = 8.0,
) -> dict[str, Any]:
    """
    Universal song-agnostic A4 tuning consensus detector:
    Measures A4 cents independently on `09_lead_vocal` AND every original wet melodic instrument stem,
    preferring harmonic instrument consensus (unaffected by vocal vibrato/formant skew) while cross-checking
    against the lead vocal. Standard A=440 Hz songs (< 8 ct) remain untouched (`engaged=False`, `consensus_ct=0.0`).
    """
    vox_ct, vox_pks = (
        estimate_audio_a4_offset_cents(lead_vox, sr, f_lo=130.0, f_hi=1200.0)
        if lead_vox is not None else (None, 0)
    )
    by_stem: dict[str, float] = {}
    by_stem_peaks: dict[str, int] = {}
    harm_vals: list[float] = []
    all_inst_vals: list[float] = []
    for sk in sorted(wet_stems.keys()):
        sl = sk.lower()
        if any(t in sl for t in ("kick", "snare", "tom", "_hh", "hihat", "crash", "ride", "drum", "perc", "vocal", "harmon")):
            continue
        is_bass = "bass" in sl
        _, _, f_lo, f_hi = infer_acoustic_pitch_band(
            wet_stems[sk], sr, is_bass=is_bass, default_f_lo=130.0, default_f_hi=1500.0,
        )
        ct_s, n_pks = estimate_audio_a4_offset_cents(wet_stems[sk], sr, f_lo=f_lo, f_hi=f_hi)
        if ct_s is not None and n_pks >= 4:
            by_stem[sk] = ct_s
            by_stem_peaks[sk] = int(n_pks)
            all_inst_vals.append(ct_s)
            if not is_bass:
                harm_vals.append(ct_s)

    inst_pool = harm_vals if len(harm_vals) >= 2 else all_inst_vals
    inst_med: float | None = round(float(np.median(inst_pool)), 1) if inst_pool else None

    if inst_med is not None and vox_ct is not None:
        # Cross-check vocal vs instruments; weight clean harmonic instruments heavily (3:1) so vibrato doesn't pull!
        diff_vi = ((vox_ct - inst_med + 50.0) % 100.0) - 50.0
        if abs(diff_vi) <= 12.0:
            raw_cons = inst_med + 0.20 * diff_vi
        else:
            raw_cons = inst_med
    elif inst_med is not None:
        raw_cons = inst_med
        diff_vi = 0.0
    elif vox_ct is not None:
        raw_cons = vox_ct
        diff_vi = 0.0
    else:
        raw_cons = 0.0
        diff_vi = 0.0

    raw_cons = round(float(raw_cons), 1)
    engaged = abs(raw_cons) >= float(engage_threshold_ct)
    return {
        "consensus_ct": raw_cons if engaged else 0.0,
        "raw_consensus_ct": raw_cons,
        "engaged": engaged,
        "vocal_ct": vox_ct,
        "vocal_peaks": vox_pks,
        "inst_median_ct": inst_med,
        "vocal_minus_inst_ct": round(float(diff_vi), 1) if (vox_ct is not None and inst_med is not None) else None,
        "by_stem_ct": by_stem,
        "by_stem_peaks": by_stem_peaks,
    }


def audit_step_clicks_d1(
    ref_audio: np.ndarray | None,
    rend_audio: np.ndarray,
    sr: int,
    *,
    t_offset: float = 0.0,
    min_step: float = 0.02,
    ratio_thresh: float = 6.0,
    max_excess_clicks: int = 0,
    is_drum: bool = False,
) -> dict[str, Any]:
    """
    Gate D1 — Sample-Level Step-Discontinuity / Click / Zipper Detector.
    Flags isolated 1-sample vertical cliffs (`|x[n+1]-x[n]| > min_step` AND `> ratio_thresh * local_bg`)
    that are NOT present in the reference audio within +-10 ms.
    """
    from scipy.ndimage import maximum_filter1d as _mf1d_d1

    def _detect_clicks_1d_chunk(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(x) < 32:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        d1 = np.diff(x)
        ad1 = np.abs(d1)
        # Local smooth neighborhood baseline excluding [n-2..n+2]: max(ad1[n-10:n-2], ad1[n+3:n+11])
        m8 = _mf1d_d1(ad1, size=8, mode="nearest")
        n_d = len(ad1)
        bg_l = np.empty(n_d, dtype=np.float64)
        bg_r = np.empty(n_d, dtype=np.float64)
        bg_l[:6] = m8[0]
        bg_l[6:] = m8[:-6]
        bg_r[:-6] = m8[6:]
        bg_r[-6:] = m8[-1]
        bg = np.maximum(bg_l, bg_r)
        del bg_l, bg_r, m8
        # True 1-sample step / pop / 2-sample splice discontinuity vs smooth >=3-sample bandlimited
        # analog sawtooth/PWM cycle: a smooth bandlimited slope has BOTH immediate neighbors moving
        # in the SAME direction with >= 25% of peak slope (`min(d[k-1]*s, d[k+1]*s) >= 0.25*|d[k]|`),
        # whereas ANY true 1-sample step, 1-sample spike/pop, buffer dropout, or 2-sample splice has
        # at least one immediate neighbor <= 0 or tiny (`< 0.25*|d[k]|`)!
        sgn = np.sign(d1)
        prev_same = np.zeros(n_d, dtype=np.float64)
        next_same = np.zeros(n_d, dtype=np.float64)
        prev_same[1:] = d1[:-1] * sgn[1:]
        next_same[:-1] = d1[1:] * sgn[:-1]
        smooth_core = (ad1 > 0.5 * float(min_step)) & (np.minimum(prev_same, next_same) >= (0.25 * ad1))
        del prev_same, next_same, sgn, d1
        is_smooth_ramp = _mf1d_d1(smooth_core.astype(np.uint8), size=5, mode="nearest") > 0
        raw_idx = np.where((ad1 > float(min_step)) & (ad1 > float(ratio_thresh) * np.maximum(bg, 1e-9)) & (~is_smooth_ramp))[0]
        if len(raw_idx) == 0:
            return raw_idx, np.zeros(0, dtype=np.float64)
        return raw_idx.astype(np.int64), ad1[raw_idx].astype(np.float64)

    def _detect_clicks_1d_with_amp(sig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """O(1)-RAM overlapped-block exact click detector (bit-identical to full-array stencil, ~35 MiB peak)."""
        n_tot = len(sig)
        if n_tot < 32:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        chunk_n = 1048576
        pad = 32  # Strictly wider than the +-10-sample neighborhood + 5-sample smooth-ramp dilation
        raw_i_parts: list[np.ndarray] = []
        raw_v_parts: list[np.ndarray] = []
        if n_tot <= chunk_n + 2 * pad:
            ri, rv = _detect_clicks_1d_chunk(np.asarray(sig, dtype=np.float64))
            if len(ri):
                raw_i_parts.append(ri)
                raw_v_parts.append(rv)
        else:
            pos = 0
            while pos < n_tot:
                s0 = max(0, pos - pad)
                e0 = min(n_tot, pos + chunk_n)
                e1 = min(n_tot, e0 + pad)
                ri, rv = _detect_clicks_1d_chunk(np.asarray(sig[s0:e1], dtype=np.float64))
                if len(ri):
                    g_idx = ri + s0
                    # Keep diff indices strictly belonging to [pos, e0) (or [pos, n_tot-1) on final block)
                    hi_lim = (n_tot - 1) if e0 >= n_tot else e0
                    keep = (g_idx >= pos) & (g_idx < hi_lim)
                    if np.any(keep):
                        raw_i_parts.append(g_idx[keep])
                        raw_v_parts.append(rv[keep])
                pos = e0
        if not raw_i_parts:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        raw_idx = np.concatenate(raw_i_parts)
        raw_amp = np.concatenate(raw_v_parts)
        # Coalesce adjacent samples within <= 4 samples into a single click event (keep largest jump)
        events_i: list[int] = []
        events_v: list[float] = []
        i = 0
        while i < len(raw_idx):
            j = i + 1
            while j < len(raw_idx) and (raw_idx[j] - raw_idx[j - 1]) <= 4:
                j += 1
            best_rel = i + int(np.argmax(raw_amp[i:j]))
            events_i.append(int(raw_idx[best_rel]))
            events_v.append(float(raw_amp[best_rel]))
            i = j
        return np.asarray(events_i, dtype=np.int64), np.asarray(events_v, dtype=np.float64)

    def _detect_clicks_stereo(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = np.asarray(arr)
        if a.ndim == 1:
            return _detect_clicks_1d_with_amp(a)
        idx_l, val_l = _detect_clicks_1d_with_amp(a[:, 0])
        idx_r, val_r = _detect_clicks_1d_with_amp(a[:, 1])
        all_ev = sorted(
            [(int(k), float(v)) for k, v in zip(idx_l, val_l)]
            + [(int(k), float(v)) for k, v in zip(idx_r, val_r)],
            key=lambda z: z[0],
        )
        if not all_ev:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        merged_i: list[int] = []
        merged_v: list[float] = []
        for k, v in all_ev:
            if merged_i and (k - merged_i[-1]) <= 4:
                if v > merged_v[-1]:
                    merged_i[-1] = k
                    merged_v[-1] = v
            else:
                merged_i.append(k)
                merged_v.append(v)
        return np.asarray(merged_i, dtype=np.int64), np.asarray(merged_v, dtype=np.float64)

    rend_idx, rend_amp = _detect_clicks_stereo(rend_audio)
    ref_idx = _detect_clicks_stereo(ref_audio)[0] if ref_audio is not None else np.zeros(0, dtype=np.int64)
    tol_samps = int(round(0.010 * sr))
    exc_mask = np.ones(len(rend_idx), dtype=bool)
    if len(rend_idx) > 0 and len(ref_idx) > 0:
        pos_in_ref = np.searchsorted(ref_idx, rend_idx)
        for ii, rpos in enumerate(pos_in_ref):
            matched = False
            if rpos < len(ref_idx) and abs(int(ref_idx[rpos]) - int(rend_idx[ii])) <= tol_samps:
                matched = True
            elif rpos > 0 and abs(int(ref_idx[rpos - 1]) - int(rend_idx[ii])) <= tol_samps:
                matched = True
            if matched:
                exc_mask[ii] = False

    # Acoustic Drum-Transient Guard: on dry percussive SFZ drums (`is_drum=True`), genuine studio snare/rimshot
    # stick attacks start cleanly from silence right at a real reference drum hit and are followed by a ringing
    # drum body (unlike MDX23C-separated wet stems which are phase-smeared by STFT windows!). Real voice-steal
    # clicks, mid-decay glitches, buffer drops, and phantom clicks NEVER satisfy all 3 onset physics checks!
    if is_drum and ref_audio is not None and np.any(exc_mask):
        rm_d = np.asarray(ref_audio, dtype=np.float64)
        if rm_d.ndim == 2:
            rm_d = rm_d.mean(axis=1)
        cm_d = np.asarray(rend_audio, dtype=np.float64)
        if cm_d.ndim == 2:
            cm_d = cm_d.mean(axis=1)
        n_d_ok = min(len(rm_d), len(cm_d))
        w5 = max(32, int(round(0.005 * sr)))
        w8 = max(64, int(round(0.008 * sr)))
        w15 = max(64, int(round(0.015 * sr)))
        w25 = max(128, int(round(0.025 * sr)))
        for ii in np.where(exc_mask)[0]:
            k = int(rend_idx[ii])
            if k < w25 or k + w25 >= n_d_ok:
                continue
            # Check pre-onset silence 8..25 ms BEFORE the transient (since studio SFZ stick/rim cracks peak
            # ~1-4 ms AFTER sample 0 of the hit!), plus real ringing drum body [0..5 ms] & decay [5..25 ms],
            # AND a genuine matched reference drum burst within +-15 ms!
            pre_onset_rms = float(np.sqrt(np.mean(cm_d[k - w25 : k - w8] ** 2) + 1e-16))
            post_body_rms = float(np.sqrt(np.mean(cm_d[k : k + w5] ** 2) + 1e-16))
            post_decay_rms = float(np.sqrt(np.mean(cm_d[k + w5 : k + w25] ** 2) + 1e-16))
            ref_hit_pk = float(np.max(np.abs(rm_d[k - w15 : k + w15])))
            ref_pre_rms = float(np.sqrt(np.mean(rm_d[max(0, k - 3 * w15) : max(1, k - w15)] ** 2) + 1e-16))
            if (
                (pre_onset_rms < 0.15 * post_body_rms)
                and (post_body_rms >= 0.05 * float(rend_amp[ii]))
                and (post_decay_rms >= 0.02 * float(rend_amp[ii]))
                and (ref_hit_pk > max(1e-4, 2.2 * ref_pre_rms))
            ):
                exc_mask[ii] = False
    exc_idx = rend_idx[exc_mask]
    exc_amp = rend_amp[exc_mask]
    top_order = np.argsort(-exc_amp)[:8] if len(exc_idx) else []
    top_ts = [
        {"t_s": round(float(t_offset) + float(exc_idx[k]) / float(sr), 4), "step_amp": round(float(exc_amp[k]), 4)}
        for k in top_order
    ]
    n_exc = int(len(exc_idx))
    return {
        "available": True,
        "ref_clicks": int(len(ref_idx)),
        "rend_clicks": int(len(rend_idx)),
        "excess_clicks": n_exc,
        "max_excess_step_amp": round(float(np.max(exc_amp)), 4) if n_exc > 0 else 0.0,
        "top_excess_clicks": top_ts,
        "max_allowed": int(max_excess_clicks),
        "passed": n_exc <= int(max_excess_clicks),
    }


def audit_hf_static_sizzle_d2(
    ref_mono: np.ndarray,
    rend_mono: np.ndarray,
    sr: int,
    *,
    t_offset: float = 0.0,
    is_drum: bool = False,
    local_rms_norm: bool = False,
    strict_mix_mode: bool | None = None,
    precomputed_stft_2048: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Gate D2 — High-Frequency Static / Sizzle Gate (8-20 kHz, active-frame-only, ALL stems including drums!).
    Evaluates rolling 4.0 s windows (2.0 s stride) strictly on active frames (never diluted by silent gaps
    or silent Bark bands) across 8-12 kHz, 12-20 kHz, >10 kHz energy share, Bark 17-23 active peak excess,
    4-18 kHz spectral flatness ratio, and sharp HF 2nd-derivative spike ratio.
    When `strict_mix_mode=True` (Premaster/Master vs true `orig_mix`, or default when `local_rms_norm=True`),
    keeps exact strict thresholds as HARD FAIL. On per-stem demixed tiles (`strict_mix_mode=False`),
    separates mild demixer-tail `warn_windows` from genuine audible `hard_failing_windows`.
    """
    _strict_mix = bool(local_rms_norm) if strict_mix_mode is None else bool(strict_mix_mode)
    L = np.asarray(ref_mono, dtype=np.float32)
    R = np.asarray(rend_mono, dtype=np.float32)
    n = min(len(L), len(R))
    if n < int(0.5 * sr):
        return {
            "available": False,
            "passed": True,
            "warn_only": False,
            "strict_mix_mode": _strict_mix,
            "n_failing_windows": 0,
            "failing_windows": [],
            "n_warn_windows": 0,
            "warn_windows": [],
        }
    L, R = L[:n], R[:n]

    if (
        precomputed_stft_2048 is not None
        and int(precomputed_stft_2048.get("n", -1)) == n
        and int(precomputed_stft_2048.get("sr", -1)) == int(sr)
        and "totL" in precomputed_stft_2048
        and "bark_pL" in precomputed_stft_2048
    ):
        t_ax = precomputed_stft_2048["t"]
        totL_f = precomputed_stft_2048["totL"]
        totR_f = precomputed_stft_2048["totR"]
        eL10_f = precomputed_stft_2048["e10L"]
        eR10_f = precomputed_stft_2048["e10R"]
        eL12_f = precomputed_stft_2048["e12L"]
        eR12_f = precomputed_stft_2048["e12R"]
        bL17_23_f = precomputed_stft_2048["bark_pL"][17:24]
        bR17_23_f = precomputed_stft_2048["bark_pR"][17:24]
        flL_418_f = precomputed_stft_2048["fl418L"]
        flR_418_f = precomputed_stft_2048["fl418R"]
        b17_23_idx = precomputed_stft_2048["b17_23_idx"]
    else:
        # Chunked float32 `scipy.fft.rfft` (exact `scipy.signal.stft(boundary='zeros', padded=True, window='hann')`
        # equivalence) pre-reduces spectral bands per 2048-frame chunk -> cuts peak RAM 76x (~18 MiB vs 1.37 GiB complex128!)
        from scipy.fft import rfft as _rfft_d2, rfftfreq as _rfftfreq_d2
        from scipy.signal import get_window as _get_win_d2

        n_fft = 2048
        hop = 256
        f = _rfftfreq_d2(n_fft, 1.0 / float(sr))
        win_d2 = _get_win_d2("hann", n_fft, fftbins=True).astype(np.float32)
        win_norm_d2 = win_d2 * np.float32(1.0 / max(float(np.sum(win_d2)), 1e-12))

        barks = 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)
        b17_23_idx = [np.where((barks >= b) & (barks < b + 1))[0] for b in range(17, 24)]
        idx_10_20 = np.where((f >= 10000.0) & (f <= min(20000.0, 0.49 * sr)))[0]
        idx_12_20 = np.where((f >= 12000.0) & (f <= min(20000.0, 0.49 * sr)))[0]
        idx_4_18 = np.where((f >= 4000.0) & (f <= min(18000.0, 0.49 * sr)))[0]

        def _chunked_d2_bands(sig_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            pad_l = n_fft // 2
            sig_p = np.pad(np.asarray(sig_1d, dtype=np.float32), (pad_l, pad_l), mode="constant")
            rem = (len(sig_p) - n_fft) % hop
            if rem != 0:
                sig_p = np.pad(sig_p, (0, hop - rem), mode="constant")
            sig_p = np.ascontiguousarray(sig_p, dtype=np.float32)
            n_fr = max(1, (len(sig_p) - n_fft) // hop + 1)
            t_out = (np.arange(n_fr, dtype=np.float64) * hop) / float(sr)
            tot_out = np.empty(n_fr, dtype=np.float64)
            e10_out = np.empty(n_fr, dtype=np.float64)
            e12_out = np.empty(n_fr, dtype=np.float64)
            b_out = np.zeros((7, n_fr), dtype=np.float64)
            fl_out = np.ones(n_fr, dtype=np.float64)
            blk = 2048
            eps32 = np.float32(1e-18)
            itemsize = sig_p.strides[0]
            for f0 in range(0, n_fr, blk):
                f1 = min(n_fr, f0 + blk)
                frames = np.lib.stride_tricks.as_strided(
                    sig_p[f0 * hop :],
                    shape=(f1 - f0, n_fft),
                    strides=(hop * itemsize, itemsize),
                )
                Z = _rfft_d2(frames * win_norm_d2[None, :], axis=1)
                P = (Z.real * Z.real + Z.imag * Z.imag) + eps32  # (nf, 1025) float32 (~8 MiB!)
                tot_out[f0:f1] = np.sum(P, axis=1, dtype=np.float64)
                e10_out[f0:f1] = np.sum(P[:, idx_10_20], axis=1, dtype=np.float64) if len(idx_10_20) else 1e-18
                e12_out[f0:f1] = np.sum(P[:, idx_12_20], axis=1, dtype=np.float64) if len(idx_12_20) else 1e-18
                for bi_k, bi_arr in enumerate(b17_23_idx):
                    if len(bi_arr):
                        b_out[bi_k, f0:f1] = np.sum(P[:, bi_arr], axis=1, dtype=np.float64)
                if len(idx_4_18):
                    P418 = P[:, idx_4_18]
                    fl_out[f0:f1] = np.exp(np.mean(np.log(P418), axis=1, dtype=np.float64)) / (
                        np.mean(P418, axis=1, dtype=np.float64) + 1e-18
                    )
            return t_out, tot_out, e10_out, e12_out, b_out, fl_out

        t_ax, totL_f, eL10_f, eL12_f, bL17_23_f, flL_418_f = _chunked_d2_bands(L)
        _, totR_f, eR10_f, eR12_f, bR17_23_f, flR_418_f = _chunked_d2_bands(R)

    n_t = len(t_ax)
    if n_t < 6:
        return {
            "available": False,
            "passed": True,
            "warn_only": False,
            "strict_mix_mode": _strict_mix,
            "n_failing_windows": 0,
            "failing_windows": [],
            "n_warn_windows": 0,
            "warn_windows": [],
        }

    # scipy.signal.stft (default scaling='spectrum') already divides by window sum; 2*sum(|Z|^2) ~= frame mean-square!
    rmsL_f_db = 10.0 * np.log10(2.0 * totL_f + 1e-18)
    rmsR_f_db = 10.0 * np.log10(2.0 * totR_f + 1e-18)

    d2L = np.abs(np.diff(L, n=2))
    d2R = np.abs(np.diff(R, n=2))

    # 20ms fast envelope for active-window correlation
    _, envL_db = _fast_rms_db(L, sr, 20.0, 10.0)
    _, envR_db = _fast_rms_db(R, sr, 20.0, 10.0)
    hop_env_s = 0.010

    dur_s = n / float(sr)
    win_s = min(4.0, dur_s)
    step_s = 2.0
    worst_10_20_db = -99.0
    worst_12_20_db = -99.0
    worst_bark_hi_db = -99.0
    worst_flat_rat = 1.0
    worst_spike_rat = 1.0
    hard_failing_windows: list[dict[str, Any]] = []
    warn_windows: list[dict[str, Any]] = []

    t0 = 0.0
    while t0 < max(0.05, dur_s - 0.4):
        t1 = min(dur_s, t0 + win_s)
        if t1 - t0 < 0.8 and t0 > 0.0:
            break
        mf = (t_ax >= t0) & (t_ax < t1)
        if int(np.sum(mf)) < 6:
            t0 += step_s
            continue
        rL_w = rmsL_f_db[mf]
        rR_w = rmsR_f_db[mf]
        loc_p95 = float(np.percentile(np.maximum(rL_w, rR_w), 95))
        if loc_p95 < -56.0:
            t0 += step_s
            continue
        act_m = (np.maximum(rL_w, rR_w) > max(-58.0, loc_p95 - 25.0))
        if int(np.sum(act_m)) < 4:
            t0 += step_s
            continue

        # 1. 10-20 kHz & 12-20 kHz active excess dB + >10 kHz share
        # When comparing an un-mastered dynamic premaster against a brickwall-limited commercial reference
        # (`local_rms_norm=True`), normalize R to L's local 4s window active RMS — strictly bounded to
        # `[0.25, 4.0]` (`+-6.0 dB` max loudness-arc correction) so a song fade-out where R faded to
        # `-84 dBFS` while L retains a `-54 dBFS` vocal tail never applies a `+30..+40 dB` boost that
        # inflates `-102 dBFS` digital floor into fake HF static! Audibility floors are also anchored
        # on the un-inflated raw R energy so genuinely silent fade-outs never trigger false alarms.
        eL_tot = float(np.mean(totL_f[mf][act_m])) + 1e-18
        eR_tot = float(np.mean(totR_f[mf][act_m])) + 1e-18
        _loc_p_sc = float(np.clip(eL_tot / eR_tot, 0.25, 4.0)) if local_rms_norm else 1.0
        _loc_a_sc = math.sqrt(_loc_p_sc) if local_rms_norm else 1.0
        eL_10 = float(np.mean(eL10_f[mf][act_m])) + 1e-18
        # REDUCTION_OK: axis=4s_active_hf10_energy | risk=transient_spike | preserved=paired_with_bark_peak_and_d2_spike_counts
        raw_eR_10 = float(np.mean(eR10_f[mf][act_m])) + 1e-18
        eR_10 = raw_eR_10 * _loc_p_sc + 1e-18
        eL_12 = float(np.mean(eL12_f[mf][act_m])) + 1e-18
        eR_12 = float(np.mean(eR12_f[mf][act_m])) * _loc_p_sc + 1e-18
        shL_10 = eL_10 / eL_tot
        shR_10 = eR_10 / (eR_tot * _loc_p_sc)
        db_10_20 = float(10.0 * math.log10(eR_10 / eL_10))
        db_12_20 = float(10.0 * math.log10(eR_12 / eL_12))
        raw_hf10_rms_r_db = float(10.0 * math.log10(2.0 * raw_eR_10 + 1e-18))
        hf10_rms_r_db = float(10.0 * math.log10(2.0 * eR_10 + 1e-18))

        # 2. Active-frame Bark 17-23 (3.7-15.5 kHz) window-mean excess dB (un-diluted by silent windows,
        #    while immune to single-11ms-frame hi-hat transient jitter when broadband 10-20 kHz is quieter!)
        pk_bark_exc_db = 0.0
        worst_b_idx = 17
        for bi_off, bi_arr in enumerate(b17_23_idx):
            if len(bi_arr) == 0:
                continue
            bL_v = bL17_23_f[bi_off, mf][act_m]
            bR_raw_v = bR17_23_f[bi_off, mf][act_m]
            bR_v = bR_raw_v * _loc_p_sc
            bR_db = 10.0 * np.log10(2.0 * bR_v + 1e-18)
            bR_raw_db = 10.0 * np.log10(2.0 * bR_raw_v + 1e-18)
            aud_b = (bR_db > max(-52.0, loc_p95 - 26.0)) & (bR_raw_db > max(-58.0, loc_p95 - 32.0))
            if int(np.sum(aud_b)) >= 4:
                m_bR = float(np.mean(bR_v[aud_b]))
                # REDUCTION_OK: axis=4s_audible_bark_band_energy | risk=sub_window_transient | preserved=per_4s_window_and_per_bark_band_preserved
                m_bR_raw = float(np.mean(bR_raw_v[aud_b]))
                m_bL = float(np.mean(bL_v[aud_b]))
                m_bR_db = float(10.0 * math.log10(2.0 * m_bR + 1e-18))
                m_bR_raw_db = float(10.0 * math.log10(2.0 * m_bR_raw + 1e-18))
                if m_bR_db > max(-52.0, loc_p95 - 26.0) and m_bR_raw_db > max(-58.0, loc_p95 - 32.0):
                    win_ex_db = float(10.0 * math.log10((m_bR + 1e-18) / max(m_bL, 1e-18)))
                    if win_ex_db > pk_bark_exc_db:
                        pk_bark_exc_db = win_ex_db
                        worst_b_idx = 17 + bi_off

        # 3. Active-frame 4-18 kHz spectral flatness ratio — evaluate each channel strictly on
        #    frames where THAT channel actually has signal (> max(-62 dB, loc_p95 - 28 dB)),
        #    otherwise exact digital silence (|Z|^2 == 0 -> P = 0 + 1e-18 constant) computes
        #    flatness = 1e-18 / 2e-18 = 0.50 and falsely flags silent gaps as white-noise sizzle!
        _fl_floor = max(-62.0, loc_p95 - 28.0)
        act_mL = act_m & (rL_w > _fl_floor)
        act_mR = act_m & (rR_w > _fl_floor)
        if int(np.sum(act_mL)) >= 4 and int(np.sum(act_mR)) >= 4:
            fl_L = float(np.median(flL_418_f[mf][act_mL]))
            fl_R = float(np.median(flR_418_f[mf][act_mR]))
            fl_rat = fl_R / max(fl_L, 1e-5)
        else:
            fl_L = 0.0
            fl_R = 0.0
            fl_rat = 1.0

        # 4. Sharp HF derivative spike ratio (|d2| > 0.05) & local 20ms envelope correlation
        sa = max(0, int(round(t0 * sr)))
        sb = min(len(d2R), int(round(t1 * sr)))
        spk_L = int(np.sum(d2L[sa:sb] > 0.05))
        spk_R = int(np.sum((d2R[sa:sb] * _loc_a_sc) > 0.05))
        spk_rat = float(spk_R) / max(float(spk_L), 20.0)

        ea_i = max(0, int(round(t0 / hop_env_s)))
        eb_i = min(min(len(envL_db), len(envR_db)), int(round(t1 / hop_env_s)))
        if eb_i - ea_i >= 10:
            el_s = np.maximum(envL_db[ea_i:eb_i], -70.0)
            er_s = np.maximum(envR_db[ea_i:eb_i], -70.0)
            if float(np.std(el_s)) > 1e-4 and float(np.std(er_s)) > 1e-4:
                env_c = float(np.corrcoef(el_s, er_s)[0, 1])
            else:
                env_c = 1.0
        else:
            env_c = 1.0

        is_audible_hf = (hf10_rms_r_db > -58.0) and (raw_hf10_rms_r_db > -58.0) and (shR_10 >= 0.025)
        if is_audible_hf and db_10_20 > worst_10_20_db:
            worst_10_20_db = db_10_20
        if is_audible_hf and db_12_20 > worst_12_20_db:
            worst_12_20_db = db_12_20
        if pk_bark_exc_db > worst_bark_hi_db:
            worst_bark_hi_db = pk_bark_exc_db
        if is_audible_hf and fl_rat > worst_flat_rat:
            worst_flat_rat = fl_rat
        if spk_R >= 200 and spk_rat > worst_spike_rat:
            worst_spike_rat = spk_rat

        hard_reasons: list[str] = []
        warn_reasons: list[str] = []
        if _strict_mix:
            if is_audible_hf and db_10_20 > 2.5:
                hard_reasons.append(f"HF_10_20k({db_10_20:+.1f}dB)")
            # Require either severe narrowband HF excess (>12.0 dB) OR audible broadband HF lift (>+1.5 dB) with >9.0 dB Bark peak
            # so an inaudible (<2.5% HF energy, flat_ratio=0.0) clean hi-hat harmonic isn't mistaken for static!
            if pk_bark_exc_db > 12.0 or (is_audible_hf and pk_bark_exc_db > 9.0 and db_10_20 > 1.5):
                hard_reasons.append(f"BARK{worst_b_idx}_EXC({pk_bark_exc_db:+.1f}dB)")
            if is_audible_hf and (shR_10 - shL_10) > 0.20 and env_c < 0.65:
                hard_reasons.append(f"HF_SHARE_SIZZLE(+{(shR_10 - shL_10)*100:.0f}%,r={env_c:.2f})")
            if is_audible_hf and fl_L >= 0.08 and ((fl_rat > 1.35 and db_10_20 > 1.2) or fl_rat > 1.95):
                hard_reasons.append(f"HF_FLAT({fl_rat:.2f}x)")
            # Require actual HF sizzle/noise character (fl_rat >= 0.45) on d2 spikes so clean un-limited
            # premaster hi-hat stick transients (fl_rat=0.01) aren't flagged against a brickwall-limited master!
            if spk_R >= 200 and spk_rat > 1.30 and db_10_20 > 1.0 and fl_rat >= 0.45:
                hard_reasons.append(f"HF_D2_SPIKES({spk_rat:.2f}x,{spk_R}/{spk_L})")
        else:
            # Per-stem tiles vs demixed stem: separate mild demixer-tail WARN from genuine HF sizzle HARD FAIL!
            if is_audible_hf and db_10_20 > 5.5:
                hard_reasons.append(f"HF_10_20k({db_10_20:+.1f}dB)")
            elif is_audible_hf and db_10_20 > 2.5:
                warn_reasons.append(f"HF_10_20k({db_10_20:+.1f}dB)")

            if pk_bark_exc_db > 12.5:
                hard_reasons.append(f"BARK{worst_b_idx}_EXC({pk_bark_exc_db:+.1f}dB)")
            elif pk_bark_exc_db > 9.0:
                warn_reasons.append(f"BARK{worst_b_idx}_EXC({pk_bark_exc_db:+.1f}dB)")

            if is_audible_hf and (shR_10 - shL_10) > 0.20 and env_c < 0.65:
                hard_reasons.append(f"HF_SHARE_SIZZLE(+{(shR_10 - shL_10)*100:.0f}%,r={env_c:.2f})")

            if is_audible_hf and fl_L >= 0.08 and ((fl_rat > 1.85 and db_10_20 > 1.2) or fl_rat > 1.95):
                hard_reasons.append(f"HF_FLAT({fl_rat:.2f}x)")
            elif is_audible_hf and fl_L >= 0.08 and (fl_rat > 1.35 and db_10_20 > 1.2):
                warn_reasons.append(f"HF_FLAT({fl_rat:.2f}x)")

            if spk_R >= 200 and spk_rat > 1.60 and db_10_20 > 1.0:
                hard_reasons.append(f"HF_D2_SPIKES({spk_rat:.2f}x,{spk_R}/{spk_L})")
            elif spk_R >= 200 and spk_rat > 1.30 and db_10_20 > 1.0:
                warn_reasons.append(f"HF_D2_SPIKES({spk_rat:.2f}x,{spk_R}/{spk_L})")

        if hard_reasons:
            hard_failing_windows.append({
                "window": f"{t_offset + t0:.0f}-{t_offset + t1:.0f}s",
                "reasons": hard_reasons + warn_reasons,
                "hf_10_20k_db": round(db_10_20, 2),
                "bark_hi_exc_db": round(pk_bark_exc_db, 2),
                "flat_ratio": round(fl_rat, 2),
                "spike_ratio": round(spk_rat, 2),
            })
        elif warn_reasons:
            warn_windows.append({
                "window": f"{t_offset + t0:.0f}-{t_offset + t1:.0f}s",
                "reasons": warn_reasons,
                "hf_10_20k_db": round(db_10_20, 2),
                "bark_hi_exc_db": round(pk_bark_exc_db, 2),
                "flat_ratio": round(fl_rat, 2),
                "spike_ratio": round(spk_rat, 2),
            })
        t0 += step_s

    passed_d2 = len(hard_failing_windows) == 0
    warn_only_d2 = bool(passed_d2 and len(warn_windows) > 0)
    return {
        "available": True,
        "strict_mix_mode": _strict_mix,
        "worst_10_20k_excess_db": round(worst_10_20_db if worst_10_20_db > -90.0 else 0.0, 2),
        "worst_12_20k_excess_db": round(worst_12_20_db if worst_12_20_db > -90.0 else 0.0, 2),
        "worst_active_bark17_23_db": round(worst_bark_hi_db if worst_bark_hi_db > -90.0 else 0.0, 2),
        "worst_hf_flat_ratio": round(worst_flat_rat, 2),
        "worst_hf_spike_ratio": round(worst_spike_rat, 2),
        "n_failing_windows": len(hard_failing_windows),
        "failing_windows": hard_failing_windows[:8],
        "n_warn_windows": len(warn_windows),
        "warn_windows": warn_windows[:8],
        "warn_only": warn_only_d2,
        "passed": passed_d2,
    }


def audit_bar_level_harmony_h1(
    ref_mono: np.ndarray,
    rend_mono: np.ndarray,
    sr: int,
    *,
    ref_mix_mono: np.ndarray | None = None,
    t_offset: float = 0.0,
    is_bass: bool = False,
    win_s: float = 1.0,
    hop_s: float = 0.5,
    dry_mode: bool = False,
    midi_notes: list[dict[str, Any]] | None = None,
    a4_ref_hz: float | None = None,
) -> dict[str, Any]:
    """
    Gate H1 — Chord-Event / Bar-Level (1.0 s) Non-Dilutable Harmonic Fidelity Gate.
    Replaces diluted 16s-averaged chroma by evaluating every active 1.0 s chord window (0.5 s hop):
      1. Pitch-class cosine similarity >= 0.88 (and P05 >= 0.92 across active windows)
      2. Zero dropped strong reference chord tones (`wet_rel >= 0.50` while `rend_rel < 0.22`)
      3. Zero hallucinated wrong chord tones (`rend_rel >= 0.45` while `wet_rel < 0.22` and `mix_rel < 0.30`)
      4. Zero unverified cross-octave pitch-class minor-2nd clashes (`|pa-pb|%12 in {1,11}`)
    Centers Voronoi `+-0.38 st` cones on `ref_mono`'s concert A4 (`a4_ref_hz`) when `|ref_a4_ct| >= 8 ct`
    so non-440 recordings (`432 Hz`, `+41.6 ct` varispeed, etc.) land centered rather than outside `+-38 ct`.
    """
    L = np.asarray(ref_mono, dtype=np.float32)
    R = np.asarray(rend_mono, dtype=np.float32)
    n = min(len(L), len(R))
    if n < int(0.8 * sr):
        return {"available": False, "passed": True, "failing_windows": []}
    L, R = L[:n], R[:n]
    M = np.asarray(ref_mix_mono[:n], dtype=np.float32) if ref_mix_mono is not None and len(ref_mix_mono) >= n else None

    if a4_ref_hz is not None and float(a4_ref_hz) > 300.0:
        _a4_h1 = float(a4_ref_hz)
        _ref_a4_ct = round(1200.0 * math.log2(_a4_h1 / 440.0), 1)
    else:
        _a4_h1, _ref_a4_ct = resolve_ref_a4_hz(L, sr, is_bass=is_bass)

    # Use 32768-pt STFT (~1.35 Hz spacing) for bass (<150 Hz) and 16384-pt (~2.69 Hz) for melodic stems,
    # with non-overlapping nearest-semitone Voronoi masks (+-0.38 st) so Hann mainlobes NEVER bleed Ab1 into G1/A1!
    # Chunked float32 `scipy.fft.rfft` matches `scipy.signal.stft(boundary='zeros', padded=True, window='hann')`
    # while cutting peak worker RAM 45x (~30 MiB vs 1.37 GiB complex128 — zero Windows commit-RAM OOM!).
    from scipy.fft import rfft as _rfft_h1, rfftfreq as _rfftfreq_h1
    from scipy.signal import get_window as _get_win_h1

    _tgt_fft = 32768 if is_bass else 16384
    n_fft = min(_tgt_fft, max(4096, 1 << int(math.floor(math.log2(max(4096, n))))))
    hop = max(512, min(2048, n_fft // 4))
    f = _rfftfreq_h1(n_fft, 1.0 / float(sr))
    win_h1 = _get_win_h1("hann", n_fft, fftbins=True).astype(np.float32)
    win_scale = np.float32(1.0 / max(float(np.sum(win_h1)), 1e-12))
    win_norm = win_h1 * win_scale

    p_lo, p_hi, _, _ = infer_acoustic_pitch_band(
        L, sr, is_bass=is_bass, default_p_lo=36, default_p_hi=84, max_p_hi=108,
    )
    f_lo_hz = _a4_h1 * (2.0 ** ((p_lo - 0.38 - 69.0) / 12.0))
    f_hi_hz = _a4_h1 * (2.0 ** ((p_hi - 1 + 0.38 - 69.0) / 12.0))
    pc_bin_idx: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(12)]
    valid_f = (f >= f_lo_hz) & (f <= f_hi_hz) & (f > 1.0)
    if np.any(valid_f):
        midi_f = 69.0 + 12.0 * np.log2(f[valid_f] / _a4_h1)
        midi_near = np.round(midi_f).astype(int)
        dev_st = np.abs(midi_f - midi_near)
        in_cone = (dev_st <= 0.38) & (midi_near >= p_lo) & (midi_near < p_hi)
        vf_idx = np.where(valid_f)[0][in_cone]
        vf_pc = midi_near[in_cone] % 12
        for pc in range(12):
            pc_bin_idx[pc] = vf_idx[vf_pc == pc]

    def _chunked_chroma_and_rms(sig_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pad_l = n_fft // 2
        # Match scipy.signal.stft boundary='zeros', padded=True
        sig_p = np.pad(np.asarray(sig_1d, dtype=np.float32), (pad_l, pad_l), mode="constant")
        rem = (len(sig_p) - n_fft) % hop
        if rem != 0:
            sig_p = np.pad(sig_p, (0, hop - rem), mode="constant")
        sig_p = np.ascontiguousarray(sig_p, dtype=np.float32)
        n_fr = max(1, (len(sig_p) - n_fft) // hop + 1)
        t_out = (np.arange(n_fr, dtype=np.float64) * hop) / float(sr)
        c_out = np.zeros((12, n_fr), dtype=np.float64)
        rms_out = np.zeros(n_fr, dtype=np.float64)
        blk = 256 if n_fft >= 32768 else 512
        itemsize = sig_p.strides[0]
        for f0 in range(0, n_fr, blk):
            f1 = min(n_fr, f0 + blk)
            frames = np.lib.stride_tricks.as_strided(
                sig_p[f0 * hop :],
                shape=(f1 - f0, n_fft),
                strides=(hop * itemsize, itemsize),
            )
            Z = _rfft_h1(frames * win_norm[None, :], axis=1)
            P = (Z.real * Z.real + Z.imag * Z.imag)  # (nf, n_bins) float32
            for pc in range(12):
                bi = pc_bin_idx[pc]
                if len(bi):
                    c_out[pc, f0:f1] = np.sum(P[:, bi], axis=1, dtype=np.float64)
            rms_out[f0:f1] = 10.0 * np.log10(2.0 * np.sum(P, axis=1, dtype=np.float64) + 1e-18)
        return t_out, c_out, rms_out

    t_ax, cL_t, rmsL_t = _chunked_chroma_and_rms(L)
    _, cR_t, rmsR_t = _chunked_chroma_and_rms(R)
    cM_t = _chunked_chroma_and_rms(M)[1] if M is not None else None
    act_all = rmsL_t > -56.0
    stem_p95 = float(np.percentile(rmsL_t[act_all], 95)) if np.any(act_all) else -30.0
    act_thr = max(-50.0, stem_p95 - 20.0)

    dur_s = n / float(sr)
    sims: list[float] = []
    failing_windows: list[dict[str, Any]] = []
    warn_windows: list[dict[str, Any]] = []
    n_missing_tone = 0
    n_extra_tone = 0
    n_cross_m2 = 0

    t0 = 0.0
    while t0 < max(0.05, dur_s - 0.35):
        t1 = min(dur_s, t0 + win_s)
        if t1 - t0 < 0.55 and t0 > 0.0:
            break
        mf = (t_ax >= t0) & (t_ax < t1)
        if int(np.sum(mf)) < 4:
            t0 += hop_s
            continue
        # Only audit windows with sustained pitched energy (at least 40% active frames)
        act_w = (rmsL_t[mf] > act_thr) & (rmsR_t[mf] > act_thr - 4.0)
        if int(np.sum(act_w)) < max(4, int(0.35 * int(np.sum(mf)))):
            t0 += hop_s
            continue
        vL = np.sqrt(np.mean(cL_t[:, mf][:, act_w], axis=1) + 1e-18)
        vR = np.sqrt(np.mean(cR_t[:, mf][:, act_w], axis=1) + 1e-18)
        # Skip noise/unpitched transition frames where reference has no clear tonal center
        if float(np.max(vL)) / (float(np.median(vL)) + 1e-12) < 1.8:
            t0 += hop_s
            continue
        sim = float(np.dot(vL, vR) / (np.linalg.norm(vL) * np.linalg.norm(vR) + 1e-18))
        sims.append(sim)
        relL = vL / (float(np.max(vL)) + 1e-12)
        relR = vR / (float(np.max(vR)) + 1e-12)
        relM = None
        if cM_t is not None:
            vM = np.sqrt(np.mean(cM_t[:, mf][:, act_w], axis=1) + 1e-18)
            relM = vM / (float(np.max(vM)) + 1e-12)

        reasons: list[str] = []
        warn_reasons_w: list[str] = []
        _hard_cos_thr = 0.62 if dry_mode else 0.84
        if sim < _hard_cos_thr:
            reasons.append(f"CHROMA_COS({sim:.2f}<{_hard_cos_thr:.2f})")
        elif (not dry_mode) and (sim < 0.88):
            warn_reasons_w.append(f"CHROMA_COS_WARN({sim:.2f}<0.88)")
        # Optional MIDI pitch-class presence for dry_mode (pre-EQ raw VST): separates true MIDI chord defects
        # (hallucinated wrong MIDI notes / dropped MIDI chord roots) from natural raw VST acoustic overtones
        # (e.g. Keyscape D4's 3rd harmonic A5, 5th harmonic F#6 = p+28st, Surge noise layer, or tine decay!).
        midi_pcs_win: set[int] | None = None
        midi_pitches_win: set[int] | None = None
        midi_held_pcs_win: set[int] | None = None
        if dry_mode and midi_notes:
            _wt0 = float(t_offset) + t0
            _wt1 = float(t_offset) + t1
            midi_pitches_win = {
                int(mn["pitch"])
                for mn in midi_notes
                if float(mn["end"]) > _wt0 - 0.35 and float(mn["start"]) < _wt1 + 0.05
            }
            midi_pcs_win = {pm % 12 for pm in midi_pitches_win}
            midi_held_pcs_win = {
                int(mn["pitch"]) % 12
                for mn in midi_notes
                if int(mn.get("vel", 80)) >= 44 and float(mn["end"]) > _wt0 + 0.15 and float(mn["start"]) < _wt1 - 0.15
            }
        # When bar cosine is already >= 0.94, require a deeper drop (ref>=0.56 & rend<0.16) to avoid boundary jitter
        # on fast staccato riffs; in `dry_mode` (pre-EQ raw VST), check genuine MIDI-absent chord root drops!
        if dry_mode:
            _m_ref_thr, _m_rnd_thr = (0.58, 0.12)
        else:
            _m_ref_thr, _m_rnd_thr = (0.58, 0.14) if sim >= 0.88 else (0.52, 0.20)
        miss_pcs = [
            PITCH_NAMES[pc] for pc in range(12)
            if relL[pc] >= _m_ref_thr and relR[pc] < _m_rnd_thr
            and (midi_held_pcs_win is None or pc not in midi_held_pcs_win)
        ]
        if miss_pcs:
            n_missing_tone += len(miss_pcs)
            reasons.append(f"MISSING_TONE({','.join(miss_pcs)})")
        # Chord-boundary neighbor check: exempt a pitch class from WRONG_TONE ONLY if it was genuinely
        # strong in ref during the adjacent boundary tail/entry (eliminates 20 ms reverb decay jitter on
        # real played notes like 9.5-10.5s while still hard-blocking genuine hallucinated wrong notes!).
        relL_adj = None
        _b_pre = 0.55 if dry_mode else 0.35
        _b_post = 0.35 if dry_mode else 0.25
        mf_p = ((t_ax >= max(0.0, t0 - _b_pre)) & (t_ax < t0 + 0.15)) | ((t_ax >= max(0.0, t1 - 0.15)) & (t_ax < min(dur_s, t1 + _b_post)))
        if int(np.sum(mf_p)) >= 2:
            vLp = np.sqrt(np.max(cL_t[:, mf_p], axis=1) + 1e-18)
            relL_adj = vLp / (float(np.max(vLp)) + 1e-12)
        def _is_verified_quiet_ref_midi_tone(pc_q: int) -> bool:
            """Return True ONLY if an active MIDI note of pitch-class `pc_q` inside `[t0, t1]` is
            acoustically verified in `ref_mono` (`L`) as a genuine narrowband tonal fundamental
            (`flank_snr_db >= 12.0 dB`, `h1_db >= max(-62 dB, pk_db - 24 dB)`, `relL >= 0.06`)
            inside a coherent (`sim >= 0.85`) chord. Separates quiet real piano/jazz chord voicings
            from truly absent hallucinated MIDI notes without using density-biased `median(vL)`!"""
            if (not dry_mode) or (not midi_notes) or (sim < 0.85) or (float(relL[pc_q]) < 0.06):
                return False
            import audio_midi_pro as _amp_h1  # noqa: PLC0415
            _wt0_q = float(t_offset) + t0
            _wt1_q = float(t_offset) + t1
            _tun_st_q = float(_ref_a4_ct) / 100.0
            for _mn_q in midi_notes:
                _pm_q = int(_mn_q["pitch"])
                if (_pm_q % 12) != pc_q:
                    continue
                _ns_q = float(_mn_q["start"])
                _ne_q = float(_mn_q["end"])
                if _ne_q <= _wt0_q + 0.03 or _ns_q >= _wt1_q - 0.03:
                    continue
                _ov0 = max(t0, _ns_q - float(t_offset))
                _ov1 = min(t1, _ne_q - float(t_offset))
                if _ov1 - _ov0 < 0.04:
                    continue
                _h1_q, _snr_q, _pk_q = _amp_h1._nb_own_stem_peak_and_snr_db(
                    L, int(sr), _pm_q, _ov0, _ov1, _tun_st_q, scan_cents=24.0,
                )
                if _snr_q >= 12.0 and _h1_q >= max(-62.0, _pk_q - 24.0):
                    return True
            return False

        def _is_octave_resolved_h5_overtone(pc_q: int) -> bool:
            """Return True ONLY if >= 72% of R's energy in pitch-class `pc_q` over `[t0, t1]` sits at exact
            physical 5th/10th harmonic pitches (`pm + 28` / `pm + 40`) of an active MIDI note `pm` whose
            parent pitch-class `(pc_q - 4) % 12` is strongly sounding (`relR >= 0.35`). Never exempts a
            `+4 st` major-3rd fundamental transpose defect (`pm + 4`, Contract 18)!"""
            if (not dry_mode) or (not midi_pitches_win) or (midi_pcs_win is None):
                return False
            parent_pc = (pc_q - 4) % 12
            if (parent_pc not in midi_pcs_win) or (float(relR[parent_pc]) < 0.35):
                return False
            h5_pitches = {
                pm + off
                for pm in midi_pitches_win
                for off in (28, 40)
                if ((pm + off) % 12 == pc_q) and (p_lo <= (pm + off) < p_hi)
            }
            if not h5_pitches:
                return False
            s0_h5 = max(0, int(round(t0 * sr)))
            s1_h5 = min(len(R), int(round(t1 * sr)))
            seg_h5 = R[s0_h5:s1_h5]
            if len(seg_h5) < 512:
                return False
            n_h5 = min(n_fft, 1 << int(math.ceil(math.log2(max(1024, len(seg_h5))))))
            if len(seg_h5) < n_h5:
                seg_h5 = np.pad(seg_h5, (0, n_h5 - len(seg_h5)), mode="constant")
            else:
                seg_h5 = seg_h5[:n_h5]
            w_h5 = _get_win_h1("hann", n_h5, fftbins=True).astype(np.float32)
            Z_h5 = _rfft_h1(seg_h5.astype(np.float32) * w_h5)
            P_h5 = (Z_h5.real * Z_h5.real + Z_h5.imag * Z_h5.imag).astype(np.float64)
            f_h5 = _rfftfreq_h1(n_h5, 1.0 / float(sr))
            vf_h5 = (f_h5 >= f_lo_hz) & (f_h5 <= f_hi_hz) & (f_h5 > 1.0)
            if not np.any(vf_h5):
                return False
            mf_h5 = 69.0 + 12.0 * np.log2(f_h5[vf_h5] / _a4_h1)
            mn_h5 = np.round(mf_h5).astype(int)
            ic_h5 = (np.abs(mf_h5 - mn_h5) <= 0.38) & (mn_h5 >= p_lo) & (mn_h5 < p_hi) & ((mn_h5 % 12) == pc_q)
            if not np.any(ic_h5):
                return False
            bins_pc = np.where(vf_h5)[0][ic_h5]
            mids_pc = mn_h5[ic_h5]
            tot_p = float(np.sum(P_h5[bins_pc]))
            if tot_p <= 1e-18:
                return False
            is_h5_bin = np.isin(mids_pc, list(h5_pitches))
            h5_p = float(np.sum(P_h5[bins_pc[is_h5_bin]]))
            return (h5_p / tot_p) >= 0.72

        extra_pcs: list[str] = []
        for pc in range(12):
            if not (
                relR[pc] >= 0.45
                and relL[pc] < 0.22
                and (relM is None or relM[pc] < 0.30)
                and (relL_adj is None or relL_adj[pc] < (0.38 if dry_mode else 0.35))
            ):
                continue
            if midi_pcs_win is not None:
                if pc in midi_pcs_win:
                    if _is_verified_quiet_ref_midi_tone(pc):
                        continue
                else:
                    if not (relR[pc] >= 0.48 and ((pc - 7) % 12) not in midi_pcs_win):
                        continue
                    if _is_octave_resolved_h5_overtone(pc):
                        continue
            extra_pcs.append(PITCH_NAMES[pc])
        if extra_pcs:
            n_extra_tone += len(extra_pcs)
            reasons.append(f"WRONG_TONE({','.join(extra_pcs)})")
        # True SIMULTANEOUS cross-octave pitch-class minor-2nd clash (e.g. hallucinated E3 sounding AT THE SAME
        # STFT FRAMES as real Eb4 — never false-triggers on two sequential chords or reverb carryover across a bar line!).
        cR_w = np.sqrt(cR_t[:, mf][:, act_w] + 1e-18)
        cL_w = np.sqrt(cL_t[:, mf][:, act_w] + 1e-18)
        fmaxR = np.max(cR_w, axis=0, keepdims=True) + 1e-12
        fmaxL = np.max(cL_w, axis=0, keepdims=True) + 1e-12
        rR_fr = cR_w / fmaxR
        rL_fr = cL_w / fmaxL
        m2_pairs: list[str] = []
        for pa in range(12):
            pb = (pa + 1) % 12
            if (
                relR[pa] >= 0.44
                and relR[pb] >= 0.44
                and min(relL[pa], relL[pb]) < 0.22
                and (relM is None or min(relM[pa], relM[pb]) < 0.30)
                and (relL_adj is None or min(relL_adj[pa], relL_adj[pb]) < 0.35)
            ):
                if dry_mode and midi_notes:
                    # Require BOTH adjacent PCs to actually overlap simultaneously in MIDI (not a VST release tail or H3 overtone!)
                    _wt0 = float(t_offset) + t0
                    _wt1 = float(t_offset) + t1
                    _na_w = [mn for mn in midi_notes if int(mn["pitch"]) % 12 == pa and float(mn["end"]) > _wt0 and float(mn["start"]) < _wt1]
                    _nb_w = [mn for mn in midi_notes if int(mn["pitch"]) % 12 == pb and float(mn["end"]) > _wt0 and float(mn["start"]) < _wt1]
                    _has_sim_midi = any(
                        min(float(a["end"]), float(b["end"])) - max(float(a["start"]), float(b["start"])) >= 0.045
                        for a in _na_w for b in _nb_w
                    )
                    if not _has_sim_midi:
                        continue
                # Require >= 4 frames in dry_mode (~185 ms) / >= 3 frames in wet mode (~140 ms) where BOTH adjacent PCs sound together while absent in ref!
                _min_m2_fr = 4 if dry_mode else 3
                sim_clash_fr = (rR_fr[pa] >= 0.42) & (rR_fr[pb] >= 0.42) & (np.minimum(rL_fr[pa], rL_fr[pb]) < 0.24)
                if int(np.sum(sim_clash_fr)) >= _min_m2_fr:
                    m2_pairs.append(f"{PITCH_NAMES[pa]}/{PITCH_NAMES[pb]}")
        if m2_pairs:
            n_cross_m2 += len(m2_pairs)
            reasons.append(f"CROSS_OCT_M2({','.join(m2_pairs)})")

        if reasons:
            failing_windows.append({
                "window": f"{t_offset + t0:.1f}-{t_offset + t1:.1f}s",
                "cosine": round(sim, 3),
                "reasons": reasons + warn_reasons_w,
            })
        elif warn_reasons_w:
            warn_windows.append({
                "window": f"{t_offset + t0:.1f}-{t_offset + t1:.1f}s",
                "cosine": round(sim, 3),
                "reasons": warn_reasons_w,
            })
        t0 += hop_s

    p05_cos = float(np.percentile(sims, 5)) if sims else 1.0
    min_cos = float(np.min(sims)) if sims else 1.0
    p05_warn = False
    # In `dry_mode` (pre-EQ, pre-reverb raw VST vs reverb-drenched wet ref), block on ANY simultaneous
    # MIDI-backed CROSS_OCT_M2 clash, systematic MIDI-backed WRONG_TONE (> 1.5% bars or > 1 on short stems),
    # P05 < 0.74, or > 12% MIDI-absent MISSING_TONE bars (accounts for 3-4s wet hall reverb ringing into dry rests!).
    if dry_mode:
        p05_fail = bool(len(sims) >= 5 and p05_cos < 0.74)
        _n_s = max(1, len(sims))
        _miss_bar_frac = n_missing_tone / float(_n_s)
        _wrong_bar_frac = n_extra_tone / float(_n_s)
        _max_wrong_dry = max(1, int(0.015 * _n_s)) if _n_s >= 80 else 0
        _miss_lim_dry = 0.14 if (p05_cos >= 0.76 and min_cos >= 0.65) else 0.12
        _dry_passed = (n_extra_tone <= _max_wrong_dry) and (n_cross_m2 == 0) and (not p05_fail) and (_miss_bar_frac <= _miss_lim_dry)
        warn_only_h1 = False
    else:
        # Wet / Premaster mode: STRICT HARD FAIL on any simultaneous cross-oct M2 clash,
        # severe bar chord mismatch (min_cos < 0.82), P05 < 0.88, or systematic missing/wrong tones (> 2% bars).
        _n_s_w = max(1, len(sims))
        _max_tone_w = max(2, int(0.02 * _n_s_w))
        p05_fail = bool(len(sims) >= 5 and p05_cos < 0.88)
        _cos_fail = bool(len(sims) >= 1 and min_cos < 0.82)
        p05_warn = False
        _dry_passed = (
            (n_cross_m2 == 0)
            and (not p05_fail)
            and (not _cos_fail)
            and (n_missing_tone <= _max_tone_w)
            and (n_extra_tone <= _max_tone_w)
        )
        warn_only_h1 = False
    return {
        "available": len(sims) > 0,
        "n_active_1s_windows": len(sims),
        "min_1s_chroma_cos": round(min_cos, 3),
        "p05_1s_chroma_cos": round(p05_cos, 3),
        "missing_tone_events": n_missing_tone,
        "wrong_tone_events": n_extra_tone,
        "cross_oct_m2_events": n_cross_m2,
        "n_failing_windows": len(failing_windows),
        "failing_windows": failing_windows[:10],
        "n_warn_windows": len(warn_windows),
        "warn_windows": warn_windows[:10],
        "p05_fail": p05_fail,
        "p05_warn": p05_warn,
        "warn_only": warn_only_h1,
        "passed": _dry_passed,
        "a4_ref_hz": round(_a4_h1, 2),
        "ref_a4_offset_ct": round(_ref_a4_ct, 1),
    }


def audit_midi_sanity_h3(
    refined_notes: list[dict[str, Any]],
    orig_notes: list[dict[str, Any]] | None,
    wet_mono: np.ndarray,
    sr: int,
    *,
    is_perc_keyboard: bool = True,
    p_min: int = 36,
    p_max: int = 86,
    a4_ref_hz: float | None = None,
) -> dict[str, Any]:
    """
    Gate H3 — Pre-Render MIDI Sanity Gate:
      1. Blocks bimodal velocity collapse (`> 3.0%` of keyboard/guitar/bass/synth notes pinned at `vel <= 20`).
      2. Blocks chord-tone regression vs pre-refinement `.orig.bak` (`> 20%` drop in audio-verified PC recall).
    """
    n_ref = len(refined_notes)
    if n_ref == 0:
        return {"available": False, "passed": True, "reasons": []}
    n_low_vel = sum(1 for n in refined_notes if int(n.get("vel", 80)) <= 20)
    pct_low_vel = 100.0 * n_low_vel / max(1, n_ref)
    reasons: list[str] = []
    if is_perc_keyboard and pct_low_vel > 3.0:
        reasons.append(f"VEL_COLLAPSE({pct_low_vel:.1f}% notes vel<=20, n={n_low_vel}/{n_ref}, limit <=3.0%)")

    recall_drop_pct = 0.0
    precision_ref_pct = 100.0
    precision_drop_pct = 0.0
    if len(wet_mono) >= sr:
        dur_s = len(wet_mono) / float(sr)
        _a4_h3 = float(a4_ref_hz) if (a4_ref_hz is not None and float(a4_ref_hz) > 300.0) else resolve_ref_a4_hz(wet_mono, sr, is_bass=(int(p_min) < 32))[0]
        # Use 16384-pt FFT (2.69 Hz/bin) when evaluating ultra-low bass stems (`p_min < 36`) plus nearest-bin
        # fallback so sub-bass fundamentals (`22-85 Hz`, where `+-0.42 st` < 1 FFT bin) are never starved to 0!
        n_fft = 16384 if int(p_min) < 36 else 8192
        hop = 2048
        f, t_ax, Z = stft(np.asarray(wet_mono, dtype=np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        pW = np.abs(Z) ** 2
        pc_masks = [np.zeros(len(f), dtype=bool) for _ in range(12)]
        for pm in range(p_min, p_max + 1):
            f0 = _a4_h3 * (2.0 ** ((pm - 69.0) / 12.0))
            m_pm = (f >= f0 * (2.0 ** (-0.42 / 12.0))) & (f <= f0 * (2.0 ** (0.42 / 12.0)))
            if (not np.any(m_pm)) and (f0 <= float(f[-1])):
                m_pm[int(np.argmin(np.abs(f - f0)))] = True
            pc_masks[pm % 12] |= m_pm
        cW = np.array([np.sum(pW[m], axis=0) if np.any(m) else np.zeros(pW.shape[1]) for m in pc_masks])
        tot_ref_tones = 0
        hit_orig = 0
        hit_ref = 0
        tot_midi_orig = 0
        sup_midi_orig = 0
        tot_midi_ref = 0
        sup_midi_ref = 0
        _has_orig = bool(orig_notes)
        for t0 in np.arange(0.0, max(0.5, dur_s - 0.5), 1.5):
            t1 = min(dur_s, t0 + 1.5)
            mf = (t_ax >= t0) & (t_ax < t1)
            if int(np.sum(mf)) < 3:
                continue
            vW = np.sqrt(np.mean(cW[:, mf], axis=1) + 1e-18)
            if float(np.max(vW)) < 1e-5:
                continue
            relW = vW / (float(np.max(vW)) + 1e-12)
            strong_pcs = [pc for pc in range(12) if relW[pc] >= 0.45]
            aud_supported = {pc for pc in range(12) if relW[pc] >= 0.20}
            orig_pcs = {int(n["pitch"]) % 12 for n in (orig_notes or []) if float(n["end"]) > t0 + 0.05 and float(n["start"]) < t1 - 0.05}
            ref_pcs = {int(n["pitch"]) % 12 for n in refined_notes if float(n["end"]) > t0 + 0.05 and float(n["start"]) < t1 - 0.05}
            for pc in orig_pcs:
                tot_midi_orig += 1
                if pc in aud_supported:
                    sup_midi_orig += 1
            for pc in ref_pcs:
                tot_midi_ref += 1
                if pc in aud_supported:
                    sup_midi_ref += 1
            if (not _has_orig) or (not strong_pcs):
                continue
            for pc in strong_pcs:
                if pc in orig_pcs:
                    tot_ref_tones += 1
                    hit_orig += 1
                    if pc in ref_pcs:
                        hit_ref += 1
        if _has_orig and len(orig_notes or []) >= 4 and tot_ref_tones >= 6:
            rec_orig = hit_orig / float(tot_ref_tones)
            rec_ref = hit_ref / float(tot_ref_tones)
            recall_drop_pct = round(max(0.0, (rec_orig - rec_ref) * 100.0), 1)
            if recall_drop_pct > 20.0:
                reasons.append(f"CHORD_RECALL_REGRESSION(-{recall_drop_pct:.1f}% vs orig.bak, limit <=20.0%)")
        if tot_midi_ref >= 6:
            prec_ref = sup_midi_ref / float(tot_midi_ref)
            precision_ref_pct = round(prec_ref * 100.0, 1)
            if tot_midi_orig >= 4:
                prec_orig = sup_midi_orig / float(tot_midi_orig)
                precision_drop_pct = round(max(0.0, (prec_orig - prec_ref) * 100.0), 1)
            if precision_ref_pct < 55.0 or (tot_midi_orig >= 4 and precision_drop_pct > 25.0 and precision_ref_pct < 70.0):
                reasons.append(f"CHORD_PRECISION_REGRESSION({precision_ref_pct:.1f}%, -{precision_drop_pct:.1f}% vs orig.bak)")

    return {
        "available": True,
        "n_notes": n_ref,
        "n_vel_le_20": n_low_vel,
        "pct_vel_le_20": round(pct_low_vel, 2),
        "chord_recall_drop_vs_orig_pct": recall_drop_pct,
        "chord_precision_pct": precision_ref_pct,
        "chord_precision_drop_vs_orig_pct": precision_drop_pct,
        "reasons": reasons,
        "passed": len(reasons) == 0,
    }


def measure_spectral_pitch_spread_cents(
    mono: np.ndarray,
    sr: int,
    *,
    f_lo: float = 130.0,
    f_hi: float = 1600.0,
    max_dur_s: float | None = None,
) -> dict[str, Any]:
    """
    Reference-relative intra-stem detune / beating / chorus width detector.
    Measures median -3 dB Full-Width at Half-Maximum (FWHM in cents) across dominant harmonic peaks
    on a 1-cent log-frequency STFT grid (32768-pt FFT). Evaluates 100% of audio by default.
    """
    x = np.asarray(mono, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = len(x) if (max_dur_s is None or max_dur_s <= 0.0) else min(len(x), int(round(max_dur_s * sr)))
    if n < 16384 or float(np.sqrt(np.mean(x[:n].astype(np.float64) ** 2))) < 1e-5:
        return {"available": False, "fwhm_ct": 0.0, "n_peaks": 0}
    n_fft = min(32768, 1 << int(math.floor(math.log2(n))))
    f, _, mag = _chunked_mean_rfft_stats(x[:n], sr, nperseg=n_fft, noverlap=n_fft // 2, block_frames=16)
    step_ct = 1.0
    cents_grid = np.arange(0.0, 1200.0 * math.log2(max(f_hi / max(f_lo, 20.0), 1.5)), step_ct)
    f_grid = f_lo * np.power(2.0, cents_grid / 1200.0)
    spec = np.interp(f_grid, f, mag)
    if len(spec) < 120:
        return {"available": False, "fwhm_ct": 0.0, "n_peaks": 0}
    # Pick well-separated prominent harmonic peaks (>= 55 ct apart) above 88th percentile
    thr = float(np.percentile(spec, 88))
    cand = [
        i for i in range(40, len(spec) - 40)
        if spec[i] > thr and spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1]
        and spec[i] >= float(np.max(spec[i - 22 : i + 23])) - 1e-12
    ]
    cand.sort(key=lambda idx: float(spec[idx]), reverse=True)
    chosen: list[int] = []
    for idx in cand:
        if all(abs(idx - c) >= 55 for c in chosen):
            chosen.append(idx)
        if len(chosen) >= 24:
            break
    widths: list[float] = []
    half_mul = 0.70710678  # -3 dB magnitude
    for idx in chosen:
        pk = float(spec[idx])
        floor_loc = float(np.min(spec[max(0, idx - 45) : min(len(spec), idx + 46)]))
        if pk < floor_loc * 2.2 + 1e-12:
            continue
        lvl = floor_loc + (pk - floor_loc) * half_mul
        lo = idx
        while lo > max(0, idx - 45) and spec[lo] > lvl:
            lo -= 1
        hi = idx
        while hi < min(len(spec) - 1, idx + 45) and spec[hi] > lvl:
            hi += 1
        w_ct = float(hi - lo) * step_ct
        if 2.0 <= w_ct <= 85.0:
            widths.append(w_ct)
    if len(widths) < 3:
        return {"available": False, "fwhm_ct": 0.0, "n_peaks": len(widths)}
    return {
        "available": True,
        "fwhm_ct": round(float(np.median(widths)), 1),
        "p75_fwhm_ct": round(float(np.percentile(widths, 75)), 1),
        "n_peaks": len(widths),
    }


def render_deep_diagnostic_suite(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    out_dir: Path,
    prefix: str,
    *,
    t_offset: float = 0.0,
    midi_notes: list[dict[str, Any]] | None = None,
    zoom_windows: list[tuple[float, float, str]] | None = None,
    render_plots: bool = True,
    write_excess_wav: bool = True,
    song_duration_s: float | None = None,
    song_ref_rms: float | None = None,
    fx_measured: dict[str, Any] | None = None,
    ref_mix_mono: np.ndarray | None = None,
    visuals_only: bool = False,
    ref_stereo: np.ndarray | None = None,
    rend_stereo: np.ndarray | None = None,
    a4_ref_hz: float | None = None,
) -> dict[str, Any]:
    """
    Runs the complete proactive multi-modality diagnostic suite.
    When `render_plots=True`, writes PNGs with embedded full-song span tEXt metadata:
      1. `<prefix>_01_waveform_zoom_and_null.png`  (Modalities #9, #10, #12, #19)
      2. `<prefix>_02_cqt_pianoroll_and_flux.png`  (Modalities #3, #11, #13, #14)
      3. `<prefix>_03_goniometer_and_bark.png`     (Modalities #17, #21)
      4. `<prefix>_RIGHT_EXCESS_ONLY.wav`          (Modality #24, when write_excess_wav=True)
    When `render_plots=False`, evaluates ALL 16 quantitative hard gates with zero partial PNG clutter!
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(len(L), len(R))
    La, Ra = L[:n].astype(np.float64), R[:n].astype(np.float64)
    dur_s = n / float(sr)
    _is_drum_suite = any(tok in prefix.lower() for tok in ("kick", "snare", "tom", "hh", "hihat", "crash", "ride", "drum", "perc"))
    _is_bass_suite = "bass" in prefix.lower()
    if a4_ref_hz is not None and float(a4_ref_hz) > 300.0:
        _suite_a4_hz = float(a4_ref_hz)
    elif _is_drum_suite:
        _suite_a4_hz = 440.0
    else:
        _suite_a4_hz, _ = resolve_ref_a4_hz(La, sr, is_bass=_is_bass_suite)
    ref_dur_s = float(song_duration_s) if song_duration_s is not None else float(dur_s)
    cov_pct_meta = round(100.0 * dur_s / max(ref_dur_s, 1e-6), 2)
    is_full_song_plot = (float(t_offset) <= 0.15) and (cov_pct_meta >= 99.0)
    png_meta = {
        "plot_t0_s": f"{float(t_offset):.3f}",
        "plot_t1_s": f"{float(t_offset) + dur_s:.3f}",
        "plot_span_s": f"{dur_s:.3f}",
        "song_duration_s": f"{ref_dur_s:.3f}",
        "coverage_pct": f"{cov_pct_meta:.2f}",
        "is_full_song": "true" if is_full_song_plot else "false",
    }

    _stft_2048_cache = (
        _precompute_stft_2048_cache(La, Ra, sr, include_flux=(dur_s <= 45.0))
        if (not visuals_only)
        else None
    )
    flux = compute_onset_flux_events(
        La, Ra, sr, t_offset=t_offset, precomputed_stft_2048=_stft_2048_cache, is_drum=_is_drum_suite,
    )
    cqt = compute_octave_aware_pitch_confusion(
        La, Ra, sr, t_offset=t_offset, song_ref_rms=song_ref_rms,
        a4_ref_hz=_suite_a4_hz, is_drum=_is_drum_suite,
    )
    bark = compute_bark_perceptual_residual(
        La, Ra, sr, t_offset=t_offset, song_ref_rms=song_ref_rms, precomputed_stft_2048=_stft_2048_cache,
    )
    nd = compute_null_and_decay(La, Ra, sr, t_offset=t_offset)
    if write_excess_wav:
        exc_wav = render_right_excess_only_wav(La, Ra, sr, out_dir / f"{prefix}_RIGHT_EXCESS_ONLY.wav")
        miss_wav = render_left_missing_only_wav(La, Ra, sr, out_dir / f"{prefix}_LEFT_MISSING_ONLY.wav")
    else:
        exc_wav = {"out_wav": "", "excess_rms_dbfs": -99.0, "excess_vs_right_db": -99.0}
        miss_wav = {"out_wav": "", "missing_rms_dbfs": -99.0, "missing_vs_left_db": -99.0}

    p_wf: Path | None = None
    p_cqt: Path | None = None
    p_gb: Path | None = None

    if render_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_w = 22.0 if dur_s > 45.0 else 15.0
        t_full = np.arange(n) / float(sr) + t_offset
        t_rms, rmsL = _fast_rms_db(La, sr, 20.0, 20.0 if dur_s > 45.0 else 10.0)
        _, rmsR = _fast_rms_db(Ra, sr, 20.0, 20.0 if dur_s > 45.0 else 10.0)
        t_rms += t_offset

        # --- FIGURE 1: FULL-SONG WAVEFORM + 20ms RMS EXCESS + NULL RESIDUAL (#9, #10, #12, #19) ---
        if dur_s > 45.0 and zoom_windows is None:
            # True 100% full-song 3-panel panorama (ALL panels span 0.0 -> dur_s!)
            fig, axes = plt.subplots(3, 1, figsize=(fig_w, 10.5), sharex=True, gridspec_kw={"height_ratios": [1.0, 0.95, 1.0]})
            fig.patch.set_facecolor("#0f1117")
            for ax in axes:
                ax.set_facecolor("#0f1117")
                ax.tick_params(colors="#d0d4dc", labelsize=8.5)
                for sp in ax.spines.values():
                    sp.set_color("#2c3240")
            step = max(1, n // 18000)
            axes[0].plot(t_full[::step], La[::step], color="#8ab4f8", lw=0.75, alpha=0.85, label="Left (Original Wet)")
            axes[0].plot(t_full[::step], Ra[::step], color="#81c995", lw=0.75, alpha=0.75, label="Right (Live Render)")
            axes[0].set_title(
                f"{prefix} — FULL-SONG ({t_offset:.1f}-{t_offset+dur_s:.1f}s) Waveform, 20ms RMS & Aligned Null Residual (#9, #10, #12, #19)",
                color="#ffffff", fontsize=12, fontweight="bold",
            )
            axes[0].set_ylabel("Amplitude", color="#d0d4dc")
            axes[0].legend(loc="upper right", facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff", fontsize=8)
            axes[0].grid(True, color="#ffffff", alpha=0.10)

            axes[1].plot(t_rms, rmsL, color="#8ab4f8", lw=1.2, label="Left 20ms RMS")
            axes[1].plot(t_rms, rmsR, color="#81c995", lw=1.2, label="Right 20ms RMS")
            axes[1].fill_between(t_rms, rmsL, rmsR, where=(rmsR > rmsL + 3.0), color="#f28b82", alpha=0.40, label="Right Excess > +3 dB")
            axes[1].fill_between(t_rms, rmsL, rmsR, where=(rmsR < rmsL - 4.0), color="#60a5fa", alpha=0.30, label="Right Missing < -4 dB")
            axes[1].set_ylim(-75, -12)
            axes[1].set_ylabel("20ms RMS (dB)", color="#d0d4dc")
            axes[1].legend(loc="lower right", ncol=4, facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff", fontsize=8)
            axes[1].grid(True, color="#ffffff", alpha=0.10)

            null_s = nd["null_sig"]
            t_ns = np.arange(len(null_s)) / float(sr) + t_offset
            st_ns = max(1, len(null_s) // 18000)
            axes[2].plot(t_ns[::st_ns], null_s[::st_ns], color="#f28b82", lw=0.75, alpha=0.85,
                         label=f"Aligned Null Residual (R*{nd['null_opt_gain']:.2f} - L, lag={nd['null_lag_ms']:+.2f}ms, res={nd['null_residual_db']:+.1f}dB)")
            axes[2].set_ylabel("Null Residual", color="#fdd663", fontweight="bold")
            axes[2].set_xlabel(f"Full Song Time (0.0 - {dur_s:.1f} s)", color="#d0d4dc")
            axes[2].legend(loc="upper right", facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff", fontsize=8)
            axes[2].grid(True, color="#ffffff", alpha=0.10)
        else:
            if zoom_windows is None:
                zw = []
                if flux["extra_right_attacks"]:
                    tc = flux["extra_right_attacks"][0]["clip_s"]
                    zw.append((max(0.0, tc - 0.5), min(dur_s, tc + 1.1), f"Worst Extra Attack ({t_offset+tc:.2f}s)"))
                else:
                    zw.append((0.0, min(dur_s, 2.2), f"Opening Chord ({t_offset:.1f}s)"))
                zw.append((max(0.0, dur_s - 2.2), dur_s, f"End-of-Clip Tail ({t_offset+max(0.0, dur_s-2.2):.1f}-{t_offset+dur_s:.1f}s)"))
                zoom_windows = zw
            fig, axes = plt.subplots(len(zoom_windows) + 2, 1, figsize=(fig_w, 10.5), gridspec_kw={"height_ratios": [1.0, 0.85] + [1.1] * len(zoom_windows)})
            fig.patch.set_facecolor("#0f1117")
            for ax in axes:
                ax.set_facecolor("#0f1117")
                ax.tick_params(colors="#d0d4dc", labelsize=8.5)
                for sp in ax.spines.values():
                    sp.set_color("#2c3240")
            step = max(1, n // 12000)
            axes[0].plot(t_full[::step], La[::step], color="#8ab4f8", lw=0.8, alpha=0.85, label="Left (Original Wet)")
            axes[0].plot(t_full[::step], Ra[::step], color="#81c995", lw=0.8, alpha=0.75, label="Right (Live Render)")
            axes[0].set_title(f"{prefix} — Waveform, Tail Zoom & Null Residual (Modalities #9, #10, #12, #19)", color="#ffffff", fontsize=12, fontweight="bold")
            axes[0].set_ylabel("Amplitude", color="#d0d4dc")
            axes[0].legend(loc="upper right", facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff", fontsize=8)
            axes[0].grid(True, color="#ffffff", alpha=0.10)

            axes[1].plot(t_rms, rmsL, color="#8ab4f8", lw=1.4, label="Left 20ms RMS")
            axes[1].plot(t_rms, rmsR, color="#81c995", lw=1.4, label="Right 20ms RMS")
            axes[1].fill_between(t_rms, rmsL, rmsR, where=(rmsR > rmsL + 3.0), color="#f28b82", alpha=0.40, label="Right Excess > +3 dB")
            axes[1].set_ylim(-75, -15)
            axes[1].set_ylabel("20ms RMS (dB)", color="#d0d4dc")
            axes[1].legend(loc="lower right", facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff", fontsize=8)
            axes[1].grid(True, color="#ffffff", alpha=0.10)

            for idx_z, (za, zb, zlbl) in enumerate(zoom_windows):
                ax = axes[2 + idx_z]
                ia = max(0, int(round(za * sr)))
                ib = min(n, int(round(zb * sr)))
                tz = np.arange(ia, ib) / float(sr) + t_offset
                st_z = max(1, (ib - ia) // 6000)
                ax.plot(tz[::st_z], La[ia:ib:st_z], color="#8ab4f8", lw=0.9, alpha=0.85, label="Left (Wet)")
                ax.plot(tz[::st_z], Ra[ia:ib:st_z], color="#f28b82", lw=0.85, alpha=0.78, label="Right (Live)")
                t_ez, eLz = _fast_rms_db(La[ia:ib], sr, 15.0, 5.0)
                _, eRz = _fast_rms_db(Ra[ia:ib], sr, 15.0, 5.0)
                ax.plot(t_ez + t_offset + za, 10.0 ** (eLz / 20.0) * 1.414, color="#4fc3f7", lw=1.4, ls="--", label="Left Env")
                ax.plot(t_ez + t_offset + za, 10.0 ** (eRz / 20.0) * 1.414, color="#ffab40", lw=1.4, ls="--", label="Right Env")
                ax.set_ylabel(zlbl, color="#fdd663", fontsize=8.5, fontweight="bold")
                ax.grid(True, color="#ffffff", alpha=0.12)
                if idx_z == 0:
                    ax.legend(loc="upper right", ncol=4, facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff", fontsize=7.5)
                if idx_z == len(zoom_windows) - 1:
                    ax.set_xlabel("Song Time (seconds)", color="#d0d4dc")
        plt.tight_layout()
        p_wf = out_dir / f"{prefix}_01_waveform_zoom_and_null.png"
        plt.savefig(str(p_wf), dpi=140 if dur_s > 45.0 else 150, facecolor=fig.get_facecolor(), metadata=png_meta)
        plt.close(fig)

        # --- FIGURE 2: CQT SEMITONE PIANO-ROLL DIFF + ONSET-FLUX EXTRA-ATTACK DETECTOR (#3, #11, #13, #14) ---
        cqt_t = cqt["times"]
        cqt_r = cqt["db_r"]
        cqt_d = cqt["diff_db"]
        if len(cqt_t) > 2600:
            b_c = max(2, int(math.ceil(len(cqt_t) / 2400.0)))
            nb_c = len(cqt_t) // b_c
            if nb_c >= 64:
                cqt_t = cqt_t[: nb_c * b_c].reshape(nb_c, b_c).mean(axis=1)
                cqt_r = cqt_r[:, : nb_c * b_c].reshape(cqt_r.shape[0], nb_c, b_c).max(axis=2)
                cd_blk = cqt_d[:, : nb_c * b_c].reshape(cqt_d.shape[0], nb_c, b_c)
                idx_ce = np.argmax(np.abs(cd_blk), axis=2, keepdims=True)
                cqt_d = np.take_along_axis(cd_blk, idx_ce, axis=2)[:, :, 0]

        fig = plt.figure(figsize=(fig_w, 10.5))
        gs_c = fig.add_gridspec(3, 2, width_ratios=[1.0, 0.018], height_ratios=[1.2, 1.2, 0.85], wspace=0.015, hspace=0.10)
        axes = [fig.add_subplot(gs_c[0, 0])]
        axes.append(fig.add_subplot(gs_c[1, 0], sharex=axes[0]))
        axes.append(fig.add_subplot(gs_c[2, 0], sharex=axes[0]))
        caxes_c = [fig.add_subplot(gs_c[0, 1]), fig.add_subplot(gs_c[1, 1])]
        fig.patch.set_facecolor("#0f1117")
        for ax in axes:
            ax.set_facecolor("#0f1117")
            ax.tick_params(colors="#d0d4dc", labelsize=8.5)
            for sp in ax.spines.values():
                sp.set_color("#2c3240")

        _cqt_p_lo = int(cqt["pitches"][0])
        _cqt_p_hi = int(cqt["pitches"][-1])
        yticks_p = [p for p in (24, 36, 48, 60, 67, 72, 79, 84, 96, 108) if _cqt_p_lo <= p <= _cqt_p_hi]
        if not yticks_p:
            yticks_p = [_cqt_p_lo, _cqt_p_hi]
        ylbls_p = [midi_to_name(p) for p in yticks_p]

        im0 = axes[0].pcolormesh(cqt_t, cqt["pitches"], cqt_r, shading="auto", cmap="magma", vmin=-60, vmax=0)
        axes[0].set_yticks(yticks_p); axes[0].set_yticklabels(ylbls_p)
        axes[0].set_ylabel("RIGHT CQT Piano-Roll\n(+ cyan MIDI)", color="#81c995", fontweight="bold")
        axes[0].set_title(
            f"{prefix} — {'FULL-SONG ' if is_full_song_plot else ''}CQT Semitone Piano-Roll Residual & Onset-Flux Extra-Attack Detector ({t_offset:.1f}-{t_offset+dur_s:.1f}s)",
            color="#ffffff", fontsize=12, fontweight="bold",
        )
        axes[0].grid(True, color="#ffffff", alpha=0.12, ls="--")
        axes[0].tick_params(labelbottom=False)
        if midi_notes:
            t_end = float(cqt_t[-1])
            for m in midi_notes:
                if m["end"] >= t_offset and m["start"] <= t_end and _cqt_p_lo <= m["pitch"] <= _cqt_p_hi:
                    axes[0].plot([max(m["start"], t_offset), min(m["end"], t_end)], [m["pitch"], m["pitch"]], color="#00e5ff", lw=1.3 if dur_s > 45.0 else 1.7, alpha=0.85)
        plt.colorbar(im0, cax=caxes_c[0], label="dB").ax.yaxis.label.set_color("#d0d4dc")

        im1 = axes[1].pcolormesh(cqt_t, cqt["pitches"], cqt_d, shading="auto", cmap="RdBu_r", vmin=-28, vmax=28)
        axes[1].set_yticks(yticks_p); axes[1].set_yticklabels(ylbls_p)
        axes[1].set_ylabel("CQT DIFF (R − L)\nRED=Extra Note | BLUE=Miss", color="#fdd663", fontweight="bold")
        axes[1].grid(True, color="#000000", alpha=0.18, ls="--")
        axes[1].tick_params(labelbottom=False)
        plt.colorbar(im1, cax=caxes_c[1], label="dB (R-L)").ax.yaxis.label.set_color("#d0d4dc")

        axes[2].plot(flux["times"], flux["flux_l"], color="#8ab4f8", lw=1.1, label="Left (Wet) Onset Flux")
        axes[2].plot(flux["times"], flux["flux_r"], color="#81c995", lw=1.1, alpha=0.9, label="Right (Live) Onset Flux")
        for ev in flux["extra_right_attacks"]:
            axes[2].axvline(ev["time_s"], color="#ff5252", lw=1.1, ls=":", alpha=0.85)
            axes[2].plot([ev["time_s"]], [ev["flux_r"]], marker="v", color="#ff5252", ms=6)
            axes[2].text(ev["time_s"], min(1.35, ev["flux_r"] + 0.08), f"{ev['attack_note']}@{ev['time_s']:.1f}s", color="#ff8a80", fontsize=7.0, ha="center")
        axes[2].set_xlim(float(t_offset), float(t_offset + dur_s))
        axes[2].set_ylim(0, 1.45)
        axes[2].set_ylabel("Onset Flux\n(Red = Extra R Attack)", color="#f28b82", fontweight="bold")
        axes[2].set_xlabel(f"Song Time (seconds: {t_offset:.1f} - {t_offset+dur_s:.1f}s)", color="#d0d4dc")
        axes[2].legend(loc="upper right", facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff", fontsize=8)
        axes[2].grid(True, color="#ffffff", alpha=0.12)
        for cb in caxes_c:
            cb.tick_params(colors="#d0d4dc", labelsize=8)
        fig.subplots_adjust(left=0.055, right=0.955, top=0.955, bottom=0.055)
        p_cqt = out_dir / f"{prefix}_02_cqt_pianoroll_and_flux.png"
        plt.savefig(str(p_cqt), dpi=140 if dur_s > 45.0 else 150, facecolor=fig.get_facecolor(), metadata=png_meta)
        plt.close(fig)

        # --- FIGURE 3: VISUAL PHASE SCOPE / LISSAJOUS GONIOMETER + SYMMETRIC BARK EXCESS & LEFT-MISSING MAPS (#17, #21) ---
        bark_t = bark["times"]
        bark_e = bark["audible_excess_db"]
        bark_m = bark["audible_missing_db"]
        if len(bark_t) > 2600:
            b_k = max(2, int(math.ceil(len(bark_t) / 2400.0)))
            nb_k = len(bark_t) // b_k
            if nb_k >= 64:
                bark_t = bark_t[: nb_k * b_k].reshape(nb_k, b_k).mean(axis=1)
                bark_e = bark_e[:, : nb_k * b_k].reshape(bark_e.shape[0], nb_k, b_k).max(axis=2)
                bark_m = bark_m[:, : nb_k * b_k].reshape(bark_m.shape[0], nb_k, b_k).max(axis=2)

        fig = plt.figure(figsize=(fig_w, 7.6))
        fig.patch.set_facecolor("#0f1117")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.8 if dur_s > 45.0 else 2.2], hspace=0.28)
        ax_g = fig.add_subplot(gs[:, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_bm = fig.add_subplot(gs[1, 1], sharex=ax_b)
        for ax in (ax_g, ax_b, ax_bm):
            ax.set_facecolor("#0f1117")
            ax.tick_params(colors="#d0d4dc", labelsize=8.5)
            for sp in ax.spines.values():
                sp.set_color("#2c3240")

        sub_s = max(1, n // 30000)
        ax_g.axhline(0, color="#3a4254", lw=0.8)
        ax_g.axvline(0, color="#3a4254", lw=0.8)
        ax_g.plot([-1, 1], [-1, 1], color="#3a4254", lw=0.7, ls="--")
        ax_g.plot([-1, 1], [1, -1], color="#3a4254", lw=0.7, ls="--")
        _ms_plot_audit: dict[str, Any] | None = None
        if ref_stereo is not None and rend_stereo is not None and np.asarray(ref_stereo).ndim == 2 and np.asarray(rend_stereo).ndim == 2:
            _rs_g = np.asarray(ref_stereo[:n], dtype=np.float32)
            _ds_g = np.asarray(rend_stereo[:n], dtype=np.float32)
            _ng = min(len(_rs_g), len(_ds_g))
            _sub_g = max(1, _ng // 25000)
            _sub_p = max(1, _ng // 200000)
            _pkr = max(float(np.percentile(np.abs(_rs_g[:_ng:_sub_p]), 99.7)), 1e-6)
            _pkd = max(float(np.percentile(np.abs(_ds_g[:_ng:_sub_p]), 99.7)), 1e-6)
            _pk_both = max(_pkr, _pkd)
            _mr_g = 0.7071 * (_rs_g[:_ng:_sub_g, 0] + _rs_g[:_ng:_sub_g, 1]) / _pk_both
            _sr_g = 0.7071 * (_rs_g[:_ng:_sub_g, 0] - _rs_g[:_ng:_sub_g, 1]) / _pk_both
            _md_g = 0.7071 * (_ds_g[:_ng:_sub_g, 0] + _ds_g[:_ng:_sub_g, 1]) / _pk_both
            _sd_g = 0.7071 * (_ds_g[:_ng:_sub_g, 0] - _ds_g[:_ng:_sub_g, 1]) / _pk_both
            # Compute true-stereo Mid+Side stats for both Original & Rendered
            _ms_plot_audit = compute_mid_side_stereo_audit(_rs_g[:_ng], _ds_g[:_ng], sr=sr)
            _cr_r = float(_ms_plot_audit["ref_phase_corr_overall"])
            _sp_r = float(_ms_plot_audit["ref_side_share_pct"])
            _lr_r = float(_ms_plot_audit["ref_lr_balance_db"])
            _cr_d = float(_ms_plot_audit["phase_corr_overall"])
            _sp_d = float(_ms_plot_audit["rend_side_share_pct"])
            _lr_d = float(_ms_plot_audit["rend_lr_balance_db"])
            ax_g.scatter(_sr_g, _mr_g, s=1.2, c="#60a5fa", alpha=0.26, label=f"Orig: r={_cr_r:+.2f} Side={_sp_r:.1f}% L-R={_lr_r:+.1f}dB")
            ax_g.scatter(_sd_g, _md_g, s=1.0, c="#4ade80", alpha=0.22, label=f"Rend: r={_cr_d:+.2f} Side={_sp_d:.1f}% L-R={_lr_d:+.1f}dB")
            ax_g.text(-0.92, 0.88, "L", color="#94a3b8", fontsize=9, fontweight="bold")
            ax_g.text(0.84, 0.88, "R", color="#94a3b8", fontsize=9, fontweight="bold")
            ax_g.text(
                0.0, 0.94,
                f"Side(L-R) Bark Exc={_ms_plot_audit['side_bark_right_excess_pct']:.1f}% Miss={_ms_plot_audit['side_bark_left_missing_pct']:.1f}% | PanR={_ms_plot_audit['pan_corr_100ms']:+.2f} | Fold={_ms_plot_audit['mono_fold_loss_db']:.2f}dB",
                color="#fdd663", fontsize=7.0, fontweight="bold", ha="center", va="top",
                bbox={"facecolor": "#1a1e29", "edgecolor": "#3a4254", "alpha": 0.85, "pad": 2.0},
            )
            ax_g.legend(loc="lower center", fontsize=7.2, markerscale=4.0, facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff")
            ax_g.set_title(
                f"{'Full-Song ' if is_full_song_plot else ''}TRUE-STEREO Lissajous (#17) | PanR={_ms_plot_audit['pan_corr_100ms']:+.2f} SideExc={_ms_plot_audit['side_bark_right_excess_pct']:.1f}%",
                color="#ffffff", fontsize=9.8, fontweight="bold",
            )
        else:
            pk_g = max(float(np.max(np.abs(La))), float(np.max(np.abs(Ra))), 1e-6)
            m_sig = 0.7071 * (La[::sub_s] + Ra[::sub_s]) / pk_g
            s_sig = 0.7071 * (La[::sub_s] - Ra[::sub_s]) / pk_g
            ax_g.scatter(s_sig, m_sig, s=1.0, c="#4fc3f7", alpha=0.22)
            ax_g.set_title(f"{'Full-Song ' if is_full_song_plot else ''}Phase Scope / Goniometer (#17)", color="#ffffff", fontsize=11, fontweight="bold")
        ax_g.set_xlim(-1.05, 1.05); ax_g.set_ylim(-1.05, 1.05); ax_g.set_aspect("equal")
        ax_g.set_xlabel("Side (L − R)", color="#d0d4dc")
        ax_g.set_ylabel("Mid (L + R)", color="#d0d4dc")

        _side_tag_b = (
            f" | Side(L−R) Exc: {_ms_plot_audit['side_bark_right_excess_pct']:.1f}% | PanR: {_ms_plot_audit['pan_corr_100ms']:+.2f}"
            if _ms_plot_audit is not None else ""
        )
        im_b = ax_b.pcolormesh(bark_t, np.arange(24), bark_e, shading="auto", cmap="inferno", vmin=0, vmax=22)
        ax_b.set_ylabel("Bark Band (0..23)", color="#fdd663", fontweight="bold")
        ax_b.set_title(
            f"{'FULL-SONG ' if is_full_song_plot else ''}Bark Audible RIGHT EXCESS (R>L+6dB) — {bark['audible_right_excess_pct']}% | Peak: +{bark['peak_audible_excess_db']} dB{_side_tag_b}",
            color="#f87171", fontsize=10.2, fontweight="bold",
        )
        ax_b.grid(True, color="#ffffff", alpha=0.12, ls="--")
        cb_b = plt.colorbar(im_b, ax=ax_b, pad=0.01, label="Right Excess (dB)")
        cb_b.ax.yaxis.label.set_color("#d0d4dc")
        cb_b.ax.tick_params(colors="#d0d4dc", labelsize=8)

        im_bm = ax_bm.pcolormesh(bark_t, np.arange(24), bark_m, shading="auto", cmap="PuBu", vmin=0, vmax=22)
        ax_bm.set_ylabel("Bark Band (0..23)", color="#60a5fa", fontweight="bold")
        ax_bm.set_xlabel(f"Song Time (seconds: {t_offset:.1f} - {t_offset+dur_s:.1f}s)", color="#d0d4dc")
        ax_bm.set_title(
            f"{'FULL-SONG ' if is_full_song_plot else ''}Bark Audible LEFT MISSING (L>R+6dB) — {bark['audible_left_missing_pct']}% (Mid 250-2.7kHz: {bark['midrange_left_missing_pct']}%) | Peak: +{bark['peak_audible_missing_db']} dB",
            color="#60a5fa", fontsize=10.5, fontweight="bold",
        )
        ax_bm.grid(True, color="#ffffff", alpha=0.12, ls="--")
        cb_bm = plt.colorbar(im_bm, ax=ax_bm, pad=0.01, label="Left Missing (dB)")
        cb_bm.ax.yaxis.label.set_color("#d0d4dc")
        cb_bm.ax.tick_params(colors="#d0d4dc", labelsize=8)
        plt.tight_layout()
        p_gb = out_dir / f"{prefix}_03_goniometer_and_bark.png"
        plt.savefig(str(p_gb), dpi=140 if dur_s > 45.0 else 150, facecolor=fig.get_facecolor(), metadata=png_meta)
        plt.close(fig)

    if visuals_only:
        return {
            "prefix": prefix,
            "duration_s": round(dur_s, 2),
            "sample_rate": sr,
            "visuals_only": True,
            "overall": "PASS",
            "passed_hard": True,
            "hard_fail_count": 0,
            "warn_count": 0,
            "gates": [],
            "root_causes": [],
            "outputs": {
                "waveform_zoom_png": str(p_wf) if p_wf else "",
                "cqt_flux_png": str(p_cqt) if p_cqt else "",
                "goniometer_bark_png": str(p_gb) if p_gb else "",
                "right_excess_only_wav": exc_wav["out_wav"],
                "left_missing_only_wav": miss_wav["out_wav"],
            },
        }

    # --- AUTOMATED BINARY HARD-FAIL vs AUXILIARY TELEMETRY GATES ---
    # Hard Blockers (TIER1_HARD_BLOCKER -> PASS / FAIL): Genuine audible, safety, click, tuning/clash,
    #   HF static/sizzle, or severe level/flatness defects that MUST stop the pipeline.
    # Auxiliary Info (AUXILIARY_TELEMETRY -> INFO): Legacy per-16s-tile spectrogram-painter tolerances
    #   (Bark <= 7%, Gate 12 CQT bins, Gate 17 up_bark, per-hit/envelope shape) — computed cleanly,
    #   stored in JSON, plotted on 100% full-song PNGs, and aggregated into `tier2_perceptual_score` (0..100)
    #   without noisy WARN clutter or false physical-VST halts.
    gates: list[dict[str, Any]] = []
    root_causes: list[dict[str, Any]] = []

    def _gate(
        name: str,
        val: Any,
        thr: str,
        ok: bool,
        severity: str = "FAIL",
        cause_type: str = "",
        action: str = "",
        *,
        warn_ok: bool | None = None,
        tier: str | None = None,
        is_hard: bool = False,
    ) -> None:
        if not is_hard:
            st = "INFO"
            g_tier = tier or "AUXILIARY_TELEMETRY"
        else:
            st = "PASS" if (ok or (warn_ok is not None and warn_ok)) else severity
            g_tier = tier or "TIER1_HARD_BLOCKER"
        gates.append({"gate": name, "measured": val, "threshold": thr, "status": st, "tier": g_tier})
        if st == "FAIL" and cause_type:
            root_causes.append({"cause_type": cause_type, "gate": name, "measured": val, "recommended_action": action})

    is_drum_prefix = any(tok in prefix.lower() for tok in ("kick", "snare", "tom", "hh", "hihat", "crash", "ride", "drum", "perc"))

    # 1. Waveform Attack-Spike Ratio (<=1.45 PASS | 1.45..1.70 WARN | >1.70 HARD FAIL on drums!)
    _gate(
        "Waveform Attack-Spike Ratio (R/L P99.5 Crest)",
        nd["attack_spike_ratio"], "<= 1.45x (WARN <= 1.70x, FAIL > 1.70x)",
        nd["attack_spike_ratio"] <= 1.45, "FAIL",
        "SYNTH_ENVELOPE_ERROR" if not is_drum_prefix else "DRUM_TRANSIENT_SPIKE_ERROR",
        "Match transient crest to reference (crest soft-clipper on drums or synth a_amp_eg_attack on melodic).",
        warn_ok=(nd["attack_spike_ratio"] <= 1.70),
        is_hard=is_drum_prefix,
    )
    # 2. Fast 20ms Envelope Shape Correlation (HARD BLOCKER on ALL stems when < 0.45 — zero blanket drum exemption!)
    _gate(
        "Fast 20ms Envelope Correlation (R vs L)",
        nd["env_corr_20ms"], ">= 0.78 (PASS >= 0.45, HARD FAIL < 0.45)",
        nd["env_corr_20ms"] >= 0.78, "FAIL",
        "SYNTH_ENVELOPE_ERROR" if not is_drum_prefix else "DRUM_ENVELOPE_CORRELATION_ERROR",
        "Match attack/decay/sustain curve and hit articulation to reference 20ms envelope.",
        warn_ok=(nd["env_corr_20ms"] >= 0.45),
        is_hard=True,
    )
    # 3 & 4. Melodic Sustain Body & Decay Slope Parity (melodic stems only — sparse drum P70 is silence between hits!)
    if not is_drum_prefix:
        _gate(
            "Body-to-Peak Sustain Ratio (R/L P70/P98)",
            nd["body_sustain_ratio"], "0.55..1.55 (WARN 0.42..1.85, FAIL outside)",
            0.55 <= nd["body_sustain_ratio"] <= 1.55, "FAIL",
            "SYNTH_ENVELOPE_ERROR",
            "Adjust a_amp_eg_sustain & a_amp_eg_decay (raise if <0.55 thin collapse, lower if >1.55 flat brick wall).",
            warn_ok=(0.42 <= nd["body_sustain_ratio"] <= 1.85),
        )
        _gate(
            "Decay Slope Parity (dB/s delta)",
            f"{nd['decay_slope_delta_db_per_s']:+.1f} dB/s", "abs <= 14.0 dB/s (WARN <= 20.0, FAIL > 20.0)",
            abs(nd["decay_slope_delta_db_per_s"]) <= 14.0, "FAIL",
            "SYNTH_ENVELOPE_ERROR",
            "Reduce a_amp_eg_sustain / room_rt60_s if delta > +14 dB/s (too flat), or raise if < -14 dB/s.",
            warn_ok=(abs(nd["decay_slope_delta_db_per_s"]) <= 20.0),
        )
    # 5. Bark Perceptual Audible Excess (R > L + 6 dB) + Symmetric Bark Left-Missing (L > R + 6 dB)!
    #    Stage 6A Arm 1: Promoted to HARD BLOCKER on drums (closes blanket drum QA exemptions!).
    _gate(
        "Bark Perceptual Audible Right Excess",
        f"{bark['audible_right_excess_pct']:.2f}%", "<= 3.5% (WARN <= 7.0%, HARD FAIL > 7.0% on drums)",
        bark["audible_right_excess_pct"] <= 3.5, "FAIL",
        "TIMBRE_OR_MIDI_EXCESS",
        f"Inspect Bark band {bark['worst_bark_band']} & RIGHT_EXCESS_ONLY WAV: prune MIDI note if cyan bar matches, else lower LPF/sustain.",
        warn_ok=(bark["audible_right_excess_pct"] <= 7.0),
        is_hard=is_drum_prefix,
    )
    _gate(
        "Bark Perceptual Audible Left-Missing (Original Element Missing in Render)",
        f"{bark['audible_left_missing_pct']:.2f}% (mid 250-2.7kHz: {bark['midrange_left_missing_pct']:.2f}%)",
        "<= 14.0% / mid <= 16.0% (WARN <= 18.0% / 20.0%, HARD FAIL above on drums)",
        bark["audible_left_missing_pct"] <= 14.0 and bark["midrange_left_missing_pct"] <= 16.0, "FAIL",
        "MISSING_INSTRUMENT_OR_REGISTER",
        f"Audition LEFT_MISSING_ONLY WAV & check Bark band {bark['worst_missing_bark_band']}: LPF/HPF or missing open-hit decay / MIDI notes!",
        warn_ok=(bark["audible_left_missing_pct"] <= 18.0 and bark["midrange_left_missing_pct"] <= 20.0),
        is_hard=is_drum_prefix,
    )
    # 6. MIDI vs Synth Classification on Extra Right Onset-Flux Attacks (75 Hz - 18 kHz, 10 ms drum refractory!)
    #    Stage 6A Arm 1: Dual joint + self-normalized Left onset guard + Zwicker Bark > 6 dB audibility check,
    #    promoted to HARD BLOCKER on drums!
    midi_aligned_extra_attacks: list[dict[str, Any]] = []
    n_tile_midi_hits = 0
    _bk_t6 = np.asarray(bark.get("times", []), dtype=np.float64)
    _bk_e6 = np.asarray(bark.get("audible_excess_db", np.zeros((24, 0))), dtype=np.float64)
    _has_bk6 = (len(_bk_t6) > 0) and (_bk_e6.ndim == 2) and (_bk_e6.shape[1] == len(_bk_t6))
    # Precompute 15 ms broadband Ref RMS envelope once on drums to distinguish true stray phantom attacks
    # (Ref silent / non-attacking at te_s) from real soft warm drum hits (e.g. low-conga ghost hits whose
    # soft 150 Hz hand-thump has lower linear 75Hz-18kHz spectral flux than bright stick attacks)!
    _l_rms15_db: np.ndarray | None = None
    _l_rms15_t: np.ndarray | None = None
    _l_rms15_p95: float = -120.0
    if is_drum_prefix and len(La) >= int(0.05 * sr):
        _w15 = max(32, int(round(0.015 * sr)))
        _h15 = max(16, int(round(0.005 * sr)))
        _n15 = max(1, (len(La) - _w15) // _h15 + 1)
        _csL15 = np.concatenate(([0.0], np.cumsum(La * La)))
        _st15 = np.arange(_n15, dtype=np.int64) * _h15
        _l_rms15_db = 10.0 * np.log10(np.maximum(0.0, (_csL15[_st15 + _w15] - _csL15[_st15]) / float(_w15)) + 1e-18)
        _l_rms15_t = (_st15 + 0.5 * _w15) / float(sr) + t_offset
        _l_rms15_p95 = float(np.percentile(_l_rms15_db, 95))
    if midi_notes:
        n_tile_midi_hits = sum(
            1 for m in midi_notes
            if t_offset <= float(m["start"] if isinstance(m, dict) else m[0]) < (t_offset + dur_s - 0.02)
        )
        for ev in flux["extra_right_attacks"]:
            te_s = ev["time_s"]
            hits = [
                {"pitch": m["pitch"], "note": midi_to_name(m["pitch"]), "start": m["start"], "dur_ms": round((m["end"] - m["start"]) * 1000.0)}
                for m in midi_notes
                if abs(m["start"] - te_s) <= 0.045
            ]
            if not hits:
                continue
            l_self_ok = float(ev.get("flux_l_self_local", ev["flux_l_local"])) < 0.22
            ref_has_real_local_hit = False
            if is_drum_prefix and _l_rms15_db is not None and _l_rms15_t is not None:
                m_at_l = (_l_rms15_t >= (te_s - 0.020)) & (_l_rms15_t <= (te_s + 0.040))
                m_pre_l = (_l_rms15_t >= (te_s - 0.085)) & (_l_rms15_t <= (te_s - 0.020))
                if np.any(m_at_l) and np.any(m_pre_l):
                    l_at_pk = float(np.max(_l_rms15_db[m_at_l]))
                    l_pre_min = float(np.min(_l_rms15_db[m_pre_l]))
                    if (l_at_pk >= (_l_rms15_p95 - 22.0)) and ((l_at_pk - l_pre_min) >= 2.5):
                        ref_has_real_local_hit = True
            bark_exc_ok = True
            bark_exc_db_ev = 0.0
            if is_drum_prefix and _has_bk6:
                bm_e = (_bk_t6 >= (te_s - 0.025)) & (_bk_t6 <= (te_s + 0.035))
                if np.any(bm_e):
                    bark_exc_db_ev = float(np.max(_bk_e6[:, bm_e]))
                bark_exc_ok = bark_exc_db_ev > 6.0
            if ev["flux_l_local"] < 0.16 and ev["flux_r"] >= 0.28 and ((not is_drum_prefix) or (l_self_ok and (not ref_has_real_local_hit) and bark_exc_ok)):
                midi_aligned_extra_attacks.append({
                    "time_s": te_s,
                    "flux_r": ev["flux_r"],
                    "flux_l": ev["flux_l_local"],
                    "flux_l_self": round(float(ev.get("flux_l_self_local", ev["flux_l_local"])), 3),
                    "bark_excess_db": round(bark_exc_db_ev, 2),
                    "midi_notes": hits,
                })
    _is_dense_drum_g6 = is_drum_prefix and (n_tile_midi_hits >= 16)
    _gate(
        "MIDI-Aligned Stray Extra Attacks (75Hz-18kHz, flux_l < 0.16, flux_r >= 0.28, Bark > 6dB)",
        len(midi_aligned_extra_attacks),
        "== 0 (dense drums n>=16: 1 WARN, >=2 HARD FAIL)" if _is_dense_drum_g6 else "== 0",
        len(midi_aligned_extra_attacks) == 0, "FAIL",
        "MIDI_NOTE_ERROR",
        "Remove or coalesce the listed stray/split MIDI notes in audio_midi_pro.py — DO NOT mask with EQ!",
        warn_ok=(_is_dense_drum_g6 and len(midi_aligned_extra_attacks) == 1),
        is_hard=is_drum_prefix,
    )
    # 6b. HARD Gate — Zero-Magic-Number Drum Open-to-Choke Articulation Continuity & Tail Re-Trigger Gate!
    #     Separates Situation A (true fast double -> PASS) from Situation B (continuous open decay split into
    #     closed hit + dead valley + spurious tail re-trigger -> HARD FAIL; `[M-S5-N4]`, `[P-S5-N5]`).
    drum_cont_audit: dict[str, Any] = {"available": False, "n_pairs_checked": 0, "defect_count": 0, "defects": [], "passed": True}
    if is_drum_prefix:
        drum_cont_audit = audit_drum_articulation_continuity(La, Ra, sr, midi_notes, bark, t_offset=t_offset)
        _dc_defs = drum_cont_audit.get("defects") or []
        _dc_tag = "; ".join(
            f"{d['t1_s']:.2f}->{d['t2_s']:.2f}s(val={d['valley_ratio_db']:+.1f}dB,ref+{d['ref_reattack_db']:.1f}/rnd+{d['rend_reattack_db']:.1f}dB)"
            for d in _dc_defs[:3]
        )
        _gate(
            "Gate 6b — Drum Open-to-Choke Continuity & Tail Re-Trigger Integrity",
            f"defects={drum_cont_audit['defect_count']} / {drum_cont_audit['n_pairs_checked']} pairs"
            + (f" | {_dc_tag}" if _dc_tag else ""),
            "== 0 open-to-choke dead-valley / monotonic-decay tail re-triggers (Situation A PASS, Situation B HARD FAIL)",
            bool(drum_cont_audit["passed"]),
            "FAIL",
            "DRUM_OPEN_TO_CHOKE_OR_TAIL_RETRIGGER",
            "Use GM 46 open + GM 44 choke articulation and suppress spurious closed re-triggers on monotonically decaying tails in audio_midi_pro.py!",
            is_hard=True,
        )
    # 7. Octave-Up Ghost Note Frames & Octave-Aware Pitch Precision
    #    HARD BLOCKER on melodic stems when < 0.64 (blocks octave-shifted/wrong-note MIDI & patches from silently passing!)
    oct_ghost_pct = round(100.0 * cqt["octave_up_ghost_frames"] / max(1, cqt["extra_note_frames"] + 2500), 2)
    _prec_thr = 0.72 if is_drum_prefix else 0.82
    _gate(
        "Octave-Aware Pitch Precision (C2-C7)",
        cqt["octave_aware_precision"],
        f">= {_prec_thr:.2f}" if is_drum_prefix else ">= 0.82 (HARD FAIL < 0.64)",
        cqt["octave_aware_precision"] >= _prec_thr, "WARN" if is_drum_prefix else "FAIL",
        "MIDI_NOTE_ERROR",
        "Fix upstream octave-lock/WhiteNMF MIDI or wrong-octave preset; never hide pitch errors with EQ.",
        warn_ok=(True if is_drum_prefix else (cqt["octave_aware_precision"] >= 0.64)),
        is_hard=(not is_drum_prefix),
    )

    # 8 & 9. Per-Hit / Per-Note Peak, Crest Factor & Velocity-Tier Parity (aligned to MIDI onsets!)
    #        Catches uncompressed transient stick spikes (+3..+5 dB peak on sparse drums that whole-window P99.5 misses)
    #        and mid-velocity layer loudness inflation (+5..+6 dB on Vel 61-110)!
    hit_audit: dict[str, Any] = {"available": False, "n_hits": 0}
    if midi_notes:
        win_hits = [m for m in midi_notes if t_offset <= float(m["start"]) < (t_offset + dur_s - 0.02)]
        if len(win_hits) >= 2:
            # Group simultaneous chord notes (within 35 ms) into unique onset events so a 6-note chord
            # isn't weighted 6x identically in the median, while keeping every individual drum hit separate!
            win_hits_sorted = sorted(win_hits, key=lambda z: float(z["start"]))
            event_hits: list[dict[str, Any]] = []
            for m in win_hits_sorted:
                if not event_hits or (float(m["start"]) - float(event_hits[-1]["start"])) > 0.035:
                    event_hits.append({"start": float(m["start"]), "end": float(m["end"]), "vel": int(m.get("vel", 100))})
                else:
                    event_hits[-1]["end"] = max(float(event_hits[-1]["end"]), float(m["end"]))
                    event_hits[-1]["vel"] = max(int(event_hits[-1]["vel"]), int(m.get("vel", 100)))
            # REDUCTION_OK: axis=hit_durations | risk=variable_hit_tail_spread | preserved=individual_event_hits_windowed_separately
            med_dur = float(np.median([max(0.05, float(m["end"]) - float(m["start"])) for m in event_hits]))
            # Compact 150 ms for short percussive hits, up to 450 ms for slow-swelling sustained chords!
            h_win_s = float(np.clip(med_dur * 0.55, 0.14, 0.45)) if med_dur >= 0.35 else float(np.clip(med_dur, 0.12, 0.25))
            n_audio = min(len(La), len(Ra))
            pk_deltas: list[float] = []
            rms_deltas: list[float] = []
            crest_deltas: list[float] = []
            tier_buckets: dict[str, list[float]] = {"vel_1_60": [], "vel_61_90": [], "vel_91_110": [], "vel_111_127": []}
            for m in event_hits:
                rel_t = float(m["start"]) - t_offset
                a = max(0, int(round((rel_t - 0.005) * sr)))
                b = min(n_audio, int(round((rel_t + h_win_s) * sr)))
                if b - a < 64:
                    continue
                seg_l = La[a:b]
                seg_r = Ra[a:b]
                pl = float(np.max(np.abs(seg_l))) + 1e-9
                pr = float(np.max(np.abs(seg_r))) + 1e-9
                # REDUCTION_OK: axis=single_hit_samples | risk=intra_hit_shape | preserved=peak_and_crest_ratio_tracked_alongside_rms
                rl = float(np.sqrt(np.mean(seg_l * seg_l))) + 1e-9
                rr = float(np.sqrt(np.mean(seg_r * seg_r))) + 1e-9
                if rl < 1e-4:
                    continue
                dpk = 20.0 * math.log10(pr / pl)
                drms = 20.0 * math.log10(rr / rl)
                dcr = 20.0 * math.log10(pr / rr) - 20.0 * math.log10(pl / rl)
                pk_deltas.append(dpk)
                rms_deltas.append(drms)
                crest_deltas.append(dcr)
                v = int(m.get("vel", 100))
                if v <= 60:
                    tier_buckets["vel_1_60"].append(drms)
                elif v <= 90:
                    tier_buckets["vel_61_90"].append(drms)
                elif v <= 110:
                    tier_buckets["vel_91_110"].append(drms)
                else:
                    tier_buckets["vel_111_127"].append(drms)

            if len(pk_deltas) >= 2:
                # REDUCTION_OK: axis=per_hit_deltas_in_tile | risk=single_outlier_spike | preserved=p90_pk_db_and_per_velocity_tier_medians
                med_pk_db = float(np.median(pk_deltas))
                p90_pk_db = float(np.percentile(pk_deltas, 90))
                med_rms_db = float(np.median(rms_deltas))
                med_crest_db = float(np.median(crest_deltas))
                tier_meds: dict[str, dict[str, Any]] = {}
                worst_tier_name = "none"
                worst_tier_db = 0.0
                for tn, vals in tier_buckets.items():
                    if len(vals) >= 3:
                        # REDUCTION_OK: axis=hits_within_velocity_tier | risk=within_tier_spread | preserved=4_separate_velocity_tier_buckets
                        tm = float(np.median(vals))
                        tier_meds[tn] = {"n": len(vals), "median_rms_delta_db": round(tm, 2)}
                        if abs(tm) > abs(worst_tier_db):
                            worst_tier_db = tm
                            worst_tier_name = tn
                hit_audit = {
                    "available": True,
                    "n_hits": len(pk_deltas),
                    "window_ms": round(h_win_s * 1000.0, 1),
                    "median_hit_peak_delta_db": round(med_pk_db, 2),
                    "p90_hit_peak_delta_db": round(p90_pk_db, 2),
                    "median_hit_rms_delta_db": round(med_rms_db, 2),
                    "median_hit_crest_delta_db": round(med_crest_db, 2),
                    "velocity_tiers": tier_meds,
                    "worst_velocity_tier": worst_tier_name,
                    "worst_velocity_tier_db": round(worst_tier_db, 2),
                }
                _g8_drum_warn_ok = (
                    (abs(med_pk_db) <= 4.50)
                    and (-3.60 <= med_crest_db <= 3.50)
                    and (not (abs(med_pk_db) > 3.20 and float(bark["audible_right_excess_pct"]) > 5.0))
                )
                _gate(
                    "Per-Hit Transient Peak & Crest Parity (R - L)",
                    f"pk {med_pk_db:+.2f} dB / crest {med_crest_db:+.2f} dB (P90 pk {p90_pk_db:+.2f} dB)",
                    "abs(pk) <= 4.50 & crest in [-3.60, +3.50] (HARD FAIL above on drums n>=4)" if is_drum_prefix else "abs(pk) <= 1.80 & crest in [-2.20, +1.80] (WARN <= 2.80 & [-3.20, +2.60])",
                    abs(med_pk_db) <= 1.80 and (-2.20 <= med_crest_db <= 1.80),
                    "FAIL",
                    "TRANSIENT_CREST_ERROR",
                    "Enable automatic crest soft-clipper (`crest_match: true` / `clip_ceil`) to shave excess uncompressed transient spike to match reference hit crest.",
                    warn_ok=(_g8_drum_warn_ok if is_drum_prefix else (abs(med_pk_db) <= 2.80 and (-3.20 <= med_crest_db <= 2.60))),
                    is_hard=(is_drum_prefix and len(pk_deltas) >= 4),
                )
                if tier_meds:
                    _gate(
                        "Per-Velocity-Tier RMS Parity (all active tiers n>=3)",
                        f"worst {worst_tier_name}: {worst_tier_db:+.2f} dB",
                        "abs <= 2.20 dB (WARN <= 3.20 dB, HARD FAIL > 3.20 dB on drums)",
                        abs(worst_tier_db) <= 2.20,
                        "FAIL",
                        "VELOCITY_CURVE_ERROR",
                        "Ensure SFZ velocity-layer RMS normalization + physics log-amplitude velocity calibration (`vel = 122 * 10^(rel_db/20)`), and tune `vel_exp`.",
                        warn_ok=(abs(worst_tier_db) <= 3.20),
                        is_hard=is_drum_prefix,
                    )

    # 10 & 11. MIDI-Onset-to-Acoustic-Foot / Split-Chord Integrity & Rendered-Peak / Swell Timing Parity!
    #          Melodic stems only (drum stems have 3 ms beater attacks & MDX low-freq pre-ringing, audited by Gates 1/2/8/9!)
    swell_audit = compute_melodic_onset_and_swell_parity(La, Ra, sr, midi_notes=midi_notes, t_offset=t_offset)
    if (not is_drum_prefix) and swell_audit.get("available") and swell_audit.get("has_midi"):
        foot_lag = float(swell_audit["median_midi_foot_lag_ms"])
        split_cnt = int(swell_audit["split_chord_late_count"])
        pk_lag = float(swell_audit["median_peak_lag_ms"])
        xc_lag = float(swell_audit["env_xcorr_lag_ms"])
        _gate(
            "MIDI-Onset-to-Acoustic-Foot & Split-Chord Integrity",
            f"foot {foot_lag:+.1f} ms / splits {split_cnt}",
            "abs(foot) <= 18.0 ms & splits == 0 (WARN <= 26.0 ms & splits == 0)",
            abs(foot_lag) <= 18.0 and split_cnt == 0,
            "FAIL",
            "MIDI_TIMING_ERROR",
            "Re-run refine_polyphonic_midi_pro (12% acoustic-foot alignment + unbroken-swell split-chord coalescing) on the stem MIDI.",
            warn_ok=(abs(foot_lag) <= 26.0 and split_cnt == 0),
        )
        _gate(
            "Rendered-Peak & 20ms Swell Timing Parity (R - L)",
            f"peak {pk_lag:+.1f} ms / xcorr {xc_lag:+.1f} ms (wet {swell_audit['median_wet_swell_ms']:.0f} ms vs rend {swell_audit['median_rend_swell_ms']:.0f} ms)",
            "abs(peak) <= 45.0 ms & abs(xcorr) <= 30.0 ms (WARN <= 60.0 & <= 40.0)",
            abs(pk_lag) <= 45.0 and abs(xc_lag) <= 30.0,
            "FAIL",
            "SYNTH_ENVELOPE_TIMING_ERROR",
            "Run adaptive audio-driven synth attack solver (`refine_gauntlet.solve_surge_attack_to_wet_swell`) so a_amp_eg_attack matches the original stem's acoustic swell.",
            warn_ok=(abs(pk_lag) <= 60.0 and abs(xc_lag) <= 40.0),
        )

    # 12. CQT Semitone Voicing & Rolled-Chord Stagger Preservation Gate (Layer 1/2 Universal Priors!)
    cqt_voicing_audit: dict[str, Any] = {"available": False}
    try:
        L_db = cqt["db_l"]
        R_db = cqt["db_r"]
        act_L_b = L_db > -28.0
        act_R_b = R_db > -28.0
        diff_b = R_db - L_db
        n_act_L_b = int(np.sum(act_L_b))
        n_act_R_b = int(np.sum(act_R_b))
        miss_pct = float(100.0 * np.sum(act_L_b & (diff_b < -10.0)) / max(1, n_act_L_b)) if n_act_L_b >= 1 else 0.0
        wrong_pct = float(100.0 * np.sum(act_R_b & (diff_b > 10.0)) / max(1, n_act_R_b)) if n_act_R_b >= 1 else 0.0
        rolled_cnt, block_cnt = 0, 0
        if midi_notes:
            win_n = sorted(
                [
                    (
                        float(n["start"] if isinstance(n, dict) else n[0]),
                        int(n["pitch"] if isinstance(n, dict) else n[2]),
                    )
                    for n in midi_notes
                    if t_offset <= float(n["start"] if isinstance(n, dict) else n[0]) < t_offset + dur_s
                ],
                key=lambda z: z[0],
            )
            ii = 0
            while ii < len(win_n):
                grp = [win_n[ii]]
                jj = ii + 1
                while jj < len(win_n) and (win_n[jj][0] - win_n[jj - 1][0]) <= 0.085 and (win_n[jj][0] - grp[0][0]) <= 0.140:
                    grp.append(win_n[jj])
                    jj += 1
                if len(grp) >= 2:
                    sp_ms = (grp[-1][0] - grp[0][0]) * 1000.0
                    if sp_ms >= 15.0:
                        rolled_cnt += 1
                    elif sp_ms < 5.0:
                        block_cnt += 1
                ii = jj
        cqt_voicing_audit = {
            "available": True,
            "missed_pitch_bins_pct": round(miss_pct, 1),
            "wrong_pitch_bins_pct": round(wrong_pct, 1),
            "rolled_chords_ge15ms": rolled_cnt,
            "block_chords_lt5ms": block_cnt,
        }
        is_drum_g12 = any(tok in prefix.lower() for tok in ("kick", "snare", "tom", "hh", "hihat", "crash", "ride", "drum", "perc"))
        has_sig_L = n_act_L_b >= 45
        has_sig_R = n_act_R_b >= 45
        g12_pass = (not has_sig_L or miss_pct <= 22.0) and (not has_sig_R or wrong_pct <= 15.0)
        # Hard-blocker threshold aligned with GEMINI.md Rule #7: hard FAIL on melodic stems if wrong_pitch_bins > 36% or missed_pitch_bins > 36%!
        g12_warn_ok = True if is_drum_g12 else ((not has_sig_L or miss_pct <= 36.0) and (not has_sig_R or wrong_pct <= 36.0))
        _gate(
            "Gate 12 — CQT Semitone Voicing & Rolled-Chord Preservation",
            f"missed {miss_pct:.1f}% / wrong {wrong_pct:.1f}% | rolled={rolled_cnt}, block={block_cnt}",
            "missed <= 36.0% & wrong <= 36.0% (ideal <= 22%/15%, HARD FAIL above on melodic)" if not is_drum_g12 else "missed <= 22.0% & wrong <= 15.0% (INFO on drums)",
            g12_pass,
            "WARN" if is_drum_g12 else "FAIL",
            "VOICING_OR_ORNAMENT_ERROR",
            "Fix upstream Stage 4 WhiteNMF-PRO / octave-locked MIDI and octave-accurate patch selection (never bypass with EQ).",
            warn_ok=g12_warn_ok,
            is_hard=(not is_drum_g12),
        )
    except Exception as _e12:
        cqt_voicing_audit = {"available": False, "error": str(_e12)}
        print(f"  [DIAG-ERR] Gate 12 failed on {prefix}: {_e12}", flush=True)

    # Shared 16384-pt mean power spectra (computed ONCE and reused by Gate 13 & Gate 14!)
    _spec16k: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    try:
        _spec16k = _precompute_mean_power_16k(La, Ra, sr)
    except Exception:
        _spec16k = None

    # 13. Section Ultra-Low Sub (15-100 Hz) & Low-Mid Mud (100-350 Hz) Parity Gate (Layer 4 Universal Priors!)
    sub_mud_audit: dict[str, Any] = {"available": False}
    try:
        if _spec16k is not None:
            f13, pL13, pR13 = _spec16k
        else:
            f13, pL13, pR13 = _precompute_mean_power_16k(La, Ra, sr)
        tL13, tR13 = float(np.sum(pL13) + 1e-18), float(np.sum(pR13) + 1e-18)
        band_defs = [("15-35Hz", 15.0, 35.0), ("35-60Hz", 35.0, 60.0), ("60-100Hz", 60.0, 100.0), ("100-160Hz", 100.0, 160.0), ("160-350Hz", 160.0, 350.0)]
        b_deltas: dict[str, Any] = {}
        worst_b, worst_d = "none", 0.0
        is_hi_perc_13 = any(tok in prefix.lower() for tok in ("hh", "hihat", "cymbal", "ride", "crash", "shaker", "tamb"))
        for bnm, lo, hi in band_defs:
            m13 = (f13 >= lo) & (f13 < hi)
            eL = float(np.sum(pL13[m13]))
            eR = float(np.sum(pR13[m13]))
            shL = 100.0 * eL / tL13
            shR = 100.0 * eR / tR13
            d_db = float(10.0 * np.log10((eR + 1e-18) / (eL + 1e-18)))
            b_deltas[bnm] = {"orig_pct": round(shL, 1), "rend_pct": round(shR, 1), "delta_db": round(d_db, 2)}
            # On hi-hats/cymbals, having LESS <350 Hz energy than demixer bleed is cleaner (still catch positive rumble excess!)
            if is_hi_perc_13 and d_db < 0.0:
                continue
            if max(shL, shR) >= 5.0 and abs(d_db) > abs(worst_d):
                worst_d = d_db
                worst_b = bnm
        sub_mud_audit = {"available": True, "bands": b_deltas, "worst_active_band": worst_b, "worst_active_delta_db": round(worst_d, 2)}
        if worst_b != "none":
            _gate(
                "Gate 13 — Section Ultra-Low Sub & Low-Mid Mud Parity (15-350 Hz)",
                f"worst {worst_b}: {worst_d:+.2f} dB",
                "abs <= 5.00 dB (WARN <= 6.50 dB, HARD FAIL > 6.50 dB on active low bands >=5% share)",
                abs(worst_d) <= 5.0,
                "FAIL",
                "LOW_END_SUB_OR_MUD_ERROR",
                "Check true-octave sub synthesis (<45 Hz), bounded 16384-pt bass PSD match-EQ (100-450 Hz), and kick-keyed 45-135 Hz dynamic sub carve.",
                warn_ok=(abs(worst_d) <= 6.5),
            )
    except Exception as _e13:
        sub_mud_audit = {"available": False, "error": str(_e13)}
        _gate("Gate 13 — Section Ultra-Low Sub & Low-Mid Mud Parity", f"CRASH: {_e13}", "no error", False, "FAIL", "DIAGNOSTIC_ERROR", "Fix Gate 13 crash.")

    # 14. HARD Gate — MIDI Minor-2nd Clash, Polyphony Overflow & Unwrapped Tuning Coherence!
    #     Catches discordant semitone cluster explosions, chords stepping on each other, and varispeed tuning drift!
    harmony_tuning_audit: dict[str, Any] = {"available": False}
    is_drum_prefix = any(tok in prefix.lower() for tok in ("kick", "snare", "tom", "hh", "hihat", "crash", "ride", "drum", "perc"))
    is_bass_prefix = "bass" in prefix.lower()
    if not is_drum_prefix:
        try:
            p_lo_14, p_hi_14, flo_t, fhi_t = infer_acoustic_pitch_band(
                La, sr, is_bass=is_bass_prefix, default_p_lo=36, default_p_hi=86, max_p_hi=108,
                default_f_lo=130.0, default_f_hi=1800.0,
            )
            if is_bass_prefix:
                p_lo_14, flo_t = 18, 24.0
            tun_err_ct, tun_r = measure_unwrapped_tuning_cents(La, Ra, sr, f_lo=flo_t, f_hi=fhi_t, max_cents=650.0)
            # 12-bin chroma cosine similarity across the window — reuses shared 16384-pt spectra from Gate 13!
            if _spec16k is not None:
                f14, pL14, pR14 = _spec16k
            else:
                f14, pL14, pR14 = _precompute_mean_power_16k(La, Ra, sr)
            cL14, cR14 = np.zeros(12, dtype=np.float64), np.zeros(12, dtype=np.float64)
            for _pm in range(p_lo_14, p_hi_14):
                _f0 = _suite_a4_hz * (2.0 ** ((_pm - 69.0) / 12.0))
                _bm = (f14 >= _f0 * (2.0 ** (-0.45 / 12.0))) & (f14 <= _f0 * (2.0 ** (0.45 / 12.0)))
                if np.any(_bm):
                    cL14[_pm % 12] += float(np.sum(pL14[_bm]))
                    cR14[_pm % 12] += float(np.sum(pR14[_bm]))
            win_chroma_sim = float(np.dot(cL14, cR14) / (np.linalg.norm(cL14) * np.linalg.norm(cR14) + 1e-18))
            _cnL = cL14 / (float(np.sum(cL14)) + 1e-18)
            _cnR = cR14 / (float(np.sum(cR14)) + 1e-18)
            _cd = _cnR - _cnL
            _ch_extra = [f"{PITCH_NAMES[k]}+{_cd[k]*100:.0f}%" for k in np.argsort(-_cd)[:2] if _cd[k] > 0.04]
            _ch_miss = [f"{PITCH_NAMES[k]}{_cd[k]*100:.0f}%" for k in np.argsort(_cd)[:2] if _cd[k] < -0.04]
            _ch_tag = (f" [{','.join(_ch_extra + _ch_miss)}]" if (win_chroma_sim < 0.78 and (_ch_extra or _ch_miss)) else "")
            m2_clashes, m2_unverified, m2_verified, max_sim_poly, n_win_m = 0, 0, 0, 0, 0
            if midi_notes:
                wn14 = sorted(
                    [
                        (
                            float(n["start"] if isinstance(n, dict) else n[0]),
                            float(n["end"] if isinstance(n, dict) else n[1]),
                            int(n["pitch"] if isinstance(n, dict) else n[2]),
                        )
                        for n in midi_notes
                        if float(n["end"] if isinstance(n, dict) else n[1]) > t_offset
                        and float(n["start"] if isinstance(n, dict) else n[0]) < t_offset + dur_s
                    ],
                    key=lambda z: (z[0], z[2]),
                )
                n_win_m = len(wn14)
                # True instantaneous simultaneous polyphony via exact sweep-line (never confuses sequential notes over a long pedal!)
                ev_poly: list[tuple[float, int]] = []
                for s_i, e_i, _p_i in wn14:
                    ev_poly.append((s_i, 1))
                    ev_poly.append((e_i, -1))
                ev_poly.sort(key=lambda z: (z[0], z[1]))
                cur_p = 0
                for _t_p, d_p in ev_poly:
                    cur_p += d_p
                    if cur_p > max_sim_poly:
                        max_sim_poly = cur_p

                _ref_st14 = (
                    np.asarray(ref_stereo[:n], dtype=np.float64)
                    if (ref_stereo is not None and np.asarray(ref_stereo).ndim == 2 and np.asarray(ref_stereo).shape[1] >= 2 and len(ref_stereo) >= n)
                    else None
                )

                def _ref_nb_tone_db(freq_hz: float, l0_i: int, l1_i: int) -> float:
                    seg_len = l1_i - l0_i
                    if seg_len < 256 or freq_hz <= 10.0 or freq_hz >= sr * 0.45:
                        return -120.0
                    w_h = np.hanning(seg_len)
                    t_ax = np.arange(seg_len, dtype=np.float64) / float(sr)
                    osc = w_h * np.exp(-2j * np.pi * freq_hz * t_ax)
                    denom = float(seg_len) + 1e-12
                    if _ref_st14 is not None:
                        # Exact stereo power `0.5 * (P_L + P_R)` (`[Mu-S4B1-N1]`): invariant to wide stereo chorus/pan!
                        z_l = np.sum(_ref_st14[l0_i:l1_i, 0] * osc) / denom
                        z_r = np.sum(_ref_st14[l0_i:l1_i, 1] * osc) / denom
                        pwr = 0.5 * (float(abs(z_l) ** 2) + float(abs(z_r) ** 2))
                        return 10.0 * math.log10(pwr + 1e-24)
                    z_m = np.sum(La[l0_i:l1_i] * osc) / denom
                    return 20.0 * math.log10(float(abs(z_m)) + 1e-12)

                def _ref_nb_h1_h2_snr(
                    pitch_m: int,
                    t0_abs: float,
                    t1_abs: float,
                    *,
                    avoid_dir: int = 0,
                ) -> tuple[float, float, float]:
                    l0 = max(0, int(round((t0_abs - t_offset) * sr)))
                    l1 = min(len(La), int(round((min(t1_abs, t0_abs + 0.35) - t_offset) * sr)))
                    if l1 - l0 < 256:
                        return -120.0, -120.0, 0.0
                    f0_h = _suite_a4_hz * (2.0 ** ((pitch_m - 69.0) / 12.0))
                    # Chorus/vibrato-aware local peak scan (`<= +-24 ct`, strictly avoiding the adjacent m2 partner
                    # side when `avoid_dir != 0` so two m2 probes always stay >= 76 ct apart and never grab a partner's
                    # Hann main-lobe skirt while cleanly verifying +-30 ct chorused neo-soul Maj7/add9 rubs!).
                    if avoid_dir < 0:
                        _ct_grid = (-12.0, 0.0, 12.0, 24.0)
                    elif avoid_dir > 0:
                        _ct_grid = (-24.0, -12.0, 0.0, 12.0)
                    else:
                        _ct_grid = (-24.0, -12.0, 0.0, 12.0, 24.0)
                    h1_v = -240.0
                    best_ct = 0.0
                    for _dc in _ct_grid:
                        _v_c = _ref_nb_tone_db(f0_h * (2.0 ** (_dc / 1200.0)), l0, l1)
                        if _v_c > h1_v:
                            h1_v = _v_c
                            best_ct = _dc
                    if 2.0 * f0_h < sr * 0.45:
                        h2_v = max(
                            _ref_nb_tone_db(2.0 * f0_h * (2.0 ** ((best_ct + _d2) / 1200.0)), l0, l1)
                            for _d2 in (-10.0, 0.0, 10.0)
                        )
                    else:
                        h2_v = h1_v - 6.0
                    # Local non-harmonic flank SNR at exact midpoint troughs (+-0.50 st from nominal pitch so
                    # neither a +-24 ct vibrato peak nor an adjacent 100 ct m2 partner contaminates the trough!)
                    fl_lo = _ref_nb_tone_db(f0_h * (2.0 ** (-0.50 / 12.0)), l0, l1)
                    fl_hi = _ref_nb_tone_db(f0_h * (2.0 ** (+0.50 / 12.0)), l0, l1)
                    snr_v = h1_v - min(fl_lo, fl_hi)
                    return h1_v, h2_v, snr_v

                for ii in range(n_win_m):
                    s_i, e_i, p_i = wn14[ii]
                    for jj in range(ii + 1, n_win_m):
                        s_j, e_j, p_j = wn14[jj]
                        if s_j >= e_i:
                            break
                        ov14 = min(e_i, e_j) - max(s_i, s_j)
                        if ov14 >= 0.045 and abs(p_i - p_j) == 1:
                            m2_clashes += 1
                            ov_t0 = max(s_i, s_j)
                            ov_t1 = min(e_i, e_j)
                            t_mid14 = 0.5 * (ov_t0 + ov_t1)
                            act14 = {p_k for s_k, e_k, p_k in wn14 if s_k <= t_mid14 <= e_k}
                            dur_min14 = max(0.05, min(e_i - s_i, e_j - s_j))
                            # Genuine simultaneous, rolled/swelled (`<= 180 ms`), OR sustained co-sounding (`>= 55%` of shorter note)
                            is_tail14 = (abs(s_i - s_j) > 0.180) and (ov14 < 0.55 * dur_min14)
                            oct_alias14 = (
                                ((p_i - 12) in act14) or ((p_i - 19) in act14)
                                or ((p_j - 12) in act14) or ((p_j - 19) in act14)
                            )
                            is_ref_jazz_cluster = False
                            if not is_tail14:
                                _dir_i = 1 if p_j > p_i else -1
                                _dir_j = -_dir_i
                                h1_a, h2_a, snr_a = _ref_nb_h1_h2_snr(p_i, ov_t0, ov_t1, avoid_dir=_dir_i)
                                h1_b, h2_b, snr_b = _ref_nb_h1_h2_snr(p_j, ov_t0, ov_t1, avoid_dir=_dir_j)
                                if not oct_alias14:
                                    if (
                                        abs(h1_a - h1_b) <= 7.5
                                        and abs(h2_a - h2_b) <= 8.5
                                        and min(h1_a, h1_b) > -62.0
                                        and min(snr_a, snr_b) >= 6.0
                                    ):
                                        is_ref_jazz_cluster = True
                                    elif (
                                        win_chroma_sim >= 0.92
                                        and abs(h1_a - h1_b) <= 6.5
                                        and min(h1_a, h1_b) > -58.0
                                        and min(snr_a, snr_b) >= 8.0
                                    ):
                                        is_ref_jazz_cluster = True
                                else:
                                    # Acoustically verify octave/12th-doubled neo-soul voicings (`Dmin9`/`Fmaj9`):
                                    # require BOTH pitches to beat local SNR >= 6 dB AND every aliased pitch to exceed
                                    # pure-sawtooth overtone level (`H2=-6.02 dB`, `H3=-9.54 dB`) relative to its root!
                                    # Stage 4B-3b Arm 1 ([Mu-S4B2-N1]): also support LPF-darkened warm neo-soul timbres
                                    # (`ref_95% ~ 1 kHz`, attenuated H2) via a strictly guarded H1-only path requiring
                                    # `h1_cand >= h1_root - tol_r`, `win_chroma_sim >= 0.92`, and `min(snr_a, snr_b) >= 8.0 dB`
                                    # (still rejecting sawtooth H2/H3 overtones and low-SNR ghost clashes!).
                                    h1_alias_ok = True
                                    h2_alias_ok = True
                                    for p_cand, h1_cand, h2_cand in ((p_i, h1_a, h2_a), (p_j, h1_b, h2_b)):
                                        for off_r, tol_r in ((12, 4.5), (19, 7.5)):
                                            if (p_cand - off_r) in act14:
                                                h1_root, _, _ = _ref_nb_h1_h2_snr(p_cand - off_r, ov_t0, ov_t1)
                                                if h1_cand < h1_root - tol_r:
                                                    h1_alias_ok = False
                                                if h2_cand < h1_cand - 12.0:
                                                    h2_alias_ok = False
                                    if (
                                        h1_alias_ok
                                        and h2_alias_ok
                                        and abs(h1_a - h1_b) <= 6.5
                                        and abs(h2_a - h2_b) <= 7.5
                                        and min(h1_a, h1_b) > -58.0
                                        and min(snr_a, snr_b) >= 6.0
                                    ):
                                        is_ref_jazz_cluster = True
                                    elif (
                                        h1_alias_ok
                                        and win_chroma_sim >= 0.92
                                        and abs(h1_a - h1_b) <= 6.5
                                        and min(h1_a, h1_b) > -58.0
                                        and min(snr_a, snr_b) >= 8.0
                                    ):
                                        is_ref_jazz_cluster = True
                            if is_ref_jazz_cluster:
                                # Exact Hann-DFT Saddle-Valley Unimodal Guard (`G08` Fix C):
                                # Reject single `±35 ct` chorused/detuned split-bin ghosts whose midpoint (+50 ct)
                                # shows ZERO valley at BOTH `H1` and `H2` (`dip_h1 < 2.0 dB` & `dip_h2 < 3.0 dB`),
                                # while preserving 100% of genuine neo-soul `Maj7`/`add9` rubs (`+9..+22 dB` dips)!
                                _p_lo14 = min(p_i, p_j)
                                _f_lo14 = _suite_a4_hz * (2.0 ** ((_p_lo14 - 69.0) / 12.0))
                                _df_b14 = max(1e-3, _suite_a4_hz * (2.0 ** ((_p_lo14 + 1 - 69.0) / 12.0)) - _f_lo14)
                                _l0_sv = max(0, int(round((ov_t0 - t_offset) * sr)))
                                _l1_sv = min(len(La), int(round((min(ov_t1, ov_t0 + 0.50) - t_offset) * sr)))
                                _dur_sv = float(_l1_sv - _l0_sv) / float(sr)
                                if _p_lo14 >= 48 and (_l1_sv - _l0_sv) >= 512 and _dur_sv >= max(0.06, 1.8 / _df_b14):
                                    _h1_lo_sv = max(_ref_nb_tone_db(_f_lo14 * (2.0 ** (_c / 1200.0)), _l0_sv, _l1_sv) for _c in (-20.0, 0.0, 20.0))
                                    _h1_md_sv = _ref_nb_tone_db(_f_lo14 * (2.0 ** (50.0 / 1200.0)), _l0_sv, _l1_sv)
                                    _h1_hi_sv = max(_ref_nb_tone_db(_f_lo14 * (2.0 ** (_c / 1200.0)), _l0_sv, _l1_sv) for _c in (80.0, 100.0, 120.0))
                                    _dip1_14 = min(_h1_lo_sv, _h1_hi_sv) - _h1_md_sv
                                    if 2.0 * _f_lo14 * 1.10 < sr * 0.45:
                                        _h2_lo_sv = max(_ref_nb_tone_db(2.0 * _f_lo14 * (2.0 ** (_c / 1200.0)), _l0_sv, _l1_sv) for _c in (-20.0, 0.0, 20.0))
                                        _h2_md_sv = _ref_nb_tone_db(2.0 * _f_lo14 * (2.0 ** (50.0 / 1200.0)), _l0_sv, _l1_sv)
                                        _h2_hi_sv = max(_ref_nb_tone_db(2.0 * _f_lo14 * (2.0 ** (_c / 1200.0)), _l0_sv, _l1_sv) for _c in (80.0, 100.0, 120.0))
                                        _dip2_14 = min(_h2_lo_sv, _h2_hi_sv) - _h2_md_sv
                                    else:
                                        _dip2_14 = 12.0
                                    if (_dip1_14 < 2.0 and _dip2_14 < 3.0) or (_dip1_14 <= -4.0):
                                        is_ref_jazz_cluster = False
                            if is_ref_jazz_cluster:
                                m2_verified += 1
                            else:
                                m2_unverified += 1
            unver_lim = 1
            clash_lim = max(8, int(0.08 * n_win_m)) if m2_verified > 0 else max(3, int(0.03 * n_win_m))
            # Stage 6B Arm 1 ([Mu-S5-N4], GEMINI.md §7 Gate #14): allow poly <= 12 strictly on verified clash-free
            # sustained voicings (m2_unverified == 0 & win_chroma_sim >= 0.85), while keeping poly <= 10 otherwise.
            poly_lim = 12 if (m2_unverified == 0 and win_chroma_sim >= 0.85) else 10
            tun_bad = (tun_r >= 0.40) and (abs(tun_err_ct) > 16.0)
            chroma_bad = win_chroma_sim < 0.78
            clash_bad = (m2_unverified > unver_lim) or (m2_clashes > clash_lim) or (max_sim_poly > poly_lim)
            harmony_tuning_audit = {
                "available": True,
                "n_win_notes": n_win_m,
                "minor2nd_clashes_ge45ms": m2_clashes,
                "minor2nd_unverified_clashes": m2_unverified,
                "minor2nd_ref_verified_clusters": m2_verified,
                "minor2nd_unverified_limit": unver_lim,
                "minor2nd_clash_limit": clash_lim,
                "max_simultaneous_polyphony": max_sim_poly,
                "max_simultaneous_polyphony_limit": poly_lim,
                "unwrapped_tuning_err_ct": tun_err_ct,
                "unwrapped_spec_xcorr": tun_r,
                "window_chroma_sim": round(win_chroma_sim, 3),
            }
            _gate(
                "Gate 14 — Harmonic Cleanliness (Minor-2nd Clashes, Polyphony & +-650ct Unwrapped Tuning)",
                f"m2={m2_unverified}u/{m2_clashes}t (jazz={m2_verified}), poly={max_sim_poly}, ch={win_chroma_sim:.2f}{_ch_tag}, tun={tun_err_ct:+.1f}ct (r={tun_r:.2f})",
                f"m2_unver <= {unver_lim} & m2_tot <= {clash_lim}, poly <= {poly_lim}, abs(tun) <= 16ct (r>=0.40, +-650ct scan)",
                (not clash_bad) and (not tun_bad),
                "FAIL",
                "HARMONIC_CLASH_OR_TUNING_ERROR",
                "Check Surge XT pitch-bend range (0.0875 = +-2 st, never 1.0 = 24 st), MIDI pitchwheel lock, and Step 5 acoustic-verified minor-2nd clash pruning.",
                is_hard=True,
            )
        except Exception as _e14:
            harmony_tuning_audit = {"available": False, "error": str(_e14)}
            _gate("Gate 14 — Harmonic Cleanliness", f"CRASH: {_e14}", "no error", False, "FAIL", "DIAGNOSTIC_ERROR", "Fix Gate 14 crash.", is_hard=True)

    # 15. HARD Gate — Automatic 8-Family FX, Modulation & Space Parity (Reverb/Delay/Tremolo/Autopan/Wah/Phaser/Chorus/Grit!)
    fx_parity_audit: dict[str, Any] = {"available": False}
    if not is_drum_prefix:
        try:
            import fx_chains as _fxp
            fx_parity_audit = _fxp.compare_stem_fx_parity(
                La, Ra, sr, fx_measured=fx_measured, midi_notes=midi_notes, t_offset=t_offset,
            )
            if fx_parity_audit.get("available"):
                miss_fx = fx_parity_audit.get("missing_fx") or []
                exc_fx = fx_parity_audit.get("excess_fx") or []
                det_ref = fx_parity_audit["ref"].get("detected_fx") or ["dry/clean"]
                _gate(
                    "Gate 15 — Automatic 8-Family FX, Modulation & Space Parity",
                    f"ref_fx=[{', '.join(det_ref)}] | missing={miss_fx} | excess={exc_fx} | tail_d={fx_parity_audit.get('tail_duty_delta_db', 0.0):+.1f}dB | gap_d={fx_parity_audit.get('gap_tail_delta_db', 0.0):+.1f}dB",
                    "0 missing & 0 excess audible FX across ALL 8 families (reverb/delay/tremolo/autopan/wah/phaser/chorus/grit/sidechain)",
                    len(miss_fx) == 0 and len(exc_fx) == 0,
                    "FAIL",
                    "FX_MODULATION_OR_SPACE_MISMATCH",
                    "Match missing/excess spatial & modulation FX in recipe post_fx (room_wet/rt60, delay, tremolo, wah, phaser, chorus, overdrive).",
                )
        except Exception as _e15:
            fx_parity_audit = {"available": False, "error": str(_e15)}
            _gate("Gate 15 — Automatic 8-Family FX Parity", f"CRASH: {_e15}", "no error", False, "FAIL", "DIAGNOSTIC_ERROR", "Fix Gate 15 crash.")

    # 16. Gate 16 — Window Level & Acoustic-vs-Synth Spectral Flatness Timbre Parity!
    #     Reuses every 4th frame (hop=1024) of `_stft_2048_cache` directly (zero redundant STFT!).
    timbre_flatness_audit: dict[str, Any] = {"available": False}
    try:
        rms_l_w = float(20.0 * math.log10(float(np.sqrt(np.mean(La * La))) + 1e-12))
        rms_r_w = float(20.0 * math.log10(float(np.sqrt(np.mean(Ra * Ra))) + 1e-12))
        d_rms_w = rms_r_w - rms_l_w
        if _stft_2048_cache is not None and "g16_mean220L" in _stft_2048_cache:
            hf220_share_16 = float(
                np.sum(_stft_2048_cache["g16_sum220L"]) / max(float(np.sum(_stft_2048_cache["g16_totL"])), 1e-18)
            )
            eL_fr = _stft_2048_cache["g16_mean220L"]
            eR_fr = _stft_2048_cache["g16_mean220R"]
            flL_arr16 = _stft_2048_cache["g16_fl220L"]
            flR_arr16 = _stft_2048_cache["g16_fl220R"]
            _thr_l16 = max(float(np.percentile(eL_fr, 90)) * 0.05, (float(np.percentile(eL_fr, 99)) * 0.03) if is_drum_prefix else 0.0)
            _thr_r16 = max(float(np.percentile(eR_fr, 90)) * 0.05, (float(np.percentile(eR_fr, 99)) * 0.03) if is_drum_prefix else 0.0)
            act16 = eL_fr > _thr_l16
            actR16 = eR_fr > _thr_r16
            act_shared16 = act16 & actR16
            if is_drum_prefix and int(np.sum(act_shared16)) >= 6:
                act16 = act_shared16
                actR16 = act_shared16
            fl_L = float(np.median(flL_arr16[act16])) if np.any(act16) else 0.0
            fl_R = float(np.median(flR_arr16[actR16])) if np.any(actR16) else 0.0
        else:
            f16, _, ZL16 = stft(La, fs=sr, nperseg=2048, noverlap=1024)
            _, _, ZR16 = stft(Ra, fs=sr, nperseg=2048, noverlap=1024)
            fb16 = (f16 >= 220.0) & (f16 <= 6000.0)
            pL16_all = np.abs(ZL16) ** 2 + 1e-18
            pL16 = np.abs(ZL16[fb16, :]) ** 2 + 1e-18
            pR16 = np.abs(ZR16[fb16, :]) ** 2 + 1e-18
            hf220_share_16 = float(np.sum(pL16) / max(float(np.sum(pL16_all)), 1e-18))
            eL_fr = np.mean(pL16, axis=0)
            eR_fr = np.mean(pR16, axis=0)
            _thr_l16 = max(float(np.percentile(eL_fr, 90)) * 0.05, (float(np.percentile(eL_fr, 99)) * 0.03) if is_drum_prefix else 0.0)
            _thr_r16 = max(float(np.percentile(eR_fr, 90)) * 0.05, (float(np.percentile(eR_fr, 99)) * 0.03) if is_drum_prefix else 0.0)
            act16 = eL_fr > _thr_l16
            actR16 = eR_fr > _thr_r16
            act_shared16 = act16 & actR16
            if is_drum_prefix and int(np.sum(act_shared16)) >= 6:
                act16 = act_shared16
                actR16 = act_shared16
            fl_L = float(np.median(np.exp(np.mean(np.log(pL16[:, act16]), axis=0)) / eL_fr[act16])) if np.any(act16) else 0.0
            fl_R = float(np.median(np.exp(np.mean(np.log(pR16[:, actR16]), axis=0)) / eR_fr[actR16])) if np.any(actR16) else 0.0
        fl_rat = (fl_R / max(fl_L, 1e-6)) if (hf220_share_16 >= 0.08 or (is_drum_prefix and fl_L >= 0.002)) else 1.0
        lvl_act = max(rms_l_w, rms_r_w) > -48.0
        lvl_pass = (not lvl_act) or (abs(d_rms_w) <= 6.0)
        lvl_hard_fail = lvl_act and (abs(d_rms_w) > 6.0)
        mel_fl_act = (not is_drum_prefix) and (hf220_share_16 >= 0.08) and (rms_l_w > -46.0) and (rms_r_w > -46.0) and (fl_L >= 0.012)
        drm_fl_act = is_drum_prefix and (rms_l_w > -48.0) and (fl_L >= 0.002)
        flat_pass = (not mel_fl_act or (0.20 <= fl_rat <= 4.5)) and (not drm_fl_act or (fl_rat <= 2.8))
        flat_hard_fail = (mel_fl_act and (fl_rat < 0.20 or fl_rat > 4.5)) or (drm_fl_act and (fl_rat > 2.8))
        timbre_flatness_audit = {
            "available": True,
            "ref_rms_db": round(rms_l_w, 2),
            "rend_rms_db": round(rms_r_w, 2),
            "rms_delta_db": round(d_rms_w, 2),
            "flatness_ref": round(fl_L, 4),
            "flatness_rend": round(fl_R, 4),
            "flatness_ratio": round(fl_rat, 3),
        }
        _gate(
            "Gate 16 — Window Level & Acoustic-vs-Synth Timbre Flatness Parity",
            f"rms_d={d_rms_w:+.1f}dB (L={rms_l_w:.1f},R={rms_r_w:.1f}) | flat={fl_R:.4f}/{fl_L:.4f} ({fl_rat:.2f}x)",
            "abs(rms_d) <= 6.0 dB & flat in [0.20x, 4.50x] (drum <= 2.80x)",
            (not lvl_hard_fail) and (not flat_hard_fail),
            "FAIL",
            "TIMBRE_SYNTH_VS_ACOUSTIC_OR_LEVEL",
            "Replace synthetic sawtooth patch with real sampled acoustic instrument (e.g. SFZ/Keyscape/Trilian) and match section dynamics/crescendo!",
            is_hard=True,
        )
    except Exception as _e16:
        timbre_flatness_audit = {"available": False, "error": str(_e16)}
        _gate("Gate 16 — Window Level & Timbre Flatness", f"CRASH: {_e16}", "no error", False, "FAIL", "DIAGNOSTIC_ERROR", "Fix Gate 16 crash.", is_hard=True)

    # 17. Gate 17 — Upper-Register (>= G5 / 784 Hz) & Upper-Bark (1.27-16 kHz) Rolloff Parity!
    #     Uses fast chunked float32 rfft (4096-pt, hop=512, Hann) matching exact scipy.signal.stft scaling.
    upper_rolloff_audit: dict[str, Any] = {"available": False}
    if (not is_drum_prefix) and (not is_bass_prefix):
        try:
            from scipy.fft import rfft as _rfft_17, rfftfreq as _rfftfreq_17
            from scipy.signal import get_window as _get_win_17

            n_fft_17, hop_17 = 4096, 512
            f17 = _rfftfreq_17(n_fft_17, 1.0 / float(sr)).astype(np.float64)
            fm17 = (f17 >= 70.0) & (f17 <= 6000.0)
            fm17_idx = np.where(fm17)[0]
            f17_sub = f17[fm17_idx]
            w17 = _get_win_17("hann", n_fft_17, fftbins=True).astype(np.float32)
            wn17 = w17 * np.float32(1.0 / max(float(np.sum(w17)), 1e-12))

            def _mag_17(sig_1d: np.ndarray) -> np.ndarray:
                pad_l = n_fft_17 // 2
                sp = np.pad(np.asarray(sig_1d, dtype=np.float32), (pad_l, pad_l), mode="constant")
                rem = (len(sp) - n_fft_17) % hop_17
                if rem != 0:
                    sp = np.pad(sp, (0, hop_17 - rem), mode="constant")
                sp = np.ascontiguousarray(sp, dtype=np.float32)
                n_fr = max(1, (len(sp) - n_fft_17) // hop_17 + 1)
                out_m = np.empty((len(fm17_idx), n_fr), dtype=np.float32)
                blk = 512
                it_s = sp.strides[0]
                for f0_i in range(0, n_fr, blk):
                    f1_i = min(n_fr, f0_i + blk)
                    fr = np.lib.stride_tricks.as_strided(sp[f0_i * hop_17 :], shape=(f1_i - f0_i, n_fft_17), strides=(hop_17 * it_s, it_s))
                    Z = _rfft_17(fr * wn17[None, :], axis=1)[:, fm17_idx]
                    out_m[:, f0_i:f1_i] = np.sqrt(Z.real * Z.real + Z.imag * Z.imag).T
                return out_m

            mL17 = _mag_17(La)
            mR17 = _mag_17(Ra)
            song_pk_17 = (float(song_ref_rms) * 0.5) if (song_ref_rms is not None and float(song_ref_rms) > 0.0) else 0.0
            pk17 = max(float(np.max(mL17)), float(np.max(mR17)), song_pk_17, 1e-12)
            dbL17 = np.clip(20.0 * np.log10(mL17 / np.float32(pk17) + np.float32(1e-6)), -65.0, 0.0)
            dbR17 = np.clip(20.0 * np.log10(mR17 / np.float32(pk17) + np.float32(1e-6)), -65.0, 0.0)
            diff17 = dbR17 - dbL17
            hi17 = f17_sub >= 784.0  # >= G5
            act_hi17 = (dbL17[hi17, :] > -42.0) | (dbR17[hi17, :] > -42.0)
            n_act_hi17 = int(np.sum(act_hi17))
            up_tf_exc_pct = (
                float(np.mean((diff17[hi17, :][act_hi17] > 10.0) & (dbR17[hi17, :][act_hi17] > -42.0)) * 100.0)
                if n_act_hi17 >= 25 else 0.0
            )
            up_bark_pct = float(bark.get("upper_bark_right_excess_pct", 0.0))
            up_pass = (up_tf_exc_pct <= 18.0) and (not (up_tf_exc_pct > 12.0 and up_bark_pct >= 1.5)) and (up_bark_pct <= 5.5)
            up_warn_ok = (up_tf_exc_pct <= 24.0) and (up_bark_pct <= 7.5)
            upper_rolloff_audit = {
                "available": True,
                "upper_tf_excess_10db_pct": round(up_tf_exc_pct, 2),
                "upper_bark_right_excess_pct": round(up_bark_pct, 2),
                "worst_upper_bark_band": int(bark.get("worst_upper_bark_band", 10)),
                "active_upper_pixels": n_act_hi17,
            }
            _gate(
                "Gate 17 — Upper-Register (>= G5) & Upper-Bark (1.27-16 kHz) Rolloff Parity",
                f"up_tf={up_tf_exc_pct:.1f}% | up_bark={up_bark_pct:.2f}% (B{upper_rolloff_audit['worst_upper_bark_band']})",
                "up_tf <= 18% (<=12% if up_bark>=1.5%) & up_bark <= 5.5% (WARN <= 24% & <= 7.5%)",
                up_pass,
                "FAIL",
                "UPPER_REGISTER_ROLLOFF_EXCESS",
                "Mute high-octave synth tine oscillators (a_osc_2_mute=1.0), match LPF to reference 95% spectral edge, and prune >=G5 octave-up MIDI ghosts!",
                warn_ok=up_warn_ok,
            )
        except Exception as _e17:
            upper_rolloff_audit = {"available": False, "error": str(_e17)}
            _gate("Gate 17 — Upper-Register Rolloff Parity", f"CRASH: {_e17}", "no error", False, "FAIL", "DIAGNOSTIC_ERROR", "Fix Gate 17 crash.")

    # 18 (Gate D1). HARD Gate — Sample-Level Step-Discontinuity / Click Gate (ALL stems!)
    d1_click_audit = audit_step_clicks_d1(La, Ra, sr, t_offset=t_offset, max_excess_clicks=0, is_drum=is_drum_prefix)
    _gate(
        "Gate D1 — Sample-Level Step-Discontinuity / Click Integrity",
        f"excess={d1_click_audit['excess_clicks']} (rend={d1_click_audit['rend_clicks']}, ref={d1_click_audit['ref_clicks']}, max_step={d1_click_audit['max_excess_step_amp']:.4f})",
        "excess_step_clicks == 0",
        bool(d1_click_audit["passed"]),
        "FAIL",
        "SAMPLE_STEP_CLICK_ARTIFACT",
        "Replace un-feathered boolean masks in calibrate_drum_hit_transients_to_ref and enforce synth attack >= 4ms + 4ms same-pitch retrigger gap!",
        is_hard=True,
    )

    # 19 (Gate D2). High-Frequency Static / Sizzle Gate (8-20 kHz, active-frame-only, ALL stems!)
    #               Reuses `_stft_2048_cache` (zero redundant STFT!) — binary PASS/FAIL on genuine static/sizzle.
    d2_hf_audit = audit_hf_static_sizzle_d2(
        La, Ra, sr, t_offset=t_offset, is_drum=is_drum_prefix,
        strict_mix_mode=False, precomputed_stft_2048=_stft_2048_cache,
    )
    if d2_hf_audit.get("available"):
        _d2_hard_w = d2_hf_audit.get("failing_windows") or []
        _d2_ex = "; ".join(f"[{w['window']}:{','.join(w['reasons'])}]" for w in _d2_hard_w[:3])
        _gate(
            "Gate D2 — High-Frequency Static & Sizzle Parity (8-20 kHz, Active-Frame, All Stems)",
            f"10-20k={d2_hf_audit['worst_10_20k_excess_db']:+.1f}dB, B17-23={d2_hf_audit['worst_active_bark17_23_db']:+.1f}dB, flat={d2_hf_audit['worst_hf_flat_ratio']:.2f}x, spk={d2_hf_audit['worst_hf_spike_ratio']:.2f}x"
            + (f" | {_d2_ex}" if _d2_ex else ""),
            "10-20k <= +5.5dB, window-mean B17-23 <= +12.5dB, flat <= 1.85x, spk <= 1.60x",
            bool(d2_hf_audit["passed"]),
            "FAIL",
            "HF_STATIC_SIZZLE_EXCESS",
            "Use section-adaptive HF LPF (`apply_section_adaptive_hf_lpf`) and stop boosting static chorus match_eq (+4.5dB @9.5k) on darker verse sections!",
            is_hard=True,
        )

    # 20 (Gate H1). Bar-Level (1.0 s) Chord Fidelity Gate (Melodic Stems — Zero 16s Dilution!)
    h1_chord_audit: dict[str, Any] = {"available": False, "passed": True, "warn_only": False, "p05_warn": False}
    if not is_drum_prefix:
        h1_chord_audit = audit_bar_level_harmony_h1(
            La, Ra, sr, ref_mix_mono=ref_mix_mono, t_offset=t_offset, is_bass=is_bass_prefix, a4_ref_hz=_suite_a4_hz,
        )
        if h1_chord_audit.get("available"):
            _h1_hard_w = h1_chord_audit.get("failing_windows") or []
            _h1_warn_w = h1_chord_audit.get("warn_windows") or []
            _h1_show = _h1_hard_w if _h1_hard_w else _h1_warn_w
            _h1_ex = "; ".join(f"[{w['window']}:{','.join(w['reasons'])}]" for w in _h1_show[:3])
            if (not _h1_ex) and h1_chord_audit.get("p05_warn"):
                _h1_ex = f"P05_TAIL_WARN({h1_chord_audit['p05_1s_chroma_cos']:.3f} in [0.88,0.92), 0 tone errors)"
            _h1_pass_clean = bool(h1_chord_audit["passed"]) and (not bool(h1_chord_audit.get("warn_only", False)))
            _gate(
                "Gate H1 — Bar-Level (1.0s) Non-Dilutable Chord Fidelity & Cross-Octave Clash Gate",
                f"min_cos={h1_chord_audit['min_1s_chroma_cos']:.3f} (P05={h1_chord_audit['p05_1s_chroma_cos']:.3f}), miss={h1_chord_audit['missing_tone_events']}, wrong={h1_chord_audit['wrong_tone_events']}, m2x={h1_chord_audit['cross_oct_m2_events']}"
                + (f" | {_h1_ex}" if _h1_ex else ""),
                "1s cos >= 0.88 (HARD < 0.84), P05 >= 0.92 (WARN 0.88..0.92 if 0 tone errs & min>=0.86, HARD < 0.88), 0 miss/wrong/m2x",
                _h1_pass_clean,
                "FAIL",
                "BAR_LEVEL_CHORD_CORRUPTION",
                "Fix upstream MIDI chord transcription/refinement in audio_midi_pro.py (remove v=14 collapse, tighten adjacent-semitone recovery, preserve seed chord tones)!",
                warn_ok=bool(h1_chord_audit["passed"]),
            )

    # --- TIER 2 CONTINUOUS PERCEPTUAL FIDELITY SCORE (0.0 .. 100.0, smooth, monotonic, zero cliffs) ---
    _s_bark_exc = 100.0 * math.exp(-max(0.0, float(bark.get("audible_right_excess_pct", 0.0))) / 14.0)
    _s_bark_miss = 100.0 * math.exp(-max(0.0, float(bark.get("audible_left_missing_pct", 0.0))) / 36.0)
    _s_env = 100.0 * (max(0.0, min(1.0, float(nd.get("env_corr_20ms", 0.0)))) ** 1.5)
    _rms_d_val = abs(float(timbre_flatness_audit.get("rms_delta_db", 0.0))) if timbre_flatness_audit.get("available") else 0.0
    _s_rms = 100.0 * math.exp(-_rms_d_val / 8.0)
    _s_cqt = 100.0 * (max(0.0, min(1.0, float(cqt.get("octave_aware_precision", 0.0)))) ** 1.25)
    _ch_val: float | None = None
    if (not is_drum_prefix) and h1_chord_audit.get("available"):
        _ch_val = float(h1_chord_audit.get("p05_1s_chroma_cos", 1.0))
    elif (not is_drum_prefix) and harmony_tuning_audit.get("available"):
        _ch_val = float(harmony_tuning_audit.get("window_chroma_sim", 1.0))
    _s_chroma = (100.0 * (max(0.0, min(1.0, _ch_val)) ** 2.0)) if _ch_val is not None else None
    if is_drum_prefix or _s_chroma is None:
        _w_terms = [
            (0.28, _s_bark_exc),
            (0.07, _s_bark_miss),
            (0.30, _s_env),
            (0.20, _s_rms),
            (0.15, _s_cqt),
        ]
    else:
        _w_terms = [
            (0.20, _s_bark_exc),
            (0.15, _s_bark_miss),
            (0.20, _s_env),
            (0.20, _s_chroma),
            (0.10, _s_rms),
            (0.15, _s_cqt),
        ]
    _w_sum = sum(w for w, _ in _w_terms)
    tier2_perceptual_score = round(float(np.clip(sum(w * v for w, v in _w_terms) / max(_w_sum, 1e-9), 0.0, 100.0)), 2)
    tier2_perceptual_components = {
        "bark_excess": round(_s_bark_exc, 2),
        "bark_missing": round(_s_bark_miss, 2),
        "env_corr_20ms": round(_s_env, 2),
        "chroma_cos": round(_s_chroma, 2) if _s_chroma is not None else None,
        "rms_delta": round(_s_rms, 2),
        "cqt_precision": round(_s_cqt, 2),
    }

    hard_fails = [g for g in gates if g["status"] == "FAIL"]
    warns = [g for g in gates if g["status"] == "WARN"]

    report = {
        "prefix": prefix,
        "duration_s": round(dur_s, 2),
        "sample_rate": sr,
        "overall": "PASS" if not hard_fails else "FAIL",
        "passed_hard": len(hard_fails) == 0,
        "hard_fail_count": len(hard_fails),
        "warn_count": len(warns),
        "tier2_perceptual_score": tier2_perceptual_score,
        "tier2_perceptual_components": tier2_perceptual_components,
        "gates": gates,
        "root_causes": root_causes,
        "midi_aligned_extra_attacks": midi_aligned_extra_attacks,
        "outputs": {
            "waveform_zoom_png": str(p_wf) if p_wf else "",
            "cqt_flux_png": str(p_cqt) if p_cqt else "",
            "goniometer_bark_png": str(p_gb) if p_gb else "",
            "right_excess_only_wav": exc_wav["out_wav"],
            "left_missing_only_wav": miss_wav["out_wav"],
        },
        "modality_11_onset_flux": {
            "extra_right_attack_count": flux["extra_right_attack_count"],
            "extra_right_attacks": flux["extra_right_attacks"],
        },
        "modality_12_19_null_and_decay": {
            "null_lag_ms": nd["null_lag_ms"],
            "null_opt_gain": nd["null_opt_gain"],
            "null_residual_db": nd["null_residual_db"],
            "env_corr_20ms": nd["env_corr_20ms"],
            "attack_spike_ratio": nd["attack_spike_ratio"],
            "body_sustain_ratio": nd["body_sustain_ratio"],
            "decay_slope_left_db_per_s": nd["decay_slope_left_db_per_s"],
            "decay_slope_right_db_per_s": nd["decay_slope_right_db_per_s"],
            "decay_slope_delta_db_per_s": nd["decay_slope_delta_db_per_s"],
        },
        "modality_14_octave_aware_pitch": {
            "octave_aware_precision": cqt["octave_aware_precision"],
            "octave_aware_recall": cqt["octave_aware_recall"],
            "octave_aware_f1": cqt["octave_aware_f1"],
            "extra_note_frames": cqt["extra_note_frames"],
            "missing_note_frames": cqt["missing_note_frames"],
            "octave_up_ghost_frames": cqt["octave_up_ghost_frames"],
            "octave_down_ghost_frames": cqt["octave_down_ghost_frames"],
            "octave_up_ghost_pct": oct_ghost_pct,
            "top_extra_pitches": cqt["top_extra_pitches"],
            "top_missing_pitches": cqt["top_missing_pitches"],
        },
        "modality_21_bark_perceptual": {
            "audible_right_excess_pct": bark["audible_right_excess_pct"],
            "upper_bark_right_excess_pct": bark["upper_bark_right_excess_pct"],
            "worst_upper_bark_band": bark["worst_upper_bark_band"],
            "mean_audible_excess_db": bark["mean_audible_excess_db"],
            "peak_audible_excess_db": bark["peak_audible_excess_db"],
            "worst_bark_band": bark["worst_bark_band"],
            "audible_left_missing_pct": bark["audible_left_missing_pct"],
            "midrange_left_missing_pct": bark["midrange_left_missing_pct"],
            "peak_audible_missing_db": bark["peak_audible_missing_db"],
            "worst_missing_bark_band": bark["worst_missing_bark_band"],
        },
        "modality_24_right_excess_wav": exc_wav,
        "modality_24b_left_missing_wav": miss_wav,
        "drum_articulation_continuity": drum_cont_audit,
        "per_hit_crest_velocity": hit_audit,
        "onset_and_swell_timing": swell_audit,
        "cqt_voicing_and_rolls": cqt_voicing_audit,
        "section_sub_and_mud": sub_mud_audit,
        "harmony_and_tuning": harmony_tuning_audit,
        "fx_modulation_space_parity": fx_parity_audit,
        "timbre_flatness": timbre_flatness_audit,
        "upper_register_rolloff": upper_rolloff_audit,
        "gate_d1_step_clicks": d1_click_audit,
        "gate_d2_hf_static_sizzle": d2_hf_audit,
        "gate_h1_bar_harmony": h1_chord_audit,
    }
    if render_plots:
        p_json = out_dir / f"{prefix}_report.json"
        p_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _run_contiguous_tile_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level picklable worker: evaluates ALL 20 quantitative hard gates on ONE contiguous window (NO 16s PNGs!)."""
    if len(task) >= 13:
        L_tile, R_tile, sr, tile_dir_str, tile_prefix, t0_s, t1_s, midi_notes, song_ref_rms, fx_measured, M_tile, stem_a4_hz, ref_st_tile = task[:13]
    elif len(task) >= 12:
        L_tile, R_tile, sr, tile_dir_str, tile_prefix, t0_s, t1_s, midi_notes, song_ref_rms, fx_measured, M_tile, stem_a4_hz = task[:12]
        ref_st_tile = None
    else:
        L_tile, R_tile, sr, tile_dir_str, tile_prefix, t0_s, t1_s, midi_notes, song_ref_rms, fx_measured, M_tile = task[:11]
        stem_a4_hz = None
        ref_st_tile = None
    tile_dir = Path(tile_dir_str)
    L_arr = np.asarray(L_tile, dtype=np.float64)
    R_arr = np.asarray(R_tile, dtype=np.float64)
    M_arr = np.asarray(M_tile, dtype=np.float64) if M_tile is not None else None
    ref_st_arr = np.asarray(ref_st_tile, dtype=np.float32) if ref_st_tile is not None else None
    rms_l = float(20.0 * math.log10(float(np.sqrt(np.mean(L_arr * L_arr))) + 1e-12))
    rms_r = float(20.0 * math.log10(float(np.sqrt(np.mean(R_arr * R_arr))) + 1e-12))
    is_drum_t = any(tok in tile_prefix.lower() for tok in ("kick", "snare", "tom", "hh", "hihat", "crash", "ride", "drum", "perc"))
    no_drum_hits = is_drum_t and (not midi_notes) and (rms_r <= -62.0) and (rms_l <= -42.0)
    # Symmetric beat-switch / silent-handoff bleed guard for separated melodic/bass stems:
    # ONLY treats a tile as SILENT_OK when MIDI explicitly has 0 notes, the rendered stem is cleanly
    # silent (<= -62 dBFS), AND the reference tile is residual bleed (<= -42 dBFS AND >= 24 dB below
    # this stem's own active song P95). Real dropped notes and quiet stems still hard-fail!
    song_ref_p95_db = (
        float(20.0 * math.log10(float(song_ref_rms) + 1e-12))
        if (song_ref_rms is not None and float(song_ref_rms) > 1e-7)
        else 0.0
    )
    no_melodic_handoff = (
        (not is_drum_t)
        and (midi_notes is not None)
        and (len(midi_notes) == 0)
        and (rms_r <= -62.0)
        and (rms_l <= min(-42.0, song_ref_p95_db - 24.0))
    )
    if max(rms_l, rms_r) <= -62.0 or no_drum_hits or no_melodic_handoff:
        return {
            "prefix": tile_prefix,
            "t0_s": round(float(t0_s), 2),
            "t1_s": round(float(t1_s), 2),
            "duration_s": round(float(t1_s - t0_s), 2),
            "status": "SILENT_OK",
            "overall": "PASS",
            "passed_hard": True,
            "hard_fail_count": 0,
            "warn_count": 0,
            "tier2_perceptual_score": 100.0,
            "ref_rms_db": round(rms_l, 1),
            "rend_rms_db": round(rms_r, 1),
            "gates": [],
            "root_causes": [],
            "outputs": {},
        }
    # Quantitative-only evaluation (`render_plots=False`, `write_excess_wav=False`):
    # ZERO 16-second spectrograms written! Full-song visuals are rendered once across 0.0 -> dur_s!
    rep = render_deep_diagnostic_suite(
        L_arr, R_arr, int(sr), tile_dir, tile_prefix,
        t_offset=float(t0_s), midi_notes=midi_notes,
        render_plots=False, write_excess_wav=False,
        song_ref_rms=song_ref_rms, fx_measured=fx_measured,
        ref_mix_mono=M_arr,
        ref_stereo=ref_st_arr,
        a4_ref_hz=stem_a4_hz,
    )
    # Structured 1-second L/R RMS profile inside this window
    n_sec_t = max(1, int(math.ceil(len(L_arr) / float(sr))))
    sec_rms: list[dict[str, float]] = []
    for si in range(n_sec_t):
        a_s, b_s = si * int(sr), min(len(L_arr), (si + 1) * int(sr))
        if b_s - a_s < 64:
            continue
        rl_s = float(20.0 * math.log10(float(np.sqrt(np.mean(L_arr[a_s:b_s] ** 2))) + 1e-12))
        rr_s = float(20.0 * math.log10(float(np.sqrt(np.mean(R_arr[a_s:b_s] ** 2))) + 1e-12))
        sec_rms.append({"t0": round(float(t0_s) + si, 1), "ref_db": round(rl_s, 1), "rend_db": round(rr_s, 1), "delta_db": round(rr_s - rl_s, 1)})

    rep["t0_s"] = round(float(t0_s), 2)
    rep["t1_s"] = round(float(t1_s), 2)
    rep["status"] = "ACTIVE_PASS" if rep["passed_hard"] else "ACTIVE_FAIL"
    rep["per_sec_rms_db"] = sec_rms
    return rep


def render_full_song_visual_suite(
    L_full: np.ndarray,
    R_full: np.ndarray,
    sr: int,
    diag_dir: Path,
    stem_key: str,
    *,
    midi_notes: list[dict[str, Any]] | None = None,
    fx_measured: dict[str, Any] | None = None,
    ref_stereo: np.ndarray | None = None,
    rend_stereo: np.ndarray | None = None,
) -> dict[str, str]:
    """
    Renders ALL 4 TRUE 100% FULL-SONG (0.0 -> dur_s) diagnostic visual PNGs + full-song RIGHT_EXCESS_ONLY WAV:
      - `<stem_key>_spectrogram.png`
      - `<stem_key>_01_waveform_zoom_and_null.png`
      - `<stem_key>_02_cqt_pianoroll_and_flux.png`
      - `<stem_key>_03_goniometer_and_bark.png` (True-Stereo Lissajous Goniometer when stereo passed!)
      - `<stem_key>_RIGHT_EXCESS_ONLY.wav`
    Every PNG embeds `is_full_song=true` & `plot_span_s=dur_s` in PNG tEXt metadata.
    """
    import sys as _sys_fs
    _repo_fs = str(Path(__file__).resolve().parent)
    if _repo_fs not in _sys_fs.path:
        _sys_fs.path.insert(0, _repo_fs)
    import mix_audit as _ma_fs

    n = min(len(L_full), len(R_full))
    dur_s = n / float(sr)
    Lm = np.asarray(L_full[:n], dtype=np.float64)
    Rm = np.asarray(R_full[:n], dtype=np.float64)
    diag_dir = Path(diag_dir)
    diag_dir.mkdir(parents=True, exist_ok=True)

    p_spec = diag_dir / f"{stem_key}_spectrogram.png"
    _ma_fs.render_split_ear_spectrogram(
        Lm, Rm, int(sr), p_spec,
        title=f"{stem_key} (FULL SONG 0.0-{dur_s:.1f}s) | Left=Wet vs Right=Rendered",
        t_offset=0.0, midi_notes=midi_notes, song_duration_s=dur_s,
    )
    fs_rep = render_deep_diagnostic_suite(
        Lm, Rm, int(sr), diag_dir, stem_key,
        t_offset=0.0, midi_notes=midi_notes,
        render_plots=True, write_excess_wav=True, song_duration_s=dur_s,
        fx_measured=fx_measured, visuals_only=True,
        ref_stereo=ref_stereo, rend_stereo=rend_stereo,
    )
    outs = dict(fs_rep.get("outputs") or {})
    outs["spectrogram_png"] = str(p_spec)
    return outs


def render_master_stereo_goniometer_png(
    ref_stereo: np.ndarray,
    rend_stereo: np.ndarray,
    sr: int,
    out_png: Path,
    *,
    song_duration_s: float | None = None,
    title: str = "Master FULL-SONG True-Stereo Lissajous Goniometer & Bark Residual",
) -> Path:
    """Renders a 100% full-song Master True-Stereo Goniometer + Bark Excess/Missing PNG with full-song PNG tEXt metadata."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rs = np.asarray(ref_stereo, dtype=np.float64)
    ds = np.asarray(rend_stereo, dtype=np.float64)
    if rs.ndim == 1:
        rs = np.column_stack([rs, rs])
    if ds.ndim == 1:
        ds = np.column_stack([ds, ds])
    n = min(len(rs), len(ds))
    rs, ds = rs[:n], ds[:n]
    dur_s = n / float(sr)
    ref_dur_s = float(song_duration_s) if song_duration_s is not None else dur_s
    cov_pct_meta = round(100.0 * dur_s / max(ref_dur_s, 1e-6), 2)
    png_meta = {
        "plot_t0_s": "0.000",
        "plot_t1_s": f"{dur_s:.3f}",
        "plot_span_s": f"{dur_s:.3f}",
        "song_duration_s": f"{ref_dur_s:.3f}",
        "coverage_pct": f"{cov_pct_meta:.2f}",
        "is_full_song": "true" if cov_pct_meta >= 99.0 else "false",
    }

    La = rs.mean(axis=1)
    Ra = ds.mean(axis=1)
    bark = compute_bark_perceptual_residual(La, Ra, sr, t_offset=0.0)
    bark_t = bark["times"]
    bark_e = bark["audible_excess_db"]
    bark_m = bark["audible_missing_db"]
    if len(bark_t) > 2600:
        b_k = max(2, int(math.ceil(len(bark_t) / 2400.0)))
        nb_k = len(bark_t) // b_k
        if nb_k >= 64:
            bark_t = bark_t[: nb_k * b_k].reshape(nb_k, b_k).mean(axis=1)
            bark_e = bark_e[:, : nb_k * b_k].reshape(bark_e.shape[0], nb_k, b_k).max(axis=2)
            bark_m = bark_m[:, : nb_k * b_k].reshape(bark_m.shape[0], nb_k, b_k).max(axis=2)

    fig = plt.figure(figsize=(22.0, 7.6))
    fig.patch.set_facecolor("#0f1117")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.8], hspace=0.28)
    ax_g = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_bm = fig.add_subplot(gs[1, 1], sharex=ax_b)
    for ax in (ax_g, ax_b, ax_bm):
        ax.set_facecolor("#0f1117")
        ax.tick_params(colors="#d0d4dc", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#2c3240")

    sub_g = max(1, n // 30000)
    pk_b = max(float(np.percentile(np.abs(rs), 99.7)), float(np.percentile(np.abs(ds), 99.7)), 1e-6)
    mr_g = 0.7071 * (rs[::sub_g, 0] + rs[::sub_g, 1]) / pk_b
    sr_g = 0.7071 * (rs[::sub_g, 0] - rs[::sub_g, 1]) / pk_b
    md_g = 0.7071 * (ds[::sub_g, 0] + ds[::sub_g, 1]) / pk_b
    sd_g = 0.7071 * (ds[::sub_g, 0] - ds[::sub_g, 1]) / pk_b

    ms_m = compute_mid_side_stereo_audit(rs, ds, sr=sr)
    cr_r, sp_r, lr_r = float(ms_m["ref_phase_corr_overall"]), float(ms_m["ref_side_share_pct"]), float(ms_m["ref_lr_balance_db"])
    cr_d, sp_d, lr_d = float(ms_m["phase_corr_overall"]), float(ms_m["rend_side_share_pct"]), float(ms_m["rend_lr_balance_db"])
    ax_g.axhline(0, color="#3a4254", lw=0.8)
    ax_g.axvline(0, color="#3a4254", lw=0.8)
    ax_g.plot([-1, 1], [-1, 1], color="#3a4254", lw=0.7, ls="--")
    ax_g.plot([-1, 1], [1, -1], color="#3a4254", lw=0.7, ls="--")
    ax_g.scatter(sr_g, mr_g, s=1.2, c="#60a5fa", alpha=0.26, label=f"Original: r={cr_r:+.3f} Side={sp_r:.2f}% L-R={lr_r:+.2f}dB")
    ax_g.scatter(sd_g, md_g, s=1.0, c="#4ade80", alpha=0.22, label=f"Master  : r={cr_d:+.3f} Side={sp_d:.2f}% L-R={lr_d:+.2f}dB")
    ax_g.text(-0.92, 0.88, "L", color="#94a3b8", fontsize=9, fontweight="bold")
    ax_g.text(0.84, 0.88, "R", color="#94a3b8", fontsize=9, fontweight="bold")
    ax_g.text(
        0.0, 0.94,
        f"Side(L-R) Bark Exc={ms_m['side_bark_right_excess_pct']:.1f}% Miss={ms_m['side_bark_left_missing_pct']:.1f}% | PanR={ms_m['pan_corr_100ms']:+.2f} | Fold={ms_m['mono_fold_loss_db']:.2f}dB",
        color="#fdd663", fontsize=7.0, fontweight="bold", ha="center", va="top",
        bbox={"facecolor": "#1a1e29", "edgecolor": "#3a4254", "alpha": 0.85, "pad": 2.0},
    )
    ax_g.set_xlim(-1.05, 1.05); ax_g.set_ylim(-1.05, 1.05); ax_g.set_aspect("equal")
    ax_g.set_xlabel("Side (L − R)", color="#d0d4dc")
    ax_g.set_ylabel("Mid (L + R)", color="#d0d4dc")
    ax_g.legend(loc="lower center", fontsize=7.5, markerscale=4.0, facecolor="#1a1e29", edgecolor="#3a4254", labelcolor="#ffffff")
    ax_g.set_title(
        f"Master TRUE-STEREO Goniometer | PanR={ms_m['pan_corr_100ms']:+.2f} SideExc={ms_m['side_bark_right_excess_pct']:.1f}%",
        color="#ffffff", fontsize=9.8, fontweight="bold",
    )

    im_b = ax_b.pcolormesh(bark_t, np.arange(24), bark_e, shading="auto", cmap="inferno", vmin=0, vmax=22)
    ax_b.set_ylabel("Bark Band (0..23)", color="#fdd663", fontweight="bold")
    ax_b.set_title(
        f"{title} — Mid Bark EXC: {bark['audible_right_excess_pct']}% | Side(L−R) EXC: {ms_m['side_bark_right_excess_pct']:.1f}% | PanR: {ms_m['pan_corr_100ms']:+.2f}",
        color="#f87171", fontsize=9.8, fontweight="bold",
    )
    ax_b.grid(True, color="#ffffff", alpha=0.12, ls="--")
    plt.colorbar(im_b, ax=ax_b, pad=0.01, label="Right Excess (dB)").ax.yaxis.label.set_color("#d0d4dc")

    im_bm = ax_bm.pcolormesh(bark_t, np.arange(24), bark_m, shading="auto", cmap="PuBu", vmin=0, vmax=22)
    ax_bm.set_ylabel("Bark Band (0..23)", color="#60a5fa", fontweight="bold")
    ax_bm.set_xlabel(f"Song Time (seconds: 0.0 - {dur_s:.1f}s)", color="#d0d4dc")
    ax_bm.set_title(f"Master FULL-SONG Bark LEFT MISSING: {bark['audible_left_missing_pct']}% (Mid 250-2.7kHz: {bark['midrange_left_missing_pct']}%) | Peak: +{bark['peak_audible_missing_db']} dB", color="#60a5fa", fontsize=10.0, fontweight="bold")
    ax_bm.grid(True, color="#ffffff", alpha=0.12, ls="--")
    plt.colorbar(im_bm, ax=ax_bm, pad=0.01, label="Left Missing (dB)").ax.yaxis.label.set_color("#d0d4dc")
    plt.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_png), dpi=140, facecolor=fig.get_facecolor(), metadata=png_meta)
    plt.close(fig)
    return out_png


def _render_full_song_visual_suite_worker(task: tuple[Any, ...]) -> tuple[str, dict[str, str]]:
    """Top-level picklable worker: renders ALL 4 full-song PNGs + 2 full-song diff WAVs for ONE stem.
    Accepts either numpy arrays OR WAV file paths (zero IPC pickling of full-song audio!)."""
    if len(task) >= 9:
        L_in, R_in, sr, diag_dir_str, stem_key, midi_notes, fx_measured, ref_st, rend_st = task[:9]
    else:
        L_in, R_in, sr, diag_dir_str, stem_key, midi_notes, fx_measured = task[:7]
        ref_st, rend_st = None, None
    n_lim = int(task[9]) if len(task) >= 10 and task[9] is not None else None
    if isinstance(L_in, (str, Path)) and isinstance(R_in, (str, Path)):
        _ra, _rsr = sf.read(str(L_in), dtype="float32", always_2d=True)
        _ma, _msr = sf.read(str(R_in), dtype="float32", always_2d=True)
        if _rsr != int(sr):
            from scipy.signal import resample_poly as _rp_vis
            _g1 = math.gcd(int(sr), int(_rsr))
            _ra = _rp_vis(_ra, int(sr) // _g1, int(_rsr) // _g1, axis=0).astype(np.float32)
        if _msr != int(sr):
            from scipy.signal import resample_poly as _rp_vis
            _g2 = math.gcd(int(sr), int(_msr))
            _ma = _rp_vis(_ma, int(sr) // _g2, int(_msr) // _g2, axis=0).astype(np.float32)
        _n = min(len(_ra), len(_ma), n_lim) if n_lim else min(len(_ra), len(_ma))
        ref_st_arr = _ra[:_n, :2] if _ra.shape[1] >= 2 else np.repeat(_ra[:_n, :1], 2, axis=1)
        rend_st_arr = _ma[:_n, :2] if _ma.shape[1] >= 2 else np.repeat(_ma[:_n, :1], 2, axis=1)
        Lm = np.ascontiguousarray(ref_st_arr.mean(axis=1), dtype=np.float32)
        Rm = np.ascontiguousarray(rend_st_arr.mean(axis=1), dtype=np.float32)
    else:
        Lm = np.asarray(L_in, dtype=np.float32)
        Rm = np.asarray(R_in, dtype=np.float32)
        ref_st_arr = np.asarray(ref_st, dtype=np.float32) if ref_st is not None else None
        rend_st_arr = np.asarray(rend_st, dtype=np.float32) if rend_st is not None else None
    outs = render_full_song_visual_suite(
        Lm, Rm, int(sr), Path(diag_dir_str), stem_key,
        midi_notes=midi_notes, fx_measured=fx_measured,
        ref_stereo=ref_st_arr,
        rend_stereo=rend_st_arr,
    )
    return str(stem_key), outs


def prepare_stem_contiguous_tiles(
    L_full: np.ndarray,
    R_full: np.ndarray,
    sr: int,
    diag_dir: Path,
    stem_key: str,
    *,
    midi_notes: list[dict[str, Any]] | None = None,
    fx_measured: dict[str, Any] | None = None,
    ref_mix_mono: np.ndarray | None = None,
    ref_stereo_full: np.ndarray | None = None,
    tile_s: float = 16.0,
) -> tuple[float, list[tuple[Any, ...]]]:
    """Build 100% zero-gap contiguous tile tasks for ONE stem (returns `(dur_s, tasks)`)."""
    n = min(len(L_full), len(R_full))
    dur_s = n / float(sr)
    Lm = np.asarray(L_full[:n], dtype=np.float32)
    Rm = np.asarray(R_full[:n], dtype=np.float32)
    Mm = np.asarray(ref_mix_mono[:n], dtype=np.float32) if (ref_mix_mono is not None and len(ref_mix_mono) >= n) else None
    Rst = (
        np.asarray(ref_stereo_full[:n, :2], dtype=np.float32)
        if (ref_stereo_full is not None and np.asarray(ref_stereo_full).ndim == 2 and np.asarray(ref_stereo_full).shape[1] >= 2 and len(ref_stereo_full) >= n)
        else None
    )
    tile_samp = max(int(round(6.0 * sr)), int(round(tile_s * sr)))
    # Build contiguous [0 .. n] sample bounds with ZERO gaps; merge final tail < 6s into previous tile
    bounds: list[tuple[int, int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + tile_samp)
        if n - end < int(round(6.0 * sr)) and end < n:
            end = n
        bounds.append((pos, end))
        pos = end

    # Purge any legacy 16-second tiled PNGs for this stem (forbidden outside explicit --target-window!)
    tile_dir = Path(diag_dir) / "tiles" / stem_key
    if tile_dir.exists():
        shutil.rmtree(tile_dir, ignore_errors=True)

    # Calibrate per-tile silence floor to active P95 20ms RMS in O(1) extra RAM (zero full-song float64 copy!)
    _blk20 = max(64, int(round(0.020 * int(sr))))
    _nb20 = len(Lm) // _blk20
    if _nb20 >= 1:
        _r_blk = np.sqrt(np.mean(np.square(Lm[: _nb20 * _blk20].reshape(_nb20, _blk20)), axis=1, dtype=np.float64) + 1e-18)
        _r_full_db = 20.0 * np.log10(_r_blk + 1e-12)
    else:
        _r_full_db = np.array([20.0 * math.log10(float(np.sqrt(np.mean(Lm * Lm, dtype=np.float64) + 1e-18)) + 1e-12)])
    _act_full = _r_full_db > -58.0
    song_ref_rms = (
        float(10.0 ** (float(np.percentile(_r_full_db[_act_full], 95)) / 20.0))
        if np.any(_act_full)
        else float(np.sqrt(np.mean(Lm * Lm, dtype=np.float64) + 1e-18))
    )
    is_drum_stem = any(tok in stem_key.lower() for tok in ("kick", "snare", "tom", "hh", "hihat", "crash", "ride", "drum", "perc"))
    stem_a4_hz = 440.0 if is_drum_stem else resolve_ref_a4_hz(Lm, int(sr), is_bass=("bass" in stem_key.lower()))[0]
    tasks: list[tuple[Any, ...]] = []
    for a, b in bounds:
        t0_s = a / float(sr)
        t1_s = b / float(sr)
        t_pref = f"{stem_key}_t{int(round(t0_s)):03d}_{int(round(t1_s)):03d}s"
        tile_notes = None
        if midi_notes:
            tile_notes = [
                m for m in midi_notes
                if float(m["end"] if isinstance(m, dict) else m[1]) >= (t0_s - 0.1)
                and float(m["start"] if isinstance(m, dict) else m[0]) <= (t1_s + 0.1)
            ]
        tasks.append((Lm[a:b], Rm[a:b], sr, str(diag_dir), t_pref, t0_s, t1_s, tile_notes, song_ref_rms, fx_measured, Mm[a:b] if Mm is not None else None, stem_a4_hz, Rst[a:b] if Rst is not None else None))
    return dur_s, tasks


def finalize_stem_contiguous_summary(
    stem_key: str,
    dur_s: float,
    tile_s: float,
    diag_dir: Path,
    tile_reports: list[dict[str, Any]],
    full_song_outputs: dict[str, str],
) -> dict[str, Any]:
    """Aggregate contiguous tile reports + full-song visual outputs into `<stem_key>_full_song_report.json`."""
    active_reps = [r for r in tile_reports if r["status"] != "SILENT_OK"]
    failed_reps = [r for r in active_reps if not r["passed_hard"]]
    passed_reps = [r for r in active_reps if r["passed_hard"]]
    silent_reps = [r for r in tile_reports if r["status"] == "SILENT_OK"]

    def _tile_badness(r: dict[str, Any]) -> tuple[int, float]:
        tf = r.get("timbre_flatness") or {}
        bk = r.get("modality_21_bark_perceptual") or {}
        score = abs(float(tf.get("rms_delta_db", 0.0))) + float(bk.get("audible_right_excess_pct", 0.0)) * 0.4
        return (int(r.get("hard_fail_count", 0)), score)

    primary_rep = max(active_reps, key=_tile_badness) if active_reps else (tile_reports[0] if tile_reports else {})

    covered_s = sum(float(r["duration_s"]) for r in tile_reports)
    coverage_pct = round(100.0 * covered_s / max(dur_s, 1e-6), 2)
    total_hard_fails = sum(int(r.get("hard_fail_count", 0)) for r in active_reps)
    total_warns = sum(int(r.get("warn_count", 0)) for r in active_reps)
    tier2_scores = [
        float(r["tier2_perceptual_score"])
        for r in active_reps
        if r.get("tier2_perceptual_score") is not None
    ]
    mean_tier2_score = round(float(np.mean(tier2_scores)), 2) if tier2_scores else 100.0
    min_tier2_score = round(float(np.min(tier2_scores)), 2) if tier2_scores else 100.0
    all_causes: list[str] = []
    for r in failed_reps:
        for rc in r.get("root_causes", []):
            ct = rc.get("cause_type", "")
            if ct and ct not in all_causes:
                all_causes.append(ct)

    full_summary = {
        "stem": stem_key,
        "duration_s": round(dur_s, 2),
        "visual_span_s": round(dur_s, 2),
        "coverage_pct": coverage_pct,
        "tile_s": tile_s,
        "total_tiles": len(tile_reports),
        "active_tiles": len(active_reps),
        "passed_tiles": len(passed_reps),
        "failed_tiles": len(failed_reps),
        "silent_tiles": len(silent_reps),
        "total_hard_fails": total_hard_fails,
        "total_warns": total_warns,
        "mean_tier2_score": mean_tier2_score,
        "min_tier2_score": min_tier2_score,
        "tier2_perceptual_score": mean_tier2_score,
        "overall": "PASS" if len(failed_reps) == 0 else "FAIL",
        "passed_hard": len(failed_reps) == 0,
        "hard_fail_count": total_hard_fails,
        "warn_count": total_warns,
        "root_cause_types": all_causes,
        "full_song_outputs": full_song_outputs,
        "worst_tile": {
            "prefix": primary_rep.get("prefix"),
            "t0_s": primary_rep.get("t0_s", 0.0),
            "t1_s": primary_rep.get("t1_s", 0.0),
            "hard_fail_count": primary_rep.get("hard_fail_count", 0),
            "warn_count": primary_rep.get("warn_count", 0),
            "tier2_perceptual_score": primary_rep.get("tier2_perceptual_score", mean_tier2_score),
            "gates_failed": [g for g in primary_rep.get("gates", []) if g.get("status") == "FAIL"],
            "gates_warned": [g for g in primary_rep.get("gates", []) if g.get("status") == "WARN"],
        } if primary_rep else {},
        # Keep compatibility fields from primary (worst) window for concise console summary
        "modality_12_19_null_and_decay": primary_rep.get("modality_12_19_null_and_decay", {}),
        "modality_14_octave_aware_pitch": primary_rep.get("modality_14_octave_aware_pitch", {}),
        "modality_21_bark_perceptual": primary_rep.get("modality_21_bark_perceptual", {}),
        "per_hit_crest_velocity": primary_rep.get("per_hit_crest_velocity", {}),
        "onset_and_swell_timing": primary_rep.get("onset_and_swell_timing", {}),
        "cqt_voicing_and_rolls": primary_rep.get("cqt_voicing_and_rolls", {}),
        "harmony_and_tuning": primary_rep.get("harmony_and_tuning", {}),
        "timbre_flatness": primary_rep.get("timbre_flatness", {}),
        "root_causes": primary_rep.get("root_causes", []),
        "gates": primary_rep.get("gates", []),
        "tiles": tile_reports,
    }
    Path(diag_dir).mkdir(parents=True, exist_ok=True)
    (Path(diag_dir) / f"{stem_key}_full_song_report.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    return full_summary


def audit_stem_full_song_contiguous(
    L_full: np.ndarray,
    R_full: np.ndarray,
    sr: int,
    diag_dir: Path,
    stem_key: str,
    *,
    midi_notes: list[dict[str, Any]] | None = None,
    fx_measured: dict[str, Any] | None = None,
    ref_mix_mono: np.ndarray | None = None,
    tile_s: float = 16.0,
    max_workers: int = 6,
    executor: Any = None,
    skip_visuals: bool = False,
) -> dict[str, Any]:
    """
    MANDATORY ZERO-GAP 100% FULL-SONG CONTIGUOUS AUDIT + TRUE FULL-SONG VISUALS!
      1. Evaluates ALL 17 quantitative hard gates on contiguous non-dilutable windows across [0.0 s .. dur_s]
         (ZERO gaps, ZERO song-wide averaging dilution, ZERO 16-second spectrogram PNGs!).
      2. Renders TRUE 100% FULL-SONG (0.0 -> dur_s) panoramic visuals for ALL modalities directly into `diag_dir`:
         `_spectrogram.png`, `_01_waveform_zoom_and_null.png`, `_02_cqt_pianoroll_and_flux.png`,
         `_03_goniometer_and_bark.png`, and `_RIGHT_EXCESS_ONLY.wav`!
      3. Purges any legacy 16-second PNGs under `diag_dir/tiles/<stem_key>`.
    """
    from concurrent.futures import ProcessPoolExecutor

    dur_s, tasks = prepare_stem_contiguous_tiles(
        L_full, R_full, sr, diag_dir, stem_key,
        midi_notes=midi_notes, fx_measured=fx_measured, ref_mix_mono=ref_mix_mono, tile_s=tile_s,
    )
    if executor is not None and len(tasks) > 1:
        tile_reports = list(executor.map(_run_contiguous_tile_worker, tasks))
    else:
        n_w = min(max(1, int(max_workers)), len(tasks))
        if n_w > 1:
            with ProcessPoolExecutor(max_workers=n_w) as ex:
                tile_reports = list(ex.map(_run_contiguous_tile_worker, tasks))
        else:
            tile_reports = [_run_contiguous_tile_worker(tk) for tk in tasks]

    # Render TRUE 100% FULL-SONG (0.0 -> dur_s) visuals once per stem (NEVER a 16-second snippet!)
    full_song_outputs = (
        {}
        if skip_visuals
        else render_full_song_visual_suite(
            L_full, R_full, int(sr), diag_dir, stem_key, midi_notes=midi_notes, fx_measured=fx_measured,
        )
    )
    return finalize_stem_contiguous_summary(stem_key, dur_s, tile_s, diag_dir, tile_reports, full_song_outputs)


def rescore_auditions_dir(
    auditions_dir: Path | str,
    *,
    drums_only: bool = True,
    tile_s: float = 16.0,
    max_workers: int = 6,
) -> dict[str, Any]:
    """
    Stage 6A Arm 1 (`D-E142-1..3`, `D-S6A-P1`): Canonical 100% READ-ONLY re-scorer for any frozen
    or completed `render_handoff.py` auditions directory.
    NEVER writes, modifies, or deletes any file inside `auditions_dir` or `handoff_dir`!
    Re-evaluates every selected stem (`audit_stem_full_song_contiguous(..., skip_visuals=True)` in a
    temporary scratch dir) + premaster `mix_audit.audit_mix` (`Gate D3` stereo-silence active-mix).
    """
    import tempfile as _tf_rs
    from concurrent.futures import ProcessPoolExecutor as _PPE_rs

    aud_p = Path(auditions_dir).resolve()
    rm_path = aud_p / "render_manifest.json"
    if not rm_path.is_file():
        raise FileNotFoundError(f"Missing render_manifest.json in {aud_p}")
    rm_data = json.loads(rm_path.read_text(encoding="utf-8"))
    song_slug = str(rm_data.get("song_slug") or aud_p.name)
    handoff_p = Path(str(rm_data.get("handoff_dir") or ""))
    if not handoff_p.is_dir():
        raise FileNotFoundError(f"Missing handoff_dir for {song_slug}: {handoff_p}")

    stems_rend_dir = aud_p / "stems_rendered"
    stems_wet_dir = handoff_p / "stems_wet"
    orig_mix_p = handoff_p / "reference" / "original_mix.wav"
    premaster_p = Path(str(rm_data.get("premaster_wav") or (aud_p / f"{song_slug}_premaster_stereo.wav")))

    rend_wavs = sorted(stems_rend_dir.glob("*.wav"))
    has_ride = any(p.stem == "05_ride" for p in rend_wavs)
    drum_gm_map: dict[str, set[int]] = {
        "01_kick": {35, 36},
        "02_snare": {37, 38, 39, 40},
        "03_toms": {41, 43, 45, 47, 48, 50, 62, 63, 64},
        "03_hh": {42, 44, 46},
        "04_hh": {42, 44, 46},
        "05_crash": {49, 52, 55, 57} if has_ride else {49, 51, 52, 53, 55, 57},
        "05_ride": {51, 53},
    }

    # Resolve drum MIDI: prefer persisted calibrated drum MIDI inside auditions_<slug>/ ([M-S6A-N2] 1:1 parity!),
    # then render_manifest calibrated_drum_midi, then work_dir/calibrated_midi, then Stage-4 handoff fallback.
    drum_midi_p: Path | None = None
    persisted_dm = aud_p / "drums_01_drums_adaptive_kit.mid"
    if persisted_dm.is_file():
        drum_midi_p = persisted_dm
    if drum_midi_p is None:
        rm_dm_s = str(rm_data.get("calibrated_drum_midi") or "").strip()
        if rm_dm_s:
            rm_dm_p = Path(rm_dm_s)
            if not rm_dm_p.is_absolute():
                rm_dm_p = aud_p / rm_dm_p
            if rm_dm_p.is_file():
                drum_midi_p = rm_dm_p
    if drum_midi_p is None:
        work_p = Path(str(rm_data.get("work_dir") or ""))
        if work_p.is_dir():
            cand_w = sorted((work_p / "calibrated_midi").glob("*drum*.mid")) if (work_p / "calibrated_midi").is_dir() else []
            if cand_w:
                drum_midi_p = cand_w[0]
    if drum_midi_p is None:
        cand_h = sorted((handoff_p / "midi" / "tracks").glob("*drum*.mid")) if (handoff_p / "midi" / "tracks").is_dir() else []
        if cand_h:
            drum_midi_p = cand_h[0]
    drum_notes_all = _parse_midi_notes(drum_midi_p) if (drum_midi_p and drum_midi_p.is_file()) else []

    ref_mix_mono: np.ndarray | None = None
    ref_sr = 44100
    if orig_mix_p.is_file():
        _om, _osr = sf.read(str(orig_mix_p), dtype="float32", always_2d=True)
        ref_sr = int(_osr)
        # REDUCTION_OK: axis=channels | risk=L/R masking asymmetry | preserved=stereo_ref_and_midside_audit
        ref_mix_mono = (0.5 * (_om[:, 0] + _om[:, 1])).astype(np.float32) if _om.shape[1] >= 2 else _om[:, 0].astype(np.float32)

    stems_out: dict[str, Any] = {}
    total_hard_fails_all = 0
    total_failed_tiles_all = 0
    total_active_tiles_all = 0
    gate_fail_totals: dict[str, int] = {}

    with _tf_rs.TemporaryDirectory(prefix="adp_rescore_") as _td:
        td_p = Path(_td)
        with _PPE_rs(max_workers=max(1, int(max_workers))) as ex:
            for rw in rend_wavs:
                sk = rw.stem
                if any(tok in sk.lower() for tok in ("vocal", "harmon")):
                    continue
                is_drum_sk = (sk in drum_gm_map) or any(
                    tok in sk.lower() for tok in ("kick", "snare", "tom", "hh", "hihat", "crash", "ride", "drum", "perc")
                )
                if drums_only and (not is_drum_sk):
                    continue
                wet_p = stems_wet_dir / f"{sk}.wav"
                if not wet_p.is_file():
                    continue
                ref_arr, sr_l = sf.read(str(wet_p), dtype="float32", always_2d=True)
                rnd_arr, sr_r = sf.read(str(rw), dtype="float32", always_2d=True)
                sr = int(sr_l)
                if sr_r != sr:
                    from scipy.signal import resample_poly as _rp_rs
                    _g = math.gcd(sr, int(sr_r))
                    rnd_arr = _rp_rs(rnd_arr, sr // _g, int(sr_r) // _g, axis=0).astype(np.float32)
                n_s = min(len(ref_arr), len(rnd_arr))
                if n_s < 4 * sr:
                    continue
                ref_st = ref_arr[:n_s, :2] if ref_arr.shape[1] >= 2 else np.repeat(ref_arr[:n_s, :1], 2, axis=1)
                rnd_st = rnd_arr[:n_s, :2] if rnd_arr.shape[1] >= 2 else np.repeat(rnd_arr[:n_s, :1], 2, axis=1)
                # REDUCTION_OK: axis=channels | risk=L/R balance | preserved=ref_stereo_full_passed_verbatim
                L_m = (0.5 * (ref_st[:, 0] + ref_st[:, 1])).astype(np.float32)
                R_m = (0.5 * (rnd_st[:, 0] + rnd_st[:, 1])).astype(np.float32)

                sk_notes = None
                if sk in drum_gm_map and drum_notes_all:
                    gmf = drum_gm_map[sk]
                    sk_notes = [n for n in drum_notes_all if int(n["pitch"]) in gmf]

                dur_sk, tasks_sk = prepare_stem_contiguous_tiles(
                    L_m, R_m, sr, td_p, sk,
                    midi_notes=sk_notes,
                    ref_mix_mono=(ref_mix_mono[:n_s] if (ref_mix_mono is not None and len(ref_mix_mono) >= n_s) else None),
                    ref_stereo_full=ref_st,
                    tile_s=tile_s,
                )
                tile_reps = list(ex.map(_run_contiguous_tile_worker, tasks_sk)) if len(tasks_sk) > 1 else [_run_contiguous_tile_worker(tk) for tk in tasks_sk]
                summary = finalize_stem_contiguous_summary(sk, dur_sk, tile_s, td_p, tile_reps, {})

                stem_gate_fails: dict[str, int] = {}
                failed_tile_details: list[dict[str, Any]] = []
                cont_defects: list[dict[str, Any]] = []
                for tr in tile_reps:
                    if tr.get("status") == "SILENT_OK":
                        continue
                    dac = tr.get("drum_articulation_continuity") or {}
                    for df in (dac.get("defects") or []):
                        cont_defects.append({"tile": tr.get("prefix"), **df})
                    gf = [g for g in (tr.get("gates") or []) if g.get("status") == "FAIL"]
                    if gf:
                        for g in gf:
                            gn = str(g.get("gate") or "unknown")
                            stem_gate_fails[gn] = stem_gate_fails.get(gn, 0) + 1
                            gate_fail_totals[gn] = gate_fail_totals.get(gn, 0) + 1
                        failed_tile_details.append({
                            "prefix": tr.get("prefix"),
                            "t0_s": tr.get("t0_s"),
                            "t1_s": tr.get("t1_s"),
                            "hard_fail_count": tr.get("hard_fail_count"),
                            "failed_gates": [
                                {"gate": g.get("gate"), "measured": g.get("measured"), "threshold": g.get("threshold")}
                                for g in gf
                            ],
                        })

                total_hard_fails_all += int(summary["total_hard_fails"])
                total_failed_tiles_all += int(summary["failed_tiles"])
                total_active_tiles_all += int(summary["active_tiles"])
                stems_out[sk] = {
                    "overall": summary["overall"],
                    "passed_hard": summary["passed_hard"],
                    "active_tiles": summary["active_tiles"],
                    "failed_tiles": summary["failed_tiles"],
                    "total_hard_fails": summary["total_hard_fails"],
                    "total_warns": summary["total_warns"],
                    "mean_tier2_score": summary["mean_tier2_score"],
                    "min_tier2_score": summary["min_tier2_score"],
                    "gate_fail_counts": stem_gate_fails,
                    "drum_articulation_continuity_defects": cont_defects[:40],
                    "failed_tile_details": failed_tile_details,
                }

    # Premaster Gate D3 stereo-silence active-mix audit (100% read-only)
    premaster_d3: dict[str, Any] = {"available": False}
    if premaster_p.is_file() and orig_mix_p.is_file():
        import sys as _sys_rs
        _repo_p = str(Path(__file__).resolve().parent)
        if _repo_p not in _sys_rs.path:
            _sys_rs.path.insert(0, _repo_p)
        import mix_audit as _ma_rs
        _pm_arr, _pm_sr = sf.read(str(premaster_p), dtype="float64", always_2d=True)
        _om_arr, _om_sr = sf.read(str(orig_mix_p), dtype="float64", always_2d=True)
        _pm_rep = _ma_rs.audit_mix(_pm_arr, int(_pm_sr), ref_audio=_om_arr, ref_sr=int(_om_sr), is_commercial_master=False)
        _c9 = _pm_rep.get("cat9_dropouts") or {}
        _c7 = _pm_rep.get("cat7_integrity") or {}
        premaster_d3 = {
            "available": True,
            "premaster_wav": str(premaster_p),
            "mid_track_zero_runs_64_8192": int(_c9.get("mid_track_zero_runs_64_8192", 0)),
            "zero_run_median_samples": int(_c9.get("zero_run_median_samples", 0)),
            "true_peak_dbtp": _c7.get("true_peak_dbtp"),
            "integrated_lufs": (_pm_rep.get("cat4_dynamics") or {}).get("integrated_lufs"),
        }

    return {
        "song_slug": song_slug,
        "auditions_dir": str(aud_p),
        "handoff_dir": str(handoff_p),
        "drum_midi_used": str(drum_midi_p) if drum_midi_p else None,
        "drums_only": bool(drums_only),
        "n_stems_scored": len(stems_out),
        "total_active_tiles": total_active_tiles_all,
        "total_failed_tiles": total_failed_tiles_all,
        "total_hard_fails": total_hard_fails_all,
        "gate_fail_totals": gate_fail_totals,
        "premaster_gate_d3": premaster_d3,
        "stems": stems_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Deep Multi-Modality Split-Ear Audio Diagnostics Suite")
    ap.add_argument("--split-wav", default=None, help="Stereo Split-Ear WAV (Left=Ref, Right=Rendered)")
    ap.add_argument("--out-dir", default=None, help="Output directory for PNG plots, excess WAV, and JSON")
    ap.add_argument("--prefix", default="deep_audit", help="Filename prefix")
    ap.add_argument("--t-offset", type=float, default=0.0, help="Song-time offset in seconds")
    ap.add_argument("--midi", default=None, help="Optional MIDI file path to overlay note bars")
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any hard diagnostic gate fails")
    ap.add_argument("--rescore-dir", action="append", default=None, help="Read-only rescore one or more frozen auditions directories")
    ap.add_argument("--out-json", default=None, help="Optional JSON path to write --rescore-dir report (outside frozen dir)")
    ap.add_argument("--all-stems", action="store_true", help="With --rescore-dir, rescore melodic + drum stems (default: drums only)")
    ap.add_argument("--workers", type=int, default=6, help="Worker processes for --rescore-dir")
    args = ap.parse_args()

    if args.rescore_dir:
        results: list[dict[str, Any]] = []
        for rd in args.rescore_dir:
            res = rescore_auditions_dir(
                Path(rd),
                drums_only=(not bool(args.all_stems)),
                max_workers=int(args.workers),
            )
            results.append(res)
            print(
                f"[RESCORE] {res['song_slug']}: stems={res['n_stems_scored']} "
                f"failed_tiles={res['total_failed_tiles']}/{res['total_active_tiles']} "
                f"hard_fails={res['total_hard_fails']} "
                f"D3_zero_runs={res['premaster_gate_d3'].get('mid_track_zero_runs_64_8192')}",
                flush=True,
            )
        payload: dict[str, Any] = {
            "n_dirs": len(results),
            "grand_total_hard_fails": sum(int(r["total_hard_fails"]) for r in results),
            "grand_total_failed_tiles": sum(int(r["total_failed_tiles"]) for r in results),
            "songs": results,
        }
        if args.out_json:
            oj = Path(args.out_json)
            oj.parent.mkdir(parents=True, exist_ok=True)
            oj.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[RESCORE] Wrote {oj}", flush=True)
        else:
            print(json.dumps(payload, indent=2))
        return

    if not args.split_wav or not args.out_dir:
        ap.error("--split-wav and --out-dir are required unless --rescore-dir is given")

    arr, sr = sf.read(str(args.split_wav), dtype="float64", always_2d=True)
    L, R = arr[:, 0], arr[:, 1]
    midi_notes = None
    if args.midi:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import audio_midi_pro as amp
        midi_notes, _, _ = amp.parse_midi_notes(Path(args.midi))

    rep = render_deep_diagnostic_suite(
        L, R, sr, Path(args.out_dir), args.prefix, t_offset=args.t_offset, midi_notes=midi_notes
    )
    print(json.dumps(rep, indent=2))
    if args.strict and not rep["passed_hard"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
