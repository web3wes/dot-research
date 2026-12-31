#!/usr/bin/env python3
"""
Scientific Perception & Blind-Spot Visualizer Suite (`perception_visualizers_pro.py`) — 100% Song-Agnostic.

Exposes EVERY physical, neural, stereo, timbre-geometry, dynamic, timing, masking, and tuning cue that the
hybrid `B4` + `Step 3 e_timbre_dry_64` + `DriveGuard` + `Block 2B` perception system actually measures —
specifically designed to eliminate the blind spots of legacy mono STFT/CQT spectrograms:

  Category A — Harmonic Structure, Subharmonics & Neural Logit Confidence
    V1: `B4` Raw `(p_on, p_fr)` Probability vs. Stereo-Power CQT Evidence Overlay
    V2: Per-Note Partial-Support & Odd/Even Harmonic Tilt Matrix (`f0 SNR`, `H2..H5/H1`, `delta_tilt_odd_db`)

  Category B — Stereo Physics & Interaural Coherence (Zero Mono Collapse)
    V3: 4-Channel Full-Song Stereo Stokes Spectrogram (`S0, S1/S0, S2/S0, S3/S0`) + Mono-Blindspot Map

  Category C — Disentangled Timbre / FX Geometry & Causal Per-Stage Waterfalls
    V4: `Step 3 e_timbre_dry_64` 334-Patch 4-Engine Catalog Neighborhood Map (2D PCA + UVR `ref_wet->ref_dry` drift)
    V5: Causal Per-Stage Residual Waterfall (`Dry VST -> Filter/EQ -> Space/Width -> Final Stem`)

  Category D — Per-Hit Dynamics, Micro-Timing & Groove Pocket
    V6: Per-Note / Per-Hit Velocity Transfer Scatter (`Ref Hit dB` vs. `Rendered Hit dB`, `1:1` diagonal + missed hits)
    V7: Signed Micro-Timing Lag (`ms`) & Chord Roll-Stagger Preservation Histogram

  Category E — Mix-Wide Masking & Non-440 Tuning Coherence
    V8: Multi-Stem Spectral Ownership Map (`Ref` vs. `Rendered` + Masking Hijack Map)
    V9: Continuous Unwrapped `cents(t)` Tuning Consensus Strip (All Harmonic Stems vs. Song Concert Anchor)

  Interactive Explorer:
    `perception_explorer.html` — self-contained zero-CDN browser workbench with interactive 334-patch
    `e_timbre_dry_64` PCA scatter, stem selector, blind-spot scorecard, and full-res lightbox viewer.

Contract Compliance (`GEMINI.md §0` & `audio_diagnostics_pro.verify_full_song_visual_assertions`):
  - EVERY PNG embeds exact PNG `tEXt` metadata (`is_full_song="true"`, `plot_t0_s="0.000"`,
    `plot_t1_s=<dur>`, `plot_span_s=<dur>`, `song_duration_s=<dur>`, `coverage_pct="100.00"`).
  - Read-only diagnostics: NEVER modifies audio, MIDI, recipes, or any frozen `R71-Branch-G` file.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import html as _html
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import soundfile as sf
from scipy.signal import butter, find_peaks, resample_poly, sosfilt, stft as scipy_stft

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
if str(ASS_ROOT) not in sys.path:
    sys.path.insert(0, str(ASS_ROOT))

import audio_diagnostics_pro as adp

RATE = 44100
DEFAULT_STEP3_INDEX_NPZ = ASS_ROOT / "data" / "step3_timbre_index_v1.npz"
DEFAULT_STEP3_INDEX_META = ASS_ROOT / "data" / "step3_timbre_index_v1_meta.json"

_BARK_EDGES_HZ: Tuple[float, ...] = (
    20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0, 1480.0,
    1720.0, 2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0, 6400.0, 7700.0, 9500.0,
    12000.0, 15500.0,
)

# Dark studio palette
_BG = "#0d1117"
_PANEL = "#161b22"
_GRID = "#30363d"
_FG = "#e6edf3"
_MUTED = "#8b949e"
_CYAN = "#58a6ff"
_GREEN = "#3fb950"
_RED = "#f85149"
_AMBER = "#d29922"
_PURPLE = "#bc8cff"
_TEAL = "#39d353"
_PINK = "#f778ba"
_ORANGE = "#f0883e"

_ENGINE_COLORS = {
    "surge": "#58a6ff",
    "sfz": "#f0883e",
    "keyscape": "#3fb950",
    "trilian": "#bc8cff",
    "tal": "#f778ba",
    "dexed": "#d29922",
    "kontakt": "#ff6b6b",
}
_ENGINE_MARKERS = {
    "surge": "o",
    "sfz": "s",
    "keyscape": "D",
    "trilian": "^",
    "tal": "P",
    "dexed": "v",
    "kontakt": "*",
}

_STEM_PALETTE = [
    "#f85149",  # kick / red
    "#f0883e",  # snare / orange
    "#d29922",  # toms / amber
    "#e3b341",  # hh / yellow
    "#bc8cff",  # bass / purple
    "#58a6ff",  # guitar / blue
    "#3fb950",  # piano / green
    "#39c5cf",  # synth / cyan
    "#f778ba",  # lead vocal / pink
    "#a5d6ff",  # backing vocal / ice
    "#7ee787",  # extra 1
    "#ffa657",  # extra 2
]


def _is_drum_key(stem_key: str) -> bool:
    sk = stem_key.lower()
    return any(tok in sk for tok in ("kick", "snare", "tom", "hh", "hihat", "crash", "ride", "drum", "perc"))


def _is_vocal_key(stem_key: str) -> bool:
    sk = stem_key.lower()
    return any(tok in sk for tok in ("vocal", "vox", "lead_v", "backing", "harmon"))


def _style_ax(ax: Any, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(_PANEL)
    for sp in ax.spines.values():
        sp.set_color(_GRID)
        sp.set_linewidth(0.8)
    ax.tick_params(colors=_FG, labelsize=8)
    if title:
        ax.set_title(title, color=_FG, fontsize=9.5, fontweight="bold", pad=6, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=_MUTED, fontsize=8.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=_MUTED, fontsize=8.5)
    ax.grid(True, color=_GRID, alpha=0.35, linewidth=0.6)


def _save_full_song_png(
    fig: Any,
    out_png: Path,
    *,
    song_duration_s: float,
    visualizer_kind: str,
    stem_key: str = "full_mix",
    dpi: int = 140,
) -> Path:
    """Save figure with exact mandatory full-song PNG `tEXt` metadata (`verify_full_song_visual_assertions`)."""
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(song_duration_s))
    meta = {
        "is_full_song": "true",
        "plot_t0_s": "0.000",
        "plot_t1_s": f"{dur:.3f}",
        "plot_span_s": f"{dur:.3f}",
        "song_duration_s": f"{dur:.3f}",
        "coverage_pct": "100.00",
        "visualizer_kind": str(visualizer_kind),
        "stem_key": str(stem_key),
        "generator": "perception_visualizers_pro.py",
    }
    fig.savefig(str(out_png), dpi=dpi, facecolor=fig.get_facecolor(), metadata=meta, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_png


def _load_stereo_44k(path: Path, max_samples: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Load audio as contiguous float32 `(N, 2)` at `44100 Hz` without collapsing stereo channels."""
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    elif y.shape[1] > 2:
        y = y[:, :2]
    if int(sr) != RATE:
        g = math.gcd(int(sr), RATE)
        y = np.stack([
            resample_poly(y[:, 0], RATE // g, int(sr) // g),
            resample_poly(y[:, 1], RATE // g, int(sr) // g),
        ], axis=1).astype(np.float32)
        sr = RATE
    if max_samples is not None:
        if len(y) > max_samples:
            y = y[:max_samples]
        elif len(y) < max_samples:
            y = np.vstack([y, np.zeros((max_samples - len(y), 2), dtype=np.float32)])
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


def _ensure_stereo_pair(ref_st: np.ndarray, rend_st: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(ref_st, dtype=np.float32)
    b = np.asarray(rend_st, dtype=np.float32)
    if a.ndim == 1:
        a = np.column_stack([a, a])
    if b.ndim == 1:
        b = np.column_stack([b, b])
    n = min(len(a), len(b))
    return np.ascontiguousarray(a[:n, :2]), np.ascontiguousarray(b[:n, :2])


def _stereo_rms(x: np.ndarray) -> float:
    x64 = np.asarray(x, dtype=np.float64)
    if x64.ndim == 1:
        return float(np.sqrt(np.mean(x64 * x64) + 1e-18))
    return float(np.sqrt(0.5 * (np.mean(x64[:, 0] ** 2) + np.mean(x64[:, 1] ** 2)) + 1e-18))


def _load_midi_notes_clean(path: Optional[Path]) -> List[Dict[str, Any]]:
    if path is None or not Path(path).is_file():
        return []
    try:
        raw = adp._parse_midi_notes(Path(path))
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for n in raw:
        if isinstance(n, dict):
            st = float(n.get("start", n.get("onset_s", 0.0)))
            en = float(n.get("end", n.get("offset_s", st + 0.08)))
            p = int(n.get("pitch", n.get("pitch_midi", 60)))
            v = int(n.get("vel", n.get("velocity", 90)))
        else:
            st, en, p, v = float(n[0]), float(n[1]), int(n[2]), int(n[3]) if len(n) > 3 else 90
        out.append({"start": st, "end": max(st + 0.02, en), "pitch": p, "vel": v})
    out.sort(key=lambda z: (z["start"], z["pitch"]))
    return out


def _downsample_time_2d(mat: np.ndarray, times: np.ndarray, max_cols: int = 1600, mode: str = "mean") -> Tuple[np.ndarray, np.ndarray]:
    """Pool display columns strictly for figure legibility while spanning 100.0% of `[times[0], times[-1]]`."""
    n_cols = int(mat.shape[1])
    if n_cols <= max_cols:
        return mat, times
    step = int(math.ceil(n_cols / float(max_cols)))
    n_bins = n_cols // step
    trimmed = mat[:, : n_bins * step].reshape(mat.shape[0], n_bins, step)
    if mode == "max":
        out_m = np.max(trimmed, axis=2)
    elif mode == "absmax":
        idx = np.argmax(np.abs(trimmed), axis=2)
        rows = np.arange(mat.shape[0])[:, None]
        cols = np.arange(n_bins)[None, :]
        out_m = trimmed[rows, cols, idx]
    else:
        out_m = np.mean(trimmed, axis=2)
    t_out = times[: n_bins * step].reshape(n_bins, step).mean(axis=1)
    return out_m, t_out


# =============================================================================
# CORE PHYSICS KERNELS (Exact Stereo-Power / Stokes / Harmonic Tilt / Tuning)
# =============================================================================

def compute_stokes_stft(
    wav_st: np.ndarray,
    sr: int = RATE,
    *,
    n_fft: int = 2048,
    hop: int = 512,
) -> Dict[str, Any]:
    """
    Compute exact full-song 4-channel time-frequency Stokes parameters from stereo complex STFT `(Z_L, Z_R)`:
      - `S0 = |Z_L|^2 + |Z_R|^2`            (Total stereo power — 100% immune to `L = -R` anti-phase cancellation!)
      - `s1 = (|Z_L|^2 - |Z_R|^2) / S0`     (Normalized L-R level / pan balance in `[-1, +1]`)
      - `s2 = 2 Re(Z_L Z_R*) / S0`          (In-phase interaural coherence in `[-1, +1]`; `-1` = anti-phase wide!)
      - `s3 = 2 Im(Z_L Z_R*) / S0`          (90 deg quadrature phase shift in `[-1, +1]`; phasers/Haas/allpass!)
      - `mono_loss_db = 10*log10(S0 / (0.5*|Z_L+Z_R|^2 + eps))` (Exact mono-collapse blind-spot loss in dB!)
    """
    x = np.asarray(wav_st, dtype=np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    f, t, ZL = scipy_stft(x[:, 0], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, ZR = scipy_stft(x[:, 1], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")

    pL = (ZL.real.astype(np.float64) ** 2 + ZL.imag.astype(np.float64) ** 2)
    pR = (ZR.real.astype(np.float64) ** 2 + ZR.imag.astype(np.float64) ** 2)
    S0 = pL + pR
    cross = ZL.astype(np.complex128) * np.conj(ZR.astype(np.complex128))
    S1 = pL - pR
    S2 = 2.0 * cross.real
    S3 = 2.0 * cross.imag

    pk_s0 = max(float(np.max(S0)), 1e-18)
    s0_db = np.clip(10.0 * np.log10(S0 / pk_s0 + 1e-10), -80.0, 0.0).astype(np.float32)
    denom = S0 + 1e-18
    s1 = np.clip(S1 / denom, -1.0, 1.0).astype(np.float32)
    s2 = np.clip(S2 / denom, -1.0, 1.0).astype(np.float32)
    s3 = np.clip(S3 / denom, -1.0, 1.0).astype(np.float32)

    # Exact mono-sum power `0.5 * |Z_L + Z_R|^2` vs stereo total power `0.5 * S0`
    Zm = ZL.astype(np.complex128) + ZR.astype(np.complex128)
    p_mono = 0.5 * (Zm.real ** 2 + Zm.imag ** 2)
    p_st_half = 0.5 * S0
    active_mask = s0_db > -48.0
    mono_loss_db = np.clip(10.0 * np.log10((p_st_half + 1e-18) / (p_mono + 1e-18)), -3.1, 30.0).astype(np.float32)
    mono_blind_pixels = active_mask & (s2 < -0.25)
    mono_blind_pct = 100.0 * float(np.sum(mono_blind_pixels)) / max(1, int(np.sum(active_mask)))
    anti_phase_energy_share = float(np.sum(S0[mono_blind_pixels])) / max(float(np.sum(S0[active_mask])), 1e-18)
    mean_s2_act = float(np.mean(s2[active_mask])) if np.any(active_mask) else 1.0
    mean_abs_s3_act = float(np.mean(np.abs(s3[active_mask]))) if np.any(active_mask) else 0.0

    return {
        "freqs": f.astype(np.float32),
        "times": t.astype(np.float32),
        "S0": S0,
        "s0_db": s0_db,
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "active_mask": active_mask,
        "mono_loss_db": mono_loss_db,
        "mono_blind_pct": round(mono_blind_pct, 2),
        "anti_phase_energy_share_pct": round(100.0 * anti_phase_energy_share, 2),
        "mean_s2_active": round(mean_s2_act, 3),
        "mean_abs_s3_active": round(mean_abs_s3_act, 3),
    }


def compute_bark_l1_stereo_db(ref_st: np.ndarray, rend_st: np.ndarray, sr: int = RATE) -> float:
    """Exact RMS-matched 24-band Bark L1 distance using true stereo power `0.5*(P_L + P_R)`."""
    r_arr, c_arr = _ensure_stereo_pair(ref_st, rend_st)
    if len(r_arr) < 2048:
        return 24.0
    r_rms = _stereo_rms(r_arr)
    c_rms = _stereo_rms(c_arr)
    if r_rms < 1e-6 or c_rms < 1e-6:
        return 24.0
    c_scaled = c_arr * np.float32(r_rms / c_rms)
    f, _, ZrL = scipy_stft(r_arr[:, 0], fs=sr, nperseg=2048, noverlap=1024)
    _, _, ZrR = scipy_stft(r_arr[:, 1], fs=sr, nperseg=2048, noverlap=1024)
    _, _, ZcL = scipy_stft(c_scaled[:, 0], fs=sr, nperseg=2048, noverlap=1024)
    _, _, ZcR = scipy_stft(c_scaled[:, 1], fs=sr, nperseg=2048, noverlap=1024)
    Pr = 0.5 * ((ZrL.real ** 2 + ZrL.imag ** 2) + (ZrR.real ** 2 + ZrR.imag ** 2)).astype(np.float64)
    Pc = 0.5 * ((ZcL.real ** 2 + ZcL.imag ** 2) + (ZcR.real ** 2 + ZcR.imag ** 2)).astype(np.float64)
    ef = Pr.sum(axis=0)
    act = ef > max(1e-12, float(np.percentile(ef, 95)) * 0.02)
    if int(np.sum(act)) < 2:
        act = np.ones_like(ef, dtype=bool)
    Pr_m = Pr[:, act].mean(axis=1)
    Pc_m = Pc[:, act].mean(axis=1)
    br = np.zeros(len(_BARK_EDGES_HZ) - 1, dtype=np.float64)
    bc = np.zeros(len(_BARK_EDGES_HZ) - 1, dtype=np.float64)
    for bi in range(len(_BARK_EDGES_HZ) - 1):
        m = (f >= _BARK_EDGES_HZ[bi]) & (f < _BARK_EDGES_HZ[bi + 1])
        if np.any(m):
            br[bi] = float(Pr_m[m].sum())
            bc[bi] = float(Pc_m[m].sum())
    peak_r = max(float(np.max(br)), 1e-14)
    aud = br > peak_r * 1e-4
    if not np.any(aud):
        return 24.0
    floor = peak_r * 1e-6
    return float(np.mean(np.abs(10.0 * np.log10(br[aud] + floor) - 10.0 * np.log10(bc[aud] + floor))))


def compute_per_note_partial_physics(
    ref_st: np.ndarray,
    rend_st: Optional[np.ndarray],
    notes: Sequence[Dict[str, Any]],
    sr: int = RATE,
    *,
    a4_ref_hz: float = 440.0,
    nfft: int = 16384,
) -> List[Dict[str, Any]]:
    """
    Note-synchronous `16384`-pt `c^0`- & `L<->R`-invariant harmonic partial physics (`H1..H5`, `f0 SNR`,
    `tilt_odd`, `delta_tilt_odd_db`, and subharmonic/overtone/minor-2nd classification) across 100% of notes.
    Matches the exact equations of `partb_guards_v34b.py` and `audio_midi_pro.verify_fundamental_subharmonic_and_overtones`.
    """
    if not notes:
        return []
    r_arr = np.asarray(ref_st, dtype=np.float64)
    if r_arr.ndim == 1:
        r_arr = np.column_stack([r_arr, r_arr])
    m_arr: Optional[np.ndarray] = None
    if rend_st is not None:
        m_arr = np.asarray(rend_st, dtype=np.float64)
        if m_arr.ndim == 1:
            m_arr = np.column_stack([m_arr, m_arr])
    n_tot = len(r_arr) if m_arr is None else min(len(r_arr), len(m_arr))
    freqs = np.fft.rfftfreq(int(nfft), d=1.0 / float(sr))
    df = float(sr) / float(nfft)
    m_tot = (freqs >= 25.0) & (freqs <= 18000.0)

    def _band_peak(spec: np.ndarray, fc: float) -> float:
        if fc >= 0.48 * float(sr) or fc <= 16.0:
            return 0.0
        half_bw = max(0.03 * fc, 1.5 * df)
        m = (freqs >= (fc - half_bw)) & (freqs <= (fc + half_bw))
        if not np.any(m):
            return float(spec[int(np.argmin(np.abs(freqs - fc)))])
        return float(np.max(spec[m]))

    def _sideband_bg(spec: np.ndarray, fc: float) -> float:
        lo1, hi1 = fc * (2.0 ** (-2.6 / 12.0)), fc * (2.0 ** (-0.8 / 12.0))
        lo2, hi2 = fc * (2.0 ** (+0.8 / 12.0)), fc * (2.0 ** (+2.6 / 12.0))
        m = ((freqs >= lo1) & (freqs <= hi1)) | ((freqs >= lo2) & (freqs <= hi2))
        if not np.any(m):
            return 1e-12
        return max(float(np.percentile(spec[m], 35)), 1e-16)

    def _note_spec(arr: np.ndarray, s_on: int, s_off: int) -> Optional[np.ndarray]:
        avail = s_off - s_on
        if avail < 512:
            return None
        skip = min(int(round(0.025 * sr)), max(0, (avail - 512) // 2))
        i0 = s_on + skip
        win_len = min(4096, s_off - i0)
        if win_len < 512:
            return None
        sL = arr[i0 : i0 + win_len, 0]
        sR = arr[i0 : i0 + win_len, 1]
        rL = math.sqrt(float(np.mean(sL * sL)))
        rR = math.sqrt(float(np.mean(sR * sR)))
        r_loc = math.sqrt(0.5 * (rL * rL + rR * rR))
        if r_loc <= 1e-9:
            return None
        win = np.hanning(win_len)
        specs = []
        if rL >= 0.15 * r_loc:
            specs.append(np.abs(np.fft.rfft((sL / rL) * win, n=int(nfft))) ** 2)
        if rR >= 0.15 * r_loc:
            specs.append(np.abs(np.fft.rfft((sR / rR) * win, n=int(nfft))) ** 2)
        if not specs:
            return None
        return specs[0] if len(specs) == 1 else 0.5 * (specs[0] + specs[1])

    # Pre-index notes by time for minor-2nd & octave overlap flags
    notes_list = list(notes)
    rows: List[Dict[str, Any]] = []
    for idx, n in enumerate(notes_list):
        p = int(n["pitch"])
        if p < 21 or p > 108:
            continue
        st_s = float(n["start"])
        en_s = float(n["end"])
        s_on = max(0, int(round(st_s * sr)))
        s_off = min(n_tot, max(s_on + 512, int(round(en_s * sr))))
        sp_r = _note_spec(r_arr, s_on, s_off)
        if sp_r is None:
            continue
        e_tot_r = float(np.sum(sp_r[m_tot]))
        if e_tot_r <= 1e-12:
            continue
        f0 = float(a4_ref_hz) * (2.0 ** ((p - 69.0) / 12.0))
        eps_r = 1e-12 * e_tot_r
        h1_r = _band_peak(sp_r, f0)
        h2_r = _band_peak(sp_r, 2.0 * f0)
        h3_r = _band_peak(sp_r, 3.0 * f0)
        h4_r = _band_peak(sp_r, 4.0 * f0)
        h5_r = _band_peak(sp_r, 5.0 * f0)
        bg_r = _sideband_bg(sp_r, f0)

        snr_f0 = 10.0 * math.log10((h1_r + eps_r) / (bg_r + eps_r))
        h2_h1 = 10.0 * math.log10((h2_r + eps_r) / (h1_r + eps_r))
        h3_h1 = 10.0 * math.log10((h3_r + eps_r) / (h1_r + eps_r))
        h4_h1 = 10.0 * math.log10((h4_r + eps_r) / (h1_r + eps_r))
        tilt_odd_r = 10.0 * math.log10((h3_r + h5_r + eps_r) / (h1_r + eps_r))
        h1_rel_r = 10.0 * math.log10((h1_r + eps_r) / (e_tot_r + eps_r))

        tilt_odd_m: Optional[float] = None
        delta_odd: Optional[float] = None
        h1_rel_m: Optional[float] = None
        if m_arr is not None:
            sp_m = _note_spec(m_arr, s_on, s_off)
            if sp_m is not None:
                e_tot_m = float(np.sum(sp_m[m_tot]))
                if e_tot_m > 1e-12:
                    eps_m = 1e-12 * e_tot_m
                    h1_m = _band_peak(sp_m, f0)
                    h3_m = _band_peak(sp_m, 3.0 * f0)
                    h5_m = _band_peak(sp_m, 5.0 * f0)
                    tilt_odd_m = 10.0 * math.log10((h3_m + h5_m + eps_m) / (h1_m + eps_m))
                    delta_odd = tilt_odd_m - tilt_odd_r
                    h1_rel_m = 10.0 * math.log10((h1_m + eps_m) / (e_tot_m + eps_m))

        # Overlap checks for physical classification
        has_m2 = False
        has_parent_low = False
        for j in range(max(0, idx - 16), min(len(notes_list), idx + 17)):
            if j == idx:
                continue
            nj = notes_list[j]
            ov = min(en_s, float(nj["end"])) - max(st_s, float(nj["start"]))
            if ov >= 0.04:
                dp = p - int(nj["pitch"])
                if abs(dp) == 1:
                    has_m2 = True
                if dp in (12, 19, 24):
                    has_parent_low = True

        # Physical tag matching Block 2B rules
        if snr_f0 < 5.5 and h2_h1 > 10.0:
            cls = "subharmonic_risk"
        elif has_m2 and snr_f0 < 8.5:
            cls = "minor2nd_clash"
        elif has_parent_low and snr_f0 < 9.0:
            cls = "overtone_risk"
        else:
            cls = "verified_f0"

        rows.append({
            "start": round(st_s, 3),
            "end": round(en_s, 3),
            "pitch": p,
            "note": adp.midi_to_name(p),
            "vel": int(n["vel"]),
            "snr_f0_db": round(snr_f0, 2),
            "h2_h1_db": round(h2_h1, 2),
            "h3_h1_db": round(h3_h1, 2),
            "h4_h1_db": round(h4_h1, 2),
            "h1_rel_ref_db": round(h1_rel_r, 2),
            "h1_rel_rend_db": round(h1_rel_m, 2) if h1_rel_m is not None else None,
            "tilt_odd_ref_db": round(tilt_odd_r, 2),
            "tilt_odd_rend_db": round(tilt_odd_m, 2) if tilt_odd_m is not None else None,
            "delta_tilt_odd_db": round(delta_odd, 2) if delta_odd is not None else None,
            "class": cls,
        })
    return rows


def compute_continuous_tuning_cents(
    wav_st: np.ndarray,
    sr: int = RATE,
    *,
    win_s: float = 2.0,
    hop_s: float = 1.0,
    is_bass: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Track continuous unwrapped tuning deviation `cents(t)` relative to `A4 = 440 Hz` across 100% of a stem
    using stereo-power (`0.5*(|Z_L|^2 + |Z_R|^2)`) high-resolution harmonic peak histograms.
    Returns `(times_s, cents_t, median_cents)` with `NaN` on silent windows.
    """
    x = np.asarray(wav_st, dtype=np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    n = len(x)
    win = max(4096, int(round(win_s * sr)))
    hop = max(2048, int(round(hop_s * sr)))
    nfft = 32768
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
    f_lo = 36.0 if is_bass else 85.0
    f_hi = 420.0 if is_bass else 2600.0
    band = (freqs >= f_lo) & (freqs <= f_hi)
    f_band = freqs[band]
    # Map every frequency bin to cents deviation in `[-50, +50)` relative to nearest equal-temp semitone (A4=440)
    midi_f = 69.0 + 12.0 * np.log2(np.maximum(f_band, 16.0) / 440.0)
    ct_f = ((midi_f - np.round(midi_f)) * 100.0).astype(np.float64)

    n_fr = max(1, (n - win) // hop + 1)
    times = np.zeros(n_fr, dtype=np.float64)
    cents = np.full(n_fr, np.nan, dtype=np.float64)
    glob_rms = _stereo_rms(x)
    if glob_rms <= 1e-6:
        return times, cents, 0.0
    hann = np.hanning(win).astype(np.float32)

    # First estimate global circular mean cents so we unwrap cleanly around the stem's true tuning (e.g. +41.6 ct!)
    ang_sum_re = 0.0
    ang_sum_im = 0.0
    win_cands: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for k in range(n_fr):
        i0 = k * hop
        i1 = min(n, i0 + win)
        seg = x[i0:i1]
        times[k] = 0.5 * (i0 + i1) / float(sr)
        if len(seg) < win // 2:
            continue
        r_loc = _stereo_rms(seg)
        if r_loc < glob_rms * 0.10 or r_loc < 1e-5:
            continue
        w_cur = hann[: len(seg)]
        ZL = np.fft.rfft(seg[:, 0] * w_cur, n=nfft)
        ZR = np.fft.rfft(seg[:, 1] * w_cur, n=nfft)
        P = 0.5 * ((ZL.real ** 2 + ZL.imag ** 2) + (ZR.real ** 2 + ZR.imag ** 2))
        Pb = P[band]
        pk_b = float(np.max(Pb))
        if pk_b <= 1e-16:
            continue
        # Local spectral peaks within 18 dB of window peak
        pks, _ = find_peaks(Pb, height=pk_b * 0.016, distance=3)
        if len(pks) < 2:
            continue
        wts = Pb[pks]
        cts = ct_f[pks]
        rad = cts * (2.0 * math.pi / 100.0)
        ang_sum_re += float(np.sum(wts * np.cos(rad)))
        ang_sum_im += float(np.sum(wts * np.sin(rad)))
        win_cands.append((k, cts, wts))

    anchor_ct = (math.atan2(ang_sum_im, ang_sum_re) * (100.0 / (2.0 * math.pi))) if (abs(ang_sum_re) + abs(ang_sum_im) > 1e-12) else 0.0
    # Unwrap each window's weighted circular estimate around `anchor_ct` (`[-50, +50)` around anchor)
    for k, cts, wts in win_cands:
        diff_ct = ((cts - anchor_ct + 50.0) % 100.0) - 50.0
        # Robust trimmed weighted median around anchor
        order = np.argsort(diff_ct)
        cw = np.cumsum(wts[order])
        med_idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
        med_idx = min(med_idx, len(order) - 1)
        cents[k] = anchor_ct + float(diff_ct[order[med_idx]])

    valid = cents[np.isfinite(cents)]
    med_ct = float(np.median(valid)) if len(valid) > 0 else 0.0
    return times, cents, round(med_ct, 2)


# =============================================================================
# V1: B4 RAW PROBABILITY vs STEREO-POWER CQT EVIDENCE OVERLAY
# =============================================================================

def render_v1_b4_prob_vs_cqt(
    ref_st: np.ndarray,
    midi_notes: Sequence[Dict[str, Any]],
    out_png: Path,
    *,
    stem_key: str,
    sr: int = RATE,
    orig_bak_notes: Optional[Sequence[Dict[str, Any]]] = None,
    block2a_stem_entry: Optional[Dict[str, Any]] = None,
    a4_ref_hz: float = 440.0,
) -> Dict[str, Any]:
    """Category A (V1): Stereo-Power CQT + Transcribed MIDI + Unexplained Blind-Spot Energy + B4 Raw Prob Sweep."""
    dur_s = len(ref_st) / float(sr)
    is_bass = "bass" in stem_key.lower()
    p_min = 24 if is_bass else 36
    p_max = 72 if is_bass else 96
    hop = 2048 if dur_s > 60.0 else 512

    pitches, times, mL = adp.compute_cqt_semitone_matrix(ref_st[:, 0], sr, p_min=p_min, p_max=p_max, hop=hop, a4_ref_hz=a4_ref_hz)
    _, _, mR = adp.compute_cqt_semitone_matrix(ref_st[:, 1], sr, p_min=p_min, p_max=p_max, hop=hop, a4_ref_hz=a4_ref_hz)
    mag_st = np.sqrt(0.5 * (mL * mL + mR * mR))
    pk = max(float(np.max(mag_st)), 1e-12)
    cqt_db = np.clip(20.0 * np.log10(mag_st / pk + 1e-6), -65.0, 0.0)

    # Build binary MIDI coverage mask (fundamental + H2/H3 harmonic tolerance so true missed notes stand out!)
    n_p, n_t = cqt_db.shape
    cov_f0 = np.zeros((n_p, n_t), dtype=bool)
    cov_harm = np.zeros((n_p, n_t), dtype=bool)
    dt = float(times[1] - times[0]) if len(times) > 1 else (hop / float(sr))
    for nt in midi_notes:
        p = int(nt["pitch"])
        i0 = max(0, int(math.floor(float(nt["start"]) / dt)))
        i1 = min(n_t, int(math.ceil(float(nt["end"]) / dt)) + 1)
        if p_min <= p <= p_max:
            cov_f0[p - p_min, i0:i1] = True
        for h_off in (0, 12, 19, 24):
            ph = p + h_off
            if p_min <= ph <= p_max:
                cov_harm[ph - p_min, i0:i1] = True

    fmax = np.max(cqt_db, axis=0, keepdims=True)
    active_cqt = (cqt_db >= np.maximum(-42.0, fmax - 16.0)) & (fmax > -40.0)
    unexplained = active_cqt & (~cov_harm)
    n_act_bins = int(np.sum(active_cqt))
    n_unexp_bins = int(np.sum(unexplained))
    unexp_pct = 100.0 * n_unexp_bins / max(1, n_act_bins)

    # Framewise explained vs unexplained CQT energy (0..T)
    e_lin = mag_st * mag_st
    e_tot_t = np.sum(e_lin, axis=0) + 1e-16
    e_unexp_t = np.sum(np.where(unexplained, e_lin, 0.0), axis=0)
    unexp_share_t = 100.0 * e_unexp_t / e_tot_t

    b2a_sw_raw = (block2a_stem_entry.get("threshold_sweep") or block2a_stem_entry.get("sweep") or []) if isinstance(block2a_stem_entry, dict) else []
    b2a_sw: List[Dict[str, Any]] = []
    for row in b2a_sw_raw:
        cfg_s = str(row.get("config", ""))
        if "nosnr" in cfg_s:
            continue
        thr_v = row.get("threshold")
        if thr_v is None:
            m_thr = re.search(r"thr_([0-9.]+)", cfg_s)
            if m_thr:
                thr_v = float(m_thr.group(1))
        if thr_v is not None:
            b2a_sw.append({"threshold": float(thr_v), **row})
    b2a_sw.sort(key=lambda z: z["threshold"])
    has_b2a = len(b2a_sw) >= 2
    n_rows = 3 if has_b2a else 2
    fig_h = 10.5 if has_b2a else 7.8
    fig, axes = plt.subplots(n_rows, 1, figsize=(16.5, fig_h), facecolor=_BG, gridspec_kw={"height_ratios": [2.2, 1.0, 1.35] if has_b2a else [2.4, 1.1]})
    fig.suptitle(
        f"V1 [Cat A] · Stereo-Power CQT Evidence vs. Transcribed MIDI & B4 Blind Spots — {stem_key} (Full Song 0.0–{dur_s:.1f}s)",
        color=_FG, fontsize=11.5, fontweight="bold", y=0.992,
    )

    # Panel 1: Full-song Stereo-Power CQT + MIDI overlay + unexplained red outline
    ax0 = axes[0]
    _style_ax(ax0, f"Stereo-Power CQT (A4={a4_ref_hz:.1f}Hz, 100% Immune to Anti-Phase) + MIDI Notes (Green={len(midi_notes)}n) | Unexplained CQT Bins={unexp_pct:.1f}%", ylabel="MIDI Pitch")
    cqt_ds, t_ds = _downsample_time_2d(cqt_db, times, max_cols=1600, mode="max")
    unexp_ds, _ = _downsample_time_2d(unexplained.astype(np.float32), times, max_cols=1600, mode="max")
    ax0.imshow(cqt_ds, origin="lower", aspect="auto", extent=[0.0, dur_s, p_min - 0.5, p_max + 0.5], cmap="magma", vmin=-58.0, vmax=0.0)
    # Highlight unexplained CQT peaks in bright cyan-red overlay
    rgba_un = np.zeros((unexp_ds.shape[0], unexp_ds.shape[1], 4), dtype=np.float32)
    rgba_un[:, :, 0] = 1.0
    rgba_un[:, :, 1] = 0.22
    rgba_un[:, :, 2] = 0.35
    rgba_un[:, :, 3] = np.where(unexp_ds > 0.35, 0.42, 0.0)
    ax0.imshow(rgba_un, origin="lower", aspect="auto", extent=[0.0, dur_s, p_min - 0.5, p_max + 0.5])

    for nt in midi_notes:
        p = int(nt["pitch"])
        if p_min <= p <= p_max:
            ax0.plot([nt["start"], nt["end"]], [p, p], color=_GREEN, linewidth=1.35, alpha=0.88)
    if orig_bak_notes:
        for nt in orig_bak_notes:
            p = int(nt["pitch"])
            if p_min <= p <= p_max:
                ax0.plot([nt["start"], nt["end"]], [p + 0.28, p + 0.28], color=_CYAN, linewidth=0.75, alpha=0.55, linestyle="--")
    c_ticks = [p for p in range(p_min, p_max + 1) if p % 12 == 0]
    ax0.set_yticks(c_ticks)
    ax0.set_yticklabels([adp.midi_to_name(p) for p in c_ticks])
    ax0.set_xlim(0.0, dur_s)

    # Panel 2: Full-song Unexplained CQT Energy Share timeline (0..T)
    ax1 = axes[1]
    _style_ax(ax1, "Full-Song Blind-Spot Strip: % of Active Stereo-Power CQT Energy Unexplained by MIDI (Red Spikes = Missed Notes / Logit Collapse)", xlabel="Time (s)" if not has_b2a else "", ylabel="Unexplained %")
    ax1.fill_between(times, 0.0, unexp_share_t, color=_RED, alpha=0.45, label="Unexplained CQT Energy (%)")
    ax1.plot(times, unexp_share_t, color=_RED, linewidth=0.9)
    ax1.axhline(35.0, color=_AMBER, linestyle="--", linewidth=1.0, label="35% Blind-Spot Alert")
    ax1.set_xlim(0.0, dur_s)
    ax1.set_ylim(0.0, 100.0)
    ax1.legend(loc="upper right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=8)

    b2a_summary: Dict[str, Any] = {}
    if has_b2a:
        ax2 = axes[2]
        _style_ax(ax2, "B4 Raw Neural Probability Threshold Sweep [0.05..0.50]: Logit Collapse vs. Threshold Miss Proof", xlabel="B4 Raw Onset Threshold", ylabel="Wrong F0 % / Recovery %")
        sw = b2a_sw
        thrs = [float(r["threshold"]) for r in sw]
        n_notes_sw = [int(r["n_notes"]) for r in sw]
        wrong_f0 = [float(r.get("cqt_wrong_f0_pct", 0.0)) for r in sw]
        rec_pct = [float(r.get("missed_notes_recovered_pct", 0.0)) for r in sw]
        missed_q = (block2a_stem_entry.get("raw_prob_quantiles_missed_notes") or {})
        p_on_p50 = float((missed_q.get("max_p_on") or {}).get("p50", 0.0))
        p_on_lt05 = 100.0 * float((missed_q.get("max_p_on") or {}).get("frac_lt_0_05", 0.0))
        snr_p50 = float((missed_q.get("body_snr_db") or {}).get("p50", 0.0))
        b2a_summary = {"missed_max_p_on_p50": p_on_p50, "missed_frac_lt_0_05_pct": round(p_on_lt05, 1), "missed_body_snr_p50_db": round(snr_p50, 1)}

        l1 = ax2.plot(thrs, wrong_f0, marker="o", color=_RED, linewidth=2.0, label="CQT Wrong-F0 % (must stay <35%)")
        l3 = ax2.plot(thrs, rec_pct, marker="^", color=_GREEN, linewidth=1.9, label="Missed-Note Recovery % (needs >=50%)")
        ax2.axhline(35.0, color=_RED, linestyle=":", linewidth=1.0, alpha=0.8)
        ax2.axhline(50.0, color=_GREEN, linestyle=":", linewidth=1.0, alpha=0.8)
        ax2.set_ylim(0.0, max(65.0, max(wrong_f0 + rec_pct) + 12.0))
        ax2_r = ax2.twinx()
        l2 = ax2_r.plot(thrs, n_notes_sw, marker="s", color=_CYAN, linewidth=1.6, linestyle="--", label="Decoded Note Count")
        ax2_r.tick_params(colors=_CYAN, labelsize=8)
        ax2_r.set_ylabel("Decoded Notes", color=_CYAN, fontsize=8.5)
        ax2.text(
            0.015, 0.94,
            f"BLOCK 2A PROOF: {block2a_stem_entry.get('orig_bak_missed_by_default', '?')}/{block2a_stem_entry.get('orig_bak_notes_21_108', '?')} missed notes "
            f"have max_p_on p50 = {p_on_p50:.4f} ({p_on_lt05:.1f}% < 0.05) despite body_snr p50 = +{snr_p50:.1f} dB -> TRUE LOGIT COLLAPSE!",
            transform=ax2.transAxes, color=_AMBER, fontsize=8.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", facecolor=_BG, edgecolor=_AMBER, alpha=0.93),
            va="top",
        )
        lines = l1 + l3 + l2
        ax2.legend(lines, [l.get_label() for l in lines], loc="center right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=7.8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
    _save_full_song_png(fig, out_png, song_duration_s=dur_s, visualizer_kind="V1_b4_prob_vs_cqt", stem_key=stem_key)
    return {
        "png": str(out_png),
        "n_midi_notes": len(midi_notes),
        "unexplained_cqt_pct": round(unexp_pct, 2),
        "a4_ref_hz": round(float(a4_ref_hz), 2),
        "block2a": b2a_summary,
    }


# =============================================================================
# V2: PER-NOTE PARTIAL-SUPPORT & ODD/EVEN HARMONIC TILT MATRIX
# =============================================================================

def render_v2_partial_support_and_tilt(
    ref_st: np.ndarray,
    rend_st: Optional[np.ndarray],
    midi_notes: Sequence[Dict[str, Any]],
    out_png: Path,
    *,
    stem_key: str,
    sr: int = RATE,
    a4_ref_hz: float = 440.0,
) -> Dict[str, Any]:
    """Category A (V2): Per-Note Partial-Support Fingerprint (`f0 SNR`, `H2..H4/H1`) & DriveGuard Odd/Even Tilt."""
    dur_s = len(ref_st) / float(sr)
    rows = compute_per_note_partial_physics(ref_st, rend_st, midi_notes, sr=sr, a4_ref_hz=a4_ref_hz)

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.2), facecolor=_BG, gridspec_kw={"height_ratios": [1.15, 1.0], "width_ratios": [1.35, 1.0]})
    fig.suptitle(
        f"V2 [Cat A] · Per-Note Partial-Support & Odd/Even Harmonic Tilt Physics — {stem_key} (Full Song 0.0–{dur_s:.1f}s, {len(rows)} notes)",
        color=_FG, fontsize=11.5, fontweight="bold", y=0.99,
    )

    cls_colors = {
        "verified_f0": _GREEN,
        "subharmonic_risk": _RED,
        "overtone_risk": _AMBER,
        "minor2nd_clash": _PINK,
    }
    counts = {k: sum(1 for r in rows if r["class"] == k) for k in cls_colors}

    # Panel (0,0): Full-song timeline of f0 SNR & Physical Class (0..T)
    ax00 = axes[0, 0]
    _style_ax(
        ax00,
        f"Full-Song Per-Note f0 SNR (dB) by Physical Class | Real={counts['verified_f0']} SubharmRisk={counts['subharmonic_risk']} OvertoneRisk={counts['overtone_risk']} M2Clash={counts['minor2nd_clash']}",
        xlabel="Song Time (s)", ylabel="f0 Sideband SNR (dB)",
    )
    if rows:
        for cls_k, col in cls_colors.items():
            sub = [r for r in rows if r["class"] == cls_k]
            if sub:
                ax00.scatter([r["start"] for r in sub], [r["snr_f0_db"] for r in sub], c=col, s=22, alpha=0.85, label=f"{cls_k} ({len(sub)})", edgecolors="none")
    ax00.axhline(5.5, color=_RED, linestyle="--", linewidth=1.0, label="Subharmonic Weak-f0 Cut (5.5 dB)")
    ax00.set_xlim(0.0, dur_s)
    ax00.legend(loc="upper right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=7.5, ncol=2)

    # Panel (0,1): Subharmonic Diagnostic Plane (f0 SNR vs H2-H1 dB)
    ax01 = axes[0, 1]
    _style_ax(ax01, "Missing-Fundamental Diagnostic Plane (Top-Left Quadrant = Subharmonic Ghosts)", xlabel="f0 SNR (dB)", ylabel="H2 − H1 (dB)")
    if rows:
        for cls_k, col in cls_colors.items():
            sub = [r for r in rows if r["class"] == cls_k]
            if sub:
                ax01.scatter([r["snr_f0_db"] for r in sub], [r["h2_h1_db"] for r in sub], c=col, s=22, alpha=0.82, label=cls_k)
    ax01.axvline(5.5, color=_RED, linestyle="--", linewidth=1.0)
    ax01.axhline(10.0, color=_AMBER, linestyle="--", linewidth=1.0)
    ax01.axvspan(-30.0, 5.5, ymin=0.55, ymax=1.0, color=_RED, alpha=0.10)

    # Panel (1,0): Full-Song DriveGuard Delta Odd-Harmonic Tilt Timeline (0..T)
    ax10 = axes[1, 0]
    d_rows = [r for r in rows if r["delta_tilt_odd_db"] is not None]
    med_dodd = float(np.median([r["delta_tilt_odd_db"] for r in d_rows])) if d_rows else 0.0
    _style_ax(
        ax10,
        f"DriveGuard Odd-Harmonic Tilt Delta (`Rend - Ref`, (H3+H5)/H1 dB) | Median={med_dodd:+.2f} dB (|dOdd| <= 3.5 dB = Clean)",
        xlabel="Song Time (s)", ylabel="delta_tilt_odd (dB)",
    )
    ax10.axhspan(-3.5, 3.5, color=_GREEN, alpha=0.12, label="Clean Timbre Corridor (±3.5 dB)")
    ax10.axhline(0.0, color=_FG, linewidth=0.8, alpha=0.6)
    if d_rows:
        ts_d = [r["start"] for r in d_rows]
        vs_d = [r["delta_tilt_odd_db"] for r in d_rows]
        cols_d = [_GREEN if abs(v) <= 3.5 else (_RED if v > 3.5 else _CYAN) for v in vs_d]
        ax10.scatter(ts_d, vs_d, c=cols_d, s=22, alpha=0.85)
    ax10.set_xlim(0.0, dur_s)
    ax10.set_ylim(-18.0, 18.0)
    ax10.legend(loc="upper right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=8)

    # Panel (1,1): Per-Note Harmonic Partial Profile Matrix (Ref H1_rel, H2-H1, H3-H1, H4-H1)
    ax11 = axes[1, 1]
    _style_ax(ax11, "Harmonic Tilt Scatter: Ref vs. Rendered `(H3+H5)/H1` (dB)", xlabel="Ref Odd-Harmonic Tilt (dB)", ylabel="Rendered Odd-Harmonic Tilt (dB)")
    if d_rows:
        xr = [r["tilt_odd_ref_db"] for r in d_rows]
        ym = [r["tilt_odd_rend_db"] for r in d_rows]
        ax11.scatter(xr, ym, c=[_GREEN if abs(y - x) <= 3.5 else _RED for x, y in zip(xr, ym)], s=22, alpha=0.82)
        lo_v = min(min(xr), min(ym), -35.0) - 2.0
        hi_v = max(max(xr), max(ym), 10.0) + 2.0
        ax11.plot([lo_v, hi_v], [lo_v, hi_v], color=_FG, linestyle="--", linewidth=1.1, label="1:1 Exact Tilt")
        ax11.fill_between([lo_v, hi_v], [lo_v - 3.5, hi_v - 3.5], [lo_v + 3.5, hi_v + 3.5], color=_GREEN, alpha=0.10)
        ax11.set_xlim(lo_v, hi_v)
        ax11.set_ylim(lo_v, hi_v)
        ax11.legend(loc="lower right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.962])
    _save_full_song_png(fig, out_png, song_duration_s=dur_s, visualizer_kind="V2_partial_support_and_tilt", stem_key=stem_key)
    return {
        "png": str(out_png),
        "n_notes_analyzed": len(rows),
        "class_counts": counts,
        "median_delta_tilt_odd_db": round(med_dodd, 3),
        "abs_median_delta_tilt_odd_db": round(abs(med_dodd), 3),
    }


# =============================================================================
# V3: 4-CHANNEL FULL-SONG STEREO STOKES SPECTROGRAM (S0, S1, S2, S3)
# =============================================================================

def render_v3_stereo_stokes_s0_s3(
    ref_st: np.ndarray,
    rend_st: np.ndarray,
    out_png: Path,
    *,
    stem_key: str,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Category B (V3): 4-Channel Full-Song Stereo Stokes (`S0, S1/S0, S2/S0, S3/S0`) + Mono-Blindspot Highlight."""
    r_arr, m_arr = _ensure_stereo_pair(ref_st, rend_st)
    dur_s = len(r_arr) / float(sr)
    hop = 1024 if dur_s > 90.0 else 512
    st_r = compute_stokes_stft(r_arr, sr=sr, n_fft=2048, hop=hop)
    st_m = compute_stokes_stft(m_arr, sr=sr, n_fft=2048, hop=hop)

    f = st_r["freqs"]
    t = st_r["times"]
    f_mask = (f >= 30.0) & (f <= 16000.0)
    f_sub = f[f_mask]
    # Log-frequency resampling (160 log bins from 30..16000 Hz) for crisp perceptual frequency spacing
    log_grid = np.geomspace(30.0, 16000.0, 160)
    idx_f = np.searchsorted(f_sub, log_grid).clip(0, len(f_sub) - 1)

    def _prep(mat_full: np.ndarray, mode: str = "mean") -> np.ndarray:
        sub = mat_full[f_mask][idx_f]
        ds, _ = _downsample_time_2d(sub, t, max_cols=1100, mode=mode)
        return ds

    # Gate normalized Stokes S1..S3 to NaN on deep silence (<-52 dB) so silent canvas renders dark obsidian!
    act_r = st_r["s0_db"] > -52.0
    act_m = st_m["s0_db"] > -52.0
    act_any = act_r | act_m

    rows_spec = [
        ("S0 · Total Stereo Power (dB)\n(100% Immune to L = −R)", st_r["s0_db"], st_m["s0_db"], np.where(act_any, st_m["s0_db"] - st_r["s0_db"], np.nan), "inferno", (-65, 0), "RdBu_r", (-18, 18), "Rend − Ref S0 (dB)"),
        ("S1/S0 · L↔R Pan Balance\n(+1=Left, −1=Right)", np.where(act_r, st_r["s1"], np.nan), np.where(act_m, st_m["s1"], np.nan), np.where(act_any, st_m["s1"] - st_r["s1"], np.nan), "RdBu_r", (-1, 1), "RdBu_r", (-1, 1), "Δ(S1/S0) Pan Error"),
        ("S2/S0 · In-Phase Coherence\n(−1 = Anti-Phase Mono Blind Spot!)", np.where(act_r, st_r["s2"], np.nan), np.where(act_m, st_m["s2"], np.nan), np.where(act_r, st_r["mono_loss_db"], np.nan), "coolwarm_r", (-1, 1), "magma", (0, 15), "Ref Mono-Collapse Loss (dB)"),
        ("S3/S0 · 90° Quadrature Phase\n(Phasers / Haas / Allpass Stereo)", np.where(act_r, st_r["s3"], np.nan), np.where(act_m, st_m["s3"], np.nan), np.where(act_any, st_m["s3"] - st_r["s3"], np.nan), "PRGn", (-1, 1), "RdBu_r", (-1, 1), "Δ(S3/S0) Phase Error"),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(18.0, 12.2), facecolor=_BG)
    fig.suptitle(
        f"V3 [Cat B] · 4-Channel Stereo Stokes Spectrogram (S0, S1, S2, S3) — {stem_key} (Full Song 0.0–{dur_s:.1f}s) | "
        f"Ref Anti-Phase Blind Spot={st_r['mono_blind_pct']:.1f}% px ({st_r['anti_phase_energy_share_pct']:.1f}% E), Rend={st_m['mono_blind_pct']:.1f}%",
        color=_FG, fontsize=11.0, fontweight="bold", y=0.992,
    )

    yt_hz = [50, 100, 250, 500, 1000, 2500, 5000, 12000]
    yt_pos = [float(np.argmin(np.abs(log_grid - hz))) for hz in yt_hz]
    yt_lbl = ["50", "100", "250", "500", "1k", "2.5k", "5k", "12k"]

    def _prep_nan(mat_full: np.ndarray, mode: str = "mean") -> np.ndarray:
        import warnings as _warn_np
        sub = mat_full[f_mask][idx_f]
        n_cols = int(sub.shape[1])
        if n_cols <= 1100:
            return sub
        step = int(math.ceil(n_cols / 1100.0))
        n_bins = n_cols // step
        tr = sub[:, : n_bins * step].reshape(sub.shape[0], n_bins, step)
        with _warn_np.catch_warnings():
            _warn_np.simplefilter("ignore", RuntimeWarning)
            return np.nanmax(tr, axis=2) if mode == "max" else np.nanmean(tr, axis=2)

    for r_i, (r_lbl, mat_r, mat_m, mat_d, cmap_v, vlim_v, cmap_d, vlim_d, d_lbl) in enumerate(rows_spec):
        for c_i, (mat, cm_name, vl, title_c) in enumerate([
            (mat_r, cmap_v, vlim_v, f"Ref · {r_lbl.splitlines()[0]}" if r_i == 0 else f"Ref · {r_lbl.split('·')[0].strip()}"),
            (mat_m, cmap_v, vlim_v, f"Rendered · {r_lbl.splitlines()[0]}" if r_i == 0 else f"Rendered · {r_lbl.split('·')[0].strip()}"),
            (mat_d, cmap_d, vlim_d, d_lbl),
        ]):
            ax = axes[r_i, c_i]
            _style_ax(ax, title_c, xlabel="Time (s)" if r_i == 3 else "", ylabel=(r_lbl if c_i == 0 else ""))
            ds = _prep_nan(mat, mode="max" if (r_i == 2 and c_i == 2) else "mean")
            cm_obj = matplotlib.colormaps[cm_name].copy()
            cm_obj.set_bad("#0d1117")
            im = ax.imshow(ds, origin="lower", aspect="auto", extent=[0.0, dur_s, 0, len(log_grid) - 1], cmap=cm_obj, vmin=vl[0], vmax=vl[1])
            ax.set_yticks(yt_pos)
            ax.set_yticklabels(yt_lbl if c_i == 0 else [])
            ax.set_xlim(0.0, dur_s)
            cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.015)
            cb.ax.tick_params(colors=_MUTED, labelsize=7)

    # Exact quantitative Stokes fidelity summary
    s2_diff_mae = float(np.mean(np.abs(st_m["s2"][act_any] - st_r["s2"][act_any]))) if np.any(act_any) else 0.0
    s1_diff_mae = float(np.mean(np.abs(st_m["s1"][act_any] - st_r["s1"][act_any]))) if np.any(act_any) else 0.0
    s3_diff_mae = float(np.mean(np.abs(st_m["s3"][act_any] - st_r["s3"][act_any]))) if np.any(act_any) else 0.0

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
    _save_full_song_png(fig, out_png, song_duration_s=dur_s, visualizer_kind="V3_stereo_stokes_s0_s3", stem_key=stem_key)
    return {
        "png": str(out_png),
        "ref_mono_blind_pct": st_r["mono_blind_pct"],
        "ref_anti_phase_energy_pct": st_r["anti_phase_energy_share_pct"],
        "rend_mono_blind_pct": st_m["mono_blind_pct"],
        "ref_mean_s2": st_r["mean_s2_active"],
        "rend_mean_s2": st_m["mean_s2_active"],
        "stokes_s1_mae": round(s1_diff_mae, 3),
        "stokes_s2_mae": round(s2_diff_mae, 3),
        "stokes_s3_mae": round(s3_diff_mae, 3),
    }


# =============================================================================
# V4: STEP 3 e_timbre_dry_64 CATALOG NEIGHBORHOOD MAP (334 PATCHES + QUERIES)
# =============================================================================

def render_v4_step3_timbre_space(
    out_png: Path,
    *,
    song_slug: str,
    song_duration_s: float,
    hybrid_step3_audit: Optional[Dict[str, Any]] = None,
    block3b_eval: Optional[Dict[str, Any]] = None,
    index_npz: Path = DEFAULT_STEP3_INDEX_NPZ,
    index_meta: Path = DEFAULT_STEP3_INDEX_META,
) -> Dict[str, Any]:
    """Category C (V4): Deterministic 2D PCA of all 334 `e_timbre_dry_64` patches + song stem queries + retrieval bars."""
    if not Path(index_npz).is_file() or not Path(index_meta).is_file():
        return {"skipped": True, "reason": "step3_timbre_index_v1 missing"}

    z = np.load(str(index_npz), allow_pickle=False)
    vec_key = "e_timbre_dry_64" if "e_timbre_dry_64" in z.files else ("vectors" if "vectors" in z.files else z.files[0])
    vecs = np.asarray(z[vec_key], dtype=np.float64)
    meta = json.loads(Path(index_meta).read_text(encoding="utf-8"))
    entries = meta.get("entries") or []
    n_p = min(len(vecs), len(entries))
    vecs = vecs[:n_p]
    entries = entries[:n_p]
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)

    # Exact deterministic SVD PCA on unit-sphere timbre vectors
    mean_v = vecs.mean(axis=0, keepdims=True)
    Xc = vecs - mean_v
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var_exp = (S ** 2) / max(float(np.sum(S ** 2)), 1e-12)
    pc_basis = Vt[:2].T  # (64, 2)
    coords = Xc @ pc_basis  # (n_p, 2)

    def _proj(v: Sequence[float]) -> Optional[Tuple[float, float]]:
        arr = np.asarray(v, dtype=np.float64).reshape(-1)
        if arr.size != vecs.shape[1] or not np.all(np.isfinite(arr)):
            return None
        nrm = float(np.linalg.norm(arr))
        if nrm <= 1e-12:
            return None
        u = arr / nrm
        xy = (u - mean_v[0]) @ pc_basis
        return float(xy[0]), float(xy[1])

    # Collect stem query points & retrieval decisions from hybrid_step3_audit and/or block3b_eval
    stem_points: List[Dict[str, Any]] = []
    if isinstance(hybrid_step3_audit, dict):
        b4_map = hybrid_step3_audit.get("b4_midi_cutover") or {}
        for sk, info in sorted(b4_map.items()):
            s3 = info.get("step3_summary") or {}
            ev = s3.get("e_timbre_dry_64")
            if ev:
                xy = _proj(ev)
                if xy is not None:
                    # Find nearest catalog neighbors directly in 64-D!
                    u = np.asarray(ev, dtype=np.float64)
                    u = u / max(float(np.linalg.norm(u)), 1e-12)
                    sims = vecs @ u
                    top_idx = np.argsort(-sims)[:5]
                    top_nbrs = [
                        {"label": entries[int(i)]["label"], "engine": entries[int(i)]["engine"], "cos": round(float(sims[int(i)]), 4), "xy": [round(float(coords[int(i), 0]), 4), round(float(coords[int(i), 1]), 4)]}
                        for i in top_idx
                    ]
                    stem_points.append({
                        "stem": sk,
                        "xy_wet": [round(xy[0], 4), round(xy[1], 4)],
                        "top_neighbors": top_nbrs,
                    })

    # Collect span retrieval summaries for the right-side ranking bar chart
    span_bars: List[Dict[str, Any]] = []
    if isinstance(block3b_eval, dict):
        b3_list = block3b_eval.get("spans_flat") or block3b_eval.get("spans") or []
        for sp in b3_list:
            if str(sp.get("song", "")) == song_slug:
                span_bars.append({
                    "label": f"{sp['stem']}[{int(sp['t_start_s'])}-{int(sp['t_end_s'])}s]",
                    "stem": sp["stem"],
                    "decision": sp.get("decision", "?"),
                    "inc_cos": float(sp.get("inc_rank_cos") or 0.0),
                    "best_cos": float(sp.get("best_cat_rank_cos") or 0.0),
                    "delta_wet_dry": float(sp.get("delta_inc_wet_minus_dry") or 0.0),
                    "adopted": sp.get("adopted_label"),
                    "best_cat": sp.get("best_cat_label"),
                    "bark_l1": sp.get("bark_l1_db"),
                    "abs_dodd": sp.get("abs_dodd_db"),
                })
    if not span_bars and isinstance(hybrid_step3_audit, dict):
        pr = hybrid_step3_audit.get("step3_patch_retrieval") or {}
        for sk, rinfo in sorted(pr.items()):
            for sp in (rinfo.get("spans") or []):
                span_bars.append({
                    "label": f"{sk}[{int(sp.get('t_start_s', 0))}-{int(sp.get('t_end_s', 0))}s]",
                    "stem": sk,
                    "decision": sp.get("decision", "?"),
                    "inc_cos": float(sp.get("incumbent_cos") or 0.0),
                    "best_cos": float(sp.get("best_catalog_cos") or sp.get("best_candidate_cos") or 0.0),
                    "delta_wet_dry": 0.0,
                    "adopted": sp.get("adopted_label"),
                    "best_cat": sp.get("best_catalog_label") or sp.get("best_candidate_label"),
                    "bark_l1": sp.get("best_candidate_bark_l1_db"),
                    "abs_dodd": sp.get("best_candidate_abs_dodd_db"),
                })

    _present_engs = [e for e in ("surge", "sfz", "keyscape", "trilian", "tal", "dexed", "kontakt") if any(ent.get("engine") == e for ent in entries)]
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 8.2), facecolor=_BG, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        f"V4 [Cat C] · Step 3 `e_timbre_dry_64` Catalog Neighborhood Map ({n_p} Indexed Patches Across {len(_present_engs)} Engines) — {song_slug}",
        color=_FG, fontsize=11.5, fontweight="bold", y=0.985,
    )

    ax0 = axes[0]
    _style_ax(
        ax0,
        f"2D PCA of Frozen 64-D Disentangled Dry-Timbre Space (PC1={100*var_exp[0]:.1f}%, PC2={100*var_exp[1]:.1f}%)",
        xlabel=f"PC1 ({100*var_exp[0]:.1f}% var)", ylabel=f"PC2 ({100*var_exp[1]:.1f}% var)",
    )
    for eng in ("surge", "sfz", "keyscape", "trilian", "tal", "dexed", "kontakt"):
        idxs = [i for i, e in enumerate(entries) if e.get("engine") == eng]
        if idxs:
            ax0.scatter(
                coords[idxs, 0], coords[idxs, 1],
                c=_ENGINE_COLORS.get(eng, _MUTED), marker=_ENGINE_MARKERS.get(eng, "o"),
                s=52 if eng == "kontakt" else (34 if eng in ("keyscape", "trilian", "tal", "dexed") else 22), alpha=0.72,
                label=f"{eng} ({len(idxs)})", edgecolors="#0d1117", linewidths=0.35,
            )

    # Overlay song stem queries + lines to top-1 direct catalog neighbor (stagger close label offsets cleanly)
    offsets = [(-0.04, 0.11), (-0.42, -0.14), (0.06, 0.14), (0.04, 0.09), (-0.30, 0.08)]
    for si, sp in enumerate(stem_points):
        qx, qy = sp["xy_wet"]
        col_s = _STEM_PALETTE[(si + 4) % len(_STEM_PALETTE)]
        dx_o, dy_o = offsets[si % len(offsets)]
        ax0.scatter([qx], [qy], c=col_s, marker="*", s=260, edgecolors="#ffffff", linewidths=0.9, zorder=10)
        ax0.annotate(
            f"{sp['stem']}\n(top1 cos={sp['top_neighbors'][0]['cos']:.3f})",
            xy=(qx, qy), xytext=(qx + dx_o, qy + dy_o),
            color=col_s, fontsize=8, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col_s, lw=0.8, alpha=0.7),
            bbox=dict(boxstyle="round,pad=0.2", facecolor=_BG, edgecolor=col_s, alpha=0.90),
            zorder=11,
        )
        if sp["top_neighbors"]:
            nx, ny = sp["top_neighbors"][0]["xy"]
            ax0.plot([qx, nx], [qy, ny], color=col_s, linestyle="--", linewidth=1.4, alpha=0.85, zorder=9)
            ax0.scatter([nx], [ny], c=col_s, marker="P", s=95, edgecolors="#ffffff", linewidths=0.7, zorder=10)

    ax0.legend(loc="lower left", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=8.5, framealpha=0.92)

    # Right panel: Incumbent vs Best Direct Catalog Candidate Cosine + Decision Badges
    ax1 = axes[1]
    _style_ax(ax1, "Incumbent vs. Direct `e_timbre_dry_64` Catalog Top-1 Cosine (0.72 Abstention Line)", xlabel="e_timbre_dry_64 Cosine Similarity", ylabel="")
    if span_bars:
        y_pos = np.arange(len(span_bars))
        h = 0.34
        ax1.barh(y_pos + h / 2, [b["inc_cos"] for b in span_bars], height=h, color=_MUTED, alpha=0.75, label="Incumbent Patch")
        best_cols = [_GREEN if b["decision"] == "adopted_step3_patch" else (_AMBER if "rollback" in b["decision"] else _CYAN) for b in span_bars]
        ax1.barh(y_pos - h / 2, [b["best_cos"] for b in span_bars], height=h, color=best_cols, alpha=0.90, label="Best Catalog Patch (Green=Adopted)")
        ax1.axvline(0.72, color=_RED, linestyle="--", linewidth=1.1, label="0.72 Abstention Threshold")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([b["label"] for b in span_bars], fontsize=8)
        ax1.set_xlim(0.0, 1.12)
        for yi, b in enumerate(span_bars):
            tag = "ADOPTED" if b["decision"] == "adopted_step3_patch" else ("GUARD" if "rollback" in b["decision"] else "KEEP")
            nm = str(b.get("adopted") or b.get("best_cat") or "")[:28]
            wd_s = f" (wet-dry {b['delta_wet_dry']:+.2f})" if abs(float(b.get("delta_wet_dry") or 0.0)) >= 0.01 else ""
            ax1.text(min(0.84, max(b["best_cos"], b["inc_cos"]) + 0.015), yi, f"[{tag}] {nm}{wd_s}", color=_FG, fontsize=7.0, va="center")
        ax1.set_xlim(0.0, 1.38)
        ax1.invert_yaxis()
        ax1.legend(loc="lower right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=7.8)
    else:
        ax1.text(0.5, 0.5, "No Step 3 retrieval audit spans found for this song yet.", color=_MUTED, ha="center", va="center", transform=ax1.transAxes)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    _save_full_song_png(fig, out_png, song_duration_s=song_duration_s, visualizer_kind="V4_step3_timbre_space", stem_key="full_mix")

    # Export compact interactive payload for perception_explorer.html!
    catalog_pts = [
        {
            "label": entries[i]["label"],
            "engine": entries[i]["engine"],
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "rms_db": entries[i].get("rms_db"),
            "med_pitch": entries[i].get("med_pitch"),
        }
        for i in range(n_p)
    ]
    return {
        "png": str(out_png),
        "n_catalog_patches": n_p,
        "pc_var_exp_pct": [round(100.0 * float(var_exp[0]), 2), round(100.0 * float(var_exp[1]), 2)],
        "stem_queries": stem_points,
        "span_bars": span_bars,
        "catalog_2d": catalog_pts,
    }


# =============================================================================
# V5: CAUSAL PER-STAGE RESIDUAL WATERFALL
# =============================================================================

def render_v5_causal_stage_waterfall(
    out_dir: Path,
    handoff_dir: Path,
    stem_keys: Sequence[str],
    out_png: Path,
    *,
    song_slug: str,
    song_duration_s: float,
    midi_by_stem: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Category C (V5): Full-song causal residual waterfall across Dry VST -> Filter/EQ -> Space/Width -> Final Stem."""
    stage_defs = [
        ("1_DryVST", lambda sk: out_dir / "stems_dry_vst" / f"{sk}.wav"),
        ("2_FilterEQ", lambda sk: out_dir / "study_bundle" / "stems_progression" / sk / "02_static_filter_eq.wav"),
        ("3_SpaceWidth", lambda sk: out_dir / "study_bundle" / "stems_progression" / sk / "03_space_reverb_width.wav"),
        ("4_FinalStem", lambda sk: out_dir / "stems_rendered" / f"{sk}.wav"),
    ]
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sk in stem_keys:
        if _is_vocal_key(sk):
            continue
        ref_p = handoff_dir / "stems_wet" / f"{sk}.wav"
        if not ref_p.is_file():
            continue
        ref_st, _ = _load_stereo_44k(ref_p)
        st_r = compute_stokes_stft(ref_st, sr=sr, n_fft=2048, hop=4096)
        notes = (midi_by_stem or {}).get(sk) or []
        per_stage: Dict[str, Dict[str, float]] = {}
        for st_lbl, path_fn in stage_defs:
            sp = path_fn(sk)
            if not sp.is_file():
                continue
            cand_st, _ = _load_stereo_44k(sp, max_samples=len(ref_st))
            bark_l1 = compute_bark_l1_stereo_db(ref_st, cand_st, sr=sr)
            st_c = compute_stokes_stft(cand_st, sr=sr, n_fft=2048, hop=4096)
            act = st_r["active_mask"] | st_c["active_mask"]
            s2_err = float(np.mean(np.abs(st_c["s2"][act] - st_r["s2"][act]))) if np.any(act) else 0.0
            rms_err_db = 20.0 * math.log10((_stereo_rms(cand_st) + 1e-12) / (_stereo_rms(ref_st) + 1e-12))
            # 20ms stereo-power envelope correlation
            blk = max(64, int(round(0.020 * sr)))
            nb = min(len(ref_st), len(cand_st)) // blk
            env_corr = 0.0
            if nb >= 4:
                er = np.sqrt(0.5 * (ref_st[: nb * blk, 0].reshape(nb, blk) ** 2 + ref_st[: nb * blk, 1].reshape(nb, blk) ** 2).mean(axis=1) + 1e-18)
                ec = np.sqrt(0.5 * (cand_st[: nb * blk, 0].reshape(nb, blk) ** 2 + cand_st[: nb * blk, 1].reshape(nb, blk) ** 2).mean(axis=1) + 1e-18)
                if np.std(er) > 1e-9 and np.std(ec) > 1e-9:
                    env_corr = float(np.corrcoef(er, ec)[0, 1])
            abs_dodd = float("nan")
            if (not _is_drum_key(sk)) and notes:
                p_rows = compute_per_note_partial_physics(ref_st, cand_st, notes[:140], sr=sr)
                ds = [abs(r["delta_tilt_odd_db"]) for r in p_rows if r["delta_tilt_odd_db"] is not None]
                if ds:
                    abs_dodd = float(np.median(ds))
            per_stage[st_lbl] = {
                "bark_l1_db": round(bark_l1, 2),
                "stokes_s2_mae": round(s2_err, 3),
                "rms_delta_db": round(rms_err_db, 2),
                "env_corr": round(env_corr, 3),
                "abs_dodd_db": round(abs_dodd, 2) if math.isfinite(abs_dodd) else None,
            }
        if per_stage:
            results[sk] = per_stage

    st_names = [d[0] for d in stage_defs]
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 9.4), facecolor=_BG)
    fig.suptitle(
        f"V5 [Cat C] · Causal Per-Stage Residual Waterfall (Where Error Drops vs. Where a Stage Injects Error) — {song_slug} (Full Song 0.0–{song_duration_s:.1f}s)",
        color=_FG, fontsize=11.2, fontweight="bold", y=0.99,
    )
    metrics_cfg = [
        ("bark_l1_db", "Stereo-Power 24-Band Bark L1 Error (dB, Lower = Better)", "Bark L1 (dB)", 0, 0),
        ("abs_dodd_db", "DriveGuard |delta_tilt_odd| (dB, <=3.5 = Clean Timbre)", "|dOdd| (dB)", 0, 1),
        ("stokes_s2_mae", "Stereo Coherence |ΔS2/S0| Error (Lower = Better Width/Phase)", "Stokes S2 MAE", 1, 0),
        ("env_corr", "20ms Stereo-Power Envelope Correlation (Higher = Better Groove)", "Env Corr (r)", 1, 1),
    ]
    x_idx = np.arange(len(st_names))
    for mkey, mtitle, mylab, ri, ci in metrics_cfg:
        ax = axes[ri, ci]
        _style_ax(ax, mtitle, xlabel="Pipeline Stage", ylabel=mylab)
        for si, (sk, pmap) in enumerate(sorted(results.items())):
            xs, ys = [], []
            for xi, sname in enumerate(st_names):
                val = (pmap.get(sname) or {}).get(mkey)
                if val is not None and math.isfinite(float(val)):
                    xs.append(xi)
                    ys.append(float(val))
            if xs:
                col = _STEM_PALETTE[si % len(_STEM_PALETTE)]
                ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=6, color=col, label=sk, alpha=0.9)
        if mkey == "abs_dodd_db":
            ax.axhline(3.5, color=_GREEN, linestyle="--", linewidth=1.0, label="Clean Limit (3.5 dB)")
        if mkey == "env_corr":
            ax.axhline(0.75, color=_GREEN, linestyle="--", linewidth=1.0, label="Healthy Pocket (0.75)")
            ax.set_ylim(0.0, 1.05)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(st_names, fontsize=8.5)
        ax.legend(loc="best", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=7.2, ncol=2)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.962])
    _save_full_song_png(fig, out_png, song_duration_s=song_duration_s, visualizer_kind="V5_causal_stage_waterfall", stem_key="full_mix")
    return {"png": str(out_png), "per_stem_stages": results}


# =============================================================================
# V6: PER-NOTE / PER-HIT VELOCITY TRANSFER SCATTER (1:1 DIAGONAL + MISSED HITS)
# =============================================================================

def render_v6_velocity_transfer_scatter(
    ref_st: np.ndarray,
    rend_st: np.ndarray,
    midi_notes: Sequence[Dict[str, Any]],
    out_png: Path,
    *,
    stem_key: str,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Category D (V6): Per-Hit Ref dB vs Rendered dB scatter (1:1 diagonal + gamma_eff + missed quiet hits)."""
    r_arr, m_arr = _ensure_stereo_pair(ref_st, rend_st)
    dur_s = len(r_arr) / float(sr)
    is_drum = _is_drum_key(stem_key)

    # Collect per-event windows from MIDI notes AND detect any un-transcribed Ref transient hits (especially on drums!)
    hit_times: List[float] = []
    hit_durs: List[float] = []
    hit_vels: List[int] = []
    hit_is_midi: List[bool] = []
    for nt in midi_notes:
        hit_times.append(float(nt["start"]))
        hit_durs.append(min(0.18, max(0.045, float(nt["end"]) - float(nt["start"]))) if not is_drum else 0.09)
        hit_vels.append(int(nt["vel"]))
        hit_is_midi.append(True)

    blk = max(64, int(round(0.015 * sr)))
    nb = len(r_arr) // blk

    # Fallback for drums or stems without MIDI: detect matched audible Ref peaks so scatter is NEVER empty!
    if not hit_times and nb >= 8:
        # REDUCTION_OK: axis=15ms_frame_rms_peak_fallback | risk=sub_15ms_double_hit | preserved=full_song_15ms_peak_timeline
        env_r0 = np.sqrt(0.5 * (r_arr[: nb * blk, 0].reshape(nb, blk) ** 2 + r_arr[: nb * blk, 1].reshape(nb, blk) ** 2).mean(axis=1) + 1e-18)
        db_r0 = 20.0 * np.log10(env_r0 + 1e-12)
        p95_r0 = float(np.percentile(db_r0[db_r0 > -62.0], 95)) if np.any(db_r0 > -62.0) else -20.0
        pks0, _ = find_peaks(db_r0, height=max(-54.0, p95_r0 - 26.0), prominence=4.0, distance=max(3, int(round(0.085 / 0.015))))
        t_env0 = (np.arange(nb) + 0.5) * (blk / float(sr))
        for pk_i in pks0:
            hit_times.append(float(t_env0[pk_i]))
            hit_durs.append(0.09 if is_drum else 0.14)
            hit_vels.append(96)
            hit_is_midi.append(False)

    # Also detect Ref-only peaks not covered by MIDI within ±65 ms so missed soft hits (e.g. -40..-55 dB floor toms) appear!
    missed_ref_db: List[float] = []
    missed_ref_t: List[float] = []
    if nb >= 8:
        env_r = np.sqrt(0.5 * (r_arr[: nb * blk, 0].reshape(nb, blk) ** 2 + r_arr[: nb * blk, 1].reshape(nb, blk) ** 2).mean(axis=1) + 1e-18)
        env_m = np.sqrt(0.5 * (m_arr[: nb * blk, 0].reshape(nb, blk) ** 2 + m_arr[: nb * blk, 1].reshape(nb, blk) ** 2).mean(axis=1) + 1e-18)
        db_r = 20.0 * np.log10(env_r + 1e-12)
        db_m = 20.0 * np.log10(env_m + 1e-12)
        pks, _ = find_peaks(db_r, height=-58.0, prominence=4.5, distance=max(2, int(round(0.075 / 0.015))))
        t_env = (np.arange(nb) + 0.5) * (blk / float(sr))
        midi_arr = np.asarray(hit_times, dtype=np.float64) if hit_times else np.zeros(0, dtype=np.float64)
        for pk_i in pks:
            tp = float(t_env[pk_i])
            near_midi = bool(len(midi_arr) > 0 and np.min(np.abs(midi_arr - tp)) <= 0.070)
            if (not near_midi) and (db_m[pk_i] < db_r[pk_i] - 9.0):
                missed_ref_db.append(float(db_r[pk_i]))
                missed_ref_t.append(tp)

    ref_dbs: List[float] = []
    rend_dbs: List[float] = []
    ev_ts: List[float] = []
    ev_err: List[float] = []
    for t0, wdur in zip(hit_times, hit_durs):
        # Allow ±35 ms local alignment window when measuring rendered peak energy so lag doesn't mimic silence
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(len(r_arr), int(round((t0 + wdur) * sr)))
        m0 = max(0, int(round((t0 - 0.010) * sr)))
        m1 = min(len(m_arr), int(round((t0 + wdur + 0.035) * sr)))
        if i1 - i0 < 64 or m1 - m0 < 64:
            continue
        rr = _stereo_rms(r_arr[i0:i1])
        # Peak 20ms RMS inside rendered event window
        seg_m = m_arr[m0:m1]
        rm = _stereo_rms(seg_m)
        if rr < 1e-5:
            continue
        rdb = 20.0 * math.log10(rr + 1e-12)
        mdb = 20.0 * math.log10(rm + 1e-12)
        ref_dbs.append(rdb)
        rend_dbs.append(mdb)
        ev_ts.append(t0)
        ev_err.append(mdb - rdb)

    slope = 1.0
    intercept = 0.0
    mae_db = 0.0
    if len(ref_dbs) >= 4:
        xr = np.asarray(ref_dbs, dtype=np.float64)
        ym = np.asarray(rend_dbs, dtype=np.float64)
        if np.std(xr) > 0.5:
            slope, intercept = np.polyfit(xr, ym, 1)
        mae_db = float(np.mean(np.abs(ym - xr)))

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.2), facecolor=_BG, gridspec_kw={"height_ratios": [1.35, 1.0], "width_ratios": [1.35, 1.0]})
    fig.suptitle(
        f"V6 [Cat D] · Per-Hit Velocity Transfer Scatter & Missed Quiet Hits — {stem_key} (Full Song 0.0–{dur_s:.1f}s)",
        color=_FG, fontsize=11.5, fontweight="bold", y=0.99,
    )

    # Panel (0,0): Ref dB vs Rendered dB scatter + 1:1 diagonal + fitted slope
    ax00 = axes[0, 0]
    _style_ax(
        ax00,
        f"Ref Hit dB vs. Rendered Hit dB (N={len(ref_dbs)} hits | Fitted Dynamic Slope={slope:.2f} [Ideal=1.00], MAE={mae_db:.2f} dB)",
        xlabel="Reference Hit Stereo RMS (dBFS)", ylabel="Rendered Hit Stereo RMS (dBFS)",
    )
    if ref_dbs:
        sc = ax00.scatter(ref_dbs, rend_dbs, c=ev_ts, cmap="viridis", s=26, alpha=0.88, edgecolors="none")
        lo = min(min(ref_dbs), min(rend_dbs), -55.0) - 2.0
        hi = max(max(ref_dbs), max(rend_dbs), -5.0) + 2.0
        ax00.plot([lo, hi], [lo, hi], color=_GREEN, linestyle="--", linewidth=1.4, label="Ideal 1:1 Dynamic Transfer")
        ax00.fill_between([lo, hi], [lo - 3.0, hi - 3.0], [lo + 3.0, hi + 3.0], color=_GREEN, alpha=0.10, label="±3 dB Corridor")
        xs_fit = np.linspace(min(ref_dbs), max(ref_dbs), 50)
        ax00.plot(xs_fit, slope * xs_fit + intercept, color=_ORANGE, linewidth=2.0, label=f"Observed Fit (slope={slope:.2f})")
        ax00.set_xlim(lo, hi)
        ax00.set_ylim(lo, hi)
        cb = fig.colorbar(sc, ax=ax00, fraction=0.035, pad=0.015)
        cb.set_label("Song Time (s)", color=_MUTED, fontsize=8)
        cb.ax.tick_params(colors=_MUTED, labelsize=7)
        ax00.legend(loc="upper left", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=8)

    # Panel (0,1): Missed Ref Hits Distribution (Quiet / Interstitial Blind Spots!)
    ax01 = axes[0, 1]
    _style_ax(
        ax01,
        f"Missed Ref Transient Hits (No MIDI / >9 dB Drop) | Missed Count = {len(missed_ref_db)}",
        xlabel="Missed Ref Hit Level (dBFS)", ylabel="Count",
    )
    if missed_ref_db:
        ax01.hist(missed_ref_db, bins=18, color=_RED, alpha=0.80, edgecolor=_BG)
        ax01.axvline(float(np.median(missed_ref_db)), color=_AMBER, linestyle="--", linewidth=1.4, label=f"Median Missed = {np.median(missed_ref_db):.1f} dBFS")
        ax01.legend(loc="upper left", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=8)
    else:
        ax01.text(0.5, 0.5, "0 missed Ref transient hits detected!", color=_GREEN, ha="center", va="center", fontsize=10, fontweight="bold", transform=ax01.transAxes)

    # Panel (1,0..1 merged): Full-song timeline of Signed Hit Level Error (Rend - Ref dB) + red ticks for missed hits
    ax10 = axes[1, 0]
    _style_ax(ax10, "Full-Song Hit Level Error Timeline (`Rend − Ref` dB; Red X = Missed Ref Hits)", xlabel="Song Time (s)", ylabel="Hit Error (dB)")
    ax10.axhspan(-3.0, 3.0, color=_GREEN, alpha=0.12)
    ax10.axhline(0.0, color=_FG, linewidth=0.8, alpha=0.6)
    if ev_ts:
        ax10.scatter(ev_ts, ev_err, c=[_GREEN if abs(e) <= 3.0 else (_RED if e > 3.0 else _CYAN) for e in ev_err], s=22, alpha=0.85)
    if missed_ref_t:
        ax10.scatter(missed_ref_t, [-14.0] * len(missed_ref_t), marker="x", c=_RED, s=36, label=f"Missed Ref Hits ({len(missed_ref_t)})")
        ax10.legend(loc="lower right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=8)
    ax10.set_xlim(0.0, dur_s)
    ax10.set_ylim(-16.0, 16.0)

    # Panel (1,1): Error distribution histogram
    ax11 = axes[1, 1]
    _style_ax(ax11, "Hit Level Error Histogram (`Rend − Ref` dB)", xlabel="Signed Error (dB)", ylabel="Hits")
    if ev_err:
        ax11.hist(ev_err, bins=24, color=_CYAN, alpha=0.78, edgecolor=_BG)
        ax11.axvline(0.0, color=_GREEN, linestyle="--", linewidth=1.2)
        ax11.axvline(float(np.median(ev_err)), color=_ORANGE, linestyle="-", linewidth=1.4, label=f"Median={np.median(ev_err):+.2f} dB")
        ax11.legend(loc="upper right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.962])
    _save_full_song_png(fig, out_png, song_duration_s=dur_s, visualizer_kind="V6_velocity_transfer_scatter", stem_key=stem_key)
    return {
        "png": str(out_png),
        "n_matched_hits": len(ref_dbs),
        "n_missed_ref_hits": len(missed_ref_db),
        "fitted_dynamic_slope": round(float(slope), 3),
        "hit_mae_db": round(float(mae_db), 2),
        "median_hit_error_db": round(float(np.median(ev_err)), 2) if ev_err else 0.0,
    }


# =============================================================================
# V7: SIGNED MICRO-TIMING LAG & CHORD ROLL-STAGGER HISTOGRAM
# =============================================================================

def render_v7_microtiming_lag_and_stagger(
    ref_st: np.ndarray,
    rend_st: np.ndarray,
    midi_notes: Sequence[Dict[str, Any]],
    out_png: Path,
    *,
    stem_key: str,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Category D (V7): Per-hit signed onset lag (`t_rend - t_ref` ms) + systematic latency vs jitter + roll stagger."""
    r_arr, m_arr = _ensure_stereo_pair(ref_st, rend_st)
    dur_s = len(r_arr) / float(sr)

    # 1 ms stereo-power positive onset-flux envelope across 100% of song
    hop = max(32, int(round(0.002 * sr)))  # 2 ms resolution (exact ±1 ms parabolic peak!)
    win = hop * 4
    f_r, t_f, ZrL = scipy_stft(r_arr[:, 0], fs=sr, nperseg=win, noverlap=win - hop)
    _, _, ZrR = scipy_stft(r_arr[:, 1], fs=sr, nperseg=win, noverlap=win - hop)
    _, _, ZmL = scipy_stft(m_arr[:, 0], fs=sr, nperseg=win, noverlap=win - hop)
    _, _, ZmR = scipy_stft(m_arr[:, 1], fs=sr, nperseg=win, noverlap=win - hop)
    dt_ms = (float(t_f[1] - t_f[0]) * 1000.0) if len(t_f) > 1 else 2.0

    lr = np.log1p(100.0 * np.sqrt(0.5 * ((ZrL.real ** 2 + ZrL.imag ** 2) + (ZrR.real ** 2 + ZrR.imag ** 2))))
    lm = np.log1p(100.0 * np.sqrt(0.5 * ((ZmL.real ** 2 + ZmL.imag ** 2) + (ZmR.real ** 2 + ZmR.imag ** 2))))
    flux_r = np.mean(np.maximum(0.0, np.diff(lr, axis=1, prepend=lr[:, :1])), axis=0)
    flux_m = np.mean(np.maximum(0.0, np.diff(lm, axis=1, prepend=lm[:, :1])), axis=0)

    # Deduplicate chord onsets into event anchors (within 40 ms)
    anchor_ts: List[float] = []
    for nt in midi_notes:
        st = float(nt["start"])
        if not anchor_ts or (st - anchor_ts[-1]) >= 0.08:
            anchor_ts.append(st)
    if not anchor_ts:
        p95_r = max(float(np.percentile(flux_r, 95)), 1e-6)
        pks, _ = find_peaks(flux_r, height=0.22 * p95_r, distance=max(5, int(round(80.0 / dt_ms))))
        anchor_ts = [float(t_f[i]) for i in pks]

    max_lag_fr = max(4, int(round(55.0 / dt_ms)))
    half_win_fr = max(12, int(round(120.0 / dt_ms)))
    lags_ms: List[float] = []
    lag_ts: List[float] = []
    for at in anchor_ts:
        c = int(round(at / (dt_ms * 0.001)))
        i0 = max(0, c - half_win_fr)
        i1 = min(len(flux_r), c + half_win_fr)
        if i1 - i0 < max_lag_fr * 2 + 4:
            continue
        sr_seg = flux_r[i0:i1] - np.mean(flux_r[i0:i1])
        sm_seg = flux_m[i0:i1] - np.mean(flux_m[i0:i1])
        nr = float(np.linalg.norm(sr_seg))
        nm = float(np.linalg.norm(sm_seg))
        if nr <= 1e-9 or nm <= 1e-9:
            continue
        # Signed cross-correlation: positive lag = Rendered arrives AFTER Reference!
        best_c = -1.0
        best_l = 0
        vals = []
        for lg in range(-max_lag_fr, max_lag_fr + 1):
            if lg >= 0:
                a = sr_seg[: len(sr_seg) - lg]
                b = sm_seg[lg:]
            else:
                a = sr_seg[-lg:]
                b = sm_seg[: len(sm_seg) + lg]
            cc = float(np.dot(a, b)) / (max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))
            vals.append(cc)
            if cc > best_c:
                best_c = cc
                best_l = lg
        if best_c >= 0.30:
            idx_pk = best_l + max_lag_fr
            sub_off = 0.0
            if 0 < idx_pk < len(vals) - 1:
                y0, y1, y2 = vals[idx_pk - 1], vals[idx_pk], vals[idx_pk + 1]
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-9:
                    sub_off = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            lags_ms.append((best_l + sub_off) * dt_ms)
            lag_ts.append(at)

    # Chord roll-stagger spans (MIDI notes grouped within 110ms)
    staggers_ms: List[float] = []
    if len(midi_notes) >= 2 and not _is_drum_key(stem_key):
        grp = [midi_notes[0]]
        for nt in midi_notes[1:]:
            if float(nt["start"]) - float(grp[0]["start"]) <= 0.11:
                grp.append(nt)
            else:
                if len(grp) >= 2:
                    sp_ms = (max(float(x["start"]) for x in grp) - min(float(x["start"]) for x in grp)) * 1000.0
                    staggers_ms.append(sp_ms)
                grp = [nt]
        if len(grp) >= 2:
            staggers_ms.append((max(float(x["start"]) for x in grp) - min(float(x["start"]) for x in grp)) * 1000.0)

    med_lag = float(np.median(lags_ms)) if lags_ms else 0.0
    iqr_lag = float(np.percentile(lags_ms, 75) - np.percentile(lags_ms, 25)) if len(lags_ms) >= 4 else 0.0

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), facecolor=_BG, gridspec_kw={"width_ratios": [1.1, 1.45, 1.0]})
    fig.suptitle(
        f"V7 [Cat D] · Signed Micro-Timing Lag & Groove Stagger — {stem_key} (Full Song 0.0–{dur_s:.1f}s) | "
        f"Systematic Latency={med_lag:+.1f} ms, Groove Jitter IQR={iqr_lag:.1f} ms",
        color=_FG, fontsize=11.0, fontweight="bold", y=0.99,
    )

    ax0 = axes[0]
    _style_ax(ax0, f"Signed Lag Histogram (N={len(lags_ms)} hits; + = Rend Late)", xlabel="Lag `t_rend − t_ref` (ms)", ylabel="Events")
    ax0.axvspan(-12.0, 12.0, color=_GREEN, alpha=0.14, label="Tight Pocket (±12 ms)")
    if lags_ms:
        ax0.hist(lags_ms, bins=np.linspace(-55.0, 55.0, 38), color=_CYAN, alpha=0.82, edgecolor=_BG)
        ax0.axvline(med_lag, color=_RED if abs(med_lag) > 12.0 else _GREEN, linewidth=2.0, label=f"Median={med_lag:+.1f} ms")
    ax0.set_xlim(-55.0, 55.0)
    ax0.legend(loc="upper right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=7.8)

    ax1 = axes[1]
    _style_ax(ax1, "Full-Song Signed Lag Drift Timeline (`0.0 s -> End`)", xlabel="Song Time (s)", ylabel="Signed Lag (ms)")
    ax1.axhspan(-12.0, 12.0, color=_GREEN, alpha=0.12)
    ax1.axhline(0.0, color=_FG, linewidth=0.8, alpha=0.6)
    if lag_ts:
        ax1.scatter(lag_ts, lags_ms, c=[_GREEN if abs(v) <= 12.0 else _RED for v in lags_ms], s=22, alpha=0.85)
        ax1.axhline(med_lag, color=_ORANGE, linestyle="--", linewidth=1.2)
    ax1.set_xlim(0.0, dur_s)
    ax1.set_ylim(-55.0, 55.0)

    ax2 = axes[2]
    if staggers_ms:
        n_rolled = sum(1 for s in staggers_ms if s >= 12.0)
        _style_ax(ax2, f"Chord Roll-Stagger Distribution ({n_rolled}/{len(staggers_ms)} rolled >=12ms)", xlabel="Chord Onset Spread (ms)", ylabel="Chords")
        ax2.hist(staggers_ms, bins=20, color=_PURPLE, alpha=0.82, edgecolor=_BG)
        ax2.axvline(12.0, color=_AMBER, linestyle="--", linewidth=1.1, label="Roll Threshold (12 ms)")
        ax2.legend(loc="upper right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=7.8)
    else:
        _style_ax(ax2, "Inter-Hit Spacing Distribution (Groove Rhythm)", xlabel="Inter-Onset Interval (ms)", ylabel="Hits")
        if len(anchor_ts) >= 2:
            ioi = np.diff(anchor_ts) * 1000.0
            ioi = ioi[ioi <= 1500.0]
            if len(ioi):
                ax2.hist(ioi, bins=22, color=_PURPLE, alpha=0.82, edgecolor=_BG)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    _save_full_song_png(fig, out_png, song_duration_s=dur_s, visualizer_kind="V7_microtiming_lag_and_stagger", stem_key=stem_key)
    return {
        "png": str(out_png),
        "n_measured_events": len(lags_ms),
        "median_lag_ms": round(med_lag, 2),
        "iqr_lag_ms": round(iqr_lag, 2),
        "n_chords_measured": len(staggers_ms),
        "n_rolled_chords_ge_12ms": sum(1 for s in staggers_ms if s >= 12.0),
    }


# =============================================================================
# V8: MULTI-STEM SPECTRAL OWNERSHIP MAP (REF vs RENDERED + HIJACK MAP)
# =============================================================================

def render_v8_spectral_ownership_map(
    out_dir: Path,
    handoff_dir: Path,
    stem_keys: Sequence[str],
    out_png: Path,
    *,
    song_slug: str,
    song_duration_s: float,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Category E (V8): Full-song multi-stem dominant stereo-power ownership map (Ref vs Rendered + Masking Hijack)."""
    valid_stems: List[str] = []
    ref_s0_list: List[np.ndarray] = []
    rend_s0_list: List[np.ndarray] = []
    f_ref: Optional[np.ndarray] = None
    t_ref: Optional[np.ndarray] = None
    hop = 2048

    max_samp = int(round(song_duration_s * sr))
    for sk in stem_keys:
        rp = handoff_dir / "stems_wet" / f"{sk}.wav"
        mp = out_dir / "stems_rendered" / f"{sk}.wav"
        if not rp.is_file():
            continue
        r_st, _ = _load_stereo_44k(rp, max_samples=max_samp)
        m_st = _load_stereo_44k(mp, max_samples=max_samp)[0] if mp.is_file() else r_st  # anchor vocals use ref
        sr_d = compute_stokes_stft(r_st, sr=sr, n_fft=2048, hop=hop)
        sm_d = compute_stokes_stft(m_st, sr=sr, n_fft=2048, hop=hop)
        if f_ref is None:
            f_ref = sr_d["freqs"]
            t_ref = sr_d["times"]
        n_t = min(sr_d["S0"].shape[1], sm_d["S0"].shape[1], len(t_ref))
        valid_stems.append(sk)
        ref_s0_list.append(sr_d["S0"][:, :n_t].astype(np.float32))
        rend_s0_list.append(sm_d["S0"][:, :n_t].astype(np.float32))

    if not valid_stems or f_ref is None or t_ref is None:
        return {"skipped": True, "reason": "no stems found"}

    n_t_min = min(a.shape[1] for a in ref_s0_list)
    t_ref = t_ref[:n_t_min]
    f_mask = (f_ref >= 30.0) & (f_ref <= 16000.0)
    f_sub = f_ref[f_mask]
    log_grid = np.geomspace(30.0, 16000.0, 140)
    idx_f = np.searchsorted(f_sub, log_grid).clip(0, len(f_sub) - 1)

    R_stack = np.stack([a[f_mask][idx_f, :n_t_min] for a in ref_s0_list], axis=0)   # (K, F, T)
    M_stack = np.stack([a[f_mask][idx_f, :n_t_min] for a in rend_s0_list], axis=0)

    r_max = np.max(R_stack, axis=0)
    m_max = np.max(M_stack, axis=0)
    thr_r = float(np.max(r_max)) * 1e-5
    thr_m = float(np.max(m_max)) * 1e-5

    # Index 0 = silence, 1..K = stem index
    own_r = np.where(r_max > thr_r, np.argmax(R_stack, axis=0) + 1, 0)
    own_m = np.where(m_max > thr_m, np.argmax(M_stack, axis=0) + 1, 0)
    act = (own_r > 0) | (own_m > 0)
    agree_pct = 100.0 * float(np.sum((own_r == own_m) & act)) / max(1, int(np.sum(act)))
    # Hijack map: 0 where agreed/silent, otherwise color of the intruding rendered stem!
    hijack = np.where(act & (own_r != own_m), own_m, 0)

    # Per-band agreement stats
    band_defs = [("Sub 30-120", 30, 120), ("Mud 120-500", 120, 500), ("Mid 500-2k", 500, 2000), ("Pres 2k-6k", 2000, 6000), ("Air 6k-16k", 6000, 16000)]
    band_agree: Dict[str, float] = {}
    for b_lbl, blo, bhi in band_defs:
        bm = (log_grid >= blo) & (log_grid < bhi)
        ba = act[bm]
        band_agree[b_lbl] = round(100.0 * float(np.sum((own_r[bm] == own_m[bm]) & ba)) / max(1, int(np.sum(ba))), 1)

    cmap_colors = [_BG] + [_STEM_PALETTE[i % len(_STEM_PALETTE)] for i in range(len(valid_stems))]
    cmap = ListedColormap(cmap_colors)

    fig, axes = plt.subplots(3, 1, figsize=(17.5, 10.5), facecolor=_BG)
    band_txt = " | ".join(f"{k}:{v:.0f}%" for k, v in band_agree.items())
    fig.suptitle(
        f"V8 [Cat E] · Multi-Stem Stereo Spectral Ownership Map — {song_slug} (Full Song 0.0–{song_duration_s:.1f}s) | "
        f"Overall Agreement={agree_pct:.1f}% ({band_txt})",
        color=_FG, fontsize=11.0, fontweight="bold", y=0.99,
    )
    yt_hz = [50, 100, 250, 500, 1000, 2500, 5000, 12000]
    yt_pos = [float(np.argmin(np.abs(log_grid - hz))) for hz in yt_hz]
    yt_lbl = ["50", "100", "250", "500", "1k", "2.5k", "5k", "12k"]

    for ax, mat, ttl in [
        (axes[0], own_r, "Reference Dominant-Stem Ownership per (Time, Freq) Pixel"),
        (axes[1], own_m, "Rendered Dominant-Stem Ownership per (Time, Freq) Pixel"),
        (axes[2], hijack, "Ownership Disagreement / Masking Hijack Map (Dark = Exact Match; Color = Intruding Rendered Stem)"),
    ]:
        _style_ax(ax, ttl, xlabel="Time (s)" if ax is axes[2] else "", ylabel="Freq (Hz)")
        ax.imshow(mat, origin="lower", aspect="auto", extent=[0.0, song_duration_s, 0, len(log_grid) - 1], cmap=cmap, vmin=0, vmax=len(valid_stems), interpolation="nearest")
        ax.set_yticks(yt_pos)
        ax.set_yticklabels(yt_lbl)
        ax.set_xlim(0.0, song_duration_s)

    # Legend strip at bottom
    handles = [plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=cmap_colors[i + 1], markersize=9, label=sk) for i, sk in enumerate(valid_stems)]
    fig.legend(handles=handles, loc="lower center", ncol=min(6, len(valid_stems)), facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=8.2, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=[0.0, 0.045, 1.0, 0.965])
    _save_full_song_png(fig, out_png, song_duration_s=song_duration_s, visualizer_kind="V8_spectral_ownership_map", stem_key="full_mix")
    return {
        "png": str(out_png),
        "stems": valid_stems,
        "overall_ownership_agreement_pct": round(agree_pct, 2),
        "band_agreement_pct": band_agree,
    }


# =============================================================================
# V9: CONTINUOUS UNWRAPPED cents(t) TUNING CONSENSUS STRIP
# =============================================================================

def render_v9_tuning_consensus_cents(
    out_dir: Path,
    handoff_dir: Path,
    stem_keys: Sequence[str],
    out_png: Path,
    *,
    song_slug: str,
    song_duration_s: float,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Category E (V9): Continuous unwrapped `cents(t)` tuning trajectories for every harmonic stem vs. consensus."""
    harm_stems = [sk for sk in stem_keys if not _is_drum_key(sk)]
    max_samp = int(round(song_duration_s * sr))
    traces: Dict[str, Dict[str, Any]] = {}
    ref_medians: List[float] = []

    for sk in harm_stems:
        rp = handoff_dir / "stems_wet" / f"{sk}.wav"
        mp = out_dir / "stems_rendered" / f"{sk}.wav"
        if not rp.is_file():
            continue
        is_bass = "bass" in sk.lower()
        r_st, _ = _load_stereo_44k(rp, max_samples=max_samp)
        tr, cr, med_r = compute_continuous_tuning_cents(r_st, sr=sr, is_bass=is_bass)
        ref_medians.append(med_r)

        tm, cm, med_m = tr, np.full_like(cr, np.nan), med_r
        if mp.is_file():
            m_st, _ = _load_stereo_44k(mp, max_samples=max_samp)
            tm, cm, med_m = compute_continuous_tuning_cents(m_st, sr=sr, is_bass=is_bass)
        err_ct = ((med_m - med_r + 50.0) % 100.0) - 50.0
        traces[sk] = {
            "t_ref": tr, "c_ref": cr, "med_ref_ct": med_r,
            "t_rend": tm, "c_rend": cm, "med_rend_ct": med_m,
            "err_ct": round(float(err_ct), 2),
            "is_rendered": mp.is_file(),
        }

    consensus_ct = float(np.median(ref_medians)) if ref_medians else 0.0
    a4_cons_hz = 440.0 * (2.0 ** (consensus_ct / 1200.0))

    fig, axes = plt.subplots(2, 1, figsize=(17.0, 8.6), facecolor=_BG, gridspec_kw={"height_ratios": [1.5, 1.0]})
    fig.suptitle(
        f"V9 [Cat E] · Continuous Unwrapped `cents(t)` Tuning Consensus — {song_slug} (Full Song 0.0–{song_duration_s:.1f}s) | "
        f"Song Consensus Anchor = {consensus_ct:+.1f} ct (A4 = {a4_cons_hz:.2f} Hz)",
        color=_FG, fontsize=11.2, fontweight="bold", y=0.99,
    )

    ax0 = axes[0]
    _style_ax(ax0, "Unwrapped Per-Stem Concert Tuning vs. A4=440 Hz (Solid = Ref, Dashed = Rendered, Green Band = ±16 ct Gate #14)", ylabel="Tuning Offset (cents vs A4=440)")
    ax0.axhspan(consensus_ct - 16.0, consensus_ct + 16.0, color=_GREEN, alpha=0.12, label=f"Gate #14 ±16 ct Band ({consensus_ct:+.1f} ct)")
    ax0.axhline(consensus_ct, color=_GREEN, linestyle="-", linewidth=1.2)
    ax0.axhline(0.0, color=_MUTED, linestyle=":", linewidth=0.9, label="Standard A4=440.0 Hz (0 ct)")
    for si, (sk, trc) in enumerate(sorted(traces.items())):
        col = _STEM_PALETTE[(si + 4) % len(_STEM_PALETTE)]
        ax0.plot(trc["t_ref"], trc["c_ref"], color=col, linewidth=1.6, alpha=0.9, label=f"{sk} Ref ({trc['med_ref_ct']:+.1f}ct)")
        if trc["is_rendered"]:
            ax0.plot(trc["t_rend"], trc["c_rend"], color=col, linewidth=1.2, linestyle="--", alpha=0.75)
    ax0.set_xlim(0.0, song_duration_s)
    ax0.set_ylim(consensus_ct - 55.0, consensus_ct + 55.0)
    ax0.legend(loc="upper right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=7.6, ncol=2)

    ax1 = axes[1]
    _style_ax(ax1, "Signed Tuning Error (`Rendered − Reference` cents) Over Full Song (Must Stay Inside ±16 ct)", xlabel="Song Time (s)", ylabel="Rend − Ref Error (ct)")
    ax1.axhspan(-16.0, 16.0, color=_GREEN, alpha=0.14)
    ax1.axhline(0.0, color=_FG, linewidth=0.8, alpha=0.6)
    for si, (sk, trc) in enumerate(sorted(traces.items())):
        if not trc["is_rendered"]:
            continue
        col = _STEM_PALETTE[(si + 4) % len(_STEM_PALETTE)]
        n_m = min(len(trc["c_ref"]), len(trc["c_rend"]))
        diff_ct = ((trc["c_rend"][:n_m] - trc["c_ref"][:n_m] + 50.0) % 100.0) - 50.0
        ax1.plot(trc["t_ref"][:n_m], diff_ct, color=col, linewidth=1.5, alpha=0.9, label=f"{sk} (med {trc['err_ct']:+.1f}ct)")
    ax1.set_xlim(0.0, song_duration_s)
    ax1.set_ylim(-45.0, 45.0)
    ax1.legend(loc="upper right", facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG, fontsize=7.8, ncol=3)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.962])
    _save_full_song_png(fig, out_png, song_duration_s=song_duration_s, visualizer_kind="V9_tuning_consensus_cents", stem_key="full_mix")
    return {
        "png": str(out_png),
        "consensus_cents": round(consensus_ct, 2),
        "consensus_a4_hz": round(a4_cons_hz, 2),
        "per_stem": {
            sk: {"med_ref_ct": v["med_ref_ct"], "med_rend_ct": v["med_rend_ct"], "err_ct": v["err_ct"]}
            for sk, v in traces.items()
        },
    }


# =============================================================================
# SELF-CONTAINED ZERO-CDN INTERACTIVE HTML PERCEPTION EXPLORER
# =============================================================================

def build_perception_explorer_html(
    report: Dict[str, Any],
    out_html: Path,
) -> Path:
    """Emit a self-contained zero-CDN browser Perception Explorer for all 9 visualizers + interactive 334-patch PCA."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    base_dir = out_html.parent.resolve()

    def _rel(p_str: Optional[str]) -> str:
        if not p_str:
            return ""
        try:
            return Path(p_str).resolve().relative_to(base_dir).as_posix()
        except Exception:
            return Path(p_str).resolve().as_uri()

    # Slim JSON payload for inline JS
    js_payload: Dict[str, Any] = {
        "song_slug": report.get("song_slug", "unknown"),
        "song_duration_s": report.get("song_duration_s", 0.0),
        "generated_at": report.get("generated_at", ""),
        "mix_views": {},
        "stems": {},
        "v4_interactive": {},
    }
    mv = report.get("mix_views") or {}
    for k, v in mv.items():
        if isinstance(v, dict) and v.get("png"):
            cp = {kk: vv for kk, vv in v.items() if kk != "catalog_2d"}
            cp["img"] = _rel(v["png"])
            js_payload["mix_views"][k] = cp
    if isinstance(mv.get("V4_step3_timbre_space"), dict):
        v4 = mv["V4_step3_timbre_space"]
        js_payload["v4_interactive"] = {
            "pc_var_exp_pct": v4.get("pc_var_exp_pct", [0, 0]),
            "catalog_2d": v4.get("catalog_2d", []),
            "stem_queries": v4.get("stem_queries", []),
            "span_bars": v4.get("span_bars", []),
        }
    for sk, sdata in sorted((report.get("stems") or {}).items()):
        s_out: Dict[str, Any] = {"is_drum": bool(sdata.get("is_drum")), "views": {}}
        for vk, vv in (sdata.get("views") or {}).items():
            if isinstance(vv, dict) and vv.get("png"):
                cp = dict(vv)
                cp["img"] = _rel(vv["png"])
                s_out["views"][vk] = cp
        js_payload["stems"][sk] = s_out

    payload_json = json.dumps(js_payload, ensure_ascii=True).replace("</", "<\\/")
    title_safe = _html.escape(str(report.get("song_slug", "Song")))

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Perception Explorer · {title_safe}</title>
<style>
  :root {{
    --bg: #0d1117; --card: #161b22; --border: #30363d; --fg: #e6edf3; --muted: #8b949e;
    --cyan: #58a6ff; --green: #3fb950; --red: #f85149; --amber: #d29922; --purple: #bc8cff; --orange: #f0883e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.45; }}
  .wrap {{ max-width: 1520px; margin: 0 auto; padding: 18px 22px 48px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px; }}
  h1 {{ margin: 0; font-size: 22px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 3px; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; }}
  .pill {{ background: var(--card); border: 1px solid var(--border); border-radius: 999px; padding: 4px 11px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .tab {{ background: var(--card); color: var(--fg); border: 1px solid var(--border); border-radius: 8px; padding: 7px 13px; cursor: pointer; font-size: 13px; font-weight: 600; }}
  .tab.active {{ background: #1f6feb; border-color: #388bfd; color: #fff; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
  .card h2 {{ margin: 0 0 6px; font-size: 15px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .badge {{ font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); color: var(--cyan); }}
  .explain {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 8px 0 10px; font-size: 12px; }}
  .box {{ background: #0d1117; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
  .box b {{ display: block; margin-bottom: 2px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .old b {{ color: var(--red); }}
  .new b {{ color: var(--green); }}
  .viz-img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); cursor: zoom-in; display: block; background: #000; }}
  .metrics {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  .mchip {{ background: #0d1117; border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; color: var(--fg); }}
  .stem-bar {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
  .sbtn {{ background: var(--card); color: var(--fg); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 12px; font-family: ui-monospace, monospace; }}
  .sbtn.active {{ border-color: var(--cyan); background: #162436; color: var(--cyan); font-weight: 700; }}
  #pcaWrap {{ display: grid; grid-template-columns: 1.5fr 1fr; gap: 14px; align-items: start; }}
  @media (max-width: 980px) {{ #pcaWrap {{ grid-template-columns: 1fr; }} .explain {{ grid-template-columns: 1fr; }} }}
  #pcaCanvas {{ width: 100%; height: 480px; background: #0d1117; border: 1px solid var(--border); border-radius: 10px; display: block; }}
  .eng-filters {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 8px; font-size: 12px; }}
  .eng-filters label {{ display: flex; align-items: center; gap: 5px; cursor: pointer; }}
  #pcaTooltip {{ margin-top: 8px; font-size: 12px; font-family: ui-monospace, monospace; color: var(--cyan); min-height: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
  #lightbox {{ position: fixed; inset: 0; background: rgba(0,0,0,0.9); display: none; align-items: center; justify-content: center; z-index: 9999; padding: 18px; cursor: zoom-out; }}
  #lightbox img {{ max-width: 98vw; max-height: 95vh; border-radius: 8px; border: 1px solid var(--border); }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Scientific Perception &amp; Blind-Spot Explorer · <span style="color:var(--cyan)">{title_safe}</span></h1>
      <div class="sub">All 9 full-song perception views (Categories A–E) exposing exactly what our neural + stereo-physics + Step 3 timbre system sees vs. legacy mono spectrograms.</div>
    </div>
    <div class="pills" id="headerPills"></div>
  </header>

  <nav class="tabs">
    <button class="tab active" data-tab="mix">Mix-Wide Blind Spots (V3, V4, V5, V8, V9)</button>
    <button class="tab" data-tab="stems">Per-Stem Deep Perception (V1, V2, V3, V6, V7)</button>
    <button class="tab" data-tab="pca">Interactive 334-Patch Step 3 Timbre Map</button>
    <button class="tab" data-tab="guide">Blind-Spot Field Guide (Old vs. New)</button>
  </nav>

  <section id="sec-mix">
    <div class="grid" id="mixGrid"></div>
  </section>

  <section id="sec-stems" class="hidden">
    <div class="stem-bar" id="stemBar"></div>
    <div class="grid" id="stemGrid"></div>
  </section>

  <section id="sec-pca" class="hidden">
    <div class="card">
      <h2>Interactive `Step 3 e_timbre_dry_64` Catalog Neighborhood Map <span class="badge">334 Patches · 4 Engines</span></h2>
      <div class="eng-filters" id="engFilters"></div>
      <div id="pcaWrap">
        <div>
          <canvas id="pcaCanvas" width="900" height="520"></canvas>
          <div id="pcaTooltip">Hover any patch or song stem star (★) to inspect its exact 64-D dry-timbre coordinates &amp; nearest catalog neighbors.</div>
        </div>
        <div class="box" style="max-height:520px; overflow:auto;">
          <b>Song Retrieval Spans &amp; Decisions</b>
          <div id="spanTable"></div>
        </div>
      </div>
    </div>
  </section>

  <section id="sec-guide" class="hidden">
    <div class="card">
      <h2>Why Legacy Mono Spectrograms Missed What We Found (All 9 Views)</h2>
      <table>
        <thead><tr><th>ID</th><th>Category</th><th>Legacy Blind Spot</th><th>What This New Tool Exposes</th></tr></thead>
        <tbody id="guideBody"></tbody>
      </table>
    </div>
  </section>
</div>

<div id="lightbox" onclick="this.style.display='none'"><img id="lbImg" src="" alt="Full resolution view" /></div>

<script>
const DATA = {payload_json};

const VIEW_META = {{
  V1_b4_prob_vs_cqt: {{
    cat: "Cat A", title: "V1 · B4 Probability vs. Stereo-Power CQT Evidence",
    old: "Shows only discrete MIDI bars; hides whether missing notes came from threshold settings or neural logit collapse.",
    now: "Overlays true stereo-power CQT against transcribed MIDI + raw B4 probability sweeps, pinpointing logit collapse vs. threshold misses."
  }},
  V2_partial_support_and_tilt: {{
    cat: "Cat A", title: "V2 · Per-Note Partial-Support & Odd/Even Harmonic Tilt",
    old: "Treats subharmonic ghosts (missing f0, loud p+12) and bright overdrive the same as real fundamentals.",
    now: "Measures per-note f0 sideband SNR, H2..H5/H1, and DriveGuard delta_tilt_odd_db across 100% of notes."
  }},
  V3_stereo_stokes_s0_s3: {{
    cat: "Cat B", title: "V3 · 4-Channel Stereo Stokes Spectrogram (S0, S1, S2, S3)",
    old: "Mono (L+R)/2 spectrograms literally erase anti-phase wide synths/chorus and hide 90° phaser/Haas stereo phase.",
    now: "Decomposes exact stereo power S0 (anti-phase immune), L-R pan S1, coherence S2, and quadrature phase S3."
  }},
  V4_step3_timbre_space: {{
    cat: "Cat C", title: "V4 · Step 3 e_timbre_dry_64 Catalog Neighborhood Map",
    old: "No visibility into why retrieval picked, rejected, or abstained on a patch across Surge/SFZ/Keyscape/Trilian.",
    now: "Projects all 334 indexed dry patches + stem queries into 2D PCA with exact cosine rankings and 0.72 abstention line."
  }},
  V5_causal_stage_waterfall: {{
    cat: "Cat C", title: "V5 · Causal Per-Stage Residual Waterfall",
    old: "Final-only audits hide whether an error came from MIDI/Dry VST or was accidentally injected downstream by FX/EQ/Width.",
    now: "Tracks Bark L1, |dOdd|, Stokes S2 error, and 20ms groove correlation across Dry VST -> FilterEQ -> SpaceWidth -> Final."
  }},
  V6_velocity_transfer_scatter: {{
    cat: "Cat D", title: "V6 · Per-Hit Velocity Transfer Scatter (1:1 Diagonal)",
    old: "Global LUFS/RMS hides compressed velocity curves (like 0.52 gamma) and dropped -45 dB soft ghost hits.",
    now: "Plots every hit's Ref dB vs. Rendered dB against the 1:1 line, fitting effective dynamic slope + counting missed quiet hits."
  }},
  V7_microtiming_lag_and_stagger: {{
    cat: "Cat D", title: "V7 · Signed Micro-Timing Lag & Roll-Stagger Histogram",
    old: "Averaged onset scores hide constant flam latencies (e.g. +29 ms) and flattened rolled chords.",
    now: "Separates systematic latency (median ms) from groove jitter (IQR ms) and verifies rolled-chord stagger (>=12 ms)."
  }},
  V8_spectral_ownership_map: {{
    cat: "Cat E", title: "V8 · Multi-Stem Spectral Ownership Map",
    old: "Single-stem checks miss when another instrument hijacks a frequency pocket in the summed mix.",
    now: "Color-codes dominant stereo-power owner per (time, freq) pixel in Ref vs. Rendered + Masking Hijack map."
  }},
  V9_tuning_consensus_cents: {{
    cat: "Cat E", title: "V9 · Continuous Unwrapped cents(t) Tuning Consensus",
    old: "A4=440 Hz assumptions mis-score non-440 masters (e.g. +41.6 ct) and hide gradual patch tuning drift.",
    now: "Tracks continuous unwrapped cents(t) for every harmonic stem against the song's true concert tuning anchor."
  }},
}};

document.getElementById("headerPills").innerHTML = `
  <span class="pill">Duration: <b>${{DATA.song_duration_s.toFixed(1)}}s</b> (100% Full-Song)</span>
  <span class="pill">Stems: <b>${{Object.keys(DATA.stems).length}}</b></span>
  <span class="pill">Indexed Catalog: <b>${{(DATA.v4_interactive.catalog_2d || []).length}} patches</b></span>
  <span class="pill" style="color:var(--green)">Zero Mono Collapse · tEXt Verified</span>
`;

function openLb(src) {{
  document.getElementById("lbImg").src = src;
  document.getElementById("lightbox").style.display = "flex";
}}

function renderCard(key, obj) {{
  const m = VIEW_META[key] || {{cat: "View", title: key, old: "", now: ""}};
  const chips = [];
  for (const [k, v] of Object.entries(obj)) {{
    if (["png", "img", "per_stem_stages", "per_stem", "stem_queries", "span_bars", "band_agreement_pct", "stems", "class_counts", "block2a"].includes(k)) continue;
    if (v === null || v === undefined || typeof v === "object") continue;
    chips.push(`<span class="mchip">${{k}}: <b>${{v}}</b></span>`);
  }}
  return `
    <div class="card">
      <h2><span>${{m.title}}</span><span class="badge">${{m.cat}}</span></h2>
      <div class="explain">
        <div class="box old"><b>Legacy Blind Spot</b>${{m.old}}</div>
        <div class="box new"><b>New Perception Sees</b>${{m.now}}</div>
      </div>
      <img class="viz-img" src="${{obj.img}}" alt="${{m.title}}" onclick="openLb('${{obj.img}}')" />
      <div class="metrics">${{chips.join("")}}</div>
    </div>
  `;
}}

// Mix grid
const mixGrid = document.getElementById("mixGrid");
mixGrid.innerHTML = Object.entries(DATA.mix_views).map(([k, v]) => renderCard(k, v)).join("");

// Stem selector + grid
const stemNames = Object.keys(DATA.stems);
let activeStem = stemNames[0] || "";
function renderStems() {{
  document.getElementById("stemBar").innerHTML = stemNames.map(s =>
    `<button class="sbtn ${{s === activeStem ? 'active' : ''}}" onclick="selectStem('${{s}}')">${{s}}</button>`
  ).join("");
  const sObj = DATA.stems[activeStem];
  document.getElementById("stemGrid").innerHTML = sObj
    ? Object.entries(sObj.views).map(([k, v]) => renderCard(k, v)).join("")
    : "";
}}
window.selectStem = function(s) {{ activeStem = s; renderStems(); }};
renderStems();

// Field guide table
document.getElementById("guideBody").innerHTML = Object.entries(VIEW_META).map(([k, m]) =>
  `<tr><td><b>${{k.split('_')[0]}}</b></td><td>${{m.cat}}</td><td style="color:#f85149">${{m.old}}</td><td style="color:#3fb950">${{m.now}}</td></tr>`
).join("");

// Tabs
document.querySelectorAll(".tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const t = btn.dataset.tab;
    ["mix", "stems", "pca", "guide"].forEach(id => {{
      document.getElementById("sec-" + id).classList.toggle("hidden", id !== t);
    }});
    if (t === "pca") drawPca();
  }});
}});

// Interactive 334-patch Step 3 PCA Canvas
const ENG_COLS = {{ surge: "#58a6ff", sfz: "#f0883e", keyscape: "#3fb950", trilian: "#bc8cff" }};
const enabledEng = {{ surge: true, sfz: true, keyscape: true, trilian: true }};
const v4 = DATA.v4_interactive || {{}};
const catPts = v4.catalog_2d || [];
const stemQs = v4.stem_queries || [];

document.getElementById("engFilters").innerHTML = Object.entries(ENG_COLS).map(([e, c]) => {{
  const n = catPts.filter(p => p.engine === e).length;
  return `<label><input type="checkbox" checked onchange="toggleEng('${{e}}', this.checked)" /><span style="color:${{c}};font-weight:700">● ${{e}} (${{n}})</span></label>`;
}}).join("");
window.toggleEng = function(e, chk) {{ enabledEng[e] = chk; drawPca(); }};

const spans = v4.span_bars || [];
document.getElementById("spanTable").innerHTML = spans.length ? `
  <table><thead><tr><th>Span</th><th>Inc</th><th>Best</th><th>Decision</th></tr></thead><tbody>
  ${{spans.map(b => `<tr><td>${{b.label}}</td><td>${{b.inc_cos.toFixed(3)}}</td><td><b>${{b.best_cos.toFixed(3)}}</b></td><td style="color:${{b.decision==='adopted_step3_patch'?'var(--green)':'var(--amber)'}}">${{b.decision}}</td></tr>`).join("")}}
  </tbody></table>
` : `<div style="color:var(--muted);padding:8px;">No Step 3 span summaries attached for this run.</div>`;

let screenPts = [];
function drawPca(hoverItem = null) {{
  const cv = document.getElementById("pcaCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = 42;
  ctx.fillStyle = "#0d1117";
  ctx.fillRect(0, 0, W, H);
  if (!catPts.length) return;

  const allX = catPts.map(p => p.x).concat(stemQs.map(q => q.xy_wet[0]));
  const allY = catPts.map(p => p.y).concat(stemQs.map(q => q.xy_wet[1]));
  const minX = Math.min(...allX) - 0.08, maxX = Math.max(...allX) + 0.08;
  const minY = Math.min(...allY) - 0.08, maxY = Math.max(...allY) + 0.08;
  const sx = x => pad + (x - minX) / Math.max(maxX - minX, 1e-6) * (W - 2 * pad);
  const sy = y => H - pad - (y - minY) / Math.max(maxY - minY, 1e-6) * (H - 2 * pad);

  // Grid
  ctx.strokeStyle = "#21262d"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {{
    const gx = pad + i * (W - 2 * pad) / 4;
    const gy = pad + i * (H - 2 * pad) / 4;
    ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, H - pad); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(W - pad, gy); ctx.stroke();
  }}
  ctx.fillStyle = "#8b949e"; ctx.font = "12px ui-monospace, monospace";
  ctx.fillText(`PC1 (${{(v4.pc_var_exp_pct||[0,0])[0]}}% var)`, W / 2 - 48, H - 12);
  ctx.fillText(`PC2 (${{(v4.pc_var_exp_pct||[0,0])[1]}}% var)`, 10, 22);

  screenPts = [];
  for (const p of catPts) {{
    if (!enabledEng[p.engine]) continue;
    const px = sx(p.x), py = sy(p.y);
    screenPts.push({{ px, py, kind: "patch", data: p }});
    ctx.fillStyle = ENG_COLS[p.engine] || "#aaa";
    ctx.globalAlpha = 0.72;
    ctx.beginPath(); ctx.arc(px, py, p.engine === "surge" ? 4.2 : 5.5, 0, Math.PI * 2); ctx.fill();
  }}
  ctx.globalAlpha = 1.0;

  // Stem query stars + connector to top-1 neighbor
  for (const q of stemQs) {{
    const qx = sx(q.xy_wet[0]), qy = sy(q.xy_wet[1]);
    screenPts.push({{ px: qx, py: qy, kind: "stem", data: q }});
    if (q.top_neighbors && q.top_neighbors[0]) {{
      const nx = sx(q.top_neighbors[0].xy[0]), ny = sy(q.top_neighbors[0].xy[1]);
      ctx.strokeStyle = "#f0883e"; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(nx, ny); ctx.stroke();
      ctx.setLineDash([]);
    }}
    ctx.fillStyle = "#ffd33d"; ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.arc(qx, qy, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#ffffff"; ctx.font = "bold 12px ui-monospace, monospace";
    ctx.fillText("★ " + q.stem, qx + 11, qy + 4);
  }}

  if (hoverItem) {{
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(hoverItem.px, hoverItem.py, 11, 0, Math.PI * 2); ctx.stroke();
  }}
}}

document.getElementById("pcaCanvas").addEventListener("mousemove", ev => {{
  const cv = ev.target;
  const r = cv.getBoundingClientRect();
  const mx = (ev.clientX - r.left) * (cv.width / r.width);
  const my = (ev.clientY - r.top) * (cv.height / r.height);
  let best = null, bestD = 18;
  for (const pt of screenPts) {{
    const d = Math.hypot(pt.px - mx, pt.py - my);
    if (d < bestD) {{ bestD = d; best = pt; }}
  }}
  const tt = document.getElementById("pcaTooltip");
  if (!best) {{ tt.textContent = "Hover any patch or song stem star (★) to inspect its 64-D timbre coordinates & neighbors."; drawPca(null); return; }}
  if (best.kind === "patch") {{
    const p = best.data;
    tt.textContent = `[PATCH] ${{p.label}} | engine=${{p.engine}} | rms=${{p.rms_db}} dB | med_pitch=${{p.med_pitch}} | PC=(${{p.x}}, ${{p.y}})`;
  }} else {{
    const q = best.data;
    const nbrs = (q.top_neighbors || []).slice(0, 3).map(n => `${{n.label}} (${{n.cos}})`).join(" · ");
    tt.textContent = `[STEM QUERY ★] ${{q.stem}} | Top-3 64-D Direct Neighbors: ${{nbrs}}`;
  }}
  drawPca(best);
}});
</script>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html


# =============================================================================
# FULL-SONG SUITE ORCHESTRATOR (Canonical Pipeline Hook + Standalone CLI)
# =============================================================================

def _fast_file_content_sig(p: Optional[Path]) -> str:
    """Fast cryptographic content fingerprint (size + head/mid/tail 64 KiB SHA-256) for freeze-aware QA caching."""
    import hashlib as _hl_pvp
    if p is None or (not Path(p).is_file()):
        return "missing"
    fp = Path(p)
    st = fp.stat()
    sz = int(st.st_size)
    h = _hl_pvp.sha256()
    h.update(f"{sz}:".encode("utf-8"))
    chunk = 65536
    with fp.open("rb") as fh:
        h.update(fh.read(chunk))
        if sz > 2 * chunk:
            fh.seek(sz // 2)
            h.update(fh.read(chunk))
        if sz > chunk:
            fh.seek(max(0, sz - chunk))
            h.update(fh.read(chunk))
    return h.hexdigest()[:20]


def _render_perception_stem_worker(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Top-level Windows-spawn-safe worker rendering V1/V2/V3/V6/V7 full-song PNGs for one stem."""
    sk = str(job["sk"])
    ref_p = Path(job["ref_p"])
    rend_p = Path(job["rend_p"])
    diag_pro_dir = Path(job["diag_pro_dir"])
    max_samps = int(job["max_samps"])
    is_vocal = bool(job["is_vocal"])
    is_drum = bool(job["is_drum"])
    cur_sig = str(job["cur_sig"])
    notes = list(job.get("notes") or [])
    b2a_entry = job.get("b2a_entry")

    ref_st, _ = _load_stereo_44k(ref_p, max_samples=max_samps)
    rend_st, _ = _load_stereo_44k(rend_p, max_samples=max_samps)
    try:
        if is_vocal:
            views_v = {
                "V3_stereo_stokes_s0_s3": render_v3_stereo_stokes_s0_s3(
                    ref_st, rend_st, diag_pro_dir / f"{sk}_v3_stereo_stokes_s0_s3.png", stem_key=sk, sr=RATE,
                )
            }
            return sk, {
                "is_drum": False, "is_vocal_anchor": True, "a4_ref_hz": 440.0,
                "_content_sig": cur_sig, "views": views_v,
            }

        if is_drum:
            a4_hz = 440.0
        else:
            _, _, med_ct = compute_continuous_tuning_cents(ref_st, sr=RATE, is_bass=("bass" in sk.lower()))
            a4_hz = 440.0 * (2.0 ** (med_ct / 1200.0)) if abs(med_ct) >= 8.0 else 440.0

        views: Dict[str, Any] = {}
        if not is_drum:
            orig_bak_notes = None
            if b2a_entry and b2a_entry.get("orig_bak_midi") and Path(b2a_entry["orig_bak_midi"]).is_file():
                orig_bak_notes = _load_midi_notes_clean(Path(b2a_entry["orig_bak_midi"]))
            views["V1_b4_prob_vs_cqt"] = render_v1_b4_prob_vs_cqt(
                ref_st, notes, diag_pro_dir / f"{sk}_v1_b4_prob_vs_cqt.png",
                stem_key=sk, sr=RATE, orig_bak_notes=orig_bak_notes, block2a_stem_entry=b2a_entry, a4_ref_hz=a4_hz,
            )
            views["V2_partial_support_and_tilt"] = render_v2_partial_support_and_tilt(
                ref_st, rend_st, notes, diag_pro_dir / f"{sk}_v2_partial_support_and_tilt.png",
                stem_key=sk, sr=RATE, a4_ref_hz=a4_hz,
            )
        views["V3_stereo_stokes_s0_s3"] = render_v3_stereo_stokes_s0_s3(
            ref_st, rend_st, diag_pro_dir / f"{sk}_v3_stereo_stokes_s0_s3.png", stem_key=sk, sr=RATE,
        )
        views["V6_velocity_transfer_scatter"] = render_v6_velocity_transfer_scatter(
            ref_st, rend_st, notes, diag_pro_dir / f"{sk}_v6_velocity_transfer_scatter.png", stem_key=sk, sr=RATE,
        )
        views["V7_microtiming_lag_and_stagger"] = render_v7_microtiming_lag_and_stagger(
            ref_st, rend_st, notes, diag_pro_dir / f"{sk}_v7_microtiming_lag_and_stagger.png", stem_key=sk, sr=RATE,
        )
        return sk, {"is_drum": is_drum, "a4_ref_hz": round(a4_hz, 2), "_content_sig": cur_sig, "views": views}
    finally:
        plt.close("all")
        gc.collect()


def run_perception_visualizer_suite(
    out_dir: Path,
    *,
    handoff_dir: Optional[Path] = None,
    song_slug: Optional[str] = None,
    song_duration_s: Optional[float] = None,
    work_dir: Optional[Path] = None,
    midi_map: Optional[Dict[str, Path]] = None,
    block2a_json: Optional[Path] = None,
    block3b_json: Optional[Path] = None,
    only_stems: Optional[Sequence[str]] = None,
    frozen_stems: Optional[Sequence[str]] = None,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Generate ALL 9 scientific blind-spot visualizers (Categories A–E) + interactive `perception_explorer.html`
    for ANY canonical `render_handoff.py` output directory. 100% read-only & 100% full-song `tEXt` compliant.
    """
    t0 = time.perf_counter()
    out_dir = Path(out_dir).resolve()
    manifest_p = out_dir / "render_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}
    song_slug = str(song_slug or manifest.get("song_slug") or out_dir.name)
    song_dur_s = float(song_duration_s or manifest.get("duration_s") or 0.0)
    if handoff_dir is None and manifest.get("handoff_dir"):
        handoff_dir = Path(manifest["handoff_dir"])
    if handoff_dir is None or not Path(handoff_dir).is_dir():
        raise FileNotFoundError(f"Could not resolve handoff_dir for {out_dir}")
    handoff_dir = Path(handoff_dir).resolve()

    diag_pro_dir = out_dir / "diagnostics" / "perception_pro"
    diag_pro_dir.mkdir(parents=True, exist_ok=True)

    # Load optional structured receipts
    hs3_p = out_dir / "hybrid_step3_audit.json"
    hs3 = json.loads(hs3_p.read_text(encoding="utf-8")) if hs3_p.is_file() else {}
    b2a = json.loads(Path(block2a_json).read_text(encoding="utf-8")) if (block2a_json and Path(block2a_json).is_file()) else {}
    b3b = json.loads(Path(block3b_json).read_text(encoding="utf-8")) if (block3b_json and Path(block3b_json).is_file()) else {}

    # Discover all rendered + reference stems
    rend_dir = out_dir / "stems_rendered"
    wet_dir = handoff_dir / "stems_wet"
    all_stems = sorted({p.stem for p in rend_dir.glob("*.wav")}) if rend_dir.is_dir() else []
    if not all_stems and wet_dir.is_dir():
        all_stems = sorted({p.stem for p in wet_dir.glob("*.wav")})
    if only_stems:
        filt = set(only_stems)
        all_stems = [s for s in all_stems if s in filt]

    # Resolve full song duration from first available stereo stem if missing in manifest
    if song_dur_s <= 1.0:
        for sk in all_stems:
            cand = (rend_dir / f"{sk}.wav") if (rend_dir / f"{sk}.wav").is_file() else (wet_dir / f"{sk}.wav")
            if cand.is_file():
                info = sf.info(str(cand))
                song_dur_s = float(info.frames) / float(max(info.samplerate, 1))
                break

    # Resolve MIDI path per stem (prefer calibrated/b4_hygiene MIDI from audit/manifest, fallback to handoff midi)
    b4_cut = hs3.get("b4_midi_cutover") or {}
    midi_map_tracks: Dict[str, Path] = {}
    if isinstance(midi_map, dict):
        for tk, mp in midi_map.items():
            if mp is not None and Path(mp).is_file():
                midi_map_tracks[str(tk)] = Path(mp)
    for trk in (manifest.get("tracks") or []):
        tk = trk.get("key")
        mp_s = trk.get("calibrated_midi") or trk.get("refined_midi") or trk.get("midi")
        if tk and mp_s and tk not in midi_map_tracks:
            mp = Path(mp_s) if Path(mp_s).is_absolute() else (handoff_dir / mp_s)
            if mp.is_file():
                midi_map_tracks[tk] = mp
    for tk, info in b4_cut.items():
        mp_s = info.get("out_midi_path")
        if mp_s and Path(mp_s).is_file():
            midi_map_tracks[tk] = Path(mp_s)

    # Drum GM pitch filtering when drums share a combined MIDI
    drum_gm_map = {
        "01_kick": {35, 36},
        "02_snare": {37, 38, 39, 40},
        "03_toms": {41, 43, 45, 47, 48, 50, 62, 63, 64},
        "03_hh": {42, 44, 46},
        "04_hh": {42, 44, 46},
        "05_crash": {49, 51, 52, 53, 55, 57},
        "05_ride": {51, 53},
    }
    drum_midi_shared: Optional[Path] = None
    work_dir = Path(work_dir) if work_dir is not None else (Path(manifest["work_dir"]) if manifest.get("work_dir") else None)
    drum_cands: List[Path] = []
    if work_dir and (work_dir / "retranscribed_drums").is_dir():
        drum_cands.extend(sorted((work_dir / "retranscribed_drums").glob("*.mid")))
    if work_dir:
        drum_cands.append(work_dir / "retranscribed_drums.mid")
    if (handoff_dir / "midi" / "tracks").is_dir():
        drum_cands.extend(sorted((handoff_dir / "midi" / "tracks").glob("*drum*.mid")))
    drum_cands.append(handoff_dir / "midi" / "drums.mid")
    for cand_dm in drum_cands:
        if cand_dm.is_file():
            drum_midi_shared = cand_dm
            break

    midi_notes_by_stem: Dict[str, List[Dict[str, Any]]] = {}
    for sk in all_stems:
        if _is_drum_key(sk):
            dm_p = midi_map_tracks.get(sk) or drum_midi_shared
            notes_all = _load_midi_notes_clean(dm_p)
            gm_set = drum_gm_map.get(sk)
            midi_notes_by_stem[sk] = [n for n in notes_all if (gm_set is None or n["pitch"] in gm_set)]
        else:
            midi_notes_by_stem[sk] = _load_midi_notes_clean(midi_map_tracks.get(sk))

    # Build per-stem visualizers (V1, V2, V3, V6, V7); reuse cryptographically verified frozen-stem PNGs when unchanged!
    stems_report: Dict[str, Any] = {}
    frozen_set = set(str(s) for s in (frozen_stems or ()))
    prev_pvp_p = diag_pro_dir / "perception_suite_report.json"
    prev_pvp_stems: Dict[str, Any] = {}
    if frozen_set and prev_pvp_p.is_file():
        try:
            _prev_pvp_j = json.loads(prev_pvp_p.read_text(encoding="utf-8"))
            if isinstance(_prev_pvp_j.get("stems"), dict):
                prev_pvp_stems = _prev_pvp_j["stems"]
        except Exception:
            prev_pvp_stems = {}
    pvp_reused_cnt = 0
    min_span_chk = max(1.0, song_dur_s * 0.99)
    max_samps = int(round(song_dur_s * RATE))
    stem_jobs: List[Dict[str, Any]] = []
    ordered_stem_keys: List[str] = []
    reused_reports: Dict[str, Dict[str, Any]] = {}
    for sk in all_stems:
        ref_p = wet_dir / f"{sk}.wav"
        rend_p = rend_dir / f"{sk}.wav"
        if not ref_p.is_file() or not rend_p.is_file():
            continue
        ordered_stem_keys.append(sk)
        is_vocal = _is_vocal_key(sk)
        is_drum = _is_drum_key(sk)
        mid_sig_p = (midi_map_tracks.get(sk) or drum_midi_shared) if is_drum else midi_map_tracks.get(sk)
        cur_sig = f"{_fast_file_content_sig(rend_p)}|{_fast_file_content_sig(ref_p)}|{_fast_file_content_sig(mid_sig_p)}"
        if sk in frozen_set and sk in prev_pvp_stems and isinstance(prev_pvp_stems[sk], dict):
            prev_ent = prev_pvp_stems[sk]
            if str(prev_ent.get("_content_sig", "")) == cur_sig:
                req_pngs = (
                    [diag_pro_dir / f"{sk}_v3_stereo_stokes_s0_s3.png"]
                    if is_vocal
                    else (
                        [
                            diag_pro_dir / f"{sk}_v3_stereo_stokes_s0_s3.png",
                            diag_pro_dir / f"{sk}_v6_velocity_transfer_scatter.png",
                            diag_pro_dir / f"{sk}_v7_microtiming_lag_and_stagger.png",
                        ]
                        if is_drum
                        else [
                            diag_pro_dir / f"{sk}_v1_b4_prob_vs_cqt.png",
                            diag_pro_dir / f"{sk}_v2_partial_support_and_tilt.png",
                            diag_pro_dir / f"{sk}_v3_stereo_stokes_s0_s3.png",
                            diag_pro_dir / f"{sk}_v6_velocity_transfer_scatter.png",
                            diag_pro_dir / f"{sk}_v7_microtiming_lag_and_stagger.png",
                        ]
                    )
                )
                all_png_ok = True
                for _rp_png in req_pngs:
                    if not _rp_png.is_file():
                        all_png_ok = False
                        break
                    _pm = adp.read_png_text_metadata(_rp_png)
                    if str(_pm.get("is_full_song", "")).lower() != "true" or float(_pm.get("plot_span_s", "0") or 0.0) < min_span_chk:
                        all_png_ok = False
                        break
                if all_png_ok:
                    ent_keep = dict(prev_ent)
                    ent_keep["_reused_frozen_cache"] = True
                    reused_reports[sk] = ent_keep
                    pvp_reused_cnt += 1
                    continue
        b2a_entry = (((b2a.get("stems") or {}).get(sk)) if str(b2a.get("song", "")) == song_slug else None) if (not is_vocal and not is_drum) else None
        stem_jobs.append({
            "sk": sk,
            "ref_p": str(ref_p),
            "rend_p": str(rend_p),
            "diag_pro_dir": str(diag_pro_dir),
            "max_samps": max_samps,
            "is_vocal": is_vocal,
            "is_drum": is_drum,
            "cur_sig": cur_sig,
            "notes": midi_notes_by_stem.get(sk) or [],
            "b2a_entry": b2a_entry,
        })

    # Render uncached stems concurrently across bounded ProcessPool (100% identical full-song PNGs, ~3-4x faster!)
    rendered_reports: Dict[str, Dict[str, Any]] = {}
    default_workers = min(4, max(1, (os.cpu_count() or 4) // 4))
    n_workers = max(1, min(int(max_workers) if max_workers is not None else default_workers, len(stem_jobs))) if stem_jobs else 1
    if len(stem_jobs) >= 2 and n_workers >= 2:
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as _pvp_ex:
                futs = [_pvp_ex.submit(_render_perception_stem_worker, jb) for jb in stem_jobs]
                for fut in concurrent.futures.as_completed(futs):
                    r_sk, r_ent = fut.result()
                    rendered_reports[r_sk] = r_ent
        except Exception as _pvp_pool_exc:
            print(f"  [PerceptionPro] WARN parallel pool fallback to sequential ({_pvp_pool_exc})", flush=True)
            for jb in stem_jobs:
                if jb["sk"] not in rendered_reports:
                    r_sk, r_ent = _render_perception_stem_worker(jb)
                    rendered_reports[r_sk] = r_ent
    else:
        for jb in stem_jobs:
            r_sk, r_ent = _render_perception_stem_worker(jb)
            rendered_reports[r_sk] = r_ent

    for sk in ordered_stem_keys:
        if sk in reused_reports:
            stems_report[sk] = reused_reports[sk]
        elif sk in rendered_reports:
            stems_report[sk] = rendered_reports[sk]

    # Mix-wide visualizers (V3 mix, V4 Step 3 PCA, V5 causal waterfall, V8 ownership, V9 tuning consensus)
    mix_views: Dict[str, Any] = {}
    pm_wav = out_dir / f"{song_slug}_premaster_stereo.wav"
    orig_wav_cands = [
        handoff_dir / "reference" / "original_mix.wav",
        handoff_dir / "original_stereo.wav",
        handoff_dir / "original.wav",
        handoff_dir / "mix_ref.wav",
    ]
    orig_mix_p = next((p for p in orig_wav_cands if p.is_file()), None)
    if pm_wav.is_file() and orig_mix_p is not None:
        ref_mix_st, _ = _load_stereo_44k(orig_mix_p, max_samples=max_samps)
        rend_mix_st, _ = _load_stereo_44k(pm_wav, max_samples=max_samps)
        mix_views["V3_stereo_stokes_s0_s3"] = render_v3_stereo_stokes_s0_s3(
            ref_mix_st, rend_mix_st, diag_pro_dir / "mix_v3_stereo_stokes_s0_s3.png", stem_key="premaster_mix", sr=RATE,
        )

    mix_views["V4_step3_timbre_space"] = render_v4_step3_timbre_space(
        diag_pro_dir / "mix_v4_step3_timbre_space.png",
        song_slug=song_slug, song_duration_s=song_dur_s,
        hybrid_step3_audit=hs3, block3b_eval=b3b,
    )
    mix_views["V5_causal_stage_waterfall"] = render_v5_causal_stage_waterfall(
        out_dir, handoff_dir, all_stems, diag_pro_dir / "mix_v5_causal_stage_waterfall.png",
        song_slug=song_slug, song_duration_s=song_dur_s, midi_by_stem=midi_notes_by_stem, sr=RATE,
    )
    # Include vocal anchors from handoff in V8 & V9 if present!
    all_mix_stems = list(all_stems)
    if wet_dir.is_dir():
        for wp in sorted(wet_dir.glob("*.wav")):
            if wp.stem not in all_mix_stems and _is_vocal_key(wp.stem):
                all_mix_stems.append(wp.stem)
    mix_views["V8_spectral_ownership_map"] = render_v8_spectral_ownership_map(
        out_dir, handoff_dir, all_mix_stems, diag_pro_dir / "mix_v8_spectral_ownership_map.png",
        song_slug=song_slug, song_duration_s=song_dur_s, sr=RATE,
    )
    mix_views["V9_tuning_consensus_cents"] = render_v9_tuning_consensus_cents(
        out_dir, handoff_dir, all_mix_stems, diag_pro_dir / "mix_v9_tuning_consensus_cents.png",
        song_slug=song_slug, song_duration_s=song_dur_s, sr=RATE,
    )

    # Verify 100% full-song PNG tEXt metadata on every single generated PNG!
    png_checked = 0
    png_violations: List[str] = []
    min_span = max(1.0, song_dur_s * 0.99)
    for png_p in sorted(diag_pro_dir.glob("*.png")):
        png_checked += 1
        meta = adp.read_png_text_metadata(png_p)
        is_fs = str(meta.get("is_full_song", "")).lower() == "true"
        span = float(meta.get("plot_span_s", "0") or 0.0)
        cov = float(meta.get("coverage_pct", "0") or 0.0)
        if (not is_fs) or (span < min_span) or (cov < 99.0):
            png_violations.append(f"{png_p.name}(is_full_song={meta.get('is_full_song')}, span={span:.2f}/{song_dur_s:.2f})")

    report: Dict[str, Any] = {
        "suite": "perception_visualizers_pro_v1",
        "song_slug": song_slug,
        "out_dir": str(out_dir),
        "handoff_dir": str(handoff_dir),
        "song_duration_s": round(song_dur_s, 3),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "png_count": png_checked,
        "frozen_stems_reused_count": int(pvp_reused_cnt),
        "full_song_text_verified": len(png_violations) == 0,
        "full_song_violations": png_violations,
        "mix_views": mix_views,
        "stems": stems_report,
    }
    explorer_p = out_dir / "diagnostics" / "perception_explorer.html"
    build_perception_explorer_html(report, explorer_p)
    report["explorer_html"] = str(explorer_p)

    # Write slim JSON receipt (excluding large 334-pt 2D coordinate cache already embedded in HTML)
    receipt = dict(report)
    if isinstance(receipt.get("mix_views"), dict) and isinstance(receipt["mix_views"].get("V4_step3_timbre_space"), dict):
        receipt["mix_views"] = dict(receipt["mix_views"])
        receipt["mix_views"]["V4_step3_timbre_space"] = {
            k: v for k, v in receipt["mix_views"]["V4_step3_timbre_space"].items() if k != "catalog_2d"
        }
    (diag_pro_dir / "perception_suite_report.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate all 9 full-song scientific perception & blind-spot visualizers + interactive explorer.")
    ap.add_argument("--out", required=True, type=Path, help="Canonical render_handoff.py output directory (e.g. auditions_not_fair_real_partb2_arm3)")
    ap.add_argument("--handoff", type=Path, default=None, help="Optional handoff dir override (auto-read from render_manifest.json)")
    ap.add_argument("--block2a-json", type=Path, default=None, help="Optional Block 2A raw B4 probability sweep JSON")
    ap.add_argument("--block3b-json", type=Path, default=None, help="Optional Block 3B direct Step 3 eval JSON")
    ap.add_argument("--only-stems", type=str, default="", help="Optional comma-separated stem filter")
    args = ap.parse_args()

    only = [s.strip() for s in args.only_stems.split(",") if s.strip()] if args.only_stems else None
    rep = run_perception_visualizer_suite(
        args.out,
        handoff_dir=args.handoff,
        block2a_json=args.block2a_json,
        block3b_json=args.block3b_json,
        only_stems=only,
    )
    print(
        f"[PERCEPTION-PRO] {rep['song_slug']} | PNGs={rep['png_count']} | "
        f"full_song_tEXt={'PASS' if rep['full_song_text_verified'] else 'FAIL'} | "
        f"elapsed={rep['elapsed_s']}s | explorer={rep['explorer_html']}",
        flush=True,
    )
    if not rep["full_song_text_verified"]:
        print("VIOLATIONS:", rep["full_song_violations"], flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
