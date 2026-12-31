#!/usr/bin/env python3
"""
Universal Automated Clean-Studio Drum Kit/Piece Matcher & Shaper (`drum_matcher_pro.py`)
=========================================================================================
100% song-agnostic acoustic drum kit matcher & per-piece shaper for ANY `soul-midi-pipeline`
handoff package + drum MIDI:

  1. Dynamically discovers ALL installed clean studio kits on disk:
       - SFZ multi-velocity studio kits (`soul-midi-pipeline/soundfonts/studio_kits/*.sfz`)
       - Steven Slate Drums 5 (`.ssd5kit`) presets + universal mic presets (`vintage_dry`,
         `balanced_close`, `natural_room`)
  2. Auto-selects each drum piece's densest active playback window (`14 s`) from MIDI hit
     density + target RMS energy (NEVER hardcoded timestamps!).
  3. Profiles each target `stems_wet/<piece>.wav`:
       - 6-band log-spectral balance + 24-band 1/3-octave log spectrum
       - Spectral centroid & dominant tonal resonance (Hz)
       - Per-hit decay time (`T20` / `T30` ms) & pocket openness (`P90 - P20` dB)
       - Stereo L/R correlation & Side-to-Total energy share
       - True full-window stereo RMS (matches Rust `stem-desk-host` calibration)
  4. Runs Rust-identical offline SFZ rendering + DSP simulation (fractional `pitch_st`,
     per-hit `hold_ms`/`decay_ms`/`open_decay_ms`, RBJ DF2T HPF/LPF/Bell/6-band `match_eq`,
     4-comb studio `room_wet`, M/S `width`, `mono_out`) to audition ALL SFZ kits & tunings.
  5. Provides `fit_shaping_against_rendered_wav(...)` AND `--live-host http://127.0.0.1:8766`
     mode to audition & fit live `SSD5` (or any VST3 drum engine via `/api/native/render_clip`),
     objectively comparing SFZ vs SSD5 per piece and picking the highest-scoring clean winner!
  6. Cleanly writes the winning `drums` block into the song's recipe JSON while leaving all
     melodic tracks (`05_bass`, keys, synths, vocals) 100% untouched.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, resample_poly, sosfiltfilt

REPO = Path(__file__).resolve().parent
WORKSPACE = REPO.parent
DEFAULT_SFZ_DIR = WORKSPACE / "soul-midi-pipeline" / "soundfonts" / "studio_kits"
DEFAULT_SSD5_LIB = Path(r"<USER_DOCUMENTS>\SSD5\SSD5Library")
DEFAULT_SSD5_MOP = DEFAULT_SSD5_LIB / "MixerOutputPresets" / "01 Everything on One Stereo.mop"

RATE = 44100

PIECE_GM_MAP: dict[str, set[int]] = {
    "01_kick": {35, 36},
    "02_snare": {37, 38, 39, 40},
    "03_drum_clap": {39},
    "04_drum_rimshot": {37},
    "03_toms": {41, 43, 45, 47, 48, 50, 62, 63, 64},
    "04_hh": {42, 44, 46, 54, 70},
    "05_crash": {49, 52, 55, 57},
    "05_ride": {51, 53},
}

OPEN_DRUM_PITCHES: set[int] = {46, 49, 51, 53, 55, 57}

# Piece-specific fallback acoustic defaults (overridden dynamically by `infer_drum_energy_edges` & physics pitch solver!)
PIECE_DEFAULTS: dict[str, dict[str, Any]] = {
    "01_kick": {
        "hpf_hz": 30.0,
        "lpf_hz": 4500.0,
        "pitch_grid": [-3.0, -1.5, 0.0, 1.5, 3.0],
        "score_band": (35.0, 5000.0),
        "dom_band": (38.0, 180.0),
        "ssd5_default_instrs": [0],
    },
    "02_snare": {
        "hpf_hz": 90.0,
        "lpf_hz": 14000.0,
        "pitch_grid": [-3.0, -1.5, 0.0, 1.5, 3.0],
        "score_band": (100.0, 12000.0),
        "dom_band": (120.0, 600.0),
        "ssd5_default_instrs": [1, 12],
    },
    "03_drum_clap": {
        "hpf_hz": 140.0,
        "lpf_hz": 14000.0,
        "pitch_grid": [-6.0, -3.0, 0.0, 3.0, 6.0],
        "score_band": (150.0, 14000.0),
        "dom_band": (250.0, 3500.0),
        "ssd5_default_instrs": [1, 12],
    },
    "04_drum_rimshot": {
        "hpf_hz": 110.0,
        "lpf_hz": 14000.0,
        "pitch_grid": [-4.0, -2.0, 0.0, 2.0, 4.0],
        "score_band": (120.0, 12000.0),
        "dom_band": (180.0, 2200.0),
        "ssd5_default_instrs": [1, 12],
    },
    "03_toms": {
        "hpf_hz": 40.0,
        "lpf_hz": 9500.0,
        "pitch_grid": [-6.0, -3.0, 0.0, 3.0, 6.0],
        "score_band": (40.0, 8000.0),
        "dom_band": (42.0, 700.0),
        "ssd5_default_instrs": [2, 3, 4, 5],
    },
    "04_hh": {
        "hpf_hz": 320.0,
        "lpf_hz": 16500.0,
        "pitch_grid": [-2.0, 0.0, 2.0],
        "score_band": (320.0, 16000.0),
        "dom_band": (400.0, 12000.0),
        "ssd5_default_instrs": [6],
    },
    "05_crash": {
        "hpf_hz": 650.0,
        "lpf_hz": 16500.0,
        "pitch_grid": [-1.5, 0.0, 1.5],
        "score_band": (700.0, 16000.0),
        "dom_band": (1200.0, 12000.0),
        "ssd5_default_instrs": [7, 8, 9],
    },
    "05_ride": {
        "hpf_hz": 800.0,
        "lpf_hz": 17000.0,
        "pitch_grid": [-2.0, 0.0, 2.0],
        "score_band": (800.0, 16500.0),
        "dom_band": (1200.0, 14000.0),
        "ssd5_default_instrs": [10, 11],
    },
}

# 6-band macro ranges & 6-band Match-EQ center frequencies (Hz, Q)
MACRO_BANDS: list[tuple[str, float, float]] = [
    ("sub", 30.0, 100.0),
    ("low", 100.0, 250.0),
    ("low_mid", 250.0, 800.0),
    ("mid", 800.0, 2500.0),
    ("pres", 2500.0, 6000.0),
    ("air", 6000.0, 16000.0),
]

MATCH_EQ_CENTERS: list[tuple[float, float]] = [
    (65.0, 1.05),
    (170.0, 1.15),
    (480.0, 1.10),
    (1400.0, 1.10),
    (3600.0, 1.05),
    (9000.0, 0.95),
    (13500.0, 0.85),
]

# Universal SSD5 mic presets (song-agnostic acoustic archetypes)
SSD5_MIC_PRESETS: dict[str, dict[str, Any]] = {
    "vintage_dry": {
        "ssd5_room_scale": 0.12,
        "ssd5_mic_scales": {
            "Kick In": 0.35,
            "Kick Out": 1.05,
            "Snare Btm": 0.65,
            "Snare Rng": 0.30,
            "OH": 0.14,
            "Room": 0.06,
            "Room B": 0.0,
            "SLR": 0.0,
        },
    },
    "balanced_close": {
        "ssd5_room_scale": 0.38,
        "ssd5_mic_scales": {
            "Kick In": 0.75,
            "Kick Out": 1.00,
            "Snare Top": 1.00,
            "Snare Btm": 0.85,
            "OH": 0.42,
            "Room": 0.32,
            "Room B": 0.12,
            "SLR": 0.08,
        },
    },
    "natural_room": {
        "ssd5_room_scale": 0.75,
        "ssd5_mic_scales": {
            "OH": 0.85,
            "Room": 0.75,
            "Room B": 0.45,
            "SLR": 0.25,
        },
    },
}


# =============================================================================
# 1. KIT DISCOVERY (SFZ + SSD5) & AUDIO / MIDI LOADERS
# =============================================================================
def discover_sfz_kits(sfz_dir: Path | None = None) -> list[Path]:
    """Dynamically discover all clean studio `.sfz` drum kits on disk."""
    d = sfz_dir or DEFAULT_SFZ_DIR
    if not d.is_dir():
        return []
    return sorted(p.resolve() for p in d.glob("*.sfz") if p.is_file())


def discover_ssd5_kits(ssd5_lib: Path | None = None) -> list[dict[str, Any]]:
    """Dynamically discover all installed `.ssd5kit` presets + parse their mic/instrument metadata."""
    lib = ssd5_lib or DEFAULT_SSD5_LIB
    presets_dir = lib / "DrumKitPresets"
    if not presets_dir.is_dir():
        return []
    kits: list[dict[str, Any]] = []
    for p in sorted(presets_dir.rglob("*.ssd5kit")):
        try:
            raw = p.read_bytes()
            if len(raw) < 12 or raw[:4] != b"VC2!":
                continue
            sz = int.from_bytes(raw[4:8], "little")
            xml = raw[8 : 8 + sz].decode("utf-8", errors="replace")
            mics = sorted(set(re.findall(r'm_micName="([^"]+)"', xml)))
            instr_pairs = re.findall(r'SAMPLER_loadedInstrument_idx_(\d+)instrument_name="([^"]+)"', xml)
            instrs = {int(i): name for i, name in instr_pairs}
            by_piece: dict[str, list[int]] = {k: [] for k in PIECE_GM_MAP}
            for idx, nm in sorted(instrs.items()):
                nl = nm.lower()
                if "kick" in nl:
                    by_piece["01_kick"].append(idx)
                elif "snare" in nl:
                    by_piece["02_snare"].append(idx)
                elif "tom" in nl:
                    by_piece["03_toms"].append(idx)
                elif "hat" in nl or "hh" in nl:
                    by_piece["04_hh"].append(idx)
                elif "ride" in nl:
                    by_piece["05_ride"].append(idx)
                elif "crash" in nl or "cym" in nl:
                    by_piece["05_crash"].append(idx)
            kits.append({
                "name": p.stem,
                "path": str(p.resolve()),
                "mics": mics,
                "instruments": instrs,
                "by_piece": by_piece,
            })
        except Exception:
            continue
    return kits


def load_stereo_sr(path: Path, target_sr: int = RATE) -> np.ndarray:
    """Load audio file as `(N, 2)` float64 resampled cleanly to `target_sr`."""
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    if sr != target_sr and len(x) > 4:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        l = resample_poly(x[:, 0], up, down)
        r = resample_poly(x[:, 1], up, down)
        x = np.column_stack([l, r])
    return x


def parse_drum_midi_notes(midi_path: Path, gm_filter: set[int] | None = None) -> list[dict[str, Any]]:
    """Parse drum MIDI note-on events as sorted `[{'start', 'pitch', 'vel'}, ...]`."""
    import audio_midi_pro as amp

    notes, _, _ = amp.parse_midi_notes(midi_path, gm_filter=gm_filter)
    return [{"start": float(n["start"]), "pitch": int(n["pitch"]), "vel": int(n["vel"])} for n in notes]


def full_window_rms_stereo(x: np.ndarray) -> float:
    """True full-window stereo RMS (identical to Rust `compute_full_window_rms_lr`)."""
    if len(x) == 0:
        return 0.0
    return float(np.sqrt(np.mean(0.5 * (x[:, 0] ** 2 + x[:, 1] ** 2)) + 1e-18))


def select_dense_window(
    notes: list[dict[str, Any]],
    target_stereo: np.ndarray,
    sr: int,
    win_s: float = 14.0,
) -> tuple[float, float]:
    """
    Auto-select the densest active `win_s` window across the song using BOTH MIDI hit density
    and target audio RMS energy (100% song-agnostic — NEVER hardcoded timestamps!).
    """
    dur_s = len(target_stereo) / float(sr)
    if dur_s <= win_s + 0.5:
        return 0.0, dur_s
    max_start = max(0.0, dur_s - win_s)
    mono = 0.5 * (target_stereo[:, 0] + target_stereo[:, 1])
    cs = np.concatenate([[0.0], np.cumsum(mono * mono)])
    win_n = int(round(win_s * sr))

    best_t = 0.0
    best_sc = -1.0
    step_s = 2.0
    t = 0.0
    while t <= max_start + 0.01:
        tc = min(t, max_start)
        i0 = int(round(tc * sr))
        i1 = min(len(mono), i0 + win_n)
        rms = math.sqrt(max(0.0, (cs[i1] - cs[i0]) / max(1, i1 - i0)))
        hit_sc = sum(1.0 + (n["vel"] / 127.0) ** 2 for n in notes if tc <= n["start"] < tc + win_s)
        # Combine normalized hit count and acoustic RMS so silent/quiet windows are never chosen
        sc = (hit_sc + 1.0) * (rms + 1e-5)
        if sc > best_sc:
            best_sc = sc
            best_t = tc
        t += step_s
    return round(best_t, 2), round(min(dur_s, best_t + win_s), 2)


GM_ARTICULATION_NAMES: dict[int, str] = {
    35: "acoustic_bass_drum",
    36: "bass_drum_1",
    37: "rimshot_sidestick",
    38: "acoustic_snare",
    39: "hand_clap",
    40: "electric_snare",
    41: "low_floor_tom",
    42: "closed_hihat",
    43: "high_floor_tom",
    44: "pedal_hihat",
    45: "low_tom",
    46: "open_hihat",
    47: "low_mid_tom",
    48: "hi_mid_tom",
    49: "crash_cymbal_1",
    50: "high_tom",
    51: "ride_cymbal_1",
    52: "chinese_cymbal",
    53: "ride_bell",
    54: "tambourine",
    55: "splash_cymbal",
    57: "crash_cymbal_2",
    62: "mute_hi_conga",
    63: "open_hi_conga",
    64: "low_conga",
    70: "shaker_maracas",
}


def _hit_slices_centroid_and_rms(
    mono: np.ndarray,
    sr: int,
    hit_times: list[float],
    f_lo: float = 80.0,
    f_hi: float = 15000.0,
) -> tuple[float, float]:
    """
    Compute bleed-free hit-centered spectral centroid (Hz) & active hit RMS strictly over
    `[-5 ms .. +110 ms]` slices around `hit_times` (prevents inter-hit silence/bleed bias!).
    """
    n = len(mono)
    if not hit_times or n < 256:
        return 500.0, 0.0
    pre = int(round(0.005 * sr))
    post = int(round(0.110 * sr))
    wlen = pre + post
    nfft = 1 << int(math.ceil(math.log2(max(512, wlen))))
    win = np.hanning(wlen)
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sr))
    bm = (freqs >= f_lo) & (freqs <= min(f_hi, sr * 0.47))

    sel_hits = hit_times if len(hit_times) <= 32 else [hit_times[i] for i in np.linspace(0, len(hit_times) - 1, 32, dtype=int)]
    acc_p = np.zeros(nfft // 2 + 1, dtype=np.float64)
    sq_sum = 0.0
    cnt_s = 0
    cnt_h = 0
    for th in sel_hits:
        hs = int(round(th * sr))
        a = max(0, hs - pre)
        b = min(n, hs + post)
        if b - a < 64:
            continue
        seg = mono[a:b]
        e_seg = float(np.mean(seg * seg))
        if e_seg <= 1e-12:
            continue
        sq_sum += float(np.sum(seg * seg))
        cnt_s += len(seg)
        if len(seg) < wlen:
            seg_p = np.pad(seg, (0, wlen - len(seg)))
        else:
            seg_p = seg[:wlen]
        acc_p += np.abs(np.fft.rfft(seg_p * win, n=nfft)) ** 2
        cnt_h += 1
    if cnt_h == 0 or cnt_s == 0:
        return 500.0, 0.0
    hit_rms = math.sqrt(sq_sum / float(cnt_s))
    P = acc_p / float(cnt_h) + 1e-18
    cent = float(np.sum(freqs[bm] * P[bm]) / (np.sum(P[bm]) + 1e-18)) if np.any(bm) else 500.0
    return cent, hit_rms


def select_multi_regime_drum_windows(
    notes: list[dict[str, Any]],
    target_stereo: np.ndarray,
    sr: int,
    seg_s: float = 6.0,
    max_regimes: int = 3,
) -> list[dict[str, Any]]:
    """
    Scan 100% of the song and discover up to `max_regimes` (default 3) non-overlapping
    contrasting active drum regimes (100% song-agnostic, ZERO chorus-only blindspot!):
      1. `densest_loudest`: highest hit density * RMS (e.g., main chorus groove)
      2. `timbre_contrast`: highest log spectral-centroid difference from regime 1 among active
         hit windows (catches bright outro rimshots / sidesticks / open-hat sections!)
      3. `quiet_active`: quietest window still containing real hits >= -22 dB of peak
         (catches soft verses / ghost notes!)
    """
    arr = np.asarray(target_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    n = len(arr)
    dur_s = n / float(sr)
    mono = 0.5 * (arr[:, 0] + arr[:, 1])
    if dur_s <= seg_s * 1.45 or max_regimes <= 1:
        hit_ts = [float(nt["start"]) for nt in notes if 0.0 <= float(nt["start"]) < dur_s]
        cent_f, h_rms_f = _hit_slices_centroid_and_rms(mono, sr, hit_ts)
        w_rms_f = full_window_rms_stereo(arr)
        return [{
            "label": "densest_loudest",
            "start_s": 0.0,
            "end_s": round(dur_s, 2),
            "dur_s": round(dur_s, 2),
            "n_hits": len(hit_ts),
            "rms_db": round(20.0 * math.log10(max(1e-9, w_rms_f)), 2),
            "hit_rms_db": round(20.0 * math.log10(max(1e-9, h_rms_f)), 2),
            "centroid_hz": round(cent_f, 1),
            "pitches": sorted({int(nt["pitch"]) for nt in notes}),
        }]

    cs = np.concatenate([[0.0], np.cumsum(mono * mono)])
    win_n = max(256, int(round(seg_s * sr)))
    max_start = max(0.0, dur_s - seg_s)

    # Scan 100% of song at 1.0 s hop AND explicitly include the final tail window [dur_s - seg_s, dur_s]
    step_s = 1.0
    starts: list[float] = []
    t = 0.0
    while t < max_start - 0.05:
        starts.append(round(t, 3))
        t += step_s
    starts.append(round(max_start, 3))

    cands: list[dict[str, Any]] = []
    for tc in starts:
        te = min(dur_s, tc + seg_s)
        i0 = int(round(tc * sr))
        i1 = min(n, i0 + win_n)
        if i1 - i0 < 256:
            continue
        win_notes = [nt for nt in notes if tc <= float(nt["start"]) < te]
        if not win_notes:
            continue
        w_rms = math.sqrt(max(0.0, (cs[i1] - cs[i0]) / max(1, i1 - i0)))
        if w_rms < 1e-6:
            continue
        hit_ts = [float(nt["start"]) for nt in win_notes]
        cent_hz, hit_rms = _hit_slices_centroid_and_rms(mono, sr, hit_ts)
        if hit_rms < 1e-6:
            continue
        hit_vel_sc = sum(1.0 + (float(nt["vel"]) / 127.0) ** 2 for nt in win_notes)
        cands.append({
            "start_s": round(tc, 2),
            "end_s": round(te, 2),
            "dur_s": round(te - tc, 2),
            "n_hits": len(win_notes),
            "win_rms": w_rms,
            "hit_rms": hit_rms,
            "rms_db": round(20.0 * math.log10(max(1e-9, w_rms)), 2),
            "hit_rms_db": round(20.0 * math.log10(max(1e-9, hit_rms)), 2),
            "centroid_hz": round(cent_hz, 1),
            "density_score": (hit_vel_sc + 0.5) * (w_rms + 1e-5),
            "pitches": sorted({int(nt["pitch"]) for nt in win_notes}),
        })

    if not cands:
        t0_fb, t1_fb = select_dense_window(notes, arr, sr, win_s=seg_s)
        return [{
            "label": "densest_loudest",
            "start_s": t0_fb,
            "end_s": t1_fb,
            "dur_s": round(t1_fb - t0_fb, 2),
            "n_hits": sum(1 for nt in notes if t0_fb <= float(nt["start"]) < t1_fb),
            "rms_db": round(20.0 * math.log10(max(1e-9, full_window_rms_stereo(arr))), 2),
            "hit_rms_db": -60.0,
            "centroid_hz": 500.0,
            "pitches": sorted({int(nt["pitch"]) for nt in notes}),
        }]

    peak_hit_rms = max(c["hit_rms"] for c in cands)
    peak_win_rms = max(c["win_rms"] for c in cands)
    # Real-hit active floor: >= -22 dB of peak hit RMS (catches quiet verses & outro rimshots, ignores silence!)
    hit_thr_22db = peak_hit_rms * (10.0 ** (-22.0 / 20.0))
    win_thr_floor = max(1e-5, peak_win_rms * (10.0 ** (-28.0 / 20.0)))

    def _non_overlapping(pool: list[dict[str, Any]], chosen: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out_p: list[dict[str, Any]] = []
        for c in pool:
            if all((c["end_s"] <= p["start_s"] + 0.05) or (c["start_s"] >= p["end_s"] - 0.05) for p in chosen):
                out_p.append(c)
        return out_p

    # Regime 1: densest_loudest (highest hit density * RMS)
    r1 = dict(max(cands, key=lambda c: c["density_score"]))
    r1["label"] = "densest_loudest"
    picked: list[dict[str, Any]] = [r1]

    # Active pool for Regime 2 & 3: real hits >= -22 dB of peak (fallback to -26 dB if ultra-dynamic)
    active_cands = [c for c in cands if c["hit_rms"] >= hit_thr_22db and c["win_rms"] >= win_thr_floor]
    if len(active_cands) < 2:
        hit_thr_26db = peak_hit_rms * (10.0 ** (-26.0 / 20.0))
        active_cands = [c for c in cands if c["hit_rms"] >= hit_thr_26db and c["win_rms"] >= 1e-5]

    # Regime 2: timbre_contrast (highest log spectral-centroid difference from Regime 1)
    if max_regimes >= 2:
        pool2 = _non_overlapping(active_cands, picked)
        pool2_multi = [c for c in pool2 if c["n_hits"] >= 2]
        use_pool2 = pool2_multi if pool2_multi else pool2
        if use_pool2:
            c1_hz = max(40.0, float(r1["centroid_hz"]))
            r2 = dict(max(
                use_pool2,
                key=lambda c: abs(math.log2(max(40.0, float(c["centroid_hz"])) / c1_hz)),
            ))
            r2["label"] = "timbre_contrast"
            picked.append(r2)

    # Regime 3: quiet_active (quietest window still containing real hits >= -22 dB of peak)
    if max_regimes >= 3:
        pool3 = _non_overlapping(active_cands, picked)
        pool3_multi = [c for c in pool3 if c["n_hits"] >= 2]
        use_pool3 = pool3_multi if pool3_multi else pool3
        if use_pool3:
            r3 = dict(min(use_pool3, key=lambda c: c["win_rms"]))
            r3["label"] = "quiet_active"
            picked.append(r3)

    # Strip internal sorting fields and sort chronologically
    clean_out: list[dict[str, Any]] = []
    for p in sorted(picked, key=lambda z: z["start_s"]):
        clean_out.append({
            "label": p["label"],
            "start_s": p["start_s"],
            "end_s": p["end_s"],
            "dur_s": p["dur_s"],
            "n_hits": p["n_hits"],
            "rms_db": p["rms_db"],
            "hit_rms_db": p["hit_rms_db"],
            "centroid_hz": p["centroid_hz"],
            "pitches": p["pitches"],
        })
    return clean_out


def profile_drum_articulations(
    piece_notes: list[dict[str, Any]],
    target_stereo: np.ndarray,
    sr: int,
    piece_key: str,
) -> dict[str, Any]:
    """
    Per-articulation acoustic profiler across 100% of the song:
    Detects distinct GM pitch articulations (e.g., rimshot `37` vs main snare `38`,
    open hi-hat `46` vs closed hi-hat `42`) AND within-pitch velocity/centroid sub-regimes
    (e.g., soft ghost hits vs full accents, or dark body hits vs bright rim snaps).
    """
    arr = np.asarray(target_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    mono = 0.5 * (arr[:, 0] + arr[:, 1])
    n = len(mono)
    pdef = PIECE_DEFAULTS.get(piece_key, PIECE_DEFAULTS["02_snare"])
    f_lo, f_hi = pdef["score_band"]

    by_pitch: dict[int, list[dict[str, Any]]] = {}
    for nt in piece_notes:
        by_pitch.setdefault(int(nt["pitch"]), []).append(nt)

    if not by_pitch or n < 256:
        return {
            "piece_key": piece_key,
            "total_hits": len(piece_notes),
            "distinct_gm_pitches": [],
            "has_multi_articulation": False,
            "centroid_contrast_oct": 0.0,
            "articulations": [],
        }

    pre = int(round(0.005 * sr))
    post = int(round(0.140 * sr))
    wlen = pre + post
    nfft = 1 << int(math.ceil(math.log2(max(512, wlen))))
    win = np.hanning(wlen)
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sr))
    bm = (freqs >= f_lo) & (freqs <= min(f_hi, sr * 0.47))

    all_hit_ts_sorted = sorted(float(nt["start"]) for nt in piece_notes)
    total_hits = max(1, len(piece_notes))
    articulations: list[dict[str, Any]] = []
    all_centroids: list[float] = []

    for gm_pitch, p_notes in sorted(by_pitch.items()):
        p_sorted = sorted(p_notes, key=lambda x: float(x["start"]))
        sel = p_sorted if len(p_sorted) <= 120 else [p_sorted[i] for i in np.linspace(0, len(p_sorted) - 1, 120, dtype=int)]
        hit_records: list[dict[str, float]] = []
        for nt in sel:
            th = float(nt["start"])
            hs = int(round(th * sr))
            a = max(0, hs - pre)
            b = min(n, hs + post)
            if b - a < 64:
                continue
            seg = mono[a:b]
            rms_h = float(np.sqrt(np.mean(seg * seg) + 1e-18))
            pk_h = float(np.max(np.abs(seg)) + 1e-12)
            if rms_h < 1e-6:
                continue
            seg_p = np.pad(seg, (0, wlen - len(seg))) if len(seg) < wlen else seg[:wlen]
            P = np.abs(np.fft.rfft(seg_p * win, n=nfft)) ** 2 + 1e-18
            cent_h = float(np.sum(freqs[bm] * P[bm]) / (np.sum(P[bm]) + 1e-18)) if np.any(bm) else 500.0
            # Fast per-hit T20 estimate (2 ms hop RMS decay from hit peak to -20 dB)
            hop2 = max(1, int(round(0.002 * sr)))
            w8 = max(hop2, int(round(0.008 * sr)))
            if len(seg) > w8 + hop2 * 4:
                cs_h = np.concatenate([[0.0], np.cumsum(seg * seg)])
                nf_h = (len(seg) - w8) // hop2
                ix_h = np.arange(nf_h) * hop2
                edb = 20.0 * np.log10(np.sqrt(np.maximum((cs_h[ix_h + w8] - cs_h[ix_h]) / w8, 1e-16)) + 1e-14)
                ipk = int(np.argmax(edb[: min(len(edb), 16)]))
                tail = edb[ipk:]
                b20 = np.where(tail <= float(edb[ipk]) - 20.0)[0]
                t20_h = float(b20[0] * 2.0) if len(b20) else float(len(tail) * 2.0)
            else:
                t20_h = 80.0
            hit_records.append({
                "t": th,
                "vel": float(nt["vel"]),
                "rms_db": float(20.0 * math.log10(max(1e-9, rms_h))),
                "peak_db": float(20.0 * math.log10(max(1e-9, pk_h))),
                "crest_db": float(20.0 * math.log10(max(1.0, pk_h / max(rms_h, 1e-9)))),
                "centroid_hz": cent_h,
                "t20_ms": t20_h,
            })

        if not hit_records:
            continue
        vels = np.array([h["vel"] for h in hit_records], dtype=np.float64)
        rmss = np.array([h["rms_db"] for h in hit_records], dtype=np.float64)
        pks = np.array([h["peak_db"] for h in hit_records], dtype=np.float64)
        crests = np.array([h["crest_db"] for h in hit_records], dtype=np.float64)
        cents = np.array([h["centroid_hz"] for h in hit_records], dtype=np.float64)
        t20s = np.array([h["t20_ms"] for h in hit_records], dtype=np.float64)

        cent_med = float(np.median(cents))
        all_centroids.append(cent_med)

        # Detect velocity and/or spectral-centroid sub-regimes within this GM pitch
        sub_regimes: list[dict[str, Any]] = []
        if len(hit_records) >= 8:
            vel_span = float(np.percentile(vels, 90) - np.percentile(vels, 10))
            if vel_span >= 28.0:
                v_lo_thr = float(np.percentile(vels, 35))
                v_hi_thr = float(np.percentile(vels, 65))
                lo_idx = vels <= v_lo_thr
                hi_idx = vels >= v_hi_thr
                if int(np.sum(lo_idx)) >= 3 and int(np.sum(hi_idx)) >= 3:
                    rms_gap = float(np.median(rmss[hi_idx]) - np.median(rmss[lo_idx]))
                    cent_gap_oct = abs(math.log2(max(40.0, float(np.median(cents[hi_idx]))) / max(40.0, float(np.median(cents[lo_idx])))))
                    if rms_gap >= 3.0 or cent_gap_oct >= 0.25:
                        for s_lbl, mask_s in (("soft_ghost", lo_idx), ("accent_full", hi_idx)):
                            c_sub = float(np.median(cents[mask_s]))
                            all_centroids.append(c_sub)
                            sub_regimes.append({
                                "sub_regime": s_lbl,
                                "n_hits_sampled": int(np.sum(mask_s)),
                                "vel_median": round(float(np.median(vels[mask_s])), 1),
                                "rms_db": round(float(np.median(rmss[mask_s])), 2),
                                "centroid_hz": round(c_sub, 1),
                                "t20_ms": round(float(np.median(t20s[mask_s])), 1),
                            })
            cent_oct_span = math.log2(max(40.0, float(np.percentile(cents, 90))) / max(40.0, float(np.percentile(cents, 10))))
            if cent_oct_span >= 0.45:
                c_lo_idx = cents <= float(np.percentile(cents, 35))
                c_hi_idx = cents >= float(np.percentile(cents, 65))
                if int(np.sum(c_lo_idx)) >= 3 and int(np.sum(c_hi_idx)) >= 3:
                    for s_lbl, mask_s in (("dark_body", c_lo_idx), ("bright_snap", c_hi_idx)):
                        c_sub = float(np.median(cents[mask_s]))
                        all_centroids.append(c_sub)
                        ts_sub = [hit_records[i]["t"] for i in np.where(mask_s)[0]]
                        sub_regimes.append({
                            "sub_regime": s_lbl,
                            "n_hits_sampled": int(np.sum(mask_s)),
                            "vel_median": round(float(np.median(vels[mask_s])), 1),
                            "rms_db": round(float(np.median(rmss[mask_s])), 2),
                            "centroid_hz": round(c_sub, 1),
                            "t20_ms": round(float(np.median(t20s[mask_s])), 1),
                            "time_span_s": [round(min(ts_sub), 2), round(max(ts_sub), 2)],
                        })

        articulations.append({
            "gm_pitch": int(gm_pitch),
            "articulation": GM_ARTICULATION_NAMES.get(int(gm_pitch), f"gm_{gm_pitch}"),
            "n_hits": len(p_notes),
            "hit_share_pct": round(100.0 * len(p_notes) / float(total_hits), 1),
            "vel_median": round(float(np.median(vels)), 1),
            "vel_p10": round(float(np.percentile(vels, 10)), 1),
            "vel_p90": round(float(np.percentile(vels, 90)), 1),
            "rms_db": round(float(np.median(rmss)), 2),
            "peak_db": round(float(np.median(pks)), 2),
            "crest_db": round(float(np.median(crests)), 2),
            "centroid_hz": round(cent_med, 1),
            "centroid_p10_hz": round(float(np.percentile(cents, 10)), 1),
            "centroid_p90_hz": round(float(np.percentile(cents, 90)), 1),
            "t20_ms": round(float(np.median(t20s)), 1),
            "time_span_s": [round(float(p_sorted[0]["start"]), 2), round(float(p_sorted[-1]["start"]), 2)],
            "sub_regimes": sub_regimes,
        })

    if len(all_centroids) >= 2:
        cent_contrast_oct = math.log2(max(40.0, max(all_centroids)) / max(40.0, min(all_centroids)))
    else:
        cent_contrast_oct = 0.0

    return {
        "piece_key": piece_key,
        "total_hits": len(piece_notes),
        "distinct_gm_pitches": sorted(by_pitch.keys()),
        "has_multi_articulation": bool(len(by_pitch) >= 2 or any(a.get("sub_regimes") for a in articulations)),
        "centroid_contrast_oct": round(cent_contrast_oct, 3),
        "articulations": articulations,
    }


# =============================================================================
# 2. RUST-IDENTICAL DSP PRIMITIVES (RBJ BIQUADS + 4-COMB REVERB + M/S WIDTH)
# =============================================================================
def _rbj_highpass(fc: float, sr: float) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * max(15.0, min(fc, sr * 0.44)) / sr
    cosw = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b0 = ((1.0 + cosw) * 0.5) / a0
    b1 = -(1.0 + cosw) / a0
    b2 = b0
    a1 = (-2.0 * cosw) / a0
    a2 = (1.0 - alpha) / a0
    return np.array([b0, b1, b2], dtype=np.float64), np.array([1.0, a1, a2], dtype=np.float64)


def _rbj_lowpass(fc: float, sr: float) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * max(60.0, min(fc, sr * 0.44)) / sr
    cosw = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b0 = ((1.0 - cosw) * 0.5) / a0
    b1 = (1.0 - cosw) / a0
    b2 = b0
    a1 = (-2.0 * cosw) / a0
    a2 = (1.0 - alpha) / a0
    return np.array([b0, b1, b2], dtype=np.float64), np.array([1.0, a1, a2], dtype=np.float64)


def _rbj_bell(fc: float, gain_db: float, q: float, sr: float) -> tuple[np.ndarray, np.ndarray]:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * max(40.0, min(fc, sr * 0.44)) / sr
    cosw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.2, q))
    a0 = 1.0 + alpha / a
    b0 = (1.0 + alpha * a) / a0
    b1 = (-2.0 * cosw) / a0
    b2 = (1.0 - alpha * a) / a0
    a1 = (-2.0 * cosw) / a0
    a2 = (1.0 - alpha / a) / a0
    return np.array([b0, b1, b2], dtype=np.float64), np.array([1.0, a1, a2], dtype=np.float64)


def _apply_biquad_stereo(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    out[:, 0] = lfilter(b, a, x[:, 0])
    out[:, 1] = lfilter(b, a, x[:, 1])
    return out


def apply_rust_reverb(x: np.ndarray, sr: int, wet: float, rt60_s: float = 0.75) -> np.ndarray:
    """Fast vectorized approximation matching Rust's 4-comb damped `StereoReverb`."""
    if wet <= 0.002:
        return x
    rw = min(0.70, max(0.0, wet))
    dry_g = max(0.65, 1.0 - rw * 0.28)
    rt = min(2.4, max(0.25, rt60_s))
    fb = min(0.92, max(0.35, 10.0 ** ((-3.0 * 0.0379) / rt)))
    delays_ms = [29.7, 37.1, 41.1, 43.7]
    n = len(x)
    out = x * dry_g
    send_l = x[:, 0] * rw
    send_r = x[:, 1] * rw
    # Impulse response of each damped comb filter up to min(n, 2.5*rt*sr)
    ir_len = min(n, int(round(min(2.2, rt * 1.8) * sr)))
    if ir_len < 128:
        return out
    n_fft = 1 << int(math.ceil(math.log2(n + ir_len)))
    SL = np.fft.rfft(send_l, n=n_fft)
    SR = np.fft.rfft(send_r, n=n_fft)
    H_l = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
    H_r = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
    for d_ms in delays_ms:
        dl = max(64, int(round(d_ms * 0.001 * sr)))
        dr = dl + 23
        for ch_H, d_len in ((H_l, dl), (H_r, dr)):
            ir = np.zeros(ir_len, dtype=np.float64)
            tap = d_len
            g = 0.22
            while tap < ir_len and g > 1e-4:
                ir[tap] += g
                if tap + 1 < ir_len:
                    ir[tap + 1] += g * 0.28
                tap += d_len
                g *= fb
            ch_H += np.fft.rfft(ir, n=n_fft)
    out[:, 0] += np.fft.irfft(SL * H_l, n=n_fft)[:n]
    out[:, 1] += np.fft.irfft(SR * H_r, n=n_fft)[:n]
    return out


def solve_hit_window_gain_and_crest(
    cand_stereo: np.ndarray,
    targ_stereo: np.ndarray,
    hits_rel: list[dict[str, Any]],
    sr: int = RATE,
    *,
    win_ms: float = 150.0,
) -> tuple[float, float, np.ndarray]:
    """
    Universal bleed-free active hit-window RMS + P90 peak soft-clip solver (mirrors Rust
    `solve_hit_window_gain_and_crest` in `stem-desk-host/src/audio_engine.rs`!):
      1. Computes gain strictly on active hit windows `[-5 ms .. +win_ms]` (never skewed by inter-hit bleed).
      2. Compares P90 per-hit absolute peak of `cand * gain` vs `targ`.
      3. When candidate has > +1.0 dB excess uncompressed sample peak (`p90_c > p90_t * 1.12`),
         binary-searches soft-clipper ceiling `clip_ceil` (`y = c * tanh(x / c)`) + RMS makeup
         so BOTH peak AND active RMS match the recorded drum stem dead-on!
    Returns `(gain, clip_ceil, shaped_audio)`.
    """
    n = min(len(cand_stereo), len(targ_stereo))
    if n < 256:
        return 1.0, 0.0, cand_stereo.copy()
    c_arr = cand_stereo[:n].astype(np.float64)
    t_arr = targ_stereo[:n].astype(np.float64)

    pre = int(round(0.005 * sr))
    post = int(round((win_ms / 1000.0) * sr))
    spans: list[tuple[int, int]] = []
    for h in hits_rel:
        if isinstance(h, dict):
            ht = float(h.get("t", h.get("start", 0.0)))
        elif isinstance(h, (tuple, list)):
            ht = float(h[0]) if len(h) > 0 else 0.0
        else:
            ht = float(h)
        hs = int(round(ht * sr))
        a = max(0, hs - pre)
        b = min(n, hs + post)
        if b - a >= 64:
            spans.append((a, b))

    if len(spans) < 2:
        rms_c = full_window_rms_stereo(c_arr)
        rms_t = full_window_rms_stereo(t_arr)
        g = float(np.clip(rms_t / max(1e-7, rms_c), 0.03, 12.0))
        return g, 0.0, c_arr * g

    # Collect target active hit-window RMS & per-hit peaks
    t_sq_sum = 0.0
    t_cnt = 0
    t_pks: list[float] = []
    c_sq_sum = 0.0
    c_cnt = 0
    for a, b in spans:
        ts = t_arr[a:b]
        cs = c_arr[a:b]
        t_rms_h = float(np.sqrt(np.mean(ts * ts)))
        c_rms_h = float(np.sqrt(np.mean(cs * cs)))
        if t_rms_h < 1e-4 or c_rms_h < 1e-5:
            continue
        t_sq_sum += float(np.sum(ts * ts))
        t_cnt += ts.size
        c_sq_sum += float(np.sum(cs * cs))
        c_cnt += cs.size
        t_pks.append(float(np.max(np.abs(ts))))

    if len(t_pks) < 2 or c_cnt == 0:
        rms_c = full_window_rms_stereo(c_arr)
        rms_t = full_window_rms_stereo(t_arr)
        g = float(np.clip(rms_t / max(1e-7, rms_c), 0.03, 12.0))
        return g, 0.0, c_arr * g

    rms_t_act = math.sqrt(t_sq_sum / max(1, t_cnt))
    rms_c_act = math.sqrt(c_sq_sum / max(1, c_cnt))
    gain = float(np.clip(rms_t_act / max(1e-7, rms_c_act), 0.03, 12.0))
    p90_t = float(np.percentile(t_pks, 90))

    def _eval_scaled(g_val: float, ceil_val: float) -> tuple[float, float]:
        pks: list[float] = []
        sq_s = 0.0
        cnt_s = 0
        for a, b in spans:
            seg = c_arr[a:b] * g_val
            if ceil_val > 1e-5:
                seg = ceil_val * np.tanh(seg / ceil_val)
            pks.append(float(np.max(np.abs(seg))))
            sq_s += float(np.sum(seg * seg))
            cnt_s += seg.size
        return float(np.percentile(pks, 90)), math.sqrt(sq_s / max(1, cnt_s))

    p90_c0, _ = _eval_scaled(gain, 0.0)
    clip_ceil = 0.0
    if p90_t > 1e-4 and p90_c0 > p90_t * 1.12:
        # 2-pass coupled binary search for clip_ceil + active RMS makeup gain
        for _pass in range(2):
            lo_c, hi_c = max(1e-4, p90_t * 0.30), max(p90_c0 * 1.5, p90_t * 4.0)
            for _it in range(18):
                mid_c = 0.5 * (lo_c + hi_c)
                p90_m, _ = _eval_scaled(gain, mid_c)
                if p90_m > p90_t:
                    hi_c = mid_c
                else:
                    lo_c = mid_c
            clip_ceil = 0.5 * (lo_c + hi_c)
            _, rms_clipped = _eval_scaled(gain, clip_ceil)
            if rms_clipped > 1e-7:
                makeup = float(np.clip(rms_t_act / rms_clipped, 0.70, 1.80))
                gain = float(np.clip(gain * makeup, 0.03, 12.0))
                # Re-verify peak ceiling once makeup applied
        # Final tight ceiling pass at converged gain
        lo_c, hi_c = max(1e-4, p90_t * 0.30), max(p90_t * 4.0, clip_ceil * 2.0)
        for _it in range(16):
            mid_c = 0.5 * (lo_c + hi_c)
            p90_m, _ = _eval_scaled(gain, mid_c)
            if p90_m > p90_t:
                hi_c = mid_c
            else:
                lo_c = mid_c
        clip_ceil = 0.5 * (lo_c + hi_c)

    out = c_arr * gain
    if clip_ceil > 1e-5:
        out = clip_ceil * np.tanh(out / clip_ceil)
    return gain, clip_ceil, out


def apply_rust_drum_dsp(
    x: np.ndarray,
    sr: int,
    cfg: dict[str, Any],
) -> np.ndarray:
    """
    Apply the EXACT Rust `LiveDrumTrack::render_block` post-DSP chain:
      HPF -> Bell -> Bell2 -> LPF -> Multi-Band Match-EQ (<=8) -> Room Reverb -> M/S Width -> Mono
    """
    y = x.astype(np.float64, copy=True)
    srf = float(sr)
    hpf = float(cfg.get("hpf_hz", 0.0))
    if hpf > 18.0:
        b, a = _rbj_highpass(hpf, srf)
        y = _apply_biquad_stereo(y, b, a)
    b1_hz, b1_db, b1_q = float(cfg.get("bell_hz", 0.0)), float(cfg.get("bell_db", 0.0)), float(cfg.get("bell_q", 1.0))
    if b1_hz > 25.0 and abs(b1_db) > 0.05:
        b, a = _rbj_bell(b1_hz, b1_db, max(0.3, min(8.0, b1_q)), srf)
        y = _apply_biquad_stereo(y, b, a)
    b2_hz, b2_db, b2_q = float(cfg.get("bell2_hz", 0.0)), float(cfg.get("bell2_db", 0.0)), float(cfg.get("bell2_q", 1.0))
    if b2_hz > 25.0 and abs(b2_db) > 0.05:
        b, a = _rbj_bell(b2_hz, b2_db, max(0.3, min(8.0, b2_q)), srf)
        y = _apply_biquad_stereo(y, b, a)
    lpf = float(cfg.get("lpf_hz", 0.0))
    if 100.0 < lpf < srf * 0.44:
        b, a = _rbj_lowpass(lpf, srf)
        y = _apply_biquad_stereo(y, b, a)
    for band in (cfg.get("match_eq") or [])[:8]:
        if len(band) >= 3:
            hz, db, q = float(band[0]), float(band[1]), float(band[2])
            if 25.0 < hz < srf * 0.45 and abs(db) > 0.05:
                b, a = _rbj_bell(hz, max(-14.0, min(14.0, db)), max(0.3, min(8.0, q)), srf)
                y = _apply_biquad_stereo(y, b, a)
    # Smooth tape transient soft-clipper mirroring Rust `LiveDrumTrack::render_block`
    clip_ceil = float(cfg.get("clip_ceil", 0.0) or 0.0)
    if clip_ceil > 1e-4:
        y = clip_ceil * np.tanh(y / clip_ceil)
    rw = float(cfg.get("room_wet", 0.0))
    if rw > 0.002:
        y = apply_rust_reverb(y, sr, rw, float(cfg.get("room_rt60_s", 0.75)))
    mono_out = bool(cfg.get("mono_out", False))
    width = max(0.0, min(1.5, float(cfg.get("width", 1.0))))
    if not mono_out and abs(width - 1.0) > 1e-3:
        m = 0.5 * (y[:, 0] + y[:, 1])
        s = 0.5 * (y[:, 0] - y[:, 1]) * width
        y[:, 0] = m + s
        y[:, 1] = m - s
    if mono_out:
        m = 0.5 * (y[:, 0] + y[:, 1])
        y[:, 0] = m
        y[:, 1] = m
    return y


def apply_block_hit_decay(
    x: np.ndarray,
    sr: int,
    hits_rel: list[tuple[float, bool]],
    hold_ms: float,
    decay_ms: float,
    open_decay_ms: float = 0.0,
) -> np.ndarray:
    """
    Exact Python mirror of Rust `LiveDrumTrack`'s SSD5 per-hit decay envelope shaper
    (1.5 ms smooth re-attack ramp + `hold_ms` + `exp(-4.6051702 * t / eff_decay)`).
    """
    if decay_ms <= 0.0 or not hits_rel:
        return x.copy()
    n = len(x)
    hold_samp = int(round(max(0.0, hold_ms) * 0.001 * sr))
    decay_samp = max(1.0, decay_ms * 0.001 * sr)
    open_decay_samp = max(1.0, open_decay_ms * 0.001 * sr) if open_decay_ms > 0.0 else 0.0
    reatk_n = max(1, int(round(0.0015 * sr)))

    # Sort hits by sample position
    ev = sorted((max(0, min(n - 1, int(round(t * sr)))), is_op) for t, is_op in hits_rel if 0.0 <= t < n / float(sr))
    if not ev:
        return x.copy()

    env = np.ones(n, dtype=np.float64)
    prev_gain = 1.0
    for idx_e, (s0, is_op) in enumerate(ev):
        s1 = ev[idx_e + 1][0] if idx_e + 1 < len(ev) else n
        seg_len = s1 - s0
        if seg_len <= 0:
            continue
        # Smooth 1.5ms ramp from prev_gain -> 1.0
        rn = min(reatk_n, seg_len)
        ramp = prev_gain + (1.0 - prev_gain) * (np.arange(1, rn + 1, dtype=np.float64) / float(reatk_n))
        env[s0 : s0 + rn] = ramp
        eff_dec = open_decay_samp if is_op else decay_samp
        if eff_dec > 0.0 and seg_len > hold_samp:
            dec_start = max(rn, hold_samp)
            if dec_start < seg_len:
                ages = np.arange(dec_start, seg_len, dtype=np.float64) - float(hold_samp)
                g = np.exp(-4.6051702 * ages / eff_dec)
                g[g < 1e-4] = 0.0
                env[s0 + dec_start : s1] = g
        prev_gain = float(env[s1 - 1])
    return x * env[:, None]


# =============================================================================
# 3. EXACT OFFLINE SFZ PARSER & RENDERER (1-FOR-1 WITH RUST `sfz_engine.rs`)
# =============================================================================
class OfflineSfzKit:
    """Rust-identical multi-velocity / round-robin / choke-group SFZ kit renderer."""

    def __init__(self, sfz_path: Path, sr: int = RATE):
        self.path = Path(sfz_path).resolve()
        self.name = self.path.stem
        self.sr = sr
        self.by_key: dict[int, list[dict[str, Any]]] = {}
        self._sample_cache: dict[tuple[Path, int, int], np.ndarray] = {}
        self._parse()

    @staticmethod
    def _parse_note_num(s: str) -> int | None:
        t = s.strip()
        if t.isdigit():
            return min(127, int(t))
        m = re.match(r"^([a-gA-G])([#bB]?)(-?\d+)$", t)
        if not m:
            return None
        base = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[m.group(1).lower()]
        acc = 1 if m.group(2) == "#" else (-1 if m.group(2).lower() == "b" else 0)
        octv = int(m.group(3))
        return max(0, min(127, (octv + 1) * 12 + base + acc))

    @staticmethod
    def _parse_opcodes(line: str) -> list[tuple[str, str]]:
        spans = [(m.start(), m.end(), m.group(1).lower()) for m in re.finditer(r"([A-Za-z0-9_]+)=", line)]
        out: list[tuple[str, str]] = []
        for idx, (_, v_start, key) in enumerate(spans):
            v_end = spans[idx + 1][0] if idx + 1 < len(spans) else len(line)
            out.append((key, line[v_start:v_end].strip()))
        return out

    def _parse(self) -> None:
        text = self.path.read_text(encoding="utf-8", errors="replace")
        base_dir = self.path.parent
        global_ops: dict[str, str] = {}
        group_ops: dict[str, str] = {}
        regions: list[dict[str, str]] = []
        cur_sec = ""
        cur_reg: dict[str, str] | None = None

        for raw in text.splitlines():
            line = raw.split("//", 1)[0].strip()
            if not line:
                continue
            rest = line
            while rest:
                rest = rest.lstrip()
                if rest.startswith("<") and ">" in rest:
                    end_b = rest.index(">")
                    hdr = rest[1:end_b].strip().lower()
                    rest = rest[end_b + 1 :]
                    if cur_reg is not None:
                        regions.append(cur_reg)
                        cur_reg = None
                    if hdr == "global":
                        cur_sec = "global"
                        global_ops.clear()
                    elif hdr == "group":
                        cur_sec = "group"
                        group_ops.clear()
                    elif hdr == "region":
                        cur_sec = "region"
                        cur_reg = dict(global_ops)
                        cur_reg.update(group_ops)
                    else:
                        cur_sec = "other"
                    continue
                for k, v in self._parse_opcodes(rest):
                    if cur_sec == "global":
                        global_ops[k] = v
                    elif cur_sec == "group":
                        group_ops[k] = v
                    elif cur_sec == "region" and cur_reg is not None:
                        cur_reg[k] = v
                break
        if cur_reg is not None:
            regions.append(cur_reg)

        for r in regions:
            s_rel = r.get("sample")
            if not s_rel:
                continue
            s_clean = s_rel.strip().replace("\\", "/")
            p_raw = Path(s_clean)
            s_path = p_raw if p_raw.is_absolute() else (base_dir / s_clean)
            if not s_path.is_file():
                continue
            if "key" in r:
                kn = self._parse_note_num(r["key"])
                if kn is None:
                    continue
                lo_k, hi_k = kn, kn
            else:
                lo_k = self._parse_note_num(r.get("lokey", "0")) or 0
                hi_k = self._parse_note_num(r.get("hikey", "127")) or 127
            lovel = max(1, min(127, int(r.get("lovel", "1"))))
            hivel = max(lovel, min(127, int(r.get("hivel", "127"))))
            seq_len = max(1, int(r.get("seq_length", "1")))
            seq_pos = max(1, min(seq_len, int(r.get("seq_position", "1"))))
            group = int(r.get("group", "0"))
            off_by = int(r.get("off_by", r.get("offby", "0")))
            off_fast = r.get("off_mode", "fast").lower() == "fast"
            pan = max(-100.0, min(100.0, float(r.get("pan", "0.0"))))
            vol_db = float(r.get("volume", "0.0"))
            tune_ct = int(round(float(r.get("tune", "0"))))
            offset_samp = max(0, int(r.get("offset", "0")))

            vol_lin = 10.0 ** (vol_db / 20.0)
            angle = ((pan + 100.0) * 0.005) * (math.pi * 0.5)
            gain_l = vol_lin * math.cos(angle) * math.sqrt(2.0)
            gain_r = vol_lin * math.sin(angle) * math.sqrt(2.0)

            for k in range(lo_k, hi_k + 1):
                self.by_key.setdefault(k, []).append({
                    "key": k,
                    "lovel": lovel,
                    "hivel": hivel,
                    "seq_length": seq_len,
                    "seq_position": seq_pos,
                    "group": group,
                    "off_by": off_by,
                    "off_fast": off_fast,
                    "gain_l": gain_l,
                    "gain_r": gain_r,
                    "sample_path": s_path,
                    "tune_ct": tune_ct,
                    "offset_samp": offset_samp,
                })

        # Normalize multi-velocity layers per key to uniform 160 ms RMS (exact mirror of Rust `sfz_engine.rs`)
        norm_win = max(64, int(round(0.160 * self.sr)))
        for regs in self.by_key.values():
            if len(regs) < 2:
                continue
            max_hiv = max(r["hivel"] for r in regs)
            def _reg_rms(r: dict[str, Any]) -> float:
                s = self._load_sample(r["sample_path"], r["tune_ct"], r["offset_samp"])
                seg = s[:norm_win]
                if len(seg) == 0:
                    return 0.0
                sl = seg[:, 0] * r["gain_l"]
                sr_v = seg[:, 1] * r["gain_r"]
                return float(np.sqrt(0.5 * np.mean(sl * sl + sr_v * sr_v)))
            top_vals = [_reg_rms(r) for r in regs if r["hivel"] >= max_hiv - 5]
            top_vals = [v for v in top_vals if v > 1e-5]
            if not top_vals:
                continue
            top_rms = float(np.median(top_vals))
            for r in regs:
                rr = _reg_rms(r)
                if rr > 1e-5:
                    sc = float(np.clip(top_rms / rr, 0.25, 4.0))
                    r["gain_l"] *= sc
                    r["gain_r"] *= sc

    def _load_sample(self, path: Path, tune_ct: int, offset_samp: int) -> np.ndarray:
        ck = (path, tune_ct, offset_samp)
        if ck in self._sample_cache:
            return self._sample_cache[ck]
        x = load_stereo_sr(path, self.sr)
        if offset_samp > 0 and offset_samp < len(x):
            x = x[offset_samp:]
        if tune_ct != 0 and len(x) > 4:
            rate = 2.0 ** (tune_ct / 1200.0)
            n_out = max(4, int(round(len(x) / rate)))
            pos = np.arange(n_out, dtype=np.float64) * rate
            idx = np.arange(len(x), dtype=np.float64)
            x = np.column_stack([np.interp(pos, idx, x[:, 0]), np.interp(pos, idx, x[:, 1])])
        # Universal leading-silence trim matching Rust `sfz_engine.rs` (-28 dB rel peak, 0.5 ms pre-pad)
        scan_n = min(len(x), int(round(0.045 * self.sr)))
        if scan_n > 8:
            pk = float(np.max(np.abs(x[:scan_n])))
            if pk > 1e-4:
                hits_i = np.where(np.max(np.abs(x[:scan_n]), axis=1) >= pk * 0.04)[0]
                if len(hits_i):
                    pad = int(round(0.0005 * self.sr))
                    trim = max(0, int(hits_i[0]) - pad)
                    if 4 < trim < len(x) // 2:
                        x = x[trim:].copy()
                        fi = min(len(x) // 8, int(round(0.00035 * self.sr)))
                        if fi > 1:
                            x[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
        # 2 ms tail fade matching Rust `sfz_engine.rs`
        tf = min(len(x) // 4, int(round(0.002 * self.sr)))
        if tf > 2:
            x[-tf:] *= np.linspace(1.0, 0.0, tf)[:, None]
        self._sample_cache[ck] = x
        return x

    def select_region(self, pitch: int, vel: int, rr: dict[tuple[int, int], int]) -> dict[str, Any] | None:
        regs = self.by_key.get(pitch)
        if not regs:
            return None
        v = max(1, min(127, int(vel)))
        matched = [r for r in regs if r["lovel"] <= v <= r["hivel"]]
        if not matched:
            return min(regs, key=lambda r: (r["lovel"] - v) if v < r["lovel"] else max(0, v - r["hivel"]))
        if len(matched) == 1:
            return matched[0]
        rk = (pitch, matched[0]["lovel"])
        cur = rr.get(rk, 0)
        seq_len = max(1, max(r["seq_length"] for r in matched))
        want = (cur % seq_len) + 1
        rr[rk] = cur + 1
        for r in matched:
            if r["seq_position"] == want:
                return r
        return matched[cur % len(matched)]

    def render_notes_window(
        self,
        notes: list[dict[str, Any]],
        t_start: float,
        t_end: float,
        *,
        pitch_st: float = 0.0,
        vel_exp: float = 1.05,
        hold_ms: float = 0.0,
        decay_ms: float = 0.0,
        open_decay_ms: float = 0.0,
    ) -> np.ndarray:
        """Render notes in `[t_start, t_end)` identically to Rust `LiveDrumTrack`."""
        dur_s = max(0.1, t_end - t_start)
        n_samp = int(round(dur_s * self.sr))
        out = np.zeros((n_samp, 2), dtype=np.float64)
        sub = sorted((n for n in notes if t_start - 0.005 <= n["start"] < t_end), key=lambda z: z["start"])
        if not sub:
            return out

        rate = 2.0 ** (pitch_st / 12.0) if abs(pitch_st) > 1e-4 else 1.0
        hold_samp = int(round(max(0.0, hold_ms) * 0.001 * self.sr))
        decay_samp = max(1.0, decay_ms * 0.001 * self.sr) if decay_ms > 0.0 else 0.0
        open_decay_samp = max(1.0, open_decay_ms * 0.001 * self.sr) if open_decay_ms > 0.0 else 0.0

        rr: dict[tuple[int, int], int] = {}
        # Pre-resolve regions + choke deadlines (only choke voices whose off_by == later hit's group!)
        scheduled: list[dict[str, Any]] = []
        for n in sub:
            reg = self.select_region(n["pitch"], n["vel"], rr)
            if reg is None:
                continue
            i0 = max(0, int(round((n["start"] - t_start) * self.sr)))
            if i0 >= n_samp:
                continue
            scheduled.append({"i0": i0, "pitch": n["pitch"], "vel": n["vel"], "reg": reg, "choke_at": None})

        for idx_a, a in enumerate(scheduled):
            ob = a["reg"]["off_by"]
            if ob <= 0:
                continue
            for b in scheduled[idx_a + 1 :]:
                if b["reg"]["group"] == ob:
                    a["choke_at"] = b["i0"]
                    break

        # Cache resampled arrays for current pitch_st to make sweeps ultra-fast
        pitch_cache: dict[tuple[Path, int, int, float], np.ndarray] = {}
        for item in scheduled:
            reg = item["reg"]
            i0 = item["i0"]
            pck = (reg["sample_path"], reg["tune_ct"], reg["offset_samp"], round(rate, 6))
            if pck in pitch_cache:
                seg = pitch_cache[pck]
            else:
                raw_s = self._load_sample(reg["sample_path"], reg["tune_ct"], reg["offset_samp"])
                if abs(rate - 1.0) > 1e-5 and len(raw_s) > 2:
                    n_out = max(2, int(math.floor((len(raw_s) - 1) / rate)))
                    pos = np.arange(n_out, dtype=np.float64) * rate
                    idx_i = pos.astype(np.int64)
                    frac = (pos - idx_i)[:, None]
                    seg = raw_s[idx_i] + (raw_s[idx_i + 1] - raw_s[idx_i]) * frac
                else:
                    seg = raw_s
                pitch_cache[pck] = seg

            max_len = min(len(seg), n_samp - i0)
            if max_len <= 1:
                continue
            chunk = seg[:max_len].copy()

            # Apply per-hit decay envelope if enabled
            is_open = item["pitch"] in OPEN_DRUM_PITCHES
            eff_dec = (open_decay_samp if is_open else decay_samp) if decay_samp > 0.0 else 0.0
            if eff_dec > 0.0 and max_len > hold_samp:
                ages = np.arange(hold_samp, max_len, dtype=np.float64) - float(hold_samp)
                g_env = np.exp(-4.6051702 * ages / eff_dec)
                g_env[g_env < 1e-4] = 0.0
                chunk[hold_samp:] *= g_env[:, None]

            # Apply SFZ authentic choke fade
            if item["choke_at"] is not None:
                c_rel = item["choke_at"] - i0
                if 0 <= c_rel < max_len:
                    fade_s = 0.018 if reg["off_fast"] else 0.045
                    fn = max(24, int(round(fade_s * self.sr)))
                    end_c = min(max_len, c_rel + fn)
                    fl = end_c - c_rel
                    if fl > 0:
                        chunk[c_rel:end_c] *= np.linspace(1.0, 0.0, fl)[:, None]
                    if end_c < max_len:
                        chunk[end_c:] = 0.0

            vnorm = max(1, min(127, item["vel"])) / 127.0
            v_gain = 0.025 + 0.975 * (vnorm ** vel_exp)
            out[i0 : i0 + max_len, 0] += chunk[:, 0] * (reg["gain_l"] * v_gain)
            out[i0 : i0 + max_len, 1] += chunk[:, 1] * (reg["gain_r"] * v_gain)
        return out


# =============================================================================
# 4. ACOUSTIC TARGET PROFILER & OBJECTIVE MATCH SCORER
# =============================================================================
def _third_octave_edges() -> list[tuple[float, float, float]]:
    """24 ISO 1/3-octave bands from 40 Hz to 16 kHz."""
    centers = [40.0 * (2.0 ** (k / 3.0)) for k in range(27)]
    centers = [c for c in centers if c <= 16500.0]
    f = 2.0 ** (1.0 / 6.0)
    return [(c, c / f, c * f) for c in centers]


THIRD_OCT_BANDS = _third_octave_edges()


def _power_spectrum_active(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Welch-style averaged power spectrum over active 46 ms frames (prevents silent-gap bias!)."""
    n_fft = 2048
    hop = 512
    n_fr = max(1, (len(mono) - n_fft) // hop)
    win = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-18)
    pk = float(np.percentile(rms, 98)) if len(rms) else 1e-6
    act = rms >= max(1e-6, pk * 0.08)
    sel = frames[act] if np.sum(act) >= 4 else frames
    # Limit to <= 600 frames evenly sampled for speed
    if len(sel) > 600:
        sel = sel[np.linspace(0, len(sel) - 1, 600, dtype=int)]
    P = np.mean(np.abs(np.fft.rfft(sel * win[None, :], axis=1)) ** 2, axis=0) + 1e-18
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return freqs, P


def _estimate_hit_decay_ms(
    sig: np.ndarray,
    sr: int,
    hit_times_rel: list[float] | None,
    score_band: tuple[float, float],
) -> tuple[float, float]:
    """Estimate median per-hit T20 and T30 decay times (ms) across hits in the active window.

    Accepts either 1D mono `(N,)` or 2D stereo `(N, 2)` (exact stereo power `0.5*(yL^2 + yR^2)`
    so wide stereo sub-kicks never suffer mono phase-cancellation shortening of `t20_ms`!).
    """
    sos = butter(2, [max(25.0, score_band[0]), min(sr * 0.45, score_band[1])], btype="bandpass", fs=sr, output="sos")
    arr_d = np.asarray(sig, dtype=np.float64)
    if arr_d.ndim == 2 and arr_d.shape[1] >= 2:
        yL = sosfiltfilt(sos, arr_d[:, 0])
        yR = sosfiltfilt(sos, arr_d[:, 1])
        y_sq = 0.5 * (yL * yL + yR * yR)
        n_len = len(yL)
    else:
        y = sosfiltfilt(sos, arr_d.reshape(-1))
        y_sq = y * y
        n_len = len(y)
    hop = max(1, int(round(0.002 * sr)))
    win = max(hop, int(round(0.008 * sr)))
    cs = np.concatenate([[0.0], np.cumsum(y_sq)])
    n_fr = max(1, (n_len - win - 1) // hop)
    idx = np.arange(n_fr) * hop
    env_db = 20.0 * np.log10(np.sqrt(np.maximum((cs[idx + win] - cs[idx]) / win, 1e-16)) + 1e-14)
    hop_ms = (hop / float(sr)) * 1000.0

    if not hit_times_rel or len(hit_times_rel) < 2:
        return 140.0, 210.0

    ts = sorted(t for t in hit_times_rel if 0.02 <= t <= (n_len / float(sr)) - 0.12)
    t20s: list[float] = []
    t30s: list[float] = []
    for i, t in enumerate(ts):
        gap_ms = ((ts[i + 1] - t) * 1000.0 - 12.0) if (i + 1 < len(ts)) else 500.0
        if gap_ms < 75.0:
            continue
        f0 = max(0, int(round((t * 1000.0) / hop_ms)))
        f_pk_hi = min(n_fr, f0 + int(round(25.0 / hop_ms)))
        if f_pk_hi <= f0:
            continue
        pk_i = f0 + int(np.argmax(env_db[f0:f_pk_hi]))
        pk_db = float(env_db[pk_i])
        f_end = min(n_fr, pk_i + int(round(min(500.0, gap_ms) / hop_ms)))
        tail = env_db[pk_i:f_end]
        if len(tail) < 10:
            continue
        below20 = np.where(tail <= pk_db - 20.0)[0]
        below30 = np.where(tail <= pk_db - 30.0)[0]
        t20s.append(float(below20[0] * hop_ms) if len(below20) else float(len(tail) * hop_ms))
        t30s.append(float(below30[0] * hop_ms) if len(below30) else float(len(tail) * hop_ms * 1.35))
    if not t20s:
        return 140.0, 210.0
    return float(np.median(t20s)), float(np.median(t30s))


def infer_drum_energy_edges(stereo: np.ndarray, sr: int = RATE) -> dict[str, Any]:
    """
    Zero-magic-number physics derivation of drum bandwidth, dominant frequency, and 4-12 kHz air share
    directly from the reference stem's active-hit cumulative spectral energy curve `[20 Hz, 18 kHz]`.
    """
    arr = np.asarray(stereo, dtype=np.float64)
    mono = 0.5 * (arr[:, 0] + arr[:, 1]) if (arr.ndim == 2 and arr.shape[1] >= 2) else arr.reshape(-1)
    freqs, P = _power_spectrum_active(mono, sr)
    bm = (freqs >= 20.0) & (freqs <= 18000.0)
    if not np.any(bm):
        return {
            "hpf_hz": 30.0,
            "lpf_hz": 16000.0,
            "f01_hz": 35.0,
            "f95_hz": 8000.0,
            "f995_hz": 14000.0,
            "dom_hz": 200.0,
            "score_band": (30.0, 16000.0),
            "dom_band": (30.0, 8000.0),
            "air_4_12k_share": 0.0,
        }
    fb, Pb = freqs[bm], P[bm]
    tot = float(np.sum(Pb))
    if tot <= 1e-20:
        return {
            "hpf_hz": 30.0,
            "lpf_hz": 16000.0,
            "f01_hz": 35.0,
            "f95_hz": 8000.0,
            "f995_hz": 14000.0,
            "dom_hz": 200.0,
            "score_band": (30.0, 16000.0),
            "dom_band": (30.0, 8000.0),
            "air_4_12k_share": 0.0,
        }
    cs = np.cumsum(Pb) / tot
    f01 = float(fb[min(len(fb) - 1, int(np.searchsorted(cs, 0.01)))])
    f95 = float(fb[min(len(fb) - 1, int(np.searchsorted(cs, 0.95)))])
    f995 = float(fb[min(len(fb) - 1, int(np.searchsorted(cs, 0.995)))])
    hpf_hz = round(float(np.clip(0.80 * f01, 22.0, 2000.0)), 1)
    lpf_hz = round(float(np.clip(1.25 * f995, max(hpf_hz * 2.5, 1200.0), 18000.0)), 1)
    score_band = (max(25.0, hpf_hz), min(17500.0, lpf_hz))
    dom_hi = min(max(f95, hpf_hz * 1.6), 14000.0)
    dom_band = (max(25.0, hpf_hz), dom_hi)
    dm = (fb >= dom_band[0]) & (fb <= dom_band[1])
    dom_hz = float(fb[dm][int(np.argmax(Pb[dm]))]) if np.any(dm) else float(fb[int(np.argmax(Pb))])
    air_m = (fb >= 4000.0) & (fb <= 12000.0)
    air_share = float(np.sum(Pb[air_m]) / tot) if np.any(air_m) else 0.0
    return {
        "hpf_hz": hpf_hz,
        "lpf_hz": lpf_hz,
        "f01_hz": round(f01, 1),
        "f95_hz": round(f95, 1),
        "f995_hz": round(f995, 1),
        "dom_hz": round(dom_hz, 1),
        "score_band": score_band,
        "dom_band": dom_band,
        "air_4_12k_share": round(air_share, 5),
    }


def infer_physics_pitch_grid(
    cand_dom_hz: float,
    target_dom_hz: float,
    piece_key: str,
) -> list[float]:
    """
    Zero-magic-number physics pitch candidates derived from `dp = 12 * log2(f_ref / f_cand)`
    with a local refinement stencil bounded by membrane (`+-12 st`) vs cymbal (`+-4 st`) physics.
    """
    max_abs = 4.0 if piece_key in ("04_hh", "05_crash", "05_ride") else 12.0
    c_hz = max(28.0, float(cand_dom_hz))
    t_hz = max(28.0, float(target_dom_hz))
    dp_raw = 12.0 * math.log2(t_hz / c_hz)
    dp0 = float(np.clip(dp_raw, -max_abs, max_abs))
    dp_snap = round(dp0 * 2.0) / 2.0
    offsets = (-2.0, -1.0, 0.0, 1.0, 2.0) if max_abs > 5.0 else (-1.5, 0.0, 1.5)
    cands: set[float] = {0.0}
    for off in offsets:
        val = round(float(np.clip(dp_snap + off, -max_abs, max_abs)) * 2.0) / 2.0
        cands.add(val)
    if abs(dp_snap) > 3.0 and max_abs > 5.0:
        cands.add(round(float(np.clip(dp_snap * 0.5, -max_abs, max_abs)) * 2.0) / 2.0)
    # Octave-alias unwrapping (e.g. bright 2x snare wire harmonic at 516 Hz vs 220 Hz shell fundamental):
    if max_abs > 5.0 and abs(dp_raw) >= 8.0:
        dp_oct = dp_raw - (12.0 if dp_raw > 0.0 else -12.0)
        for off_o in (-1.0, 0.0, 1.0):
            cands.add(round(float(np.clip(dp_oct + off_o, -max_abs, max_abs)) * 2.0) / 2.0)
    return sorted(cands)


def profile_drum_audio(
    stereo: np.ndarray,
    sr: int,
    piece_key: str,
    hit_times_rel: list[float] | None = None,
    *,
    score_band_override: tuple[float, float] | None = None,
    dom_band_override: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Compute full acoustic fingerprint (spectral, decay, pocket, stereo, RMS, 4-12k air) of a drum slice."""
    pdef = PIECE_DEFAULTS.get(piece_key, PIECE_DEFAULTS["02_snare"])
    score_band = score_band_override if score_band_override is not None else pdef["score_band"]
    dom_band = dom_band_override if dom_band_override is not None else pdef["dom_band"]

    # Compute stereo L/R correlation & Side-to-Total energy ratio FIRST so true-stereo drums
    # (`side_ratio >= 0.08`, e.g. wide stereo sub-kick) preserve true stereo power `0.5*(P_L + P_R)`
    # and true stereo `t20_ms` instead of losing their sub tail to mono cancellation!
    l, r = stereo[:, 0], stereo[:, 1]
    mid = 0.5 * (l + r)
    side = 0.5 * (l - r)
    # REDUCTION_OK: axis=stereo_mid_side_energy | risk=time_averaged_stereo_width | preserved=separate_lr_corr_and_windowed_env20_kept
    e_mid = float(np.mean(mid * mid) + 1e-18)
    # REDUCTION_OK: axis=stereo_mid_side_energy | risk=time_averaged_stereo_width | preserved=separate_lr_corr_and_windowed_env20_kept
    e_side = float(np.mean(side * side))
    side_ratio = float(e_side / (e_mid + e_side + 1e-18))
    # REDUCTION_OK: axis=stereo_lr_correlation | risk=time_averaged_phase | preserved=side_ratio_and_stereo_power_preserved
    denom_lr = float(np.sqrt(np.mean(l * l) * np.mean(r * r)) + 1e-18)
    # REDUCTION_OK: axis=stereo_lr_correlation | risk=time_averaged_phase | preserved=side_ratio_and_stereo_power_preserved
    lr_corr = float(np.clip(np.mean(l * r) / denom_lr, -1.0, 1.0))
    use_true_stereo = bool(side_ratio >= 0.08)

    mono = mid
    rms = full_window_rms_stereo(stereo)
    if use_true_stereo:
        freqs, p_l = _power_spectrum_active(l, sr)
        _, p_r = _power_spectrum_active(r, sr)
        P = 0.5 * (p_l + p_r)
    else:
        freqs, P = _power_spectrum_active(mono, sr)
    p_tot = float(np.sum(P[(freqs >= score_band[0]) & (freqs <= score_band[1])]) + 1e-18)
    p_full_20_18k = float(np.sum(P[(freqs >= 20.0) & (freqs <= 18000.0)]) + 1e-18)
    air_4_12k_share = float(np.sum(P[(freqs >= 4000.0) & (freqs <= 12000.0)]) / p_full_20_18k)

    macro_db: dict[str, float] = {}
    for name, f0, f1 in MACRO_BANDS:
        m = (freqs >= f0) & (freqs < f1)
        e = float(np.sum(P[m])) if np.any(m) else 1e-18
        macro_db[name] = float(10.0 * math.log10((e + 1e-18) / p_tot))

    oct3_db: list[float] = []
    oct3_mask: list[bool] = []
    for c, f0, f1 in THIRD_OCT_BANDS:
        m = (freqs >= f0) & (freqs < f1)
        e = float(np.sum(P[m])) if np.any(m) else 1e-18
        oct3_db.append(float(10.0 * math.log10((e + 1e-18) / p_tot)))
        oct3_mask.append(score_band[0] <= c <= score_band[1])

    bm = (freqs >= score_band[0]) & (freqs <= score_band[1])
    centroid_hz = float(np.sum(freqs[bm] * P[bm]) / (np.sum(P[bm]) + 1e-18)) if np.any(bm) else 500.0
    dm = (freqs >= dom_band[0]) & (freqs <= dom_band[1])
    dom_hz = float(freqs[dm][int(np.argmax(P[dm]))]) if np.any(dm) else centroid_hz

    # Pocket openness (P90 - P20 of 20ms RMS)
    w20 = max(16, int(round(0.020 * sr)))
    n_blk = len(mono) // w20
    if n_blk >= 8:
        if use_true_stereo:
            _st_sq = 0.5 * (l[: n_blk * w20] ** 2 + r[: n_blk * w20] ** 2)
            # REDUCTION_OK: axis=20ms_stereo_energy_blocks | risk=sub_20ms_transient_smoothed | preserved=per_hit_t20_and_attack_tail_oct3_kept
            b_rms = np.sqrt(np.mean(_st_sq.reshape(n_blk, w20), axis=1) + 1e-14)
        else:
            # REDUCTION_OK: axis=20ms_mono_energy_blocks | risk=sub_20ms_transient_smoothed | preserved=per_hit_t20_and_attack_tail_oct3_kept
            b_rms = np.sqrt(np.mean(mono[: n_blk * w20].reshape(n_blk, w20) ** 2, axis=1) + 1e-14)
        b_db = 20.0 * np.log10(b_rms + 1e-12)
        pocket_db = float(np.percentile(b_db, 90) - np.percentile(b_db, 20))
    else:
        b_rms = np.array([rms])
        pocket_db = 18.0

    t20_ms, t30_ms = _estimate_hit_decay_ms(stereo if use_true_stereo else mono, sr, hit_times_rel, score_band)

    # Dual-window Attack (0-25 ms) vs. Body/Ring (25-200 ms) 1/3-octave spectra (fixes Blind Spot #7!)
    # Prevents harsh resonant drum tails from hiding behind an averaged full-hit spectrum.
    def _windowed_oct3(sig_in: np.ndarray, off_ms: float, dur_ms: float) -> np.ndarray:
        if not hit_times_rel or len(hit_times_rel) < 2:
            return np.array(oct3_db, dtype=np.float64)
        wlen = max(256, int(round(dur_ms * 0.001 * sr)))
        nfft_w = 1 << int(math.ceil(math.log2(max(512, wlen))))
        win_w = np.hanning(wlen)
        acc = np.zeros(nfft_w // 2 + 1, dtype=np.float64)
        cnt_w = 0
        is_st_w = sig_in.ndim == 2 and sig_in.shape[1] >= 2
        n_sig_w = len(sig_in)
        for th in hit_times_rel[:80]:
            i0 = int(round((th + off_ms * 0.001) * sr))
            if 0 <= i0 and i0 + wlen <= n_sig_w:
                if is_st_w:
                    seg_l = sig_in[i0 : i0 + wlen, 0]
                    seg_r = sig_in[i0 : i0 + wlen, 1]
                    # REDUCTION_OK: axis=hit_window_energy_gate | risk=noise_gate_only | preserved=stereo_per_bin_power_accumulated
                    if float(np.sqrt(0.5 * (np.mean(seg_l * seg_l) + np.mean(seg_r * seg_r)))) > 1e-6:
                        acc += 0.5 * (np.abs(np.fft.rfft(seg_l * win_w, n=nfft_w)) ** 2 + np.abs(np.fft.rfft(seg_r * win_w, n=nfft_w)) ** 2)
                        cnt_w += 1
                else:
                    seg = sig_in[i0 : i0 + wlen]
                    # REDUCTION_OK: axis=hit_window_energy_gate | risk=noise_gate_only | preserved=per_bin_power_accumulated
                    if float(np.sqrt(np.mean(seg * seg))) > 1e-6:
                        acc += np.abs(np.fft.rfft(seg * win_w, n=nfft_w)) ** 2
                        cnt_w += 1
        if cnt_w < 2:
            return np.array(oct3_db, dtype=np.float64)
        Pw = acc / float(cnt_w) + 1e-18
        fw = np.fft.rfftfreq(nfft_w, 1.0 / sr)
        pt = float(np.sum(Pw[(fw >= score_band[0]) & (fw <= score_band[1])]) + 1e-18)
        out_o = []
        for c, f0, f1 in THIRD_OCT_BANDS:
            mw = (fw >= f0) & (fw < f1)
            ew = float(np.sum(Pw[mw])) if np.any(mw) else 1e-18
            out_o.append(float(10.0 * math.log10((ew + 1e-18) / pt)))
        return np.array(out_o, dtype=np.float64)

    _w_src = stereo if use_true_stereo else mono
    oct3_attack_db = _windowed_oct3(_w_src, 0.0, 25.0)
    oct3_tail_db = _windowed_oct3(_w_src, 25.0, 175.0)

    return {
        "rms": rms,
        "macro_db": macro_db,
        "oct3_db": np.array(oct3_db, dtype=np.float64),
        "oct3_attack_db": oct3_attack_db,
        "oct3_tail_db": oct3_tail_db,
        "oct3_mask": np.array(oct3_mask, dtype=bool),
        "centroid_hz": centroid_hz,
        "dom_hz": dom_hz,
        "pocket_db": pocket_db,
        "t20_ms": t20_ms,
        "t30_ms": t30_ms,
        "lr_corr": lr_corr,
        "side_ratio": side_ratio,
        "env20": b_rms,
        "score_band": score_band,
        "dom_band": dom_band,
        "air_4_12k_share": air_4_12k_share,
    }


def score_drum_candidate(cand_prof: dict[str, Any], target_prof: dict[str, Any], piece_key: str) -> dict[str, Any]:
    """Compute transparent 0..100 acoustic match score (including dual Attack 0-25ms vs Tail 25-200ms LSD + 4-12k air)."""
    m = target_prof["oct3_mask"]
    diff_3 = cand_prof["oct3_db"][m] - target_prof["oct3_db"][m]
    # REDUCTION_OK: axis=1_3_oct_gain_alignment | risk=broadband_level_offset_only | preserved=all_per_band_deviations_scored_in_lsd
    diff_3 = diff_3 - float(np.median(diff_3))
    # REDUCTION_OK: axis=1_3_oct_spectral_distance | risk=single_band_peak | preserved=attack_tail_macro_air_scored_separately
    lsd_full = float(np.sqrt(np.mean(diff_3 ** 2))) if len(diff_3) else 12.0
    da = cand_prof.get("oct3_attack_db", cand_prof["oct3_db"])[m] - target_prof.get("oct3_attack_db", target_prof["oct3_db"])[m]
    dt = cand_prof.get("oct3_tail_db", cand_prof["oct3_db"])[m] - target_prof.get("oct3_tail_db", target_prof["oct3_db"])[m]
    # REDUCTION_OK: axis=attack_window_lsd | risk=transient_smear | preserved=paired_with_tail_ring_lsd
    attack_lsd_db = float(np.sqrt(np.mean((da - float(np.median(da))) ** 2))) if len(da) else lsd_full
    # REDUCTION_OK: axis=tail_ring_window_lsd | risk=ring_collapse | preserved=paired_with_attack_lsd
    tail_ring_lsd_db = float(np.sqrt(np.mean((dt - float(np.median(dt))) ** 2))) if len(dt) else lsd_full
    # Blend full, attack (0-25ms), and tail-ring (25-200ms) LSD so resonant drum rings cannot hide behind good attacks!
    lsd_db = 0.45 * lsd_full + 0.25 * attack_lsd_db + 0.30 * tail_ring_lsd_db
    s_spec = max(0.0, 100.0 - lsd_db * 9.0)

    # 6-band macro balance MAE (only bands overlapping piece active range)
    pdef = PIECE_DEFAULTS.get(piece_key, PIECE_DEFAULTS["02_snare"])
    lo_s, hi_s = target_prof.get("score_band") or pdef["score_band"]
    b_diffs: list[float] = []
    for name, f0, f1 in MACRO_BANDS:
        if f1 >= lo_s and f0 <= hi_s:
            b_diffs.append(abs(cand_prof["macro_db"][name] - target_prof["macro_db"][name]))
    # REDUCTION_OK: axis=active_macro_bands_mae | risk=single_macro_band | preserved=4_12k_air_barrier_and_oct3_lsd_kept
    macro_mae_db = float(np.mean(b_diffs)) if b_diffs else 6.0
    s_macro = max(0.0, 100.0 - macro_mae_db * 11.5)

    # Envelope correlation + pocket openness + T20 decay match
    ec = cand_prof["env20"]
    et = target_prof["env20"]
    n_e = min(len(ec), len(et))
    if n_e >= 8 and np.std(ec[:n_e]) > 1e-8 and np.std(et[:n_e]) > 1e-8:
        env_r = float(np.corrcoef(ec[:n_e], et[:n_e])[0, 1])
    else:
        env_r = 0.5
    t20_ratio = abs(math.log2(max(12.0, cand_prof["t20_ms"]) / max(12.0, target_prof["t20_ms"])))
    pock_err = abs(cand_prof["pocket_db"] - target_prof["pocket_db"])
    s_env = (
        0.50 * max(0.0, min(100.0, env_r * 100.0))
        + 0.30 * max(0.0, 100.0 - t20_ratio * 65.0)
        + 0.20 * max(0.0, 100.0 - pock_err * 6.0)
    )

    # Centroid & dominant resonance match (log-frequency)
    cent_oct = abs(math.log2(max(30.0, cand_prof["centroid_hz"]) / max(30.0, target_prof["centroid_hz"])))
    dom_oct = abs(math.log2(max(30.0, cand_prof["dom_hz"]) / max(30.0, target_prof["dom_hz"])))
    s_pitch = 0.65 * max(0.0, 100.0 - cent_oct * 75.0) + 0.35 * max(0.0, 100.0 - dom_oct * 55.0)

    # Stereo image match
    corr_err = abs(cand_prof["lr_corr"] - target_prof["lr_corr"])
    side_err = abs(cand_prof["side_ratio"] - target_prof["side_ratio"])
    s_stereo = max(0.0, 100.0 - corr_err * 95.0 - side_err * 140.0)

    # 4-12 kHz air-collapse guard (prevents dull acoustic kits from beating crisp electronic/hybrid snares/hats/rides!)
    tgt_air = float(target_prof.get("air_4_12k_share", 0.0) or 0.0)
    cand_air = float(cand_prof.get("air_4_12k_share", 0.0) or 0.0)
    air_pen = 0.0
    if tgt_air >= 0.06:
        air_ratio = (cand_air + 1e-6) / (tgt_air + 1e-6)
        if air_ratio < 0.50:
            air_pen = min(28.0, 18.0 * math.log2(0.50 / max(air_ratio, 0.03)))

    total = round(max(0.0, 0.42 * s_spec + 0.22 * s_macro + 0.18 * s_env + 0.10 * s_pitch + 0.08 * s_stereo - air_pen), 2)
    return {
        "score": total,
        "lsd_db": round(lsd_db, 2),
        "attack_lsd_db": round(attack_lsd_db, 2),
        "tail_ring_lsd_db": round(tail_ring_lsd_db, 2),
        "macro_mae_db": round(macro_mae_db, 2),
        "env_corr": round(env_r, 3),
        "t20_cand_ms": round(cand_prof["t20_ms"], 1),
        "t20_target_ms": round(target_prof["t20_ms"], 1),
        "centroid_cand_hz": round(cand_prof["centroid_hz"], 1),
        "centroid_target_hz": round(target_prof["centroid_hz"], 1),
        "lr_corr_cand": round(cand_prof["lr_corr"], 3),
        "lr_corr_target": round(target_prof["lr_corr"], 3),
        "air_4_12k_cand": round(cand_air * 100.0, 2),
        "air_4_12k_target": round(tgt_air * 100.0, 2),
        "rms_diff_db": round(float(20.0 * math.log10((cand_prof["rms"] + 1e-9) / (target_prof["rms"] + 1e-9))), 2),
    }


# =============================================================================
# 5. GENERAL SHAPER SOLVER (`fit_shaping_against_rendered_wav`)
# =============================================================================
def _solve_6band_match_eq(
    cand_stereo: np.ndarray,
    target_stereo: np.ndarray,
    sr: int,
    piece_key: str,
    hpf_hz: float,
    lpf_hz: float,
    max_eq_db: float = 9.5,
    score_band_override: tuple[float, float] | None = None,
) -> list[list[float]]:
    """
    2-pass closed-loop 6-band Match-EQ solver (`[65, 170, 480, 1400, 3600, 9000]` Hz).
    Damped & clamped to `[-9.5, +9.5] dB` with harshness guard in `2.5-6.5 kHz`.
    """
    pdef = PIECE_DEFAULTS.get(piece_key, PIECE_DEFAULTS["02_snare"])
    lo_s, hi_s = score_band_override if score_band_override is not None else pdef["score_band"]
    t_mono = 0.5 * (target_stereo[:, 0] + target_stereo[:, 1])
    freqs, P_tgt = _power_spectrum_active(t_mono, sr)

    eq_gains = [0.0] * len(MATCH_EQ_CENTERS)
    cur = cand_stereo.copy()

    for pass_idx, damp in enumerate((0.72, 0.52)):
        c_mono = 0.5 * (cur[:, 0] + cur[:, 1])
        _, P_cur = _power_spectrum_active(c_mono, sr)
        bm_norm = (freqs >= lo_s) & (freqs <= hi_s)
        tot_t = float(np.sum(P_tgt[bm_norm]) + 1e-18)
        tot_c = float(np.sum(P_cur[bm_norm]) + 1e-18)

        deltas: list[float] = []
        active_idxs: list[int] = []
        for bi, (fc, q) in enumerate(MATCH_EQ_CENTERS):
            if fc < max(lo_s * 0.85, hpf_hz * 0.90) or fc > min(hi_s * 1.10, lpf_hz * 1.05):
                deltas.append(0.0)
                continue
            bw_lo = fc / (2.0 ** 0.55)
            bw_hi = fc * (2.0 ** 0.55)
            m = (freqs >= bw_lo) & (freqs <= bw_hi)
            et = float(np.sum(P_tgt[m]) + 1e-18) / tot_t
            ec = float(np.sum(P_cur[m]) + 1e-18) / tot_c
            d_db = 10.0 * math.log10(et / ec)
            deltas.append(d_db)
            active_idxs.append(bi)

        # Zero-mean across active bands so Match-EQ shapes tone instead of adding raw broadband gain
        if active_idxs:
            mean_d = float(np.mean([deltas[i] for i in active_idxs]))
            for bi in active_idxs:
                step = (deltas[bi] - mean_d) * damp
                # Harshness guard: limit positive boost in 2.5-6.5 kHz to <= +7.5 dB unless clearly dark
                cap_hi = 7.5 if (2500.0 <= MATCH_EQ_CENTERS[bi][0] <= 6500.0) else max_eq_db
                eq_gains[bi] = max(-max_eq_db, min(cap_hi, eq_gains[bi] + step))

        # Re-render `cur` from `cand_stereo` through updated 6-band bell cascade
        cur = cand_stereo.copy()
        for (fc, q), db in zip(MATCH_EQ_CENTERS, eq_gains):
            if abs(db) >= 0.45:
                b, a = _rbj_bell(fc, db, q, float(sr))
                cur = _apply_biquad_stereo(cur, b, a)

    out_eq: list[list[float]] = []
    for (fc, q), db in zip(MATCH_EQ_CENTERS, eq_gains):
        if abs(db) >= 0.50:
            out_eq.append([round(fc, 1), round(db, 2), round(q, 2)])
    return out_eq


def fit_shaping_against_rendered_wav(
    rendered_audio: Path | np.ndarray,
    target_audio: Path | np.ndarray,
    piece_key: str,
    *,
    sr: int = RATE,
    hits_rel: list[tuple[float, bool]] | None = None,
    base_hpf_hz: float | None = None,
    base_lpf_hz: float | None = None,
    allow_decay_shaper: bool = True,
    allow_room_reverb: bool = True,
    target_prof: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Universal closed-loop shaper fitter for ANY drum engine (SFZ, SSD5, Addictive Drums, etc.).
    Given rendered stereo audio and target `stems_wet` slice over the exact same window, solves:
      - `hold_ms`, `decay_ms`, `open_decay_ms` (if rendered decays slower than target)
      - `room_wet` / `room_rt60_s` (if rendered is drier than target)
      - 6-band `match_eq` (`[65, 170, 480, 1400, 3600, 9000]` Hz, safely clamped to `[-9.5, +9.5] dB`)
      - M/S stereo `width` & `mono_out`
      - Exact full-window RMS `gain_scale` (so live audio matches target RMS within `+-0.2 dB`!)
    """
    cand = load_stereo_sr(rendered_audio, sr) if isinstance(rendered_audio, (str, Path)) else rendered_audio.astype(np.float64, copy=True)
    targ = load_stereo_sr(target_audio, sr) if isinstance(target_audio, (str, Path)) else target_audio.astype(np.float64, copy=True)
    n = min(len(cand), len(targ))
    cand = cand[:n]
    targ = targ[:n]

    pdef = PIECE_DEFAULTS.get(piece_key, PIECE_DEFAULTS["02_snare"])
    edges = infer_drum_energy_edges(targ, sr)
    hpf_hz = float(base_hpf_hz if base_hpf_hz is not None else edges["hpf_hz"])
    lpf_hz = float(base_lpf_hz if base_lpf_hz is not None else edges["lpf_hz"])
    sb_use = (
        target_prof.get("score_band")
        if (target_prof is not None and target_prof.get("score_band") is not None)
        else edges["score_band"]
    )
    db_use = (
        target_prof.get("dom_band")
        if (target_prof is not None and target_prof.get("dom_band") is not None)
        else edges["dom_band"]
    )
    hit_ts = [t for t, _ in hits_rel] if hits_rel else None

    if target_prof is None:
        target_prof = profile_drum_audio(
            targ, sr, piece_key, hit_ts, score_band_override=sb_use, dom_band_override=db_use,
        )

    # Step 1: Fit per-hit decay shaper (`hold_ms`, `decay_ms`, `open_decay_ms`) OR gentle `room_wet`
    # Score decay/room directly on temporal envelope + T20 + pocket openness so pre-EQ spectral error never masks envelope improvement!
    def _env_subscore(cp: dict[str, Any], tp: dict[str, Any]) -> float:
        ec, et = cp["env20"], tp["env20"]
        n_e = min(len(ec), len(et))
        er = float(np.corrcoef(ec[:n_e], et[:n_e])[0, 1]) if (n_e >= 8 and np.std(ec[:n_e]) > 1e-8 and np.std(et[:n_e]) > 1e-8) else 0.5
        t20_r = abs(math.log2(max(12.0, cp["t20_ms"]) / max(12.0, tp["t20_ms"])))
        pk_e = abs(cp["pocket_db"] - tp["pocket_db"])
        return 0.45 * max(0.0, min(100.0, er * 100.0)) + 0.40 * max(0.0, 100.0 - t20_r * 75.0) + 0.15 * max(0.0, 100.0 - pk_e * 6.0)

    raw_prof = profile_drum_audio(cand, sr, piece_key, hit_ts, score_band_override=sb_use, dom_band_override=db_use)
    best_hold = 0.0
    best_decay = 0.0
    best_open_decay = 0.0
    best_room = 0.0
    best_rt60 = 0.72
    best_stage1 = cand

    if allow_decay_shaper and hits_rel and raw_prof["t20_ms"] > target_prof["t20_ms"] * 1.15:
        # Candidate rings longer than target -> sweep tight `(hold_ms, decay_ms)` pairs!
        t20_t = max(25.0, target_prof["t20_ms"])
        # Since exp(-4.605 * t / decay) reaches -20 dB at t = 0.5 * decay, decay_ms ~ 2.0 * (t20 - hold)
        cand_pairs: list[tuple[float, float]] = []
        hold_grid = (5.0, 14.0, 26.0) if piece_key == "04_hh" else (10.0, 22.0, 38.0)
        for hm in hold_grid:
            for mult in (1.35, 1.85, 2.45, 3.2):
                dm = round(max(40.0, min(900.0, max(18.0, t20_t - hm) * mult)), 1)
                cand_pairs.append((hm, dm))
        # Stage 6A Arm 2 + Stage 1 Unchoked Filter: NEVER apply closed-hat-derived or choked-open-derived
        # premature decay gates to GM 46 open hi-hats! Measure open-hit T20 strictly on UNCHOKED GM 46 hits
        # (gap to next hat hit >= 0.55 s) so choked open-to-closed pairs never trick the matcher into setting
        # `open_decay_ms=420ms` (`-40 dB` at 420 ms, causing -43..-46 dB Gate 6b valleys!). When < 2 unchoked
        # open hits exist or Ref sustains (>= 145 ms), keep `open_decay_ms = 0.0` for authentic SFZ choke groups.
        od_ms = 0.0
        if piece_key == "04_hh":
            sorted_all_ts = sorted(float(t) for t, _ in hits_rel)
            unchoked_open_ts: list[float] = []
            for t_op, is_op in hits_rel:
                if not is_op:
                    continue
                t_op_f = float(t_op)
                nxt_ts = [tn for tn in sorted_all_ts if tn > t_op_f + 0.015]
                if (not nxt_ts) or (nxt_ts[0] - t_op_f >= 0.55):
                    unchoked_open_ts.append(t_op_f)
            if len(unchoked_open_ts) >= 2:
                tgt_op_prof = profile_drum_audio(
                    targ, sr, piece_key, unchoked_open_ts, score_band_override=sb_use, dom_band_override=db_use,
                )
                cand_op_prof = profile_drum_audio(
                    cand, sr, piece_key, unchoked_open_ts, score_band_override=sb_use, dom_band_override=db_use,
                )
                ref_op_t20 = float(tgt_op_prof.get("t20_ms", 200.0))
                cand_op_t20 = float(cand_op_prof.get("t20_ms", 200.0))
                if ref_op_t20 < 145.0 and cand_op_t20 > ref_op_t20 * 1.40:
                    od_ms = round(max(750.0, min(1400.0, ref_op_t20 * 5.0)), 1)
        def _sub_tilt_db(pr: dict[str, Any]) -> float:
            _o3 = np.asarray(pr["oct3_db"], dtype=np.float64)
            _cs = np.array([c for c, _, _ in THIRD_OCT_BANDS], dtype=np.float64)
            _m_sub = (_cs >= 35.0) & (_cs <= 58.0)
            _m_pun = (_cs >= 60.0) & (_cs <= 108.0)
            # REDUCTION_OK: axis=sub_vs_punch_oct3_tilt | risk=single_oct3_bin | preserved=paired_with_full_lsd_guard_below
            return float(np.mean(_o3[_m_sub]) - np.mean(_o3[_m_pun])) if (np.any(_m_sub) and np.any(_m_pun)) else 0.0

        _is_kick_sh = (piece_key == "01_kick") or ("kick" in str(piece_key).lower())
        _tgt_sub_tilt = _sub_tilt_db(target_prof)
        _raw_sub_tilt = _sub_tilt_db(raw_prof)
        _raw_sub_def = max(0.0, _tgt_sub_tilt - _raw_sub_tilt)
        _raw_lsd_s1 = float(score_drum_candidate(raw_prof, target_prof, piece_key)["lsd_db"])
        best_s1 = _env_subscore(raw_prof, target_prof)
        for hm, dm in cand_pairs:
            if dm <= 0.0:
                continue
            shaped = apply_block_hit_decay(cand, sr, hits_rel, hm, dm, open_decay_ms=od_ms)
            sp = profile_drum_audio(shaped, sr, piece_key, hit_ts, score_band_override=sb_use, dom_band_override=db_use)
            # Sub-amputation & spectral-fidelity guard: on pitch-swept sub-kicks (e.g. 808/Linn), the
            # 35-60 Hz fundamental lives at 40-250 ms; NEVER allow `(hold_ms, decay_ms)` to amputate
            # genuine 35-60 Hz sub-bass (> 2.5 dB worse sub-tilt deficit) or blow up full LSD (> +2.2 dB)!
            if _is_kick_sh and _tgt_sub_tilt >= -6.0:
                _sp_sub_def = max(0.0, _tgt_sub_tilt - _sub_tilt_db(sp))
                if _sp_sub_def > _raw_sub_def + 2.5:
                    continue
            _sp_lsd_s1 = float(score_drum_candidate(sp, target_prof, piece_key)["lsd_db"])
            if _sp_lsd_s1 > _raw_lsd_s1 + 2.2:
                continue
            sc = _env_subscore(sp, target_prof)
            if sc > best_s1 + 1.2:
                best_s1 = sc
                best_hold = hm
                best_decay = dm
                best_open_decay = od_ms
                best_stage1 = shaped
    elif allow_room_reverb and piece_key in ("02_snare", "03_toms") and raw_prof["t20_ms"] < target_prof["t20_ms"] * 0.78:
        # Candidate is noticeably drier than target -> test subtle room reverb glue (capped anti-soup!)
        best_s1 = _env_subscore(raw_prof, target_prof)
        for rw in (0.08, 0.16, 0.24):
            shaped = apply_rust_reverb(cand, sr, rw, best_rt60)
            sp = profile_drum_audio(shaped, sr, piece_key, hit_ts, score_band_override=sb_use, dom_band_override=db_use)
            sc = _env_subscore(sp, target_prof)
            if sc > best_s1 + 1.5:
                best_s1 = sc
                best_room = rw
                best_stage1 = shaped

    # Step 2: Physics-derived adaptive LPF candidates around reference 99.5% energy edge + 6/7-band Match-EQ
    lpf_cands = [lpf_hz]
    if target_prof["centroid_hz"] < raw_prof["centroid_hz"] * 0.88:
        for mult in (0.85, 1.0, 1.18):
            lc_p = round(float(np.clip(edges["f995_hz"] * mult, max(hpf_hz * 2.5, 1000.0), 18000.0)), 1)
            lpf_cands.append(lc_p)
        if edges["f95_hz"] * 1.4 > max(hpf_hz * 2.5, 1000.0):
            lpf_cands.append(round(float(np.clip(edges["f95_hz"] * 1.4, max(hpf_hz * 2.5, 1000.0), 18000.0)), 1))

    best_lpf = lpf_hz
    best_match_eq: list[list[float]] = []
    best_eq_lsd = 999.0
    for lc in sorted(set(min(lpf_hz, c) for c in lpf_cands)):
        pre_eq = apply_rust_drum_dsp(best_stage1, sr, {"hpf_hz": hpf_hz, "lpf_hz": lc})
        meq = _solve_6band_match_eq(pre_eq, targ, sr, piece_key, hpf_hz, lc, max_eq_db=9.5, score_band_override=sb_use)
        post_c = apply_rust_drum_dsp(best_stage1, sr, {"hpf_hz": hpf_hz, "lpf_hz": lc, "match_eq": meq})
        p_c = profile_drum_audio(post_c, sr, piece_key, hit_ts, score_band_override=sb_use, dom_band_override=db_use)
        sc_c = score_drum_candidate(p_c, target_prof, piece_key)
        if sc_c["lsd_db"] < best_eq_lsd:
            best_eq_lsd = sc_c["lsd_db"]
            best_lpf = lc
            best_match_eq = meq
    lpf_hz = best_lpf
    match_eq = best_match_eq

    # Step 3: Solve exact M/S stereo width & mono_out
    post_eq = apply_rust_drum_dsp(best_stage1, sr, {"hpf_hz": hpf_hz, "lpf_hz": lpf_hz, "match_eq": match_eq})
    post_prof = profile_drum_audio(post_eq, sr, piece_key, hit_ts, score_band_override=sb_use, dom_band_override=db_use)

    if (piece_key == "01_kick" and target_prof["side_ratio"] < 0.03) or target_prof["lr_corr"] >= 0.985 or target_prof["side_ratio"] < 0.004:
        mono_out = True
        width = 0.0
    else:
        mono_out = False
        c_sr = max(1e-5, post_prof["side_ratio"])
        t_sr = max(0.0, target_prof["side_ratio"])
        c_s2m = c_sr / max(1e-5, 1.0 - c_sr)
        t_s2m = t_sr / max(1e-5, 1.0 - t_sr)
        if post_prof["side_ratio"] < 1e-4:
            width = 1.0
        else:
            width = round(float(np.clip(math.sqrt(t_s2m / c_s2m), 0.0, 1.35)), 3)

    dsp_cfg: dict[str, Any] = {
        "hpf_hz": round(hpf_hz, 1),
        "lpf_hz": round(lpf_hz, 1),
        "match_eq": match_eq,
        "hold_ms": best_hold,
        "decay_ms": best_decay,
        "open_decay_ms": best_open_decay,
        "room_wet": best_room,
        "room_rt60_s": best_rt60,
        "width": width,
        "mono_out": mono_out,
        "crest_match": True,
        "clip_ceil": 0.0,
    }

    # Step 4: Final Rust-identical DSP render + bleed-free hit-window RMS & automatic crest soft-clipper!
    final_audio = apply_rust_drum_dsp(best_stage1, sr, {**dsp_cfg, "room_wet": 0.0, "clip_ceil": 0.0})  # room already in best_stage1 if applied
    gain_ratio, clip_ceil, final_matched = solve_hit_window_gain_and_crest(final_audio, targ, hits_rel, sr=sr)
    dsp_cfg["clip_ceil"] = round(clip_ceil, 5)
    final_prof = profile_drum_audio(final_matched, sr, piece_key, hit_ts, score_band_override=sb_use, dom_band_override=db_use)
    metrics = score_drum_candidate(final_prof, target_prof, piece_key)

    return {
        "dsp": dsp_cfg,
        "gain_ratio": round(gain_ratio, 4),
        "clip_ceil": round(clip_ceil, 5),
        "body_gain_mult": 1.0,
        "metrics": metrics,
        "rendered_matched": final_matched,
    }


# =============================================================================
# 6. LIVE HOST SSD5 AUDITIONER & FULL SONG AUTOMATED MATCHER
# =============================================================================
def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 25.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _pick_ssd5_mic_preset(target_prof: dict[str, Any], piece_key: str) -> tuple[str, dict[str, Any]]:
    """Select universal SSD5 mic archetype purely from target decay & stereo acoustics."""
    if piece_key == "01_kick":
        if target_prof["t20_ms"] <= 135.0 or target_prof["centroid_hz"] < 300.0:
            return "vintage_dry", SSD5_MIC_PRESETS["vintage_dry"]
        return "balanced_close", SSD5_MIC_PRESETS["balanced_close"]
    if piece_key == "02_snare":
        if target_prof["t20_ms"] >= 155.0 or target_prof["side_ratio"] >= 0.08:
            return "natural_room", SSD5_MIC_PRESETS["natural_room"]
        if target_prof["t20_ms"] <= 95.0:
            return "vintage_dry", SSD5_MIC_PRESETS["vintage_dry"]
        return "balanced_close", SSD5_MIC_PRESETS["balanced_close"]
    if piece_key == "04_hh":
        return "balanced_close", SSD5_MIC_PRESETS["balanced_close"]
    return "balanced_close", SSD5_MIC_PRESETS["balanced_close"]


def _suggest_ssd5_tune(cand_prof: dict[str, Any], target_prof: dict[str, Any]) -> float:
    """Suggest SSD5 normalized tune (`0.5` = neutral, ~+-6 st across `0.0..1.0`) from dominant pitch delta."""
    st_delta = 12.0 * math.log2(max(35.0, target_prof["dom_hz"]) / max(35.0, cand_prof["dom_hz"]))
    # Clamp conservatively to +-3.5 st -> tune_norm in [0.22, 0.78]
    st_clamped = max(-3.5, min(3.5, st_delta * 0.55))
    return round(0.5 + (st_clamped / 12.0), 3)


def match_drums_for_handoff(
    handoff_dir: Path,
    midi_path: Path | None = None,
    *,
    sfz_dir: Path | None = None,
    ssd5_lib: Path | None = None,
    live_host: str | None = None,
    sr: int = RATE,
    win_s: float = 14.0,
    only_pieces: set[str] | None = None,
) -> dict[str, Any]:
    """
    100% general, song-agnostic automated drum kit/piece matcher & shaper.
    Auditions ALL installed SFZ studio kits offline across pitch & shaping sweeps, AND when
    `live_host` is supplied, also auditions live SSD5 tracks via `/api/native/render_clip`,
    objectively selecting the highest-scoring clean studio winner per piece!
    """
    t0_wall = time.perf_counter()
    handoff_dir = Path(handoff_dir).resolve()
    wet_dir = handoff_dir / "stems_wet"
    manifest_path = handoff_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    if midi_path is None:
        drum_midi_rel = None
        for tr in manifest.get("tracks", []):
            if str(tr.get("category", "")).lower() == "drum" and tr.get("midi"):
                drum_midi_rel = tr["midi"]
                break
        if drum_midi_rel:
            midi_path = handoff_dir / drum_midi_rel
        else:
            cands = list((handoff_dir / "midi").rglob("*drum*.mid"))
            if not cands:
                raise FileNotFoundError(f"No drum MIDI found in {handoff_dir}")
            midi_path = cands[0]
    midi_path = Path(midi_path).resolve()

    sfz_paths = discover_sfz_kits(sfz_dir)
    ssd5_kits = discover_ssd5_kits(ssd5_lib)
    sfz_kits = [OfflineSfzKit(p, sr=sr) for p in sfz_paths]

    # Check live host availability if requested (ONLY audition live host if loaded with THIS song!)
    live_status: dict[str, Any] | None = None
    live_drum_keys: set[str] = set()
    _manifest_slug = str(manifest.get("track_name") or "").strip().lower()
    if live_host:
        try:
            live_status = _http_json(f"{live_host.rstrip('/')}/api/native/status", timeout=5.0)
            _live_slug = str(live_status.get("slug") or "").strip().lower()
            if _manifest_slug and _live_slug == _manifest_slug:
                live_drum_keys = set(live_status.get("live_drums") or [])
        except Exception as exc:
            print(f"[DrumMatcher] WARN live host {live_host} unreachable ({exc}); running offline SFZ mode.", flush=True)
            live_host = None

    # Resolve canonical drum pieces (kick/snare/toms/hh/crash/ride) to ACTUAL numbered wet stem filenames
    # (e.g. `03_hh.wav` on songs without toms vs `04_hh.wav` on songs with toms!)
    wet_by_canonical: dict[str, tuple[str, Path]] = {}
    _tag_to_canon = (
        ("kick", "01_kick"),
        ("clap", "03_drum_clap"),
        ("rim", "04_drum_rimshot"),
        ("stick", "04_drum_rimshot"),
        ("snare", "02_snare"),
        ("tom", "03_toms"),
        ("hh", "04_hh"),
        ("hat", "04_hh"),
        ("ride", "05_ride"),
        ("crash", "05_crash"),
        ("cym", "05_crash"),
    )
    # Collect dedicated per-piece MIDIs from manifest.json (`piece_midis`, e.g. Voronoi-demuxed
    # `01_02_snare.mid`, `01_03_drum_clap.mid`, `01_04_drum_rimshot.mid`) AND fallback disk glob
    # so per-piece drum stems are NEVER silently dropped if the shared kit MIDI omits GM 37/39!
    piece_midi_by_key: dict[str, tuple[str, Path]] = {}
    for tr in manifest.get("tracks", []):
        if str(tr.get("category", "")).lower() == "drum":
            pm_map = tr.get("piece_midis") or {}
            if isinstance(pm_map, dict):
                for pmk, pm_rel in pm_map.items():
                    pmp = Path(str(pm_rel))
                    if not pmp.is_absolute():
                        pmp = handoff_dir / pmp
                    if pmp.is_file():
                        piece_midi_by_key[str(pmk)] = (str(pm_rel).replace("\\", "/"), pmp.resolve())
            for wrel in (tr.get("wet_stems") or []):
                wp = handoff_dir / wrel
                if wp.is_file():
                    wl = wp.stem.lower()
                    for tag, ckey in _tag_to_canon:
                        if tag in wl and ckey not in wet_by_canonical:
                            wet_by_canonical[ckey] = (wp.stem, wp)
    if wet_dir.is_dir():
        for wp in sorted(wet_dir.glob("*.wav")):
            wl = wp.stem.lower()
            for tag, ckey in _tag_to_canon:
                if tag in wl and ckey not in wet_by_canonical:
                    wet_by_canonical[ckey] = (wp.stem, wp)

    all_notes = parse_drum_midi_notes(midi_path)
    piece_reports: dict[str, Any] = {}
    winning_tracks: dict[str, Any] = {}
    top_sfz_votes: dict[str, int] = {}
    has_separate_ride = "05_ride" in wet_by_canonical
    has_separate_clap = "03_drum_clap" in wet_by_canonical
    has_separate_rim = "04_drum_rimshot" in wet_by_canonical

    for piece_key, base_gm_set in PIECE_GM_MAP.items():
        if piece_key in wet_by_canonical:
            actual_key, wet_wav = wet_by_canonical[piece_key]
        else:
            actual_key, wet_wav = piece_key, (wet_dir / f"{piece_key}.wav")
        if only_pieces is not None and (piece_key not in only_pieces) and (actual_key not in only_pieces):
            continue
        gm_set = set(base_gm_set)
        if piece_key == "02_snare":
            if has_separate_clap:
                gm_set.discard(39)
            if has_separate_rim:
                gm_set.discard(37)
        if piece_key == "05_crash" and (not has_separate_ride):
            gm_set |= {51, 53}
        if not wet_wav.is_file():
            continue
        # Prefer dedicated per-piece MIDI (`piece_midis[actual_key]` or `midi/tracks/*<actual_key>*.mid`)
        # before falling back to the shared multi-piece kit MIDI.
        _ded_midi_rel: str | None = None
        _ded_midi_p: Path | None = None
        if actual_key in piece_midi_by_key:
            _ded_midi_rel, _ded_midi_p = piece_midi_by_key[actual_key]
        elif piece_key in piece_midi_by_key:
            _ded_midi_rel, _ded_midi_p = piece_midi_by_key[piece_key]
        elif (handoff_dir / "midi" / "tracks").is_dir():
            _cand_pm = sorted((handoff_dir / "midi" / "tracks").glob(f"*{actual_key}*.mid"))
            if _cand_pm:
                _ded_midi_p = _cand_pm[0].resolve()
                try:
                    _ded_midi_rel = _ded_midi_p.relative_to(handoff_dir).as_posix()
                except ValueError:
                    _ded_midi_rel = str(_ded_midi_p)
        if _ded_midi_p is not None and _ded_midi_p.is_file():
            _ded_notes = parse_drum_midi_notes(_ded_midi_p)
            piece_notes = [n for n in _ded_notes if n["pitch"] in gm_set] or _ded_notes
        else:
            piece_notes = [n for n in all_notes if n["pitch"] in gm_set]
        if not piece_notes:
            continue

        target_full = load_stereo_sr(wet_wav, sr)
        edges = infer_drum_energy_edges(target_full, sr)
        sb_use = edges["score_band"]
        db_use = edges["dom_band"]
        hpf_phys = float(edges["hpf_hz"])
        lpf_phys = float(edges["lpf_hz"])
        seg_mr_s = min(6.0, max(3.5, win_s / 2.2))
        regimes = select_multi_regime_drum_windows(piece_notes, target_full, sr, seg_s=seg_mr_s, max_regimes=3)
        art_profiles = profile_drum_articulations(piece_notes, target_full, sr, piece_key)

        # Primary (densest_loudest) window preserved for backward-compatible telemetry reporting
        prim_reg = next((rg for rg in regimes if rg["label"] == "densest_loudest"), regimes[0])
        t_start, t_end = float(prim_reg["start_s"]), float(prim_reg["end_s"])
        pdef = PIECE_DEFAULTS[piece_key]

        # Build per-regime target slices + composite stitched multi-regime target for unified shaper fitting
        gap_s_mr = 0.35
        gap_n_mr = int(round(gap_s_mr * sr))
        reg_specs: list[dict[str, Any]] = []
        targ_parts: list[np.ndarray] = []
        hits_comp: list[tuple[float, bool]] = []
        cursor_s = 0.0
        for rg in regimes:
            r0 = float(rg["start_s"])
            r1 = float(rg["end_s"])
            ri0 = max(0, int(round(r0 * sr)))
            ri1 = min(len(target_full), max(ri0 + 256, int(round(r1 * sr))))
            t_seg = target_full[ri0:ri1]
            r_dur = len(t_seg) / float(sr)
            h_reg = [(float(n["start"]) - r0, int(n["pitch"]) in OPEN_DRUM_PITCHES) for n in piece_notes if r0 <= float(n["start"]) < r1]
            h_ts = [t for t, _ in h_reg]
            p_reg = profile_drum_audio(
                t_seg, sr, piece_key, h_ts, score_band_override=sb_use, dom_band_override=db_use,
            )
            reg_specs.append({
                "label": rg["label"],
                "start_s": r0,
                "end_s": r1,
                "n_samp": len(t_seg),
                "target_seg": t_seg,
                "hits_rel": h_reg,
                "hit_ts": h_ts,
                "target_prof": p_reg,
            })
            targ_parts.append(t_seg)
            targ_parts.append(np.zeros((gap_n_mr, 2), dtype=np.float64))
            for ht_rel, is_op in h_reg:
                hits_comp.append((cursor_s + ht_rel, is_op))
            cursor_s += r_dur + gap_s_mr

        target_comp = np.vstack(targ_parts) if targ_parts else target_full[: int(round(win_s * sr))]
        hit_ts_comp = [t for t, _ in hits_comp]
        target_prof = profile_drum_audio(
            target_comp, sr, piece_key, hit_ts_comp, score_band_override=sb_use, dom_band_override=db_use,
        )
        hits_rel = hits_comp

        def _stitch_regs(seg_list: list[np.ndarray]) -> np.ndarray:
            parts: list[np.ndarray] = []
            for seg, rs in zip(seg_list, reg_specs):
                need = rs["n_samp"]
                if len(seg) < need:
                    seg = np.vstack([seg, np.zeros((need - len(seg), 2), dtype=np.float64)])
                else:
                    seg = seg[:need]
                parts.append(seg)
                parts.append(np.zeros((gap_n_mr, 2), dtype=np.float64))
            return np.vstack(parts)

        def _score_multi_regime_shaped(
            raw_regs: list[np.ndarray],
            dsp_cfg: dict[str, Any],
            gain_ratio: float,
            comp_metrics: dict[str, Any],
        ) -> tuple[float, dict[str, Any]]:
            reg_scores: list[float] = []
            reg_details: list[dict[str, Any]] = []
            op_ref_list: list[float] = []
            op_cand_list: list[float] = []
            for raw_r, rs in zip(raw_regs, reg_specs):
                y_r = raw_r[: rs["n_samp"]].astype(np.float64, copy=True)
                if len(y_r) < rs["n_samp"]:
                    y_r = np.vstack([y_r, np.zeros((rs["n_samp"] - len(y_r), 2), dtype=np.float64)])
                if float(dsp_cfg.get("decay_ms", 0.0)) > 0.0 and rs["hits_rel"]:
                    y_r = apply_block_hit_decay(
                        y_r, sr, rs["hits_rel"],
                        float(dsp_cfg.get("hold_ms", 0.0)),
                        float(dsp_cfg.get("decay_ms", 0.0)),
                        open_decay_ms=float(dsp_cfg.get("open_decay_ms", 0.0)),
                    )
                y_r = apply_rust_drum_dsp(y_r, sr, {**dsp_cfg, "clip_ceil": 0.0})
                y_r = y_r * float(gain_ratio)
                cc = float(dsp_cfg.get("clip_ceil", 0.0) or 0.0)
                if cc > 1e-5:
                    y_r = cc * np.tanh(y_r / cc)
                pr_c = profile_drum_audio(
                    y_r, sr, piece_key, rs["hit_ts"], score_band_override=sb_use, dom_band_override=db_use,
                )
                mr_c = score_drum_candidate(pr_c, rs["target_prof"], piece_key)
                reg_scores.append(float(mr_c["score"]))
                reg_details.append({
                    "label": rs["label"],
                    "window_s": [rs["start_s"], rs["end_s"]],
                    "score": float(mr_c["score"]),
                    "lsd_db": float(mr_c["lsd_db"]),
                    "env_corr": float(mr_c["env_corr"]),
                    "t20_cand_ms": float(mr_c["t20_cand_ms"]),
                    "t20_target_ms": float(mr_c["t20_target_ms"]),
                })
                if piece_key == "04_hh":
                    op_ts_r = [t for t, is_op in (rs.get("hits_rel") or []) if is_op]
                    if op_ts_r:
                        pr_r_op = profile_drum_audio(
                            rs["target_seg"], sr, piece_key, op_ts_r,
                            score_band_override=sb_use, dom_band_override=db_use,
                        )
                        pr_c_op = profile_drum_audio(
                            y_r, sr, piece_key, op_ts_r,
                            score_band_override=sb_use, dom_band_override=db_use,
                        )
                        op_ref_list.append(float(pr_r_op.get("t20_ms", 0.0)))
                        op_cand_list.append(float(pr_c_op.get("t20_ms", 0.0)))
            # REDUCTION_OK: axis=contrasting_regime_windows | risk=weak_regime_dilution | preserved=paired_45pct_with_min_regime_score_and_all_regime_scores_stored
            mean_sc = float(np.mean(reg_scores)) if reg_scores else float(comp_metrics["score"])
            min_sc = float(np.min(reg_scores)) if reg_scores else float(comp_metrics["score"])
            comb_sc = round(0.55 * mean_sc + 0.45 * min_sc, 2)
            # Stage 6A Arm 2: On open-hat-heavy grooves (`open_frac >= 0.25` and `ref_op_t20 >= 120 ms`),
            # penalize short semi-open kits proportionally to `open_frac` so true sustained open-hat kits win cleanly!
            open_t20_pen = 0.0
            if piece_key == "04_hh" and op_ref_list:
                n_tot_hh_mr = sum(len(rs.get("hits_rel") or []) for rs in reg_specs)
                n_op_hh_mr = sum(sum(1 for _, is_op in (rs.get("hits_rel") or []) if is_op) for rs in reg_specs)
                open_frac_hh = float(n_op_hh_mr) / max(1.0, float(n_tot_hh_mr))
                # REDUCTION_OK: axis=open_hh_regime_t20_median | risk=single_regime_outlier | preserved=per_regime_open_t20_checked_before_penalty
                ref_op_m = float(np.median(op_ref_list))
                cand_op_m = float(np.median(op_cand_list))
                if open_frac_hh >= 0.25 and ref_op_m >= 120.0 and cand_op_m < ref_op_m * 0.68:
                    open_t20_pen = round(
                        min(12.0, open_frac_hh * 26.0 * math.log2(max(1.0, ref_op_m / max(20.0, cand_op_m)))),
                        2,
                    )
                    comb_sc = round(max(0.0, comb_sc - open_t20_pen), 2)
            out_m = dict(comp_metrics)
            out_m["score"] = comb_sc
            out_m["open_t20_penalty"] = open_t20_pen
            out_m["mean_regime_score"] = round(mean_sc, 2)
            out_m["min_regime_score"] = round(min_sc, 2)
            out_m["regime_scores"] = reg_details
            return comb_sc, out_m

        candidates: list[dict[str, Any]] = []

        # A) Audition ALL discovered clean SFZ studio kits using ZERO-MAGIC-NUMBER physics pitch solver
        #    (`dp = 12 * log2(f_ref / f_cand)` + local stencil) & physics energy-edge HPF/LPF!
        for kit in sfz_kits:
            probe_regs = [
                kit.render_notes_window(piece_notes, rs["start_s"], rs["end_s"], pitch_st=0.0)
                for rs in reg_specs
            ]
            probe_comp = _stitch_regs(probe_regs)
            if full_window_rms_stereo(probe_comp) < 1e-6:
                continue
            cand_edges = infer_drum_energy_edges(probe_comp, sr)
            pitch_cands = infer_physics_pitch_grid(cand_edges["dom_hz"], edges["dom_hz"], piece_key)
            pitch_ranks: list[tuple[float, float, list[np.ndarray], np.ndarray]] = []
            for pst in pitch_cands:
                if abs(pst) < 1e-6:
                    raw_regs, raw_comp = probe_regs, probe_comp
                else:
                    raw_regs = [
                        kit.render_notes_window(piece_notes, rs["start_s"], rs["end_s"], pitch_st=pst)
                        for rs in reg_specs
                    ]
                    raw_comp = _stitch_regs(raw_regs)
                if full_window_rms_stereo(raw_comp) < 1e-6:
                    continue
                pre_comp = apply_rust_drum_dsp(raw_comp, sr, {"hpf_hz": hpf_phys, "lpf_hz": lpf_phys})
                r_c = full_window_rms_stereo(pre_comp)
                g_q = (target_prof["rms"] / r_c) if r_c > 1e-7 else 1.0
                q_scores: list[float] = []
                for raw_r, rs in zip(raw_regs, reg_specs):
                    pre_r = apply_rust_drum_dsp(raw_r[: rs["n_samp"]], sr, {"hpf_hz": hpf_phys, "lpf_hz": lpf_phys}) * g_q
                    q_scores.append(
                        float(
                            score_drum_candidate(
                                profile_drum_audio(
                                    pre_r, sr, piece_key, rs["hit_ts"],
                                    score_band_override=sb_use, dom_band_override=db_use,
                                ),
                                rs["target_prof"],
                                piece_key,
                            )["score"]
                        )
                    )
                # REDUCTION_OK: axis=coarse_pitch_regime_scores | risk=regime_outlier | preserved=paired_45pct_with_min_regime_score
                sc_q = 0.55 * float(np.mean(q_scores)) + 0.45 * float(np.min(q_scores))
                pitch_ranks.append((sc_q, pst, raw_regs, raw_comp))
            pitch_ranks.sort(key=lambda z: -z[0])
            for _, pst, raw_regs, raw_comp in pitch_ranks[:2]:
                fit = fit_shaping_against_rendered_wav(
                    raw_comp,
                    target_comp,
                    piece_key,
                    sr=sr,
                    hits_rel=hits_comp,
                    base_hpf_hz=hpf_phys,
                    base_lpf_hz=lpf_phys,
                    target_prof=target_prof,
                )
                comb_sc, comb_metrics = _score_multi_regime_shaped(raw_regs, fit["dsp"], fit["gain_ratio"], fit["metrics"])
                try:
                    sfz_rel = kit.path.relative_to(WORKSPACE).as_posix()
                except ValueError:
                    sfz_rel = str(kit.path)
                dsp = fit["dsp"]
                recipe_entry = {
                    "engine": "sfz",
                    "sfz": sfz_rel,
                    "pitch_st": round(float(pst), 2),
                    "hpf_hz": dsp["hpf_hz"],
                    "lpf_hz": dsp["lpf_hz"],
                    "match_eq": dsp["match_eq"],
                    "hold_ms": dsp["hold_ms"],
                    "decay_ms": dsp["decay_ms"],
                    "open_decay_ms": dsp["open_decay_ms"],
                    "room_wet": dsp["room_wet"],
                    "room_rt60_s": dsp["room_rt60_s"],
                    "width": dsp["width"],
                    "vel_exp": 1.05,
                    "crest_match": True,
                    "clip_ceil": dsp.get("clip_ceil", 0.0),
                    "gain_mult": fit.get("body_gain_mult", 1.0),  # Hit-window RMS auto-cal + crest soft-clip!
                    "mono_out": dsp["mono_out"],
                }
                candidates.append({
                    "label": f"sfz:{kit.name}({pst:+.1f}st)",
                    "engine": "sfz",
                    "kit": sfz_rel,
                    "score": comb_sc,
                    "metrics": comb_metrics,
                    "recipe": recipe_entry,
                })

        # B) Optional Live-Host SSD5 / VST3 Audition via `/api/native/render_clip` across ALL contrasting regimes!
        # Guard: only treat live render as an SSD5 candidate when the piece actually belongs to SSD5
        # (never mislabel an SFZ hand-percussion track such as high-pitched congas on `03_toms` as SSD5!).
        is_hand_perc = piece_key == "03_toms" and (target_prof["dom_hz"] >= 175.0 or target_prof["centroid_hz"] >= 260.0)
        if live_host and piece_key in live_drum_keys and not is_hand_perc:
            with tempfile.TemporaryDirectory(prefix=f"drum_live_{piece_key}_") as td:
                try:
                    live_regs: list[np.ndarray] = []
                    live_ok = True
                    for ri, rs in enumerate(reg_specs):
                        clip_wav = Path(td) / f"{piece_key}_live_r{ri}.wav"
                        rr = _http_json(
                            f"{live_host.rstrip('/')}/api/native/render_clip",
                            {
                                "track_key": piece_key,
                                "midi_path": str(midi_path),
                                "t_start": rs["start_s"],
                                "t_end": rs["end_s"],
                                "out_wav": str(clip_wav),
                            },
                            timeout=30.0,
                        )
                        if rr.get("ok") and clip_wav.is_file():
                            arr_r = load_stereo_sr(clip_wav, sr)[: rs["n_samp"]]
                            if len(arr_r) < rs["n_samp"]:
                                arr_r = np.vstack([arr_r, np.zeros((rs["n_samp"] - len(arr_r), 2), dtype=np.float64)])
                            live_regs.append(arr_r)
                        else:
                            live_ok = False
                            break
                    if live_ok and len(live_regs) == len(reg_specs):
                        live_comp = _stitch_regs(live_regs)
                        live_raw_prof = profile_drum_audio(
                            live_comp, sr, piece_key, hit_ts_comp,
                            score_band_override=sb_use, dom_band_override=db_use,
                        )
                        live_raw_metrics = score_drum_candidate(live_raw_prof, target_prof, piece_key)
                        fit_live = fit_shaping_against_rendered_wav(
                            live_comp,
                            target_comp,
                            piece_key,
                            sr=sr,
                            hits_rel=hits_comp,
                            base_hpf_hz=hpf_phys,
                            base_lpf_hz=lpf_phys,
                            allow_room_reverb=False,  # SSD5 already has authentic room mics!
                            target_prof=target_prof,
                        )
                        live_comb_sc, live_comb_metrics = _score_multi_regime_shaped(
                            live_regs, fit_live["dsp"], fit_live["gain_ratio"], fit_live["metrics"]
                        )
                        mic_name, mic_preset = _pick_ssd5_mic_preset(target_prof, piece_key)
                        ssd5_kit_path = ssd5_kits[0]["path"] if ssd5_kits else ""
                        ssd5_instrs = (
                            ssd5_kits[0]["by_piece"].get(piece_key) or pdef["ssd5_default_instrs"]
                            if ssd5_kits
                            else pdef["ssd5_default_instrs"]
                        )
                        # On vintage_dry snares, drop rock layer 12 (`Snare 01a`) if primary acoustic snare `[1]` exists
                        if piece_key == "02_snare" and mic_name == "vintage_dry" and len(ssd5_instrs) > 1:
                            ssd5_instrs = [ssd5_instrs[0]]
                        tune_sugg = _suggest_ssd5_tune(live_raw_prof, target_prof)
                        dsp = fit_live["dsp"]
                        ssd5_entry: dict[str, Any] = {
                            "engine": "ssd5",
                            "ssd5_instruments": ssd5_instrs,
                            "ssd5_room_scale": mic_preset["ssd5_room_scale"],
                            "ssd5_mic_scales": mic_preset["ssd5_mic_scales"],
                            "ssd5_master_vol": 0.85,
                            "hpf_hz": dsp["hpf_hz"],
                            "lpf_hz": dsp["lpf_hz"],
                            "match_eq": dsp["match_eq"],
                            "hold_ms": dsp["hold_ms"],
                            "decay_ms": dsp["decay_ms"],
                            "open_decay_ms": dsp["open_decay_ms"],
                            "room_wet": 0.0,
                            "width": dsp["width"],
                            "crest_match": True,
                            "clip_ceil": dsp.get("clip_ceil", 0.0),
                            "gain_mult": fit_live.get("body_gain_mult", 1.0),
                            "mono_out": dsp["mono_out"],
                        }
                        if ssd5_kit_path:
                            ssd5_entry["ssd5_kit"] = ssd5_kit_path
                        if abs(tune_sugg - 0.5) >= 0.03:
                            ssd5_entry["ssd5_tune"] = tune_sugg
                        candidates.append({
                            "label": f"ssd5:live({mic_name})",
                            "engine": "ssd5",
                            "kit": ssd5_kit_path,
                            "score": live_comb_sc,
                            "raw_score": live_raw_metrics["score"],
                            "metrics": live_comb_metrics,
                            "recipe": ssd5_entry,
                        })
                except Exception as exc:
                    print(f"[DrumMatcher] WARN live RenderClip failed on {piece_key}: {exc}", flush=True)

        candidates.sort(key=lambda c: -c["score"])
        if not candidates:
            continue
        winner = candidates[0]
        try:
            _rel_wet = wet_wav.relative_to(handoff_dir).as_posix()
        except ValueError:
            _rel_wet = f"stems_wet/{wet_wav.name}"
        winner_rec = dict(winner["recipe"])
        winner_rec["ref_wet"] = _rel_wet
        if _ded_midi_rel:
            winner_rec["midi"] = _ded_midi_rel
        if art_profiles.get("articulations"):
            winner_rec["articulation_profiles"] = art_profiles
        winning_tracks[actual_key] = winner_rec
        if winner["engine"] == "sfz":
            top_sfz_votes[winner["kit"]] = top_sfz_votes.get(winner["kit"], 0) + 1

        piece_reports[actual_key] = {
            "window_s": [t_start, t_end],
            "regime_windows": regimes,
            "n_hits_window": len(hits_rel),
            "articulation_profiles": art_profiles,
            "target_profile": {
                "rms_db": round(20.0 * math.log10(max(1e-9, target_prof["rms"])), 2),
                "centroid_hz": round(target_prof["centroid_hz"], 1),
                "dom_hz": round(target_prof["dom_hz"], 1),
                "t20_ms": round(target_prof["t20_ms"], 1),
                "t30_ms": round(target_prof["t30_ms"], 1),
                "pocket_db": round(target_prof["pocket_db"], 2),
                "lr_corr": round(target_prof["lr_corr"], 3),
                "side_ratio": round(target_prof["side_ratio"], 4),
            },
            "winner": {
                "label": winner["label"],
                "engine": winner["engine"],
                "score": winner["score"],
                "metrics": winner["metrics"],
                "recipe": winner["recipe"],
                "articulation_profiles": art_profiles,
            },
            "leaderboard": [
                {
                    "label": c["label"],
                    "engine": c["engine"],
                    "score": c["score"],
                    "mean_regime_score": c["metrics"].get("mean_regime_score", c["score"]),
                    "min_regime_score": c["metrics"].get("min_regime_score", c["score"]),
                    "lsd_db": c["metrics"]["lsd_db"],
                    "t20_ms": c["metrics"]["t20_cand_ms"],
                }
                for c in candidates[:6]
            ],
        }

    # Determine top-level default SFZ & SSD5 paths for backwards-compatible recipe schema
    default_sfz = (
        max(top_sfz_votes.items(), key=lambda kv: kv[1])[0]
        if top_sfz_votes
        else (sfz_paths[0].relative_to(WORKSPACE).as_posix() if sfz_paths else "")
    )
    has_ssd5 = any(v.get("engine") == "ssd5" for v in winning_tracks.values())
    has_sfz = any(v.get("engine") == "sfz" for v in winning_tracks.values())
    mode = "ssd5_sfz_hybrid" if (has_ssd5 and has_sfz) else ("ssd5" if has_ssd5 else "sfz")

    try:
        midi_rel = midi_path.relative_to(handoff_dir).as_posix()
    except ValueError:
        midi_rel = str(midi_path)

    drums_block: dict[str, Any] = {
        "mode": mode,
        "midi": midi_rel,
        "sfz": default_sfz,
        "tracks": winning_tracks,
    }
    if ssd5_kits:
        drums_block["ssd5_kit"] = ssd5_kits[0]["path"]
        if DEFAULT_SSD5_MOP.is_file():
            drums_block["ssd5_mop"] = str(DEFAULT_SSD5_MOP)

    return {
        "handoff_dir": str(handoff_dir),
        "midi_path": str(midi_path),
        "discovered_sfz_kits": [p.name for p in sfz_paths],
        "discovered_ssd5_kits": [k["name"] for k in ssd5_kits],
        "live_host_used": live_host,
        "drums_recipe": drums_block,
        "pieces": piece_reports,
        "elapsed_s": round(time.perf_counter() - t0_wall, 2),
    }


def update_song_recipe_drums(recipe_path: Path, drums_block: dict[str, Any]) -> dict[str, Any]:
    """
    Cleanly write the winning `drums` block into `recipe_path`, preserving all existing
    melodic tracks (`tracks`, `audio_passthrough`, `anti_soupiness`, etc.) 100% untouched!
    """
    recipe_path = Path(recipe_path).resolve()
    recipe = json.loads(recipe_path.read_text(encoding="utf-8")) if recipe_path.is_file() else {}
    old_drums = recipe.get("drums") if isinstance(recipe.get("drums"), dict) else {}
    merged_drums = dict(old_drums)
    merged_drums.update(drums_block)
    recipe["drums"] = merged_drums
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = recipe_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    tmp.replace(recipe_path)
    return recipe


def render_sfz_piece_full(
    midi_path: Path,
    piece_key: str,
    track_cfg: dict[str, Any],
    default_sfz: str,
    n_samples: int,
    sr: int = RATE,
    ref_wav: Path | None = None,
) -> np.ndarray:
    """Offline full-song SFZ piece renderer (used by `render_handoff.py` for clean studio SFZ drums!).
    When `ref_wav` is supplied and `crest_match` is enabled (default True), solves bleed-free active
    hit-window gain + `clip_ceil` tape soft-clipper identically to Rust `audio_engine.rs`!
    """
    sfz_rel = track_cfg.get("sfz") or default_sfz
    p_raw = Path(sfz_rel)
    if p_raw.is_file():
        sfz_abs = p_raw
    elif (WORKSPACE / sfz_rel).is_file():
        sfz_abs = WORKSPACE / sfz_rel
    else:
        sfz_abs = REPO / sfz_rel
    kit = OfflineSfzKit(sfz_abs, sr=sr)
    gm_set = PIECE_GM_MAP.get(piece_key)
    notes = parse_drum_midi_notes(midi_path, gm_filter=gm_set)
    dur_s = n_samples / float(sr)
    raw = kit.render_notes_window(
        notes,
        0.0,
        dur_s,
        pitch_st=float(track_cfg.get("pitch_st", 0.0)),
        vel_exp=float(track_cfg.get("vel_exp", 1.05)),
        hold_ms=float(track_cfg.get("hold_ms", 0.0)),
        decay_ms=float(track_cfg.get("decay_ms", 0.0)),
        open_decay_ms=float(track_cfg.get("open_decay_ms", 0.0)),
    )
    use_crest = bool(track_cfg.get("crest_match", True))
    if ref_wav is not None and Path(ref_wav).is_file() and use_crest:
        # Apply EQ/filter/reverb/width first (WITHOUT clip_ceil), then solve hit-window gain + clip_ceil!
        proc_lin = apply_rust_drum_dsp(raw, sr, {**track_cfg, "clip_ceil": 0.0})
        if len(proc_lin) < n_samples:
            proc_lin = np.vstack([proc_lin, np.zeros((n_samples - len(proc_lin), 2), dtype=np.float64)])
        proc_lin = proc_lin[:n_samples]
        ref_arr = load_stereo_sr(Path(ref_wav), target_sr=sr)
        if len(ref_arr) < n_samples:
            ref_arr = np.vstack([ref_arr, np.zeros((n_samples - len(ref_arr), 2), dtype=np.float64)])
        ref_arr = ref_arr[:n_samples]
        _g, solved_ceil, proc = solve_hit_window_gain_and_crest(proc_lin, ref_arr, notes, sr=sr)
        if solved_ceil > 1e-4:
            track_cfg["clip_ceil"] = round(solved_ceil, 5)
            track_cfg["crest_match"] = True
        return proc[:n_samples]
    proc = apply_rust_drum_dsp(raw, sr, track_cfg)
    if len(proc) < n_samples:
        proc = np.vstack([proc, np.zeros((n_samples - len(proc), 2), dtype=np.float64)])
    return proc[:n_samples]


# =============================================================================
# 7. CLI ENTRYPOINT
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Universal song-agnostic clean studio drum kit matcher & shaper")
    ap.add_argument("--handoff", required=True, help="Path to any soul-midi-pipeline handoff directory")
    ap.add_argument("--midi", default=None, help="Optional explicit drum MIDI path")
    ap.add_argument("--recipe", default=None, help="Target song recipe JSON to update (preserves melodic tracks!)")
    ap.add_argument("--no-write-recipe", action="store_true", help="Dry-run: print scores & fitted params without writing recipe JSON")
    ap.add_argument("--live-host", default=None, help="Optional running stem-desk-host URL (e.g. http://127.0.0.1:8766) for live SSD5 auditioning")
    ap.add_argument("--sfz-dir", default=None, help="Optional directory containing clean studio .sfz kits")
    ap.add_argument("--ssd5-lib", default=None, help="Optional SSD5Library directory")
    ap.add_argument("--win-s", type=float, default=14.0, help="Active analysis window length in seconds (default 14.0)")
    ap.add_argument("--report-out", default=None, help="Optional JSON path to save full match report")
    args = ap.parse_args()

    res = match_drums_for_handoff(
        Path(args.handoff),
        Path(args.midi) if args.midi else None,
        sfz_dir=Path(args.sfz_dir) if args.sfz_dir else None,
        ssd5_lib=Path(args.ssd5_lib) if args.ssd5_lib else None,
        live_host=args.live_host,
        win_s=args.win_s,
    )

    print(f"=== drum_matcher_pro.py ({res['elapsed_s']:.2f}s) ===", flush=True)
    print(f"  SFZ kits : {res['discovered_sfz_kits']}", flush=True)
    print(f"  SSD5 kits: {res['discovered_ssd5_kits']} | live_host={res['live_host_used']}", flush=True)
    for pk, pr in res["pieces"].items():
        w = pr["winner"]
        m = w["metrics"]
        rec = w["recipe"]
        print(
            f"  {pk:9s} [win {pr['window_s'][0]:.1f}-{pr['window_s'][1]:.1f}s, {pr['n_hits_window']:3d} hits] "
            f"-> WINNER {w['label']:32s} | score={w['score']:5.1f} | lsd={m['lsd_db']:4.2f}dB | "
            f"T20={m['t20_cand_ms']:5.1f}/{m['t20_target_ms']:5.1f}ms | env_r={m['env_corr']:.3f} | "
            f"decay={rec.get('decay_ms',0):.0f}ms | match_eq={len(rec.get('match_eq',[]))}b | width={rec.get('width',1.0):.2f}",
            flush=True,
        )
        top3 = ", ".join(f"{c['label']}={c['score']:.1f}" for c in pr["leaderboard"][:3])
        print(f"             top3: {top3}", flush=True)

    if args.report_out:
        rp = Path(args.report_out).expanduser().resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved report -> {rp}", flush=True)

    if args.recipe and not args.no_write_recipe:
        update_song_recipe_drums(Path(args.recipe), res["drums_recipe"])
        print(f"Updated recipe drums block (melodic tracks untouched) -> {Path(args.recipe).resolve()}", flush=True)
    elif args.no_write_recipe:
        print("(Dry-run --no-write-recipe: recipe JSON not modified)", flush=True)


if __name__ == "__main__":
    main()
