#!/usr/bin/env python3
"""Universal Zero-Config Stage 4a+4b: Auto BPM/Key, Adaptive Drums, Mono/Poly MIDI + Hygiene, Wiener FX IRs & Blueprint.

Reads `output/<track>/deep_split/stage2_3_manifest.json` and works completely zero-config on ANY song:
  1. Auto-detects BPM (with R&B/soul octave-fold prior 68-145 BPM; `--bpm` override supported).
  2. Auto-detects Key & Mode via weighted Krumhansl-Schmuckler chroma correlation (`--key` override supported;
     used for reporting & diagnostics only — never deletes chromatic passing tones or modulations).
  3. Transcribes ONLY the active drum pieces discovered in Stage 1-3 using adaptive per-stem thresholds,
     cross-stem bleed suppression, silhouette-gated sub-clustering (rimshot, 3 toms, open/closed hi-hat),
     de-flamming, and real song-native one-shot extraction (`drum_oneshots/gm*.wav`).
  4. Auto-routes every pitched stem to Monophonic Viterbi DP + +-2st Pitch Bends (bass, leads, lead vocal) OR
     Polyphonic Basic Pitch ONNX (guitars, keys, bells, mallets, brass, pads, backing harmonies) with CQT fallback,
     followed by built-in V6.2 hygiene (re-trigger merge, overtone ghost removal, chord onset alignment,
     bass octave-spike cleanup, automatic onset-lag correction, and silent-section phantom gating).
  5. Measures exact Dry->Wet FX (4-band EQ, crest factor, wet mix %, pre-delay, BPM-snapped delay taps,
     Schroeder RT60, DAW fader vs lead vocal) + exports 2.5s Wiener-deconvolved IRs (`fx_irs/*_ir.wav`).
  6. Exports full multi-track + DAW-ready MIDIs (`*_daw_ready.mid`), per-track MIDIs (`tracks/*.mid`),
     dry MIDI verification mix, objective per-track QA metrics, sequential A/B MP3s, auto-section ensemble MP3s,
     `DAW_FX_GUIDE.md`, and `v6_midi_and_fx_report.json`.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from pipeline_utils import INPUT_DIR, OUTPUT_DIR, ensure_ffmpeg_on_path, write_daw_ready_midi

warnings.filterwarnings("ignore")

_PYIN_POOL_LOCK = threading.Lock()

SR = 44100
FFMPEG = ensure_ffmpeg_on_path()

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
NAME_TO_PC = {
    "c": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3, "e": 4, "f": 5,
    "f#": 6, "gb": 6, "g": 7, "g#": 8, "ab": 8, "a": 9, "a#": 10, "bb": 10, "b": 11,
}
# Krumhansl-Schmuckler major & natural minor key profiles
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
MAJOR_INTERVALS = [0, 2, 4, 5, 7, 9, 11]
MINOR_INTERVALS = [0, 2, 3, 5, 7, 8, 10]


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1).astype(np.float32) if x.ndim == 2 else x.astype(np.float32)


def rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


def active_rms_db(x: np.ndarray, sr: int = SR, hop_s: float = 0.05) -> float:
    m = to_mono(x)
    hop = max(1, int(hop_s * sr))
    n = len(m) // hop
    if n == 0:
        return rms_db(m)
    frm = np.sqrt(np.mean(m[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    p99 = float(np.percentile(frm, 99))
    mask = frm > max(10.0 ** (-48.0 / 20.0), p99 * 0.18)
    if not np.any(mask):
        return rms_db(m)
    return float(20.0 * np.log10(np.sqrt(np.mean(frm[mask] ** 2)) + 1e-12))


def find_loudest_window(mono: np.ndarray, dur_s: float, sr: int = SR) -> float:
    win = int(round(dur_s * sr))
    if len(mono) <= win:
        return 0.0
    step = max(1, int(0.5 * sr))
    best_i, best_e = 0, -1.0
    for s in range(0, len(mono) - win, step):
        e = float(np.mean(mono[s : s + win].astype(np.float64) ** 2))
        if e > best_e:
            best_e, best_i = e, s
    return round(best_i / sr, 2)


def snap_to_bpm_grid(ms: float, bpm: float) -> Tuple[str, float]:
    beat_ms = 60000.0 / max(30.0, bpm)
    grid = [
        ("1/32", beat_ms / 8.0),
        ("1/16", beat_ms / 4.0),
        ("1/16T", beat_ms / 6.0),
        ("1/16D", beat_ms * 3.0 / 8.0),
        ("1/8", beat_ms / 2.0),
        ("1/8T", beat_ms / 3.0),
        ("1/8D (dotted 8th)", beat_ms * 3.0 / 4.0),
        ("1/4 (quarter)", beat_ms),
        ("1/4D (dotted 1/4)", beat_ms * 1.5),
        ("1/2 (half)", beat_ms * 2.0),
    ]
    best_name, best_val = min(grid, key=lambda kv: abs(kv[1] - ms))
    err_pct = abs(best_val - ms) / (best_val + 1e-9) * 100.0
    if err_pct <= 14.0:
        return f"{best_name} ({best_val:.0f} ms)", round(best_val, 1)
    return f"Free / Slap ({ms:.0f} ms)", round(ms, 1)


def set_pitch_bend_range_rpn(inst: pretty_midi.Instrument, semitones: int = 2, t: float = 0.0) -> None:
    inst.control_changes.extend([
        pretty_midi.ControlChange(101, 0, t),
        pretty_midi.ControlChange(100, 0, t),
        pretty_midi.ControlChange(6, int(semitones), t),
        pretty_midi.ControlChange(38, 0, t),
        pretty_midi.ControlChange(101, 127, t + 0.001),
        pretty_midi.ControlChange(100, 127, t + 0.001),
    ])


def save_single_track_midi(inst: pretty_midi.Instrument, out_path: Path, bpm: float) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pm.instruments.append(inst)
    pm.write(str(out_path))


# ==============================================================================
# 1. AUTOMATIC BPM & KEY DETECTION (WITH OPTIONAL CLI OVERRIDE)
# ==============================================================================
def _load_rhythmic_mix(stems_dir: Path, orig_wav: Path) -> np.ndarray:
    """Load drums + bass rhythmic mix from stems_dir (base or numbered stems), falling back to orig_wav."""
    mix: Optional[np.ndarray] = None
    base_candidates = [stems_dir / "drums.wav", stems_dir / "bass.wav"]
    found_base = [p for p in base_candidates if p.exists()]
    if found_base:
        cand_paths = found_base
    elif stems_dir.exists():
        cand_paths = sorted(
            p for p in stems_dir.glob("*.wav")
            if any(tok in p.stem.lower() for tok in ("kick", "snare", "hh", "hihat", "bass", "drums"))
        )
    else:
        cand_paths = []

    for p in cand_paths:
        a = to_mono(sf.read(str(p), dtype="float32", always_2d=True)[0])
        if rms_db(a) > -50.0:
            mix = a if mix is None else (mix[: min(len(mix), len(a))] + a[: min(len(mix), len(a))])
    if mix is None:
        mix = to_mono(sf.read(str(orig_wav), dtype="float32", always_2d=True)[0])
    return mix


def detect_bpm(stems_dir: Path, orig_wav: Path, override_bpm: Optional[float] = None) -> Tuple[float, str]:
    if override_bpm is not None and override_bpm > 20.0:
        return round(float(override_bpm), 2), "cli_override"

    # Prefer drums + bass (tightest rhythmic signal), fall back to full mix
    mix = _load_rhythmic_mix(stems_dir, orig_wav)

    # Downsample to 22050 Hz for fast, reliable tempo estimation
    y22 = librosa.resample(mix, orig_sr=SR, target_sr=22050)
    oenv = librosa.onset.onset_strength(y=y22, sr=22050, hop_length=512)
    tempos = librosa.feature.tempo(onset_envelope=oenv, sr=22050, hop_length=512, aggregate=None)
    raw_bpm = float(np.median(tempos)) if len(tempos) > 0 else 100.0

    # Octave-fold into practical musical range [68, 145] BPM (eliminates half/double-time errors)
    bpm = raw_bpm
    while bpm < 68.0:
        bpm *= 2.0
    while bpm > 145.0:
        bpm *= 0.5

    # Snap within 0.20 BPM of integer or 0.5 BPM (most produced tracks are integer BPM)
    nearest_int = round(bpm)
    if abs(bpm - nearest_int) <= 0.22:
        bpm = float(nearest_int)
    else:
        nearest_half = round(bpm * 2.0) / 2.0
        if abs(bpm - nearest_half) <= 0.14:
            bpm = float(nearest_half)
    return round(bpm, 2), f"auto_detected (raw={raw_bpm:.2f})"


def detect_tempo_map(
    stems_dir: Path, orig_wav: Path, base_bpm: float, win_s: float = 4.0
) -> Dict[str, Any]:
    """Compute full-song local tempo curve in 4 s active windows to expose live drift / tempo changes."""
    mix = _load_rhythmic_mix(stems_dir, orig_wav)
    dur_s = len(mix) / float(SR)
    sr_t = 22050
    hop = 512
    y22 = librosa.resample(mix, orig_sr=SR, target_sr=sr_t)
    oenv = librosa.onset.onset_strength(y=y22, sr=sr_t, hop_length=hop)
    rms_f = librosa.feature.rms(y=y22, frame_length=1024, hop_length=hop)[0]
    tempos_raw = librosa.feature.tempo(onset_envelope=oenv, sr=sr_t, hop_length=hop, aggregate=None)

    n_f = min(len(tempos_raw), len(rms_f), len(oenv))
    base_b = float(base_bpm) if base_bpm and base_bpm > 20.0 else 100.0
    if n_f < 4:
        return {
            "base_bpm": round(base_b, 2),
            "tempo_curve_bpm": [[0.0, round(base_b, 2)]],
            "bpm_min": round(base_b, 2),
            "bpm_max": round(base_b, 2),
            "bpm_std": 0.0,
            "bpm_median": round(base_b, 2),
            "bpm_iqr": 0.0,
            "bpm_p10_p90_span": 0.0,
            "is_variable_tempo": False,
            "window_s": float(win_s),
            "active_windows": 1,
        }

    # Octave-fold each frame's local tempo to the nearest octave of base_bpm
    folded = np.empty(n_f, dtype=np.float64)
    for i in range(n_f):
        tv = float(tempos_raw[i])
        if tv <= 10.0 or not np.isfinite(tv):
            folded[i] = base_b
            continue
        cands = (tv * 0.25, tv * 0.5, tv, tv * 2.0, tv * 4.0)
        valid = [c for c in cands if 25.0 <= c <= 260.0]
        folded[i] = min(valid, key=lambda c: abs(c - base_b)) if valid else base_b

    rms_db_f = 20.0 * np.log10(rms_f[:n_f].astype(np.float64) + 1e-12)
    p95_db = float(np.percentile(rms_db_f, 95))
    act_mask = rms_db_f > max(-52.0, p95_db - 24.0)

    tempo_curve_bpm: List[List[float]] = []
    t0 = 0.0
    while t0 < dur_s - 0.5:
        t1 = min(dur_s, t0 + win_s)
        f0 = max(0, int(round(t0 * sr_t / hop)))
        f1 = min(n_f, max(f0 + 1, int(round(t1 * sr_t / hop))))
        win_act = act_mask[f0:f1]
        if int(np.sum(win_act)) >= max(2, int(0.15 * (f1 - f0))):
            loc_bpm = round(float(np.median(folded[f0:f1][win_act])), 2)
            tempo_curve_bpm.append([round(t0, 2), loc_bpm])
        t0 += win_s

    if not tempo_curve_bpm:
        tempo_curve_bpm = [[0.0, round(base_b, 2)]]

    bpms = np.array([pt[1] for pt in tempo_curve_bpm], dtype=np.float64)
    bpm_min = round(float(np.min(bpms)), 2)
    bpm_max = round(float(np.max(bpms)), 2)
    bpm_std = round(float(np.std(bpms)), 2)
    bpm_med = round(float(np.median(bpms)), 2)
    bpm_iqr = round(float(np.percentile(bpms, 75) - np.percentile(bpms, 25)), 2)
    p10_p90 = round(float(np.percentile(bpms, 90) - np.percentile(bpms, 10)), 2)
    # Require sustained spread across >= 20% of active windows (prevents 1-2 breakdown subdivision blips from false-flagging)
    is_var = bool(p10_p90 >= 3.5 or (bpm_iqr >= 2.0 and bpm_std >= 1.5))

    return {
        "base_bpm": round(base_b, 2),
        "tempo_curve_bpm": tempo_curve_bpm,
        "bpm_min": bpm_min,
        "bpm_max": bpm_max,
        "bpm_std": bpm_std,
        "bpm_median": bpm_med,
        "bpm_iqr": bpm_iqr,
        "bpm_p10_p90_span": p10_p90,
        "is_variable_tempo": is_var,
        "window_s": float(win_s),
        "active_windows": len(tempo_curve_bpm),
    }


def parse_key_override(key_str: str) -> Tuple[str, set[int]]:
    parts = key_str.strip().split()
    root_s = parts[0].lower()
    mode_s = parts[1].lower() if len(parts) > 1 else "minor"
    pc = NAME_TO_PC.get(root_s, 0)
    is_minor = mode_s.startswith("min") or mode_s == "m"
    intervals = MINOR_INTERVALS if is_minor else MAJOR_INTERVALS
    pcs = {(pc + iv) % 12 for iv in intervals}
    canon = f"{NOTE_NAMES[pc]} {'minor' if is_minor else 'major'}"
    return canon, pcs


def _score_chroma_ks(chroma_vec: np.ndarray) -> Tuple[str, int, bool, float]:
    """Score a 12-bin chroma vector against all 24 Krumhansl-Schmuckler major/minor profiles."""
    if float(np.std(chroma_vec)) < 1e-12:
        return "C minor", 0, True, 0.0
    best_score = -9.0
    best_pc = 0
    best_is_minor = True
    for pc in range(12):
        maj_prof = np.roll(KS_MAJOR, pc)
        min_prof = np.roll(KS_MINOR, pc)
        s_maj = float(np.corrcoef(chroma_vec, maj_prof)[0, 1])
        s_min = float(np.corrcoef(chroma_vec, min_prof)[0, 1])
        if s_maj > best_score:
            best_score, best_pc, best_is_minor = s_maj, pc, False
        if s_min > best_score:
            best_score, best_pc, best_is_minor = s_min, pc, True
    key_name = f"{NOTE_NAMES[best_pc]} {'minor' if best_is_minor else 'major'}"
    return key_name, best_pc, best_is_minor, best_score


def _resolve_melodic_record_path(
    rec: Dict[str, Any], dry_dir: Path, wet_dir: Optional[Path] = None
) -> Optional[Path]:
    """Resolve wet (preferred) or dry audio path from either Stage 2/3 or handoff manifest records."""
    wet_file = rec.get("wet_file")
    dry_file = rec.get("dry_file")
    if wet_dir is not None and wet_file and (wet_dir / wet_file).exists():
        return wet_dir / wet_file
    if dry_file and (dry_dir / dry_file).exists():
        return dry_dir / dry_file
    # Support handoff manifest.json track records (wet_stems / dry_stems lists)
    for key, base_d in (("wet_stems", wet_dir), ("dry_stems", dry_dir)):
        items = rec.get(key) or []
        if items:
            raw_p = Path(items[0])
            cands = [raw_p]
            if base_d is not None:
                cands.extend([base_d / raw_p.name, base_d.parent / raw_p])
            for c in cands:
                if c.exists():
                    return c
    return None


def detect_key(
    dry_dir: Path,
    melodic_records: List[Dict[str, Any]],
    orig_wav: Path,
    override_key: Optional[str] = None,
    wet_dir: Optional[Path] = None,
) -> Tuple[str, set[int], float]:
    if override_key:
        kname, pcs = parse_key_override(override_key)
        return kname, pcs, 1.0

    chroma_acc = np.zeros(12, dtype=np.float64)
    used = 0
    for rec in melodic_records:
        # Prefer wet stem for global key estimation so sustained chorused chords are never underrepresented
        p = _resolve_melodic_record_path(rec, dry_dir, wet_dir=wet_dir)
        if p is None or not p.exists():
            continue
        m = to_mono(sf.read(str(p), dtype="float32", always_2d=True)[0])
        if active_rms_db(m) < -50.0:
            continue
        w = 2.0 if rec.get("parent") == "bass" else 1.0
        y22 = librosa.resample(m, orig_sr=SR, target_sr=22050)
        C = librosa.feature.chroma_cqt(y=y22, sr=22050, hop_length=1024)
        e = np.sum(C, axis=0)
        act = e > float(np.percentile(e, 75)) * 0.25
        if np.any(act):
            v = np.mean(C[:, act], axis=1)
            v = v / (np.linalg.norm(v) + 1e-12)
            chroma_acc += w * v
            used += 1

    if used == 0:
        y22 = librosa.resample(to_mono(sf.read(str(orig_wav), dtype="float32", always_2d=True)[0]), orig_sr=SR, target_sr=22050)
        chroma_acc = np.mean(librosa.feature.chroma_cqt(y=y22, sr=22050, hop_length=1024), axis=1)

    key_name, best_pc, best_is_minor, best_score = _score_chroma_ks(chroma_acc)
    intervals = MINOR_INTERVALS if best_is_minor else MAJOR_INTERVALS
    pcs = {(best_pc + iv) % 12 for iv in intervals}
    return key_name, pcs, round(best_score, 3)


def detect_key_sections(
    dry_dir: Path,
    melodic_records: List[Dict[str, Any]],
    orig_wav: Path,
    wet_dir: Optional[Path] = None,
    win_s: float = 12.0,
    hop_s: float = 4.0,
) -> List[Dict[str, Any]]:
    """Compute a sliding-window (12 s window, 4 s hop) local tonal/key timeline with adjacent coalescing."""
    sr_c = 22050
    hop_c = 1024
    chroma_parts: List[Tuple[float, np.ndarray]] = []
    max_t_frames = 0

    for rec in melodic_records:
        p = _resolve_melodic_record_path(rec, dry_dir, wet_dir=wet_dir)
        if p is None or not p.exists():
            continue
        m = to_mono(sf.read(str(p), dtype="float32", always_2d=True)[0])
        if active_rms_db(m) < -50.0:
            continue
        is_bass = (
            str(rec.get("parent", "")).lower() == "bass"
            or "bass" in str(rec.get("slug", "")).lower()
            or "bass" in str(rec.get("id", "")).lower()
        )
        w = 2.0 if is_bass else 1.0
        y22 = librosa.resample(m, orig_sr=SR, target_sr=sr_c)
        C = librosa.feature.chroma_cqt(y=y22, sr=sr_c, hop_length=hop_c).astype(np.float64)
        e = np.sum(C, axis=0)
        if float(np.max(e)) <= 1e-9:
            continue
        act = e > float(np.percentile(e, 75)) * 0.25
        norms = np.linalg.norm(C, axis=0)
        scale = float(np.median(norms[act])) if np.any(act) else (float(np.mean(norms)) + 1e-12)
        if scale <= 1e-12:
            continue
        # Preserve silence gating per frame while normalizing active stem weight cleanly
        C_scaled = C / scale
        C_scaled[:, ~act] *= 0.15
        chroma_parts.append((w, C_scaled))
        max_t_frames = max(max_t_frames, C_scaled.shape[1])

    if not chroma_parts:
        m = to_mono(sf.read(str(orig_wav), dtype="float32", always_2d=True)[0])
        y22 = librosa.resample(m, orig_sr=SR, target_sr=sr_c)
        C = librosa.feature.chroma_cqt(y=y22, sr=sr_c, hop_length=hop_c).astype(np.float64)
        chroma_parts.append((1.0, C))
        max_t_frames = C.shape[1]

    if max_t_frames < 2:
        return []

    C_acc = np.zeros((12, max_t_frames), dtype=np.float64)
    for w, C_s in chroma_parts:
        t_len = C_s.shape[1]
        C_acc[:, :t_len] += w * C_s

    dur_s = float(max_t_frames * hop_c) / float(sr_c)
    raw_steps: List[Tuple[float, float, str, float]] = []
    t0 = 0.0
    while t0 < dur_s - 0.25:
        t1 = min(dur_s, t0 + hop_s)
        t_mid = 0.5 * (t0 + t1)
        a0 = max(0.0, min(max(0.0, dur_s - win_s), t_mid - 0.5 * win_s))
        a1 = min(dur_s, a0 + win_s)
        f0 = max(0, int(round(a0 * sr_c / hop_c)))
        f1 = min(max_t_frames, max(f0 + 1, int(round(a1 * sr_c / hop_c))))
        C_w = C_acc[:, f0:f1]
        e_w = np.sum(C_w, axis=0)
        if float(np.max(e_w)) > 1e-9:
            act_w = e_w > float(np.percentile(e_w, 75)) * 0.20
            vec = np.mean(C_w[:, act_w], axis=1) if np.any(act_w) else np.mean(C_w, axis=1)
            kname, _, _, conf = _score_chroma_ks(vec)
            raw_steps.append((t0, t1, kname, float(conf)))
        t0 += hop_s

    if not raw_steps:
        kname, _, _, conf = _score_chroma_ks(np.mean(C_acc, axis=1))
        return [{"t0_s": 0.0, "t1_s": round(dur_s, 2), "key": kname, "confidence": round(conf, 3)}]

    # Coalesce adjacent identical keys into clean contiguous key sections
    sections: List[Dict[str, Any]] = []
    cur_t0, cur_t1, cur_key = raw_steps[0][0], raw_steps[0][1], raw_steps[0][2]
    conf_num = raw_steps[0][3] * max(0.1, cur_t1 - cur_t0)
    conf_den = max(0.1, cur_t1 - cur_t0)
    for st0, st1, skey, sconf in raw_steps[1:]:
        w_dur = max(0.1, st1 - st0)
        if skey == cur_key:
            cur_t1 = st1
            conf_num += sconf * w_dur
            conf_den += w_dur
        else:
            sections.append({
                "t0_s": round(cur_t0, 2),
                "t1_s": round(cur_t1, 2),
                "key": cur_key,
                "confidence": round(conf_num / conf_den, 3),
            })
            cur_t0, cur_t1, cur_key = st0, st1, skey
            conf_num = sconf * w_dur
            conf_den = w_dur
    sections.append({
        "t0_s": round(cur_t0, 2),
        "t1_s": round(cur_t1, 2),
        "key": cur_key,
        "confidence": round(conf_num / conf_den, 3),
    })
    return sections


# ==============================================================================
# 2. DYNAMIC ADAPTIVE DRUM TRANSCRIPTION + DE-FLAM + CONTAMINATION-FREE ONE-SHOTS
# ==============================================================================
PIECE_BANDS_HZ: Dict[str, Tuple[float, float]] = {
    "kick": (25.0, 180.0),
    "snare": (130.0, 9500.0),
    "toms": (85.0, 3500.0),
    "hh": (3000.0, 16000.0),
    "crash": (1800.0, 15000.0),
    "ride": (1800.0, 15000.0),
    "residual": (100.0, 12000.0),
}


def _bandpass_mono(mono: np.ndarray, lo_hz: float, hi_hz: float, order: int = 3) -> np.ndarray:
    lo = max(18.0, min(lo_hz, SR * 0.45))
    hi = max(lo + 20.0, min(hi_hz, SR * 0.48))
    sos = butter(order, [lo, hi], btype="bandpass", fs=SR, output="sos")
    return sosfiltfilt(sos, mono.astype(np.float64)).astype(np.float32)


def detect_drum_hits_adaptive(
    mono: np.ndarray,
    other_envs: Dict[str, np.ndarray],
    piece: str,
    min_spacing_s: float,
    delta: float,
    dyn_range_db: float = 20.0,
    floor_db: float = -36.0,
) -> List[Tuple[float, float, int]]:
    """
    Band-limited, backtrack-free onset detection with exact transient-rise snapping,
    band-purity validation (zero intro bleed), and bidirectional cross-stem bleed gating.
    """
    hop = 256
    lo_hz, hi_hz = PIECE_BANDS_HZ.get(piece, (80.0, 12000.0))
    filt = _bandpass_mono(mono, lo_hz, hi_hz, order=3)

    oe = librosa.onset.onset_strength(y=filt, sr=SR, hop_length=hop, fmin=lo_hz, fmax=hi_hz)
    env = librosa.feature.rms(y=filt, frame_length=1024, hop_length=hop)[0]
    env_full = librosa.feature.rms(y=mono, frame_length=1024, hop_length=hop)[0]
    env_db = 20.0 * np.log10(env + 1e-12)
    p99 = float(np.percentile(env_db, 99.2))
    min_pk_db = max(floor_db, p99 - dyn_range_db)

    wait_f = max(2, int(round(min_spacing_s * SR / hop)))
    # backtrack=False prevents walking 25-50ms early into quiet pre-attack ramps!
    frames = librosa.onset.onset_detect(
        onset_envelope=oe, sr=SR, hop_length=hop,
        wait=wait_f, pre_max=2, post_max=2, pre_avg=4, post_avg=4, delta=delta, backtrack=False,
    )

    # Also fuse fast envelope peak detector so steady 4-on-the-floor / syncopated hits are never dropped
    rms_hop = int(0.006 * SR)
    n_r = len(filt) // rms_hop
    if n_r > 20:
        r_env = np.sqrt(np.mean(filt[: n_r * rms_hop].reshape(n_r, rms_hop).astype(np.float64) ** 2, axis=1) + 1e-12)
        thr_lin = 10.0 ** (max(floor_db, p99 - (dyn_range_db - 2.0)) / 20.0)
        p_dist = max(2, int(round(min_spacing_s / 0.006)))
        epks, _ = find_peaks(r_env, height=thr_lin, distance=p_dist, prominence=thr_lin * 0.35)
        extra_frames = [int(round(pi * rms_hop / hop)) for pi in epks]
    else:
        extra_frames = []

    cand_frames = sorted(set(int(f) for f in frames) | set(extra_frames))
    min_samp_gap = int(round(min_spacing_s * SR))
    max_walk_back = int((0.010 if piece == "kick" else 0.005) * SR)

    hits: List[Tuple[float, float, int]] = []
    for fr in cand_frames:
        # Locate exact local peak in band-filtered signal within [-10ms .. +28ms]
        c_samp = fr * hop
        w0 = max(0, c_samp - int(0.010 * SR))
        w1 = min(len(filt), c_samp + int(0.028 * SR))
        if w1 - w0 < 32:
            continue
        seg_f = filt[w0:w1]
        seg_raw = mono[w0:w1]
        pk_rel = int(np.argmax(np.abs(seg_f)))
        pk_samp = w0 + pk_rel

        # Measure true broadband & band peaks in tight 35ms window starting near attack
        a0 = max(0, pk_samp - max_walk_back)
        a1 = min(len(mono), pk_samp + int(0.030 * SR))
        pk_band = float(np.max(np.abs(filt[a0:a1])))
        pk_raw = float(np.max(np.abs(mono[a0:a1])))
        pk_db = float(20.0 * np.log10(pk_raw + 1e-12))
        pk_band_db = float(20.0 * np.log10(pk_band + 1e-12))
        if pk_band_db < min_pk_db:
            continue

        # Band-energy purity check (blocks intro conga bleed in kick & low-end bleed in hh!)
        e_band = float(np.sqrt(np.mean(filt[a0:a1].astype(np.float64) ** 2)) + 1e-12)
        e_raw = float(np.sqrt(np.mean(mono[a0:a1].astype(np.float64) ** 2)) + 1e-12)
        purity = e_band / e_raw
        if piece == "kick" and purity < 0.42:
            continue
        if piece == "hh" and purity < 0.28:
            continue

        # Walk back from exact peak (at most 5-10ms) to the initial transient rise (-18 dB of peak)
        atk_samp = pk_samp
        rise_thr = pk_band * 0.14
        step = max(8, int(0.001 * SR))
        for pos in range(pk_samp, max(0, pk_samp - max_walk_back), -step):
            if float(np.max(np.abs(filt[max(0, pos - step) : pos + 1]))) < rise_thr:
                atk_samp = pos
                break
        else:
            atk_samp = max(0, pk_samp - max_walk_back)

        # Local attack-vs-pre-onset contrast (rejects continuous sustain bleed)
        pre0 = max(0, atk_samp - int(0.030 * SR))
        pre_rms = float(np.sqrt(np.mean(filt[pre0:atk_samp].astype(np.float64) ** 2)) + 1e-9) if atk_samp > pre0 + 16 else 1e-9
        atk_rms = float(np.sqrt(np.mean(filt[atk_samp : min(len(filt), atk_samp + int(0.022 * SR))].astype(np.float64) ** 2)) + 1e-9)
        if atk_rms / pre_rms < 1.25 and pk_band_db < (min_pk_db + 7.0):
            continue

        # Bidirectional cross-stem bleed rejection
        fr_use = min(len(env_full) - 1, max(0, atk_samp // hop))
        e_self = float(env_full[fr_use])
        bleed = False
        for op, oenv in other_envs.items():
            if op == piece or fr_use >= len(oenv):
                continue
            if oenv[fr_use] > e_self * 4.2 and pk_band_db < (p99 - 8.5):
                bleed = True
                break
        if bleed:
            continue

        # Deduplicate merged onset_detect + peak_finder hits within min_spacing_s (keep stronger)
        if hits and (atk_samp - hits[-1][2]) < min_samp_gap:
            if pk_db > hits[-1][1]:
                hits[-1] = (atk_samp / SR, pk_db, atk_samp)
            continue

        hits.append((atk_samp / SR, pk_db, atk_samp))

    return hits


def extract_hit_features(mono: np.ndarray, atk_samp: int, want_f0: bool = False) -> Tuple[float, float, float, float]:
    s0 = max(0, atk_samp - int(0.003 * SR))
    s1 = min(len(mono), s0 + int(0.160 * SR))
    seg = mono[s0:s1]
    if len(seg) < 256:
        return 1000.0, 0.2, 0.1, 120.0
    S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=256))
    cent = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=SR)))
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    w_early = seg[: min(len(seg), int(0.035 * SR))]
    w_late = seg[min(len(seg), int(0.055 * SR)) : min(len(seg), int(0.145 * SR))]
    e_early = float(np.sqrt(np.mean(w_early ** 2)) + 1e-9)
    e_late = float(np.sqrt(np.mean(w_late ** 2)) + 1e-9) if len(w_late) > 32 else 1e-9
    decay = e_late / e_early
    f0_val = 120.0
    if want_f0:
        n_w = min(len(seg), 4096)
        spec = np.abs(np.fft.rfft(seg[:n_w] * np.hanning(n_w)))
        freqs = np.fft.rfftfreq(n_w, 1.0 / SR)
        band = (freqs >= 55.0) & (freqs <= 680.0)
        if np.any(band):
            f0_val = float(freqs[band][int(np.argmax(spec[band]))])
    return cent, decay, flat, f0_val


def _extract_single_oneshot(
    mono: np.ndarray,
    cands: List[Tuple[float, float, int]],
    sorted_all: List[int],
    target_pk: float,
    out_wav: Path,
    dur_s: float = 0.35,
    is_kick: bool = False,
    exclude_samps: Optional[set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Select the cleanest isolated hit from `cands`, trim rebounds/tail, normalize, and write `out_wav`."""
    import bisect

    if not cands:
        return None
    excl = exclude_samps or set()
    filtered = [h for h in cands if h[2] not in excl]
    if not filtered:
        return None

    best_score = -1e9
    best_tuple: Optional[Tuple[Tuple[float, float, int], int]] = None
    max_dur_samp = int(round(dur_s * SR))
    min_dur_samp = int(round(0.055 * SR))

    for h in filtered:
        _, pk_db, s_hit = h
        idx_nxt = bisect.bisect_right(sorted_all, s_hit + int(0.025 * SR))
        next_s = sorted_all[idx_nxt] if idx_nxt < len(sorted_all) else len(mono)
        gap_after = max(0, next_s - s_hit - int(0.012 * SR))
        usable = min(max_dur_samp, gap_after, len(mono) - s_hit)
        if usable < min_dur_samp:
            usable = min(max_dur_samp, len(mono) - s_hit)

        s0 = max(0, s_hit - int(0.002 * SR))
        clip = mono[s0 : min(len(mono), s0 + usable)]
        if len(clip) < 256:
            continue

        # Verify peak is genuinely in the initial attack (<= 25ms), NOT a delayed hit!
        pk_i = int(np.argmax(np.abs(clip)))
        pk_ms = pk_i / SR * 1000.0
        if pk_ms > 28.0:
            continue

        # Pre-onset silence score
        pre0 = max(0, s0 - int(0.025 * SR))
        pre_rms = float(np.sqrt(np.mean(mono[pre0:s0].astype(np.float64) ** 2)) + 1e-9) if s0 > pre0 + 16 else 1e-9
        atk_rms = float(np.sqrt(np.mean(clip[: min(len(clip), int(0.030 * SR))].astype(np.float64) ** 2)) + 1e-9)
        clean_pre = min(30.0, float(20.0 * np.log10(atk_rms / pre_rms)))

        # Isolation score (prefer hits with plenty of clean tail before next hit)
        iso_frac = min(1.0, gap_after / max(1.0, max_dur_samp))
        pk_prox = -abs(pk_db - target_pk) * 0.45

        kick_bonus = 0.0
        if is_kick:
            nfft = min(4096, max(512, 1 << (len(clip) - 1).bit_length()))
            sp = np.abs(np.fft.rfft(clip, n=nfft)) ** 2
            frq = np.fft.rfftfreq(nfft, 1.0 / SR)
            low_share = float(np.sum(sp[frq <= 180.0]) / (np.sum(sp) + 1e-12))
            kick_bonus = low_share * 25.0

        score = iso_frac * 20.0 + clean_pre * 0.6 + pk_prox + kick_bonus - pk_ms * 0.25
        if score > best_score:
            best_score = score
            best_tuple = (h, usable)

    if best_tuple is None:
        best_tuple = (filtered[0], max_dur_samp)

    best_h, usable_len = best_tuple
    s0 = max(0, best_h[2] - int(0.002 * SR))
    s1 = min(len(mono), s0 + max(min_dur_samp, usable_len))
    clip = mono[s0:s1].copy()
    if len(clip) < 64:
        return None

    # Trim any secondary rebound (catches even undetected subsequent hits!) or dead silence tail
    # Use >=20ms RMS window so low-frequency 50-100Hz cycles don't cause false zero-crossing ripple!
    win = int(0.020 * SR)
    step = int(0.005 * SR)
    if len(clip) > win * 4:
        env = np.array(
            [np.sqrt(np.mean(clip[i : i + win].astype(np.float64) ** 2) + 1e-12) for i in range(0, len(clip) - win, step)]
        )
        env_db = 20.0 * np.log10(env)
        pk_fi = int(np.argmax(env_db[: max(3, int(0.035 * SR / step))]))
        pk_val = float(env_db[pk_fi])
        min_after = pk_val
        cut_samp = len(clip)
        for fi in range(pk_fi + 6, len(env_db)):
            v = float(env_db[fi])
            if v < min_after:
                min_after = v
            # Secondary hit rebound detection: rose > +5.5 dB after dropping > 9 dB below peak
            if (pk_val - min_after) >= 9.0 and (v - min_after) >= 5.5 and v > (pk_val - 18.0):
                cut_samp = max(min_dur_samp, (fi - 2) * step)
                break
            # Dead tail trim once < -34 dB below peak
            if fi > pk_fi + 10 and v < (pk_val - 34.0):
                cut_samp = max(min_dur_samp, (fi + 3) * step)
                break
        clip = clip[: min(len(clip), cut_samp)]

    # Smooth 1.5ms click-free fade-in + 15ms cosine fade-out
    fi_n = min(int(0.0015 * SR), len(clip) // 8)
    if fi_n > 2:
        clip[:fi_n] *= np.linspace(0.0, 1.0, fi_n, dtype=np.float32)
    fo_n = min(int(0.018 * SR), len(clip) // 3)
    if fo_n > 4:
        clip[-fo_n:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo_n, dtype=np.float32))))

    pk = float(np.max(np.abs(clip)) + 1e-12)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), (clip / pk * 0.90).astype(np.float32), SR)
    pk_ms_final = float(int(np.argmax(np.abs(clip))) / SR * 1000.0)
    return {
        "file": out_wav.name,
        "dur_ms": round(len(clip) / SR * 1000.0, 1),
        "peak_ms": round(pk_ms_final, 1),
        "source_time_s": round(float(best_h[0]), 3),
        "source_pk_db": round(float(best_h[1]), 1),
        "_hit_samp": int(best_h[2]),
    }


def save_best_oneshot(
    mono: np.ndarray,
    hits: List[Tuple[float, float, int]],
    all_stem_hit_samps: List[int],
    out_wav: Path,
    dur_s: float = 0.35,
    is_kick: bool = False,
) -> Dict[str, Any]:
    """
    Extract a 100% contamination-free, peak-aligned canonical one-shot sample PLUS
    multi-velocity-tier hits (`soft`, `med`, `hard` velocity tertiles) when enough isolated hits exist:
      - Ranks candidates by clean gap until next stem hit + pre-onset silence + (for kick) <180Hz purity
      - Hard-truncates >= 12ms BEFORE the next hit in the stem
      - Also truncates on any secondary envelope rebound (+5.5 dB after decay) to block un-detected hits
      - Guarantees attack peak lands in the first <= 28ms!
    """
    if not hits:
        return {"dur_ms": 0.0, "peak_ms": 0.0, "velocity_tiers": {}}

    sorted_all = sorted(set(all_stem_hit_samps))
    pks = np.array([h[1] for h in hits], dtype=np.float64)
    p50 = float(np.percentile(pks, 45))
    p95 = float(np.percentile(pks, 96))
    target_pk = float(np.percentile(pks, 82))

    # Canonical candidate subset in punchy non-clipped range
    cands = [h for h in hits if p50 <= h[1] <= p95]
    if not cands:
        cands = list(hits)

    canon = _extract_single_oneshot(
        mono, cands, sorted_all, target_pk, out_wav, dur_s=dur_s, is_kick=is_kick
    )
    if canon is None:
        return {"dur_ms": 0.0, "peak_ms": 0.0, "velocity_tiers": {}}

    # Multi-velocity-tier extraction (soft / med / hard velocity tertiles) when enough hits exist
    velocity_tiers: Dict[str, Dict[str, Any]] = {}
    if len(hits) >= 6:
        q33 = float(np.percentile(pks, 33.33))
        q67 = float(np.percentile(pks, 66.67))
        p98 = float(np.percentile(pks, 98.0))
        soft_cands = [h for h in hits if h[1] <= q33]
        med_cands = [h for h in hits if q33 < h[1] <= q67]
        hard_cands = [h for h in hits if q67 < h[1] <= max(q67 + 0.1, p98)]
        if not hard_cands:
            hard_cands = [h for h in hits if h[1] > q67]
        # Fallback to rank-sorted tertiles if peak quantization collapsed any bucket
        if not (soft_cands and med_cands and hard_cands):
            ranked = sorted(hits, key=lambda h: h[1])
            n_t = len(ranked)
            soft_cands = ranked[: max(1, n_t // 3)]
            med_cands = ranked[max(1, n_t // 3) : max(2, (2 * n_t) // 3)]
            hard_cands = ranked[max(2, (2 * n_t) // 3) :]

        used_tier_samps: set[int] = set()
        for tier_name, tier_cands in (("soft", soft_cands), ("med", med_cands), ("hard", hard_cands)):
            if not tier_cands:
                continue
            tier_pks = np.array([h[1] for h in tier_cands], dtype=np.float64)
            t_target = float(np.percentile(tier_pks, 50 if tier_name != "hard" else 75))
            tier_wav = out_wav.with_name(f"{out_wav.stem}_{tier_name}{out_wav.suffix}")
            t_info = _extract_single_oneshot(
                mono,
                tier_cands,
                sorted_all,
                t_target,
                tier_wav,
                dur_s=dur_s,
                is_kick=is_kick,
                exclude_samps=used_tier_samps,
            )
            if t_info is not None:
                used_tier_samps.add(int(t_info.pop("_hit_samp")))
                t_info["tier_hits"] = len(tier_cands)
                t_info["tier_pk_range_db"] = [round(float(np.min(tier_pks)), 1), round(float(np.max(tier_pks)), 1)]
                velocity_tiers[tier_name] = t_info

    return {
        "dur_ms": canon["dur_ms"],
        "peak_ms": canon["peak_ms"],
        "velocity_tiers": velocity_tiers,
    }


def clean_drums_deflam(inst: pretty_midi.Instrument) -> Tuple[pretty_midi.Instrument, int]:
    out = pretty_midi.Instrument(program=0, is_drum=True, name=inst.name)
    by_p: Dict[int, List[pretty_midi.Note]] = {}
    for n in sorted(inst.notes, key=lambda x: x.start):
        by_p.setdefault(n.pitch, []).append(copy.deepcopy(n))
    dropped = 0
    for p, plist in by_p.items():
        min_gap = 0.045 if p in (42, 46, 54) else 0.058
        kept: List[pretty_midi.Note] = []
        for n in plist:
            if kept and (n.start - kept[-1].start) < min_gap:
                if n.velocity > kept[-1].velocity:
                    kept[-1] = n
                dropped += 1
            else:
                kept.append(n)
        out.notes.extend(kept)
    out.notes.sort(key=lambda x: (x.start, x.pitch))
    return out, dropped


def _render_drum_piece_preview(
    notes: List[pretty_midi.Note],
    kit_samples: Dict[int, np.ndarray],
    n_samp: int,
    choke: bool = True,
) -> np.ndarray:
    """Render one drum piece mono waveform with true GM velocity curve (vel/127)^2 & monophonic choke."""
    out = np.zeros(n_samp, dtype=np.float64)
    ordered = sorted(notes, key=lambda n: n.start)
    for idx, n in enumerate(ordered):
        s = kit_samples.get(n.pitch)
        if s is None or len(s) < 16:
            continue
        i0 = max(0, int(round(n.start * SR)))
        if i0 >= n_samp:
            continue
        max_len = min(len(s), n_samp - i0)
        if choke and idx + 1 < len(ordered):
            nxt_i0 = int(round(ordered[idx + 1].start * SR))
            if nxt_i0 > i0 + int(0.015 * SR):
                max_len = min(max_len, nxt_i0 - i0 + int(0.006 * SR))
        if max_len < 16:
            continue
        seg = s[:max_len].astype(np.float64).copy()
        if choke and max_len < len(s):
            fn = min(int(0.010 * SR), max_len // 3)
            if fn > 4:
                seg[-fn:] *= np.linspace(1.0, 0.0, fn)
        gain = (n.velocity / 127.0) ** 2.0
        out[i0 : i0 + max_len] += seg * gain
    return out.astype(np.float32)


def transcribe_adaptive_drums_generic(
    drum_records: List[Dict[str, Any]], dry_dir: Path, oneshot_dir: Path
) -> Tuple[pretty_midi.Instrument, Dict[str, Any], Dict[int, np.ndarray]]:
    print(f"\n=== [MIDI 01] Dynamic Adaptive Drum Transcription ({len(drum_records)} active pieces) ===", flush=True)
    oneshot_dir.mkdir(parents=True, exist_ok=True)
    pieces: Dict[str, np.ndarray] = {}
    for rec in drum_records:
        p_name = rec["drum_piece"]
        pieces[p_name] = to_mono(sf.read(str(dry_dir / rec["dry_file"]), dtype="float32", always_2d=True)[0])

    envs = {k: librosa.feature.rms(y=m, frame_length=1024, hop_length=256)[0] for k, m in pieces.items()}

    # Band-limited per-piece spacing & sensitivity priors
    piece_cfg = {
        "kick": (0.105, 0.09, 15.0, -30.0),
        "snare": (0.078, 0.075, 20.0, -34.0),
        "toms": (0.068, 0.065, 21.0, -35.0),
        "hh": (0.055, 0.065, 19.0, -40.0),
        "crash": (0.450, 0.14, 18.0, -32.0),
        "ride": (0.085, 0.09, 20.0, -38.0),
        "residual": (0.075, 0.10, 19.0, -36.0),
    }

    raw_hits: Dict[str, List[Tuple[float, float, int]]] = {}
    piece_p99: Dict[str, float] = {}
    for p_name, mono in pieces.items():
        sp, dl, dr, fl = piece_cfg.get(p_name, (0.080, 0.09, 20.0, -36.0))
        hlist = detect_drum_hits_adaptive(mono, envs, p_name, sp, dl, dyn_range_db=dr, floor_db=fl)
        raw_hits[p_name] = hlist
        piece_p99[p_name] = float(np.percentile([h[1] for h in hlist], 98.5)) if hlist else -12.0

    inst = pretty_midi.Instrument(program=0, is_drum=True, name="01_drums_adaptive_kit")
    summary: Dict[str, Any] = {}
    piece_to_gms: Dict[str, List[int]] = {}

    def add_hits(
        piece_key: str,
        gm_note: int,
        label: str,
        hlist: List[Tuple[float, float, int]],
        dur_s: float,
        src_mono: np.ndarray,
        shot_dur: float,
    ):
        if not hlist:
            return
        # True whole-piece GM velocity mapping: vel = 127 * sqrt(10^((pk_db - p99_piece)/20))
        # Ensures quiet ghost clusters stay genuinely quiet relative to main hits (zero +21dB explosion!)
        p_ref = piece_p99.get(piece_key, -12.0)
        pks = np.array([h[1] for h in hlist], dtype=np.float64)
        vels = []
        for t_h, pk_db, _ in hlist:
            rel_lin = min(1.0, 10.0 ** ((pk_db - p_ref) / 20.0))
            vel = int(np.clip(round(127.0 * (rel_lin ** 0.5)), 14, 127))
            vels.append(vel)
            inst.notes.append(pretty_midi.Note(velocity=vel, pitch=gm_note, start=t_h, end=t_h + dur_s))
        all_samps = [h[2] for h in raw_hits[piece_key]]
        shot_info = save_best_oneshot(
            src_mono, hlist, all_samps, oneshot_dir / f"gm{gm_note:02d}_{label}.wav",
            dur_s=shot_dur, is_kick=(piece_key == "kick"),
        )
        summary[f"gm{gm_note}_{label}"] = {
            "gm_note": gm_note,
            "hits": len(hlist),
            "median_pk_db": round(float(np.median(pks)), 1),
            "median_vel": int(np.median(vels)),
            "shot_dur_ms": shot_info["dur_ms"],
            "shot_peak_ms": shot_info["peak_ms"],
            "velocity_tiers": shot_info.get("velocity_tiers", {}),
        }
        piece_to_gms.setdefault(piece_key, []).append(gm_note)
        print(
            f"  [GM {gm_note:2d} | {label:16s}] hits={len(hlist):4d}, med_pk={np.median(pks):+5.1f} dB, "
            f"med_vel={int(np.median(vels)):3d}, shot={shot_info['dur_ms']:.0f}ms (pk@{shot_info['peak_ms']:.1f}ms)",
            flush=True,
        )

    if "kick" in pieces:
        add_hits("kick", 36, "kick", raw_hits["kick"], 0.14, pieces["kick"], 0.28)

    if "snare" in pieces:
        sn_hits = raw_hits["snare"]
        split_done = False
        if len(sn_hits) >= 20:
            feats_sn = [extract_hit_features(pieces["snare"], s) for _, _, s in sn_hits]
            X_sn = np.array([[np.log1p(c), np.log(d + 1e-3)] for c, d, _, _ in feats_sn])
            Xs = StandardScaler().fit_transform(X_sn)
            lab = KMeans(n_clusters=2, n_init=15, random_state=42).fit_predict(Xs)
            sil = float(silhouette_score(Xs, lab)) if len(set(lab)) == 2 else 0.0
            minor_share = min(float(np.mean(lab == 0)), float(np.mean(lab == 1)))
            pk0 = float(np.median([sn_hits[i][1] for i in range(len(sn_hits)) if lab[i] == 0]))
            pk1 = float(np.median([sn_hits[i][1] for i in range(len(sn_hits)) if lab[i] == 1]))
            dec0 = float(np.median([feats_sn[i][1] for i in range(len(sn_hits)) if lab[i] == 0]))
            dec1 = float(np.median([feats_sn[i][1] for i in range(len(sn_hits)) if lab[i] == 1]))
            # Primary / louder cluster is ALWAYS GM 38 (snare_full)!
            main_id = 0 if pk0 >= pk1 else 1
            sec_id = 1 - main_id
            dec_main = dec0 if main_id == 0 else dec1
            dec_sec = dec1 if main_id == 0 else dec0
            pk_gap = abs(pk0 - pk1)
            # Only split out GM 37 rimshot when secondary cluster is truly a distinct shorter rimshot, not weak ghost/bleed
            if sil >= 0.32 and minor_share >= 0.10 and dec_sec < dec_main * 0.85 and pk_gap <= 9.0:
                add_hits("snare", 38, "snare_full", [sn_hits[i] for i in range(len(sn_hits)) if lab[i] == main_id], 0.14, pieces["snare"], 0.28)
                add_hits("snare", 37, "snare_rimshot", [sn_hits[i] for i in range(len(sn_hits)) if lab[i] == sec_id], 0.08, pieces["snare"], 0.16)
                split_done = True
        if not split_done:
            add_hits("snare", 38, "snare_full", sn_hits, 0.14, pieces["snare"], 0.28)

    if "toms" in pieces:
        tm_hits = raw_hits["toms"]
        # Detect high-density hand percussion (congas/bongos) vs sparse rock toms to size one-shot tail cleanly
        gaps = np.diff([h[0] for h in tm_hits]) if len(tm_hits) > 4 else np.array([1.0])
        is_hand_perc = float(np.median(gaps)) < 0.38
        tm_shot_dur = 0.22 if is_hand_perc else 0.40
        tm_note_dur = 0.14 if is_hand_perc else 0.22
        split_done = False
        if len(tm_hits) >= 18:
            feats_tm = [extract_hit_features(pieces["toms"], s, want_f0=True) for _, _, s in tm_hits]
            X_tm = np.array([[np.log1p(c), np.log(d + 1e-3), np.log1p(f0) * 1.4] for c, d, _, f0 in feats_tm])
            Xs = StandardScaler().fit_transform(X_tm)
            lab = KMeans(n_clusters=3, n_init=15, random_state=42).fit_predict(Xs)
            sil = float(silhouette_score(Xs, lab)) if len(set(lab)) == 3 else 0.0
            if sil >= 0.20:
                order = sorted(
                    range(3),
                    key=lambda k: float(np.median([feats_tm[i][3] + 0.20 * feats_tm[i][0] for i in range(len(tm_hits)) if lab[i] == k])),
                )
                for cid, (gm_n, nm) in zip(order, [(41, "tom_floor"), (45, "tom_mid"), (48, "tom_high")]):
                    add_hits("toms", gm_n, nm, [tm_hits[i] for i in range(len(tm_hits)) if lab[i] == cid], tm_note_dur, pieces["toms"], tm_shot_dur)
                split_done = True
        if not split_done:
            add_hits("toms", 45, "tom_mid", tm_hits, tm_note_dur, pieces["toms"], tm_shot_dur)

    if "hh" in pieces:
        hh_hits = raw_hits["hh"]
        split_done = False
        if len(hh_hits) >= 16:
            feats_hh = [extract_hit_features(pieces["hh"], s) for _, _, s in hh_hits]
            X_hh = np.array([[np.log1p(c), np.log(d + 1e-3), fl] for c, d, fl, _ in feats_hh])
            Xs = StandardScaler().fit_transform(X_hh)
            lab = KMeans(n_clusters=2, n_init=15, random_state=42).fit_predict(Xs)
            d0 = float(np.median([feats_hh[i][1] for i in range(len(hh_hits)) if lab[i] == 0]))
            d1 = float(np.median([feats_hh[i][1] for i in range(len(hh_hits)) if lab[i] == 1]))
            ratio = max(d0, d1) / (min(d0, d1) + 1e-6)
            minor_share = min(float(np.mean(lab == 0)), float(np.mean(lab == 1)))
            if ratio >= 1.45 and minor_share >= 0.06:
                open_id = 0 if d0 > d1 else 1
                add_hits("hh", 42, "hihat_closed", [hh_hits[i] for i in range(len(hh_hits)) if lab[i] != open_id], 0.07, pieces["hh"], 0.12)
                add_hits("hh", 46, "hihat_open", [hh_hits[i] for i in range(len(hh_hits)) if lab[i] == open_id], 0.24, pieces["hh"], 0.36)
                split_done = True
        if not split_done:
            add_hits("hh", 42, "hihat_closed", hh_hits, 0.07, pieces["hh"], 0.12)

    if "crash" in pieces:
        add_hits("crash", 49, "crash_cymbal", raw_hits["crash"], 0.80, pieces["crash"], 1.35)

    if "ride" in pieces:
        add_hits("ride", 51, "ride_cymbal", raw_hits["ride"], 0.45, pieces["ride"], 0.75)

    if "residual" in pieces:
        add_hits("residual", 54, "perc_residual", raw_hits["residual"], 0.12, pieces["residual"], 0.20)

    inst, deflammed = clean_drums_deflam(inst)
    kit_samples: Dict[int, np.ndarray] = {}
    for wf in sorted(oneshot_dir.glob("gm*.wav")):
        if wf.stem.endswith(("_soft", "_med", "_hard")):
            continue
        gm_n = int(wf.name[2:4])
        kit_samples[gm_n] = to_mono(sf.read(str(wf), dtype="float32")[0])

    # TRUE audio-to-audio per-piece onset correlation + automatic sub-frame lag compensation!
    piece_metrics: Dict[str, Any] = {}
    for p_name, gms in piece_to_gms.items():
        ref_m = pieces[p_name]
        p_notes = [n for n in inst.notes if n.pitch in gms]
        lo_hz, hi_hz = PIECE_BANDS_HZ.get(p_name, (80.0, 12000.0))
        ow_raw = librosa.onset.onset_strength(y=ref_m, sr=SR, hop_length=256, fmin=lo_hz, fmax=hi_hz)

        def _measure_piece_corr(notes_list: List[pretty_midi.Note]) -> Tuple[float, float, float]:
            syn_m = _render_drum_piece_preview(notes_list, kit_samples, len(ref_m), choke=(p_name not in ("crash", "ride")))
            os_raw = librosa.onset.onset_strength(y=syn_m, sr=SR, hop_length=256, fmin=lo_hz, fmax=hi_hz)
            ml = min(len(ow_raw), len(os_raw))
            ow = ow_raw[:ml] - np.mean(ow_raw[:ml])
            os_ = os_raw[:ml] - np.mean(os_raw[:ml])
            denom = float(np.linalg.norm(ow) * np.linalg.norm(os_)) + 1e-12
            c0 = float(np.dot(ow, os_) / denom)
            max_sh = min(20, ml // 4)
            best_c, best_sh = c0, 0
            for sh in range(-max_sh, max_sh + 1):
                if sh == 0:
                    continue
                cc = float(np.dot(os_[sh:], ow[:-sh]) / denom) if sh > 0 else float(np.dot(os_[:sh], ow[-sh:]) / denom)
                if cc > best_c:
                    best_c, best_sh = cc, sh
            return c0, best_c, best_sh * 256 / SR * 1000.0

        c0, best_c, lag_ms = _measure_piece_corr(p_notes)
        # If rendered piece has a consistent onset offset (4ms..30ms) that improves correlation, auto-align it!
        if 4.0 <= abs(lag_ms) <= 30.0 and (best_c - c0) >= 0.025:
            shift_s = lag_ms / 1000.0
            for n in p_notes:
                dur_n = max(0.03, n.end - n.start)
                n.start = max(0.0, n.start - shift_s)
                n.end = n.start + dur_n
            c0, best_c, lag_ms = _measure_piece_corr(p_notes)
            print(f"  [ALIGN {p_name:8s}] auto-shifted by {-shift_s*1000:+.1f}ms -> onset_corr={c0:.3f} (lag={lag_ms:+.1f}ms)", flush=True)

        piece_metrics[p_name] = {
            "hits": len(p_notes),
            "onset_corr": round(c0, 3),
            "best_corr": round(best_c, 3),
            "lag_ms": round(lag_ms, 1),
        }
        print(f"  [AUDIT {p_name:8s}] hits={len(p_notes):4d} | audio_onset_corr={c0:.3f} (best={best_c:.3f} @ lag={lag_ms:+.1f}ms)", flush=True)

    inst.notes.sort(key=lambda x: (x.start, x.pitch))

    return inst, {"articulations": summary, "piece_metrics": piece_metrics, "deflammed": deflammed, "total_notes": len(inst.notes)}, kit_samples


# ==============================================================================
# 3. MONOPHONIC VITERBI + POLYPHONIC BASIC PITCH + BUILT-IN V6.2 MIDI HYGIENE
# ==============================================================================
import threading as _threading
_FCPE_CUDA_LOCK = _threading.Lock()


def _pyin_chunk_worker(args: Tuple[np.ndarray, float, float, int, int, int, int, int]) -> Tuple[int, np.ndarray, np.ndarray]:
    """Top-level picklable worker for chunked parallel librosa.pyin on ultra-low bass (bit-identical, 6-7x faster)."""
    seg, fmin, fmax, sr, flen, hop, trim_l_f, keep_f = args
    f0_c, _, vp_c = librosa.pyin(seg, fmin=fmin, fmax=fmax, sr=sr, frame_length=flen, hop_length=hop, fill_na=np.nan)
    f0_out = f0_c[trim_l_f : trim_l_f + keep_f]
    vp_out = vp_c[trim_l_f : trim_l_f + keep_f]
    return trim_l_f, f0_out.astype(np.float64), vp_out.astype(np.float64)


def _fast_extract_mono_f0(
    mono: np.ndarray, fmin: float, fmax: float, sr: int, flen: int, hop: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast 0.00-dB-loss F0 extraction: CUDA torchfcpe for melodic/vocal (>=75 Hz), parallel chunked pyin for sub-bass."""
    n_frames_exp = 1 + len(mono) // hop
    # Melodic / Vocal range (>= 75 Hz): CUDA torchfcpe (~0.8s vs ~45s CPU pyin, superior harmonic immunity)
    if fmin >= 75.0:
        try:
            import torch
            import torchfcpe
            if torch.cuda.is_available():
                m16 = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=16000)
                chunk_samps = 16000 * 60
                f0_parts: List[np.ndarray] = []
                with _FCPE_CUDA_LOCK:
                    fcpe = torchfcpe.spawn_bundled_infer_model(device="cuda")
                    with torch.no_grad():
                        for c0 in range(0, len(m16), chunk_samps):
                            seg = m16[c0 : min(len(m16), c0 + chunk_samps)]
                            if len(seg) < 1600:
                                seg = np.pad(seg, (0, 1600 - len(seg)))
                            tgt_len = max(1, int(round(len(seg) / 16000.0 * sr / hop)))
                            wt = torch.from_numpy(seg)[None, :, None].to("cuda")
                            f_out = fcpe.infer(
                                wt, sr=16000, decoder_mode="local_argmax", threshold=0.006,
                                f0_min=float(fmin), f0_max=float(fmax), interp_uv=False,
                                output_interp_target_length=tgt_len,
                            )
                            f0_parts.append(f_out.squeeze().detach().cpu().numpy().astype(np.float64))
                    del fcpe
                    torch.cuda.empty_cache()
                f0_raw = np.concatenate(f0_parts) if f0_parts else np.zeros(n_frames_exp, dtype=np.float64)
                if len(f0_raw) < n_frames_exp:
                    f0_raw = np.pad(f0_raw, (0, n_frames_exp - len(f0_raw)))
                f0_raw = f0_raw[:n_frames_exp]
                f0 = np.where((f0_raw >= fmin) & (f0_raw <= fmax), f0_raw, np.nan)
                vp = np.where(~np.isnan(f0), 0.90, 0.0)
                return f0, vp
        except Exception:
            pass

    # Sub-bass / low register (< 75 Hz) or CPU fallback: parallel chunked librosa.pyin across CPU cores
    if len(mono) >= sr * 40:
        try:
            from concurrent.futures import ProcessPoolExecutor
            import os as _os

            n_workers = min(3, max(2, (_os.cpu_count() or 4) // 4))
            pad_f = int(round(1.0 * sr / hop))
            chunk_f = int(np.ceil(n_frames_exp / float(n_workers)))
            jobs = []
            for wi in range(n_workers):
                f_start = wi * chunk_f
                if f_start >= n_frames_exp:
                    break
                f_end = min(n_frames_exp, f_start + chunk_f)
                s_start_f = max(0, f_start - pad_f)
                s_end_f = min(n_frames_exp, f_end + pad_f)
                s0 = s_start_f * hop
                s1 = min(len(mono), s_end_f * hop + flen)
                trim_l = f_start - s_start_f
                keep_f = f_end - f_start
                jobs.append((mono[s0:s1].copy(), fmin, fmax, sr, flen, hop, trim_l, keep_f))
            if len(jobs) >= 2:
                with _PYIN_POOL_LOCK:
                    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
                        res = list(ex.map(_pyin_chunk_worker, jobs))
                f0_full = np.concatenate([r[1] for r in res])[:n_frames_exp]
                vp_full = np.concatenate([r[2] for r in res])[:n_frames_exp]
                if len(f0_full) < n_frames_exp:
                    f0_full = np.pad(f0_full, (0, n_frames_exp - len(f0_full)), constant_values=np.nan)
                    vp_full = np.pad(vp_full, (0, n_frames_exp - len(vp_full)), constant_values=0.0)
                return f0_full, vp_full
        except Exception:
            pass

    f0, _, voiced_prob = librosa.pyin(mono, fmin=fmin, fmax=fmax, sr=sr, frame_length=flen, hop_length=hop, fill_na=np.nan)
    return f0, voiced_prob


def transcribe_monophonic_viterbi(
    wav_path: Path,
    name: str,
    program: int,
    fmin: float,
    fmax: float,
    gate_db: float = -45.0,
    min_note_s: float = 0.060,
    use_pitch_bend: bool = True,
    max_bend_st: float = 2.0,
    onset_retrigger: bool = True,
    retrigger_delta: float = 0.14,
    harmonic_octave_guard: bool = False,
) -> pretty_midi.Instrument:
    mono = to_mono(sf.read(str(wav_path), dtype="float32", always_2d=True)[0])
    hop = 256
    # Bass fundamentals down to ~31 Hz (B0/C1/Eb1) require frame_length=4096 at 44.1 kHz
    # (frame_length=2048 physically bottoms out at 44100/1024 = 43.1 Hz / F1!)
    flen = 4096 if fmin < 65.0 else 2048
    f0, voiced_prob = _fast_extract_mono_f0(mono, fmin=fmin, fmax=fmax, sr=SR, flen=flen, hop=hop)
    times = librosa.frames_to_time(np.arange(len(f0)), sr=SR, hop_length=hop)
    rms = librosa.feature.rms(y=mono, frame_length=1024, hop_length=hop)[0]
    ml_f0 = min(len(f0), len(rms))
    f0, voiced_prob, times, rms = f0[:ml_f0], voiced_prob[:ml_f0], times[:ml_f0], rms[:ml_f0]
    rms_db_arr = 20.0 * np.log10(rms + 1e-12)

    p99_db = float(np.percentile(rms_db_arr, 99.5))
    # Preserve soft expressive melodic lead phrases down to -42 dB below P99.5 (prevents quiet bridge dropouts!)
    # guarded by slightly tighter neural voicing confidence below -34 dB so noise floors stay silent.
    eff_gate = max(min(gate_db, -56.0), p99_db - 42.0)
    vp_thr = np.where(rms_db_arr < (p99_db - 34.0), 0.18, 0.12)
    active = (rms_db_arr > eff_gate) & (~np.isnan(f0)) & (voiced_prob > vp_thr)

    midi_cont = np.full_like(f0, np.nan, dtype=np.float64)
    midi_cont[active] = librosa.hz_to_midi(f0[active])

    if harmonic_octave_guard and np.any(active):
        med_p = float(np.nanmedian(midi_cont[active]))
        for i in range(len(midi_cont)):
            if not np.isnan(midi_cont[i]):
                if midi_cont[i] - med_p > 10.5 and (midi_cont[i] - 12.0) >= librosa.hz_to_midi(fmin):
                    if i > 0 and not np.isnan(midi_cont[i - 1]) and abs((midi_cont[i] - 12.0) - midi_cont[i - 1]) < 4.0:
                        midi_cont[i] -= 12.0

    # Bidirectional 3-state Viterbi Harmonic-Series Octave Lock for melodic leads (fmin >= 75 Hz):
    # eliminates mid-note +/-12 st harmonic/subharmonic flips using spectral-whitened CQT H1..H3 evidence.
    if fmin >= 75.0 and np.sum(active) >= 20:
        try:
            obs_lo_p = 36  # C2
            n_cqt_bins = 72  # C2..B7
            C_oct = np.abs(
                librosa.cqt(
                    mono.astype(np.float32),
                    sr=SR,
                    hop_length=hop,
                    fmin=librosa.note_to_hz("C2"),
                    n_bins=n_cqt_bins,
                    bins_per_octave=12,
                )
            ).astype(np.float32)
            T_oct = min(len(midi_cont), C_oct.shape[1])
            act_oct = (~np.isnan(midi_cont[:T_oct])) & active[:T_oct]
            if int(np.sum(act_oct)) >= 12:
                c_med = np.percentile(C_oct[:, act_oct], 85, axis=1) + 1e-7
                c_db = 20.0 * np.log10(c_med)
                env_o = gaussian_filter1d(c_db, sigma=7.0, mode="nearest")
                wg_o = (10.0 ** (np.clip(float(np.median(env_o)) - env_o, -5.0, 6.0) / 20.0)).astype(np.float32)
                Cw_o = C_oct[:, :T_oct] * wg_o[:, None]
                c_col_pk_o = np.max(C_oct[:, :T_oct], axis=0) + 1e-7
                H_sc = np.zeros_like(Cw_o)
                for ko in range(n_cqt_bins):
                    raw_f0_o = C_oct[ko, :T_oct]
                    sv = Cw_o[ko].copy()
                    if ko + 12 < n_cqt_bins:
                        # Gate H2/H3 harmonic credit by raw fundamental support so Stage-2 bleed at -12/-24 st
                        # (c/H2 < 0.65) can NEVER steal octaves from a pure flute/sine lead!
                        f0_supp = np.clip((raw_f0_o - 0.35 * C_oct[ko + 12, :T_oct]) / (0.30 * C_oct[ko + 12, :T_oct] + 1e-6), 0.0, 1.0)
                        sv += 0.45 * Cw_o[ko + 12] * f0_supp
                        if ko + 19 < n_cqt_bins:
                            sv += 0.22 * Cw_o[ko + 19] * f0_supp
                    if ko - 12 >= 0:
                        sv -= 0.45 * Cw_o[ko - 12]
                    # Monophonic raw-fundamental floor: on a single-voice lead, true f0 is >= 45% of raw frame peak
                    # and never dominated (> 1.55x) by an octave above it!
                    is_sub_bleed = (raw_f0_o < c_col_pk_o * 0.45)
                    if ko + 12 < n_cqt_bins:
                        is_sub_bleed = is_sub_bleed | (raw_f0_o < C_oct[ko + 12, :T_oct] * 0.65)
                    H_sc[ko] = np.where(~is_sub_bleed, np.maximum(0.0, sv), 0.0)

                p_lo_o = float(librosa.hz_to_midi(fmin))
                p_hi_o = float(librosa.hz_to_midi(fmax))
                shifts_o = (-12.0, 0.0, 12.0, 24.0)
                n_st_o = len(shifts_o)
                v_frames = np.where(act_oct)[0]
                nv = len(v_frames)
                dp_o = np.full((nv, n_st_o), -1e9, dtype=np.float64)
                ptr_o = np.zeros((nv, n_st_o), dtype=np.int8)
                p_cands = np.zeros((nv, n_st_o), dtype=np.float64)
                emit_o = np.full((nv, n_st_o), -1e9, dtype=np.float64)
                for vi, tf in enumerate(v_frames):
                    p0 = float(midi_cont[tf])
                    for si, sh in enumerate(shifts_o):
                        pc = p0 + sh
                        p_cands[vi, si] = pc
                        ko = int(round(pc)) - obs_lo_p
                        if p_lo_o <= pc <= p_hi_o and 0 <= ko < n_cqt_bins:
                            emit_o[vi, si] = float(np.log(H_sc[ko, tf] + 1e-5)) + (0.20 if si == 1 else 0.0)
                dp_o[0] = emit_o[0]
                for vi in range(1, nv):
                    dt_f = int(v_frames[vi] - v_frames[vi - 1])
                    same_phrase = dt_f <= 20  # <= ~115 ms gap
                    for si in range(n_st_o):
                        if emit_o[vi, si] < -1e8:
                            continue
                        best_v = -1e12
                        best_pr = 1
                        pc_cur = p_cands[vi, si]
                        for pr in range(n_st_o):
                            if dp_o[vi - 1, pr] < -1e8:
                                continue
                            dp_st = abs(pc_cur - p_cands[vi - 1, pr])
                            if same_phrase:
                                pen = 0.0 if dp_st <= 4.5 else (-2.6 if dp_st >= 10.5 else -0.45)
                            else:
                                pen = 0.0 if dp_st <= 7.0 else -0.85
                            val = dp_o[vi - 1, pr] + pen + emit_o[vi, si]
                            if val > best_v:
                                best_v = val
                                best_pr = pr
                        dp_o[vi, si] = best_v
                        ptr_o[vi, si] = best_pr
                state = int(np.argmax(dp_o[-1]))
                for vi in range(nv - 1, -1, -1):
                    tf = int(v_frames[vi])
                    midi_cont[tf] = p_cands[vi, state]
                    if vi > 0:
                        state = int(ptr_o[vi, state])
        except Exception as _oct_exc:
            print(f"  [WARN] Viterbi octave-lock skipped on {name}: {_oct_exc}", flush=True)

    idx, n_f = 0, len(midi_cont)
    while idx < n_f:
        if not np.isnan(midi_cont[idx]):
            j = idx
            while j < n_f and not np.isnan(midi_cont[j]):
                j += 1
            if j - idx >= 5:
                midi_cont[idx:j] = median_filter(midi_cont[idx:j], size=3)
            idx = j
        else:
            idx += 1

    onset_frames = set()
    if onset_retrigger:
        oe = librosa.onset.onset_strength(y=mono, sr=SR, hop_length=hop)
        of = librosa.onset.onset_detect(
            onset_envelope=oe, sr=SR, hop_length=hop,
            wait=max(3, int(0.065 * SR / hop)), delta=retrigger_delta, backtrack=True,
        )
        onset_frames = set(int(x) for x in of)

    inst = pretty_midi.Instrument(program=program, is_drum=False, name=name)
    if use_pitch_bend:
        set_pitch_bend_range_rpn(inst, semitones=int(round(max_bend_st)), t=0.0)

    rms_active_vals = rms_db_arr[active]
    r_lo = float(np.percentile(rms_active_vals, 5)) if len(rms_active_vals) > 0 else -40.0
    r_hi = float(np.percentile(rms_active_vals, 98)) if len(rms_active_vals) > 0 else -10.0
    r_span = max(8.0, r_hi - r_lo)

    i = 0
    while i < n_f:
        if np.isnan(midi_cont[i]):
            i += 1
            continue
        start_i = i
        init_win = midi_cont[i : min(n_f, i + 4)]
        init_win = init_win[~np.isnan(init_win)]
        anchor = int(round(float(np.median(init_win))))
        i += 1
        while i < n_f:
            if np.isnan(midi_cont[i]):
                if i + 2 < n_f and not np.isnan(midi_cont[i + 2]) and abs(midi_cont[i + 2] - anchor) <= (max_bend_st if use_pitch_bend else 0.7):
                    midi_cont[i] = midi_cont[i - 1]
                    i += 1
                    continue
                break
            diff = abs(midi_cont[i] - anchor)
            dur_so_far = times[i] - times[start_i]
            if use_pitch_bend:
                if diff > (max_bend_st - 0.15) and dur_so_far >= min_note_s * 0.7:
                    break
            else:
                if diff > 0.72 and dur_so_far >= min_note_s * 0.7:
                    break
            if i in onset_frames and dur_so_far >= max(min_note_s, 0.085):
                prev_r = float(np.mean(rms_db_arr[max(start_i, i - 3) : i]))
                next_r = float(np.max(rms_db_arr[i : min(n_f, i + 3)]))
                if (next_r - prev_r) > 2.5 or diff > 0.65:
                    break
            i += 1

        t_start = float(times[start_i])
        t_end = float(times[min(n_f - 1, i)])
        if (t_end - t_start) < min_note_s:
            continue
        seg_p = midi_cont[start_i:i]
        seg_p = seg_p[~np.isnan(seg_p)]
        if len(seg_p) == 0:
            continue
        anchor = int(round(float(np.median(seg_p if not use_pitch_bend else seg_p[: max(3, len(seg_p) // 2)]))))
        anchor = int(np.clip(anchor, 21, 108))
        note_rms = float(np.percentile(rms_db_arr[start_i:i], 85))
        vel = int(np.clip(45 + 78 * (note_rms - r_lo) / r_span, 35, 125))
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=anchor, start=t_start, end=t_end))
        if use_pitch_bend:
            _pb_lim = min(1.15, float(max_bend_st))
            for k in range(start_i, i, 3):
                if np.isnan(midi_cont[k]):
                    continue
                _raw_d = float(midi_cont[k] - anchor)
                if abs(_raw_d) > min(1.35, float(max_bend_st)):
                    continue
                delta_st = float(np.clip(_raw_d, -_pb_lim, _pb_lim))
                pb_val = int(np.clip(round(delta_st / max_bend_st * 8191), -8192, 8191))
                inst.pitch_bends.append(pretty_midi.PitchBend(pitch=pb_val, time=float(times[k])))
            inst.pitch_bends.append(pretty_midi.PitchBend(pitch=0, time=max(t_start + 0.002, t_end - 0.002)))

    return inst


def transcribe_polyphonic_basic_pitch(
    wav_path: Path,
    name: str,
    program: int,
    fmin: float,
    fmax: float,
    onset_thresh: float = 0.44,
    frame_thresh: float = 0.28,
    min_note_ms: float = 70.0,
    gate_db: float = -45.0,
    max_poly: int = 6,
) -> pretty_midi.Instrument:
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    orig, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = to_mono(orig)
    pk = float(np.max(np.abs(mono)) + 1e-12)
    tmp_wav = wav_path.parent / f"_bp_tmp_{wav_path.name}"
    sf.write(str(tmp_wav), (mono / pk * 0.89).astype(np.float32), sr)
    try:
        _, _, note_events = predict(
            str(tmp_wav),
            model_or_model_path=ICASSP_2022_MODEL_PATH,
            onset_threshold=onset_thresh,
            frame_threshold=frame_thresh,
            minimum_note_length=min_note_ms,
            minimum_frequency=fmin,
            maximum_frequency=fmax,
            melodia_trick=True,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)

    hop = 512
    rms_arr = librosa.feature.rms(y=mono, frame_length=2048, hop_length=hop)[0]
    rms_db_arr = 20.0 * np.log10(rms_arr + 1e-12)
    p99_db = float(np.percentile(rms_db_arr, 99.5))
    eff_gate = max(gate_db, p99_db - 24.0)

    raw_notes = []
    for st, en, pitch, amp, _bends in note_events:
        if en - st < (min_note_ms / 1000.0):
            continue
        f0_i = max(0, int(st * sr / hop))
        f1_i = min(len(rms_db_arr), max(f0_i + 1, int(en * sr / hop)))
        loc_db = float(np.percentile(rms_db_arr[f0_i:f1_i], 80))
        if loc_db < eff_gate:
            continue
        t_end_eff = en
        for fi in range(f0_i + 1, f1_i):
            if rms_db_arr[fi] < eff_gate - 6.0:
                t_end_eff = max(st + min_note_ms / 1000.0, fi * hop / sr)
                break
        raw_notes.append([float(st), float(t_end_eff), int(pitch), float(amp), loc_db])

    raw_notes.sort(key=lambda r: (r[0], -r[3]))
    kept = []
    for cand in raw_notes:
        st, en, p, amp, ldb = cand
        drop = False
        for prev in kept[-18:]:
            if prev[1] > st + 0.02 and prev[0] < en - 0.02:
                if prev[2] == p and (st - prev[0]) < 0.06:
                    drop = True
                    break
                if (p - prev[2]) in (12, 19, 24) and abs(st - prev[0]) < 0.045 and amp < prev[3] * 0.62:
                    drop = True
                    break
        if not drop:
            kept.append(cand)

    final_notes = []
    if kept:
        clusters: List[List[list]] = [[kept[0]]]
        for r in kept[1:]:
            if r[0] - clusters[-1][0][0] <= 0.045:
                clusters[-1].append(r)
            else:
                clusters.append([r])
        for cl in clusters:
            cl.sort(key=lambda x: x[3], reverse=True)
            final_notes.extend(cl[:max_poly])

    inst = pretty_midi.Instrument(program=program, is_drum=False, name=name)
    if final_notes:
        ldbs = np.array([r[4] for r in final_notes])
        lo, hi = float(np.percentile(ldbs, 5)), float(np.percentile(ldbs, 98))
        span = max(8.0, hi - lo)
        for st, en, p, amp, ldb in sorted(final_notes, key=lambda r: (r[0], r[2])):
            vel = int(np.clip(45 + 75 * (ldb - lo) / span, 35, 122))
            inst.notes.append(pretty_midi.Note(velocity=vel, pitch=int(np.clip(p, 21, 108)), start=st, end=en))
    return inst


def transcribe_polyphonic_whitened_nmf(
    wav_path: Path,
    name: str,
    program: int,
    fmin: float,
    fmax: float,
    max_poly: int = 6,
    soft_keys: bool = False,
) -> pretty_midi.Instrument:
    """
    First-Principles Spectral-Whitened Adaptive Harmonic CQT-NMF Polyphonic Transcriber (CUDA/CPU):
      - 36-bin tuning-locked CQT with +/-1 semitone filter-skirt suppression.
      - Chorus-immune 180 ms pitch-flux regime classifier (distinguishes staccato riffs from sidechain-pumped pads).
      - Smooth 1.5-octave formant pre-whitening lifts HPF-attenuated fundamentals so brass/sawtooth H2/H3 formants
        never steal fundamental pitch identity.
      - Alternating KL-NMF jointly learns stem-specific H1..H8 harmonic overtone template & sparse note activations.
      - Sustained-pad gap bridging (<=200 ms across sidechain dips) vs sharp staccato onset/valley decoding.
    """
    import torch
    from scipy.ndimage import uniform_filter1d

    orig, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = to_mono(orig)
    inst = pretty_midi.Instrument(program=program, is_drum=False, name=name)
    if len(mono) < sr // 2 or rms_db(mono) < -72.0:
        return inst

    p_min = int(np.clip(round(librosa.hz_to_midi(max(32.0, float(fmin)))), 24, 72))
    p_max = int(np.clip(round(librosa.hz_to_midi(min(4200.0, float(fmax)))), p_min + 12, 98))
    obs_min = max(24, p_min)
    obs_max = min(108, p_max + 24)
    n_obs = obs_max - obs_min + 1
    n_p = p_max - p_min + 1

    # Estimate global tuning on loudest active region for exact bin centering
    tun = float(librosa.estimate_tuning(y=mono, sr=sr))
    hop = int(round(0.010 * sr))  # 10 ms frame resolution
    hop_s = hop / float(sr)
    fmin_hz = 440.0 * (2.0 ** ((obs_min - 69.0 + tun) / 12.0))
    # O(1)-RAM chunked 36-bin CQT (32s chunks with 2s overlap -> ~120 MiB peak instead of 3.17 GiB OOM!)
    _fmin_c36 = fmin_hz * (2.0 ** (-1.0 / 36.0))
    _n_bins_c36 = n_obs * 3
    _tot_fr = (len(mono) // hop) + 1
    _chunk_fr = int(round(32.0 / hop_s))
    _ov_fr = int(round(2.0 / hop_s))
    if _tot_fr <= _chunk_fr + _ov_fr:
        C36 = np.abs(
            librosa.cqt(
                mono,
                sr=sr,
                hop_length=hop,
                fmin=_fmin_c36,
                n_bins=_n_bins_c36,
                bins_per_octave=36,
            )
        ).astype(np.float32)
    else:
        C36 = np.zeros((_n_bins_c36, _tot_fr), dtype=np.float32)
        _f0 = 0
        while _f0 < _tot_fr:
            _f1 = min(_tot_fr, _f0 + _chunk_fr)
            _pad_l = min(_f0, _ov_fr)
            _pad_r = min(_tot_fr - _f1, _ov_fr)
            _s0 = (_f0 - _pad_l) * hop
            _s1 = min(len(mono), (_f1 + _pad_r) * hop + hop)
            _sub = np.abs(
                librosa.cqt(
                    mono[_s0:_s1],
                    sr=sr,
                    hop_length=hop,
                    fmin=_fmin_c36,
                    n_bins=_n_bins_c36,
                    bins_per_octave=36,
                )
            ).astype(np.float32)
            _want = _f1 - _f0
            _avail = max(0, min(_want, _sub.shape[1] - _pad_l))
            if _avail > 0:
                C36[:, _f0 : _f0 + _avail] = _sub[:, _pad_l : _pad_l + _avail]
            _f0 = _f1
    T = int(C36.shape[1])
    if T < 8:
        return inst

    # 1. High-resolution 36-bin peak extraction (suppresses +/-1 st CQT skirt bleed)
    c_max3 = np.maximum(np.maximum(C36[0::3], C36[1::3]), C36[2::3])
    X_sharp = c_max3.copy()
    for o in range(n_obs):
        nb = np.zeros(T, dtype=np.float32)
        if o > 0:
            nb = np.maximum(nb, c_max3[o - 1])
        if o + 1 < n_obs:
            nb = np.maximum(nb, c_max3[o + 1])
        c_mid = C36[3 * o + 1]
        c_lo = C36[3 * o]
        c_hi = C36[3 * o + 2]
        is_c36_pk = (c_mid >= c_lo * 0.92) & (c_mid >= c_hi * 0.92)
        skirt_m = (~is_c36_pk) & (c_max3[o] < nb * 0.72)
        X_sharp[o] = np.where(skirt_m, c_max3[o] * 0.05, c_max3[o])

    # 2. Active frame mask
    w20 = max(64, int(0.020 * sr))
    cs = np.concatenate([[0.0], np.cumsum(mono.astype(np.float64) ** 2)])
    idx = np.clip((np.arange(T) * hop).astype(int), 0, max(0, len(mono) - w20 - 1))
    rms_db_arr = 20.0 * np.log10(np.sqrt(np.maximum((cs[idx + w20] - cs[idx]) / w20, 1e-15)) + 1e-12)
    act_any = rms_db_arr > -70.0
    if int(np.sum(act_any)) < 8:
        return inst
    p95_rms = float(np.percentile(rms_db_arr[act_any], 95))
    # On ultra-quiet fade-in / shimmer stems (p95 < -30 dB), preserve soft tonal entries down to -34 dB below p95
    _rel_act_db = 34.0 if p95_rms < -30.0 else 28.0
    frame_act = rms_db_arr >= max(-68.0 if p95_rms < -30.0 else -66.0, p95_rms - _rel_act_db)
    if int(np.sum(frame_act)) < 8:
        return inst

    # 3. Chorus-immune 180 ms smoothed pitch-flux regime classifier
    X_med18 = uniform_filter1d(X_sharp, size=18, axis=1)
    Xn18 = X_med18 / (np.linalg.norm(X_med18, axis=0, keepdims=True) + 1e-8)
    step_c = 15
    if T > step_c and int(np.sum(frame_act)) > 25:
        p_dist = 1.0 - np.sum(Xn18[:, :-step_c] * Xn18[:, step_c:], axis=0)
        act_d = frame_act[:-step_c] & frame_act[step_c:]
        pks_c, _ = find_peaks(np.where(act_d, p_dist, 0.0), height=0.22, distance=14)
        act_s = max(0.5, float(np.sum(frame_act)) * hop_s)
        chord_change_rate = len(pks_c) / act_s
        med_p_dist = float(np.median(p_dist[act_d])) if np.any(act_d) else 0.0
        r_act = rms_db_arr[act_any]
        pocket_db = float(np.percentile(r_act, 90) - np.percentile(r_act, 25)) if len(r_act) > 20 else 6.0
    else:
        chord_change_rate, med_p_dist, pocket_db = 1.0, 0.1, 8.0

    is_stacc = (chord_change_rate >= 2.0) or (med_p_dist >= 0.26 and pocket_db >= 10.0)
    is_sust_pad = (not is_stacc) and (med_p_dist < 0.24)

    # 4. Smooth formant pre-whitening (lifts HPF-attenuated fundamentals & flattens resonant filter peaks!)
    # Measure active spectral brightness FIRST so bright/resonant clavs & analog synth plucks
    # (where resonant filter peaks at 800-2500 Hz boost H2..H7 by +10..16 dB above H1!) get full
    # +-12 dB formant pre-whitening instead of clipping at +-5..6 dB and spawning 5-note harmonic clusters.
    _obs_midis = np.arange(obs_min, obs_max + 1, dtype=np.float32)
    _obs_hz = 440.0 * (2.0 ** ((_obs_midis - 69.0) / 12.0))
    _sp_act = np.mean(X_sharp[:, frame_act], axis=1) + 1e-9
    _e_lo_br = float(np.sum(_sp_act[(_obs_hz >= 130.0) & (_obs_hz < 800.0)] ** 2)) + 1e-12
    _e_hi_br = float(np.sum(_sp_act[_obs_hz >= 800.0] ** 2)) + 1e-12
    _is_bright_harm = bool((_e_hi_br / _e_lo_br) >= 0.85)

    spec_mean = np.percentile(X_sharp[:, frame_act], 85, axis=1) + 1e-7
    spec_db = 20.0 * np.log10(spec_mean)
    env_db = gaussian_filter1d(spec_db, sigma=7.0, mode="nearest")
    aud_bins = spec_db > (float(spec_db.max()) - 32.0)
    med_env = float(np.median(env_db[aud_bins])) if np.any(aud_bins) else float(np.median(env_db))
    _w_lo, _w_hi = (-12.0, 12.0) if (_is_bright_harm and not soft_keys) else (-5.0, 6.0)
    corr_db = np.clip(med_env - env_db, _w_lo, _w_hi)
    aud_w = np.clip((spec_db - (float(spec_db.max()) - 30.0)) / 10.0, 0.0, 1.0)
    whiten_gain = (10.0 ** ((corr_db * aud_w) / 20.0)).astype(np.float32)
    X_w = X_sharp * whiten_gain[:, None]
    X_in = uniform_filter1d(X_w, size=7, axis=1) if is_sust_pad else X_w

    # 5. Peak-centered initial harmonic profile H1..H8
    H_OFFS = (0, 12, 19, 24, 28, 31, 34, 36)
    n_h = len(H_OFFS)
    h_ratios: List[List[float]] = [[] for _ in range(n_h)]
    act_indices = np.where(frame_act)[0]
    stride_h = max(1, len(act_indices) // 450)
    for t_i in act_indices[::stride_h]:
        col = X_in[:, t_i]
        cmax = float(col.max())
        if cmax < 1e-6:
            continue
        pks_o = [
            o for o in range(n_obs)
            if col[o] >= cmax * 0.35
            and (o == 0 or col[o] >= col[o - 1])
            and (o == n_obs - 1 or col[o] >= col[o + 1])
        ]
        if not pks_o:
            continue
        o0 = pks_o[0]
        v0 = float(col[o0])
        for hi, off in enumerate(H_OFFS):
            if o0 + off < n_obs:
                lo_i = max(0, o0 + off - 1)
                hi_i = min(n_obs, o0 + off + 2)
                val_h = float(np.max(col[lo_i:hi_i])) if hi > 0 else v0
                h_ratios[hi].append(min(2.2 if _is_bright_harm else 1.5, val_h / (v0 + 1e-9)))
    h_init_caps = (1.0, 1.65, 1.50, 1.35, 1.15, 0.95, 0.78, 0.62) if _is_bright_harm else (1.0, 1.05, 1.05, 1.05, 1.05, 1.05, 1.05, 1.05)
    h_init = [1.0]
    for hi in range(1, n_h):
        if len(h_ratios[hi]) >= 8:
            h_init.append(float(np.clip(float(np.percentile(h_ratios[hi], 50)), 0.05, h_init_caps[hi])))
        else:
            h_init.append(max(0.03, (0.76 if _is_bright_harm else 0.62) ** hi))

    M = np.zeros((n_h, n_obs, n_p), dtype=np.float32)
    for k in range(n_p):
        p_abs = p_min + k
        for hi, off in enumerate(H_OFFS):
            ob = (p_abs + off) - obs_min
            if 0 <= ob < n_obs:
                M[hi, ob, k] = 1.0

    # 6. GPU/CPU Alternating KL-NMF (runs only on active frames to save memory & time!)
    # Process full timeline in GPU (n_obs <= 85, T <= 30,000 is only ~10 MB float32!)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with _FCPE_CUDA_LOCK:
        X_t = torch.from_numpy(X_in).to(dev)
        nz_x = X_t[X_t > 1e-6]
        x_scale = float(torch.quantile(nz_x[: min(len(nz_x), 200000)], 0.95).item()) if len(nz_x) > 0 else 1.0
        X_t = X_t / max(x_scale, 1e-6)
        M_t = torch.from_numpy(M).to(dev)

        h_anchor = torch.tensor(h_init, dtype=torch.float32, device=dev)
        h_w = h_anchor.clone()
        h_cap_vals = [1.0, 1.85, 1.65, 1.45, 1.25, 1.00, 0.80, 0.65] if _is_bright_harm else [1.0, 1.20, 1.00, 0.85, 0.70, 0.55, 0.42, 0.32]
        h_cap = torch.tensor(h_cap_vals, dtype=torch.float32, device=dev)
        h_lo = torch.maximum(torch.full_like(h_cap, 0.02), h_anchor * 0.72)
        h_lo[0] = 1.0

        W = torch.einsum("h,hop->op", h_w, M_t)
        A = torch.clamp((W.T @ X_t) / (W.sum(dim=0, keepdim=True).T + 1e-4), min=1e-4)

        p_cost = torch.linspace(1.00, 1.12 if _is_bright_harm else 1.06, n_p, device=dev).unsqueeze(1)
        lam_l1 = (0.14 if is_stacc else 0.14) * p_cost
        lam_sm = 0.03 if is_stacc else (0.45 if is_sust_pad else 0.18)
        eps = 1e-6

        with torch.no_grad():
            for it in range(55):
                W = torch.einsum("h,hop->op", h_w, M_t) + eps
                X_hat = W @ A + eps
                ratio = X_t / X_hat
                num_A = W.T @ ratio
                den_A = W.sum(dim=0, keepdim=True).T + lam_l1
                if lam_sm > 0.0 and it >= 6:
                    A_nb = torch.zeros_like(A)
                    A_nb[:, 1:-1] = 0.5 * (A[:, :-2] + A[:, 2:])
                    A_nb[:, 0] = A[:, 1]
                    A_nb[:, -1] = A[:, -2]
                    num_A = num_A + lam_sm * (A_nb / (A + 0.03))
                    den_A = den_A + lam_sm
                A = torch.clamp(A * (num_A / (den_A + eps)), min=0.0)

                if 6 <= it < 38:
                    # Sample active columns for fast H update on long songs
                    col_idx = torch.from_numpy(act_indices[:: max(1, len(act_indices) // 2000)]).to(dev)
                    MA = torch.einsum("hop,pt->hot", M_t, A[:, col_idx])
                    num_h = (MA * ratio[:, col_idx].unsqueeze(0)).sum(dim=(1, 2))
                    den_h = MA.sum(dim=(1, 2)) + eps
                    h_new = h_w * (num_h / den_h)
                    h_new = h_new / (h_new[0] + eps)
                    _h_blend = 0.80 if (_is_bright_harm and not soft_keys) else 0.60
                    h_new = _h_blend * h_new + (1.0 - _h_blend) * h_anchor
                    h_w = torch.minimum(torch.maximum(h_new, h_lo), h_cap)
                    h_w[0] = 1.0

            W_fin = torch.einsum("h,hop->op", h_w, M_t) + eps
            for _ in range(25):
                X_hat = W_fin @ A + eps
                A = A * ((W_fin.T @ (X_t / X_hat)) / (W_fin.sum(dim=0, keepdim=True).T + lam_l1 * 1.6 + eps))

        A_np = A.detach().cpu().numpy()
        h_fin_np = h_w.detach().cpu().numpy()
        del X_t, M_t, W, W_fin, A, h_w, h_anchor
        if dev == "cuda":
            torch.cuda.empty_cache()

    # 7. RAW-CQT Fundamental evidence guard (blocks -12/-24 st subharmonic template stealing!)
    #    + adjacent-semitone NMS + physics-based harmonic-overtone residual suppression
    X_raw_fund = X_sharp[(p_min - obs_min) : (p_max - obs_min + 1), :]
    x_col_pk = np.max(X_sharp, axis=0, keepdims=True) + 1e-8
    xrf_nz = X_raw_fund[X_raw_fund > 1e-6]
    xrf_p95 = float(np.percentile(xrf_nz, 95)) if len(xrf_nz) > 0 else 1.0
    raw_ok = (X_raw_fund >= xrf_p95 * 0.045) & (X_raw_fund >= x_col_pk * 0.08) & frame_act[None, :]
    for k in range(n_p):
        ob_h2 = (p_min + k + 12) - obs_min
        if 0 <= ob_h2 < n_obs:
            # Subharmonic phantom: purported f0 is > 17 dB weaker than its H2 octave above and < -16 dB of frame peak
            sub_ph = (X_raw_fund[k] < X_sharp[ob_h2] * 0.14) & (X_raw_fund[k] < x_col_pk[0] * 0.16)
            raw_ok[k] &= ~sub_ph
    A_np = np.where(raw_ok, A_np, 0.0)

    # Strict local-maximum +/-1 semitone NMS: suppresses chorus/unison/vibrato detune skirts
    # (which leak 55-88% into p+/-1 bins) while still permitting true equal-loudness (>=94%) jazz m2 clusters!
    nms_thr = 0.94
    A_nms = A_np.copy()
    for k in range(n_p):
        nb = np.zeros(T, dtype=np.float32)
        if k > 0:
            nb = np.maximum(nb, A_np[k - 1])
        if k + 1 < n_p:
            nb = np.maximum(nb, A_np[k + 1])
        A_nms[k] = np.where(A_np[k] < nb * nms_thr, 0.0, A_np[k])
    A_np = A_nms

    # Physics-based harmonic-overtone residual guard (replaces blind octave-double deletion):
    # Suppresses screaming H2..H7 overtone ghosts (e.g. G4/D5/B5/F6 generated by a single bright sawtooth G3)
    # whenever active lower fundamentals explain >= 82% of the candidate's activation via learned W_fin.
    # NOTE: Never gate on `X[p+12]` ("own H2") because 2*(k*f0) == 2k*f0 is ALWAYS present for sawtooth waves!
    if is_stacc or _is_bright_harm:
        A_ov = A_np.copy()
        for k in range(12, n_p):
            p_abs = p_min + k
            # Predicted upper-harmonic energy at pitch `p_abs` coming from all active lower fundamentals
            harm_pred = np.zeros(T, dtype=np.float32)
            for hi in range(1, n_h):
                k_lo = k - H_OFFS[hi]
                if k_lo >= 0:
                    harm_pred += A_np[k_lo] * float(h_fin_np[hi])
            # Stronger threshold for octave/5th in mid-register (0.95) vs upper-register >= E5/76 (0.72)
            ov_ratio = 0.72 if p_abs >= 76 else 0.95
            ov_ghost = harm_pred >= (A_np[k] * ov_ratio)
            A_ov[k] = np.where(ov_ghost, 0.0, A_ov[k])
        A_np = A_ov

    a_nz = A_np[A_np > 1e-5]
    if len(a_nz) == 0:
        return inst
    g_p95 = float(np.percentile(a_nz, 95))
    fmax_col = np.max(A_np, axis=0) + 1e-12
    # Never hard-cap polyphonic staccato chords to 2 voices: funky clav/synth/guitar chords use 3-6 voices!
    rel_thr = 0.28 if is_stacc else 0.24
    glob_thr = g_p95 * (0.09 if is_stacc else 0.08)

    on_mask = np.zeros((n_p, T), dtype=bool)
    eff_poly = max_poly
    for t_i in range(T):
        if not frame_act[t_i]:
            continue
        col = A_np[:, t_i]
        cand = np.where((col >= glob_thr) & (col >= fmax_col[t_i] * rel_thr))[0]
        if len(cand) > eff_poly:
            cand = cand[np.argsort(col[cand])[-eff_poly:]]
        on_mask[cand, t_i] = True

    med_k = 3 if is_stacc else (11 if is_sust_pad else 5)
    for k in range(n_p):
        if np.any(on_mask[k]):
            on_mask[k] = median_filter(on_mask[k].astype(np.int8), size=med_k).astype(bool)
            if is_sust_pad:
                lane = on_mask[k]
                i = 0
                while i < T:
                    if lane[i]:
                        j = i + 1
                        while j < T and lane[j]:
                            j += 1
                        m = j
                        while m < min(T, j + 20) and not lane[m]:
                            m += 1
                        if m < min(T, j + 20) and lane[m]:
                            lane[j:m] = True
                            continue
                        i = j
                    else:
                        i += 1
                on_mask[k] = lane

    # Post-median / post-bridge mutual-exclusion on adjacent semitones:
    # prevents sustained-pad gap bridging or median filtering from creating false minor-2nd rubs
    # across chord transitions or chorus detune skirts (preserves true >=88% equal-strength m2 clusters).
    for k in range(n_p - 1):
        both = on_mask[k] & on_mask[k + 1]
        if np.any(both):
            idx_b = np.where(both)[0]
            a0 = A_np[k, idx_b]
            a1 = A_np[k + 1, idx_b]
            kill0 = a0 < a1 * 0.88
            kill1 = a1 < a0 * 0.88
            on_mask[k, idx_b[kill0]] = False
            on_mask[k + 1, idx_b[kill1]] = False

    min_dur_s = 0.045 if is_stacc else (0.160 if is_sust_pad else 0.070)
    retrig_dip = 3.2 if is_stacc else (99.0 if is_sust_pad else 5.5)
    raw_out: List[Tuple[float, float, int, int, float]] = []
    log_lo = float(np.log10(glob_thr + 1e-6))
    log_span = max(0.5, float(np.log10(g_p95 + 1e-6)) - log_lo)
    for k in range(n_p):
        p = p_min + k
        lane = on_mask[k]
        if not np.any(lane):
            continue
        amp_db = 20.0 * np.log10(A_np[k] + 1e-12)
        i = 0
        while i < T:
            if not lane[i]:
                i += 1
                continue
            j = i + 1
            while j < T and lane[j]:
                if retrig_dip < 50.0 and j - i >= 5 and j + 2 < T:
                    pre = float(np.max(amp_db[max(i, j - 8) : j]))
                    val = float(np.min(amp_db[max(i, j - 2) : j + 1]))
                    pst = float(np.max(amp_db[j : min(T, j + 4)]))
                    if (pre - val) >= retrig_dip and (pst - val) >= retrig_dip:
                        break
                j += 1
            if (j - i) * hop_s >= min_dur_s:
                pk_a = float(np.percentile(A_np[k, i:j], 85))
                vel = int(np.clip(45 + 78 * (float(np.log10(pk_a + 1e-6)) - log_lo) / log_span, 35, 124))
                raw_out.append((round(i * hop_s, 4), round(j * hop_s, 4), int(p), vel, pk_a))
            i = j

    # Final note-level minor-2nd clash suppressor (catches any residual overlap >= 35 ms where one note is a weaker skirt)
    raw_out.sort(key=lambda r: -r[4])
    kept_out: List[Tuple[float, float, int, int, float]] = []
    for st_t, en_t, p_v, vel_v, pk_a in raw_out:
        drop_n = False
        for k_st, k_en, k_p, _, k_pk in kept_out:
            if abs(p_v - k_p) == 1:
                ov = min(en_t, k_en) - max(st_t, k_st)
                if ov >= 0.035 and pk_a < k_pk * 0.88:
                    # Trim non-overlapping remainder if substantial, otherwise drop skirt completely
                    if st_t < k_st - min_dur_s:
                        en_t = min(en_t, round(k_st - 0.005, 4))
                    elif en_t > k_en + min_dur_s:
                        st_t = max(st_t, round(k_en + 0.005, 4))
                    else:
                        drop_n = True
                        break
        if (not drop_n) and (en_t - st_t) >= min_dur_s:
            kept_out.append((st_t, en_t, p_v, vel_v, pk_a))

    # Physics-based Simultaneous Harmonic-Series Cluster Collapse (non-soft-keys bright/staccato stems):
    # A single bright resonant sawtooth/sub-osc/clavinet note (e.g. G3 or C5) often has:
    #   (A) A steep HPF that attenuates H1 below detection while boosting H2/H3/H5/H7 (+0/+7/+16/+22 above H2),
    #       so NMF emits {G4, D5, B5, F6} or {G#4, D#5, C6} instead of one G3 / G#3 note; AND/OR
    #   (B) An octave-stacked / sub-oscillator spectrum (`h_init[1] >= 1.10`) or resonant peak boosting H2..H7
    #       above H1, causing NMF to emit 2-5 simultaneous fake notes locked to the exact same onset/release.
    # Reconstructing missing-fundamental clusters and collapsing locked harmonic stacks into their true
    # fundamental (preserving max velocity!) eliminates out-of-key H5/H7 ghosts (B5/F#6/F6/C6) & double-octaves
    # while leaving genuine two-hand chords (+3/+4/+7/+10/+11/+14) and soft_keys (Rhodes/piano) 100% untouched!
    if (not soft_keys) and (_is_bright_harm or is_stacc) and len(kept_out) >= 2:
        # Pass A: Missing-Fundamental H2+H3+H5+H7 Reconstruction (p0 = H2 -> reconstruct p_fund = p0 - 12)
        _p_counts: Dict[int, int] = {}
        for _r in kept_out:
            _p_counts[_r[2]] = _p_counts.get(_r[2], 0) + 1
        _ord_mf = sorted(kept_out, key=lambda r: (r[2], r[0]))
        _alive_mf = [True] * len(_ord_mf)
        _p_mf = [r[2] for r in _ord_mf]
        _v_mf = [r[3] for r in _ord_mf]
        _en_mf = [r[1] for r in _ord_mf]
        _MF_ODD = (16, 22)              # H5 (+28-12) and H7 (+34-12) above H2 -> unmistakable missing-fundamental markers
        _MF_ALL = (7, 12, 16, 19, 22)   # H3, H4, H5, H6, H7 above H2
        for _i, (_st0, _en0, _p0, _v0, _pk0) in enumerate(_ord_mf):
            if not _alive_mf[_i]:
                continue
            _pf = _p0 - 12
            if _pf < p_min:
                continue
            # Do not reconstruct if p_fund already exists at this onset
            if any(
                _alive_mf[_k] and _p_mf[_k] == _pf and abs(_ord_mf[_k][0] - _st0) <= 0.055
                for _k in range(len(_ord_mf))
            ):
                continue
            _mf_all_hits: List[int] = []
            _mf_odd_hits: List[int] = []
            for _j in range(_i + 1, len(_ord_mf)):
                if not _alive_mf[_j]:
                    continue
                _st1, _en1, _p1, _v1, _pk1 = _ord_mf[_j]
                _dp = _p1 - _p0
                if _dp > 24:
                    break
                if _dp not in _MF_ALL:
                    continue
                if abs(_st1 - _st0) > 0.042:
                    continue
                _d1 = max(1e-4, _en1 - _st1)
                _ov = min(_en0, _en1) - max(_st0, _st1)
                if _ov < 0.45 * _d1 or _en1 > _en0 + 0.065:
                    continue
                _mf_all_hits.append(_j)
                if _dp in _MF_ODD:
                    _mf_odd_hits.append(_j)
            if _mf_odd_hits and (len(_mf_all_hits) >= 2 or _p_counts.get(_pf, 0) >= 5):
                _p_mf[_i] = _pf
                for _jm in _mf_all_hits:
                    _alive_mf[_jm] = False
                    _v_mf[_i] = max(_v_mf[_i], _v_mf[_jm])
                    _en_mf[_i] = max(_en_mf[_i], min(_en0 + 0.060, _ord_mf[_jm][1]))
        kept_out = [
            (_ord_mf[_i][0], _en_mf[_i], _p_mf[_i], _v_mf[_i], _ord_mf[_i][4])
            for _i in range(len(_ord_mf))
            if _alive_mf[_i]
        ]

        # Pass B: Bottom-Up Simultaneous Harmonic-Series Collapse Above p0
        _ord = sorted(kept_out, key=lambda r: (r[2], r[0]))  # lowest pitch first
        _alive = [True] * len(_ord)
        _vels = [r[3] for r in _ord]
        _HIGH_H_OFFS = (24, 28, 31, 34)  # H4, H5, H6, H7 (never simultaneous chord tones in 100ms resonant plucks)
        _MID_H_OFFS = (12, 19)           # H2, H3 (collapse when part of a proven multi-harmonic / octave-stacked series)
        _is_oct_stacked = bool(_is_bright_harm and len(h_init) > 1 and float(h_init[1]) >= 1.10)
        for _i, (_st0, _en0, _p0, _v0, _pk0) in enumerate(_ord):
            if not _alive[_i]:
                continue
            _hi_hits: List[int] = []
            _mid_hits: List[int] = []
            _h2_hits: List[int] = []
            for _j in range(_i + 1, len(_ord)):
                if not _alive[_j]:
                    continue
                _st1, _en1, _p1, _v1, _pk1 = _ord[_j]
                _dp = _p1 - _p0
                if _dp > 36:
                    break
                if _dp not in _HIGH_H_OFFS and _dp not in _MID_H_OFFS:
                    continue
                if abs(_st1 - _st0) > 0.038:
                    continue
                _d1 = max(1e-4, _en1 - _st1)
                _ov = min(_en0, _en1) - max(_st0, _st1)
                if _ov < 0.45 * _d1 or _en1 > _en0 + 0.060:
                    continue
                if _dp in _HIGH_H_OFFS:
                    _hi_hits.append(_j)
                elif abs(_st1 - _st0) <= 0.032 and _en1 <= _en0 + 0.055:
                    _mid_hits.append(_j)
                    if _dp == 12 and _ov >= 0.55 * _d1:
                        _h2_hits.append(_j)
            # Collapse all locked H4..H7 overtones into p0
            for _jh in _hi_hits:
                _alive[_jh] = False
                _vels[_i] = max(_vels[_i], _vels[_jh])
            # Collapse locked H2/H3 when part of a proven multi-harmonic stack (H4..H7 present OR both H2+H3!)
            if _hi_hits or len(_mid_hits) >= 2:
                for _jm in _mid_hits:
                    _alive[_jm] = False
                    _vels[_i] = max(_vels[_i], _vels[_jm])
            # On octave-stacked / sub-oscillator bright synths (measured H2 >= 1.10 * H1), collapse locked
            # simultaneous H2 (+12 st) into p0 so every note doesn't double-trigger +1 oct on top of the synth!
            elif _is_oct_stacked and _h2_hits:
                for _j2 in _h2_hits:
                    _alive[_j2] = False
                    _vels[_i] = max(_vels[_i], _vels[_j2])
        kept_out = [
            (_ord[_i][0], _ord[_i][1], _ord[_i][2], _vels[_i], _ord[_i][4])
            for _i in range(len(_ord))
            if _alive[_i]
        ]

    for st_t, en_t, p_v, vel_v, _ in sorted(kept_out, key=lambda r: (r[0], r[2])):
        inst.notes.append(pretty_midi.Note(velocity=vel_v, pitch=int(np.clip(p_v, 21, 108)), start=st_t, end=en_t))
    return inst


def merge_same_pitch_retriggers(
    notes: List[pretty_midi.Note], max_gap_s: float = 0.070, vel_ratio_preserve_rehit: float = 1.45
) -> List[pretty_midi.Note]:
    by_p: Dict[int, List[pretty_midi.Note]] = {}
    for n in sorted(notes, key=lambda x: (x.start, x.end)):
        by_p.setdefault(n.pitch, []).append(copy.deepcopy(n))
    out: List[pretty_midi.Note] = []
    for _, plist in by_p.items():
        cur = plist[0]
        for nxt in plist[1:]:
            gap = nxt.start - cur.end
            is_accented = gap >= 0.028 and nxt.velocity >= cur.velocity * vel_ratio_preserve_rehit and (cur.end - cur.start) >= 0.075
            if gap <= max_gap_s and not is_accented:
                cur.end = max(cur.end, nxt.end)
                cur.velocity = max(cur.velocity, nxt.velocity)
            else:
                out.append(cur)
                cur = nxt
        out.append(cur)
    out.sort(key=lambda x: (x.start, x.pitch))
    return out


def apply_midi_hygiene(
    inst: pretty_midi.Instrument, dry_wav: Path, mode: str, slug: str, min_pitch: int, max_pitch: int
) -> pretty_midi.Instrument:
    """Built-in V6.2 MIDI tightening: kills octave spikes, re-triggers, overtone ghosts, and auto-aligns onset lag."""
    if not inst.notes:
        return inst
    out = pretty_midi.Instrument(program=inst.program, is_drum=False, name=inst.name)
    out.control_changes = list(inst.control_changes)
    out.pitch_bends = copy.deepcopy(inst.pitch_bends)

    ns = [copy.deepcopy(n) for n in sorted(inst.notes, key=lambda x: (x.start, x.pitch)) if min_pitch <= n.pitch <= max_pitch]

    if mode == "mono":
        # 1. Suppress isolated short octave-jump glitches
        cleaned: List[pretty_midi.Note] = []
        for i, cur in enumerate(ns):
            dur = cur.end - cur.start
            prev_p = cleaned[-1].pitch if cleaned else None
            next_p = ns[i + 1].pitch if (i + 1) < len(ns) else None
            if dur < 0.105 and prev_p is not None and next_p is not None:
                if abs(cur.pitch - prev_p) >= 10 and abs(cur.pitch - next_p) >= 10:
                    if cur.start - cleaned[-1].end < 0.06:
                        cleaned[-1].end = max(cleaned[-1].end, cur.end)
                    continue
            if slug == "bass" and dur < 0.068 and prev_p is not None and (cur.pitch - prev_p) >= 12:
                continue
            cleaned.append(cur)
        ns = merge_same_pitch_retriggers(cleaned, max_gap_s=0.048, vel_ratio_preserve_rehit=1.35)
        ns = [n for n in ns if not ((n.end - n.start) < 0.055 and n.velocity < 88)]
        # Enforce strict monophonic non-overlap
        ns.sort(key=lambda x: x.start)
        for k in range(len(ns) - 1):
            if ns[k].end > ns[k + 1].start - 0.005:
                ns[k].end = max(ns[k].start + 0.045, ns[k + 1].start - 0.005)
    else:
        # Polyphonic hygiene: merge re-triggers + drop upper harmonic overtone ghosts + align chord clusters
        ns = merge_same_pitch_retriggers(ns, max_gap_s=0.072, vel_ratio_preserve_rehit=1.55)
        soft_upper = min(max_pitch - 6, 78)
        kept = []
        for n in ns:
            ghost = False
            if n.pitch > soft_upper:
                for o in ns:
                    if o is not n and (n.pitch - o.pitch) in (12, 19, 24):
                        ov = min(n.end, o.end) - max(n.start, o.start)
                        if ov > 0.03 and o.velocity >= n.velocity * 0.72:
                            ghost = True
                            break
            if not ghost:
                kept.append(n)
        # Tighten chord attack alignment within 42ms
        if kept:
            kept.sort(key=lambda x: (x.start, -x.velocity))
            clusters: List[List[pretty_midi.Note]] = [[kept[0]]]
            for n in kept[1:]:
                if n.start - clusters[-1][0].start <= 0.042:
                    clusters[-1].append(n)
                else:
                    clusters.append([n])
            aligned: List[pretty_midi.Note] = []
            for cl in clusters:
                if len(cl) == 1:
                    if (cl[0].end - cl[0].start) >= 0.075 or cl[0].velocity >= 56:
                        aligned.append(cl[0])
                else:
                    w = np.array([max(1, n.velocity) for n in cl], dtype=np.float64)
                    t_anc = float(np.sum([n.start * wi for n, wi in zip(cl, w)]) / np.sum(w))
                    best_by_p: Dict[int, pretty_midi.Note] = {}
                    for n in cl:
                        n.start = t_anc
                        if n.end <= n.start + 0.055:
                            n.end = n.start + 0.085
                        if n.pitch in best_by_p:
                            best_by_p[n.pitch].end = max(best_by_p[n.pitch].end, n.end)
                            best_by_p[n.pitch].velocity = max(best_by_p[n.pitch].velocity, n.velocity)
                        else:
                            best_by_p[n.pitch] = n
                    aligned.extend(best_by_p.values())
            ns = sorted(aligned, key=lambda x: (x.start, x.pitch))

    # Automatic onset-lag alignment against dry stem (conservative 80% shift capped at +-28ms)
    if ns and mode == "mono":
        ref = to_mono(sf.read(str(dry_wav), dtype="float32", always_2d=True)[0])
        hop = 512
        rms_r = librosa.feature.rms(y=ref, frame_length=2048, hop_length=hop)[0]
        act_mask = rms_r > max(10.0 ** (-48.0 / 20.0), float(np.percentile(rms_r, 99.5)) * 0.14)
        oe_r = librosa.onset.onset_strength(y=ref, sr=SR, hop_length=hop)
        ref_on_f = librosa.onset.onset_detect(onset_envelope=oe_r, sr=SR, hop_length=hop, wait=4, delta=0.14)
        ref_on_t = np.array([f * hop / SR for f in ref_on_f if f < len(act_mask) and act_mask[f]])
        est_on_t = np.array([n.start for n in ns])
        lags = []
        for rt in ref_on_t:
            d = np.abs(est_on_t - rt)
            bi = int(np.argmin(d))
            if d[bi] <= 0.080:
                lags.append(est_on_t[bi] - rt)
        if len(lags) >= 5:
            med_lag = float(np.median(lags))
            max_shift = 0.055 if slug == "bass" else 0.035
            shift_s = float(np.clip(-med_lag * 0.90, -max_shift, max_shift))
            if abs(shift_s) >= 0.004:
                for n in ns:
                    n.start = max(0.0, n.start + shift_s)
                    n.end = max(n.start + 0.04, n.end + shift_s)
                for pb in out.pitch_bends:
                    pb.time = max(0.0, pb.time + shift_s)

    out.notes = ns
    return out


# ==============================================================================
# 4. VERIFICATION SYNTH, OBJECTIVE METRICS, A/B & AUTO-SECTION ENSEMBLE PREVIEWS
# ==============================================================================
def fit_stem_harmonic_profile(
    ref_wav: Path,
    inst: pretty_midi.Instrument,
    n_harmonics: int = 10,
) -> Optional[List[Tuple[float, float]]]:
    """
    Estimate ONE single-instrument harmonic amplitude profile H1..Hn directly from `(ref_wav, inst)`
    so `evaluate_melodic_track` compares `ViterbiMono` / `BasicPitch` / `WhiteNMF` fairly using the
    stem's real spectral brightness instead of letting overtone-hallucinating MIDIs cheat a dull synth!
    """
    if not inst.notes or len(inst.notes) < 4:
        return None
    try:
        mono = to_mono(sf.read(str(ref_wav), dtype="float32", always_2d=True)[0])
        if len(mono) < SR // 4:
            return None
        # Sample up to 64 clear notes across the track (prefer isolated/longer notes)
        ns = sorted(inst.notes, key=lambda z: z.start)
        step = max(1, len(ns) // 64)
        sample_ns = ns[::step][:64]
        ratios: List[np.ndarray] = []
        for nt in sample_ns:
            ndur = float(nt.end - nt.start)
            if ndur < 0.045:
                continue
            f0 = 440.0 * (2.0 ** ((int(nt.pitch) - 69.0) / 12.0))
            if f0 < 40.0 or f0 > 0.20 * SR:
                continue
            s0 = max(0, int(round((nt.start + min(0.015, 0.15 * ndur)) * SR)))
            s1 = min(len(mono), int(round(min(nt.end, nt.start + 0.12) * SR)))
            if s1 - s0 < 256:
                continue
            seg = mono[s0:s1].astype(np.float64)
            seg = seg - float(np.mean(seg))
            win = np.hanning(len(seg))
            t_ax = np.arange(len(seg), dtype=np.float64) / float(SR)
            max_k = min(n_harmonics, max(1, int(math.floor((0.42 * SR) / f0))))
            ks = np.arange(1, max_k + 1, dtype=np.float64)
            amps = np.abs((np.exp(-2j * np.pi * (ks[:, None] * f0) * t_ax[None, :]) @ (seg * win)))
            if float(amps[0]) < 1e-6 or float(amps[0]) < 0.12 * float(np.max(amps)):
                continue
            r = np.zeros(n_harmonics, dtype=np.float64)
            r[:max_k] = np.clip(amps / float(amps[0]), 0.0, 1.35)
            ratios.append(r)
        if len(ratios) < 4:
            return None
        med = np.median(np.stack(ratios, axis=0), axis=0)
        med[0] = 1.0
        # Physical caps for non-octave odd harmonics so polyphonic chord bleed doesn't fake H3/H5 > 1
        caps = [1.0, 1.15, 0.90, 0.85, 0.72, 0.62, 0.52, 0.45, 0.38, 0.32]
        out_h: List[Tuple[float, float]] = []
        for k_i in range(n_harmonics):
            val = float(np.clip(med[k_i], 0.0, caps[k_i] if k_i < len(caps) else 0.25))
            if k_i == 0 or val >= 0.03:
                out_h.append((float(k_i + 1), val))
        return out_h if len(out_h) >= 2 else None
    except Exception:
        return None


def render_instrument_audio(
    inst: pretty_midi.Instrument,
    dur_s: float,
    kit_samples: Optional[Dict[int, np.ndarray]] = None,
    timbre: str = "electric",
    custom_harmonics: Optional[List[Tuple[float, float]]] = None,
) -> np.ndarray:
    n_samp = int(round(dur_s * SR))
    out = np.zeros(n_samp, dtype=np.float64)
    if inst.is_drum and kit_samples:
        for n in inst.notes:
            smp = kit_samples.get(n.pitch)
            if smp is None:
                continue
            s0 = int(round(n.start * SR))
            if s0 >= n_samp:
                continue
            L = min(len(smp), n_samp - s0)
            out[s0 : s0 + L] += smp[:L] * ((n.velocity / 127.0) ** 1.3)
        return out.astype(np.float32)

    pb_t, pb_st = None, None
    if inst.pitch_bends:
        pbs = sorted(inst.pitch_bends, key=lambda b: b.time)
        pb_t = np.array([b.time for b in pbs], dtype=np.float64)
        pb_st = np.array([b.pitch / 8191.0 * 2.0 for b in pbs], dtype=np.float64)

    harmonics_map = {
        "bass": [(1, 1.0), (2, 0.45), (3, 0.18), (4, 0.08)],
        "electric": [(1, 1.0), (2, 0.55), (3, 0.30), (4, 0.15), (5, 0.08)],
        "rock": [(1, 1.0), (2, 0.70), (3, 0.55), (4, 0.35), (5, 0.25)],
        "rhodes": [(1, 1.0), (2, 0.28), (3, 0.08), (4, 0.03)],
        "flute": [(1, 1.0), (2, 0.22), (3, 0.06)],
        "bell": [(1, 1.0), (2, 0.35), (3, 0.18), (4.2, 0.10)],
        "marimba": [(1, 1.0), (4, 0.22)],
        "brass": [(1, 1.0), (2, 0.75), (3, 0.55), (4, 0.38), (5, 0.22)],
        "pad": [(1, 1.0), (2, 0.38), (3, 0.20), (4, 0.10)],
        "vocal": [(1, 1.0), (2, 0.45), (3, 0.25), (4, 0.12)],
    }
    harms = custom_harmonics if (custom_harmonics and len(custom_harmonics) >= 1) else harmonics_map.get(timbre, harmonics_map["electric"])
    h_norm = max(1e-9, sum(a for _, a in harms))

    for n in inst.notes:
        s0 = max(0, int(round(n.start * SR)))
        s1 = min(n_samp, int(round((n.end + 0.035) * SR)))
        L = s1 - s0
        if L < 32:
            continue
        t_vec = (np.arange(L, dtype=np.float64) + s0) / SR
        bend = np.interp(t_vec, pb_t, pb_st, left=0.0, right=0.0) if (pb_t is not None and len(pb_t) > 0) else np.zeros(L, dtype=np.float64)
        freq = 440.0 * (2.0 ** ((n.pitch + bend - 69.0) / 12.0))
        phase = 2.0 * np.pi * np.cumsum(freq) / SR
        sig = np.zeros(L, dtype=np.float64)
        for mult, amp in harms:
            sig += amp * np.sin(mult * phase)
        sig /= h_norm

        env = np.ones(L, dtype=np.float64)
        atk = min(int(0.008 * SR), L // 4)
        rel = min(int(0.035 * SR), L // 3)
        if atk > 0:
            env[:atk] = np.linspace(0.0, 1.0, atk)
        if rel > 0:
            env[-rel:] *= np.linspace(1.0, 0.0, rel)
        if timbre in ("marimba", "bell", "rhodes"):
            tau = 0.22 if timbre == "marimba" else (0.45 if timbre == "bell" else 1.2)
            env *= np.exp(-np.arange(L) / (tau * SR))
        out[s0:s1] += sig * env * ((n.velocity / 127.0) * 0.22)
    return out.astype(np.float32)


def evaluate_melodic_track(ref_wav: Path, synth_mono: np.ndarray, inst: pretty_midi.Instrument, scale_pcs: set[int]) -> Dict[str, Any]:
    ref = to_mono(sf.read(str(ref_wav), dtype="float32", always_2d=True)[0])
    n = min(len(ref), len(synth_mono))
    ref, syn = ref[:n], synth_mono[:n]
    hop = 512
    rms_r = librosa.feature.rms(y=ref, frame_length=2048, hop_length=hop)[0]
    p99 = float(np.percentile(rms_r, 99.5))
    act_mask = rms_r > max(10.0 ** (-48.0 / 20.0), p99 * 0.14)

    ch_r = librosa.feature.chroma_cqt(y=ref, sr=SR, hop_length=hop)
    ch_s = librosa.feature.chroma_cqt(y=syn, sr=SR, hop_length=hop)
    m_len = min(ch_r.shape[1], ch_s.shape[1], len(act_mask))
    act_idx = np.where(act_mask[:m_len])[0]
    if len(act_idx) > 0:
        cr, cs = ch_r[:, act_idx], ch_s[:, act_idx]
        num = np.sum(cr * cs, axis=0)
        den = (np.linalg.norm(cr, axis=0) * np.linalg.norm(cs, axis=0)) + 1e-12
        chroma_sim = float(np.mean(num / den))
    else:
        chroma_sim = 0.0

    # Exact 84-bin octave-aware CQT (C1..B7) cosine in 30 dB normalized log space:
    # strictly penalizes +-12 st octave errors and extra wrong pitches (immune to mild harmonic EQ tilt).
    c_r = np.abs(librosa.cqt(ref, sr=SR, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_bins=84, bins_per_octave=12)).astype(np.float32)
    c_s = np.abs(librosa.cqt(syn, sr=SR, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_bins=84, bins_per_octave=12)).astype(np.float32)
    m_cqt = min(c_r.shape[1], c_s.shape[1], len(act_mask))
    act_cqt = np.where(act_mask[:m_cqt])[0]
    if len(act_cqt) > 0:
        cr_d = 20.0 * np.log10(c_r[:, act_cqt] + 1e-8)
        cs_d = 20.0 * np.log10(c_s[:, act_cqt] + 1e-8)
        r_pk = np.maximum(np.max(cr_d, axis=0, keepdims=True), -60.0)
        s_pk = np.maximum(np.max(cs_d, axis=0, keepdims=True), -60.0)
        nr = np.clip((cr_d - (r_pk - 30.0)) / 30.0, 0.0, 1.0)
        ns = np.clip((cs_d - (s_pk - 30.0)) / 30.0, 0.0, 1.0)
        s_live = (np.max(cs_d, axis=0) > -60.0).astype(np.float32)
        num_q = np.sum(nr * ns, axis=0) * s_live
        den_q = (np.linalg.norm(nr, axis=0) * np.linalg.norm(ns, axis=0)) + 1e-12
        cqt84_sim = float(np.mean(num_q / den_q))
        note_coverage = float(np.mean(s_live))
    else:
        cqt84_sim, note_coverage = 0.0, 0.0

    oe_r = librosa.onset.onset_strength(y=ref, sr=SR, hop_length=hop)
    ref_on_f = librosa.onset.onset_detect(onset_envelope=oe_r, sr=SR, hop_length=hop, wait=4, delta=0.14)
    ref_on_t = np.array([f * hop / SR for f in ref_on_f if f < len(act_mask) and act_mask[f]])
    est_on_t = np.array(sorted(set(round(n.start, 2) for n in inst.notes)))
    if len(ref_on_t) > 0 and len(est_on_t) > 0:
        matched, lags, used = 0, [], set()
        for rt in ref_on_t:
            d = np.abs(est_on_t - rt)
            bi = int(np.argmin(d))
            if d[bi] <= 0.080 and bi not in used:
                used.add(bi)
                matched += 1
                lags.append((est_on_t[bi] - rt) * 1000.0)
        pr = matched / len(est_on_t)
        rc = matched / len(ref_on_t)
        onset_f1 = float(2 * pr * rc / (pr + rc + 1e-12))
        lag_ms = float(np.median(lags)) if lags else 0.0
    else:
        onset_f1, lag_ms = 0.0, 0.0

    leaks = 0
    for note in inst.notes:
        f0_i = max(0, int(note.start * SR / hop))
        f1_i = min(len(rms_r), max(f0_i + 1, int(note.end * SR / hop)))
        if float(20.0 * np.log10(np.max(rms_r[f0_i:f1_i]) + 1e-12)) < -54.0:
            leaks += 1

    m2_clashes = 0
    ns_sorted = sorted(inst.notes, key=lambda x: (x.start, x.pitch))
    for i_n, n1 in enumerate(ns_sorted):
        for j_n in range(i_n + 1, len(ns_sorted)):
            n2 = ns_sorted[j_n]
            if n2.start >= n1.end - 0.040:
                break
            if abs(n1.pitch - n2.pitch) == 1:
                ov = min(n1.end, n2.end) - max(n1.start, n2.start)
                if ov >= 0.040:
                    m2_clashes += 1
    med_dur_s = float(np.median([max(0.0, n.end - n.start) for n in ns_sorted])) if ns_sorted else 0.0

    in_scale = sum(1 for note in inst.notes if (note.pitch % 12) in scale_pcs)
    return {
        "notes": len(inst.notes),
        "pitch_bends": len(inst.pitch_bends),
        "cqt84_sim": round(cqt84_sim, 3),
        "chroma_sim": round(chroma_sim, 3),
        "note_coverage": round(note_coverage, 3),
        "onset_f1": round(onset_f1, 3),
        "lag_ms": round(lag_ms, 1),
        "silent_leaks": leaks,
        "m2_clashes": m2_clashes,
        "med_dur_s": round(med_dur_s, 3),
        "in_key_pct": round(100.0 * in_scale / max(1, len(inst.notes)), 1),
    }


def export_ab_mp3(ref_mono: np.ndarray, synth_mono: np.ndarray, out_mp3: Path, start_s: float, dur_s: float) -> None:
    s0 = max(0, int(round(start_s * SR)))
    s1 = min(len(ref_mono), int(round((start_s + dur_s) * SR)))
    if s1 - s0 < SR:
        return
    a_clip = ref_mono[s0:s1].copy()
    b_clip = synth_mono[s0 : min(len(synth_mono), s1)].copy()
    if len(b_clip) < len(a_clip):
        b_clip = np.pad(b_clip, (0, len(a_clip) - len(b_clip)))

    def norm16(x: np.ndarray) -> np.ndarray:
        r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
        if r < 1e-5:
            return x.astype(np.float32)
        g = min(0.90 / (float(np.max(np.abs(x))) + 1e-12), (10.0 ** (-16.0 / 20.0)) / r)
        return (x * g).astype(np.float32)

    gap = np.zeros(int(0.5 * SR), dtype=np.float32)
    ab = np.concatenate([norm16(a_clip), gap, norm16(b_clip)])
    tmp = out_mp3.with_suffix(".wav")
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(tmp), np.stack([ab, ab], axis=-1), SR)
    subprocess.run([FFMPEG, "-y", "-i", str(tmp), "-b:a", "192k", str(out_mp3), "-loglevel", "error"], check=True)
    tmp.unlink(missing_ok=True)


def export_multi_regime_ab_mp3(
    ref_mono: np.ndarray, synth_mono: np.ndarray, out_mp3: Path, seg_dur_s: float = 10.0
) -> List[Dict[str, Any]]:
    """
    Export full-song (for short tracks <= 42s) or multi-regime stitched early/mid/late contrasting
    active-section A/B previews so quiet intros, verses, and outros are audited alongside loud choruses.
    """
    n = len(ref_mono)
    dur_total = n / float(SR)
    if dur_total < 1.0:
        return []

    if dur_total <= 42.0:
        export_ab_mp3(ref_mono, synth_mono, out_mp3, 0.0, dur_total)
        return [{"section": "full_song", "t0_s": 0.0, "t1_s": round(dur_total, 2), "rms_db": round(rms_db(ref_mono), 2)}]

    third = dur_total / 3.0
    w_s = min(seg_dur_s, max(6.0, third * 0.65))
    win_samp = max(SR, int(round(w_s * SR)))
    step_samp = max(1, int(0.5 * SR))

    selected: List[Dict[str, Any]] = []
    for sec_lbl, t_lo, t_hi in (("early", 0.0, third), ("mid", third, 2.0 * third), ("late", 2.0 * third, dur_total)):
        s_lo = max(0, int(round(t_lo * SR)))
        s_hi = min(n, int(round(t_hi * SR)))
        if s_hi - s_lo < SR:
            continue
        cur_w = min(win_samp, s_hi - s_lo)
        best_s, best_e = s_lo, -1.0
        pos_list = list(range(s_lo, max(s_lo + 1, s_hi - cur_w + 1), step_samp))
        if s_hi - cur_w > pos_list[-1]:
            pos_list.append(s_hi - cur_w)
        for s0 in pos_list:
            e = float(np.mean(ref_mono[s0 : s0 + cur_w].astype(np.float64) ** 2))
            if e > best_e:
                best_e, best_s = e, s0
        r_db = float(10.0 * np.log10(best_e + 1e-12))
        if r_db > -54.0:
            selected.append({
                "section": sec_lbl,
                "s0": best_s,
                "s1": best_s + cur_w,
                "t0_s": round(best_s / float(SR), 2),
                "t1_s": round((best_s + cur_w) / float(SR), 2),
                "rms_db": round(r_db, 2),
            })

    # If a stem is active in only 1-2 thirds, add a quiet-active contrasting window if available
    if len(selected) < 2:
        t_loud = find_loudest_window(ref_mono, min(seg_dur_s, dur_total), SR)
        s0 = max(0, int(round(t_loud * SR)))
        s1 = min(n, s0 + min(win_samp, n - s0))
        if not selected or all(abs(s0 - sc["s0"]) > win_samp // 2 for sc in selected):
            selected.append({
                "section": "loudest",
                "s0": s0,
                "s1": s1,
                "t0_s": round(s0 / float(SR), 2),
                "t1_s": round(s1 / float(SR), 2),
                "rms_db": round(rms_db(ref_mono[s0:s1]), 2),
            })

    selected.sort(key=lambda sc: sc["s0"])

    def _norm16_fade(x: np.ndarray) -> np.ndarray:
        y = x.astype(np.float32).copy()
        r = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)
        if r >= 1e-5:
            g = min(0.90 / (float(np.max(np.abs(y))) + 1e-12), (10.0 ** (-16.0 / 20.0)) / r)
            y *= g
        fn = min(int(0.012 * SR), len(y) // 6)
        if fn > 2:
            y[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)
            y[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)
        return y

    gap_ab = np.zeros(int(0.35 * SR), dtype=np.float32)
    gap_sec = np.zeros(int(0.70 * SR), dtype=np.float32)
    chunks: List[np.ndarray] = []
    for idx, sc in enumerate(selected):
        s0, s1 = sc["s0"], sc["s1"]
        a_clip = ref_mono[s0:s1]
        b_clip = synth_mono[s0 : min(len(synth_mono), s1)]
        if len(b_clip) < len(a_clip):
            b_clip = np.pad(b_clip, (0, len(a_clip) - len(b_clip)))
        if idx > 0:
            chunks.append(gap_sec)
        chunks.extend([_norm16_fade(a_clip), gap_ab, _norm16_fade(b_clip)])

    ab = np.concatenate(chunks)
    tmp = out_mp3.with_suffix(".wav")
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(tmp), np.stack([ab, ab], axis=-1), SR)
    subprocess.run([FFMPEG, "-y", "-i", str(tmp), "-b:a", "192k", str(out_mp3), "-loglevel", "error"], check=True)
    tmp.unlink(missing_ok=True)
    return [{k: sc[k] for k in ("section", "t0_s", "t1_s", "rms_db")} for sc in selected]


# ==============================================================================
# 5. EXACT DRY -> WET FX MEASUREMENT & 2.5s MULTI-REGIME WIENER DECONVOLUTION IRs
# ==============================================================================
def _extract_ir_fx_metrics(ir_fx: np.ndarray, bpm: float) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Extract pre-delay, Schroeder RT60, and BPM-snapped delay taps from an FX impulse response."""
    delay_taps: List[Dict[str, Any]] = []
    predelay_ms = 0.0
    env_ir = gaussian_filter1d(np.abs(ir_fx), sigma=int(0.004 * SR))
    s_lo, s_hi = int(0.015 * SR), min(len(env_ir), int(1.200 * SR))
    if s_hi > s_lo + int(0.05 * SR):
        peak_h = float(np.max(env_ir[s_lo:s_hi]))
        if peak_h > 1e-12:
            pks_i, _ = find_peaks(env_ir[s_lo:s_hi], distance=int(0.045 * SR), height=peak_h * 0.25)
            pks_i = sorted(pks_i, key=lambda idx: env_ir[s_lo + idx], reverse=True)[:3]
            for idx in sorted(pks_i):
                ms = round((s_lo + idx) * 1000.0 / SR, 1)
                subdiv, grid_ms = snap_to_bpm_grid(ms, bpm)
                delay_taps.append({"ms": ms, "nearest_grid": subdiv, "grid_ms": grid_ms})
            if delay_taps:
                predelay_ms = delay_taps[0]["ms"]

    start_rt = min(len(ir_fx) - 1, int(0.010 * SR))
    sq = (ir_fx[start_rt:].astype(np.float64)) ** 2
    if len(sq) < 32 or float(np.sum(sq)) <= 1e-18:
        rt60_s = 0.0
    else:
        edc = np.cumsum(sq[::-1])[::-1]
        edc_db = 10.0 * np.log10(edc / (edc[0] + 1e-12) + 1e-12)
        i5 = np.where(edc_db <= -5.0)[0]
        i25 = np.where(edc_db <= -25.0)[0]
        rt60_s = round(float((i25[0] - i5[0]) / SR * 3.0), 2) if (len(i5) > 0 and len(i25) > 0 and i25[0] > i5[0]) else 0.85
    return predelay_ms, rt60_s, delay_taps


def measure_fx_and_export_ir(
    cname: str, dry_wav: Path, wet_wav: Path, fx_wav: Optional[Path], ir_out: Path, ref_vox_db: float, bpm: float
) -> Dict[str, Any]:
    dry = to_mono(sf.read(str(dry_wav), dtype="float32", always_2d=True)[0])
    wet = to_mono(sf.read(str(wet_wav), dtype="float32", always_2d=True)[0])
    n = min(len(dry), len(wet))
    dry, wet = dry[:n], wet[:n]
    fx = to_mono(sf.read(str(fx_wav), dtype="float32", always_2d=True)[0])[:n] if (fx_wav and fx_wav.exists()) else (wet - dry)

    act_dry = active_rms_db(dry)
    act_wet = active_rms_db(wet)
    fader_vs_vox = round(act_wet - ref_vox_db, 2)
    fx_rms = rms_db(fx)
    dry_rms = rms_db(dry)
    fx_vs_dry = round(fx_rms - dry_rms, 2)

    hop = 512
    S_w = np.abs(librosa.stft(wet, n_fft=2048, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    frm_e = np.sum(S_w, axis=0)
    act_f = frm_e > float(np.percentile(frm_e, 95)) * 0.05
    spec_mean = np.mean(S_w[:, act_f], axis=1) if np.any(act_f) else np.mean(S_w, axis=1)
    tot = float(np.sum(spec_mean)) + 1e-12
    eq_bands = {
        "sub_lt120hz_pct": round(100.0 * float(np.sum(spec_mean[freqs < 120.0])) / tot, 1),
        "lowmid_120_500hz_pct": round(100.0 * float(np.sum(spec_mean[(freqs >= 120.0) & (freqs < 500.0)])) / tot, 1),
        "himid_500_3khz_pct": round(100.0 * float(np.sum(spec_mean[(freqs >= 500.0) & (freqs < 3000.0)])) / tot, 1),
        "air_gt3khz_pct": round(100.0 * float(np.sum(spec_mean[freqs >= 3000.0])) / tot, 1),
    }

    # Full-song 4 s rolling reverb_wet_curve & crest_curve (0.0 s -> end, zero gaps)
    win_4s = int(4.0 * SR)
    reverb_wet_curve: List[List[float]] = []
    crest_curve: List[List[float]] = []
    pos = 0
    while pos < n:
        s1 = min(n, pos + win_4s)
        if (s1 - pos) < int(0.5 * SR) and reverb_wet_curve:
            break
        w_w = wet[pos:s1]
        d_w = dry[pos:s1]
        f_w = fx[pos:s1]
        w_r = float(np.sqrt(np.mean(w_w.astype(np.float64) ** 2)) + 1e-12)
        d_r = float(np.sqrt(np.mean(d_w.astype(np.float64) ** 2)) + 1e-12)
        f_r = float(np.sqrt(np.mean(f_w.astype(np.float64) ** 2)) + 1e-12)
        w_db_loc = float(20.0 * np.log10(w_r))
        t_s = round(pos / float(SR), 2)
        if w_db_loc > -65.0:
            fvd_loc = float(20.0 * np.log10(f_r / d_r))
            wet_pct_loc = round(100.0 / (1.0 + 10.0 ** (-fvd_loc / 20.0)), 1) if fvd_loc > -40.0 else 0.0
            crest_loc = round(float(20.0 * np.log10((np.max(np.abs(w_w)) + 1e-12) / w_r)), 1)
        else:
            wet_pct_loc = 0.0
            crest_loc = 0.0
        reverb_wet_curve.append([t_s, wet_pct_loc])
        crest_curve.append([t_s, crest_loc])
        pos += win_4s

    # Discover up to 3 contrasting active regimes across 100% of the stem (loudest, timbre_contrast, quiet_active)
    dur_s = n / float(SR)
    reg_dur_s = min(15.0, max(4.0, dur_s / 3.0)) if dur_s >= 4.0 else dur_s
    reg_win = max(1, min(n, int(round(reg_dur_s * SR))))
    reg_step = max(1, int(round(min(2.0, max(0.5, reg_dur_s * 0.5)) * SR)))
    cand_starts = list(range(0, max(1, n - reg_win + 1), reg_step))
    if n > reg_win and cand_starts[-1] < (n - reg_win):
        cand_starts.append(n - reg_win)

    cand_windows: List[Dict[str, Any]] = []
    for s0 in cand_starts:
        s1 = min(n, s0 + reg_win)
        w_seg_c = wet[s0:s1]
        d_seg_c = dry[s0:s1]
        f_seg_c = fx[s0:s1]
        w_db_c = rms_db(w_seg_c)
        d_db_c = rms_db(d_seg_c)
        f_db_c = rms_db(f_seg_c)
        fr0 = max(0, s0 // hop)
        fr1 = min(S_w.shape[1], max(fr0 + 1, s1 // hop))
        psd_loc = np.mean(S_w[:, fr0:fr1], axis=1)
        cent_loc = float(np.sum(freqs * psd_loc) / (np.sum(psd_loc) + 1e-12))
        w_rms_lin = float(np.sqrt(np.mean(w_seg_c.astype(np.float64) ** 2)) + 1e-12)
        crest_c = float(20.0 * np.log10((np.max(np.abs(w_seg_c)) + 1e-12) / w_rms_lin))
        cand_windows.append({
            "s0": s0,
            "s1": s1,
            "t0_s": round(s0 / float(SR), 2),
            "t1_s": round(s1 / float(SR), 2),
            "t_mid": 0.5 * (s0 + s1) / float(SR),
            "w_rms_db": w_db_c,
            "d_rms_db": d_db_c,
            "f_rms_db": f_db_c,
            "fx_vs_dry_db": round(f_db_c - d_db_c, 2),
            "cent_hz": round(cent_loc, 1),
            "crest_db": round(crest_c, 1),
        })

    max_w_db = max(c["w_rms_db"] for c in cand_windows) if cand_windows else -120.0
    active_cands = [
        c for c in cand_windows if c["w_rms_db"] > max(-56.0, max_w_db - 24.0) and c["d_rms_db"] > -62.0
    ]
    if not active_cands and cand_windows:
        active_cands = [max(cand_windows, key=lambda c: c["w_rms_db"])]

    min_sep_s = min(reg_dur_s * 0.65, max(4.0, dur_s * 0.15))
    selected_regimes: List[Tuple[str, Dict[str, Any]]] = []
    if active_cands:
        r_loud = max(active_cands, key=lambda c: c["w_rms_db"])
        selected_regimes.append(("loudest", r_loud))

        sep_for_timbre = [c for c in active_cands if abs(c["t_mid"] - r_loud["t_mid"]) >= min_sep_s]
        if sep_for_timbre:
            strong_timbre = [c for c in sep_for_timbre if c["w_rms_db"] > max(-54.0, max_w_db - 18.0)]
            pool_t = strong_timbre if strong_timbre else sep_for_timbre
            r_timbre = max(
                pool_t,
                key=lambda c: abs(np.log1p(c["cent_hz"]) - np.log1p(r_loud["cent_hz"])),
            )
            selected_regimes.append(("timbre_contrast", r_timbre))

        chosen_mids = [r["t_mid"] for _, r in selected_regimes]
        sep_for_quiet = [
            c for c in active_cands if all(abs(c["t_mid"] - cm) >= min_sep_s for cm in chosen_mids)
        ]
        if sep_for_quiet:
            valid_quiet = [
                c for c in sep_for_quiet if c["w_rms_db"] > max(-52.0, max_w_db - 22.0) and c["d_rms_db"] > -58.0
            ]
            if valid_quiet:
                r_quiet = min(valid_quiet, key=lambda c: c["w_rms_db"])
            else:
                r_quiet = max(sep_for_quiet, key=lambda c: min(abs(c["t_mid"] - cm) for cm in chosen_mids))
            selected_regimes.append(("quiet_active", r_quiet))

    if selected_regimes:
        crest_db = round(float(np.median([r["crest_db"] for _, r in selected_regimes])), 1)
    else:
        best_s = int(round(find_loudest_window(wet, min(10.0, n / SR), SR) * SR))
        w_seg = wet[best_s : min(n, best_s + SR * 10)]
        crest_db = round(float(20.0 * np.log10((np.max(np.abs(w_seg)) + 1e-12) / (np.sqrt(np.mean(w_seg ** 2)) + 1e-12))), 1)

    has_wet_fx = (fx_vs_dry > -26.0) and (fx_rms > -68.0)
    delay_taps: List[Dict[str, Any]] = []
    rt60_s = 0.0
    predelay_ms = 0.0
    ir_exported: Optional[str] = None
    regime_fx: List[Dict[str, Any]] = []
    ir_regimes_used = 0

    max_reg_len = max((r["s1"] - r["s0"] for _, r in selected_regimes), default=0)
    n_fft_ir = 1 << int(np.ceil(np.log2(max(SR * 4, max_reg_len + SR * 3))))
    ir_len = int(2.5 * SR)
    fl = int(0.15 * SR)

    num_wet_acc = np.zeros(n_fft_ir // 2 + 1, dtype=np.complex128)
    num_fx_acc = np.zeros(n_fft_ir // 2 + 1, dtype=np.complex128)
    den_psd_acc = np.zeros(n_fft_ir // 2 + 1, dtype=np.float64)
    d_rms_max_lin = max(
        (10.0 ** (r["d_rms_db"] / 20.0) for _, r in selected_regimes),
        default=1e-6,
    )

    for reg_lbl, reg in selected_regimes:
        s0, s1 = reg["s0"], reg["s1"]
        reg_fvd = reg["fx_vs_dry_db"]
        reg_has_fx = has_wet_fx and (reg_fvd > -28.0) and (reg["f_rms_db"] > -70.0) and ((s1 - s0) >= SR * 3)
        reg_wet_pct = round(100.0 / (1.0 + 10.0 ** (-reg_fvd / 20.0)), 1) if reg_has_fx else 0.0
        reg_pd_ms = 0.0
        reg_rt60 = 0.0
        reg_taps: List[Dict[str, Any]] = []

        if has_wet_fx and (s1 - s0) >= SR * 3:
            ds_k = dry[s0:s1].astype(np.float64)
            ws_k = wet[s0:s1].astype(np.float64)
            fs_k = fx[s0:s1].astype(np.float64)
            # Mild SNR-preserving scale applied equally to (D_k, W_k, F_k) preserves exact H_k=W_k/D_k
            # while preventing quiet/bright sections from being drowned out by louder passages!
            d_rms_k = float(np.sqrt(np.mean(ds_k ** 2)) + 1e-12)
            c_k = float(np.clip((d_rms_max_lin / max(d_rms_k, 1e-7)) ** 0.35, 1.0, 2.5))
            D_k = np.fft.rfft(ds_k * c_k, n=n_fft_ir)
            W_k = np.fft.rfft(ws_k * c_k, n=n_fft_ir)
            F_k = np.fft.rfft(fs_k * c_k, n=n_fft_ir)
            psd_k = np.abs(D_k) ** 2

            num_wet_acc += W_k * np.conj(D_k)
            num_fx_acc += F_k * np.conj(D_k)
            den_psd_acc += psd_k
            ir_regimes_used += 1

            if reg_has_fx:
                reg_k = float(np.percentile(psd_k, 70)) * 0.05 + 1e-8
                ir_fx_k = np.fft.irfft((F_k * np.conj(D_k)) / (psd_k + reg_k), n=n_fft_ir)[:ir_len].astype(np.float32)
                ir_fx_k[-fl:] *= np.linspace(1.0, 0.0, fl, dtype=np.float32)
                reg_pd_ms, reg_rt60, reg_taps = _extract_ir_fx_metrics(ir_fx_k, bpm)

        regime_fx.append({
            "regime": reg_lbl,
            "t0_s": reg["t0_s"],
            "t1_s": reg["t1_s"],
            "wet_rms_db": round(reg["w_rms_db"], 2),
            "dry_rms_db": round(reg["d_rms_db"], 2),
            "fx_vs_dry_db": reg_fvd,
            "wet_mix_est_pct": reg_wet_pct,
            "centroid_hz": reg["cent_hz"],
            "crest_db": reg["crest_db"],
            "predelay_ms": reg_pd_ms,
            "rt60_s": reg_rt60,
            "delay_taps": reg_taps,
        })

    if has_wet_fx and ir_regimes_used > 0:
        reg_all = float(np.percentile(den_psd_acc, 70)) * 0.05 + 1e-8
        ir_wet = np.fft.irfft(num_wet_acc / (den_psd_acc + reg_all), n=n_fft_ir)[:ir_len].astype(np.float32)
        ir_fx = np.fft.irfft(num_fx_acc / (den_psd_acc + reg_all), n=n_fft_ir)[:ir_len].astype(np.float32)

        ir_wet[-fl:] *= np.linspace(1.0, 0.0, fl, dtype=np.float32)
        ir_fx[-fl:] *= np.linspace(1.0, 0.0, fl, dtype=np.float32)
        pk_ir = float(np.max(np.abs(ir_wet)) + 1e-12)
        ir_out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(ir_out), np.stack([ir_wet / pk_ir * 0.9, ir_wet / pk_ir * 0.9], axis=-1), SR)
        ir_exported = ir_out.name

        predelay_ms, rt60_s, delay_taps = _extract_ir_fx_metrics(ir_fx, bpm)

    return {
        "track": cname,
        "wet_active_rms_db": round(act_wet, 2),
        "dry_active_rms_db": round(act_dry, 2),
        "daw_fader_vs_lead_vocal_db": fader_vs_vox,
        "fx_vs_dry_db": fx_vs_dry,
        "has_wet_fx": has_wet_fx,
        "wet_mix_est_pct": round(100.0 / (1.0 + 10.0 ** (-fx_vs_dry / 20.0)), 1) if has_wet_fx else 0.0,
        "crest_factor_db": crest_db,
        "eq_bands": eq_bands,
        "predelay_ms": predelay_ms,
        "rt60_s": rt60_s,
        "delay_taps": delay_taps,
        "ir_file": ir_exported,
        "ir_regimes_used": ir_regimes_used,
        "regime_fx": regime_fx,
        "reverb_wet_curve": reverb_wet_curve,
        "crest_curve": crest_curve,
    }


def stem_transcription_defaults(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Infer transcription pitch bounds & polyphony purely from separator category + measured acoustics (ZERO slug word matching!)."""
    cat = str(rec.get("category") or "").lower()
    parent = str(rec.get("parent") or "").lower()
    mode = str(rec.get("mode") or "poly").lower()
    prof = rec.get("profile") or {}
    cent_hz = float(prof.get("centroid_hz") or 800.0)
    low_sh = float(prof.get("low_share") or 0.0)
    high_sh = float(prof.get("high_share") or 0.0)
    onset_s = float(prof.get("onset_per_sec") or 1.5)
    sust_f = float(prof.get("sust_frac") or 0.5)

    # 1) Vocal stems (identified strictly by Stage 1 Karaoke/Vocal separator category)
    if cat == "vocal":
        is_mono_v = (mode == "mono") or (parent == "vocals_lead")
        return {
            "program": 52 if parent == "vocals_lead" else (54 if is_mono_v else 53),
            "fmin": 85.0,
            "fmax": 1400.0,
            "min_p": 40 if parent == "vocals_lead" else 45,
            "max_p": 88,
            "timbre": "vocal",
            "mode": "mono" if is_mono_v else "poly",
            "bend": is_mono_v,
            "oct_guard": False,
        }

    # 2) Sub/bass register (pure BS-RoFormer bass slot OR measured sub-register acoustics: centroid < 280 Hz & low_share > 0.55)
    if parent == "bass" or (cent_hz < 280.0 and low_sh >= 0.55):
        return {
            "program": 33,
            "fmin": 28.0,
            "fmax": 280.0,
            "min_p": 21,
            "max_p": 64,
            "timbre": "bass",
            "mode": "mono",
            "bend": False,
            "oct_guard": True,
        }

    # 3) Universal full-range melodic stem (pitch bounds adapted strictly from measured spectral centroid/high-share, ZERO keywords!)
    if cent_hz >= 1800.0 or high_sh >= 0.35:
        fmin_m, fmax_m, min_p, max_p = 130.0, 4400.0, 48, 104
        tim_m, prog_m = ("bell", 91) if sust_f >= 0.55 else ("electric", 80)
    elif mode == "mono":
        fmin_m, fmax_m, min_p, max_p = 75.0, 2600.0, 38, 96
        tim_m, prog_m = "flute", 81
    elif onset_s >= 1.6 and sust_f < 0.55:
        fmin_m, fmax_m, min_p, max_p = 65.0, 3200.0, 36, 98
        tim_m, prog_m = "electric", 80
    elif cent_hz < 950.0 and sust_f < 0.70:
        fmin_m, fmax_m, min_p, max_p = 55.0, 2800.0, 33, 96
        tim_m, prog_m = "rhodes", 4
    else:
        fmin_m, fmax_m, min_p, max_p = 55.0, 3600.0, 33, 100
        tim_m, prog_m = "pad", 89
    return {
        "program": prog_m,
        "fmin": fmin_m,
        "fmax": fmax_m,
        "min_p": min_p,
        "max_p": max_p,
        "timbre": tim_m,
        "mode": mode,
        "bend": (mode == "mono"),
        "oct_guard": False,
    }


def write_daw_fx_guide(
    out_md: Path,
    track_name: str,
    bpm: float,
    key_name: str,
    fx_report: Dict[str, Any],
    tempo_map: Optional[Dict[str, Any]] = None,
    key_sections: Optional[List[Dict[str, Any]]] = None,
) -> None:
    tempo_line = f"- **Tempo:** `{bpm:.2f} BPM` (`1/4 = {60000.0/bpm:.1f} ms`, `1/8 = {30000.0/bpm:.1f} ms`, `1/16 = {15000.0/bpm:.1f} ms`)"
    if tempo_map:
        tempo_line += (
            f" | range `{tempo_map.get('bpm_min', bpm):.2f}-{tempo_map.get('bpm_max', bpm):.2f} BPM`, "
            f"std `{tempo_map.get('bpm_std', 0.0):.2f}`, variable=`{tempo_map.get('is_variable_tempo', False)}`"
        )
    key_line = f"- **Detected Key:** `{key_name}`"
    if key_sections and len(key_sections) > 1:
        ks_desc = ", ".join(f"{ks['key']} ({ks['t0_s']:.0f}-{ks['t1_s']:.0f}s)" for ks in key_sections[:6])
        key_line += f" | sections: {ks_desc}"
    lines = [
        f"# DAW Mixing & FX Blueprint — `{track_name}`",
        "",
        tempo_line,
        key_line,
        "- **All relative DAW faders** are referenced against the Lead Vocal active RMS (`0.0 dB` reference).",
        "",
        "| Stem | Active Wet RMS | Fader vs Lead Vox | Crest (dB) | Wet FX? | Est. Wet Mix | RT60 (s) | Pre-Delay / Delay Taps | EQ Profile (Sub / LowMid / HiMid / Air) | IR File |",
        "|---|---:|---:|---:|:---:|---:|---:|---|---|---|",
    ]
    for cname, fx in fx_report.items():
        eq = fx["eq_bands"]
        eq_s = f"{eq['sub_lt120hz_pct']:.0f}% / {eq['lowmid_120_500hz_pct']:.0f}% / {eq['himid_500_3khz_pct']:.0f}% / {eq['air_gt3khz_pct']:.0f}%"
        taps_s = ", ".join(f"{t['ms']}ms ({t['nearest_grid']})" for t in fx["delay_taps"][:2]) if fx["delay_taps"] else "—"
        ir_s = f"`fx_irs/{fx['ir_file']}`" if fx["ir_file"] else "—"
        lines.append(
            f"| `{cname}` | {fx['wet_active_rms_db']:+.1f} dB | {fx['daw_fader_vs_lead_vocal_db']:+.1f} dB | "
            f"{fx['crest_factor_db']:.1f} | {'Yes' if fx['has_wet_fx'] else 'Dry'} | {fx['wet_mix_est_pct']:.1f}% | "
            f"{fx['rt60_s']:.2f} | {taps_s} | {eq_s} | {ir_s} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stage4_midi_fx(
    track_name: str,
    bpm_override: Optional[float] = None,
    key_override: Optional[str] = None,
) -> Path:
    t0 = time.time()
    base = OUTPUT_DIR / track_name
    stems_dir = base / "stems"
    deep_dir = base / "deep_split"
    s23_path = deep_dir / "stage2_3_manifest.json"
    if not s23_path.exists():
        raise FileNotFoundError(f"Missing Stage 2+3 manifest: {s23_path}. Run pipeline_stage2_3.py first.")
    s23 = json.loads(s23_path.read_text(encoding="utf-8"))

    orig_wav = INPUT_DIR / f"{track_name}.wav"
    dry_dir = deep_dir / "full_dry_stems"
    wet_dir = deep_dir / "full_wet_stems"
    fx_dir = deep_dir / "full_fx_only_stems"

    v6_dir = base / "v6_deep_midi"
    if v6_dir.exists():
        import os, shutil, stat

        def _rm_ro(func, path, _exc):
            try:
                os.chmod(path, stat.S_IWRITE)
                func(path)
            except OSError:
                pass

        for attempt in range(4):
            try:
                shutil.rmtree(v6_dir, onerror=_rm_ro)
                break
            except OSError:
                if attempt == 3:
                    # Clean contents in-place if OneDrive holds folder handle
                    for f in v6_dir.rglob("*"):
                        if f.is_file():
                            try:
                                f.unlink()
                            except OSError:
                                pass
                else:
                    time.sleep(0.5)
    tracks_dir = v6_dir / "tracks"
    oneshot_dir = v6_dir / "drum_oneshots"
    ir_dir = v6_dir / "fx_irs"
    prev_dir = v6_dir / "previews"
    for d in (tracks_dir, oneshot_dir, ir_dir, prev_dir):
        d.mkdir(parents=True, exist_ok=True)

    dur_s = float(s23["duration_s"])
    n_samp = int(round(dur_s * SR))
    stems: List[Dict[str, Any]] = s23["stems"]
    drum_records = [r for r in stems if r["category"] == "drum"]
    melodic_records = [r for r in stems if r["category"] == "melodic"]
    audio_fx_records = [r for r in stems if r["category"] == "audio_fx"]
    vocal_records = [r for r in stems if r["category"] == "vocal"]

    bpm, bpm_src = detect_bpm(stems_dir, orig_wav, bpm_override)
    tempo_map = detect_tempo_map(stems_dir, orig_wav, bpm)
    key_name, scale_pcs, key_conf = detect_key(dry_dir, melodic_records, orig_wav, key_override, wet_dir=wet_dir)
    key_sections = detect_key_sections(dry_dir, melodic_records, orig_wav, wet_dir=wet_dir)
    print(
        f"=== [STAGE 4] '{track_name}' | BPM={bpm:.2f} ({bpm_src}, range={tempo_map['bpm_min']:.1f}-{tempo_map['bpm_max']:.1f}, "
        f"std={tempo_map['bpm_std']:.2f}, var={tempo_map['is_variable_tempo']}) | "
        f"Key={key_name} (corr={key_conf:.3f}, sections={len(key_sections)}) | dur={dur_s:.1f}s ===",
        flush=True,
    )

    # 1. Drums
    all_inst_instruments: List[pretty_midi.Instrument] = []
    all_with_vox_instruments: List[pretty_midi.Instrument] = []
    midi_tracks_meta: List[Dict[str, Any]] = []
    synth_sum_inst = np.zeros(n_samp, dtype=np.float64)
    track_seq = 1

    if drum_records:
        drum_inst, drum_metrics, kit_samples = transcribe_adaptive_drums_generic(drum_records, dry_dir, oneshot_dir)
        drum_tid = f"{track_seq:02d}_drums_adaptive_kit"
        track_seq += 1
        drum_inst.name = drum_tid
        save_single_track_midi(drum_inst, tracks_dir / f"{drum_tid}.mid", bpm)
        all_inst_instruments.append(drum_inst)
        all_with_vox_instruments.append(drum_inst)

        drum_syn = render_instrument_audio(drum_inst, dur_s, kit_samples=kit_samples)
        # Match drum dry sum RMS for verification ensemble mix
        drum_dry_sum = np.zeros(n_samp, dtype=np.float64)
        for rec in drum_records:
            a = to_mono(sf.read(str(dry_dir / rec["dry_file"]), dtype="float32", always_2d=True)[0])
            drum_dry_sum[: min(n_samp, len(a))] += a[: min(n_samp, len(a))]
        g_d = (10.0 ** (active_rms_db(drum_dry_sum) / 20.0)) / (10.0 ** (active_rms_db(drum_syn) / 20.0) + 1e-12)
        synth_sum_inst += drum_syn[:n_samp] * min(4.0, g_d)
        drum_ab_sections = export_multi_regime_ab_mp3(
            drum_dry_sum.astype(np.float32), drum_syn, prev_dir / f"AB_{drum_tid}.mp3", seg_dur_s=10.0
        )

        midi_tracks_meta.append({
            "id": drum_tid,
            "category": "drum",
            "role": f"Drums (Adaptive {len(drum_metrics['articulations'])}-Articulation Kit: {', '.join(r['drum_piece'] for r in drum_records)})",
            "midi_file": f"{drum_tid}.mid",
            "stem_cnames": [r["cname"] for r in drum_records],
            "ab_preview_sections": drum_ab_sections,
            "metrics": drum_metrics,
        })

    # 2. Melodic & Vocal Guide Tracks (parallelized across CPU/ONNX + CUDA torchfcpe for 0.00 dB loss speedup!)
    from concurrent.futures import ThreadPoolExecutor

    mel_vox_jobs = []
    for rec in melodic_records + vocal_records:
        tid = f"{track_seq:02d}_{rec['slug']}"
        track_seq += 1
        mel_vox_jobs.append((tid, rec))

    def _process_mel_vox_job(job: Tuple[str, Dict[str, Any]]) -> Dict[str, Any]:
        tid, rec = job
        cfg = stem_transcription_defaults(rec)
        dry_wav = dry_dir / rec["dry_file"]
        wet_wav = wet_dir / rec["wet_file"]
        prof = rec.get("profile") or {}
        is_soft_keys = (
            cfg["mode"] == "poly"
            and rec["category"] == "melodic"
            and float(prof.get("onset_per_sec", 2.0)) < 1.25
            and float(prof.get("centroid_hz", 1000.0)) < 800.0
        )
        bp_kwargs = {"onset_thresh": 0.34, "frame_thresh": 0.24, "max_poly": 8} if is_soft_keys else {}
        logs_local = [
            f"\n=== [MIDI {tid}] {rec['role']} (mode={cfg['mode']}, f={cfg['fmin']:.0f}-{cfg['fmax']:.0f} Hz"
            f"{', soft-keys' if is_soft_keys else ''}) ==="
        ]

        def _score_candidate(m: Dict[str, Any], is_poly: bool) -> float:
            n_cnt = max(1, int(m.get("notes", 0)))
            m2_rate = float(m.get("m2_clashes", 0)) / float(n_cnt)
            leak_rate = float(m.get("silent_leaks", 0)) / float(n_cnt)
            base_sc = (
                1.25 * float(m.get("cqt84_sim", 0.0))
                + 0.35 * float(m.get("chroma_sim", 0.0))
                + 0.25 * float(m.get("onset_f1", 0.0))
                + 0.15 * float(m.get("note_coverage", 0.0))
                - 0.30 * min(0.5, leak_rate)
            )
            if is_poly:
                base_sc -= 0.60 * min(0.5, m2_rate)
            return base_sc

        def _transcribe_one(src_wav: Path) -> Tuple[pretty_midi.Instrument, np.ndarray, Dict[str, Any], str]:
            if cfg["mode"] == "mono":
                _inst = transcribe_monophonic_viterbi(
                    src_wav, tid, cfg["program"], cfg["fmin"], cfg["fmax"],
                    use_pitch_bend=cfg["bend"], harmonic_octave_guard=cfg["oct_guard"],
                )
                _inst = apply_midi_hygiene(_inst, src_wav, cfg["mode"], rec["slug"], cfg["min_p"], cfg["max_p"])
                _syn = render_instrument_audio(_inst, dur_s, timbre=cfg["timbre"])
                _met = evaluate_melodic_track(src_wav, _syn, _inst, scale_pcs)
                return _inst, _syn, _met, "ViterbiMono"

            # Polyphonic/ambiguous melodic stems: compete WhiteNMF vs BasicPitch vs ViterbiMono (torchfcpe)
            # using stem-fitted single-instrument H1..H10 harmonics so bright monophonic sawtooth/clav riffs
            # NEVER get beaten by 5-note harmonic-overtone clusters cheating a dull hardcoded synth!
            candidates: List[Tuple[str, pretty_midi.Instrument, np.ndarray, Dict[str, Any], float]] = []
            if rec["category"] == "melodic":
                try:
                    _inst_nmf = transcribe_polyphonic_whitened_nmf(
                        src_wav, tid, cfg["program"], cfg["fmin"], cfg["fmax"],
                        max_poly=8 if is_soft_keys else 6,
                        soft_keys=bool(is_soft_keys),
                    )
                    _inst_nmf = apply_midi_hygiene(_inst_nmf, src_wav, cfg["mode"], rec["slug"], cfg["min_p"], cfg["max_p"])
                    _h_nmf = fit_stem_harmonic_profile(src_wav, _inst_nmf)
                    _syn_nmf = render_instrument_audio(_inst_nmf, dur_s, timbre=cfg["timbre"], custom_harmonics=_h_nmf)
                    _met_nmf = evaluate_melodic_track(src_wav, _syn_nmf, _inst_nmf, scale_pcs)
                    candidates.append(("WhiteNMF", _inst_nmf, _syn_nmf, _met_nmf, _score_candidate(_met_nmf, True)))
                except Exception as e_nmf:
                    logs_local.append(f"  [WARN] WhiteNMF failed on {tid} ({e_nmf}); continuing with BasicPitch.")

                # Also compete clean monophonic ViterbiMono (torchfcpe) on non-soft-keys melodic stems:
                # catches bright staccato monophonic synth/clav/guitar riffs whose strong H2..H7 fooled poly detection!
                if not is_soft_keys:
                    try:
                        _inst_vm = transcribe_monophonic_viterbi(
                            src_wav, tid, cfg["program"], cfg["fmin"], cfg["fmax"],
                            use_pitch_bend=False, harmonic_octave_guard=True,
                        )
                        _inst_vm = apply_midi_hygiene(_inst_vm, src_wav, "mono", rec["slug"], cfg["min_p"], cfg["max_p"])
                        if len(_inst_vm.notes) >= 12:
                            _h_vm = fit_stem_harmonic_profile(src_wav, _inst_vm)
                            _syn_vm = render_instrument_audio(_inst_vm, dur_s, timbre=cfg["timbre"], custom_harmonics=_h_vm)
                            _met_vm = evaluate_melodic_track(src_wav, _syn_vm, _inst_vm, scale_pcs)
                            # Small parsimony bonus (+0.025) when a clean 1-voice line explains the exact same audio as 4-5 voices!
                            candidates.append(("ViterbiMono", _inst_vm, _syn_vm, _met_vm, _score_candidate(_met_vm, False) + 0.025))
                    except Exception as e_vm:
                        logs_local.append(f"  [WARN] ViterbiMono candidate failed on {tid} ({e_vm}).")

            try:
                _inst_bp = transcribe_polyphonic_basic_pitch(
                    src_wav, tid, cfg["program"], cfg["fmin"], cfg["fmax"], **bp_kwargs
                )
                _inst_bp = apply_midi_hygiene(_inst_bp, src_wav, cfg["mode"], rec["slug"], cfg["min_p"], cfg["max_p"])
                _h_bp = fit_stem_harmonic_profile(src_wav, _inst_bp) if rec["category"] == "melodic" else None
                _syn_bp = render_instrument_audio(_inst_bp, dur_s, timbre=cfg["timbre"], custom_harmonics=_h_bp)
                _met_bp = evaluate_melodic_track(src_wav, _syn_bp, _inst_bp, scale_pcs)
                candidates.append(("BasicPitch", _inst_bp, _syn_bp, _met_bp, _score_candidate(_met_bp, True)))
            except Exception as e:
                logs_local.append(f"  [WARN] Basic Pitch failed on {tid} ({e}).")

            if not candidates:
                _inst_fb = transcribe_monophonic_viterbi(src_wav, tid, cfg["program"], cfg["fmin"], cfg["fmax"], use_pitch_bend=False)
                _inst_fb = apply_midi_hygiene(_inst_fb, src_wav, "mono", rec["slug"], cfg["min_p"], cfg["max_p"])
                _syn_fb = render_instrument_audio(_inst_fb, dur_s, timbre=cfg["timbre"])
                _met_fb = evaluate_melodic_track(src_wav, _syn_fb, _inst_fb, scale_pcs)
                return _inst_fb, _syn_fb, _met_fb, "ViterbiFallback"

            candidates.sort(key=lambda c: c[4], reverse=True)
            if len(candidates) > 1:
                c_desc = " | ".join(
                    f"{nm}: sc={sc:.3f} (cqt84={mt['cqt84_sim']:.3f}, ch={mt['chroma_sim']:.3f}, "
                    f"f1={mt['onset_f1']:.3f}, cov={mt['note_coverage']:.2f}, m2={mt['m2_clashes']}, n={mt['notes']}, medD={mt['med_dur_s']:.2f}s)"
                    for nm, _, _, mt, sc in candidates
                )
                logs_local.append(f"  [POLY-SELECT {tid}] {candidates[0][0]} WON -> {c_desc}")
            best_nm, best_i, best_s, best_m, _ = candidates[0]
            return best_i, best_s, best_m, best_nm

        inst, syn, metrics, amt_engine = _transcribe_one(dry_wav)
        eval_wav = dry_wav

        is_active_melodic = (
            rec["category"] == "melodic"
            and wet_wav.exists()
            and float(prof.get("active_frac", 0.0)) >= 0.05
            and float(prof.get("active_rms_db", -99.0)) > -42.0
        )
        if is_active_melodic and (
            metrics["notes"] < 20 or metrics["onset_f1"] < 0.25 or metrics["chroma_sim"] < 0.72 or metrics["cqt84_sim"] < 0.62
        ):
            m_dry_vs_wet = evaluate_melodic_track(wet_wav, syn, inst, scale_pcs)
            inst_wet, syn_wet, m_wet, eng_wet = _transcribe_one(wet_wav)
            is_p = (cfg["mode"] == "poly")
            s_dry = _score_candidate(m_dry_vs_wet, is_p) + (0.15 if m_dry_vs_wet["notes"] >= 20 else 0.0)
            s_wet = _score_candidate(m_wet, is_p) + (0.15 if m_wet["notes"] >= 20 else 0.0)
            if (s_wet >= s_dry + 0.04) or (metrics["notes"] < 15 and m_wet["notes"] >= 25 and m_wet["chroma_sim"] >= 0.70):
                logs_local.append(
                    f"  [WET-FALLBACK {tid}] dry ({amt_engine}, n={metrics['notes']}, cqt84={m_dry_vs_wet['cqt84_sim']:.3f}, ch={m_dry_vs_wet['chroma_sim']:.3f}, f1={m_dry_vs_wet['onset_f1']:.3f}) "
                    f"-> wet ({eng_wet}, n={m_wet['notes']}, cqt84={m_wet['cqt84_sim']:.3f}, ch={m_wet['chroma_sim']:.3f}, f1={m_wet['onset_f1']:.3f}) ADOPTED!"
                )
                inst, syn, metrics, eval_wav, amt_engine = inst_wet, syn_wet, m_wet, wet_wav, eng_wet

        metrics["amt_engine"] = amt_engine
        save_single_track_midi(inst, tracks_dir / f"{tid}.mid", bpm)
        logs_local.append(
            f"  -> [{amt_engine}] notes={metrics['notes']:4d} bends={metrics['pitch_bends']:4d} | cqt84={metrics['cqt84_sim']:.3f} | "
            f"chroma={metrics['chroma_sim']:.3f} | cov={metrics['note_coverage']:.2f} | onset_f1={metrics['onset_f1']:.3f} | "
            f"m2={metrics['m2_clashes']} | medDur={metrics['med_dur_s']:.2f}s | lag={metrics['lag_ms']:+.1f}ms | leaks={metrics['silent_leaks']} | in_key={metrics['in_key_pct']}%"
        )
        ref_mono = to_mono(sf.read(str(eval_wav), dtype="float32", always_2d=True)[0])
        ab_sections = export_multi_regime_ab_mp3(ref_mono, syn, prev_dir / f"AB_{tid}.mp3", seg_dur_s=10.0)
        return {
            "tid": tid, "rec": rec, "inst": inst, "syn": syn, "ref_mono": ref_mono,
            "ab_preview_sections": ab_sections,
            "metrics": metrics, "logs": logs_local,
        }

    _mv_workers = 1 if n_samp > SR * 240 else min(2, max(1, len(mel_vox_jobs)))
    with ThreadPoolExecutor(max_workers=_mv_workers) as _ex_mv:
        mv_results = list(_ex_mv.map(_process_mel_vox_job, mel_vox_jobs))

    for res_mv in mv_results:
        for _ln in res_mv["logs"]:
            print(_ln, flush=True)
        rec = res_mv["rec"]
        inst = res_mv["inst"]
        syn = res_mv["syn"]
        ref_mono = res_mv["ref_mono"]
        all_with_vox_instruments.append(inst)
        if rec["category"] == "melodic":
            all_inst_instruments.append(inst)
            if len(inst.notes) > 0:
                g_m = (10.0 ** (active_rms_db(ref_mono) / 20.0)) / (10.0 ** (active_rms_db(syn) / 20.0) + 1e-12)
                synth_sum_inst += syn[:n_samp] * min(4.0, g_m)

        midi_tracks_meta.append({
            "id": res_mv["tid"],
            "category": rec["category"],
            "role": rec["role"],
            "midi_file": f"{res_mv['tid']}.mid",
            "stem_cnames": [rec["cname"]],
            "ab_preview_sections": res_mv.get("ab_preview_sections", []),
            "metrics": res_mv["metrics"],
        })

    # 2b. Unpitched Auxiliary Percussion / Audio FX Passthrough Tracks (no fake Basic Pitch MIDI!)
    for rec in audio_fx_records:
        tid = f"{track_seq:02d}_{rec['slug']}"
        track_seq += 1
        dry_wav = dry_dir / rec["dry_file"]
        ref_mono = to_mono(sf.read(str(dry_wav), dtype="float32", always_2d=True)[0])
        synth_sum_inst[: min(n_samp, len(ref_mono))] += ref_mono[: min(n_samp, len(ref_mono))]
        print(f"\n=== [AUDIO PASSTHROUGH {tid}] {rec['role']} (unpitched/FX — preserved as clean audio) ===", flush=True)
        midi_tracks_meta.append({
            "id": tid,
            "category": "audio_fx",
            "role": rec["role"],
            "midi_file": None,
            "stem_cnames": [rec["cname"]],
            "metrics": {"audio_passthrough": True},
        })

    # 3. Write combined multi-track MIDIs + DAW-ready companion MIDIs
    pm_inst = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pm_inst.instruments.extend(all_inst_instruments)
    inst_mid_path = v6_dir / f"{track_name}_full_v6_instrumental.mid"
    pm_inst.write(str(inst_mid_path))

    pm_vox = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pm_vox.instruments.extend(all_with_vox_instruments)
    vox_mid_path = v6_dir / f"{track_name}_full_v6_with_vocal_guide.mid"
    pm_vox.write(str(vox_mid_path))

    for src_mid in (inst_mid_path, vox_mid_path):
        daw_dst = src_mid.with_name(f"{src_mid.stem}_daw_ready.mid")
        write_daw_ready_midi(src_mid, daw_dst, include_trilian_bass_track=True, smooth_pitch_bends=True, de_echo_chord_tracks=True)

    # Save dry rendered instrumental mix & 4 auto-spaced ensemble verification previews
    pk_s = float(np.max(np.abs(synth_sum_inst)) + 1e-12)
    synth_norm = (synth_sum_inst / max(1.0, pk_s / 0.90)).astype(np.float32)
    sf.write(str(v6_dir / "rendered_v6_instrumental_dry.wav"), np.stack([synth_norm, synth_norm], axis=-1), SR, subtype="PCM_16")

    orig_dry_mix = to_mono(sf.read(str(deep_dir / s23["dry_mix_file"]), dtype="float32", always_2d=True)[0])
    win_ens = min(20.0, max(8.0, dur_s / 5.0))
    ens_jobs = [
        (sec_name, max(0.0, min(dur_s - win_ens, dur_s * frac)))
        for sec_name, frac in [("early", 0.08), ("mid1", 0.30), ("mid2", 0.56), ("late", 0.78)]
    ]
    with ThreadPoolExecutor(max_workers=4) as _ex_ens:
        list(_ex_ens.map(lambda j: export_ab_mp3(orig_dry_mix, synth_norm, prev_dir / f"ensemble_{j[0]}_{int(j[1])}s.mp3", j[1], win_ens), ens_jobs))

    # 4. Exact Dry -> Wet FX measurement + 2.5s Wiener Deconvolution IRs for EVERY stem (parallelized across cores)
    print("\n=== [FX] Measuring exact Dry->Wet FX & deconvolving 2.5s Wiener IRs ===", flush=True)
    lead_vox_rec = next((r for r in vocal_records if "lead" in r["slug"]), None)
    if lead_vox_rec:
        ref_vox_db = active_rms_db(sf.read(str(wet_dir / lead_vox_rec["wet_file"]), dtype="float32", always_2d=True)[0])
    else:
        ref_vox_db = active_rms_db(sf.read(str(orig_wav), dtype="float32", always_2d=True)[0])

    def _run_fx_one(rec: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        cname = rec["cname"]
        fx_p = (fx_dir / rec["fx_only_file"]) if rec.get("fx_only_file") else None
        fx_info = measure_fx_and_export_ir(
            cname, dry_dir / rec["dry_file"], wet_dir / rec["wet_file"], fx_p, ir_dir / f"{cname}_ir.wav", ref_vox_db, bpm
        )
        return cname, fx_info

    fx_report: Dict[str, Any] = {}
    _fx_workers = min(3, max(1, len(stems))) if n_samp > SR * 240 else min(6, max(1, len(stems)))
    with ThreadPoolExecutor(max_workers=_fx_workers) as _ex_fx:
        for cname, fx_info in _ex_fx.map(_run_fx_one, stems):
            fx_report[cname] = fx_info
            print(
                f"  [{cname:28s}] wet={fx_info['wet_active_rms_db']:+5.1f}dB | fader={fx_info['daw_fader_vs_lead_vocal_db']:+5.1f}dB | "
                f"wet%={fx_info['wet_mix_est_pct']:4.1f}% | RT60={fx_info['rt60_s']:.2f}s | ir={fx_info['ir_file']}",
                flush=True,
            )

    write_daw_fx_guide(
        v6_dir / "DAW_FX_GUIDE.md",
        track_name,
        bpm,
        key_name,
        fx_report,
        tempo_map=tempo_map,
        key_sections=key_sections,
    )

    report = {
        "track_name": track_name,
        "bpm": bpm,
        "bpm_source": bpm_src,
        "tempo_map": tempo_map,
        "beat_ms": round(60000.0 / bpm, 2),
        "key": key_name,
        "key_confidence": key_conf,
        "key_sections": key_sections,
        "duration_s": dur_s,
        "sample_rate": SR,
        "instrumental_midi": inst_mid_path.name,
        "instrumental_daw_ready_midi": f"{inst_mid_path.stem}_daw_ready.mid",
        "with_vocal_guide_midi": vox_mid_path.name,
        "with_vocal_guide_daw_ready_midi": f"{vox_mid_path.stem}_daw_ready.mid",
        "tracks": midi_tracks_meta,
        "fx_blueprint": fx_report,
        "elapsed_s": round(time.time() - t0, 2),
    }
    rep_path = v6_dir / "v6_midi_and_fx_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== STAGE 4 MIDI+FX COMPLETE in {report['elapsed_s']}s -> {rep_path} ===", flush=True)
    return rep_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Zero-Config Stage 4 MIDI Transcription + FX IR Blueprint.")
    ap.add_argument("track_name", help="Track slug under output/<track_name>/")
    ap.add_argument("--bpm", type=float, default=None, help="Optional manual BPM override")
    ap.add_argument("--key", type=str, default=None, help="Optional manual key override (e.g. 'Bb minor')")
    args = ap.parse_args()
    run_stage4_midi_fx(args.track_name, bpm_override=args.bpm, key_override=args.key)


if __name__ == "__main__":
    main()
