#!/usr/bin/env python3
"""
Dynamic Instrument Control & Expanded Synthesis/Acoustic Basis (`dynamic_instrument_pro.py`)
=============================================================================================
Fixes dynamic instrument mismatches AT THE MUSICAL PERFORMANCE & SYNTHESIS SOURCE — never via
downstream EQ band-aids — and provides general song-agnostic out-of-library acoustic primitives:

  1. `calibrate_polyphonic_midi_velocities_to_ref` (re-exported from `audio_midi_pro.py`):
       Per-note narrowband f0 + weighted H2 velocity calibration & acoustic sustain-release guard.
  2. `calibrate_drum_midi_articulations_to_ref`:
       Per-hit attack/tail acoustic analysis -> closed (`42`) vs open (`46`) hi-hat articulation
       classification + per-piece/per-articulation physics log-amplitude velocity calibration.
  3. `calibrate_surge_timbre_and_noise_to_ref` (re-exported from `inverse_synth_surge.py`):
       Analytical active-frame flatness, HF air share, E95, 6-14 kHz slope, harmonic richness,
       and unison FWHM -> Surge XT `a_noise_volume`, `a_noise_color`, `a_filter_2_cutoff`, etc.
  4. `extract_single_cycle_wavetable`:
       Closed-form coherent harmonic-profile extraction -> seamless periodic single-cycle wavetable.
  5. `ddsp_harmonic_noise_resynthesize`:
       Zero-guesswork additive harmonic (`A_1..A_N`) + filtered breath/bow residual noise resynthesis.
  6. `extract_auto_multisample_sfz`:
       Automatic clean isolated-note multisample extraction -> click-free `.wav`s + valid `.sfz`
       playable directly by both our Rust `sfz_engine.rs` and Python `sfz_melodic_engine.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, stft

from audio_midi_pro import (
    _load_midi_full_events,
    calibrate_polyphonic_midi_velocities_to_ref,
    midi_name,
    parse_midi_notes,
    write_midi_notes,
)
from inverse_synth_surge import (
    _estimate_f0_harmonics_and_poly,
    _find_onset_aligned_windows,
    _get_dsp_tables,
    calibrate_surge_timbre_and_noise_to_ref,
)

__all__ = [
    "calibrate_polyphonic_midi_velocities_to_ref",
    "calibrate_drum_midi_articulations_to_ref",
    "calibrate_surge_timbre_and_noise_to_ref",
    "extract_single_cycle_wavetable",
    "ddsp_harmonic_noise_resynthesize",
    "extract_auto_multisample_sfz",
]


# =============================================================================
# SHARED AUDIO / MIDI HELPERS
# =============================================================================
def _to_mono_f64(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[1] == 2:
            mono = 0.5 * (arr[:, 0] + arr[:, 1])
        elif arr.shape[0] == 2:
            mono = 0.5 * (arr[0, :] + arr[1, :])
        else:
            mono = np.mean(arr, axis=1)
    else:
        mono = arr.reshape(-1)
    return np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)


def _to_stereo_f64(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        st = np.column_stack([arr, arr])
    elif arr.ndim == 2 and arr.shape[1] >= 2:
        st = arr[:, :2].copy()
    elif arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
        st = arr.T.copy()
    else:
        flat = arr.reshape(-1)
        st = np.column_stack([flat, flat])
    return np.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)


def _coerce_midi_notes(midi_notes: list[dict[str, Any]] | str | Path) -> list[dict[str, Any]]:
    if isinstance(midi_notes, (str, Path)):
        notes, _, _ = parse_midi_notes(Path(midi_notes))
        return notes
    out: list[dict[str, Any]] = []
    for n in midi_notes:
        st = float(n["start"])
        en = max(st + 0.03, float(n["end"]))
        p = int(round(float(n["pitch"])))
        v = int(round(float(n.get("vel", n.get("velocity", 96)))))
        out.append({"start": st, "end": en, "pitch": int(np.clip(p, 0, 127)), "vel": int(np.clip(v, 1, 127))})
    out.sort(key=lambda z: (z["start"], z["pitch"]))
    return out


# =============================================================================
# 1. PER-ARTICULATION DRUM MIDI VELOCITY & OPEN/CLOSED HI-HAT CALIBRATION
# =============================================================================
def _match_drum_ref_key(drum_ref_map: dict[str, Any], piece: str) -> str | None:
    if piece in drum_ref_map:
        return piece
    pl = str(piece).lower()
    if "clap" in pl:
        toks_primary: tuple[str, ...] = ("03_drum_clap", "drum_clap", "clap")
        toks_fallback: tuple[str, ...] = ()
    elif "rim" in pl or "stick" in pl:
        toks_primary = ("04_drum_rimshot", "drum_rimshot", "rimshot", "sidestick", "rim", "stick")
        toks_fallback = ()
    elif "tom" in pl:
        toks_primary = ("03_toms", "05_toms", "toms", "tom")
        toks_fallback = ()
    elif "snare" in pl:
        toks_primary = ("02_snare", "snare")
        toks_fallback = ("clap", "rim")
    elif "kick" in pl or "bd" in pl:
        toks_primary = ("01_kick", "kick", "bd")
        toks_fallback = ()
    elif "_hh" in pl or "hihat" in pl or "hat" in pl:
        toks_primary = ("03_hh", "04_hh", "06_hh", "_hh", "hihat", "hat")
        toks_fallback = ()
    elif "ride" in pl:
        toks_primary = ("05_ride", "ride")
        toks_fallback = ()
    elif "crash" in pl or "cym" in pl:
        toks_primary = ("05_crash", "crash", "cym")
        toks_fallback = ()
    else:
        toks_primary = (pl,)
        toks_fallback = ()
    for toks in (toks_primary, toks_fallback):
        if not toks:
            continue
        for k in drum_ref_map.keys():
            kl = str(k).lower()
            if any(t in kl for t in toks):
                return k
    return None


def calibrate_drum_midi_articulations_to_ref(
    drum_midi_path: str | Path,
    drum_ref_map: dict[str, np.ndarray],
    out_midi_path: str | Path,
    sr: int = 44100,
    *,
    vel_exp_by_piece: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Per-piece & per-articulation drum MIDI calibration against isolated reference stems.

    Fixes mid-velocity drum dynamics (e.g. `03_hh vel_61_90: -4.67 dB`, `02_snare` velocity curve)
    and open-vs-closed hi-hat articulation errors AT THE DRUM MIDI SOURCE:
      1. For each drum piece (`01_kick`: {35,36}, `02_snare`: {37,38,39,40}, `03_hh`: {42,44,46}),
         measures exact per-hit attack RMS (`0..60 ms`) and tail RMS (`60..180 ms`) in `drum_ref_map`.
      2. Open vs Closed Hi-Hat Articulation Classification (`42` vs `46`):
         Ignoring hits closely followed by another hit `< 90 ms` away:
           - Crisp tight hits (`tail_db - atk_db < -11.5 dB`) -> `MIDI 42` (closed hi-hat, dur <= 75 ms).
           - Genuine sustained open splashes (`tail_db - atk_db > -6.5 dB` AND high `5-14 kHz` tail)
             -> `MIDI 46` (open hi-hat, dur 160-280 ms).
      3. Physics Log-Amplitude Velocity Calibration (per piece & per articulation):
           `vel = 122 * 10^((hit_db - p96_db) / (20.0 * vel_scale))` clamped to `[28, 125]`.
    """
    t0_wall = time.perf_counter()
    in_p = Path(drum_midi_path)
    out_p = Path(out_midi_path)

    notes_raw, pitch_bends, ccs, tpb, tempo = _load_midi_full_events(in_p)
    if not notes_raw:
        if in_p.resolve() != out_p.resolve():
            out_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(in_p, out_p)
        return {
            "total_hits": 0,
            "hh_closed_count": 0,
            "hh_open_count": 0,
            "hh_reclassified": 0,
            "vel_calibrated_by_piece": {},
            "elapsed_s": round(time.perf_counter() - t0_wall, 4),
        }

    # Copy notes so we can update in-place by index while preserving non-calibrated pieces (toms/crash)
    notes_out: list[dict[str, Any]] = [
        {
            "start": float(n["start"]),
            "end": max(float(n["start"]) + 0.03, float(n["end"])),
            "pitch": int(n["pitch"]),
            "vel": int(np.clip(int(n.get("vel", 96)), 1, 127)),
        }
        for n in notes_raw
    ]

    v_exp_map = vel_exp_by_piece if isinstance(vel_exp_by_piece, dict) else {}

    def _get_vexp(pk_name: str, default_v: float) -> float:
        mk = _match_drum_ref_key(v_exp_map, pk_name)
        if mk is not None and v_exp_map.get(mk) is not None:
            return float(v_exp_map[mk])
        return float(default_v)

    _snare_ref_k = _match_drum_ref_key(drum_ref_map, "02_snare")
    _clap_ref_k = _match_drum_ref_key(drum_ref_map, "03_drum_clap")
    _rim_ref_k = _match_drum_ref_key(drum_ref_map, "04_drum_rimshot")
    _has_sep_clap = _clap_ref_k is not None and (
        _snare_ref_k is None or _clap_ref_k != _snare_ref_k or "clap" in str(_clap_ref_k).lower()
    )
    _has_sep_rim = _rim_ref_k is not None and (
        _snare_ref_k is None or _rim_ref_k != _snare_ref_k or "rim" in str(_rim_ref_k).lower()
    )
    _snare_pitches = {38, 40}
    if not _has_sep_clap:
        _snare_pitches.add(39)
    if not _has_sep_rim:
        _snare_pitches.add(37)

    piece_specs: list[tuple[str, set[int], float]] = [
        ("01_kick", {35, 36}, _get_vexp("01_kick", 0.68)),
        ("02_snare", _snare_pitches, _get_vexp("02_snare", 0.94)),
    ]
    if _has_sep_clap and _clap_ref_k is not None:
        piece_specs.append((str(_clap_ref_k), {39}, _get_vexp(str(_clap_ref_k), 0.94)))
    if _has_sep_rim and _rim_ref_k is not None:
        piece_specs.append((str(_rim_ref_k), {37}, _get_vexp(str(_rim_ref_k), 0.94)))
    piece_specs.extend([
        ("03_toms", {41, 43, 45, 47, 48, 50}, _get_vexp("03_toms", 1.0)),
        ("03_hh", {42, 44, 46}, _get_vexp("03_hh", 1.05)),
        ("05_ride", {51, 53}, _get_vexp("05_ride", 1.0)),
        ("05_crash", {49, 52, 55, 57}, _get_vexp("05_crash", 1.0)),
    ])

    hh_closed_count = 0
    hh_open_count = 0
    hh_reclassified = 0
    vel_cal_report: dict[str, Any] = {}

    for piece_name, pitch_set, default_vel_scale in piece_specs:
        idxs = [i for i, n in enumerate(notes_out) if n["pitch"] in pitch_set]
        idxs.sort(key=lambda i: (notes_out[i]["start"], notes_out[i]["pitch"]))
        if not idxs:
            vel_cal_report[piece_name] = {"hits": 0, "calibrated": 0}
            continue

        ref_key = _match_drum_ref_key(drum_ref_map, piece_name)
        if ref_key is None or drum_ref_map[ref_key] is None:
            if piece_name == "03_hh":
                hh_closed_count = sum(1 for i in idxs if notes_out[i]["pitch"] in (42, 44))
                hh_open_count = sum(1 for i in idxs if notes_out[i]["pitch"] == 46)
            vel_cal_report[piece_name] = {"hits": len(idxs), "calibrated": 0, "reason": "missing_ref"}
            continue

        mono = _to_mono_f64(drum_ref_map[ref_key])
        n_samp = len(mono)
        if n_samp < 512 or float(np.sqrt(np.mean(mono * mono) + 1e-18)) < 1e-6:
            if piece_name == "03_hh":
                hh_closed_count = sum(1 for i in idxs if notes_out[i]["pitch"] in (42, 44))
                hh_open_count = sum(1 for i in idxs if notes_out[i]["pitch"] == 46)
            vel_cal_report[piece_name] = {"hits": len(idxs), "calibrated": 0, "reason": "silent_ref"}
            continue

        # Pre-filter 5-14 kHz band once for hi-hat open splash verification
        hf_hh: np.ndarray | None = None
        if piece_name == "03_hh":
            nyq = 0.5 * float(sr)
            hi_cut = min(14000.0, nyq * 0.92)
            lo_cut = min(5000.0, hi_cut * 0.65)
            sos_hf = butter(2, [lo_cut, hi_cut], btype="bandpass", fs=int(sr), output="sos")
            hf_hh = sosfiltfilt(sos_hf, mono)

        # Measure per-hit attack RMS (0..60 ms), tail RMS (60..180 ms), body RMS (0..140 ms), & HF tail share
        hit_stats: list[dict[str, Any]] = []
        for k_pos, idx in enumerate(idxs):
            t_hit = notes_out[idx]["start"]
            t_next = notes_out[idxs[k_pos + 1]]["start"] if (k_pos + 1) < len(idxs) else (n_samp / float(sr) + 1.0)
            dt_next = t_next - t_hit

            # Attack window: [t - 4ms, t + 60ms] (capped cleanly before next hit if very rapid flam)
            a0 = max(0, int(round((t_hit - 0.004) * sr)))
            a1 = min(n_samp, int(round(min(t_hit + 0.060, t_next - 0.006) * sr)))
            if a1 <= a0 + 16:
                a1 = min(n_samp, a0 + max(32, int(round(0.020 * sr))))
            seg_atk = mono[a0:a1]
            atk_rms = float(np.sqrt(np.mean(seg_atk * seg_atk) + 1e-18)) if len(seg_atk) > 0 else 1e-9
            atk_db = 20.0 * math.log10(atk_rms + 1e-12)

            # Tail window: [t + 60ms, min(t + 180ms, next_hit - 12ms)]
            crowded = dt_next < 0.090
            t0 = min(n_samp, max(a1, int(round((t_hit + 0.060) * sr))))
            t1 = min(n_samp, int(round(min(t_hit + 0.180, t_next - 0.012) * sr)))
            if (not crowded) and t1 > t0 + 32:
                seg_tail = mono[t0:t1]
                tail_e = float(np.mean(seg_tail * seg_tail))
                tail_rms = math.sqrt(max(tail_e, 1e-18))
                tail_db = 20.0 * math.log10(tail_rms + 1e-12)
                if hf_hh is not None:
                    seg_hf = hf_hh[t0:t1]
                    hf_e = float(np.mean(seg_hf * seg_hf))
                    hf_tail_share = float(hf_e / (tail_e + 1e-18))
                    hf_tail_db = 10.0 * math.log10(max(hf_e, 1e-18))
                else:
                    hf_tail_share = 0.0
                    hf_tail_db = -120.0
            else:
                tail_db = atk_db - 24.0
                hf_tail_share = 0.0
                hf_tail_db = -120.0

            # Full hit body window (0..140 ms, capped before next hit) for open-hat loudness parity
            b1 = min(n_samp, int(round(min(t_hit + 0.140, t_next - 0.008) * sr)))
            if b1 <= a0 + 16:
                b1 = a1
            seg_body = mono[a0:b1]
            body_rms = float(np.sqrt(np.mean(seg_body * seg_body) + 1e-18)) if len(seg_body) > 0 else atk_rms
            body_db = 20.0 * math.log10(body_rms + 1e-12)

            hit_stats.append(
                {
                    "idx": idx,
                    "t": t_hit,
                    "dt_next": dt_next,
                    "crowded": crowded,
                    "orig_pitch": notes_out[idx]["pitch"],
                    "orig_vel": notes_out[idx]["vel"],
                    "atk_db": atk_db,
                    "tail_db": tail_db,
                    "tail_rel_db": tail_db - atk_db,
                    "body_db": body_db,
                    "hf_tail_share": hf_tail_share,
                    "hf_tail_db": hf_tail_db,
                }
            )

        # Robust reference peak anchor (`p96_db`) across active hits
        atk_dbs = np.array([h["atk_db"] for h in hit_stats], dtype=np.float64)
        act_atk = atk_dbs[atk_dbs > -62.0]
        p96_atk_db = float(np.percentile(act_atk, 96)) if len(act_atk) >= 3 else float(np.max(atk_dbs))

        # Hi-Hat Open (46) vs Closed (42) vs Pedal Choke (44) Articulation Classification & Velocity Calibration
        if piece_name == "03_hh":
            hf_tail_dbs = np.array([h["hf_tail_db"] for h in hit_stats if not h["crowded"]], dtype=np.float64)
            p90_hf_tail = float(np.percentile(hf_tail_dbs, 90)) if len(hf_tail_dbs) >= 4 else (p96_atk_db - 18.0)

            for h in hit_stats:
                orig_p = h["orig_pitch"]
                dt_next = h["dt_next"]
                tr_db = h["tail_rel_db"]

                if orig_p == 44:
                    # Preserve soft GM 44 pedal chokes intact (authentic SFZ group=1 off_by=1 termination!)
                    new_p = 44
                    dur_h = float(np.clip(min(0.055, dt_next * 0.72), 0.035, 0.055))
                elif h["crowded"]:
                    # Rapid < 90 ms roll: tight closed articulation so successive hits never smear
                    new_p = 42
                    dur_h = float(np.clip(dt_next - 0.008, 0.035, 0.075))
                elif tr_db < -11.5:
                    # Crisp tight closed hit
                    new_p = 42
                    dur_h = float(np.clip(min(0.075, dt_next * 0.72), 0.040, 0.075))
                elif (
                    tr_db > -6.5
                    and h["hf_tail_share"] >= 0.22
                    and h["atk_db"] >= (p96_atk_db - 10.0)
                    and h["hf_tail_db"] >= max(-50.0, p90_hf_tail - 10.0)
                ):
                    # Genuine sustained open splash with verified 5-14 kHz shimmer tail!
                    new_p = 46
                    t_hit = h["t"]
                    open_dur = 0.160
                    for d_cand in (0.180, 0.210, 0.240, 0.280, 0.340):
                        if d_cand > dt_next - 0.012:
                            break
                        s_c0 = int(round((t_hit + d_cand - 0.025) * sr))
                        s_c1 = min(n_samp, int(round((t_hit + d_cand) * sr)))
                        if s_c1 > s_c0 + 16 and hf_hh is not None:
                            seg_c = hf_hh[s_c0:s_c1]
                            # REDUCTION_OK: axis=single_25ms_tail_window | risk=sub_25ms_mod | preserved=sequential_20ms_walk_tracks_exact_cutoff
                            c_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg_c * seg_c) + 1e-18)) + 1e-12)
                            if c_db >= h["hf_tail_db"] - 9.0:
                                open_dur = d_cand
                            else:
                                break
                    dur_h = float(np.clip(open_dur, 0.160, min(0.360, max(0.160, dt_next - 0.008))))
                else:
                    # Intermediate decay zone (-11.5 .. -6.5 dB): preserve genuine open if already 46
                    # with strong 5-14 kHz shimmer; otherwise crisp closed 42
                    if (
                        orig_p == 46
                        and tr_db > -10.5
                        and h["hf_tail_share"] >= 0.18
                        and h["atk_db"] >= (p96_atk_db - 10.0)
                    ):
                        new_p = 46
                        dur_h = float(np.clip(min(0.280, dt_next - 0.008), 0.140, 0.280))
                    else:
                        new_p = 42
                        dur_h = float(np.clip(min(0.075, dt_next * 0.72), 0.040, 0.075))

                if new_p != orig_p:
                    hh_reclassified += 1
                h["new_pitch"] = new_p
                notes_out[h["idx"]]["pitch"] = new_p
                notes_out[h["idx"]]["end"] = round(h["t"] + dur_h, 4)

            # Stage 6A Arm 2: Open-to-choke pair guard (`GM 46 -> soft GM 44` when Ref sustains continuously
            # across [t1, t2] with no distinct re-strike at t2 -> prevents dead valley + fake closed re-trigger!)
            sig_env_src = hf_hh if (hf_hh is not None and float(np.max(np.abs(hf_hh))) > 1e-5) else mono
            w10_h = max(32, int(round(0.010 * sr)))
            h02_h = max(16, int(round(0.002 * sr)))
            cs_hh = np.concatenate(([0.0], np.cumsum(sig_env_src.astype(np.float64) ** 2)))
            n_fr_hh = max(1, (n_samp - w10_h) // h02_h + 1)
            st_hh = np.minimum(np.arange(n_fr_hh) * h02_h, max(0, n_samp - w10_h))
            env_hh_db = 10.0 * np.log10(np.maximum((cs_hh[st_hh + w10_h] - cs_hh[st_hh]) / float(w10_h), 1e-18))
            hop_hh_s = h02_h / float(sr)

            def _hh_fi(t_s: float) -> int:
                return int(np.clip(int(round(t_s / hop_hh_s)), 0, n_fr_hh - 1))

            hh_chokes_converted = 0
            for pos_h in range(len(hit_stats) - 1):
                h1 = hit_stats[pos_h]
                h2 = hit_stats[pos_h + 1]
                dt_12 = h2["t"] - h1["t"]
                if not (0.055 <= dt_12 <= 0.390):
                    continue
                if h1["atk_db"] < p96_atk_db - 20.0:
                    continue
                k1a, k1b = _hh_fi(h1["t"] - 0.006), max(_hh_fi(h1["t"] - 0.006) + 1, _hh_fi(h1["t"] + 0.032) + 1)
                pk1_hh = float(np.max(env_hh_db[k1a:k1b]))
                va, vb = _hh_fi(h1["t"] + 0.25 * dt_12), max(_hh_fi(h1["t"] + 0.25 * dt_12) + 2, _hh_fi(h1["t"] + 0.75 * dt_12) + 1)
                val_hh = float(np.min(env_hh_db[va:vb]))
                k2a, k2b = _hh_fi(h2["t"] - 0.010), max(_hh_fi(h2["t"] - 0.010) + 1, _hh_fi(h2["t"] + 0.032) + 1)
                pk2_hh = float(np.max(env_hh_db[k2a:k2b]))
                if (val_hh - pk1_hh) >= -14.5 and val_hh >= -58.0 and (pk2_hh - val_hh) < 4.8:
                    if h1["new_pitch"] != 46:
                        h1["new_pitch"] = 46
                        notes_out[h1["idx"]]["pitch"] = 46
                        hh_reclassified += 1
                    notes_out[h1["idx"]]["end"] = round(h1["t"] + max(0.06, dt_12 - 0.004), 4)
                    if h2["new_pitch"] != 44:
                        h2["new_pitch"] = 44
                        notes_out[h2["idx"]]["pitch"] = 44
                        notes_out[h2["idx"]]["vel"] = int(np.clip(round(h2["orig_vel"] * 0.10), 1, 10))
                        notes_out[h2["idx"]]["end"] = round(h2["t"] + 0.040, 4)
                        hh_chokes_converted += 1
                    elif notes_out[h2["idx"]]["vel"] > 12:
                        notes_out[h2["idx"]]["vel"] = int(np.clip(round(h2["orig_vel"] * 0.10), 1, 10))

            # Calibrate closed (`42`) and open (`46`) hi-hats with 1:1 renderer velocity curve (soft `44` chokes preserved!)
            closed_hits = [h for h in hit_stats if h["new_pitch"] == 42]
            choke_hits = [h for h in hit_stats if h["new_pitch"] == 44]
            open_hits = [h for h in hit_stats if h["new_pitch"] == 46]
            hh_closed_count = len(closed_hits) + len(choke_hits)
            hh_open_count = len(open_hits)

            # Closed hats: exact 1:1 full-band `body_db` (0..140 ms, matching Gate 9!) tier-slope parity!
            # Calibrate closed hats when median curve error > 4.2 dB OR signed quiet-vs-loud tier slope span > 3.6 dB
            # (e.g. d_angelo_lady where vel_1_60 = +3.4 dB vs vel_111_127 = -3.9 dB -> 7.3 dB slope tilt!).
            c_dbs = np.array([h["body_db"] for h in closed_hits], dtype=np.float64)
            c_act = c_dbs[c_dbs > -62.0]
            p96_closed = float(np.percentile(c_act, 96)) if len(c_act) >= 4 else p96_atk_db
            c_vel_scale = max(0.75, float(default_vel_scale))
            c_orig_vels = np.array([h["orig_vel"] for h in closed_hits], dtype=np.float64)
            c_p96_v = float(np.clip(np.percentile(c_orig_vels, 96), 88.0, 125.0)) if len(c_orig_vels) >= 4 else 118.0
            c_err_signed = 20.0 * c_vel_scale * np.log10(np.maximum(c_orig_vels, 1.0) / max(c_p96_v, 1.0)) - (c_dbs - p96_closed)
            # REDUCTION_OK: axis=closed_hh_curve_residual_median | risk=outlier_hit | preserved=all_4_gate9_tier_signed_medians_checked_below
            c_err_med = float(np.median(np.abs(c_err_signed))) if len(closed_hits) >= 4 else 0.0
            c_tier_signed: list[float] = []
            for _lo_c, _hi_c in ((1, 60), (61, 90), (91, 110), (111, 127)):
                _cm = (c_orig_vels >= _lo_c) & (c_orig_vels <= _hi_c)
                if int(np.sum(_cm)) >= 3:
                    # REDUCTION_OK: axis=within_single_hh_velocity_tier | risk=within_tier_spread | preserved=all_4_gate9_tiers_checked_with_sign
                    c_tier_signed.append(float(np.median(c_err_signed[_cm])))
            c_tier_span = (max(c_tier_signed) - min(c_tier_signed)) if len(c_tier_signed) >= 2 else 0.0
            _need_cal_c = (c_err_med > 4.2) or (c_tier_span > 3.6)

            # Open hats: body RMS (0..140 ms). Preserve true relative gain between closed & open hats
            # (AGENTS.md preservation contract!): anchor BOTH to a single shared stem peak `p96_hh = max(p96_closed, p96_open)`
            # so quiet open hats (-11 dB below closed, e.g. d_angelo_lady) are NEVER normalized up to vel=122!
            o_dbs = np.array([h["body_db"] for h in open_hits], dtype=np.float64)
            o_act = o_dbs[o_dbs > -62.0]
            if len(o_act) >= 5:
                p96_open = float(np.percentile(o_act, 96))
            elif len(o_act) >= 1:
                p96_open = max(float(np.max(o_act)), p96_closed - 2.0)
            else:
                p96_open = p96_closed
            p96_hh = max(p96_closed, p96_open)

            vel_changed_hh = 0
            vel_deltas_hh: list[float] = []
            for h in closed_hits:
                if not _need_cal_c:
                    v_cal = int(h["orig_vel"])
                else:
                    hit_db = h["body_db"]
                    raw_v = c_p96_v * (10.0 ** ((hit_db - p96_closed) / (20.0 * c_vel_scale)))
                    blend_v = 0.80 * raw_v + 0.20 * float(h["orig_vel"])
                    v_cal = int(np.clip(round(np.clip(blend_v, h["orig_vel"] - 38.0, h["orig_vel"] + 38.0)), 14, 125))
                if v_cal != h["orig_vel"]:
                    vel_changed_hh += 1
                vel_deltas_hh.append(abs(float(v_cal - h["orig_vel"])))
                notes_out[h["idx"]]["vel"] = v_cal

            for h in open_hits:
                hit_db = h["body_db"]
                raw_v = c_p96_v * (10.0 ** ((hit_db - p96_hh) / (20.0 * max(0.45, c_vel_scale * 0.98))))
                blend_v = 0.70 * raw_v + 0.30 * float(h["orig_vel"])
                v_cal = int(np.clip(round(blend_v), 12, 125))
                if v_cal != h["orig_vel"]:
                    vel_changed_hh += 1
                vel_deltas_hh.append(abs(float(v_cal - h["orig_vel"])))
                notes_out[h["idx"]]["vel"] = v_cal

            vels_hh = [notes_out[h["idx"]]["vel"] for h in hit_stats]
            vel_cal_report[piece_name] = {
                "hits": len(hit_stats),
                "calibrated": int(vel_changed_hh),
                # REDUCTION_OK: axis=telemetry_summary_vel_delta | risk=display_only | preserved=min_max_and_per_note_vels_kept
                "mean_abs_vel_delta": round(float(np.mean(vel_deltas_hh)) if vel_deltas_hh else 0.0, 2),
                "med_vel_curve_err_db": round(c_err_med, 2),
                "vel_min": int(min(vels_hh)),
                "vel_max": int(max(vels_hh)),
                "p96_closed_db": round(p96_closed, 2),
                "p96_open_db": round(p96_open, 2),
                "vel_scale_closed": round(c_vel_scale, 3),
                "vel_scale_open": round(max(0.45, c_vel_scale * 0.98), 3),
                "closed_hits": int(len(closed_hits)),
                "choke44_hits": int(len(choke_hits)),
                "choke44_converted": int(hh_chokes_converted),
                "open_hits": int(hh_open_count),
            }
        else:
            # Kick (`01_kick`) and Snare (`02_snare`) anchor-preserving residual velocity calibration:
            # Only nudges velocities when existing MIDI curve deviates > 2.4 dB from ref RMS so
            # already-tight drum transcriptions (like 15/15 PASS 01_kick) are NEVER degraded!
            vel_changed_p = 0
            vel_deltas_p: list[float] = []
            grp_errs: list[float] = []
            if piece_name == "02_snare":
                sub_groups = [
                    ([h for h in hit_stats if h["orig_pitch"] == 37], max(0.45, float(default_vel_scale) * 1.04)),
                    ([h for h in hit_stats if h["orig_pitch"] != 37], max(0.45, float(default_vel_scale))),
                ]
            else:
                sub_groups = [(hit_stats, max(0.45, float(default_vel_scale)))]

            for grp, v_scale in sub_groups:
                if not grp:
                    continue
                g_dbs = np.array([h["body_db"] for h in grp], dtype=np.float64)
                g_act = g_dbs[g_dbs > -62.0]
                p96_g = float(np.percentile(g_act, 96)) if len(g_act) >= 4 else p96_atk_db
                g_ov = np.array([h["orig_vel"] for h in grp], dtype=np.float64)
                p96_v = float(np.clip(np.percentile(g_ov, 96), 88.0, 125.0)) if len(g_ov) >= 4 else 120.0
                g_err_signed = 20.0 * v_scale * np.log10(np.maximum(g_ov, 1.0) / max(p96_v, 1.0)) - (g_dbs - p96_g)
                # REDUCTION_OK: axis=piece_velocity_curve_median_err | risk=tier_outlier_hidden | preserved=all_4_gate9_tier_signed_medians_checked_below
                g_err_med = float(np.median(np.abs(g_err_signed))) if len(grp) >= 4 else 0.0
                # Anti-averaging signed tier-slope parity check (1:1 with Gate 9: vel_1_60, 61_90, 91_110, 111_127!)
                g_tier_signed: list[float] = []
                for _lo_t, _hi_t in ((1, 60), (61, 90), (91, 110), (111, 127)):
                    _tm = (g_ov >= _lo_t) & (g_ov <= _hi_t)
                    if int(np.sum(_tm)) >= 3:
                        # REDUCTION_OK: axis=within_single_velocity_tier | risk=within_tier_spread | preserved=all_4_gate9_velocity_tiers_evaluated_with_sign
                        g_tier_signed.append(float(np.median(g_err_signed[_tm])))
                g_tier_span = (max(g_tier_signed) - min(g_tier_signed)) if len(g_tier_signed) >= 2 else 0.0
                g_tier_max_abs = max((abs(x) for x in g_tier_signed), default=0.0)
                grp_errs.append(max(g_err_med, g_tier_span, g_tier_max_abs))
                _need_cal_grp = (g_err_med > 4.0) or (g_tier_span > 3.2) or (g_tier_max_abs > 2.5)
                for h in grp:
                    if not _need_cal_grp:
                        v_cal = int(h["orig_vel"])
                    else:
                        raw_v = p96_v * (10.0 ** ((h["body_db"] - p96_g) / (20.0 * v_scale)))
                        blend_v = 0.80 * raw_v + 0.20 * float(h["orig_vel"])
                        v_cal = int(np.clip(round(np.clip(blend_v, h["orig_vel"] - 36.0, h["orig_vel"] + 36.0)), 14, 125))
                    if v_cal != h["orig_vel"]:
                        vel_changed_p += 1
                    vel_deltas_p.append(abs(float(v_cal - h["orig_vel"])))
                    notes_out[h["idx"]]["vel"] = v_cal

            vels_p = [notes_out[h["idx"]]["vel"] for h in hit_stats]
            vel_cal_report[piece_name] = {
                "hits": len(hit_stats),
                "calibrated": int(vel_changed_p),
                "mean_abs_vel_delta": round(float(np.mean(vel_deltas_p)) if vel_deltas_p else 0.0, 2),
                "med_vel_curve_err_db": round(max(grp_errs) if grp_errs else 0.0, 2),
                "vel_min": int(min(vels_p)),
                "vel_max": int(max(vels_p)),
                "p96_db": round(p96_atk_db, 2),
                "vel_scale": round(float(default_vel_scale), 3),
            }

    notes_out.sort(key=lambda z: (z["start"], z["pitch"]))
    write_midi_notes(
        out_p,
        notes_out,
        pitch_bends=pitch_bends,
        ccs=ccs,
        tpb=tpb,
        tempo=tempo,
        channel=9,
        backup_orig=False,
    )

    return {
        "total_hits": int(len(notes_out)),
        "hh_closed_count": int(hh_closed_count),
        "hh_open_count": int(hh_open_count),
        "hh_reclassified": int(hh_reclassified),
        "vel_calibrated_by_piece": vel_cal_report,
        "elapsed_s": round(time.perf_counter() - t0_wall, 4),
    }


# =============================================================================
# 2. CLOSED-FORM SINGLE-CYCLE HARMONIC WAVETABLE EXTRACTOR
# =============================================================================
def extract_single_cycle_wavetable(
    ref_audio: np.ndarray,
    sr: int = 44100,
    *,
    table_size: int = 2048,
    n_harmonics: int = 64,
    f0_hz: float | None = None,
) -> dict[str, Any]:
    """
    Closed-form single-cycle harmonic profile extractor for custom wavetable synthesis.

    Locates steady-state active sustain frames in `ref_audio`, estimates fundamental `f0_hz`
    (if not provided), extracts coherent harmonic amplitudes `A_1..A_K` & relative phases
    (aligned so `phi_1 = 0`), and synthesizes a zero-DC, unit-peak, seamlessly periodic
    single-cycle wavetable of length `table_size` (`float32`).
    """
    mono = _to_mono_f64(ref_audio)
    table_size = max(64, int(table_size))
    n_harmonics = max(1, int(n_harmonics))

    if len(mono) < 512 or float(np.sqrt(np.mean(mono * mono) + 1e-18)) < 1e-6:
        ph = np.linspace(0.0, 2.0 * np.pi, table_size, endpoint=False, dtype=np.float64)
        wt = np.sin(ph).astype(np.float32)
        return {
            "wavetable": wt,
            "f0_hz": float(f0_hz or 220.0),
            "harmonics_amp": [1.0],
            "harmonics_db": [0.0],
            "harmonics_phase": [0.0],
            "table_size": table_size,
            "n_harmonics_used": 1,
        }

    # Find up to 8 cleanest active steady-state windows (offset slightly past attack edge)
    win_n = min(len(mono), max(2048, int(round(0.35 * sr))))
    mono_f32 = mono.astype(np.float32)
    starts = _find_onset_aligned_windows(mono_f32, int(sr), win_n, max_windows=8) if len(mono) > win_n else [0]
    tbl = _get_dsp_tables(int(sr), nfft=4096)

    # Estimate f0 across steady-state slices if caller didn't supply exact pitch
    if f0_hz is None or float(f0_hz) <= 20.0:
        f0_cands: list[float] = []
        for s0 in starts:
            a = min(max(0, len(mono) - 1024), s0 + int(round(0.04 * sr)))
            b = min(len(mono), a + 8192)
            seg = mono_f32[a:b]
            if len(seg) >= 1024:
                f_est, _, _ = _estimate_f0_harmonics_and_poly(seg, tbl, int(sr))
                f0_cands.append(float(f_est))
        f0_est_final = float(np.median(f0_cands)) if f0_cands else 220.0
    else:
        f0_est_final = float(f0_hz)

    f0_est_final = float(np.clip(f0_est_final, 27.5, float(sr) * 0.20))
    max_k = min(n_harmonics, max(1, int(math.floor((0.44 * float(sr)) / f0_est_final))))

    # Coherent windowed Fourier projection at exact harmonic frequencies k * f0
    amp_accum = np.zeros(max_k, dtype=np.float64)
    cpx_aligned = np.zeros(max_k, dtype=np.complex128)
    n_used_frames = 0
    for s0 in starts:
        a = min(max(0, len(mono) - 1024), s0 + int(round(0.04 * sr)))
        seg_len = min(len(mono) - a, max(2048, min(8192, int(round(max(8.0 / f0_est_final, 0.10) * sr)))))
        seg = mono[a : a + seg_len]
        if len(seg) < 512:
            continue
        seg = seg - float(np.mean(seg))
        win = np.hanning(len(seg))
        w_sum = float(np.sum(win)) + 1e-12
        t_ax = np.arange(len(seg), dtype=np.float64) / float(sr)
        ks = np.arange(1, max_k + 1, dtype=np.float64)
        # Matrix projection [max_k, seg_len] in small chunks if needed
        basis = np.exp(-2j * np.pi * (ks[:, None] * f0_est_final) * t_ax[None, :])
        ck = (basis @ (seg * win)) * (2.0 / w_sum)
        # Align fundamental phase to 0 so harmonic phases remain coherent across frames!
        phi1 = float(np.angle(ck[0])) if abs(ck[0]) > 1e-12 else 0.0
        ck_rot = ck * np.exp(-1j * ks * phi1)
        amp_accum += np.abs(ck) ** 2
        cpx_aligned += ck_rot
        n_used_frames += 1

    if n_used_frames == 0 or float(np.sum(amp_accum)) < 1e-16:
        amps = np.zeros(max_k, dtype=np.float64)
        amps[0] = 1.0
        phases = np.zeros(max_k, dtype=np.float64)
    else:
        amps = np.sqrt(amp_accum / float(n_used_frames))
        # Normalize relative to strongest partial (typically H1)
        pk_a = float(np.max(amps)) + 1e-12
        amps = amps / pk_a
        phases = np.angle(cpx_aligned)
        phases[0] = 0.0

    # Synthesize seamlessly periodic single-cycle wavetable (endpoint=False => exact cyclic continuity!)
    theta = np.linspace(0.0, 2.0 * np.pi, table_size, endpoint=False, dtype=np.float64)
    ks = np.arange(1, max_k + 1, dtype=np.float64)
    wt = np.sum(amps[:, None] * np.sin(ks[:, None] * theta[None, :] + phases[:, None]), axis=0)
    wt = wt - float(np.mean(wt))
    pk_w = float(np.max(np.abs(wt)))
    if pk_w > 1e-12:
        wt = wt / pk_w
    wt_f32 = np.nan_to_num(wt, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    amps_db = [round(float(20.0 * math.log10(max(float(a), 1e-6))), 2) for a in amps]
    return {
        "wavetable": wt_f32,
        "f0_hz": round(f0_est_final, 2),
        "harmonics_amp": [round(float(a), 5) for a in amps],
        "harmonics_db": amps_db,
        "harmonics_phase": [round(float(p), 4) for p in phases],
        "table_size": table_size,
        "n_harmonics_used": int(max_k),
    }


# =============================================================================
# 3. GENERAL #3 OUT-OF-LIBRARY DDSP HARMONIC + FILTERED-NOISE RESYNTHESIZER
# =============================================================================
def ddsp_harmonic_noise_resynthesize(
    midi_notes: list[dict[str, Any]] | str | Path,
    ref_audio: np.ndarray,
    sr: int = 44100,
    n_harmonics: int = 48,
) -> np.ndarray:
    """
    Direct zero-guesswork harmonic + filtered-noise analysis/resynthesis primitive for rare or
    out-of-library acoustic instruments (`unknown_edge_alert=True`):
      1. Measures exact harmonic amplitude profile `A_1..A_N` directly from `ref_audio` active
         note bodies (MIDI-guided when overlapping notes exist, fallback to steady-state f0 frames).
      2. Extracts the exact non-harmonic residual breath/bow noise spectrum `N(f)` and noise-to-
         harmonic energy ratio from active STFT frames after masking harmonic bins.
      3. Resynthesizes every note `(start, end, pitch, vel)` via band-limited additive harmonics
         (`k * f0 < 0.44 * sr`, zero aliasing) with smooth >= 4 ms raised-cosine anti-click ADSR
         envelopes + envelope-gated filtered residual noise, matching `ref_audio` active RMS and
         channel layout (stereo `(N, 2)` if stereo input, mono `(N,)` if 1D input).
    """
    notes = _coerce_midi_notes(midi_notes)
    in_is_stereo = np.asarray(ref_audio).ndim == 2
    st_ref = _to_stereo_f64(ref_audio)
    mono_ref = 0.5 * (st_ref[:, 0] + st_ref[:, 1])
    side_ref = 0.5 * (st_ref[:, 0] - st_ref[:, 1])
    sr_i = int(sr)
    n_harm = max(1, int(n_harmonics))

    max_note_end = max((float(n["end"]) for n in notes), default=0.0)
    n_out = max(len(mono_ref), int(round((max_note_end + 0.35) * sr_i)))
    if n_out <= 0 or not notes:
        return np.zeros((max(n_out, 1), 2), dtype=np.float32) if in_is_stereo else np.zeros(max(n_out, 1), dtype=np.float32)

    # 1. Measure harmonic amplitudes A_1..A_N from ref_audio (guided by MIDI notes when available)
    ref_dur_s = len(mono_ref) / float(sr_i)
    ref_rms_all = float(np.sqrt(np.mean(mono_ref * mono_ref) + 1e-18))

    harm_profiles: list[np.ndarray] = []
    # Pick up to 28 representative MIDI notes inside ref_audio bounds (preferring longer notes)
    in_bounds = [n for n in notes if n["start"] < ref_dur_s - 0.08 and (n["end"] - n["start"]) >= 0.08]
    if in_bounds and ref_rms_all > 1e-6:
        step = max(1, len(in_bounds) // 28)
        for n in in_bounds[::step][:28]:
            f0 = 440.0 * (2.0 ** ((n["pitch"] - 69.0) / 12.0))
            if f0 < 24.0 or f0 >= 0.22 * sr_i:
                continue
            s0 = max(0, int(round((n["start"] + 0.015) * sr_i)))
            s1 = min(len(mono_ref), int(round(min(n["end"], n["start"] + 0.30) * sr_i)))
            if s1 - s0 < 512:
                continue
            seg = mono_ref[s0:s1]
            if float(np.sqrt(np.mean(seg * seg) + 1e-18)) < ref_rms_all * 0.08:
                continue
            seg = seg - float(np.mean(seg))
            win = np.hanning(len(seg))
            w_sum = float(np.sum(win)) + 1e-12
            t_ax = np.arange(len(seg), dtype=np.float64) / float(sr_i)
            max_k = min(n_harm, int(math.floor((0.44 * sr_i) / f0)))
            if max_k < 1:
                continue
            ks = np.arange(1, max_k + 1, dtype=np.float64)
            proj = np.abs((np.exp(-2j * np.pi * (ks[:, None] * f0) * t_ax[None, :]) @ (seg * win)) * (2.0 / w_sum))
            norm_p = float(np.sqrt(np.sum(proj * proj) + 1e-18))
            if norm_p > 1e-7:
                prof = np.zeros(n_harm, dtype=np.float64)
                prof[:max_k] = proj / norm_p
                harm_profiles.append(prof)

    if harm_profiles:
        harm_amps = np.median(np.stack(harm_profiles, axis=0), axis=0)
    else:
        # Fallback: single-cycle harmonic profile directly from ref_audio
        wt_info = extract_single_cycle_wavetable(mono_ref, sr=sr_i, n_harmonics=n_harm)
        raw_a = np.array(wt_info["harmonics_amp"], dtype=np.float64)
        harm_amps = np.zeros(n_harm, dtype=np.float64)
        harm_amps[: min(n_harm, len(raw_a))] = raw_a[: min(n_harm, len(raw_a))]

    h_norm = float(np.sqrt(np.sum(harm_amps * harm_amps) + 1e-18))
    if h_norm < 1e-9:
        harm_amps = np.zeros(n_harm, dtype=np.float64)
        harm_amps[0] = 1.0
    else:
        harm_amps = harm_amps / h_norm

    # 2. Extract residual breath/bow noise spectrum & noise-to-harmonic energy ratio from ref_audio
    nfft_n = 2048
    n_bins = nfft_n // 2 + 1
    noise_mag_spec = np.zeros(n_bins, dtype=np.float64)
    noise_ratio = 0.0
    attack_s = 0.014
    release_s = 0.110

    if len(mono_ref) >= nfft_n and ref_rms_all > 1e-6:
        freqs_n, _, Z_n = stft(mono_ref.astype(np.float32), fs=sr_i, window="hann", nperseg=nfft_n, noverlap=1024)
        P_n = (Z_n.real * Z_n.real + Z_n.imag * Z_n.imag).astype(np.float64) + 1e-18
        e_fr = np.mean(P_n, axis=0)
        act_fr = e_fr > max(1e-12, float(np.percentile(e_fr, 90)) * 0.05)
        if int(np.sum(act_fr)) >= 2:
            P_act = P_n[:, act_fr]
            # Separate tonal peaks from broadband noise floor via local frequency-axis median floor!
            # Harmonic spikes are narrow (1-3 bins), whereas breath/bow noise forms the smooth spectral floor.
            from scipy.ndimage import median_filter as _mf_n

            P_floor = _mf_n(P_act, size=(11, 1))
            P_noise_est = np.minimum(P_act, P_floor * 1.15)
            P_harm_est = np.maximum(0.0, P_act - P_noise_est)
            e_noise = float(np.sum(P_noise_est))
            e_harm = float(np.sum(P_harm_est)) + 1e-18
            noise_ratio = float(np.clip(math.sqrt(e_noise / e_harm), 0.0, 1.35))
            noise_mag_spec = np.sqrt(np.mean(P_noise_est, axis=1) + 1e-18)
            # Zero out DC and sub-40 Hz rumble from residual breath noise
            noise_mag_spec[freqs_n < 45.0] = 0.0
            noise_mag_spec[freqs_n > min(17500.0, 0.45 * sr_i)] = 0.0

        # Estimate natural attack rise time from reference active onsets (clamped to >= 5 ms anti-click)
        win_on = min(len(mono_ref), int(round(0.8 * sr_i)))
        if len(mono_ref) >= win_on:
            on_starts = _find_onset_aligned_windows(mono_ref.astype(np.float32), sr_i, win_on, max_windows=6)
            atks: list[float] = []
            hop_e = max(64, int(round(0.005 * sr_i)))
            for s0 in on_starts[:6]:
                seg_e = mono_ref[s0 : min(len(mono_ref), s0 + int(round(0.25 * sr_i)))]
                n_b = len(seg_e) // hop_e
                if n_b >= 6:
                    env_e = np.sqrt(np.mean(seg_e[: n_b * hop_e].reshape(n_b, hop_e) ** 2, axis=1) + 1e-18)
                    pk_i = int(np.argmax(env_e))
                    pk_v = float(env_e[pk_i])
                    a10 = np.where(env_e[: pk_i + 1] >= 0.10 * pk_v)[0]
                    a90 = np.where(env_e[: pk_i + 1] >= 0.90 * pk_v)[0]
                    if len(a10) and len(a90):
                        atks.append(max(0.005, float(int(a90[0]) - int(a10[0])) * (hop_e / float(sr_i))))
            if atks:
                attack_s = float(np.clip(np.median(atks), 0.006, 0.090))

    # 3. Additive harmonic synthesis + smooth note-activity envelope for breath/bow noise
    y_harm = np.zeros(n_out, dtype=np.float64)
    env_activity = np.zeros(n_out, dtype=np.float64)
    rng = np.random.default_rng(2026)

    for n in notes:
        f0 = 440.0 * (2.0 ** ((n["pitch"] - 69.0) / 12.0))
        if f0 < 20.0 or f0 >= 0.44 * sr_i:
            continue
        t_start = max(0.0, float(n["start"]))
        t_end = max(t_start + 0.03, float(n["end"]))
        dur_gate = t_end - t_start
        rel_eff = min(release_s, max(0.030, dur_gate * 0.45))
        tot_dur = dur_gate + rel_eff

        i0 = int(round(t_start * sr_i))
        i1 = min(n_out, i0 + int(round(tot_dur * sr_i)))
        seg_len = i1 - i0
        if seg_len < 64:
            continue

        vel_norm = float(np.clip(n["vel"], 1, 127)) / 127.0
        amp_vel = vel_norm ** 1.35

        # Smooth click-free envelope: raised-cosine attack (>= 5 ms), mild exponential sustain, raised-cosine release
        atk_n = min(seg_len // 2, max(int(round(0.005 * sr_i)), int(round(attack_s * sr_i))))
        rel_n = min(seg_len - atk_n, max(int(round(0.012 * sr_i)), int(round(rel_eff * sr_i))))
        env = np.ones(seg_len, dtype=np.float64)
        if atk_n > 1:
            env[:atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, atk_n)))
        # Gentle natural acoustic sustain decay during gate
        gate_n = max(atk_n, seg_len - rel_n)
        if gate_n > atk_n:
            t_sus = np.arange(gate_n - atk_n, dtype=np.float64) / float(sr_i)
            env[atk_n:gate_n] = np.exp(-0.55 * t_sus)
        if rel_n > 1:
            rel_start_val = float(env[seg_len - rel_n - 1]) if (seg_len - rel_n - 1) >= 0 else 1.0
            env[seg_len - rel_n :] = rel_start_val * 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel_n)))
        env *= amp_vel

        # Band-limited additive harmonics (strictly < 0.44 * sr) with velocity brightness scaling
        max_k = min(n_harm, int(math.floor((0.44 * sr_i) / f0)))
        if max_k < 1:
            continue
        ks = np.arange(1, max_k + 1, dtype=np.float64)
        # Velocity-linked spectral tilt (softer notes slightly warmer, loud notes full brightness)
        vel_tilt = np.power(ks, -0.35 * (1.0 - vel_norm))
        w_k = harm_amps[:max_k] * vel_tilt
        t_local = np.arange(seg_len, dtype=np.float64) / float(sr_i)
        # Deterministic per-note phase jitter avoids robotic comb cancellation on unison/chords
        phi0 = float(rng.uniform(0.0, 2.0 * np.pi))

        # Chunk harmonic summation over time to keep memory bounded on long notes
        note_sig = np.zeros(seg_len, dtype=np.float64)
        blk = 8192
        omega_k = 2.0 * np.pi * f0 * ks
        for b0 in range(0, seg_len, blk):
            b1 = min(seg_len, b0 + blk)
            tb = t_local[b0:b1]
            note_sig[b0:b1] = np.sum(w_k[:, None] * np.sin(omega_k[:, None] * tb[None, :] + phi0), axis=0)

        y_harm[i0:i1] += note_sig * env
        env_activity[i0:i1] += env

    # 4. Filtered breath/bow residual noise resynthesis (modulated by active note envelope)
    def _make_shaped_noise(seed_offset: int) -> np.ndarray:
        if noise_ratio <= 1e-4 or float(np.max(noise_mag_spec)) <= 1e-12:
            return np.zeros(n_out, dtype=np.float64)
        r_loc = np.random.default_rng(2026 + seed_offset)
        w_noise = r_loc.standard_normal(n_out)
        # Frequency-domain spectral shaping to exact measured residual noise envelope
        n_fft_full = 1 << int(math.ceil(math.log2(max(n_out, nfft_n))))
        W = np.fft.rfft(w_noise, n=n_fft_full)
        f_full = np.fft.rfftfreq(n_fft_full, d=1.0 / float(sr_i))
        f_spec = np.fft.rfftfreq(nfft_n, d=1.0 / float(sr_i))
        env_mag = np.interp(f_full, f_spec, noise_mag_spec, left=0.0, right=0.0)
        shaped = np.fft.irfft(W * env_mag, n=n_fft_full)[:n_out]
        # Gate smoothly by normalized note-activity envelope so silent gaps remain dead silent
        act_env = np.minimum(1.0, env_activity / (float(np.percentile(env_activity[env_activity > 1e-6], 90)) + 1e-9)) if np.any(env_activity > 1e-6) else env_activity
        gated = shaped * act_env
        e_h = float(np.sqrt(np.mean(y_harm * y_harm) + 1e-18))
        e_n = float(np.sqrt(np.mean(gated * gated) + 1e-18))
        if e_n > 1e-12 and e_h > 1e-12:
            gated = gated * (noise_ratio * e_h / e_n)
        return gated

    if in_is_stereo:
        e_mid = float(np.mean(mono_ref * mono_ref))
        e_side = float(np.mean(side_ref * side_ref))
        side_share = float(np.clip(math.sqrt(e_side / (e_mid + e_side + 1e-18)), 0.0, 0.55))
        n_l = _make_shaped_noise(1)
        n_r = _make_shaped_noise(2)
        # Subtle micro-delay stereo width on harmonic bed if reference is genuinely stereo
        if side_share > 0.04:
            delay_samps = max(1, int(round(0.0006 * sr_i)))
            h_side = np.zeros_like(y_harm)
            h_side[delay_samps:] = y_harm[:-delay_samps] - y_harm[delay_samps:]
            h_side_rms = float(np.sqrt(np.mean(h_side * h_side) + 1e-18))
            h_mid_rms = float(np.sqrt(np.mean(y_harm * y_harm) + 1e-18))
            if h_side_rms > 1e-12:
                h_side *= (side_share * h_mid_rms / h_side_rms)
            out_st = np.column_stack([y_harm + h_side + n_l, y_harm - h_side + n_r])
        else:
            out_st = np.column_stack([y_harm + n_l, y_harm + n_r])

        # Match active RMS to reference stem & enforce peak safety ceiling (zero clipping / finite)
        out_mono = 0.5 * (out_st[:, 0] + out_st[:, 1])
        act_r = np.abs(mono_ref) > max(1e-5, ref_rms_all * 0.15)
        act_o = np.abs(out_mono) > max(1e-5, float(np.sqrt(np.mean(out_mono * out_mono) + 1e-18)) * 0.15)
        if np.any(act_r) and np.any(act_o):
            rms_r = float(np.sqrt(np.mean(mono_ref[act_r] ** 2) + 1e-18))
            rms_o = float(np.sqrt(np.mean(out_mono[act_o] ** 2) + 1e-18))
            if rms_o > 1e-9:
                out_st *= (rms_r / rms_o)
        pk = float(np.max(np.abs(out_st)))
        if pk > 0.95:
            out_st *= (0.95 / pk)
        return np.nan_to_num(out_st, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    y_mono = y_harm + _make_shaped_noise(1)
    act_r = np.abs(mono_ref) > max(1e-5, ref_rms_all * 0.15)
    act_o = np.abs(y_mono) > max(1e-5, float(np.sqrt(np.mean(y_mono * y_mono) + 1e-18)) * 0.15)
    if np.any(act_r) and np.any(act_o):
        rms_r = float(np.sqrt(np.mean(mono_ref[act_r] ** 2) + 1e-18))
        rms_o = float(np.sqrt(np.mean(y_mono[act_o] ** 2) + 1e-18))
        if rms_o > 1e-9:
            y_mono *= (rms_r / rms_o)
    pk = float(np.max(np.abs(y_mono)))
    if pk > 0.95:
        y_mono *= (0.95 / pk)
    return np.nan_to_num(y_mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# =============================================================================
# 4. AUTOMATIC CLEAN MULTISAMPLE SFZ EXTRACTOR
# =============================================================================
def extract_auto_multisample_sfz(
    ref_audio: np.ndarray,
    midi_notes: list[dict[str, Any]] | str | Path,
    out_dir: str | Path,
    name: str = "auto_inst",
    sr: int = 44100,
) -> dict[str, Any]:
    """
    Automatic multisample extractor for rare/out-of-library acoustic instruments:
      1. Scans `midi_notes` against `ref_audio` (typically post-UVR dry stem) to find the cleanest
         isolated non-overlapping notes across pitch registers (with graceful dominant-harmonic
         scoring fallback on strictly polyphonic stems).
      2. Scores every candidate by overlap-isolation, harmonic SNR at `f0+H2+H3`, and loudness;
         selects a balanced set of multisamples spanning the played pitch range.
      3. Removes DC, applies click-free raised-cosine fade-in (`>= 5 ms`) and fade-out (`>= 18 ms`),
         normalizes cleanly to `-1.5 dBFS`, and saves stereo 24-bit `.wav` files under
         `<out_dir>/samples/`.
      4. Emits `<out_dir>/<name>.sfz` using standard `<global>` + `<region>` opcodes
         (`sample=samples/...`, `lokey`, `hikey`, `pitch_keycenter`, `lovel`, `hivel`, `volume`,
         `tune`) compatible with BOTH our Rust `sfz_engine.rs` AND Python `sfz_melodic_engine.py`!
    """
    t0_wall = time.perf_counter()
    notes = _coerce_midi_notes(midi_notes)
    out_root = Path(out_dir)
    samples_dir = out_root / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in str(name)).strip("_") or "auto_inst"

    st_ref = _to_stereo_f64(ref_audio)
    mono_ref = 0.5 * (st_ref[:, 0] + st_ref[:, 1])
    sr_i = int(sr)
    n_samp = len(mono_ref)
    dur_s = n_samp / float(sr_i)

    # Measure stem-wide 98.5% cumulative acoustic upper frequency ceiling so extracted SFZ notes
    # never bake high-frequency chorus hi-hat/cymbal bleed into quiet intro/verse sections!
    stem_fhi_985 = 16000.0
    if n_samp >= 4096:
        try:
            from scipy.signal import welch as _welch_sfz
            _fw_s, _Pw_s = _welch_sfz(mono_ref, fs=sr_i, nperseg=min(4096, n_samp))
            _mw_s = (_fw_s >= 40.0) & (_fw_s <= min(18000.0, 0.48 * sr_i))
            if np.any(_mw_s) and float(np.sum(_Pw_s[_mw_s])) > 1e-18:
                _cs_s = np.cumsum(_Pw_s[_mw_s]) / float(np.sum(_Pw_s[_mw_s]))
                stem_fhi_985 = float(_fw_s[_mw_s][min(int(np.sum(_mw_s)) - 1, int(np.searchsorted(_cs_s, 0.985)))])
        except Exception:
            stem_fhi_985 = 16000.0

    # Score every note candidate for isolation + acoustic SNR + harmonic purity
    candidates_by_pitch: dict[int, list[dict[str, Any]]] = {}
    n_notes = len(notes)
    starts = np.array([n["start"] for n in notes], dtype=np.float64) if n_notes else np.zeros(0)
    ends = np.array([n["end"] for n in notes], dtype=np.float64) if n_notes else np.zeros(0)
    pitches = np.array([n["pitch"] for n in notes], dtype=np.int32) if n_notes else np.zeros(0, dtype=np.int32)

    for i, n in enumerate(notes):
        st_t = n["start"]
        en_t = min(n["end"], st_t + 1.80, dur_s)
        dur_n = en_t - st_t
        if dur_n < 0.14 or st_t < 0.0 or en_t > dur_s:
            continue

        p = int(n["pitch"])
        f0 = 440.0 * (2.0 ** ((p - 69.0) / 12.0))
        if f0 < 24.0 or f0 >= 0.40 * sr_i:
            continue

        # Count overlapping notes of DIFFERENT pitches during [st_t - 0.02s, min(en_t, st_t + 0.55s)]
        eval_end = min(en_t, st_t + 0.55)
        ov_mask = (pitches != p) & (starts < eval_end) & (ends > (st_t - 0.02))
        n_overlap = int(np.sum(ov_mask))

        # Check next note start time (any pitch) to bound clean slice tail without bleeding next attack
        nxt_same_or_other = starts[starts > st_t + 0.08]
        t_next_any = float(nxt_same_or_other[0]) if len(nxt_same_or_other) > 0 else dur_s
        clean_end = min(en_t, t_next_any - 0.010) if n_overlap == 0 else en_t
        if clean_end - st_t < 0.12:
            clean_end = en_t

        a = max(0, int(round((st_t - 0.002) * sr_i)))
        b = min(n_samp, int(round(clean_end * sr_i)))
        if b - a < int(round(0.12 * sr_i)):
            continue
        seg_m = mono_ref[a:b]
        rms_s = float(np.sqrt(np.mean(seg_m * seg_m) + 1e-18))
        rms_db = 20.0 * math.log10(rms_s + 1e-12)
        if rms_db < -52.0:
            continue

        # Harmonic purity + off-pitch chord-bleed guard + exact per-region f0 cent calibration:
        # Rejects chord-contaminated slices where foreign pitch classes would bake WRONG_TONE / CROSS_OCT_M2
        # bleed into single-note SFZ regions, and computes exact `tune=<cents>` so every region locks A=440/ref!
        body_len = min(len(seg_m), int(round(0.30 * sr_i)))
        seg_b = seg_m[:body_len] - float(np.mean(seg_m[:body_len]))
        w_b = np.hanning(len(seg_b))
        nfft_b = max(16384, 1 << int(math.ceil(math.log2(max(256, len(seg_b))))))
        sp = np.abs(np.fft.rfft(seg_b * w_b, n=nfft_b)) ** 2
        df_b = float(sr_i) / float(nfft_b)
        tot_e = float(np.sum(sp)) + 1e-18
        harm_e = 0.0
        for k_h in (1, 2, 3):
            fk = k_h * f0
            if fk >= 0.45 * sr_i:
                break
            bw = max(df_b * 1.5, fk * 0.030)
            k0 = max(1, int(math.floor((fk - bw) / df_b)))
            k1 = min(len(sp) - 1, int(math.ceil((fk + bw) / df_b)))
            harm_e += float(np.sum(sp[k0 : k1 + 1]))
        purity = float(np.clip(harm_e / tot_e, 0.0, 1.0))

        # Exact parabolic FFT f0 cent offset within +-45 cents around target pitch `p`
        tune_ct_reg = 0.0
        k_lo_t = max(1, int(math.floor(f0 * (2.0 ** (-45.0 / 1200.0)) / df_b)))
        k_hi_t = min(len(sp) - 2, int(math.ceil(f0 * (2.0 ** (+45.0 / 1200.0)) / df_b)))
        if k_hi_t > k_lo_t + 1:
            loc_sp = sp[k_lo_t : k_hi_t + 1]
            pk_rel = int(np.argmax(loc_sp))
            pk_k = k_lo_t + pk_rel
            if float(sp[pk_k]) > (tot_e * 0.002) and 1 <= pk_k < len(sp) - 1:
                y0_p = math.log(float(sp[pk_k - 1]) + 1e-18)
                y1_p = math.log(float(sp[pk_k]) + 1e-18)
                y2_p = math.log(float(sp[pk_k + 1]) + 1e-18)
                denom_p = (y0_p - 2.0 * y1_p + y2_p)
                delta_k = 0.5 * (y0_p - y2_p) / denom_p if abs(denom_p) > 1e-12 else 0.0
                delta_k = float(np.clip(delta_k, -0.5, 0.5))
                f_meas = (pk_k + delta_k) * df_b
                if f_meas > 10.0:
                    ct_err = 1200.0 * math.log2(f0 / f_meas)
                    if abs(ct_err) <= 42.0:
                        tune_ct_reg = round(float(ct_err), 1)

        # Measure off-pitch chord bleed across the 12 pitch classes (65 Hz up to max(3200, 2.5*f0) so high-register
        # C6-D7 chimes/shimmers also measure upper-octave foreign chord/reverb bleed accurately!).
        # Allow target pitch class (pc_t) and its natural 3rd harmonic (+7 st fifth); flag all other foreign PCs!
        freqs_b = np.arange(len(sp), dtype=np.float64) * df_b
        m_ch_b = (freqs_b >= 65.0) & (freqs_b <= min(max(3200.0, 2.5 * f0), 0.45 * sr_i))
        pc_pow = np.zeros(12, dtype=np.float64)
        if np.any(m_ch_b):
            f_ch = freqs_b[m_ch_b]
            p_ch = sp[m_ch_b]
            pcs_b = np.round(69.0 + 12.0 * np.log2(f_ch / 440.0)).astype(np.int32) % 12
            np.add.at(pc_pow, pcs_b, p_ch)
        pc_t = p % 12
        pc_5th = (p + 7) % 12
        tgt_pc_e = float(pc_pow[pc_t]) + 1e-18
        foreign_mask = np.ones(12, dtype=bool)
        foreign_mask[pc_t] = False
        foreign_mask[pc_5th] = False
        max_foreign_ratio = float(np.max(pc_pow[foreign_mask]) / tgt_pc_e) if np.any(foreign_mask) else 0.0

        # Composite quality score: heavily prefers isolated, chord-bleed-free solo notes!
        iso_bonus = 2.4 if n_overlap == 0 else (1.0 / (1.0 + 0.8 * n_overlap))
        bleed_pen = 4.5 * max(0.0, max_foreign_ratio - 0.18)
        dur_bonus = min(1.0, (clean_end - st_t) / 0.65)
        loud_bonus = float(np.clip((rms_db + 48.0) / 36.0, 0.0, 1.0))
        score = iso_bonus + 1.8 * purity + 0.6 * dur_bonus + 0.4 * loud_bonus - bleed_pen

        candidates_by_pitch.setdefault(p, []).append(
            {
                "pitch": p,
                "a": a,
                "b": b,
                "start": st_t,
                "end": clean_end,
                "isolated": bool(n_overlap == 0),
                "n_overlap": n_overlap,
                "purity": round(purity, 3),
                "foreign_ratio": round(max_foreign_ratio, 3),
                "tune_ct": tune_ct_reg,
                "rms_db": round(rms_db, 2),
                "score": round(score, 3),
            }
        )

    # Pick the single cleanest candidate per pitch (NEVER let MIDI-only `isolated=True` bypass acoustic reverb/bleed purity!)
    best_per_pitch_all: list[dict[str, Any]] = []
    for p, cands in sorted(candidates_by_pitch.items()):
        cands.sort(key=lambda z: z["score"], reverse=True)
        best_per_pitch_all.append(cands[0])
    clean_strict = [c for c in best_per_pitch_all if float(c.get("foreign_ratio", 0.0)) < 0.42]
    clean_relaxed = [c for c in best_per_pitch_all if float(c.get("foreign_ratio", 0.0)) < 0.65]
    best_per_pitch = clean_strict if len(clean_strict) >= 3 else (clean_relaxed if len(clean_relaxed) >= 3 else best_per_pitch_all)

    # If many pitches exist (> 24), subsample cleanly across registers keeping extremes + highest quality
    if len(best_per_pitch) > 24:
        selected: list[dict[str, Any]] = [best_per_pitch[0]]
        for cand in best_per_pitch[1:-1]:
            if cand["pitch"] - selected[-1]["pitch"] >= 2:
                selected.append(cand)
            elif cand["score"] > selected[-1]["score"] + 0.5:
                selected[-1] = cand
        if best_per_pitch[-1]["pitch"] != selected[-1]["pitch"]:
            selected.append(best_per_pitch[-1])
        best_per_pitch = selected

    # Fallback if no note met criteria (e.g., empty MIDI): synthesize 1 clean single-cycle reference WAV
    if not best_per_pitch:
        wt_info = extract_single_cycle_wavetable(mono_ref, sr=sr_i, table_size=2048)
        f0_fb = float(wt_info["f0_hz"])
        p_fb = int(np.clip(round(69.0 + 12.0 * math.log2(max(f0_fb, 27.5) / 440.0)), 24, 96))
        n_fb = int(round(1.0 * sr_i))
        t_fb = np.arange(n_fb, dtype=np.float64) / float(sr_i)
        wt = wt_info["wavetable"].astype(np.float64)
        phase_idx = (t_fb * f0_fb * len(wt)) % len(wt)
        i_lo = np.floor(phase_idx).astype(np.int64)
        frac = phase_idx - i_lo
        sig_fb = wt[i_lo] * (1.0 - frac) + wt[(i_lo + 1) % len(wt)] * frac
        env_fb = np.exp(-1.5 * t_fb)
        sig_fb = sig_fb * env_fb
        st_fb = np.column_stack([sig_fb, sig_fb])
        best_per_pitch = [
            {
                "pitch": p_fb,
                "a": 0,
                "b": n_fb,
                "start": 0.0,
                "end": 1.0,
                "isolated": True,
                "n_overlap": 0,
                "purity": 1.0,
                "rms_db": -12.0,
                "score": 1.0,
                "_override_audio": st_fb,
            }
        ]

    best_per_pitch.sort(key=lambda z: z["pitch"])
    n_reg = len(best_per_pitch)
    regions_meta: list[dict[str, Any]] = []
    sfz_lines: list[str] = [
        f"// Auto-extracted multisample SFZ: {safe_name}",
        f"// Generated by dynamic_instrument_pro.py ({n_reg} regions, sr={sr_i})",
        "<global>",
        "ampeg_attack=0.005",
        "ampeg_release=0.220",
        "",
    ]

    fade_in_n = max(int(round(0.005 * sr_i)), 180)   # >= 4 ms strictly (5 ms @ 44.1kHz = 221 samples)
    fade_out_n_base = max(int(round(0.022 * sr_i)), 441)
    n_isolated = 0
    prepared_regs: list[dict[str, Any]] = []

    for idx_r, reg in enumerate(best_per_pitch):
        p = int(reg["pitch"])
        if reg.get("isolated", False):
            n_isolated += 1

        seg_st = reg.get("_override_audio")
        if seg_st is None:
            seg_st = st_ref[reg["a"] : reg["b"]].copy()
        seg_st = seg_st - np.mean(seg_st, axis=0, keepdims=True)

        # Zero-Phase Harmonic-Preserving Spectral Foreign-Pitch Cleaning:
        # When slicing a single note from a polyphonic stem, residual chord companions or lower roots
        # can sit at foreign pitch classes (`foreign_ratio > 0.05` or sub-f0) and bake WRONG_TONE bleed
        # into transposed SFZ regions. Cleanly HPF sub-f0 bleed (< 0.82*f0) and softly pull down ONLY
        # narrowband foreign-pitch spikes (> +3.2 dB over local broadband median floor) outside true
        # harmonics `k*f0` — preserving 100% of true harmonics AND 100% of natural broadband shimmer/breath!
        f0_reg = 440.0 * (2.0 ** ((p - 69) / 12.0))
        reg_tune_ct = float(reg.get("tune_ct", 0.0))
        if reg.get("_override_audio") is None and len(seg_st) >= 512 and (float(reg.get("foreign_ratio", 0.0)) > 0.05 or f0_reg >= 220.0):
            n_cl = len(seg_st)
            nfft_cl = 1 << int(math.ceil(math.log2(max(2048, n_cl * 2))))
            Z_cl = np.fft.rfft(seg_st, n=nfft_cl, axis=0)
            freqs_cl = np.fft.rfftfreq(nfft_cl, d=1.0 / float(sr_i))
            mag_cl = np.sqrt(0.5 * (np.abs(Z_cl[:, 0]) ** 2 + np.abs(Z_cl[:, 1]) ** 2) + 1e-20)

            # 1) Smooth 4th-order Butterworth sub-f0 HPF (zero acoustic harmonics exist below f0)
            #    AND stem-adaptive upper HF bleed LPF when stem has clean upper ceiling (< 9 kHz),
            #    preventing loud-chorus hi-hat bleed (> 5 kHz) from baking +60 dB Bark-20 into quiet intros!
            fc_sub = max(25.0, 0.82 * f0_reg)
            ratio_sub = np.maximum(freqs_cl, 1e-3) / fc_sub
            G_cl = 1.0 / np.sqrt(1.0 + np.power(1.0 / ratio_sub, 8.0))
            if stem_fhi_985 < 9500.0:
                fc_hi_bleed = float(np.clip(max(stem_fhi_985 * 1.18, 3.6 * f0_reg, 2600.0), 2600.0, 0.45 * sr_i))
                G_cl = G_cl / np.sqrt(1.0 + np.power(freqs_cl / fc_hi_bleed, 8.0))
            G_cl[0] = 0.0

            # 2) Protect true harmonic series cones `k * f0` (+-0.55 st, k = 1..24) AND octave/5th PCs
            harm_prot = np.zeros(len(freqs_cl), dtype=bool)
            for k_h in range(1, 25):
                fk = k_h * f0_reg
                if fk >= 0.48 * sr_i:
                    break
                lo_k = fk * (2.0 ** (-0.55 / 12.0))
                hi_k = fk * (2.0 ** (+0.55 / 12.0))
                harm_prot |= (freqs_cl >= lo_k) & (freqs_cl <= hi_k)
            pc_tgt = p % 12
            pc_5th = (p + 7) % 12
            valid_pc = (freqs_cl >= 65.0) & (freqs_cl <= min(max(4200.0, 4.0 * f0_reg), 0.46 * sr_i))
            foreign_bin = np.zeros(len(freqs_cl), dtype=bool)
            if np.any(valid_pc):
                pcs_cl = np.round(69.0 + 12.0 * np.log2(freqs_cl[valid_pc] / 440.0)).astype(np.int32) % 12
                is_for = (pcs_cl != pc_tgt) & (pcs_cl != pc_5th)
                v_idx = np.where(valid_pc)[0]
                foreign_bin[v_idx[is_for]] = True
            clean_target = foreign_bin & (~harm_prot) & (freqs_cl >= fc_sub)

            if np.any(clean_target):
                # Local broadband spectral median floor via sliding quantile in log-magnitude (~+-12% freq window)
                from scipy.ndimage import median_filter as _medf_cl
                log_m = np.log(mag_cl + 1e-12)
                # Width ~ 2.5 semitones at f0 (wide enough to span any narrowband chord tone, tight enough for tilt)
                df_cl = float(sr_i) / float(nfft_cl)
                win_bins = int(np.clip(round((0.18 * max(f0_reg, 200.0)) / max(df_cl, 0.1)), 15, 251))
                if win_bins % 2 == 0:
                    win_bins += 1
                med_floor = np.exp(_medf_cl(log_m, size=win_bins, mode="nearest"))
                # Only attenuate narrowband foreign peaks > 1.45x (+3.2 dB) above local broadband floor!
                spike_m = clean_target & (mag_cl > 1.45 * med_floor)
                if np.any(spike_m):
                    att = np.clip((1.10 * med_floor[spike_m]) / (mag_cl[spike_m] + 1e-18), 0.06, 1.0)
                    G_cl[spike_m] *= att

            # Smooth frequency gain curve gently (5 bins) so impulse response stays ultra-compact (zero pre-ring!)
            if len(G_cl) >= 9:
                k_g = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
                G_cl = np.convolve(G_cl, k_g, mode="same")
                G_cl[0] = 0.0
            seg_st = np.fft.irfft(Z_cl * G_cl[:, None], n=nfft_cl, axis=0)[:n_cl]

            # High-res multi-harmonic (H1..H3, nfft >= 65536, full note sustain up to 1.2s) pitch measurement:
            # prevents 16384-pt low-Hz bin jitter (24 ct/bin at G3) and 300ms vibrato half-cycle skew!
            body_a = min(int(round(0.015 * sr_i)), max(0, n_cl // 6))
            body_b = min(n_cl, body_a + int(round(1.20 * sr_i)))
            body_c = seg_st[body_a:body_b].mean(axis=1) if body_b > body_a + 128 else seg_st.mean(axis=1)
            body_c = body_c - float(np.mean(body_c))
            nfft_t = max(65536, 1 << int(math.ceil(math.log2(max(256, len(body_c))))))
            sp_c = np.abs(np.fft.rfft(body_c * np.hanning(len(body_c)), n=nfft_t)) ** 2
            tot_sp_c = float(np.sum(sp_c)) + 1e-18
            df_t = float(sr_i) / float(nfft_t)
            h_ests: list[tuple[float, float]] = []
            for k_ht in (1, 2, 3):
                fk_t = k_ht * f0_reg
                if fk_t >= 0.45 * sr_i:
                    break
                kl_t = max(1, int(math.floor(fk_t * (2.0 ** (-42.0 / 1200.0)) / df_t)))
                kh_t = min(len(sp_c) - 2, int(math.ceil(fk_t * (2.0 ** (+42.0 / 1200.0)) / df_t)))
                if kh_t > kl_t + 1:
                    pk_k2 = kl_t + int(np.argmax(sp_c[kl_t : kh_t + 1]))
                    pk_e2 = float(sp_c[pk_k2])
                    if pk_e2 > (tot_sp_c * 0.0015) and 1 <= pk_k2 < len(sp_c) - 1:
                        y0c = math.log(float(sp_c[pk_k2 - 1]) + 1e-18)
                        y1c = math.log(pk_e2 + 1e-18)
                        y2c = math.log(float(sp_c[pk_k2 + 1]) + 1e-18)
                        dnc = y0c - 2.0 * y1c + y2c
                        dkc = float(np.clip(0.5 * (y0c - y2c) / dnc, -0.5, 0.5)) if abs(dnc) > 1e-12 else 0.0
                        fm2 = (pk_k2 + dkc) * df_t
                        if fm2 > 10.0:
                            ce_h = 1200.0 * math.log2(fk_t / fm2)
                            if abs(ce_h) <= 40.0:
                                h_ests.append((ce_h, math.sqrt(pk_e2) * float(k_ht)))
            if h_ests:
                w_sum_h = sum(w for _, w in h_ests) + 1e-12
                reg_tune_ct = round(float(sum(c * w for c, w in h_ests) / w_sum_h), 1)

        prepared_regs.append({"idx_r": idx_r, "reg": reg, "p": p, "seg_st": seg_st, "tune_ct": reg_tune_ct})

    # Instrument-wide global tuning consensus & outlier rejection across all extracted SFZ regions:
    # Real tape/A4=432Hz tuning is global across the keyboard. If a polyphonic/vibrato sample slice
    # deviates > 18 ct from the keyboard median (e.g. -42 ct mis-labeled/bleed slice or +29 ct vibrato peak),
    # REJECT the outlier region so its clean neighbor transposes smoothly at 0.0 ct error instead of
    # baking +-25..+-40 ct detuned keys into the SFZ (which otherwise causes WRONG_TONE(A/F#) & +-18ct Gate-14 fails!).
    if len(prepared_regs) >= 2:
        _all_tct = np.array([float(x["tune_ct"]) for x in prepared_regs], dtype=np.float64)
        _med_tct = float(np.median(_all_tct))
        if len(prepared_regs) >= 4:
            _clean_regs = [x for x in prepared_regs if abs(float(x["tune_ct"]) - _med_tct) <= 18.0]
            if len(_clean_regs) >= max(3, len(prepared_regs) // 2):
                prepared_regs = _clean_regs
                best_per_pitch = [x["reg"] for x in prepared_regs]
                n_reg = len(best_per_pitch)
                for _ni, _pr_n in enumerate(prepared_regs):
                    _pr_n["idx_r"] = _ni
                _all_tct = np.array([float(x["tune_ct"]) for x in prepared_regs], dtype=np.float64)
                _med_tct = float(np.median(_all_tct))
        for _pr in prepared_regs:
            _pr["tune_ct"] = round(float(np.clip(float(_pr["tune_ct"]), _med_tct - 12.0, _med_tct + 12.0)), 1)

    for _pr in prepared_regs:
        idx_r = int(_pr["idx_r"])
        reg = _pr["reg"]
        p = int(_pr["p"])
        seg_st = _pr["seg_st"]
        reg_tune_ct = float(_pr["tune_ct"])

        # Raised-cosine anti-click fade-in (>= 5 ms) and fade-out (>= 22 ms or 20% len)
        n_s = len(seg_st)
        fi = min(fade_in_n, max(2, n_s // 5))
        fo = min(fade_out_n_base, max(2, n_s // 4))
        w_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi)))
        w_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo)))
        seg_st[:fi] *= w_in[:, None]
        seg_st[n_s - fo :] *= w_out[:, None]

        # Peak-normalize cleanly to -1.5 dBFS (0.841)
        pk = float(np.max(np.abs(seg_st)))
        if pk > 1e-9:
            seg_st = seg_st * (0.841 / pk)
        seg_st = np.nan_to_num(seg_st, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        p_lbl = midi_name(p).replace("#", "s")
        wav_name = f"{safe_name}_m{p:03d}_{p_lbl}.wav"
        wav_path = samples_dir / wav_name
        sf.write(str(wav_path), seg_st, sr_i, subtype="PCM_24")

        # Partition full MIDI key range [0..127] seamlessly with zero gaps or overlaps
        if idx_r == 0:
            lokey = 0
        else:
            prev_p = int(best_per_pitch[idx_r - 1]["pitch"])
            lokey = ((prev_p + p) // 2) + 1
        if idx_r == n_reg - 1:
            hikey = 127
        else:
            next_p = int(best_per_pitch[idx_r + 1]["pitch"])
            hikey = (p + next_p) // 2
        lokey = int(np.clip(lokey, 0, p))
        hikey = int(np.clip(hikey, p, 127))

        sfz_lines.extend(
            [
                "<region>",
                f"sample=samples/{wav_name}",
                f"lokey={lokey}",
                f"hikey={hikey}",
                f"pitch_keycenter={p}",
                "lovel=1",
                "hivel=127",
                "volume=0.0",
                f"tune={reg_tune_ct:.1f}",
                "",
            ]
        )

        regions_meta.append(
            {
                "pitch_keycenter": p,
                "note_name": midi_name(p),
                "lokey": lokey,
                "hikey": hikey,
                "tune_ct": round(float(reg_tune_ct), 1),
                "isolated": bool(reg.get("isolated", False)),
                "purity": float(reg.get("purity", 0.0)),
                "dur_s": round(n_s / float(sr_i), 3),
                "fade_in_ms": round(1000.0 * fi / float(sr_i), 2),
                "fade_out_ms": round(1000.0 * fo / float(sr_i), 2),
                "edge_max_abs": round(float(max(np.max(np.abs(seg_st[0])), np.max(np.abs(seg_st[-1])))), 6),
                "wav_path": str(wav_path),
            }
        )

    sfz_path = out_root / f"{safe_name}.sfz"
    sfz_path.write_text("\n".join(sfz_lines), encoding="utf-8")

    return {
        "sfz_path": str(sfz_path),
        "n_regions": int(len(regions_meta)),
        "pitches": [int(r["pitch_keycenter"]) for r in regions_meta],
        "isolated_count": int(n_isolated),
        "regions": regions_meta,
        "wav_files": [r["wav_path"] for r in regions_meta],
        "elapsed_s": round(time.perf_counter() - t0_wall, 4),
    }


# =============================================================================
# 5. COMPREHENSIVE SELF-TEST ON REAL `rose_quartz` DATA (TEMP DIR ONLY!)
# =============================================================================
def run_self_test() -> int:
    repo = Path(__file__).resolve().parent
    handoff = repo.parent / "soul-midi-pipeline" / "handoff_rose_quartz_v6"
    recipe_path = repo / "songs" / "recipes" / "rose_quartz.json"

    if not handoff.is_dir():
        print(f"[FAIL] Missing rose_quartz handoff directory: {handoff}", file=sys.stderr)
        return 2

    recipe = json.loads(recipe_path.read_text(encoding="utf-8")) if recipe_path.is_file() else {}
    report: dict[str, Any] = {}
    failures: list[str] = []

    def _chk(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    with tempfile.TemporaryDirectory(prefix="dyn_inst_selftest_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # ---------------------------------------------------------------------
        # TEST 1: Polyphonic MIDI Velocity & Sustain Calibration (Rhodes & Bass)
        # ---------------------------------------------------------------------
        rhodes_mid = handoff / "midi" / "tracks" / "03_piano_rhodes_ep.mid"
        rhodes_wav = handoff / "stems_wet" / "05_piano_rhodes_ep.wav"
        rhodes_audio, sr_r = sf.read(str(rhodes_wav), dtype="float32", always_2d=True)
        rhodes_out = tmp_dir / "03_piano_rhodes_ep_cal.mid"

        orig_r_notes, _, _ = parse_midi_notes(rhodes_mid)
        t0 = time.perf_counter()
        res_rhodes = calibrate_polyphonic_midi_velocities_to_ref(
            rhodes_mid, rhodes_audio, rhodes_out, sr=sr_r, is_bass=False
        )
        t_rhodes = time.perf_counter() - t0
        cal_r_notes, _, _ = parse_midi_notes(rhodes_out)

        # Check 0-16 s chord balance: F2 (41) vs G4 (67) (and upper register >= 60 vs low roots <= 48)
        def _pitch_vel_stats(notes_l: list[dict[str, Any]], t_lo: float, t_hi: float) -> dict[str, Any]:
            win = [n for n in notes_l if t_lo <= n["start"] <= t_hi]
            f2 = [n["vel"] for n in win if n["pitch"] == 41]
            g4 = [n["vel"] for n in win if n["pitch"] == 67]
            lo = [n["vel"] for n in win if n["pitch"] <= 48]
            hi = [n["vel"] for n in win if n["pitch"] >= 60]
            return {
                "n_win": len(win),
                "F2_mean": round(float(np.mean(f2)), 1) if f2 else None,
                "G4_mean": round(float(np.mean(g4)), 1) if g4 else None,
                "low_le48_mean": round(float(np.mean(lo)), 1) if lo else None,
                "high_ge60_mean": round(float(np.mean(hi)), 1) if hi else None,
            }

        rh_before_16 = _pitch_vel_stats(orig_r_notes, 0.0, 16.0)
        rh_after_16 = _pitch_vel_stats(cal_r_notes, 0.0, 16.0)
        n_le20_rh = sum(1 for n in cal_r_notes if n["vel"] <= 20)

        _chk(n_le20_rh == 0, f"Rhodes has {n_le20_rh} notes with vel <= 20 (must be 0)")
        _chk(res_rhodes["vel_min"] >= 32, f"Rhodes vel_min={res_rhodes['vel_min']} < 32")
        _chk(t_rhodes < 0.60, f"Rhodes runtime {t_rhodes:.3f}s >= 0.60s")
        if rh_before_16["G4_mean"] is not None and rh_before_16["F2_mean"] is not None:
            gap_before = rh_before_16["G4_mean"] - rh_before_16["F2_mean"]
            gap_after = rh_after_16["G4_mean"] - rh_after_16["F2_mean"]
            _chk(gap_after > gap_before, f"Rhodes [0-16s] G4-vs-F2 balance did not lift: before={gap_before:+.1f}, after={gap_after:+.1f}")
        elif rh_before_16["high_ge60_mean"] is not None and rh_before_16["low_le48_mean"] is not None:
            gap_before = rh_before_16["high_ge60_mean"] - rh_before_16["low_le48_mean"]
            gap_after = rh_after_16["high_ge60_mean"] - rh_after_16["low_le48_mean"]
            _chk(gap_after > gap_before, f"Rhodes [0-16s] upper-vs-low balance did not lift: before={gap_before:+.1f}, after={gap_after:+.1f}")

        bass_mid = handoff / "midi" / "tracks" / "02_bass.mid"
        bass_wav = handoff / "stems_wet" / "04_bass.wav"
        bass_audio, sr_b = sf.read(str(bass_wav), dtype="float32", always_2d=True)
        bass_out = tmp_dir / "02_bass_cal.mid"
        t0 = time.perf_counter()
        res_bass = calibrate_polyphonic_midi_velocities_to_ref(
            bass_mid, bass_audio, bass_out, sr=sr_b, is_bass=True
        )
        t_bass = time.perf_counter() - t0
        cal_b_notes, _, _ = parse_midi_notes(bass_out)
        n_le20_b = sum(1 for n in cal_b_notes if n["vel"] <= 20)

        _chk(n_le20_b == 0, f"Bass has {n_le20_b} notes with vel <= 20 (must be 0)")
        _chk(res_bass["vel_min"] >= 32, f"Bass vel_min={res_bass['vel_min']} < 32")
        _chk(t_bass < 0.60, f"Bass runtime {t_bass:.3f}s >= 0.60s")

        pad_mid = handoff / "midi" / "tracks" / "05_other_synth_pad_swell.mid"
        pad_wav = handoff / "stems_wet" / "07_other_synth_pad_swell.wav"
        pad_audio, sr_pd = sf.read(str(pad_wav), dtype="float32", always_2d=True)
        pad_out = tmp_dir / "05_other_synth_pad_swell_cal.mid"
        t0 = time.perf_counter()
        res_pad = calibrate_polyphonic_midi_velocities_to_ref(
            pad_mid, pad_audio, pad_out, sr=sr_pd, is_bass=False
        )
        t_pad = time.perf_counter() - t0
        cal_pd_notes, _, _ = parse_midi_notes(pad_out)
        n_le20_pd = sum(1 for n in cal_pd_notes if n["vel"] <= 20)
        _chk(n_le20_pd == 0, f"Pad has {n_le20_pd} notes with vel <= 20 (must be 0)")
        _chk(res_pad["vel_min"] >= 32, f"Pad vel_min={res_pad['vel_min']} < 32")
        _chk(t_pad < 0.60, f"Pad runtime {t_pad:.3f}s >= 0.60s")

        report["test1_polyphonic_midi_cal"] = {
            "05_piano_rhodes_ep": {
                **res_rhodes,
                "wall_s": round(t_rhodes, 4),
                "vel_le20_pct": 0.0 if n_le20_rh == 0 else round(100.0 * n_le20_rh / max(1, len(cal_r_notes)), 2),
                "win_0_16s_before": rh_before_16,
                "win_0_16s_after": rh_after_16,
            },
            "04_bass": {
                **res_bass,
                "wall_s": round(t_bass, 4),
                "vel_le20_pct": 0.0 if n_le20_b == 0 else round(100.0 * n_le20_b / max(1, len(cal_b_notes)), 2),
            },
            "07_other_synth_pad_swell": {
                **res_pad,
                "wall_s": round(t_pad, 4),
                "vel_le20_pct": 0.0 if n_le20_pd == 0 else round(100.0 * n_le20_pd / max(1, len(cal_pd_notes)), 2),
            },
        }

        # ---------------------------------------------------------------------
        # TEST 2: Drum MIDI Articulation & Physics Velocity Calibration
        # ---------------------------------------------------------------------
        drum_mid = handoff / "midi" / "tracks" / "01_drums_adaptive_kit.mid"
        drum_ref_map: dict[str, np.ndarray] = {}
        sr_d = 44100
        for dk in ("01_kick", "02_snare", "03_hh"):
            wp = handoff / "stems_wet" / f"{dk}.wav"
            arr_d, sr_d = sf.read(str(wp), dtype="float32", always_2d=True)
            drum_ref_map[dk] = arr_d
        drum_out = tmp_dir / "01_drums_adaptive_kit_cal.mid"

        orig_d_notes, _, _ = parse_midi_notes(drum_mid)
        orig_hh_42 = sum(1 for n in orig_d_notes if n["pitch"] in (42, 44))
        orig_hh_46 = sum(1 for n in orig_d_notes if n["pitch"] == 46)

        res_drums = calibrate_drum_midi_articulations_to_ref(drum_mid, drum_ref_map, drum_out, sr=sr_d)
        cal_d_notes, _, _ = parse_midi_notes(drum_out)
        n_le20_d = sum(1 for n in cal_d_notes if n["vel"] <= 20)

        # Verify physics SFZ response prediction for 03_hh vel_61_90 tier (< 1.0 dB error!)
        hh_mono = _to_mono_f64(drum_ref_map["03_hh"])
        hh_cal_notes = [n for n in cal_d_notes if n["pitch"] in (42, 44)]
        hh_atk_dbs = []
        hh_vels = []
        for n in hh_cal_notes:
            a0 = max(0, int(round((n["start"] - 0.004) * sr_d)))
            a1 = min(len(hh_mono), int(round((n["start"] + 0.060) * sr_d)))
            if a1 > a0 + 16:
                r_db = 20.0 * math.log10(float(np.sqrt(np.mean(hh_mono[a0:a1] ** 2) + 1e-18)) + 1e-12)
                hh_atk_dbs.append(r_db)
                hh_vels.append(n["vel"])
        hh_v61_90_err_db = 0.0
        if hh_atk_dbs:
            p96_hh = float(np.percentile([x for x in hh_atk_dbs if x > -62.0], 96))
            errs_61_90 = [
                (20.0 * 1.18 * math.log10(v / 122.0)) - (rdb - p96_hh)
                for rdb, v in zip(hh_atk_dbs, hh_vels)
                if 61 <= v <= 90
            ]
            if errs_61_90:
                hh_v61_90_err_db = float(np.median(errs_61_90))

        # Inspect actual rose_quartz 03_hh tail_rel_db distribution AND run synthetic closed+open check
        hh_tail_rels: list[float] = []
        hh_sorted_ts = sorted([n["start"] for n in cal_d_notes if n["pitch"] in (42, 44, 46)])
        for ki, th in enumerate(hh_sorted_ts):
            tn = hh_sorted_ts[ki + 1] if (ki + 1) < len(hh_sorted_ts) else (len(hh_mono) / float(sr_d) + 1.0)
            if tn - th < 0.090:
                continue
            a0 = max(0, int(round((th - 0.004) * sr_d)))
            a1 = min(len(hh_mono), int(round((th + 0.060) * sr_d)))
            t0 = min(len(hh_mono), int(round((th + 0.060) * sr_d)))
            t1 = min(len(hh_mono), int(round(min(th + 0.180, tn - 0.012) * sr_d)))
            if a1 > a0 + 16 and t1 > t0 + 32:
                ad = 20.0 * math.log10(float(np.sqrt(np.mean(hh_mono[a0:a1] ** 2) + 1e-18)) + 1e-12)
                td = 20.0 * math.log10(float(np.sqrt(np.mean(hh_mono[t0:t1] ** 2) + 1e-18)) + 1e-12)
                hh_tail_rels.append(td - ad)

        # Synthetic open+closed hi-hat reclassification check (4 tight closed + 2 open splashes mislabeled as 42/46)
        rng_hh = np.random.default_rng(7)
        syn_sr = 44100
        syn_hh = np.zeros(int(4.0 * syn_sr), dtype=np.float64)
        sos_syn_hf = butter(2, [5500.0, 13000.0], btype="bandpass", fs=syn_sr, output="sos")
        raw_wn = sosfiltfilt(sos_syn_hf, rng_hh.standard_normal(int(0.35 * syn_sr)))
        raw_wn /= float(np.max(np.abs(raw_wn)) + 1e-12)
        t_env_s = np.arange(len(raw_wn), dtype=np.float64) / float(syn_sr)
        closed_hit = raw_wn * np.exp(-t_env_s / 0.016) * 0.6
        open_hit = raw_wn * np.exp(-t_env_s / 0.145) * 0.6
        syn_times = [(0.3, True), (0.8, True), (1.3, False), (1.9, True), (2.4, True), (2.9, False)]
        syn_midi_notes = []
        for ts, is_cl in syn_times:
            i0 = int(round(ts * syn_sr))
            h_sig = closed_hit if is_cl else open_hit
            syn_hh[i0 : i0 + len(h_sig)] += h_sig
            # Deliberately mislabel: mark closed as 46 and open as 42 to verify reclassification!
            syn_midi_notes.append({"start": ts, "end": ts + 0.10, "pitch": 46 if is_cl else 42, "vel": 90})
        syn_in_mid = tmp_dir / "syn_hh_in.mid"
        syn_out_mid = tmp_dir / "syn_hh_out.mid"
        write_midi_notes(syn_in_mid, syn_midi_notes, channel=9, backup_orig=False)
        res_syn_hh = calibrate_drum_midi_articulations_to_ref(syn_in_mid, {"03_hh": syn_hh}, syn_out_mid, sr=syn_sr)
        syn_cal_notes, _, _ = parse_midi_notes(syn_out_mid)
        _chk(res_syn_hh["hh_closed_count"] == 4 and res_syn_hh["hh_open_count"] == 2 and res_syn_hh["hh_reclassified"] == 6,
             f"Synthetic closed/open HH reclassification failed: {res_syn_hh}")
        for n_s in syn_cal_notes:
            d_s = n_s["end"] - n_s["start"]
            if n_s["pitch"] == 42:
                _chk(d_s <= 0.076, f"Closed HH dur {d_s:.3f}s > 0.075s")
            elif n_s["pitch"] == 46:
                _chk(0.155 <= d_s <= 0.285, f"Open HH dur {d_s:.3f}s not in [0.16, 0.28]s")

        _chk(res_drums["total_hits"] == len(orig_d_notes), "Drum total_hits mismatch")
        _chk(n_le20_d == 0, f"Drum cal has {n_le20_d} hits with vel <= 20")
        _chk(res_drums["hh_closed_count"] > 0, "Expected non-zero closed hi-hat hits")
        _chk(abs(hh_v61_90_err_db) < 1.0, f"03_hh vel_61_90 physics residual {hh_v61_90_err_db:+.2f} dB >= 1.0 dB")

        report["test2_drum_articulation_cal"] = {
            **res_drums,
            "orig_hh_closed": orig_hh_42,
            "orig_hh_open": orig_hh_46,
            "cal_vel_le20_count": n_le20_d,
            "hh_vel_61_90_physics_err_db": round(hh_v61_90_err_db, 3),
            "hh_tail_rel_db_p50_p90_p99": [
                round(float(np.percentile(hh_tail_rels, p)), 2) for p in (50, 90, 99)
            ] if hh_tail_rels else [],
            "synthetic_closed_open_reclass": {
                "closed": res_syn_hh["hh_closed_count"],
                "open": res_syn_hh["hh_open_count"],
                "reclassified": res_syn_hh["hh_reclassified"],
            },
        }

        # ---------------------------------------------------------------------
        # TEST 3: Surge XT Acoustic Timbre & Noise-Texture Calibration
        # ---------------------------------------------------------------------
        surge_report: dict[str, Any] = {}
        for tr in recipe.get("tracks", []):
            tk = str(tr.get("key", ""))
            layers = tr.get("layers", [])
            if not layers or str(layers[0].get("engine", "")).lower() != "surge":
                continue
            ref_p = handoff / str(tr.get("ref_wet", f"stems_wet/{tk}.wav"))
            if not ref_p.is_file():
                continue
            arr_s, sr_s = sf.read(str(ref_p), dtype="float32", always_2d=True)
            layer0 = layers[0]
            orig_ov = dict(layer0.get("param_overrides") or {})
            cal_ov = calibrate_surge_timbre_and_noise_to_ref(layer0, arr_s, sr=sr_s)

            # Verify protected routing & pitch-bend invariants
            for pk in (
                "a_filter_configuration",
                "a_osc_1_route",
                "a_noise_route",
                "a_pitch_bend_up_range",
                "a_pitch_bend_down_range",
                "b_pitch_bend_up_range",
                "b_pitch_bend_down_range",
            ):
                if pk in orig_ov:
                    _chk(cal_ov.get(pk) == orig_ov[pk], f"{tk}: protected key {pk} was clobbered!")

            # Measure ref flatness & E95 for transparent reporting
            mid_s = _to_mono_f64(arr_s)
            f_s, _, Z_s = stft(mid_s.astype(np.float32), fs=sr_s, window="hann", nperseg=2048, noverlap=1024)
            P_s = np.abs(Z_s) ** 2 + 1e-18
            e_fr_s = np.mean(P_s[(f_s >= 120.0) & (f_s <= 12000.0)], axis=0)
            act_s = e_fr_s > max(1e-12, float(np.percentile(e_fr_s, 90)) * 0.05)
            P_500 = P_s[(f_s >= 500.0) & (f_s <= 8000.0)][:, act_s]
            ref_flat_s = float(np.median(np.exp(np.mean(np.log(P_500), axis=0)) / np.mean(P_500, axis=0)))
            P_m = np.mean(P_s[:, act_s], axis=1)
            m_t = (f_s >= 40.0) & (f_s <= 18000.0)
            cs = np.cumsum(P_m[m_t]) / (float(np.sum(P_m[m_t])) + 1e-18)
            e95_s = float(f_s[m_t][min(len(cs) - 1, int(np.searchsorted(cs, 0.95)))])

            surge_report[tk] = {
                "ref_flat_500_8k": round(ref_flat_s, 5),
                "ref_e95_hz": round(e95_s, 1),
                "orig_noise_vol": orig_ov.get("a_noise_volume"),
                "cal_noise_vol": cal_ov.get("a_noise_volume"),
                "orig_noise_color": orig_ov.get("a_noise_color"),
                "cal_noise_color": cal_ov.get("a_noise_color"),
                "orig_f2_cutoff": orig_ov.get("a_filter_2_cutoff"),
                "cal_f2_cutoff": cal_ov.get("a_filter_2_cutoff"),
                "a_noise_mute": cal_ov.get("a_noise_mute"),
            }

            if tk == "08_other_high_shimmer_drone":
                _chk(float(cal_ov.get("a_noise_mute", 1.0)) == 0.0, "08 shimmer: a_noise_mute != 0.0")
                _chk(
                    float(cal_ov.get("a_noise_volume", 0.0)) > float(orig_ov.get("a_noise_volume", 0.0)),
                    f"08 shimmer: a_noise_volume ({cal_ov.get('a_noise_volume')}) did not elevate above {orig_ov.get('a_noise_volume')}",
                )
                _chk(
                    float(cal_ov.get("a_filter_2_cutoff", 0.0)) >= 0.80,
                    f"08 shimmer: a_filter_2_cutoff ({cal_ov.get('a_filter_2_cutoff')}) < 0.80",
                )

        # Synthetic pure-tonal check (verify ref_flat < 0.006 cleanly lowers noise volume!)
        t_syn = np.arange(int(2.0 * 44100), dtype=np.float32) / 44100.0
        pure_sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t_syn) + 0.15 * np.sin(2.0 * np.pi * 880.0 * t_syn)
        pure_ov = calibrate_surge_timbre_and_noise_to_ref(
            {"param_overrides": {"a_noise_volume": 0.45, "a_filter_2_cutoff": 0.78, "a_filter_configuration": "Dual 1"}},
            np.column_stack([pure_sine, pure_sine]),
            sr=44100,
        )
        _chk(float(pure_ov["a_noise_volume"]) < 0.20, f"Pure tonal sine noise volume not lowered: {pure_ov['a_noise_volume']}")
        surge_report["synthetic_pure_tonal"] = {
            "orig_noise_vol": 0.45,
            "cal_noise_vol": pure_ov["a_noise_volume"],
            "cal_f2_cutoff": pure_ov.get("a_filter_2_cutoff"),
        }
        report["test3_surge_timbre_cal"] = surge_report

        # ---------------------------------------------------------------------
        # TEST 4: Single-Cycle Wavetable + DDSP Harmonic-Noise Resynthesis
        # ---------------------------------------------------------------------
        shimmer_wav = handoff / "stems_wet" / "08_other_high_shimmer_drone.wav"
        shimmer_mid = handoff / "midi" / "tracks" / "06_other_high_shimmer_drone.mid"
        shimmer_audio, sr_sh = sf.read(str(shimmer_wav), dtype="float32", always_2d=True)
        shimmer_notes, _, _ = parse_midi_notes(shimmer_mid)

        wt_res = extract_single_cycle_wavetable(shimmer_audio, sr=sr_sh, table_size=2048, n_harmonics=48)
        wt_arr = wt_res["wavetable"]
        wt_dc = abs(float(np.mean(wt_arr)))
        wt_wrap_jump = abs(float(wt_arr[0] - wt_arr[-1]))
        _chk(len(wt_arr) == 2048 and bool(np.all(np.isfinite(wt_arr))), "Wavetable non-finite or wrong size")
        _chk(wt_dc < 1e-4, f"Wavetable DC offset too high: {wt_dc}")
        _chk(wt_wrap_jump < 0.25, f"Wavetable cyclic wrap jump too high: {wt_wrap_jump}")

        # Run DDSP resynthesis on first 20 s slice of shimmer stem
        clip_n = min(len(shimmer_audio), int(20.0 * sr_sh))
        clip_notes = [n for n in shimmer_notes if n["start"] < 19.5]
        if not clip_notes:
            clip_notes = [{"start": 0.5, "end": 2.5, "pitch": 72, "vel": 96}]
        t0 = time.perf_counter()
        ddsp_out = ddsp_harmonic_noise_resynthesize(clip_notes, shimmer_audio[:clip_n], sr=sr_sh, n_harmonics=48)
        t_ddsp = time.perf_counter() - t0
        ddsp_finite = bool(np.all(np.isfinite(ddsp_out)))
        ddsp_rms = float(np.sqrt(np.mean(ddsp_out ** 2) + 1e-18))
        ddsp_pk = float(np.max(np.abs(ddsp_out)))
        _chk(ddsp_finite and ddsp_rms > 1e-4 and ddsp_pk <= 0.96, f"DDSP invalid output: finite={ddsp_finite}, rms={ddsp_rms}, pk={ddsp_pk}")

        report["test4_wavetable_and_ddsp"] = {
            "wavetable_f0_hz": wt_res["f0_hz"],
            "wavetable_harmonics_used": wt_res["n_harmonics_used"],
            "wavetable_dc": round(wt_dc, 6),
            "wavetable_wrap_jump": round(wt_wrap_jump, 4),
            "ddsp_shape": list(ddsp_out.shape),
            "ddsp_finite": ddsp_finite,
            "ddsp_rms_db": round(20.0 * math.log10(ddsp_rms + 1e-12), 2),
            "ddsp_peak": round(ddsp_pk, 4),
            "ddsp_wall_s": round(t_ddsp, 4),
        }

        # ---------------------------------------------------------------------
        # TEST 5: Auto-Multisample SFZ Extraction & Playability Verification
        # ---------------------------------------------------------------------
        # Use dry stem (post-UVR drying) on `06_other_synth_pluck_riff` (clean isolated melodic notes!)
        pluck_dry = handoff / "stems_dry" / "06_other_synth_pluck_riff.wav"
        pluck_mid = handoff / "midi" / "tracks" / "04_other_synth_pluck_riff.mid"
        pluck_audio, sr_p = sf.read(str(pluck_dry), dtype="float32", always_2d=True)
        sfz_out_dir = tmp_dir / "auto_sfz_pluck"
        res_sfz = extract_auto_multisample_sfz(pluck_audio, pluck_mid, sfz_out_dir, name="pluck_auto", sr=sr_p)

        sfz_file = Path(res_sfz["sfz_path"])
        _chk(sfz_file.is_file(), "Auto-SFZ file was not written")
        _chk(res_sfz["n_regions"] >= 2, f"Auto-SFZ extracted too few regions: {res_sfz['n_regions']}")
        max_edge_click = max((float(r["edge_max_abs"]) for r in res_sfz["regions"]), default=1.0)
        min_fade_in_ms = min((float(r["fade_in_ms"]) for r in res_sfz["regions"]), default=0.0)
        _chk(min_fade_in_ms >= 4.0, f"Auto-SFZ fade_in_ms {min_fade_in_ms} < 4.0 ms")
        _chk(max_edge_click < 1e-4, f"Auto-SFZ sample edge non-zero click: {max_edge_click}")

        # Verify direct load + render via canonical `sfz_melodic_engine.MelodicSfzInstrument`!
        from sfz_melodic_engine import MelodicSfzInstrument

        inst = MelodicSfzInstrument(sfz_file, sr=sr_p)
        _chk(len(inst.regions) == res_sfz["n_regions"], f"SFZ loader parsed {len(inst.regions)} != {res_sfz['n_regions']} regions")
        sfz_render = inst.render_midi(pluck_mid, n_samples=int(8.0 * sr_p), t_start_s=0.0, t_end_s=8.0)
        sfz_rend_finite = bool(np.all(np.isfinite(sfz_render)))
        sfz_rend_rms = float(np.sqrt(np.mean(sfz_render ** 2) + 1e-18))
        _chk(sfz_rend_finite and sfz_rend_rms > 1e-4, f"SFZ render invalid: finite={sfz_rend_finite}, rms={sfz_rend_rms}")

        report["test5_auto_multisample_sfz"] = {
            "n_regions": res_sfz["n_regions"],
            "isolated_count": res_sfz["isolated_count"],
            "pitches": res_sfz["pitches"],
            "min_fade_in_ms": round(min_fade_in_ms, 2),
            "max_edge_abs": round(max_edge_click, 6),
            "loader_parsed_regions": len(inst.regions),
            "render_8s_finite": sfz_rend_finite,
            "render_8s_rms_db": round(20.0 * math.log10(sfz_rend_rms + 1e-12), 2),
            "elapsed_s": res_sfz["elapsed_s"],
        }

    report["status"] = "PASS" if not failures else "FAIL"
    report["failures"] = failures
    print(json.dumps(report, indent=2), flush=True)
    return 0 if not failures else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dynamic Instrument Control & Expanded Synthesis/Acoustic Basis")
    ap.add_argument("--self-test", action="store_true", help="Run full self-test suite on real rose_quartz data (temp dir only)")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
