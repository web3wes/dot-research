#!/usr/bin/env python3
"""True-Stereo 44.1 kHz Multi-Engine Single-Patch Stem Bank Generator for UniversalPatchBanquet.

Renders a compact (< 1 GB FLAC), ultra-diverse bank of clean single-patch instrument clips
across Surge XT, Keyscape, Trilian, and VSCO2-CE SFZ using the live Rust VST3 host (8767)
plus the native SFZ engine — strictly partitioned at the PATCH level into:
  - TRAIN patches (e.g., 320 patches across all synth/keyboard/brass/string/wind/bass families)
  - UNSEEN VAL patches (e.g., 40 held-out patches NEVER seen during training -> true zero-shot SI-SDR!)

Every patch is rendered across TWO distinct 8.0 s in-key, on-beat musical phrases (`phrase_A` [0..8s]
and `phrase_B` [9..17s], both locked to C minor @ 112 BPM) so that during on-the-fly training:
  - `phrase_A` mixes harmoniously in-key & on-beat with 1-4 OTHER overlapping patches,
  - `phrase_B` (different notes/rhythm/filter contour of the EXACT same patch!) serves as the query!
This prevents note-memorization shortcuts and forces true timbre + articulation + stereo separation.

Also indexes verified true-stereo real commercial stems (strictly EXCLUDING `rose_quartz/other.wav`
and all its Stage 2 children, and rejecting any mono recordings per Rule #0) as Sim-to-Real anchors.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mido
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]  # soul-midi-pipeline
WORKSPACE = ROOT.parent                     # dot
AGENT_DIR = WORKSPACE / "agent-sound-search"
CATALOG_META = AGENT_DIR / "data" / "patch_embeddings_v2_meta.json"
DEFAULT_BANK_DIR = ROOT / "models" / "general_separator_bank"
SR = 44100
BPM = 112.0
BEAT_S = 60.0 / BPM  # 0.535714s


# ---------------------------------------------------------------------------
# Rich Neo-Soul / Synth-Funk / Modern R&B Chord Palette (C minor / C Dorian @ 112 BPM)
# Phrase A occupies [0.0 .. 8.0s] (~15 beats), Phrase B occupies [9.0 .. 17.0s].
# Different progressions, rhythms, swing feel, octaves & wide CC74 filter sweeps between A & B!
# ---------------------------------------------------------------------------
CHORD_PROGS = [
    # 0. Classic Neo-Soul / Toro y Moi (Cm9 -> Abmaj9 -> Fm9 -> Gm11)
    [
        (0.0, 4.0, [48, 55, 58, 62, 63]),
        (4.0, 4.0, [44, 51, 55, 58, 60]),
        (8.0, 4.0, [41, 48, 51, 55, 56]),
        (12.0, 3.0, [43, 50, 53, 58, 62]),
    ],
    # 1. Lush Extended Inversion (Bb9sus4 -> Cm11 -> Abmaj7 -> Gm7b13)
    [
        (0.0, 3.5, [46, 53, 56, 60, 62]),
        (3.5, 4.0, [48, 55, 60, 63, 67]),
        (7.5, 4.0, [44, 51, 56, 60, 63]),
        (11.5, 3.5, [43, 50, 55, 58, 63]),
    ],
    # 2. Kaytranada / Jazzy ii-V-I Turnaround (Fm9 -> Bb13 -> Ebmaj9 -> Abmaj7#11)
    [
        (0.0, 3.75, [41, 48, 51, 55, 56]),
        (3.75, 3.75, [46, 53, 56, 60, 67]),
        (7.5, 4.0, [51, 55, 58, 62, 65]),
        (11.5, 3.5, [44, 51, 55, 60, 62]),
    ],
    # 3. Dorian Synth-Funk Lift (Cm9 -> F13 -> Abmaj9 -> G7#9#5)
    [
        (0.0, 4.0, [48, 55, 58, 62, 67]),
        (4.0, 3.5, [41, 48, 51, 57, 62]),
        (7.5, 4.0, [44, 51, 55, 58, 63]),
        (11.5, 3.5, [43, 47, 53, 58, 63]),
    ],
    # 4. Warm Gospel / Lucky Daye Color (Abmaj9 -> Gm9 -> Fm11 -> Eb6/9)
    [
        (0.0, 3.5, [44, 51, 55, 58, 63]),
        (3.5, 4.0, [43, 50, 53, 57, 62]),
        (7.5, 4.0, [41, 48, 51, 56, 58]),
        (11.5, 3.5, [51, 55, 58, 60, 65]),
    ],
]
CHORD_PROG_A = CHORD_PROGS[0]
CHORD_PROG_B = CHORD_PROGS[1]

CM_SCALE_MID = [60, 62, 63, 65, 67, 68, 70, 72, 74, 75, 77, 79]
CM_SCALE_HI = [72, 74, 75, 77, 79, 80, 82, 84, 86, 87, 89, 91]


def _notes_to_midi_file(
    notes: List[Tuple[float, float, int, int]],
    out_path: Path,
    cc_events: Optional[List[Tuple[float, int, int]]] = None,
    pb_events: Optional[List[Tuple[float, int]]] = None,
) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tempo = mido.bpm2tempo(BPM)
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))

    evs: List[Tuple[int, int, Any]] = []
    sec_to_tick = lambda s: max(0, int(round(s / BEAT_S * 480.0)))
    for st, en, p, vel in notes:
        p = int(np.clip(p, 24, 108))
        vel = int(np.clip(vel, 24, 124))
        t0 = sec_to_tick(st)
        t1 = max(t0 + 12, sec_to_tick(en))
        evs.append((t0, 2, mido.Message("note_on", note=p, velocity=vel, time=0)))
        evs.append((t1, 0, mido.Message("note_off", note=p, velocity=0, time=0)))
    for t_s, cc_num, cc_val in (cc_events or []):
        evs.append((sec_to_tick(t_s), 1, mido.Message("control_change", control=int(cc_num), value=int(np.clip(cc_val, 0, 127)), time=0)))
    for t_s, pb_val in (pb_events or []):
        evs.append((sec_to_tick(t_s), 1, mido.Message("pitchwheel", pitch=int(np.clip(pb_val, -8192, 8191)), time=0)))

    evs.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    for tk, _, msg in evs:
        msg.time = max(0, tk - cur)
        cur = tk
        tr.append(msg)
    tr.append(mido.MetaMessage("end_of_track", time=480))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))


def _gen_phrase_notes(role: str, offset_s: float, seed: int, is_b: bool) -> Tuple[List[Tuple[float, float, int, int]], List[Tuple[float, int, int]], List[Tuple[float, int]]]:
    rng = random.Random(seed)
    # Pick distinct neo-soul progressions for A vs B so query & mix differ harmonically too!
    prog_idx = (seed // 2 + (1 if is_b else 0)) % len(CHORD_PROGS)
    prog = CHORD_PROGS[prog_idx]
    notes: List[Tuple[float, float, int, int]] = []
    ccs: List[Tuple[float, int, int]] = []
    pbs: List[Tuple[float, int]] = []

    # Wide real VST MIDI CC74 filter/brightness contrast between Phrase A & B!
    # Teaches cross-section filter-closed verse <-> filter-open chorus identity on real synths!
    filter_mode = (seed + (1 if is_b else 0)) % 3
    for step in range(32):
        t_s = offset_s + step * 0.24
        ph = step / 31.0
        if filter_mode == 0:
            # Closed warm sweep (28 -> 72)
            val = int(round(48 + 24 * math.sin(math.pi * ph)))
        elif filter_mode == 1:
            # Wide dramatic resonant sweep (32 -> 118)
            val = int(round(74 + 44 * math.sin(math.pi * ph + (1.1 if is_b else 0.0))))
        else:
            # Bright open sustain (86 -> 124)
            val = int(round(104 + 20 * math.cos(math.pi * ph)))
        ccs.append((t_s, 74, val))

    # Real neo-soul / Kaytranada swing factor (0% straight up to 62% Dilla-style swing!)
    swing = rng.choice([0.0, 0.0, 0.08, 0.16, 0.22])

    if role == "pluck_riff":
        # Syncopated 8th OR swung 16th staccato analog riff / funk guitar skank
        use_16th = rng.random() < 0.45
        grid = (0.25 if use_16th else 0.5) * BEAT_S
        oct_sh = 12 if (is_b and rng.random() < 0.35) else 0
        pool = [p + oct_sh for p in [55, 56, 60, 62, 63, 67, 68, 70, 72, 74, 75, 79]]
        if is_b:
            pool = [p + (2 if (p % 12) == 8 else 0) for p in pool]
        n_steps = int(7.5 / grid)
        rest_p = 0.42 if use_16th else 0.18
        for i in range(n_steps):
            if rng.random() < rest_p:
                continue
            sw_off = (swing * grid) if (i % 2 == 1) else 0.0
            st = offset_s + i * grid + sw_off
            if st >= offset_s + 7.55:
                break
            dur = grid * rng.uniform(0.30, 0.65)
            p = rng.choice(pool)
            vel = rng.randint(70, 120)
            notes.append((st, min(offset_s + 7.8, st + dur), p, vel))
            if rng.random() < 0.24:
                notes.append((st + 0.008, min(offset_s + 7.8, st + dur), p + rng.choice([5, 7, 12]), max(55, vel - 12)))

    elif role == "pad_chords":
        # Lush sustained 4-5 voice extended neo-soul chords with cross-octave contrast on A vs B!
        oct_sh = rng.choice([0, 12]) if is_b else rng.choice([-12, 0, 0])
        for b0, bd, ch in prog:
            st = offset_s + b0 * BEAT_S
            en = min(offset_s + 7.75, st + bd * BEAT_S * 0.96)
            if st >= offset_s + 7.4:
                break
            stagger = rng.uniform(0.012, 0.045)
            for j, p in enumerate(ch):
                vel = rng.randint(66, 98)
                notes.append((st + j * stagger, en, p + oct_sh, vel))

    elif role == "keys_comp":
        # Neo-soul Rhodes / Wurlitzer / Clavinet / Acoustic Piano comping with rolled chords & pocket!
        roll_ms = rng.uniform(0.015, 0.055)
        oct_sh = 12 if not is_b else rng.choice([0, 12])
        for b0, bd, ch in prog:
            st0 = offset_s + b0 * BEAT_S
            if not is_b:
                hits = [(0.0, 1.45), (1.75 + swing * 0.25, 0.80), (2.75 + swing * 0.25, 1.05)]
            else:
                hits = [(0.0, 0.95), (1.25 + swing * 0.25, 1.25), (2.50, 1.15)]
            for h_off, h_dur in hits:
                st = st0 + h_off * BEAT_S
                if st >= offset_s + 7.35:
                    break
                en = min(offset_s + 7.8, st + h_dur * BEAT_S)
                voicing = ch[1:] if rng.random() < 0.30 else ch
                for j, p in enumerate(voicing):
                    notes.append((st + j * roll_ms, en, p + oct_sh, rng.randint(68, 114)))

    elif role == "melodic_lead":
        # Expressive monophonic melodic synth / flute / lead with smooth pitch-bend slides & rests
        scale = CM_SCALE_MID if not is_b else [p + 12 for p in CM_SCALE_MID[:9]]
        t_cur = offset_s + 0.12
        idx = rng.randint(2, len(scale) - 3)
        while t_cur < offset_s + 7.2:
            dur_b = rng.choice([0.375, 0.5, 0.75, 1.0, 1.5, 2.0])
            dur = min(offset_s + 7.7 - t_cur, dur_b * BEAT_S)
            if dur < 0.14:
                break
            idx = int(np.clip(idx + rng.choice([-3, -2, -1, -1, 1, 1, 2, 3]), 0, len(scale) - 1))
            p = scale[idx]
            notes.append((t_cur, t_cur + dur * 0.90, p, rng.randint(78, 118)))
            if rng.random() < 0.38:
                pbs.append((t_cur, rng.choice([-2400, -1600, 1600])))
                pbs.append((t_cur + min(0.14, dur * 0.32), 0))
            else:
                pbs.append((t_cur, 0))
            t_cur += dur + rng.choice([0.0, 0.0, 0.25 * BEAT_S, 0.5 * BEAT_S])

    elif role == "brass_stabs":
        # Punchy rhythmic horn / brass / poly-synth stabs + expressive swells
        for b0, bd, ch in prog:
            st0 = offset_s + b0 * BEAT_S
            if st0 >= offset_s + 7.2:
                break
            s1 = st0
            e1 = min(offset_s + 7.7, s1 + rng.uniform(0.35, 0.55) * BEAT_S)
            for p in ch[:4]:
                notes.append((s1, e1, p + 12, rng.randint(90, 122)))
            s2 = st0 + (1.5 + swing * 0.25) * BEAT_S
            if s2 < offset_s + 7.1:
                e2 = min(offset_s + 7.75, s2 + rng.uniform(1.3, 1.9) * BEAT_S)
                for p in ch[:4]:
                    notes.append((s2, e2, p + 12, rng.randint(76, 112)))

    elif role == "high_chime":
        # 2 distinct real-world chime/bell textures:
        #   (a) sparse ringing bell/glockenspiel/celesta hits with long metallic shimmer decay
        #   (b) crisp high-register shimmering arpeggio / chime pulse (like Rose Quartz outro!)
        arp = [72, 75, 79, 82, 84, 86, 87, 91, 94] if not is_b else [74, 77, 79, 84, 86, 89, 91, 96]
        if rng.random() < 0.45:
            # Sparse ringing metallic bell / chime melody (distinct from rapid staccato pluck!)
            t_cur = offset_s + rng.uniform(0.0, 0.3)
            while t_cur < offset_s + 7.1:
                step_b = rng.choice([1.0, 1.5, 2.0])
                dur = min(offset_s + 7.8 - t_cur, rng.uniform(0.9, 1.8) * BEAT_S)
                p = rng.choice(arp)
                notes.append((t_cur, t_cur + dur, p, rng.randint(68, 112)))
                if rng.random() < 0.35:
                    notes.append((t_cur + 0.04, t_cur + dur, min(102, p + rng.choice([7, 12])), rng.randint(58, 96)))
                t_cur += step_b * BEAT_S
        else:
            # Syncopated rhythmic high chime / bell arp pulse
            grid = rng.choice([0.25, 0.5]) * BEAT_S
            n_steps = int(7.5 / grid)
            rest_p = 0.48 if grid < 0.2 else 0.26
            for i in range(n_steps):
                if rng.random() < rest_p:
                    continue
                sw_off = (swing * grid) if (i % 2 == 1) else 0.0
                st = offset_s + i * grid + sw_off
                if st >= offset_s + 7.55:
                    break
                dur = grid * rng.uniform(0.40, 1.10)
                p = arp[(i + rng.randint(0, 2)) % len(arp)]
                notes.append((st, min(offset_s + 7.8, st + dur), p, rng.randint(68, 114)))

    else:  # "bass_groove"
        roots = [c[2][0] - 12 for c in prog]  # Lock bass roots to the actual neo-soul chord roots!
        patterns = [
            [(0.0, 0.85, 0), (1.0, 0.40, 7), (1.5, 0.70, 12), (2.5, 0.85, 0), (3.5, 0.35, -2)],
            [(0.0, 1.15, 0), (1.5 + swing * 0.25, 0.45, 0), (2.0, 0.55, 10), (2.75, 0.75, 12)],
            [(0.0, 0.65, 0), (0.75 + swing * 0.25, 0.35, 7), (1.5, 0.90, 0), (2.5, 0.45, 5), (3.0, 0.60, 7)],
        ]
        pat = rng.choice(patterns)
        for ci, r_p in enumerate(roots):
            st0 = offset_s + ci * 3.75 * BEAT_S
            for h_off, h_dur, iv in pat:
                st = st0 + h_off * BEAT_S
                if st >= offset_s + 7.4:
                    break
                en = min(offset_s + 7.8, st + h_dur * BEAT_S)
                notes.append((st, en, max(24, r_p + iv), rng.randint(80, 122)))

    return notes, ccs, pbs


def _infer_role_from_patch(entry: dict, rng: random.Random) -> str:
    nm = (str(entry.get("name", "")) + " " + str(entry.get("_category", "")) + " " + " ".join(entry.get("tags") or [])).lower()
    if entry.get("engine") == "trilian" or "bass" in nm:
        return "bass_groove"
    if any(k in nm for k in ("bell", "celest", "chime", "glock", "vibe", "toy", "dulcitone", "kalimba", "tubular", "music box", "belltone", "marimba", "xylo")):
        return "high_chime"
    if any(k in nm for k in ("pluck", "clav", "arp", "seq", "harpsi", "stac", "guitar", "strat", "koto", "sitar")):
        return "pluck_riff"
    if any(k in nm for k in ("brass", "horn", "trumpet", "trombone", "stab", "sax")):
        return "brass_stabs"
    if any(k in nm for k in ("lead", "flute", "wind", "clarinet", "violin", "solo", "vox")) or bool(entry.get("monophonic")):
        return "melodic_lead"
    if any(k in nm for k in ("rhodes", "wurli", "e.piano", "ep ", "ep1", "ep2", "piano", "suitcase", "pianet", "cp-70", "cp70", "keys", "key ")):
        return "keys_comp" if rng.random() < 0.72 else "pad_chords"
    if any(k in nm for k in ("pad", "string", "cello", "viola", "atmos", "drone", "choir", "organ", "chord", "poly")):
        return "pad_chords"
    return rng.choice(["pluck_riff", "pad_chords", "keys_comp", "melodic_lead", "brass_stabs"])


def _slug(s: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _set_dexed_param(plugin, name_v11: str, name_old: str, val: float) -> None:
    val = float(max(0.0, min(1.0, val)))
    for nm in (name_v11, name_old):
        if nm in plugin.parameters:
            try:
                plugin.parameters[nm].raw_value = val
            except Exception:
                pass
            return


def apply_dx7_syx_compat(plugin, syx_path: Path, voice_idx: int = 0) -> None:
    """Version-safe Yamaha DX7 32-voice `.syx` unpacker supporting Dexed v0.9 AND v1.1.1+."""
    data = Path(syx_path).read_bytes()
    if len(data) == 4104:
        v = data[6 + voice_idx * 128 : 6 + (voice_idx + 1) * 128]
    elif len(data) == 128:
        v = data
    else:
        raise ValueError(f"Unsupported DX7 SysEx length ({len(data)}): {syx_path}")
    for k in range(6):
        op_num = 6 - k
        o = v[k * 17 : (k + 1) * 17]
        p = f"op{op_num}_"
        _set_dexed_param(plugin, p + "eg_rate1", p + "eg_rate_1", (o[0] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "eg_rate2", p + "eg_rate_2", (o[1] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "eg_rate3", p + "eg_rate_3", (o[2] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "eg_rate4", p + "eg_rate_4", (o[3] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "eg_level1", p + "eg_level_1", (o[4] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "eg_level2", p + "eg_level_2", (o[5] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "eg_level3", p + "eg_level_3", (o[6] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "eg_level4", p + "eg_level_4", (o[7] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "breakpoint", p + "break_point", (o[8] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "l_scale_depth", p + "l_scale_depth", (o[9] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "r_scale_depth", p + "r_scale_depth", (o[10] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "l_key_scale", p + "l_key_scale", (o[11] & 0x03) / 3.0)
        _set_dexed_param(plugin, p + "r_key_scale", p + "r_key_scale", ((o[11] >> 2) & 0x03) / 3.0)
        _set_dexed_param(plugin, p + "rate_scaling", p + "rate_scaling", (o[12] & 0x07) / 7.0)
        _set_dexed_param(plugin, p + "detune", p + "osc_detune", ((o[12] >> 3) & 0x0F) / 14.0)
        _set_dexed_param(plugin, p + "amp_mode_sens", p + "a_mod_sens", (o[13] & 0x03) / 3.0)
        _set_dexed_param(plugin, p + "key_velocity", p + "key_velocity", ((o[13] >> 2) & 0x07) / 7.0)
        _set_dexed_param(plugin, p + "output_level", p + "output_level", (o[14] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "mode", p + "mode", float(o[15] & 0x01))
        _set_dexed_param(plugin, p + "frequency_coarse", p + "f_coarse", ((o[15] >> 1) & 0x1F) / 31.0)
        _set_dexed_param(plugin, p + "frequency_fine", p + "f_fine", (o[16] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "switch", p + "switch", 1.0)
    _set_dexed_param(plugin, "pitch_eg_rate1", "pitch_eg_rate_1", (v[102] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "pitch_eg_rate2", "pitch_eg_rate_2", (v[103] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "pitch_eg_rate3", "pitch_eg_rate_3", (v[104] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "pitch_eg_rate4", "pitch_eg_rate_4", (v[105] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "pitch_eg_level1", "pitch_eg_level_1", (v[106] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "pitch_eg_level2", "pitch_eg_level_2", (v[107] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "pitch_eg_level3", "pitch_eg_level_3", (v[108] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "pitch_eg_level4", "pitch_eg_level_4", (v[109] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "algorithm", "algorithm", (v[110] & 0x1F) / 31.0)
    _set_dexed_param(plugin, "feedback", "feedback", (v[111] & 0x07) / 7.0)
    _set_dexed_param(plugin, "osc_key_sync", "osc_key_sync", float((v[111] >> 3) & 0x01))
    _set_dexed_param(plugin, "lfo_rate", "lfo_rate", (v[112] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "lfo_delay", "lfo_delay", (v[113] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "lfo_pm_depth", "lfo_pm_depth", (v[114] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "lfo_amp_depth", "lfo_amp_depth", (v[115] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "lfo_key_sync", "lfo_key_sync", float(v[116] & 0x01))
    _set_dexed_param(plugin, "lfo_waveform", "lfo_waveform", ((v[116] >> 1) & 0x07) / 5.0)
    _set_dexed_param(plugin, "pitch_mod_sens", "pitch_mod_sens", ((v[116] >> 4) & 0x07) / 7.0)
    _set_dexed_param(plugin, "transpose", "transpose", (v[117] & 0x7F) / 48.0)
    _set_dexed_param(plugin, "cutoff", "cutoff", 1.0)
    _set_dexed_param(plugin, "resonance", "resonance", 0.0)
    _set_dexed_param(plugin, "output", "output", 0.85)


def _discover_extra_tal_presets(existing_ids: set, limit: int, rng: random.Random) -> List[dict]:
    """Discover stratified TAL-NoiseMaker Factory Presets across PAD, CHORD, KEY, LEAD, ARP, BASS."""
    ad = Path(os.environ.get("APPDATA", ""))
    tal_root = ad / "ToguAudioLine" / "TAL-NoiseMaker" / "presets" / "Factory Presets"
    if not tal_root.is_dir():
        return []
    wanted_cats = ("PAD", "CHORD", "KEY", "LEAD", "ARP", "BASS")
    by_cat: Dict[str, List[dict]] = collections.defaultdict(list)
    for cat in wanted_cats:
        cdir = tal_root / cat
        if not cdir.is_dir():
            continue
        for pf in sorted(cdir.glob("*.noisemakerpreset")):
            rel = f"Factory Presets/{cat}/{pf.name}"
            pid = f"tal_{cat.lower()}_{_slug(pf.stem)}"
            if pid in existing_ids:
                continue
            by_cat[cat].append({
                "id": pid,
                "name": f"{pf.stem} (TAL/{cat})",
                "engine": "tal",
                "_category": f"tal_{cat.lower()}",
                "layer": {"engine": "tal", "plugin": "TAL-NoiseMaker.vst3", "preset": rel, "patch": rel, "name": pf.stem},
            })
    for c in by_cat:
        rng.shuffle(by_cat[c])
    out: List[dict] = []
    ci = 0
    while len(out) < limit and any(by_cat[c] for c in wanted_cats):
        c = wanted_cats[ci % len(wanted_cats)]
        if by_cat[c]:
            out.append(by_cat[c].pop())
        ci += 1
    return out


def _discover_extra_dexed_voices(existing_ids: set, limit: int, rng: random.Random) -> List[dict]:
    """Scan all local DX7 `.syx` cartridges for metallic bells, chimes, EPs, plucks, pads, brass, leads, basses."""
    ad = Path(os.environ.get("APPDATA", ""))
    dx_root = ad / "DigitalSuburban" / "Dexed" / "Cartridges"
    if not dx_root.is_dir():
        return []
    buckets: Dict[str, List[dict]] = collections.defaultdict(list)
    seen_names: set = set()
    for sf_p in sorted(dx_root.rglob("*.syx")):
        try:
            raw = sf_p.read_bytes()
        except Exception:
            continue
        if len(raw) != 4104:
            continue
        rel = str(sf_p.relative_to(dx_root)).replace("\\", "/")
        for vi in range(32):
            v = raw[6 + vi * 128 : 6 + (vi + 1) * 128]
            vname = v[118:128].decode("ascii", errors="ignore").strip()
            vlo = vname.lower()
            if not vname or len(vname) < 2 or vlo in seen_names:
                continue
            if any(bad in vlo for bad in ("sfx", "noise", "drum", "kick", "snare", "hat", "perc", "heli", "train", "bird", "init", "test")):
                continue
            if any(k in vlo for k in ("bell", "chime", "glock", "celest", "tubul", "vibe", "marim", "kalim", "xylo", "harp", "koto", "clavi")):
                bcat = "dexed_bell_chime"
            elif any(k in vlo for k in ("piano", "ep ", "e.p", "rhod", "wurl", "tine", "key")):
                bcat = "dexed_ep_keys"
            elif any(k in vlo for k in ("pad", "str", "choir", "organ", "warm", "syn")):
                bcat = "dexed_pad_keys"
            elif any(k in vlo for k in ("brass", "horn", "trp", "sax")):
                bcat = "dexed_brass"
            elif any(k in vlo for k in ("bass", "slap", "moog", "sub")):
                bcat = "dexed_bass"
            elif any(k in vlo for k in ("lead", "flute", "solo", "pluck", "guit", "pick")):
                bcat = "dexed_lead_pluck"
            else:
                continue
            pid = f"dexed_{_slug(sf_p.stem)}_{vi:02d}_{_slug(vname)}"
            if pid in existing_ids:
                continue
            seen_names.add(vlo)
            buckets[bcat].append({
                "id": pid,
                "name": f"{vname} (DX7/{sf_p.stem}#{vi})",
                "engine": "dexed",
                "_category": bcat,
                "layer": {"engine": "dexed", "plugin": "Dexed.vst3", "syx": rel, "voice": vi, "patch": f"{rel}#{vi}", "name": vname},
            })
    # Prioritize bells/chimes & EPs first so high_chime and keys_comp get huge FM diversity!
    order = ["dexed_bell_chime", "dexed_ep_keys", "dexed_lead_pluck", "dexed_pad_keys", "dexed_brass", "dexed_bass"]
    for c in order:
        rng.shuffle(buckets[c])
    out: List[dict] = []
    # Guarantee extra bells/chimes upfront!
    for _ in range(min(18, len(buckets["dexed_bell_chime"]))):
        out.append(buckets["dexed_bell_chime"].pop())
    ci = 0
    while len(out) < limit and any(buckets[c] for c in order):
        c = order[ci % len(order)]
        if buckets[c]:
            out.append(buckets[c].pop())
        ci += 1
    return out


def _select_stratified_patches(
    n_surge: int = 320,
    n_keyscape: int = 150,
    n_trilian: int = 75,
    n_sfz: int = 20,
    n_tal: int = 60,
    n_dexed: int = 60,
    include_kontakt: bool = True,
    existing_ids: Optional[set] = None,
    seed: int = 42,
) -> List[dict]:
    meta = json.loads(CATALOG_META.read_text(encoding="utf-8"))
    entries = [e for e in meta["patches"] if not e.get("excluded")]
    rng = random.Random(seed)
    existing_ids = set(existing_ids or ())

    # 1. Stratified Surge XT — keep all existing + prioritize weak categories (bells, mallets, keys, organs, guitars, leads, plucks)!
    skip_dirs = {"fx", "tutorials", "templates", "percussion", "vocoder"}
    surge_by_cat: Dict[str, List[dict]] = collections.defaultdict(list)
    existing_surge: List[dict] = []
    for e in entries:
        if e.get("engine") != "surge":
            continue
        pstr = str((e.get("layer") or {}).get("patch", ""))
        parts = pstr.replace("\\", "/").split("/")
        cat = parts[-2].lower() if len(parts) >= 2 else "misc"
        if e["id"] in existing_ids:
            item = dict(e)
            item["_category"] = cat
            existing_surge.append(item)
            continue
        if cat in skip_dirs or any(s in pstr.lower() for s in ("/fx/", "/percussion/", "/drums/", "/sfx/", "/noise/")):
            continue
        surge_by_cat[cat].append(e)

    selected: List[dict] = list(existing_surge)
    # Priority boost for previously thin roles (bells, mallets, plucked, keys, organs, guitars, leads)
    prio_cats = ["bells", "mallets", "plucked", "keys", "organs", "guitars", "leads", "wind", "brass", "polysynths", "pads"]
    cats = sorted(surge_by_cat.keys())
    for c in cats:
        rng.shuffle(surge_by_cat[c])
    need_surge = max(0, n_surge - len(existing_surge))
    surge_new: List[dict] = []
    # First half of new Surge picks come from priority thin-role categories
    ci = 0
    while len(surge_new) < int(need_surge * 0.65) and any(surge_by_cat.get(c) for c in prio_cats):
        c = prio_cats[ci % len(prio_cats)]
        if surge_by_cat.get(c):
            item = dict(surge_by_cat[c].pop())
            item["_category"] = c
            surge_new.append(item)
        ci += 1
    ci = 0
    while len(surge_new) < need_surge and any(surge_by_cat[c] for c in cats):
        c = cats[ci % len(cats)]
        if surge_by_cat[c]:
            item = dict(surge_by_cat[c].pop())
            item["_category"] = c
            surge_new.append(item)
        ci += 1
    selected.extend(surge_new)

    # 2. Stratified Keyscape (by instrument family folder — Rhodes, Wurli, Clavinet, Acoustic Pianos, Belltone, Hybrid, Key Bass!)
    ks_by_cat: Dict[str, List[dict]] = collections.defaultdict(list)
    existing_ks: List[dict] = []
    for e in entries:
        if e.get("engine") != "keyscape":
            continue
        pstr = str((e.get("layer") or {}).get("patch", ""))
        parts = pstr.replace("\\", "/").split("/")
        cat = parts[1].lower() if len(parts) >= 3 else "keys"
        item = dict(e)
        item["_category"] = f"keyscape_{cat}"
        if e["id"] in existing_ids:
            existing_ks.append(item)
        else:
            ks_by_cat[cat].append(item)
    selected.extend(existing_ks)
    ks_cats = sorted(ks_by_cat.keys())
    for c in ks_cats:
        rng.shuffle(ks_by_cat[c])
    need_ks = max(0, n_keyscape - len(existing_ks))
    ks_new: List[dict] = []
    ci = 0
    while len(ks_new) < need_ks and any(ks_by_cat[c] for c in ks_cats):
        c = ks_cats[ci % len(ks_cats)]
        if ks_by_cat[c]:
            ks_new.append(ks_by_cat[c].pop())
        ci += 1
    selected.extend(ks_new)

    # 3. Stratified Trilian (Acoustic Upright, Electric Fingered/Slap/Muted, Synth Moog/Juno/Prophet!)
    tr_by_cat: Dict[str, List[dict]] = collections.defaultdict(list)
    existing_tr: List[dict] = []
    for e in entries:
        if e.get("engine") != "trilian":
            continue
        nm = str(e.get("name", "")).lower()
        pstr = str((e.get("layer") or {}).get("patch", "")).lower()
        if "acoustic" in nm or "upright" in nm or "double" in nm:
            tc = "trilian_acoustic"
        elif any(k in nm or k in pstr for k in ("synth", "moog", "juno", "prophet", "tb", "arp", "oberheim", "sub", "analog", "saw")):
            tc = "trilian_synth"
        else:
            tc = "trilian_electric"
        item = dict(e)
        item["_category"] = tc
        if e["id"] in existing_ids:
            existing_tr.append(item)
        else:
            tr_by_cat[tc].append(item)
    selected.extend(existing_tr)
    tr_cats = sorted(tr_by_cat.keys())
    for c in tr_cats:
        rng.shuffle(tr_by_cat[c])
    need_tr = max(0, n_trilian - len(existing_tr))
    tr_new: List[dict] = []
    ci = 0
    while len(tr_new) < need_tr and any(tr_by_cat[c] for c in tr_cats):
        c = tr_cats[ci % len(tr_cats)]
        if tr_by_cat[c]:
            tr_new.append(tr_by_cat[c].pop())
        ci += 1
    selected.extend(tr_new)

    # 4. All melodic VSCO2-CE SFZ instruments
    sfz_all = [e for e in entries if e.get("engine") == "sfz"]
    for e in sfz_all[:n_sfz]:
        item = dict(e)
        item["_category"] = "sfz_orch"
        selected.append(item)

    # 5. TAL-NoiseMaker (all 32 catalog patches + stratified factory presets across PAD/CHORD/KEY/LEAD/ARP/BASS!)
    tal_picked: List[dict] = []
    seen_tal: set = set(existing_ids)
    for e in entries:
        if e.get("engine") == "tal":
            item = dict(e)
            pstr = str((e.get("layer") or {}).get("preset", "")).replace("\\", "/")
            parts = pstr.split("/")
            sub = parts[-2].lower() if len(parts) >= 2 else "synth"
            item["_category"] = f"tal_{sub}"
            tal_picked.append(item)
            seen_tal.add(item["id"])
    if len(tal_picked) < n_tal:
        tal_picked.extend(_discover_extra_tal_presets(seen_tal, n_tal - len(tal_picked), rng))
    selected.extend(tal_picked[:n_tal])

    # 6. Dexed DX7 FM Synth (all 28 catalog patches + rich mined bells/chimes/EPs/plucks/pads/brass/basses!)
    dx_picked: List[dict] = []
    seen_dx: set = set(existing_ids)
    for e in entries:
        if e.get("engine") == "dexed":
            item = dict(e)
            item["_category"] = "dexed_catalog"
            dx_picked.append(item)
            seen_dx.add(item["id"])
    if len(dx_picked) < n_dexed:
        dx_picked.extend(_discover_extra_dexed_voices(seen_dx, n_dexed - len(dx_picked), rng))
    selected.extend(dx_picked[:n_dexed])

    # 7. Kontakt 8 (Electri6ity Stratocaster electric guitar!)
    if include_kontakt:
        for e in entries:
            if e.get("engine") == "kontakt":
                item = dict(e)
                item["_category"] = "kontakt_guitar"
                selected.append(item)

    return selected


def _http_post_json(url: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


def _save_normalized_flac(audio_st: np.ndarray, out_path: Path, sr: int = SR) -> Tuple[bool, float]:
    if audio_st.ndim == 1:
        audio_st = np.stack([audio_st, audio_st], axis=-1)
    elif audio_st.shape[1] == 1:
        audio_st = np.repeat(audio_st, 2, axis=1)
    audio_st = np.nan_to_num(audio_st[:, :2], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    rdb = _rms_db(audio_st)
    pk = float(np.max(np.abs(audio_st)))
    if rdb < -46.0 or pk < 1e-4:
        return False, rdb
    # Normalize peak to -3 dBFS (~0.708) so every clip uses full 16-bit FLAC dynamic range!
    audio_norm = np.clip(audio_st * (0.708 / pk), -0.99, 0.99).astype(np.float32)
    sf.write(str(out_path), audio_norm, sr, format="FLAC", subtype="PCM_16")
    return True, rdb


def _index_real_stereo_stems() -> List[dict]:
    """Rule #0 Strict Blind Holdout: NEVER index any `rose_quartz` stem or legacy mono recording!"""
    # Real commercial stereo stems are now ingested exclusively via `build_genre_corpus.py`
    # into `genre_corpus/corpus_manifest.json` (with mandatory True-Stereo + Rose Quartz ban guards).
    return []


def build_bank(
    out_dir: Path = DEFAULT_BANK_DIR,
    host_url: str = "http://127.0.0.1:8767",
    n_surge: int = 320,
    n_keyscape: int = 150,
    n_trilian: int = 75,
    n_sfz: int = 20,
    n_tal: int = 60,
    n_dexed: int = 60,
    include_kontakt: bool = True,
    val_frac: float = 0.12,
    seed: int = 42,
) -> dict:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(exist_ok=True)
    midis_dir = out_dir / "midis"
    midis_dir.mkdir(exist_ok=True)
    manifest_path = out_dir / "bank_manifest.json"

    # Resume support: keep already-rendered valid patches AND lock their original train/val splits!
    existing_by_id: Dict[str, dict] = {}
    old_unison: List[dict] = []
    if manifest_path.is_file():
        try:
            old_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            old_unison = list(old_m.get("unison_patches", []))
            for item in old_m.get("patches", []):
                if Path(item["phrase_a"]).is_file() and Path(item["phrase_b"]).is_file():
                    existing_by_id[item["id"]] = item
        except Exception:
            pass

    selected = _select_stratified_patches(
        n_surge=n_surge, n_keyscape=n_keyscape, n_trilian=n_trilian, n_sfz=n_sfz,
        n_tal=n_tal, n_dexed=n_dexed, include_kontakt=include_kontakt,
        existing_ids=set(existing_by_id.keys()), seed=seed,
    )
    print(f"=== BUILDING EXPANDED TRUE-STEREO MULTI-ENGINE BANK ({len(selected)} target patches, {len(existing_by_id)} cached) ===", flush=True)

    rng = random.Random(seed + 101)
    to_render_rust: List[dict] = []
    to_render_sfz: List[dict] = []
    to_render_pedal: List[dict] = []
    completed: List[dict] = []
    seen_sel: set = set()

    for idx, e in enumerate(selected):
        pid = str(e["id"])
        if pid in seen_sel:
            continue
        seen_sel.add(pid)
        if pid in existing_by_id:
            completed.append(existing_by_id[pid])
            continue
        role = _infer_role_from_patch(e, rng)
        rec = {
            "idx": idx, "id": pid, "name": e["name"], "engine": e["engine"],
            "category": e["_category"], "role": role, "layer": dict(e["layer"]),
        }
        if e["engine"] == "sfz":
            to_render_sfz.append(rec)
        elif e["engine"] in ("tal", "dexed"):
            to_render_pedal.append(rec)
        else:
            to_render_rust.append(rec)

    def _save_checkpoint() -> None:
        manifest_path.write_text(
            json.dumps({
                "in_progress": True,
                "n_patches_total": len(completed),
                "patches": completed,
                "unison_patches": old_unison,
            }, indent=2),
            encoding="utf-8",
        )

    # --- 1. Render SFZ patches directly via sfz_melodic_engine.py ---
    if to_render_sfz:
        sys.path.insert(0, str(AGENT_DIR))
        import sfz_melodic_engine as sme
        print(f"[Bank/SFZ] Rendering {len(to_render_sfz)} real multi-sampled SFZ patches...", flush=True)
        for item in to_render_sfz:
            sfz_rel = str(item["layer"].get("sfz") or item["layer"].get("patch") or "")
            sfz_p = (WORKSPACE / sfz_rel) if not Path(sfz_rel).is_absolute() else Path(sfz_rel)
            if not sfz_p.is_file():
                continue
            na, cca, pba = _gen_phrase_notes(item["role"], 0.0, seed + item["idx"] * 17, is_b=False)
            nb, ccb, pbb = _gen_phrase_notes(item["role"], 9.0, seed + item["idx"] * 17 + 1, is_b=True)
            mid_p = midis_dir / f"{item['id']}.mid"
            _notes_to_midi_file(na + nb, mid_p, cca + ccb, pba + pbb)
            try:
                y_full = sme.render_sfz_midi(sfz_p, mid_p, int(18.0 * SR), sr=SR)
                pa_path = clips_dir / f"{item['id']}__A.flac"
                pb_path = clips_dir / f"{item['id']}__B.flac"
                ok_a, r_a = _save_normalized_flac(y_full[: int(8.0 * SR)], pa_path)
                ok_b, r_b = _save_normalized_flac(y_full[int(9.0 * SR) : int(17.0 * SR)], pb_path)
                if ok_a and ok_b:
                    completed.append({
                        "id": item["id"], "name": item["name"], "engine": "sfz",
                        "category": item["category"], "role": item["role"],
                        "phrase_a": str(pa_path.resolve()), "phrase_b": str(pb_path.resolve()),
                        "midi": str(mid_p.resolve()), "layer": item["layer"],
                        "raw_rms_db": [round(r_a, 1), round(r_b, 1)],
                    })
            except Exception as exc:
                print(f"  [Bank/SFZ] SKIP {item['name']}: {exc}", flush=True)

    # --- 2. Fast Single-Instance Pedalboard Render for TAL-NoiseMaker & Dexed DX7 FM! ---
    if to_render_pedal:
        sys.path.insert(0, str(AGENT_DIR))
        import vst_host
        import sound_search
        by_p: Dict[str, List[dict]] = collections.defaultdict(list)
        for item in to_render_pedal:
            by_p[item["engine"]].append(item)
        for eng_name, vst_name in (("tal", "TAL-NoiseMaker.vst3"), ("dexed", "Dexed.vst3")):
            items_p = by_p.get(eng_name, [])
            if not items_p:
                continue
            vp = vst_host.find_vst3([vst_name])
            if vp is None:
                print(f"  [Bank/{eng_name.upper()}] WARN {vst_name} not found — skipping!", flush=True)
                continue
            pt0 = time.time()
            print(f"[Bank/{eng_name.upper()}] Rendering {len(items_p)} patches on live {vst_name}...", flush=True)
            plugin = vst_host.load_vst3_plugin(vp)
            ok_p = 0
            for item in items_p:
                try:
                    lyr = item["layer"]
                    if eng_name == "tal":
                        pr = vst_host.resolve_tal_preset(lyr["preset"])
                        sound_search.apply_tal_preset(plugin, pr)
                    else:
                        sx = vst_host.resolve_dexed_syx(lyr["syx"])
                        apply_dx7_syx_compat(plugin, sx, int(lyr.get("voice", 0)))
                    na, cca, pba = _gen_phrase_notes(item["role"], 0.0, seed + item["idx"] * 17, is_b=False)
                    nb, ccb, pbb = _gen_phrase_notes(item["role"], 9.0, seed + item["idx"] * 17 + 1, is_b=True)
                    mid_p = midis_dir / f"{item['id']}.mid"
                    _notes_to_midi_file(na + nb, mid_p, cca + ccb, pba + pbb)
                    events = vst_host.parse_midi_events(mid_p)
                    msgs = vst_host.events_to_pedalboard_messages(events, transpose_st=0, preroll_s=0.15, duration_s=18.0)
                    y_raw = plugin(msgs, duration=18.3, sample_rate=SR, num_channels=2, reset=True, buffer_size=512)
                    s0 = int(round(0.15 * SR))
                    y_full = y_raw.T[s0 : s0 + int(18.0 * SR)].astype(np.float32)
                    if len(y_full) < int(17.0 * SR):
                        continue
                    pa_path = clips_dir / f"{item['id']}__A.flac"
                    pb_path = clips_dir / f"{item['id']}__B.flac"
                    ok_a, r_a = _save_normalized_flac(y_full[: int(8.0 * SR)], pa_path)
                    ok_b, r_b = _save_normalized_flac(y_full[int(9.0 * SR) : int(17.0 * SR)], pb_path)
                    if ok_a and ok_b:
                        completed.append({
                            "id": item["id"], "name": item["name"], "engine": eng_name,
                            "category": item["category"], "role": item["role"],
                            "phrase_a": str(pa_path.resolve()), "phrase_b": str(pb_path.resolve()),
                            "midi": str(mid_p.resolve()), "layer": lyr,
                            "raw_rms_db": [round(r_a, 1), round(r_b, 1)],
                        })
                        ok_p += 1
                except Exception as exc:
                    print(f"  [Bank/{eng_name.upper()}] SKIP {item['name']}: {exc}", flush=True)
            print(f"  [Bank/{eng_name.upper()}] DONE: {ok_p}/{len(items_p)} ok in {time.time()-pt0:.1f}s (total={len(completed)})", flush=True)
            _save_checkpoint()

    # --- 3. Batch-render Surge XT, Keyscape, Trilian, Kontakt via live Rust VST3 host (8767)! ---
    by_eng: Dict[str, List[dict]] = collections.defaultdict(list)
    for item in to_render_rust:
        by_eng[item["engine"]].append(item)

    batch_sizes = {"surge": 16, "keyscape": 4, "trilian": 4, "kontakt": 1}
    for eng_name in ("surge", "keyscape", "trilian", "kontakt"):
        items_e = by_eng.get(eng_name, [])
        if not items_e:
            continue
        bs = batch_sizes.get(eng_name, 8)
        n_batches = math.ceil(len(items_e) / bs)
        print(f"[Bank/{eng_name.upper()}] Rendering {len(items_e)} patches in {n_batches} Rust VST3 batch(es) (bs={bs})...", flush=True)
        for bi in range(n_batches):
            bt0 = time.time()
            chunk = items_e[bi * bs : (bi + 1) * bs]
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                handoff_d = tdp / "handoff"
                out_d = tdp / "out"
                handoff_d.mkdir()
                out_d.mkdir()
                tracks_cfg = []
                manifest_tracks = []
                for j, item in enumerate(chunk):
                    tk = f"p_{bi:03d}_{j:02d}"
                    na, cca, pba = _gen_phrase_notes(item["role"], 0.0, seed + item["idx"] * 17, is_b=False)
                    nb, ccb, pbb = _gen_phrase_notes(item["role"], 9.0, seed + item["idx"] * 17 + 1, is_b=True)
                    # Persist ground-truth MIDI sidecar for Phase 2 Joint MIDI Head!
                    mid_p = midis_dir / f"{item['id']}.mid"
                    _notes_to_midi_file(na + nb, mid_p, cca + ccb, pba + pbb)
                    lyr = dict(item["layer"])
                    lyr.setdefault("gain", 1.0)
                    lyr.setdefault("pb_range", 2.0)
                    lyr.setdefault("hpf_hz", 25.0)
                    lyr.setdefault("lpf_hz", 19500.0)
                    tracks_cfg.append({
                        "key": tk,
                        "midi": str(mid_p.resolve()),
                        "width": 1.0,
                        "layers": [lyr],
                        "post_fx": {"hpf_hz": 25.0, "lpf_hz": 19500.0, "room_wet": 0.0, "mono_out": False},
                    })
                    manifest_tracks.append({"key": tk})
                    item["_tk"] = tk
                    item["_mid"] = str(mid_p.resolve())

                slug = f"gen_bank_{eng_name}_{bi:03d}"
                rec_p = tdp / "recipe.json"
                rec_p.write_text(json.dumps({"song_slug": slug, "tracks": tracks_cfg}, indent=2), encoding="utf-8")
                (out_d / "render_manifest.json").write_text(
                    json.dumps({"duration_s": 18.0, "bpm": BPM, "tracks": manifest_tracks}, indent=2), encoding="utf-8"
                )
                try:
                    _http_post_json(
                        f"{host_url}/api/native/load_song",
                        {
                            "slug": slug, "sync": True, "force": True,
                            "handoff_dir": str(handoff_d.resolve()),
                            "out_dir": str(out_d.resolve()),
                            "recipe_path": str(rec_p.resolve()),
                        },
                        timeout=240.0,
                    )
                except Exception as exc:
                    print(f"  [Bank/{eng_name}] Batch {bi+1}/{n_batches} load_song failed: {exc}", flush=True)
                    continue

                ok_batch = 0
                for item in chunk:
                    wav_tmp = tdp / f"{item['_tk']}.wav"
                    try:
                        _http_post_json(
                            f"{host_url}/api/native/render_clip",
                            {"track_key": item["_tk"], "t_start": 0.0, "t_end": 18.0, "out_wav": str(wav_tmp.resolve()), "midi_path": item["_mid"]},
                            timeout=90.0,
                        )
                        if not wav_tmp.is_file():
                            continue
                        y_full, sr_w = sf.read(str(wav_tmp), dtype="float32", always_2d=True)
                        if sr_w != SR:
                            import soxr
                            y_full = soxr.resample(y_full, sr_w, SR, quality="HQ").astype(np.float32)
                        if len(y_full) < int(16.8 * SR):
                            continue
                        pa_path = clips_dir / f"{item['id']}__A.flac"
                        pb_path = clips_dir / f"{item['id']}__B.flac"
                        ok_a, r_a = _save_normalized_flac(y_full[: int(8.0 * SR)], pa_path)
                        ok_b, r_b = _save_normalized_flac(y_full[int(9.0 * SR) : int(17.0 * SR)], pb_path)
                        if ok_a and ok_b:
                            completed.append({
                                "id": item["id"], "name": item["name"], "engine": eng_name,
                                "category": item["category"], "role": item["role"],
                                "phrase_a": str(pa_path.resolve()), "phrase_b": str(pb_path.resolve()),
                                "midi": item["_mid"], "layer": item["layer"],
                                "raw_rms_db": [round(r_a, 1), round(r_b, 1)],
                            })
                            ok_batch += 1
                    except Exception as exc:
                        print(f"  [Bank/{eng_name}] SKIP {item['name']}: {exc}", flush=True)
            print(f"  [Bank/{eng_name.upper()}] batch {bi+1}/{n_batches}: {ok_batch}/{len(chunk)} ok in {time.time()-bt0:.1f}s (total={len(completed)})", flush=True)
            _save_checkpoint()

    # Deterministic stratified Patch-Level Train/Val split:
    # LOCK all previously assigned splits (ZERO train->val leakage when resuming checkpoints!),
    # and stratify ONLY newly added patches across (role, category)!
    new_by_role: Dict[str, List[dict]] = collections.defaultdict(list)
    for item in completed:
        if item.get("split") not in ("train", "val"):
            new_by_role[item["role"]].append(item)
    rng_sp = random.Random(seed + 777)
    for r, lst in sorted(new_by_role.items()):
        rng_sp.shuffle(lst)
        n_val = max(1, int(round(len(lst) * val_frac))) if len(lst) >= 4 else 0
        for i, item in enumerate(lst):
            item["split"] = "val" if i < n_val else "train"

    real_stems = _index_real_stereo_stems()
    n_train = sum(1 for x in completed if x["split"] == "train")
    n_val = sum(1 for x in completed if x["split"] == "val")
    disk_mb = sum(p.stat().st_size for p in clips_dir.glob("*.flac")) / (1024 * 1024)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sr": SR,
        "bpm": BPM,
        "key": "C minor",
        "n_patches_total": len(completed),
        "n_patches_train": n_train,
        "n_patches_val": n_val,
        "disk_mb": round(disk_mb, 1),
        "by_engine": dict(collections.Counter(x["engine"] for x in completed)),
        "by_role": dict(collections.Counter(x["role"] for x in completed)),
        "patches": completed,
        "real_stereo_stems": real_stems,
        "unison_patches": old_unison,
        "n_unison_train": sum(1 for x in old_unison if x.get("split") == "train"),
        "n_unison_val": sum(1 for x in old_unison if x.get("split") == "val"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n=== STEM BANK COMPLETE in {time.time()-t_start:.1f}s ===\n"
        f"  Patches: {len(completed)} ({n_train} train / {n_val} unseen val) | Real Stereo Stems: {len(real_stems)}\n"
        f"  Engines: {manifest['by_engine']} | Roles: {manifest['by_role']}\n"
        f"  Disk: {disk_mb:.1f} MB FLAC | Manifest: {manifest_path}",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build True-Stereo Multi-Engine FLAC Stem Bank")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_BANK_DIR)
    ap.add_argument("--host", type=str, default="http://127.0.0.1:8767")
    ap.add_argument("--n-surge", type=int, default=320)
    ap.add_argument("--n-keyscape", type=int, default=150)
    ap.add_argument("--n-trilian", type=int, default=75)
    ap.add_argument("--n-sfz", type=int, default=20)
    ap.add_argument("--n-tal", type=int, default=60)
    ap.add_argument("--n-dexed", type=int, default=60)
    ap.add_argument("--no-kontakt", action="store_true")
    args = ap.parse_args()
    build_bank(
        out_dir=args.out_dir,
        host_url=args.host,
        n_surge=args.n_surge,
        n_keyscape=args.n_keyscape,
        n_trilian=args.n_trilian,
        n_sfz=args.n_sfz,
        n_tal=args.n_tal,
        n_dexed=args.n_dexed,
        include_kontakt=(not args.no_kontakt),
    )
