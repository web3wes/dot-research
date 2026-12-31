#!/usr/bin/env python3
"""Render 4-Regime Cross-Engine Exact-Unison Shared-MIDI Clips (`build_unison_clips.py`).

Expands the exact-unison bank (`65 -> ~230` clips across ALL 6 engines: Surge XT, Keyscape,
Trilian, TAL-NoiseMaker, Dexed DX7, and VSCO2-CE SFZ) across FOUR distinct real-world
same-millisecond musical collision regimes (preserving exact patch-level Train/Val splits!):

  1. `funk_riff`   : Syncopated 8th/16th funk/neo-soul riff + inner dyads (backward-compatible with existing 65 clips!)
  2. `pad_chord`   : Lush sustained 5-voice extended chord stack (`Cm9 -> Abmaj9 -> Fm9 -> Gm11` vs `Bb9sus4 -> Cm11 -> Abmaj7 -> Gm7b13`)
  3. `pluck_chime` : Exact-same-millisecond staccato 16th/8th pluck + metallic chime/bell collision (directly fixes pluck vs. chime bleed!)
  4. `bass_oct`    : Exact-same-beat unison & octave-doubled basslines (`C1/C2` + `C2/C3`, Trilian + Surge + TAL + Dexed + Keyscape!)

Every shared MIDI file is persisted to `models/general_separator_bank/midis/unison_<regime>.mid`
for Phase 2 Joint MIDI Head training.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_synth_bank as bsb  # noqa: E402

SR = bsb.SR
BEAT_S = bsb.BEAT_S
BANK_DIR = bsb.DEFAULT_BANK_DIR


def _build_funk_riff_midi(out_path: Path) -> None:
    """Regime 1 (`funk_riff`): Syncopated funk/neo-soul riff + inner chord stabs (C minor @ 112 BPM)."""
    notes: List[Tuple[float, float, int, int]] = []
    ccs: List[Tuple[float, int, int]] = []

    pattern_a = [
        (0.0, 0.35, [60, 67], 108), (0.5, 0.25, [63], 92), (0.75, 0.45, [67, 70], 112),
        (1.5, 0.30, [65], 96), (2.0, 0.45, [63, 72], 104), (2.75, 0.30, [62], 88), (3.0, 0.65, [60, 67, 70], 114),
        (4.0, 0.35, [56, 63], 104), (4.5, 0.25, [60], 90), (4.75, 0.45, [63, 67], 110),
        (5.5, 0.30, [65], 96), (6.0, 0.50, [67, 70], 106), (6.75, 0.25, [63], 88), (7.0, 0.65, [60, 67], 112),
        (8.0, 0.35, [53, 60], 106), (8.5, 0.25, [63], 92), (8.75, 0.45, [65, 68], 112),
        (9.5, 0.30, [67], 94), (10.0, 0.45, [68, 72], 108), (10.75, 0.30, [67], 90), (11.0, 0.65, [63, 67], 110),
        (12.0, 0.35, [55, 62], 108), (12.5, 0.25, [65], 94), (12.75, 0.45, [67, 70], 114), (13.5, 0.55, [62, 67, 74], 102),
    ]
    for b_st, b_dur, pitches, vel in pattern_a:
        st, en = b_st * BEAT_S, min(7.85, (b_st + b_dur) * BEAT_S)
        for p in pitches:
            notes.append((st, en, p, vel))

    pattern_b = [
        (0.0, 0.85, [62, 67, 70], 100), (1.0, 0.40, [72], 110), (1.5, 0.40, [70], 98),
        (2.0, 0.90, [63, 67, 72], 106), (3.25, 0.45, [75], 112), (4.0, 0.85, [60, 63, 68], 102),
        (5.0, 0.35, [70], 96), (5.5, 0.60, [67, 74], 108), (6.5, 0.80, [63, 67, 72], 104),
        (7.5, 0.35, [70], 92), (8.0, 0.85, [58, 65, 68], 104), (9.0, 0.45, [72], 112),
        (9.75, 0.65, [68, 75], 106), (10.75, 0.45, [74], 100), (11.5, 0.95, [62, 67, 70, 74], 110),
        (12.75, 0.50, [72], 104), (13.5, 0.70, [60, 67, 72], 108),
    ]
    for b_st, b_dur, pitches, vel in pattern_b:
        st = 9.0 + b_st * BEAT_S
        en = min(16.85, st + b_dur * BEAT_S)
        for p in pitches:
            notes.append((st, en, p, vel))

    for step in range(32):
        ph = step / 31.0
        ccs.append((step * 0.24, 74, int(round(56 + 42 * math.sin(math.pi * ph)))))
        ccs.append((9.0 + step * 0.24, 74, int(round(62 + 40 * math.cos(math.pi * ph)))))
    bsb._notes_to_midi_file(notes, out_path, ccs, [])


def _build_pad_chord_midi(out_path: Path) -> None:
    """Regime 2 (`pad_chord`): Lush sustained 5-voice extended chord stacks (exact unison pads + Rhodes + strings!)."""
    notes: List[Tuple[float, float, int, int]] = []
    ccs: List[Tuple[float, int, int]] = []

    # Phrase A [0..8s]: Cm9 -> Abmaj9 -> Fm9 -> Gm11 (dense sustained unison block chords)
    prog_a = [
        (0.0, 3.85, [48, 55, 58, 62, 63]),
        (4.0, 3.85, [44, 51, 55, 58, 60]),
        (8.0, 3.85, [41, 48, 51, 55, 56]),
        (12.0, 2.85, [43, 50, 53, 58, 62]),
    ]
    for b0, bd, ch in prog_a:
        st, en = b0 * BEAT_S, min(7.85, (b0 + bd) * BEAT_S)
        for j, p in enumerate(ch):
            notes.append((st + j * 0.012, en, p, 92))

    # Phrase B [9..17s]: Higher inversion Bb9sus4 -> Cm11 -> Abmaj7 -> G7#9#5 (different octave + wide filter sweep!)
    prog_b = [
        (0.0, 3.4, [58, 65, 68, 72, 74]),
        (3.5, 3.9, [60, 67, 70, 74, 75]),
        (7.5, 3.9, [56, 63, 67, 72, 75]),
        (11.5, 3.3, [55, 59, 65, 70, 75]),
    ]
    for b0, bd, ch in prog_b:
        st = 9.0 + b0 * BEAT_S
        en = min(16.85, st + bd * BEAT_S)
        for j, p in enumerate(ch):
            notes.append((st + j * 0.012, en, p, 96))

    # Phrase A warm filter swell (40 -> 108), Phrase B bright-to-dark sweep (116 -> 44)
    for step in range(32):
        ph = step / 31.0
        ccs.append((step * 0.24, 74, int(round(40 + 68 * math.sin(math.pi * ph)))))
        ccs.append((9.0 + step * 0.24, 74, int(round(116 - 72 * ph))))
    bsb._notes_to_midi_file(notes, out_path, ccs, [])


def _build_pluck_chime_midi(out_path: Path) -> None:
    """Regime 3 (`pluck_chime`): Crisp exact-same-millisecond staccato pluck & metallic chime/bell pulse!"""
    notes: List[Tuple[float, float, int, int]] = []
    ccs: List[Tuple[float, int, int]] = []

    # Phrase A [0..8s]: Crisp staccato 8th/16th melodic-percussive arpeggio (C4-G5, Rose Quartz outro/riff overlap!)
    pat_a = [
        (0.0, 0.22, [60, 72]), (0.5, 0.18, [67]), (0.75, 0.22, [70]), (1.25, 0.20, [74]),
        (1.5, 0.24, [75]), (2.0, 0.22, [72, 79]), (2.5, 0.18, [70]), (3.0, 0.28, [67, 75]),
        (3.5, 0.20, [63]), (4.0, 0.22, [68, 80]), (4.5, 0.18, [72]), (4.75, 0.22, [75]),
        (5.5, 0.22, [79]), (6.0, 0.24, [75, 82]), (6.75, 0.20, [72]), (7.25, 0.26, [68, 75]),
        (8.0, 0.22, [65, 77]), (8.5, 0.18, [72]), (9.0, 0.22, [75, 80]), (9.5, 0.20, [77]),
        (10.0, 0.24, [79, 84]), (10.75, 0.18, [75]), (11.25, 0.24, [72]), (12.0, 0.22, [67, 79]),
        (12.5, 0.20, [74]), (13.0, 0.22, [75, 82]), (13.5, 0.24, [79]), (14.0, 0.30, [72, 84]),
    ]
    for b_st, b_dur, pitches in pat_a:
        st, en = b_st * BEAT_S, min(7.85, (b_st + b_dur) * BEAT_S)
        for p in pitches:
            notes.append((st, en, p, 106))

    # Phrase B [9..17s]: High-register bell/chime syncopated hits (G4-C6) with longer shimmer tails
    pat_b = [
        (0.0, 0.45, [72, 79]), (0.75, 0.35, [75]), (1.5, 0.45, [82]), (2.25, 0.35, [79]),
        (3.0, 0.55, [74, 84]), (4.0, 0.45, [75, 80]), (5.0, 0.35, [79]), (5.75, 0.45, [84]),
        (6.5, 0.50, [82, 87]), (7.5, 0.35, [79]), (8.0, 0.45, [77, 84]), (9.0, 0.40, [80]),
        (9.75, 0.45, [84, 89]), (10.75, 0.35, [82]), (11.5, 0.50, [79, 86]), (12.5, 0.45, [84]),
        (13.25, 0.55, [79, 91]),
    ]
    for b_st, b_dur, pitches in pat_b:
        st = 9.0 + b_st * BEAT_S
        en = min(16.85, st + b_dur * BEAT_S)
        for p in pitches:
            notes.append((st, en, p, 102))

    for step in range(32):
        ph = step / 31.0
        ccs.append((step * 0.24, 74, int(round(78 + 38 * math.sin(2.0 * math.pi * ph)))))
        ccs.append((9.0 + step * 0.24, 74, int(round(88 + 32 * math.cos(math.pi * ph)))))
    bsb._notes_to_midi_file(notes, out_path, ccs, [])


def _build_bass_oct_midi(out_path: Path) -> None:
    """Regime 4 (`bass_oct`): Exact-same-beat unison & octave-doubled neo-soul/synth-funk basslines!"""
    notes: List[Tuple[float, float, int, int]] = []
    ccs: List[Tuple[float, int, int]] = []

    # Phrase A [0..8s]: Syncopated C minor bassline (`C2-Ab1-F1-G1` with octave pops)
    pat_a = [
        (0.0, 0.85, 36), (1.0, 0.35, 43), (1.5, 0.65, 48), (2.5, 0.75, 36), (3.5, 0.30, 34),
        (4.0, 0.85, 32), (5.0, 0.35, 39), (5.5, 0.65, 44), (6.5, 0.75, 32), (7.5, 0.30, 31),
        (8.0, 0.85, 29), (9.0, 0.35, 36), (9.5, 0.65, 41), (10.5, 0.75, 29), (11.5, 0.30, 31),
        (12.0, 0.80, 31), (13.0, 0.40, 38), (13.5, 0.80, 43),
    ]
    for b_st, b_dur, p in pat_a:
        notes.append((b_st * BEAT_S, min(7.85, (b_st + b_dur) * BEAT_S), p, 110))

    # Phrase B [9..17s]: Upper-octave / walking neo-soul groove (`Bb1-C2-Ab1-G1`)
    pat_b = [
        (0.0, 1.05, 34), (1.25, 0.40, 41), (1.75, 0.70, 46), (2.75, 0.60, 48),
        (3.5, 1.05, 36), (4.75, 0.40, 43), (5.5, 0.75, 48), (6.5, 0.65, 46),
        (7.5, 1.05, 32), (8.75, 0.40, 39), (9.5, 0.75, 44), (10.5, 0.65, 43),
        (11.5, 0.90, 31), (12.5, 0.45, 38), (13.25, 0.85, 43),
    ]
    for b_st, b_dur, p in pat_b:
        st = 9.0 + b_st * BEAT_S
        notes.append((st, min(16.85, st + b_dur * BEAT_S), p, 108))

    for step in range(32):
        ph = step / 31.0
        ccs.append((step * 0.24, 74, int(round(52 + 44 * math.sin(math.pi * ph)))))
        ccs.append((9.0 + step * 0.24, 74, int(round(68 + 38 * math.cos(math.pi * ph)))))
    bsb._notes_to_midi_file(notes, out_path, ccs, [])


def _build_stepped_arp_midi(out_path: Path) -> None:
    """Regime 5 (`stepped_arp`): Crisp 16th-note single-note melodic arpeggio in the EXACT key/register of `pad_chord`!

    Rendered on the EXACT SAME VST patches as `pad_chord` so Phase-2.3 learns real studio-physics
    Same-Patch `[Sustained Pad + Stepped 16th-Note Melodic Arp]` separation with exact ground-truth MIDI for BOTH!
    """
    notes: List[Tuple[float, float, int, int]] = []
    ccs: List[Tuple[float, int, int]] = []

    # Phrase A [0..8s]: Driving 16th-note up-down melodic arp matching `pad_chord` (`Cm9 -> Abmaj9 -> Fm9 -> Gm11`)
    # Exact same mid register (F3..D5, MIDI 53..74) so spectral centroids overlap completely!
    bars_a = [
        (0.0, 16, [60, 63, 67, 70, 74, 70, 67, 63, 60, 67, 63, 70, 74, 72, 70, 67]),   # Cm9
        (4.0, 16, [56, 60, 63, 67, 70, 67, 63, 60, 56, 63, 60, 67, 70, 68, 67, 63]),   # Abmaj9
        (8.0, 16, [53, 56, 60, 63, 67, 63, 60, 56, 53, 60, 56, 63, 67, 65, 63, 60]),   # Fm9
        (12.0, 12, [55, 58, 62, 65, 70, 65, 62, 58, 55, 62, 65, 70]),                  # Gm11
    ]
    for b_base, n_steps, seq in bars_a:
        for si in range(n_steps):
            st = (b_base + si * 0.25) * BEAT_S
            en = min(7.85, st + 0.13 * BEAT_S)  # ~70 ms crisp staccato 16th-note gate!
            vel = 112 if (si % 4 == 0) else (98 if (si % 2 == 0) else 86)
            notes.append((st, en, int(seq[si % len(seq)]), vel))

    # Phrase B [9..17s]: Alternating/syncopated 16th-note arp matching `pad_chord` B (`Bb9sus4 -> Cm11 -> Abmaj7 -> G7#9#5`)
    bars_b = [
        (0.0, 14, [58, 65, 68, 72, 74, 72, 68, 65, 60, 65, 70, 74, 72, 68]),           # Bb9sus4
        (3.5, 16, [60, 67, 70, 74, 75, 74, 70, 67, 63, 67, 72, 75, 74, 70, 67, 63]),   # Cm11
        (7.5, 16, [56, 63, 67, 72, 75, 72, 67, 63, 60, 63, 68, 72, 75, 72, 67, 63]),   # Abmaj7
        (11.5, 13, [55, 59, 65, 70, 75, 70, 65, 59, 62, 67, 70, 74, 75]),              # G7#9#5
    ]
    for b_base, n_steps, seq in bars_b:
        for si in range(n_steps):
            st = 9.0 + (b_base + si * 0.25) * BEAT_S
            en = min(16.85, st + 0.125 * BEAT_S)
            vel = 110 if (si % 4 == 0) else (96 if (si % 2 == 0) else 84)
            notes.append((st, en, int(seq[si % len(seq)]), vel))

    for step in range(32):
        ph = step / 31.0
        ccs.append((step * 0.24, 74, int(round(62 + 34 * math.sin(math.pi * ph)))))
        ccs.append((9.0 + step * 0.24, 74, int(round(76 - 28 * ph))))
    bsb._notes_to_midi_file(notes, out_path, ccs, [])


REGIME_BUILDERS = {
    "funk_riff": _build_funk_riff_midi,
    "pad_chord": _build_pad_chord_midi,
    "pluck_chime": _build_pluck_chime_midi,
    "bass_oct": _build_bass_oct_midi,
    "stepped_arp": _build_stepped_arp_midi,
}


def _select_regime_patches(
    all_patches: List[dict],
    layer_by_id: Dict[str, dict],
    regime: str,
    n_train: int,
    n_val: int,
    seed: int,
) -> List[dict]:
    """Stratified selection across ALL available engines for a unison regime while preserving splits!"""
    rng = random.Random(seed)
    if regime == "funk_riff":
        ok_roles = {"pluck_riff", "keys_comp", "pad_chords", "brass_stabs", "melodic_lead", "high_chime"}
    elif regime == "pad_chord":
        ok_roles = {"pad_chords", "keys_comp", "brass_stabs"}
    elif regime == "stepped_arp":
        ok_roles = {"pad_chords", "keys_comp", "brass_stabs"}
    elif regime == "pluck_chime":
        ok_roles = {"pluck_riff", "high_chime", "keys_comp", "melodic_lead"}
    else:  # bass_oct
        ok_roles = {"bass_groove", "keys_comp"}

    def _pick_split(split_name: str, target_n: int) -> List[dict]:
        by_eng: Dict[str, List[dict]] = collections.defaultdict(list)
        for p in all_patches:
            if p.get("split") != split_name or p.get("role") not in ok_roles:
                continue
            lyr = p.get("layer") or layer_by_id.get(p["id"])
            if not lyr:
                continue
            # For bass_oct, only include keys_comp if it's keyscape key-bass / low keys, or bass_groove
            if regime == "bass_oct" and p.get("role") != "bass_groove" and "bass" not in p.get("name", "").lower():
                continue
            rec = dict(p)
            rec["layer"] = dict(lyr)
            by_eng[p["engine"]].append(rec)
        # Prioritize engine diversity (keyscape, dexed, tal, trilian, sfz, surge)
        eng_order = ["keyscape", "dexed", "tal", "trilian", "sfz", "kontakt", "surge"]
        for e in eng_order:
            rng.shuffle(by_eng[e])
        picked: List[dict] = []
        ci = 0
        while len(picked) < target_n and any(by_eng[e] for e in eng_order):
            e = eng_order[ci % len(eng_order)]
            if by_eng[e]:
                picked.append(by_eng[e].pop())
            ci += 1
        return picked

    return _pick_split("train", n_train) + _pick_split("val", n_val)


def build_unison_clips(
    host_url: str = "http://127.0.0.1:8767",
    targets: Dict[str, Tuple[int, int]] | None = None,
) -> dict:
    t0 = time.time()
    manifest_path = BANK_DIR / "bank_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = json.loads(bsb.CATALOG_META.read_text(encoding="utf-8"))
    layer_by_id = {str(e["id"]): dict(e["layer"]) for e in meta["patches"]}

    clips_dir = BANK_DIR / "unison_clips"
    midis_dir = BANK_DIR / "midis"
    clips_dir.mkdir(parents=True, exist_ok=True)
    midis_dir.mkdir(parents=True, exist_ok=True)

    # Default 5-regime expansion: includes `stepped_arp` on the EXACT SAME patches as `pad_chord`!
    if targets is None:
        targets = {
            "funk_riff": (80, 14),     # keeps all 65 existing + adds ~29 Keyscape/TAL/Dexed!
            "pad_chord": (64, 14),     # lush 5-voice chord stack unisons (expanded for same-patch Pad+Arp!)
            "stepped_arp": (64, 14),   # crisp 16th-note melodic arpeggio on the EXACT SAME patches as pad_chord!
            "pluck_chime": (44, 10),   # exact pluck-vs-chime collision unisons!
            "bass_oct": (34, 8),       # exact Trilian/Surge/TAL/Dexed bass unisons!
        }

    # Build & persist all 5 shared unison MIDI files
    midi_paths: Dict[str, Path] = {}
    for reg, fn in REGIME_BUILDERS.items():
        mp = midis_dir / f"unison_{reg}.mid"
        fn(mp)
        midi_paths[reg] = mp

    # Index existing valid unison clips (tag legacy ones cleanly as "funk_riff")
    existing: Dict[Tuple[str, str], dict] = {}
    for u in manifest.get("unison_patches", []):
        reg = str(u.get("unison_regime", "funk_riff"))
        if Path(u["unison_a"]).is_file() and Path(u["unison_b"]).is_file():
            u_clean = dict(u)
            u_clean["unison_regime"] = reg
            u_clean.setdefault("midi", str(midi_paths[reg].resolve()))
            existing[(reg, u_clean["id"])] = u_clean

    completed: List[dict] = list(existing.values())
    done_keys = set(existing.keys())

    # Collect todo jobs across all regimes (ensuring `stepped_arp` matches EVERY `pad_chord` patch 1-to-1!)
    todo_sfz: List[dict] = []
    todo_pedal: List[dict] = []
    todo_rust: List[dict] = []
    patch_by_id = {p["id"]: p for p in manifest["patches"]}
    pad_chord_ids_all: List[str] = [pid for (r, pid) in existing.keys() if r == "pad_chord"]

    for ri, (reg, (n_tr, n_vl)) in enumerate(targets.items()):
        # Count already-done for this regime so we only add what's needed
        cur_tr = sum(1 for (r, _), u in existing.items() if r == reg and u.get("split") == "train")
        cur_vl = sum(1 for (r, _), u in existing.items() if r == reg and u.get("split") == "val")
        if reg == "stepped_arp":
            # Force 1-to-1 exact patch pairing with ALL `pad_chord` patches FIRST!
            picks = []
            seen_p = set()
            for pid in pad_chord_ids_all:
                if pid in patch_by_id and pid not in seen_p:
                    p0 = dict(patch_by_id[pid])
                    lyr = p0.get("layer") or layer_by_id.get(pid)
                    if lyr:
                        p0["layer"] = dict(lyr)
                        picks.append(p0)
                        seen_p.add(pid)
            for p_extra in _select_regime_patches(manifest["patches"], layer_by_id, "pad_chord", n_tr, n_vl, seed=2026 + 97):
                if p_extra["id"] not in seen_p:
                    picks.append(p_extra)
                    seen_p.add(p_extra["id"])
        else:
            picks = _select_regime_patches(manifest["patches"], layer_by_id, reg, n_tr, n_vl, seed=2026 + ri * 97)
        added_tr, added_vl = 0, 0
        for p in picks:
            key = (reg, p["id"])
            if key in done_keys:
                continue
            if p["split"] == "train" and (cur_tr + added_tr) >= n_tr:
                continue
            if p["split"] == "val" and (cur_vl + added_vl) >= n_vl:
                continue
            if reg == "pad_chord":
                pad_chord_ids_all.append(p["id"])
            rec = dict(p)
            rec["unison_regime"] = reg
            rec["_mid"] = str(midi_paths[reg].resolve())
            done_keys.add(key)
            if p["split"] == "train":
                added_tr += 1
            else:
                added_vl += 1
            if p["engine"] == "sfz":
                todo_sfz.append(rec)
            elif p["engine"] in ("tal", "dexed"):
                todo_pedal.append(rec)
            else:
                todo_rust.append(rec)

    print(
        f"=== 4-REGIME UNISON EXPANSION: {len(completed)} cached + "
        f"{len(todo_sfz)} SFZ + {len(todo_pedal)} TAL/Dexed + {len(todo_rust)} Rust VST3 to render ===",
        flush=True,
    )

    def _clip_paths(reg: str, pid: str) -> Tuple[Path, Path]:
        if reg == "funk_riff":
            return clips_dir / f"{pid}__UA.flac", clips_dir / f"{pid}__UB.flac"
        return clips_dir / f"{pid}__{reg}_UA.flac", clips_dir / f"{pid}__{reg}_UB.flac"

    def _save_manifest() -> None:
        manifest["unison_patches"] = completed
        manifest["n_unison_train"] = sum(1 for x in completed if x["split"] == "train")
        manifest["n_unison_val"] = sum(1 for x in completed if x["split"] == "val")
        manifest["unison_by_regime"] = dict(collections.Counter(x["unison_regime"] for x in completed))
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 1. SFZ unison clips
    if todo_sfz:
        sys.path.insert(0, str(bsb.AGENT_DIR))
        import sfz_melodic_engine as sme
        for item in todo_sfz:
            sfz_rel = str(item["layer"].get("sfz") or item["layer"].get("patch") or "")
            sfz_p = (bsb.WORKSPACE / sfz_rel) if not Path(sfz_rel).is_absolute() else Path(sfz_rel)
            if not sfz_p.is_file():
                continue
            try:
                y_full = sme.render_sfz_midi(sfz_p, Path(item["_mid"]), int(18.0 * SR), sr=SR)
                pa, pb = _clip_paths(item["unison_regime"], item["id"])
                oka, _ = bsb._save_normalized_flac(y_full[: int(8.0 * SR)], pa)
                okb, _ = bsb._save_normalized_flac(y_full[int(9.0 * SR) : int(17.0 * SR)], pb)
                if oka and okb:
                    completed.append({
                        "id": item["id"], "name": item["name"], "engine": "sfz",
                        "role": item["role"], "category": item["category"], "split": item["split"],
                        "unison_regime": item["unison_regime"], "midi": item["_mid"],
                        "unison_a": str(pa.resolve()), "unison_b": str(pb.resolve()),
                    })
            except Exception as exc:
                print(f"  [Unison/SFZ] SKIP {item['name']}: {exc}", flush=True)
        _save_manifest()

    # 2. TAL-NoiseMaker & Dexed unison clips (single-instance pedalboard — super fast!)
    if todo_pedal:
        sys.path.insert(0, str(bsb.AGENT_DIR))
        import vst_host
        import sound_search
        by_p: Dict[str, List[dict]] = collections.defaultdict(list)
        for item in todo_pedal:
            by_p[item["engine"]].append(item)
        # Pre-parse the 4 shared MIDI files once!
        msgs_by_reg = {
            reg: vst_host.events_to_pedalboard_messages(vst_host.parse_midi_events(mp), transpose_st=0, preroll_s=0.15, duration_s=18.0)
            for reg, mp in midi_paths.items()
        }
        s0 = int(round(0.15 * SR))
        for eng_name, vst_name in (("tal", "TAL-NoiseMaker.vst3"), ("dexed", "Dexed.vst3")):
            items_p = by_p.get(eng_name, [])
            if not items_p:
                continue
            vp = vst_host.find_vst3([vst_name])
            if vp is None:
                continue
            pt0 = time.time()
            plugin = vst_host.load_vst3_plugin(vp)
            ok_p = 0
            for item in items_p:
                try:
                    lyr = item["layer"]
                    if eng_name == "tal":
                        sound_search.apply_tal_preset(plugin, vst_host.resolve_tal_preset(lyr["preset"]))
                    else:
                        bsb.apply_dx7_syx_compat(plugin, vst_host.resolve_dexed_syx(lyr["syx"]), int(lyr.get("voice", 0)))
                    y_raw = plugin(msgs_by_reg[item["unison_regime"]], duration=18.3, sample_rate=SR, num_channels=2, reset=True, buffer_size=512)
                    y_full = y_raw.T[s0 : s0 + int(18.0 * SR)].astype(np.float32)
                    if len(y_full) < int(17.0 * SR):
                        continue
                    pa, pb = _clip_paths(item["unison_regime"], item["id"])
                    oka, _ = bsb._save_normalized_flac(y_full[: int(8.0 * SR)], pa)
                    okb, _ = bsb._save_normalized_flac(y_full[int(9.0 * SR) : int(17.0 * SR)], pb)
                    if oka and okb:
                        completed.append({
                            "id": item["id"], "name": item["name"], "engine": eng_name,
                            "role": item["role"], "category": item["category"], "split": item["split"],
                            "unison_regime": item["unison_regime"], "midi": item["_mid"],
                            "unison_a": str(pa.resolve()), "unison_b": str(pb.resolve()),
                        })
                        ok_p += 1
                except Exception as exc:
                    print(f"  [Unison/{eng_name.upper()}] SKIP {item['name']}: {exc}", flush=True)
            print(f"  [Unison/{eng_name.upper()}] {ok_p}/{len(items_p)} ok in {time.time()-pt0:.1f}s (total={len(completed)})", flush=True)
            _save_manifest()

    # 3. Rust VST3 unison clips (Surge bs=16, Keyscape/Trilian bs=4, Kontakt bs=1)
    if todo_rust:
        by_eng: Dict[str, List[dict]] = collections.defaultdict(list)
        for item in todo_rust:
            by_eng[item["engine"]].append(item)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bs_map = {"surge": 16, "keyscape": 4, "trilian": 4, "kontakt": 1}
            for eng_name in ("surge", "keyscape", "trilian", "kontakt"):
                items_e = by_eng.get(eng_name, [])
                if not items_e:
                    continue
                bs = bs_map.get(eng_name, 4)
                n_b = math.ceil(len(items_e) / bs)
                for bi in range(n_b):
                    bt0 = time.time()
                    chunk = items_e[bi * bs : (bi + 1) * bs]
                    handoff_d = tdp / f"h_{eng_name}_{bi}"
                    out_d = tdp / f"o_{eng_name}_{bi}"
                    handoff_d.mkdir(exist_ok=True)
                    out_d.mkdir(exist_ok=True)
                    tracks_cfg, m_tracks = [], []
                    for j, item in enumerate(chunk):
                        tk = f"u_{bi:02d}_{j:02d}"
                        lyr = dict(item["layer"])
                        lyr.setdefault("gain", 1.0)
                        lyr.setdefault("pb_range", 2.0)
                        tracks_cfg.append({
                            "key": tk, "midi": item["_mid"], "width": 1.0,
                            "layers": [lyr],
                            "post_fx": {"hpf_hz": 25.0, "lpf_hz": 19500.0, "room_wet": 0.0, "mono_out": False},
                        })
                        m_tracks.append({"key": tk})
                        item["_tk"] = tk
                    slug = f"gen_unison_{eng_name}_{bi:02d}"
                    rec_p = tdp / f"rec_{eng_name}_{bi}.json"
                    rec_p.write_text(json.dumps({"song_slug": slug, "tracks": tracks_cfg}, indent=2), encoding="utf-8")
                    (out_d / "render_manifest.json").write_text(json.dumps({"duration_s": 18.0, "bpm": bsb.BPM, "tracks": m_tracks}), encoding="utf-8")
                    try:
                        bsb._http_post_json(
                            f"{host_url}/api/native/load_song",
                            {"slug": slug, "sync": True, "force": True, "handoff_dir": str(handoff_d.resolve()), "out_dir": str(out_d.resolve()), "recipe_path": str(rec_p.resolve())},
                            timeout=240.0,
                        )
                    except Exception as exc:
                        print(f"  [Unison/{eng_name}] batch {bi+1}/{n_b} load failed: {exc}", flush=True)
                        continue
                    ok_b = 0
                    for item in chunk:
                        wav_tmp = tdp / f"{item['_tk']}.wav"
                        try:
                            bsb._http_post_json(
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
                            pa, pb = _clip_paths(item["unison_regime"], item["id"])
                            oka, _ = bsb._save_normalized_flac(y_full[: int(8.0 * SR)], pa)
                            okb, _ = bsb._save_normalized_flac(y_full[int(9.0 * SR) : int(17.0 * SR)], pb)
                            if oka and okb:
                                completed.append({
                                    "id": item["id"], "name": item["name"], "engine": eng_name,
                                    "role": item["role"], "category": item["category"], "split": item["split"],
                                    "unison_regime": item["unison_regime"], "midi": item["_mid"],
                                    "unison_a": str(pa.resolve()), "unison_b": str(pb.resolve()),
                                })
                                ok_b += 1
                        except Exception as exc:
                            print(f"  [Unison/{eng_name}] SKIP {item['name']}: {exc}", flush=True)
                    print(f"  [Unison/{eng_name.upper()}] batch {bi+1}/{n_b}: {ok_b}/{len(chunk)} ok in {time.time()-bt0:.1f}s (total={len(completed)})", flush=True)
                    _save_manifest()

    _save_manifest()
    disk_mb = sum(p.stat().st_size for p in clips_dir.glob("*.flac")) / (1024 * 1024)
    print(
        f"=== 4-REGIME UNISON BANK DONE in {time.time()-t0:.1f}s: {len(completed)} clips "
        f"({manifest['n_unison_train']} train / {manifest['n_unison_val']} val, {disk_mb:.1f} MB FLAC) ===\n"
        f"  By regime: {manifest['unison_by_regime']}\n"
        f"  By engine: {dict(collections.Counter(x['engine'] for x in completed))}",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build 4-Regime Exact-Unison FLAC Bank")
    ap.add_argument("--host", type=str, default="http://127.0.0.1:8767")
    args = ap.parse_args()
    build_unison_clips(host_url=args.host)
