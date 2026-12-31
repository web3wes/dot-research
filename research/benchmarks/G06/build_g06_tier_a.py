#!/usr/bin/env python3
"""Deterministic `G06` Tier A Controlled Multi-Track & `M9` Probe Builder (`R71-Branch-G`).

Authority:
  - benchmarks/G06/G06_CONTRACT.md v1.2 §6 (`cd8b638b...`)
  - DIRECTOR_LOG.md Entry 084 (`D-E084-4`)

Governance:
  - `100%` self-contained parametric synthesis (`0` bank cost), reusing untouched SHA-verified
    `build_g02_tier_a.py`, `build_g03_tier_a.py`, `build_g04_tier_a.py`, `build_g05_tier_a.py`.
  - Native `48,000 Hz`, `float64` (`<f8`), stereo `(N, 2)` `.npy` arrays.
  - `77` excerpts per split (`65` inherited `G05` + `12` new `M9_01..12`; `31` `is_control=True`;
    `TA10` macro excludes `M4_DIAG` across `{M1..M9, R0}`) + optional `dev`-only `72`-excerpt sweep.
  - Enforces `0` `audio_sha256` overlap against `--exclude-manifest` / `--exclude-shas-json`
    (`546` prior `G02-G05` `Tier A` hashes + `G01` `Tier A` public hashes).
  - DO NOT run live emission/sealing prior to Entry 085 Director authorization (`NO AUTO-SEAL`).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

BRANCH_ROOT = Path(__file__).resolve().parents[2]
G05_TA_PATH = BRANCH_ROOT / "benchmarks" / "G05" / "build_g05_tier_a.py"
G05_TA_EXPECTED_SHA = "7f1b5d2966580e4ebf8f80a76915902e49ee4ae58b7ba6dbe8bdc8d331a97f77"
G02_TA_PATH = BRANCH_ROOT / "benchmarks" / "G02" / "build_g02_tier_a.py"
G02_TA_EXPECTED_SHA = "31678d92276d25a28ea0b89c938d7cc2d69379e70ad6354a48c957f292f8a1be"
G03_TA_PATH = BRANCH_ROOT / "benchmarks" / "G03" / "build_g03_tier_a.py"
G03_TA_EXPECTED_SHA = "7d86508b395ff02db20a2c4763dc6a58f9c6208341fbe0853b1e83cb1520cc16"
G04_TA_PATH = BRANCH_ROOT / "benchmarks" / "G04" / "build_g04_tier_a.py"
G04_TA_EXPECTED_SHA = "0804fdf8f3404abaa1a2b0fcedb439a5a26e1b4d8c7758a430236365998e33ec"

M9_CONTROL_PREFIXES_8: Set[str] = {
    "M9_01", "M9_02", "M9_03", "M9_04", "M9_05", "M9_06", "M9_10", "M9_12",
}
REQUIRED_CONTROL_PREFIXES_31: Set[str] = {
    "M1_08", "M2_04", "M3_02", "M3_05", "M5_01", "M5_02",
    "M6_07", "M6_08", "M7_06", "M7_08", "M7_09", "M7_10",
    "R0_01", "R0_02", "R0_03", "R0_04", "R0_05", "R0_06",
    "M8_05", "M8_06", "M8_07", "M8_08", "M8_09",
} | M9_CONTROL_PREFIXES_8

RESERVED_DEV_SEEDS: Set[int] = {
    20260201, 20260202, 20260301, 20260302,
    20260401, 20260402, 20260501, 20260502,
    20260601, 20260602,
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_mod(name: str, p: Path, exp_sha: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    got = sha256_file(p)
    assert got == exp_sha, f"SHA drift on {p}: {got} != {exp_sha}"
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _m8_06_shift_from_seed(seed: int) -> int:
    rng = np.random.default_rng(seed + 1508)
    shifts = [int(rng.choice([-3, -2, -1, 0, 1, 2, 3, 4])) for _ in range(9)]
    return int(np.clip(shifts[5], -3, 2))


def _synth_amfm_tone(
    pitch: int,
    hold_s: float,
    sr: int,
    mod_hz: float,
    am_depth: float,
    fm_cents: float,
    pan: float,
    target_dbfs: float,
    fs_ref: float,
    n_harm: int = 8,
    roll: float = 1.25,
    rng: Optional[np.random.Generator] = None,
    atk_s: float = 0.008,
    rel_s: float = 0.045,
) -> np.ndarray:
    tot_s = hold_s + 0.30
    n = int(round(tot_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
    ph_mod = float(rng.uniform(0.0, 2.0 * math.pi)) if rng is not None else 0.0
    freq_inst = f0 * (2.0 ** ((fm_cents / 1200.0) * np.sin(2.0 * math.pi * mod_hz * t + ph_mod)))
    phase = 2.0 * math.pi * np.cumsum(freq_inst) / float(sr)
    mono = np.zeros(n, dtype=np.float64)
    for h in range(1, n_harm + 1):
        if h * f0 >= 0.48 * sr:
            break
        mono += (1.0 / (h ** roll)) * np.sin(h * phase)
    am = 1.0 + am_depth * np.sin(2.0 * math.pi * mod_hz * t + ph_mod)
    env = np.where(t < hold_s, 1.0 - np.exp(-t / max(atk_s, 1e-4)), np.exp(-(t - hold_s) / max(rel_s, 1e-4)))
    end_f = min(int(0.004 * sr), n // 4)
    if end_f > 1:
        env[-end_f:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, end_f)))
    mono *= am * env
    out = np.stack([mono, mono], axis=1)
    n_hold = max(64, min(n, int(round(hold_s * sr))))
    rms = math.sqrt(max(float(np.mean(mono[:n_hold] ** 2)), 1e-30))
    out *= (fs_ref * (10.0 ** (target_dbfs / 20.0))) / rms
    if pan != 0.0:
        ang = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * (math.pi / 4.0)
        out = np.stack([out[:, 0] * math.cos(ang) * math.sqrt(2.0), out[:, 1] * math.sin(ang) * math.sqrt(2.0)], axis=1)
    return out


def _synth_sub_a0_bass(
    pitch: int,
    hold_s: float,
    sr: int,
    target_dbfs: float,
    fs_ref: float,
    pan: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Clean full-bandwidth additive sub-bass (NO HPF stripping `20.6 Hz` `H1`!)."""
    tot_s = hold_s + 0.25
    n = int(round(tot_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
    # Shared waveform-preserving initial phase (`h * ph0`, parity with `synth_fm_bloom_note`)
    ph0 = float(rng.uniform(0.0, 2.0 * math.pi)) if rng is not None else 0.0
    mono = np.zeros(n, dtype=np.float64)
    for h in range(1, 9):
        mono += (1.0 / (h ** 1.15)) * np.sin(2.0 * math.pi * h * f0 * t + h * ph0)
    env = np.where(t < hold_s, 1.0 - np.exp(-t / 0.015), np.exp(-(t - hold_s) / 0.055))
    end_f = min(int(0.004 * sr), n // 4)
    if end_f > 1:
        env[-end_f:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, end_f)))
    mono *= env
    n_hold = max(64, min(n, int(round(hold_s * sr))))
    rms = math.sqrt(max(float(np.mean(mono[:n_hold] ** 2)), 1e-30))
    mono *= (fs_ref * (10.0 ** (target_dbfs / 20.0))) / rms
    ang = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * (math.pi / 4.0)
    return np.stack([mono * math.cos(ang) * math.sqrt(2.0), mono * math.sin(ang) * math.sqrt(2.0)], axis=1)


def build_m9_excerpts(
    g02: Any,
    g05: Any,
    split: str,
    seed: int,
    sh6: int,
) -> List[Tuple[Dict[str, Any], np.ndarray]]:
    """Build exact `12` single-factor `M9_01..12` probes (`G06_CONTRACT.md §6`)."""
    SR = int(g02.SR)
    g01 = g02.g01
    fs_ref = float(g01.FS_REF)
    rng = np.random.default_rng(seed + 1609)
    shifts = [int(rng.choice([-2, -1, 0, 1, 2, 3])) for _ in range(12)]
    out: List[Tuple[Dict[str, Any], np.ndarray]] = []

    def _fin(
        eid: str, axis_level: str, buf: np.ndarray, notes: List[Dict[str, Any]],
        tracks: List[Dict[str, Any]], proc: Dict[str, Any],
        *, is_control: bool, control_tag: Optional[str] = None,
    ) -> None:
        buf = g05._norm_peak(np.asarray(buf, dtype=np.float64), fs_ref=fs_ref, ceil_db=-1.5)
        out.append(({
            "excerpt_id": eid, "tier": "M9", "split": split, "enroll_bank": "none",
            "source_bank": "synthetic_g06", "sample_rate": SR, "num_frames": int(len(buf)),
            "duration_s": round(len(buf) / float(SR), 4),
            "dbfs_rms": round(g01.rms_dbfs(buf), 3), "dbfs_peak": round(g01.peak_dbfs(buf), 3),
            "axis_level": axis_level, "is_control": bool(is_control), "control_tag": control_tag,
            "is_gating": True, "mode": "continuous", "notes": notes, "tracks": tracks,
            "processing_graph": proc, "rest_windows_s": [],
        }, buf))

    # M9_01: CTRL — 4-track clean wide pan `[-0.65, -0.22, +0.22, +0.65]`, distinct physical timbres, dry, crisp -> k_hat == 4
    sh = shifts[0]
    buf = np.zeros((int(round(3.6 * SR)), 2), dtype=np.float64)
    notes: List[Dict[str, Any]] = []; nid = 0
    cfg4 = [
        (0, "sub_bass", -0.65, [(0.10, 0.55, 36 + sh), (0.95, 0.55, 41 + sh), (1.80, 0.55, 43 + sh), (2.55, 0.50, 38 + sh)]),
        (1, "mk80_ep", -0.22, [(0.25, 0.50, 52 + sh), (1.10, 0.50, 55 + sh), (1.95, 0.50, 57 + sh), (2.70, 0.45, 53 + sh)]),
        (2, "clavinet", +0.22, [(0.40, 0.35, 65 + sh), (1.25, 0.35, 69 + sh), (2.10, 0.35, 71 + sh), (2.82, 0.35, 67 + sh)]),
        (3, "odd_reed", +0.65, [(0.55, 0.45, 79 + sh), (1.40, 0.45, 81 + sh), (2.25, 0.45, 83 + sh), (2.92, 0.35, 79 + sh)]),
    ]
    for tid, fam, pan, seq in cfg4:
        for t0, h, p in seq:
            seg, _ = g02.synth_note(p, h, fam, rng, target_dbfs=-24.0, pan=pan, tail_pad_s=0.25)
            g02.place_add(buf, seg, t0)
            notes.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + h, 4), fam, tid, 0.0)); nid += 1
    _fin("M9_01_ctrl_clean_4trk_wide", "ctrl_4trk_wide_dry", buf, notes,
         [{"track_id": t, "inst_family": f, "pan": p} for t, f, p, _ in cfg4],
         {"expected_k_hat": 4, "pans": [-0.65, -0.22, 0.22, 0.65], "crisp": True, "synth": "g02.synth_note"},
         is_control=True, control_tag="T-G06-M9-4TRK-WIDE")

    # M9_02: CTRL — 4-track tight pan `[-0.12, -0.04, +0.04, +0.12]`, crisp (atk <= 40 ms incl. pad), dry -> k_hat == 4
    sh = shifts[1]
    buf = np.zeros((int(round(3.55 * SR)), 2), dtype=np.float64)
    notes = []; nid = 0
    cfg4t = [
        (0, "sub_bass", -0.12, None, [(0.10, 0.55, 36 + sh), (0.95, 0.55, 39 + sh), (1.80, 0.55, 41 + sh), (2.55, 0.50, 36 + sh)]),
        (1, "mk80_ep", -0.04, None, [(0.25, 0.50, 50 + sh), (1.10, 0.50, 53 + sh), (1.95, 0.50, 55 + sh), (2.70, 0.45, 50 + sh)]),
        (2, "clavinet", +0.04, None, [(0.40, 0.35, 64 + sh), (1.25, 0.35, 67 + sh), (2.10, 0.35, 69 + sh), (2.82, 0.35, 64 + sh)]),
        (3, "warm_pad", +0.12, 0.025, [(0.55, 0.55, 76 + sh), (1.40, 0.55, 79 + sh), (2.25, 0.55, 81 + sh), (2.88, 0.35, 76 + sh)]),
    ]
    for tid, fam, pan, tau_a, seq in cfg4t:
        for t0, h, p in seq:
            if tau_a is None:
                seg, _ = g02.synth_note(p, h, fam, rng, target_dbfs=-24.0, pan=pan, tail_pad_s=0.25)
            else:
                seg = g05.synth_exp_additive(p, h, tau_a, 0.040, 0.25, fam, rng, SR, g01, -24.0, pan)
            g02.place_add(buf, seg, t0)
            notes.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + h, 4), fam, tid, 0.0)); nid += 1
    _fin("M9_02_ctrl_4trk_tightpan", "ctrl_4trk_tightpan_crisp_dry", buf, notes,
         [{"track_id": t, "inst_family": f, "pan": p} for t, f, p, _, _ in cfg4t],
         {"expected_k_hat": 4, "pans": [-0.12, -0.04, 0.04, 0.12], "pad_atk_tau_s": 0.025, "pad_atk_m6_ms": round(0.69552 * 25.0, 2), "synth": "g02.synth_note+exp_pad"},
         is_control=True, control_tag="T-G06-M9-4TRK-TIGHT")

    # M9_03: CTRL — 2-track homorhythmic (0 ms stagger) non-octave 5th/3rd at +-0.08 pan, distinct timbres -> k_hat == 2
    sh = shifts[2]
    buf = np.zeros((int(round(3.0 * SR)), 2), dtype=np.float64)
    notes = []; nid = 0
    for t0, (p0, p1) in [(0.15, (48 + sh, 55 + sh)), (0.85, (50 + sh, 54 + sh)), (1.55, (53 + sh, 60 + sh)), (2.25, (48 + sh, 52 + sh))]:
        s0, _ = g02.synth_note(p0, 0.48, "sub_bass", rng, target_dbfs=-23.0, pan=-0.08, rel_tau_s=0.035, tail_pad_s=0.22)
        s1, _ = g02.synth_note(p1, 0.48, "clavinet", rng, target_dbfs=-23.0, pan=+0.08, rel_tau_s=0.030, tail_pad_s=0.22)
        g02.place_add(buf, s0, t0); g02.place_add(buf, s1, t0)
        notes.append(g02.make_note_rec(nid, p0, round(t0, 4), round(t0 + 0.48, 4), "sub_bass", 0, 0.0))
        notes.append(g02.make_note_rec(nid + 1, p1, round(t0, 4), round(t0 + 0.48, 4), "clavinet", 1, 0.0))
        nid += 2
    _fin("M9_03_ctrl_homorhythmic_noncoll_5th", "ctrl_homorhythmic_5th_3rd", buf, notes,
         [{"track_id": 0, "inst_family": "sub_bass", "pan": -0.08}, {"track_id": 1, "inst_family": "clavinet", "pan": 0.08}],
         {"expected_k_hat": 2, "stagger_ms": 0.0, "pans": [-0.08, 0.08], "delta_s1_exact": round(2.0 * math.sin(0.08 * math.pi / 2.0), 5), "synth": "g02.synth_note"},
         is_control=True, control_tag="T-G06-M9-HOMO-5TH")

    # M9_04: CTRL — 2-track co-panned (0.0) independent AM/FM (4.0 Hz vs 6.7 Hz), matched rolloff -> k_hat == 2
    sh = shifts[3]
    buf = np.zeros((int(round(3.85 * SR)), 2), dtype=np.float64)
    notes = []; nid = 0
    for t0, p0, p1 in [(0.15, 50 + sh, 62 + sh + 4), (1.05, 52 + sh, 67 + sh), (1.95, 55 + sh, 71 + sh), (2.75, 48 + sh, 64 + sh)]:
        s0 = _synth_amfm_tone(p0, 0.72, SR, 4.0, 0.35, 18.0, 0.0, -23.0, fs_ref, n_harm=7, roll=1.1, rng=rng)
        s1 = _synth_amfm_tone(p1, 0.72, SR, 6.7, 0.35, 18.0, 0.0, -23.0, fs_ref, n_harm=7, roll=1.1, rng=rng)
        g02.place_add(buf, s0, t0); g02.place_add(buf, s1, t0)
        notes.append(g02.make_note_rec(nid, p0, round(t0, 4), round(t0 + 0.72, 4), "amfm_4p0hz", 0, 0.0))
        notes.append(g02.make_note_rec(nid + 1, p1, round(t0, 4), round(t0 + 0.72, 4), "amfm_6p7hz", 1, 0.0))
        nid += 2
    _fin("M9_04_ctrl_copan_amfm_indep_2trk", "ctrl_copan_indep_amfm", buf, notes,
         [{"track_id": 0, "inst_family": "amfm_4p0hz", "pan": 0.0}, {"track_id": 1, "inst_family": "amfm_6p7hz", "pan": 0.0}],
         {"expected_k_hat": 2, "pan": 0.0, "mod_hz": [4.0, 6.7], "am_depth": 0.35, "fm_cents": 18.0},
         is_control=True, control_tag="T-G06-M9-COPAN-AMFM")

    # M9_05: CTRL — Non-homorhythmic (`f_co_sym < 0.50`) wide-register (`MIDI 36..84`, `>= 24 st`) 2-hand piano -> k_hat == 1
    sh = min(shifts[4], 1)
    buf = np.zeros((int(round(3.6 * SR)), 2), dtype=np.float64)
    notes = []; nid = 0
    lh = [(0.10, 1.40, 38 + sh), (0.10, 1.40, 45 + sh), (1.70, 1.40, 41 + sh), (1.70, 1.40, 48 + sh)]
    rh = [(0.45, 0.30, 74 + sh), (0.90, 0.30, 77 + sh), (1.30, 0.30, 81 + sh), (2.05, 0.30, 76 + sh), (2.50, 0.30, 79 + sh), (2.90, 0.30, 83 + sh)]
    for t0, h, p in lh + rh:
        seg, _ = g02.synth_note(p, h, "stiff_piano", rng, target_dbfs=-24.0, pan=0.0, rel_tau_s=0.045, tail_pad_s=0.25)
        g02.place_add(buf, seg, t0)
        notes.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + h, 4), "stiff_piano", 0, 0.0)); nid += 1
    _fin("M9_05_ctrl_2hand_piano_1trk", "ctrl_2hand_piano_nonhomo", buf, notes,
         [{"track_id": 0, "inst_family": "stiff_piano", "pan": 0.0}],
         {"expected_k_hat": 1, "pan": 0.0, "lh_n": len(lh), "rh_n": len(rh), "f_co_sym_lh_rh": 0.0, "synth": "g02.synth_note"},
         is_control=True, control_tag="T-G06-M9-2HAND-1TRK")

    # M9_06: CTRL — Rolled chord 1-track (3-4 notes, 25-60 ms/step IOI, shared offset) -> k_hat == 1
    sh = shifts[5]
    buf = np.zeros((int(round(3.15 * SR)), 2), dtype=np.float64)
    notes = []; nid = 0
    rolls = [
        (0.15, 0.040, 0.95, [48 + sh, 52 + sh, 55 + sh, 60 + sh]),  # 4-note, 120 ms span
        (1.30, 0.050, 2.15, [53 + sh, 57 + sh, 60 + sh]),           # 3-note, 100 ms span
        (2.30, 0.035, 2.85, [50 + sh, 53 + sh, 57 + sh, 62 + sh]),  # 4-note, 105 ms span
    ]
    for t_start, step, t_off, ps in rolls:
        for i, p in enumerate(ps):
            t0 = round(t_start + i * step, 4)
            h = round(t_off - t0, 4)
            seg, _ = g02.synth_note(p, h, "mk80_ep", rng, target_dbfs=-24.0, pan=0.0, rel_tau_s=0.040, tail_pad_s=0.20)
            g02.place_add(buf, seg, t0)
            notes.append(g02.make_note_rec(nid, p, t0, t_off, "mk80_ep", 0, 0.0)); nid += 1
    _fin("M9_06_ctrl_rolled_chord_1trk", "ctrl_rolled_chord_1trk", buf, notes,
         [{"track_id": 0, "inst_family": "mk80_ep", "pan": 0.0}],
         {"expected_k_hat": 1, "step_ioi_ms": [40.0, 50.0, 35.0], "span_ms": [120.0, 100.0, 105.0], "note": "3-note spans 50-120 ms; 4-note spans 75-180 ms", "synth": "g02.synth_note"},
         is_control=True, control_tag="T-G06-M9-ROLL-1TRK")

    # M9_07: PROBE — 25-60 ms staggered 2-instrument octave/fifth, tight pan (+-0.10), indep offsets -> k_hat == 2
    sh = shifts[6]
    buf = np.zeros((int(round(3.25 * SR)), 2), dtype=np.float64)
    notes = []; nid = 0
    for t0, stag, p0, p1 in [(0.15, 0.035, 48 + sh, 60 + sh), (0.90, 0.050, 50 + sh, 57 + sh), (1.65, 0.040, 53 + sh, 65 + sh), (2.30, 0.045, 48 + sh, 55 + sh)]:
        s0, _ = g02.synth_note(p0, 0.40, "sub_bass", rng, target_dbfs=-23.0, pan=-0.10, rel_tau_s=0.035, tail_pad_s=0.22)
        s1, _ = g02.synth_note(p1, 0.56, "clavinet", rng, target_dbfs=-23.0, pan=+0.10, rel_tau_s=0.030, tail_pad_s=0.22)
        g02.place_add(buf, s0, t0); g02.place_add(buf, s1, t0 + stag)
        notes.append(g02.make_note_rec(nid, p0, round(t0, 4), round(t0 + 0.40, 4), "sub_bass", 0, 0.0))
        notes.append(g02.make_note_rec(nid + 1, p1, round(t0 + stag, 4), round(t0 + stag + 0.56, 4), "clavinet", 1, 0.0))
        nid += 2
    _fin("M9_07_async_duo_2trk", "probe_async_duo_tightpan", buf, notes,
         [{"track_id": 0, "inst_family": "sub_bass", "pan": -0.10}, {"track_id": 1, "inst_family": "clavinet", "pan": 0.10}],
         {"expected_k_hat": 2, "stagger_ms": [35.0, 50.0, 40.0, 45.0], "pans": [-0.10, 0.10], "synth": "g02.synth_note"},
         is_control=False)

    # M9_08: PROBE — Unison crossing 2-track (+-0.20 pan, overlapping simultaneous unison gap <= 0) -> k_hat == 2
    sh = shifts[7]
    buf = np.zeros((int(round(3.0 * SR)), 2), dtype=np.float64)
    notes = []; nid = 0
    pu = 60 + sh
    tr0 = [(0.15, 0.55, pu - 4), (0.85, 0.85, pu), (1.85, 0.65, pu + 5)]
    tr1 = [(0.20, 0.55, pu + 5), (1.05, 0.85, pu), (2.05, 0.65, pu - 4)]  # overlaps at `pu` during `[1.05, 1.70]`!
    for t0, h, p in tr0:
        seg, _ = g02.synth_note(p, h, "mk80_ep", rng, target_dbfs=-23.0, pan=-0.20, rel_tau_s=0.035, tail_pad_s=0.22)
        g02.place_add(buf, seg, t0)
        notes.append(g02.make_note_rec(nid, p, t0, round(t0 + h, 4), "mk80_ep", 0, 0.0)); nid += 1
    for t0, h, p in tr1:
        seg, _ = g02.synth_note(p, h, "saw_brass", rng, target_dbfs=-23.0, pan=+0.20, rel_tau_s=0.030, tail_pad_s=0.22)
        g02.place_add(buf, seg, t0)
        notes.append(g02.make_note_rec(nid, p, t0, round(t0 + h, 4), "saw_brass", 1, 0.0)); nid += 1
    _fin("M9_08_unison_crossing_2trk", "probe_unison_crossing", buf, notes,
         [{"track_id": 0, "inst_family": "mk80_ep", "pan": -0.20}, {"track_id": 1, "inst_family": "saw_brass", "pan": 0.20}],
         {"expected_k_hat": 2, "unison_pitch": pu, "unison_overlap_s": [1.05, 1.70], "pans": [-0.20, 0.20], "synth": "g02.synth_note"},
         is_control=False)

    # M9_09: PROBE — Quiet bass (`MIDI 28..45`, `H1` calibrated `-20/-24/-28 dB` vs chord `max(H1..H4)`, co-panned `0.0`)
    sh = shifts[8]
    buf = np.zeros((int(round(3.2 * SR)), 2), dtype=np.float64)
    notes = []; nid = 0; meas_h1_rel = []
    for t0, rel_db, pb, chord in [
        (0.15, -20.0, 33 + sh, [64 + sh, 68 + sh, 71 + sh]),
        (1.15, -24.0, 36 + sh, [67 + sh, 71 + sh, 74 + sh]),
        (2.15, -28.0, 38 + sh, [69 + sh, 73 + sh, 76 + sh]),
    ]:
        assert all((pc - pb) % 12 != 0 for pc in chord)
        c_segs = [g02.synth_note(pc, 0.72, "clavinet", rng, target_dbfs=-22.0, pan=0.0, rel_tau_s=0.035, tail_pad_s=0.20)[0] for pc in chord]
        c_sum = np.sum(c_segs, axis=0)
        # Measure chord max(H1..H4) on steady slice [0.06, 0.26] s (proxy for g04_s2 p_frame_max = max(p_raw_db[:, :4]))
        c_peak_db = max(
            g05._harmonic_band_db(c_sum, SR, h * 440.0 * (2.0 ** ((pc - 69.0) / 12.0)), 0.06, 0.26)
            for pc in chord for h in (1, 2, 3, 4)
        )
        sb, _ = g02.synth_note(pb, 0.72, "sub_bass", rng, target_dbfs=-22.0, pan=0.0, rel_tau_s=0.035, tail_pad_s=0.20)
        fb = 440.0 * (2.0 ** ((pb - 69.0) / 12.0))
        b_h1_db = g05._harmonic_band_db(sb, SR, fb, 0.06, 0.26)
        gain_db = (c_peak_db + rel_db) - b_h1_db
        sb = sb * (10.0 ** (gain_db / 20.0))
        meas_h1_rel.append(round(g05._harmonic_band_db(sb, SR, fb, 0.06, 0.26) - c_peak_db, 2))
        g02.place_add(buf, sb, t0)
        g02.place_add(buf, c_sum, t0)
        notes.append(g02.make_note_rec(nid, pb, t0, round(t0 + 0.72, 4), "sub_bass", 0, rel_db)); nid += 1
        for pc in chord:
            notes.append(g02.make_note_rec(nid, pc, t0, round(t0 + 0.72, 4), "clavinet", 1, 0.0)); nid += 1
    _fin("M9_09_quiet_bass_under_chord", "probe_quiet_bass_copan", buf, notes,
         [{"track_id": 0, "inst_family": "sub_bass", "pan": 0.0}, {"track_id": 1, "inst_family": "clavinet", "pan": 0.0}],
         {"bass_h1_target_rel_db": [-20.0, -24.0, -28.0], "bass_h1_meas_rel_db": meas_h1_rel, "pan": 0.0, "octave_disjoint": True, "synth": "g02.synth_note"},
         is_control=False)

    # M9_10: CTRL — Wet FM-index bloom through `g01.apply_stereo_reverb(dry, 1.4, -14.0, ...)` (`0` `+12/+19/+24` GT)
    sh10 = int(np.clip(shifts[9], -2, 2))
    pitches10 = [38 + sh10, 41 + sh10, 43 + sh10]
    n10 = int(round(3.6 * SR))
    dry10 = np.zeros((n10, 2), dtype=np.float64)
    notes = []; h2_rise = []; h3_rise = []
    for i, (t0, p) in enumerate(zip([0.12, 0.95, 1.78], pitches10)):
        seg = g05.synth_fm_bloom_note(p, 0.52, rng, SR, g01, -23.0, pan=0.0, rel_tau_s=0.045, tail_pad_s=0.28)
        f0 = 440.0 * (2.0 ** ((p - 69.0) / 12.0))
        h1e = g05._harmonic_band_db(seg, SR, f0, 0.0, 0.020); h2e = g05._harmonic_band_db(seg, SR, 2*f0, 0.0, 0.020); h3e = g05._harmonic_band_db(seg, SR, 3*f0, 0.0, 0.020)
        h1l = g05._harmonic_band_db(seg, SR, f0, 0.050, 0.090); h2l = g05._harmonic_band_db(seg, SR, 2*f0, 0.050, 0.090); h3l = g05._harmonic_band_db(seg, SR, 3*f0, 0.050, 0.090)
        h2_rise.append(round((h2l - h1l) - (h2e - h1e), 2))
        h3_rise.append(round((h3l - h1l) - (h3e - h1e), 2))
        g02.place_add(dry10, seg, t0)
        notes.append(g02.make_note_rec(i, p, t0, round(t0 + 0.52, 4), "fm_bloom_bass", 0, 0.0))
    wet10, rinfo10 = g01.apply_stereo_reverb(dry10, 1.4, -14.0, n10, seed=seed + 9110)
    _fin("M9_10_ctrl_wet_fm_bloom_no_oct", "ctrl_wet_fm_bloom", wet10, notes,
         [{"track_id": 0, "inst_family": "fm_bloom_bass", "pan": 0.0}],
         {"pitches": pitches10, "reverb_rt60_s": 1.4, "reverb_wet_db": -14.0, "no_octave_or_twelfth_pairs": True,
          "dry_h2_bloom_rise_db": h2_rise, "dry_h3_bloom_rise_db": h3_rise, **rinfo10},
         is_control=True, control_tag="T-G06-M9-WET-FM-BLOOM")

    # M9_11: PROBE — Sub-A0 bass (`MIDI 16..24`, dur `>= 0.8 s`, NO HPF stripping `20.6 Hz`, seeded phase & pitch order!)
    pitches11 = [16] + [int(x) for x in rng.permutation([19, 21, 24])]
    buf = np.zeros((int(round(4.65 * SR)), 2), dtype=np.float64)
    notes = []
    for i, (t0, p) in enumerate(zip([0.15, 1.25, 2.35, 3.45], pitches11)):
        seg = _synth_sub_a0_bass(p, 0.90, SR, -20.0, fs_ref, pan=0.0, rng=rng)
        g02.place_add(buf, seg, t0)
        notes.append(g02.make_note_rec(i, p, t0, round(t0 + 0.90, 4), "sub_a0_clean", 0, 0.0))
    _fin("M9_11_sub_a0_bass", "probe_sub_a0_bass", buf, notes,
         [{"track_id": 0, "inst_family": "sub_a0_clean", "pan": 0.0}],
         {"pitches": pitches11, "min_hz": round(440.0 * (2.0 ** ((16 - 69) / 12.0)), 3), "hpf_applied": False, "dur_s": 0.90, "seeded_phase": True},
         is_control=False)

    # M9_12: CTRL — `M8_06` dry FM bloom with `sh12 = sh6 + 1 if sh6 < 2 else 1` (`all(p <= 45)`, `5/8` `+1` cliff exposure!)
    sh12 = sh6 + 1 if sh6 < 2 else 1
    pitches12 = [38 + sh12, 41 + sh12, 43 + sh12]
    assert all(p <= 45 for p in pitches12) and sh12 != sh6 and abs(sh12 - sh6) == 1
    buf12 = np.zeros((int(round(2.6 * SR)), 2), dtype=np.float64)
    notes = []; h2r = []; h3r = []
    for i, (t0, p) in enumerate(zip([0.12, 0.95, 1.78], pitches12)):
        seg = g05.synth_fm_bloom_note(p, 0.52, rng, SR, g01, -23.0, pan=0.0, rel_tau_s=0.045, tail_pad_s=0.28)
        f0 = 440.0 * (2.0 ** ((p - 69.0) / 12.0))
        h1e = g05._harmonic_band_db(seg, SR, f0, 0.0, 0.020); h2e = g05._harmonic_band_db(seg, SR, 2*f0, 0.0, 0.020); h3e = g05._harmonic_band_db(seg, SR, 3*f0, 0.0, 0.020)
        h1l = g05._harmonic_band_db(seg, SR, f0, 0.050, 0.090); h2l = g05._harmonic_band_db(seg, SR, 2*f0, 0.050, 0.090); h3l = g05._harmonic_band_db(seg, SR, 3*f0, 0.050, 0.090)
        h2r.append(round((h2l - h1l) - (h2e - h1e), 2)); h3r.append(round((h3l - h1l) - (h3e - h1e), 2))
        g02.place_add(buf12, seg, t0)
        notes.append(g02.make_note_rec(i, p, t0, round(t0 + 0.52, 4), "fm_bloom_bass", 0, 0.0))
    _fin("M9_12_ctrl_m8_06_shift_p1", "ctrl_m8_06_shift_p1", buf12, notes,
         [{"track_id": 0, "inst_family": "fm_bloom_bass", "pan": 0.0}],
         {"sh6": sh6, "sh12": sh12, "pitches": pitches12, "no_octave_or_twelfth_pairs": True,
          "h2_bloom_rise_db": h2r, "h3_bloom_rise_db": h3r},
         is_control=True, control_tag="T-G06-M9-M806-SHP1")

    assert len(out) == 12
    return out


def verify_physics_g06(
    records: List[Dict[str, Any]],
    out_dir: Path,
    g02: Any,
    g04: Any,
    g05: Any,
    excl_shas: Set[str],
    n_excl_manifests: int = 0,
    min_excl_shas: int = 0,
    sweep_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    g05_recs = [r for r in records if r["tier"] != "M9"]
    v5 = g05.verify_physics_g05(g05_recs, out_dir, g02, g04, excl_shas, n_excl_manifests=n_excl_manifests, min_excl_shas=min_excl_shas, sweep_dir=sweep_dir)
    checks = dict(v5["checks"])
    all_pass = bool(v5["all_pass"])

    def _chk(name: str, ok: bool, detail: Any) -> None:
        nonlocal all_pass
        checks[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            all_pass = False

    _chk("count_77", len(records) == 77, len(records))
    eids = [str(r["excerpt_id"]) for r in records]
    _chk("unique_ids_77", len(set(eids)) == 77, len(set(eids)))
    m9 = {r["excerpt_id"][:5]: r for r in records if r["tier"] == "M9"}
    _chk("m9_count_12", len(m9) == 12, len(m9))
    ctrl_prefs = {"_".join(r["excerpt_id"].split("_")[:2]) for r in records if r.get("is_control")}
    _chk("controls_exact_31", len(ctrl_prefs) == 31 and ctrl_prefs == REQUIRED_CONTROL_PREFIXES_31, sorted(ctrl_prefs ^ REQUIRED_CONTROL_PREFIXES_31))
    shas_77 = {str(r["audio_sha256"]) for r in records}
    _chk("unique_shas_77", len(shas_77) == 77, len(shas_77))
    ov = shas_77 & excl_shas
    _chk("zero_prior_sha_overlap", len(ov) == 0, len(ov))
    if sweep_dir is not None and (sweep_dir / "manifest.json").is_file():
        sw_shas = {str(r["audio_sha256"]) for r in json.loads((sweep_dir / "manifest.json").read_text(encoding="utf-8")).get("records", []) if r.get("audio_sha256")}
        m9_shas = {str(r["audio_sha256"]) for r in m9.values()}
        _chk("m9_vs_sweep_disjoint", len(m9_shas & sw_shas) == 0, len(m9_shas & sw_shas))
    _chk("m9_01_k4", len({n["track_id"] for n in m9["M9_01"]["notes"]}) == 4, None)
    _chk("m9_02_k4_crisp_pad", len({n["track_id"] for n in m9["M9_02"]["notes"]}) == 4 and m9["M9_02"]["processing_graph"]["pad_atk_m6_ms"] <= 40.0, m9["M9_02"]["processing_graph"]["pad_atk_m6_ms"])
    _chk("m9_03_k2_homo", len({n["track_id"] for n in m9["M9_03"]["notes"]}) == 2, None)
    a04 = np.load(out_dir / m9["M9_04"]["audio_relpath"], allow_pickle=False)
    _chk("m9_04_k2_copan_exact", len({n["track_id"] for n in m9["M9_04"]["notes"]}) == 2 and float(np.max(np.abs(a04[:, 0] - a04[:, 1]))) < 1e-12, float(np.max(np.abs(a04[:, 0] - a04[:, 1]))))
    p05 = [n["pitch_midi"] for n in m9["M9_05"]["notes"]]
    _chk("m9_05_k1_wide", len({n["track_id"] for n in m9["M9_05"]["notes"]}) == 1 and (max(p05) - min(p05)) >= 24 and min(p05) >= 36 and max(p05) <= 84, [min(p05), max(p05)])
    # Recompute M9_06 step IOIs and roll spans directly from `notes` grouped by shared offset
    by_off: Dict[float, List[float]] = {}
    for rn in m9["M9_06"]["notes"]:
        by_off.setdefault(round(float(rn["offset_s"]), 4), []).append(float(rn["onset_s"]))
    r_iois: List[float] = []; r_spans: List[float] = []
    for ons in by_off.values():
        ons_s = sorted(ons)
        r_spans.append(round((ons_s[-1] - ons_s[0]) * 1000.0, 2))
        r_iois.extend(round((ons_s[j + 1] - ons_s[j]) * 1000.0, 2) for j in range(len(ons_s) - 1))
    _chk("m9_06_k1_roll", len({n["track_id"] for n in m9["M9_06"]["notes"]}) == 1 and len(by_off) == 3 and all(25.0 <= x <= 60.0 for x in r_iois) and all(x > 60.0 for x in r_spans), {"iois": r_iois, "spans": r_spans})
    _chk("m9_07_k2_async", len({n["track_id"] for n in m9["M9_07"]["notes"]}) == 2, None)
    n08 = m9["M9_08"]["notes"]
    t0_08 = [n for n in n08 if n["track_id"] == 0]
    t1_08 = [n for n in n08 if n["track_id"] == 1]
    has_uni_ov = any(
        a["pitch_midi"] == b["pitch_midi"] and min(a["offset_s"], b["offset_s"]) - max(a["onset_s"], b["onset_s"]) > 0.1
        for a in t0_08 for b in t1_08
    )
    _chk("m9_08_unison_overlap", len(t0_08) >= 3 and len(t1_08) >= 3 and has_uni_ov, {"n0": len(t0_08), "n1": len(t1_08), "overlap": has_uni_ov})
    pg09 = m9["M9_09"]["processing_graph"]
    a09 = np.load(out_dir / m9["M9_09"]["audio_relpath"], allow_pickle=False)
    _chk("m9_09_h1_cal_copan", all(-30.5 <= v <= -18.0 for v in pg09["bass_h1_meas_rel_db"]) and float(np.max(np.abs(a09[:, 0] - a09[:, 1]))) < 1e-12, pg09["bass_h1_meas_rel_db"])
    pg10 = m9["M9_10"]["processing_graph"]
    _chk("m9_10_wet_bloom", pg10["reverb_wet_db"] == -14.0 and pg10["reverb_rt60_s"] == 1.4 and min(pg10["dry_h2_bloom_rise_db"]) > 0.0 and min(pg10["dry_h3_bloom_rise_db"]) > 0.0, {"h2": pg10["dry_h2_bloom_rise_db"], "h3": pg10["dry_h3_bloom_rise_db"]})
    p11 = [n["pitch_midi"] for n in m9["M9_11"]["notes"]]
    _chk("m9_11_sub_a0", min(p11) == 16 and max(p11) <= 24 and sum(1 for x in p11 if x <= 20) >= 2 and not m9["M9_11"]["processing_graph"]["hpf_applied"], p11)
    pg12 = m9["M9_12"]["processing_graph"]
    m8_06_list = [r for r in records if r["excerpt_id"].startswith("M8_06")]
    m8_06_sh = int(m8_06_list[0]["notes"][0]["pitch_midi"]) - 38 if m8_06_list else None
    _chk("m9_12_sh12_rule", pg12["sh6"] == m8_06_sh and pg12["sh12"] != pg12["sh6"] and abs(pg12["sh12"] - pg12["sh6"]) == 1 and all(p <= 45 for p in pg12["pitches"]) and min(pg12["h2_bloom_rise_db"]) > 0.0 and min(pg12["h3_bloom_rise_db"]) > 0.0, {"m8_06_sh": m8_06_sh, **pg12})
    # Check finite + float64 on all 12 M9
    bad_m9 = 0
    for r in m9.values():
        arr = np.load(out_dir / r["audio_relpath"], allow_pickle=False)
        if arr.dtype != np.float64 or arr.ndim != 2 or arr.shape[1] != 2 or (not np.all(np.isfinite(arr))):
            bad_m9 += 1
    _chk("m9_audio_f64_finite", bad_m9 == 0, bad_m9)
    tot_b = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    tot_mb = round(tot_b / 1e6, 2)
    _chk("split_mb_le_220", tot_mb <= 220.0, tot_mb)
    free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
    _chk("free_gb_ge_10", free_gb >= 10.0, free_gb)
    return {
        "all_pass": all_pass, "total_mb": tot_mb, "free_gb": free_gb,
        "n_excluded_manifests": int(n_excl_manifests), "n_excluded_shas": int(len(excl_shas)),
        "checks": checks,
    }


def build_split_g06(split: str, seed: int, out_dir: Path, g02: Any, g03: Any, g04: Any, g05: Any) -> Tuple[List[Dict[str, Any]], Dict[str, int], str]:
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    built = g02.build_all_excerpts(f"g06_{split}", seed)
    r0_06_base_shift: Optional[int] = None
    for meta, _ in built:
        meta["split"] = split; meta["source_bank"] = "synthetic_g06"
        if meta.get("rest_windows_s"):
            meta["rest_class"] = "dedicated_trap" if meta["excerpt_id"] in g05.DEDICATED_REST_IDS else "mixed_reverb"
        if meta["excerpt_id"] in g05.SCALE_TWIN_IDS:
            meta["rest_twin_group"] = g05.SCALE_TWIN_IDS[meta["excerpt_id"]]
        if meta["excerpt_id"] == "R0_06_trap_clack_and_tremolo":
            r0_06_base_shift = int(meta["notes"][0]["pitch_midi"]) - 48
    assert r0_06_base_shift is not None
    for meta, buf in g03.build_m6_excerpts(g02, split, seed + 500):
        meta["source_bank"] = "synthetic_g06"; built.append((meta, buf))
    for meta, buf in g04.build_m7_excerpts(g02, g03, split, seed):
        meta["source_bank"] = "synthetic_g06"; built.append((meta, buf))
    for meta, buf in g05.build_m8_excerpts(g02, split, seed, r0_06_base_shift):
        meta["source_bank"] = "synthetic_g06"; built.append((meta, buf))
    sh6 = _m8_06_shift_from_seed(seed)
    built.extend(build_m9_excerpts(g02, g05, split, seed, sh6))

    records: List[Dict[str, Any]] = []
    tier_counts: Dict[str, int] = {}
    for meta, buf in built:
        rel = f"audio/{meta['excerpt_id']}.npy"
        fp = out_dir / rel
        np.save(fp, buf.astype(np.float64, copy=False))
        meta["audio_relpath"] = rel
        meta["audio_sha256"] = sha256_file(fp)
        records.append(meta)
        tier_counts[meta["tier"]] = tier_counts.get(meta["tier"], 0) + 1
    manifest = {
        "schema": "g06_tier_a_manifest_v1", "split": split,
        "seed": seed if split == "dev" else "PRIVATE_SEALED",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_excerpts": len(records), "tier_counts": tier_counts, "records": records,
    }
    mp = out_dir / "manifest.json"
    mp.write_bytes((json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    return records, tier_counts, sha256_file(mp)


def run_selftest(self_p: Path) -> int:
    assert __debug__
    raw = self_p.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    tree = ast.parse(raw.decode("utf-8"))
    top_e = [n.lineno for n in tree.body if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) and n.lineno <= 30)]
    assert not top_e, f"top_expr={top_e}"
    # Verify `{M8_06, M9_12}` `5/8 = 62.5%` `sh=+1` exposure over uniform `shifts[5] in [-3..4]`
    hits = 0
    for s_raw in range(-3, 5):
        sh6 = max(-3, min(2, s_raw))
        sh12 = sh6 + 1 if sh6 < 2 else 1
        assert sh12 != sh6 and abs(sh12 - sh6) == 1 and 43 + sh12 <= 45
        if 1 in (sh6, sh12):
            hits += 1
    assert hits == 5, f"Expected 5/8 exposure across {{M8_06, M9_12}}, got {hits}/8"
    g02 = _load_mod("g02_ta_st6", G02_TA_PATH, G02_TA_EXPECTED_SHA)
    g03 = _load_mod("g03_ta_st6", G03_TA_PATH, G03_TA_EXPECTED_SHA)
    g04 = _load_mod("g04_ta_st6", G04_TA_PATH, G04_TA_EXPECTED_SHA)
    g05 = _load_mod("g05_ta_st6", G05_TA_PATH, G05_TA_EXPECTED_SHA)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        recs, tc, _ = build_split_g06("dev", 20260601, tdp, g02, g03, g04, g05)
        v = verify_physics_g06(recs, tdp, g02, g04, g05, set())
        if not v["all_pass"]:
            fails = {k: val for k, val in v["checks"].items() if not val["pass"]}
            raise AssertionError(f"verify_physics_g06 failed: {fails}")
        # Verify 12/12 M9 audio arrays differ across two distinct seeds (incl. M9_11!)
        m9_s1 = {r["excerpt_id"]: hashlib.sha256(np.load(tdp / r["audio_relpath"], allow_pickle=False).tobytes()).hexdigest() for r in recs if r["tier"] == "M9"}
        alt_seed = 20260601 + 77777
        m9_alt = build_m9_excerpts(g02, g05, "blind_v6", alt_seed, _m8_06_shift_from_seed(alt_seed))
        m9_s2 = {m["excerpt_id"]: hashlib.sha256(b.tobytes()).hexdigest() for m, b in m9_alt}
        same_m9 = [k for k in m9_s1 if m9_s1[k] == m9_s2[k]]
        assert not same_m9, f"M9 seed-collision detected: {same_m9}"
        print(f"[build_g06_tier_a selftest] PASS (77/77, {len(v['checks'])} checks, 12/12 M9 2-seed disjoint, M9_12 5/8=62.5%, tiers={tc}, {v['total_mb']} MB)")
    return 0


def main() -> int:
    assert __debug__
    self_p = Path(__file__).resolve()
    ap = argparse.ArgumentParser(description="Deterministic G06 Tier A builder (77 excerpts + optional dev reverb sweep).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--split", choices=["dev", "blind_v6"], default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    ap.add_argument("--exclude-shas-json", type=Path, action="append", default=[])
    ap.add_argument("--min-excluded-shas", type=int, default=0)
    ap.add_argument("--verify-physics", action="store_true")
    ap.add_argument("--build-reverb-sweep", type=Path, default=None)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(self_p)
    if args.split is None or args.out_dir is None:
        raise ValueError("--split and --out-dir are required unless --selftest")
    if args.split == "dev":
        args.seed = 20260601 if args.seed is None else int(args.seed)
        if args.seed <= 0:
            raise ValueError("--seed must be positive")
    else:
        if args.seed is None or int(args.seed) <= 0 or int(args.seed) in RESERVED_DEV_SEEDS:
            raise ValueError("--split blind_v6 requires an explicit positive private --seed distinct from G02-G06 dev seeds!")
        if args.build_reverb_sweep is not None:
            raise ValueError("--build-reverb-sweep is dev-only")
    br_res = BRANCH_ROOT.resolve()
    priv_res = (BRANCH_ROOT / ("custodian_" + "private")).resolve()
    priv_g06 = (priv_res / "G06").resolve()
    exp_v2 = (priv_g06 / "expansion_bank_v2").resolve()
    frozen_g = [(BRANCH_ROOT / "benchmarks" / f"G0{i}").resolve() for i in range(1, 6)]
    out_res = args.out_dir.resolve()
    assert br_res in out_res.parents, "--out-dir must lie strictly inside R71-Branch-G/branch!"
    if args.split == "blind_v6":
        assert priv_g06 in out_res.parents, "--split blind_v6 --out-dir must lie strictly inside the private G06 directory!"
        assert out_res != exp_v2 and exp_v2 not in out_res.parents, "Refusing --out-dir inside expansion_bank_v2!"
    else:
        assert out_res != priv_res and priv_res not in out_res.parents, "Refusing --split dev --out-dir inside private directory!"
        for fg in frozen_g:
            assert out_res != fg and fg not in out_res.parents, f"Refusing --out-dir inside frozen benchmarks/{fg.name}!"
    if args.build_reverb_sweep is not None:
        sw_res = args.build_reverb_sweep.resolve()
        assert br_res in sw_res.parents, "--build-reverb-sweep must lie inside R71-Branch-G/branch!"
        assert sw_res != priv_res and priv_res not in sw_res.parents, "Refusing --build-reverb-sweep inside private directory!"
        for fg in frozen_g:
            assert sw_res != fg and fg not in sw_res.parents, f"Refusing --build-reverb-sweep inside frozen benchmarks/{fg.name}!"

    g02 = _load_mod("g02_ta_r6", G02_TA_PATH, G02_TA_EXPECTED_SHA)
    g03 = _load_mod("g03_ta_r6", G03_TA_PATH, G03_TA_EXPECTED_SHA)
    g04 = _load_mod("g04_ta_r6", G04_TA_PATH, G04_TA_EXPECTED_SHA)
    g05 = _load_mod("g05_ta_r6", G05_TA_PATH, G05_TA_EXPECTED_SHA)
    recs, tc, msha = build_split_g06(args.split, int(args.seed), args.out_dir, g02, g03, g04, g05)
    print(f"[build_g06_tier_a] split={args.split} n={len(recs)} tiers={tc} manifest_sha={msha}")
    if args.build_reverb_sweep is not None:
        g04.build_reverb_sweep(g02, args.build_reverb_sweep, int(args.seed))
        sw_mp = args.build_reverb_sweep / "manifest.json"
        swm = json.loads(sw_mp.read_text(encoding="utf-8"))
        swm["schema"] = "g06_tier_a_reverb_sweep_v1"
        sw_mp.write_bytes((json.dumps(swm, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    if args.verify_physics:
        excl: Set[str] = set()
        for ep in args.exclude_manifest:
            for r in json.loads(ep.read_text(encoding="utf-8")).get("records", []):
                if r.get("audio_sha256"):
                    excl.add(str(r["audio_sha256"]))
        for sp in args.exclude_shas_json:
            sd = json.loads(sp.read_text(encoding="utf-8"))
            for v in (sd if isinstance(sd, list) else sd.get("audio_sha256", [])):
                excl.add(str(v))
        min_req = max(int(args.min_excluded_shas), 623 if args.split == "blind_v6" else 546)
        rc = verify_physics_g06(recs, args.out_dir, g02, g04, g05, excl, len(args.exclude_manifest) + len(args.exclude_shas_json), min_req, args.build_reverb_sweep)
        rc["split"] = args.split; rc["manifest_sha256"] = msha
        (args.out_dir / "physics_verify_receipt.json").write_bytes((json.dumps(rc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        print(f"[verify_physics_g06] ALL_PASS={rc['all_pass']} total_mb={rc['total_mb']} free_gb={rc['free_gb']}")
        return 0 if rc["all_pass"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
