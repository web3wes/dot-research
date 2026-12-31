#!/usr/bin/env python3
"""Deterministic `G04` Tier A Controlled Multi-Track & `M7` Tracker-Chassis Builder (`R71-Branch-G`).

STRICT GOVERNANCE (`G04_CONTRACT.md §3`, Entry 060 `#442`):
- Writes ONLY inside `--out-dir` (strictly under `R71-Branch-G/branch/`).
- 100% self-contained physical-acoustics synthesis reusing untouched `build_g02_tier_a.py`
  (`31678d92...`) and `build_g03_tier_a.py` (`7d86508b...`) — ZERO reads of `AB-Lab`,
  `external_eval`, `general_separator_bank`, or private directories.
- Native `48,000 Hz`, `float64` (`<f8`), stereo `(N, 2)` `.npy` arrays.
- `56` excerpts per split (`~125 MB` per split; `<= 155 MB` cap):
    * `36` base excerpts (`M1:8, M2:6, M3:6, M4:4, M4_DIAG:2, M5:4, R0:6`) via fresh `G04` RNG seeds.
    * `8` `M6` `F3` probes (`M6_01..08`) via fresh `G04` RNG seeds.
    * `12` NEW `M7` probes (`M7_01..12`): plate-reverb tail/modal-beat stress, slow-swell vibrato
      chorale, staccato restrike non-merge control, co-located octave strum, single-pluck no-octave
      control, dedicated post-RT60 dry rest trap, percussive bleed control, sparse-2trk vs dense-4trk.
- Tags `rest_class` (`"dedicated_trap"` vs `"mixed_reverb"`) and `rest_twin_group` (`"r0_scale"` for
  `R0_01/02`) on every excerpt with `rest_windows_s`.
- Optional `--build-reverb-sweep` (`dev` ONLY): builds `72`-excerpt `tier_a_dev_reverb_sweep/`
  (`2` templates [`M2_06`, `R0_01`] x `12` semitones x `3` wet levels `{-12, -8, -5} dB`).
- Enforces `0` `audio_sha256` overlap against any `--exclude-manifest` or `--exclude-shas-json`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

BRANCH_ROOT = Path(__file__).resolve().parents[2]
G02_TA_PATH = BRANCH_ROOT / "benchmarks" / "G02" / "build_g02_tier_a.py"
G02_TA_EXPECTED_SHA = "31678d92276d25a28ea0b89c938d7cc2d69379e70ad6354a48c957f292f8a1be"
G03_TA_PATH = BRANCH_ROOT / "benchmarks" / "G03" / "build_g03_tier_a.py"
G03_TA_EXPECTED_SHA = "7d86508b395ff02db20a2c4763dc6a58f9c6208341fbe0853b1e83cb1520cc16"

DEDICATED_REST_IDS = {
    "R0_03_trap_plate_rest",
    "R0_04_trap_hall_rest",
    "M7_09_ctrl_dry_rest_post_rt60",
}
SCALE_TWIN_IDS = {
    "R0_01_scale_05x_3trk_plate": "r0_scale",
    "R0_02_scale_20x_3trk_plate": "r0_scale",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_mod(name: str, path: Path, expected_sha: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    got = sha256_file(path)
    assert got == expected_sha, f"SHA drift on {path.name}: {got} != {expected_sha}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _norm_peak(buf: np.ndarray, fs_ref: float, ceil_db: float = -1.5) -> np.ndarray:
    pk = float(np.max(np.abs(buf)))
    ceil = float(fs_ref) * (10.0 ** (ceil_db / 20.0))
    if pk > ceil:
        return buf * (ceil / pk)
    return buf


def build_m7_excerpts(g02: Any, g03: Any, split: str, seed: int) -> List[Tuple[Dict[str, Any], np.ndarray]]:
    """Build 12 `M7` (`G04` tracker-chassis, plate-tail, swell & density) excerpts."""
    SR = int(g02.SR)
    g01 = g02.g01
    rng = np.random.default_rng(seed + 1407)
    shifts = [int(rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4, 5])) for _ in range(12)]
    out: List[Tuple[Dict[str, Any], np.ndarray]] = []

    def _fin(
        eid: str,
        axis_level: str,
        buf: np.ndarray,
        notes: List[Dict[str, Any]],
        tracks: List[Dict[str, Any]],
        proc: Dict[str, Any],
        *,
        is_control: bool = False,
        control_tag: Optional[str] = None,
        is_gating: bool = True,
        rest_windows_s: Optional[List[List[float]]] = None,
        rest_class: Optional[str] = None,
    ) -> None:
        buf = _norm_peak(np.asarray(buf, dtype=np.float64), fs_ref=float(g01.FS_REF), ceil_db=-1.5)
        meta: Dict[str, Any] = {
            "excerpt_id": eid,
            "tier": "M7",
            "split": split,
            "enroll_bank": "none",
            "source_bank": "synthetic_g04",
            "sample_rate": SR,
            "num_frames": int(len(buf)),
            "duration_s": round(len(buf) / float(SR), 4),
            "dbfs_rms": round(g01.rms_dbfs(buf), 3),
            "dbfs_peak": round(g01.peak_dbfs(buf), 3),
            "axis_level": axis_level,
            "is_control": bool(is_control),
            "control_tag": control_tag,
            "is_gating": bool(is_gating),
            "mode": "continuous",
            "notes": notes,
            "tracks": tracks,
            "processing_graph": proc,
            "rest_windows_s": rest_windows_s or [],
        }
        if rest_class is not None:
            meta["rest_class"] = rest_class
        out.append((meta, buf))

    # M7_01..03: Overlapping-release plate-reverb modal-beat stress (-10/1.8s, -8/1.4s, -6/1.4s)
    plate_specs = [
        ("M7_01_plate_overlap_m10dB_rt18", -10.0, 1.8, 43 + shifts[0], 0),
        ("M7_02_plate_overlap_m8dB_rt14_altpitch", -8.0, 1.4, 50 + (shifts[1] % 7) - 3, 1),
        ("M7_03_plate_overlap_m6dB_rt14", -6.0, 1.4, 45 + shifts[2], 2),
    ]
    for eid, wet_db, rt60, root, idx in plate_specs:
        n = int(round(2.8 * SR))
        dry = np.zeros((n, 2), dtype=np.float64)
        notes = []
        for nid, (p, t0, h, pn, trk) in enumerate([
            (root, 0.15, 1.50, -0.30, 0),
            (root + 7, 0.15, 0.65, +0.30, 1),
            (root + 12, 0.95, 0.65, +0.30, 1),
        ]):
            seg, _ = g02.synth_note(p, h, "stiff_piano", rng, target_dbfs=-24.0, pan=pn, rel_tau_s=0.028)
            g02.place_add(dry, seg, t0)
            notes.append(g02.make_note_rec(nid, p, t0, t0 + h, "stiff_piano", trk, 0.0))
        wet, rinfo = g01.apply_stereo_reverb(dry, rt60, wet_db, n, seed=seed + 7100 + idx)
        _fin(
            eid, f"plate_overlap_{int(wet_db)}dB_rt{rt60}", wet, notes,
            [{"track_id": 0, "inst_family": "stiff_piano"}, {"track_id": 1, "inst_family": "stiff_piano"}],
            {"reverb_rt60_s": rt60, "wet_db": wet_db, **rinfo},
            rest_windows_s=[[1.90, 2.70]], rest_class="mixed_reverb",
        )

    # M7_04: R0_01-like 3-track overlap + 1.6 s plate (-8 dB wet)
    sh = shifts[3]
    n4 = int(round(2.6 * SR))
    dry = np.zeros((n4, 2), dtype=np.float64)
    notes4 = []
    for nid, (p, t0, h, fam, pn, trk) in enumerate([
        (38 + sh, 0.12, 1.25, "elec_bass", -0.35, 0),
        (50 + sh, 0.12, 1.25, "warm_pad", -0.55, 1),
        (57 + sh, 0.12, 1.25, "warm_pad", -0.55, 1),
        (62 + sh, 0.50, 0.35, "lead_synth", +0.65, 2),
        (65 + sh, 0.95, 0.35, "lead_synth", +0.65, 2),
    ]):
        seg, _ = g02.synth_note(p, h, fam, rng, target_dbfs=-24.0, pan=pn, rel_tau_s=0.030)
        g02.place_add(dry, seg, t0)
        notes4.append(g02.make_note_rec(nid, p, t0, t0 + h, fam, trk, 0.0))
    wet4, rinfo4 = g01.apply_stereo_reverb(dry, 1.6, -8.0, n4, seed=seed + 7104)
    _fin(
        "M7_04_plate_scale_twin_ref", "plate_3trk_m8dB_rt16", wet4, notes4,
        [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "warm_pad"}, {"track_id": 2, "inst_family": "lead_synth"}],
        {"reverb_rt60_s": 1.6, "wet_db": -8.0, **rinfo4},
        rest_windows_s=[[1.70, 2.50]], rest_class="mixed_reverb",
    )

    # M7_05: Slow-swell + 5.4 Hz vibrato chorale (M4_03-style chatter target)
    sh = shifts[4]
    n5 = int(round(2.4 * SR))
    buf5 = np.zeros((n5, 2), dtype=np.float64)
    notes5 = []
    nid = 0
    for p, pn in [(45 + sh, -0.45), (52 + sh, -0.20)]:
        seg, _ = g02.synth_note(p, 1.65, "saw_brass", rng, target_dbfs=-24.5, pan=pn)
        g02.place_add(buf5, seg, 0.15)
        notes5.append(g02.make_note_rec(nid, p, 0.15, 1.80, "saw_brass", 0, 0.0))
        nid += 1
    for p, pn in [(57 + sh, +0.30), (64 + sh, +0.55)]:
        seg, _ = g02.synth_note(p, 1.55, "bowed_strings", rng, target_dbfs=-25.5, pan=pn, vib_cents=18.0, vib_hz=5.4)
        # Apply gentle 0.70 s linear crescendo envelope across the start to induce threshold crossing
        ramp_n = min(len(seg), int(round(0.70 * SR)))
        env = np.ones(len(seg), dtype=np.float64)
        env[:ramp_n] = np.linspace(0.20, 1.0, ramp_n)
        g02.place_add(buf5, seg * env[:, None], 0.30)
        notes5.append(g02.make_note_rec(nid, p, 0.30, 1.85, "bowed_strings", 1, -1.0))
        nid += 1
    _fin(
        "M7_05_swell_vib_chorale", "swell_vib_5p4hz", buf5, notes5,
        [{"track_id": 0, "inst_family": "saw_brass"}, {"track_id": 1, "inst_family": "bowed_strings"}],
        {"vib_cents": 18.0, "vib_hz": 5.4, "swell_ramp_s": 0.70},
    )

    # M7_06: CTRL — Genuine staccato repeated restrikes (100 ms hold + 55 ms silent gap -> MUST NOT merge!)
    sh = shifts[5]
    n6 = int(round(2.4 * SR))
    buf6 = np.zeros((n6, 2), dtype=np.float64)
    notes6 = []
    p6 = 60 + sh
    for i in range(6):
        t0 = 0.20 + i * 0.155
        seg, _ = g02.synth_note(p6, 0.100, "stiff_piano", rng, target_dbfs=-22.5, pan=+0.15, rel_tau_s=0.008, tail_pad_s=0.035)
        g02.place_add(buf6, seg, t0)
        notes6.append(g02.make_note_rec(i, p6, round(t0, 4), round(t0 + 0.100, 4), "stiff_piano", 0, 0.0))
    _fin(
        "M7_06_ctrl_staccato_restrike_no_merge", "ctrl_restrike_55ms_gap", buf6, notes6,
        [{"track_id": 0, "inst_family": "stiff_piano"}],
        {"hold_s": 0.100, "gap_s": 0.055, "n_strikes": 6},
        is_control=True, control_tag="T-G04-M7-NOMERGE",
    )

    # M7_07: Strictly co-located staggered guitar strum with +12 and +24 octaves (all pan=+0.40, P_perp=0)
    sh = shifts[6]
    n7 = int(round(2.2 * SR))
    buf7 = np.zeros((n7, 2), dtype=np.float64)
    notes7 = []
    seg_b, _ = g02.synth_note(40 + sh, 1.55, "sub_bass", rng, target_dbfs=-23.0, pan=+0.40)
    g02.place_add(buf7, seg_b, 0.15)
    notes7.append(g02.make_note_rec(0, 40 + sh, 0.15, 1.70, "sub_bass", 0, 0.0))
    for si, p in enumerate([47 + sh, 52 + sh, 56 + sh, 59 + sh, 64 + sh]):
        t0 = 0.25 + si * 0.025
        seg, _ = g02.synth_note(p, 1.30 - si * 0.025, "acoustic_guitar", rng, target_dbfs=-25.5, pan=+0.40)
        g02.place_add(buf7, seg, t0)
        notes7.append(g02.make_note_rec(si + 1, p, round(t0, 4), 1.55, "acoustic_guitar", 1, -2.5))
    _fin(
        "M7_07_strum_colocated_octaves", "strum_oct_async", buf7, notes7,
        [{"track_id": 0, "inst_family": "sub_bass"}, {"track_id": 1, "inst_family": "acoustic_guitar"}],
        {"strum_stagger_ms": 25.0, "all_pan": 0.40},
    )

    # M7_08: CTRL — Co-located 25 ms-staggered bright h2-dominant maj7 chord at pan=+0.40 (NO +12 octave!)
    sh = shifts[7]
    n8 = int(round(2.2 * SR))
    buf8 = np.zeros((n8, 2), dtype=np.float64)
    chord8 = [47 + sh, 51 + sh, 54 + sh, 58 + sh]
    notes8 = []
    iso_ratios: List[float] = []
    for si, p8 in enumerate(chord8):
        t0 = 0.25 + si * 0.025
        seg8 = g03._synth_bright_h2_dom(p8, 1.25 - si * 0.025, SR, rng, g01, target_dbfs=-25.0, pan=+0.40, odd_even_spread=0.0)
        iso_ratios.append(float(g03._harmonic_peak_ratio_db(seg8, SR, p8, 0.05, 0.45)))
        g02.place_add(buf8, seg8, t0)
        notes8.append(g02.make_note_rec(si, p8, round(t0, 4), 1.50, "bright_h2_pluck", 0, 0.0))
    _fin(
        "M7_08_ctrl_single_pluck_no_oct_async", "ctrl_staggered_bright_no_oct", buf8, notes8,
        [{"track_id": 0, "inst_family": "bright_h2_pluck"}],
        {
            "h2_minus_h1_db_min": round(min(iso_ratios), 3),
            "h2_minus_h1_db_p1": round(iso_ratios[0], 3),
            "h2_minus_h1_db_p2": round(iso_ratios[1], 3),
            "strum_stagger_ms": 25.0,
            "pan": 0.40,
            "no_octave_pairs": True,
        },
        is_control=True, control_tag="T-G04-M7-NOOCT-ASYNC",
    )

    # M7_09: CTRL — Dedicated active post-RT60 dry rest trap (HARD 0/N; inside IR support crossing 1.0*RT60!)
    sh = shifts[8]
    n9 = int(round(3.2 * SR))
    dry9 = np.zeros((n9, 2), dtype=np.float64)
    notes9 = []
    for ni, p in enumerate([48 + sh, 55 + sh]):
        seg, _ = g02.synth_note(p, 0.40, "clavinet", rng, target_dbfs=-22.5, pan=0.0, rel_tau_s=0.020)
        g02.place_add(dry9, seg, 0.15)
        notes9.append(g02.make_note_rec(ni, p, 0.15, 0.55, "clavinet", 0, 0.0))
    # rt60=1.5 -> ir_len=1.725 s, dry ends 1.00 s -> convolution support ends 2.725 s > 2.55 s
    wet9, rinfo9 = g01.apply_stereo_reverb(dry9, 1.5, -12.0, n9, seed=seed + 7109)
    _fin(
        "M7_09_ctrl_dry_rest_post_rt60", "ctrl_dedicated_post_rt60", wet9, notes9,
        [{"track_id": 0, "inst_family": "clavinet"}],
        {"reverb_rt60_s": 1.5, "wet_db": -12.0, "active_ir_end_s": 2.725, **rinfo9},
        is_control=True, control_tag="T-G04-M7-DRYREST",
        rest_windows_s=[[1.75, 2.55]], rest_class="dedicated_trap",
    )

    # M7_10: CTRL — Sparse 2trk + unpitched percussive bleed (M4_05-style)
    sh = shifts[9]
    n10 = int(round(2.4 * SR))
    buf10 = np.zeros((n10, 2), dtype=np.float64)
    notes10 = []
    nid = 0
    for t0, p in [(0.15, 40 + sh), (1.15, 45 + sh)]:
        seg, _ = g02.synth_note(p, 0.70, "elec_bass", rng, target_dbfs=-24.0, pan=0.0)
        g02.place_add(buf10, seg, t0)
        notes10.append(g02.make_note_rec(nid, p, t0, t0 + 0.70, "elec_bass", 0, 0.0))
        nid += 1
    for t0, p in [(0.60, 60 + sh), (1.60, 63 + sh)]:
        seg, _ = g02.synth_note(p, 0.35, "mk80_ep", rng, target_dbfs=-24.5, pan=+0.35)
        g02.place_add(buf10, seg, t0)
        notes10.append(g02.make_note_rec(nid, p, t0, t0 + 0.35, "mk80_ep", 1, -0.5))
        nid += 1
    for kt in [0.15, 0.65, 1.15, 1.65]:
        g02.place_add(buf10, g02.synth_perc_hit("kick", rng, target_dbfs=-21.0), kt)
    for st_ in [0.40, 0.90, 1.40, 1.90]:
        g02.place_add(buf10, g02.synth_perc_hit("snare", rng, target_dbfs=-22.0), st_)
    for ht in [0.27, 0.52, 0.77, 1.02, 1.27, 1.52, 1.77]:
        g02.place_add(buf10, g02.synth_perc_hit("hihat", rng, target_dbfs=-27.0), ht)
    _fin(
        "M7_10_ctrl_perc_bleed_sparse", "ctrl_perc_bleed_sparse", buf10, notes10,
        [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "mk80_ep"}],
        {"unpitched_perc_present": True},
        is_control=True, control_tag="T-G04-M7-PERCBLEED",
    )

    # M7_11: Sparse 2-track exposed duo (density calibration anchor — probes 1.46x over-prediction)
    sh = shifts[10]
    n11 = int(round(3.2 * SR))
    buf11 = np.zeros((n11, 2), dtype=np.float64)
    notes11 = []
    nid = 0
    for t0, p in [(0.15, 36 + sh), (0.90, 41 + sh), (1.65, 43 + sh), (2.40, 36 + sh)]:
        seg, _ = g02.synth_note(p, 0.55, "elec_bass", rng, target_dbfs=-23.5, pan=-0.20)
        g02.place_add(buf11, seg, t0)
        notes11.append(g02.make_note_rec(nid, p, t0, t0 + 0.55, "elec_bass", 0, 0.0))
        nid += 1
    for t0, p in [(0.50, 60 + sh), (1.25, 63 + sh), (2.00, 67 + sh), (2.70, 62 + sh)]:
        seg, _ = g02.synth_note(p, 0.35, "mk80_ep", rng, target_dbfs=-24.0, pan=+0.45)
        g02.place_add(buf11, seg, t0)
        notes11.append(g02.make_note_rec(nid, p, t0, t0 + 0.35, "mk80_ep", 1, -0.5))
        nid += 1
    _fin(
        "M7_11_sparse_2trk_exposed", "density_sparse_2trk", buf11, notes11,
        [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "mk80_ep"}],
        {"target_density": 1.0, "n_tracks": 2},
    )

    # M7_12: Dense 4-track 6-poly chords (density calibration anchor — probes 0.51x under-prediction)
    sh = shifts[11]
    n12 = int(round(3.2 * SR))
    buf12 = np.zeros((n12, 2), dtype=np.float64)
    notes12 = []
    nid = 0
    chords = [
        (0.15, 0.85, [(36, "elec_bass", 0, 0.0), (48, "warm_pad", 1, -0.55), (55, "warm_pad", 1, -0.55),
                      (60, "mk80_ep", 2, +0.35), (63, "mk80_ep", 2, +0.35), (70, "lead_synth", 3, +0.70)]),
        (1.15, 0.85, [(41, "elec_bass", 0, 0.0), (50, "warm_pad", 1, -0.55), (56, "warm_pad", 1, -0.55),
                      (62, "mk80_ep", 2, +0.35), (65, "mk80_ep", 2, +0.35), (72, "lead_synth", 3, +0.70)]),
        (2.15, 0.80, [(43, "elec_bass", 0, 0.0), (52, "warm_pad", 1, -0.55), (58, "warm_pad", 1, -0.55),
                      (62, "mk80_ep", 2, +0.35), (67, "mk80_ep", 2, +0.35), (74, "lead_synth", 3, +0.70)]),
    ]
    for t0, h, voices in chords:
        for vp, fam, trk, pn in voices:
            p = vp + sh
            seg, _ = g02.synth_note(p, h, fam, rng, target_dbfs=-26.0, pan=pn)
            g02.place_add(buf12, seg, t0)
            notes12.append(g02.make_note_rec(nid, p, t0, t0 + h, fam, trk, 0.0))
            nid += 1
    _fin(
        "M7_12_dense_4trk_6poly", "density_dense_4trk", buf12, notes12,
        [
            {"track_id": 0, "inst_family": "elec_bass"},
            {"track_id": 1, "inst_family": "warm_pad"},
            {"track_id": 2, "inst_family": "mk80_ep"},
            {"track_id": 3, "inst_family": "lead_synth"},
        ],
        {"target_density": 1.0, "n_tracks": 4, "max_poly": 6},
    )
    return out


def build_reverb_sweep(g02: Any, out_dir: Path, seed: int) -> Dict[str, Any]:
    """Build dev-ONLY 72-excerpt plate-reverb pitch x wet-level stress sweep (`2 x 12 x 3`)."""
    SR = int(g02.SR)
    g01 = g02.g01
    adir = out_dir / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 9900)
    records: List[Dict[str, Any]] = []
    for tmpl in ("m206", "r001"):
        for st in range(12):
            for wet_db in (-12.0, -8.0, -5.0):
                eid = f"SW_{tmpl}_st{st:02d}_w{int(abs(wet_db)):02d}"
                if tmpl == "m206":
                    dur_s = 2.6
                    n = int(round(dur_s * SR))
                    dry = np.zeros((n, 2), dtype=np.float64)
                    notes = []
                    for nid, (p, t0, h, pn, trk) in enumerate([
                        (43 + st, 0.15, 1.50, -0.30, 0),
                        (50 + st, 0.15, 0.65, +0.30, 1),
                        (55 + st, 0.95, 0.65, +0.30, 1),
                    ]):
                        seg, _ = g02.synth_note(p, h, "stiff_piano", rng, target_dbfs=-24.0, pan=pn, rel_tau_s=0.028)
                        g02.place_add(dry, seg, t0)
                        notes.append(g02.make_note_rec(nid, p, t0, t0 + h, "stiff_piano", trk, 0.0))
                    rest_w = [[1.85, 2.55]]
                    tracks = [{"track_id": 0, "inst_family": "stiff_piano"}, {"track_id": 1, "inst_family": "stiff_piano"}]
                else:
                    dur_s = 2.5
                    n = int(round(dur_s * SR))
                    dry = np.zeros((n, 2), dtype=np.float64)
                    notes = []
                    for nid, (p, t0, h, fam, pn, trk) in enumerate([
                        (36 + st, 0.12, 1.25, "elec_bass", -0.35, 0),
                        (48 + st, 0.12, 1.25, "warm_pad", -0.55, 1),
                        (55 + st, 0.12, 1.25, "warm_pad", -0.55, 1),
                        (60 + st, 0.50, 0.35, "lead_synth", +0.65, 2),
                        (63 + st, 0.95, 0.35, "lead_synth", +0.65, 2),
                    ]):
                        seg, _ = g02.synth_note(p, h, fam, rng, target_dbfs=-24.0, pan=pn, rel_tau_s=0.030)
                        g02.place_add(dry, seg, t0)
                        notes.append(g02.make_note_rec(nid, p, t0, t0 + h, fam, trk, 0.0))
                    rest_w = [[1.65, 2.45]]
                    tracks = [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "warm_pad"}, {"track_id": 2, "inst_family": "lead_synth"}]
                tmpl_off = 0 if tmpl == "m206" else 500
                wet, rinfo = g01.apply_stereo_reverb(dry, 1.4, wet_db, n, seed=seed + 9000 + tmpl_off + st * 10 + int(abs(wet_db)))
                wet = _norm_peak(wet, fs_ref=float(g01.FS_REF), ceil_db=-1.5)
                rel = f"audio/{eid}.npy"
                fp = out_dir / rel
                np.save(fp, wet.astype(np.float64, copy=False))
                records.append({
                    "excerpt_id": eid, "tier": "SWEEP", "split": "dev_reverb_sweep",
                    "template": tmpl, "shift_semis": st, "wet_db": wet_db,
                    "sample_rate": SR, "num_frames": n, "duration_s": round(n / float(SR), 4),
                    "dbfs_rms": round(g01.rms_dbfs(wet), 3), "dbfs_peak": round(g01.peak_dbfs(wet), 3),
                    "is_control": True, "is_gating": False, "mode": "continuous",
                    "notes": notes, "tracks": tracks,
                    "processing_graph": {"reverb_rt60_s": 1.4, "wet_db": wet_db, **rinfo},
                    "rest_windows_s": rest_w, "rest_class": "mixed_reverb",
                    "audio_relpath": rel, "audio_sha256": sha256_file(fp),
                })
    total_mb = round(sum((out_dir / r["audio_relpath"]).stat().st_size for r in records) / 1e6, 2)
    manifest = {
        "schema": "g04_tier_a_reverb_sweep_v1",
        "seed": seed,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_excerpts": len(records),
        "total_mb": total_mb,
        "records": records,
    }
    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"n": len(records), "total_mb": total_mb, "manifest_sha256": sha256_file(mp)}


def verify_physics_g04(
    records: List[Dict[str, Any]],
    out_dir: Path,
    g02: Any,
    excl_shas: Set[str],
    n_excl_manifests: int = 0,
    min_excl_shas: int = 0,
    sweep_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    base_recs = [r for r in records if r["tier"] not in ("M6", "M7")]
    base_v = g02.verify_physics(base_recs, out_dir)
    checks = dict(base_v["checks"])
    all_pass = bool(base_v["all_pass"])

    def _chk(name: str, ok: bool, detail: Any) -> None:
        nonlocal all_pass
        checks[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            all_pass = False

    _chk("count_56", len(records) == 56, len(records))
    eids = [str(r["excerpt_id"]) for r in records]
    _chk("excerpt_ids_unique", len(set(eids)) == len(eids), f"{len(set(eids))}/{len(eids)}")
    m6 = [r for r in records if r["tier"] == "M6"]
    m7 = [r for r in records if r["tier"] == "M7"]
    _chk("m6_count_8", len(m6) == 8, len(m6))
    _chk("m7_count_12", len(m7) == 12, len(m7))

    m607 = next((r for r in records if r["excerpt_id"] == "M6_07_ctrl_bright_single_no_oct"), None)
    _chk(
        "m6_07_h2_ge_h1_both",
        bool(m607 and float(m607["processing_graph"].get("h2_minus_h1_db_p1", -99)) >= 1.5 and float(m607["processing_graph"].get("h2_minus_h1_db_p2", -99)) >= 1.5),
        {"p1": m607["processing_graph"].get("h2_minus_h1_db_p1"), "p2": m607["processing_graph"].get("h2_minus_h1_db_p2")} if m607 else None,
    )
    if m607 is not None:
        arr07 = np.load(out_dir / m607["audio_relpath"], allow_pickle=False)
        lr07 = float(np.max(np.abs(arr07[:, 0] - arr07[:, 1])))
        _chk("m6_07_strict_l_eq_r", lr07 == 0.0, lr07)
    else:
        _chk("m6_07_strict_l_eq_r", False, "missing")

    m708 = next((r for r in records if r["excerpt_id"] == "M7_08_ctrl_single_pluck_no_oct_async"), None)
    if m708 is not None:
        ps8 = sorted(int(n["pitch_midi"]) for n in m708.get("notes", []))
        has_oct = any(abs(ps8[i] - ps8[j]) == 12 for i in range(len(ps8)) for j in range(i + 1, len(ps8)))
        h2min = float(m708["processing_graph"].get("h2_minus_h1_db_min", -99))
        _chk("m7_08_h2_ge_h1_and_no_oct", (h2min >= 1.5) and (not has_oct) and len(ps8) == 4, {"h2_min": h2min, "has_oct": has_oct, "n": len(ps8)})
    else:
        _chk("m7_08_h2_ge_h1_and_no_oct", False, "missing")

    # Verify M7_09 rest RMS is inside active decaying IR tail (not vacuous digital zero!)
    m709 = next((r for r in records if r["excerpt_id"] == "M7_09_ctrl_dry_rest_post_rt60"), None)
    if m709 is not None:
        arr09 = np.load(out_dir / m709["audio_relpath"], allow_pickle=False)
        t0r, t1r = m709["rest_windows_s"][0]
        seg09 = arr09[int(round(t0r * int(g02.SR))) : int(round(t1r * int(g02.SR)))]
        rms09 = float(g02.g01.rms_dbfs(seg09))
        _chk("m7_09_active_rest_tail_rms", -105.0 <= rms09 <= -45.0, round(rms09, 3))
    else:
        _chk("m7_09_active_rest_tail_rms", False, "missing")

    # Verify rest_class tagging, exact counts (3 dedicated + 8 mixed = 11), twin group, and rest after max offset
    rest_recs = [r for r in records if r.get("rest_windows_s")]
    valid_rc = {"dedicated_trap", "mixed_reverb"}
    bad_rc = [r["excerpt_id"] for r in rest_recs if r.get("rest_class") not in valid_rc]
    ded_ids = {r["excerpt_id"] for r in rest_recs if r.get("rest_class") == "dedicated_trap"}
    mix_ids = {r["excerpt_id"] for r in rest_recs if r.get("rest_class") == "mixed_reverb"}
    _chk("rest_class_all_valid", len(bad_rc) == 0, bad_rc)
    _chk("rest_class_counts_3_8", ded_ids == DEDICATED_REST_IDS and len(mix_ids) == 8, {"ded": len(ded_ids), "mix": len(mix_ids)})
    twins = {r["excerpt_id"]: r.get("rest_twin_group") for r in records if r["excerpt_id"] in SCALE_TWIN_IDS}
    _chk("r0_scale_twins_tagged", twins == SCALE_TWIN_IDS, twins)
    bad_rw = []
    for r in rest_recs:
        max_off = max(float(n["offset_s"]) for n in r.get("notes", []))
        for t0r, t1r in r["rest_windows_s"]:
            if t0r <= max_off + 1e-6 or t1r <= t0r:
                bad_rw.append(r["excerpt_id"])
    _chk("rest_windows_after_max_offset", len(bad_rw) == 0, bad_rw)

    bad_arr = 0
    bad_notes = 0
    total_bytes = 0
    overlap_hits = 0
    seen_shas: Set[str] = set()
    dup_shas = 0
    min_pk_m7 = 999.0
    max_pk_m7 = -999.0
    min_rms_m7 = 999.0
    for r in records:
        p = out_dir / r["audio_relpath"]
        total_bytes += p.stat().st_size
        sh = str(r["audio_sha256"])
        if sh in excl_shas:
            overlap_hits += 1
        if sh in seen_shas:
            dup_shas += 1
        seen_shas.add(sh)
        if r["tier"] in ("M6", "M7"):
            arr = np.load(p, allow_pickle=False)
            pk = float(g02.g01.peak_dbfs(arr))
            rm = float(g02.g01.rms_dbfs(arr))
            if r["tier"] == "M7":
                min_pk_m7 = min(min_pk_m7, pk)
                max_pk_m7 = max(max_pk_m7, pk)
                min_rms_m7 = min(min_rms_m7, rm)
            if arr.dtype != np.float64 or arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)) or pk > -0.1 or pk < -30.0 or rm < -45.0:
                bad_arr += 1
            for n in r.get("notes", []):
                pm = int(n["pitch_midi"])
                if not (21 <= pm <= 108) or float(n["offset_s"]) <= float(n["onset_s"]):
                    bad_notes += 1
    _chk("m6_m7_arrays_clean", bad_arr == 0, {"bad": bad_arr, "m7_pk_range": [round(min_pk_m7, 2), round(max_pk_m7, 2)], "m7_rms_min": round(min_rms_m7, 2)})
    _chk("m6_m7_notes_valid", bad_notes == 0, bad_notes)
    _chk("zero_internal_dup_sha", dup_shas == 0, dup_shas)
    _chk("min_excluded_shas", len(excl_shas) >= min_excl_shas, {"n_excluded_shas": len(excl_shas), "min_required": min_excl_shas})
    _chk("zero_audio_sha_overlap", overlap_hits == 0, overlap_hits)
    total_mb = round(total_bytes / 1e6, 2)
    _chk("disk_under_155MB", total_mb <= 155.0, total_mb)
    if sweep_dir is not None and (sweep_dir / "manifest.json").exists():
        swm = json.loads((sweep_dir / "manifest.json").read_text(encoding="utf-8"))
        sw_recs = swm.get("records", [])
        sw_bad = 0; sw_bytes = 0; sw_shas: Set[str] = set(); sw_dup = 0; sw_ov = 0
        sw_pk_min = 999.0; sw_pk_max = -999.0; sw_rms_min = 999.0
        for sr_rec in sw_recs:
            sp_f = sweep_dir / sr_rec["audio_relpath"]
            sw_bytes += sp_f.stat().st_size
            sh = str(sr_rec["audio_sha256"])
            if sh in sw_shas: sw_dup += 1
            if sh in excl_shas: sw_ov += 1
            sw_shas.add(sh)
            arr = np.load(sp_f, allow_pickle=False)
            pk = float(g02.g01.peak_dbfs(arr)); rm = float(g02.g01.rms_dbfs(arr))
            sw_pk_min = min(sw_pk_min, pk); sw_pk_max = max(sw_pk_max, pk); sw_rms_min = min(sw_rms_min, rm)
            if arr.dtype != np.float64 or arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)) or pk > -0.1 or pk < -30.0 or rm < -45.0:
                sw_bad += 1
        sw_mb = round(sw_bytes / 1e6, 2)
        _chk("sweep_count_72", len(sw_recs) == 72, len(sw_recs))
        _chk("sweep_arrays_clean", sw_bad == 0, {"bad": sw_bad, "pk": [round(sw_pk_min, 2), round(sw_pk_max, 2)], "rms_min": round(sw_rms_min, 2)})
        _chk("sweep_zero_dup_and_overlap", sw_dup == 0 and sw_ov == 0, {"dup": sw_dup, "ov": sw_ov})
        _chk("sweep_under_160MB", sw_mb <= 160.0, sw_mb)
    free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
    _chk("free_disk_ge_10_0GB", free_gb >= 10.0, free_gb)
    return {
        "all_pass": all_pass, "total_mb": total_mb, "free_gb": free_gb,
        "n_excluded_manifests": int(n_excl_manifests), "n_excluded_shas": int(len(excl_shas)),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic G04 Tier A builder (56 excerpts + optional dev reverb sweep).")
    ap.add_argument("--split", choices=["dev", "blind_v4"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None, help="RNG seed (defaults to 20260401 on dev; REQUIRED & distinct on blind_v4).")
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    ap.add_argument("--exclude-shas-json", type=Path, action="append", default=[])
    ap.add_argument("--min-excluded-shas", type=int, default=0)
    ap.add_argument("--verify-physics", action="store_true")
    ap.add_argument("--build-reverb-sweep", type=Path, default=None, help="dev ONLY: output dir for 72-excerpt plate-reverb sweep.")
    args = ap.parse_args()

    if args.split == "dev":
        if args.seed is None:
            args.seed = 20260401
    else:
        if args.seed is None or int(args.seed) in (20260401, 20260402):
            raise ValueError("--split blind_v4 requires an explicit private --seed distinct from public dev seeds (20260401/20260402)!")
    if args.build_reverb_sweep is not None and args.split != "dev":
        raise ValueError("--build-reverb-sweep is permitted strictly on --split dev!")

    g02 = _load_mod("g02_ta_ro", G02_TA_PATH, G02_TA_EXPECTED_SHA)
    g03 = _load_mod("g03_ta_ro", G03_TA_PATH, G03_TA_EXPECTED_SHA)
    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    built = g02.build_all_excerpts(f"g04_{args.split}", args.seed)
    for meta, _ in built:
        meta["split"] = args.split
        meta["source_bank"] = "synthetic_g04"
        if meta.get("rest_windows_s"):
            meta["rest_class"] = "dedicated_trap" if meta["excerpt_id"] in DEDICATED_REST_IDS else "mixed_reverb"
        if meta["excerpt_id"] in SCALE_TWIN_IDS:
            meta["rest_twin_group"] = SCALE_TWIN_IDS[meta["excerpt_id"]]
    m6_built = g03.build_m6_excerpts(g02, args.split, args.seed + 400)
    for meta, _ in m6_built:
        meta["source_bank"] = "synthetic_g04"
    built.extend(m6_built)
    built.extend(build_m7_excerpts(g02, g03, args.split, args.seed))

    records: List[Dict[str, Any]] = []
    tier_counts: Dict[str, int] = {}
    for meta, buf in built:
        rel = f"audio/{meta['excerpt_id']}.npy"
        fpath = args.out_dir / rel
        np.save(fpath, buf.astype(np.float64, copy=False))
        meta["audio_relpath"] = rel
        meta["audio_sha256"] = sha256_file(fpath)
        records.append(meta)
        tier_counts[meta["tier"]] = tier_counts.get(meta["tier"], 0) + 1

    manifest = {
        "schema": "g04_tier_a_manifest_v1",
        "split": args.split,
        "seed": args.seed if args.split == "dev" else "PRIVATE_SEALED",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_excerpts": len(records),
        "tier_counts": tier_counts,
        "records": records,
    }
    mpath = args.out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    msha = sha256_file(mpath)
    wall = round(time.perf_counter() - t0, 2)
    print(f"[build_g04_tier_a] split={args.split} n={len(records)} tiers={tier_counts} wall={wall}s manifest_sha={msha}")

    if args.build_reverb_sweep is not None:
        sw = build_reverb_sweep(g02, args.build_reverb_sweep, args.seed)
        print(f"[build_g04_tier_a] reverb_sweep={sw}")

    if args.verify_physics:
        excl: Set[str] = set()
        for ep in args.exclude_manifest:
            em = json.loads(ep.read_text(encoding="utf-8"))
            for r in em.get("records", []):
                if r.get("audio_sha256"):
                    excl.add(str(r["audio_sha256"]))
        for sp in args.exclude_shas_json:
            sd = json.loads(sp.read_text(encoding="utf-8"))
            vals = sd if isinstance(sd, list) else sd.get("audio_sha256", [])
            for v in vals:
                excl.add(str(v))
        min_req = max(int(args.min_excluded_shas), 1 if args.split == "blind_v4" else 0)
        receipt = verify_physics_g04(
            records, args.out_dir, g02, excl,
            n_excl_manifests=len(args.exclude_manifest) + len(args.exclude_shas_json),
            min_excl_shas=min_req,
            sweep_dir=args.build_reverb_sweep,
        )
        receipt["split"] = args.split
        receipt["manifest_sha256"] = msha
        receipt["utc_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rpath = args.out_dir / "physics_verify_receipt.json"
        rpath.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"[verify_physics_g04] ALL_PASS={receipt['all_pass']} total_mb={receipt['total_mb']} free_gb={receipt['free_gb']}")
        for k, v in receipt["checks"].items():
            if not v["pass"]:
                print(f"  FAIL {k}: {v['detail']}")
        return 0 if receipt["all_pass"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
