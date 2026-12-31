#!/usr/bin/env python3
"""Deterministic `G03` Tier A Controlled Multi-Track & `F3` Octave/Recurrence Builder (`R71-Branch-G`).

STRICT GOVERNANCE (`G03_CONTRACT.md §3`):
- Writes ONLY inside `--out-dir` (strictly under `R71-Branch-G/branch/`).
- 100% self-contained physical-acoustics synthesis reusing untouched `build_g02_tier_a.py`
  (`0` reads of `AB-Lab`, `external_eval`, `general_separator_bank`, or private directories).
- Native `48,000 Hz`, `float64` (`<f8`), stereo `(N, 2)` `.npy` arrays (`FS_REF = 8388608.0`).
- `44` excerpts per split (`~98 MB` per split; `<= 120 MB` cap):
    * `36` base excerpts (`M1:8, M2:6, M3:6, M4:4, M4_DIAG:2, M5:4, R0:6`) via fresh `G03` RNG seeds.
    * `8` NEW `M6` `F3` probes (`M6_01..08`: octave doubling, sub-octave, tilt contrast, multi-frame
      recurrence natural experiments, and `2` strict no-octave single-instrument controls).
- Enforces `0` `audio_sha256` overlap against any `--exclude-manifest` (e.g. `G02 tier_a_dev` & retired `blind_v2`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import signal

BRANCH_ROOT = Path(__file__).resolve().parents[2]
G02_TA_PATH = BRANCH_ROOT / "benchmarks" / "G02" / "build_g02_tier_a.py"
G02_TA_EXPECTED_SHA = "31678d92276d25a28ea0b89c938d7cc2d69379e70ad6354a48c957f292f8a1be"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_g02_ta() -> Any:
    got = sha256_file(G02_TA_PATH)
    assert got == G02_TA_EXPECTED_SHA, f"G02 Tier A builder SHA drift: {got} != {G02_TA_EXPECTED_SHA}"
    spec = importlib.util.spec_from_file_location("build_g02_tier_a_ro", str(G02_TA_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_g02_tier_a_ro"] = mod
    spec.loader.exec_module(mod)
    return mod


def _apply_tilt(x: np.ndarray, sr: int, kind: str) -> np.ndarray:
    """Zero-phase `sosfiltfilt` spectral tilt applied to isolated pre-placement note buffer (0 leakage before `ton`).

    - `dark`: 4th-order `-24 dB/oct` LPF (`butter(2, 650 Hz)` squared: `-6.0/-24.7/-48.5 dB` @ `0.65/1.3/2.6 kHz`).
    - `bright`: `+17.6 dB` asymptotic high-shelf (`0.25 + 1.65*|H_hp(420 Hz)|^2`, `-12.0` to `+5.6 dB`).
      Note: intentionally keeps `sosfiltfilt` (naive causal `0.25*x + 1.65*sosfilt(butter(2))` creates a `-18.2 dB` phase notch).
    """
    if kind == "dark":
        sos = signal.butter(2, 650.0 / (0.5 * sr), btype="low", output="sos")
        return signal.sosfiltfilt(sos, x, axis=0)
    elif kind == "bright":
        sos = signal.butter(2, 420.0 / (0.5 * sr), btype="high", output="sos")
        return 0.25 * x + 1.65 * signal.sosfiltfilt(sos, x, axis=0)
    raise ValueError(kind)


def _synth_bright_h2_dom(
    pitch: int,
    hold_s: float,
    sr: int,
    rng: np.random.Generator,
    g01: Any,
    target_dbfs: float = -22.0,
    pan: float = 0.0,
    tail_pad_s: float = 0.35,
    odd_even_spread: float = 0.0,
) -> np.ndarray:
    """Single-instrument bright voice with genuine h=2 >= h=1 (+3 dB) and strong odd harmonics (NO k+12 note!)."""
    dur_s = hold_s + tail_pad_s
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
    atk = 1.0 - np.exp(-t / 0.004)
    damper = np.where(t <= hold_s, 1.0, np.exp(-(t - hold_s) / 0.032))
    out = np.zeros((n, 2), dtype=np.float64)
    # Clavinet/harpsichord-like pickup comb: h2 is +3 dB above h1, h3/h5/h7 all physically present
    weights = {1: 0.72, 2: 1.08, 3: 0.68, 4: 0.52, 5: 0.44, 6: 0.30, 7: 0.26, 8: 0.18, 9: 0.15, 10: 0.11, 11: 0.09, 12: 0.07}
    for h, w in weights.items():
        fh = h * f0
        if fh >= 0.44 * sr:
            break
        tau = max(0.18, 1.4 / (1.0 + 0.14 * (h - 1)))
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        s = w * atk * np.exp(-t / tau) * damper * np.sin(2.0 * math.pi * fh * t + ph)
        if odd_even_spread == 0.0:
            out[:, 0] += s
            out[:, 1] += s
        else:
            out[:, 0] += s * (1.0 + odd_even_spread if h % 2 else 1.0 - odd_even_spread)
            out[:, 1] += s * (1.0 - odd_even_spread if h % 2 else 1.0 + odd_even_spread)
    n_hold = max(64, min(n, int(round(hold_s * sr))))
    cur_db = g01.rms_dbfs(out[:n_hold])
    out *= 10.0 ** ((target_dbfs - cur_db) / 20.0)
    if pan != 0.0:
        ang = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * (0.25 * math.pi)
        out[:, 0] *= math.cos(ang) * math.sqrt(2.0)
        out[:, 1] *= math.sin(ang) * math.sqrt(2.0)
    return out


def _harmonic_peak_ratio_db(x: np.ndarray, sr: int, pitch: int, t0: float, t1: float) -> float:
    i0, i1 = int(round(t0 * sr)), int(round(t1 * sr))
    seg = x[i0:i1]
    nfft = max(65536, 1 << int(math.ceil(math.log2(max(len(seg), 1024)))))
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg[:, 0] * win, n=nfft)) ** 2 + np.abs(np.fft.rfft(seg[:, 1] * win, n=nfft)) ** 2
    df = sr / float(nfft)
    f1 = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
    def _pk(f: float) -> float:
        ci = int(round(f / df))
        bw = max(2, int(round(0.02 * f / df)))
        return float(np.max(spec[max(1, ci - bw) : min(len(spec) - 1, ci + bw + 1)]))
    return round(10.0 * math.log10(max(_pk(2.0 * f1), 1e-30) / max(_pk(f1), 1e-30)), 2)


def build_m6_excerpts(g02: Any, split: str, seed: int) -> List[Tuple[Dict[str, Any], np.ndarray]]:
    """Build 8 `M6` (`F3` dense-mix, octave-ambiguity & multi-frame recurrence) excerpts."""
    SR = int(g02.SR)
    g01 = g02.g01
    rng = np.random.default_rng(seed + 777)
    shifts = [int(rng.choice([-3, -2, -1, 0, 1, 2, 3, 4])) for _ in range(8)]
    out: List[Tuple[Dict[str, Any], np.ndarray]] = []

    def _finish(
        eid: str,
        axis_level: str,
        buf: np.ndarray,
        notes: List[Dict[str, Any]],
        tracks: List[Dict[str, Any]],
        proc: Dict[str, Any],
        is_control: bool = False,
        control_tag: Optional[str] = None,
    ) -> None:
        meta = {
            "excerpt_id": eid, "tier": "M6", "split": split,
            "enroll_bank": "none", "source_bank": "synthetic_g03",
            "sample_rate": SR, "num_frames": int(len(buf)),
            "duration_s": round(len(buf) / float(SR), 4),
            "dbfs_rms": round(g01.rms_dbfs(buf), 3),
            "dbfs_peak": round(g01.peak_dbfs(buf), 3),
            "axis_level": axis_level, "is_control": bool(is_control),
            "control_tag": control_tag, "is_gating": True,
            "mode": "continuous", "notes": notes, "tracks": tracks,
            "processing_graph": proc, "rest_windows_s": [],
        }
        out.append((meta, buf))

    # M6_01: True octave doubling (-6 dB upper, distinct timbres, simultaneous + staggered)
    sh = shifts[0]
    buf = np.zeros((int(2.6 * SR), 2), dtype=np.float64)
    p = 48 + sh
    s1, _ = g02.synth_note(p, 1.0, "elec_bass", rng, target_dbfs=-21.0, pan=-0.25)
    s2, _ = g02.synth_note(p + 12, 1.0, "mk80_ep", rng, target_dbfs=-27.0, pan=+0.25)
    s3, _ = g02.synth_note(p + 5, 1.0, "elec_bass", rng, target_dbfs=-21.0, pan=-0.25)
    s4, _ = g02.synth_note(p + 17, 0.85, "mk80_ep", rng, target_dbfs=-27.0, pan=+0.25)
    g02.place_add(buf, s1, 0.15); g02.place_add(buf, s2, 0.15)
    g02.place_add(buf, s3, 1.30); g02.place_add(buf, s4, 1.45)
    _finish("M6_01_oct_double_m6dB", "f3_octave_m6", buf, [
        g02.make_note_rec(0, p, 0.15, 1.15, "elec_bass", 0, 0.0),
        g02.make_note_rec(1, p + 12, 0.15, 1.15, "mk80_ep", 1, -6.0),
        g02.make_note_rec(2, p + 5, 1.30, 2.30, "elec_bass", 0, 0.0),
        g02.make_note_rec(3, p + 17, 1.45, 2.30, "mk80_ep", 1, -6.0),
    ], [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "mk80_ep"}],
       {"sir_upper_db": -6.0})

    # M6_02: True octave doubling (-12 dB upper, same bright family, staggered + simultaneous)
    sh = shifts[1]
    buf = np.zeros((int(2.6 * SR), 2), dtype=np.float64)
    p = 45 + sh
    s1, _ = g02.synth_note(p, 1.0, "clavinet", rng, target_dbfs=-20.0, pan=-0.10)
    s2, _ = g02.synth_note(p + 12, 0.90, "clavinet", rng, target_dbfs=-32.0, pan=+0.10)
    s3, _ = g02.synth_note(p + 7, 1.0, "clavinet", rng, target_dbfs=-20.0, pan=-0.10)
    s4, _ = g02.synth_note(p + 19, 0.85, "clavinet", rng, target_dbfs=-32.0, pan=+0.10)
    g02.place_add(buf, s1, 0.15); g02.place_add(buf, s2, 0.25)
    g02.place_add(buf, s3, 1.30); g02.place_add(buf, s4, 1.30)
    _finish("M6_02_oct_double_m12dB", "f3_octave_m12", buf, [
        g02.make_note_rec(0, p, 0.15, 1.15, "clavinet", 0, 0.0),
        g02.make_note_rec(1, p + 12, 0.25, 1.15, "clavinet", 1, -12.0),
        g02.make_note_rec(2, p + 7, 1.30, 2.30, "clavinet", 0, 0.0),
        g02.make_note_rec(3, p + 19, 1.30, 2.15, "clavinet", 1, -12.0),
    ], [{"track_id": 0, "inst_family": "clavinet"}, {"track_id": 1, "inst_family": "clavinet"}],
       {"sir_upper_db": -12.0})

    # M6_03: True sub-octave doubling (-6 dB lower)
    sh = shifts[2]
    buf = np.zeros((int(2.6 * SR), 2), dtype=np.float64)
    p = 55 + sh
    s1, _ = g02.synth_note(p, 1.0, "stiff_piano", rng, target_dbfs=-21.0, pan=+0.20)
    s2, _ = g02.synth_note(p - 12, 1.0, "sub_bass", rng, target_dbfs=-27.0, pan=-0.20)
    s3, _ = g02.synth_note(p - 2, 1.0, "stiff_piano", rng, target_dbfs=-21.0, pan=+0.20)
    s4, _ = g02.synth_note(p - 14, 1.0, "sub_bass", rng, target_dbfs=-27.0, pan=-0.20)
    g02.place_add(buf, s1, 0.15); g02.place_add(buf, s2, 0.15)
    g02.place_add(buf, s3, 1.30); g02.place_add(buf, s4, 1.30)
    _finish("M6_03_sub_oct_m6dB", "f3_sub_octave_m6", buf, [
        g02.make_note_rec(0, p, 0.15, 1.15, "stiff_piano", 0, 0.0),
        g02.make_note_rec(1, p - 12, 0.15, 1.15, "sub_bass", 1, -6.0),
        g02.make_note_rec(2, p - 2, 1.30, 2.30, "stiff_piano", 0, 0.0),
        g02.make_note_rec(3, p - 14, 1.30, 2.30, "sub_bass", 1, -6.0),
    ], [{"track_id": 0, "inst_family": "stiff_piano"}, {"track_id": 1, "inst_family": "sub_bass"}],
       {"sir_lower_db": -6.0})

    # M6_04: Opposite spectral tilt 4-note dense chord (chord 1 panned +-0.35, chord 2 co-located 0.0/0.0)
    sh = shifts[3]
    buf = np.zeros((int(2.8 * SR), 2), dtype=np.float64)
    chords = [
        (0.15, 1.05, [43 + sh, 50 + sh], [58 + sh, 62 + sh], -0.35, +0.35),
        (1.40, 1.05, [48 + sh, 55 + sh], [60 + sh, 67 + sh], 0.0, 0.0),
    ]
    notes_m4: List[Dict[str, Any]] = []
    nid = 0
    for ton, dur, dark_ps, bright_ps, pan_d, pan_b in chords:
        for dp in dark_ps:
            sd, _ = g02.synth_note(dp, dur, "warm_pad", rng, target_dbfs=-23.0, pan=pan_d)
            sd = _apply_tilt(sd, SR, "dark")
            sd *= 10.0 ** ((-23.0 - g01.rms_dbfs(sd[: int(dur * SR)])) / 20.0)
            g02.place_add(buf, sd, ton)
            notes_m4.append(g02.make_note_rec(nid, dp, ton, ton + dur, "warm_pad_dark", 0, 0.0)); nid += 1
        for bp in bright_ps:
            sb, _ = g02.synth_note(bp, dur, "clavinet", rng, target_dbfs=-23.0, pan=pan_b)
            sb = _apply_tilt(sb, SR, "bright")
            sb *= 10.0 ** ((-23.0 - g01.rms_dbfs(sb[: int(dur * SR)])) / 20.0)
            g02.place_add(buf, sb, ton)
            notes_m4.append(g02.make_note_rec(nid, bp, ton, ton + dur, "clavinet_bright", 1, 0.0)); nid += 1
    _finish("M6_04_tilt_contrast_4note", "f3_tilt_contrast", buf, notes_m4,
            [{"track_id": 0, "inst_family": "warm_pad_dark"}, {"track_id": 1, "inst_family": "clavinet_bright"}],
            {"tilt": "dark_4th_lpf650_m24dboct_vs_bright_highshelf_p17p6db", "chord_pans": [[-0.35, 0.35], [0.0, 0.0]]})

    # M6_05: Recurrence natural experiment (strict co-located pan=0.0; 2 exposed A, 2 exposed B, then 4-note chord!)
    sh = shifts[4]
    buf = np.zeros((int(4.6 * SR), 2), dtype=np.float64)
    a_p1, a_p2 = 46 + sh, 53 + sh
    b_p1, b_p2 = 58 + sh, 62 + sh  # b_p1 = a_p1 + 12 (octave overlap in dense chord!)
    ev_spec = [
        (a_p1, 0.15, 0.60, "odd_reed", 0, 0.0),
        (a_p2, 0.90, 0.60, "odd_reed", 0, 0.0),
        (b_p1, 1.75, 0.60, "saw_brass", 1, 0.0),
        (b_p2, 2.50, 0.60, "saw_brass", 1, 0.0),
        (a_p1, 3.30, 1.00, "odd_reed", 0, 0.0),
        (a_p2, 3.30, 1.00, "odd_reed", 0, 0.0),
        (b_p1, 3.30, 1.00, "saw_brass", 1, 0.0),
        (b_p2, 3.30, 1.00, "saw_brass", 1, 0.0),
    ]
    nm5 = []
    for nid, (pp, ton, dur, fam, tid, pan) in enumerate(ev_spec):
        sg, _ = g02.synth_note(pp, dur, fam, rng, target_dbfs=-23.5, pan=pan)
        g02.place_add(buf, sg, ton)
        nm5.append(g02.make_note_rec(nid, pp, ton, ton + dur, fam, tid, 0.0))
    _finish("M6_05_recurrence_2inst_chord", "f3_recurrence_2inst", buf, nm5,
            [{"track_id": 0, "inst_family": "odd_reed"}, {"track_id": 1, "inst_family": "saw_brass"}],
            {"exposed_a": [0.15, 1.50], "exposed_b": [1.75, 3.10], "combined_chord": [3.30, 4.30]})

    # M6_06: Recurrence natural experiment (3 distinct instruments exposed, then 5-note dense chord!)
    sh = shifts[5]
    buf = np.zeros((int(5.0 * SR), 2), dtype=np.float64)
    p_b = 38 + sh
    p_k1, p_k2 = 50 + sh, 57 + sh  # 50 = p_b + 12
    p_l1, p_l2 = 62 + sh, 65 + sh  # 62 = p_b + 24
    ev6 = [
        (p_b, 0.15, 0.65, "elec_bass", 0, 0.0),
        (p_k1, 1.00, 0.55, "mk80_ep", 1, -0.55),
        (p_k2, 1.65, 0.55, "mk80_ep", 1, -0.55),
        (p_l1, 2.35, 0.45, "clavinet", 2, +0.55),
        (p_b, 3.15, 1.40, "elec_bass", 0, 0.0),
        (p_k1, 3.15, 1.40, "mk80_ep", 1, -0.55),
        (p_k2, 3.15, 1.40, "mk80_ep", 1, -0.55),
        (p_l1, 3.15, 1.40, "clavinet", 2, +0.55),
        (p_l2, 3.15, 1.40, "clavinet", 2, +0.55),
    ]
    nm6 = []
    for nid, (pp, ton, dur, fam, tid, pan) in enumerate(ev6):
        sg, _ = g02.synth_note(pp, dur, fam, rng, target_dbfs=-24.0, pan=pan)
        g02.place_add(buf, sg, ton)
        nm6.append(g02.make_note_rec(nid, pp, ton, ton + dur, fam, tid, 0.0))
    _finish("M6_06_recurrence_3inst_dense", "f3_recurrence_3inst", buf, nm6,
            [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "mk80_ep"}, {"track_id": 2, "inst_family": "clavinet"}],
            {"combined_chord": [3.15, 4.55]})

    # M6_07: CONTROL — Single bright h2-dominant note pair, STRICT L==R (pan=0.0, odd_even_spread=0.0, NO k+12!)
    sh = shifts[6]
    buf = np.zeros((int(2.4 * SR), 2), dtype=np.float64)
    p1, p2 = 46 + sh, 51 + sh
    s1 = _synth_bright_h2_dom(p1, 0.85, SR, rng, g01, target_dbfs=-22.0, pan=0.0, odd_even_spread=0.0)
    s2 = _synth_bright_h2_dom(p2, 0.85, SR, rng, g01, target_dbfs=-22.0, pan=0.0, odd_even_spread=0.0)
    g02.place_add(buf, s1, 0.15); g02.place_add(buf, s2, 1.25)
    h2_r1 = _harmonic_peak_ratio_db(buf, SR, p1, 0.22, 0.85)
    h2_r2 = _harmonic_peak_ratio_db(buf, SR, p2, 1.32, 1.95)
    _finish("M6_07_ctrl_bright_single_no_oct", "f3_ctrl_no_oct", buf, [
        g02.make_note_rec(0, p1, 0.15, 1.00, "bright_h2_dom", 0, 0.0),
        g02.make_note_rec(1, p2, 1.25, 2.10, "bright_h2_dom", 0, 0.0),
    ], [{"track_id": 0, "inst_family": "bright_h2_dom"}],
       {"h2_minus_h1_db": min(h2_r1, h2_r2), "h2_minus_h1_db_p1": h2_r1, "h2_minus_h1_db_p2": h2_r2, "odd_even_spread": 0.0, "strict_l_eq_r": True},
       is_control=True, control_tag="T-G03-BRIGHT-NO-OCT")

    # M6_08: CONTROL — Single instrument plays 2 solo notes then 3-note close triad (pan=0.0, dual-pickup +-0.35 dB odd/even spread!)
    sh = shifts[7]
    buf = np.zeros((int(3.8 * SR), 2), dtype=np.float64)
    p0 = 48 + sh
    ev8 = [
        (p0, 0.15, 0.65),
        (p0 + 3, 1.00, 0.65),
        (p0, 2.00, 1.30),
        (p0 + 3, 2.00, 1.30),
        (p0 + 7, 2.00, 1.30),
    ]
    nm8 = []
    for nid, (pp, ton, dur) in enumerate(ev8):
        sg = _synth_bright_h2_dom(pp, dur, SR, rng, g01, target_dbfs=-24.0, pan=0.0, odd_even_spread=0.02)
        g02.place_add(buf, sg, ton)
        nm8.append(g02.make_note_rec(nid, pp, ton, ton + dur, "bright_h2_dom", 0, 0.0))
    _finish("M6_08_ctrl_solo_then_chord_no_oct", "f3_ctrl_solo_triad", buf, nm8,
            [{"track_id": 0, "inst_family": "bright_h2_dom"}],
            {"solo_window": [0.15, 1.65], "triad_window": [2.00, 3.30], "odd_even_spread": 0.02, "odd_even_ild_db": 0.35},
            is_control=True, control_tag="T-G03-SOLO-TRIAD-NO-OCT")

    return out


def verify_physics_g03(
    records: List[Dict[str, Any]], out_dir: Path, g02: Any, excl_shas: Set[str], n_excl_manifests: int = 0, min_excl_shas: int = 0
) -> Dict[str, Any]:
    base_recs = [r for r in records if r["tier"] != "M6"]
    base_v = g02.verify_physics(base_recs, out_dir)
    checks = dict(base_v["checks"])
    all_pass = bool(base_v["all_pass"])

    def _chk(name: str, ok: bool, detail: Any) -> None:
        nonlocal all_pass
        checks[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            all_pass = False

    _chk("count_44", len(records) == 44, len(records))
    m6 = [r for r in records if r["tier"] == "M6"]
    _chk("m6_count_8", len(m6) == 8, len(m6))
    m607 = next((r for r in m6 if r["excerpt_id"] == "M6_07_ctrl_bright_single_no_oct"), None)
    _chk(
        "m6_07_h2_ge_h1_both",
        bool(
            m607
            and float(m607["processing_graph"].get("h2_minus_h1_db_p1", -99)) >= 1.5
            and float(m607["processing_graph"].get("h2_minus_h1_db_p2", -99)) >= 1.5
        ),
        {
            "p1": m607["processing_graph"].get("h2_minus_h1_db_p1"),
            "p2": m607["processing_graph"].get("h2_minus_h1_db_p2"),
        } if m607 else None,
    )
    if m607 is not None:
        arr07 = np.load(out_dir / m607["audio_relpath"], allow_pickle=False)
        lr07 = float(np.max(np.abs(arr07[:, 0] - arr07[:, 1])))
        _chk("m6_07_strict_l_eq_r", lr07 == 0.0, lr07)
    else:
        _chk("m6_07_strict_l_eq_r", False, "missing")

    bad_m6 = 0
    bad_m6_notes = 0
    total_bytes = 0
    overlap_hits = 0
    for r in records:
        p = out_dir / r["audio_relpath"]
        total_bytes += p.stat().st_size
        if r["audio_sha256"] in excl_shas:
            overlap_hits += 1
        if r["tier"] == "M6":
            arr = np.load(p, allow_pickle=False)
            if arr.dtype != np.float64 or arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)) or g02.g01.peak_dbfs(arr) > -0.1:
                bad_m6 += 1
            for n in r.get("notes", []):
                pm = int(n["pitch_midi"])
                if not (21 <= pm <= 108) or float(n["offset_s"]) <= float(n["onset_s"]):
                    bad_m6_notes += 1
    _chk("m6_arrays_clean", bad_m6 == 0, bad_m6)
    _chk("m6_notes_valid_pitch_and_dur", bad_m6_notes == 0, bad_m6_notes)
    _chk("min_excluded_shas", len(excl_shas) >= min_excl_shas, {"n_excluded_shas": len(excl_shas), "min_required": min_excl_shas})
    _chk("zero_audio_sha_overlap", overlap_hits == 0, overlap_hits)
    total_mb = round(total_bytes / 1e6, 2)
    _chk("disk_under_120MB", total_mb <= 120.0, total_mb)
    free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
    _chk("free_disk_ge_10_0GB", free_gb >= 10.0, free_gb)
    return {
        "all_pass": all_pass, "total_mb": total_mb, "free_gb": free_gb,
        "n_excluded_manifests": int(n_excl_manifests), "n_excluded_shas": int(len(excl_shas)),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "blind_v3"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260301)
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[], help="Optional prior Tier A manifest.json(s) to enforce 0 audio_sha256 overlap.")
    ap.add_argument("--min-excluded-shas", type=int, default=0, help="Require at least this many unique excluded audio SHA-256 digests.")
    ap.add_argument("--verify-physics", action="store_true")
    args = ap.parse_args()

    g02 = _load_g02_ta()
    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    # Pass non-"dev" tag to build_g02_tier_a so G03 dev never reuses G02's hardcoded dev k_shifts!
    built = g02.build_all_excerpts(f"g03_{args.split}", args.seed)
    for meta, _ in built:
        meta["split"] = args.split
        meta["source_bank"] = "synthetic_g03"
    built.extend(build_m6_excerpts(g02, args.split, args.seed))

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
        "schema": "g03_tier_a_manifest_v1",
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
    print(f"[build_g03_tier_a] split={args.split} n={len(records)} tiers={tier_counts} wall={wall}s manifest_sha={msha}")

    if args.verify_physics:
        excl: Set[str] = set()
        for ep in args.exclude_manifest:
            em = json.loads(ep.read_text(encoding="utf-8"))
            for r in em.get("records", []):
                if r.get("audio_sha256"):
                    excl.add(str(r["audio_sha256"]))
        min_req = max(int(args.min_excluded_shas), 1 if args.split == "blind_v3" else 0)
        receipt = verify_physics_g03(
            records, args.out_dir, g02, excl,
            n_excl_manifests=len(args.exclude_manifest),
            min_excl_shas=min_req,
        )
        receipt["split"] = args.split
        receipt["manifest_sha256"] = msha
        receipt["utc_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rpath = args.out_dir / "physics_verify_receipt.json"
        rpath.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"[verify_physics_g03] ALL_PASS={receipt['all_pass']} total_mb={receipt['total_mb']} free_gb={receipt['free_gb']}")
        for k, v in receipt["checks"].items():
            if not v["pass"]:
                print(f"  FAIL {k}: {v['detail']}")
        return 0 if receipt["all_pass"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
