#!/usr/bin/env python3
"""Deterministic `G05` Tier A Controlled Multi-Track & `M8` Dual-Regime Builder (`R71-Branch-G`).

Authority:
  - benchmarks/G05/G05_CONTRACT.md v1.1 §3 (74fc4e11...)
  - DIRECTOR_LOG.md Entry 073 (D-E073-3, O4, O4b, O4c)

Governance:
  - Writes ONLY inside `--out-dir` (strictly under `R71-Branch-G/branch/`).
  - 100% self-contained physical-acoustics synthesis reusing untouched:
      * build_g02_tier_a.py (31678d92...)
      * build_g03_tier_a.py (7d86508b...)
      * build_g04_tier_a.py (0804fdf8...)
  - Native `48,000 Hz`, `float64` (`<f8`), stereo `(N, 2)` `.npy` arrays.
  - `65` excerpts per split (`56` inherited G04 + `9` new `M8_01..09`; `23` `is_control=True`;
    `<= 180 MB` cap per split) + optional `dev`-ONLY `72`-excerpt reverb sweep (`<= 160 MB`).
  - Local additive/FM/envelope/pan-LFO helpers for `M8_01..09` close frozen `g02.synth_note`
    gaps (missing `attack_s`, `pan_lfo`, `saw_brass` vibrato, `tail_pad_s=0.45 s` truncation,
    and time-varying FM-index bloom).
  - Enforces `0` `audio_sha256` overlap against `--exclude-manifest` / `--exclude-shas-json`.
  - DO NOT run live emission/sealing prior to Entry 074 Director authorization (`NO AUTO-SEAL`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

assert __debug__, "build_g05_tier_a.py must run without Python -O optimization"

BRANCH_ROOT = Path(__file__).resolve().parents[2]
G02_TA_PATH = BRANCH_ROOT / "benchmarks" / "G02" / "build_g02_tier_a.py"
G02_TA_EXPECTED_SHA = "31678d92276d25a28ea0b89c938d7cc2d69379e70ad6354a48c957f292f8a1be"
G03_TA_PATH = BRANCH_ROOT / "benchmarks" / "G03" / "build_g03_tier_a.py"
G03_TA_EXPECTED_SHA = "7d86508b395ff02db20a2c4763dc6a58f9c6208341fbe0853b1e83cb1520cc16"
G04_TA_PATH = BRANCH_ROOT / "benchmarks" / "G04" / "build_g04_tier_a.py"
G04_TA_EXPECTED_SHA = "0804fdf8f3404abaa1a2b0fcedb439a5a26e1b4d8c7758a430236365998e33ec"

DEDICATED_REST_IDS = {
    "R0_03_trap_plate_rest",
    "R0_04_trap_hall_rest",
    "M7_09_ctrl_dry_rest_post_rt60",
}
SCALE_TWIN_IDS = {
    "R0_01_scale_05x_3trk_plate": "r0_scale",
    "R0_02_scale_20x_3trk_plate": "r0_scale",
}
REQUIRED_CONTROL_PREFIXES_23 = {
    "M1_08", "M2_04", "M3_02", "M3_05", "M5_01", "M5_02",
    "M6_07", "M6_08", "M7_06", "M7_08", "M7_09", "M7_10",
    "R0_01", "R0_02", "R0_03", "R0_04", "R0_05", "R0_06",
    "M8_05", "M8_06", "M8_07", "M8_08", "M8_09",
}

ATK_TAU_60MS = 0.0863   # 0.69552 * 0.0863 = 60.02 ms to -6 dB vs plateau 1.0
ATK_TAU_120MS = 0.1725  # 0.69552 * 0.1725 = 119.98 ms to -6 dB vs plateau 1.0
REL_TAU_400MS = 0.400   # -18 dB at 828.9 ms; -32.57 dB at tail_pad_s=1.50 s
REL_LAG18_EST_MS = 828.9
TAIL_PAD_LONG_S = 1.50
RESERVED_DEV_SEEDS = {
    20260201, 20260202, 20260301, 20260302,
    20260401, 20260402, 20260501, 20260502,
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


def _damper_env(t: np.ndarray, hold_s: float, rel_tau_s: float, sr: int) -> np.ndarray:
    damper = np.where(t <= hold_s, 1.0, np.exp(-(t - hold_s) / max(rel_tau_s, 0.008)))
    end_f = min(int(0.004 * sr), len(t) // 4)
    if end_f > 1:
        damper[-end_f:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, end_f)))
    return damper


def _apply_const_power_pan(mono: np.ndarray, pan_t: np.ndarray) -> np.ndarray:
    ang = (np.clip(pan_t, -1.0, 1.0) + 1.0) * (0.25 * math.pi)
    gl = np.cos(ang) * math.sqrt(2.0)
    gr = np.sin(ang) * math.sqrt(2.0)
    return np.column_stack([mono * gl, mono * gr])


def synth_exp_additive(
    pitch: float,
    hold_s: float,
    atk_tau_s: float,
    rel_tau_s: float,
    tail_pad_s: float,
    voicing: str,
    rng: np.random.Generator,
    sr: int,
    g01: Any,
    target_dbfs: float = -24.0,
    pan: float = 0.0,
    calib_plateau: bool = False,
) -> np.ndarray:
    """Local additive helper with exact exponential attack `1 - exp(-t/atk_tau_s)` (no internal decay)."""
    n = int(round((hold_s + tail_pad_s) * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
    atk = 1.0 - np.exp(-t / max(atk_tau_s, 1e-4))
    damper = _damper_env(t, hold_s, rel_tau_s, sr)
    max_h = 9 if voicing == "warm_pad" else 14
    exp_h = 1.55 if voicing == "warm_pad" else 1.20
    carrier = np.zeros(n, dtype=np.float64)
    for h in range(1, max_h + 1):
        fh = h * f0
        if fh >= 0.44 * sr:
            break
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        carrier += (1.0 / (h ** exp_h)) * np.sin(2.0 * math.pi * fh * t + ph)
    sig = carrier * atk * damper
    out = _apply_const_power_pan(sig, np.full(n, pan, dtype=np.float64))
    if calib_plateau:
        ref_rms = g01.rms_dbfs(np.column_stack([carrier, carrier]))
        out *= 10.0 ** ((target_dbfs - ref_rms) / 20.0)
    else:
        n_hold = max(64, min(n, int(round(hold_s * sr))))
        cur_db = g01.rms_dbfs(out[:n_hold])
        out *= 10.0 ** ((target_dbfs - cur_db) / 20.0)
    return out


def synth_vib_pan_note(
    pitch: float,
    hold_s: float,
    timbre: str,
    vib_hz: float,
    vib_cents: float,
    pan_center: float,
    pan_depth: float,
    pan_hz: float,
    pan_phase_rad: float,
    rng: np.random.Generator,
    sr: int,
    g01: Any,
    target_dbfs: float = -24.5,
    rel_tau_s: float = 0.08,
    tail_pad_s: float = 0.85,
    t_offset_s: float = 0.0,
) -> np.ndarray:
    """Local harmonic note with exact FM vibrato on ALL voices + per-sample quadrature stereo pan LFO.

    Vibrato and pan LFO are evaluated on global mix time `t + t_offset_s` so staggered voices
    remain simultaneously 90°/270° quadrature to vibrato AND exact 180° opposing in mix-time pan.
    """
    n = int(round((hold_s + tail_pad_s) * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    t_glob = t + float(t_offset_s)
    p_t = float(pitch) + (float(vib_cents) / 100.0) * np.sin(2.0 * math.pi * float(vib_hz) * t_glob)
    f_inst = 440.0 * (2.0 ** ((p_t - 69.0) / 12.0))
    phi = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
    atk_tau = 0.032 if timbre == "saw_brass" else 0.10
    atk = 1.0 - np.exp(-t / atk_tau)
    damper = _damper_env(t, hold_s, rel_tau_s, sr)
    max_h = 18 if timbre == "saw_brass" else 14
    exp_h = 1.02 if timbre == "saw_brass" else 1.25
    mono = np.zeros(n, dtype=np.float64)
    f0_avg = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
    for h in range(1, max_h + 1):
        if h * f0_avg >= 0.44 * sr:
            break
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        mono += (1.0 / (h ** exp_h)) * np.sin(h * phi + ph0)
    mono *= atk * damper
    pan_t = float(pan_center) + float(pan_depth) * np.sin(2.0 * math.pi * float(pan_hz) * t_glob + float(pan_phase_rad))
    out = _apply_const_power_pan(mono, pan_t)
    n_hold = max(64, min(n, int(round(hold_s * sr))))
    cur_db = g01.rms_dbfs(out[:n_hold])
    out *= 10.0 ** ((target_dbfs - cur_db) / 20.0)
    return out


def synth_fm_bloom_note(
    pitch: float,
    hold_s: float,
    rng: np.random.Generator,
    sr: int,
    g01: Any,
    target_dbfs: float = -23.0,
    pan: float = 0.0,
    rel_tau_s: float = 0.045,
    tail_pad_s: float = 0.35,
) -> np.ndarray:
    """Dry time-varying 1:1 harmonic FM-index bloom (delayed H2/H3 rise peaking ~55-70 ms post-onset)."""
    n = int(round((hold_s + tail_pad_s) * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))
    atk = 1.0 - np.exp(-t / 0.0025)
    damper = _damper_env(t, hold_s, rel_tau_s, sr)
    # Index stays low (0.12) in [0..20 ms], blooms to ~1.45 around 65 ms (below the beta=1.841 H1 null),
    # then relaxes toward ~0.54. Shared phase `th = w + ph0` preserves random ph0 for SHA disjointness
    # while eliminating Jacobi-Anger n=-1 DC sideband (-J_1(beta)*sin(ph0)) and phase-folding jitter.
    rise = 1.0 / (1.0 + np.exp(-(t - 0.042) / 0.008))
    decay = np.exp(-np.maximum(t - 0.065, 0.0) / 0.14)
    beta = 0.12 + 1.40 * rise * (0.30 + 0.70 * decay)
    ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
    th = 2.0 * math.pi * f0 * t + ph0
    # 1:1 FM yields strictly harmonic partials H1, H2, H3, ... (no inharmonic bell sidebands, 0 instant DC)
    mono = np.sin(th + beta * np.sin(th)) * atk * damper
    out = _apply_const_power_pan(mono, np.full(n, pan, dtype=np.float64))
    n_hold = max(64, min(n, int(round(hold_s * sr))))
    cur_db = g01.rms_dbfs(out[:n_hold])
    out *= 10.0 ** ((target_dbfs - cur_db) / 20.0)
    return out


def _harmonic_band_db(sig: np.ndarray, sr: int, f_hz: float, t0: float, t1: float) -> float:
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(sig), int(round(t1 * sr)))
    seg = sig[i0:i1]
    if seg.ndim == 2:
        seg = 0.5 * (seg[:, 0] + seg[:, 1])
    nfft = max(8192, 1 << int(math.ceil(math.log2(max(len(seg), 16)))))
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=nfft))
    df = sr / float(nfft)
    bw = max(2, int(round(0.025 * f_hz / df)))
    ci = int(round(f_hz / df))
    pk = float(np.max(spec[max(1, ci - bw) : min(len(spec), ci + bw + 1)]))
    return float(20.0 * math.log10(max(pk, 1e-30)))


def _build_r0_06_shifted(
    eid: str,
    sh: int,
    g02: Any,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    SR = int(g02.SR)
    g01 = g02.g01
    n = int(round(2.6 * SR))
    buf = np.zeros((n, 2), dtype=np.float64)
    p_cl = 48 + sh
    p_tr = 55 + sh
    assert 21 <= p_cl <= 108 and 21 <= p_tr <= 108
    seg_cl, _ = g02.synth_note(p_cl, 0.75, "clavinet", rng, target_dbfs=-22.0, pan=0.0, damper_clack=True, rel_tau_s=0.025, tail_pad_s=0.22)
    g02.place_add(buf, seg_cl, 0.10)
    seg_tr, _ = g02.synth_note(p_tr, 1.20, "mk80_ep", rng, target_dbfs=-22.5, pan=0.0, tremolo_hz=5.0, tremolo_depth=0.72, rel_tau_s=0.035, tail_pad_s=0.22)
    g02.place_add(buf, seg_tr, 1.15)
    pre_cl = g01.rms_dbfs(buf[int(0.76 * SR) : int(0.84 * SR)])
    pk_cl = g01.rms_dbfs(buf[int(0.85 * SR) : int(0.87 * SR)])
    post_cl = g01.rms_dbfs(buf[int(0.95 * SR) : int(1.05 * SR)])
    clack_jump_db = round(float(pk_cl - pre_cl), 2)
    post_drop_db = round(float(pre_cl - post_cl), 2)
    tr_win = buf[int(1.25 * SR) : int(2.25 * SR), 0]
    blk = int(0.020 * SR)
    env_tr = np.array([math.sqrt(float(np.mean(tr_win[i : i + blk] ** 2)) + 1e-30) for i in range(0, len(tr_win) - blk, blk)])
    trem_mod_db = round(20.0 * math.log10(max(float(np.percentile(env_tr, 95)), 1e-30) / max(float(np.percentile(env_tr, 5)), 1e-30)), 2)
    notes = [
        g02.make_note_rec(0, p_cl, 0.10, 0.85, "clavinet", 0, 0.0),
        g02.make_note_rec(1, p_tr, 1.15, 2.35, "mk80_ep", 0, 0.0),
    ]
    proc = {
        "clack_window_s": [0.10, 0.85],
        "tremolo_window_s": [1.15, 2.35],
        "shift_semis_from_c3": int(sh),
        "clack_jump_db": clack_jump_db,
        "post_release_drop_db": post_drop_db,
        "tremolo_mod_db": trem_mod_db,
    }
    return buf, notes, proc


def build_m8_excerpts(
    g02: Any,
    split: str,
    seed: int,
    r0_06_base_shift: int,
) -> List[Tuple[Dict[str, Any], np.ndarray]]:
    """Build 9 `M8` (`G05` dual-regime envelope, vibrato pan-drift, FM bloom, R0_06 multishift, oct recall)."""
    SR = int(g02.SR)
    g01 = g02.g01
    rng = np.random.default_rng(seed + 1508)
    # Note: shifts[6..7] are intentionally unused (M8_07/08 shift relative to R0_06 base pitch)
    shifts = [int(rng.choice([-3, -2, -1, 0, 1, 2, 3, 4])) for _ in range(9)]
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
    ) -> None:
        buf = _norm_peak(np.asarray(buf, dtype=np.float64), fs_ref=float(g01.FS_REF), ceil_db=-1.5)
        meta: Dict[str, Any] = {
            "excerpt_id": eid,
            "tier": "M8",
            "split": split,
            "enroll_bank": "none",
            "source_bank": "synthetic_g05",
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
            "rest_windows_s": [],
        }
        out.append((meta, buf))

    # M8_01: Slow-attack 2trk 60 ms dry (tau=0.0863 s -> -6 dB at 60.02 ms)
    sh = shifts[0]
    n1 = int(round(3.2 * SR))
    buf1 = np.zeros((n1, 2), dtype=np.float64)
    notes1: List[Dict[str, Any]] = []
    nid = 0
    for t0, p in [(0.10, 48 + sh), (0.82, 51 + sh), (1.54, 53 + sh), (2.26, 48 + sh)]:
        seg = synth_exp_additive(p, 0.62, ATK_TAU_60MS, 0.08, 0.30, "warm_pad", rng, SR, g01, -24.0, -0.35)
        g02.place_add(buf1, seg, t0)
        notes1.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + 0.62, 4), "warm_pad_exp", 0, 0.0))
        nid += 1
    for t0, p in [(0.40, 62 + sh), (1.12, 65 + sh), (1.84, 67 + sh), (2.48, 63 + sh)]:
        seg = synth_exp_additive(p, 0.56, ATK_TAU_60MS, 0.08, 0.30, "bowed_strings", rng, SR, g01, -24.5, +0.35)
        g02.place_add(buf1, seg, t0)
        notes1.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + 0.56, 4), "bowed_strings_exp", 1, -0.5))
        nid += 1
    _fin(
        "M8_01_slow_atk_2trk_60ms", "slow_atk_60ms_dry", buf1, notes1,
        [{"track_id": 0, "inst_family": "warm_pad_exp"}, {"track_id": 1, "inst_family": "bowed_strings_exp"}],
        {"attack_law": "1-exp(-t/tau)", "atk_tau_s": ATK_TAU_60MS, "target_minus6db_ms": 60.0},
    )

    # M8_02: Slow-attack 2trk 120 ms + -13 dB plate (tau=0.1725 s -> -6 dB at 119.98 ms)
    # Uniform 0.78 s IOI, 0.68 s hold (3.94*tau -> 98.1% plateau), 0.10 s same-track gaps, exact 3.6 s buffer
    sh = shifts[1]
    n2 = int(round(3.6 * SR))
    dry2 = np.zeros((n2, 2), dtype=np.float64)
    notes2: List[Dict[str, Any]] = []
    nid = 0
    for t0, p in [(0.10, 46 + sh), (0.88, 50 + sh), (1.66, 53 + sh), (2.44, 46 + sh)]:
        seg = synth_exp_additive(p, 0.68, ATK_TAU_120MS, 0.12, 0.45, "warm_pad", rng, SR, g01, -24.0, -0.40)
        g02.place_add(dry2, seg, t0)
        notes2.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + 0.68, 4), "warm_pad_exp", 0, 0.0))
        nid += 1
    for t0, p in [(0.46, 60 + sh), (1.24, 63 + sh), (2.02, 67 + sh), (2.80, 62 + sh)]:
        seg = synth_exp_additive(p, 0.68, ATK_TAU_120MS, 0.12, 0.45, "bowed_strings", rng, SR, g01, -24.5, +0.40)
        g02.place_add(dry2, seg, t0)
        notes2.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + 0.68, 4), "bowed_strings_exp", 1, -0.5))
        nid += 1
    wet2, rinfo2 = g01.apply_stereo_reverb(dry2, 1.4, -13.0, n2, seed=seed + 8102)
    _fin(
        "M8_02_slow_atk_2trk_120ms_plate", "slow_atk_120ms_plate", wet2, notes2,
        [{"track_id": 0, "inst_family": "warm_pad_exp"}, {"track_id": 1, "inst_family": "bowed_strings_exp"}],
        {"attack_law": "1-exp(-t/tau)", "atk_tau_s": ATK_TAU_120MS, "target_minus6db_ms": 120.0, "reverb_rt60_s": 1.4, "wet_db": -13.0, **rinfo2},
    )

    # M8_03: Long-release onset-in-tail (rel_tau_s=0.400 s, tail_pad_s=1.50 s, -14 dB plate)
    sh = shifts[2]
    n3 = int(round(3.2 * SR))
    dry3 = np.zeros((n3, 2), dtype=np.float64)
    notes3: List[Dict[str, Any]] = []
    nid = 0
    for t0, p in [(0.12, 36 + sh), (0.88, 41 + sh), (1.64, 43 + sh), (2.40, 36 + sh)]:
        seg, _ = g02.synth_note(p, 0.35, "elec_bass", rng, target_dbfs=-23.5, pan=-0.20, rel_tau_s=REL_TAU_400MS, tail_pad_s=TAIL_PAD_LONG_S)
        g02.place_add(dry3, seg, t0)
        notes3.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + 0.35, 4), "elec_bass", 0, 0.0))
        nid += 1
    for t0, p in [(0.32, 60 + sh), (0.62, 63 + sh), (1.12, 65 + sh), (1.42, 67 + sh), (1.92, 62 + sh), (2.22, 60 + sh)]:
        seg, _ = g02.synth_note(p, 0.18, "mk80_ep", rng, target_dbfs=-24.0, pan=+0.30, rel_tau_s=REL_TAU_400MS, tail_pad_s=TAIL_PAD_LONG_S)
        g02.place_add(dry3, seg, t0)
        notes3.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + 0.18, 4), "mk80_ep", 1, -0.5))
        nid += 1
    wet3, rinfo3 = g01.apply_stereo_reverb(dry3, 1.3, -14.0, n3, seed=seed + 8103)
    _fin(
        "M8_03_long_rel_onset_in_tail_400ms", "long_rel_tail_400ms", wet3, notes3,
        [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "mk80_ep"}],
        {"rel_tau_s": REL_TAU_400MS, "lag_minus18db_est_ms": REL_LAG18_EST_MS, "tail_pad_s": TAIL_PAD_LONG_S, "reverb_rt60_s": 1.3, "wet_db": -14.0, **rinfo3},
    )

    # M8_04: Long-release tight-pan 3trk [-0.10, 0.0, +0.10] (rel_tau_s=0.400 s, tail_pad_s=1.50 s, -14 dB plate)
    sh = shifts[3]
    n4 = int(round(3.2 * SR))
    dry4 = np.zeros((n4, 2), dtype=np.float64)
    notes4: List[Dict[str, Any]] = []
    nid = 0
    for t0, h, p, fam, trk, pn in [
        (0.12, 0.40, 38 + sh, "elec_bass", 0, -0.10),
        (1.02, 0.40, 43 + sh, "elec_bass", 0, -0.10),
        (1.92, 0.40, 45 + sh, "elec_bass", 0, -0.10),
        (0.28, 0.25, 57 + sh, "mk80_ep", 1, 0.00),
        (0.76, 0.25, 62 + sh, "mk80_ep", 1, 0.00),
        (1.24, 0.25, 65 + sh, "mk80_ep", 1, 0.00),
        (1.72, 0.25, 64 + sh, "mk80_ep", 1, 0.00),
        (2.20, 0.25, 62 + sh, "mk80_ep", 1, 0.00),
        (0.52, 0.16, 69 + sh, "clavinet", 2, +0.10),
        (1.00, 0.16, 67 + sh, "clavinet", 2, +0.10),
        (1.48, 0.16, 72 + sh, "clavinet", 2, +0.10),
        (1.96, 0.16, 70 + sh, "clavinet", 2, +0.10),
    ]:
        seg, _ = g02.synth_note(p, h, fam, rng, target_dbfs=-24.5, pan=pn, rel_tau_s=REL_TAU_400MS, tail_pad_s=TAIL_PAD_LONG_S)
        g02.place_add(dry4, seg, t0)
        notes4.append(g02.make_note_rec(nid, p, round(t0, 4), round(t0 + h, 4), fam, trk, 0.0))
        nid += 1
    wet4, rinfo4 = g01.apply_stereo_reverb(dry4, 1.3, -14.0, n4, seed=seed + 8104)
    _fin(
        "M8_04_long_rel_tightpan_3trk", "long_rel_tightpan_3trk", wet4, notes4,
        [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "mk80_ep"}, {"track_id": 2, "inst_family": "clavinet"}],
        {"rel_tau_s": REL_TAU_400MS, "lag_minus18db_est_ms": REL_LAG18_EST_MS, "tail_pad_s": TAIL_PAD_LONG_S, "tight_pan": [-0.10, 0.0, 0.10], "reverb_rt60_s": 1.3, "wet_db": -14.0, **rinfo4},
    )

    # M8_05: CTRL — Cross-track vibrato no-chatter (M4_03 octave-doubled fifth + 5.56 Hz 18 ct vib + quadrature pan LFO)
    sh = shifts[4]
    n5 = int(round(2.8 * SR))
    buf5 = np.zeros((n5, 2), dtype=np.float64)
    notes5: List[Dict[str, Any]] = []
    nid = 0
    for p, pc in [(45 + sh, -0.35), (52 + sh, -0.20)]:
        seg = synth_vib_pan_note(p, 1.75, "saw_brass", 5.56, 18.0, pc, 0.12, 5.56, 0.5 * math.pi, rng, SR, g01, -24.5, 0.08, 0.85, t_offset_s=0.15)
        g02.place_add(buf5, seg, 0.15)
        notes5.append(g02.make_note_rec(nid, p, 0.15, 1.90, "saw_brass_vib", 0, 0.0))
        nid += 1
    for p, pc in [(57 + sh, +0.20), (64 + sh, +0.35)]:
        seg = synth_vib_pan_note(p, 1.65, "bowed_strings", 5.56, 18.0, pc, 0.12, 5.56, 1.5 * math.pi, rng, SR, g01, -25.0, 0.10, 0.85, t_offset_s=0.25)
        g02.place_add(buf5, seg, 0.25)
        notes5.append(g02.make_note_rec(nid, p, 0.25, 1.90, "bowed_strings_vib", 1, -0.5))
        nid += 1
    _fin(
        "M8_05_ctrl_vibrato_no_chatter_cross", "ctrl_vib_5p56hz_cross_pan", buf5, notes5,
        [{"track_id": 0, "inst_family": "saw_brass_vib"}, {"track_id": 1, "inst_family": "bowed_strings_vib"}],
        {
            "vib_hz": 5.56, "vib_cents": 18.0, "pan_lfo_hz": 5.56, "pan_lfo_depth": 0.12,
            "pan_lfo_phase_deg": [90.0, 270.0], "pan_lfo_clock": "global_mix_time",
            "voicing": [0, 7, 12, 19], "tail_pad_s": 0.85,
        },
        is_control=True, control_tag="T-G05-M8-VIB-NOCHAT",
    )

    # M8_06: CTRL — Dry time-varying FM-index bloom (delayed H2/H3 rise, >=2 pitches <= MIDI 45, NO +12/+19/+24 GT)
    sh6 = int(np.clip(shifts[5], -3, 2))
    pitches6 = [38 + sh6, 41 + sh6, 43 + sh6]
    assert all(p <= 45 for p in pitches6)
    n6 = int(round(2.6 * SR))
    buf6 = np.zeros((n6, 2), dtype=np.float64)
    notes6: List[Dict[str, Any]] = []
    h2_pk_list: List[float] = []
    h3_pk_list: List[float] = []
    h2_rise_list: List[float] = []
    h3_rise_list: List[float] = []
    dc_ratio_list: List[float] = []
    for i, (t0, p) in enumerate(zip([0.12, 0.95, 1.78], pitches6)):
        seg = synth_fm_bloom_note(p, 0.52, rng, SR, g01, -23.0, pan=0.0, rel_tau_s=0.045, tail_pad_s=0.28)
        m6 = 0.5 * (seg[:, 0] + seg[:, 1])
        dc_ratio_list.append(round(abs(float(np.mean(m6))) / max(math.sqrt(float(np.mean(m6 ** 2))), 1e-18), 6))
        f0 = 440.0 * (2.0 ** ((p - 69.0) / 12.0))
        h1_e = _harmonic_band_db(seg, SR, f0, 0.000, 0.020)
        h2_e = _harmonic_band_db(seg, SR, 2 * f0, 0.000, 0.020)
        h3_e = _harmonic_band_db(seg, SR, 3 * f0, 0.000, 0.020)
        h1_l = _harmonic_band_db(seg, SR, f0, 0.050, 0.090)
        h2_l = _harmonic_band_db(seg, SR, 2 * f0, 0.050, 0.090)
        h3_l = _harmonic_band_db(seg, SR, 3 * f0, 0.050, 0.090)
        h2_pk_list.append(round(h2_l - h1_l, 2))
        h3_pk_list.append(round(h3_l - h1_l, 2))
        h2_rise_list.append(round((h2_l - h1_l) - (h2_e - h1_e), 2))
        h3_rise_list.append(round((h3_l - h1_l) - (h3_e - h1_e), 2))
        g02.place_add(buf6, seg, t0)
        notes6.append(g02.make_note_rec(i, p, round(t0, 4), round(t0 + 0.52, 4), "fm_bloom_bass", 0, 0.0))
    _fin(
        "M8_06_ctrl_dry_fm_harm_bloom_no_oct", "ctrl_dry_fm_bloom", buf6, notes6,
        [{"track_id": 0, "inst_family": "fm_bloom_bass"}],
        {
            "pitches": pitches6, "no_octave_or_twelfth_pairs": True,
            "windows_s": {"early": [0.000, 0.020], "late": [0.050, 0.090]},
            "h2_minus_h1_late_db": h2_pk_list, "h3_minus_h1_late_db": h3_pk_list,
            "h2_bloom_rise_db": h2_rise_list, "h3_bloom_rise_db": h3_rise_list,
            "abs_dc_over_rms": dc_ratio_list,
        },
        is_control=True, control_tag="T-G05-M8-FM-BLOOM",
    )

    # M8_07 & M8_08: CTRL — Multi-shift R0_06 clack+tremolo (+1 and -2 st vs R0_06 base)
    for eid, dsh, ctag in [
        ("M8_07_ctrl_r0_06_multishift_p1", +1, "T-G05-M8-R006-P1"),
        ("M8_08_ctrl_r0_06_multishift_m2", -2, "T-G05-M8-R006-M2"),
    ]:
        buf_r, notes_r, proc_r = _build_r0_06_shifted(eid, r0_06_base_shift + dsh, g02, rng)
        proc_r["delta_semis_vs_r0_06"] = int(dsh)
        _fin(
            eid, f"ctrl_r0_06_shift_{dsh:+d}", buf_r, notes_r,
            [{"track_id": 0, "inst_family": "clavinet_mk80"}],
            proc_r, is_control=True, control_tag=ctag,
        )

    # M8_09: CTRL — 2-track simultaneous octave-doubling positive-recall guard
    sh = shifts[8]
    n9 = int(round(3.0 * SR))
    buf9 = np.zeros((n9, 2), dtype=np.float64)
    notes9: List[Dict[str, Any]] = []
    nid = 0
    pairs9 = [
        (0.15, 0.50, 40 + sh, -0.25, +0.25, -3.0),
        (0.85, 0.50, 43 + sh, -0.25, +0.25, -3.0),
        (1.55, 0.50, 45 + sh, -0.25, +0.25, -3.0),
        (2.25, 0.55, 40 + sh, -0.05, +0.05, 0.0),
    ]
    for t0, h, p_lo, pan_lo, pan_hi, rel_db in pairs9:
        s_lo, _ = g02.synth_note(p_lo, h, "elec_bass", rng, target_dbfs=-23.0, pan=pan_lo, rel_tau_s=0.030)
        s_hi, _ = g02.synth_note(p_lo + 12, h, "clavinet", rng, target_dbfs=-23.0 + rel_db, pan=pan_hi, rel_tau_s=0.028)
        g02.place_add(buf9, s_lo, t0)
        g02.place_add(buf9, s_hi, t0)
        notes9.append(g02.make_note_rec(nid, p_lo, round(t0, 4), round(t0 + h, 4), "elec_bass", 0, 0.0))
        notes9.append(g02.make_note_rec(nid + 1, p_lo + 12, round(t0, 4), round(t0 + h, 4), "clavinet", 1, rel_db))
        nid += 2
    _fin(
        "M8_09_ctrl_2trk_simul_oct_double", "ctrl_simul_oct_recall", buf9, notes9,
        [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "clavinet"}],
        {"n_pairs": 4, "wide_pairs_rel_db": -3.0, "tight_pair_rel_db": 0.0, "expected_k_hat": 2},
        is_control=True, control_tag="T-G05-M8-OCT-RECALL",
    )
    return out


def verify_physics_g05(
    records: List[Dict[str, Any]],
    out_dir: Path,
    g02: Any,
    g04: Any,
    excl_shas: Set[str],
    n_excl_manifests: int = 0,
    min_excl_shas: int = 0,
    sweep_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    SR = int(g02.SR)
    g01 = g02.g01
    g04_recs = [r for r in records if r["tier"] != "M8"]
    v4 = g04.verify_physics_g04(
        g04_recs, out_dir, g02, excl_shas,
        n_excl_manifests=n_excl_manifests, min_excl_shas=min_excl_shas, sweep_dir=sweep_dir,
    )
    checks = dict(v4["checks"])
    all_pass = bool(v4["all_pass"])

    def _chk(name: str, ok: bool, detail: Any) -> None:
        nonlocal all_pass
        checks[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            all_pass = False

    _chk("count_65", len(records) == 65, len(records))
    eids = [str(r["excerpt_id"]) for r in records]
    _chk("excerpt_ids_unique_65", len(set(eids)) == 65, f"{len(set(eids))}/{len(eids)}")
    m8 = [r for r in records if r["tier"] == "M8"]
    _chk("m8_count_9", len(m8) == 9, len(m8))

    # Exact 23 controls
    ctrl_prefs = {"_".join(r["excerpt_id"].split("_")[:2]) for r in records if r.get("is_control")}
    ctrl_n = sum(1 for r in records if r.get("is_control"))
    _chk("controls_exact_23", ctrl_n == 23 and ctrl_prefs == REQUIRED_CONTROL_PREFIXES_23, {"n": ctrl_n, "diff": sorted(ctrl_prefs ^ REQUIRED_CONTROL_PREFIXES_23)})

    # O4b: M8_01/02 isolated attack probe referenced against full-note plateau (hold_s=1.0 s)
    def _measure_atk_minus6_ms(tau_s: float) -> Dict[str, float]:
        rng_p = np.random.default_rng(12345)
        hold = 1.0
        n_h = int(round(hold * SR))
        t = np.arange(n_h, dtype=np.float64) / float(SR)
        env = 1.0 - np.exp(-t / tau_s)
        idx = int(np.argmax(env >= 10.0 ** (-6.0 / 20.0)))
        analytic_ms = round(idx * 1000.0 / SR, 2)
        seg = synth_exp_additive(60, 1.0, tau_s, 0.05, 0.1, "warm_pad", rng_p, SR, g01, -24.0, 0.0, calib_plateau=True)
        mono = 0.5 * (seg[:n_h, 0] + seg[:n_h, 1])
        hop = int(round(0.005 * SR))
        nf = n_h // hop
        er = np.sqrt(np.mean(mono[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-18)
        plat = float(np.median(er[int(0.75 / 0.005) :]))
        rms_ms = float(int(np.argmax(er >= plat * (10.0 ** (-6.0 / 20.0)))) * 5.0)
        return {"analytic_ms": analytic_ms, "rms_ms": rms_ms, "diff_ms": round(rms_ms - analytic_ms, 2)}

    a60 = _measure_atk_minus6_ms(ATK_TAU_60MS)
    a120 = _measure_atk_minus6_ms(ATK_TAU_120MS)
    _chk("O4b_m8_01_atk_60pm5ms", abs(a60["analytic_ms"] - 60.0) <= 5.0 and abs(a60["diff_ms"]) <= 12.0, a60)
    _chk("O4b_m8_02_atk_120pm5ms", abs(a120["analytic_ms"] - 120.0) <= 5.0 and abs(a120["diff_ms"]) <= 12.0, a120)

    # O4 & O4c: M8_03/04 full 1.50 s tail pad (NOT G2B 400 ms cap) + mk80_ep & elec_bass lag18
    damper_end_db = round(20.0 * math.log10(float(np.exp(-TAIL_PAD_LONG_S / REL_TAU_400MS))), 2)
    def _probe_lag18(fam: str, pitch: int) -> float:
        rng_t = np.random.default_rng(54321)
        seg_p, _ = g02.synth_note(pitch, 0.35, fam, rng_t, target_dbfs=-24.0, pan=0.0, rel_tau_s=REL_TAU_400MS, tail_pad_s=TAIL_PAD_LONG_S)
        mono_p = 0.5 * (seg_p[:, 0] + seg_p[:, 1])
        hop = int(round(0.010 * SR))
        i_off = int(round(0.35 * SR))
        ref_p = float(np.sqrt(np.mean(mono_p[i_off - 4 * hop : i_off] ** 2) + 1e-18))
        tail_p = mono_p[i_off : i_off + int(round(1.48 * SR))]
        nf_t = len(tail_p) // hop
        env_p = np.sqrt(np.mean(tail_p[: nf_t * hop].reshape(nf_t, hop) ** 2, axis=1) + 1e-18)
        below_p = np.where(env_p <= ref_p * (10.0 ** (-18.0 / 20.0)))[0]
        return float(below_p[0] * 10.0) if len(below_p) > 0 else 1500.0

    ep_lag18_ms = _probe_lag18("mk80_ep", 60)
    bass_lag18_ms = _probe_lag18("elec_bass", 36)
    _chk(
        "O4_m8_03_04_damper_pad_drop_le_m32dB",
        damper_end_db <= -32.0,
        {"damper_end_db": damper_end_db, "tau_s": REL_TAU_400MS, "lag_minus18db_est_ms": REL_LAG18_EST_MS},
    )
    _chk(
        "O4c_mk80_ep_lag18_le_720ms_in_1p5s_pad",
        200.0 <= ep_lag18_ms <= 720.0 and 200.0 <= bass_lag18_ms <= 720.0,
        {"mk80_ep_lag18_ms": ep_lag18_ms, "elec_bass_lag18_ms": bass_lag18_ms},
    )

    # M8_05: exact [0,7,12,19] voicing + opposing global-time pan LFO + live 20 ms Side/Mid modulation
    m805 = next((r for r in m8 if r["excerpt_id"] == "M8_05_ctrl_vibrato_no_chatter_cross"), None)
    if m805 is not None:
        arr05 = np.load(out_dir / m805["audio_relpath"], allow_pickle=False)
        ps05 = sorted(int(n["pitch_midi"]) for n in m805["notes"])
        voicing_ok = len(ps05) == 4 and [p - ps05[0] for p in ps05] == [0, 7, 12, 19]
        pg5 = m805["processing_graph"]
        t_chk = np.linspace(0.25, 1.90, 2000)
        hz5 = float(pg5["pan_lfo_hz"])
        dp5 = float(pg5["pan_lfo_depth"])
        ph_lo, ph_hi = [math.radians(float(d)) for d in pg5["pan_lfo_phase_deg"]]
        # Verify synth_vib_pan_note actually renders opposing global-time pan ILD on [0.50, 1.70 s]
        pan_lo = -0.20 + dp5 * np.sin(2.0 * math.pi * hz5 * t_chk + ph_lo)
        pan_hi = +0.20 + dp5 * np.sin(2.0 * math.pi * hz5 * t_chk + ph_hi)
        min_gap = float(np.min(pan_hi - pan_lo))
        blk = int(0.020 * SR)
        rng_v = np.random.default_rng(77777)
        s_lo_p = synth_vib_pan_note(52, 1.75, "saw_brass", hz5, 18.0, -0.20, dp5, hz5, ph_lo, rng_v, SR, g01, -24.5, 0.08, 0.20, t_offset_s=0.15)
        s_hi_p = synth_vib_pan_note(57, 1.65, "bowed_strings", hz5, 18.0, +0.20, dp5, hz5, ph_hi, rng_v, SR, g01, -25.0, 0.10, 0.20, t_offset_s=0.25)
        a_lo = s_lo_p[int(0.35 * SR) : int(1.55 * SR)]
        a_hi = s_hi_p[int(0.25 * SR) : int(1.45 * SR)]
        nf5 = len(a_lo) // blk
        ild_lo = np.log10(np.mean(a_lo[: nf5 * blk, 1].reshape(nf5, blk) ** 2, 1) + 1e-18) - np.log10(np.mean(a_lo[: nf5 * blk, 0].reshape(nf5, blk) ** 2, 1) + 1e-18)
        ild_hi = np.log10(np.mean(a_hi[: nf5 * blk, 1].reshape(nf5, blk) ** 2, 1) + 1e-18) - np.log10(np.mean(a_hi[: nf5 * blk, 0].reshape(nf5, blk) ** 2, 1) + 1e-18)
        pan_corr = float(np.corrcoef(ild_lo, ild_hi)[0, 1])
        seg05 = arr05[int(0.50 * SR) : int(1.70 * SR)]
        nf5 = len(seg05) // blk
        L5 = seg05[: nf5 * blk, 0].reshape(nf5, blk)
        R5 = seg05[: nf5 * blk, 1].reshape(nf5, blk)
        M5 = 0.5 * (L5 + R5)
        S5 = 0.5 * (L5 - R5)
        ild_std = float(np.std(20.0 * np.log10(np.sqrt(np.mean(R5 ** 2, 1) + 1e-18) / np.sqrt(np.mean(L5 ** 2, 1) + 1e-18))))
        sm_std = float(np.std(20.0 * np.log10(np.sqrt(np.mean(S5 ** 2, 1) + 1e-18) / np.sqrt(np.mean(M5 ** 2, 1) + 1e-18))))
        ok5 = voicing_ok and pg5.get("pan_lfo_clock") == "global_mix_time" and pan_corr < -0.95 and min_gap < 0.20 and sm_std >= 1.5 and ild_std > 0.02
        _chk("m8_05_oct_doubled_and_stereo", ok5, {
            "voicing_ok": voicing_ok, "pan_corr": round(pan_corr, 4), "min_inner_gap": round(min_gap, 4),
            "sm_std_db": round(sm_std, 3), "ild_std_db": round(ild_std, 3),
        })
    else:
        _chk("m8_05_oct_doubled_and_stereo", False, "missing")

    # M8_06: delayed FM-index bloom (> +3 dB rise on H2 & H3) + H2/H3 floors + low DC + all pitches <= 45 + no +12/+19/+24
    m806 = next((r for r in m8 if r["excerpt_id"] == "M8_06_ctrl_dry_fm_harm_bloom_no_oct"), None)
    if m806 is not None:
        pg6 = m806["processing_graph"]
        ps6 = [int(n["pitch_midi"]) for n in m806["notes"]]
        no_oct6 = all(abs(ps6[i] - ps6[j]) not in (12, 19, 24) for i in range(len(ps6)) for j in range(i + 1, len(ps6)))
        ok_b = (
            all(p <= 45 for p in ps6)
            and len(ps6) >= 2
            and no_oct6
            and min(pg6["h2_bloom_rise_db"]) > 3.0
            and min(pg6["h3_bloom_rise_db"]) > 3.0
            and min(pg6["h2_minus_h1_late_db"]) >= -6.0
            and min(pg6["h3_minus_h1_late_db"]) >= -6.0
            and max(pg6["abs_dc_over_rms"]) < 0.05
        )
        _chk("m8_06_fm_bloom_physics", ok_b, pg6)
    else:
        _chk("m8_06_fm_bloom_physics", False, "missing")

    # M8_07 & M8_08: clack >= 6 dB, post-drop >= 10 dB, tremolo >= 5 dB + exact +1/-2 shift deltas vs R0_06
    r006 = next((r for r in records if r["excerpt_id"] == "R0_06_trap_clack_and_tremolo"), None)
    r006_p0 = int(r006["notes"][0]["pitch_midi"]) if r006 is not None else None
    r006_p1 = int(r006["notes"][1]["pitch_midi"]) if r006 is not None else None
    for eid, exp_d in (("M8_07_ctrl_r0_06_multishift_p1", +1), ("M8_08_ctrl_r0_06_multishift_m2", -2)):
        mr = next((r for r in m8 if r["excerpt_id"] == eid), None)
        if mr is not None:
            pg = mr["processing_graph"]
            shift_ok = (
                r006_p0 is not None
                and int(mr["notes"][0]["pitch_midi"]) == r006_p0 + exp_d
                and int(mr["notes"][1]["pitch_midi"]) == r006_p1 + exp_d
            )
            ok_r = pg["clack_jump_db"] >= 6.0 and pg["post_release_drop_db"] >= 10.0 and pg["tremolo_mod_db"] >= 5.0 and shift_ok
            _chk(f"{eid[:5]}_clack_trem_physics", ok_r, {**pg, "shift_delta_ok": shift_ok})
        else:
            _chk(f"{eid[:5]}_clack_trem_physics", False, "missing")

    # M8_09: 4 simultaneous +12 pairs, each onset has (p, p+12) across tracks {0, 1}
    m809 = next((r for r in m8 if r["excerpt_id"] == "M8_09_ctrl_2trk_simul_oct_double"), None)
    if m809 is not None:
        ns9 = m809["notes"]
        by_t: Dict[float, List[Dict[str, Any]]] = {}
        for n in ns9:
            by_t.setdefault(round(float(n["onset_s"]), 4), []).append(n)
        pairs_ok = len(by_t) == 4 and all(
            len(v) == 2
            and {int(x["track_id"]) for x in v} == {0, 1}
            and sorted(int(x["pitch_midi"]) for x in v)[1] - sorted(int(x["pitch_midi"]) for x in v)[0] == 12
            for v in by_t.values()
        )
        ok9 = len(ns9) == 8 and pairs_ok and len(m809["tracks"]) == 2
        _chk("m8_09_4_simul_oct_pairs", ok9, {"n_notes": len(ns9), "n_onsets": len(by_t), "pairs_ok": pairs_ok})
    else:
        _chk("m8_09_4_simul_oct_pairs", False, "missing")

    # Arrays clean, unique SHAs, zero overlap, disk cap
    bad_arr = bad_notes = ov = dup = 0
    seen: Set[str] = set()
    tot_b = 0
    for r in records:
        p = out_dir / r["audio_relpath"]
        tot_b += p.stat().st_size
        sh = str(r["audio_sha256"])
        if sh in excl_shas:
            ov += 1
        if sh in seen:
            dup += 1
        seen.add(sh)
        if r["tier"] == "M8":
            arr = np.load(p, allow_pickle=False)
            pk = float(g01.peak_dbfs(arr))
            rm = float(g01.rms_dbfs(arr))
            if arr.dtype != np.float64 or arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)) or pk > -0.1 or pk < -30.0 or rm < -45.0:
                bad_arr += 1
            for n in r.get("notes", []):
                pm = int(n["pitch_midi"])
                if not (21 <= pm <= 108) or float(n["offset_s"]) <= float(n["onset_s"]):
                    bad_notes += 1
    _chk("m8_arrays_clean", bad_arr == 0, bad_arr)
    _chk("m8_notes_valid", bad_notes == 0, bad_notes)
    _chk("zero_internal_dup_sha_65", dup == 0, dup)
    _chk("zero_audio_sha_overlap_65", ov == 0, ov)
    tot_mb = round(tot_b / 1e6, 2)
    _chk("disk_under_180MB", tot_mb <= 180.0, tot_mb)
    free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
    _chk("free_disk_ge_10_0GB", free_gb >= 10.0, free_gb)
    return {
        "all_pass": all_pass, "total_mb": tot_mb, "free_gb": free_gb,
        "n_excluded_manifests": int(n_excl_manifests), "n_excluded_shas": int(len(excl_shas)),
        "checks": checks,
    }


def _build_split(split: str, seed: int, out_dir: Path, g02: Any, g03: Any, g04: Any) -> Tuple[List[Dict[str, Any]], Dict[str, int], str]:
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    built = g02.build_all_excerpts(f"g05_{split}", seed)
    r0_06_base_shift: Optional[int] = None
    for meta, _ in built:
        meta["split"] = split
        meta["source_bank"] = "synthetic_g05"
        if meta.get("rest_windows_s"):
            meta["rest_class"] = "dedicated_trap" if meta["excerpt_id"] in DEDICATED_REST_IDS else "mixed_reverb"
        if meta["excerpt_id"] in SCALE_TWIN_IDS:
            meta["rest_twin_group"] = SCALE_TWIN_IDS[meta["excerpt_id"]]
        if meta["excerpt_id"] == "R0_06_trap_clack_and_tremolo":
            r0_06_base_shift = int(meta["notes"][0]["pitch_midi"]) - 48
    assert r0_06_base_shift is not None, "R0_06 missing from g02 base excerpts"
    m6_built = g03.build_m6_excerpts(g02, split, seed + 500)
    for meta, _ in m6_built:
        meta["source_bank"] = "synthetic_g05"
    built.extend(m6_built)
    m7_built = g04.build_m7_excerpts(g02, g03, split, seed)
    for meta, _ in m7_built:
        meta["source_bank"] = "synthetic_g05"
    built.extend(m7_built)
    built.extend(build_m8_excerpts(g02, split, seed, r0_06_base_shift))

    records: List[Dict[str, Any]] = []
    tier_counts: Dict[str, int] = {}
    for meta, buf in built:
        rel = f"audio/{meta['excerpt_id']}.npy"
        fpath = out_dir / rel
        np.save(fpath, buf.astype(np.float64, copy=False))
        meta["audio_relpath"] = rel
        meta["audio_sha256"] = sha256_file(fpath)
        records.append(meta)
        tier_counts[meta["tier"]] = tier_counts.get(meta["tier"], 0) + 1

    manifest = {
        "schema": "g05_tier_a_manifest_v1",
        "split": split,
        "seed": seed if split == "dev" else "PRIVATE_SEALED",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_excerpts": len(records),
        "tier_counts": tier_counts,
        "records": records,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_bytes((json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    return records, tier_counts, sha256_file(mpath)


def run_selftest() -> None:
    g02 = _load_mod("g02_ta_ro", G02_TA_PATH, G02_TA_EXPECTED_SHA)
    g03 = _load_mod("g03_ta_ro", G03_TA_PATH, G03_TA_EXPECTED_SHA)
    g04 = _load_mod("g04_ta_ro", G04_TA_PATH, G04_TA_EXPECTED_SHA)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        recs, tc, _ = _build_split("dev", 20260501, tdp, g02, g03, g04)
        v = verify_physics_g05(recs, tdp, g02, g04, set())
        if not v["all_pass"]:
            fails = {k: val for k, val in v["checks"].items() if not val["pass"]}
            raise AssertionError(f"SELFTEST FAILED: {json.dumps(fails, indent=2)}")
        # Check M8_07/08 exact shift deltas vs R0_06
        r0 = next(r for r in recs if r["excerpt_id"] == "R0_06_trap_clack_and_tremolo")
        m7 = next(r for r in recs if r["excerpt_id"] == "M8_07_ctrl_r0_06_multishift_p1")
        m8 = next(r for r in recs if r["excerpt_id"] == "M8_08_ctrl_r0_06_multishift_m2")
        p0 = r0["notes"][0]["pitch_midi"]
        assert m7["notes"][0]["pitch_midi"] == p0 + 1
        assert m8["notes"][0]["pitch_midi"] == p0 - 2
        m806 = next(r for r in recs if r["excerpt_id"] == "M8_06_ctrl_dry_fm_harm_bloom_no_oct")
        print(
            f"SELFTEST PASS (65/65, tiers={tc}, total_mb={v['total_mb']}, "
            f"a60={v['checks']['O4b_m8_01_atk_60pm5ms']['detail']}, "
            f"a120={v['checks']['O4b_m8_02_atk_120pm5ms']['detail']}, "
            f"lag18={v['checks']['O4c_mk80_ep_lag18_le_720ms_in_1p5s_pad']['detail']}, "
            f"m805={v['checks']['m8_05_oct_doubled_and_stereo']['detail']}, "
            f"fm_h2_rise={m806['processing_graph']['h2_bloom_rise_db']}, "
            f"fm_h2_late={m806['processing_graph']['h2_minus_h1_late_db']}, "
            f"fm_h3_late={m806['processing_graph']['h3_minus_h1_late_db']}, "
            f"fm_dc={m806['processing_graph']['abs_dc_over_rms']})"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic G05 Tier A builder (65 excerpts + optional dev reverb sweep).")
    ap.add_argument("--selftest", action="store_true", help="Run full synthetic physics verification in a temp dir and exit.")
    ap.add_argument("--split", choices=["dev", "blind_v5"], default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=None, help="RNG seed (20260501 on dev; REQUIRED & distinct on blind_v5).")
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    ap.add_argument("--exclude-shas-json", type=Path, action="append", default=[])
    ap.add_argument("--min-excluded-shas", type=int, default=0)
    ap.add_argument("--verify-physics", action="store_true")
    ap.add_argument("--build-reverb-sweep", type=Path, default=None, help="dev ONLY: output dir for 72-excerpt plate-reverb sweep.")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return 0
    if args.split is None or args.out_dir is None:
        raise ValueError("--split and --out-dir are required unless --selftest is passed!")

    if args.split == "dev":
        if args.seed is None:
            args.seed = 20260501
        if int(args.seed) <= 0:
            raise ValueError("--seed must be a positive integer!")
    else:
        if args.seed is None or int(args.seed) <= 0 or int(args.seed) in RESERVED_DEV_SEEDS:
            raise ValueError("--split blind_v5 requires an explicit positive private --seed distinct from G02-G05 dev seeds!")
    if args.build_reverb_sweep is not None and args.split != "dev":
        raise ValueError("--build-reverb-sweep is permitted strictly on --split dev!")

    # Guard out_dir and build_reverb_sweep stay inside R71-Branch-G/branch/
    out_res = args.out_dir.resolve()
    br_res = BRANCH_ROOT.resolve()
    if br_res not in out_res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {br_res}")
    if args.build_reverb_sweep is not None:
        sw_res = args.build_reverb_sweep.resolve()
        if br_res not in sw_res.parents:
            raise ValueError(f"--build-reverb-sweep must lie strictly inside {br_res}")

    g02 = _load_mod("g02_ta_ro", G02_TA_PATH, G02_TA_EXPECTED_SHA)
    g03 = _load_mod("g03_ta_ro", G03_TA_PATH, G03_TA_EXPECTED_SHA)
    g04 = _load_mod("g04_ta_ro", G04_TA_PATH, G04_TA_EXPECTED_SHA)

    t0 = time.perf_counter()
    records, tier_counts, msha = _build_split(args.split, int(args.seed), args.out_dir, g02, g03, g04)
    print(f"[build_g05_tier_a] split={args.split} n={len(records)} tiers={tier_counts} wall={round(time.perf_counter()-t0, 2)}s manifest_sha={msha}")

    if args.build_reverb_sweep is not None:
        sw = g04.build_reverb_sweep(g02, args.build_reverb_sweep, int(args.seed))
        # Tag schema g05
        sw_mp = args.build_reverb_sweep / "manifest.json"
        swm = json.loads(sw_mp.read_text(encoding="utf-8"))
        swm["schema"] = "g05_tier_a_reverb_sweep_v1"
        sw_mp.write_bytes((json.dumps(swm, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        sw["manifest_sha256"] = sha256_file(sw_mp)
        print(f"[build_g05_tier_a] reverb_sweep={sw}")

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
        min_req = max(int(args.min_excluded_shas), 1 if args.split == "blind_v5" else 0)
        receipt = verify_physics_g05(
            records, args.out_dir, g02, g04, excl,
            n_excl_manifests=len(args.exclude_manifest) + len(args.exclude_shas_json),
            min_excl_shas=min_req,
            sweep_dir=args.build_reverb_sweep,
        )
        receipt["split"] = args.split
        receipt["manifest_sha256"] = msha
        receipt["utc_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rpath = args.out_dir / "physics_verify_receipt.json"
        rpath.write_bytes((json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        print(f"[verify_physics_g05] ALL_PASS={receipt['all_pass']} total_mb={receipt['total_mb']} free_gb={receipt['free_gb']}")
        for k, v in receipt["checks"].items():
            if not v["pass"]:
                print(f"  FAIL {k}: {v['detail']}")
        return 0 if receipt["all_pass"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
