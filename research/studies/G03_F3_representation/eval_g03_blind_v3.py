#!/usr/bin/env python3
"""ONE-SHOT Hermetic `G03 blind_v3` Evaluator (`F-007` · `R71-Branch-G`, Zero-Bank, CPU-Only).

Implements Director Entry 058 (`#426`, unanimous 5/5) & `F007_PRE_BLIND_LOCK.md`:
- `install_audit_guard()` strictly inside `main()` and `_worker_loop()` (`AST top_expr == []`).
- Zero hardcoded private directory paths or literals (`--tier-a-dir` and `--tier-b-dir` required CLI args).
- `allow_pickle=False` on every `np.load`; strict zero-bank in BOTH Phase A and Phase B; blocks retired `G01` & `G02` blind dirs.
- Two-phase hermetic custody:
  * Phase A (`targets_opened=False`): workers receive ONLY sanitized `(key, suite, item_id, sr, scale, audio_abs)`;
    `arrangement_meta.json`, `manifest.json`, `physics_receipt`, `seal_receipt` are blocked inside workers.
    Writes `blind_v3_predictions.json` and `pre_grade_seal.json`.
  * Phase B: re-hashes `blind_v3_predictions.json` against `pre_grade_seal.json`, loads GT, runs sticky `S3a Oracle`
    (`C0_B1`, `C1_v2`, `F3_FRAME`) + `oracle_k` (`forced_k = k_gt`), computes `S1..S5` & `G1..G6` & `4`-branch verdict,
    verifies `PRE == POST` across all tracked SHAs, runs anchored `_zero_leak_scan` (`^g3b_\\d{2}$` + `wb8`),
    writes `g03_blind_v3_results.json`, `recount_receipt.json`, and (live mode only) `blind_v3_retirement_receipt.json`
    (`blind_v3_queries_opened: 1, permanently_retired: true, retries: 0`). Original seal receipts stay untouched.
- Locked arms:
  * `arm1_b1` (+ `[DIAG]` `arm1_b1_k1`)
  * `arm2_b2_c1v2_d15` (+ `[DIAG]` `arm2_s3b`, `arm2_k1`)
  * `arm2_b2_no_async_d15` (`[DIAG-ONLY]`)
  * `arm3_g3s2_f3_frame_d15` (`SOLE HEADLINE CHAMPION`, + `[DIAG]` `arm3_ild_blend`, `arm3_s3b`, `arm3_k1`)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

FS_G03 = 8388608.0
MIDI_KEYS = list(range(21, 109))

EXPECTED_SHAS: Dict[str, str] = {
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "S3b": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "G03_S1": "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7",
    "G03_S2": "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154",
    "eval_g03_dev": "c56b15d4d1bed6513aaa1fe4dd9d4d9f119557fb1c3bdbd9ea644194fafddc91",
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
    "G03_CONTRACT": "d1c876c2c78cf33ef04a966d4a9c1c753f0937ff286395c8fecdcd5f8be0da3c",
    "g03_seal_a": "01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb",
    "g03_seal_b": "242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5",
    "g02_seal_a": "bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4",
    "g02_seal_b": "ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299",
    "blind_manifest_a": "565927d9ec39c5c332a4f4a1d9c98ada923cf22746f09b0ff9f580c5719c7127",
    "blind_manifest_b": "7502b6b84634a87c325c92a035a3840e9a7eac6071850a4160a42e63025b2c36",
}

LOCKED_CFG_DICT: Dict[str, Any] = {
    "g03_s2": {"frame_mode": "f3", "use_s2_d": False, "max_poly": 8},
    "f3_frame": {
        "use_c1": False, "use_a": True, "use_b": True, "use_c": True,
        "use_c_fix1": True, "use_c_fix2": True, "use_c_hik": False,
        "use_d": False, "use_d_og": False, "use_d_tilt": False, "max_poly": 8,
    },
    "s3b_winner": {
        "use_s3a_c1": False, "use_s3b1_anchor": True, "use_s3b2_lockout": False,
        "use_fp1_trem_oct": True, "use_fp2_am_hall": True, "use_fp3_wallach": True,
        "use_fp4_order": True, "use_fp5_bass_rel": True, "max_poly": 8, "f1_variant": "D15",
    },
}

FORBIDDEN_MAIN = (
    "general_separator_bank",
    "external_eval",
    "build_external_eval",
    "g01/tier_a_blind",
    "g01/tier_b",
    "g01/blind_eval",
    "g02/tier_a_blind_v2",
    "g02/tier_b_blind_v2",
    "g02/blind_eval",
    "blind_eval_g02_v2",
    "blind_eval_s3b",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "render_handoff",
    "run_song_pipeline",
)

FORBIDDEN_WORKER_PHASE_A = FORBIDDEN_MAIN + (
    "arrangement_meta.json",
    "manifest.json",
    "physics_receipt",
    "seal_receipt",
    "tier_a_g03_blind_seal",
    "tier_b_g03_blind_seal",
    "exclude_hashes",
    "private_seal",
)

LEAK_STATIC_TOKENS = (
    "custodian_" + "private",
    "general_separator_bank",
    "external_eval",
    "keyscape",
    "trilian",
    "dexed",
    "surge",
    "_tal_",
    "tal-u-no",
    "taluno",
    "spectrasonics",
    "u-he",
    "c:/users",
    "c:\\users",
    "phrase_a",
    "phrase_b",
    "arrangement_meta",
    "mix.wav",
    ".npy",
    "pairing.json",
    "composition.json",
)


def install_audit_guard(forbidden: Sequence[str], tag: str) -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in forbidden:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {bad}")

    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mod(name: str, p: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _paths() -> Dict[str, Path]:
    br = Path(__file__).resolve().parents[2]
    study = br / "studies" / "G03_F3_representation"
    return {
        "br": br,
        "study": study,
        "lock_md": study / "F007_PRE_BLIND_LOCK.md",
        "B1": br / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py",
        "S1b": br / "studies" / "G02_S1_residual_tracker" / "g02_s1_observer.py",
        "S2b": br / "studies" / "G02_S2_track_clustering" / "g02_s2_clusterer.py",
        "S3a": br / "studies" / "G02_S3_dense_representation" / "g02_s3_observer.py",
        "S3b": br / "studies" / "G02_S3_dense_representation" / "g02_s3b_observer.py",
        "G03_S1": study / "g03_s1_observer.py",
        "G03_S2": study / "g03_s2_observer.py",
        "eval_g03_dev": br / "benchmarks" / "G03" / "eval_g03_dev.py",
        "eval_g02_dev": br / "benchmarks" / "G02" / "eval_g02_dev.py",
        "eval_g02_s2": br / "studies" / "G02_S2_track_clustering" / "eval_g02_s2.py",
        "G03_CONTRACT": br / "benchmarks" / "G03" / "G03_CONTRACT.md",
        "g03_seal_a": br / "benchmarks" / "G03" / "tier_a_g03_blind_seal_receipt.json",
        "g03_seal_b": br / "benchmarks" / "G03" / "tier_b_g03_blind_seal_receipt.json",
        "g02_seal_a": br / "benchmarks" / "G02" / "tier_a_g02_blind_seal_receipt.json",
        "g02_seal_b": br / "benchmarks" / "G02" / "tier_b_g02_blind_seal_receipt.json",
    }


def _strip_events(evs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "pitch_midi": int(e["pitch_midi"]),
            "onset_s": float(e["onset_s"]),
            "offset_s": float(e["offset_s"]),
            "track_id": str(e.get("track_id", "track_1")),
        }
        for e in evs
    ]


def _check_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_check_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_check_nonfinite(v) for v in obj)
    return 0


def _binom_ge(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(k, n + 1)) / float(1 << n)


def _binom_le(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(0, k + 1)) / float(1 << n)


def _paired_wtl(a_vals: Sequence[float], b_vals: Sequence[float], eps: float = 1e-12) -> Dict[str, Any]:
    w = sum(1 for x, y in zip(a_vals, b_vals) if x - y > eps)
    l = sum(1 for x, y in zip(a_vals, b_vals) if y - x > eps)
    t = len(a_vals) - w - l
    n = w + l
    if n == 0:
        return {"w": w, "t": t, "l": l, "p1_notie": None, "p2_notie": None}
    p1 = _binom_ge(w, n)
    p2 = min(1.0, 2.0 * min(p1, _binom_le(w, n)))
    return {"w": w, "t": t, "l": l, "p1_notie": round(p1, 6), "p2_notie": round(p2, 6)}


def _event_inv_delta(base_ev: Sequence[Dict[str, Any]], out_ev: Sequence[Dict[str, Any]]) -> float:
    sb = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in base_ev)
    so = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in out_ev)
    if len(sb) != len(so):
        return float("inf")
    md = 0.0
    for a, b in zip(sb, so):
        md = max(md, abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))
    return md


def _same_pitch_overlaps_and_dur(evs: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
    """Return `(n_overlaps, n_nonpos_dur, n_short_lt_40ms)`."""
    by_k: Dict[int, List[Tuple[float, float]]] = {}
    nonpos = 0
    short = 0
    for e in evs:
        on = float(e["onset_s"])
        off = float(e["offset_s"])
        d = off - on
        if d <= 0.0:
            nonpos += 1
        elif d < 0.040 - 1e-12:
            short += 1
        by_k.setdefault(int(e["pitch_midi"]), []).append((on, off))
    ov = 0
    for ivs in by_k.values():
        ivs.sort()
        for i in range(len(ivs) - 1):
            if ivs[i][1] > ivs[i + 1][0] + 1e-12:
                ov += 1
    return ov, nonpos, short


def _check_scale_pair(ea_raw: Sequence[Dict[str, Any]], eb_raw: Sequence[Dict[str, Any]], ari_fn: Any) -> Dict[str, Any]:
    ea = sorted(ea_raw, key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]))
    eb = sorted(eb_raw, key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]))
    if len(ea) != len(eb) or [e["pitch_midi"] for e in ea] != [e["pitch_midi"] for e in eb]:
        return {"events_identical": False, "tracks_exact": False, "track_partition_ari": 0.0, "n_05x": len(ea), "n_20x": len(eb), "max_dt_on": float("inf"), "max_dt_off": float("inf")}
    don = max((abs(x["onset_s"] - y["onset_s"]) for x, y in zip(ea, eb)), default=0.0)
    dof = max((abs(x["offset_s"] - y["offset_s"]) for x, y in zip(ea, eb)), default=0.0)
    ari = float(ari_fn([e["track_id"] for e in ea], [e["track_id"] for e in eb])) if ea else 1.0
    return {
        "events_identical": bool(don < 1e-12 and dof < 1e-12),
        "tracks_exact": [e["track_id"] for e in ea] == [e["track_id"] for e in eb],
        "track_partition_ari": round(ari, 6),
        "max_dt_on": don,
        "max_dt_off": dof,
        "n": len(ea),
    }


def _decompose_ctrl_fps(gt_notes: Sequence[Dict[str, Any]], pred_events: Sequence[Dict[str, Any]], tol_s: float = 0.050) -> Dict[str, int]:
    """Classify unmatched M50 FPs into wrong_pitch / fragmentation / same_pitch_out_of_window."""
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == gp:
                err = abs(float(p["onset_s"]) - gon)
                if err <= tol_s + 1e-9:
                    pairs.append((err, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
    gt_pitches = {int(g["pitch_midi"]) for g in gt_notes}
    wp = frag = oow = 0
    for pi, p in enumerate(pred_events):
        if pi in up:
            continue
        pp = int(p["pitch_midi"])
        pon = float(p["onset_s"])
        if pp not in gt_pitches:
            wp += 1
        elif any(int(g["pitch_midi"]) == pp and float(g["onset_s"]) - 0.050 <= pon <= float(g["offset_s"]) + 0.250 for g in gt_notes):
            frag += 1
        else:
            oow += 1
    return {"tp": len(up), "fp": wp + frag + oow, "wrong_pitch_fp": wp, "fragmentation_fp": frag, "same_pitch_out_of_window_fp": oow}


def _extract_oracle_frames(wav: np.ndarray, sr: int, clusters: Sequence[float], bank: Any) -> List[Dict[str, Any]]:
    dur_total = len(wav) / float(sr)
    out: List[Dict[str, Any]] = []
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_total
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        lo_t = min(tc + 0.025, max(0.0, dur_total - 0.01))
        hi_t = max(lo_t, t_hi)
        c_pts = np.unique(np.clip(np.linspace(lo_t, hi_t, 3), 0.0, max(0.0, dur_total - 0.01)) * sr).astype(np.int64)
        wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if dur < 0.65 else None
        ex = bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
        t_sp = float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0
        out.append({
            "v6": np.mean(ex["V_mr"], axis=0),
            "p_raw_db": np.median(ex["P_raw_db"], axis=0),
            "tbcr_db": np.median(ex["TBCR_db"], axis=0),
            "f_peak_h1": ex["f_peak_h1"],
            "h1_is_peak": ex["h1_is_peak"],
            "mod_band_db": ex["mod_band_db"],
            "n_frames": max(1, int(len(c_pts))),
            "t_span": t_sp,
        })
    return out


def _worker_loop(wid: int, obs_path_str: str, items: List[Dict[str, Any]], cmd_q: Any, res_q: Any) -> None:
    install_audit_guard(FORBIDDEN_WORKER_PHASE_A, f"BLIND_V3_W{wid}")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"

    obs = load_mod("g03_s2_obs_bw", Path(obs_path_str))
    par = obs.load_parents(verify_sha=True)
    b1 = par["b1"]
    s1b = par["s1b"]
    s2b = par["s2b"]
    s3a = par["s3a"]
    s3b = par["s3b"]
    g03_s1 = par["g03_s1"]
    s1_par = {"b1": b1, "s3a": s3a}

    # Explicit locked config assertions inside EVERY worker
    f3_frame_cfg = obs.make_f3_frame_cfg(g03_s1, max_poly=8)
    s3b_win_cfg = obs.make_winner_s3b_cfg(s3b, use_s3a_c1=False, max_poly=8)
    cfg_b2 = obs.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8)
    cfg_na = obs.G03S2Config(frame_mode="s3a_no_async", use_s2_d=False, max_poly=8)
    cfg_fr = obs.G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)
    assert f3_frame_cfg.use_a and f3_frame_cfg.use_b and f3_frame_cfg.use_c and f3_frame_cfg.use_c_fix1 and f3_frame_cfg.use_c_fix2
    assert (not f3_frame_cfg.use_c_hik) and (not f3_frame_cfg.use_d_og) and (not f3_frame_cfg.use_d) and (not f3_frame_cfg.use_c1)
    assert (not s3b_win_cfg.use_s3b2_lockout) and s3b_win_cfg.f1_variant == "D15" and int(s3b_win_cfg.max_poly) == 8
    assert cfg_fr.frame_mode == "f3" and (not cfg_fr.use_s2_d) and int(cfg_fr.max_poly) == 8

    # Separate B1 banks/cals (exact parity with Phase 0b / F-006) + native G03 banks/cals
    bank48_b1 = b1.MultiResParsevalBankS3(sr=48000)
    cal48_b1 = b1.calibrate_s3_zero_shot(bank48_b1)
    bank441_b1 = b1.MultiResParsevalBankS3(sr=44100)
    cal441_b1 = b1.calibrate_s3_zero_shot(bank441_b1)
    cals = obs.build_calibrations(par)
    N_B = int(b1.N_B)
    centers_hz = np.asarray(b1.S3_CENTERS, dtype=np.float64)

    store: Dict[str, Dict[str, Any]] = {}
    for it in items:
        key = str(it["key"])
        ap = Path(it["audio_abs"])
        sr = int(it["sr"])
        scale = float(it["scale"])
        if ap.suffix.lower() == ".npy":
            wav = np.load(ap, allow_pickle=False).astype(np.float64, copy=False) * scale
        else:
            w_raw, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
            assert int(sr_in) == sr
            wav = (np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]) * scale
        bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
        bs3, cs3 = (cals["bank48"], cals["cal48"]) if sr == 48000 else (cals["bank441"], cals["cal441"])
        fe = s1b.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
        fe10 = s3b.extract_10ms_stereo_front_end(bs3, wav, b1._bloch6_from_z, N_B, hop_s=0.010)
        store[key] = {"wav": wav, "sr": sr, "bb1": bb1, "cb1": cb1, "bs3": bs3, "cs3": cs3, "fe": fe, "fe10": fe10}

    res_q.put(("READY", wid, len(store)))

    while True:
        msg = cmd_q.get()
        op = msg[0]
        if op == "STOP":
            break
        elif op == "PHASE_A_INFER":
            rows: List[Tuple[str, Dict[str, Any]]] = []
            for it in items:
                key = str(it["key"])
                st = store[key]
                wav, sr, bb1, cb1, bs3, cs3, fe, fe10 = st["wav"], st["sr"], st["bb1"], st["cb1"], st["bs3"], st["cs3"], st["fe"], st["fe10"]

                # Arm 1: B1
                t0 = time.perf_counter()
                ev_b1_raw, _ = b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
                ev_b1 = _strip_events(ev_b1_raw)
                w_b1 = round(time.perf_counter() - t0, 2)

                # Arm 2: B2 (C1_v2 + S3b-3b + S2b D15)
                t0 = time.perf_counter()
                ev_b2_s3b, _, dg_b2 = obs.run_g03s2_track(wav, bs3, cs3, cfg_b2, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
                cl_b2, inv_b2 = obs.cluster_events_s2b(wav, ev_b2_s3b, bs3, cs3, par, fe=fe, variants=("D15",))
                ev_b2_d15 = cl_b2["D15"]
                w_b2 = round(time.perf_counter() - t0, 2)

                # Arm 2 [DIAG]: B2 no_async
                t0 = time.perf_counter()
                ev_na_s3b, _, dg_na = obs.run_g03s2_track(wav, bs3, cs3, cfg_na, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
                cl_na, inv_na = obs.cluster_events_s2b(wav, ev_na_s3b, bs3, cs3, par, fe=fe, variants=("D15",))
                ev_na_d15 = cl_na["D15"]
                w_na = round(time.perf_counter() - t0, 2)

                # Arm 3: SOLE HEADLINE CHAMPION (F3_FRAME + S3b-3b + S2b D15) + cached [DIAG] ild_blend
                t0 = time.perf_counter()
                ev_f3_s3b, _, dg_f3 = obs.run_g03s2_track(wav, bs3, cs3, cfg_fr, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
                feats_f3 = s2b.extract_event_features(
                    wav=wav, sr=sr, events=ev_f3_s3b, bank=bs3, cal=cs3,
                    centers_hz=centers_hz, fe=fe,
                    extract_fe_fn=s1b.extract_bloch6_temporal_front_end,
                    hop_s=0.020, also_admission=True,
                ) if ev_f3_s3b else None
                if feats_f3 is not None:
                    ev_f3_d15_r, _ = s3b.run_s2b_variant(ev_f3_s3b, feats_f3, "D15", s2b, forced_k=None)
                    ev_f3_ild_r, _ = s3b.run_s2b_variant(ev_f3_s3b, feats_f3, "ild_blend", s2b, forced_k=None)
                    ev_f3_d15 = _strip_events(ev_f3_d15_r)
                    ev_f3_ild = _strip_events(ev_f3_ild_r)
                else:
                    ev_f3_d15, ev_f3_ild = [], []
                inv_f3 = max(_event_inv_delta(ev_f3_s3b, ev_f3_d15), _event_inv_delta(ev_f3_s3b, ev_f3_ild))
                w_f3 = round(time.perf_counter() - t0, 2)

                assert max(inv_b2, inv_na, inv_f3) == 0.0, f"F1 invariance violation on {key}"
                st["ev_f3_s3b"] = ev_f3_s3b
                st["feats_f3"] = feats_f3

                rows.append((key, {
                    "arm1_b1": ev_b1,
                    "arm2_s3b": ev_b2_s3b,
                    "arm2_b2_c1v2_d15": ev_b2_d15,
                    "arm2_b2_no_async_d15": ev_na_d15,
                    "arm3_s3b": ev_f3_s3b,
                    "arm3_g3s2_f3_frame_d15": ev_f3_d15,
                    "arm3_ild_blend": ev_f3_ild,
                    "wall_s": {"b1": w_b1, "b2": w_b2, "no_async": w_na, "f3": w_f3},
                    "proxy_f3": dict(dg_f3["proxy"]),
                    "proxy_na": dict(dg_na["proxy"]),
                    "tracker_f3": {k: int(v) for k, v in dg_f3["tracker"].items() if isinstance(v, (int, np.integer))},
                }))
                if it["suite"] == "TB":
                    print(f"  [Phase A W{wid:02d}] {key} wall b1={w_b1}s b2={w_b2}s na={w_na}s f3={w_f3}s", flush=True)
            res_q.put(("PHASE_A_DONE", wid, rows))

        elif op == "PHASE_B_ORACLE":
            batch: Dict[str, Dict[str, Any]] = msg[1]
            b_rows: List[Tuple[str, Dict[str, Any]]] = []
            for it in items:
                key = str(it["key"])
                st = store[key]
                info = batch[key]
                clusters = info["clusters"]
                k_gt = int(info["k_gt"])
                run_ok = bool(info["run_oracle_k"])

                wav, sr, bb1, cb1, bs3, cs3 = st["wav"], st["sr"], st["bb1"], st["cb1"], st["bs3"], st["cs3"]
                frs_b1 = _extract_oracle_frames(wav, sr, clusters, bb1)
                frs_s3 = _extract_oracle_frames(wav, sr, clusters, bs3)

                sc_b1 = np.zeros((len(clusters), 88), dtype=np.float64)
                sc_c1 = np.zeros((len(clusters), 88), dtype=np.float64)
                sc_f3 = np.zeros((len(clusters), 88), dtype=np.float64)
                for ci in range(len(clusters)):
                    fb = frs_b1[ci]
                    _, sb, _ = b1.infer_frame_s3a(
                        fb["v6"], fb["p_raw_db"], fb["tbcr_db"], fb["f_peak_h1"], cb1,
                        h1_is_peak=fb["h1_is_peak"], mod_band_db=fb["mod_band_db"],
                    )
                    sc_b1[ci] = sb
                    fs = frs_s3[ci]
                    _, s1c, _ = s3a.infer_frame_g02s3a(
                        fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cs3,
                        h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                        cfg=s3a.DEFAULT_CFG, n_frames=fs["n_frames"], t_span=fs["t_span"],
                    )
                    sc_c1[ci] = s1c
                    _, sf3, _ = g03_s1.infer_frame_g03s1(
                        fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cs3,
                        cfg=f3_frame_cfg, h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                        n_frames=fs["n_frames"], t_span=fs["t_span"], parents=s1_par, return_meta=False,
                    )
                    sc_f3[ci] = sf3

                ok_rec: Optional[Dict[str, int]] = None
                if run_ok and k_gt >= 2 and st["feats_f3"] is not None and len(st["ev_f3_s3b"]) >= k_gt:
                    _, dgo = s3b.run_s2b_variant(st["ev_f3_s3b"], st["feats_f3"], "D15", s2b, forced_k=k_gt)
                    ok_rec = {"k_hat": int(dgo.get("k_hat", 0)), "m_nodes": int(dgo.get("m_nodes", k_gt)), "k_gt": k_gt}

                b_rows.append((key, {
                    "sc_b1": sc_b1,
                    "sc_c1": sc_c1,
                    "sc_f3": sc_f3,
                    "oracle_k_arm3": ok_rec,
                }))
                if it["suite"] == "TB":
                    print(f"  [Phase B W{wid:02d}] {key} clusters={len(clusters)} ok={ok_rec}", flush=True)
            res_q.put(("PHASE_B_DONE", wid, b_rows))


def _zero_leak_scan(
    texts: Dict[str, str],
    dynamic_secrets: Sequence[str],
    private_dir_tokens: Sequence[str],
    patch_name_secrets: Sequence[str],
) -> List[Dict[str, str]]:
    hits: List[Dict[str, str]] = []
    dyn_low = sorted({str(s).strip().lower() for s in dynamic_secrets if s and len(str(s).strip()) >= 6})
    pnm_low = sorted({str(s).strip().lower() for s in patch_name_secrets if s and len(str(s).strip()) >= 8})
    pnm_pats = [(tok, re.compile(r"(?<![a-z0-9])" + re.escape(tok) + r"(?![a-z0-9])")) for tok in pnm_low]
    priv_low = sorted({str(s).replace("\\", "/").strip().lower() for s in private_dir_tokens if s and len(str(s).strip()) >= 4})
    for fname, txt in texts.items():
        tl = txt.lower()
        for tok in LEAK_STATIC_TOKENS:
            if tok in tl:
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8]
                hits.append({"file": fname, "kind": "static", "token_sha8": th})
        for tok in priv_low:
            if tok in tl:
                hits.append({"file": fname, "kind": "private_path", "len": str(len(tok))})
        for tok in dyn_low:
            if tok in tl:
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10]
                hits.append({"file": fname, "kind": "dynamic_secret", "sha10": th})
        for tok, pat in pnm_pats:
            if pat.search(tl):
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10]
                hits.append({"file": fname, "kind": "dynamic_patch_name", "sha10": th})
    return hits


def _agg_tb_slice(rows: Sequence[Dict[str, Any]], ora_map: Dict[str, float]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}

    def _m(k: str) -> Optional[float]:
        vs = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.mean(vs)), 4) if vs else None

    m50_s = float(np.mean([r["m50_snd"] for r in rows]))
    m100_s = float(np.mean([r["m100_snd"] for r in rows]))
    m50_o = float(np.mean([r["m50_oct_sec"] for r in rows]))
    m50_r = float(np.mean([r["m50_raw"] for r in rows]))
    ora_vals = [ora_map.get(r["arrangement_id"], 0.0) for r in rows]
    ora_mean = float(np.mean(ora_vals)) if ora_vals else 0.0
    ratios = [r["m50_snd"] / ora_map[r["arrangement_id"]] for r in rows if ora_map.get(r["arrangement_id"], 0.0) > 0.0]
    return {
        "n": len(rows),
        "total_gt": int(sum(r["n_gt"] for r in rows)),
        "total_pred": int(sum(r["n_pred"] for r in rows)),
        "m50_raw": round(m50_r, 4),
        "m50_snd": round(m50_s, 4),
        "m50_snd_dbl": _m("m50_snd_dbl"),
        "m50_oct_sec": round(m50_o, 4),
        "oct_gap_50_sec_vs_snd": round(m50_o - m50_s, 4),
        "oct_gap_50_sec_vs_raw": round(m50_o - m50_r, 4),
        "r50_faithful_trk": _m("r50_faithful_trk"),
        "m100_snd": round(m100_s, 4),
        "m100_minus_m50_snd": round(m100_s - m50_s, 4),
        "off50_snd": _m("off50_snd"),
        "fr100_snd": _m("fr100_snd"),
        "track_f1_raw": _m("track_f1_raw"),
        "track_f1_snd": _m("track_f1_snd"),
        "id_switches_snd": int(sum(r["id_switches_snd"] for r in rows)),
        "ari_snd": _m("ari_snd"),
        "exact_k": f"{sum(int(r['exact_k']) for r in rows)}/{len(rows)}",
        "mean_k_hat": round(float(np.mean([r["k_hat"] for r in rows])), 2),
        "mean_k_gt": round(float(np.mean([r["k_gt"] for r in rows])), 2),
        "density_mean": round(float(np.mean([r["density"] for r in rows])), 4),
        "dens_min": round(float(min(r["density"] for r in rows)), 3),
        "dens_max": round(float(max(r["density"] for r in rows)), 3),
        "cap_own_ora_ratio_of_means": round(m50_s / ora_mean, 4) if ora_mean > 0.0 else 0.0,
        "cap_own_ora_mean_of_ratios": round(float(np.mean(ratios)), 4) if ratios else 0.0,
    }


def _agg_ora_slice(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out: Dict[str, Any] = {"n": len(rows)}
    for m in ("raw", "snd", "snd_dbl", "oct"):
        out[f"{m}_f1"] = round(float(np.mean([r[m]["f1"] for r in rows])), 4)
        out[f"{m}_p"] = round(float(np.mean([r[m]["prec"] for r in rows])), 4)
        out[f"{m}_r"] = round(float(np.mean([r[m]["rec"] for r in rows])), 4)
        if m != "oct":
            out[f"{m}_auroc"] = round(float(np.mean([r[m]["auroc"] for r in rows])), 4)
            out[f"{m}_prauc"] = round(float(np.mean([r[m]["pr_auc"] for r in rows])), 4)
    fvs = [r["faithful_trk_rec"] for r in rows if r.get("faithful_trk_rec") is not None]
    out["faithful_trk_rec"] = round(float(np.mean(fvs)), 4) if fvs else None
    return out


def main() -> int:
    install_audit_guard(FORBIDDEN_MAIN, "BLIND_V3_MAIN")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_all = time.perf_counter()

    P = _paths()
    ap = argparse.ArgumentParser(description="ONE-SHOT hermetic G03 blind_v3 evaluator (F-007).")
    ap.add_argument("--tier-a-dir", type=Path, required=True, help="Path to Tier A G03 directory.")
    ap.add_argument("--tier-b-dir", type=Path, required=True, help="Path to Tier B G03 directory.")
    ap.add_argument("--out-dir", type=Path, default=P["study"] / "blind_eval_g03_v3")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--expected-lock-sha", type=str, default="", help="Optional expected SHA-256 of F007_PRE_BLIND_LOCK.md.")
    ap.add_argument("--dev-smoke", action="store_true", help="Smoke mode on public dev: skips sealed manifest SHA checks, blind_v3_queries_opened=0, no retirement receipt.")
    ap.add_argument("--smoke-limit-a", type=int, default=0, help="Only with --dev-smoke.")
    ap.add_argument("--smoke-limit-b", type=int, default=0, help="Only with --dev-smoke.")
    args = ap.parse_args()

    if (args.smoke_limit_a > 0 or args.smoke_limit_b > 0) and not args.dev_smoke:
        raise ValueError("--smoke-limit-* requires --dev-smoke!")

    ta_dir = args.tier_a_dir.resolve()
    tb_dir = args.tier_b_dir.resolve()
    ta_man_p = ta_dir / "manifest.json"
    tb_man_p = tb_dir / "manifest.json"

    tracked_files: Dict[str, Path] = {
        "eval_g03_blind_v3": Path(__file__).resolve(),
        "F007_PRE_BLIND_LOCK": P["lock_md"],
        "B1": P["B1"], "S1b": P["S1b"], "S2b": P["S2b"], "S3a": P["S3a"], "S3b": P["S3b"],
        "G03_S1": P["G03_S1"], "G03_S2": P["G03_S2"],
        "eval_g03_dev": P["eval_g03_dev"],
        "eval_g02_dev": P["eval_g02_dev"],
        "eval_g02_s2": P["eval_g02_s2"],
        "G03_CONTRACT": P["G03_CONTRACT"],
        "g03_seal_a": P["g03_seal_a"],
        "g03_seal_b": P["g03_seal_b"],
        "g02_seal_a": P["g02_seal_a"],
        "g02_seal_b": P["g02_seal_b"],
        "manifest_a": ta_man_p,
        "manifest_b": tb_man_p,
    }
    sha_pre = {k: sha256_file(v) for k, v in tracked_files.items()}
    for k in ("B1", "S1b", "S2b", "S3a", "S3b", "G03_S1", "G03_S2", "eval_g03_dev", "eval_g02_dev", "eval_g02_s2", "G03_CONTRACT", "g03_seal_a", "g03_seal_b", "g02_seal_a", "g02_seal_b"):
        assert sha_pre[k] == EXPECTED_SHAS[k], f"[F-007] SHA mismatch on {k}: {sha_pre[k]} != {EXPECTED_SHAS[k]}"
    if args.expected_lock_sha:
        assert sha_pre["F007_PRE_BLIND_LOCK"] == args.expected_lock_sha.lower(), "[F-007] Lock MD SHA mismatch!"
    if not args.dev_smoke:
        assert sha_pre["manifest_a"] == EXPECTED_SHAS["blind_manifest_a"], f"[F-007] TA manifest SHA mismatch: {sha_pre['manifest_a']}"
        assert sha_pre["manifest_b"] == EXPECTED_SHAS["blind_manifest_b"], f"[F-007] TB manifest SHA mismatch: {sha_pre['manifest_b']}"

    c_free_pre = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    # Load main helpers & assert locked configs in main()
    obs_m = load_mod("g03_s2_obs_bm", P["G03_S2"])
    par_m = obs_m.load_parents(verify_sha=True)
    b1_m = par_m["b1"]
    s3b_m = par_m["s3b"]
    _ = obs_m.make_f3_frame_cfg(par_m["g03_s1"], max_poly=8)
    _ = obs_m.make_winner_s3b_cfg(s3b_m, use_s3a_c1=False, max_poly=8)
    ev_g03 = load_mod("eval_g03_dev_bm", P["eval_g03_dev"])
    ev_g02 = load_mod("eval_g02_dev_bm", P["eval_g02_dev"])
    ev_s2 = load_mod("eval_g02_s2_bm", P["eval_g02_s2"])

    # Phase A item list: strictly audio paths + sr + scale + sanitized IDs (NO GT/tracks/patch metadata!)
    ma_raw = json.loads(ta_man_p.read_text(encoding="utf-8"))
    mb_raw = json.loads(tb_man_p.read_text(encoding="utf-8"))
    ta_recs = list(ma_raw["records"])
    if args.dev_smoke and args.smoke_limit_a > 0:
        must_ids = {
            "R0_01_scale_05x_3trk_plate", "R0_02_scale_20x_3trk_plate",
            "R0_03_rest_plate_tail", "R0_06_trap_clack_and_tremolo",
            "M1_08_ctrl_2trk_mod_bed_only", "M3_01_2trk_poly_rest_octleap",
            "M3_05_ctrl_linked_stack_1trk",
            "M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct",
        }
        must = [r for r in ta_recs if r["excerpt_id"] in must_ids or r["excerpt_id"].startswith(("R0_03", "M3_01", "M3_05"))]
        rest = [r for r in ta_recs if r not in must]
        ta_recs = (must + rest)[:max(len(must), args.smoke_limit_a)]
    tb_hdrs = list(mb_raw["arrangements"])
    if args.dev_smoke and args.smoke_limit_b > 0:
        tb_hdrs = tb_hdrs[:args.smoke_limit_b]
    if not args.dev_smoke:
        assert len(ta_recs) == 44, f"Expected 44 TA blind_v3 records, got {len(ta_recs)}"
        assert len(tb_hdrs) == 16, f"Expected 16 TB blind_v3 arrangements, got {len(tb_hdrs)}"

    worker_items: List[Dict[str, Any]] = []
    ta_pub: Dict[str, Dict[str, Any]] = {}
    tb_pub: Dict[str, Dict[str, Any]] = {}
    tb_slug_map: Dict[str, str] = {}
    seen_ids: Set[str] = set()
    id_pat = re.compile(r"^g3d_\d{2}$" if args.dev_smoke else r"^g3b_\d{2}$")

    for rec in ta_recs:
        eid = str(rec["excerpt_id"])
        key = f"TA::{eid}"
        worker_items.append({
            "key": key, "suite": "TA", "item_id": eid,
            "sr": int(rec["sample_rate"]), "scale": 1.0,
            "audio_abs": str((ta_dir / rec["audio_relpath"]).resolve()),
        })
        ta_pub[key] = {
            "excerpt_id": eid, "tier": str(rec["tier"]),
            "duration_s": float(rec["duration_s"]),
            "is_control": bool(rec["is_control"]), "is_gating": bool(rec["is_gating"]),
        }

    for hdr in tb_hdrs:
        slug = str(hdr["slug"])
        arr_id = str(hdr["arrangement_id"])
        assert id_pat.fullmatch(arr_id), f"Invalid sanitized arrangement_id: {arr_id}"
        assert arr_id not in seen_ids, f"Duplicate arrangement_id: {arr_id}"
        seen_ids.add(arr_id)
        key = f"TB::{arr_id}"
        tb_slug_map[key] = slug
        worker_items.append({
            "key": key, "suite": "TB", "item_id": arr_id,
            "sr": int(hdr["native_sr"]), "scale": FS_G03,
            "audio_abs": str((tb_dir / hdr["audio_relpath"]).resolve()),
        })
        tb_pub[key] = {
            "arrangement_id": arr_id,
            "archetype": int(hdr["archetype"]),
            "shift_semis": int(hdr["shift_semis"]),
            "bpm": float(hdr["bpm"]),
            "duration_s": float(hdr["duration_s"]),
            "n_tracks": int(hdr["n_tracks"]),
            "n_faithful_tracks": int(hdr["n_faithful_tracks"]),
            "is_faithful_mix": bool(int(hdr["n_faithful_tracks"]) == int(hdr["n_tracks"])),
            "is_native_s0": bool(hdr["is_native_s0"]),
            "is_tight_pan": bool(hdr["is_tight_pan"]),
            "is_crisp_attack": bool(hdr["is_crisp_attack"]),
            "is_crisp_release": bool(hdr["is_crisp_release"]),
        }
    del ma_raw, mb_raw

    # Balance shards: longest Tier B first, then Tier A
    tb_ws = sorted([it for it in worker_items if it["suite"] == "TB"], key=lambda d: (-tb_pub[d["key"]]["duration_s"], d["key"]))
    ta_ws = sorted([it for it in worker_items if it["suite"] == "TA"], key=lambda d: d["key"])
    n_w = max(1, min(int(args.workers), len(worker_items)))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_w)]
    for i, it in enumerate(tb_ws):
        shards[i % n_w].append(it)
    for i, it in enumerate(ta_ws):
        shards[i % n_w].append(it)

    mode_lbl = "DEV_SMOKE" if args.dev_smoke else "ONE_SHOT_BLIND_V3"
    print(f"[eval_g03_blind_v3] mode={mode_lbl} items={len(worker_items)} (TA={len(ta_ws)}, TB={len(tb_ws)}) workers={n_w} C_free={c_free_pre}GB", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / "blind_v3_predictions.json"
    seal_path = args.out_dir / "pre_grade_seal.json"
    res_path = args.out_dir / "g03_blind_v3_results.json"
    rec_path = args.out_dir / "recount_receipt.json"
    ret_path = args.out_dir / "blind_v3_retirement_receipt.json"
    if (not args.dev_smoke) and ret_path.exists():
        raise RuntimeError("[F-007] blind_v3 already permanently retired (retirement receipt exists)!")

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(n_w)]
    res_q = ctx.Queue()
    procs = [ctx.Process(target=_worker_loop, args=(wid, str(P["G03_S2"]), shards[wid], cmd_qs[wid], res_q)) for wid in range(n_w)]

    try:
        t_init = time.perf_counter()
        for p in procs:
            p.start()
        ready = 0
        while ready < n_w:
            tag, _, _ = res_q.get()
            assert tag == "READY"
            ready += 1
        init_wall = round(time.perf_counter() - t_init, 2)
        print(f"[Phase A] {n_w} isolated workers READY in {init_wall}s (targets_opened=False)", flush=True)

        # --- PHASE A: Blind inference ONLY ---
        t_pa = time.perf_counter()
        for q in cmd_qs:
            q.put(("PHASE_A_INFER",))
        preds_by_key: Dict[str, Dict[str, Any]] = {}
        done = 0
        while done < n_w:
            tag, _, rows = res_q.get()
            assert tag == "PHASE_A_DONE"
            for key, rdata in rows:
                preds_by_key[key] = rdata
            done += 1
        phase_a_wall = round(time.perf_counter() - t_pa, 2)

        pred_payload = {
            "schema": "g03_blind_v3_predictions_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "targets_opened": False,
            "locked_cfg": LOCKED_CFG_DICT,
            "phase_a_wall_s": phase_a_wall,
            "predictions": {k: preds_by_key[k] for k in sorted(preds_by_key)},
        }
        pred_text = json.dumps(pred_payload, sort_keys=True)
        pred_path.write_text(pred_text, encoding="utf-8")
        pred_sha = sha256_file(pred_path)
        pred_bytes = pred_path.stat().st_size

        seal_payload = {
            "schema": "g03_blind_v3_pre_grade_seal_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "targets_opened": False,
            "predictions_sha256": pred_sha,
            "predictions_bytes": pred_bytes,
            "locked_cfg": LOCKED_CFG_DICT,
            "sha_pre": sha_pre,
        }
        seal_text = json.dumps(seal_payload, indent=2)
        seal_path.write_text(seal_text, encoding="utf-8")
        seal_sha = sha256_file(seal_path)
        print(f"[Phase A] SEALED predictions sha={pred_sha[:12]} ({pred_bytes} B) in {phase_a_wall}s", flush=True)

        # --- PHASE B: Re-verify seal, THEN open GT & run S3a Oracle + oracle_k ---
        pred_sha_check = sha256_file(pred_path)
        seal_match = bool(pred_sha_check == seal_payload["predictions_sha256"])
        assert seal_match, "pre_grade_seal predictions SHA mismatch!"
        preds_locked = json.loads(pred_path.read_text(encoding="utf-8"))["predictions"]

        ma_gt = json.loads(ta_man_p.read_text(encoding="utf-8"))
        mb_gt = json.loads(tb_man_p.read_text(encoding="utf-8"))
        gt_store: Dict[str, Dict[str, Any]] = {}
        dynamic_secrets: List[str] = []
        patch_name_secrets: List[str] = []

        ta_by_eid = {str(r["excerpt_id"]): r for r in ma_gt["records"]}
        for key, pm in ta_pub.items():
            rec = ta_by_eid[pm["excerpt_id"]]
            gt = list(rec["notes"])
            if rec.get("audio_sha256"):
                dynamic_secrets.append(str(rec["audio_sha256"]))
            gt_store[key] = {
                "gt": gt,
                "rest": list(rec.get("rest_windows_s", [])),
                "k_gt": len({str(n["track_id"]) for n in gt}),
                "clusters": ev_g03._clusters_from_notes(gt, 0.008),
                "run_oracle_k": bool(pm["tier"] == "M3"),
            }

        tb_hdr_by_id = {str(h["arrangement_id"]): h for h in mb_gt["arrangements"]}
        total_tb_gt = 0
        for key, pm in tb_pub.items():
            slug = tb_slug_map[key]
            dynamic_secrets.append(slug)
            hdr = tb_hdr_by_id[pm["arrangement_id"]]
            if hdr.get("audio_sha256"):
                dynamic_secrets.append(str(hdr["audio_sha256"]))
            am = json.loads((tb_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
            for tr in am.get("tracks", []):
                for sk in ("patch_id", "midi_sha256", "phrase_a_sha256", "phrase_b_sha256"):
                    if tr.get(sk):
                        dynamic_secrets.append(str(tr[sk]))
                if tr.get("patch_name"):
                    patch_name_secrets.append(str(tr["patch_name"]))
            gt = list(am["notes"])
            total_tb_gt += len(gt)
            gt_store[key] = {
                "gt": gt,
                "rest": [],
                "k_gt": int(am["n_tracks"]),
                "clusters": ev_g03._clusters_from_notes(gt, 0.015),
                "run_oracle_k": True,
            }

        t_pb = time.perf_counter()
        for wid, q in enumerate(cmd_qs):
            sub_gt = {
                it["key"]: {
                    "clusters": gt_store[it["key"]]["clusters"],
                    "k_gt": gt_store[it["key"]]["k_gt"],
                    "run_oracle_k": gt_store[it["key"]]["run_oracle_k"],
                }
                for it in shards[wid]
            }
            q.put(("PHASE_B_ORACLE", sub_gt))
        ora_by_key: Dict[str, Dict[str, Any]] = {}
        done = 0
        while done < n_w:
            tag, _, b_rows = res_q.get()
            assert tag == "PHASE_B_DONE"
            for key, bdata in b_rows:
                ora_by_key[key] = bdata
            done += 1
        phase_b_oracle_wall = round(time.perf_counter() - t_pb, 2)
        print(f"[Phase B] S3a Oracle (C0_B1 + C1_v2 + F3_FRAME) + oracle_k done in {phase_b_oracle_wall}s", flush=True)
    finally:
        for q in cmd_qs:
            q.put(("STOP",))
        for p in procs:
            p.join(timeout=30)

    # Check S2b event-level invariance
    f1_max_inv_delta = 0.0
    for pd in preds_locked.values():
        f1_max_inv_delta = max(
            f1_max_inv_delta,
            _event_inv_delta(pd["arm2_s3b"], pd["arm2_b2_c1v2_d15"]),
            _event_inv_delta(pd["arm3_s3b"], pd["arm3_g3s2_f3_frame_d15"]),
            _event_inv_delta(pd["arm3_s3b"], pd["arm3_ild_blend"]),
        )

    # Check oracle_k collapses on arm3 D15
    ok_checked = 0
    ok_collapses = 0
    ok_details: Dict[str, Any] = {}
    for key in sorted(ora_by_key.keys()):
        rec_ok = ora_by_key[key]["oracle_k_arm3"]
        if rec_ok is not None:
            ok_details[key] = rec_ok
            if int(rec_ok["m_nodes"]) >= int(rec_ok["k_gt"]):
                ok_checked += 1
                if int(rec_ok["k_hat"]) < int(rec_ok["k_gt"]):
                    ok_collapses += 1

    # Score Phase B S3a Oracles
    ora_out: Dict[str, Any] = {}
    ora_snd_map: Dict[str, Dict[str, float]] = {}
    for oname, sfld in (("C0_B1", "sc_b1"), ("C1_v2", "sc_c1"), ("F3_FRAME", "sc_f3")):
        tb_o: List[Dict[str, Any]] = []
        smap: Dict[str, float] = {}
        for key in sorted(tb_pub.keys()):
            pm = tb_pub[key]
            o = ev_g03._score_oracle_matrix(ora_by_key[key][sfld], gt_store[key]["clusters"], gt_store[key]["gt"], ev_g02.auroc_and_prauc)
            o.update({k: pm[k] for k in ("arrangement_id", "archetype", "is_native_s0", "is_tight_pan", "is_faithful_mix", "is_crisp_release", "n_tracks")})
            tb_o.append(o)
            smap[pm["arrangement_id"]] = float(o["snd"]["f1"])
        ora_snd_map[oname] = smap
        ta_m6_oct: Dict[str, int] = {}
        for cid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct"):
            ck = f"TA::{cid}"
            if ck in ora_by_key:
                gt_p = {int(n["pitch_midi"]) for n in gt_store[ck]["gt"]}
                gt_pc = {p % 12 for p in gt_p}
                scm = ora_by_key[ck][sfld]
                ta_m6_oct[cid] = int(sum(1 for r in range(len(scm)) if any(scm[r, i] > 0 and (21 + i) not in gt_p and ((21 + i) % 12) in gt_pc for i in range(88))))
        ora_out[oname] = {
            "all": _agg_ora_slice(tb_o),
            "faithful": _agg_ora_slice([x for x in tb_o if x["is_faithful_mix"]]),
            "native_s0": _agg_ora_slice([x for x in tb_o if x["is_native_s0"]]),
            "varispeed_s_ne0": _agg_ora_slice([x for x in tb_o if not x["is_native_s0"]]),
            "m6_ctrl_oct_halluc_frames": ta_m6_oct,
            "per_item": tb_o,
        }

    # Oracle R0_01 == R0_02 scale invariance
    ora_scale_inv: Dict[str, Any] = {}
    k_r01 = "TA::R0_01_scale_05x_3trk_plate"
    k_r02 = "TA::R0_02_scale_20x_3trk_plate"
    if k_r01 in ora_by_key and k_r02 in ora_by_key:
        for oname, sfld in (("C0_B1", "sc_b1"), ("C1_v2", "sc_c1"), ("F3_FRAME", "sc_f3")):
            a_sc, b_sc = ora_by_key[k_r01][sfld], ora_by_key[k_r02][sfld]
            diff = float(np.max(np.abs(a_sc - b_sc))) if a_sc.size else 0.0
            same_s = bool(np.array_equal(a_sc > 0.0, b_sc > 0.0))
            ora_scale_inv[oname] = {"max_abs_diff": diff, "bit_exact": bool(diff == 0.0), "same_sign": same_s}

    # Arm specs
    arm_specs = [
        ("arm1_b1", "continuity_baseline", "arm1_b1", False, "C0_B1"),
        ("arm1_b1_k1", "diagnostic_only", "arm1_b1", True, "C0_B1"),
        ("arm2_b2_c1v2_d15", "primary_baseline", "arm2_b2_c1v2_d15", False, "C1_v2"),
        ("arm2_s3b", "diagnostic_only", "arm2_s3b", False, "C1_v2"),
        ("arm2_k1", "diagnostic_only", "arm2_s3b", True, "C1_v2"),
        ("arm2_b2_no_async_d15", "diagnostic_only", "arm2_b2_no_async_d15", False, "C1_v2"),
        ("arm3_g3s2_f3_frame_d15", "sole_headline_champion", "arm3_g3s2_f3_frame_d15", False, "F3_FRAME"),
        ("arm3_ild_blend", "diagnostic_only_not_selectable", "arm3_ild_blend", False, "F3_FRAME"),
        ("arm3_s3b", "diagnostic_only_not_selectable", "arm3_s3b", False, "F3_FRAME"),
        ("arm3_k1", "diagnostic_only_not_selectable", "arm3_s3b", True, "F3_FRAME"),
    ]

    def _get_ev(key: str, src_f: str, force_k1: bool) -> List[Dict[str, Any]]:
        evs = preds_locked[key][src_f]
        return [{**e, "track_id": "track_1"} for e in evs] if force_k1 else evs

    arms_out: Dict[str, Any] = {}
    for arm_id, role, src_f, force_k1, own_ora in arm_specs:
        ta_rows: List[Dict[str, Any]] = []
        tb_rows: List[Dict[str, Any]] = []
        tot_ov = tot_nonpos = tot_short = 0
        # Aggregate-only recall by sounding_class (zero patch/engine IDs!)
        sc_counts: Dict[str, List[int]] = {}  # cls -> [tp, fn]

        for key in sorted(ta_pub.keys()):
            pm = ta_pub[key]
            eid = pm["excerpt_id"]
            gt = gt_store[key]["gt"]
            ev = _get_ev(key, src_f, force_k1)
            ov, npd, shd = _same_pitch_overlaps_and_dur(ev)
            tot_ov += ov; tot_nonpos += npd; tot_short += shd
            g100 = obs_m.events_to_grid100(ev, pm["duration_s"])
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            rfp = rtot = 0
            for t0r, t1r in gt_store[key]["rest"]:
                f0 = int(math.ceil(t0r / 0.10))
                f1i = min(len(g100), int(math.floor(t1r / 0.10)))
                if f1i > f0:
                    rtot += (f1i - f0)
                    rfp += int(np.sum(np.any(g100[f0:f1i] > 0.0, axis=1)))
            extra: Dict[str, Any] = {}
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct"):
                extra.update(ev_g03._octave_hallucinations(gt, ev))
            elif eid == "R0_06_trap_clack_and_tremolo":
                extra["clack_ev"] = int(sum(1 for e in ev if e["onset_s"] < 1.0))
                extra["trem_ev"] = int(sum(1 for e in ev if e["onset_s"] >= 1.0))
            elif eid.startswith("M1_08") or (pm["tier"] == "M1" and pm["is_control"]):
                extra.update(_decompose_ctrl_fps(gt, ev, 0.050))
            elif eid == "M2_04_ctrl_hold_under_release":
                gq = [n for n in gt if int(n["track_id"]) == 1]
                if gq:
                    me = max((float(e["offset_s"]) for e in ev if int(e["pitch_midi"]) == int(gq[0]["pitch_midi"])), default=0.0)
                    extra["quiet_note_max_end_s"] = round(me, 4)
            ta_rows.append({
                "excerpt_id": eid, "tier": pm["tier"], "is_control": pm["is_control"], "is_gating": pm["is_gating"],
                "n_gt": len(gt), "n_pred": len(ev),
                "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4),
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "k_gt": det["k_gt"], "k_hat": det["k_hat"], "id_switches": det["id_switches"],
                "rest_fp": rfp, "rest_tot": rtot, "extra": extra,
            })

        for key in sorted(tb_pub.keys()):
            pm = tb_pub[key]
            aid = pm["arrangement_id"]
            gt_raw = gt_store[key]["gt"]
            gt_snd = ev_g03._notes_variant(gt_raw, "snd")
            gt_dbl = ev_g03._notes_variant(gt_raw, "snd_dbl")
            gt_f = ev_g03._notes_variant(gt_raw, "faithful_only")
            ev = _get_ev(key, src_f, force_k1)
            ov, npd, shd = _same_pitch_overlaps_and_dur(ev)
            tot_ov += ov; tot_nonpos += npd; tot_short += shd
            g100 = obs_m.events_to_grid100(ev, pm["duration_s"])
            m50_r = ev_g02.match_mirex_events(gt_raw, ev, 0.050, False)
            m50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, False)
            m50_d = ev_g02.match_mirex_events(gt_dbl, ev, 0.050, False)
            m50_o = ev_g03._match_oct_folded(gt_raw, ev, 0.050)
            m100_s = ev_g02.match_mirex_events(gt_snd, ev, 0.100, False)
            off50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, True)
            fr_s = b1_m._score_frame_grid_100ms(g100, gt_snd, hop_s=0.10)
            det_r = ev_s2.score_track_detailed(gt_raw, ev, tol_s=0.060)
            det_s = ev_s2.score_track_detailed(gt_snd, ev, tol_s=0.060)
            r50_f = round(float(ev_g02.match_mirex_events(gt_f, ev, 0.050, False)["rec"]), 4) if gt_f else None
            o_f1 = ora_snd_map[own_ora].get(aid, 0.0)
            # Aggregate-only recall by sounding_class (strictly matching sounding_pitch_midi ±50 ms)
            by_cls: Dict[str, List[Dict[str, Any]]] = {}
            for n in gt_raw:
                sc_lbl = str(n.get("sounding_class", "faithful_0"))
                by_cls.setdefault(sc_lbl, []).append({**n, "pitch_midi": int(n.get("sounding_pitch_midi", n["pitch_midi"]))})
            for sc_lbl, g_sub in by_cls.items():
                mm = ev_g02.match_mirex_events(g_sub, ev, 0.050, False)
                acc = sc_counts.setdefault(sc_lbl, [0, 0])
                acc[0] += int(mm["tp"])
                acc[1] += int(mm["fn"])
            tb_rows.append({
                "arrangement_id": aid,
                "archetype": pm["archetype"], "shift_semis": pm["shift_semis"], "bpm": pm["bpm"],
                "duration_s": pm["duration_s"], "n_tracks": pm["n_tracks"],
                "n_faithful_tracks": pm["n_faithful_tracks"], "is_faithful_mix": pm["is_faithful_mix"],
                "is_native_s0": pm["is_native_s0"], "is_tight_pan": pm["is_tight_pan"],
                "is_crisp_attack": pm["is_crisp_attack"], "is_crisp_release": pm["is_crisp_release"],
                "n_gt": len(gt_raw), "n_pred": len(ev), "density": round(len(ev) / max(len(gt_raw), 1), 3),
                "m50_raw": round(float(m50_r["f1"]), 4),
                "m50_snd": round(float(m50_s["f1"]), 4),
                "m50_snd_p": round(float(m50_s["prec"]), 4), "m50_snd_r": round(float(m50_s["rec"]), 4),
                "m50_snd_dbl": round(float(m50_d["f1"]), 4),
                "m50_oct_sec": m50_o["f1"],
                "r50_faithful_trk": r50_f,
                "m100_snd": round(float(m100_s["f1"]), 4),
                "off50_snd": round(float(off50_s["f1"]), 4),
                "fr100_snd": round(float(fr_s.get("frame_f1", 0.0)), 4),
                "track_f1_raw": det_r["track_f1"], "track_f1_snd": det_s["track_f1"],
                "id_switches_snd": det_s["id_switches"], "ari_snd": det_s["ari"],
                "k_gt": det_s["k_gt"], "k_hat": det_s["k_hat"], "exact_k": det_s["exact_k"],
                "own_ora_snd_f1": round(o_f1, 4),
                "cap_own_ora_snd": round(float(m50_s["f1"]) / o_f1, 4) if o_f1 > 0.0 else 0.0,
            })

        ta_by_tier: Dict[str, Any] = {}
        for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "R0"):
            sub = [r for r in ta_rows if r["tier"] == tr]
            if sub:
                ta_by_tier[tr] = {
                    "n": len(sub),
                    "m50": round(float(np.mean([r["m50"] for r in sub])), 4),
                    "off50": round(float(np.mean([r["off50"] for r in sub])), 4),
                    "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
                    "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                    "rest_tot": int(sum(r["rest_tot"] for r in sub)),
                }
        g7 = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "R0") if t in ta_by_tier]
        ta7 = round(float(np.mean([ta_by_tier[t]["m50"] for t in g7])), 4) if g7 else 0.0
        m1_nc = [r for r in ta_rows if r["tier"] == "M1" and not r["is_control"]]
        m1_c = [r for r in ta_rows if r["tier"] == "M1" and r["is_control"]]
        r0_inv = _check_scale_pair(_get_ev(k_r01, src_f, force_k1), _get_ev(k_r02, src_f, force_k1), s3b_m._ari) if (k_r01 in ta_pub and k_r02 in ta_pub) else {}

        om = ora_snd_map[own_ora]
        slices = {
            "all": _agg_tb_slice(tb_rows, om),
            "faithful": _agg_tb_slice([r for r in tb_rows if r["is_faithful_mix"]], om),
            "native_s0": _agg_tb_slice([r for r in tb_rows if r["is_native_s0"]], om),
            "varispeed_s_ne0": _agg_tb_slice([r for r in tb_rows if not r["is_native_s0"]], om),
            "native_excl_arch5": _agg_tb_slice([r for r in tb_rows if r["is_native_s0"] and r["archetype"] != 5], om),
            "varispeed_excl_arch5": _agg_tb_slice([r for r in tb_rows if (not r["is_native_s0"]) and r["archetype"] != 5], om),
            "crisp_release": _agg_tb_slice([r for r in tb_rows if r["is_crisp_release"]], om),
            "tight_pan": _agg_tb_slice([r for r in tb_rows if r["is_tight_pan"]], om),
            "2trk": _agg_tb_slice([r for r in tb_rows if r["n_tracks"] == 2], om),
            "3trk": _agg_tb_slice([r for r in tb_rows if r["n_tracks"] == 3], om),
            "4trk": _agg_tb_slice([r for r in tb_rows if r["n_tracks"] == 4], om),
        }
        sc_recall = {
            k: {"n_notes": tp + fn, "tp": tp, "recall": round(tp / max(tp + fn, 1), 4)}
            for k, (tp, fn) in sorted(sc_counts.items())
        }
        arms_out[arm_id] = {
            "role": role,
            "own_oracle": own_ora,
            "tier_b_slices": slices,
            "tier_b_per_item": tb_rows,
            "sounding_class_recall_agg": sc_recall,
            "tier_a_macro_7": ta7,
            "tier_a_by_tier": ta_by_tier,
            "tier_a_rest_fp": int(sum(r["rest_fp"] for r in ta_rows)),
            "tier_a_rest_tot": int(sum(r["rest_tot"] for r in ta_rows)),
            "tier_a_m1_non_ctrl_m50": round(float(np.mean([r["m50"] for r in m1_nc])), 4) if m1_nc else None,
            "tier_a_m1_ctrl_m50": round(float(np.mean([r["m50"] for r in m1_c])), 4) if m1_c else None,
            "tier_a_rows": ta_rows,
            "r0_scale_inv": r0_inv,
            "same_pitch_overlaps": tot_ov,
            "nonpos_dur_events": tot_nonpos,
            "short_lt_40ms_events": tot_short,
        }

    # Aggregate proxy diagnostics
    proxy_sum = {
        "f3_all": {"n_calls": 0, "n_async_nov_dropped": 0, "n_async_sub_dropped": 0, "n_v6_proj_calls": 0, "n_v6_proj_bands": 0, "n_max_poly_overrides": 0},
        "f3_tb": {"n_calls": 0, "n_async_nov_dropped": 0, "n_async_sub_dropped": 0, "n_v6_proj_calls": 0, "n_v6_proj_bands": 0, "n_max_poly_overrides": 0},
    }
    for key, pd in preds_locked.items():
        pr = pd["proxy_f3"]
        for k in proxy_sum["f3_all"]:
            proxy_sum["f3_all"][k] += int(pr.get(k, 0))
            if key.startswith("TB::"):
                proxy_sum["f3_tb"][k] += int(pr.get(k, 0))

    # Paired comparisons on TB all
    aids = sorted(tb_pub[k]["arrangement_id"] for k in tb_pub)
    m1 = {r["arrangement_id"]: r for r in arms_out["arm1_b1"]["tier_b_per_item"]}
    m2 = {r["arrangement_id"]: r for r in arms_out["arm2_b2_c1v2_d15"]["tier_b_per_item"]}
    mna = {r["arrangement_id"]: r for r in arms_out["arm2_b2_no_async_d15"]["tier_b_per_item"]}
    m3 = {r["arrangement_id"]: r for r in arms_out["arm3_g3s2_f3_frame_d15"]["tier_b_per_item"]}
    paired = {
        "arm3_vs_arm2_m50_snd": _paired_wtl([m3[a]["m50_snd"] for a in aids], [m2[a]["m50_snd"] for a in aids]),
        "arm3_vs_arm1_m50_snd": _paired_wtl([m3[a]["m50_snd"] for a in aids], [m1[a]["m50_snd"] for a in aids]),
        "arm3_vs_no_async_m50_snd": _paired_wtl([m3[a]["m50_snd"] for a in aids], [mna[a]["m50_snd"] for a in aids]),
        "arm3_vs_arm2_tf1_snd": _paired_wtl([m3[a]["track_f1_snd"] for a in aids], [m2[a]["track_f1_snd"] for a in aids]),
        "arm3_vs_arm1_tf1_snd": _paired_wtl([m3[a]["track_f1_snd"] for a in aids], [m1[a]["track_f1_snd"] for a in aids]),
        "arm3_vs_arm2_off50_snd": _paired_wtl([m3[a]["off50_snd"] for a in aids], [m2[a]["off50_snd"] for a in aids]),
        "no_async_vs_arm2_m50_snd": _paired_wtl([mna[a]["m50_snd"] for a in aids], [m2[a]["m50_snd"] for a in aids]),
    }

    # Verify PRE == POST SHAs
    sha_post = {k: sha256_file(v) for k, v in tracked_files.items()}
    sha_ok = bool(sha_pre == sha_post)

    # Evaluate S1..S5 & G1..G6 & 4-branch verdict (Entry 058 #426)
    a1 = arms_out["arm1_b1"]
    a2 = arms_out["arm2_b2_c1v2_d15"]
    a3 = arms_out["arm3_g3s2_f3_frame_d15"]
    s1_all, s2_all, s3_all = a1["tier_b_slices"]["all"], a2["tier_b_slices"]["all"], a3["tier_b_slices"]["all"]
    s1_f, s2_f, s3_f = a1["tier_b_slices"]["faithful"], a2["tier_b_slices"]["faithful"], a3["tier_b_slices"]["faithful"]
    ta3_map = {r["excerpt_id"]: r for r in a3["tier_a_rows"]}
    ta2_map = {r["excerpt_id"]: r for r in a2["tier_a_rows"]}

    m6_07_ev = ta3_map.get("M6_07_ctrl_bright_single_no_oct", {}).get("extra", {}).get("oct_halluc_ev", 0 if args.dev_smoke else -1)
    m6_08_ev = ta3_map.get("M6_08_ctrl_solo_then_chord_no_oct", {}).get("extra", {}).get("oct_halluc_ev", 0 if args.dev_smoke else -1)
    r06_3 = ta3_map.get("R0_06_trap_clack_and_tremolo", {}).get("extra", {}).get("clack_ev", 0)
    r06_2 = ta2_map.get("R0_06_trap_clack_and_tremolo", {}).get("extra", {}).get("clack_ev", 0)
    m305_3 = ta3_map.get("M3_05_ctrl_linked_stack_1trk", {}).get("k_hat", 1)
    m305_2 = ta2_map.get("M3_05_ctrl_linked_stack_1trk", {}).get("k_hat", 1)

    n_faith = sum(1 for pm in tb_pub.values() if pm["is_faithful_mix"])
    items_ok = True if args.dev_smoke else (len(ta_pub) == 44 and len(tb_pub) == 16 and total_tb_gt == 2373 and n_faith == 6)

    r0_3 = a3["r0_scale_inv"]
    ora_r0_f3 = ora_scale_inv.get("F3_FRAME", {})
    dens_min_lo = round(min(0.40, float(s2_all["dens_min"]) - 0.05), 3) if s2_all.get("n", 0) else 0.40
    dens_max_hi = round(max(1.85, float(s2_all["dens_max"]) + 0.15), 3) if s2_all.get("n", 0) else 1.85

    safety_checks = {
        "S1_custody_and_integrity": bool(sha_ok and seal_match and items_ok),  # updated after leak/nonfin scan
        "S2_scale_inv_r0_and_oracle": bool(
            r0_3.get("events_identical") and r0_3.get("tracks_exact")
            and r0_3.get("track_partition_ari", 0.0) >= 1.0 - 1e-12
            and float(r0_3.get("max_dt_on", 1.0)) < 1e-12 and float(r0_3.get("max_dt_off", 1.0)) < 1e-12
            and float(ora_r0_f3.get("max_abs_diff", 1.0)) < 1e-12 and bool(ora_r0_f3.get("same_sign"))
        ),
        "S3_inv_overlap_dur": bool(
            f1_max_inv_delta == 0.0
            and a3["same_pitch_overlaps"] == 0
            and a3["nonpos_dur_events"] == 0
            and a3["short_lt_40ms_events"] <= max(2, a2["short_lt_40ms_events"] + 1)
        ),
        "S4_zero_oracle_k_collapse": bool(ok_collapses == 0 and ok_checked > 0),
        "S5_rest_oct_traps_density": bool(
            a3["tier_a_rest_fp"] == 0 and a3["tier_a_rest_tot"] == a2["tier_a_rest_tot"] and a3["tier_a_rest_tot"] > 0
            and m6_07_ev == 0 and m6_08_ev == 0
            and r06_3 <= max(1, r06_2 + 1)
            and m305_3 <= max(1, m305_2)
            and (0.45 <= s3_all["density_mean"] <= 1.40)
            and (s3_all["dens_min"] >= dens_min_lo)
            and (s3_all["dens_max"] <= dens_max_hi)
        ),
    }

    def _ge_d(x: float, y: float, thr: float) -> bool:
        return bool(round(float(x) - float(y), 6) >= thr)

    def _gt_d(x: float, y: float, thr: float) -> bool:
        return bool(round(float(x) - float(y), 6) > thr)

    m5_3 = a3["tier_a_by_tier"].get("M5", {}).get("m50", 1.0 if args.dev_smoke else 0.0)
    m6_3 = a3["tier_a_by_tier"].get("M6", {}).get("m50", 0.0)
    m6_2 = a2["tier_a_by_tier"].get("M6", {}).get("m50", 0.0)
    g2_ok = bool(_ge_d(s3_f["m50_snd"], s2_f["m50_snd"], 0.0150) and _gt_d(s3_f["m50_snd"], s1_f["m50_snd"], 0.0)) if (s3_f.get("n", 0) > 0) else True
    gen_checks = {
        "G1_all_m50_snd": bool(_ge_d(s3_all["m50_snd"], s2_all["m50_snd"], 0.0100) and _ge_d(s3_all["m50_snd"], s1_all["m50_snd"], 0.0200)),
        "G2_faithful_m50_snd": g2_ok,
        "G3_off50_snd": bool(_ge_d(s3_all["off50_snd"], s2_all["off50_snd"], -0.0050) and _ge_d(s3_all["off50_snd"], s1_all["off50_snd"], 0.0000)),
        "G4_fr100_snd": bool(_ge_d(s3_all["fr100_snd"], s2_all["fr100_snd"], 0.0000) and _ge_d(s3_all["fr100_snd"], s1_all["fr100_snd"], 0.0300)),
        "G5_track_f1_snd": bool(_ge_d(s3_all["track_f1_snd"], s2_all["track_f1_snd"], 0.0000) and _ge_d(s3_all["track_f1_snd"], s1_all["track_f1_snd"], 0.0800)),
        "G6_ta7_m5_m6": bool(_ge_d(a3["tier_a_macro_7"], a2["tier_a_macro_7"], -0.0100) and _ge_d(a3["tier_a_macro_7"], a1["tier_a_macro_7"], 0.0200) and (round(float(m5_3), 6) >= 0.8500) and _ge_d(m6_3, m6_2, -0.0150)),
    }

    def _compute_verdict(sc: Dict[str, bool], gc: Dict[str, bool]) -> str:
        if not all(sc.values()):
            return "FAIL (keep B2)"
        if all(gc.values()):
            return "PASS (promote B3)"
        if (
            gc["G1_all_m50_snd"] and gc["G2_faithful_m50_snd"] and gc["G3_off50_snd"] and gc["G6_ta7_m5_m6"]
            and sum(gc.values()) >= 4
            and _ge_d(s3_all["track_f1_snd"], s2_all["track_f1_snd"], -0.0050)
            and _ge_d(s3_all["track_f1_snd"], s1_all["track_f1_snd"], 0.0600)
            and _ge_d(s3_all["fr100_snd"], s2_all["fr100_snd"], -0.0050)
        ):
            return "PARTIAL (promote B3)"
        if (
            _gt_d(s3_all["m50_snd"], s2_all["m50_snd"], 0.0)
            and _ge_d(s3_all["m50_snd"], s1_all["m50_snd"], 0.0100)
            and _ge_d(s3_all["track_f1_snd"], s1_all["track_f1_snd"], 0.0600)
        ):
            return "PARTIAL (keep B2)"
        return "FAIL (keep B2)"

    verdict = _compute_verdict(safety_checks, gen_checks)

    # Distinct non-gating G03_CONTRACT §5 stretch scorecard
    base_ora_all = max(ora_out["C0_B1"]["all"]["snd_f1"], ora_out["C1_v2"]["all"]["snd_f1"])
    f3_ora_all = ora_out["F3_FRAME"]["all"]["snd_f1"]
    base_ora_f = max(ora_out["C0_B1"]["faithful"].get("snd_f1", 0.0), ora_out["C1_v2"]["faithful"].get("snd_f1", 0.0)) if ora_out["F3_FRAME"]["faithful"].get("n", 0) > 0 else 0.0
    f3_ora_f = ora_out["F3_FRAME"]["faithful"].get("snd_f1", 0.0) if ora_out["F3_FRAME"]["faithful"].get("n", 0) > 0 else 0.0
    stretch = {
        "ora_all_delta_vs_max_base": round(f3_ora_all - base_ora_all, 4),
        "ora_all_ge_0040": _ge_d(f3_ora_all, base_ora_all, 0.040),
        "ora_faithful_delta_vs_max_base": round(f3_ora_f - base_ora_f, 4),
        "ora_faithful_ge_0040": _ge_d(f3_ora_f, base_ora_f, 0.040) if ora_out["F3_FRAME"]["faithful"].get("n", 0) > 0 else None,
        "note": "Non-gating Phase 0 G03_CONTRACT §5 stretch target (F3_FRAME oracle vs max(C0_B1, C1_v2) >= +0.040).",
    }

    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    results_payload: Dict[str, Any] = {
        "schema": "g03_blind_v3_results_v1",
        "mode": mode_lbl,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "authority": "F007_PRE_BLIND_LOCK.md / Entry 058 (#426) / Entry 059",
        "sole_headline_arm": "arm3_g3s2_f3_frame_d15",
        "secondary_policy": "strict_zero_bank_phase_a_and_b_embedded_sounding_labels",
        "blind_v3_queries_opened": 0 if args.dev_smoke else 1,
        "permanently_retired": bool(not args.dev_smoke),
        "retries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "n_ta": len(ta_pub),
        "n_tb": len(tb_pub),
        "n_tb_faithful": n_faith,
        "total_tb_gt_notes": total_tb_gt,
        "workers": n_w,
        "init_wall_s": init_wall,
        "phase_a_wall_s": phase_a_wall,
        "phase_b_oracle_wall_s": phase_b_oracle_wall,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "free_disk_gb_pre": c_free_pre,
        "free_disk_gb_post": c_free_post,
        "locked_cfg": LOCKED_CFG_DICT,
        "pre_grade_seal_sha256": seal_sha,
        "predictions_sha256": pred_sha,
        "pre_grade_seal_match": seal_match,
        "sha_pre": sha_pre,
        "sha_post": sha_post,
        "sha_pre_eq_post": sha_ok,
        "f1_max_inv_delta": f1_max_inv_delta,
        "oracle_k_arm3": {"collapses": ok_collapses, "checked": ok_checked, "details": ok_details},
        "oracle_r0_scale_inv": ora_scale_inv,
        "oracle_summary": ora_out,
        "proxy_diagnostics": proxy_sum,
        "density_bounds_used": {"mean": [0.45, 1.40], "dens_min_lo": dens_min_lo, "dens_max_hi": dens_max_hi},
        "safety_checks": safety_checks,
        "generalization_checks": gen_checks,
        "contract_s5_stretch_scorecard": stretch,
        "headline_verdict": verdict,
        "paired_comparisons": paired,
        "arms": arms_out,
    }
    nonfin = _check_nonfinite(results_payload) + _check_nonfinite(preds_locked)
    results_payload["nonfinite_count"] = nonfin
    if nonfin > 0:
        results_payload["safety_checks"]["S1_custody_and_integrity"] = False
        results_payload["headline_verdict"] = "FAIL (keep B2)"
    res_text = json.dumps(results_payload, indent=2)
    res_path.write_text(res_text, encoding="utf-8")
    res_sha = sha256_file(res_path)

    # Zero-leak scan across all emitted public JSONs
    priv_tokens: List[str] = []
    if not args.dev_smoke:
        priv_tokens.extend([str(ta_dir).replace("\\", "/"), str(tb_dir).replace("\\", "/")])
        for dn in (ta_dir.name, tb_dir.name, ta_dir.parent.parent.name):
            if len(dn) >= 8 and dn.lower() not in ("tier_a_rows", "tier_b_rows", "g03_blind_v3_results_v1"):
                priv_tokens.append(dn)
    leak_hits = _zero_leak_scan(
        {pred_path.name: pred_text, seal_path.name: seal_text, res_path.name: res_text},
        dynamic_secrets=dynamic_secrets,
        private_dir_tokens=priv_tokens,
        patch_name_secrets=patch_name_secrets,
    )
    if leak_hits:
        results_payload["safety_checks"]["S1_custody_and_integrity"] = False
        results_payload["headline_verdict"] = "FAIL (keep B2)"
        res_text = json.dumps(results_payload, indent=2)
        res_path.write_text(res_text, encoding="utf-8")
        res_sha = sha256_file(res_path)

    verdict = results_payload["headline_verdict"]
    verified = bool(sha_ok and seal_match and nonfin == 0 and len(leak_hits) == 0)
    recount_payload = {
        "schema": "g03_blind_v3_recount_receipt_v1",
        "mode": mode_lbl,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED" if verified else "FAILED_CHECK",
        "all_checks_pass": verified,
        "sha_pre_eq_post": sha_ok,
        "n_tracked_files": len(tracked_files),
        "pre_grade_seal_match": seal_match,
        "nonfinite_count": nonfin,
        "zero_leak_hits": len(leak_hits),
        "zero_leak_details": leak_hits[:20],
        "f1_max_inv_delta": f1_max_inv_delta,
        "oracle_k_arm3": {"collapses": ok_collapses, "checked": ok_checked},
        "blind_v3_queries_opened": 0 if args.dev_smoke else 1,
        "permanently_retired": bool(not args.dev_smoke),
        "retries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "headline_verdict": verdict,
        "sole_headline_arm": "arm3_g3s2_f3_frame_d15",
        "artifacts": {
            pred_path.name: {"sha256": pred_sha, "bytes": pred_bytes},
            seal_path.name: {"sha256": seal_sha, "bytes": seal_path.stat().st_size},
            res_path.name: {"sha256": res_sha, "bytes": res_path.stat().st_size},
        },
        "free_disk_gb": c_free_post,
        "total_wall_s": results_payload["total_wall_s"],
    }
    rec_text = json.dumps(recount_payload, indent=2)
    rec_path.write_text(rec_text, encoding="utf-8")
    rec_sha = sha256_file(rec_path)

    # Permanent retirement receipt (live mode ONLY; original seal receipts 01a19524/242b17c4 stay untouched!)
    if not args.dev_smoke:
        ret_payload = {
            "schema": "g03_blind_v3_retirement_receipt_v1",
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "authority": "F007_PRE_BLIND_LOCK.md / Entry 058 (#426) / Entry 059",
            "status": "PERMANENTLY_RETIRED",
            "blind_v3_queries_opened": 1,
            "permanently_retired": True,
            "retries": 0,
            "original_seal_receipts_untouched": {
                "g03_seal_a": sha_post["g03_seal_a"],
                "g03_seal_b": sha_post["g03_seal_b"],
                "g02_seal_a": sha_post["g02_seal_a"],
                "g02_seal_b": sha_post["g02_seal_b"],
            },
            "retired_manifests_sha256": {
                "manifest_a": sha_post["manifest_a"],
                "manifest_b": sha_post["manifest_b"],
            },
            "outputs": {
                pred_path.name: pred_sha,
                seal_path.name: seal_sha,
                res_path.name: res_sha,
                rec_path.name: rec_sha,
            },
            "headline_verdict": verdict,
        }
        ret_path.write_text(json.dumps(ret_payload, indent=2), encoding="utf-8")

    # Compact 100% sanitized summary
    print(f"\n=== G03 {mode_lbl} SUMMARY (verdict={verdict}, status={recount_payload['status']}, wall={results_payload['total_wall_s']}s) ===", flush=True)
    print(
        f"  Oracle TB snd: C0_B1={ora_out['C0_B1']['all']['snd_f1']:.4f} | "
        f"C1_v2={ora_out['C1_v2']['all']['snd_f1']:.4f} | "
        f"F3_FRAME={ora_out['F3_FRAME']['all']['snd_f1']:.4f} | scale_inv={ora_scale_inv}",
        flush=True,
    )
    for arm_id, role, _, _, _ in arm_specs:
        ar = arms_out[arm_id]
        tb = ar["tier_b_slices"]["all"]
        tbf = ar["tier_b_slices"]["faithful"]
        tag = "*" if role == "sole_headline_champion" else ("+" if role.endswith("baseline") else "-")
        print(
            f"  [{tag}] {arm_id:24s} | M50s={tb.get('m50_snd',0):.4f} faith={tbf.get('m50_snd',0) if tbf.get('n') else 0:.4f} "
            f"raw={tb.get('m50_raw',0):.4f} oct={tb.get('m50_oct_sec',0):.4f} Off={tb.get('off50_snd',0):.4f} "
            f"Fr={tb.get('fr100_snd',0):.4f} TF1s={tb.get('track_f1_snd',0):.4f}(sw={tb.get('id_switches_snd',0):3d},k={tb.get('exact_k','-')}) "
            f"cap={tb.get('cap_own_ora_ratio_of_means',0):.4f}/{tb.get('cap_own_ora_mean_of_ratios',0):.4f} "
            f"dens={tb.get('density_mean',0):.3f}[{tb.get('dens_min',0)},{tb.get('dens_max',0)}] | "
            f"TA7={ar['tier_a_macro_7']:.4f} rst={ar['tier_a_rest_fp']}/{ar['tier_a_rest_tot']}",
            flush=True,
        )
    print(f"  safety={results_payload['safety_checks']}", flush=True)
    print(f"  gen   ={gen_checks}", flush=True)
    print(f"  stretch={stretch}", flush=True)
    print(f"  paired={paired}", flush=True)
    print(f"  proxy_f3_tb={proxy_sum['f3_tb']}", flush=True)
    print(f"  sha_ok={sha_ok} ({len(tracked_files)}/{len(tracked_files)}) seal={seal_match} nonfin={nonfin} leaks={len(leak_hits)} f1_inv={f1_max_inv_delta} ora_k={ok_collapses}/{ok_checked}", flush=True)
    return 0 if verified else 2


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
