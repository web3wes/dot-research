#!/usr/bin/env python3
"""ONE-SHOT Hermetic `G02 blind_v2` Evaluator (`R71-Branch-G`, `F-006` Locked).

GOVERNANCE (`F006_PRE_BLIND_LOCK.md`, Entry 051 `#370`, Entry 052 `F-006`):
- ZERO hardcoded private directory paths: `--tier-a-dir` and `--tier-b-dir` are passed
  strictly as required CLI arguments by `@custodian`.
- `install_audit_guard()` lives strictly inside `main()` and `_worker_loop()` (`AST top_calls == []`).
- Strict zero-`general_separator_bank` policy in BOTH Phase A (inference) and Phase B (grading).
- Zero `B1/S1b/S2b/S3a/S3b` edits: passes explicit `WINNER_CFG` (`use_s3b2_lockout=False, f1_variant="D15"`)
  with hard runtime assertions (`DEFAULT_S3B_CFG L193` stays untouched in `552908cc...`).
- Two-phase hermetic custody:
    * Phase A (`targets_opened: false`): Workers receive ONLY `(item_id, suite, sr, scale, audio_abs)`.
      Worker audit hook also blocks `manifest.json`, `arrangement_meta.json`, `physics_receipt`, `seal_receipt`.
      Writes sanitized `blind_v2_predictions.json` + immediately writes `pre_grade_seal.json`.
    * Phase B: Re-verifies `blind_v2_predictions.json` SHA == `pre_grade_seal.json`, loads GT notes,
      runs `S3a Oracle` (`B1` & `C1_v2`) and `oracle_k` (`forced_k = k_gt`), computes all primary &
      secondary metrics, runs `zero_leak_scan` and `PRE == POST` SHA check, writes sanitized
      `g02_blind_v2_results.json` and `recount_receipt.json` (`blind_v2_queries_opened: 1`).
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

FS_G02 = 8388608.0
MIDI_KEYS = list(range(21, 109))
ARR_ID_RE = re.compile(r"^(g2[db]_\d{2})(?:$|_)")

EXPECTED_SHAS = {
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "S3b": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
    "seal_receipt_a": "bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4",
    "seal_receipt_b": "ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299",
    "blind_manifest_a": "de77c44608cd1b117b0a55f9363d3c59663fc56f262bcb80dcab10ffa273d37d",
    "blind_manifest_b": "75d34620d25b30f153565fcda09f2be0f6595cef3ba45c476dc33d8bf34ae468",
}

WINNER_CFG_DICT = {
    "use_s3a_c1": True,
    "use_s3b1_anchor": True,
    "use_s3b2_lockout": False,
    "use_fp1_trem_oct": True,
    "use_fp2_am_hall": True,
    "use_fp3_wallach": True,
    "use_fp4_order": True,
    "use_fp5_bass_rel": True,
    "max_poly": 8,
    "f1_variant": "D15",
}

FORBIDDEN_MAIN = (
    "general_separator_bank",
    "external_eval",
    "build_external_eval",
    "g01/tier_a_blind",
    "g01/tier_b",
    "g01/blind_eval",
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
    "tier_a_g02_blind_seal",
    "tier_b_g02_blind_seal",
)

LEAK_STATIC_TOKENS = (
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
    bad_low = tuple(str(x).lower() for x in forbidden)

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in bad_low:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {s}")

    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _branch_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _paths() -> Dict[str, Path]:
    br = _branch_root()
    st = br / "studies" / "G02_S3_dense_representation"
    return {
        "br": br,
        "study": st,
        "lock_md": st / "F006_PRE_BLIND_LOCK.md",
        "B1": br / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py",
        "S1b": br / "studies" / "G02_S1_residual_tracker" / "g02_s1_observer.py",
        "S2b": br / "studies" / "G02_S2_track_clustering" / "g02_s2_clusterer.py",
        "S3a": st / "g02_s3_observer.py",
        "S3b": st / "g02_s3b_observer.py",
        "eval_g02_dev": br / "benchmarks" / "G02" / "eval_g02_dev.py",
        "eval_g02_s2": br / "studies" / "G02_S2_track_clustering" / "eval_g02_s2.py",
        "seal_receipt_a": br / "benchmarks" / "G02" / "tier_a_g02_blind_seal_receipt.json",
        "seal_receipt_b": br / "benchmarks" / "G02" / "tier_b_g02_blind_seal_receipt.json",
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


def _sanitize_arr_id(slug: str) -> str:
    m = ARR_ID_RE.match(str(slug))
    if not m:
        raise ValueError(f"Unexpected Tier B slug format (cannot sanitize to g2b_XX): {slug!r}")
    return m.group(1)


def _check_nonfinite(obj: Any) -> int:
    bad = 0
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        for v in obj.values():
            bad += _check_nonfinite(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            bad += _check_nonfinite(v)
    return bad


def _binom_one_sided_ge(k: int, n: int) -> Optional[float]:
    if n <= 0:
        return None
    p = sum(math.comb(n, i) for i in range(k, n + 1)) / float(1 << n)
    return round(float(p), 6)


def _paired_wtl(a_vals: Sequence[float], b_vals: Sequence[float], eps: float = 1e-12) -> Dict[str, Any]:
    w = sum(1 for a, b in zip(a_vals, b_vals) if a - b > eps)
    l = sum(1 for a, b in zip(a_vals, b_vals) if b - a > eps)
    t = len(a_vals) - w - l
    return {"w": w, "t": t, "l": l, "p_onesided_notie": _binom_one_sided_ge(w, w + l)}


def _events_to_grid100(events: Sequence[Dict[str, Any]], dur_s: float) -> np.ndarray:
    n_100 = max(1, int(math.floor(dur_s / 0.10)))
    grid = np.full((n_100, 88), -1.0, dtype=np.float64)
    for ev in events:
        ki = int(ev["pitch_midi"]) - 21
        if 0 <= ki < 88:
            i0 = max(0, int(math.floor(float(ev["onset_s"]) / 0.10)))
            i1 = min(n_100, int(math.ceil(float(ev["offset_s"]) / 0.10)))
            if i1 > i0:
                grid[i0:i1, ki] = 1.0
    return grid


def _match_octave_folded(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    onset_tol_s: float,
) -> Dict[str, Any]:
    """Secondary non-gating 1-to-1 greedy pitch-class (`pitch_midi % 12`) onset matcher (exact-pitch-first)."""
    pairs: List[Tuple[int, float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            pp = int(p["pitch_midi"])
            if (pp % 12) != (gp % 12):
                continue
            don = abs(float(p["onset_s"]) - gon)
            if don <= onset_tol_s + 1e-9:
                # Prefer exact pitch matches before octave-shifted matches
                pairs.append((0 if pp == gp else 1, don, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    tp_exact = 0
    for is_oct, _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
            if is_oct == 0:
                tp_exact += 1
    tp = len(ug)
    fp = len(pred_events) - tp
    fn = len(gt_notes) - tp
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp, "tp_exact": tp_exact, "tp_oct_only": tp - tp_exact,
        "fp": fp, "fn": fn,
        "prec": round(prec, 4), "rec": round(rec, 4), "f1": round(f1, 4),
    }


def _decompose_ctrl_fps(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    onset_tol_s: float = 0.050,
) -> Dict[str, Any]:
    """Classify unmatched M50 FP events into wrong-pitch vs fragmentation vs out-of-window same-pitch."""
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == gp:
                don = abs(float(p["onset_s"]) - gon)
                if don <= onset_tol_s + 1e-9:
                    pairs.append((don, gi, pi))
    pairs.sort(key=lambda x: (x[0], x[1], x[2]))
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
    gt_pitches = {int(g["pitch_midi"]) for g in gt_notes}
    wrong_pitch = 0
    frag = 0
    same_oow = 0
    for pi, p in enumerate(pred_events):
        if pi in up:
            continue
        pp = int(p["pitch_midi"])
        pon = float(p["onset_s"])
        poff = float(p["offset_s"])
        if pp not in gt_pitches:
            wrong_pitch += 1
        else:
            overlaps = any(
                int(g["pitch_midi"]) == pp
                and poff >= float(g["onset_s"]) - 0.050
                and pon <= float(g["offset_s"]) + 0.250
                for g in gt_notes
            )
            if overlaps:
                frag += 1
            else:
                same_oow += 1
    return {
        "extra_fp_events": wrong_pitch + frag + same_oow,
        "wrong_pitch_fp": wrong_pitch,
        "fragmentation_fp": frag,
        "same_pitch_out_of_window_fp": same_oow,
    }


def _check_scale_pair(
    ev_a: Sequence[Dict[str, Any]],
    ev_b: Sequence[Dict[str, Any]],
    ari_fn: Any,
) -> Dict[str, Any]:
    out = {
        "n_05x": len(ev_a), "n_20x": len(ev_b),
        "events_identical": False, "max_dt_on": float("inf"), "max_dt_off": float("inf"),
        "track_ids_exact": False, "track_partition_ari": 0.0,
    }
    if len(ev_a) != len(ev_b):
        return out
    sa = sorted(ev_a, key=lambda e: (int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"]), str(e["track_id"])))
    sb = sorted(ev_b, key=lambda e: (int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"]), str(e["track_id"])))
    if [int(e["pitch_midi"]) for e in sa] != [int(e["pitch_midi"]) for e in sb]:
        return out
    don = max((abs(float(x["onset_s"]) - float(y["onset_s"])) for x, y in zip(sa, sb)), default=0.0)
    dof = max((abs(float(x["offset_s"]) - float(y["offset_s"])) for x, y in zip(sa, sb)), default=0.0)
    out["max_dt_on"] = don
    out["max_dt_off"] = dof
    out["events_identical"] = bool(don < 1e-12 and dof < 1e-12)
    la = [str(e["track_id"]) for e in sa]
    lb = [str(e["track_id"]) for e in sb]
    out["track_ids_exact"] = bool(la == lb)
    if len(la) == 0 or (len(set(la)) == 1 and len(set(lb)) == 1):
        out["track_partition_ari"] = 1.0
    else:
        ari, _, _ = ari_fn(la, lb)
        out["track_partition_ari"] = round(float(ari), 6)
    return out


def _eval_oracle_c1v2(
    wav_fs: np.ndarray,
    sr: int,
    gt_notes: Sequence[Dict[str, Any]],
    bank: Any,
    cal: Dict[str, Any],
    s3a_mod: Any,
    auroc_fn: Any,
    cluster_gap_s: float,
) -> Dict[str, Any]:
    """Exact `eval_g02_dev.py` cluster schedule paired with `S3a C1_v2` `DEFAULT_CFG` + `(n_frames, t_span)`."""
    onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
    clusters: List[float] = []
    for on in onsets:
        if not clusters or (on - clusters[-1]) > cluster_gap_s:
            clusters.append(on)
    tp = fp = fn = ex_c = 0
    yt_all: List[np.ndarray] = []
    ys_all: List[np.ndarray] = []
    sc_list: List[np.ndarray] = []
    dur_total = len(wav_fs) / float(sr)
    cfg_c1 = s3a_mod.DEFAULT_CFG
    assert bool(cfg_c1.use_c1) and (not bool(cfg_c1.use_c3))
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_total
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_total - 0.01) * sr).astype(np.int64)
        wb = (int(tc * sr), int(min(len(wav_fs), t_nxt * sr))) if dur < 0.65 else None
        ex = bank.extract(wav_fs, centers_samp=c_pts, win_bounds=wb)
        n_f = max(1, int(len(c_pts)))
        t_sp = float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0
        _, sc, _ = s3a_mod.infer_frame_g02s3a(
            np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
            ex["f_peak_h1"], cal, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"],
            cfg=cfg_c1, n_frames=n_f, t_span=t_sp,
        )
        gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
        m = s3a_mod._scores_to_metrics_88(sc, gt_act)
        tp += m["tp"]; fp += m["fp"]; fn += m["fn"]; ex_c += int(m["exact_match"])
        yt_all.append(np.array([1 if k in gt_act else 0 for k in MIDI_KEYS], dtype=np.int32))
        ys_all.append(sc.astype(np.float64))
        sc_list.append(sc.astype(np.float64))
    p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    au, pr = auroc_fn(np.concatenate(yt_all), np.concatenate(ys_all)) if yt_all else (0.0, 0.0)
    return {
        "n_clusters": len(clusters), "prec": round(p, 4), "rec": round(r, 4), "f1": round(f1, 4),
        "exact_rate": round(ex_c / max(len(clusters), 1), 4),
        "auroc": au, "pr_auc": pr,
        "scores_mat": np.vstack(sc_list) if sc_list else np.zeros((0, 88), dtype=np.float64),
    }


def _worker_loop(
    wid: int,
    s3b_path_str: str,
    ev_g02_path_str: str,
    items: List[Dict[str, Any]],
    cmd_q: Any,
    res_q: Any,
) -> None:
    install_audit_guard(FORBIDDEN_WORKER_PHASE_A, f"BLIND_V2_W{wid}")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"

    obs = load_mod("g02_s3b_obs_bw", Path(s3b_path_str))
    ev_g02 = load_mod("eval_g02_dev_bw", Path(ev_g02_path_str))
    par = obs.load_parents(verify_sha=True)
    b1 = par["b1"]
    s1b = par["s1b"]
    s2b = par["s2b"]
    s3a = par["s3a"]

    cfg_win = obs.S3bConfig(**WINNER_CFG_DICT)
    assert cfg_win is not None and (not cfg_win.use_s3b2_lockout) and cfg_win.f1_variant == "D15"

    # Build strictly independent calibrations: B1/S1b use b1.calibrate_s3_zero_shot; S3b uses s3a.calibrate_g02s3_zero_shot
    bank48_b1 = b1.MultiResParsevalBankS3(sr=48000)
    cal48_b1 = b1.calibrate_s3_zero_shot(bank48_b1)
    bank441_b1 = b1.MultiResParsevalBankS3(sr=44100)
    cal441_b1 = b1.calibrate_s3_zero_shot(bank441_b1)

    cals_s3 = obs.build_calibrations(par)
    bank48_s3, cal48_s3 = cals_s3["bank48"], cals_s3["cal48"]
    bank441_s3, cal441_s3 = cals_s3["bank441"], cals_s3["cal441"]

    N_B = int(b1.N_B)
    centers_hz = np.asarray(b1.S3_CENTERS, dtype=np.float64)

    # Load audio & precompute front-ends (ZERO GT or manifest metadata in `items`!)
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
            assert int(sr_in) == sr, f"SR mismatch on {key}: {sr_in} != {sr}"
            if w_raw.shape[1] == 1:
                w_raw = np.repeat(w_raw, 2, axis=1)
            wav = w_raw[:, :2] * scale
        bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
        bs3, cs3 = (bank48_s3, cal48_s3) if sr == 48000 else (bank441_s3, cal441_s3)
        store[key] = {
            "meta": it, "wav": wav, "sr": sr,
            "bb1": bb1, "cb1": cb1, "bs3": bs3, "cs3": cs3,
            "feats_s1b": None, "feats_s3b": None,
            "ev_s1b": None, "ev_s3b": None,
        }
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
                wav = st["wav"]
                sr = st["sr"]

                # Arm 1: Frozen B1
                t0 = time.perf_counter()
                ev_b1, _ = b1.track_notes_s3b(wav, st["bb1"], st["cb1"], return_frame_grid_100ms=False)
                ev_b1_c = _strip_events(ev_b1)
                w_b1 = time.perf_counter() - t0

                # Arm 2: Frozen S1b + Frozen S2b D15
                t0 = time.perf_counter()
                ev_s1b, _ = s1b.track_notes_g02s1(wav, st["bb1"], st["cb1"], return_frame_grid_100ms=False)
                ev_s1b_c = _strip_events(ev_s1b)
                fe_b1 = s1b.extract_bloch6_temporal_front_end(st["bb1"], wav, hop_s=0.020)
                feats_s1b = s2b.extract_event_features(
                    wav=wav, sr=sr, events=ev_s1b_c, bank=st["bb1"], cal=st["cb1"],
                    centers_hz=centers_hz, fe=fe_b1,
                    extract_fe_fn=s1b.extract_bloch6_temporal_front_end,
                    hop_s=0.020, also_admission=True,
                )
                ev_s1b_d15, dg_s1b_d15 = obs.run_s2b_variant(ev_s1b_c, feats_s1b, "D15", s2b, forced_k=None)
                ev_s1b_d15_c = _strip_events(ev_s1b_d15)
                w_s1b = time.perf_counter() - t0
                st["feats_s1b"] = feats_s1b
                st["ev_s1b"] = ev_s1b_c

                # Arm 3 (SOLE HEADLINE): Frozen S3b-3b WINNER_CFG + S2b D15 (+ cached non-selectable ild_blend)
                t0 = time.perf_counter()
                assert cfg_win is not None and (not cfg_win.use_s3b2_lockout) and cfg_win.f1_variant == "D15"
                fe_s3 = s1b.extract_bloch6_temporal_front_end(st["bs3"], wav, hop_s=0.020)
                fe10_s3 = obs.extract_10ms_stereo_front_end(st["bs3"], wav, b1._bloch6_from_z, N_B, hop_s=0.010)
                ev_s3b, _, dg_s3b = obs.track_notes_g02s3b(
                    wav, st["bs3"], st["cs3"], cfg=cfg_win,
                    return_frame_grid_100ms=False, parents=par,
                    fe_in=fe_s3, fe10_in=fe10_s3, s3a_cache={},
                    return_diagnostics=True,
                )
                ev_s3b_c = _strip_events(ev_s3b)
                feats_s3b = s2b.extract_event_features(
                    wav=wav, sr=sr, events=ev_s3b_c, bank=st["bs3"], cal=st["cs3"],
                    centers_hz=centers_hz, fe=fe_s3,
                    extract_fe_fn=s1b.extract_bloch6_temporal_front_end,
                    hop_s=0.020, also_admission=True,
                )
                ev_s3b_d15, dg_s3b_d15 = obs.run_s2b_variant(ev_s3b_c, feats_s3b, "D15", s2b, forced_k=None)
                ev_s3b_d15_c = _strip_events(ev_s3b_d15)
                ev_s3b_ild, dg_s3b_ild = obs.run_s2b_variant(ev_s3b_c, feats_s3b, "ild_blend", s2b, forced_k=None)
                ev_s3b_ild_c = _strip_events(ev_s3b_ild)
                w_s3b = time.perf_counter() - t0
                st["feats_s3b"] = feats_s3b
                st["ev_s3b"] = ev_s3b_c

                # Free big front-ends before Phase B oracle
                del fe_b1, fe_s3, fe10_s3

                def _clean_diag(d: Dict[str, Any]) -> Dict[str, Any]:
                    out_d: Dict[str, Any] = {}
                    for dk, dv in d.items():
                        if isinstance(dv, (np.floating, float)):
                            out_d[dk] = float(dv)
                        elif isinstance(dv, (np.integer, int, bool)):
                            out_d[dk] = int(dv) if not isinstance(dv, bool) else dv
                        elif isinstance(dv, str):
                            out_d[dk] = dv
                    return out_d

                rows.append((key, {
                    "arm1_b1": ev_b1_c,
                    "arm2_s1b_s3b": ev_s1b_c,
                    "arm2_s1b_d15": ev_s1b_d15_c,
                    "arm3_s3b_s3b": ev_s3b_c,
                    "arm3_s3b_d15": ev_s3b_d15_c,
                    "arm3_s3b_ild_blend": ev_s3b_ild_c,
                    "wall_s": {"b1": round(w_b1, 2), "s1b_d15": round(w_s1b, 2), "s3b_d15": round(w_s3b, 2)},
                    "s3b_diag": _clean_diag(dg_s3b),
                    "s2b_k_hat": {
                        "arm2_s1b_d15": int(dg_s1b_d15.get("k_hat", len({e["track_id"] for e in ev_s1b_d15_c}))),
                        "arm3_s3b_d15": int(dg_s3b_d15.get("k_hat", len({e["track_id"] for e in ev_s3b_d15_c}))),
                        "arm3_s3b_ild_blend": int(dg_s3b_ild.get("k_hat", len({e["track_id"] for e in ev_s3b_ild_c}))),
                    },
                }))
            res_q.put(("PHASE_A_DONE", wid, rows))

        elif op == "PHASE_B_ORACLE":
            # Strictly AFTER `pre_grade_seal.json` is written & verified in `main()`!
            gt_batch: Dict[str, Dict[str, Any]] = msg[1]
            b_rows: List[Tuple[str, Dict[str, Any]]] = []
            for it in items:
                key = str(it["key"])
                st = store[key]
                info = gt_batch[key]
                gt_notes = info["gt"]
                gap = float(info["cluster_gap_s"])
                k_gt = int(info["k_gt"])
                run_ok = bool(info["run_oracle_k"])
                keep_sc = bool(info["keep_scores"])

                ora_b1 = ev_g02.eval_oracle_s3a(st["wav"], st["sr"], gt_notes, st["bb1"], st["cb1"], b1, cluster_gap_s=gap)
                sc_b1 = ora_b1.pop("scores_mat")
                ora_c1 = _eval_oracle_c1v2(st["wav"], st["sr"], gt_notes, st["bs3"], st["cs3"], s3a, ev_g02.auroc_and_prauc, cluster_gap_s=gap)
                sc_c1 = ora_c1.pop("scores_mat")

                ok_hats: Dict[str, Optional[Dict[str, int]]] = {"arm2_s1b_d15": None, "arm3_s3b_d15": None, "arm3_s3b_ild_blend": None}
                if run_ok and k_gt >= 2:
                    if len(st["ev_s1b"]) >= k_gt:
                        _, dgo = obs.run_s2b_variant(st["ev_s1b"], st["feats_s1b"], "D15", s2b, forced_k=k_gt)
                        ok_hats["arm2_s1b_d15"] = {"k_hat": int(dgo.get("k_hat", 0)), "m_nodes": int(dgo.get("m_nodes", k_gt))}
                    if len(st["ev_s3b"]) >= k_gt:
                        _, dgo3 = obs.run_s2b_variant(st["ev_s3b"], st["feats_s3b"], "D15", s2b, forced_k=k_gt)
                        ok_hats["arm3_s3b_d15"] = {"k_hat": int(dgo3.get("k_hat", 0)), "m_nodes": int(dgo3.get("m_nodes", k_gt))}
                        _, dgoi = obs.run_s2b_variant(st["ev_s3b"], st["feats_s3b"], "ild_blend", s2b, forced_k=k_gt)
                        ok_hats["arm3_s3b_ild_blend"] = {"k_hat": int(dgoi.get("k_hat", 0)), "m_nodes": int(dgoi.get("m_nodes", k_gt))}

                payload: Dict[str, Any] = {
                    "ora_b1": ora_b1,
                    "ora_c1": ora_c1,
                    "oracle_k_hat": ok_hats,
                }
                if keep_sc:
                    payload["sc_b1"] = sc_b1.tolist()
                    payload["sc_c1"] = sc_c1.tolist()
                b_rows.append((key, payload))
            res_q.put(("PHASE_B_DONE", wid, b_rows))


def _event_inv_delta(base_ev: Sequence[Dict[str, Any]], out_ev: Sequence[Dict[str, Any]]) -> float:
    if len(base_ev) != len(out_ev):
        return float("inf")
    sb = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in base_ev)
    so = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in out_ev)
    d = 0.0
    for a, b in zip(sb, so):
        d = max(d, abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))
    return d


def _agg_tb_slice(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "total_gt": int(sum(r["n_gt"] for r in rows)),
        "total_pred": int(sum(r["n_pred"] for r in rows)),
        "density_min": round(float(min(r["density"] for r in rows)), 3),
        "density_max": round(float(max(r["density"] for r in rows)), 3),
        "m50_raw": round(float(np.mean([r["m50_raw"] for r in rows])), 4),
        "m50_prec": round(float(np.mean([r["m50_p"] for r in rows])), 4),
        "m50_rec": round(float(np.mean([r["m50_r"] for r in rows])), 4),
        "m100_raw": round(float(np.mean([r["m100_raw"] for r in rows])), 4),
        "off50_raw": round(float(np.mean([r["off50_raw"] for r in rows])), 4),
        "fr100_raw": round(float(np.mean([r["fr100_raw"] for r in rows])), 4),
        "m50_oct_sec": round(float(np.mean([r["m50_oct_sec"] for r in rows])), 4),
        "m100_oct_sec": round(float(np.mean([r["m100_oct_sec"] for r in rows])), 4),
        "oct_gap_50_sec": round(float(np.mean([r["m50_oct_sec"] - r["m50_raw"] for r in rows])), 4),
        "track_f1": round(float(np.mean([r["track_f1"] for r in rows])), 4),
        "m60": round(float(np.mean([r["m60"] for r in rows])), 4),
        "ratio": round(float(np.mean([r["ratio"] for r in rows])), 4),
        "id_switches": int(sum(r["id_switches"] for r in rows)),
        "ari": round(float(np.mean([r["ari"] for r in rows])), 4),
        "nmi": round(float(np.mean([r["nmi"] for r in rows])), 4),
        "v_measure": round(float(np.mean([r["v_measure"] for r in rows])), 4),
        "purity": round(float(np.mean([r["purity"] for r in rows])), 4),
        "exact_k": f"{sum(int(r['exact_k']) for r in rows)}/{len(rows)}",
        "mean_k_hat": round(float(np.mean([r["k_hat"] for r in rows])), 2),
        "mean_k_gt": round(float(np.mean([r["k_gt"] for r in rows])), 2),
        "capture_ratio_own_ora": round(float(np.mean([r["capture_ratio_own_ora"] for r in rows])), 4),
        "capture_ratio_b1_ora": round(float(np.mean([r["capture_ratio_b1_ora"] for r in rows])), 4),
    }


def _zero_leak_scan(
    texts: Dict[str, str],
    dynamic_secrets: Sequence[str],
    private_dir_tokens: Sequence[str],
    patch_name_secrets: Sequence[str] = (),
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
                hits.append({"file": fname, "kind": "static", "token": tok})
        for tok in priv_low:
            if tok in tl:
                hits.append({"file": fname, "kind": "private_path", "token": f"len={len(tok)}"})
        for tok in dyn_low:
            if tok in tl:
                # Never echo a leaked secret back in full; record hash prefix only
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10]
                hits.append({"file": fname, "kind": "dynamic_manifest_secret", "token": f"sha10={th},len={len(tok)}"})
        for tok, pat in pnm_pats:
            if pat.search(tl):
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10]
                hits.append({"file": fname, "kind": "dynamic_patch_name", "token": f"sha10={th},len={len(tok)}"})
    return hits


def main() -> int:
    install_audit_guard(FORBIDDEN_MAIN, "BLIND_V2_MAIN")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    t_all = time.perf_counter()

    P = _paths()
    ap = argparse.ArgumentParser(description="ONE-SHOT hermetic G02 blind_v2 evaluator (F-006).")
    ap.add_argument("--tier-a-dir", type=Path, required=True, help="Path to Tier A G02 directory.")
    ap.add_argument("--tier-b-dir", type=Path, required=True, help="Path to Tier B G02 directory.")
    ap.add_argument("--out-dir", type=Path, default=P["study"] / "blind_eval_g02_v2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--expected-lock-sha", type=str, default="", help="Optional expected SHA-256 of F006_PRE_BLIND_LOCK.md.")
    ap.add_argument("--dev-smoke", action="store_true", help="Smoke mode on public dev: skips sealed manifest SHA checks and sets blind_v2_queries_opened=0.")
    ap.add_argument("--smoke-limit-a", type=int, default=0, help="Only with --dev-smoke: limit Tier A items (always includes R0_01/02 & M1_08/M3_01 if available).")
    ap.add_argument("--smoke-limit-b", type=int, default=0, help="Only with --dev-smoke: limit Tier B items.")
    args = ap.parse_args()

    if (args.smoke_limit_a > 0 or args.smoke_limit_b > 0) and not args.dev_smoke:
        raise ValueError("--smoke-limit-* requires --dev-smoke!")

    ta_dir = args.tier_a_dir.resolve()
    tb_dir = args.tier_b_dir.resolve()
    ta_man_p = ta_dir / "manifest.json"
    tb_man_p = tb_dir / "manifest.json"

    tracked_files: Dict[str, Path] = {
        "eval_g02_blind_v2": Path(__file__).resolve(),
        "F006_PRE_BLIND_LOCK": P["lock_md"],
        "B1": P["B1"],
        "S1b": P["S1b"],
        "S2b": P["S2b"],
        "S3a": P["S3a"],
        "S3b": P["S3b"],
        "eval_g02_dev": P["eval_g02_dev"],
        "eval_g02_s2": P["eval_g02_s2"],
        "seal_receipt_a": P["seal_receipt_a"],
        "seal_receipt_b": P["seal_receipt_b"],
        "manifest_a": ta_man_p,
        "manifest_b": tb_man_p,
    }
    sha_pre = {k: sha256_file(v) for k, v in tracked_files.items()}

    # Verify locked SHAs
    for k in ("B1", "S1b", "S2b", "S3a", "S3b", "eval_g02_dev", "eval_g02_s2", "seal_receipt_a", "seal_receipt_b"):
        if sha_pre[k] != EXPECTED_SHAS[k]:
            raise AssertionError(f"[F-006] SHA mismatch on {k}: {sha_pre[k]} != {EXPECTED_SHAS[k]}")
    if args.expected_lock_sha and sha_pre["F006_PRE_BLIND_LOCK"] != args.expected_lock_sha.lower():
        raise AssertionError(f"[F-006] Lock MD SHA mismatch: {sha_pre['F006_PRE_BLIND_LOCK']} != {args.expected_lock_sha}")
    if not args.dev_smoke:
        if sha_pre["manifest_a"] != EXPECTED_SHAS["blind_manifest_a"]:
            raise AssertionError(f"[F-006] Tier A blind_v2 manifest SHA mismatch: {sha_pre['manifest_a']}")
        if sha_pre["manifest_b"] != EXPECTED_SHAS["blind_manifest_b"]:
            raise AssertionError(f"[F-006] Tier B blind_v2 manifest SHA mismatch: {sha_pre['manifest_b']}")

    # Verify WINNER_CFG in main()
    obs_main = load_mod("g02_s3b_obs_bm", P["S3b"])
    par_main = obs_main.load_parents(verify_sha=True)
    b1_main = par_main["b1"]
    ev_g02_main = load_mod("eval_g02_dev_bm", P["eval_g02_dev"])
    ev_s2_main = load_mod("eval_g02_s2_bm", P["eval_g02_s2"])
    cfg_main = obs_main.S3bConfig(**WINNER_CFG_DICT)
    assert cfg_main is not None and (not cfg_main.use_s3b2_lockout) and cfg_main.f1_variant == "D15"

    # Build Phase A worker items (STRICTLY audio paths + sr + scale; strip ALL GT/notes/tracks/patch metadata!)
    ma_raw = json.loads(ta_man_p.read_text(encoding="utf-8"))
    mb_raw = json.loads(tb_man_p.read_text(encoding="utf-8"))

    ta_recs = list(ma_raw["records"])
    if args.dev_smoke and args.smoke_limit_a > 0:
        must = [r for r in ta_recs if r["excerpt_id"] in ("R0_01_scale_05x_3trk_plate", "R0_02_scale_20x_3trk_plate", "M1_08_ctrl_2trk_mod_bed_only", "M3_01_2trk_poly_rest_octleap")]
        rest = [r for r in ta_recs if r not in must]
        ta_recs = (must + rest)[: max(len(must), args.smoke_limit_a)]
    tb_hdrs = list(mb_raw["arrangements"])
    if args.dev_smoke and args.smoke_limit_b > 0:
        tb_hdrs = tb_hdrs[: args.smoke_limit_b]
    if not args.dev_smoke:
        assert len(ta_recs) == 36, f"Expected 36 Tier A blind_v2 records, got {len(ta_recs)}"
        assert len(tb_hdrs) == 8, f"Expected 8 Tier B blind_v2 arrangements, got {len(tb_hdrs)}"

    worker_items: List[Dict[str, Any]] = []
    ta_public_meta: Dict[str, Dict[str, Any]] = {}
    tb_public_meta: Dict[str, Dict[str, Any]] = {}
    tb_slug_map: Dict[str, str] = {}
    seen_arr_ids: Set[str] = set()

    for rec in ta_recs:
        eid = str(rec["excerpt_id"])
        key = f"TA::{eid}"
        worker_items.append({
            "key": key, "suite": "TA", "item_id": eid,
            "sr": int(rec["sample_rate"]), "scale": 1.0,
            "audio_abs": str((ta_dir / rec["audio_relpath"]).resolve()),
        })
        ta_public_meta[key] = {
            "excerpt_id": eid, "tier": str(rec["tier"]),
            "duration_s": float(rec["duration_s"]),
            "is_control": bool(rec["is_control"]), "is_gating": bool(rec["is_gating"]),
        }

    for hdr in tb_hdrs:
        slug = str(hdr["slug"])
        arr_id = _sanitize_arr_id(slug)
        if not args.dev_smoke:
            assert arr_id.startswith("g2b_"), f"Non-blind_v2 arrangement_id: {arr_id}"
        assert arr_id not in seen_arr_ids, f"Duplicate sanitized arrangement_id: {arr_id}"
        seen_arr_ids.add(arr_id)
        key = f"TB::{arr_id}"
        tb_slug_map[key] = slug
        worker_items.append({
            "key": key, "suite": "TB", "item_id": arr_id,
            "sr": int(hdr["native_sr"]), "scale": FS_G02,
            "audio_abs": str((tb_dir / hdr["audio_relpath"]).resolve()),
        })
        tb_public_meta[key] = {
            "arrangement_id": arr_id,
            "duration_s": float(hdr["duration_s"]),
            "n_tracks": int(hdr["n_tracks"]),
            "n_gt_header": int(hdr["n_gt_notes"]),
            "is_crisp_attack": bool(hdr["is_crisp_attack"]),
            "is_crisp_release": bool(hdr["is_crisp_release"]),
        }

    # Drop raw manifests from Phase A memory until Phase B (reload GT strictly in Phase B!)
    del ma_raw, mb_raw

    # Balance shards: one 16 s Tier B mix per worker first, then round-robin Tier A
    worker_items.sort(key=lambda d: d["key"])
    n_w = max(1, min(int(args.workers), len(worker_items)))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_w)]
    tb_ws = [it for it in worker_items if it["suite"] == "TB"]
    ta_ws = [it for it in worker_items if it["suite"] == "TA"]
    for i, it in enumerate(tb_ws):
        shards[i % n_w].append(it)
    for i, it in enumerate(ta_ws):
        shards[i % n_w].append(it)
    for sh in shards:
        sh.sort(key=lambda d: d["key"])

    mode_lbl = "DEV_SMOKE" if args.dev_smoke else "ONE_SHOT_BLIND_V2"
    print(f"[eval_g02_blind_v2] mode={mode_lbl} items={len(worker_items)} (TA={len(ta_ws)}, TB={len(tb_ws)}) workers={n_w}", flush=True)

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(n_w)]
    res_q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_loop, args=(wid, str(P["S3b"]), str(P["eval_g02_dev"]), shards[wid], cmd_qs[wid], res_q))
        for wid in range(n_w)
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / "blind_v2_predictions.json"
    seal_path = args.out_dir / "pre_grade_seal.json"
    res_path = args.out_dir / "g02_blind_v2_results.json"
    rec_path = args.out_dir / "recount_receipt.json"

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
            "schema": "g02_blind_v2_predictions_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "targets_opened": False,
            "winner_cfg": WINNER_CFG_DICT,
            "phase_a_wall_s": phase_a_wall,
            "predictions": {k: preds_by_key[k] for k in sorted(preds_by_key)},
        }
        pred_text = json.dumps(pred_payload, sort_keys=True)
        pred_path.write_text(pred_text, encoding="utf-8")
        pred_sha = sha256_file(pred_path)
        pred_bytes = pred_path.stat().st_size

        seal_payload = {
            "schema": "g02_blind_v2_pre_grade_seal_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "targets_opened": False,
            "predictions_file": pred_path.name,
            "predictions_sha256": pred_sha,
            "predictions_bytes": pred_bytes,
            "winner_cfg": WINNER_CFG_DICT,
            "sha_pre": sha_pre,
            "n_items": len(preds_by_key),
        }
        seal_text = json.dumps(seal_payload, indent=2, sort_keys=True)
        seal_path.write_text(seal_text, encoding="utf-8")
        seal_sha = sha256_file(seal_path)
        print(f"[Phase A] SEALED in {phase_a_wall}s | pred_sha={pred_sha[:12]} ({pred_bytes} B) seal_sha={seal_sha[:12]}", flush=True)

        # --- PHASE B: Re-verify seal, THEN open GT & run S3a Oracle + oracle_k ---
        pred_sha_check = sha256_file(pred_path)
        seal_read = json.loads(seal_path.read_text(encoding="utf-8"))
        seal_match = bool(pred_sha_check == seal_read["predictions_sha256"] and seal_read["targets_opened"] is False)
        if not seal_match:
            raise AssertionError("[Phase B] pre_grade_seal SHA mismatch!")
        preds_locked = json.loads(pred_path.read_text(encoding="utf-8"))["predictions"]

        t_pb = time.perf_counter()
        ma_gt = json.loads(ta_man_p.read_text(encoding="utf-8"))
        mb_gt = json.loads(tb_man_p.read_text(encoding="utf-8"))
        ta_rec_by_id = {str(r["excerpt_id"]): r for r in ma_gt["records"]}
        mb_hdr_by_slug = {str(h["slug"]): h for h in mb_gt["arrangements"]}

        gt_store: Dict[str, Dict[str, Any]] = {}
        dynamic_secrets: List[str] = []
        patch_name_secrets: List[str] = []
        gt_batch_for_workers: Dict[str, Dict[str, Any]] = {}

        for key, pm in ta_public_meta.items():
            rec = ta_rec_by_id[pm["excerpt_id"]]
            gt = list(rec["notes"])
            k_gt = len({str(n["track_id"]) for n in gt})
            gt_store[key] = {"gt": gt, "rest_windows_s": list(rec.get("rest_windows_s", [])), "k_gt": k_gt}
            gt_batch_for_workers[key] = {
                "gt": gt, "cluster_gap_s": 0.008, "k_gt": k_gt,
                "run_oracle_k": bool(pm["tier"] == "M3"),
                "keep_scores": bool(pm["excerpt_id"] in ("R0_01_scale_05x_3trk_plate", "R0_02_scale_20x_3trk_plate")),
            }

        for key, pm in tb_public_meta.items():
            slug = tb_slug_map[key]
            hdr = mb_hdr_by_slug[slug]
            dynamic_secrets.extend([slug, str(hdr.get("audio_relpath", "")), str(hdr.get("audio_sha256", ""))])
            for tr in hdr.get("tracks", []):
                dynamic_secrets.extend([
                    str(tr.get("patch_id", "")),
                    str(tr.get("midi_sha256", "")), str(tr.get("phrase_a_sha256", "")), str(tr.get("phrase_b_sha256", "")),
                ])
                if tr.get("patch_name"):
                    patch_name_secrets.append(str(tr.get("patch_name", "")))
            am = json.loads((tb_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
            gt = list(am["notes"])
            k_gt = int(am["n_tracks"])
            gt_store[key] = {"gt": gt, "rest_windows_s": [], "k_gt": k_gt}
            gt_batch_for_workers[key] = {
                "gt": gt, "cluster_gap_s": 0.015, "k_gt": k_gt,
                "run_oracle_k": True, "keep_scores": False,
            }

        for wid, q in enumerate(cmd_qs):
            sub_gt = {it["key"]: gt_batch_for_workers[it["key"]] for it in shards[wid]}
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
        print(f"[Phase B] S3a Oracle (B1 + C1_v2) + oracle_k done in {phase_b_oracle_wall}s", flush=True)
    finally:
        for q in cmd_qs:
            q.put(("STOP",))
        for p in procs:
            p.join(timeout=30)

    # Check S2b event-level invariance (must be exact 0.0!)
    f1_max_inv_delta = 0.0
    for key, pd in preds_locked.items():
        f1_max_inv_delta = max(
            f1_max_inv_delta,
            _event_inv_delta(pd["arm2_s1b_s3b"], pd["arm2_s1b_d15"]),
            _event_inv_delta(pd["arm3_s3b_s3b"], pd["arm3_s3b_d15"]),
            _event_inv_delta(pd["arm3_s3b_s3b"], pd["arm3_s3b_ild_blend"]),
        )

    # Check oracle_k collapses
    ora_k_collapses: Dict[str, Dict[str, int]] = {
        m: {"collapses": 0, "checked": 0} for m in ("arm2_s1b_d15", "arm3_s3b_d15", "arm3_s3b_ild_blend")
    }
    for key, ob in ora_by_key.items():
        k_gt = gt_store[key]["k_gt"]
        for m in ora_k_collapses:
            rec_ok = ob["oracle_k_hat"].get(m)
            if rec_ok is not None and int(rec_ok["m_nodes"]) >= k_gt:
                ora_k_collapses[m]["checked"] += 1
                if int(rec_ok["k_hat"]) < k_gt:
                    ora_k_collapses[m]["collapses"] += 1

    # Arm definitions (derived k1 views share exact cached events with track_id="track_1")
    arm_specs = [
        ("arm1_b1", "primary_baseline_1", "B1 (legacy s3b)", "arm1_b1", False, "ora_b1"),
        ("arm1_b1_k1", "diagnostic_only", "B1 (k=1) [DIAGNOSTIC-ONLY]", "arm1_b1", True, "ora_b1"),
        ("arm2_s1b_d15", "primary_baseline_2", "S1b + S2b D15", "arm2_s1b_d15", False, "ora_b1"),
        ("arm2_s1b_s3b", "diagnostic_only", "S1b (legacy s3b) [DIAGNOSTIC-ONLY]", "arm2_s1b_s3b", False, "ora_b1"),
        ("arm2_s1b_k1", "diagnostic_only", "S1b (k=1) [DIAGNOSTIC-ONLY]", "arm2_s1b_s3b", True, "ora_b1"),
        ("arm3_s3b_d15", "sole_headline_champion", "S3b-3b + S2b D15 [SOLE HEADLINE]", "arm3_s3b_d15", False, "ora_c1"),
        ("arm3_s3b_ild_blend", "diagnostic_only_not_selectable", "S3b-3b + S2b ild_blend [DIAGNOSTIC-ONLY — NOT HEADLINE, NOT SELECTABLE]", "arm3_s3b_ild_blend", False, "ora_c1"),
        ("arm3_s3b_s3b", "diagnostic_only_not_selectable", "S3b-3b (legacy s3b) [DIAGNOSTIC-ONLY — NOT HEADLINE, NOT SELECTABLE]", "arm3_s3b_s3b", False, "ora_c1"),
        ("arm3_s3b_k1", "diagnostic_only_not_selectable", "S3b-3b (k=1) [DIAGNOSTIC-ONLY — NOT HEADLINE, NOT SELECTABLE]", "arm3_s3b_s3b", True, "ora_c1"),
    ]

    def _get_ev(key: str, src_field: str, force_k1: bool) -> List[Dict[str, Any]]:
        evs = preds_locked[key][src_field]
        return [{**e, "track_id": "track_1"} for e in evs] if force_k1 else evs

    # S3a Oracle summaries & scale diff
    ora_scale_inv: Dict[str, Any] = {}
    k_r01 = "TA::R0_01_scale_05x_3trk_plate"
    k_r02 = "TA::R0_02_scale_20x_3trk_plate"
    if k_r01 in ora_by_key and k_r02 in ora_by_key:
        for oname, sfld in (("B1", "sc_b1"), ("C1_v2", "sc_c1")):
            a1 = np.asarray(ora_by_key[k_r01][sfld], dtype=np.float64)
            a2 = np.asarray(ora_by_key[k_r02][sfld], dtype=np.float64)
            diff = float(np.max(np.abs(a1 - a2))) if a1.shape == a2.shape else float("inf")
            ora_scale_inv[oname] = {"max_abs_diff": diff, "bit_exact": bool(diff == 0.0), "shape": list(a1.shape)}

    oracle_summary: Dict[str, Any] = {}
    for oname, ofld in (("B1", "ora_b1"), ("C1_v2", "ora_c1")):
        ta_by_t: Dict[str, Any] = {}
        for tier in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "R0"):
            ks = [k for k, pm in ta_public_meta.items() if pm["tier"] == tier]
            if ks:
                ta_by_t[tier] = {
                    "n": len(ks),
                    "f1": round(float(np.mean([ora_by_key[k][ofld]["f1"] for k in ks])), 4),
                    "auroc": round(float(np.mean([ora_by_key[k][ofld]["auroc"] for k in ks])), 4),
                    "pr_auc": round(float(np.mean([ora_by_key[k][ofld]["pr_auc"] for k in ks])), 4),
                }
        tb_ks = sorted(tb_public_meta.keys())
        tb_per = {tb_public_meta[k]["arrangement_id"]: ora_by_key[k][ofld] for k in tb_ks}
        oracle_summary[oname] = {
            "tier_a_by_tier": ta_by_t,
            "tier_b_all_mean": {
                "f1": round(float(np.mean([ora_by_key[k][ofld]["f1"] for k in tb_ks])), 4) if tb_ks else 0.0,
                "auroc": round(float(np.mean([ora_by_key[k][ofld]["auroc"] for k in tb_ks])), 4) if tb_ks else 0.0,
                "pr_auc": round(float(np.mean([ora_by_key[k][ofld]["pr_auc"] for k in tb_ks])), 4) if tb_ks else 0.0,
            },
            "tier_b_per_item": tb_per,
        }

    # Score every arm
    arms_out: Dict[str, Any] = {}
    for arm_id, role, label, src_field, force_k1, own_ora_fld in arm_specs:
        ta_rows: List[Dict[str, Any]] = []
        for key in sorted(ta_public_meta.keys()):
            pm = ta_public_meta[key]
            eid = pm["excerpt_id"]
            gt = gt_store[key]["gt"]
            ev = _get_ev(key, src_field, force_k1)
            g100 = _events_to_grid100(ev, pm["duration_s"])
            m50 = ev_g02_main.match_mirex_events(gt, ev, 0.050, False)
            m100 = ev_g02_main.match_mirex_events(gt, ev, 0.100, False)
            off50 = ev_g02_main.match_mirex_events(gt, ev, 0.050, True)
            fr = b1_main._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2_main.score_track_detailed(gt, ev, tol_s=0.060)
            rest_fp = rest_tot = 0
            for t0, t1 in gt_store[key]["rest_windows_s"]:
                f0 = int(math.ceil(t0 / 0.10))
                f1 = min(len(g100), int(math.floor(t1 / 0.10)))
                if f1 > f0:
                    sl = g100[f0:f1]
                    rest_tot += int(len(sl))
                    rest_fp += int(np.sum(np.any(sl > 0.0, axis=1)))
            cd: Dict[str, Any] = {}
            if pm["tier"] == "M1" and pm["is_control"]:
                cd.update(_decompose_ctrl_fps(gt, ev, 0.050))
            elif eid == "M2_04_ctrl_hold_under_release":
                gq_list = [n for n in gt if int(n["track_id"]) == 1]
                if gq_list:
                    gq = gq_list[0]
                    me = max((float(e["offset_s"]) for e in ev if int(e["pitch_midi"]) == int(gq["pitch_midi"])), default=0.0)
                    cd["quiet_note_max_end_s"] = round(me, 3)
                    cd["quiet_note_gt_end_s"] = round(float(gq["offset_s"]), 3)
                    cd["premature_chop"] = bool(me < float(gq["offset_s"]) - 0.15)
            elif eid == "R0_06_trap_clack_and_tremolo":
                cd["clack_window_ev"] = int(sum(1 for e in ev if float(e["onset_s"]) < 1.0))
                cd["tremolo_window_ev"] = int(sum(1 for e in ev if float(e["onset_s"]) >= 1.0))
            ta_rows.append({
                "excerpt_id": eid, "tier": pm["tier"], "is_control": pm["is_control"], "is_gating": pm["is_gating"],
                "n_gt": len(gt), "n_pred": len(ev),
                "m50_raw": round(float(m50["f1"]), 4), "m100_raw": round(float(m100["f1"]), 4),
                "off50_raw": round(float(off50["f1"]), 4), "fr100_raw": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "m60": det["m_tol"], "ratio": det["ratio"],
                "id_switches": det["id_switches"], "ari": det["ari"], "nmi": det["nmi"],
                "v_measure": det["v_measure"], "purity": det["purity"],
                "k_gt": det["k_gt"], "k_hat": det["k_hat"], "exact_k": det["exact_k"],
                "rest_fp": rest_fp, "rest_tot": rest_tot, "ctrl_diag": cd,
            })

        ta_by_tier: Dict[str, Any] = {}
        for tier in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "R0"):
            sub = [r for r in ta_rows if r["tier"] == tier]
            if not sub:
                continue
            ta_by_tier[tier] = {
                "n": len(sub), "is_gating": bool(tier != "M4_DIAG"),
                "m50_raw": round(float(np.mean([r["m50_raw"] for r in sub])), 4),
                "m100_raw": round(float(np.mean([r["m100_raw"] for r in sub])), 4),
                "off50_raw": round(float(np.mean([r["off50_raw"] for r in sub])), 4),
                "fr100_raw": round(float(np.mean([r["fr100_raw"] for r in sub])), 4),
                "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
                "id_switches": int(sum(r["id_switches"] for r in sub)),
                "ari": round(float(np.mean([r["ari"] for r in sub])), 4),
                "nmi": round(float(np.mean([r["nmi"] for r in sub])), 4),
                "v_measure": round(float(np.mean([r["v_measure"] for r in sub])), 4),
                "purity": round(float(np.mean([r["purity"] for r in sub])), 4),
                "exact_k": f"{sum(int(r['exact_k']) for r in sub)}/{len(sub)}",
                "mean_k_hat": round(float(np.mean([r["k_hat"] for r in sub])), 2),
                "mean_k_gt": round(float(np.mean([r["k_gt"] for r in sub])), 2),
                "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                "rest_tot": int(sum(r["rest_tot"] for r in sub)),
                "n_pred": int(sum(r["n_pred"] for r in sub)),
                "n_gt": int(sum(r["n_gt"] for r in sub)),
            }
        m1_nc = [r for r in ta_rows if r["tier"] == "M1" and not r["is_control"]]
        gating_tiers = [t for t in ("M1", "M2", "M3", "M4", "M5", "R0") if t in ta_by_tier]
        ta_gating_mean = round(float(np.mean([ta_by_tier[t]["m50_raw"] for t in gating_tiers])), 4) if gating_tiers else 0.0

        r0_scale = (
            _check_scale_pair(_get_ev(k_r01, src_field, force_k1), _get_ev(k_r02, src_field, force_k1), ev_s2_main._ari_nmi_v)
            if (k_r01 in preds_locked and k_r02 in preds_locked)
            else {"events_identical": False, "missing": True}
        )

        # Tier B
        tb_rows: List[Dict[str, Any]] = []
        for key in sorted(tb_public_meta.keys()):
            pm = tb_public_meta[key]
            arr_id = pm["arrangement_id"]
            gt = gt_store[key]["gt"]
            ev = _get_ev(key, src_field, force_k1)
            g100 = _events_to_grid100(ev, pm["duration_s"])
            m50 = ev_g02_main.match_mirex_events(gt, ev, 0.050, False)
            m100 = ev_g02_main.match_mirex_events(gt, ev, 0.100, False)
            off50 = ev_g02_main.match_mirex_events(gt, ev, 0.050, True)
            fr = b1_main._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            oct50 = _match_octave_folded(gt, ev, 0.050)
            oct100 = _match_octave_folded(gt, ev, 0.100)
            det = ev_s2_main.score_track_detailed(gt, ev, tol_s=0.060)
            own_ora_f1 = float(ora_by_key[key][own_ora_fld]["f1"])
            b1_ora_f1 = float(ora_by_key[key]["ora_b1"]["f1"])
            tb_rows.append({
                "arrangement_id": arr_id,
                "n_tracks": pm["n_tracks"],
                "n_gt": len(gt), "n_pred": len(ev),
                "density": round(len(ev) / max(len(gt), 1), 3),
                "is_crisp_attack": pm["is_crisp_attack"],
                "is_crisp_release": pm["is_crisp_release"],
                "m50_raw": round(float(m50["f1"]), 4), "m50_p": round(float(m50["prec"]), 4), "m50_r": round(float(m50["rec"]), 4),
                "m100_raw": round(float(m100["f1"]), 4),
                "off50_raw": round(float(off50["f1"]), 4),
                "fr100_raw": round(float(fr.get("frame_f1", 0.0)), 4),
                "m50_oct_sec": oct50["f1"], "m50_oct_only_tp": oct50["tp_oct_only"],
                "m100_oct_sec": oct100["f1"],
                "track_f1": det["track_f1"], "m60": det["m_tol"], "ratio": det["ratio"],
                "id_switches": det["id_switches"], "ari": det["ari"], "nmi": det["nmi"],
                "v_measure": det["v_measure"], "purity": det["purity"],
                "k_gt": det["k_gt"], "k_hat": det["k_hat"], "exact_k": det["exact_k"],
                "capture_ratio_own_ora": round(float(m50["f1"]) / max(own_ora_f1, 1e-6), 4) if own_ora_f1 > 0 else 0.0,
                "capture_ratio_b1_ora": round(float(m50["f1"]) / max(b1_ora_f1, 1e-6), 4) if b1_ora_f1 > 0 else 0.0,
            })

        crisp_rows = [r for r in tb_rows if r["is_crisp_release"]]
        core_rows = [r for r in tb_rows if int(r["arrangement_id"].split("_")[1]) <= 6]
        extra_rows = [r for r in tb_rows if int(r["arrangement_id"].split("_")[1]) >= 7]

        arms_out[arm_id] = {
            "role": role, "label": label,
            "tier_a_gating_mean_m50": ta_gating_mean,
            "tier_a_m1_non_ctrl_m50": round(float(np.mean([r["m50_raw"] for r in m1_nc])), 4) if m1_nc else None,
            "tier_a_by_tier": ta_by_tier,
            "tier_a_r0_scale_inv": r0_scale,
            "tier_a_rows": ta_rows,
            "tier_b_all": _agg_tb_slice(tb_rows),
            "tier_b_crisp": _agg_tb_slice(crisp_rows),
            "tier_b_core_6": _agg_tb_slice(core_rows),
            "tier_b_extra_2": _agg_tb_slice(extra_rows),
            "tier_b_rows": tb_rows,
        }

    # Paired comparisons (SOLE HEADLINE `arm3_s3b_d15` vs `arm1_b1` & `arm2_s1b_d15`)
    a1 = arms_out["arm1_b1"]
    a2 = arms_out["arm2_s1b_d15"]
    a3 = arms_out["arm3_s3b_d15"]
    paired: Dict[str, Any] = {}
    for cmp_name, ref_arm in (("arm3_vs_arm1_b1", a1), ("arm3_vs_arm2_s1b_d15", a2)):
        r_map = {r["arrangement_id"]: r for r in ref_arm["tier_b_rows"]}
        t_rows = a3["tier_b_rows"]
        paired[cmp_name] = {
            mk: {
                "delta_mean": round(float(a3["tier_b_all"][mk] - ref_arm["tier_b_all"][mk]), 4),
                **_paired_wtl([r[mk] for r in t_rows], [r_map[r["arrangement_id"]][mk] for r in t_rows]),
            }
            for mk in ("m50_raw", "m100_raw", "off50_raw", "fr100_raw", "track_f1", "m50_oct_sec")
        } if t_rows else {}

    # Track `PRE == POST` SHAs
    sha_post = {k: sha256_file(v) for k, v in tracked_files.items()}
    sha_ok = all(sha_pre[k] == sha_post[k] for k in tracked_files)

    # Pre-registered F-006 verdict evaluation (evaluated strictly on `arm3_s3b_d15`!)
    tb1, tb2, tb3 = a1["tier_b_all"], a2["tier_b_all"], a3["tier_b_all"]
    r0_rest_fp = a3["tier_a_by_tier"].get("R0", {}).get("rest_fp", 0)
    m2_rest_fp = a3["tier_a_by_tier"].get("M2", {}).get("rest_fp", 0)
    m5_a3 = a3["tier_a_by_tier"].get("M5", {}).get("m50_raw", 0.0)
    safety_checks = {
        "S1_custody_and_integrity": bool(sha_ok and seal_match),
        "S2_r0_scale_inv_exact": bool(
            a3["tier_a_r0_scale_inv"].get("events_identical", False)
            and a3["tier_a_r0_scale_inv"].get("track_partition_ari", 0.0) == 1.0
            and float(ora_scale_inv.get("C1_v2", {}).get("max_abs_diff", float("inf"))) < 1e-12
        ),
        "S3_f1_event_invariance": bool(f1_max_inv_delta == 0.0),
        "S4_zero_oracle_k_collapse": bool(
            ora_k_collapses["arm3_s3b_d15"]["checked"] > 0
            and ora_k_collapses["arm3_s3b_d15"]["collapses"] == 0
        ),
        "S5_rest_and_density": bool(
            r0_rest_fp <= 2 and m2_rest_fp <= 2
            and tb3.get("density_min", 0.0) >= 0.45 and tb3.get("density_max", 99.0) <= 1.45
        ),
    }
    if tb3.get("n", 0) > 0:
        d_m50_b1 = tb3["m50_raw"] - tb1["m50_raw"]
        d_m50_s1 = tb3["m50_raw"] - tb2["m50_raw"]
        d_off_b1 = tb3["off50_raw"] - tb1["off50_raw"]
        d_off_s1 = tb3["off50_raw"] - tb2["off50_raw"]
        d_fr_b1 = tb3["fr100_raw"] - tb1["fr100_raw"]
        d_fr_s1 = tb3["fr100_raw"] - tb2["fr100_raw"]
        d_tf_b1 = tb3["track_f1"] - tb1["track_f1"]
        d_tf_s1 = tb3["track_f1"] - tb2["track_f1"]
        d_ta_b1 = a3["tier_a_gating_mean_m50"] - a1["tier_a_gating_mean_m50"]
        gen_checks = {
            "G1_tb_m50_vs_b1_ge_0015": bool(d_m50_b1 >= 0.0150 - 1e-12),
            "G2_tb_m50_vs_s1b_ge_0005": bool(d_m50_s1 >= 0.0050 - 1e-12),
            "G3_tb_off50_nonreg": bool(d_off_b1 >= -1e-12 and d_off_s1 >= -0.0050 - 1e-12),
            "G4_tb_fr100_lift": bool(d_fr_b1 >= 0.0300 - 1e-12 and d_fr_s1 >= -0.0150 - 1e-12),
            "G5_tb_trackf1_lift": bool(d_tf_b1 >= 0.1000 - 1e-12 and d_tf_s1 >= -1e-12),
            "G6_ta_gating_and_m5": bool(d_ta_b1 >= 0.0200 - 1e-12 and m5_a3 >= 0.8500 - 1e-12),
        }
        partial_ok = bool(d_m50_b1 > 0.0 and d_fr_b1 >= 0.0150 - 1e-12 and d_tf_b1 >= 0.0800 - 1e-12)
        stretch = {
            "M1_ge_075": bool(a3["tier_a_by_tier"].get("M1", {}).get("m50_raw", 0.0) >= 0.75),
            "M2_off50_ge_055": bool(a3["tier_a_by_tier"].get("M2", {}).get("off50_raw", 0.0) >= 0.55),
            "TB_m50_vs_b1_ge_010": bool(d_m50_b1 >= 0.10),
            "TB_off50_vs_b1_ge_015": bool(d_off_b1 >= 0.15),
        }
    else:
        gen_checks = {}
        partial_ok = False
        stretch = {}

    if args.dev_smoke:
        verdict = "DEV_SMOKE_ONLY"
    elif all(safety_checks.values()) and all(gen_checks.values()):
        verdict = "PASS"
    elif all(safety_checks.values()) and partial_ok:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    free_gb = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    results_payload: Dict[str, Any] = {
        "schema": "g02_blind_v2_results_v1",
        "mode": mode_lbl,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "authority": "F006_PRE_BLIND_LOCK.md / Entry 051 (#370) / Entry 052",
        "sole_headline_arm": "arm3_s3b_d15",
        "secondary_policy": "strict_zero_bank_plus_octave_folded_M50_oct",
        "blind_v2_queries_opened": 0 if args.dev_smoke else 1,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "workers": n_w,
        "init_wall_s": init_wall,
        "phase_a_wall_s": phase_a_wall,
        "phase_b_oracle_wall_s": phase_b_oracle_wall,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "free_disk_gb": free_gb,
        "winner_cfg": WINNER_CFG_DICT,
        "pre_grade_seal_sha256": seal_sha,
        "predictions_sha256": pred_sha,
        "pre_grade_seal_match": seal_match,
        "sha_pre": sha_pre,
        "sha_post": sha_post,
        "sha_pre_eq_post": sha_ok,
        "f1_max_inv_delta": f1_max_inv_delta,
        "oracle_k_collapses": ora_k_collapses,
        "oracle_r0_scale_inv": ora_scale_inv,
        "oracle_summary": oracle_summary,
        "safety_checks": safety_checks,
        "generalization_checks": gen_checks,
        "contract_s5_stretch_scorecard": stretch,
        "headline_verdict": verdict,
        "verdict_scope_note": "Staged G02 unseen-generalization verdict over B1 & S1b+S2b D15; distinct from Phase 0 G02_CONTRACT.md §5 absolute stretch targets.",
        "paired_comparisons_tier_b_all": paired,
        "arms": arms_out,
    }
    nonfin = _check_nonfinite(results_payload) + _check_nonfinite(preds_locked)
    results_payload["nonfinite_count"] = nonfin

    res_text = json.dumps(results_payload, indent=2)
    res_path.write_text(res_text, encoding="utf-8")
    res_sha = sha256_file(res_path)

    # Zero-leak scan across all 3 emitted public JSONs
    static_schema_guard = "tier_a_rows tier_b_rows g02_blind_v2_results_v1"
    priv_tokens: List[str] = []
    if not args.dev_smoke:
        priv_tokens.extend([str(ta_dir).replace("\\", "/"), str(tb_dir).replace("\\", "/")])
        for dn in (ta_dir.name, tb_dir.name):
            if len(dn) >= 8 and dn.lower() not in static_schema_guard:
                priv_tokens.append(dn)
        if len(ta_dir.parent.parent.name) >= 8:
            priv_tokens.append(ta_dir.parent.parent.name)
    leak_hits = _zero_leak_scan(
        {
            pred_path.name: pred_text,
            seal_path.name: seal_text,
            res_path.name: res_text,
        },
        dynamic_secrets=dynamic_secrets,
        private_dir_tokens=priv_tokens,
        patch_name_secrets=patch_name_secrets,
    )
    if (leak_hits or nonfin > 0) and not args.dev_smoke:
        verdict = "FAIL"
        results_payload["safety_checks"]["S1_custody_and_integrity"] = False
        results_payload["headline_verdict"] = verdict
        res_text = json.dumps(results_payload, indent=2)
        res_path.write_text(res_text, encoding="utf-8")
        res_sha = sha256_file(res_path)

    verified = bool(sha_ok and seal_match and nonfin == 0 and len(leak_hits) == 0)
    recount_payload = {
        "schema": "g02_blind_v2_recount_receipt_v1",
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
        "blind_v2_queries_opened": 0 if args.dev_smoke else 1,
        "permanently_retired": bool(not args.dev_smoke),
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "headline_verdict": verdict,
        "sole_headline_arm": "arm3_s3b_d15",
        "artifacts": {
            pred_path.name: {"sha256": pred_sha, "bytes": pred_bytes},
            seal_path.name: {"sha256": seal_sha, "bytes": seal_path.stat().st_size},
            res_path.name: {"sha256": res_sha, "bytes": res_path.stat().st_size},
        },
        "free_disk_gb": free_gb,
        "total_wall_s": results_payload["total_wall_s"],
    }
    rec_path.write_text(json.dumps(recount_payload, indent=2), encoding="utf-8")

    # Compact console summary (100% sanitized!)
    print(f"\n=== G02 {mode_lbl} SUMMARY (verdict={verdict}, status={recount_payload['status']}, wall={results_payload['total_wall_s']}s) ===")
    print(f"  Oracle TB: B1 F1={oracle_summary['B1']['tier_b_all_mean']['f1']:.4f} | C1_v2 F1={oracle_summary['C1_v2']['tier_b_all_mean']['f1']:.4f} | scale_inv={ora_scale_inv}")
    for aid, role, _, _, _, _ in arm_specs:
        ar = arms_out[aid]
        tb = ar["tier_b_all"]
        tag = "*" if role == "sole_headline_champion" else ("+" if role.startswith("primary") else "-")
        print(
            f"  [{tag}] {aid:20s} | TB M50={tb.get('m50_raw',0):.4f} M100={tb.get('m100_raw',0):.4f} "
            f"Off50={tb.get('off50_raw',0):.4f} Fr100={tb.get('fr100_raw',0):.4f} "
            f"TrkF1={tb.get('track_f1',0):.4f}(sw={tb.get('id_switches',0):3d},ARI={tb.get('ari',0):.4f},k={tb.get('exact_k','-')}) "
            f"oct50={tb.get('m50_oct_sec',0):.4f} | TA={ar['tier_a_gating_mean_m50']:.4f}"
        )
    print(f"  safety={safety_checks}")
    print(f"  gen   ={gen_checks}")
    print(f"  stretch(S5)={stretch}")
    print(f"  sha_ok={sha_ok} ({len(tracked_files)}/{len(tracked_files)}) seal={seal_match} nonfin={nonfin} leaks={len(leak_hits)} f1_inv={f1_max_inv_delta} ora_k={ora_k_collapses}")
    print(f"  out={args.out_dir.name} free_disk={free_gb}GB")
    return 0 if verified else 2


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
