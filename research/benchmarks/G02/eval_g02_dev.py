#!/usr/bin/env python3
"""Reusable `G02` `dev` Evaluator & Phase 0b `B1` Baseline Harness (`R71-Branch-G`).

STRICT GOVERNANCE & CUSTODY (`G02_CONTRACT.md` + Director Entry 040):
- Installs `sys.addaudithook` blocking read/stat/listdir access to `custodian_private`,
  `external_eval`, `build_external_eval.py`, AND `general_separator_bank` (`0` reads during inference!).
- Imports observer SHA-locked at runtime (`--expected-sha`). Default: archived `G01` Champion `B1`
  (`g01_s3_observer.py`, `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`).
- Zero real audio enrolled (`0` enrollment reads).
- Logs complete `S3a` `Oracle F1 / AUROC / PR-AUC` + blind tracker `M50 / M100 / Off50 / Fr100 /
  Track-F1 / ID-switches / n_pred / n_gt / n_pred_tracks / tracker_capture_ratio / rest_fp /
  R0_01==R0_02` scale invariance / Entry 040 control checks.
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
import soundfile as sf

FS_REF = 8388608.0
MIDI_KEYS = list(range(21, 109))
FORBIDDEN_SUBSTRS = (
    "custodian_private",
    "external_eval",
    "build_external_eval",
    "general_separator_bank",
    "pairing.json",
)


def install_audit_guard() -> None:
    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob"):
            for a in args[:1]:
                if isinstance(a, (str, bytes, Path)):
                    s = str(a).lower().replace("\\", "/")
                    for bad in FORBIDDEN_SUBSTRS:
                        if bad in s:
                            raise PermissionError(f"[G02 AUDIT GUARD] Blocked access to forbidden path: {a}")
    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def auroc_and_prauc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    yt = y_true.astype(np.int32).ravel()
    ys = y_score.astype(np.float64).ravel()
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0
    order = np.argsort(-ys, kind="mergesort")
    yt_s = yt[order]
    ys_s = ys[order]
    # Handle ties via group averaging for AUROC
    distinct = np.where(np.diff(ys_s) != 0)[0]
    thr_idx = np.r_[distinct, len(yt_s) - 1]
    tps = np.cumsum(yt_s)[thr_idx].astype(np.float64)
    fps = (1 + thr_idx - tps).astype(np.float64)
    tps_z = np.r_[0.0, tps]
    fps_z = np.r_[0.0, fps]
    fpr = fps_z / n_neg
    tpr = tps_z / n_pos
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / n_pos
    rec_z = np.r_[0.0, rec]
    prauc = float(np.sum((rec_z[1:] - rec_z[:-1]) * prec))
    return round(auroc, 4), round(prauc, 4)


def match_mirex_events(
    gt_notes: List[Dict[str, Any]],
    pred_events: List[Dict[str, Any]],
    onset_tol_s: float = 0.050,
    check_offset: bool = False,
) -> Dict[str, Any]:
    """Standard MIREX-style 1-to-1 greedy pitch+onset (+optional offset) bipartite matcher."""
    pairs = []
    for gi, g in enumerate(gt_notes):
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        goff = float(g["offset_s"])
        gdur = max(0.0, goff - gon)
        off_tol = max(0.050, 0.20 * gdur)
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) != gp:
                continue
            don = abs(float(p["onset_s"]) - gon)
            if don > onset_tol_s + 1e-9:
                continue
            if check_offset:
                doff = abs(float(p["offset_s"]) - goff)
                if doff > off_tol + 1e-9:
                    continue
                pairs.append((don + 0.5 * doff, gi, pi, don))
            else:
                pairs.append((don, gi, pi, don))
    pairs.sort(key=lambda x: x[0])
    ug: Set[int] = set()
    up: Set[int] = set()
    errs: List[float] = []
    for _, gi, pi, don in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
            errs.append(don * 1000.0)
    tp = len(ug)
    fp = len(pred_events) - tp
    fn = len(gt_notes) - tp
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else (1.0 if len(gt_notes) == 0 else 0.0)
    rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else (1.0 if len(pred_events) == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "prec": round(prec, 4), "rec": round(rec, 4), "f1": round(f1, 4),
        "onset_err_ms": [round(e, 2) for e in errs],
    }


def eval_oracle_s3a(
    wav_fs: np.ndarray,
    sr: int,
    gt_notes: List[Dict[str, Any]],
    bank: Any,
    cal: Dict[str, Any],
    obs_mod: Any,
    cluster_gap_s: float = 0.010,
) -> Dict[str, Any]:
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
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_total
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_total - 0.01) * sr).astype(np.int64)
        wb = (int(tc * sr), int(min(len(wav_fs), t_nxt * sr))) if dur < 0.65 else None
        ex = bank.extract(wav_fs, centers_samp=c_pts, win_bounds=wb)
        _, sc, _ = obs_mod.infer_frame_s3a(
            np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
            ex["f_peak_h1"], cal, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"],
        )
        gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
        m = obs_mod._scores_to_metrics_88(sc, gt_act)
        tp += m["tp"]; fp += m["fp"]; fn += m["fn"]; ex_c += int(m["exact_match"])
        yv = np.array([1 if k in gt_act else 0 for k in MIDI_KEYS], dtype=np.int32)
        yt_all.append(yv)
        ys_all.append(sc.astype(np.float64))
        sc_list.append(sc.astype(np.float64))
    p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    au, pr = auroc_and_prauc(np.concatenate(yt_all), np.concatenate(ys_all)) if yt_all else (0.0, 0.0)
    return {
        "n_clusters": len(clusters), "prec": round(p, 4), "rec": round(r, 4), "f1": round(f1, 4),
        "exact_rate": round(ex_c / max(len(clusters), 1), 4),
        "auroc": au, "pr_auc": pr,
        "scores_mat": np.vstack(sc_list) if sc_list else np.zeros((0, 88), dtype=np.float64),
    }


def events_equal(ev1: List[Dict[str, Any]], ev2: List[Dict[str, Any]]) -> bool:
    if len(ev1) != len(ev2):
        return False
    def _norm(es):
        return sorted([(int(e["pitch_midi"]), round(float(e["onset_s"]), 4), round(float(e["offset_s"]), 4), str(e.get("track_id", ""))) for e in es])
    return _norm(ev1) == _norm(ev2)


def main() -> int:
    install_audit_guard()
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", type=Path, default=Path(r"<DOT_WORKSPACE>\R71-Branch-G\branch\studies\G01_S3_unified_tracker\g01_s3_observer.py"))
    ap.add_argument("--expected-sha", type=str, default="8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f")
    ap.add_argument("--track-fn", type=str, default="track_notes_s3b")
    ap.add_argument("--tier-a-dir", type=Path, default=Path(r"<DOT_WORKSPACE>\R71-Branch-G\branch\benchmarks\G02\tier_a_dev"))
    ap.add_argument("--tier-b-dir", type=Path, default=Path(r"<DOT_WORKSPACE>\R71-Branch-G\branch\benchmarks\G02\tier_b_dev"))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    obs_sha = sha256_file(args.observer)
    if args.expected_sha and obs_sha != args.expected_sha.lower():
        raise AssertionError(f"Observer SHA mismatch: got {obs_sha}, expected {args.expected_sha}")

    t_all = time.perf_counter()
    obs_mod = load_module("g02_obs", args.observer)
    track_fn = getattr(obs_mod, args.track_fn)

    bank48 = obs_mod.MultiResParsevalBankS3(sr=48000)
    cal48 = obs_mod.calibrate_s3_zero_shot(bank48)
    bank441 = obs_mod.MultiResParsevalBankS3(sr=44100)
    cal441 = obs_mod.calibrate_s3_zero_shot(bank441)
    print(f"[eval_g02_dev] obs_sha={obs_sha[:12]} track_fn={args.track_fn} cal_done (0 real audio enrolled)")

    # --- Tier A-G02 ---
    ma = json.loads((args.tier_a_dir / "manifest.json").read_text(encoding="utf-8"))
    ta_rows: List[Dict[str, Any]] = []
    r0_01_cache: Dict[str, Any] = {}
    r0_02_cache: Dict[str, Any] = {}
    for rec in ma["records"]:
        eid = rec["excerpt_id"]
        wav = np.load(args.tier_a_dir / rec["audio_relpath"], allow_pickle=False)
        gt = rec["notes"]
        ora = eval_oracle_s3a(wav, 48000, gt, bank48, cal48, obs_mod, cluster_gap_s=0.008)
        sc_mat = ora.pop("scores_mat")
        ev, grid100 = track_fn(wav, bank48, cal48, return_frame_grid_100ms=True)
        m50 = match_mirex_events(gt, ev, 0.050, False)
        m100 = match_mirex_events(gt, ev, 0.100, False)
        off50 = match_mirex_events(gt, ev, 0.050, True)
        fr100 = obs_mod._score_frame_grid_100ms(grid100, gt, hop_s=0.10) if grid100 is not None else {}
        tf1, sw = obs_mod._score_track_f1(gt, ev, tol_s=0.060)
        n_pred_trk = len({e.get("track_id", 0) for e in ev})
        n_gt_trk = len({int(n["track_id"]) for n in gt})

        # Rest window FP count
        rest_fp = rest_tot = 0
        if rec.get("rest_windows_s") and grid100 is not None:
            for t0, t1 in rec["rest_windows_s"]:
                f0 = int(math.ceil(t0 / 0.10))
                f1 = min(len(grid100), int(math.floor(t1 / 0.10)))
                if f1 > f0:
                    sl = grid100[f0:f1]
                    rest_tot += int(len(sl))
                    rest_fp += int(np.sum(np.any(sl > 0.0, axis=1)))

        if eid == "R0_01_scale_05x_3trk_plate":
            r0_01_cache = {"sc": sc_mat, "ev": ev, "m50": m50["f1"]}
        elif eid == "R0_02_scale_20x_3trk_plate":
            r0_02_cache = {"sc": sc_mat, "ev": ev, "m50": m50["f1"]}

        # Entry 040 special control diagnostics
        ctrl_diag: Dict[str, Any] = {}
        if eid == "M1_08_ctrl_2trk_mod_bed_only":
            ctrl_diag["extra_fp_events"] = m50["fp"]
        elif eid == "M2_04_ctrl_hold_under_release":
            gt_quiet = [n for n in gt if n["track_id"] == 1][0]
            q_evs = [e for e in ev if int(e["pitch_midi"]) == int(gt_quiet["pitch_midi"])]
            max_end = max((float(e["offset_s"]) for e in q_evs), default=0.0)
            ctrl_diag["quiet_note_max_end_s"] = round(max_end, 3)
            ctrl_diag["quiet_note_gt_end_s"] = gt_quiet["offset_s"]
            ctrl_diag["premature_chop"] = bool(max_end < gt_quiet["offset_s"] - 0.15)
        elif eid == "R0_06_trap_clack_and_tremolo":
            cl_ev = [e for e in ev if float(e["onset_s"]) < 1.0]
            tr_ev = [e for e in ev if float(e["onset_s"]) >= 1.0]
            ctrl_diag["clack_window_ev"] = len(cl_ev)
            ctrl_diag["tremolo_window_ev"] = len(tr_ev)

        ta_rows.append({
            "excerpt_id": eid, "tier": rec["tier"], "axis_level": rec["axis_level"],
            "is_control": rec["is_control"], "is_gating": rec["is_gating"],
            "n_gt": len(gt), "n_pred": len(ev), "n_gt_tracks": n_gt_trk, "n_pred_tracks": n_pred_trk,
            "s3a_oracle": ora,
            "m50_f1": m50["f1"], "m50_p": m50["prec"], "m50_r": m50["rec"],
            "m100_f1": m100["f1"], "off50_f1": off50["f1"],
            "fr100_f1": round(float(fr100.get("frame_f1", 0.0)), 4),
            "track_f1": round(float(tf1), 4), "id_switches": int(sw),
            "rest_fp": rest_fp, "rest_tot": rest_tot,
            "ctrl_diag": ctrl_diag,
            "onset_err_50_ms": m50["onset_err_ms"],
        })

    # Scale invariance assertion record
    scale_inv = {}
    if r0_01_cache and r0_02_cache:
        diff = float(np.max(np.abs(r0_01_cache["sc"] - r0_02_cache["sc"]))) if r0_01_cache["sc"].shape == r0_02_cache["sc"].shape else float("inf")
        scale_inv = {
            "s3a_max_abs_diff": diff,
            "s3a_bit_exact": bool(diff == 0.0),
            "tracker_events_identical": bool(events_equal(r0_01_cache["ev"], r0_02_cache["ev"])),
            "m50_05x": r0_01_cache["m50"], "m50_20x": r0_02_cache["m50"],
        }

    # Aggregate Tier A by tier
    ta_summary: Dict[str, Any] = {}
    for tier in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "R0"):
        sub = [r for r in ta_rows if r["tier"] == tier]
        if not sub:
            continue
        errs = [e for r in sub for e in r["onset_err_50_ms"]]
        ng = sum(r["n_gt"] for r in sub)
        np_ = sum(r["n_pred"] for r in sub)
        ta_summary[tier] = {
            "n": len(sub),
            "s3a_ora_f1": round(float(np.mean([r["s3a_oracle"]["f1"] for r in sub])), 4),
            "s3a_auroc": round(float(np.mean([r["s3a_oracle"]["auroc"] for r in sub])), 4),
            "m50_f1": round(float(np.mean([r["m50_f1"] for r in sub])), 4),
            "m100_f1": round(float(np.mean([r["m100_f1"] for r in sub])), 4),
            "off50_f1": round(float(np.mean([r["off50_f1"] for r in sub])), 4),
            "fr100_f1": round(float(np.mean([r["fr100_f1"] for r in sub])), 4),
            "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
            "id_switches": int(sum(r["id_switches"] for r in sub)),
            "n_pred": np_, "n_gt": ng, "density": round(np_ / max(ng, 1), 3),
            "rest_fp": int(sum(r["rest_fp"] for r in sub)), "rest_tot": int(sum(r["rest_tot"] for r in sub)),
            "med_err_ms": round(float(np.median(errs)), 2) if errs else None,
        }

    # --- Tier B-G02 ---
    mb = json.loads((args.tier_b_dir / "manifest.json").read_text(encoding="utf-8"))
    tb_rows: List[Dict[str, Any]] = []
    for a_hdr in mb["arrangements"]:
        slug = a_hdr["slug"]
        ameta = json.loads((args.tier_b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        w44, sr_in = sf.read(str(args.tier_b_dir / ameta["audio_relpath"]), dtype="float64", always_2d=True)
        assert sr_in == 44100
        w44_fs = w44 * FS_REF
        gt = ameta["notes"]
        t0 = time.perf_counter()
        ora = eval_oracle_s3a(w44_fs, 44100, gt, bank441, cal441, obs_mod, cluster_gap_s=0.015)
        ora.pop("scores_mat")
        ev, grid100 = track_fn(w44_fs, bank441, cal441, return_frame_grid_100ms=True)
        ws = round(time.perf_counter() - t0, 2)
        m50 = match_mirex_events(gt, ev, 0.050, False)
        m100 = match_mirex_events(gt, ev, 0.100, False)
        off50 = match_mirex_events(gt, ev, 0.050, True)
        fr100 = obs_mod._score_frame_grid_100ms(grid100, gt, hop_s=0.10) if grid100 is not None else {}
        tf1, sw = obs_mod._score_track_f1(gt, ev, tol_s=0.060)
        cap_ratio = round(m50["f1"] / max(ora["f1"], 1e-6), 4) if ora["f1"] > 0 else 0.0
        tb_rows.append({
            "slug": slug, "n_tracks": ameta["n_tracks"], "n_gt": len(gt), "n_pred": len(ev),
            "density": round(len(ev) / max(len(gt), 1), 3),
            "n_pred_tracks": len({e.get("track_id", 0) for e in ev}),
            "is_crisp_attack": ameta["is_crisp_attack"], "is_crisp_release": ameta["is_crisp_release"],
            "median_attack_lag_ms": ameta["median_attack_lag_ms"],
            "median_release_lag_ms": ameta["median_release_lag_ms"],
            "s3a_oracle": ora,
            "m50_f1": m50["f1"], "m50_p": m50["prec"], "m50_r": m50["rec"],
            "m100_f1": m100["f1"], "off50_f1": off50["f1"],
            "fr100_f1": round(float(fr100.get("frame_f1", 0.0)), 4),
            "track_f1": round(float(tf1), 4), "id_switches": int(sw),
            "tracker_capture_ratio": cap_ratio,
            "wall_s": ws,
        })

    crisp_rel = [r for r in tb_rows if r["is_crisp_release"]]
    tb_summary = {
        "n_arrangements": len(tb_rows),
        "total_gt": int(sum(r["n_gt"] for r in tb_rows)),
        "total_pred": int(sum(r["n_pred"] for r in tb_rows)),
        "s3a_ora_f1_mean": round(float(np.mean([r["s3a_oracle"]["f1"] for r in tb_rows])), 4),
        "s3a_auroc_mean": round(float(np.mean([r["s3a_oracle"]["auroc"] for r in tb_rows])), 4),
        "s3a_pr_auc_mean": round(float(np.mean([r["s3a_oracle"]["pr_auc"] for r in tb_rows])), 4),
        "m50_f1_mean": round(float(np.mean([r["m50_f1"] for r in tb_rows])), 4),
        "m100_f1_mean": round(float(np.mean([r["m100_f1"] for r in tb_rows])), 4),
        "off50_f1_mean": round(float(np.mean([r["off50_f1"] for r in tb_rows])), 4),
        "off50_crisp_release_mean": round(float(np.mean([r["off50_f1"] for r in crisp_rel])), 4) if crisp_rel else 0.0,
        "fr100_f1_mean": round(float(np.mean([r["fr100_f1"] for r in tb_rows])), 4),
        "track_f1_mean": round(float(np.mean([r["track_f1"] for r in tb_rows])), 4),
        "id_switches_total": int(sum(r["id_switches"] for r in tb_rows)),
        "tracker_capture_ratio_mean": round(float(np.mean([r["tracker_capture_ratio"] for r in tb_rows])), 4),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    wall_all = round(time.perf_counter() - t_all, 2)
    payload = {
        "schema": "g02_dev_eval_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observer_path": str(args.observer),
        "observer_sha256": obs_sha,
        "track_fn": args.track_fn,
        "blind_v2_queries_touched": 0,
        "enrollment_files_touched": 0,
        "wall_s": wall_all,
        "free_disk_gb": round(shutil.disk_usage(args.out_json.parent).free / 1e9, 3),
        "scale_invariance_R0": scale_inv,
        "tier_a_summary": ta_summary,
        "tier_b_summary": tb_summary,
        "tier_a_rows": [{k: v for k, v in r.items() if k != "onset_err_50_ms"} for r in ta_rows],
        "tier_b_rows": tb_rows,
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[eval_g02_dev] DONE wall={wall_all}s out_sha={sha256_file(args.out_json)}")
    print(f"  SCALE R0_01==R0_02: {scale_inv}")
    print("  === TIER A-G02 SUMMARY ===")
    for t, s in ta_summary.items():
        print(f"    {t:8s} (n={s['n']}) | Ora={s['s3a_ora_f1']:.3f} AU={s['s3a_auroc']:.3f} | M50={s['m50_f1']:.3f} Off50={s['off50_f1']:.3f} Fr100={s['fr100_f1']:.3f} | TrkF1={s['track_f1']:.3f} sw={s['id_switches']:2d} | ev={s['n_pred']}/{s['n_gt']} ({s['density']}x) | rest={s['rest_fp']}/{s['rest_tot']}")
    print("  === TIER B-G02 SUMMARY ===")
    for r in tb_rows:
        print(f"    {r['slug']:40s} | Ora={r['s3a_oracle']['f1']:.3f} (AU={r['s3a_oracle']['auroc']:.3f}) | M50={r['m50_f1']:.3f} (P={r['m50_p']:.2f} R={r['m50_r']:.2f}) Off50={r['off50_f1']:.3f} | cap={r['tracker_capture_ratio']:.2f} | ev={r['n_pred']}/{r['n_gt']} | trk={r['n_pred_tracks']}/{r['n_tracks']} TrkF1={r['track_f1']:.3f} sw={r['id_switches']}")
    print(f"    MEAN | Ora={tb_summary['s3a_ora_f1_mean']:.4f} AU={tb_summary['s3a_auroc_mean']:.4f} | M50={tb_summary['m50_f1_mean']:.4f} Off50={tb_summary['off50_f1_mean']:.4f} (crisp={tb_summary['off50_crisp_release_mean']:.4f}) Fr100={tb_summary['fr100_f1_mean']:.4f} | cap={tb_summary['tracker_capture_ratio_mean']:.3f} | TrkF1={tb_summary['track_f1_mean']:.4f} sw={tb_summary['id_switches_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
