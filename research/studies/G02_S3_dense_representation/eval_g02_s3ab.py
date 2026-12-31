#!/usr/bin/env python3
"""`G02-S3a` Fast Deterministic Sequential 1-Factor Evaluator (`R71-Branch-G`, `dev` ONLY).

GOVERNANCE (`G02_S3_PROTOCOL.md` v2 + Entry 047 `#331–#335`):
- `install_blind_guard()` lives strictly inside `main()` & worker initializer (`AST top_calls == []`).
- `FORBIDDEN` includes `"composition.json"`; `allow_pickle=False`; `0` `blind_v2` queries; `0` real audio enrolled.
- Evaluates `G02 Tier A dev (36)`, `G02 Tier B dev (6, all clusters)`, FULL `G01 dev` sync shield
  (`A1, A2.0, A2.1a, A2.1b, A5 sync, A6a, V11_UNSEEN`), and `G01 Tier B dev (gt_01/02/06/11, all clusters)`.
- Runs pre-registered sequential 1-factor stages: `C0 -> C1 -> C2 -> C3 -> C4_eq -> C4_eq_poly12`,
  reverting any rejected step before testing the next stage, while caching `extract()` + Step-1 fits
  across stages for bit-exact deterministic speedup (`ProcessPoolExecutor`, `BLAS=1`, sorted merge).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
OBS_DEFAULT = BRANCH_ROOT / "studies" / "G02_S3_dense_representation" / "g02_s3_observer.py"
AUDIT_JSON = BRANCH_ROOT / "studies" / "G02_S3_dense_representation" / "dev_patch_pitch_audit.json"
G02_TA = BRANCH_ROOT / "benchmarks" / "G02" / "tier_a_dev"
G02_TB = BRANCH_ROOT / "benchmarks" / "G02" / "tier_b_dev"
G01_DEV = BRANCH_ROOT / "benchmarks" / "G01" / "dev"
G01_V11 = BRANCH_ROOT / "benchmarks" / "G01" / "dev_v11_unseen"
G01_TB = ROOT / "agent-sound-search" / "gt_benchmark" / "arrangements"
G01_ADAPTER = BRANCH_ROOT / "benchmarks" / "G01" / "g01_s04_adapter.py"
B1_SCORES_NPZ = BRANCH_ROOT / "studies" / "G01_S3_unified_tracker" / "dev_run_s3b" / "g01_s3_scores.npz"
G01_TIER_B_SLUGS = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
)
SYNC_TIERS = ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")
FS_G02 = 8388608.0
FS_G01 = 32768.0
MIDI_KEYS = list(range(21, 109))

FORBIDDEN = (
    "custodian_private",
    "external_eval",
    "build_external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
)


def install_blind_guard() -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN:
                    if bad in s:
                        raise PermissionError(f"[G02-S3AB EVAL GUARD] Blocked {ev} on {s}")
    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path):
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# Worker-global state (populated strictly once per spawned worker)
_W_OBS: Any = None
_W_CAL48: Dict[str, Any] = {}
_W_CAL441: Dict[str, Any] = {}
_W_CAL441_G01: Dict[str, Any] = {}
_W_STEP1: Dict[int, Dict[str, Any]] = {}


def _init_worker(obs_path_str: str) -> None:
    install_blind_guard()
    global _W_OBS, _W_CAL48, _W_CAL441, _W_CAL441_G01, _W_STEP1
    _W_OBS = load_mod("g02_s3_obs_w", Path(obs_path_str))
    bank48 = _W_OBS.MultiResParsevalBankS3(48000)
    _W_CAL48 = _W_OBS.calibrate_g02s3_zero_shot(bank48)
    bank441 = _W_OBS.MultiResParsevalBankS3(44100)
    _W_CAL441 = _W_OBS.calibrate_g02s3_zero_shot(bank441)
    _W_CAL441_G01 = {**_W_CAL48, **_W_OBS.build_parametric_88key_basis_s3(bank441)}
    _W_STEP1 = {}


def _eval_frame_batch(args: Tuple[List[Dict[str, Any]], Dict[str, Any]]) -> List[Tuple[int, List[int], Optional[np.ndarray]]]:
    frames, cfg_d = args
    cfg = _W_OBS.S3aConfig(**cfg_d)
    out: List[Tuple[int, List[int], Optional[np.ndarray]]] = []
    for fr in frames:
        fid = int(fr["fid"])
        cal_key = fr["cal_key"]
        cal = _W_CAL48 if cal_key == "48" else (_W_CAL441 if cal_key == "441" else _W_CAL441_G01)
        scache = _W_STEP1.setdefault(fid, {})
        S, sc, _ = _W_OBS.infer_frame_g02s3a(
            fr["v6"], fr["pr"], fr["tb"], fr["fpk"], cal,
            h1_is_peak=fr["h1pk"], mod_band_db=fr["mod"],
            cfg=cfg, n_frames=int(fr["n_frames"]), t_span=float(fr.get("t_span", 0.42)), step1_cache=scache,
        )
        keep_sc = sc.astype(np.float64) if fr.get("keep_scores", False) else None
        out.append((fid, S, keep_sc))
    return out


def score_frame_strict_1to1(pred_S: Set[int], gt_entries: List[Tuple[int, str]], mode: str) -> Tuple[int, int, int, Dict[str, int]]:
    """Strict 1-to-1 frame-level scoring (`#333 Q7`, `#335 #7`).

    `gt_entries`: list of `(pitch_midi, cls)` where `cls in {'faithful_0', 'transposed_m12', 'transposed_p12', 'octave_doubled_0_m12'}`.
    For `mode == 'snd'`, matches exact `k` first on `dbl3`, else `k - 12`, never double-crediting TP
    and never stealing another active track's exact `k - 12`!
    Returns `(tp, fp, fn, breakdown_tp_by_cls)`.
    """
    # Build deduplicated active sounding targets preserving strict track semantics
    exact_ks: Set[int] = set()
    dbl_ks: List[int] = []
    if mode == "raw":
        exact_ks = {k for k, _ in gt_entries}
    elif mode == "tr4":
        for k, c in gt_entries:
            kt = k - 12 if c == "transposed_m12" else (k + 12 if c == "transposed_p12" else k)
            if 21 <= kt <= 108:
                exact_ks.add(kt)
    elif mode == "snd":
        for k, c in gt_entries:
            if c == "transposed_m12":
                if 21 <= k - 12 <= 108:
                    exact_ks.add(k - 12)
            elif c == "transposed_p12":
                if 21 <= k + 12 <= 108:
                    exact_ks.add(k + 12)
            elif c == "octave_doubled_0_m12":
                if k not in dbl_ks:
                    dbl_ks.append(k)
            else:
                exact_ks.add(k)
    else:
        raise ValueError(mode)

    used_pred: Set[int] = set()
    tp = 0
    fn = 0
    # Pass 1: match exact targets first (so dbl3 can NEVER steal another active track's exact `k - 12`!)
    for k in sorted(exact_ks):
        if k in pred_S and k not in used_pred:
            used_pred.add(k)
            tp += 1
        else:
            fn += 1
    # Pass 2: match `dbl3` (`k` first, else `k - 12`)
    dbl_only = [k for k in sorted(dbl_ks) if k not in exact_ks]
    for k in dbl_only:
        if k in pred_S and k not in used_pred:
            used_pred.add(k)
            tp += 1
        elif (k - 12) >= 21 and (k - 12) in pred_S and (k - 12) not in used_pred:
            used_pred.add(k - 12)
            tp += 1
        else:
            fn += 1
    fp = len(pred_S) - len(used_pred)
    return tp, fp, fn, {}


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / max(tp + fp, 1) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    r = tp / max(tp + fn, 1) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def extract_all_frames(obs: Any, helpers: Any, cls_map: Dict[Tuple[str, int], str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Extract all `dev` frames ONCE (`0` blind/enrollment reads)."""
    t0 = time.perf_counter()
    bank48 = obs.MultiResParsevalBankS3(48000)
    bank441 = obs.MultiResParsevalBankS3(44100)
    frames: List[Dict[str, Any]] = []
    meta: List[Dict[str, Any]] = []
    fid = 0

    def _add_cont(suite: str, item_id: str, tier: str, wav: np.ndarray, sr: int, gt: List[Dict[str, Any]], gap: float, t_hi_max: float, on_tol: float, cal_key: str, keep_scores: bool = False, slug_for_cls: Optional[str] = None) -> None:
        nonlocal fid
        bank = bank48 if sr == 48000 else bank441
        onsets = sorted({round(float(n["onset_s"]), 4) for n in gt})
        clusters: List[float] = []
        for on in onsets:
            if not clusters or (on - clusters[-1]) > gap:
                clusters.append(on)
        dur_tot = len(wav) / float(sr)
        for ci, tc in enumerate(clusters):
            t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_tot
            dur = max(0.05, t_nxt - tc)
            t_hi = min(tc + t_hi_max, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
            c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_tot - 0.01) * sr).astype(np.int64)
            wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if dur < 0.65 else None
            ex = bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
            gt_act = []
            for n in gt:
                if float(n["onset_s"]) <= tc + on_tol and float(n["offset_s"]) > tc + 0.030:
                    c_lbl = cls_map.get((slug_for_cls, int(n["track_id"])), "faithful_0") if slug_for_cls else "faithful_0"
                    gt_act.append((int(n["pitch_midi"]), c_lbl))
            frames.append({
                "fid": fid, "cal_key": cal_key, "keep_scores": keep_scores, "n_frames": int(len(c_pts)), "t_span": float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0,
                "v6": np.mean(ex["V_mr"], axis=0).astype(np.float64),
                "pr": np.median(ex["P_raw_db"], axis=0).astype(np.float64),
                "tb": np.median(ex["TBCR_db"], axis=0).astype(np.float64),
                "fpk": ex["f_peak_h1"].astype(np.float64),
                "h1pk": ex["h1_is_peak"].astype(bool),
                "mod": ex["mod_band_db"].astype(np.float64),
            })
            meta.append({"fid": fid, "suite": suite, "item_id": item_id, "tier": tier, "ci": ci, "gt_entries": gt_act})
            fid += 1

    # 1. G02 Tier A dev (36)
    ma = json.loads((G02_TA / "manifest.json").read_text(encoding="utf-8"))
    for rec in ma["records"]:
        eid = rec["excerpt_id"]
        w = np.load(G02_TA / rec["audio_relpath"], allow_pickle=False)
        keep_sc = eid in ("R0_01_scale_05x_3trk_plate", "R0_02_scale_20x_3trk_plate")
        _add_cont("G02_TA", eid, rec["tier"], w, 48000, rec["notes"], 0.008, 0.30, 0.015, "48", keep_scores=keep_sc)

    # 2. G02 Tier B dev (6, ALL clusters!)
    mb = json.loads((G02_TB / "manifest.json").read_text(encoding="utf-8"))
    for hdr in mb["arrangements"]:
        slug = hdr["slug"]
        am = json.loads((G02_TB / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        w, sr = sf.read(str(G02_TB / am["audio_relpath"]), dtype="float64", always_2d=True)
        assert sr == 44100
        _add_cont("G02_TB", slug, "TB", w * FS_G02, 44100, am["notes"], 0.015, 0.30, 0.015, "441", slug_for_cls=slug)

    # 3. Full G01 dev sync shield (v1 110 + V11 14, filtered to sync_1.75s)
    c_sync = np.array([int(t * 48000) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
    for suite_lbl, root_d in (("G01_SYNC_V1", G01_DEV), ("G01_SYNC_V11", G01_V11)):
        man = json.loads((root_d / "manifest.json").read_text(encoding="utf-8"))
        for r in man["records"]:
            gt = r["notes"]
            is_sync = (
                r["num_frames"] == 84000
                and r["tier"] in SYNC_TIERS
                and len({round(float(n["onset_s"]), 3) for n in gt}) == 1
            )
            if not is_sync:
                continue
            w = np.load(root_d / r["audio_path"], allow_pickle=False)
            ex = bank48.extract(w, centers_samp=c_sync)
            frames.append({
                "fid": fid, "cal_key": "48", "keep_scores": True, "n_frames": 4, "t_span": 0.42,
                "v6": np.mean(ex["V_mr"], axis=0).astype(np.float64),
                "pr": np.median(ex["P_raw_db"], axis=0).astype(np.float64),
                "tb": np.median(ex["TBCR_db"], axis=0).astype(np.float64),
                "fpk": ex["f_peak_h1"].astype(np.float64),
                "h1pk": ex["h1_is_peak"].astype(bool),
                "mod": ex["mod_band_db"].astype(np.float64),
            })
            meta.append({
                "fid": fid, "suite": suite_lbl, "item_id": r["excerpt_id"], "tier": r["tier"],
                "is_control": bool(r["is_control"]),
                "gt_entries": [(int(n["pitch_midi"]), "faithful_0") for n in gt],
            })
            fid += 1

    # 4. G01 Tier B dev (4 mixes, ALL clusters, exact g01_s3_observer.py parity: gap=0.015, on_tol=0.020, FS_G01)
    for slug in G01_TIER_B_SLUGS:
        gdir = G01_TB / slug
        pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
        w, sr = sf.read(str(gdir / "mix.wav"), dtype="float64", always_2d=True)
        assert sr == 44100
        gt = []
        for tn, ti in pg["tracks"].items():
            gt.extend(helpers.parse_midi_notes(gdir / ti["midi"], tn))
        _add_cont("G01_TB", slug, "TB", w * FS_G01, 44100, gt, 0.015, 0.30, 0.020, "441_g01")

    # Also get calibration summary once for audit JSON
    cal48 = obs.calibrate_g02s3_zero_shot(bank48)
    cal441 = obs.calibrate_g02s3_zero_shot(bank441)
    cal_info = {
        "extract_wall_s": round(time.perf_counter() - t0, 2),
        "n_frames_total": len(frames),
        "cal48": {k: cal48[k] for k in ("n_nulls_total", "n_nulls_short_autopan", "tau_asin_r", "tau_asin_short", "null20sh_max_asin", "null20sh_top3_asin", "tau_dop_r", "tau_r2_w2_ch", "tau_r34_w2_ch", "null42_max_asin", "null42_max_dop_r2", "null42_top3_asin", "null42_top3_dop", "cal_g02s3_wall_s")},
        "cal441": {k: cal441[k] for k in ("n_nulls_total", "n_nulls_short_autopan", "tau_asin_r", "tau_asin_short", "null20sh_max_asin", "null20sh_top3_asin", "tau_dop_r", "tau_r2_w2_ch", "tau_r34_w2_ch", "null42_max_asin", "null42_max_dop_r2", "null42_top3_asin", "null42_top3_dop", "cal_g02s3_wall_s")},
    }
    return frames, meta, cal_info


def aggregate_cell(meta: List[Dict[str, Any]], preds: Dict[int, List[int]], scores: Dict[int, np.ndarray], ref_npz: Any, is_c0: bool) -> Dict[str, Any]:
    # Group by (suite, item_id)
    by_item: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for m in meta:
        by_item.setdefault((m["suite"], m["item_id"]), []).append(m)

    # 1. G02 Tier A
    ta_tiers: Dict[str, List[float]] = {}
    r0_01_sc = []; r0_02_sc = []
    r0_05_fp = 0; r0_05_tp = 0; r0_05_fn = 0
    m2_04_f1 = 0.0
    for (suite, eid), rows in sorted(by_item.items()):
        if suite != "G02_TA":
            continue
        rows.sort(key=lambda r: r["ci"])
        tp = fp = fn = 0
        for r in rows:
            t, f, n, _ = score_frame_strict_1to1(set(preds[r["fid"]]), r["gt_entries"], "raw")
            tp += t; fp += f; fn += n
            if eid == "R0_01_scale_05x_3trk_plate":
                r0_01_sc.append(scores[r["fid"]])
            elif eid == "R0_02_scale_20x_3trk_plate":
                r0_02_sc.append(scores[r["fid"]])
        _, _, f1 = _prf(tp, fp, fn)
        ta_tiers.setdefault(rows[0]["tier"], []).append(f1)
        if eid.startswith("R0_05"):
            r0_05_tp, r0_05_fp, r0_05_fn = tp, fp, fn
        if eid.startswith("M2_04"):
            m2_04_f1 = round(f1, 4)
    g02_ta_sum = {t: round(float(np.mean(v)), 4) for t, v in sorted(ta_tiers.items())}
    r0_diff = float(np.max(np.abs(np.vstack(r0_01_sc) - np.vstack(r0_02_sc)))) if (r0_01_sc and r0_02_sc) else float("inf")

    # 2. G02 Tier B (raw, tr4, snd)
    g02_tb_rows: Dict[str, Dict[str, Any]] = {}
    for (suite, slug), rows in sorted(by_item.items()):
        if suite != "G02_TB":
            continue
        d_s: Dict[str, Any] = {"n_clusters": len(rows)}
        for mode in ("raw", "tr4", "snd"):
            tp = fp = fn = 0
            for r in rows:
                t, f, n, _ = score_frame_strict_1to1(set(preds[r["fid"]]), r["gt_entries"], mode)
                tp += t; fp += f; fn += n
            p, rc, f1 = _prf(tp, fp, fn)
            d_s[mode] = {"f1": round(f1, 4), "p": round(p, 4), "r": round(rc, 4), "tp": tp, "fp": fp, "fn": fn}
        g02_tb_rows[slug] = d_s
    g02_tb_raw = round(float(np.mean([v["raw"]["f1"] for v in g02_tb_rows.values()])), 4)
    g02_tb_tr4 = round(float(np.mean([v["tr4"]["f1"] for v in g02_tb_rows.values()])), 4)
    g02_tb_snd = round(float(np.mean([v["snd"]["f1"] for v in g02_tb_rows.values()])), 4)
    g02_faith2 = round(float(np.mean([g02_tb_rows[s]["raw"]["f1"] for s in g02_tb_rows if s.startswith(("g2d_01", "g2d_02"))])), 4)

    # 3. G01 Sync Shield (v1 + V11) + C0 exact parity vs B1 NPZ
    sync_stress: Dict[str, List[float]] = {}
    sync_ctrl: Dict[str, List[bool]] = {}
    ctrl_fail_ids: List[str] = []
    max_b1_diff = 0.0
    n_b1_chk = 0
    for m in meta:
        if m["suite"] not in ("G01_SYNC_V1", "G01_SYNC_V11"):
            continue
        eid = m["item_id"]
        tier = m["tier"]
        gt_s = {k for k, _ in m["gt_entries"]}
        pr_s = set(preds[m["fid"]])
        tp = len(gt_s & pr_s); fp = len(pr_s - gt_s); fn = len(gt_s - pr_s)
        _, _, f1 = _prf(tp, fp, fn)
        exact = (gt_s == pr_s)
        if m["is_control"]:
            sync_ctrl.setdefault(tier, []).append(not exact)
            if not exact:
                ctrl_fail_ids.append(f"{tier}:{eid}(gt={sorted(gt_s)},pred={sorted(pr_s)})")
        else:
            sync_stress.setdefault(tier, []).append(f1)
        if is_c0 and ref_npz is not None and m["suite"] == "G01_SYNC_V1":
            kn = f"s3a_v1_{eid}"
            if kn in ref_npz.files:
                max_b1_diff = max(max_b1_diff, float(np.max(np.abs(scores[m["fid"]] - ref_npz[kn]))))
                n_b1_chk += 1

    v1_ctrl_tiers = ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a")
    v1_ctrl_fp = sum(sum(sync_ctrl.get(t, [])) for t in v1_ctrl_tiers)
    v1_ctrl_n = sum(len(sync_ctrl.get(t, [])) for t in v1_ctrl_tiers)
    v11_ctrl_fp = sum(sync_ctrl.get("V11_UNSEEN", []))
    v11_ctrl_n = len(sync_ctrl.get("V11_UNSEEN", []))
    g01_sync_f1 = {t: round(float(np.mean(v)), 4) for t, v in sorted(sync_stress.items())}
    g01_sync_ctrl = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(sync_ctrl.items())}

    # 4. G01 Tier B
    g01_tb_rows: Dict[str, Dict[str, Any]] = {}
    for (suite, slug), rows in sorted(by_item.items()):
        if suite != "G01_TB":
            continue
        tp = fp = fn = 0
        for r in rows:
            t, f, n, _ = score_frame_strict_1to1(set(preds[r["fid"]]), r["gt_entries"], "raw")
            tp += t; fp += f; fn += n
        p, rc, f1 = _prf(tp, fp, fn)
        g01_tb_rows[slug] = {"f1": round(f1, 4), "p": round(p, 4), "r": round(rc, 4), "tp": tp, "fp": fp, "fn": fn}
    g01_tb_mean = round(float(np.mean([v["f1"] for v in g01_tb_rows.values()])), 4)
    g01_faith2 = round(float(np.mean([g01_tb_rows[s]["f1"] for s in ("gt_01_same_synth_pad_arp_1", "gt_02_same_synth_pad_arp_2")])), 4)

    return {
        "g02_ta": g02_ta_sum,
        "m2_04_f1": m2_04_f1,
        "r0_05": {"tp": r0_05_tp, "fp": r0_05_fp, "fn": r0_05_fn},
        "r0_scale_diff": r0_diff,
        "g02_tb_raw": g02_tb_raw,
        "g02_tb_tr4": g02_tb_tr4,
        "g02_tb_snd": g02_tb_snd,
        "g02_faith2": g02_faith2,
        "g02_tb_rows": g02_tb_rows,
        "g01_sync_f1": g01_sync_f1,
        "g01_sync_ctrl": g01_sync_ctrl,
        "g01_v1_ctrl_fp": v1_ctrl_fp,
        "g01_v1_ctrl_n": v1_ctrl_n,
        "g01_v11_ctrl_fp": v11_ctrl_fp,
        "g01_v11_ctrl_n": v11_ctrl_n,
        "g01_ctrl_fail_ids": ctrl_fail_ids,
        "g01_tb_mean": g01_tb_mean,
        "g01_faith2": g01_faith2,
        "g01_tb_rows": g01_tb_rows,
        "c0_b1_parity_max_diff": max_b1_diff if is_c0 else None,
        "c0_b1_parity_n": n_b1_chk if is_c0 else 0,
    }


def check_promotion_gate(cur: Dict[str, Any], cand: Dict[str, Any], c0: Dict[str, Any]) -> Tuple[bool, str, bool]:
    """Pre-registered sequential promotion gate (`G02_S3_PROTOCOL.md` v2 §2.3, `#333 Q7`, `#335 #7`)."""
    reasons: List[str] = []
    if cand["r0_scale_diff"] >= 1e-12:
        reasons.append(f"scale_diff={cand['r0_scale_diff']:.2e}")
    if cand["g01_v1_ctrl_fp"] > c0["g01_v1_ctrl_fp"] + 1:
        reasons.append(f"v1_ctrl={cand['g01_v1_ctrl_fp']}/{cand['g01_v1_ctrl_n']}>C0+1")
    if cand["g01_v11_ctrl_fp"] > 0:
        reasons.append(f"v11_ctrl={cand['g01_v11_ctrl_fp']}")
    for t_zero in ("A5", "A6a", "A2.1a"):
        fp_s = int(cand["g01_sync_ctrl"].get(t_zero, "0/0").split("/")[0])
        if fp_s > 0:
            reasons.append(f"{t_zero}_ctrl={fp_s}>0")
    if cand["g01_sync_f1"].get("A2.1b", 0.0) < 1.0:
        reasons.append(f"A2.1b={cand['g01_sync_f1'].get('A2.1b')}")
    if cand["g01_sync_f1"].get("A5", 0.0) < 1.0:
        reasons.append(f"A5_sync={cand['g01_sync_f1'].get('A5')}")
    if cand["g01_sync_f1"].get("A6a", 0.0) < 0.950:
        reasons.append(f"A6a={cand['g01_sync_f1'].get('A6a')}")
    if cand["g01_sync_f1"].get("V11_UNSEEN", 0.0) < 0.940:
        reasons.append(f"V11={cand['g01_sync_f1'].get('V11_UNSEEN')}")
    if cand["r0_05"]["fp"] > c0["r0_05"]["fp"]:
        reasons.append(f"R0_05_fp={cand['r0_05']['fp']}>C0({c0['r0_05']['fp']})")

    # Vote over `{G02_SND, G02_FAITHFUL_2, G01_FAITHFUL_2, G02 M1}`
    d_snd = cand["g02_tb_snd"] - cur["g02_tb_snd"]
    d_f2 = cand["g02_faith2"] - cur["g02_faith2"]
    d_g1f2 = cand["g01_faith2"] - cur["g01_faith2"]
    d_m1 = cand["g02_ta"]["M1"] - cur["g02_ta"]["M1"]
    d_tr4 = cand["g02_tb_tr4"] - cur["g02_tb_tr4"]
    d_raw = cand["g02_tb_raw"] - cur["g02_tb_raw"]

    votes = {"G02_SND": d_snd, "G02_F2": d_f2, "G01_F2": d_g1f2, "M1": d_m1}
    n_pos = sum(1 for v in votes.values() if v > 1e-6)
    n_out = sum(1 for k, v in votes.items() if k != "G02_F2" and v > 1e-6)
    mean_d = sum(votes.values()) / 4.0
    for k, v in {**votes, "G02_TR4": d_tr4}.items():
        if v < -0.015:
            reasons.append(f"{k}_drop={v:+.4f}")
    if n_pos < 2:
        reasons.append(f"n_pos={n_pos}<2")
    if n_out < 1:
        reasons.append("n_out_F2=0")
    if mean_d < 0.005:
        reasons.append(f"mean_d={mean_d:+.4f}<+0.005")

    raw_flag = bool(d_raw < -0.015 and d_f2 >= -0.015 and d_tr4 >= -0.015)
    summary = f"dSND={d_snd:+.4f} dF2={d_f2:+.4f} dG1F2={d_g1f2:+.4f} dM1={d_m1:+.4f} dTR4={d_tr4:+.4f} dRAW={d_raw:+.4f} mean={mean_d:+.4f}"
    if reasons:
        return False, f"REJECT ({'; '.join(reasons)}) | {summary}", raw_flag
    return True, f"ACCEPT{' [RAW_AUDIT_FLAG]' if raw_flag else ''} | {summary}", raw_flag


def main() -> int:
    install_blind_guard()
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", type=Path, default=OBS_DEFAULT)
    ap.add_argument("--expected-sha", type=str, default="")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    obs_sha = sha256_file(args.observer)
    if args.expected_sha and obs_sha != args.expected_sha.lower():
        raise AssertionError(f"Observer SHA mismatch: {obs_sha} != {args.expected_sha}")

    t_all = time.perf_counter()
    obs = load_mod("g02_s3_obs_main", args.observer)
    helpers = load_mod("g01_adapter_main", G01_ADAPTER)
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    cls_map = {(t["slug"], int(t["track_id"])): t["classification"] for t in audit["tracks"]}
    ref_npz = np.load(B1_SCORES_NPZ, allow_pickle=False) if B1_SCORES_NPZ.exists() else None

    frames, meta, cal_info = extract_all_frames(obs, helpers, cls_map)
    print(f"[eval_g02_s3ab] extracted {len(frames)} frames in {cal_info['extract_wall_s']}s (workers={args.workers})", flush=True)
    print(f"  cal48:  {cal_info['cal48']}", flush=True)
    print(f"  cal441: {cal_info['cal441']}", flush=True)

    # Partition frames round-robin into `n_w` chunks for balanced load & stable per-worker step1 cache!
    n_w = max(1, min(int(args.workers), len(frames)))
    chunks: List[List[Dict[str, Any]]] = [[] for _ in range(n_w)]
    for i, fr in enumerate(frames):
        chunks[i % n_w].append(fr)

    # Entry 048a `G02-S3a_b` sequential 1-factor stages (C4_eq & max_poly=12 RETIRED; C2 split into C2a/C2b)
    stages = [
        ("C0_B1_parity", None),
        ("C1_v2_spatial", {"use_c1": True}),
        ("C2a_binaural", {"use_c2a": True}),
        ("C2b_mb_step3b", {"use_c2b": True}),
        ("C3_gcd_imd_m19", {"use_c3": True}),
    ]

    cur_cfg_d = {"use_c1": False, "use_c2a": False, "use_c2b": False, "use_c2": False, "use_c3": False, "use_c4_eq": False, "max_poly": 8}
    s3a_ref_p = BRANCH_ROOT / "studies" / "G02_S3_dense_representation" / "dev_run_s3a" / "g02_s3a_eval_results.json"
    c1_v1_agg = None
    if s3a_ref_p.exists():
        _d_ref = json.loads(s3a_ref_p.read_text(encoding="utf-8"))
        for _sr in _d_ref.get("stages", []):
            if _sr.get("stage") == "C1_spatial_r234":
                c1_v1_agg = _sr["metrics"]
                break
    stage_results: List[Dict[str, Any]] = []
    c0_agg: Optional[Dict[str, Any]] = None
    cur_agg: Optional[Dict[str, Any]] = None

    def _run_stage(pool: Optional[ProcessPoolExecutor], cfg_d: Dict[str, Any]) -> Tuple[Dict[int, List[int]], Dict[int, np.ndarray]]:
        preds: Dict[int, List[int]] = {}
        scores: Dict[int, np.ndarray] = {}
        if pool is not None:
            res_lists = list(pool.map(_eval_frame_batch, [(ch, cfg_d) for ch in chunks]))
        else:
            res_lists = [_eval_frame_batch((ch, cfg_d)) for ch in chunks]
        for rl in res_lists:
            for fid, S, sc in rl:
                preds[fid] = S
                if sc is not None:
                    scores[fid] = sc
        return preds, scores

    pool_ctx = ProcessPoolExecutor(max_workers=n_w, initializer=_init_worker, initargs=(str(args.observer),)) if n_w > 1 else None
    if pool_ctx is None:
        _init_worker(str(args.observer))

    try:
        for s_name, delta in stages:
            ts = time.perf_counter()
            if delta is None:
                cand_cfg_d = dict(cur_cfg_d)
            else:
                cand_cfg_d = {**cur_cfg_d, **delta}
            preds, scores = _run_stage(pool_ctx, cand_cfg_d)
            is_c0 = (delta is None)
            agg = aggregate_cell(meta, preds, scores, ref_npz, is_c0)
            ws = round(time.perf_counter() - ts, 2)
            if is_c0:
                c0_agg = agg
                cur_agg = agg
                decision = "BASELINE"
                accepted = True
                raw_flag = False
            else:
                assert cur_agg is not None and c0_agg is not None
                accepted, decision, raw_flag = check_promotion_gate(cur_agg, agg, c0_agg)
                if s_name == "C1_v2_spatial" and c1_v1_agg is not None:
                    _acc_v1, _dec_v1, _ = check_promotion_gate(c1_v1_agg, agg, c0_agg)
                    print(f"  [vs C1_v1] {_dec_v1}", flush=True)
                if accepted:
                    cur_cfg_d = cand_cfg_d
                    cur_agg = agg
            stage_results.append({
                "stage": s_name,
                "cfg": cand_cfg_d,
                "wall_s": ws,
                "accepted": accepted,
                "decision": decision,
                "raw_audit_flag": raw_flag,
                "metrics": agg,
            })
            print(
                f"\n[{s_name}] ({ws}s) raw={agg['g02_tb_raw']:.4f} tr4={agg['g02_tb_tr4']:.4f} snd={agg['g02_tb_snd']:.4f} "
                f"f2={agg['g02_faith2']:.4f} g1f2={agg['g01_faith2']:.4f} g1tb={agg['g01_tb_mean']:.4f} "
                f"M1={agg['g02_ta']['M1']:.4f} M2_04={agg['m2_04_f1']:.4f} "
                f"ctrl={agg['g01_v1_ctrl_fp']}/{agg['g01_v1_ctrl_n']}+{agg['g01_v11_ctrl_fp']}/{agg['g01_v11_ctrl_n']} "
                f"R0_05_fp={agg['r0_05']['fp']} sc={agg['r0_scale_diff']:.1e}"
                + (f" B1_diff={agg['c0_b1_parity_max_diff']:.2e}({agg['c0_b1_parity_n']})" if is_c0 else ""),
                flush=True,
            )
            print(f"  G01_sync={agg['g01_sync_f1']} | ctrl_by_tier={agg['g01_sync_ctrl']}", flush=True)
            print(f"  => {decision}", flush=True)
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    wall_all = round(time.perf_counter() - t_all, 2)
    payload = {
        "schema": "g02_s3ab_eval_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observer_path": str(args.observer),
        "observer_sha256": obs_sha,
        "audit_json_sha256": sha256_file(AUDIT_JSON),
        "blind_v2_queries_touched": 0,
        "enrollment_files_touched": 0,
        "workers": n_w,
        "wall_s": wall_all,
        "free_disk_gb": round(shutil.disk_usage(args.out_json.parent).free / 1e9, 3),
        "calibration_and_extract": cal_info,
        "winning_cfg": cur_cfg_d,
        "stages": stage_results,
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[eval_g02_s3ab] DONE wall={wall_all}s winning_cfg={cur_cfg_d} out_sha={sha256_file(args.out_json)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
