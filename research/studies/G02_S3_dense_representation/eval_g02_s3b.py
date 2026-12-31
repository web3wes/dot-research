#!/usr/bin/env python3
"""`G02-S3b` Deterministic Sequential 1-Factor Evaluator + 5-Way `S2b` Integration (`R71-Branch-G`, `dev` ONLY).

GOVERNANCE (`G02_S3B_PROTOCOL.md` v2 + Entry 050 `#360`):
- `install_blind_guard()` lives strictly inside `main()` and `_worker_loop()` (`AST top_calls == []`).
- `FORBIDDEN` includes `"composition.json"`; all `np.load` use `allow_pickle=False`; `0` `blind_v2` queries; `0` real audio enrolled.
- Sticky `multiprocessing.Process` pool (`spawn`, `BLAS=1`) keeps each item's `fe` (`20 ms`), `fe10` (`10 ms`),
  and exact content-hashed `s3a_cache` resident across sequential stages (`S3b-0 -> S3b-1 -> S3b-2 -> S3b-3a -> S3b-3b -> F1`)
  for bit-exact deterministic speedup.
- Evaluates:
  * `G02 Tier A dev` (`36` excerpts, `48 kHz`)
  * `G02 Tier B dev` (`6` `16 s` mixes, `44.1 kHz`, raw + secondary `{G02_TR4, G02_SND, G02_FAITHFUL_2}`)
  * `G01 dev` shield (`A3 [18], A4 [10], A5 [18], A6b [4]` + `G01 Tier B [gt_01/02/06/11]`, `G01_FAITHFUL_2`)
- Runs ONE 5-way `F1` integration check `{D15, d14, ild_blend, d14+ild_blend, adm}` (+ `oracle_k`, `k1`, `s3b`)
  on untouched frozen `g02_s2_clusterer.py` (`cc7f49fa...`) across `G02_TB (6), G01_TB (4), G02_TA M3 (6), G01_A6B (4)`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

ROOT_STR = r"<DOT_WORKSPACE>"
G01_TIER_B_SLUGS = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
)
G01_SHIELD_TIERS = ("A3", "A4", "A5", "A6b")
G01_SYNC_TIERS = ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")
G02_FAITHFUL_2 = (
    "g2d_01_2trk_keyscape_trilian_clean",
    "g2d_02_2trk_synth_pad_pluck_plate",
)
G01_FAITHFUL_2 = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
)
F1_VARIANTS = ("D15", "d14", "ild_blend", "d14+ild_blend", "adm")
FS_G02 = 8388608.0

FORBIDDEN = (
    "custodian_private",
    "external_eval",
    "build_external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
)

# Reference constants from prior sealed reports (`dev` ONLY)
REF_B1_G01_TB_M50 = 0.4131
REF_S1B_G02_TB_M50_SND = 0.3797
REF_S1B_G02_TB_M100_SND = 0.4398
REF_S2B_S1B_G02_TB_TRKF1 = 0.2594


def install_blind_guard() -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN:
                    if bad in s:
                        raise PermissionError(f"[G02-S3B EVAL GUARD] Blocked {ev} on {s}")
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


def _paths() -> Dict[str, Path]:
    root = Path(ROOT_STR)
    br = root / "R71-Branch-G" / "branch"
    return {
        "root": root,
        "br": br,
        "study": br / "studies" / "G02_S3_dense_representation",
        "obs": br / "studies" / "G02_S3_dense_representation" / "g02_s3b_observer.py",
        "audit": br / "studies" / "G02_S3_dense_representation" / "dev_patch_pitch_audit.json",
        "g02_ta": br / "benchmarks" / "G02" / "tier_a_dev",
        "g02_tb": br / "benchmarks" / "G02" / "tier_b_dev",
        "eval_g02": br / "benchmarks" / "G02" / "eval_g02_dev.py",
        "eval_s2": br / "studies" / "G02_S2_track_clustering" / "eval_g02_s2.py",
        "g01_dev": br / "benchmarks" / "G01" / "dev",
        "g01_adapter": br / "benchmarks" / "G01" / "g01_s04_adapter.py",
        "g01_tb": root / "agent-sound-search" / "gt_benchmark" / "arrangements",
        "b1_base": br / "benchmarks" / "G02" / "step0b_b1_baseline" / "g02_b1_dev_baseline.json",
        "s1b_base": br / "studies" / "G02_S1_residual_tracker" / "dev_run_s1b" / "g02_s1b_dev_results.json",
        "s1b_g01": br / "studies" / "G02_S1_residual_tracker" / "dev_run_s1b" / "g01_shield_results.json",
        "b1_obs": br / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py",
        "s1b_obs": br / "studies" / "G02_S1_residual_tracker" / "g02_s1_observer.py",
        "s2b_obs": br / "studies" / "G02_S2_track_clustering" / "g02_s2_clusterer.py",
        "s3a_obs": br / "studies" / "G02_S3_dense_representation" / "g02_s3_observer.py",
        "seal_a": br / "benchmarks" / "G02" / "tier_a_g02_blind_seal_receipt.json",
        "seal_b": br / "benchmarks" / "G02" / "tier_b_g02_blind_seal_receipt.json",
    }


def _match_snd_event_f1(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    cls_map: Dict[Tuple[str, int], str],
    slug: str,
    mode: str,
    tol_s: float,
    check_off: bool = False,
) -> Dict[str, Any]:
    """Strict 1-to-1 event-level matcher supporting `tr4` and `snd` (exact targets before `dbl3` `k-12`)."""
    exact_gt: List[Tuple[int, int, float, float]] = []
    dbl_gt: List[Tuple[int, int, float, float]] = []
    for gi, g in enumerate(gt_notes):
        k = int(g["pitch_midi"])
        tid = int(g["track_id"])
        on = float(g["onset_s"])
        off = float(g["offset_s"])
        cl = cls_map.get((slug, tid), "faithful_0")
        if mode == "tr4":
            kt = k - 12 if cl == "transposed_m12" else (k + 12 if cl == "transposed_p12" else k)
            if 21 <= kt <= 108:
                exact_gt.append((gi, kt, on, off))
        elif mode == "snd":
            if cl == "transposed_m12":
                if 21 <= k - 12 <= 108:
                    exact_gt.append((gi, k - 12, on, off))
            elif cl == "transposed_p12":
                if 21 <= k + 12 <= 108:
                    exact_gt.append((gi, k + 12, on, off))
            elif cl == "octave_doubled_0_m12":
                dbl_gt.append((gi, k, on, off))
            else:
                exact_gt.append((gi, k, on, off))
        else:
            raise ValueError(mode)

    def _off_ok(g_on: float, g_off: float, p_off: float) -> bool:
        if not check_off:
            return True
        tol_off = max(0.050, 0.20 * (g_off - g_on))
        return abs(p_off - g_off) <= tol_off

    used_p: Set[int] = set()
    used_g: Set[int] = set()
    tp = 0

    def _greedy_pairs(cands: List[Tuple[float, int, int]]) -> None:
        nonlocal tp
        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, gi, pj in cands:
            if gi in used_g or pj in used_p:
                continue
            used_g.add(gi)
            used_p.add(pj)
            tp += 1

    # Pass 1: exact targets
    c1: List[Tuple[float, int, int]] = []
    for gi, kt, on, off in exact_gt:
        for pj, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == kt:
                err = abs(float(p["onset_s"]) - on)
                if err <= tol_s and _off_ok(on, off, float(p["offset_s"])):
                    c1.append((err, gi, pj))
    _greedy_pairs(c1)

    # Pass 2: dbl3 exact `k` first
    c2: List[Tuple[float, int, int]] = []
    for gi, k, on, off in dbl_gt:
        for pj, p in enumerate(pred_events):
            if pj not in used_p and int(p["pitch_midi"]) == k:
                err = abs(float(p["onset_s"]) - on)
                if err <= tol_s and _off_ok(on, off, float(p["offset_s"])):
                    c2.append((err, gi, pj))
    _greedy_pairs(c2)

    # Pass 3: dbl3 unmatched `k - 12`
    c3: List[Tuple[float, int, int]] = []
    for gi, k, on, off in dbl_gt:
        if gi in used_g or k - 12 < 21:
            continue
        for pj, p in enumerate(pred_events):
            if pj not in used_p and int(p["pitch_midi"]) == k - 12:
                err = abs(float(p["onset_s"]) - on)
                if err <= tol_s and _off_ok(on, off, float(p["offset_s"])):
                    c3.append((err, gi, pj))
    _greedy_pairs(c3)

    n_g = len(exact_gt) + len(dbl_gt)
    n_p = len(pred_events)
    fp = n_p - tp
    fn = n_g - tp
    prec = tp / max(n_p, 1) if n_p > 0 else 0.0
    rec = tp / max(n_g, 1) if n_g > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4), "prec": round(prec, 4), "rec": round(rec, 4)}


def _worker_loop(wid: int, obs_path_str: str, items: List[Dict[str, Any]], cmd_q: Any, res_q: Any) -> None:
    install_blind_guard()
    obs = load_mod("g02_s3b_obs_w", Path(obs_path_str))
    par = obs.load_parents(verify_sha=True)
    cals = obs.build_calibrations(par)
    b1 = par["b1"]
    s1b = par["s1b"]
    s2b = par["s2b"]
    N_B = int(b1.N_B)
    centers_hz = np.asarray(b1.S3_CENTERS, dtype=np.float64)
    fs_ref = float(b1.FS_REF)

    # Load audio & precompute 20 ms `fe` + 10 ms `fe10` once per sticky item
    store: Dict[str, Dict[str, Any]] = {}
    for it in items:
        key = it["key"]
        ap = Path(it["audio_abs"])
        sr = int(it["sr"])
        scale = float(it.get("scale", 1.0))
        if it.get("use_fs_ref", False):
            scale = fs_ref
        if ap.suffix.lower() == ".npy":
            wav = np.load(ap, allow_pickle=False).astype(np.float64, copy=False) * scale
        else:
            w_raw, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
            assert int(sr_in) == sr
            if w_raw.shape[1] == 1:
                w_raw = np.repeat(w_raw, 2, axis=1)
            wav = w_raw[:, :2] * scale
        bank = cals["bank48"] if sr == 48000 else cals["bank441"]
        ck = it["cal_key"]
        cal = cals["cal48"] if ck == "48" else (cals["cal441"] if ck == "441" else cals["cal441_g01"])
        fe = s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
        fe10 = obs.extract_10ms_stereo_front_end(bank, wav, b1._bloch6_from_z, N_B, hop_s=0.010)
        store[key] = {
            "meta": it,
            "wav": wav,
            "bank": bank,
            "cal": cal,
            "fe": fe,
            "fe10": fe10,
            "s3a_cache": {},
            "last_ev": {},
        }
    res_q.put(("READY", wid, len(store)))

    while True:
        msg = cmd_q.get()
        op = msg[0]
        if op == "STOP":
            break
        elif op == "RUN_STAGE":
            stage_name, cfg_d = msg[1], msg[2]
            cfg = obs.S3bConfig(**cfg_d)
            out_rows: List[Tuple[str, List[Dict[str, Any]], Dict[str, Any], float]] = []
            for it in items:
                key = it["key"]
                st = store[key]
                t0 = time.perf_counter()
                ev, _, diag = obs.track_notes_g02s3b(
                    st["wav"], st["bank"], st["cal"], cfg=cfg,
                    return_frame_grid_100ms=False, parents=par,
                    fe_in=st["fe"], fe10_in=st["fe10"], s3a_cache=st["s3a_cache"],
                    return_diagnostics=True,
                )
                ws = time.perf_counter() - t0
                # Strip private `_pol6`/`_aspec` before IPC
                ev_clean = [
                    {
                        "pitch_midi": int(e["pitch_midi"]),
                        "onset_s": float(e["onset_s"]),
                        "offset_s": float(e["offset_s"]),
                        "track_id": str(e.get("track_id", "track_1")),
                    }
                    for e in ev
                ]
                st["last_ev"][stage_name] = ev_clean
                out_rows.append((key, ev_clean, diag, ws))
            res_q.put(("STAGE_DONE", wid, stage_name, out_rows))
        elif op == "RUN_F1":
            stage_name, f1_keys = msg[1], set(msg[2])
            f1_out: List[Tuple[str, Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]] = []
            for it in items:
                key = it["key"]
                if key not in f1_keys:
                    continue
                st = store[key]
                evs = st["last_ev"][stage_name]
                k_gt = int(it["k_gt"])
                feats = s2b.extract_event_features(
                    wav=st["wav"], sr=int(st["bank"].sr), events=evs,
                    bank=st["bank"], cal=st["cal"], centers_hz=centers_hz,
                    fe=st["fe"], extract_fe_fn=s1b.extract_bloch6_temporal_front_end,
                    hop_s=0.020, also_admission=True,
                )
                v_evs: Dict[str, List[Dict[str, Any]]] = {}
                v_diag: Dict[str, Dict[str, Any]] = {}
                for vn in F1_VARIANTS:
                    eo, dg = obs.run_s2b_variant(evs, feats, vn, s2b, forced_k=None)
                    v_evs[vn] = [
                        {"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"]), "track_id": str(e["track_id"])}
                        for e in eo
                    ]
                    dg_s = {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v) for k, v in dg.items()}
                    # Also run `oracle_k` (`forced_k = k_gt`) when `k_gt >= 2` and `len(evs) >= k_gt`
                    if k_gt >= 2 and len(evs) >= k_gt:
                        eo_ok, dg_ok = obs.run_s2b_variant(evs, feats, vn, s2b, forced_k=k_gt)
                        v_evs[f"{vn}_oracle_k"] = [
                            {"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"]), "track_id": str(e["track_id"])}
                            for e in eo_ok
                        ]
                        dg_s["oracle_k_hat"] = int(dg_ok.get("k_hat", len({e["track_id"] for e in eo_ok})))
                    v_diag[vn] = dg_s
                f1_out.append((key, v_evs, v_diag))
            res_q.put(("F1_DONE", wid, f1_out))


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


def _build_item_catalog(P: Dict[str, Path], helpers: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    gt_store: Dict[str, Any] = {}

    # 1. G02 Tier A dev (36)
    ma = json.loads((P["g02_ta"] / "manifest.json").read_text(encoding="utf-8"))
    for rec in ma["records"]:
        eid = rec["excerpt_id"]
        key = f"g02_ta::{eid}"
        gt = rec["notes"]
        items.append({
            "key": key, "suite": "G02_TA", "tier": rec["tier"], "eid": eid,
            "audio_abs": str(P["g02_ta"] / rec["audio_relpath"]),
            "sr": 48000, "dur_s": float(rec["duration_s"]), "cal_key": "48", "scale": 1.0,
            "is_control": bool(rec["is_control"]), "is_gating": bool(rec["is_gating"]),
            "k_gt": len({str(n["track_id"]) for n in gt}), "is_long": False,
        })
        gt_store[key] = {"gt": gt, "rest_windows_s": rec.get("rest_windows_s", []), "is_sync": False}

    # 2. G02 Tier B dev (6)
    mb = json.loads((P["g02_tb"] / "manifest.json").read_text(encoding="utf-8"))
    for hdr in mb["arrangements"]:
        slug = hdr["slug"]
        am = json.loads((P["g02_tb"] / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        key = f"g02_tb::{slug}"
        gt = am["notes"]
        items.append({
            "key": key, "suite": "G02_TB", "tier": "TB", "eid": slug,
            "audio_abs": str(P["g02_tb"] / am["audio_relpath"]),
            "sr": 44100, "dur_s": float(am["duration_s"]), "cal_key": "441", "scale": FS_G02,
            "is_control": False, "is_gating": True, "is_crisp_release": bool(am["is_crisp_release"]),
            "k_gt": int(am["n_tracks"]), "is_long": True,
        })
        gt_store[key] = {"gt": gt, "rest_windows_s": [], "is_sync": False}

    # 3. G01 Tier A shield (A3, A4, A5, A6b)
    m1 = json.loads((P["g01_dev"] / "manifest.json").read_text(encoding="utf-8"))
    for r in m1["records"]:
        if r["tier"] not in G01_SHIELD_TIERS:
            continue
        eid = r["excerpt_id"]
        key = f"g01_ta::{eid}"
        gt = r["notes"]
        is_sync = (
            int(r["num_frames"]) == 84000
            and r["tier"] in G01_SYNC_TIERS
            and len({round(float(n["onset_s"]), 3) for n in gt}) == 1
        )
        items.append({
            "key": key, "suite": "G01_TA", "tier": r["tier"], "eid": eid,
            "audio_abs": str(P["g01_dev"] / r["audio_path"]),
            "sr": 48000, "dur_s": float(r["num_frames"]) / 48000.0, "cal_key": "48", "scale": 1.0,
            "is_control": bool(r["is_control"]), "is_gating": True,
            "k_gt": len({str(n["track_id"]) for n in gt}), "is_long": False,
        })
        gt_store[key] = {"gt": gt, "rest_windows_s": [], "is_sync": is_sync}

    # 4. G01 Tier B dev (4)
    for slug in G01_TIER_B_SLUGS:
        gdir = P["g01_tb"] / slug
        pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
        info = sf.info(str(gdir / "mix.wav"))
        gt = []
        for tn, ti in pg["tracks"].items():
            gt.extend(helpers.parse_midi_notes(gdir / ti["midi"], tn))
        gt.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
        key = f"g01_tb::{slug}"
        items.append({
            "key": key, "suite": "G01_TB", "tier": "TB", "eid": slug,
            "audio_abs": str(gdir / "mix.wav"),
            "sr": 44100, "dur_s": float(info.duration), "cal_key": "441_g01", "use_fs_ref": True,
            "is_control": False, "is_gating": True,
            "k_gt": len(pg["tracks"]), "is_long": True,
        })
        gt_store[key] = {"gt": gt, "rest_windows_s": [], "is_sync": False}

    items.sort(key=lambda d: d["key"])
    return items, gt_store


def _score_stage(
    items: Sequence[Dict[str, Any]],
    gt_store: Dict[str, Any],
    ev_map: Dict[str, List[Dict[str, Any]]],
    diag_map: Dict[str, Dict[str, Any]],
    wall_map: Dict[str, float],
    cls_map: Dict[Tuple[str, int], str],
    match_g02_fn: Any,
    match_g01_fn: Any,
    fr100_fn: Any,
    trkf1_fn: Any,
) -> Dict[str, Any]:
    g02_ta_rows: List[Dict[str, Any]] = []
    g02_tb_rows: List[Dict[str, Any]] = []
    g01_ta_rows: List[Dict[str, Any]] = []
    g01_tb_rows: List[Dict[str, Any]] = []
    r0_01_ev: Optional[List[Dict[str, Any]]] = None
    r0_02_ev: Optional[List[Dict[str, Any]]] = None

    for it in items:
        key = it["key"]
        eid = it["eid"]
        suite = it["suite"]
        dur_s = float(it["dur_s"])
        gt = gt_store[key]["gt"]
        ev = ev_map[key]
        grid100 = _events_to_grid100(ev, dur_s)

        if suite == "G02_TA":
            m50 = match_g02_fn(gt, ev, 0.050, False)
            m100 = match_g02_fn(gt, ev, 0.100, False)
            off50 = match_g02_fn(gt, ev, 0.050, True)
            fr = fr100_fn(grid100, gt, hop_s=0.10)
            tf1, sw = trkf1_fn(gt, ev, tol_s=0.060)
            rest_fp = rest_tot = 0
            for t0, t1 in gt_store[key]["rest_windows_s"]:
                f0 = int(math.ceil(t0 / 0.10))
                f1 = min(len(grid100), int(math.floor(t1 / 0.10)))
                if f1 > f0:
                    sl = grid100[f0:f1]
                    rest_tot += int(len(sl))
                    rest_fp += int(np.sum(np.any(sl > 0.0, axis=1)))
            cd: Dict[str, Any] = {}
            if eid == "M1_08_ctrl_2trk_mod_bed_only":
                cd["extra_fp_events"] = int(m50["fp"])
            elif eid == "M2_04_ctrl_hold_under_release":
                gq = [n for n in gt if int(n["track_id"]) == 1][0]
                me = max((float(e["offset_s"]) for e in ev if int(e["pitch_midi"]) == int(gq["pitch_midi"])), default=0.0)
                cd["premature_chop"] = bool(me < float(gq["offset_s"]) - 0.15)
                cd["quiet_end"] = round(me, 3)
            elif eid == "R0_06_trap_clack_and_tremolo":
                cd["clack_window_ev"] = sum(1 for e in ev if float(e["onset_s"]) < 1.0)
                cd["tremolo_window_ev"] = sum(1 for e in ev if float(e["onset_s"]) >= 1.0)
            if eid == "R0_01_scale_05x_3trk_plate":
                r0_01_ev = ev
            elif eid == "R0_02_scale_20x_3trk_plate":
                r0_02_ev = ev
            g02_ta_rows.append({
                "eid": eid, "tier": it["tier"], "n_gt": len(gt), "n_pred": len(ev),
                "m50_f1": round(float(m50["f1"]), 4), "m100_f1": round(float(m100["f1"]), 4),
                "off50_f1": round(float(off50["f1"]), 4), "fr100_f1": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": round(float(tf1), 4), "id_switches": int(sw),
                "rest_fp": rest_fp, "rest_tot": rest_tot, "ctrl_diag": cd,
            })
        elif suite == "G02_TB":
            m50 = match_g02_fn(gt, ev, 0.050, False)
            m100 = match_g02_fn(gt, ev, 0.100, False)
            off50 = match_g02_fn(gt, ev, 0.050, True)
            tr4_50 = _match_snd_event_f1(gt, ev, cls_map, eid, "tr4", 0.050, False)
            snd_50 = _match_snd_event_f1(gt, ev, cls_map, eid, "snd", 0.050, False)
            snd_100 = _match_snd_event_f1(gt, ev, cls_map, eid, "snd", 0.100, False)
            fr = fr100_fn(grid100, gt, hop_s=0.10)
            tf1, sw = trkf1_fn(gt, ev, tol_s=0.060)
            g02_tb_rows.append({
                "slug": eid, "n_gt": len(gt), "n_pred": len(ev),
                "density": round(len(ev) / max(len(gt), 1), 3),
                "is_crisp_release": bool(it.get("is_crisp_release", False)),
                "m50_f1": round(float(m50["f1"]), 4), "m100_f1": round(float(m100["f1"]), 4),
                "off50_f1": round(float(off50["f1"]), 4), "fr100_f1": round(float(fr.get("frame_f1", 0.0)), 4),
                "m50_tr4": tr4_50["f1"], "m50_snd": snd_50["f1"], "m100_snd": snd_100["f1"],
                "s3b_track_f1": round(float(tf1), 4), "s3b_id_switches": int(sw),
                "wall_s": round(float(wall_map[key]), 2), "diag": diag_map[key],
            })
        elif suite == "G01_TA":
            m50 = match_g01_fn(gt, ev, onset_tol_s=0.050, check_offset=False)
            off50 = match_g01_fn(gt, ev, onset_tol_s=0.050, check_offset=True)
            fr = fr100_fn(grid100, gt, hop_s=0.10)
            rest_fp = rest_tot = 0
            if eid.endswith("_rest"):
                sl = grid100[14:]
                rest_tot = int(len(sl))
                rest_fp = int(np.sum(np.any(sl > 0.0, axis=1)))
            is_sync = bool(gt_store[key]["is_sync"])
            sync_exact = (len(ev) == len(gt) and sorted({e["pitch_midi"] for e in ev}) == sorted({int(n["pitch_midi"]) for n in gt})) if is_sync else None
            g01_ta_rows.append({
                "eid": eid, "tier": it["tier"], "is_sync": is_sync, "is_control": bool(it["is_control"]),
                "n_gt": len(gt), "n_pred": len(ev),
                "m50_f1": round(float(m50["f1"]), 4), "off50_f1": round(float(off50["f1"]), 4),
                "fr100_f1": round(float(fr.get("frame_f1", 0.0)), 4),
                "sync_exact": sync_exact, "rest_fp": rest_fp, "rest_tot": rest_tot,
            })
        elif suite == "G01_TB":
            m50 = match_g01_fn(gt, ev, onset_tol_s=0.050, check_offset=False)
            m100 = match_g01_fn(gt, ev, onset_tol_s=0.100, check_offset=False)
            off50 = match_g01_fn(gt, ev, onset_tol_s=0.050, check_offset=True)
            fr = fr100_fn(grid100, gt, hop_s=0.10)
            g01_tb_rows.append({
                "slug": eid, "n_gt": len(gt), "n_pred": len(ev),
                "m50_f1": round(float(m50["f1"]), 4), "m100_f1": round(float(m100["f1"]), 4),
                "off50_f1": round(float(off50["f1"]), 4), "fr100_f1": round(float(fr.get("frame_f1", 0.0)), 4),
                "wall_s": round(float(wall_map[key]), 2), "diag": diag_map[key],
            })

    # Scale invariance `R0_01 == R0_02`
    r0_inv = {"identical": False, "n_05x": -1, "n_20x": -1, "max_dt_on": float("inf"), "max_dt_off": float("inf")}
    if r0_01_ev is not None and r0_02_ev is not None:
        r0_inv["n_05x"] = len(r0_01_ev)
        r0_inv["n_20x"] = len(r0_02_ev)
        if len(r0_01_ev) == len(r0_02_ev):
            s1 = sorted(r0_01_ev, key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"]))
            s2 = sorted(r0_02_ev, key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"]))
            if [e["pitch_midi"] for e in s1] == [e["pitch_midi"] for e in s2]:
                don = max((abs(a["onset_s"] - b["onset_s"]) for a, b in zip(s1, s2)), default=0.0)
                dof = max((abs(a["offset_s"] - b["offset_s"]) for a, b in zip(s1, s2)), default=0.0)
                r0_inv["max_dt_on"] = don
                r0_inv["max_dt_off"] = dof
                r0_inv["identical"] = bool(don < 1e-12 and dof < 1e-12)

    g02_ta_sum: Dict[str, Any] = {}
    for tier in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "R0"):
        sub = [r for r in g02_ta_rows if r["tier"] == tier]
        if sub:
            g02_ta_sum[tier] = {
                "n": len(sub),
                "m50": round(float(np.mean([r["m50_f1"] for r in sub])), 4),
                "m100": round(float(np.mean([r["m100_f1"] for r in sub])), 4),
                "off50": round(float(np.mean([r["off50_f1"] for r in sub])), 4),
                "fr100": round(float(np.mean([r["fr100_f1"] for r in sub])), 4),
                "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                "rest_tot": int(sum(r["rest_tot"] for r in sub)),
                "n_pred": int(sum(r["n_pred"] for r in sub)),
                "n_gt": int(sum(r["n_gt"] for r in sub)),
            }

    g01_ta_sum: Dict[str, Any] = {}
    for tier in G01_SHIELD_TIERS:
        sub = [r for r in g01_ta_rows if r["tier"] == tier]
        co = [r for r in sub if not r["is_sync"]]
        sy = [r for r in sub if r["is_sync"]]
        sy_ctrl = [r for r in sy if r["is_control"]]
        g01_ta_sum[tier] = {
            "n": len(sub),
            "cont_m50": round(float(np.mean([r["m50_f1"] for r in co])), 4) if co else None,
            "cont_off50": round(float(np.mean([r["off50_f1"] for r in co])), 4) if co else None,
            "sync_m50": round(float(np.mean([r["m50_f1"] for r in sy])), 4) if sy else None,
            "sync_ctrl_fp": int(sum(not r["sync_exact"] for r in sy_ctrl)) if sy_ctrl else 0,
            "sync_ctrl_n": len(sy_ctrl),
            "rest_fp": int(sum(r["rest_fp"] for r in sub)),
            "rest_tot": int(sum(r["rest_tot"] for r in sub)),
        }

    crisp_tb = [r for r in g02_tb_rows if r["is_crisp_release"]]
    f2_g02 = [r for r in g02_tb_rows if r["slug"] in G02_FAITHFUL_2]
    f2_g01 = [r for r in g01_tb_rows if r["slug"] in G01_FAITHFUL_2]
    g02_ta_by_id = {r["eid"]: r for r in g02_ta_rows}
    g01_ta_by_id = {r["eid"]: r for r in g01_ta_rows}

    summary = {
        "g02_tb_m50_raw": round(float(np.mean([r["m50_f1"] for r in g02_tb_rows])), 4),
        "g02_tb_m100_raw": round(float(np.mean([r["m100_f1"] for r in g02_tb_rows])), 4),
        "g02_tb_off50_raw": round(float(np.mean([r["off50_f1"] for r in g02_tb_rows])), 4),
        "g02_tb_off50_crisp": round(float(np.mean([r["off50_f1"] for r in crisp_tb])), 4) if crisp_tb else 0.0,
        "g02_tb_fr100_raw": round(float(np.mean([r["fr100_f1"] for r in g02_tb_rows])), 4),
        "g02_tb_m50_tr4": round(float(np.mean([r["m50_tr4"] for r in g02_tb_rows])), 4),
        "g02_tb_m50_snd": round(float(np.mean([r["m50_snd"] for r in g02_tb_rows])), 4),
        "g02_tb_m100_snd": round(float(np.mean([r["m100_snd"] for r in g02_tb_rows])), 4),
        "g02_faith2_m50": round(float(np.mean([r["m50_f1"] for r in f2_g02])), 4),
        "g02_tb_s3b_trkf1": round(float(np.mean([r["s3b_track_f1"] for r in g02_tb_rows])), 4),
        "g02_tb_s3b_sw": int(sum(r["s3b_id_switches"] for r in g02_tb_rows)),
        "g02_tb_total_pred": int(sum(r["n_pred"] for r in g02_tb_rows)),
        "g02_tb_density_min": round(float(min(r["density"] for r in g02_tb_rows)), 3),
        "g02_tb_density_max": round(float(max(r["density"] for r in g02_tb_rows)), 3),
        "g02_ta_mean_m50": round(float(np.mean([g02_ta_sum[t]["m50"] for t in ("M1", "M2", "M3", "M4", "M5", "R0")])), 4),
        "g02_ta_by_tier": g02_ta_sum,
        "g01_ta_by_tier": g01_ta_sum,
        "g01_tb_m50_mean": round(float(np.mean([r["m50_f1"] for r in g01_tb_rows])), 4),
        "g01_tb_off50_mean": round(float(np.mean([r["off50_f1"] for r in g01_tb_rows])), 4),
        "g01_faith2_m50": round(float(np.mean([r["m50_f1"] for r in f2_g01])), 4),
        "r0_scale_inv": r0_inv,
        "targets": {
            "R0_04_rest": f"{g02_ta_by_id['R0_04_trap_hall_rest']['rest_fp']}/{g02_ta_by_id['R0_04_trap_hall_rest']['rest_tot']}",
            "R0_06_m50": g02_ta_by_id["R0_06_trap_clack_and_tremolo"]["m50_f1"],
            "R0_06_clack": g02_ta_by_id["R0_06_trap_clack_and_tremolo"]["ctrl_diag"].get("clack_window_ev"),
            "R0_06_trem": g02_ta_by_id["R0_06_trap_clack_and_tremolo"]["ctrl_diag"].get("tremolo_window_ev"),
            "M2_04_chop": g02_ta_by_id["M2_04_ctrl_hold_under_release"]["ctrl_diag"].get("premature_chop"),
            "M1_08_fp": g02_ta_by_id["M1_08_ctrl_2trk_mod_bed_only"]["ctrl_diag"].get("extra_fp_events"),
            "M4_02_m50": g02_ta_by_id["M4_02_param_acoustic_guitar_strum"]["m50_f1"],
            "M5_01_m50": g02_ta_by_id["M5_01_trap_slapback_mono_180ms"]["m50_f1"],
            "M5_02_m50": g02_ta_by_id["M5_02_trap_slapback_pingpong_375ms"]["m50_f1"],
            "M5_03_m50": g02_ta_by_id["M5_03_restrike_260ms_ffff"]["m50_f1"],
            "M5_04_m50": g02_ta_by_id["M5_04_restrike_500ms_ffmf"]["m50_f1"],
            "A4_07_m50": g01_ta_by_id["A4_07_restrike_250ms"]["m50_f1"],
            "A4_08_m50": g01_ta_by_id["A4_08_restrike_500ms"]["m50_f1"],
            "A5_18_m50": g01_ta_by_id["A5_18_trap_delay_s"]["m50_f1"],
            "g2d_01_off50": next(r["off50_f1"] for r in g02_tb_rows if r["slug"].startswith("g2d_01")),
        },
        "diag_totals": {
            dk: int(sum(int(d.get(dk, 0)) for d in diag_map.values()))
            for dk in ("n_s3a_calls", "n_s3a_cache_hits", "n_ckpt_calls", "n_ckpt_closes", "n_s50_snaps", "n_s50_restrike_snaps", "n_lockout_bypasses", "n_fp5_closes")
        },
    }
    return {
        "summary": summary,
        "g02_tb_rows": g02_tb_rows,
        "g01_tb_rows": g01_tb_rows,
        "g02_ta_rows": g02_ta_rows,
        "g01_ta_rows": g01_ta_rows,
    }


def _check_safety(s: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    if not s["r0_scale_inv"]["identical"]:
        errs.append(f"R0_01!=R0_02 ({s['r0_scale_inv']})")
    if s["g01_ta_by_tier"]["A5"]["rest_fp"] != 0:
        errs.append(f"A5_rest={s['g01_ta_by_tier']['A5']['rest_fp']}")
    if s["g01_ta_by_tier"]["A5"]["sync_ctrl_fp"] != 0:
        errs.append(f"A5_sync_ctrl_fp={s['g01_ta_by_tier']['A5']['sync_ctrl_fp']}")
    if (s["targets"]["R0_06_clack"] or 0) > 1:
        errs.append(f"R0_06_clack={s['targets']['R0_06_clack']}")
    if s["g02_ta_by_tier"]["R0"]["rest_fp"] > 2:
        errs.append(f"R0_rest={s['g02_ta_by_tier']['R0']['rest_fp']}>2")
    if s["g02_tb_density_min"] < 0.55 or s["g02_tb_density_max"] > 1.35:
        errs.append(f"density=[{s['g02_tb_density_min']},{s['g02_tb_density_max']}]")
    # Note: `M2_04_premature_chop` is logged in `targets` (already `True` with `quiet_end=0.0` in both `B1` and `S1b` baselines; NOT a §3 safety gate!)
    return (len(errs) == 0), errs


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


def _print_stage(name: str, sc: Dict[str, Any], wall_s: float, verdict: str = "") -> None:
    s = sc["summary"]
    tg = s["targets"]
    print(
        f"[{name}] ({wall_s:.1f}s) TB_raw M50={s['g02_tb_m50_raw']:.4f} M100={s['g02_tb_m100_raw']:.4f} "
        f"Off50={s['g02_tb_off50_raw']:.4f} Fr100={s['g02_tb_fr100_raw']:.4f} | "
        f"SND M50={s['g02_tb_m50_snd']:.4f} F2={s['g02_faith2_m50']:.4f} TR4={s['g02_tb_m50_tr4']:.4f} | "
        f"G1TB M50={s['g01_tb_m50_mean']:.4f} Off50={s['g01_tb_off50_mean']:.4f} | "
        f"M4={s['g02_ta_by_tier']['M4']['m50']:.4f} M5={s['g02_ta_by_tier']['M5']['m50']:.4f} R0={s['g02_ta_by_tier']['R0']['m50']:.4f} "
        f"A3={s['g01_ta_by_tier']['A3']['cont_m50']:.4f} A4={s['g01_ta_by_tier']['A4']['cont_m50']:.4f} A5c={s['g01_ta_by_tier']['A5']['cont_m50']:.4f}"
    )
    print(
        f"   tgt: R0_04={tg['R0_04_rest']} R0_06={tg['R0_06_m50']:.2f}(c={tg['R0_06_clack']},t={tg['R0_06_trem']}) "
        f"A5_18={tg['A5_18_m50']:.2f} M4_02={tg['M4_02_m50']:.2f} M5_03/04={tg['M5_03_m50']:.2f}/{tg['M5_04_m50']:.2f} "
        f"A4_07/08={tg['A4_07_m50']:.2f}/{tg['A4_08_m50']:.2f} g2d01_off={tg['g2d_01_off50']:.4f} "
        f"R0inv={s['r0_scale_inv']['identical']} dens=[{s['g02_tb_density_min']},{s['g02_tb_density_max']}]"
    )
    dt = s["diag_totals"]
    print(f"   diag: s3a={dt['n_s3a_calls']}(hit={dt['n_s3a_cache_hits']}) ckpt={dt['n_ckpt_calls']}(cls={dt['n_ckpt_closes']}) s50={dt['n_s50_snaps']}(rs={dt['n_s50_restrike_snaps']}) lock={dt['n_lockout_bypasses']} fp5={dt['n_fp5_closes']}")
    if verdict:
        print(f"   => {verdict}")
    sys.stdout.flush()


def main() -> int:
    install_blind_guard()
    t_all = time.perf_counter()
    P = _paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", type=Path, default=P["obs"])
    ap.add_argument("--expected-sha", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=P["study"] / "dev_run_s3b")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--save-winner-events", action="store_true", default=True)
    args = ap.parse_args()

    obs_sha = sha256_file(args.observer)
    if args.expected_sha and obs_sha != args.expected_sha.lower():
        raise AssertionError(f"Observer SHA mismatch: {obs_sha} != {args.expected_sha}")

    tracked_files = {
        "eval_g02_s3b.py": Path(__file__),
        "g02_s3b_observer.py": args.observer,
        "B1": P["b1_obs"],
        "S1b": P["s1b_obs"],
        "S2b": P["s2b_obs"],
        "S3a": P["s3a_obs"],
        "dev_patch_pitch_audit.json": P["audit"],
        "tier_a_g02_blind_seal_receipt.json": P["seal_a"],
        "tier_b_g02_blind_seal_receipt.json": P["seal_b"],
    }
    sha_pre = {k: sha256_file(v) for k, v in tracked_files.items()}

    # Load audit classification map & helper scorers in main process
    au = json.loads(P["audit"].read_text(encoding="utf-8"))
    cls_map: Dict[Tuple[str, int], str] = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in au["tracks"]}
    s1b_res = json.loads(P["s1b_base"].read_text(encoding="utf-8"))
    s1b_g01 = json.loads(P["s1b_g01"].read_text(encoding="utf-8"))
    b1_res = json.loads(P["b1_base"].read_text(encoding="utf-8"))

    obs_m = load_mod("g02_s3b_obs_main", args.observer)
    par_m = obs_m.load_parents(verify_sha=True)
    b1_m = par_m["b1"]
    ev_g02 = load_mod("eval_g02_dev_helpers", P["eval_g02"])
    ev_s2 = load_mod("eval_g02_s2_helpers", P["eval_s2"])
    helpers = load_mod("g01_adapter_main", P["g01_adapter"])

    items, gt_store = _build_item_catalog(P, helpers)
    f1_keys = [
        it["key"] for it in items
        if it["suite"] in ("G02_TB", "G01_TB")
        or (it["suite"] == "G02_TA" and it["tier"] == "M3")
        or (it["suite"] == "G01_TA" and it["tier"] == "A6b")
    ]
    print(f"[eval_g02_s3b] items={len(items)} (f1_subset={len(f1_keys)}) workers={args.workers} obs_sha={obs_sha[:12]}")
    sys.stdout.flush()

    # Balance shards: place each long mix on its own worker first, then round-robin short items
    n_w = max(1, min(int(args.workers), len(items)))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_w)]
    long_items = [it for it in items if it["is_long"]]
    short_items = [it for it in items if not it["is_long"]]
    for i, it in enumerate(long_items):
        shards[i % n_w].append(it)
    for i, it in enumerate(short_items):
        shards[i % n_w].append(it)
    for sh in shards:
        sh.sort(key=lambda d: d["key"])

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(n_w)]
    res_q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_loop, args=(wid, str(args.observer), shards[wid], cmd_qs[wid], res_q))
        for wid in range(n_w)
    ]
    t_init = time.perf_counter()
    for p in procs:
        p.start()
    ready = 0
    while ready < n_w:
        tag, wid, cnt = res_q.get()
        assert tag == "READY"
        ready += 1
    init_wall = round(time.perf_counter() - t_init, 2)
    print(f"[eval_g02_s3b] {n_w} sticky workers READY (fe+fe10 precomputed) in {init_wall}s")
    sys.stdout.flush()

    def _run_stage(name: str, cfg: Any) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]], float]:
        ts = time.perf_counter()
        cd = asdict(cfg)
        for q in cmd_qs:
            q.put(("RUN_STAGE", name, cd))
        ev_map: Dict[str, List[Dict[str, Any]]] = {}
        diag_map: Dict[str, Dict[str, Any]] = {}
        wall_map: Dict[str, float] = {}
        done = 0
        while done < n_w:
            tag, _, sname, rows = res_q.get()
            assert tag == "STAGE_DONE" and sname == name
            for key, evc, dg, ws in rows:
                ev_map[key] = evc
                diag_map[key] = dg
                wall_map[key] = ws
            done += 1
        sc = _score_stage(
            items, gt_store, ev_map, diag_map, wall_map, cls_map,
            ev_g02.match_mirex_events, helpers.match_mirex_events,
            b1_m._score_frame_grid_100ms, b1_m._score_track_f1,
        )
        return sc, ev_map, round(time.perf_counter() - ts, 2)

    stages_out: Dict[str, Any] = {}
    stage_events: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    decisions: List[Dict[str, Any]] = []

    try:
        # --- Stage S3b-0 (C1_v2 vs S1b; fallback to C0 if degrades!) ---
        s1b_ref_m50 = float(s1b_res["tier_b_summary"]["m50_f1_mean"])
        s1b_ref_fr100 = float(s1b_res["tier_b_summary"]["fr100_f1_mean"])
        s1b_ref_g01_tb = float(s1b_g01["tier_b_m50_mean"])

        cfg0 = obs_m.S3bConfig(use_s3a_c1=True)
        sc0, ev0, w0 = _run_stage("S3b-0", cfg0)
        ok0_safe, errs0 = _check_safety(sc0["summary"])
        d0_raw = sc0["summary"]["g02_tb_m50_raw"] - s1b_ref_m50
        d0_snd = sc0["summary"]["g02_tb_m50_snd"] - REF_S1B_G02_TB_M50_SND
        d0_fr = sc0["summary"]["g02_tb_fr100_raw"] - s1b_ref_fr100
        d0_g1 = sc0["summary"]["g01_tb_m50_mean"] - s1b_ref_g01_tb
        fallback_c0 = (not ok0_safe) or (d0_raw < -0.0040 and d0_snd < -0.0040) or (d0_g1 < -0.0050) or (d0_fr < -0.0050)
        v0 = (
            f"ACCEPT C1_v2 (dRAW={d0_raw:+.4f} dSND={d0_snd:+.4f} dFr={d0_fr:+.4f} dG1={d0_g1:+.4f})"
            if not fallback_c0 else
            f"REVERT->C0 (dRAW={d0_raw:+.4f} dSND={d0_snd:+.4f} dFr={d0_fr:+.4f} dG1={d0_g1:+.4f} safe={errs0})"
        )
        _print_stage("S3b-0", sc0, w0, v0)
        stages_out["S3b-0"] = {"cfg": asdict(cfg0), "wall_s": w0, "verdict": v0, "accepted": not fallback_c0, **sc0}
        stage_events["S3b-0"] = ev0
        decisions.append({"stage": "S3b-0", "accepted": not fallback_c0, "verdict": v0})

        if fallback_c0:
            cfg0_fb = obs_m.S3bConfig(use_s3a_c1=False)
            sc0_fb, ev0_fb, w0_fb = _run_stage("S3b-0_c0", cfg0_fb)
            v0_fb = "FALLBACK C0 BASE"
            _print_stage("S3b-0_c0", sc0_fb, w0_fb, v0_fb)
            stages_out["S3b-0_c0"] = {"cfg": asdict(cfg0_fb), "wall_s": w0_fb, "verdict": v0_fb, "accepted": True, **sc0_fb}
            stage_events["S3b-0_c0"] = ev0_fb
            cur_cfg, cur_sc, cur_name = cfg0_fb, sc0_fb, "S3b-0_c0"
        else:
            cur_cfg, cur_sc, cur_name = cfg0, sc0, "S3b-0"

        # --- Stage S3b-1 (+10 ms s50 anchor) ---
        cfg1 = obs_m.S3bConfig(**{**asdict(cur_cfg), "use_s3b1_anchor": True})
        sc1, ev1, w1 = _run_stage("S3b-1", cfg1)
        ok1_safe, errs1 = _check_safety(sc1["summary"])
        cs, ns = cur_sc["summary"], sc1["summary"]
        d1_raw = ns["g02_tb_m50_raw"] - cs["g02_tb_m50_raw"]
        d1_snd = ns["g02_tb_m50_snd"] - cs["g02_tb_m50_snd"]
        d1_m100 = ns["g02_tb_m100_raw"] - cs["g02_tb_m100_raw"]
        d1_g1 = ns["g01_tb_m50_mean"] - cs["g01_tb_m50_mean"]
        d1_ta = ns["g02_ta_mean_m50"] - cs["g02_ta_mean_m50"]
        acc1 = ok1_safe and (d1_raw >= 0.0050 or d1_snd >= 0.0080) and (d1_raw >= -0.0030) and (d1_snd >= -0.0030) and (d1_g1 >= -0.0050) and (d1_ta >= -0.0100) and (d1_m100 >= -0.0050)
        v1 = f"{'ACCEPT' if acc1 else 'REJECT'} (dRAW={d1_raw:+.4f} dSND={d1_snd:+.4f} dM100={d1_m100:+.4f} dG1={d1_g1:+.4f} dTA={d1_ta:+.4f} safe={errs1})"
        _print_stage("S3b-1", sc1, w1, v1)
        stages_out["S3b-1"] = {"cfg": asdict(cfg1), "wall_s": w1, "verdict": v1, "accepted": acc1, **sc1}
        stage_events["S3b-1"] = ev1
        decisions.append({"stage": "S3b-1", "accepted": acc1, "verdict": v1})
        if acc1:
            cur_cfg, cur_sc, cur_name = cfg1, sc1, "S3b-1"

        # --- Stage S3b-2 (+L912 rolled-chord lockout release) ---
        cfg2 = obs_m.S3bConfig(**{**asdict(cur_cfg), "use_s3b2_lockout": True})
        sc2, ev2, w2 = _run_stage("S3b-2", cfg2)
        ok2_safe, errs2 = _check_safety(sc2["summary"])
        cs, ns = cur_sc["summary"], sc2["summary"]
        d2_m4 = ns["g02_ta_by_tier"]["M4"]["m50"] - cs["g02_ta_by_tier"]["M4"]["m50"]
        d2_raw = ns["g02_tb_m50_raw"] - cs["g02_tb_m50_raw"]
        d2_g1 = ns["g01_tb_m50_mean"] - cs["g01_tb_m50_mean"]
        d2_a3 = ns["g01_ta_by_tier"]["A3"]["cont_m50"] - cs["g01_ta_by_tier"]["A3"]["cont_m50"]
        d2_a4 = ns["g01_ta_by_tier"]["A4"]["cont_m50"] - cs["g01_ta_by_tier"]["A4"]["cont_m50"]
        acc2 = ok2_safe and (d2_m4 >= 0.0100 or d2_raw >= 0.0020) and (d2_raw >= -0.0020) and (d2_g1 >= -0.0050) and (d2_a3 >= -0.0100) and (d2_a4 >= -0.0100)
        v2 = f"{'ACCEPT' if acc2 else 'REJECT'} (dM4={d2_m4:+.4f} dRAW={d2_raw:+.4f} dG1={d2_g1:+.4f} dA3={d2_a3:+.4f} dA4={d2_a4:+.4f} safe={errs2})"
        _print_stage("S3b-2", sc2, w2, v2)
        stages_out["S3b-2"] = {"cfg": asdict(cfg2), "wall_s": w2, "verdict": v2, "accepted": acc2, **sc2}
        stage_events["S3b-2"] = ev2
        decisions.append({"stage": "S3b-2", "accepted": acc2, "verdict": v2})
        if acc2:
            cur_cfg, cur_sc, cur_name = cfg2, sc2, "S3b-2"

        # --- Stage S3b-3a (+F-P1..F-P4, split per Entry 050 `#360`!) ---
        cfg3a = obs_m.S3bConfig(**{**asdict(cur_cfg), "use_fp1_trem_oct": True, "use_fp2_am_hall": True, "use_fp3_wallach": True, "use_fp4_order": True})
        sc3a, ev3a, w3a = _run_stage("S3b-3a", cfg3a)
        ok3a_safe, errs3a = _check_safety(sc3a["summary"])
        cs, ns = cur_sc["summary"], sc3a["summary"]
        ct, nt = cs["targets"], ns["targets"]
        n_imp = 0
        if int(nt["R0_04_rest"].split("/")[0]) < int(ct["R0_04_rest"].split("/")[0]):
            n_imp += 1
        if nt["R0_06_m50"] > ct["R0_06_m50"]:
            n_imp += 1
        if nt["A5_18_m50"] > ct["A5_18_m50"]:
            n_imp += 1
        if ns["g02_ta_by_tier"]["M5"]["m50"] > cs["g02_ta_by_tier"]["M5"]["m50"]:
            n_imp += 1
        if (nt["A4_07_m50"] + nt["A4_08_m50"]) > (ct["A4_07_m50"] + ct["A4_08_m50"]):
            n_imp += 1
        d3a_raw = ns["g02_tb_m50_raw"] - cs["g02_tb_m50_raw"]
        d3a_g1 = ns["g01_tb_m50_mean"] - cs["g01_tb_m50_mean"]
        d3a_m5 = ns["g02_ta_by_tier"]["M5"]["m50"] - cs["g02_ta_by_tier"]["M5"]["m50"]
        d3a_a3 = ns["g01_ta_by_tier"]["A3"]["cont_m50"] - cs["g01_ta_by_tier"]["A3"]["cont_m50"]
        d3a_a4 = ns["g01_ta_by_tier"]["A4"]["cont_m50"] - cs["g01_ta_by_tier"]["A4"]["cont_m50"]
        d3a_a5c = ns["g01_ta_by_tier"]["A5"]["cont_m50"] - cs["g01_ta_by_tier"]["A5"]["cont_m50"]
        acc3a = ok3a_safe and (n_imp >= 2) and (d3a_raw >= -0.0030) and (d3a_g1 >= -0.0050) and (d3a_m5 >= 0.0) and (d3a_a3 >= -0.0100) and (d3a_a4 >= -0.0100) and (d3a_a5c >= -0.0100)
        v3a = f"{'ACCEPT' if acc3a else 'REJECT'} (n_imp={n_imp}/5 dRAW={d3a_raw:+.4f} dG1={d3a_g1:+.4f} dM5={d3a_m5:+.4f} dA3={d3a_a3:+.4f} dA4={d3a_a4:+.4f} dA5c={d3a_a5c:+.4f} safe={errs3a})"
        _print_stage("S3b-3a", sc3a, w3a, v3a)
        stages_out["S3b-3a"] = {"cfg": asdict(cfg3a), "wall_s": w3a, "verdict": v3a, "accepted": acc3a, **sc3a}
        stage_events["S3b-3a"] = ev3a
        decisions.append({"stage": "S3b-3a", "accepted": acc3a, "verdict": v3a})
        if acc3a:
            cur_cfg, cur_sc, cur_name = cfg3a, sc3a, "S3b-3a"

        # --- Stage S3b-3b (+F-P5 low-register bass release assist) ---
        cfg3b = obs_m.S3bConfig(**{**asdict(cur_cfg), "use_fp5_bass_rel": True})
        sc3b, ev3b, w3b = _run_stage("S3b-3b", cfg3b)
        ok3b_safe, errs3b = _check_safety(sc3b["summary"])
        cs, ns = cur_sc["summary"], sc3b["summary"]
        c_off_map = {r["slug"]: r["off50_f1"] for r in cur_sc["g02_tb_rows"]}
        n_off_map = {r["slug"]: r["off50_f1"] for r in sc3b["g02_tb_rows"]}
        off_diffs = {sl[:6]: round(n_off_map[sl] - c_off_map[sl], 4) for sl in sorted(c_off_map)}
        worst_off_drop = min(n_off_map[sl] - c_off_map[sl] for sl in c_off_map)
        d3b_off = ns["g02_tb_off50_raw"] - cs["g02_tb_off50_raw"]
        d3b_fr = ns["g02_tb_fr100_raw"] - cs["g02_tb_fr100_raw"]
        d3b_raw = ns["g02_tb_m50_raw"] - cs["g02_tb_m50_raw"]
        d3b_g1 = ns["g01_tb_m50_mean"] - cs["g01_tb_m50_mean"]
        d3b_m5 = ns["g02_ta_by_tier"]["M5"]["m50"] - cs["g02_ta_by_tier"]["M5"]["m50"]
        d3b_a3 = ns["g01_ta_by_tier"]["A3"]["cont_m50"] - cs["g01_ta_by_tier"]["A3"]["cont_m50"]
        d3b_a4 = ns["g01_ta_by_tier"]["A4"]["cont_m50"] - cs["g01_ta_by_tier"]["A4"]["cont_m50"]
        d3b_a5c = ns["g01_ta_by_tier"]["A5"]["cont_m50"] - cs["g01_ta_by_tier"]["A5"]["cont_m50"]
        acc3b = (
            ok3b_safe and (d3b_off > 0.0) and (worst_off_drop >= -0.0250)
            and (d3b_fr >= -0.0100) and (d3b_raw >= -0.0030) and (d3b_g1 >= -0.0050)
            and (d3b_m5 >= 0.0) and (d3b_a3 >= -0.0100) and (d3b_a4 >= -0.0100) and (d3b_a5c >= -0.0100)
        )
        v3b = f"{'ACCEPT' if acc3b else 'REJECT'} (dOff={d3b_off:+.4f} worst={worst_off_drop:+.4f} {off_diffs} dFr={d3b_fr:+.4f} dRAW={d3b_raw:+.4f} dG1={d3b_g1:+.4f} safe={errs3b})"
        _print_stage("S3b-3b", sc3b, w3b, v3b)
        stages_out["S3b-3b"] = {"cfg": asdict(cfg3b), "wall_s": w3b, "verdict": v3b, "accepted": acc3b, **sc3b}
        stage_events["S3b-3b"] = ev3b
        decisions.append({"stage": "S3b-3b", "accepted": acc3b, "verdict": v3b})
        if acc3b:
            cur_cfg, cur_sc, cur_name = cfg3b, sc3b, "S3b-3b"

        # --- Stage F1: ONE 5-way integration check on untouched frozen S2b ---
        tf1_0 = time.perf_counter()
        for q in cmd_qs:
            q.put(("RUN_F1", cur_name, f1_keys))
        f1_evs_map: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        f1_diag_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
        done = 0
        while done < n_w:
            tag, _, rows = res_q.get()
            assert tag == "F1_DONE"
            for key, ve, vd in rows:
                f1_evs_map[key] = ve
                f1_diag_map[key] = vd
            done += 1
        f1_wall = round(time.perf_counter() - tf1_0, 2)
    finally:
        for q in cmd_qs:
            q.put(("STOP",))
        for p in procs:
            p.join(timeout=30)

    # Score F1 variants & verify 0.0 event-level invariance
    item_by_key = {it["key"]: it for it in items}
    max_inv_delta = 0.0
    f1_methods = ("k1", "s3b") + F1_VARIANTS
    f1_summary: Dict[str, Dict[str, Any]] = {}
    f1_per_item: Dict[str, Dict[str, Any]] = {}
    win_evs = stage_events[cur_name]

    for mn in f1_methods:
        by_slice: Dict[str, List[Dict[str, Any]]] = {"G02_TB": [], "G01_TB": [], "G02_TA_M3": [], "G01_A6B": []}
        oracle_collapses = 0
        oracle_checked = 0
        for key in f1_keys:
            it = item_by_key[key]
            gt = gt_store[key]["gt"]
            base_ev = win_evs[key]
            if mn == "k1":
                eo = [{**e, "track_id": "track_1"} for e in base_ev]
            elif mn == "s3b":
                eo = base_ev
            else:
                eo = f1_evs_map[key][mn]
                # Event-level invariance check
                if len(eo) != len(base_ev):
                    max_inv_delta = float("inf")
                else:
                    s_b = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in base_ev)
                    s_o = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in eo)
                    for a, b in zip(s_b, s_o):
                        max_inv_delta = max(max_inv_delta, abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))
                dg = f1_diag_map[key][mn]
                if "oracle_k_hat" in dg:
                    oracle_checked += 1
                    if int(dg["oracle_k_hat"]) < int(it["k_gt"]):
                        oracle_collapses += 1
            det = ev_s2.score_track_detailed(gt, eo, tol_s=0.060)
            sl_name = it["suite"] if it["suite"] in ("G02_TB", "G01_TB") else ("G02_TA_M3" if it["suite"] == "G02_TA" else "G01_A6B")
            by_slice[sl_name].append({"eid": it["eid"], **det})
        f1_per_item[mn] = by_slice
        f1_summary[mn] = {
            sl: {
                "n": len(rows),
                "track_f1": round(float(np.mean([r["track_f1"] for r in rows])), 4),
                "id_switches": int(sum(r["id_switches"] for r in rows)),
                "ari": round(float(np.mean([r["ari"] for r in rows])), 4),
                "nmi": round(float(np.mean([r["nmi"] for r in rows])), 4),
                "purity": round(float(np.mean([r["purity"] for r in rows])), 4),
                "exact_k": f"{sum(r['exact_k'] for r in rows)}/{len(rows)}",
                "mean_k_hat": round(float(np.mean([r["k_hat"] for r in rows])), 2),
                "mean_k_gt": round(float(np.mean([r["k_gt"] for r in rows])), 2),
            }
            for sl, rows in by_slice.items()
        }
        f1_summary[mn]["oracle_k_collapses"] = f"{oracle_collapses}/{oracle_checked}"

    # F1 variant selection (`D15` primary unless alt beats `G02_TB` by >= +0.015 without regressing `G01_TB`/`M3` > 0.010 or `A6b` > 0.015, 0 oracle collapse)
    d15 = f1_summary["D15"]
    best_f1 = "D15"
    best_tf1 = float(d15["G02_TB"]["track_f1"])
    for vn in F1_VARIANTS:
        if vn == "D15":
            continue
        vs = f1_summary[vn]
        col = int(vs["oracle_k_collapses"].split("/")[0])
        if (
            vs["G02_TB"]["track_f1"] >= d15["G02_TB"]["track_f1"] + 0.015
            and vs["G01_TB"]["track_f1"] >= d15["G01_TB"]["track_f1"] - 0.010
            and vs["G02_TA_M3"]["track_f1"] >= d15["G02_TA_M3"]["track_f1"] - 0.010
            and vs["G01_A6B"]["track_f1"] >= d15["G01_A6B"]["track_f1"] - 0.015
            and col == 0
            and vs["G02_TB"]["track_f1"] > best_tf1
        ):
            best_f1 = vn
            best_tf1 = float(vs["G02_TB"]["track_f1"])

    print(f"\n[F1 5-way S2b on {cur_name}] ({f1_wall}s) max_inv_delta={max_inv_delta:.3e} selected={best_f1}")
    for mn in f1_methods:
        fs = f1_summary[mn]
        print(
            f"  {mn:14s} G02_TB={fs['G02_TB']['track_f1']:.4f}(sw={fs['G02_TB']['id_switches']:3d},k={fs['G02_TB']['exact_k']}) "
            f"G01_TB={fs['G01_TB']['track_f1']:.4f}(sw={fs['G01_TB']['id_switches']:3d}) "
            f"M3={fs['G02_TA_M3']['track_f1']:.4f} A6b={fs['G01_A6B']['track_f1']:.4f} "
            f"ora_col={fs['oracle_k_collapses']}"
        )

    # Overall G02-S3 promotion gate
    ws_sum = cur_sc["summary"]
    sel_tf1 = float(f1_summary[best_f1]["G02_TB"]["track_f1"])
    ok_safe_w, errs_w = _check_safety(ws_sum)
    gate_checks = {
        "m50_raw_or_snd": bool((ws_sum["g02_tb_m50_raw"] >= 0.2798 + 0.010) or (ws_sum["g02_tb_m50_snd"] >= REF_S1B_G02_TB_M50_SND + 0.015)),
        "track_f1_ge_0250": bool(sel_tf1 >= 0.2500),
        "track_f1_ge_s2b_s1b_02594": bool(sel_tf1 >= REF_S2B_S1B_G02_TB_TRKF1),
        "off50_nonreg_01389": bool(ws_sum["g02_tb_off50_raw"] >= 0.1389),
        "fr100_nonreg_03943": bool(ws_sum["g02_tb_fr100_raw"] >= 0.3943),
        "g01_a3_nonreg": bool(ws_sum["g01_ta_by_tier"]["A3"]["cont_m50"] >= 0.6199 - 0.015),
        "g01_a4_nonreg": bool(ws_sum["g01_ta_by_tier"]["A4"]["cont_m50"] >= 0.6948 - 0.015),
        "g01_a5c_nonreg": bool(ws_sum["g01_ta_by_tier"]["A5"]["cont_m50"] >= 0.9697 - 0.015),
        "g01_tb_nonreg": bool(ws_sum["g01_tb_m50_mean"] >= s1b_ref_g01_tb - 0.010),
        "safety_green": ok_safe_w,
        "f1_event_invariance": bool(max_inv_delta == 0.0),
    }
    req_keys = [k for k in gate_checks if k != "track_f1_ge_s2b_s1b_02594"]
    overall_pass = all(gate_checks[k] for k in req_keys)
    overall_verdict = "PASS" if overall_pass else "PARTIAL / TRADE"

    sha_post = {k: sha256_file(v) for k, v in tracked_files.items()}
    sha_ok = all(sha_pre[k] == sha_post[k] for k in tracked_files)
    free_gb = round(shutil.disk_usage("C:\\").free / 1e9, 3)

    out_obj = {
        "schema": "g02_s3b_eval_results_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observer_path": str(args.observer),
        "observer_sha256": obs_sha,
        "blind_v2_queries_touched": 0,
        "enrollment_files_touched": 0,
        "workers": n_w,
        "init_wall_s": init_wall,
        "f1_wall_s": f1_wall,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "free_disk_gb": free_gb,
        "sha_pre": sha_pre,
        "sha_post": sha_post,
        "sha_pre_eq_post": sha_ok,
        "references": {
            "B1_g02_tb_m50_raw": float(b1_res["tier_b_summary"]["m50_f1_mean"]),
            "B1_g02_tb_off50_raw": float(b1_res["tier_b_summary"]["off50_f1_mean"]),
            "B1_g01_tb_m50": REF_B1_G01_TB_M50,
            "S1b_g02_tb_m50_raw": s1b_ref_m50,
            "S1b_g02_tb_m50_snd": REF_S1B_G02_TB_M50_SND,
            "S1b_g02_tb_off50_raw": float(s1b_res["tier_b_summary"]["off50_f1_mean"]),
            "S1b_g02_tb_fr100_raw": s1b_ref_fr100,
            "S1b_g01_tb_m50": s1b_ref_g01_tb,
            "S2b_S1b_g02_tb_trkf1": REF_S2B_S1B_G02_TB_TRKF1,
        },
        "decisions": decisions,
        "winner_stage": cur_name,
        "winner_cfg": asdict(cur_cfg),
        "winner_f1_variant": best_f1,
        "f1_max_inv_delta": max_inv_delta,
        "overall_gate_checks": gate_checks,
        "overall_safety_errs": errs_w,
        "overall_verdict": overall_verdict,
        "f1_summary": f1_summary,
        "f1_per_item": f1_per_item,
        "stages": stages_out,
    }
    nonfin = _check_nonfinite(out_obj)
    out_obj["nonfinite_count"] = nonfin

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "g02_s3b_eval_results.json"
    out_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    if args.save_winner_events:
        ev_out = {
            "stage": cur_name,
            "cfg": asdict(cur_cfg),
            "events": stage_events[cur_name],
        }
        (args.out_dir / "g02_s3b_winner_events.json").write_text(json.dumps(ev_out), encoding="utf-8")

    print(f"\n[eval_g02_s3b] WINNER={cur_name} F1={best_f1} ({sel_tf1:.4f} vs S2b+S1b {REF_S2B_S1B_G02_TB_TRKF1:.4f}) VERDICT={overall_verdict}")
    print(f"  gate_checks={gate_checks}")
    print(f"  ref_compare: B1 G01_TB={REF_B1_G01_TB_M50:.4f}, S1b G01_TB={s1b_ref_g01_tb:.4f}, win G01_TB={ws_sum['g01_tb_m50_mean']:.4f}")
    print(f"  sha_pre==post={sha_ok} ({len(tracked_files)}/{len(tracked_files)}) nonfinite={nonfin} wall={out_obj['wall_s']}s free_disk={free_gb}GB")
    print(f"  out_json={out_json} ({out_json.stat().st_size} B, sha={sha256_file(out_json)})")
    return 0 if (sha_ok and nonfin == 0) else 2


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
