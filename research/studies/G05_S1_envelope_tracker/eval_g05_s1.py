#!/usr/bin/env python3
"""`G05-S1` Dual-Regime Envelope Tracker Evaluator (`R71-Branch-G`, `dev` ONLY, CPU-Only).

Implements `G05_S1_PROTOCOL.md v1.1` (`f3d525dc...`) and Director Entry 075 (`#621`, `D-E075-1..6`):
- Strictly `dev` ONLY (`0` `blind_v5` queries, `0` retired blind reads `G01..G04`, `0` bank reads).
- `--out-dir` restricted strictly inside `studies/G05_S1_envelope_tracker/` rejecting `blind`/private tokens.
- Reuses `benchmarks/G05/eval_g05_dev.py` (`78290505...`) scoring, catalog, and full `FORBIDDEN_DEV`
  audit hook (installed strictly inside `main()` / `run_selftest()` / `_worker_fn()`; `AST top_expr == []`).
- Verifies `44+` `PRE == POST` SHA-256 hashes (`38` `eval_g05_dev` entries + `eval_g05_s1.py` +
  `g05_s1_observer.py` + `3` Phase 0b baseline files + `G05_S1_PROTOCOL.md`, plus `2` `G04` shield
  manifests when `include_shield=True`). Strict `parse_constant` JSON; `allow_pickle=False` `.npz`.
- Fail-closed `tier_{a,b}_g05_blind_seal_receipt.json` checks (`default=-1`, `== 0`, `permanently_retired is False`).
- Full `42`-mix cross-suite `dev` shield (`365` items) ON by default.
- Tier 1 `dev`-only bit-identical `T1.1` (`fe`/`fe10` shared read-only `writeable=False`, per-song in memory)
  and `T1.5` (`proxy_cache`, per-song in memory, never across songs or persisted to disk; exports
  top-level `n_proxy_cache_hits_by_arm` for all `8/8` arms).
- Skips slow oracle re-extraction by loading verified `Phase 0b` `F3_SKIRT` oracle results & `mr_sk` `.npz`.
- Checks bit-identical `s1_0_b3_parity` against saved `Phase 0b` `B3` events (`77` `G05 TB+TA`) & metrics.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

PINNED_EXTRA_SHAS: Dict[str, str] = {
    "eval_g05_dev": "78290505efb87551ed37f9c0862bb1df414b1c689a238d25469c6b8507a1d62f",
    "g05_seal_a": "ed1ddc58e891fb51b85c2e0f5aabece768036c3e7e869b7919dbe903d1119052",
    "g05_seal_b": "a792e522dd80ba4bb87183653a1a03e40e109c4d1a9471ef2f9588db1c7c2cad",
    "p0b_results": "053254535e341c15f33b5894d00ed97dc34d64d035f2a0ab5b95fd9ae0613ee1",
    "p0b_events": "1ab1bbcbb3cb3d8eea3b9e273f3a13edb2f8bc4704b0360c5be874fc00e7139c",
    "p0b_oracle_npz": "071c8a4b6ee4b3ca4a3577ca2307af8e1b0eaad299b88218f8a0579ca417d328",
    "G05_S1_PROTOCOL": "f3d525dcec9786cb5ed3caa92b22a12219dd9c92d2a1ec1953f9ab2efd66219a",
}

DEFAULT_ARM_ORDER: Tuple[str, ...] = (
    "s1_0_b3_parity",
    "s1_a1a_innov",
    "s1_a1b_tail_veto",
    "s1_a2a_h1_backtrack",
    "s1_a2b_fe10_flp",
    "s1_a3_vib_bridge",
    "s1_a1b_a3",
    "s1_all",
)

ARM_SPECS: Dict[str, Dict[str, bool]] = {
    "s1_0_b3_parity": {},
    "s1_a1a_innov": {"use_a1a_innov": True},
    "s1_a1b_tail_veto": {"use_a1b_tail_veto": True},
    "s1_a2a_h1_backtrack": {"use_a2a_h1_bt": True},
    "s1_a2b_fe10_flp": {"use_a2b_fe10_flp": True},
    "s1_a3_vib_bridge": {"use_a3_vib_bridge": True},
    "s1_a1b_a3": {"use_a1b_tail_veto": True, "use_a3_vib_bridge": True},
    "s1_all": {"use_a1a_innov": True, "use_a1b_tail_veto": True, "use_a2a_h1_bt": True, "use_a3_vib_bridge": True},
    # Pre-registered pure-subset combinations for optional S1b (not run by default in S1a):
    "s1b_a1b_a2a_a3": {"use_a1b_tail_veto": True, "use_a2a_h1_bt": True, "use_a3_vib_bridge": True},
    "s1b_a1b_a2b_a3": {"use_a1b_tail_veto": True, "use_a2b_fe10_flp": True, "use_a3_vib_bridge": True},
    "s1b_all_a2b": {"use_a1a_innov": True, "use_a1b_tail_veto": True, "use_a2b_fe10_flp": True, "use_a3_vib_bridge": True},
    "s1b_a1a_a1b_a3": {"use_a1a_innov": True, "use_a1b_tail_veto": True, "use_a3_vib_bridge": True},
    "s1b_a1b_a2a": {"use_a1b_tail_veto": True, "use_a2a_h1_bt": True},
    "s1b_a2a_a3": {"use_a2a_h1_bt": True, "use_a3_vib_bridge": True},
    "s1b_a1a_a1b": {"use_a1a_innov": True, "use_a1b_tail_veto": True},
}

S1_INT_DIAG_KEYS: Tuple[str, ...] = (
    "n_a1a_innov_admit",
    "n_a1a_tail_blocked",
    "n_a1b_tail_veto_rs",
    "n_a1b_tail_veto_post",
    "n_a2a_bt",
    "n_a2a_bt_low",
    "n_a2a_bt_mid_short",
    "n_a2b_flp",
    "n_a2b_rej_rt",
    "n_a3_vib_merges",
    "n_s50_snaps",
    "n_r4_s7b_admit",
)

WATCHED_TA_PREFIXES: Tuple[str, ...] = (
    "M3_05", "M4_03", "M5_03", "M5_04", "M6_07", "M6_08",
    "M7_05", "M7_06", "M7_08", "M7_10",
    "M8_01", "M8_02", "M8_03", "M8_04", "M8_05", "M8_06", "M8_07", "M8_08", "M8_09",
    "R0_06",
)


def _load_mod(name: str, p: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _reject_json_const(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def load_json_strict(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_const)


def _validate_out_dir(out_dir: Path, study_dir: Path) -> Path:
    out_res = out_dir.resolve()
    st_res = study_dir.resolve()
    if st_res not in out_res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {st_res}, got {out_res}")
    full_low = str(out_res).replace("\\", "/").lower()
    rel_low = str(out_res.relative_to(st_res)).replace("\\", "/").lower()
    priv_tok = "custodian_" + "private"
    if ("blind" in full_low) or (priv_tok in full_low):
        raise ValueError(f"--out-dir cannot contain blind or private tokens: {out_res}")
    for bad in ("blind", priv_tok, "seal", "secret", "vault", "private"):
        if bad in rel_low:
            raise ValueError(f"--out-dir relative path cannot contain forbidden token {bad!r}: {rel_low}")
    return out_res


def _assert_seal_unopened(seal_path: Path) -> None:
    assert seal_path.is_file(), f"Missing required public seal receipt: {seal_path}"
    rc = load_json_strict(seal_path)
    qo = int(rc.get("blind_v5_queries_opened", rc.get("queries_opened", -1)))
    assert qo == 0, f"{seal_path.name}: queries_opened={qo} != 0 (fail-closed)!"
    assert rc.get("permanently_retired") is False, f"{seal_path.name}: permanently_retired != False!"


def _freeze_arrays_inplace(obj: Any) -> int:
    """Recursively set `writeable=False` on all NumPy arrays inside `obj` (`T1.1` guard)."""
    cnt = 0
    if isinstance(obj, np.ndarray):
        obj.flags.writeable = False
        return 1
    if isinstance(obj, dict):
        for v in obj.values():
            cnt += _freeze_arrays_inplace(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            cnt += _freeze_arrays_inplace(v)
    return cnt


def _summarize_floats(vals: Sequence[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "min": None, "p50": None, "p90": None, "max": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": round(float(np.min(a)), 6),
        "p50": round(float(np.percentile(a, 50.0)), 6),
        "p90": round(float(np.percentile(a, 90.0)), 6),
        "max": round(float(np.max(a)), 6),
    }


def _worker_fn(
    wid: int,
    ev_g05_path: str,
    s1_obs_path: str,
    cal_pack: Dict[str, Any],
    arm_ids: Sequence[str],
    use_proxy_cache: bool,
    work_q: Any,
    out_q: Any,
) -> None:
    try:
        ev_g05 = _load_mod("eval_g05_dev_s1w", Path(ev_g05_path))
        ev_g05.install_audit_guard(f"G05_S1_W{wid}", allow_public_receipts=False)
        assert __debug__, "Worker MUST NOT run with -O!"
        t_init = time.perf_counter()

        obs_s1 = _load_mod("g05_s1_obs_s1w", Path(s1_obs_path))
        par = obs_s1.load_parents(verify_sha=True)
        s3b_win, g4_core, s2_skirt, s3_b3 = obs_s1.make_b3_base_cfgs(par)
        s1_cfgs = {aid: obs_s1.G05S1Config(**ARM_SPECS[aid]) for aid in arm_ids}
        for aid, sc in s1_cfgs.items():
            obs_s1.validate_quintuple_caller_guard(s3b_win, g4_core, s2_skirt, s3_b3, sc, par, require_b3_exact=True)

        b1, s1b, s3a, s3b, g04_s2 = par["b1"], par["s1b"], par["s3a"], par["s3b"], par["g04_s2"]
        bank48 = s3a.MultiResParsevalBankS3(sr=48000)
        bank441 = s3a.MultiResParsevalBankS3(sr=44100)
        cal48, cal441 = cal_pack["cal48_g4"], cal_pack["cal441_g4"]
        n_b = int(b1.N_B)
        cl_par = {k: par[k] for k in par if k != "g04_s3"}

        init_s = round(time.perf_counter() - t_init, 2)
        t_work = time.perf_counter()
        n_done = 0

        while True:
            it = work_q.get()
            if it is None:
                break
            key = str(it["key"])
            ap = Path(it["audio_abs"])
            sr = int(it["sr"])
            scale = float(it["scale"])
            if ap.suffix.lower() == ".npy":
                w_raw = np.load(ap, allow_pickle=False).astype(np.float64, copy=False)
                wav = (np.stack([w_raw, w_raw], axis=1) if w_raw.ndim == 1 else w_raw[:, :2]) * scale
            else:
                w_raw, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
                assert int(sr_in) == sr
                wav = (np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]) * scale

            bank, cal = (bank48, cal48) if sr == 48000 else (bank441, cal441)
            # T1.1: per-song in-memory front-end sharing with writeable=False guard
            fe = s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
            fe10 = s3b.extract_10ms_stereo_front_end(bank, wav, b1._bloch6_from_z, n_b, hop_s=0.010)
            _freeze_arrays_inplace(fe)
            _freeze_arrays_inplace(fe10)

            # T1.5: per-song in-memory proxy cache (all G05-S1 arms share identical B3 solver signature)
            pcache: Optional[Dict[bytes, Any]] = {} if use_proxy_cache else None
            rec: Dict[str, Any] = {"events": {}, "diag": {}, "wall_s": {}, "f1_inv_delta": 0.0}
            need_cluster = not str(it["suite"]).endswith("_SW")

            for aid in arm_ids:
                t0 = time.perf_counter()
                ev, _, dg = obs_s1.run_g05s1_track(
                    wav, bank, cal,
                    s2_cfg=s2_skirt, s3b_cfg=s3b_win, g4_cfg=g4_core, s3_cfg=s3_b3, s1_cfg=s1_cfgs[aid],
                    parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
                    proxy_cache=pcache, require_b3_exact=True,
                )
                if not use_proxy_cache:
                    assert int(dg["proxy"].get("n_proxy_cache_hits", 0)) == 0, f"Unexpected cache hit on {aid} {key}!"
                if need_cluster:
                    cl, inv = g04_s2.cluster_events_s2b(wav, ev, bank, cal, cl_par, fe=fe, variants=("D15",))
                    rec["events"][aid] = ev_g05._strip_events(cl["D15"])
                    rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                else:
                    rec["events"][aid] = ev_g05._strip_events(ev)
                tr_d = dg.get("tracker", {})
                pr_d = dg.get("proxy", {})
                rec["diag"][aid] = {
                    "proxy": {k: int(v) for k, v in pr_d.items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)},
                    "tracker": {
                        **{k: int(tr_d.get(k, 0)) for k in S1_INT_DIAG_KEYS},
                        "a1b_max_chain_cnt": int(tr_d.get("a1b_max_chain_cnt", 0)),
                        "a1b_max_chain_span_s": float(tr_d.get("a1b_max_chain_span_s", 0.0)),
                    },
                    "a3_lists": {
                        "pol_cd": [float(x) for x in tr_d.get("a3_merge_pol_cd", [])],
                        "ild_diff": [float(x) for x in tr_d.get("a3_merge_ild_diff", [])],
                        "gap_ms": [float(x) for x in tr_d.get("a3_merge_gap_ms", [])],
                    },
                    "causality": str(dg.get("causality", "")),
                }
                rec["wall_s"][aid] = round(time.perf_counter() - t0, 2)

            assert rec["f1_inv_delta"] == 0.0, f"F1 invariance violation on {key}: {rec['f1_inv_delta']}"
            del pcache, fe, fe10, wav
            n_done += 1
            out_q.put(("ITEM", wid, key, rec))
            if it["is_long"]:
                print(f"  [W{wid:02d}] #{n_done} {key} arms={len(arm_ids)} wall={rec['wall_s']}", flush=True)
        out_q.put(("DONE", wid, init_s, round(time.perf_counter() - t_work, 2)))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _check_parity_vs_phase0b(
    raw_res: Dict[str, Dict[str, Any]],
    arm_s10: Dict[str, Any],
    p0b_res: Dict[str, Any],
    p0b_evs: Dict[str, Any],
    has_sweep: bool,
) -> Dict[str, Any]:
    b3_id = "arm5_g04_s3b_b2_b1_d15"
    b3_arm = p0b_res["arms"][b3_id]
    n_keys_checked = 0
    n_event_diffs = 0
    max_abs_dt = 0.0
    diff_samples: List[Dict[str, Any]] = []
    for k in sorted(p0b_evs):
        if not k.startswith(("G05_TB::", "G05_TA::")):
            continue
        if k not in raw_res or "s1_0_b3_parity" not in raw_res[k]["events"]:
            n_event_diffs += 1
            diff_samples.append({"key": k, "reason": "missing"})
            continue
        n_keys_checked += 1
        ref_e = p0b_evs[k][b3_id]
        got_e = raw_res[k]["events"]["s1_0_b3_parity"]
        if len(ref_e) != len(got_e):
            n_event_diffs += 1
            if len(diff_samples) < 10:
                diff_samples.append({"key": k, "len_ref": len(ref_e), "len_got": len(got_e)})
            continue
        for er, eg in zip(ref_e, got_e):
            dt = max(abs(float(er["onset_s"]) - float(eg["onset_s"])), abs(float(er["offset_s"]) - float(eg["offset_s"])))
            if int(er["pitch_midi"]) != int(eg["pitch_midi"]) or str(er["track_id"]) != str(eg["track_id"]) or dt > 0.0:
                n_event_diffs += 1
                max_abs_dt = max(max_abs_dt, dt)
                if len(diff_samples) < 10:
                    diff_samples.append({"key": k, "ref": er, "got": eg})
                break

    metric_diffs: Dict[str, Any] = {}
    max_m_diff = 0.0
    ref_sl = b3_arm["g05_tb_slices"]["all_12"]
    got_sl = arm_s10["g05_tb_slices"]["all_12"]
    for mk, rv in ref_sl.items():
        gv = got_sl.get(mk)
        if isinstance(rv, (int, float)) and not isinstance(rv, bool) and isinstance(gv, (int, float)):
            d = abs(float(rv) - float(gv))
            if d > 0.0:
                metric_diffs[f"all_12.{mk}"] = {"ref": rv, "got": gv, "diff": d}
                max_m_diff = max(max_m_diff, d)
        elif rv != gv:
            metric_diffs[f"all_12.{mk}"] = {"ref": rv, "got": gv}
    if float(b3_arm["g05_ta_macro_9"]) != float(arm_s10["g05_ta_macro_9"]):
        d = abs(float(b3_arm["g05_ta_macro_9"]) - float(arm_s10["g05_ta_macro_9"]))
        metric_diffs["g05_ta_macro_9"] = {"ref": b3_arm["g05_ta_macro_9"], "got": arm_s10["g05_ta_macro_9"], "diff": d}
        max_m_diff = max(max_m_diff, d)
    if has_sweep:
        if b3_arm["reverb_sweep"].get("rest_fp") != arm_s10["reverb_sweep"].get("rest_fp"):
            metric_diffs["sweep.rest_fp"] = {"ref": b3_arm["reverb_sweep"].get("rest_fp"), "got": arm_s10["reverb_sweep"].get("rest_fp")}
        if b3_arm["reverb_sweep"].get("failing_items") != arm_s10["reverb_sweep"].get("failing_items"):
            metric_diffs["sweep.failing_items"] = "mismatch"
    if b3_arm["g05_ta_rest"] != arm_s10["g05_ta_rest"]:
        metric_diffs["g05_ta_rest"] = "mismatch"

    ok = (n_keys_checked == 77) and (n_event_diffs == 0) and (max_abs_dt == 0.0) and (not metric_diffs)
    return {
        "ok": ok,
        "n_keys_checked": n_keys_checked,
        "n_event_diffs": n_event_diffs,
        "max_abs_dt": max_abs_dt,
        "max_metric_diff": max_m_diff,
        "metric_diffs": metric_diffs,
        "diff_samples": diff_samples,
    }


def _compute_shield_rest_by_suite(
    arm_id: str,
    raw_res: Dict[str, Dict[str, Any]],
    items: Sequence[Dict[str, Any]],
    meta_store: Dict[str, Any],
    ev_g04: Any,
    e2g: Any,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for suite in ("G04_TA", "G03_TA", "G02_TA"):
        rows: List[Dict[str, Any]] = []
        for it in items:
            if it["suite"] != suite or arm_id not in raw_res[it["key"]]["events"]:
                continue
            key = it["key"]
            ev = raw_res[key]["events"][arm_id]
            g100 = e2g(ev, float(it["dur_s"]))
            rfp, rtot = ev_g04._count_rest(g100, meta_store[key].get("rest", []))
            rec = meta_store[key].get("rec", {})
            rows.append({
                "excerpt_id": it["eid"],
                "rest_fp": rfp,
                "rest_tot": rtot,
                "rest_class": rec.get("rest_class"),
                "rest_twin_group": rec.get("rest_twin_group"),
            })
        if rows:
            rd = ev_g04._summarize_rest_decoupled(rows)
            out[suite.lower()] = {
                "dedicated_trap_fp": int(rd["dedicated_trap_fp"]),
                "dedicated_trap_tot": int(rd["dedicated_trap_tot"]),
                "mixed_reverb_raw_fp": int(rd["mixed_reverb_raw_fp"]),
                "mixed_reverb_raw_tot": int(rd["mixed_reverb_raw_tot"]),
                "total_raw_fp": int(rd["total_raw_fp"]),
                "total_raw_tot": int(rd["total_raw_tot"]),
                "nonzero_items": {k: v for k, v in rd["per_item"].items() if v["fp"] > 0},
            }
    # G01_TA A5 _rest
    g1_fp = g1_tot = 0
    g1_nz: Dict[str, Any] = {}
    has_g1 = False
    for it in items:
        if it["suite"] != "G01_TA" or arm_id not in raw_res[it["key"]]["events"]:
            continue
        has_g1 = True
        eid = it["eid"]
        if eid.endswith("_rest"):
            g100 = e2g(raw_res[it["key"]]["events"][arm_id], float(it["dur_s"]))
            sl = g100[14:]
            rt = int(len(sl))
            rf = int(np.sum(np.any(sl > 0.0, axis=1)))
            g1_tot += rt
            g1_fp += rf
            if rf > 0:
                g1_nz[eid] = {"fp": rf, "tot": rt}
    if has_g1:
        out["g01_ta"] = {"dedicated_trap_fp": g1_fp, "dedicated_trap_tot": g1_tot, "nonzero_items": g1_nz}
    return out


def _aggregate_s1_diag(arm_id: str, raw_res: Dict[str, Dict[str, Any]], items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sums_g05 = {k: 0 for k in S1_INT_DIAG_KEYS}
    sums_all = {k: 0 for k in S1_INT_DIAG_KEYS}
    max_cc_g05 = 0; max_cs_g05 = 0.0
    max_cc_all = 0; max_cs_all = 0.0
    a1b_chains: List[Dict[str, Any]] = []
    a3_cd_g05: List[float] = []; a3_ild_g05: List[float] = []; a3_gap_g05: List[float] = []
    a3_cd_all: List[float] = []; a3_ild_all: List[float] = []; a3_gap_all: List[float] = []
    a3_wide: List[Dict[str, Any]] = []
    causality = ""
    proxy_hits_all = 0
    proxy_misses_all = 0

    for it in items:
        key = it["key"]
        dg = raw_res[key]["diag"].get(arm_id, {})
        if not dg:
            continue
        is_g05 = str(it["suite"]).startswith("G05_")
        tr = dg.get("tracker", {})
        pr = dg.get("proxy", {})
        causality = dg.get("causality", causality)
        proxy_hits_all += int(pr.get("n_proxy_cache_hits", 0))
        proxy_misses_all += int(pr.get("n_proxy_cache_misses", 0))
        for k in S1_INT_DIAG_KEYS:
            v = int(tr.get(k, 0))
            sums_all[k] += v
            if is_g05:
                sums_g05[k] += v
        cc = int(tr.get("a1b_max_chain_cnt", 0))
        cs = float(tr.get("a1b_max_chain_span_s", 0.0))
        if cc > 0:
            a1b_chains.append({"key": key, "chain_cnt": cc, "chain_span_s": round(cs, 4)})
        if cc > max_cc_all:
            max_cc_all = cc
        if cs > max_cs_all:
            max_cs_all = cs
        if is_g05:
            if cc > max_cc_g05:
                max_cc_g05 = cc
            if cs > max_cs_g05:
                max_cs_g05 = cs
        al = dg.get("a3_lists", {})
        cds = al.get("pol_cd", [])
        ilds = al.get("ild_diff", [])
        gaps = al.get("gap_ms", [])
        a3_cd_all.extend(cds); a3_ild_all.extend(ilds); a3_gap_all.extend(gaps)
        if is_g05:
            a3_cd_g05.extend(cds); a3_ild_g05.extend(ilds); a3_gap_g05.extend(gaps)
        for cdv, ildv, gmv in zip(cds, ilds, gaps):
            a3_wide.append({"key": key, "pol_cd": round(cdv, 6), "ild_diff": round(ildv, 6), "gap_ms": round(gmv, 2)})

    a1b_chains.sort(key=lambda d: (-d["chain_cnt"], -d["chain_span_s"], d["key"]))
    a3_wide.sort(key=lambda d: (-d["ild_diff"], -d["pol_cd"], d["key"]))
    return {
        "causality": causality,
        "proxy_hits_all_items": proxy_hits_all,
        "proxy_misses_all_items": proxy_misses_all,
        "counts_g05": sums_g05,
        "counts_all_items": sums_all,
        "a1b_max_chain_cnt_g05": max_cc_g05,
        "a1b_max_chain_span_s_g05": round(max_cs_g05, 4),
        "a1b_max_chain_cnt_all": max_cc_all,
        "a1b_max_chain_span_s_all": round(max_cs_all, 4),
        "a1b_n_items_chain_ge2": int(sum(1 for d in a1b_chains if d["chain_cnt"] >= 2)),
        "a1b_n_items_span_gt_1p5s": int(sum(1 for d in a1b_chains if d["chain_span_s"] > 1.5)),
        "a1b_top5_chains": a1b_chains[:5],
        "a3_merges_g05": {
            "pol_cd": _summarize_floats(a3_cd_g05),
            "ild_diff": _summarize_floats(a3_ild_g05),
            "gap_ms": _summarize_floats(a3_gap_g05),
            "n_cd_ge_03": int(sum(1 for x in a3_cd_g05 if x >= 0.30)),
            "n_ild_ge_05": int(sum(1 for x in a3_ild_g05 if x >= 0.50)),
        },
        "a3_merges_all": {
            "pol_cd": _summarize_floats(a3_cd_all),
            "ild_diff": _summarize_floats(a3_ild_all),
            "gap_ms": _summarize_floats(a3_gap_all),
            "n_cd_ge_03": int(sum(1 for x in a3_cd_all if x >= 0.30)),
            "n_ild_ge_05": int(sum(1 for x in a3_ild_all if x >= 0.50)),
        },
        "a3_top5_widest_ild": a3_wide[:5],
    }


def _evaluate_safety_gates(
    arm: Dict[str, Any],
    ref_arm: Optional[Dict[str, Any]],
    tot_ov_all: int,
    tot_nonpos_all: int,
    f1_inv_delta: float,
    include_shield: bool,
    include_sweep: bool,
) -> Dict[str, Any]:
    g: Dict[str, bool] = {}
    rest = arm["g05_ta_rest"]
    g["g05_ded_rest_0"] = (int(rest["dedicated_trap_fp"]) == 0)
    g["g05_mix_rest_0"] = (int(rest["mixed_reverb_dedup_fp"]) == 0)
    if include_sweep:
        g["g05_sweep_le_7"] = (int(arm["reverb_sweep"]["rest_fp"]) <= 7)
    ta_by_pref = {"_".join(r["excerpt_id"].split("_")[:2]): r for r in arm["g05_ta_all_rows"]}
    g["m7_06_tp_ge_5"] = (int(ta_by_pref["M7_06"]["extra"]["m50_tp"]) >= 5)
    g["m7_06_tp_eq_6_target"] = (int(ta_by_pref["M7_06"]["extra"]["m50_tp"]) == 6)
    g["r0_06_max_trem_le_3"] = (int(arm["r0_06_multishift"]["max_trem_ev"]) <= 3)
    for mp in ("M6_07", "M6_08", "M7_08"):
        ex = ta_by_pref[mp]["extra"]
        g[f"{mp.lower()}_oct_0"] = (int(ex.get("oct_halluc_ev", ex.get("n_oct_fp", 0))) == 0)
    g["m8_09_upper_rec_1"] = (float(ta_by_pref["M8_09"]["extra"]["upper_oct_rec"]) == 1.0)
    g["m3_05_khat_1"] = (int(ta_by_pref["M3_05"]["k_hat"]) == 1)
    g["same_pitch_overlaps_0"] = (tot_ov_all == 0)
    g["nonpos_dur_0"] = (tot_nonpos_all == 0)
    g["r0_scale_inv_g05"] = bool(arm["r0_scale_inv_g05"].get("events_identical", False))
    g["f1_inv_delta_0"] = (float(f1_inv_delta) == 0.0)

    shield_deltas: Dict[str, Optional[float]] = {}
    new_shield_ded: Dict[str, int] = {}
    if include_shield and ref_arm is not None:
        sh = arm["shield"]; rsh = ref_arm["shield"]
        for sk, path in (
            ("g04_tb", ("g04_tb", "all_8", "m50_snd")),
            ("g03_tb", ("g03_tb", "all_12", "m50_snd")),
            ("g02_tb", ("g02_tb", "m50_snd")),
            ("g01_tb", ("g01_tb", "m50")),
        ):
            def _dig(d: Any, ks: Tuple[str, ...]) -> Optional[float]:
                cur = d
                for kk in ks:
                    if not isinstance(cur, dict) or kk not in cur:
                        return None
                    cur = cur[kk]
                return float(cur)
            va = _dig(sh, path); vr = _dig(rsh, path)
            if va is not None and vr is not None:
                dl = round(va - vr, 4)
                shield_deltas[sk] = dl
                g[f"shield_{sk}_nonreg"] = (dl >= -0.0050 - 1e-12)
        sr_a = arm.get("shield_rest_by_suite", {})
        sr_r = ref_arm.get("shield_rest_by_suite", {})
        for sk in ("g04_ta", "g03_ta", "g02_ta", "g01_ta"):
            if sk in sr_a and sk in sr_r:
                diff_d = int(sr_a[sk]["dedicated_trap_fp"]) - int(sr_r[sk]["dedicated_trap_fp"])
                new_shield_ded[sk] = diff_d
                g[f"shield_{sk}_no_new_ded_rest"] = (diff_d <= 0)

    # Hard gates exclude the soft `m7_06_tp_eq_6_target` tag (M7_06 >= 5 is the hard gate; 6/6 is target)
    hard_keys = [k for k in g if k != "m7_06_tp_eq_6_target"]
    return {
        "hard_pass": all(g[k] for k in hard_keys),
        "n_hard_pass": int(sum(1 for k in hard_keys if g[k])),
        "n_hard_total": len(hard_keys),
        "failed_hard": [k for k in hard_keys if not g[k]],
        "gates": g,
        "shield_tb_deltas_vs_b3": shield_deltas,
        "shield_new_ded_rest_vs_b3": new_shield_ded,
    }


def _build_all_tracked_paths(br: Path, ev_g05: Any, self_p: Path, s1_obs_p: Path, include_g05_manifests: bool = True) -> Dict[str, Path]:
    ev_g05_p = br / "benchmarks/G05/eval_g05_dev.py"
    tracked = dict(ev_g05._tracked_paths(br, ev_g05_p))
    tracked["g05_seal_a"] = br / "benchmarks/G05/tier_a_g05_blind_seal_receipt.json"
    tracked["g05_seal_b"] = br / "benchmarks/G05/tier_b_g05_blind_seal_receipt.json"
    tracked["g05_s1_observer"] = s1_obs_p
    tracked["eval_g05_s1"] = self_p
    tracked["p0b_results"] = br / "benchmarks/G05/phase0b_baseline/g05_dev_baseline_results.json"
    tracked["p0b_events"] = br / "benchmarks/G05/phase0b_baseline/g05_dev_baseline_events.json"
    tracked["p0b_oracle_npz"] = br / "benchmarks/G05/phase0b_baseline/g05_dev_oracle_scores.npz"
    tracked["G05_S1_PROTOCOL"] = br / "studies/G05_S1_envelope_tracker/G05_S1_PROTOCOL.md"
    if include_g05_manifests:
        tracked["g05_tb_dev_manifest"] = br / "benchmarks/G05/tier_b_dev/manifest.json"
        tracked["g05_ta_dev_manifest"] = br / "benchmarks/G05/tier_a_dev/manifest.json"
        tracked["g05_sweep_manifest"] = br / "benchmarks/G05/tier_a_dev_reverb_sweep/manifest.json"
    return tracked


def run_selftest(br: Path, self_p: Path) -> int:
    assert __debug__, "Selftest MUST NOT run with -O!"
    t0 = time.perf_counter()
    results: List[Tuple[int, str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        idx = len(results) + 1
        results.append((idx, name, bool(ok), detail))
        print(f"  [{idx:02d}] {'PASS' if ok else 'FAIL'} {name}" + (f" ({detail})" if detail else ""), flush=True)

    raw_src = self_p.read_text(encoding="utf-8")
    tree = ast.parse(raw_src)
    top_e = [
        n.lineno for i, n in enumerate(tree.body)
        if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    chk("ast_top_expr_empty", top_e == [], f"top={top_e}")

    priv_lit = "custodian_" + "private"
    bad_pk = [
        n.lineno for n in ast.walk(tree)
        if isinstance(n, ast.keyword) and n.arg == "allow_pickle"
        and not (isinstance(n.value, ast.Constant) and n.value.value is False)
    ]
    chk("no_priv_literal_and_pickle_false", (priv_lit not in raw_src) and (bad_pk == []), f"bad_pk={bad_pk}")
    chk("lf_only_cr0", b"\r" not in self_p.read_bytes(), "cr=0")

    # --out-dir guard
    st_dir = br / "studies/G05_S1_envelope_tracker"
    od_ok = True
    try:
        _validate_out_dir(st_dir / "dev_run_s1a", st_dir)
    except ValueError:
        od_ok = False
    for bad_od in (br / "benchmarks/G05/tmp", st_dir, st_dir / "blind_run", st_dir / f"x_{priv_lit}", st_dir / "seal_test"):
        try:
            _validate_out_dir(bad_od, st_dir)
            od_ok = False
        except ValueError:
            pass
    chk("out_dir_guard", od_ok, "valid accepted, 5 invalid rejected")

    # strict parse_constant
    pc_ok = True
    for bad_j in ("NaN", "Infinity", "-Infinity"):
        try:
            json.loads(bad_j, parse_constant=_reject_json_const)
            pc_ok = False
        except ValueError:
            pass
    chk("json_strict_parse_constant", pc_ok, "rejects NaN/Inf")

    ev_g05 = _load_mod("eval_g05_dev_s1st", br / "benchmarks/G05/eval_g05_dev.py")
    ev_g05.install_audit_guard("G05_S1_SELFTEST", allow_public_receipts=True)

    # All 44 base SHAs
    s1_obs_p = st_dir / "g05_s1_observer.py"
    tracked = _build_all_tracked_paths(br, ev_g05, self_p, s1_obs_p, include_g05_manifests=True)
    all_exp = {**ev_g05.EXPECTED_SHAS, **PINNED_EXTRA_SHAS}
    bad_exp = [k for k, exp in all_exp.items() if ev_g05.sha256_file(tracked[k]) != exp]
    chk("base_44_and_pinned_shas", (len(tracked) == 44) and (bad_exp == []), f"n={len(tracked)}, bad={bad_exp}")

    # Fail-closed seal receipt check
    _assert_seal_unopened(tracked["g05_seal_a"])
    _assert_seal_unopened(tracked["g05_seal_b"])
    chk("g05_seals_unopened", True, "0/0, retired=False")

    # Read-only Phase 0b NPZ allow_pickle=False & finite check
    with np.load(tracked["p0b_oracle_npz"], allow_pickle=False) as z:
        mr_keys = sorted(k for k in z.files if k.endswith("__mr_sk"))
        nf_mr = sum(int(np.sum(~np.isfinite(z[k]))) for k in mr_keys)
    chk("p0b_npz_finite_no_pickle", (len(mr_keys) == 12) and (nf_mr == 0), f"mr_sk={len(mr_keys)}, nf={nf_mr}")

    # T1.1 writeable=False + T1.5 cache-ON == cache-OFF bit-identity test on synthetic stereo audio
    obs_s1 = _load_mod("g05_s1_obs_s1st", s1_obs_p)
    par = obs_s1.load_parents(verify_sha=True, branch_dir=br)
    s3b_win, g4_core, s2_skirt, s3_b3 = obs_s1.make_b3_base_cfgs(par)
    cl_par = {k: par[k] for k in par if k != "g04_s3"}
    cals_g3 = par["g03_s2"].build_calibrations(cl_par)
    bank48 = cals_g3["bank48"]
    cal48 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(bank48, cals_g3["cal48"], parents=cl_par))
    wav = obs_s1._make_synth_env(
        48000, 1.30,
        [(48, 0.10, 0.85, -0.4, 0.25, 0.008, 0.06), (60, 0.35, 1.10, +0.3, 0.22, 0.080, 0.05), (55, 0.65, 1.20, -0.1, 0.18, 0.010, 0.04)],
        par["b1"],
    )
    fe = par["s1b"].extract_bloch6_temporal_front_end(bank48, wav, hop_s=0.020)
    fe10 = par["s3b"].extract_10ms_stereo_front_end(bank48, wav, par["b1"]._bloch6_from_z, int(par["b1"].N_B), hop_s=0.010)
    n_frz = _freeze_arrays_inplace(fe) + _freeze_arrays_inplace(fe10)
    ro_ok = False
    try:
        fe["times"][0] = 999.0
    except ValueError:
        ro_ok = True
    chk("t11_freeze_readonly", ro_ok and n_frz > 0, f"n_arrays={n_frz}")

    test_arms = ("s1_0_b3_parity", "s1_a1b_tail_veto", "s1_a3_vib_bridge", "s1_all")
    cl_par = {k: par[k] for k in par if k != "g04_s3"}
    ev_off: Dict[str, List[Dict[str, Any]]] = {}
    hits_off = 0
    for aid in test_arms:
        e, _, d = obs_s1.run_g05s1_track(wav, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, obs_s1.G05S1Config(**ARM_SPECS[aid]), parents=par, return_grid=False, proxy_cache=None)
        hits_off += int(d["proxy"].get("n_proxy_cache_hits", 0))
        cl, inv = par["g04_s2"].cluster_events_s2b(wav, e, bank48, cal48, cl_par, variants=("D15",))
        assert inv == 0.0
        ev_off[aid] = ev_g05._strip_events(cl["D15"])

    pc: Dict[bytes, Any] = {}
    ev_on: Dict[str, List[Dict[str, Any]]] = {}
    hits_on = 0
    for aid in test_arms:
        e, _, d = obs_s1.run_g05s1_track(wav, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, obs_s1.G05S1Config(**ARM_SPECS[aid]), parents=par, fe_in=fe, fe10_in=fe10, return_grid=False, proxy_cache=pc)
        hits_on += int(d["proxy"].get("n_proxy_cache_hits", 0))
        cl, inv = par["g04_s2"].cluster_events_s2b(wav, e, bank48, cal48, cl_par, fe=fe, variants=("D15",))
        assert inv == 0.0
        ev_on[aid] = ev_g05._strip_events(cl["D15"])

    bit_id = all(ev_off[a] == ev_on[a] for a in test_arms)
    chk("t11_t15_cache_on_eq_off", bit_id and (hits_off == 0) and (hits_on > 0), f"bit_id={bit_id}, hits_off={hits_off}, hits_on={hits_on}")

    # Default arm list has 8 canonical arms
    chk("default_8_arms", len(DEFAULT_ARM_ORDER) == 8 and all(a in ARM_SPECS for a in DEFAULT_ARM_ORDER), f"arms={len(DEFAULT_ARM_ORDER)}")

    n_pass = sum(1 for _, _, ok, _ in results if ok)
    print(f"EVAL_G05_S1 SELFTEST: {n_pass}/{len(results)} PASS in {time.perf_counter()-t0:.2f}s", flush=True)
    return 0 if n_pass == len(results) else 1


def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    self_p = Path(__file__).resolve()
    study_dir = self_p.parent
    br = self_p.parents[2]
    root = br.parents[1]

    ap = argparse.ArgumentParser(description="G05-S1 dev evaluator (0 blind_v5 queries).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=study_dir / "dev_run_s1a")
    ap.add_argument("--run-tag", type=str, default="s1a")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARM_ORDER))
    ap.add_argument("--no-shield", action="store_true", help="Disable G04..G01 dev shield (ON by default).")
    ap.add_argument("--no-sweep", action="store_true", help="Disable 72-excerpt G05 reverb sweep (ON by default).")
    ap.add_argument("--no-proxy-cache", action="store_true", help="Disable T1.5 per-song proxy cache (ON by default).")
    ap.add_argument("--worker-timeout-s", type=float, default=14400.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    out_res = _validate_out_dir(args.out_dir, study_dir)
    arm_ids = [x.strip() for x in args.arms.split(",") if x.strip()]
    for a in arm_ids:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm {a!r}; allowed: {sorted(ARM_SPECS)}")
    assert len(arm_ids) >= 1 and len(set(arm_ids)) == len(arm_ids), "Arms must be unique and non-empty."
    include_shield = not args.no_shield
    include_sweep = not args.no_sweep
    use_proxy_cache = not args.no_proxy_cache

    ev_g05_p = br / "benchmarks/G05/eval_g05_dev.py"
    s1_obs_p = study_dir / "g05_s1_observer.py"
    ev_g05 = _load_mod("eval_g05_dev_s1m", ev_g05_p)
    ev_g05.install_audit_guard("G05_S1_MAIN", allow_public_receipts=True)

    t_all = time.perf_counter()
    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    # Build & verify PRE SHA table (44 base + G04 shield manifests when enabled)
    tracked = _build_all_tracked_paths(br, ev_g05, self_p, s1_obs_p, include_g05_manifests=include_sweep)
    tracked["g05_tb_dev_manifest"] = br / "benchmarks/G05/tier_b_dev/manifest.json"
    tracked["g05_ta_dev_manifest"] = br / "benchmarks/G05/tier_a_dev/manifest.json"
    sha_pre = {k: ev_g05.sha256_file(p) for k, p in tracked.items()}
    all_exp = {**ev_g05.EXPECTED_SHAS, **PINNED_EXTRA_SHAS}
    for k, exp in all_exp.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    _assert_seal_unopened(tracked["g05_seal_a"])
    _assert_seal_unopened(tracked["g05_seal_b"])

    # Load verified Phase 0b anchor (strict parse_constant & allow_pickle=False)
    p0b_res = load_json_strict(tracked["p0b_results"])
    p0b_evs = load_json_strict(tracked["p0b_events"])
    ora_tb_sk = p0b_res["oracles"]["F3_SKIRT"]["tier_b_per_item"]

    obs_s1 = _load_mod("g05_s1_obs_s1m", s1_obs_p)
    par = obs_s1.load_parents(verify_sha=True, branch_dir=br)
    s3b_win, g4_core, s2_skirt, s3_b3 = obs_s1.make_b3_base_cfgs(par)
    for aid in arm_ids:
        obs_s1.validate_quintuple_caller_guard(s3b_win, g4_core, s2_skirt, s3_b3, obs_s1.G05S1Config(**ARM_SPECS[aid]), par, require_b3_exact=True)

    t_cal = time.perf_counter()
    cals_g3 = par["g03_s2"].build_calibrations({k: par[k] for k in par if k != "g04_s3"})
    s3_par = {k: par[k] for k in par if k != "g04_s3"}
    cal48_g4 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=s3_par))
    cal441_g4 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=s3_par))
    cal_pack = {"cal48_g4": cal48_g4, "cal441_g4": cal441_g4}
    print(f"[eval_g05_s1] Zero-shot calibrations built in {time.perf_counter()-t_cal:.2f}s (0 real audio)", flush=True)

    ev_g04 = _load_mod("eval_g04_dev_s1m", br / "benchmarks/G04/eval_g04_dev.py")
    mods = {
        "ev_g04": ev_g04,
        "ev_g03": _load_mod("eval_g03_dev_s1m", br / "benchmarks/G03/eval_g03_dev.py"),
        "ev_g02_s3b": _load_mod("eval_g02_s3b_s1m", br / "studies/G02_S3_dense_representation/eval_g02_s3b.py"),
        "ev_g02": _load_mod("eval_g02_dev_s1m", br / "benchmarks/G02/eval_g02_dev.py"),
        "ev_s2": _load_mod("eval_g02_s2_s1m", br / "studies/G02_S2_track_clustering/eval_g02_s2.py"),
        "helpers": _load_mod("g01_adapter_s1m", br / "benchmarks/G01/g01_s04_adapter.py"),
        "g03_s2": par["g03_s2"], "b1_m": par["b1"], "s3b_m": par["s3b"],
    }
    cls_map: Dict[Tuple[str, int], str] = {}
    if include_shield:
        audit = load_json_strict(br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json")
        cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

    items, meta_store, mpaths = ev_g05._build_catalog_g05(br, root, mods["helpers"], ev_g04, include_shield, include_sweep)
    for k, mp_p in mpaths.items():
        tracked[k] = mp_p
        if k not in sha_pre:
            sha_pre[k] = ev_g05.sha256_file(mp_p)

    # Reconstruct mr2_tb["F3_SKIRT"] per-item from verified Phase 0b NPZ (allow_pickle=False)
    mr2_tb_sk: Dict[str, Dict[str, Any]] = {}
    with np.load(tracked["p0b_oracle_npz"], allow_pickle=False) as z:
        for k in sorted(m for m in meta_store if m.startswith("G05_TB::")):
            aid = str(meta_store[k]["am"]["arrangement_id"])
            arr = z[f"{k}__mr_sk"]
            assert int(np.sum(~np.isfinite(arr))) == 0, f"Non-finite in {k}__mr_sk"
            mr2_tb_sk[aid] = ev_g05._score_oracle_matrix_g05(
                arr, meta_store[k]["clusters"], meta_store[k]["gt"], mods["ev_g02"].auroc_and_prauc, binary_only=True
            )

    if include_shield and include_sweep:
        assert len(items) == 365, f"Expected 365 items with shield+sweep, got {len(items)}"
        assert len(tracked) >= 44, f"Expected >= 44 tracked SHAs, got {len(tracked)}"

    items_sched = sorted(items, key=lambda d: (-int(bool(d["is_long"])), -float(d["dur_s"]), d["key"]))
    items_ks = sorted(items, key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items_sched)))
    print(
        f"[eval_g05_s1] tag={args.run_tag} items={len(items)} workers={nw} arms={len(arm_ids)} "
        f"shield={include_shield} sweep={include_sweep} t15_cache={use_proxy_cache} shas={len(sha_pre)} C_free={c_free_pre}GB",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    wq = ctx.Queue()
    for it in items_sched:
        wq.put(it)
    for _ in range(nw):
        wq.put(None)
    oq = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_fn, args=(wid, str(ev_g05_p), str(s1_obs_p), cal_pack, arm_ids, use_proxy_cache, wq, oq))
        for wid in range(nw)
    ]
    for p in procs:
        p.start()
    raw_res, inits, wt = ev_g05._collect_stream(procs, oq, args.worker_timeout_s)
    print(
        f"[eval_g05_s1] workers done in {time.perf_counter()-t_all:.2f}s "
        f"(init max={max(inits):.1f}s, worker min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)",
        flush=True,
    )

    f1_max_inv = max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0)
    e2g = par["g03_s2"].events_to_grid100

    arms_out: Dict[str, Any] = {}
    ov_all_by_arm: Dict[str, Tuple[int, int]] = {}
    for aid in arm_ids:
        ar = ev_g05._score_arm_g05(aid, raw_res, items_ks, meta_store, ora_tb_sk, mr2_tb_sk, cls_map, mods)
        ar["s1_diag"] = _aggregate_s1_diag(aid, raw_res, items_ks)
        ar["n_proxy_cache_hits_all_items"] = int(ar["s1_diag"]["proxy_hits_all_items"])
        # Non-gating all_11_no_g5d12 sensitivity footnote (D-E075-1)
        rows_11 = [r for r in ar["g05_tb_per_item"] if r["arrangement_id"] != "g5d_12"]
        ar["all_11_no_g5d12_footnote"] = {
            "n": len(rows_11),
            "m50_snd": round(float(np.mean([r["m50_snd"] for r in rows_11])), 4) if rows_11 else None,
            "m100_snd": round(float(np.mean([r["m100_snd"] for r in rows_11])), 4) if rows_11 else None,
            "off50_snd": round(float(np.mean([r["off50_snd"] for r in rows_11])), 4) if rows_11 else None,
            "fr100_snd": round(float(np.mean([r["fr100_snd"] for r in rows_11])), 4) if rows_11 else None,
            "track_f1_snd": round(float(np.mean([r["track_f1_snd"] for r in rows_11])), 4) if rows_11 else None,
        }
        # Watched controls (incl. M5_03, M5_04, M8_02 explicitly)
        ar["watched_controls"] = {
            r["excerpt_id"]: r for r in ar["g05_ta_all_rows"]
            if r["excerpt_id"].startswith(WATCHED_TA_PREFIXES)
        }
        if include_shield:
            ar["shield_rest_by_suite"] = _compute_shield_rest_by_suite(aid, raw_res, items_ks, meta_store, ev_g04, e2g)
        else:
            ar["shield_rest_by_suite"] = {}
        ov_all = np_all = 0
        for it in items_ks:
            ev = raw_res[it["key"]]["events"].get(aid, [])
            ov, npd, _ = ev_g04._same_pitch_overlaps_and_dur(ev)
            ov_all += ov; np_all += npd
        ov_all_by_arm[aid] = (ov_all, np_all)
        ar["same_pitch_overlaps_all_items"] = ov_all
        ar["nonpos_dur_all_items"] = np_all
        arms_out[aid] = ar

    ref_arm = arms_out.get("s1_0_b3_parity")
    for aid in arm_ids:
        ov_all, np_all = ov_all_by_arm[aid]
        arms_out[aid]["safety_gates"] = _evaluate_safety_gates(
            arms_out[aid], ref_arm, ov_all, np_all, f1_max_inv, include_shield, include_sweep
        )

    parity: Dict[str, Any] = {}
    if "s1_0_b3_parity" in arms_out:
        parity = _check_parity_vs_phase0b(raw_res, arms_out["s1_0_b3_parity"], p0b_res, p0b_evs, include_sweep)

    # Paired stats on G05 TB (12)
    paired: Dict[str, Any] = {}
    g5_aids = sorted(meta_store[k]["am"]["arrangement_id"] for k in meta_store if k.startswith("G05_TB::"))
    pairs: List[Tuple[str, str]] = []
    if "s1_0_b3_parity" in arms_out:
        for a in arm_ids:
            if a != "s1_0_b3_parity":
                pairs.append((a, "s1_0_b3_parity"))
    for aa, bb in (("s1_all", "s1_a1b_a3"), ("s1_a2a_h1_backtrack", "s1_a2b_fe10_flp")):
        if aa in arms_out and bb in arms_out:
            pairs.append((aa, bb))
    for aa, bb in pairs:
        ma = {r["arrangement_id"]: r for r in arms_out[aa]["g05_tb_per_item"]}
        mb = {r["arrangement_id"]: r for r in arms_out[bb]["g05_tb_per_item"]}
        for mk in ("m50_snd", "m100_snd", "off50_snd", "off100_snd", "fr100_snd", "track_f1_snd"):
            paired[f"{aa}_vs_{bb}__{mk}"] = ev_g05._paired_stats_g05([ma[x][mk] for x in g5_aids], [mb[x][mk] for x in g5_aids])

    sha_post = {k: ev_g05.sha256_file(p) for k, p in tracked.items()}
    assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
    _assert_seal_unopened(tracked["g05_seal_a"])
    _assert_seal_unopened(tracked["g05_seal_b"])
    c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)

    payload: Dict[str, Any] = {
        "schema": "g05_s1_eval_results_v1",
        "run_tag": str(args.run_tag),
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "workers": nw,
        "worker_times_s": {str(k): v for k, v in sorted(wt.items())},
        "arms_run": list(arm_ids),
        "arm_specs": {a: ARM_SPECS[a] for a in arm_ids},
        "include_shield": include_shield,
        "include_sweep": include_sweep,
        "t11_fe_readonly": True,
        "t15_proxy_cache_enabled": use_proxy_cache,
        "n_items": len(items),
        "blind_v5_queries_opened": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre,
        "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True,
        "n_shas_verified": len(sha_post),
        "shas_verified": sha_post,
        "f1_max_inv_delta": f1_max_inv,
        "n_proxy_cache_hits_by_arm": {a: int(arms_out[a]["n_proxy_cache_hits"]) for a in arm_ids},
        "n_proxy_cache_hits_by_arm_all_items": {a: int(arms_out[a]["n_proxy_cache_hits_all_items"]) for a in arm_ids},
        "s1_0_parity_vs_phase0b": parity,
        "paired_stats": paired,
        "arms": arms_out,
    }
    nf = int(ev_g04._check_nonfinite(payload))
    payload["nonfinite_count"] = nf
    assert nf == 0, f"Found {nf} non-finite values!"

    out_res.mkdir(parents=True, exist_ok=True)
    res_p = out_res / f"g05_{args.run_tag}_results.json"
    ev_p = out_res / f"g05_{args.run_tag}_events.json"
    res_sha = ev_g05.write_json_lf(res_p, payload)
    ev_dump = {
        k: {a: raw_res[k]["events"][a] for a in arm_ids if a in raw_res[k]["events"]}
        for k in sorted(raw_res) if k.startswith(("G05_TB::", "G05_TA::"))
    }
    ev_sha = ev_g05.write_json_lf(ev_p, ev_dump)

    print(f"\n[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})", flush=True)
    print(f"[SAVED] {ev_p} ({ev_p.stat().st_size} B, sha={ev_sha})", flush=True)
    print(f"[PARITY s1_0 vs Phase0b B3] ok={parity.get('ok')} keys={parity.get('n_keys_checked')} ev_diffs={parity.get('n_event_diffs')} max_dt={parity.get('max_abs_dt')} m_diffs={parity.get('metric_diffs')}", flush=True)
    for a in arm_ids:
        ar = arms_out[a]
        s = ar["g05_tb_slices"]["all_12"]
        sg = ar["safety_gates"]
        sw = ar["reverb_sweep"].get("rest_fp", -1) if include_sweep else -1
        qcl = ar["g05_tb_slices"]["atk_C_rel_L"]["m50_snd"]
        cf = ar["g05_tb_slices"]["crisp_atk_F"]["m50_snd"]
        ct = ar["g05_tb_slices"]["crisp_atk_T"]["m50_snd"]
        print(
            f"  {a:22s} M50={s['m50_snd']:.4f} M100={s['m100_snd']:.4f} Off50={s['off50_snd']:.4f} "
            f"Fr100={s['fr100_snd']:.4f} TF1={s['track_f1_snd']:.4f} idsw/60={s['idsw_per_tp60_snd']:.4f} "
            f"[cF={cf:.4f} cT={ct:.4f} CL={qcl:.4f}] TA9={ar['g05_ta_macro_9']:.4f} sw={sw} "
            f"gap={s['same_pitch_gaps_le_200ms_total']} pred={s['total_pred']} "
            f"hits={ar['n_proxy_cache_hits_all_items']} safe={sg['n_hard_pass']}/{sg['n_hard_total']} fail={sg['failed_hard']}",
            flush=True,
        )
    if parity and (not parity["ok"]):
        raise AssertionError(f"s1_0_b3_parity FAILED against Phase 0b B3: {parity}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
