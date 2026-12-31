#!/usr/bin/env python3
"""Entry 049 Choice 3: single zero-code-edit read-only row of `C1_v2 + C3` (`4fcab754...` untouched).

Imports verbatim `eval_g02_s3ab.py` (`dd029d5f...`) helpers and `check_promotion_gate`,
evaluates `S3aConfig(use_c1=True, use_c3=True)` on the exact same `1,509` `dev` frames,
and applies the pre-specified Entry 049 binary auto-freeze rule against `C0` (`fa9dd891...`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(r"<DOT_WORKSPACE>")
SDIR = ROOT / "R71-Branch-G" / "branch" / "studies" / "G02_S3_dense_representation"
OBS_DEFAULT = SDIR / "g02_s3_observer.py"
EVAL_S3AB = SDIR / "eval_g02_s3ab.py"
REF_JSON = SDIR / "dev_run_s3ab" / "g02_s3ab_eval_results.json"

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
                        raise PermissionError(f"[C1V2_C3 GUARD] Blocked {ev} on {s}")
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


_W_OBS: Any = None
_W_CAL48: Dict[str, Any] = {}
_W_CAL441: Dict[str, Any] = {}
_W_CAL441_G01: Dict[str, Any] = {}


def _init_w(obs_path_str: str) -> None:
    install_blind_guard()
    global _W_OBS, _W_CAL48, _W_CAL441, _W_CAL441_G01
    _W_OBS = load_mod("g02_s3_obs_r", Path(obs_path_str))
    b48 = _W_OBS.MultiResParsevalBankS3(48000)
    _W_CAL48 = _W_OBS.calibrate_g02s3_zero_shot(b48)
    b441 = _W_OBS.MultiResParsevalBankS3(44100)
    _W_CAL441 = _W_OBS.calibrate_g02s3_zero_shot(b441)
    _W_CAL441_G01 = {**_W_CAL48, **_W_OBS.build_parametric_88key_basis_s3(b441)}


def _run_batch(args: Tuple[List[Dict[str, Any]], Dict[str, Any]]) -> List[Tuple[int, List[int], Optional[np.ndarray]]]:
    frames, cfg_d = args
    cfg = _W_OBS.S3aConfig(**cfg_d)
    out: List[Tuple[int, List[int], Optional[np.ndarray]]] = []
    for fr in frames:
        fid = int(fr["fid"])
        ck = fr["cal_key"]
        cal = _W_CAL48 if ck == "48" else (_W_CAL441 if ck == "441" else _W_CAL441_G01)
        S, sc, _ = _W_OBS.infer_frame_g02s3a(
            fr["v6"], fr["pr"], fr["tb"], fr["fpk"], cal,
            h1_is_peak=fr["h1pk"], mod_band_db=fr["mod"],
            cfg=cfg, n_frames=int(fr["n_frames"]), t_span=float(fr.get("t_span", 0.42)),
        )
        out.append((fid, S, sc.astype(np.float64) if fr.get("keep_scores", False) else None))
    return out


def main() -> int:
    install_blind_guard()
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", type=Path, default=OBS_DEFAULT)
    ap.add_argument("--expected-sha", type=str, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    obs_sha = sha256_file(args.observer)
    if obs_sha != args.expected_sha.lower():
        raise AssertionError(f"Observer SHA mismatch: {obs_sha} != {args.expected_sha}")
    ev_sha = sha256_file(EVAL_S3AB)
    ref_sha = sha256_file(REF_JSON)

    t0 = time.perf_counter()
    ev = load_mod("eval_s3ab_mod", EVAL_S3AB)
    obs = load_mod("g02_s3_obs_m", args.observer)
    helpers = load_mod("g01_hlp_m", ev.G01_ADAPTER)
    audit = json.loads(ev.AUDIT_JSON.read_text(encoding="utf-8"))
    cls_map = {(t["slug"], int(t["track_id"])): t["classification"] for t in audit["tracks"]}
    ref_d = json.loads(REF_JSON.read_text(encoding="utf-8"))
    c0_agg = [s["metrics"] for s in ref_d["stages"] if s["stage"] == "C0_B1_parity"][0]
    c1v2_agg = [s["metrics"] for s in ref_d["stages"] if s["stage"] == "C1_v2_spatial"][0]

    frames, meta, cal_info = ev.extract_all_frames(obs, helpers, cls_map)
    n_w = max(1, min(int(args.workers), len(frames)))
    chunks: List[List[Dict[str, Any]]] = [[] for _ in range(n_w)]
    for i, fr in enumerate(frames):
        chunks[i % n_w].append(fr)

    cfg_d = {"use_c1": True, "use_c2a": False, "use_c2b": False, "use_c2": False, "use_c3": True, "use_c4_eq": False, "max_poly": 8}
    ts = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_w, initializer=_init_w, initargs=(str(args.observer),)) as pool:
        res_lists = list(pool.map(_run_batch, [(ch, cfg_d) for ch in chunks]))
    preds: Dict[int, List[int]] = {}
    scores: Dict[int, np.ndarray] = {}
    for rl in res_lists:
        for fid, S, sc in rl:
            preds[fid] = S
            if sc is not None:
                scores[fid] = sc
    ws = round(time.perf_counter() - ts, 2)
    agg = ev.aggregate_cell(meta, preds, scores, None, False)

    acc_c0, dec_c0, raw_flag_c0 = ev.check_promotion_gate(c0_agg, agg, c0_agg)
    acc_v2, dec_v2, _ = ev.check_promotion_gate(c1v2_agg, agg, c0_agg)
    auto_freeze = "C1_v2_plus_C3 (G02-S3a PASS)" if acc_c0 else "C1_v2 (CHOICE 1 FALLBACK — G02-S3a PARTIAL / GATE MISS)"

    g2_tp = sum(v["snd"]["tp"] for v in agg["g02_tb_rows"].values())
    g2_fp = sum(v["snd"]["fp"] for v in agg["g02_tb_rows"].values())
    g1_tp = sum(v["tp"] for v in agg["g01_tb_rows"].values())
    g1_fp = sum(v["fp"] for v in agg["g01_tb_rows"].values())
    w2 = sum(1 for k, v in agg["g02_tb_rows"].items() if v["snd"]["f1"] > c0_agg["g02_tb_rows"][k]["snd"]["f1"] + 1e-6)
    l2 = sum(1 for k, v in agg["g02_tb_rows"].items() if v["snd"]["f1"] < c0_agg["g02_tb_rows"][k]["snd"]["f1"] - 1e-6)
    w1 = sum(1 for k, v in agg["g01_tb_rows"].items() if v["f1"] > c0_agg["g01_tb_rows"][k]["f1"] + 1e-6)
    l1 = sum(1 for k, v in agg["g01_tb_rows"].items() if v["f1"] < c0_agg["g01_tb_rows"][k]["f1"] - 1e-6)

    payload = {
        "schema": "g02_s3ab_c1v2_c3_row_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observer_path": str(args.observer),
        "observer_sha256": obs_sha,
        "eval_s3ab_sha256": ev_sha,
        "ref_s3ab_json_sha256": ref_sha,
        "blind_v2_queries_touched": 0,
        "enrollment_files_touched": 0,
        "workers": n_w,
        "extract_wall_s": cal_info["extract_wall_s"],
        "stage_wall_s": ws,
        "wall_s": round(time.perf_counter() - t0, 2),
        "free_disk_gb": round(shutil.disk_usage(args.out_json.parent).free / 1e9, 3),
        "cfg": cfg_d,
        "accepted_vs_c0": acc_c0,
        "decision_vs_c0": dec_c0,
        "raw_audit_flag_vs_c0": raw_flag_c0,
        "accepted_vs_c1v2": acc_v2,
        "decision_vs_c1v2": dec_v2,
        "auto_freeze_verdict": auto_freeze,
        "totals_10mix": {"g02_tp": g2_tp, "g02_fp": g2_fp, "g01_tp": g1_tp, "g01_fp": g1_fp, "tot_tp": g2_tp + g1_tp, "tot_fp": g2_fp + g1_fp, "wtl_vs_c0": [w2 + w1, 10 - w2 - l2 - w1 - l1, l2 + l1]},
        "metrics": agg,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[C1_v2+C3] ({ws}s) raw={agg['g02_tb_raw']:.4f} tr4={agg['g02_tb_tr4']:.4f} snd={agg['g02_tb_snd']:.4f} "
        f"f2={agg['g02_faith2']:.4f} g1f2={agg['g01_faith2']:.4f} g1tb={agg['g01_tb_mean']:.4f} "
        f"M1={agg['g02_ta']['M1']:.4f} M2={agg['g02_ta']['M2']:.4f} M3={agg['g02_ta']['M3']:.4f} M4={agg['g02_ta']['M4']:.4f} "
        f"M4_DIAG={agg['g02_ta']['M4_DIAG']:.4f} R0={agg['g02_ta']['R0']:.4f} "
        f"ctrl={agg['g01_v1_ctrl_fp']}/{agg['g01_v1_ctrl_n']}+{agg['g01_v11_ctrl_fp']}/{agg['g01_v11_ctrl_n']} "
        f"R0_05_fp={agg['r0_05']['fp']} sc={agg['r0_scale_diff']:.1e}",
        flush=True,
    )
    print(f"  G01_sync={agg['g01_sync_f1']}", flush=True)
    print(f"  TOT_10MIX={payload['totals_10mix']}", flush=True)
    print(f"  [vs C0]    {dec_c0}", flush=True)
    print(f"  [vs C1_v2] {dec_v2}", flush=True)
    print(f"  AUTO_FREEZE => {auto_freeze}", flush=True)
    print(f"  out_sha={sha256_file(args.out_json)} wall={payload['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
