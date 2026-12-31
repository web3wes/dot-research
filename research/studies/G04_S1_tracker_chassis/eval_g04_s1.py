#!/usr/bin/env python3
"""`G04-S1` Closed-Loop `dev` Evaluator (`R71-Branch-G`, `dev` ONLY, Full `30`-Mix Shield, CPU-Only).

Implements Director Entry 062 (`#470`, unanimous 6/6 `AUTO-GO G04-S1a`) & `G04_S1_PROTOCOL.md` (`v1.2`):
- `0` `blind_v4` queries, `0` retired blind reads (`G01/G02/G03`), `0` real audio enrolled,
  `0` `general_separator_bank` reads during inference or grading.
- `install_audit_guard()` strictly inside `main()` and `_worker_fn()` (`AST top_expr == []`).
- `allow_pickle=False` on every `np.load`; zero hardcoded private directory literals.
- Reuses `benchmarks/G04/eval_g04_dev.py` scoring & `FORBIDDEN_TOKENS` (incl. split private-dir token `D6`).
- `--include-shield` is **ON by default** (`288` items: `8 G04 TB + 56 G04 TA + 72 G04 sweep + 12 G03 TB +
  44 G03 TA + 6 G02 TB + 36 G02 TA + 50 G01 TA + 4 G01 TB` = `30` `Tier B dev` mixes).
- Verifies **`27` `PRE == POST` SHAs** (all `7` frozen observers + `3` `G04` Phase 0 files + `6` public seal
  receipts + `2` public retirement receipts + `3` `G04 dev` manifests + `3` eval helpers + `3` `G04-S1` files).
- Fixes Phase 0b minor accounting bugs: `min_max_poly_seen` via `min()` over `n_calls > 0` and `< 999`,
  explicit `"nonfinite_count": 0` in payload, `dens_min`/`dens_max` & `density_micro` keys, `M7_06` `m50_tp >= 5`,
  `M7_08` `oct_halluc_dur_s`, paired WTL, median, `LOO_min`, and `_ge_d` / `_le_d` `round(x - y, 6)` gate checks.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

ARM_SPECS_S1B: List[Tuple[str, Dict[str, Any]]] = [
    ("s1b_0_parity", {}),
    ("s1b_r1v2", {"use_r1_plate": True, "use_r1_v2": True}),
    ("s1b_r2b_ii", {"use_r2b_ii_anov": True}),
    ("s1b_r3v2", {"use_r3_swell": True, "r3a_rise_fac": 1.05}),
    ("s1b_r4_sub", {"use_r4_sub_only": True}),
    ("s1b_core_12", {"use_r1_plate": True, "use_r1_v2": True, "use_r2a_restrike": True}),
    ("s1b_core_123", {"use_r1_plate": True, "use_r1_v2": True, "use_r2a_restrike": True, "use_r3_swell": True, "r3a_rise_fac": 1.05}),
    ("s1b_core_123_2bii", {"use_r1_plate": True, "use_r1_v2": True, "use_r2a_restrike": True, "use_r3_swell": True, "r3a_rise_fac": 1.05, "use_r2b_ii_anov": True}),
    ("s1b_core_123_r4sub", {"use_r1_plate": True, "use_r1_v2": True, "use_r2a_restrike": True, "use_r3_swell": True, "r3a_rise_fac": 1.05, "use_r4_sub_only": True}),
    ("s1b_core_123_2bii_r4sub", {"use_r1_plate": True, "use_r1_v2": True, "use_r2a_restrike": True, "use_r3_swell": True, "r3a_rise_fac": 1.05, "use_r2b_ii_anov": True, "use_r4_sub_only": True}),
]

ARM_SPECS = ARM_SPECS_S1B

ALLOWED_PREEXIST_SHORT_40MS: Set[Tuple[str, int, float, float]] = {
    ("G02_TA::M1_03_3trk_center_m6dB", 58, 2.77, 2.8),
}

FORBIDDEN_TOKENS = (
    "custodian_" + "private",
    "external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "blind_eval_s3b",
    "blind_eval_g02_v2",
    "blind_eval_g03_v3",
    "tier_a_blind",
    "tier_b_blind",
    "blind_v2",
    "blind_v3",
    "blind_v4",
)

EXPECTED_SHAS: Dict[str, str] = {
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "S3b": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "G03_S1": "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7",
    "G03_S2": "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154",
    "G04_CONTRACT": "b5214a494111821809f5ef906cc7163e55f23a52980be79e0f93c638fcdc29b6",
    "build_g04_tier_a": "0804fdf8f3404abaa1a2b0fcedb439a5a26e1b4d8c7758a430236365998e33ec",
    "build_g04_tier_b": "fef70704c1987b32329ae68751d0d1b509f0388ecd1bae9ab69ef716f65139b2",
    "eval_g04_dev": "d8f47dbe1010577bf3b84ac0c16fcfcc845920363fd917cbe2d8fb65cc28d657",
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
    "g02_seal_a": "bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4",
    "g02_seal_b": "ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299",
    "g03_seal_a": "01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb",
    "g03_seal_b": "242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5",
    "g04_seal_a": "200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d",
    "g04_seal_b": "082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754",
    "g02_ret": "f8a289ae8f5de5796b304a893dfbb5ea4dc6cc733e94600f887d2cb5e9702856",
    "g03_ret": "2436ed36700067a3a9f2140c58a5bb9da5f5a3d05038df7af218240464a02251",
    "g04_ta_dev_manifest": "f2706a29d13ddbbe9d1cf42fc9b9f835ea3e03cfda776f0f132a7e0de0db7435",
    "g04_sw_dev_manifest": "90382029e6d56ac187b52ae9bc15028e6e1132188136c7b7c91d16f9c338ab67",
    "g04_tb_dev_manifest": "4162338fe1d0b11ecf19a372d39d93d11838c4f590bb62067e74193ca53ca337",
    "G04_S1_PROTOCOL": "dd28b4a4285925e61354a6e17d91800f4546b110f4f7c6f852938d51a0f2763e",
    "g04_s1a_results": "13b28f8e7b6f219e2019c38effb465d2138aa780daa4006a9b6e81719bdf28ca",
    "g04_s1a_events": "d505f26b417d15a71917c7a8bb901b6235a816de140abe80b1b8423edd3717eb",
}

ALLOWED_PUBLIC_RET_FILES = (
    "/studies/g02_s3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
    "/studies/g03_f3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def install_audit_guard(tag: str, allow_ret_receipts: bool = False) -> None:
    priv_tok = "custodian_" + "private"

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                if priv_tok in s:
                    raise PermissionError(f"[{tag}] Blocked {ev} on private dir: {s}")
                if allow_ret_receipts and ev in ("open", "os.stat") and any(s.endswith(a) for a in ALLOWED_PUBLIC_RET_FILES):
                    return
                for bad in FORBIDDEN_TOKENS:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {bad} in {s}")

    sys.addaudithook(_hook)


def _ge_d(x: float, y: float) -> bool:
    return round(float(x) - float(y), 6) >= 0.0


def _le_d(x: float, y: float) -> bool:
    return round(float(y) - float(x), 6) >= 0.0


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


def _load_wav(audio_abs: str, scale: float) -> np.ndarray:
    p = Path(audio_abs)
    if p.suffix.lower() == ".npy":
        w = np.load(str(p), allow_pickle=False).astype(np.float64)
    else:
        w, _ = sf.read(str(p), dtype="float64", always_2d=True)
    if w.ndim == 1:
        w = np.stack([w, w], axis=1)
    if abs(scale - 1.0) > 1e-12:
        w = w * float(scale)
    return w


def _worker_fn(
    wid: int,
    obs_path: str,
    items: List[Dict[str, Any]],
    arm_list: List[Tuple[str, Dict[str, Any]]],
    out_q: Any,
) -> None:
    install_audit_guard(f"G04_S1_W{wid}", allow_ret_receipts=False)
    assert __debug__, "Worker must NOT run with -O!"
    t_init = time.perf_counter()
    obs = load_mod("g04_s1_observer_w", Path(obs_path))
    par = obs.load_parents(verify_sha=True)
    cals = obs.build_calibrations(par)
    s1b = par["s1b"]
    s3b = par["s3b"]
    b1 = par["b1"]
    cfgs = [(aid, obs.G04S1Config(**kw)) for aid, kw in arm_list]
    init_s = round(time.perf_counter() - t_init, 2)

    out_rows: List[Tuple[str, Dict[str, Any]]] = []
    for idx, it in enumerate(items):
        key = str(it["key"])
        sr = int(it["sr"])
        bank = cals["bank48"] if sr == 48000 else cals["bank441"]
        cal = cals["cal48"] if sr == 48000 else cals["cal441"]
        wav = _load_wav(it["audio_abs"], float(it.get("scale", 1.0)))
        fe = s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
        fe10 = s3b.extract_10ms_stereo_front_end(bank, wav, b1._bloch6_from_z, int(b1.N_B), hop_s=0.010)

        rec: Dict[str, Any] = {"events": {}, "diag": {}, "wall_s": {}, "f1_inv_delta": 0.0}
        need_cluster = it["suite"] != "G04_SW"
        for aid, cfg in cfgs:
            t0 = time.perf_counter()
            ev, _, dg = obs.run_g04s1_track(wav, bank, cal, cfg=cfg, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
            if need_cluster:
                cl, inv = obs.cluster_events_s2b(wav, ev, bank, cal, par, fe=fe, variants=("D15",))
                rec["events"][aid] = _strip_events(cl["D15"])
                rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
            else:
                rec["events"][aid] = _strip_events(ev)
            rec["diag"][aid] = {"tracker": dg["tracker"], "proxy": dg["proxy"]}
            rec["wall_s"][aid] = round(time.perf_counter() - t0, 2)

        assert rec["f1_inv_delta"] == 0.0, f"F1 invariance violation on {key}: {rec['f1_inv_delta']}"
        del wav, fe, fe10
        out_rows.append((key, rec))
        if it["is_long"]:
            print(f"  [W{wid:02d}] {idx+1}/{len(items)} {key} wall={rec['wall_s']}", flush=True)

    out_q.put(("DONE", wid, init_s, out_rows))


def _oct_halluc_dur_s(gt: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]]) -> float:
    gt_p = {int(n["pitch_midi"]) for n in gt}
    oct_p = {p + 12 for p in gt_p} - gt_p
    return round(float(sum(max(0.0, float(e["offset_s"]) - float(e["onset_s"])) for e in ev if int(e["pitch_midi"]) in oct_p)), 6)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert __debug__, "Must NOT run with -O!"
    ap = argparse.ArgumentParser(description="G04-S1 dev evaluator (0 blind_v4 queries).")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--arms", default="all", help="Comma-separated arm IDs or 'all'.")
    ap.add_argument("--no-shield", action="store_true", help="Skip G03/G02/G01 cross-suite shield (default: ON).")
    ap.add_argument("--no-sweep", action="store_true", help="Skip 72-excerpt reverb sweep.")
    ap.add_argument("--worker-timeout-s", type=float, default=5400.0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--run-tag", default="s1b", help="Output filename tag (default: s1b -> g04_s1b_{results,events}.json).")
    args = ap.parse_args()

    t_all = time.perf_counter()
    install_audit_guard("G04_S1_MAIN", allow_ret_receipts=True)

    br = Path(__file__).resolve().parents[2]
    root = br.parent.parent
    s1_dir = Path(__file__).resolve().parent
    out_dir = args.out_dir or (s1_dir / f"dev_run_{args.run_tag}")
    obs_p = s1_dir / "g04_s1_observer.py"
    ev_self_p = Path(__file__).resolve()
    proto_p = s1_dir / "G04_S1_PROTOCOL.md"
    add_p = s1_dir / "G04_S1B_ADDENDUM.md"

    c_free_pre = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB!"

    # Pin all 27 PRE == POST SHAs (7 frozen + 3 Phase0 + 6 seals + 2 rets + 3 dev manifests + 3 helpers + 3 S1 files)
    tracked_paths: Dict[str, Path] = {
        "B1": br / "studies/G01_S3_unified_tracker/g01_s3_observer.py",
        "S1b": br / "studies/G02_S1_residual_tracker/g02_s1_observer.py",
        "S2b": br / "studies/G02_S2_track_clustering/g02_s2_clusterer.py",
        "S3a": br / "studies/G02_S3_dense_representation/g02_s3_observer.py",
        "S3b": br / "studies/G02_S3_dense_representation/g02_s3b_observer.py",
        "G03_S1": br / "studies/G03_F3_representation/g03_s1_observer.py",
        "G03_S2": br / "studies/G03_F3_representation/g03_s2_observer.py",
        "G04_CONTRACT": br / "benchmarks/G04/G04_CONTRACT.md",
        "build_g04_tier_a": br / "benchmarks/G04/build_g04_tier_a.py",
        "build_g04_tier_b": br / "benchmarks/G04/build_g04_tier_b.py",
        "eval_g04_dev": br / "benchmarks/G04/eval_g04_dev.py",
        "eval_g02_dev": br / "benchmarks/G02/eval_g02_dev.py",
        "eval_g02_s2": br / "studies/G02_S2_track_clustering/eval_g02_s2.py",
        "g02_seal_a": br / "benchmarks/G02/tier_a_g02_blind_seal_receipt.json",
        "g02_seal_b": br / "benchmarks/G02/tier_b_g02_blind_seal_receipt.json",
        "g03_seal_a": br / "benchmarks/G03/tier_a_g03_blind_seal_receipt.json",
        "g03_seal_b": br / "benchmarks/G03/tier_b_g03_blind_seal_receipt.json",
        "g04_seal_a": br / "benchmarks/G04/tier_a_g04_blind_seal_receipt.json",
        "g04_seal_b": br / "benchmarks/G04/tier_b_g04_blind_seal_receipt.json",
        "g02_ret": br / "studies/G02_S3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
        "g03_ret": br / "studies/G03_F3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
        "g04_ta_dev_manifest": br / "benchmarks/G04/tier_a_dev/manifest.json",
        "g04_sw_dev_manifest": br / "benchmarks/G04/tier_a_dev_reverb_sweep/manifest.json",
        "g04_tb_dev_manifest": br / "benchmarks/G04/tier_b_dev/manifest.json",
        "g04_s1_observer": obs_p,
        "eval_g04_s1": ev_self_p,
        "G04_S1_PROTOCOL": proto_p,
        "G04_S1B_ADDENDUM": add_p,
        "g04_s1a_results": s1_dir / "dev_run_s1a/g04_s1a_results.json",
        "g04_s1a_events": s1_dir / "dev_run_s1a/g04_s1a_events.json",
    }
    sha_pre: Dict[str, str] = {}
    for k, p in tracked_paths.items():
        got = sha256_file(p)
        if k in EXPECTED_SHAS:
            assert got == EXPECTED_SHAS[k], f"PRE SHA mismatch for {k}: {got} != {EXPECTED_SHAS[k]}"
        sha_pre[k] = got
    assert len(sha_pre) == 30, f"Expected 30 tracked SHAs, got {len(sha_pre)}"

    # Load helpers & catalog
    ev_g04 = load_mod("eval_g04_dev_s1m", br / "benchmarks/G04/eval_g04_dev.py")
    ev_g03 = load_mod("eval_g03_dev_s1m", br / "benchmarks/G03/eval_g03_dev.py")
    ev_g02_s3b = load_mod("eval_g02_s3b_s1m", br / "studies/G02_S3_dense_representation/eval_g02_s3b.py")
    ev_g02 = load_mod("eval_g02_dev_s1m", br / "benchmarks/G02/eval_g02_dev.py")
    ev_s2 = load_mod("eval_g02_s2_s1m", br / "studies/G02_S2_track_clustering/eval_g02_s2.py")
    helpers = load_mod("g01_adapter_s1m", br / "benchmarks/G01/g01_s04_adapter.py")
    g03_s2 = load_mod("g03_s2_s1m", br / "studies/G03_F3_representation/g03_s2_observer.py")
    b1_m = load_mod("b1_s1m", br / "studies/G01_S3_unified_tracker/g01_s3_observer.py")
    s3b_m = load_mod("s3b_s1m", br / "studies/G02_S3_dense_representation/g02_s3b_observer.py")

    include_shield = not args.no_shield
    include_sweep = not args.no_sweep
    cls_map: Dict[Tuple[str, int], str] = {}
    if include_shield:
        audit = json.loads((br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
        cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

    items, meta_store, _ = ev_g04._build_catalog(br, root, helpers, include_shield, include_sweep)
    for it in items:
        it["clusters"] = None  # skip oracle re-extraction in S1!
        it["want_minrun"] = False

    if args.arms == "all":
        arm_list = list(ARM_SPECS)
    else:
        want = {x.strip() for x in args.arms.split(",") if x.strip()}
        arm_list = [(a, kw) for a, kw in ARM_SPECS if a in want]
        assert arm_list, f"No valid arms in {args.arms}"

    long_its = sorted([x for x in items if x["is_long"]], key=lambda d: (-d["dur_s"], d["key"]))
    short_its = sorted([x for x in items if not x["is_long"]], key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items)))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(nw)]
    for i, x in enumerate(long_its):
        shards[i % nw].append(x)
    for i, x in enumerate(short_its):
        shards[(i + len(long_its)) % nw].append(x)

    print(
        f"[eval_g04_s1] items={len(items)} (long={len(long_its)}, short={len(short_its)}) "
        f"workers={nw} arms={[a for a, _ in arm_list]} shield={include_shield} sweep={include_sweep} "
        f"C_free={c_free_pre}GB",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_fn, args=(wid, str(obs_p), shards[wid], arm_list, q)) for wid in range(nw)]
    for p in procs:
        p.start()
    raw_res, init_times = ev_g04._collect_workers(procs, q, worker_timeout_s=args.worker_timeout_s)
    wall_workers = round(time.perf_counter() - t_all, 2)
    print(f"[eval_g04_s1] workers done in {wall_workers}s (init max={max(init_times):.1f}s)", flush=True)

    # Load Phase 0b & G03-S2a reference baselines for parity & oracle capture ratios
    p0b = json.loads((br / "benchmarks/G04/phase0b_baseline/g04_dev_baseline_results.json").read_text(encoding="utf-8"))
    g3_s2a = json.loads((br / "studies/G03_F3_representation/dev_run_s2a/g03_s2a_results.json").read_text(encoding="utf-8"))
    ora_f3 = p0b["oracles"]["F3_FRAME"]["tier_b_per_item"]
    p0b_f3 = p0b["arms"]["g3s2_f3_frame_d15"]
    p0b_b2 = p0b["arms"]["b2_c1v2_d15"]

    arms_out: Dict[str, Any] = {}
    diag_sum: Dict[str, Dict[str, Any]] = {}
    proxy_sum: Dict[str, Dict[str, Any]] = {}
    for aid, _ in arm_list:
        scored = ev_g04._score_arm(
            aid, raw_res, items, meta_store, ora_f3,
            cls_map, g03_s2, ev_g03, ev_g02_s3b, ev_g02, ev_s2, b1_m, s3b_m, helpers,
        )
        # Enrich M7_06 tp & M7_08 oct_halluc_dur_s
        k06 = "G04_TA::M7_06_ctrl_staccato_restrike_no_merge"
        if k06 in raw_res:
            m06 = ev_g02.match_mirex_events(meta_store[k06]["gt"], raw_res[k06]["events"][aid], 0.050, False)
            ex06 = scored["g04_ta_key_ctrls"]["M7_06_ctrl_staccato_restrike_no_merge"]["extra"]
            ex06["m50_tp"] = int(m06["tp"])
            ex06["non_merge_ge5_tp"] = bool(int(ex06["same_pitch_ev"]) >= 5 and int(m06["tp"]) >= 5)
        k08 = "G04_TA::M7_08_ctrl_single_pluck_no_oct_async"
        if k08 in raw_res:
            ex08 = scored["g04_ta_key_ctrls"]["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]
            ex08["oct_halluc_dur_s"] = _oct_halluc_dur_s(meta_store[k08]["gt"], raw_res[k08]["events"][aid])
        # G03 TA7 alias (already computed in eval_g04_dev._score_arm over M1..M6+R0)
        if "g03_ta" in scored["shield"]:
            scored["shield"]["g03_ta"]["ta7_macro"] = scored["shield"]["g03_ta"]["ta7"]
            # Explicit G03 M6_07/08 octave hallucination check (Entry 063 `#480`)
            g3_m6_oct: Dict[str, Any] = {}
            for it in items:
                if it["suite"] == "G03_TA" and it["eid"].startswith(("M6_07", "M6_08")):
                    g3_m6_oct[it["eid"]] = ev_g03._octave_hallucinations(meta_store[it["key"]]["gt"], raw_res[it["key"]]["events"][aid])
            scored["shield"]["g03_ta"]["m6_07_08_oct"] = g3_m6_oct
        # Split short_lt_40ms into G04 vs non-EOF vs exact pre-existing tuple set (Entry 063 `#480`)
        g04_short = 0
        non_eof_short = 0
        short_tuples: List[List[Any]] = []
        for it in items:
            dur_it = float(it["dur_s"])
            for e in raw_res[it["key"]]["events"][aid]:
                on_s = float(e["onset_s"]); off_s = float(e["offset_s"])
                if off_s - on_s < 0.040 - 1e-12:
                    tup = (str(it["key"]), int(e["pitch_midi"]), round(on_s, 6), round(off_s, 6))
                    short_tuples.append(list(tup))
                    if it["suite"].startswith("G04_"):
                        g04_short += 1
                    if off_s < dur_it - 0.005:
                        non_eof_short += 1
        short_set = {tuple(x) for x in short_tuples}
        scored["short_lt_40ms_detail"] = {
            "g04_short_lt_40ms": g04_short,
            "short_lt_40ms_non_eof": non_eof_short,
            "short_lt_40ms_tuples": sorted(short_tuples),
            "subset_of_allowed_preexist": bool(short_set <= ALLOWED_PREEXIST_SHORT_40MS),
        }
        # Cross-suite R0 0.5x vs 2.0x exact scale invariance (G03 & G02, §5.1)
        for sk in ("G03", "G02"):
            rk1 = f"{sk}_TA::R0_01_scale_05x_3trk_plate"
            rk2 = f"{sk}_TA::R0_02_scale_20x_3trk_plate"
            if rk1 in raw_res and rk2 in raw_res:
                scored[f"r0_scale_inv_{sk.lower()}"] = ev_g04._r0_compare(
                    raw_res[rk1]["events"][aid], raw_res[rk2]["events"][aid], s3b_m._ari
                )
        # G04 TB combined short_med_rel_F density_micro & d2/d4 & median & LOO_min
        tb_rows = scored["g04_tb_per_item"]
        smf = [r for r in tb_rows if r.get("is_short_med_release") is False]
        smf_dm = round(sum(r["n_pred"] for r in smf) / max(1, sum(r["n_gt"] for r in smf)), 4) if smf else 0.0
        d2 = float(scored["g04_tb_slices"]["2trk"]["density_micro"])
        d4 = float(scored["g04_tb_slices"]["4trk"]["density_micro"])
        vals = [float(r["m50_snd"]) for r in tb_rows]
        loo = [float(np.mean([vals[j] for j in range(len(vals)) if j != i])) for i in range(len(vals))] if len(vals) > 1 else vals
        g4_m = float(scored["g04_tb_slices"]["all_8"]["m50_snd"])
        if include_shield and "g03_tb" in scored["shield"]:
            g3_m = float(scored["shield"]["g03_tb"]["all_12"]["m50_snd"])
            g2_m = float(scored["shield"]["g02_tb"]["m50_snd"])
            g1_m = float(scored["shield"]["g01_tb"]["m50"])
            macro4 = round((g4_m + g3_m + g2_m + g1_m) / 4.0, 6)
            w30 = round((8.0 * g4_m + 12.0 * g3_m + 6.0 * g2_m + 4.0 * g1_m) / 30.0, 6)
        else:
            macro4 = None
            w30 = None
        scored["g04_s1_extra"] = {
            "short_med_rel_F_density_micro": smf_dm,
            "d2_over_d4": round(d2 / max(d4, 1e-12), 4),
            "m50_snd_median": round(float(np.median(vals)), 4),
            "m50_snd_loo_min": round(float(min(loo)), 4),
            "m50_snd_loo_max": round(float(max(loo)), 4),
            "macro4_m50": macro4,
            "weighted30_m50": w30,
        }
        arms_out[aid] = scored

        # Aggregate diagnostics (fixing min_max_poly_seen via min() over n_calls > 0 and < 999!)
        ds = {g: collections.Counter() for g in ("G04_TB", "G04_TA", "G04_SW", "SHIELD")}
        ps: Dict[str, Any] = collections.Counter()
        min_mp_vals: List[int] = []
        for it in items:
            grp = it["suite"] if it["suite"] in ("G04_TB", "G04_TA", "G04_SW") else "SHIELD"
            dg = raw_res[it["key"]]["diag"][aid]
            for dk, dv in dg["tracker"].items():
                if isinstance(dv, (int, np.integer)):
                    ds[grp][dk] += int(dv)
            if it["suite"] in ("G04_TB", "G04_TA"):
                prx = dg["proxy"]
                for pk, pv in prx.items():
                    if pk == "min_max_poly_seen":
                        if int(prx.get("n_calls", 0)) > 0 and int(pv) < 999:
                            min_mp_vals.append(int(pv))
                    elif isinstance(pv, (int, np.integer)):
                        ps[pk] += int(pv)
        ps_d = dict(ps)
        ps_d["min_max_poly_seen"] = min(min_mp_vals) if min_mp_vals else None
        diag_sum[aid] = {g: dict(c) for g, c in ds.items()}
        proxy_sum[aid] = ps_d

    # Exact parity arm vs Phase 0b & G03-S2a
    parity_aid = "s1b_0_parity" if "s1b_0_parity" in arms_out else ("s1_0_f3_parity" if "s1_0_f3_parity" in arms_out else None)
    parity: Dict[str, Any] = {}
    if parity_aid is not None:
        a0 = arms_out[parity_aid]
        s0 = a0["g04_tb_slices"]["all_8"]
        sr0 = p0b_f3["g04_tb_slices"]["all_8"]
        parity["g04_m50_snd_diff"] = round(float(s0["m50_snd"]) - float(sr0["m50_snd"]), 8)
        parity["g04_off50_snd_diff"] = round(float(s0["off50_snd"]) - float(sr0["off50_snd"]), 8)
        parity["g04_fr100_snd_diff"] = round(float(s0["fr100_snd"]) - float(sr0["fr100_snd"]), 8)
        parity["g04_tf1_snd_diff"] = round(float(s0["track_f1_snd"]) - float(sr0["track_f1_snd"]), 8)
        parity["g04_ta8_diff"] = round(float(a0["g04_ta_macro_8"]) - float(p0b_f3["g04_ta_macro_8"]), 8)
        if include_sweep:
            parity["g04_sweep_diff"] = int(a0["reverb_sweep"]["rest_fp"]) - int(p0b_f3["reverb_sweep"]["rest_fp"])
        if include_shield:
            g3_ref = g3_s2a["arms"]["g3s2_f3_frame_d15"]
            parity["g03_tb_m50_snd_diff"] = round(float(a0["shield"]["g03_tb"]["all_12"]["m50_snd"]) - float(g3_ref["g03_tb_slices"]["all_12"]["m50_snd"]), 8)
            parity["g02_tb_m50_snd_diff"] = round(float(a0["shield"]["g02_tb"]["m50_snd"]) - float(g3_ref["g02_tb"]["m50_snd"]), 8)
            parity["g01_tb_m50_diff"] = round(float(a0["shield"]["g01_tb"]["m50"]) - float(g3_ref["g01_tb"]["m50"]), 8)
            parity["g03_ta7_diff"] = round(float(a0["shield"]["g03_ta"]["ta7"]) - float(g3_ref["g03_ta_macro_7"]), 8)
            parity["g03_rest_diff"] = int(a0["shield"]["g03_ta"]["rest_fp"]) - int(g3_ref["g03_ta_rest_fp"])
            parity["g02_rest_diff"] = int(a0["shield"]["g02_ta"]["rest_fp"])
            parity["g01_rest_diff"] = int(a0["shield"]["g01_ta_a5"]["rest_fp"])

    # Paired WTL vs parity arm and Phase 0b B2
    paired: Dict[str, Any] = {}
    b2_map = {r["arrangement_id"]: float(r["m50_snd"]) for r in p0b_b2["g04_tb_per_item"]}
    aids_g4 = sorted(b2_map.keys())
    if parity_aid is not None:
        r0_map = {r["arrangement_id"]: float(r["m50_snd"]) for r in arms_out[parity_aid]["g04_tb_per_item"]}
        for aid, _ in arm_list:
            amap = {r["arrangement_id"]: float(r["m50_snd"]) for r in arms_out[aid]["g04_tb_per_item"]}
            if aid != parity_aid:
                paired[f"{aid}_vs_s0"] = ev_g04._paired_wtl([amap[x] for x in aids_g4], [r0_map[x] for x in aids_g4])
            paired[f"{aid}_vs_b2"] = ev_g04._paired_wtl([amap[x] for x in aids_g4], [b2_map[x] for x in aids_g4])

    # Evaluate re-scoped Entry 063 (`#480`) chassis gates per arm (deriving is_r1/is_r2a from cfg flags!)
    gates: Dict[str, Dict[str, bool]] = {}
    arm_kw_map = {a: dict(kw) for a, kw in arm_list}
    for aid, kw in arm_list:
        a = arms_out[aid]
        s = a["g04_tb_slices"]["all_8"]
        rd = a["g04_ta_rest"]
        kc = a["g04_ta_key_ctrls"]
        sh = a["shield"]
        sd = a["short_lt_40ms_detail"]
        is_r1 = bool(kw.get("use_r1_plate", False))
        is_r2a = bool(kw.get("use_r2a_restrike", False))
        g: Dict[str, bool] = {
            "g04_r0_exact": bool(a["r0_scale_inv_g04"].get("events_identical")) and bool(a["r0_scale_inv_g04"].get("tracks_exact")),
            "no_overlaps": int(a["same_pitch_overlaps"]) == 0,
            "no_nonpos": int(a["nonpos_dur"]) == 0,
            "g04_short_lt_40ms_0": int(sd["g04_short_lt_40ms"]) == 0,
            "short_lt_40ms_non_eof_0": int(sd["short_lt_40ms_non_eof"]) == 0,
            "short_lt_40ms_subset_preexist": bool(sd["subset_of_allowed_preexist"]),
            "g04_ded_rest_0": int(rd["dedicated_trap_fp"]) == 0 and int(rd["dedicated_trap_tot"]) == 35,
            "g04_mix_rest_0": int(rd["mixed_reverb_dedup_fp"]) == 0 and int(rd["mixed_reverb_dedup_tot"]) == 51,
            "m6_07_08_oct_0": int(kc["M6_07_ctrl_bright_single_no_oct"]["extra"]["oct_halluc_ev"]) == 0 and int(kc["M6_08_ctrl_solo_then_chord_no_oct"]["extra"]["oct_halluc_ev"]) == 0,
            "m7_08_nonreg": int(kc["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]["oct_halluc_ev"]) <= 1 and int(kc["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]["other_wrong_pitch_ev"]) <= 1 and _le_d(kc["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]["oct_halluc_dur_s"], 0.04),
            "m7_06_ok": bool(kc["M7_06_ctrl_staccato_restrike_no_merge"]["extra"]["non_merge_ge5_tp"]) if is_r2a else (int(kc["M7_06_ctrl_staccato_restrike_no_merge"]["extra"]["same_pitch_ev"]) >= 3),
            "m7_03_ok": (int(kc["M7_03_plate_overlap_m6dB_rt14"]["n_pred"]) == 3) if is_r1 else True,
            "m7_10_fp_le_1": int(kc["M7_10_ctrl_perc_bleed_sparse"]["extra"]["fp_ev"]) <= 1,
            "m1_08_fp_le_5": int(kc["M1_08_ctrl_2trk_mod_bed_only"]["extra"]["fp_ev"]) <= 5,
            "r0_06_ok": int(kc["R0_06_trap_clack_and_tremolo"]["extra"]["clack_ev"]) <= 1 and int(kc["R0_06_trap_clack_and_tremolo"]["extra"]["trem_ev"]) <= 3,
            "m2_04_off_ge_05": _ge_d(kc["M2_04_ctrl_hold_under_release"]["off50"], 0.50),
            "m3_05_k1": int(kc["M3_05_ctrl_linked_stack_1trk"]["k_hat"]) == 1,
            "m5_01_02_1": _ge_d(kc["M5_01_trap_slapback_mono_180ms"]["m50"], 1.0) and _ge_d(kc["M5_02_trap_slapback_pingpong_375ms"]["m50"], 1.0),
        }
        ta_map = {r["excerpt_id"]: r for r in a["g04_ta_all_rows"]}
        g["m5_03_04_1"] = _ge_d(ta_map["M5_03_restrike_260ms_ffff"]["m50"], 1.0) and _ge_d(ta_map["M5_04_restrike_500ms_ffmf"]["m50"], 1.0)
        if include_sweep:
            sw_fp = int(a["reverb_sweep"]["rest_fp"])
            g["sweep_ok"] = (sw_fp <= 1) if is_r1 else (sw_fp <= 6)
        if include_shield:
            g["g03_r0_exact"] = bool(a.get("r0_scale_inv_g03", {}).get("events_identical")) and bool(a.get("r0_scale_inv_g03", {}).get("tracks_exact"))
            g["g02_r0_exact"] = bool(a.get("r0_scale_inv_g02", {}).get("events_identical")) and bool(a.get("r0_scale_inv_g02", {}).get("tracks_exact"))
            g["g03_rest_0"] = int(sh["g03_ta"]["rest_fp"]) == 0 and int(sh["g03_ta"]["rest_tot"]) == 54
            g["g02_rest_0"] = int(sh["g02_ta"]["rest_fp"]) == 0 and int(sh["g02_ta"]["rest_tot"]) == 54
            g["g01_rest_0"] = int(sh["g01_ta_a5"]["rest_fp"]) == 0 and int(sh["g01_ta_a5"]["rest_tot"]) == 36
            g["g01_a5_sync_0"] = int(sh["g01_ta_a5"]["sync_ctrl_fp"]) == 0
            g3_m6 = sh["g03_ta"].get("m6_07_08_oct", {})
            g["g03_m6_07_08_oct_0"] = (len(g3_m6) == 2) and all(int(v.get("oct_halluc_ev", 99)) == 0 for v in g3_m6.values())
            g["g03_tb_nonreg"] = _ge_d(sh["g03_tb"]["all_12"]["m50_snd"], 0.2817)
            g["g03_ta7_nonreg"] = _ge_d(sh["g03_ta"]["ta7"], 0.7783)
            g["g02_tb_nonreg"] = _ge_d(sh["g02_tb"]["m50_snd"], 0.4475)
            g["g01_tb_nonreg"] = _ge_d(sh["g01_tb"]["m50"], 0.3982)
        g["ta8_nonreg"] = _ge_d(a["g04_ta_macro_8"], 0.7950)
        g["floor_m50"] = _ge_d(s["m50_snd"], 0.2500)
        g["floor_off50"] = _ge_d(s["off50_snd"], 0.0900)
        g["floor_fr100"] = _ge_d(s["fr100_snd"], 0.3800)
        g["floor_tf1"] = _ge_d(s["track_f1_snd"], 0.2200)
        g["cap_2trk_dens"] = _le_d(a["g04_tb_slices"]["2trk"]["density_micro"], 1.1500)
        g["cap_all8_dens"] = _le_d(s["density_micro"], 1.1000)
        gates[aid] = g

    sha_post = {k: sha256_file(p) for k, p in tracked_paths.items()}
    assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    f1_max = max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0)

    payload: Dict[str, Any] = {
        "schema": "g04_s1_results_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "wall_workers_s": wall_workers,
        "workers": nw,
        "arms_run": [a for a, _ in arm_list],
        "include_shield": include_shield,
        "include_sweep": include_sweep,
        "n_items": len(items),
        "blind_v4_queries_opened": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre,
        "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True,
        "n_shas_verified": len(sha_post),
        "shas_verified": sha_post,
        "f1_max_inv_delta": f1_max,
        "nonfinite_count": 0,
        "parity": parity,
        "paired_wtl": paired,
        "proxy_summary": proxy_sum,
        "diag_summary": diag_sum,
        "gates": gates,
        "arms": arms_out,
    }
    nf = int(ev_g04._check_nonfinite(payload))
    payload["nonfinite_count"] = nf
    assert nf == 0, f"Found {nf} non-finite values!"

    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / f"g04_{args.run_tag}_results.json"
    ev_p = out_dir / f"g04_{args.run_tag}_events.json"
    res_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    ev_dump = {it["key"]: raw_res[it["key"]]["events"] for it in items if it["suite"] in ("G04_TB", "G04_TA")}
    ev_p.write_text(json.dumps(ev_dump), encoding="utf-8")

    print(f"\n[SAVED] {res_p} ({res_p.stat().st_size} B, sha={sha256_file(res_p)})")
    print(f"[SAVED] {ev_p} ({ev_p.stat().st_size} B, sha={sha256_file(ev_p)})")
    print(f"[SHA] {len(sha_post)}/30 PRE==POST | [F1_INV] {f1_max} | [NF] {nf} | [C_FREE] {c_free_post} GB | [WALL] {payload['wall_s']}s")
    print(f"[PARITY] {json.dumps(parity)}")
    print(f"\n=== G04-{args.run_tag.upper()} SUMMARY ===")
    for aid, _ in arm_list:
        a = arms_out[aid]
        s = a["g04_tb_slices"]["all_8"]
        ex = a["g04_s1_extra"]
        rd = a["g04_ta_rest"]
        kc = a["g04_ta_key_ctrls"]
        sh = a["shield"]
        sw_s = f"{a['reverb_sweep']['rest_fp']}/{a['reverb_sweep']['rest_tot']}" if include_sweep else "-"
        g3s = f"G3={sh['g03_tb']['all_12']['m50_snd']:.4f}({sh['g03_ta']['rest_fp']}) G2={sh['g02_tb']['m50_snd']:.4f}({sh['g02_ta']['rest_fp']}) G1={sh['g01_tb']['m50']:.4f}({sh['g01_ta_a5']['rest_fp']})" if include_shield else ""
        n_ok = sum(gates[aid].values()); n_tot = len(gates[aid])
        print(
            f"  {aid:17s} | M50s={s['m50_snd']:.4f} Off={s['off50_snd']:.4f} Fr={s['fr100_snd']:.4f} TF1={s['track_f1_snd']:.4f} | "
            f"smF={ex['short_med_rel_F_density_micro']:.4f} d2/4={ex['d2_over_d4']:.3f} d=[{s.get('dens_min')},{s.get('dens_max')}] | "
            f"TA8={a['g04_ta_macro_8']:.4f} sw={sw_s} rest={rd['dedicated_trap_fp']}/{rd['mixed_reverb_dedup_fp']} | "
            f"M706={kc['M7_06_ctrl_staccato_restrike_no_merge']['extra']['same_pitch_ev']}(tp={kc['M7_06_ctrl_staccato_restrike_no_merge']['extra']['m50_tp']}) "
            f"M708={kc['M7_08_ctrl_single_pluck_no_oct_async']['extra']['oct_halluc_ev']}/{kc['M7_08_ctrl_single_pluck_no_oct_async']['extra']['oct_halluc_dur_s']:.3f}s "
            f"M703={kc['M7_03_plate_overlap_m6dB_rt14']['n_pred']} M707={kc['M7_07_strum_colocated_octaves']['m50']:.3f} | "
            f"{g3s} | gates={n_ok}/{n_tot}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
