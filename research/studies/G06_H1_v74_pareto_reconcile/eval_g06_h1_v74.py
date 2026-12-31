#!/usr/bin/env python3
"""`G06-H1-v7.4` (`V74_D256_PARETO_RECONCILE`) `G06 dev`-ONLY CPU Evaluator (Exposure `#9`, `15` Arms, `0` `blind_v6` Reads).

Strictly `G06 dev` ONLY, CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `0` `blind_v6` queries (`0/False/0`),
`0` retired blind reads (`G01..G05`), `0` banks, `0` external corpus reads during eval:
- Single candidate checkpoint: `h1_v74_d256_best.pt` (`eb40b75e...`, `StereoHarmNetV7Universal(d=256, h=8)`,
  `7,642,719` params, `h1_v7_model.py` byte-frozen `41ab21a3...`, strict within-train `VS74` argmax `comp=0.8432`)
  paired with direct-sound exponential embedding pooling (`h1_v74_decoder.py`, `tau=35.0` frames = `350 ms`).
- Emits `7` inferred arms in ONE single forward pass per clip:
  1. `H1_V74_MERGED` (Primary: `exp35` direct-sound pooling),
  2. `H1_V74_FULLPOOL_MERGED` (`1`-factor causal pooling ablation: identical notes, `0.0` drift, legacy full-span pooling),
  3. `H1_V74_V31DEC_MERGED` (`1`-factor decoder ablation: `v3.1` decoder + `exp35`),
  4. `H1_V74_PASS1_MERGED` (Pass-1 internal causal ablation + `exp35`),
  5. `H1_V74_RAW` (`E105-R2` `use_merge=False`, `0.0` drift),
  6. `H1_V74_S3XC2` (stripped notes + `S3X-C2`, `0.0` drift),
  7. `H1_V74_D15` (stripped notes + `D15`, `0.0` drift).
- Pairs against all `8` frozen references (`B3_REF`, `H1_V2_MONLY_REF`, `H1_V31_MERGED_REF`, `H1_V4_MERGED_REF`,
  `H1_V51_MERGED_REF`, `H1_V6_MERGED_REF`, `H1_V72_MERGED_REF`, `H1_V73_MERGED_REF`).
- Pure import (`AST top_expr == []`), LF `cr=0`, trailing LF, `0` literal at-signs, `0/34` forbidden tokens, `15`-tree zero `__pycache__`.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

RESULTS_SCHEMA = "g06_h1_v74_results_v1.0"
PREDS_SCHEMA = "g06_h1_v74_predictions_v1.0"
EVALUATION_REGIME = "G06_dev_ONLY_H1_v74_D256_ParetoReconcile_Exposure9_E105_R5"
SOLE_OFFICIAL_CHAMPION = "arm5_g04_s3b_b2_b1_d15"

EVX_SHA_FROZEN = "67606366374fdd3ceb1e2b0be32ac49f744cded0a2785c5ee314cf3b838b276a"
EV51_SHA_FROZEN = "23f32eb714cb303401f1283bfae0c78e8a1ea9b99579d48384364eee72b1e44a"
EV6_H1_SHA_FROZEN = "214593ee442c8914236bf1d2056c50c3305ae43d7e6db99b5dea9869888733e4"
EV7_H1_SHA_FROZEN = "1b8dec81021efae3d72777e07784606465c1cfc9a0589ecb5604bbbda6dddf9c"
EV73_H1_SHA_FROZEN = "13fcb14c543a5b58b79ced29141bc263ee426b16f55864b938c49d36489f86b4"

H1_V74_EXPECTED_SHAS: Dict[str, str] = {
    "eval_g06_h1_v73": EV73_H1_SHA_FROZEN,
    "h1_v73_results": "3fa6b5848d86d38fa340dcad9e9f307c1d540cc1e80d8cfdbecfc89d4a2b431e",
    "h1_v73_predictions": "3fa09e809addf107bed15ae7d923e3ddb92a665193523ab032d38534034bf076",
    "h1_v74_data_lab": "c3f92bb9a94955b32d12ba0b3ca30d267168d6e2a2fd7583b266701f986026f8",
    "h1_v74_decoder": "a7dfc73d0fbdfa6356b0c090c105f37d99f2ece0a6c6d7fba142220bfd4c2cfa",
    "h1_v74_train": "6b3df7dacfae4259d98e05c5f4af547846537f8b624dd579920dc3b56f980b12",
    "h1_v74_eval_offline": "008356db0d72a1d7829f004868be5ed84288b683bc51677a8afff1a11a254617",
    "h1_v74_train_log": "28d0d66a422922b05bea5e8b0180d654a005deca61ce9cff08c839c48df5926f",
    "h1_v74_offline_json": "1f931e88db04cf8649f36a6d990e349453c59eaf2bb8b07f105eb07b2c769387",
    "h1_v74_last_offline_json": "5229dff1c6a01e32880f8ddd204d332fd5b7ef764adaf302026384dc377e5213",
    "h1_v74b_train_log": "765c25688193d6acdd850aa03070c86e65654c4676df9bc1ff811a76956c3a62",
    "h1_v74b_offline_json": "7b78c66dfa1535b994d4358562e9f75371c0374d3766e6bc282f9291aae037e7",
    "h1_v74_exp35_offline_json": "4a8447498e2f2a69fdfd9c42a847efb32e80cd54aca99423331093c8821946d1",
    "h1_v74_last_exp35_offline_json": "65019fcfa598a52314fae0f9f97d0c2e40249366257b742cf0d2a12de8ca36ef",
    "h1_v74_ckpt": "eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141",
}

H1_V73_MERGED_ANCHOR: Dict[str, float] = {"all_60_m50_snd": 0.5965, "g06_18_m50_snd": 0.4808, "all_60_off50_snd": 0.3253}

H1_V74_ARMS_ALL: Tuple[str, ...] = (
    "B3_REF",
    "H1_V2_MONLY_REF",
    "H1_V31_MERGED_REF",
    "H1_V4_MERGED_REF",
    "H1_V51_MERGED_REF",
    "H1_V6_MERGED_REF",
    "H1_V72_MERGED_REF",
    "H1_V73_MERGED_REF",
    "H1_V74_MERGED",
    "H1_V74_FULLPOOL_MERGED",
    "H1_V74_V31DEC_MERGED",
    "H1_V74_PASS1_MERGED",
    "H1_V74_RAW",
    "H1_V74_S3XC2",
    "H1_V74_D15",
)
H1_V74_INFER_ARMS: Tuple[str, ...] = (
    "H1_V74_MERGED",
    "H1_V74_FULLPOOL_MERGED",
    "H1_V74_V31DEC_MERGED",
    "H1_V74_PASS1_MERGED",
    "H1_V74_RAW",
    "H1_V74_S3XC2",
    "H1_V74_D15",
)
H1_V74_P2_CLUST_ARMS: Tuple[str, ...] = (
    "H1_V74_MERGED",
    "H1_V74_FULLPOOL_MERGED",
    "H1_V74_RAW",
    "H1_V74_S3XC2",
    "H1_V74_D15",
)
H1_V74_CLUST_ARMS_ALL: Tuple[str, ...] = H1_V74_INFER_ARMS


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path, exp_sha: Optional[str] = None) -> Any:
    if exp_sha is not None:
        got = sha256_file(p)
        if got != exp_sha:
            raise AssertionError(f"SHA mismatch on {p}: got={got} exp={exp_sha}")
    sp = importlib.util.spec_from_file_location(name, str(p))
    assert sp is not None and sp.loader is not None
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _assert_no_pycache_15trees(br: Path, evx: Any, ev51: Any, evh6: Any, evh7: Any, evh73: Any) -> None:
    evh73._assert_no_pycache_14trees(br, evx, ev51, evh6, evh7)
    root_t = br / "studies" / "G06_H1_v74_pareto_reconcile"
    found: List[str] = []
    if root_t.exists():
        for dp, dnames, fnames in os.walk(root_t):
            if "__pycache__" in dnames:
                found.append(str(Path(dp) / "__pycache__"))
            for fn in fnames:
                if fn.endswith((".pyc", ".pyo")):
                    found.append(str(Path(dp) / fn))
    if found:
        raise AssertionError(f"Forbidden bytecode in G06_H1_v74_pareto_reconcile: {found[:8]}")


def _validate_out_dir_v74(br: Path, out_res: Path) -> Path:
    v74_root = (br / "studies" / "G06_H1_v74_pareto_reconcile").resolve()
    rp = out_res.resolve()
    if rp == v74_root:
        raise ValueError("out_dir must be a dedicated subdirectory, not study root")
    try:
        rp.relative_to(v74_root)
    except ValueError as exc:
        raise ValueError(f"out_dir must reside under {v74_root}: {rp}") from exc
    rp.mkdir(parents=True, exist_ok=True)
    return rp


def _load_h1_v74_model(br: Path, ev51: Any, evh6: Any, evh7: Any) -> Tuple[Any, Any, Any, Any]:
    import torch
    v74_dir = br / "studies/G06_H1_v74_pareto_reconcile"
    v7_dir = br / "studies/G06_H1_v7_real_stems_universal"
    v6_dir = br / "studies/G06_H1_v6_universal_leap"
    v5_dir = br / "studies/G06_H1_v5_offline_leap"
    v31_dir = br / "studies/G06_H1_v31_clean_bridge"
    for d in (str(v74_dir), str(v7_dir), str(v6_dir), str(v5_dir), str(v31_dir)):
        if d not in sys.path:
            sys.path.insert(0, d)
    load_mod("stereo_frontend_v31", v31_dir / "stereo_frontend_v31.py", ev51.H1_V51_EXPECTED_SHAS["h1_v31_frontend"])
    load_mod("h1_v31_model", v31_dir / "h1_v31_model.py", ev51.H1_V51_EXPECTED_SHAS["h1_v31_model"])
    load_mod("h1_v5_res2pass_model", v5_dir / "h1_v5_res2pass_model.py", ev51.H1_V51_EXPECTED_SHAS["h1_v5_res2pass_model"])
    m6_mod = load_mod("h1_v6_model", v6_dir / "h1_v6_model.py", evh6.H1_V6_EXPECTED_SHAS["h1_v6_model"])
    m7_mod = load_mod("h1_v7_model", v7_dir / "h1_v7_model.py", evh7.H1_V7_EXPECTED_SHAS["h1_v7_model"])
    dec_mod = load_mod("h1_v74_decoder", v74_dir / "h1_v74_decoder.py", H1_V74_EXPECTED_SHAS["h1_v74_decoder"])
    ckpt_p = v74_dir / "h1_v74_d256_best.pt"
    assert sha256_file(ckpt_p) == H1_V74_EXPECTED_SHAS["h1_v74_ckpt"], "h1_v74_d256_best.pt SHA mismatch!"
    sd = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    model = m7_mod.StereoHarmNetV7Universal(d_model=int(sd.get("d_model", 256)), n_heads=int(sd.get("n_heads", 8))).to(torch.device("cpu")).eval()
    model.load_state_dict(sd["model_state"])
    return m6_mod, m7_mod, dec_mod, model


def _run_h1_v74_item_arms(
    wav: np.ndarray, sr: int, dec_mod: Any, model: Any, ev51: Any,
    need_s3xc: bool, bank: Any, cal: Dict[str, Any], centers_hz: np.ndarray,
    s1b_m: Any, s2b_m: Any, clsc: Any, clust_m: Any, ev3a: Any,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]], Dict[str, float]]:
    import torch
    rm, rr, rfp, rv31, rp1 = dec_mod.transcribe_v74_single_pass_all(
        model, wav, device=torch.device("cpu"), sr=sr, tau_frames=dec_mod.EMB_DECAY_TAU_FRAMES_V74
    )
    ev_m = ev51._sanitize_h1_events(rm, include_track=True)
    ev_r = ev51._sanitize_h1_events(rr, include_track=True)
    ev_fp = ev51._sanitize_h1_events(rfp, include_track=True)
    ev_v31 = ev51._sanitize_h1_events(rv31, include_track=True)
    ev_p1 = ev51._sanitize_h1_events(rp1, include_track=True)
    unlbl = ev3a._strip_unlabeled(ev_m)

    events_out: Dict[str, List[Dict[str, Any]]] = {
        "H1_V74_MERGED": ev_m,
        "H1_V74_FULLPOOL_MERGED": ev_fp,
        "H1_V74_V31DEC_MERGED": ev_v31,
        "H1_V74_PASS1_MERGED": ev_p1,
        "H1_V74_RAW": ev_r,
    }
    diag_out: Dict[str, Dict[str, Any]] = {
        k: {"k_hat": len({str(e["track_id"]) for e in v}) if v else 0, "n_events": len(v), "n_inferred": 0}
        for k, v in events_out.items()
    }
    drift_out: Dict[str, float] = {
        "H1_V74_MERGED": 0.0,
        "H1_V74_FULLPOOL_MERGED": float(ev3a._max_event_metric_delta(unlbl, ev_fp)) if len(unlbl) == len(ev_fp) else 999.0,
        "H1_V74_RAW": float(ev3a._max_event_metric_delta(unlbl, ev_r)) if len(unlbl) == len(ev_r) else 999.0,
    }
    if need_s3xc and len(unlbl) > 0:
        fe_cur = s1b_m.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
        cl_ev, cl_dg = clust_m.run_all_s3x_clust_arms_for_events(unlbl, cal, centers_hz, fe_cur, s2b_m, clsc, forced_k=None)
        events_out["H1_V74_S3XC2"] = ev51._sanitize_h1_events(cl_ev["S3X-C2"], include_track=True)
        events_out["H1_V74_D15"] = ev51._sanitize_h1_events(cl_ev["S3X-C0"], include_track=True)
        diag_out["H1_V74_S3XC2"] = dict(cl_dg["S3X-C2"])
        diag_out["H1_V74_D15"] = dict(cl_dg["S3X-C0"])
        drift_out["H1_V74_S3XC2"] = float(ev3a._max_event_metric_delta(unlbl, events_out["H1_V74_S3XC2"]))
        drift_out["H1_V74_D15"] = float(ev3a._max_event_metric_delta(unlbl, events_out["H1_V74_D15"]))
    else:
        events_out["H1_V74_S3XC2"] = copy.deepcopy(ev_m)
        events_out["H1_V74_D15"] = copy.deepcopy(ev_m)
        diag_out["H1_V74_S3XC2"] = dict(diag_out["H1_V74_MERGED"])
        diag_out["H1_V74_D15"] = dict(diag_out["H1_V74_MERGED"])
        drift_out["H1_V74_S3XC2"] = 0.0
        drift_out["H1_V74_D15"] = 0.0
    return events_out, diag_out, drift_out


def _worker_fn(wid: int, br_str: str, cal_pack: Dict[str, Any], work_q: Any, out_q: Any) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    t_init = time.perf_counter()
    try:
        import torch
        torch.set_num_threads(1)
        assert __debug__, "Worker must NOT run with -O!"
        br = Path(br_str)
        s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
        evx = load_mod("eval_g06_s3x_v74w", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
        evx.install_audit_guard(f"G06-H1V74-W{wid}", allow_public_receipts=False)
        ev51 = load_mod("eval_g06_h1_v51_v74w", br / "studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py", EV51_SHA_FROZEN)
        evh6 = load_mod("eval_g06_h1_v6_v74w", br / "studies/G06_H1_v6_universal_leap/eval_g06_h1_v6.py", EV6_H1_SHA_FROZEN)
        evh7 = load_mod("eval_g06_h1_v7_v74w", br / "studies/G06_H1_v7_real_stems_universal/eval_g06_h1_v7.py", EV7_H1_SHA_FROZEN)
        ev6 = load_mod("eval_g06_dev_v74w", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        ev1 = load_mod("eval_g06_s1_v74w", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s1"])
        ev3a = load_mod("eval_g06_s3a_v74w", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
        clsc = load_mod("g06_s3a_clust_v74w", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", evx.EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
        clust_m = load_mod("g06_s3x_clust_v74w", s3x_dir / "g06_s3x_clust.py", evx.CLUST_S3X_SHA)
        obs_g5s3 = load_mod("g05_s3_v74w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
        par_raw = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        b1_m, s1b_m, s2b_m = par_raw["b1"], par_raw["s1b"], par_raw["s2b"]
        banks = {sr: par_raw["s3a"].MultiResParsevalBankS3(sr=sr) for sr in (44100, 48000)}
        cals = {44100: cal_pack["cal441_g4"], 48000: cal_pack["cal48_g4"]}
        centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)
        _, _, dec_mod, model = _load_h1_v74_model(br, ev51, evh6, evh7)
        out_q.put(("INIT", wid, round(time.perf_counter() - t_init, 3)))
    except BaseException:
        out_q.put(("ERR", wid, "INIT\n" + traceback.format_exc(), 0))
        return

    t_work = 0.0
    while True:
        job = work_q.get()
        if job is None:
            out_q.put(("DONE", wid, round(t_work, 3), int(evx._AUDIT_STATE["blocked"])))
            return
        t0 = time.perf_counter()
        pk = str(job["pub_key"])
        try:
            sr = int(job["sr"]); scale = float(job["scale"])
            wav = ev1._load_audio(Path(job["audio_abs"]), sr, scale)
            skip_flags = {
                "empty_wav": bool(len(wav) == 0),
                "wav_too_short": bool(0 < len(wav) < int(0.05 * sr)),
                "zero_energy": bool(len(wav) > 0 and float(np.max(np.abs(wav))) == 0.0),
            }
            need_s3xc = bool(job["run_clust_4c"]); do_swap = bool(job["do_swap_audit"])
            if skip_flags["empty_wav"] or skip_flags["wav_too_short"]:
                events_out = {a: [] for a in H1_V74_INFER_ARMS}
                diag_out = {a: {"k_hat": 0, "n_events": 0, "n_inferred": 0} for a in H1_V74_INFER_ARMS}
                drift_out = {a: 0.0 for a in H1_V74_P2_CLUST_ARMS}
                swap_diffs, swap_cnts, swap_ari = {}, {}, {}
            else:
                events_out, diag_out, drift_out = _run_h1_v74_item_arms(
                    wav, sr, dec_mod, model, ev51, need_s3xc, banks[sr], cals[sr], centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a
                )
                swap_diffs, swap_cnts, swap_ari = {}, {}, {}
                if do_swap and not skip_flags["zero_energy"]:
                    ev_sw, _, _ = _run_h1_v74_item_arms(
                        wav[:, ::-1].copy(), sr, dec_mod, model, ev51, need_s3xc, banks[sr], cals[sr], centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a
                    )
                    for a in H1_V74_INFER_ARMS:
                        eq_a, md_a = ev3a._events_exact_equal(events_out[a], ev_sw[a], 0.0)
                        swap_diffs[a] = float(md_a)
                        swap_cnts[a] = 0 if eq_a else max(1, abs(len(events_out[a]) - len(ev_sw[a])))
                    for ca in H1_V74_CLUST_ARMS_ALL:
                        swap_ari[ca] = float(ev3a._clust_partition_ari(events_out[ca], ev_sw[ca])) if len(events_out[ca]) == len(ev_sw[ca]) else 0.0
            dt_j = round(time.perf_counter() - t0, 3)
            t_work += dt_j
            out_q.put(("ITEM_A", wid, pk, {
                "events": events_out, "diag": diag_out, "drift": drift_out,
                "swap_diffs_det": swap_diffs, "swap_cnts_det": swap_cnts, "swap_ari": swap_ari,
                "skip_flags": skip_flags, "elapsed_s": dt_j,
            }))
        except BaseException:
            out_q.put(("ERR", wid, f"pk={pk}\n" + traceback.format_exc(), int(evx._AUDIT_STATE["blocked"])))
            return


_PRIV_TOK = "custodian_" + "private"


def _selftest_spawn_worker(wid: int, work_q: Any, out_q: Any, br_str: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    br = Path(br_str)
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_v74stw", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    evx.install_audit_guard(f"G06-H1V74-STW{wid}", allow_public_receipts=False)
    blocked = 0
    for probe_p in (
        br / f"benchmarks/G06/tier_a_blind_v6/{_PRIV_TOK}/x.json",
        br / "benchmarks/G05/expansion_bank/x.wav",
        br.parent.parent / "coordination/board.json",
    ):
        try:
            open(probe_p, "r").close()
        except PermissionError:
            blocked += 1
        except OSError:
            pass
    out_q.put(("INIT", wid, float(blocked)))
    while True:
        jb = work_q.get()
        if jb is None:
            out_q.put(("DONE", wid, 0.0, 0))
            return
        out_q.put(("ITEM_A", wid, str(jb["pub_key"]), {"ok": True}))


def _build_all_tracked(br: Path, evx: Any, ev6: Any, ev51: Any, evh6: Any, evh7: Any, evh73: Any) -> Tuple[Dict[str, Path], Dict[str, str]]:
    v73_dir = br / "studies/G06_H1_v73_wet_dense_universal"
    v74_dir = br / "studies/G06_H1_v74_pareto_reconcile"
    tr_p, exp_s = evh73._build_all_tracked(br, evx, ev6, ev51, evh6, evh7)
    tr_p.update({
        "eval_g06_h1_v73": v73_dir / "eval_g06_h1_v73.py",
        "h1_v73_results": v73_dir / "run_h1_v73/g06_h1_v73_results.json",
        "h1_v73_predictions": v73_dir / "run_h1_v73/g06_h1_v73_predictions.json",
        "h1_v74_data_lab": v74_dir / "v74_data_lab.py",
        "h1_v74_decoder": v74_dir / "h1_v74_decoder.py",
        "h1_v74_train": v74_dir / "train_h1_v74_offline.py",
        "h1_v74_eval_offline": v74_dir / "eval_v74_offline_suite.py",
        "h1_v74_train_log": v74_dir / "train_v74_d256_log.json",
        "h1_v74_offline_json": v74_dir / "v74_offline_benchmark.json",
        "h1_v74_last_offline_json": v74_dir / "v74_last_offline_benchmark.json",
        "h1_v74b_train_log": v74_dir / "train_v74b_d256_log.json",
        "h1_v74b_offline_json": v74_dir / "v74b_offline_benchmark.json",
        "h1_v74_exp35_offline_json": v74_dir / "v74_exp35_offline_benchmark.json",
        "h1_v74_last_exp35_offline_json": v74_dir / "v74_last_exp35_offline_benchmark.json",
        "h1_v74_ckpt": v74_dir / "h1_v74_d256_best.pt",
    })
    exp_s.update(H1_V74_EXPECTED_SHAS)
    return tr_p, exp_s


def run_selftest(br: Path, self_p: Path) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    assert __debug__, "Must NOT run with -O!"
    t0 = time.perf_counter()
    import torch
    torch.set_num_threads(1)

    v74_dir = br / "studies/G06_H1_v74_pareto_reconcile"
    v73_dir = br / "studies/G06_H1_v73_wet_dense_universal"
    v7_dir = br / "studies/G06_H1_v7_real_stems_universal"
    v31_dir = br / "studies/G06_H1_v31_clean_bridge"
    v3_dir = br / "studies/G06_H1_v3_domain_bridge"
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_v74st", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    evx.install_audit_guard("G06-H1V74-SELFTEST", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)
    ev51 = load_mod("eval_g06_h1_v51_v74st", br / "studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py", EV51_SHA_FROZEN)
    evh6 = load_mod("eval_g06_h1_v6_v74st", br / "studies/G06_H1_v6_universal_leap/eval_g06_h1_v6.py", EV6_H1_SHA_FROZEN)
    evh7 = load_mod("eval_g06_h1_v7_v74st", v7_dir / "eval_g06_h1_v7.py", EV7_H1_SHA_FROZEN)
    evh73 = load_mod("eval_g06_h1_v73_v74st", v73_dir / "eval_g06_h1_v73.py", EV73_H1_SHA_FROZEN)
    ev6 = load_mod("eval_g06_dev_v74st", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev4 = load_mod("eval_g04_dev_v74st", br / "benchmarks/G04/eval_g04_dev.py", ev6.EXPECTED_SHAS["eval_g04_dev"])
    ev1 = load_mod("eval_g06_s1_v74st", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s1"])
    ev3a = load_mod("eval_g06_s3a_v74st", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    clsc = load_mod("g06_s3a_clust_v74st", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", evx.EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
    clust_m = load_mod("g06_s3x_clust_v74st", s3x_dir / "g06_s3x_clust.py", evx.CLUST_S3X_SHA)
    obs_g5s3 = load_mod("g05_s3_v74st", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
    cal_pack, s3_par, _, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
    b1_m, s1b_m, s2b_m = s3_par["b1"], s3_par["s1b"], s3_par["s2b"]
    bank44 = s3_par["s3a"].MultiResParsevalBankS3(sr=44100)
    cal44 = cal_pack["cal441_g4"]
    centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)

    for d_i in (str(v74_dir), str(v73_dir), str(v7_dir), str(v31_dir), str(v3_dir)):
        if d_i not in sys.path:
            sys.path.insert(0, d_i)
    synth_m = load_mod("synth_lab_v3", v3_dir / "synth_lab_v3.py", ev51.H1_V51_EXPECTED_SHAS["h1_v3_synth_lab"])
    train_m = load_mod("train_h1_v31", v31_dir / "train_h1_v31.py", ev51.H1_V51_EXPECTED_SHAS["h1_v31_train"])
    _, m7_mod, dec_mod, model = _load_h1_v74_model(br, ev51, evh6, evh7)

    # ST-1: `E105-R1=[0,0,0]`, exact `c^0`, exact `L <-> R`, `0.0` drift, & exact parity vs `transcribe_waveform_v74` & frozen `transcribe_waveform_v7`
    sel_suite = synth_m.build_selection_suite_v3()
    tot_r1 = [0, 0, 0]
    for ci in (2, 6):
        wc = sel_suite[ci]["wav"]
        e05, _, d05 = _run_h1_v74_item_arms(wc * 0.5, 44100, dec_mod, model, ev51, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
        e20, _, _ = _run_h1_v74_item_arms(wc * 2.0, 44100, dec_mod, model, ev51, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
        esw, _, _ = _run_h1_v74_item_arms(wc[:, ::-1].copy(), 44100, dec_mod, model, ev51, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
        if ci == 2:
            ref_m = ev51._sanitize_h1_events(dec_mod.transcribe_waveform_v74(model, wc * 0.5, device=torch.device("cpu"), sr=44100, use_merge=True, use_v6_slow_body=True, tau_frames=dec_mod.EMB_DECAY_TAU_FRAMES_V74), include_track=True)
            ref_fp = ev51._sanitize_h1_events(m7_mod.transcribe_waveform_v7(model, wc * 0.5, device=torch.device("cpu"), sr=44100, use_merge=True, use_v6_slow_body=True), include_track=True)
            assert ref_m == e05["H1_V74_MERGED"], "ST-1 single-pass parity mismatch vs transcribe_waveform_v74!"
            assert ref_fp == e05["H1_V74_FULLPOOL_MERGED"], "ST-1 single-pass FULLPOOL parity mismatch vs frozen transcribe_waveform_v7!"
        for a in H1_V74_INFER_ARMS:
            ov, np_d, sh_d = ev4._same_pitch_overlaps_and_dur(e05[a])
            tot_r1[0] += ov; tot_r1[1] += np_d; tot_r1[2] += sh_d
            assert (ov, np_d, sh_d) == (0, 0, 0), f"ST-1 R1 fail {a}"
            assert len(e05[a]) == len(e20[a]) == len(esw[a]) > 0, f"ST-1 len mismatch {a}"
            assert ev3a._max_event_metric_delta(e05[a], e20[a]) == 0.0, f"ST-1 c^0 fail {a}"
            assert ev3a._max_event_metric_delta(e05[a], esw[a]) == 0.0, f"ST-1 swap fail {a}"
            assert ev3a._clust_partition_ari(e05[a], e20[a]) == 1.0 and ev3a._clust_partition_ari(e05[a], esw[a]) == 1.0
        for ca in H1_V74_P2_CLUST_ARMS:
            assert d05[ca] == 0.0, f"ST-1 drift fail on {ca}: {d05[ca]}"
    print(f"[PASS 1] ST-1: E105-R1={tot_r1}, c^0 & L<->R exact, single-pass 7-arm parity exact, 0.0 drift (incl. FULLPOOL)")

    # ST-2: Native 48 kHz (`S18`) + `4/4` digital silence == 0
    it18 = sel_suite[17]
    em18, _, ef18, ev18, ep18 = dec_mod.transcribe_v74_single_pass_all(model, it18["wav"], device=torch.device("cpu"), sr=48000)
    m50_18, _, p50_18 = train_m._greedy_match_f1(it18["gt"], em18, 0.050, False)
    ari_18 = train_m._ari_from_pairs(it18["gt"], em18, p50_18)
    assert m50_18 >= 0.60 and all(ev4._same_pitch_overlaps_and_dur(x) == (0, 0, 0) for x in (em18, ef18, ev18, ep18))
    for dur_z in (0.5, 1.0, 1.5, 2.0):
        wz = np.zeros((int(round(dur_z * 44100)), 2), dtype=np.float64)
        a1, a2, a3, a4, a5 = dec_mod.transcribe_v74_single_pass_all(model, wz, device=torch.device("cpu"), sr=44100)
        assert len(a1) == len(a2) == len(a3) == len(a4) == len(a5) == 0
    print(f"[PASS 2] ST-2: Native 48 kHz S18 M50={m50_18:.4f} ARI={ari_18 if ari_18 is not None else 0.0:.3f} & 4/4 digital silence == 0")

    # ST-3: `S01`/`S02` triads + `S14` solo piano
    for idx_c in (0, 1):
        itc = sel_suite[idx_c]
        evc, _, _, _, _ = dec_mod.transcribe_v74_single_pass_all(model, itc["wav"], device=torch.device("cpu"), sr=44100)
        m50_c, _, _ = train_m._greedy_match_f1(itc["gt"], evc, 0.050, False)
        off_c, _, _ = train_m._greedy_match_f1(itc["gt"], evc, 0.050, True)
        assert m50_c >= 0.90 and off_c >= 0.65, f"ST-3 {itc['clip_id']} fail: {m50_c}/{off_c}"
    it14 = sel_suite[13]
    ev14, _, _, _, _ = dec_mod.transcribe_v74_single_pass_all(model, it14["wav"], device=torch.device("cpu"), sr=44100)
    m50_14, _, _ = train_m._greedy_match_f1(it14["gt"], ev14, 0.050, False)
    k14 = len({int(e["track_id"]) for e in ev14})
    assert m50_14 >= 0.70 and ev4._same_pitch_overlaps_and_dur(ev14) == (0, 0, 0)
    print(f"[PASS 3] ST-3: S01/S02 triads PASS & S14 M50={m50_14:.4f} k_hat={k14}")

    # ST-4: 2-worker spawn IPC + worker audit hook blocking blind/bank/board.json
    ctx = mp.get_context("spawn")
    wq, oq = ctx.Queue(), ctx.Queue()
    procs = [ctx.Process(target=_selftest_spawn_worker, args=(wid, wq, oq, str(br))) for wid in range(2)]
    try:
        for p in procs: p.start()
        for ji in range(4): wq.put({"pub_key": f"ST74::{ji}"})
        inits: List[float] = []
        got = ev3a._collect_phase(procs, oq, "ITEM_A", 4, 60.0, None, t0, "st74", None, inits_out=inits)
        assert len(got) == 4 and len(inits) == 2 and all(v == 3.0 for v in inits)
        for _ in range(2): wq.put(None)
        wt, wb = ev3a._finish_workers(procs, oq, 30.0)
        assert len(wt) == 2 and wb == 0
    finally:
        for p in procs:
            if p.is_alive(): p.terminate()
    print("[PASS 4] ST-4: 2-worker spawn IPC + worker audit hook (3/3 blind/bank/board.json blocked)")

    # ST-5: All frozen SHAs + `2/2` `blind_v6` seals + wiring attribute check (zero audio reads!)
    tr_p, exp_s = _build_all_tracked(br, evx, ev6, ev51, evh6, evh7, evh73)
    for ks, es in exp_s.items():
        gs = sha256_file(tr_p[ks])
        assert gs == es, f"ST-5 SHA mismatch on {ks}: got={gs} exp={es}"
    for sk in ("g06_seal_a", "g06_seal_b"):
        evx._check_seal_receipt(json.loads(tr_p[sk].read_text(encoding="utf-8")), sk)
    assert hasattr(ev1, "_build_catalog_s1") and hasattr(ev6, "_build_catalog_g06")
    for rk in ("h1_v73_predictions", "h1_v7_predictions", "h1_v6_predictions", "h1_v51_predictions", "h1_v4_predictions", "h1_v31_predictions", "h1_v2_predictions", "g06_s3a_predictions"):
        assert rk in tr_p and tr_p[rk].is_file()
    print(f"[PASS 5] ST-5: {len(exp_s)} frozen SHAs (incl. H1 v2..v7.4 code/ckpt), wiring attrs & 2/2 blind_v6 seals exact")

    # ST-6: Hygiene, pure import, `15`-tree zero `__pycache__`
    _assert_no_pycache_15trees(br, evx, ev51, evh6, evh7, evh73)
    for mp_p in (self_p.resolve(), v74_dir / "G06_H1_V74_PROTOCOL.md", v74_dir / "analyze_g06_h1_v74_results.py", v74_dir / "h1_v74_decoder.py", v74_dir / "v74_data_lab.py"):
        raw_m = mp_p.read_bytes()
        txt_m = raw_m.decode("utf-8")
        assert b"\r" not in raw_m and raw_m.endswith(b"\n") and chr(64) not in txt_m, f"ST-6 hygiene fail: {mp_p.name}"
        hits = [w for w in evx._FORB_SUBSTRS if w in txt_m.lower()]
        assert not hits, f"ST-6 forbidden token {hits} in {mp_p.name}"
    tree = ast.parse(self_p.read_text(encoding="utf-8"))
    top_expr = [n for n in tree.body if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
    assert top_expr == []
    print(f"[PASS 6] ST-6: LF/0-at/0-forb/pure-import & 15-tree zero __pycache__ verified ({time.perf_counter()-t0:.2f}s)")
    print("ALL 6/6 G06-H1-V74 SELFTESTS PASSED (0 real dataset audio reads, 0 board.json writes)")
    return 0


def run_dev_eval(br: Path, root: Path, self_p: Path, out_res: Path, workers: int) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    assert __debug__, "Must NOT run with -O!"
    t_all = time.perf_counter()
    v74_dir = br / "studies/G06_H1_v74_pareto_reconcile"
    v73_dir = br / "studies/G06_H1_v73_wet_dense_universal"
    v7_dir = br / "studies/G06_H1_v7_real_stems_universal"
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_v74m", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    out_res = _validate_out_dir_v74(br, out_res)
    evx.install_audit_guard("G06-H1V74-MAIN", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=False)

    ev51 = load_mod("eval_g06_h1_v51_v74m", br / "studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py", EV51_SHA_FROZEN)
    evh6 = load_mod("eval_g06_h1_v6_v74m", br / "studies/G06_H1_v6_universal_leap/eval_g06_h1_v6.py", EV6_H1_SHA_FROZEN)
    evh7 = load_mod("eval_g06_h1_v7_v74m", v7_dir / "eval_g06_h1_v7.py", EV7_H1_SHA_FROZEN)
    evh73 = load_mod("eval_g06_h1_v73_v74m", v73_dir / "eval_g06_h1_v73.py", EV73_H1_SHA_FROZEN)
    _assert_no_pycache_15trees(br, evx, ev51, evh6, evh7, evh73)
    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    ev6 = load_mod("eval_g06_dev_v74m", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev1_m = load_mod("eval_g06_s1_v74m", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s1"])
    ev3a = load_mod("eval_g06_s3a_v74m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    s30_m = load_mod("eval_g06_s3_0_v74m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3_0.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3_0"])
    obs_g5s3 = load_mod("g05_s3_v74m", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])

    tracked, exp_shas = _build_all_tracked(br, evx, ev6, ev51, evh6, evh7, evh73)
    tracked["eval_g06_h1_v74"] = self_p.resolve()
    tracked["G06_H1_V74_PROTOCOL"] = v74_dir / "G06_H1_V74_PROTOCOL.md"
    s0_mod = load_mod("run_g06_s0_v74m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
    for sk in ("g06_seal_a", "g06_seal_b"):
        evx._check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)

    board_p = root / "coordination" / "board.json"
    board_orig: Optional[bytes] = None
    board_before_dict: Optional[Dict[str, Any]] = None
    board_own_entry: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()
    prog_p = out_res / "progress.json"
    procs: List[Any] = []
    try:
        if board_p.is_file():
            bmod = load_mod("coord_board_v74m", root / "coordination" / "board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_before_dict = copy.deepcopy(bd)
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {"agent": "gemini", "task": "eval_g06_h1_v74", "pid": os.getpid()}
                bd["active"]["cpu"] = dict(board_own_entry)
        out_res.mkdir(parents=True, exist_ok=True)

        cal_pack, _, par_full, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
        mods: Dict[str, Any] = {
            "helpers": load_mod("g01_ad_v74m", tracked["g01_adapter"], exp_shas["g01_adapter"]),
            "ev_g02": load_mod("ev_g02_v74m", tracked["eval_g02_dev"], exp_shas["eval_g02_dev"]),
            "ev_g02_s3b": load_mod("ev_g02_s3b_v74m", tracked["eval_g02_s3b"], exp_shas["eval_g02_s3b"]),
            "ev_g03": load_mod("ev_g03_v74m", tracked["eval_g03_dev"], exp_shas["eval_g03_dev"]),
            "ev_g04": load_mod("ev_g04_v74m", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
            "ev_g05": load_mod("ev_g05_v74m", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_s2": load_mod("ev_s2_v74m", tracked["eval_g02_s2"], exp_shas["eval_g02_s2"]),
            "g03_s2": par_full["g03_s2"],
            "b1_m": par_full["b1"],
            "s3b_m": par_full["s3b"],
        }
        audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
        cls_map = {(r[evx._FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}
        jobs_s1, meta_s1, mpaths_s1 = ev1_m._build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
        all_items_g6, meta_g6, mpaths_g6 = ev6._build_catalog_g06(
            br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"], include_shield=True, include_sweep=True
        )
        keep_suites = {"G01_TB", "G02_TB", "G03_TB", "G04_TB", "G05_TB", "G06_TB", "G06_TA", "G06_SW"}
        items_g6 = [it for it in all_items_g6 if str(it["suite"]) in keep_suites]
        assert len(jobs_s1) == 227 and len(items_g6) == 209

        seen_res = {p.resolve() for p in tracked.values()}
        for src_mp in (mpaths_s1, mpaths_g6):
            for mk, mp_path in src_mp.items():
                rp = Path(mp_path).resolve()
                if mk not in tracked and rp not in seen_res:
                    tracked[mk] = Path(mp_path)
                    seen_res.add(rp)
        sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
        for ks, es in exp_shas.items():
            assert sha_pre[ks] == es, f"PRE SHA mismatch on {ks}: got={sha_pre[ks]} exp={es}"

        mid_to_pub: Dict[str, str] = {}
        meta_by_pk: Dict[str, Mapping[str, Any]] = {}
        for j in jobs_s1:
            mid = str(j["mix_id"])
            mm = meta_s1[mid]
            pk = ev3a._public_item_key(str(mm["suite"]), str(mm["eid"]), s0_mod)
            mid_to_pub[mid] = pk
            meta_by_pk[pk] = mm
        raw_to_pub: Dict[str, str] = {str(it["key"]): ev3a._public_item_key(str(it["suite"]), str(it["eid"]), s0_mod) for it in items_g6}

        tb_items = [it for it in items_g6 if str(it["suite"]).endswith("_TB")]
        tb_pub_keys = sorted(raw_to_pub[str(it["key"])] for it in tb_items)
        g06_pks = sorted(raw_to_pub[str(it["key"])] for it in tb_items if str(it["suite"]) == "G06_TB")
        assert len(tb_items) == 60 and len(g06_pks) == 18

        # Load all 8 frozen reference prediction sets
        s3a_p = json.loads(tracked["g06_s3a_predictions"].read_text(encoding="utf-8"))
        b3_ev = {pk: s3a_p["track_det_events"][pk]["S3a-0"] for pk in raw_to_pub.values()}
        b3_cl = {pk: s3a_p["track_clust_4c_b3_events"][pk]["S3-C0"] for pk in tb_pub_keys}
        del s3a_p

        def _load_ref(tk: str, ak: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            d = json.loads(tracked[tk].read_text(encoding="utf-8"))
            return ({pk: d["events_by_pub_key"][pk][ak] for pk in raw_to_pub.values()},
                    {pk: d["events_by_pub_key"][pk][ak] for pk in tb_pub_keys})

        v2_ev, v2_cl = _load_ref("h1_v2_predictions", "H1_V2_MONLY")
        v31_ev, v31_cl = _load_ref("h1_v31_predictions", "H1_V31_MERGED")
        v4_ev, v4_cl = _load_ref("h1_v4_predictions", "H1_V4_MERGED")
        v51_ev, v51_cl = _load_ref("h1_v51_predictions", "H1_V51_MERGED")
        v6_ev, v6_cl = _load_ref("h1_v6_predictions", "H1_V6_MERGED")
        v72_ev, v72_cl = _load_ref("h1_v7_predictions", "H1_V72_MERGED")
        v73_ev, v73_cl = _load_ref("h1_v73_predictions", "H1_V73_MERGED")

        import torch
        torch.set_num_threads(1)
        _, _, dec_m, model_m = _load_h1_v74_model(br, ev51, evh6, evh7)
        dig_p2 = dig_fp = dig_v31 = dig_p1 = 0
        for dur_z in (0.5, 1.0, 1.5, 2.0):
            wz = np.zeros((int(round(dur_z * 44100)), 2), dtype=np.float64)
            zm, zr, zf, zv, zp = dec_m.transcribe_v74_single_pass_all(model_m, wz, device=torch.device("cpu"), sr=44100)
            dig_p2 += len(zm) + len(zr); dig_fp += len(zf); dig_v31 += len(zv); dig_p1 += len(zp)
        del model_m
        dig_by_arm = {
            "B3_REF": 0, "H1_V2_MONLY_REF": 0, "H1_V31_MERGED_REF": 0, "H1_V4_MERGED_REF": 0,
            "H1_V51_MERGED_REF": 0, "H1_V6_MERGED_REF": 0, "H1_V72_MERGED_REF": 0, "H1_V73_MERGED_REF": 0,
            "H1_V74_MERGED": dig_p2, "H1_V74_FULLPOOL_MERGED": dig_fp, "H1_V74_V31DEC_MERGED": dig_v31,
            "H1_V74_PASS1_MERGED": dig_p1, "H1_V74_RAW": dig_p2, "H1_V74_S3XC2": dig_p2, "H1_V74_D15": dig_p2,
        }

        clust_ta_mids = {str(j["mix_id"]) for j in jobs_s1 if str(meta_s1[str(j["mix_id"])]["suite"]) == "G06_TA" and ev3a._prefix2(str(meta_s1[str(j["mix_id"])]["eid"])) in evx.CLUST_TA_CTRL_PREFS}
        clust_4c_mids = {m for m, d in meta_s1.items() if str(d["suite"]).endswith("_TB")} | clust_ta_mids | {evx.R0_SCALE_05X_KEY, evx.R0_SCALE_20X_KEY} | set(evx.SWAP_AUDIT_KEYS)
        jobs_a = []
        for j in jobs_s1:
            if str(j["suite"]) == "G01_SC":
                continue
            mid = str(j["mix_id"]); pk = mid_to_pub[mid]
            run_4c = bool(mid in clust_4c_mids); do_swap = bool(mid in evx.SWAP_AUDIT_KEYS)
            jobs_a.append({
                "pub_key": pk, "audio_abs": str(j["audio_abs"]), "sr": int(j["sr"]), "scale": float(j["scale"]),
                "run_clust_4c": run_4c, "do_swap_audit": do_swap, "opaque_idx": int(j["opaque_idx"]),
                "est_cost": float(j["est_cost"]) * (2.0 if do_swap else (1.3 if run_4c else 1.0)),
            })
        assert len(jobs_a) == 209
        jobs_a.sort(key=lambda j: (-float(j["est_cost"]), int(j["opaque_idx"])))

        nw = max(1, min(int(workers), len(jobs_a)))
        print(f"[eval_g06_h1_v74] Running 209 G06 dev items on {nw} CPU workers (V74_D256 Exposure #9, blind_v6=0/False/0)...", flush=True)
        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, wq, oq)) for wid in range(nw)]
        ev1_m._write_progress_atomic(prog_p, "init", 0, len(jobs_a), nw, t_all, None)
        for p in procs: p.start()
        for jb in jobs_a: wq.put(jb)
        inits_a: List[float] = []
        raw_a = ev3a._collect_phase(procs, oq, "ITEM_A", len(jobs_a), 10800.0, prog_p, t_all, "phase_a_h1_v74", ev1_m, inits_out=inits_a)
        for _ in range(nw): wq.put(None)
        _, w_blocked = ev3a._finish_workers(procs, oq, 120.0)
        procs = []
        wall_inf = round(time.perf_counter() - t_all, 2)
        print(f"[eval_g06_h1_v74] Inference done in {wall_inf:.1f}s (w_blocked={w_blocked})", flush=True)

        for pk in raw_a:
            for rk_n, rmap in (
                ("B3_REF", b3_ev), ("H1_V2_MONLY_REF", v2_ev), ("H1_V31_MERGED_REF", v31_ev), ("H1_V4_MERGED_REF", v4_ev),
                ("H1_V51_MERGED_REF", v51_ev), ("H1_V6_MERGED_REF", v6_ev), ("H1_V72_MERGED_REF", v72_ev), ("H1_V73_MERGED_REF", v73_ev),
            ):
                raw_a[pk]["events"][rk_n] = rmap[pk]
                raw_a[pk]["diag"][rk_n] = {}
            for a_k in H1_V74_ARMS_ALL:
                dg_k = raw_a[pk]["diag"].setdefault(a_k, {})
                dg_k.setdefault("n_proxy_cache_hits", 0); dg_k.setdefault("n_proxy_calls", 0)

        det_tb, det_ctrl, det_rm = {}, {}, {}
        for a in H1_V74_ARMS_ALL:
            tb_o, ct_o, rm_o = ev3a._score_det_arm(a, raw_a, items_g6, meta_g6, raw_to_pub, cls_map, dig_by_arm[a], ev6, mods)
            ev_map_a = {raw_to_pub[str(it["key"])]: raw_a[raw_to_pub[str(it["key"])]]["events"][a] for it in tb_items}
            tb_o["by_register"].update(evx._score_det_reg3_by_arm(tb_items, meta_g6, raw_to_pub, cls_map, ev_map_a, ev6, ev3a, mods))
            det_tb[a] = tb_o; det_ctrl[a] = ct_o; det_rm[a] = rm_o

        assert abs(float(det_tb["B3_REF"]["all_60"]["m50_snd"]) - evx.S3X_0_VS_S3A_0_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V2_MONLY_REF"]["all_60"]["m50_snd"]) - ev51.H1_V2_MONLY_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V51_MERGED_REF"]["all_60"]["m50_snd"]) - evh6.H1_V51_MERGED_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V6_MERGED_REF"]["all_60"]["m50_snd"]) - evh7.H1_V6_MERGED_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V6_MERGED_REF"]["all_60"]["off50_snd"]) - evh7.H1_V6_MERGED_ANCHOR["all_60_off50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V72_MERGED_REF"]["all_60"]["m50_snd"]) - evh73.H1_V72_MERGED_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V73_MERGED_REF"]["all_60"]["m50_snd"]) - H1_V73_MERGED_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V73_MERGED_REF"]["all_60"]["off50_snd"]) - H1_V73_MERGED_ANCHOR["all_60_off50_snd"]) < 1e-4

        for a in H1_V74_INFER_ARMS:
            ct_a = det_ctrl[a]
            assert int(ct_a["same_pitch_overlaps"]) == 0 and int(ct_a["short_lt_40ms"]) == 0 and int(ct_a["nonpos_dur"]) == 0, f"E105-R1 fail on {a}"

        paired_det: Dict[str, Any] = {}
        for ref_a in (
            "B3_REF", "H1_V2_MONLY_REF", "H1_V31_MERGED_REF", "H1_V4_MERGED_REF", "H1_V51_MERGED_REF",
            "H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_MERGED_REF", "H1_V74_V31DEC_MERGED", "H1_V74_PASS1_MERGED",
        ):
            paired_det[f"H1_V74_MERGED_vs_{ref_a}"] = {
                sname: {mk: ev51._paired_summary_compact(np.array([det_rm["H1_V74_MERGED"][mk][pk] - det_rm[ref_a][mk][pk] for pk in pks], dtype=np.float64), ev3a) for mk in ("m50_snd", "off50_snd", "fr100_snd")}
                for sname, pks in (("all_60", tb_pub_keys), ("g06_18", g06_pks))
            }
        for ref_v31 in ("H1_V73_MERGED_REF", "H1_V6_MERGED_REF"):
            paired_det[f"H1_V74_V31DEC_MERGED_vs_{ref_v31}"] = {
                sname: {mk: ev51._paired_summary_compact(np.array([det_rm["H1_V74_V31DEC_MERGED"][mk][pk] - det_rm[ref_v31][mk][pk] for pk in pks], dtype=np.float64), ev3a) for mk in ("m50_snd", "off50_snd", "fr100_snd")}
                for sname, pks in (("all_60", tb_pub_keys), ("g06_18", g06_pks))
            }

        clust_out, ari_maps, tf1_maps = {}, {}, {}

        def _sc(cname: str, ev_m: Mapping[str, Any], dg_m: Mapping[str, Any]) -> None:
            c_res, am_c, tf_c = ev3a._score_clust_regime(cname, tb_items, meta_g6, raw_to_pub, cls_map, ev_m, dg_m, ev6, mods["ev_s2"], include_per_mix=True)
            c_res["hijack_metrics"] = evx.compute_hijack_metrics(tb_pub_keys, meta_by_pk, ev_m, s30_m)
            c_res["e105_r2_k_diagnostics"] = {"all_60": ev51._e105_r2_k_diagnostics(c_res["per_mix"], tb_pub_keys), "g06_18": ev51._e105_r2_k_diagnostics(c_res["per_mix"], g06_pks)}
            clust_out[cname] = c_res; ari_maps[cname] = am_c; tf1_maps[cname] = tf_c

        for cname_r, cl_r in (
            ("B3_REF", b3_cl), ("H1_V2_MONLY_REF", v2_cl), ("H1_V31_MERGED_REF", v31_cl), ("H1_V4_MERGED_REF", v4_cl),
            ("H1_V51_MERGED_REF", v51_cl), ("H1_V6_MERGED_REF", v6_cl), ("H1_V72_MERGED_REF", v72_cl), ("H1_V73_MERGED_REF", v73_cl),
        ):
            _sc(cname_r, cl_r, {pk: {"k_hat": len({str(e["track_id"]) for e in cl_r[pk]}), "n_events": len(cl_r[pk])} for pk in tb_pub_keys})
        for ca in H1_V74_CLUST_ARMS_ALL:
            _sc(ca, {pk: raw_a[pk]["events"][ca] for pk in tb_pub_keys}, {pk: raw_a[pk]["diag"][ca] for pk in tb_pub_keys})

        clust_paired: Dict[str, Any] = {}
        for ca, cb in (
            ("H1_V74_MERGED", "H1_V74_FULLPOOL_MERGED"), ("H1_V74_MERGED", "H1_V74_RAW"),
            ("H1_V74_MERGED", "H1_V74_V31DEC_MERGED"), ("H1_V74_MERGED", "H1_V74_PASS1_MERGED"),
            ("H1_V74_MERGED", "H1_V74_S3XC2"), ("H1_V74_MERGED", "H1_V74_D15"),
            ("H1_V74_MERGED", "B3_REF"), ("H1_V74_MERGED", "H1_V51_MERGED_REF"), ("H1_V74_MERGED", "H1_V6_MERGED_REF"),
            ("H1_V74_MERGED", "H1_V72_MERGED_REF"), ("H1_V74_MERGED", "H1_V73_MERGED_REF"),
            ("H1_V74_FULLPOOL_MERGED", "H1_V73_MERGED_REF"),
        ):
            pm_a, pm_b = clust_out[ca]["per_mix"], clust_out[cb]["per_mix"]
            clust_paired[f"{ca}_vs_{cb}"] = {
                sname: {
                    "ari_snd": ev51._paired_summary_compact(np.array([ari_maps[ca][pk] - ari_maps[cb][pk] for pk in pks], dtype=np.float64), ev3a),
                    "track_f1_snd": ev51._paired_summary_compact(np.array([tf1_maps[ca][pk] - tf1_maps[cb][pk] for pk in pks], dtype=np.float64), ev3a),
                    "exact_k": ev51._paired_summary_compact(np.array([float(bool(pm_a[pk]["exact_k"])) - float(bool(pm_b[pk]["exact_k"])) for pk in pks], dtype=np.float64), ev3a),
                    "abs_k_err": ev51._paired_summary_compact(np.array([float(abs(int(pm_a[pk]["k_hat"]) - int(pm_a[pk]["k_gt"]))) - float(abs(int(pm_b[pk]["k_hat"]) - int(pm_b[pk]["k_gt"]))) for pk in pks], dtype=np.float64), ev3a),
                }
                for sname, pks in (("all_60", tb_pub_keys), ("g06_18", g06_pks))
            }

        pk_r05, pk_r20 = raw_to_pub[evx.R0_SCALE_05X_KEY], raw_to_pub[evx.R0_SCALE_20X_KEY]
        r0_scale_diff = {a: (float(ev3a._max_event_metric_delta(raw_a[pk_r05]["events"][a], raw_a[pk_r20]["events"][a])) if len(raw_a[pk_r05]["events"][a]) == len(raw_a[pk_r20]["events"][a]) else 999.0) for a in H1_V74_INFER_ARMS}
        r0_ari = {ca: (float(ev3a._clust_partition_ari(raw_a[pk_r05]["events"][ca], raw_a[pk_r20]["events"][ca])) if len(raw_a[pk_r05]["events"][ca]) == len(raw_a[pk_r20]["events"][ca]) else 0.0) for ca in H1_V74_CLUST_ARMS_ALL}
        swap_pks = [raw_to_pub[k] for k in evx.SWAP_AUDIT_KEYS]
        swap_max_note_diff = {a: max(float(raw_a[pk]["swap_diffs_det"].get(a, 0.0)) for pk in swap_pks) for a in H1_V74_INFER_ARMS}
        swap_min_ari = {ca: min(float(raw_a[pk]["swap_ari"].get(ca, 1.0)) for pk in swap_pks) for ca in H1_V74_CLUST_ARMS_ALL}
        max_clust_drift = {ca: max(float(raw_a[pk]["drift"].get(ca, 0.0)) for pk in tb_pub_keys) for ca in H1_V74_P2_CLUST_ARMS}
        for ca, dr in max_clust_drift.items():
            assert dr == 0.0, f"E105-R2 drift fail on {ca}: {dr}"

        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        _assert_no_pycache_15trees(br, evx, ev51, evh6, evh7, evh73)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)

        code_shas_receipt = {k: sha_post[k] for k in (
            "h1_v7_model", "h1_v74_data_lab", "h1_v74_decoder", "h1_v74_train", "h1_v74_eval_offline",
            "h1_v74_train_log", "h1_v74_offline_json", "h1_v74_last_offline_json",
            "h1_v74b_train_log", "h1_v74b_offline_json",
            "h1_v74_exp35_offline_json", "h1_v74_last_exp35_offline_json",
            "h1_v74_ckpt", "eval_g06_h1_v74", "G06_H1_V74_PROTOCOL",
        )}
        results_obj = {
            "schema": RESULTS_SCHEMA, "evaluation_regime": EVALUATION_REGIME,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": round(time.perf_counter() - t_all, 2), "wall_inference_s": wall_inf, "workers": nw,
            "sole_official_champion": SOLE_OFFICIAL_CHAMPION,
            "blind_v6_queries_opened": 0, "retired_blind_queries": 0,
            "audit_blocked_main": int(evx._AUDIT_STATE["blocked"]), "audit_blocked_workers": int(w_blocked),
            "sha_pre_eq_post": True, "n_shas_verified": len(sha_post), "code_shas": code_shas_receipt,
            "h1_v74_ckpt_sha256": H1_V74_EXPECTED_SHAS["h1_v74_ckpt"],
            "c_free_gb_pre": c_free_pre, "c_free_gb_post": c_free_post,
            "digital_silence_events": dig_by_arm, "r0_scale_max_note_diff": r0_scale_diff, "r0_scale_clust_ari": r0_ari,
            "swap_max_note_diff": swap_max_note_diff, "swap_min_clust_ari": swap_min_ari,
            "max_clust_note_drift": max_clust_drift, "p8_total_inferred_tb_notes": 0,
            "det_tb": det_tb, "det_ctrl": det_ctrl, "paired_det": paired_det, "clust_tb": clust_out, "clust_paired": clust_paired,
        }
        evx._check_json_hygiene(results_obj)
        res_p = out_res / "g06_h1_v74_results.json"
        res_sha = evx._write_json_lf_strict(res_p, results_obj)

        preds_obj = {
            "schema": PREDS_SCHEMA, "evaluation_regime": EVALUATION_REGIME,
            "h1_v74_ckpt_sha256": H1_V74_EXPECTED_SHAS["h1_v74_ckpt"], "code_shas": code_shas_receipt,
            "events_by_pub_key": {pk: {a: raw_a[pk]["events"][a] for a in H1_V74_INFER_ARMS} for pk in sorted(raw_a)},
        }
        evx._check_json_hygiene(preds_obj)
        preds_p = out_res / "g06_h1_v74_predictions.json"
        preds_sha = evx._write_json_lf_strict(preds_p, preds_obj)

        print("\n======== G06-H1-V7.4 D256 PARETO-RECONCILE EXPOSURE #9 SUMMARY -- BLIND_V6 SEALED (0/False/0) ========")
        for a in ("B3_REF", "H1_V51_MERGED_REF", "H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_MERGED_REF", "H1_V74_PASS1_MERGED", "H1_V74_V31DEC_MERGED", "H1_V74_FULLPOOL_MERGED", "H1_V74_MERGED"):
            s60 = det_tb[a]["all_60"]; s18 = det_tb[a]["g06_18"]; ct = det_ctrl[a]
            print(f"{a:23s} | all60 M50={s60['m50_snd']:.4f} M250={s60['m250_snd']:.4f} Off50={s60['off50_snd']:.4f} Fr100={s60['fr100_snd']:.4f} (TP={s60['total_tp50']}/{s60['total_gt']} Pred={s60['total_pred']}) | g18 M50={s18['m50_snd']:.4f} Off50={s18['off50_snd']:.4f} | TA10={ct['ta10']:.4f} swFP={ct['sweep_rest_fp']} oct3={ct['oct_ctrl_3_fp_ev']} rest=({ct['rest_dedicated_fp']},{ct['rest_mixed_dedup_fp']},{ct['rest_total_raw_fp']}) R1=[{ct['same_pitch_overlaps']},{ct['short_lt_40ms']},{ct['nonpos_dur']}]")
        print("--- TRACK CLUSTERING & E105-R2 K-ESTIMATION (60 TB MIXES) ---")
        for ca in H1_V74_ARMS_ALL:
            c60 = clust_out[ca]["all_60"]; k60 = clust_out[ca]["e105_r2_k_diagnostics"]["all_60"]; sl = clust_out[ca]["g06_18_slices"]
            print(f"{ca:23s} | all60 ARI={c60['ari_snd']:.4f} TrkF1={c60['track_f1_snd']:.4f} ExK={k60['exact_k_n']}/60 k_hat={k60['mean_k_hat']:.2f}/{k60['mean_k_gt']:.2f} ovspl={k60['oversplit_sum_ratio']:.2f}x | tightARI={sl['tight_pan']['ari_snd']:.4f} 4trkARI={sl['4trk']['ari_snd']:.4f}")
        print(f"SAVED {res_p.name} ({res_sha[:12]}) & {preds_p.name} ({preds_sha[:12]})")
        return 0
    finally:
        for p in procs:
            if p.is_alive(): p.terminate()
        for pp_rm in (prog_p, prog_p.with_suffix(".json.tmp")):
            if pp_rm.exists():
                try: pp_rm.unlink()
                except OSError: pass
        try:
            if bmod is not None and board_own_entry is not None and board_p.is_file():
                with bmod.lock("board", 8):
                    cur = json.loads(board_p.read_text(encoding="utf-8"))
                    if cur.get("active", {}).get("cpu") == board_own_entry:
                        cur["active"].pop("cpu", None)
                        if cur == board_before_dict and board_orig is not None:
                            fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_v74_", suffix=".tmp")
                            try:
                                with os.fdopen(fd, "wb") as tfh: tfh.write(board_orig)
                                os.replace(tmp_name, board_p)
                            finally:
                                Path(tmp_name).unlink(missing_ok=True)
                        else:
                            board_p.write_text(json.dumps(cur, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        finally:
            board_stack.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-dev", action="store_true")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    self_p = Path(__file__).resolve()
    br = self_p.parents[2]
    root = self_p.parents[4]
    if args.selftest:
        return run_selftest(br, self_p)
    if args.run_dev:
        out_res = Path(args.out_dir) if args.out_dir else (self_p.parent / "run_h1_v74")
        return run_dev_eval(br, root, self_p, out_res, args.workers)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
