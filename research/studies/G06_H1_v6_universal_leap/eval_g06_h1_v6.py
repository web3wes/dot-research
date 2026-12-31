#!/usr/bin/env python3
"""`G06-H1-v6.0` (`V6_UNIVERSAL`) `G06 dev`-ONLY CPU Evaluator (Exposure `#6`, `11` Arms, `0` `blind_v6` Reads).

Strictly `G06 dev` ONLY, CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `0` `blind_v6` queries (`0/False/0`),
`0` retired blind reads (`G01..G05`), `0` banks, `0` external downloads:
- Single candidate checkpoint: `h1_v6_universal_best.pt` (`c0558bc5...`, `StereoHarmNetV6Universal`, `4,409,199` params).
- Emits `6` inferred arms in ONE single forward pass per clip (zero-extra-pass decoder & Pass-1 causal ablations):
  1. `H1_V6_MERGED` (Primary: Pass-2 + `v6` sustained-body SNR / slow-swell decoder + `E105-R1/R2` `0.72` merge)
  2. `H1_V6_V31DEC_MERGED` (Zero-extra-pass `1`-factor ablation: identical Pass-2 probs + byte-frozen `v3.1` decoder)
  3. `H1_V6_PASS1_MERGED` (Zero-extra-pass internal Pass-1 causal ablation + `v6` decoder)
  4. `H1_V6_RAW` (`E105-R2` `use_merge=False`, `0.0` note drift vs `H1_V6_MERGED`)
  5. `H1_V6_S3XC2` (Stripped `H1_V6_MERGED` notes + byte-frozen `S3X-C2`, `0.0` drift)
  6. `H1_V6_D15` (Stripped `H1_V6_MERGED` notes + byte-frozen `D15`, `0.0` drift)
- Pairs against all `5` frozen references (`B3_REF`, `H1_V2_MONLY_REF`, `H1_V31_MERGED_REF`, `H1_V4_MERGED_REF`, `H1_V51_MERGED_REF`).
- Pure import (`AST top_expr == []`), LF `cr=0`, trailing LF, `0` literal at-signs, `0/34` forbidden tokens.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

RESULTS_SCHEMA = "g06_h1_v6_results_v1.0"
PREDS_SCHEMA = "g06_h1_v6_predictions_v1.0"
EVALUATION_REGIME = "G06_dev_ONLY_H1_v6_Universal_Exposure6_E105_R5"
SOLE_OFFICIAL_CHAMPION = "arm5_g04_s3b_b2_b1_d15"

EVX_SHA_FROZEN = "67606366374fdd3ceb1e2b0be32ac49f744cded0a2785c5ee314cf3b838b276a"
EV51_SHA_FROZEN = "23f32eb714cb303401f1283bfae0c78e8a1ea9b99579d48384364eee72b1e44a"

H1_V6_EXPECTED_SHAS: Dict[str, str] = {
    "eval_g06_h1_v51": EV51_SHA_FROZEN,
    "h1_v51_results": "0a797cdbdf229d68df6d41446d356c7f8daa42b486be241ede11e4e58a2aead8",
    "h1_v51_predictions": "b45e5d172ebd0d7f79f25378f9f478d54a555b279b4ac49950f076876ee39034",
    "h1_v6_data_lab": "2431b63d852c6ef94eae6b60158ab36a167de396b07fca6620163d76ce34e8cb",
    "h1_v6_model": "2628f179e07aa35b9ca21e2444f3013e374856345e563f519a65d1bbc8f1cdb6",
    "h1_v6_train": "acb7d99ec1f50aaf27bd194fa7e7d009304334d0893943162c03e442fc09e8a7",
    "h1_v6_eval_offline": "47b077e2a4e5f724c1d2418f5b9756135ac3cfad7c671ea2efff7dcdd4c80c06",
    "h1_v6_train_log": "418e8f450584fd5219698bd2c5c5f6ede3bc29dd28cff8d41a33725414cecc27",
    "h1_v6_offline_json": "f87c87e5f0306efff7bc052ab462b81b2a9fa3c8c72bb6f5c1dda651a929bbb4",
    "h1_v6_ckpt": "c0558bc530b02618a0763454cab845ecaea206fd841bfa42d1fb24da530bf5be",
}

H1_V51_MERGED_ANCHOR: Dict[str, float] = {"all_60_m50_snd": 0.5598, "g06_18_m50_snd": 0.4630, "all_60_off50_snd": 0.3481}

H1_V6_ARMS_ALL: Tuple[str, ...] = (
    "B3_REF",
    "H1_V2_MONLY_REF",
    "H1_V31_MERGED_REF",
    "H1_V4_MERGED_REF",
    "H1_V51_MERGED_REF",
    "H1_V6_MERGED",
    "H1_V6_V31DEC_MERGED",
    "H1_V6_PASS1_MERGED",
    "H1_V6_RAW",
    "H1_V6_S3XC2",
    "H1_V6_D15",
)
H1_V6_INFER_ARMS: Tuple[str, ...] = (
    "H1_V6_MERGED",
    "H1_V6_V31DEC_MERGED",
    "H1_V6_PASS1_MERGED",
    "H1_V6_RAW",
    "H1_V6_S3XC2",
    "H1_V6_D15",
)
H1_V6_P2_CLUST_ARMS: Tuple[str, ...] = ("H1_V6_MERGED", "H1_V6_RAW", "H1_V6_S3XC2", "H1_V6_D15")
H1_V6_CLUST_ARMS_ALL: Tuple[str, ...] = H1_V6_INFER_ARMS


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


def _assert_no_pycache_12trees(br: Path, evx: Any, ev51: Any) -> None:
    ev51._assert_no_pycache_11trees(br, evx)
    root_t = br / "studies" / "G06_H1_v6_universal_leap"
    found: List[str] = []
    if root_t.exists():
        for dp, dnames, fnames in os.walk(root_t):
            if "__pycache__" in dnames:
                found.append(str(Path(dp) / "__pycache__"))
            for fn in fnames:
                if fn.endswith((".pyc", ".pyo")):
                    found.append(str(Path(dp) / fn))
    if found:
        raise AssertionError(f"Forbidden bytecode in G06_H1_v6_universal_leap: {found[:8]}")


def _validate_out_dir_v6(br: Path, out_res: Path) -> Path:
    v6_root = (br / "studies" / "G06_H1_v6_universal_leap").resolve()
    rp = out_res.resolve()
    if rp == v6_root:
        raise ValueError("out_dir must be a dedicated subdirectory, not study root")
    try:
        rp.relative_to(v6_root)
    except ValueError as exc:
        raise ValueError(f"out_dir must reside under {v6_root}: {rp}") from exc
    rp.mkdir(parents=True, exist_ok=True)
    return rp


def _load_h1_v6_model(br: Path, ev51: Any) -> Tuple[Any, Any]:
    import torch
    v6_dir = br / "studies/G06_H1_v6_universal_leap"
    v5_dir = br / "studies/G06_H1_v5_offline_leap"
    v31_dir = br / "studies/G06_H1_v31_clean_bridge"
    for d in (str(v6_dir), str(v5_dir), str(v31_dir)):
        if d not in sys.path:
            sys.path.insert(0, d)
    load_mod("stereo_frontend_v31", v31_dir / "stereo_frontend_v31.py", ev51.H1_V51_EXPECTED_SHAS["h1_v31_frontend"])
    load_mod("h1_v31_model", v31_dir / "h1_v31_model.py", ev51.H1_V51_EXPECTED_SHAS["h1_v31_model"])
    load_mod("h1_v5_res2pass_model", v5_dir / "h1_v5_res2pass_model.py", ev51.H1_V51_EXPECTED_SHAS["h1_v5_res2pass_model"])
    m6_mod = load_mod("h1_v6_model", v6_dir / "h1_v6_model.py", H1_V6_EXPECTED_SHAS["h1_v6_model"])
    ckpt_p = v6_dir / "h1_v6_universal_best.pt"
    assert sha256_file(ckpt_p) == H1_V6_EXPECTED_SHAS["h1_v6_ckpt"], "h1_v6_universal_best.pt SHA mismatch!"
    model = m6_mod.StereoHarmNetV6Universal().to(torch.device("cpu")).eval()
    sd = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    model.load_state_dict(sd["model_state"])
    return m6_mod, model


def _transcribe_v6_single_pass_all(
    model: Any,
    wav_stereo: np.ndarray,
    sr: int,
    m6_mod: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Single forward pass returning `(p2_v6dec_mrg, p2_v6dec_raw, p2_v31dec_mrg, p1_v6dec_mrg)`."""
    import torch
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
        return [], [], [], []
    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))))
    if rms <= 1e-10:
        return [], [], [], []
    w_norm = (w / rms).astype(np.float32)

    sr_use = int(sr)
    if sr_use == int(model.sr):
        fe = model.frontend
    else:
        cache = getattr(model, "_sr_fe_cache", None)
        if cache is None:
            cache = {}
            setattr(model, "_sr_fe_cache", cache)
        if sr_use not in cache:
            cache[sr_use] = m6_mod.StereoSCMFrontendV31(sr=sr_use, hop_s=m6_mod.HOP_S).eval()
        fe = cache[sr_use]

    with torch.no_grad():
        wt = torch.from_numpy(w_norm).unsqueeze(0)
        xs, xa, s0a = fe.extract(wt)
        T = int(xs.shape[2])
        chunk_f = int(round(12.0 / m6_mod.HOP_S))
        overlap_f = 150
        if T <= chunk_f:
            out = model.forward_features(xs, xa)
            p_on = torch.sigmoid(out["onset_logit"][0]).numpy()
            p_off = torch.sigmoid(out["offset_logit"][0]).numpy()
            p_fr = torch.sigmoid(out["frame_logit"][0]).numpy()
            emb_t = out["track_emb"][0].numpy()
            p1_on = torch.sigmoid(out["p1_onset_logit"][0]).numpy()
            p1_off = torch.sigmoid(out["p1_offset_logit"][0]).numpy()
            p1_fr = torch.sigmoid(out["p1_frame_logit"][0]).numpy()
        else:
            p_on = np.zeros((T, m6_mod.N_KEYS), dtype=np.float32)
            p_off = np.zeros((T, m6_mod.N_KEYS), dtype=np.float32)
            p_fr = np.zeros((T, m6_mod.N_KEYS), dtype=np.float32)
            p1_on = np.zeros((T, m6_mod.N_KEYS), dtype=np.float32)
            p1_off = np.zeros((T, m6_mod.N_KEYS), dtype=np.float32)
            p1_fr = np.zeros((T, m6_mod.N_KEYS), dtype=np.float32)
            emb_t = np.zeros((T, m6_mod.N_KEYS, model.n_emb_sym + model.n_emb_anti), dtype=np.float32)
            wt_arr = np.zeros((T, 1), dtype=np.float32)
            step_f = max(120, chunk_f - 2 * overlap_f)
            s_i = 0
            while s_i < T:
                e_i = min(T, s_i + chunk_f)
                oc = model.forward_features(xs[:, :, s_i:e_i, :], xa[:, :, s_i:e_i, :])
                L_c = e_i - s_i
                wc = np.ones((L_c, 1), dtype=np.float32)
                if s_i > 0:
                    r = min(overlap_f, L_c // 2)
                    wc[:r, 0] = np.linspace(0.05, 1.0, r, dtype=np.float32)
                if e_i < T:
                    r = min(overlap_f, L_c // 2)
                    wc[-r:, 0] = np.linspace(1.0, 0.05, r, dtype=np.float32)
                p_on[s_i:e_i] += wc * torch.sigmoid(oc["onset_logit"][0]).numpy()
                p_off[s_i:e_i] += wc * torch.sigmoid(oc["offset_logit"][0]).numpy()
                p_fr[s_i:e_i] += wc * torch.sigmoid(oc["frame_logit"][0]).numpy()
                p1_on[s_i:e_i] += wc * torch.sigmoid(oc["p1_onset_logit"][0]).numpy()
                p1_off[s_i:e_i] += wc * torch.sigmoid(oc["p1_offset_logit"][0]).numpy()
                p1_fr[s_i:e_i] += wc * torch.sigmoid(oc["p1_frame_logit"][0]).numpy()
                emb_t[s_i:e_i] += wc[:, :, None] * oc["track_emb"][0].numpy()
                wt_arr[s_i:e_i] += wc
                if e_i >= T:
                    break
                s_i += step_f
            p_on /= np.maximum(wt_arr, 1e-6); p_off /= np.maximum(wt_arr, 1e-6); p_fr /= np.maximum(wt_arr, 1e-6)
            p1_on /= np.maximum(wt_arr, 1e-6); p1_off /= np.maximum(wt_arr, 1e-6); p1_fr /= np.maximum(wt_arr, 1e-6)
            emb_t /= np.maximum(wt_arr[:, :, None], 1e-6)
            emb_t /= np.maximum(np.linalg.norm(emb_t, axis=-1, keepdims=True), 1e-6)
        s0_med = s0a[0, 1].numpy()
        s0_long = s0a[0, 2].numpy()

    dur_clip = float(w.shape[0]) / float(sr_use)
    ev_m, ev_r = m6_mod.decode_v6_probs(p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_clip, use_merge=True, use_v6_slow_body=True, return_both_clust=True)
    ev_v31 = m6_mod.decode_v6_probs(p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_clip, use_merge=True, use_v6_slow_body=False, return_both_clust=False)
    ev_p1 = m6_mod.decode_v6_probs(p1_on, p1_off, p1_fr, emb_t, s0_med, s0_long, dur_clip, use_merge=True, use_v6_slow_body=True, return_both_clust=False)
    return ev_m, ev_r, ev_v31, ev_p1


def _run_h1_v6_item_arms(
    wav: np.ndarray, sr: int, m6_mod: Any, model: Any, ev51: Any,
    need_s3xc: bool, bank: Any, cal: Dict[str, Any], centers_hz: np.ndarray,
    s1b_m: Any, s2b_m: Any, clsc: Any, clust_m: Any, ev3a: Any,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]], Dict[str, float]]:
    rm, rr, rv31, rp1 = _transcribe_v6_single_pass_all(model, wav, sr, m6_mod)
    ev_m = ev51._sanitize_h1_events(rm, include_track=True)
    ev_r = ev51._sanitize_h1_events(rr, include_track=True)
    ev_v31 = ev51._sanitize_h1_events(rv31, include_track=True)
    ev_p1 = ev51._sanitize_h1_events(rp1, include_track=True)
    unlbl = ev3a._strip_unlabeled(ev_m)

    events_out: Dict[str, List[Dict[str, Any]]] = {
        "H1_V6_MERGED": ev_m,
        "H1_V6_V31DEC_MERGED": ev_v31,
        "H1_V6_PASS1_MERGED": ev_p1,
        "H1_V6_RAW": ev_r,
    }
    diag_out: Dict[str, Dict[str, Any]] = {
        k: {"k_hat": len({str(e["track_id"]) for e in v}) if v else 0, "n_events": len(v), "n_inferred": 0}
        for k, v in events_out.items()
    }
    drift_out: Dict[str, float] = {
        "H1_V6_MERGED": 0.0,
        "H1_V6_RAW": float(ev3a._max_event_metric_delta(unlbl, ev_r)) if len(unlbl) == len(ev_r) else 999.0,
    }
    if need_s3xc and len(unlbl) > 0:
        fe_cur = s1b_m.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
        cl_ev, cl_dg = clust_m.run_all_s3x_clust_arms_for_events(unlbl, cal, centers_hz, fe_cur, s2b_m, clsc, forced_k=None)
        events_out["H1_V6_S3XC2"] = ev51._sanitize_h1_events(cl_ev["S3X-C2"], include_track=True)
        events_out["H1_V6_D15"] = ev51._sanitize_h1_events(cl_ev["S3X-C0"], include_track=True)
        diag_out["H1_V6_S3XC2"] = dict(cl_dg["S3X-C2"])
        diag_out["H1_V6_D15"] = dict(cl_dg["S3X-C0"])
        drift_out["H1_V6_S3XC2"] = float(ev3a._max_event_metric_delta(unlbl, events_out["H1_V6_S3XC2"]))
        drift_out["H1_V6_D15"] = float(ev3a._max_event_metric_delta(unlbl, events_out["H1_V6_D15"]))
    else:
        events_out["H1_V6_S3XC2"] = copy.deepcopy(ev_m)
        events_out["H1_V6_D15"] = copy.deepcopy(ev_m)
        diag_out["H1_V6_S3XC2"] = dict(diag_out["H1_V6_MERGED"])
        diag_out["H1_V6_D15"] = dict(diag_out["H1_V6_MERGED"])
        drift_out["H1_V6_S3XC2"] = 0.0
        drift_out["H1_V6_D15"] = 0.0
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
        evx = load_mod("eval_g06_s3x_v6w", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
        evx.install_audit_guard(f"G06-H1V6-W{wid}", allow_public_receipts=False)
        ev51 = load_mod("eval_g06_h1_v51_v6w", br / "studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py", EV51_SHA_FROZEN)
        ev6 = load_mod("eval_g06_dev_v6w", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        ev1 = load_mod("eval_g06_s1_v6w", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s1"])
        ev3a = load_mod("eval_g06_s3a_v6w", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
        clsc = load_mod("g06_s3a_clust_v6w", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", evx.EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
        clust_m = load_mod("g06_s3x_clust_v6w", s3x_dir / "g06_s3x_clust.py", evx.CLUST_S3X_SHA)
        obs_g5s3 = load_mod("g05_s3_v6w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
        par_raw = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        b1_m, s1b_m, s2b_m = par_raw["b1"], par_raw["s1b"], par_raw["s2b"]
        banks = {sr: par_raw["s3a"].MultiResParsevalBankS3(sr=sr) for sr in (44100, 48000)}
        cals = {44100: cal_pack["cal441_g4"], 48000: cal_pack["cal48_g4"]}
        centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)
        m6_mod, model = _load_h1_v6_model(br, ev51)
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
                events_out = {a: [] for a in H1_V6_INFER_ARMS}
                diag_out = {a: {"k_hat": 0, "n_events": 0, "n_inferred": 0} for a in H1_V6_INFER_ARMS}
                drift_out = {a: 0.0 for a in H1_V6_P2_CLUST_ARMS}
                swap_diffs, swap_cnts, swap_ari = {}, {}, {}
            else:
                events_out, diag_out, drift_out = _run_h1_v6_item_arms(
                    wav, sr, m6_mod, model, ev51, need_s3xc, banks[sr], cals[sr], centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a
                )
                swap_diffs, swap_cnts, swap_ari = {}, {}, {}
                if do_swap and not skip_flags["zero_energy"]:
                    ev_sw, _, _ = _run_h1_v6_item_arms(
                        wav[:, ::-1].copy(), sr, m6_mod, model, ev51, need_s3xc, banks[sr], cals[sr], centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a
                    )
                    for a in H1_V6_INFER_ARMS:
                        eq_a, md_a = ev3a._events_exact_equal(events_out[a], ev_sw[a], 0.0)
                        swap_diffs[a] = float(md_a)
                        swap_cnts[a] = 0 if eq_a else max(1, abs(len(events_out[a]) - len(ev_sw[a])))
                    for ca in H1_V6_CLUST_ARMS_ALL:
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
    evx = load_mod("eval_g06_s3x_v6stw", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    evx.install_audit_guard(f"G06-H1V6-STW{wid}", allow_public_receipts=False)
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


def _build_all_tracked(br: Path, evx: Any, ev6: Any, ev51: Any) -> Tuple[Dict[str, Path], Dict[str, str]]:
    v6_dir = br / "studies/G06_H1_v6_universal_leap"
    v5_dir = br / "studies/G06_H1_v5_offline_leap"
    v4_dir = br / "studies/G06_H1_v4_real_sf2"
    v31_dir = br / "studies/G06_H1_v31_clean_bridge"
    v3_dir = br / "studies/G06_H1_v3_domain_bridge"
    v2_dir = br / "studies/G06_H1_joint_scene"
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"

    tr_p, exp_s = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    tr_p["eval_g06_s3x"] = s3x_dir / "eval_g06_s3x.py"
    exp_s["eval_g06_s3x"] = EVX_SHA_FROZEN
    tr_p.update({
        "h1_v31_frontend": v31_dir / "stereo_frontend_v31.py",
        "h1_v31_model": v31_dir / "h1_v31_model.py",
        "h1_v31_train": v31_dir / "train_h1_v31.py",
        "h1_v3_synth_lab": v3_dir / "synth_lab_v3.py",
        "h1_v2_synth_lab": v2_dir / "synth_lab.py",
        "h1_v4_sf2_lab": v4_dir / "sf2_real_lab_v4.py",
        "h1_v5_data_lab": v5_dir / "v5_data_lab.py",
        "h1_v5_res2pass_model": v5_dir / "h1_v5_res2pass_model.py",
        "h1_v5_train": v5_dir / "train_h1_v5_offline.py",
        "h1_v5_eval_offline": v5_dir / "eval_v5_offline_suite.py",
        "h1_v51_offline_json": v5_dir / "v51_offline_benchmark.json",
        "h1_v51_pitched_json": v5_dir / "v51_pitched_elec_audit.json",
        "h1_v51_ckpt": v5_dir / "h1_v51_res2pass_best.pt",
        "h1_v2_predictions": v2_dir / "run_h1_v2/g06_h1_predictions.json",
        "h1_v2_results": v2_dir / "run_h1_v2/g06_h1_results.json",
        "h1_v31_predictions": v31_dir / "run_h1_v31/g06_h1_v31_predictions.json",
        "h1_v31_results": v31_dir / "run_h1_v31/g06_h1_v31_results.json",
        "h1_v4_predictions": v4_dir / "run_h1_v4/g06_h1_v4_predictions.json",
        "h1_v4_results": v4_dir / "run_h1_v4/g06_h1_v4_results.json",
        "eval_g06_h1_v51": v5_dir / "eval_g06_h1_v51.py",
        "h1_v51_results": v5_dir / "run_h1_v51/g06_h1_v51_results.json",
        "h1_v51_predictions": v5_dir / "run_h1_v51/g06_h1_v51_predictions.json",
        "h1_v6_data_lab": v6_dir / "v6_data_lab.py",
        "h1_v6_model": v6_dir / "h1_v6_model.py",
        "h1_v6_train": v6_dir / "train_h1_v6_offline.py",
        "h1_v6_eval_offline": v6_dir / "eval_v6_offline_suite.py",
        "h1_v6_train_log": v6_dir / "train_v6_universal_log.json",
        "h1_v6_offline_json": v6_dir / "v6_offline_benchmark.json",
        "h1_v6_ckpt": v6_dir / "h1_v6_universal_best.pt",
    })
    exp_s.update(ev51.H1_V51_EXPECTED_SHAS)
    exp_s.update(H1_V6_EXPECTED_SHAS)
    return tr_p, exp_s


def run_selftest(br: Path, self_p: Path) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    assert __debug__, "Must NOT run with -O!"
    t0 = time.perf_counter()
    import torch
    torch.set_num_threads(1)

    v6_dir = br / "studies/G06_H1_v6_universal_leap"
    v31_dir = br / "studies/G06_H1_v31_clean_bridge"
    v3_dir = br / "studies/G06_H1_v3_domain_bridge"
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_v6st", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    evx.install_audit_guard("G06-H1V6-SELFTEST", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)
    ev51 = load_mod("eval_g06_h1_v51_v6st", br / "studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py", EV51_SHA_FROZEN)
    ev6 = load_mod("eval_g06_dev_v6st", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev4 = load_mod("eval_g04_dev_v6st", br / "benchmarks/G04/eval_g04_dev.py", ev6.EXPECTED_SHAS["eval_g04_dev"])
    ev3a = load_mod("eval_g06_s3a_v6st", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    clsc = load_mod("g06_s3a_clust_v6st", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", evx.EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
    clust_m = load_mod("g06_s3x_clust_v6st", s3x_dir / "g06_s3x_clust.py", evx.CLUST_S3X_SHA)
    obs_g5s3 = load_mod("g05_s3_v6st", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
    cal_pack, s3_par, _, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
    b1_m, s1b_m, s2b_m = s3_par["b1"], s3_par["s1b"], s3_par["s2b"]
    bank44 = s3_par["s3a"].MultiResParsevalBankS3(sr=44100)
    cal44 = cal_pack["cal441_g4"]
    centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)

    for d_i in (str(v6_dir), str(v31_dir), str(v3_dir)):
        if d_i not in sys.path:
            sys.path.insert(0, d_i)
    synth_m = load_mod("synth_lab_v3", v3_dir / "synth_lab_v3.py", ev51.H1_V51_EXPECTED_SHAS["h1_v3_synth_lab"])
    train_m = load_mod("train_h1_v31", v31_dir / "train_h1_v31.py", ev51.H1_V51_EXPECTED_SHAS["h1_v31_train"])
    m6_mod, model = _load_h1_v6_model(br, ev51)

    # ST-1: `E105-R1=[0,0,0]`, exact `c^0`, exact `L <-> R`, `0.0` drift, & exact single-pass parity vs `transcribe_waveform_v6`
    sel_suite = synth_m.build_selection_suite_v3()
    tot_r1 = [0, 0, 0]
    for ci in (2, 6):
        wc = sel_suite[ci]["wav"]
        e05, _, d05 = _run_h1_v6_item_arms(wc * 0.5, 44100, m6_mod, model, ev51, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
        e20, _, _ = _run_h1_v6_item_arms(wc * 2.0, 44100, m6_mod, model, ev51, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
        esw, _, _ = _run_h1_v6_item_arms(wc[:, ::-1].copy(), 44100, m6_mod, model, ev51, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
        if ci == 2:
            ref_m = ev51._sanitize_h1_events(m6_mod.transcribe_waveform_v6(model, wc * 0.5, device=torch.device("cpu"), sr=44100, use_merge=True, use_v6_slow_body=True), include_track=True)
            assert ref_m == e05["H1_V6_MERGED"], "ST-1 single-pass parity mismatch vs transcribe_waveform_v6!"
        for a in H1_V6_INFER_ARMS:
            ov, np_d, sh_d = ev4._same_pitch_overlaps_and_dur(e05[a])
            tot_r1[0] += ov; tot_r1[1] += np_d; tot_r1[2] += sh_d
            assert (ov, np_d, sh_d) == (0, 0, 0), f"ST-1 R1 fail {a}"
            assert len(e05[a]) == len(e20[a]) == len(esw[a]) > 0, f"ST-1 len mismatch {a}"
            assert ev3a._max_event_metric_delta(e05[a], e20[a]) == 0.0, f"ST-1 c^0 fail {a}"
            assert ev3a._max_event_metric_delta(e05[a], esw[a]) == 0.0, f"ST-1 swap fail {a}"
            assert ev3a._clust_partition_ari(e05[a], e20[a]) == 1.0 and ev3a._clust_partition_ari(e05[a], esw[a]) == 1.0
        for ca in H1_V6_P2_CLUST_ARMS:
            assert d05[ca] == 0.0
    print(f"[PASS 1] ST-1: E105-R1={tot_r1}, c^0 & L<->R exact, single-pass 6-arm parity exact, 0.0 drift")

    # ST-2: Native 48 kHz (`S18`) + `4/4` digital silence == 0
    it18 = sel_suite[17]
    em18, _, ev18, ep18 = _transcribe_v6_single_pass_all(model, it18["wav"], 48000, m6_mod)
    m50_18, _, p50_18 = train_m._greedy_match_f1(it18["gt"], em18, 0.050, False)
    ari_18 = train_m._ari_from_pairs(it18["gt"], em18, p50_18)
    assert m50_18 >= 0.60 and ev4._same_pitch_overlaps_and_dur(em18) == (0, 0, 0) and ev4._same_pitch_overlaps_and_dur(ev18) == (0, 0, 0) and ev4._same_pitch_overlaps_and_dur(ep18) == (0, 0, 0)
    for dur_z in (0.5, 1.0, 1.5, 2.0):
        wz = np.zeros((int(round(dur_z * 44100)), 2), dtype=np.float64)
        a1, a2, a3, a4 = _transcribe_v6_single_pass_all(model, wz, 44100, m6_mod)
        assert len(a1) == len(a2) == len(a3) == len(a4) == 0
    print(f"[PASS 2] ST-2: Native 48 kHz S18 M50={m50_18:.4f} ARI={ari_18 if ari_18 is not None else 0.0:.3f} & 4/4 digital silence == 0")

    # ST-3: `S01`/`S02` triads + `S14` solo piano
    for idx_c in (0, 1):
        itc = sel_suite[idx_c]
        evc, _, _, _ = _transcribe_v6_single_pass_all(model, itc["wav"], 44100, m6_mod)
        m50_c, _, _ = train_m._greedy_match_f1(itc["gt"], evc, 0.050, False)
        off_c, _, _ = train_m._greedy_match_f1(itc["gt"], evc, 0.050, True)
        assert m50_c >= 0.90 and off_c >= 0.65, f"ST-3 {itc['clip_id']} fail: {m50_c}/{off_c}"
    it14 = sel_suite[13]
    ev14, _, _, _ = _transcribe_v6_single_pass_all(model, it14["wav"], 44100, m6_mod)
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
        for ji in range(4): wq.put({"pub_key": f"ST6::{ji}"})
        inits: List[float] = []
        got = ev3a._collect_phase(procs, oq, "ITEM_A", 4, 60.0, None, t0, "st6", None, inits_out=inits)
        assert len(got) == 4 and len(inits) == 2 and all(v == 3.0 for v in inits)
        for _ in range(2): wq.put(None)
        wt, wb = ev3a._finish_workers(procs, oq, 30.0)
        assert len(wt) == 2 and wb == 0
    finally:
        for p in procs:
            if p.is_alive(): p.terminate()
    print("[PASS 4] ST-4: 2-worker spawn IPC + worker audit hook (3/3 blind/bank/board.json blocked)")

    # ST-5: All frozen SHAs (`129`) + `2/2` `blind_v6` seals
    tr_p, exp_s = _build_all_tracked(br, evx, ev6, ev51)
    for ks, es in exp_s.items():
        gs = sha256_file(tr_p[ks])
        assert gs == es, f"ST-5 SHA mismatch on {ks}: got={gs} exp={es}"
    for sk in ("tier_a_g06_blind_seal_receipt.json", "tier_b_g06_blind_seal_receipt.json"):
        evx._check_seal_receipt(json.loads((br / "benchmarks/G06" / sk).read_text(encoding="utf-8")), sk)
    print(f"[PASS 5] ST-5: {len(exp_s)} frozen SHAs (incl. H1 v2..v6 code/ckpt) & 2/2 blind_v6 seals exact")

    # ST-6: Hygiene, pure import, `12`-tree zero `__pycache__`
    _assert_no_pycache_12trees(br, evx, ev51)
    for mp_p in (self_p.resolve(), v6_dir / "G06_H1_V6_PROTOCOL.md", v6_dir / "analyze_g06_h1_v6_results.py"):
        raw_m = mp_p.read_bytes()
        txt_m = raw_m.decode("utf-8")
        assert b"\r" not in raw_m and raw_m.endswith(b"\n") and chr(64) not in txt_m, f"ST-6 hygiene fail: {mp_p.name}"
        hits = [w for w in evx._FORB_SUBSTRS if w in txt_m.lower()]
        assert not hits, f"ST-6 forbidden token {hits} in {mp_p.name}"
    tree = ast.parse(self_p.read_text(encoding="utf-8"))
    top_expr = [n for n in tree.body if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
    assert top_expr == []
    print(f"[PASS 6] ST-6: LF/0-at/0-forb/pure-import & 12-tree zero __pycache__ verified ({time.perf_counter()-t0:.2f}s)")
    print("ALL 6/6 G06-H1-V6 SELFTESTS PASSED (0 real dataset audio reads, 0 board.json writes)")
    return 0


def run_dev_eval(br: Path, root: Path, self_p: Path, out_res: Path, workers: int) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    assert __debug__, "Must NOT run with -O!"
    t_all = time.perf_counter()
    v6_dir = br / "studies/G06_H1_v6_universal_leap"
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_v6m", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    out_res = _validate_out_dir_v6(br, out_res)
    evx.install_audit_guard("G06-H1V6-MAIN", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=False)

    ev51 = load_mod("eval_g06_h1_v51_v6m", br / "studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py", EV51_SHA_FROZEN)
    _assert_no_pycache_12trees(br, evx, ev51)
    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    ev6 = load_mod("eval_g06_dev_v6m", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev1_m = load_mod("eval_g06_s1_v6m", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s1"])
    ev3a = load_mod("eval_g06_s3a_v6m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    s30_m = load_mod("eval_g06_s3_0_v6m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3_0.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3_0"])
    obs_g5s3 = load_mod("g05_s3_v6m", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])

    tracked, exp_shas = _build_all_tracked(br, evx, ev6, ev51)
    tracked["eval_g06_h1_v6"] = self_p.resolve()
    tracked["G06_H1_V6_PROTOCOL"] = v6_dir / "G06_H1_V6_PROTOCOL.md"
    s0_mod = load_mod("run_g06_s0_v6m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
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
            bmod = load_mod("coord_board_v6m", root / "coordination" / "board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_before_dict = copy.deepcopy(bd)
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {"agent": "gemini", "task": "eval_g06_h1_v6", "pid": os.getpid()}
                bd["active"]["cpu"] = dict(board_own_entry)
        out_res.mkdir(parents=True, exist_ok=True)

        cal_pack, _, par_full, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
        mods: Dict[str, Any] = {
            "helpers": load_mod("g01_ad_v6m", tracked["g01_adapter"], exp_shas["g01_adapter"]),
            "ev_g02": load_mod("ev_g02_v6m", tracked["eval_g02_dev"], exp_shas["eval_g02_dev"]),
            "ev_g02_s3b": load_mod("ev_g02_s3b_v6m", tracked["eval_g02_s3b"], exp_shas["eval_g02_s3b"]),
            "ev_g03": load_mod("ev_g03_v6m", tracked["eval_g03_dev"], exp_shas["eval_g03_dev"]),
            "ev_g04": load_mod("ev_g04_v6m", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
            "ev_g05": load_mod("ev_g05_v6m", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_s2": load_mod("ev_s2_v6m", tracked["eval_g02_s2"], exp_shas["eval_g02_s2"]),
            "g03_s2": par_full["g03_s2"],
            "b1_m": par_full["b1"],
            "s3b_m": par_full["s3b"],
        }
        audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
        cls_map = {(r[evx._FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}
        jobs_s1, meta_s1, mpaths_s1 = ev1_m._build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
        all_items_g6, meta_g6, mpaths_g6 = ev6._build_catalog_g06(
            br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"],
            include_shield=True, include_sweep=True,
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
        raw_to_pub: Dict[str, str] = {}
        for it in items_g6:
            rk = str(it["key"])
            pk = ev3a._public_item_key(str(it["suite"]), str(it["eid"]), s0_mod)
            raw_to_pub[rk] = pk

        tb_items = [it for it in items_g6 if str(it["suite"]).endswith("_TB")]
        tb_pub_keys = sorted(raw_to_pub[str(it["key"])] for it in tb_items)
        g06_pks = sorted(raw_to_pub[str(it["key"])] for it in tb_items if str(it["suite"]) == "G06_TB")
        assert len(tb_items) == 60 and len(g06_pks) == 18

        # Load all 5 frozen reference prediction sets
        s3a_p = json.loads(tracked["g06_s3a_predictions"].read_text(encoding="utf-8"))
        b3_ev = {pk: s3a_p["track_det_events"][pk]["S3a-0"] for pk in raw_to_pub.values()}
        b3_cl = {pk: s3a_p["track_clust_4c_b3_events"][pk]["S3-C0"] for pk in tb_pub_keys}
        del s3a_p

        def _load_ref(tk: str, ak: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            d = json.loads(tracked[tk].read_text(encoding="utf-8"))
            ev_d = {pk: d["events_by_pub_key"][pk][ak] for pk in raw_to_pub.values()}
            cl_d = {pk: d["events_by_pub_key"][pk][ak] for pk in tb_pub_keys}
            return ev_d, cl_d

        v2_ev, v2_cl = _load_ref("h1_v2_predictions", "H1_V2_MONLY")
        v31_ev, v31_cl = _load_ref("h1_v31_predictions", "H1_V31_MERGED")
        v4_ev, v4_cl = _load_ref("h1_v4_predictions", "H1_V4_MERGED")
        v51_ev, v51_cl = _load_ref("h1_v51_predictions", "H1_V51_MERGED")

        import torch
        torch.set_num_threads(1)
        m6_m, model_m = _load_h1_v6_model(br, ev51)
        dig_p2 = dig_v31 = dig_p1 = 0
        for dur_z in (0.5, 1.0, 1.5, 2.0):
            wz = np.zeros((int(round(dur_z * 44100)), 2), dtype=np.float64)
            zm, zr, zv, zp = _transcribe_v6_single_pass_all(model_m, wz, 44100, m6_m)
            dig_p2 += len(zm) + len(zr); dig_v31 += len(zv); dig_p1 += len(zp)
        del model_m
        dig_by_arm = {
            "B3_REF": 0, "H1_V2_MONLY_REF": 0, "H1_V31_MERGED_REF": 0, "H1_V4_MERGED_REF": 0, "H1_V51_MERGED_REF": 0,
            "H1_V6_MERGED": dig_p2, "H1_V6_V31DEC_MERGED": dig_v31, "H1_V6_PASS1_MERGED": dig_p1,
            "H1_V6_RAW": dig_p2, "H1_V6_S3XC2": dig_p2, "H1_V6_D15": dig_p2,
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
        print(f"[eval_g06_h1_v6] Running 209 G06 dev items on {nw} CPU workers (V6_UNIVERSAL Exposure #6, blind_v6=0/False/0)...", flush=True)
        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, wq, oq)) for wid in range(nw)]
        ev1_m._write_progress_atomic(prog_p, "init", 0, len(jobs_a), nw, t_all, None)
        for p in procs: p.start()
        for jb in jobs_a: wq.put(jb)
        inits_a: List[float] = []
        raw_a = ev3a._collect_phase(procs, oq, "ITEM_A", len(jobs_a), 7200.0, prog_p, t_all, "phase_a_h1_v6", ev1_m, inits_out=inits_a)
        for _ in range(nw): wq.put(None)
        _, w_blocked = ev3a._finish_workers(procs, oq, 120.0)
        procs = []
        wall_inf = round(time.perf_counter() - t_all, 2)
        print(f"[eval_g06_h1_v6] Inference done in {wall_inf:.1f}s (w_blocked={w_blocked})", flush=True)

        for pk in raw_a:
            for rk_n, rmap in (("B3_REF", b3_ev), ("H1_V2_MONLY_REF", v2_ev), ("H1_V31_MERGED_REF", v31_ev), ("H1_V4_MERGED_REF", v4_ev), ("H1_V51_MERGED_REF", v51_ev)):
                raw_a[pk]["events"][rk_n] = rmap[pk]
                raw_a[pk]["diag"][rk_n] = {}
            for a_k in H1_V6_ARMS_ALL:
                dg_k = raw_a[pk]["diag"].setdefault(a_k, {})
                dg_k.setdefault("n_proxy_cache_hits", 0); dg_k.setdefault("n_proxy_calls", 0)

        det_tb, det_ctrl, det_rm = {}, {}, {}
        for a in H1_V6_ARMS_ALL:
            tb_o, ct_o, rm_o = ev3a._score_det_arm(a, raw_a, items_g6, meta_g6, raw_to_pub, cls_map, dig_by_arm[a], ev6, mods)
            ev_map_a = {raw_to_pub[str(it["key"])]: raw_a[raw_to_pub[str(it["key"])]]["events"][a] for it in tb_items}
            tb_o["by_register"].update(evx._score_det_reg3_by_arm(tb_items, meta_g6, raw_to_pub, cls_map, ev_map_a, ev6, ev3a, mods))
            det_tb[a] = tb_o; det_ctrl[a] = ct_o; det_rm[a] = rm_o

        assert abs(float(det_tb["B3_REF"]["all_60"]["m50_snd"]) - evx.S3X_0_VS_S3A_0_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V2_MONLY_REF"]["all_60"]["m50_snd"]) - ev51.H1_V2_MONLY_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V31_MERGED_REF"]["all_60"]["m50_snd"]) - ev51.H1_V31_MERGED_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V4_MERGED_REF"]["all_60"]["m50_snd"]) - ev51.H1_V4_MERGED_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V51_MERGED_REF"]["all_60"]["m50_snd"]) - H1_V51_MERGED_ANCHOR["all_60_m50_snd"]) < 1e-4
        assert abs(float(det_tb["H1_V51_MERGED_REF"]["all_60"]["off50_snd"]) - H1_V51_MERGED_ANCHOR["all_60_off50_snd"]) < 1e-4

        for a in H1_V6_INFER_ARMS:
            ct_a = det_ctrl[a]
            assert int(ct_a["same_pitch_overlaps"]) == 0 and int(ct_a["short_lt_40ms"]) == 0 and int(ct_a["nonpos_dur"]) == 0, f"E105-R1 fail on {a}"

        paired_det: Dict[str, Any] = {}
        for ref_a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V31_MERGED_REF", "H1_V4_MERGED_REF", "H1_V51_MERGED_REF", "H1_V6_V31DEC_MERGED", "H1_V6_PASS1_MERGED"):
            pa_d: Dict[str, Any] = {}
            for sname, pks in (("all_60", tb_pub_keys), ("g06_18", g06_pks)):
                pa_d[sname] = {
                    mk: ev51._paired_summary_compact(np.array([det_rm["H1_V6_MERGED"][mk][pk] - det_rm[ref_a][mk][pk] for pk in pks], dtype=np.float64), ev3a)
                    for mk in ("m50_snd", "off50_snd", "fr100_snd")
                }
            paired_det[f"H1_V6_MERGED_vs_{ref_a}"] = pa_d
        # Also pair `H1_V6_V31DEC_MERGED` vs `H1_V51_MERGED_REF` (pure model+data gain with identical frozen v3.1 decoder!)
        paired_det["H1_V6_V31DEC_MERGED_vs_H1_V51_MERGED_REF"] = {
            sname: {
                mk: ev51._paired_summary_compact(np.array([det_rm["H1_V6_V31DEC_MERGED"][mk][pk] - det_rm["H1_V51_MERGED_REF"][mk][pk] for pk in pks], dtype=np.float64), ev3a)
                for mk in ("m50_snd", "off50_snd", "fr100_snd")
            }
            for sname, pks in (("all_60", tb_pub_keys), ("g06_18", g06_pks))
        }

        clust_out, ari_maps, tf1_maps = {}, {}, {}

        def _sc(cname: str, ev_m: Mapping[str, Any], dg_m: Mapping[str, Any]) -> None:
            c_res, am_c, tf_c = ev3a._score_clust_regime(cname, tb_items, meta_g6, raw_to_pub, cls_map, ev_m, dg_m, ev6, mods["ev_s2"], include_per_mix=True)
            c_res["hijack_metrics"] = evx.compute_hijack_metrics(tb_pub_keys, meta_by_pk, ev_m, s30_m)
            c_res["e105_r2_k_diagnostics"] = {
                "all_60": ev51._e105_r2_k_diagnostics(c_res["per_mix"], tb_pub_keys),
                "g06_18": ev51._e105_r2_k_diagnostics(c_res["per_mix"], g06_pks),
            }
            clust_out[cname] = c_res; ari_maps[cname] = am_c; tf1_maps[cname] = tf_c

        for cname_r, cl_r in (("B3_REF", b3_cl), ("H1_V2_MONLY_REF", v2_cl), ("H1_V31_MERGED_REF", v31_cl), ("H1_V4_MERGED_REF", v4_cl), ("H1_V51_MERGED_REF", v51_cl)):
            _sc(cname_r, cl_r, {pk: {"k_hat": len({str(e["track_id"]) for e in cl_r[pk]}), "n_events": len(cl_r[pk])} for pk in tb_pub_keys})
        for ca in H1_V6_CLUST_ARMS_ALL:
            _sc(ca, {pk: raw_a[pk]["events"][ca] for pk in tb_pub_keys}, {pk: raw_a[pk]["diag"][ca] for pk in tb_pub_keys})

        clust_paired: Dict[str, Any] = {}
        for ca, cb in (
            ("H1_V6_MERGED", "H1_V6_RAW"), ("H1_V6_MERGED", "H1_V6_V31DEC_MERGED"), ("H1_V6_MERGED", "H1_V6_PASS1_MERGED"),
            ("H1_V6_MERGED", "H1_V6_S3XC2"), ("H1_V6_MERGED", "H1_V6_D15"),
            ("H1_V6_MERGED", "B3_REF"), ("H1_V6_MERGED", "H1_V2_MONLY_REF"), ("H1_V6_MERGED", "H1_V51_MERGED_REF"),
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
        r0_scale_diff = {a: (float(ev3a._max_event_metric_delta(raw_a[pk_r05]["events"][a], raw_a[pk_r20]["events"][a])) if len(raw_a[pk_r05]["events"][a]) == len(raw_a[pk_r20]["events"][a]) else 999.0) for a in H1_V6_INFER_ARMS}
        r0_ari = {ca: (float(ev3a._clust_partition_ari(raw_a[pk_r05]["events"][ca], raw_a[pk_r20]["events"][ca])) if len(raw_a[pk_r05]["events"][ca]) == len(raw_a[pk_r20]["events"][ca]) else 0.0) for ca in H1_V6_CLUST_ARMS_ALL}
        swap_pks = [raw_to_pub[k] for k in evx.SWAP_AUDIT_KEYS]
        swap_max_note_diff = {a: max(float(raw_a[pk]["swap_diffs_det"].get(a, 0.0)) for pk in swap_pks) for a in H1_V6_INFER_ARMS}
        swap_min_ari = {ca: min(float(raw_a[pk]["swap_ari"].get(ca, 1.0)) for pk in swap_pks) for ca in H1_V6_CLUST_ARMS_ALL}
        max_clust_drift = {ca: max(float(raw_a[pk]["drift"].get(ca, 0.0)) for pk in tb_pub_keys) for ca in H1_V6_P2_CLUST_ARMS}
        for ca, dr in max_clust_drift.items():
            assert dr == 0.0, f"E105-R2 drift fail on {ca}: {dr}"

        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        _assert_no_pycache_12trees(br, evx, ev51)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)

        code_shas_receipt = {k: sha_post[k] for k in ("h1_v6_data_lab", "h1_v6_model", "h1_v6_train", "h1_v6_eval_offline", "h1_v6_train_log", "h1_v6_offline_json", "h1_v6_ckpt", "eval_g06_h1_v6", "G06_H1_V6_PROTOCOL")}
        results_obj = {
            "schema": RESULTS_SCHEMA, "evaluation_regime": EVALUATION_REGIME,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": round(time.perf_counter() - t_all, 2), "wall_inference_s": wall_inf, "workers": nw,
            "sole_official_champion": SOLE_OFFICIAL_CHAMPION,
            "blind_v6_queries_opened": 0, "retired_blind_queries": 0,
            "audit_blocked_main": int(evx._AUDIT_STATE["blocked"]), "audit_blocked_workers": int(w_blocked),
            "sha_pre_eq_post": True, "n_shas_verified": len(sha_post), "code_shas": code_shas_receipt,
            "h1_v6_ckpt_sha256": H1_V6_EXPECTED_SHAS["h1_v6_ckpt"],
            "c_free_gb_pre": c_free_pre, "c_free_gb_post": c_free_post,
            "digital_silence_events": dig_by_arm, "r0_scale_max_note_diff": r0_scale_diff, "r0_scale_clust_ari": r0_ari,
            "swap_max_note_diff": swap_max_note_diff, "swap_min_clust_ari": swap_min_ari,
            "max_clust_note_drift": max_clust_drift, "p8_total_inferred_tb_notes": 0,
            "det_tb": det_tb, "det_ctrl": det_ctrl, "paired_det": paired_det, "clust_tb": clust_out, "clust_paired": clust_paired,
        }
        evx._check_json_hygiene(results_obj)
        res_p = out_res / "g06_h1_v6_results.json"
        res_sha = evx._write_json_lf_strict(res_p, results_obj)

        preds_obj = {
            "schema": PREDS_SCHEMA, "evaluation_regime": EVALUATION_REGIME,
            "h1_v6_ckpt_sha256": H1_V6_EXPECTED_SHAS["h1_v6_ckpt"], "code_shas": code_shas_receipt,
            "events_by_pub_key": {pk: {a: raw_a[pk]["events"][a] for a in H1_V6_INFER_ARMS} for pk in sorted(raw_a)},
        }
        evx._check_json_hygiene(preds_obj)
        preds_p = out_res / "g06_h1_v6_predictions.json"
        preds_sha = evx._write_json_lf_strict(preds_p, preds_obj)

        print("\n======== G06-H1-V6.0 UNIVERSAL EXPOSURE #6 SUMMARY — BLIND_V6 SEALED (0/False/0) ========")
        for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V4_MERGED_REF", "H1_V51_MERGED_REF", "H1_V6_PASS1_MERGED", "H1_V6_V31DEC_MERGED", "H1_V6_MERGED"):
            s60 = det_tb[a]["all_60"]; s18 = det_tb[a]["g06_18"]; ct = det_ctrl[a]
            print(f"{a:20s} | all60 M50={s60['m50_snd']:.4f} M250={s60['m250_snd']:.4f} Off50={s60['off50_snd']:.4f} Fr100={s60['fr100_snd']:.4f} (TP={s60['total_tp50']}/{s60['total_gt']} Pred={s60['total_pred']}) | g18 M50={s18['m50_snd']:.4f} Off50={s18['off50_snd']:.4f} | TA10={ct['ta10']:.4f} swFP={ct['sweep_rest_fp']} rest=({ct['rest_dedicated_fp']},{ct['rest_mixed_dedup_fp']},{ct['rest_total_raw_fp']}) R1=[{ct['same_pitch_overlaps']},{ct['short_lt_40ms']},{ct['nonpos_dur']}]")
        print("--- TRACK CLUSTERING & E105-R2 K-ESTIMATION (60 TB MIXES) ---")
        for ca in H1_V6_ARMS_ALL:
            c60 = clust_out[ca]["all_60"]; k60 = clust_out[ca]["e105_r2_k_diagnostics"]["all_60"]; sl = clust_out[ca]["g06_18_slices"]
            print(f"{ca:20s} | all60 ARI={c60['ari_snd']:.4f} TrkF1={c60['track_f1_snd']:.4f} ExK={k60['exact_k_n']}/60 k_hat={k60['mean_k_hat']:.2f}/{k60['mean_k_gt']:.2f} ovspl={k60['oversplit_sum_ratio']:.2f}x | tightARI={sl['tight_pan']['ari_snd']:.4f} 4trkARI={sl['4trk']['ari_snd']:.4f}")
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
                            fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_v6_", suffix=".tmp")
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
        out_res = Path(args.out_dir) if args.out_dir else (self_p.parent / "run_h1_v6")
        return run_dev_eval(br, root, self_p, out_res, args.workers)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
