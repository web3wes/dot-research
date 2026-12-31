#!/usr/bin/env python3
"""`G06-H1-v3.1` Dev-Informed (`E105-R5`) `G06 dev`-ONLY CPU Evaluator for `H1-StereoHarmNet v3.1`.

Strictly `G06 dev` ONLY, CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `0` `blind_v6` queries (`0/False/0`),
`0` retired blind reads (`G01..G05`), `0` banks, `0` real audio used during training:
- Satisfies every Entry 105 & Entry 107 binding requirement (`E105-R1..R7`, `E106-A1..A4`, `E107-R1..R5`):
  - `E105-R1`: Deterministic `same_pitch_overlaps == 0`, `short_lt_40ms == 0`, `nonpos_dur == 0`.
  - `E105-R2`: Explicit merge/`K`-estimator stage (`H1_V31_MERGED`) with strict `1`-factor contrast
    against `H1_V31_RAW` on bit-identical notes (`max_event_metric_delta == 0.0`), reporting `ExactK`,
    `k_hat` distribution, `over_split_ratio`, `TrackF1`, and `ARI` side by side.
  - `E105-R3`: Measured-only (`0` inferred notes; physical `h = 1..3` `SNR >= 2.5 dB` gate).
  - `E105-R4` / `E107-R3`: Untouched held-out synthetic suite `H01..H24` evaluated separately with
    all code SHAs and cross-version `v2`/`v3` anchors + `E107-R1(a)` `v3` decoder ablation.
  - `E105-R5`: Every `G06 dev` output explicitly tagged `dev-informed` (`blind_v6` sealed `0/False/0`).
  - `E105-R7` / `E107-R4`: Byte-frozen prior to Director Entry 108 ratification (`0` post-ratification edits).
- Evaluates `7` arms identically across all `209` `G06 dev` temporal items (`60` TB mixes,
  `77` `TA10` excerpts, `72` reverb-sweep excerpts) + `4` digital silence probes + `4` `SWAP_AUDIT_KEYS`:
  1. `B3_REF`: SHA-pinned frozen official champion `B3` (`S3a-0` / `S3-C0`) with parity assertions.
  2. `H1_V2_MONLY_REF`: SHA-pinned frozen `H1 v2` measured-only (`4faf5cdd...`) with parity assertions.
  3. `H1_V3_MERGED_REF`: SHA-pinned certified `H1 v3` (`3cea3fd2...`) with parity assertions.
  4. `H1_V31_MERGED`: Primary `H1 v3.1` measured-only + deterministic outlier absorption & centroid-cosine merge.
  5. `H1_V31_RAW`: Exact `E105-R2` `1`-factor contrast (`use_merge=False`) on bit-identical `H1 v3.1` notes.
  6. `H1_V31_S3XC2`: Exact stripped `H1 v3.1` notes (`0.0` drift) + byte-frozen `g06_s3x_clust.py` `S3X-C2`.
  7. `H1_V31_D15`: Exact stripped `H1 v3.1` notes (`0.0` drift) + byte-frozen `D15` (`S3X-C0`).
- Strictly pure import (`AST top_expr == []`), LF `cr=0`, trailing LF, `0` literal at-signs, `0` forbidden tokens.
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

RESULTS_SCHEMA = "g06_h1_v31_results_v1.0"
PREDS_SCHEMA = "g06_h1_v31_predictions_v1.0"
EVALUATION_REGIME = "G06_dev_ONLY_dev_informed_E105_R5"
SOLE_OFFICIAL_CHAMPION = "arm5_g04_s3b_b2_b1_d15"
MIDI_LO_88 = 21
MIDI_HI_88 = 108

# Decoding & clustering parameters (exact model defaults, frozen prior to Entry 108 ratification; 0 dev tuning)
DECODE_PARAMS: Dict[str, Any] = {
    "on_thr": 0.55,
    "fr_thr": 0.38,
    "off_thr": 0.50,
    "min_dur_s": 0.040,
    "snr_gate_db": 2.5,
    "dist_thr": 0.45,
    "merge_cos_thr": 0.72,
}

H1_V31_EXPECTED_SHAS: Dict[str, str] = {
    "h1_v31_frontend": "f6dbcbd90d568ca2c9becec425641149ff99b7ee5a741f4e7675f39f34586f25",
    "h1_v3_synth_lab": "2ce75b28cfebb6c3f6cc4f7d78831759054fa6241594f04dec2423139e00387c",
    "h1_v31_model": "aebfc4a114a43dabdfbf7ba564ae64b165164f45b13bd70588f9dc53c519b71d",
    "h1_v31_train": "16a51c12df9c05c369fcad3b4ab167ff36fb53a78fe63ad23e75a70d6822ef46",
    "h1_v31_eval_heldout": "0808cdc0df5558f12fb9e546fb6e106e044c1901dd2aa68efdbe06e685b93e37",
    "h1_v31_ckpt": "72d2219c1a13f1a2acc507cbe088f10b12182c77d4d208e7cc980cb5a356c653",
    "h1_v2_predictions": "4faf5cdd73f6bdbcd5bbf2f990df6ec98f2822e0f179d44ca8d8e1bd33eaf86d",
    "h1_v2_results": "0cb66c43cb4be6b081d29d22d38e6f324646c85989305ffe1f0103d3413db6bf",
    "h1_v3_predictions": "3cea3fd2f7f5ccdc47915724729c86dcb66336a8e831ae0f9d4b0ed5aaceec0c",
    "h1_v3_results": "f422d0b768d3097e115dca6f330df1620d893acbf3f64a177fea8a34d68a44e8",
    "e105_r6_diagnosis": "a8e226b73eecdb05184b1b27b601fccae01cc4b50dadf41e9588c61fb0909e76",
    "g06_h1_v3_report": "f5bbc48455b93f435aadd9e45b92f3df93e4a8a3edc42b6988b09d3f27bac3ba",
}

H1_V2_MONLY_ANCHOR: Dict[str, float] = {
    "all_60_m50_snd": 0.5105,
    "g06_18_m50_snd": 0.4310,
    "all_60_off50_snd": 0.2889,
}

H1_V3_MERGED_ANCHOR: Dict[str, float] = {
    "all_60_m50_snd": 0.4729,
    "g06_18_m50_snd": 0.4043,
    "all_60_off50_snd": 0.1977,
}

H1_V31_ARMS_ALL: Tuple[str, ...] = (
    "B3_REF",
    "H1_V2_MONLY_REF",
    "H1_V3_MERGED_REF",
    "H1_V31_MERGED",
    "H1_V31_RAW",
    "H1_V31_S3XC2",
    "H1_V31_D15",
)
H1_V31_INFER_ARMS: Tuple[str, ...] = ("H1_V31_MERGED", "H1_V31_RAW", "H1_V31_S3XC2", "H1_V31_D15")
H1_V31_CLUST_ARMS: Tuple[str, ...] = ("H1_V31_MERGED", "H1_V31_RAW", "H1_V31_S3XC2", "H1_V31_D15")
_PRIV_TOK = "custodian_" + "private"
EVX_SHA_FROZEN = "67606366374fdd3ceb1e2b0be32ac49f744cded0a2785c5ee314cf3b838b276a"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mod(name: str, p: Path, exp_sha: Optional[str] = None) -> Any:
    if exp_sha is not None:
        got = sha256_file(p)
        if got != exp_sha:
            raise AssertionError(f"SHA mismatch on {p}: got={got} exp={exp_sha}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None, f"Cannot load {p}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _assert_no_pycache_9trees(br: Path, evx: Any) -> None:
    evx._assert_no_pycache_6trees(br)
    found: List[str] = []
    for sub in ("G06_H1_joint_scene", "G06_H1_v3_domain_bridge", "G06_H1_v31_clean_bridge"):
        root_t = br / "studies" / sub
        if root_t.exists():
            for dp, dnames, fnames in os.walk(root_t):
                if "__pycache__" in dnames:
                    found.append(str(Path(dp) / "__pycache__"))
                for fn in fnames:
                    if fn.endswith((".pyc", ".pyo")):
                        found.append(str(Path(dp) / fn))
    if found:
        raise AssertionError(f"Forbidden bytecode in H1 study trees: {found[:8]}")


def _validate_out_dir_v31(br: Path, out_res: Path) -> Path:
    v31_root = (br / "studies" / "G06_H1_v31_clean_bridge").resolve()
    rp = out_res.resolve()
    if rp == v31_root:
        raise ValueError(f"--out-dir must be a subdir inside {v31_root}, not study root itself")
    try:
        rel = rp.relative_to(v31_root)
    except ValueError as exc:
        raise ValueError(f"--out-dir must live strictly inside {v31_root}, got {rp}") from exc
    low = str(rel).lower()
    for bad in ("blind", _PRIV_TOK, "private", "external_eval"):
        if bad in low:
            raise ValueError(f"Forbidden token {bad!r} in --out-dir: {rp}")
    return rp


def _load_h1_v31_model(v31_dir: Path, ckpt_path: Path) -> Tuple[Any, Any]:
    import torch
    if str(v31_dir) not in sys.path:
        sys.path.insert(0, str(v31_dir))
    load_mod("stereo_frontend_v31", v31_dir / "stereo_frontend_v31.py", H1_V31_EXPECTED_SHAS["h1_v31_frontend"])
    h1_mod = load_mod("h1_v31_model", v31_dir / "h1_v31_model.py", H1_V31_EXPECTED_SHAS["h1_v31_model"])
    got_ck = sha256_file(ckpt_path)
    if got_ck != H1_V31_EXPECTED_SHAS["h1_v31_ckpt"]:
        raise AssertionError(f"SHA mismatch on {ckpt_path}: got={got_ck} exp={H1_V31_EXPECTED_SHAS['h1_v31_ckpt']}")
    dev = torch.device("cpu")
    ck = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    arch = ck.get("arch", {})
    model = h1_mod.StereoHarmNetV31(
        d_model=int(arch.get("d_model", 192)),
        n_heads=int(arch.get("n_heads", 6)),
        n_emb_sym=int(arch.get("n_emb_sym", 10)),
        n_emb_anti=int(arch.get("n_emb_anti", 8)),
    ).to(dev).eval()
    model.load_state_dict(ck["model_state"])
    return h1_mod, model


def _canon_tid(raw: Any) -> str:
    s = str(raw)
    if s.startswith("track_"):
        return s
    return f"track_{s}"


def _sanitize_h1_events(evs: Sequence[Mapping[str, Any]], include_track: bool = True) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for e in evs:
        d: Dict[str, Any] = {
            "pitch_midi": int(e["pitch_midi"]),
            "onset_s": round(float(e["onset_s"]), 4),
            "offset_s": round(float(e["offset_s"]), 4),
        }
        if include_track:
            d["track_id"] = _canon_tid(e.get("track_id", 1))
        out.append(d)
    out.sort(key=lambda x: (x["onset_s"], x["pitch_midi"], x["offset_s"], str(x.get("track_id", "track_1"))))
    return out


def _run_h1_v31_item_arms(
    wav: np.ndarray,
    sr: int,
    h1_mod: Any,
    model: Any,
    need_s3xc: bool,
    bank: Any,
    cal: Dict[str, Any],
    centers_hz: np.ndarray,
    s1b_m: Any,
    s2b_m: Any,
    clsc: Any,
    clust_m: Any,
    ev3a: Any,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]], Dict[str, float]]:
    import torch
    dev = torch.device("cpu")
    raw_m, raw_r = h1_mod.transcribe_waveform_v31(
        model,
        wav,
        device=dev,
        sr=sr,
        on_thr=float(DECODE_PARAMS["on_thr"]),
        fr_thr=float(DECODE_PARAMS["fr_thr"]),
        off_thr=float(DECODE_PARAMS["off_thr"]),
        min_dur_s=float(DECODE_PARAMS["min_dur_s"]),
        snr_gate_db=float(DECODE_PARAMS["snr_gate_db"]),
        dist_thr=float(DECODE_PARAMS["dist_thr"]),
        merge_cos_thr=float(DECODE_PARAMS["merge_cos_thr"]),
        return_both_clust=True,
    )
    ev_mrg = _sanitize_h1_events(raw_m, include_track=True)
    ev_raw = _sanitize_h1_events(raw_r, include_track=True)
    unlbl = ev3a._strip_unlabeled(ev_mrg)

    k_mrg = len({str(e["track_id"]) for e in ev_mrg}) if ev_mrg else 0
    k_raw = len({str(e["track_id"]) for e in ev_raw}) if ev_raw else 0

    events_out: Dict[str, List[Dict[str, Any]]] = {
        "H1_V31_MERGED": ev_mrg,
        "H1_V31_RAW": ev_raw,
    }
    diag_out: Dict[str, Dict[str, Any]] = {
        "H1_V31_MERGED": {"k_hat": int(k_mrg), "n_events": len(ev_mrg), "n_inferred": 0},
        "H1_V31_RAW": {"k_hat": int(k_raw), "n_events": len(ev_raw), "n_inferred": 0},
    }
    drift_out: Dict[str, float] = {
        "H1_V31_MERGED": 0.0,
        "H1_V31_RAW": float(ev3a._max_event_metric_delta(unlbl, ev_raw)) if len(unlbl) == len(ev_raw) else 999.0,
    }

    if need_s3xc and len(unlbl) > 0:
        fe_cur = s1b_m.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
        cl_ev, cl_dg = clust_m.run_all_s3x_clust_arms_for_events(
            unlbl, cal, centers_hz, fe_cur, s2b_m, clsc, forced_k=None,
        )
        events_out["H1_V31_S3XC2"] = _sanitize_h1_events(cl_ev["S3X-C2"], include_track=True)
        events_out["H1_V31_D15"] = _sanitize_h1_events(cl_ev["S3X-C0"], include_track=True)
        diag_out["H1_V31_S3XC2"] = dict(cl_dg["S3X-C2"])
        diag_out["H1_V31_D15"] = dict(cl_dg["S3X-C0"])
        drift_out["H1_V31_S3XC2"] = float(ev3a._max_event_metric_delta(unlbl, events_out["H1_V31_S3XC2"]))
        drift_out["H1_V31_D15"] = float(ev3a._max_event_metric_delta(unlbl, events_out["H1_V31_D15"]))
    else:
        events_out["H1_V31_S3XC2"] = copy.deepcopy(ev_mrg)
        events_out["H1_V31_D15"] = copy.deepcopy(ev_mrg)
        diag_out["H1_V31_S3XC2"] = {"k_hat": int(k_mrg), "n_events": len(ev_mrg)}
        diag_out["H1_V31_D15"] = {"k_hat": int(k_mrg), "n_events": len(ev_mrg)}
        drift_out["H1_V31_S3XC2"] = 0.0
        drift_out["H1_V31_D15"] = 0.0

    return events_out, diag_out, drift_out


def _e105_r2_k_diagnostics(per_mix: Mapping[str, Mapping[str, Any]], pks: Sequence[str]) -> Dict[str, Any]:
    """Explicit `E105-R2` track-count diagnostics: `ExactK`, `k_hat` dist, `over_split_ratio`."""
    n = len(pks)
    kh_list = [int(per_mix[pk]["k_hat"]) for pk in pks]
    kg_list = [int(per_mix[pk]["k_gt"]) for pk in pks]
    ex_n = sum(1 for a, b in zip(kh_list, kg_list) if a == b)
    under_n = sum(1 for a, b in zip(kh_list, kg_list) if a < b)
    over_n = sum(1 for a, b in zip(kh_list, kg_list) if a > b)
    sum_kh = sum(kh_list)
    sum_kg = sum(kg_list)
    hist_kh: Dict[str, int] = {}
    for k in sorted(set(kh_list)):
        hist_kh[str(k)] = int(sum(1 for x in kh_list if x == k))
    hist_kg: Dict[str, int] = {}
    for k in sorted(set(kg_list)):
        hist_kg[str(k)] = int(sum(1 for x in kg_list if x == k))
    return {
        "n_mixes": int(n),
        "exact_k_n": int(ex_n),
        "exact_k_rate": round(float(ex_n) / float(max(n, 1)), 4),
        "under_split_n": int(under_n),
        "over_split_n": int(over_n),
        "mean_k_hat": round(float(np.mean(kh_list)) if kh_list else 0.0, 4),
        "mean_k_gt": round(float(np.mean(kg_list)) if kg_list else 0.0, 4),
        "oversplit_sum_ratio": round(float(sum_kh) / float(max(sum_kg, 1)), 4),
        "oversplit_mean_ratio": round(
            float(np.mean([float(a) / float(max(b, 1)) for a, b in zip(kh_list, kg_list)])) if kh_list else 0.0,
            4,
        ),
        "mean_abs_k_err": round(
            float(np.mean([abs(a - b) for a, b in zip(kh_list, kg_list)])) if kh_list else 0.0,
            4,
        ),
        "k_hat_hist": hist_kh,
        "k_gt_hist": hist_kg,
    }


def _paired_summary_compact(diffs: np.ndarray, ev3a: Any) -> Dict[str, Any]:
    ps = ev3a._paired_summary(diffs)
    return {
        "mean_diff": float(ps["mean_6dp"]),
        "wtl": ps["wtl"],
        "p1_t": round(float(ps["_p1_t_raw"]), 6) if ps["_p1_t_raw"] is not None else None,
    }


def _worker_fn(wid: int, br_str: str, cal_pack: Dict[str, Any], work_q: Any, out_q: Any) -> None:
    for v in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
    ):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    t_init = time.perf_counter()
    try:
        import torch
        torch.set_num_threads(1)
        assert __debug__, "Worker must NOT run with -O!"
        br = Path(br_str)
        v31_dir = br / "studies" / "G06_H1_v31_clean_bridge"
        s3x_dir = br / "studies" / "G06_S3X_coupled_precision_clust"
        evx = load_mod("eval_g06_s3x_v31w", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
        evx.install_audit_guard(f"G06-H1V31-W{wid}", allow_public_receipts=False)

        ev6 = load_mod("eval_g06_dev_v31w", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        ev1 = load_mod("eval_g06_s1_v31w", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s1"])
        ev3a = load_mod("eval_g06_s3a_v31w", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
        clsc = load_mod("g06_s3a_clust_v31w", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", evx.EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
        clust_m = load_mod("g06_s3x_clust_v31w", s3x_dir / "g06_s3x_clust.py", evx.CLUST_S3X_SHA)
        obs_g5s3 = load_mod("g05_s3_v31w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
        par_raw = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        b1_m, s1b_m, s2b_m = par_raw["b1"], par_raw["s1b"], par_raw["s2b"]
        banks: Dict[int, Any] = {sr: par_raw["s3a"].MultiResParsevalBankS3(sr=sr) for sr in (44100, 48000)}
        cals: Dict[int, Dict[str, Any]] = {44100: cal_pack["cal441_g4"], 48000: cal_pack["cal48_g4"]}
        centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)

        h1_mod, model = _load_h1_v31_model(v31_dir, v31_dir / "h1_v31_best.pt")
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
            sr = int(job["sr"])
            scale = float(job["scale"])
            wav = ev1._load_audio(Path(job["audio_abs"]), sr, scale)
            skip_flags = {
                "empty_wav": bool(len(wav) == 0),
                "wav_too_short": bool(0 < len(wav) < int(0.05 * sr)),
                "zero_energy": bool(len(wav) > 0 and float(np.max(np.abs(wav))) == 0.0),
            }
            need_s3xc = bool(job["run_clust_4c"])
            do_swap = bool(job["do_swap_audit"])

            if skip_flags["empty_wav"] or skip_flags["wav_too_short"]:
                events_out = {a: [] for a in H1_V31_INFER_ARMS}
                diag_out = {a: {"k_hat": 0, "n_events": 0, "n_inferred": 0} for a in H1_V31_INFER_ARMS}
                drift_out = {a: 0.0 for a in H1_V31_CLUST_ARMS}
                swap_diffs: Dict[str, float] = {}
                swap_cnts: Dict[str, int] = {}
                swap_ari: Dict[str, float] = {}
            else:
                events_out, diag_out, drift_out = _run_h1_v31_item_arms(
                    wav, sr, h1_mod, model, need_s3xc,
                    banks[sr], cals[sr], centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a,
                )
                swap_diffs = {}
                swap_cnts = {}
                swap_ari = {}
                if do_swap and not skip_flags["zero_energy"]:
                    w_sw = wav[:, ::-1].copy()
                    ev_sw, _, _ = _run_h1_v31_item_arms(
                        w_sw, sr, h1_mod, model, need_s3xc,
                        banks[sr], cals[sr], centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a,
                    )
                    for a in H1_V31_INFER_ARMS:
                        eq_a, md_a = ev3a._events_exact_equal(events_out[a], ev_sw[a], 0.0)
                        swap_diffs[a] = float(md_a)
                        swap_cnts[a] = 0 if eq_a else max(1, abs(len(events_out[a]) - len(ev_sw[a])))
                    for ca in H1_V31_CLUST_ARMS:
                        swap_ari[ca] = (
                            float(ev3a._clust_partition_ari(events_out[ca], ev_sw[ca]))
                            if len(events_out[ca]) == len(ev_sw[ca]) else 0.0
                        )

            dt_j = round(time.perf_counter() - t0, 3)
            t_work += dt_j
            out_q.put(("ITEM_A", wid, pk, {
                "events": events_out,
                "diag": diag_out,
                "drift": drift_out,
                "swap_diffs_det": swap_diffs,
                "swap_cnts_det": swap_cnts,
                "swap_ari": swap_ari,
                "skip_flags": skip_flags,
                "elapsed_s": dt_j,
            }))
        except BaseException:
            out_q.put(("ERR", wid, f"pk={pk}\n" + traceback.format_exc(), int(evx._AUDIT_STATE["blocked"])))
            return


def _selftest_spawn_worker(wid: int, work_q: Any, out_q: Any, br_str: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    br = Path(br_str)
    s3x_dir = br / "studies" / "G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_v31stw", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    evx.install_audit_guard(f"G06-H1V31-STW{wid}", allow_public_receipts=False)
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


def run_selftest(br: Path, self_p: Path) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    assert __debug__, "Must NOT run with -O!"
    t0 = time.perf_counter()
    import torch
    torch.set_num_threads(1)

    v31_dir = br / "studies" / "G06_H1_v31_clean_bridge"
    v3_dir = br / "studies" / "G06_H1_v3_domain_bridge"
    h1_v2_dir = br / "studies" / "G06_H1_joint_scene"
    s3x_dir = br / "studies" / "G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_v31st", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    evx.install_audit_guard("G06-H1V31-SELFTEST", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)

    ev6 = load_mod("eval_g06_dev_v31st", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev4 = load_mod("eval_g04_dev_v31st", br / "benchmarks/G04/eval_g04_dev.py", ev6.EXPECTED_SHAS["eval_g04_dev"])
    ev3a = load_mod("eval_g06_s3a_v31st", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    clsc = load_mod("g06_s3a_clust_v31st", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", evx.EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
    clust_m = load_mod("g06_s3x_clust_v31st", s3x_dir / "g06_s3x_clust.py", evx.CLUST_S3X_SHA)
    obs_g5s3 = load_mod("g05_s3_v31st", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
    cal_pack, s3_par, _, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
    b1_m, s1b_m, s2b_m = s3_par["b1"], s3_par["s1b"], s3_par["s2b"]
    bank44 = s3_par["s3a"].MultiResParsevalBankS3(sr=44100)
    cal44 = cal_pack["cal441_g4"]
    centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)

    for d_ins in (str(v31_dir), str(v3_dir)):
        if d_ins not in sys.path:
            sys.path.insert(0, d_ins)
    synth_m = load_mod("synth_lab_v3", v3_dir / "synth_lab_v3.py", H1_V31_EXPECTED_SHAS["h1_v3_synth_lab"])
    train_m = load_mod("train_h1_v31", v31_dir / "train_h1_v31.py", H1_V31_EXPECTED_SHAS["h1_v31_train"])
    h1_mod, model = _load_h1_v31_model(v31_dir, v31_dir / "h1_v31_best.pt")

    # ST-1: `E105-R1` exact `(0, 0, 0)` via frozen `ev4._same_pitch_overlaps_and_dur`,
    # exact `c^0` (`0.5x == 2.0x`), exact `L <-> R` swap symmetry, and `0.0` note drift (`E105-R2`).
    # Uses Selection Suite S01..S24 ONLY (`H01..H24` never touched by selftest!).
    sel_suite = synth_m.build_selection_suite_v3()
    tot_r1 = [0, 0, 0]
    for ci in (2, 6, 10):  # S03 slow pad, S07 dense poly7 4-trk, S11 tight-pan 3-trk
        wc = sel_suite[ci]["wav"]
        e05, _, d05 = _run_h1_v31_item_arms(wc * 0.5, 44100, h1_mod, model, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
        e20, _, _ = _run_h1_v31_item_arms(wc * 2.0, 44100, h1_mod, model, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
        esw, _, _ = _run_h1_v31_item_arms(wc[:, ::-1].copy(), 44100, h1_mod, model, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
        for a in H1_V31_INFER_ARMS:
            ov, np_d, sh_d = ev4._same_pitch_overlaps_and_dur(e05[a])
            tot_r1[0] += ov
            tot_r1[1] += np_d
            tot_r1[2] += sh_d
            assert (ov, np_d, sh_d) == (0, 0, 0), f"ST-1 E105-R1 violation on clip {ci} arm {a}: {(ov, np_d, sh_d)}"
            assert len(e05[a]) == len(e20[a]) == len(esw[a]) > 0, f"ST-1 count mismatch on {a}"
            assert ev3a._max_event_metric_delta(e05[a], e20[a]) == 0.0, f"ST-1 0.5x vs 2.0x note drift on {a}"
            assert ev3a._max_event_metric_delta(e05[a], esw[a]) == 0.0, f"ST-1 L<->R note drift on {a}"
        for ca in H1_V31_CLUST_ARMS:
            assert d05[ca] == 0.0, f"ST-1 E105-R2 cluster note drift != 0 on {ca}: {d05[ca]}"
            assert ev3a._clust_partition_ari(e05[ca], e20[ca]) == 1.0, f"ST-1 0.5x vs 2.0x ARI != 1 on {ca}"
            assert ev3a._clust_partition_ari(e05[ca], esw[ca]) == 1.0, f"ST-1 L<->R ARI != 1 on {ca}"
    print(f"[PASS 1] ST-1: E105-R1={tot_r1}, c^0 & L<->R exact, E105-R2 0.0 drift across all 4 H1_V31 arms")

    # ST-2: Native 48.0 kHz (`S18`) + `4/4` digital silence exact `0`
    it18 = sel_suite[17]
    em18, _ = h1_mod.transcribe_waveform_v31(
        model, it18["wav"], device=torch.device("cpu"), sr=48000,
        on_thr=float(DECODE_PARAMS["on_thr"]), fr_thr=float(DECODE_PARAMS["fr_thr"]),
        off_thr=float(DECODE_PARAMS["off_thr"]), min_dur_s=float(DECODE_PARAMS["min_dur_s"]),
        snr_gate_db=float(DECODE_PARAMS["snr_gate_db"]),
        dist_thr=float(DECODE_PARAMS["dist_thr"]), merge_cos_thr=float(DECODE_PARAMS["merge_cos_thr"]),
        return_both_clust=True,
    )
    m50_18, _, p50_18 = train_m._greedy_match_f1(it18["gt"], em18, 0.050, False)
    ari_18 = train_m._ari_from_pairs(it18["gt"], em18, p50_18)
    assert m50_18 >= 0.70 and ev4._same_pitch_overlaps_and_dur(em18) == (0, 0, 0), f"ST-2 48kHz S18 failed: m50={m50_18}"
    for dur_z in (0.5, 1.0, 1.5, 2.0):
        wz = np.zeros((int(round(dur_z * 44100)), 2), dtype=np.float64)
        ez_m, ez_r = h1_mod.transcribe_waveform_v31(
            model, wz, device=torch.device("cpu"), sr=44100,
            on_thr=float(DECODE_PARAMS["on_thr"]), fr_thr=float(DECODE_PARAMS["fr_thr"]),
            off_thr=float(DECODE_PARAMS["off_thr"]), min_dur_s=float(DECODE_PARAMS["min_dur_s"]),
            snr_gate_db=float(DECODE_PARAMS["snr_gate_db"]),
            dist_thr=float(DECODE_PARAMS["dist_thr"]), merge_cos_thr=float(DECODE_PARAMS["merge_cos_thr"]),
            return_both_clust=True,
        )
        assert len(ez_m) == 0 and len(ez_r) == 0
    print(f"[PASS 2] ST-2: Native 48 kHz S18 M50={m50_18:.4f} ARI={ari_18 if ari_18 is not None else 0.0:.3f} & 4/4 digital silence == 0")

    # ST-3: `S01`/`S02` `ST-9c` bright/dark triads & `S14` solo key-tracked piano (`k_hat == 1`)
    for idx_c in (0, 1):
        itc = sel_suite[idx_c]
        evc, _ = h1_mod.transcribe_waveform_v31(
            model, itc["wav"], device=torch.device("cpu"), sr=44100,
            on_thr=float(DECODE_PARAMS["on_thr"]), fr_thr=float(DECODE_PARAMS["fr_thr"]),
            off_thr=float(DECODE_PARAMS["off_thr"]), min_dur_s=float(DECODE_PARAMS["min_dur_s"]),
            snr_gate_db=float(DECODE_PARAMS["snr_gate_db"]),
            dist_thr=float(DECODE_PARAMS["dist_thr"]), merge_cos_thr=float(DECODE_PARAMS["merge_cos_thr"]),
            return_both_clust=True,
        )
        m50_c, _, _ = train_m._greedy_match_f1(itc["gt"], evc, 0.050, False)
        off_c, _, _ = train_m._greedy_match_f1(itc["gt"], evc, 0.050, True)
        assert m50_c >= 0.95 and off_c >= 0.85, f"ST-3 {itc['clip_id']} failed: m50={m50_c} off50={off_c}"
    it14 = sel_suite[13]
    ev14, _ = h1_mod.transcribe_waveform_v31(
        model, it14["wav"], device=torch.device("cpu"), sr=44100,
        on_thr=float(DECODE_PARAMS["on_thr"]), fr_thr=float(DECODE_PARAMS["fr_thr"]),
        off_thr=float(DECODE_PARAMS["off_thr"]), min_dur_s=float(DECODE_PARAMS["min_dur_s"]),
        snr_gate_db=float(DECODE_PARAMS["snr_gate_db"]),
        dist_thr=float(DECODE_PARAMS["dist_thr"]), merge_cos_thr=float(DECODE_PARAMS["merge_cos_thr"]),
        return_both_clust=True,
    )
    m50_14, _, _ = train_m._greedy_match_f1(it14["gt"], ev14, 0.050, False)
    k14 = len({int(e["track_id"]) for e in ev14})
    assert m50_14 >= 0.90 and 1 <= k14 <= 2, f"ST-3 S14 solo failed: m50={m50_14}, k_hat={k14}"
    print(f"[PASS 3] ST-3: S01/S02 ST-9c triads PASS & S14 36-st solo M50={m50_14:.4f} k_hat={k14} (disclosed key-track split check)")

    # ST-4: Real 2-worker spawn IPC + worker audit hook blocking blind/bank/board.json
    ctx = mp.get_context("spawn")
    wq, oq = ctx.Queue(), ctx.Queue()
    procs = [ctx.Process(target=_selftest_spawn_worker, args=(wid, wq, oq, str(br))) for wid in range(2)]
    try:
        for p in procs:
            p.start()
        for ji in range(4):
            wq.put({"pub_key": f"ST::{ji}"})
        inits: List[float] = []
        got = ev3a._collect_phase(procs, oq, "ITEM_A", 4, 60.0, None, t0, "st", None, inits_out=inits)
        assert len(got) == 4 and len(inits) == 2 and all(v == 3.0 for v in inits), f"ST-4 bad inits={inits}"
        for _ in range(2):
            wq.put(None)
        wt, wb = ev3a._finish_workers(procs, oq, 30.0)
        assert len(wt) == 2 and wb == 0
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
    print("[PASS 4] ST-4: 2-worker spawn IPC + worker audit hook (3/3 blind/bank/board.json blocked)")

    # ST-5: All frozen SHAs + H1 v2/v3 receipts + H1 v3.1 code + h1_v31_best.pt + 2/2 blind_v6 seals
    tr_p, exp_s = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    tr_p["eval_g06_s3x"] = s3x_dir / "eval_g06_s3x.py"
    exp_s["eval_g06_s3x"] = EVX_SHA_FROZEN
    v31_map = {
        "h1_v31_frontend": v31_dir / "stereo_frontend_v31.py",
        "h1_v3_synth_lab": v3_dir / "synth_lab_v3.py",
        "h1_v31_model": v31_dir / "h1_v31_model.py",
        "h1_v31_train": v31_dir / "train_h1_v31.py",
        "h1_v31_eval_heldout": v31_dir / "eval_heldout_v31.py",
        "h1_v31_ckpt": v31_dir / "h1_v31_best.pt",
        "h1_v2_predictions": h1_v2_dir / "run_h1_v2/g06_h1_predictions.json",
        "h1_v2_results": h1_v2_dir / "run_h1_v2/g06_h1_results.json",
        "h1_v3_predictions": v3_dir / "run_h1_v3/g06_h1_v3_predictions.json",
        "h1_v3_results": v3_dir / "run_h1_v3/g06_h1_v3_results.json",
        "e105_r6_diagnosis": h1_v2_dir / "e105_r6_diagnosis/E105_R6_DIAGNOSIS.md",
        "g06_h1_v3_report": v3_dir / "G06_H1_V3_REPORT.md",
    }
    tr_p.update(v31_map)
    exp_s.update(H1_V31_EXPECTED_SHAS)
    for ks, es in exp_s.items():
        gs = sha256_file(tr_p[ks])
        assert gs == es, f"ST-5 SHA mismatch on {ks}: got={gs} exp={es}"
    for sk in ("tier_a_g06_blind_seal_receipt.json", "tier_b_g06_blind_seal_receipt.json"):
        evx._check_seal_receipt(json.loads((br / "benchmarks/G06" / sk).read_text(encoding="utf-8")), sk)
    print(f"[PASS 5] ST-5: {len(exp_s)} frozen SHAs (incl. H1 v2/v3 receipts & v3.1 code/ckpt) & 2/2 blind_v6 seals exact")

    # ST-6: Hygiene, pure import (`AST top_expr == []`), zero `__pycache__` across 9 trees
    _assert_no_pycache_9trees(br, evx)
    for mp_p in (self_p.resolve(), v31_dir / "G06_H1_V31_PROTOCOL.md"):
        raw_m = mp_p.read_bytes()
        txt_m = raw_m.decode("utf-8")
        assert b"\r" not in raw_m and raw_m.endswith(b"\n") and chr(64) not in txt_m, f"ST-6 hygiene fail: {mp_p.name}"
        hits = [w for w in evx._FORB_SUBSTRS if w in txt_m.lower()]
        assert not hits, f"ST-6 forbidden token {hits} in {mp_p.name}"
    tree = ast.parse(self_p.read_text(encoding="utf-8"))
    top_expr = [
        n for n in tree.body
        if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    assert top_expr == [], f"ST-6 non-pure top_expr in {self_p.name}"
    print(f"[PASS 6] ST-6: LF/0-at/0-forb/pure-import & 9-tree zero __pycache__ verified ({time.perf_counter()-t0:.2f}s)")
    print("ALL 6/6 G06-H1-V31 SELFTESTS PASSED (0 real dataset audio reads, 0 board.json writes)")
    return 0


def run_dev_eval(br: Path, root: Path, self_p: Path, out_res: Path, workers: int) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    assert __debug__, "Must NOT run with -O!"
    t_all = time.perf_counter()
    v31_dir = br / "studies" / "G06_H1_v31_clean_bridge"
    v3_dir = br / "studies" / "G06_H1_v3_domain_bridge"
    h1_v2_dir = br / "studies" / "G06_H1_joint_scene"
    s3x_dir = br / "studies" / "G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_v31m", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    out_res = _validate_out_dir_v31(br, out_res)
    evx.install_audit_guard("G06-H1V31-MAIN", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=False)

    _assert_no_pycache_9trees(br, evx)
    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    ev6 = load_mod("eval_g06_dev_v31m", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev1_m = load_mod("eval_g06_s1_v31m", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s1"])
    ev3a = load_mod("eval_g06_s3a_v31m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    s30_m = load_mod("eval_g06_s3_0_v31m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3_0.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3_0"])
    obs_g5s3 = load_mod("g05_s3_v31m", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])

    tracked, exp_shas = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    tracked["eval_g06_s3x"] = s3x_dir / "eval_g06_s3x.py"
    exp_shas["eval_g06_s3x"] = EVX_SHA_FROZEN
    tracked.update({
        "h1_v31_frontend": v31_dir / "stereo_frontend_v31.py",
        "h1_v3_synth_lab": v3_dir / "synth_lab_v3.py",
        "h1_v31_model": v31_dir / "h1_v31_model.py",
        "h1_v31_train": v31_dir / "train_h1_v31.py",
        "h1_v31_eval_heldout": v31_dir / "eval_heldout_v31.py",
        "h1_v31_ckpt": v31_dir / "h1_v31_best.pt",
        "h1_v2_predictions": h1_v2_dir / "run_h1_v2/g06_h1_predictions.json",
        "h1_v2_results": h1_v2_dir / "run_h1_v2/g06_h1_results.json",
        "h1_v3_predictions": v3_dir / "run_h1_v3/g06_h1_v3_predictions.json",
        "h1_v3_results": v3_dir / "run_h1_v3/g06_h1_v3_results.json",
        "e105_r6_diagnosis": h1_v2_dir / "e105_r6_diagnosis/E105_R6_DIAGNOSIS.md",
        "g06_h1_v3_report": v3_dir / "G06_H1_V3_REPORT.md",
        "G06_H1_V31_PROTOCOL": v31_dir / "G06_H1_V31_PROTOCOL.md",
        "eval_g06_h1_v31": self_p.resolve(),
    })
    exp_shas.update(H1_V31_EXPECTED_SHAS)
    s0_mod = load_mod("run_g06_s0_v31m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])

    for sk in ("g06_seal_a", "g06_seal_b"):
        evx._check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)

    # Atomic `coordination/board.json` `cpu` lock reservation (restores verbatim in finally!)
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
            bmod = load_mod("coord_board_v31m", root / "coordination" / "board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_before_dict = copy.deepcopy(bd)
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {"agent": "gemini", "task": "eval_g06_h1_v31", "pid": os.getpid()}
                bd["active"]["cpu"] = dict(board_own_entry)
        out_res.mkdir(parents=True, exist_ok=True)

        cal_pack, _, par_full, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
        mods: Dict[str, Any] = {
            "helpers": load_mod("g01_ad_v31m", tracked["g01_adapter"], exp_shas["g01_adapter"]),
            "ev_g02": load_mod("ev_g02_v31m", tracked["eval_g02_dev"], exp_shas["eval_g02_dev"]),
            "ev_g02_s3b": load_mod("ev_g02_s3b_v31m", tracked["eval_g02_s3b"], exp_shas["eval_g02_s3b"]),
            "ev_g03": load_mod("ev_g03_v31m", tracked["eval_g03_dev"], exp_shas["eval_g03_dev"]),
            "ev_g04": load_mod("ev_g04_v31m", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
            "ev_g05": load_mod("ev_g05_v31m", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_s2": load_mod("ev_s2_v31m", tracked["eval_g02_s2"], exp_shas["eval_g02_s2"]),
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
        for ke, ev in exp_shas.items():
            assert sha_pre[ke] == ev, f"PRE SHA mismatch on {ke}: got={sha_pre[ke]} exp={ev}"

        # Public key maps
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

        # Load frozen `B3_REF`, `H1_V2_MONLY_REF`, and `H1_V3_MERGED_REF` from SHA-pinned receipts
        s3a_preds = json.loads(tracked["g06_s3a_predictions"].read_text(encoding="utf-8"))
        b3_ev_by_pk = {pk: s3a_preds["track_det_events"][pk]["S3a-0"] for pk in raw_to_pub.values()}
        b3_cl_by_pk = {pk: s3a_preds["track_clust_4c_b3_events"][pk]["S3-C0"] for pk in tb_pub_keys}
        del s3a_preds

        v2_preds = json.loads(tracked["h1_v2_predictions"].read_text(encoding="utf-8"))
        v2_ev_by_pk = {pk: v2_preds["events_by_pub_key"][pk]["H1_V2_MONLY"] for pk in raw_to_pub.values()}
        v2_cl_by_pk = {pk: v2_preds["events_by_pub_key"][pk]["H1_V2_MONLY"] for pk in tb_pub_keys}
        del v2_preds

        v3_preds = json.loads(tracked["h1_v3_predictions"].read_text(encoding="utf-8"))
        v3_ev_by_pk = {pk: v3_preds["events_by_pub_key"][pk]["H1_V3_MERGED"] for pk in raw_to_pub.values()}
        v3_cl_by_pk = {pk: v3_preds["events_by_pub_key"][pk]["H1_V3_MERGED"] for pk in tb_pub_keys}
        del v3_preds

        # In-memory digital silence probes for `H1 v3.1`
        h1_mod_m, model_m = _load_h1_v31_model(v31_dir, v31_dir / "h1_v31_best.pt")
        import torch
        torch.set_num_threads(1)
        dig_v31 = 0
        for dur_z in (0.5, 1.0, 1.5, 2.0):
            wz = np.zeros((int(round(dur_z * 44100)), 2), dtype=np.float64)
            ez_m, ez_r = h1_mod_m.transcribe_waveform_v31(
                model_m, wz, device=torch.device("cpu"), sr=44100,
                on_thr=float(DECODE_PARAMS["on_thr"]), fr_thr=float(DECODE_PARAMS["fr_thr"]),
                off_thr=float(DECODE_PARAMS["off_thr"]), min_dur_s=float(DECODE_PARAMS["min_dur_s"]),
                snr_gate_db=float(DECODE_PARAMS["snr_gate_db"]),
                dist_thr=float(DECODE_PARAMS["dist_thr"]), merge_cos_thr=float(DECODE_PARAMS["merge_cos_thr"]),
                return_both_clust=True,
            )
            dig_v31 += len(ez_m) + len(ez_r)
        del model_m
        dig_by_arm = {
            "B3_REF": 0,
            "H1_V2_MONLY_REF": 0,
            "H1_V3_MERGED_REF": 0,
            "H1_V31_MERGED": dig_v31,
            "H1_V31_RAW": dig_v31,
            "H1_V31_S3XC2": dig_v31,
            "H1_V31_D15": dig_v31,
        }

        # Build 209 temporal jobs
        clust_ta_mids: Set[str] = {
            str(j["mix_id"]) for j in jobs_s1
            if str(meta_s1[str(j["mix_id"])]["suite"]) == "G06_TA"
            and ev3a._prefix2(str(meta_s1[str(j["mix_id"])]["eid"])) in evx.CLUST_TA_CTRL_PREFS
        }
        clust_4c_mids = (
            {m for m, d in meta_s1.items() if str(d["suite"]).endswith("_TB")}
            | clust_ta_mids
            | {evx.R0_SCALE_05X_KEY, evx.R0_SCALE_20X_KEY}
            | set(evx.SWAP_AUDIT_KEYS)
        )
        jobs_a: List[Dict[str, Any]] = []
        for j in jobs_s1:
            if str(j["suite"]) == "G01_SC":
                continue
            mid = str(j["mix_id"])
            pk = mid_to_pub[mid]
            run_4c = bool(mid in clust_4c_mids)
            do_swap = bool(mid in evx.SWAP_AUDIT_KEYS)
            jobs_a.append({
                "pub_key": pk,
                "audio_abs": str(j["audio_abs"]),
                "sr": int(j["sr"]),
                "scale": float(j["scale"]),
                "run_clust_4c": run_4c,
                "do_swap_audit": do_swap,
                "opaque_idx": int(j["opaque_idx"]),
                "est_cost": float(j["est_cost"]) * (2.0 if do_swap else (1.3 if run_4c else 1.0)),
            })
        assert len(jobs_a) == 209
        jobs_a.sort(key=lambda j: (-float(j["est_cost"]), int(j["opaque_idx"])))

        nw = max(1, min(int(workers), len(jobs_a)))
        print(f"[eval_g06_h1_v31] Running 209 G06 dev items on {nw} CPU workers (DEV-INFORMED E105-R5, blind_v6=0/False/0)...", flush=True)
        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, wq, oq)) for wid in range(nw)]
        ev1_m._write_progress_atomic(prog_p, "init", 0, len(jobs_a), nw, t_all, None)
        for p in procs:
            p.start()
        for jb in jobs_a:
            wq.put(jb)
        inits_a: List[float] = []
        raw_a = ev3a._collect_phase(procs, oq, "ITEM_A", len(jobs_a), 5400.0, prog_p, t_all, "phase_a_h1_v31", ev1_m, inits_out=inits_a)
        for _ in range(nw):
            wq.put(None)
        _, w_blocked = ev3a._finish_workers(procs, oq, 120.0)
        procs = []
        wall_inf = round(time.perf_counter() - t_all, 2)
        print(f"[eval_g06_h1_v31] Inference done in {wall_inf:.1f}s (w_blocked={w_blocked})", flush=True)

        # Inject frozen references (`B3_REF`, `H1_V2_MONLY_REF`, `H1_V3_MERGED_REF`)
        for pk in raw_a:
            raw_a[pk]["events"]["B3_REF"] = b3_ev_by_pk[pk]
            raw_a[pk]["diag"]["B3_REF"] = {}
            raw_a[pk]["events"]["H1_V2_MONLY_REF"] = v2_ev_by_pk[pk]
            raw_a[pk]["diag"]["H1_V2_MONLY_REF"] = {}
            raw_a[pk]["events"]["H1_V3_MERGED_REF"] = v3_ev_by_pk[pk]
            raw_a[pk]["diag"]["H1_V3_MERGED_REF"] = {}
            for a_k in H1_V31_ARMS_ALL:
                dg_k = raw_a[pk]["diag"].setdefault(a_k, {})
                dg_k.setdefault("n_proxy_cache_hits", 0)
                dg_k.setdefault("n_proxy_calls", 0)

        # Score detection across all 7 arms via frozen `ev3a._score_det_arm` + 3-register breakdown
        det_tb: Dict[str, Any] = {}
        det_ctrl: Dict[str, Any] = {}
        det_rm: Dict[str, Dict[str, Dict[str, float]]] = {}
        for a in H1_V31_ARMS_ALL:
            tb_o, ct_o, rm_o = ev3a._score_det_arm(a, raw_a, items_g6, meta_g6, raw_to_pub, cls_map, dig_by_arm[a], ev6, mods)
            ev_map_a = {raw_to_pub[str(it["key"])]: raw_a[raw_to_pub[str(it["key"])]]["events"][a] for it in tb_items}
            reg3_a = evx._score_det_reg3_by_arm(tb_items, meta_g6, raw_to_pub, cls_map, ev_map_a, ev6, ev3a, mods)
            tb_o["by_register"].update(reg3_a)
            det_tb[a] = tb_o
            det_ctrl[a] = ct_o
            det_rm[a] = rm_o

        # Exact parity assertions on ALL THREE frozen references (`B3_REF`, `H1_V2_MONLY_REF`, `H1_V3_MERGED_REF`)!
        b3_all = det_tb["B3_REF"]["all_60"]
        b3_g18 = det_tb["B3_REF"]["g06_18"]
        assert abs(float(b3_all["m50_snd"]) - evx.S3X_0_VS_S3A_0_ANCHOR["all_60_m50_snd"]) < 1e-4, f"B3 parity fail: {b3_all}"
        assert abs(float(b3_g18["m50_snd"]) - evx.S3X_0_VS_S3A_0_ANCHOR["g06_18_m50_snd"]) < 1e-4, f"B3 g18 parity fail: {b3_g18}"
        v2_all = det_tb["H1_V2_MONLY_REF"]["all_60"]
        v2_g18 = det_tb["H1_V2_MONLY_REF"]["g06_18"]
        assert abs(float(v2_all["m50_snd"]) - H1_V2_MONLY_ANCHOR["all_60_m50_snd"]) < 1e-4, f"H1 v2 parity fail: {v2_all}"
        assert abs(float(v2_g18["m50_snd"]) - H1_V2_MONLY_ANCHOR["g06_18_m50_snd"]) < 1e-4, f"H1 v2 g18 parity fail: {v2_g18}"
        assert abs(float(v2_all["off50_snd"]) - H1_V2_MONLY_ANCHOR["all_60_off50_snd"]) < 1e-4, f"H1 v2 off50 parity fail: {v2_all}"
        v3_all = det_tb["H1_V3_MERGED_REF"]["all_60"]
        v3_g18 = det_tb["H1_V3_MERGED_REF"]["g06_18"]
        assert abs(float(v3_all["m50_snd"]) - H1_V3_MERGED_ANCHOR["all_60_m50_snd"]) < 1e-4, f"H1 v3 parity fail: {v3_all}"
        assert abs(float(v3_g18["m50_snd"]) - H1_V3_MERGED_ANCHOR["g06_18_m50_snd"]) < 1e-4, f"H1 v3 g18 parity fail: {v3_g18}"
        assert abs(float(v3_all["off50_snd"]) - H1_V3_MERGED_ANCHOR["all_60_off50_snd"]) < 1e-4, f"H1 v3 off50 parity fail: {v3_all}"

        # Hard `E105-R1` verification across all `4` `H1_V31_*` arms!
        for a in H1_V31_INFER_ARMS:
            ct_a = det_ctrl[a]
            assert int(ct_a["same_pitch_overlaps"]) == 0, f"E105-R1 overlap fail on {a}: {ct_a['same_pitch_overlaps']}"
            assert int(ct_a["short_lt_40ms"]) == 0, f"E105-R1 short_lt_40ms fail on {a}: {ct_a['short_lt_40ms']}"
            assert int(ct_a["nonpos_dur"]) == 0, f"E105-R1 nonpos_dur fail on {a}: {ct_a['nonpos_dur']}"

        # Paired detection comparisons vs `B3_REF`, `H1_V2_MONLY_REF`, and `H1_V3_MERGED_REF`
        paired_det: Dict[str, Any] = {}
        for ref_a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V3_MERGED_REF"):
            pa_d: Dict[str, Any] = {}
            for sname, pks in (("all_60", tb_pub_keys), ("g06_18", g06_pks)):
                sm_d: Dict[str, Any] = {}
                for mk in ("m50_snd", "off50_snd", "fr100_snd"):
                    diffs = np.array([det_rm["H1_V31_MERGED"][mk][pk] - det_rm[ref_a][mk][pk] for pk in pks], dtype=np.float64)
                    sm_d[mk] = _paired_summary_compact(diffs, ev3a)
                pa_d[sname] = sm_d
            paired_det[f"H1_V31_MERGED_vs_{ref_a}"] = pa_d

        # Score clustering across ALL 7 arms + explicit `E105-R2` `k_hat` diagnostics
        clust_out: Dict[str, Any] = {}
        ari_maps: Dict[str, Dict[str, float]] = {}
        tf1_maps: Dict[str, Dict[str, float]] = {}

        def _score_and_store_clust(cname: str, ev_map: Mapping[str, Sequence[Dict[str, Any]]], dg_map: Mapping[str, Mapping[str, Any]]) -> None:
            c_res, am_c, tf_c = ev3a._score_clust_regime(
                cname, tb_items, meta_g6, raw_to_pub, cls_map, ev_map, dg_map, ev6, mods["ev_s2"], include_per_mix=True,
            )
            c_res["hijack_metrics"] = evx.compute_hijack_metrics(tb_pub_keys, meta_by_pk, ev_map, s30_m)
            c_res["e105_r2_k_diagnostics"] = {
                "all_60": _e105_r2_k_diagnostics(c_res["per_mix"], tb_pub_keys),
                "g06_18": _e105_r2_k_diagnostics(c_res["per_mix"], g06_pks),
            }
            clust_out[cname] = c_res
            ari_maps[cname] = am_c
            tf1_maps[cname] = tf_c

        dg_b3_dummy = {pk: {"k_hat": len({str(e["track_id"]) for e in b3_cl_by_pk[pk]}), "n_events": len(b3_cl_by_pk[pk])} for pk in tb_pub_keys}
        _score_and_store_clust("B3_REF", b3_cl_by_pk, dg_b3_dummy)
        dg_v2_dummy = {pk: {"k_hat": len({str(e["track_id"]) for e in v2_cl_by_pk[pk]}), "n_events": len(v2_cl_by_pk[pk])} for pk in tb_pub_keys}
        _score_and_store_clust("H1_V2_MONLY_REF", v2_cl_by_pk, dg_v2_dummy)
        dg_v3_dummy = {pk: {"k_hat": len({str(e["track_id"]) for e in v3_cl_by_pk[pk]}), "n_events": len(v3_cl_by_pk[pk])} for pk in tb_pub_keys}
        _score_and_store_clust("H1_V3_MERGED_REF", v3_cl_by_pk, dg_v3_dummy)
        for ca in H1_V31_CLUST_ARMS:
            _score_and_store_clust(
                ca,
                {pk: raw_a[pk]["events"][ca] for pk in tb_pub_keys},
                {pk: raw_a[pk]["diag"][ca] for pk in tb_pub_keys},
            )

        # Paired clustering comparisons (including mandatory `E105-R2` `H1_V31_MERGED_vs_H1_V31_RAW`!)
        clust_paired: Dict[str, Any] = {}
        clust_pairs = (
            ("H1_V31_MERGED", "H1_V31_RAW"),
            ("H1_V31_MERGED", "H1_V31_S3XC2"),
            ("H1_V31_MERGED", "H1_V31_D15"),
            ("H1_V31_MERGED", "B3_REF"),
            ("H1_V31_MERGED", "H1_V2_MONLY_REF"),
            ("H1_V31_MERGED", "H1_V3_MERGED_REF"),
            ("H1_V31_RAW", "B3_REF"),
            ("H1_V31_S3XC2", "B3_REF"),
            ("H1_V31_D15", "B3_REF"),
        )
        for ca, cb in clust_pairs:
            pm_a = clust_out[ca]["per_mix"]
            pm_b = clust_out[cb]["per_mix"]
            cp_d: Dict[str, Any] = {}
            for sname, pks in (("all_60", tb_pub_keys), ("g06_18", g06_pks)):
                d_ari = np.array([ari_maps[ca][pk] - ari_maps[cb][pk] for pk in pks], dtype=np.float64)
                d_tf1 = np.array([tf1_maps[ca][pk] - tf1_maps[cb][pk] for pk in pks], dtype=np.float64)
                d_exk = np.array([float(bool(pm_a[pk]["exact_k"])) - float(bool(pm_b[pk]["exact_k"])) for pk in pks], dtype=np.float64)
                d_ake = np.array([
                    float(abs(int(pm_a[pk]["k_hat"]) - int(pm_a[pk]["k_gt"])))
                    - float(abs(int(pm_b[pk]["k_hat"]) - int(pm_b[pk]["k_gt"])))
                    for pk in pks
                ], dtype=np.float64)
                cp_d[sname] = {
                    "ari_snd": _paired_summary_compact(d_ari, ev3a),
                    "track_f1_snd": _paired_summary_compact(d_tf1, ev3a),
                    "exact_k": _paired_summary_compact(d_exk, ev3a),
                    "abs_k_err": _paired_summary_compact(d_ake, ev3a),
                }
            clust_paired[f"{ca}_vs_{cb}"] = cp_d

        # Symmetry & `E105-R2` drift verification
        pk_r05 = raw_to_pub[evx.R0_SCALE_05X_KEY]
        pk_r20 = raw_to_pub[evx.R0_SCALE_20X_KEY]
        r0_scale_diff = {
            a: (
                float(ev3a._max_event_metric_delta(raw_a[pk_r05]["events"][a], raw_a[pk_r20]["events"][a]))
                if len(raw_a[pk_r05]["events"][a]) == len(raw_a[pk_r20]["events"][a]) else 999.0
            )
            for a in H1_V31_INFER_ARMS
        }
        r0_ari = {
            ca: (
                float(ev3a._clust_partition_ari(raw_a[pk_r05]["events"][ca], raw_a[pk_r20]["events"][ca]))
                if len(raw_a[pk_r05]["events"][ca]) == len(raw_a[pk_r20]["events"][ca]) else 0.0
            )
            for ca in H1_V31_CLUST_ARMS
        }
        swap_pks = [raw_to_pub[k] for k in evx.SWAP_AUDIT_KEYS]
        swap_max_note_diff = {
            a: max(float(raw_a[pk]["swap_diffs_det"].get(a, 0.0)) for pk in swap_pks)
            for a in H1_V31_INFER_ARMS
        }
        swap_min_ari = {
            ca: min(float(raw_a[pk]["swap_ari"].get(ca, 1.0)) for pk in swap_pks)
            for ca in H1_V31_CLUST_ARMS
        }
        max_clust_drift = {
            ca: max(float(raw_a[pk]["drift"].get(ca, 0.0)) for pk in tb_pub_keys)
            for ca in H1_V31_CLUST_ARMS
        }
        for ca, dr in max_clust_drift.items():
            assert dr == 0.0, f"E105-R2 note drift violation on {ca}: {dr}"

        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        _assert_no_pycache_9trees(br, evx)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)

        code_shas_receipt = {
            "stereo_frontend_v31.py": sha_post["h1_v31_frontend"],
            "h1_v31_model.py": sha_post["h1_v31_model"],
            "train_h1_v31.py": sha_post["h1_v31_train"],
            "synth_lab_v3.py": sha_post["h1_v3_synth_lab"],
            "eval_heldout_v31.py": sha_post["h1_v31_eval_heldout"],
            "eval_g06_h1_v31.py": sha_post["eval_g06_h1_v31"],
            "G06_H1_V31_PROTOCOL.md": sha_post["G06_H1_V31_PROTOCOL"],
            "h1_v31_best.pt": sha_post["h1_v31_ckpt"],
        }

        results_obj: Dict[str, Any] = {
            "schema": RESULTS_SCHEMA,
            "evaluation_regime": EVALUATION_REGIME,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": round(time.perf_counter() - t_all, 2),
            "wall_inference_s": wall_inf,
            "workers": nw,
            "sole_official_champion": SOLE_OFFICIAL_CHAMPION,
            "blind_v6_queries_opened": 0,
            "retired_blind_queries": 0,
            "audit_blocked_main": int(evx._AUDIT_STATE["blocked"]),
            "audit_blocked_workers": int(w_blocked),
            "sha_pre_eq_post": True,
            "n_shas_verified": len(sha_post),
            "code_shas": code_shas_receipt,
            "h1_v31_ckpt_sha256": H1_V31_EXPECTED_SHAS["h1_v31_ckpt"],
            "decode_params": dict(DECODE_PARAMS),
            "c_free_gb_pre": c_free_pre,
            "c_free_gb_post": c_free_post,
            "digital_silence_events": dig_by_arm,
            "r0_scale_max_note_diff": r0_scale_diff,
            "r0_scale_clust_ari": r0_ari,
            "swap_max_note_diff": swap_max_note_diff,
            "swap_min_clust_ari": swap_min_ari,
            "max_clust_note_drift": max_clust_drift,
            "p8_total_inferred_tb_notes": 0,
            "det_tb": det_tb,
            "det_ctrl": det_ctrl,
            "paired_det": paired_det,
            "clust_tb": clust_out,
            "clust_paired": clust_paired,
        }
        evx._check_json_hygiene(results_obj)
        res_p = out_res / "g06_h1_v31_results.json"
        res_sha = evx._write_json_lf_strict(res_p, results_obj)

        preds_obj: Dict[str, Any] = {
            "schema": PREDS_SCHEMA,
            "evaluation_regime": EVALUATION_REGIME,
            "h1_v31_ckpt_sha256": H1_V31_EXPECTED_SHAS["h1_v31_ckpt"],
            "code_shas": code_shas_receipt,
            "events_by_pub_key": {
                pk: {a: raw_a[pk]["events"][a] for a in H1_V31_INFER_ARMS}
                for pk in sorted(raw_a)
            },
        }
        evx._check_json_hygiene(preds_obj)
        preds_p = out_res / "g06_h1_v31_predictions.json"
        preds_sha = evx._write_json_lf_strict(preds_p, preds_obj)

        # Crisp console summary
        print("\n======== G06-H1-V31 DEV-INFORMED (E105-R5) SUMMARY — BLIND_V6 SEALED (0/False/0) ========")
        for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V3_MERGED_REF", "H1_V31_MERGED"):
            s60 = det_tb[a]["all_60"]
            s18 = det_tb[a]["g06_18"]
            ct = det_ctrl[a]
            print(
                f"{a:18s} | all60 M50={s60['m50_snd']:.4f} M250={s60['m250_snd']:.4f} Off50={s60['off50_snd']:.4f} "
                f"Fr100={s60['fr100_snd']:.4f} (TP={s60['total_tp50']}/{s60['total_gt']} Pred={s60['total_pred']}) | "
                f"g18 M50={s18['m50_snd']:.4f} Off50={s18['off50_snd']:.4f} | TA10={ct['ta10']:.4f} swFP={ct['sweep_rest_fp']} "
                f"oct3={ct['oct_ctrl_3_fp_ev']} R1=[{ct['same_pitch_overlaps']},{ct['short_lt_40ms']},{ct['nonpos_dur']}]"
            )
        print("--- TRACK CLUSTERING & E105-R2 K-ESTIMATION (60 TB MIXES) ---")
        for ca in H1_V31_ARMS_ALL:
            c60 = clust_out[ca]["all_60"]
            k60 = clust_out[ca]["e105_r2_k_diagnostics"]["all_60"]
            sl = clust_out[ca]["g06_18_slices"]
            print(
                f"{ca:18s} | all60 ARI={c60['ari_snd']:.4f} TrkF1={c60['track_f1_snd']:.4f} "
                f"ExK={k60['exact_k_n']}/60 k_hat={k60['mean_k_hat']:.2f}/{k60['mean_k_gt']:.2f} "
                f"ovspl={k60['oversplit_sum_ratio']:.2f}x | tightARI={sl['tight_pan']['ari_snd']:.4f} 4trkARI={sl['4trk']['ari_snd']:.4f}"
            )
        print(f"Symmetry: dig_sil={dig_v31} r0_diff={r0_scale_diff} r0_ari={r0_ari} swap_diff={swap_max_note_diff} swap_ari={swap_min_ari}")
        print(f"SAVED {res_p.name} ({res_sha[:12]}) & {preds_p.name} ({preds_sha[:12]})")
        return 0
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for pp_rm in (prog_p, prog_p.with_suffix(".json.tmp")):
            if pp_rm.exists():
                try:
                    pp_rm.unlink()
                except OSError:
                    pass
        try:
            if bmod is not None and board_own_entry is not None and board_p.is_file():
                with bmod.lock("board", 8):
                    cur = json.loads(board_p.read_text(encoding="utf-8"))
                    if cur.get("active", {}).get("cpu") == board_own_entry:
                        cur["active"].pop("cpu", None)
                        if cur == board_before_dict and board_orig is not None:
                            fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_v31_", suffix=".tmp")
                            try:
                                with os.fdopen(fd, "wb") as tfh:
                                    tfh.write(board_orig)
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
        out_res = Path(args.out_dir) if args.out_dir else (self_p.parent / "run_h1_v31")
        return run_dev_eval(br, root, self_p, out_res, args.workers)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
