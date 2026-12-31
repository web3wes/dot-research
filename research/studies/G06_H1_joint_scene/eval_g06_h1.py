#!/usr/bin/env python3
"""`G06-H1` Zero-Shot `dev`-ONLY CPU Evaluator for `H1-StereoHarmNet v2` (`Option 2A+2B Hybrid`).

Strictly `G06 dev` ONLY, CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `0` `blind_v6` queries (`0/False/0`),
`0` retired blind reads (`G01..G05`), `0` banks, `0` real audio used during training:
- Reuses `eval_g06_s3x.py` standalone `21`-event `FS_AUDIT_EVENTS`, CPython 3.11 `os.stat/lstat`
  wrapping, `PRE == POST` SHA-256 verification across all frozen anchors + `H1` modules + `h1_v2_best.pt`,
  and exact frozen `eval_g06_dev.py` / `eval_g06_s3a.py` / `eval_g06_s3x.py` scoring functions.
- Evaluates `5` pre-registered arms identically across all `209` `G06 dev` temporal items (`60` TB mixes,
  `77` `TA10` excerpts, `72` reverb-sweep excerpts) + `4` digital silence probes + `4` `SWAP_AUDIT_KEYS`:
  1. `B3_REF`: SHA-pinned frozen champion `B3` (`S3a-0`) with exact parity anchor assertions.
  2. `H1_V2_EMB`: `H1-StereoHarmNet v2` notes + learned `L <-> R`-invariant stereo-timbre track embeddings.
  3. `H1_V2_S3XC2`: exact stripped `H1` notes (`0.0` drift) + byte-frozen `g06_s3x_clust.py` `S3X-C2`.
  4. `H1_V2_D15`: exact stripped `H1` notes (`0.0` drift) + byte-frozen `D15` (`S3X-C0`).
  5. `H1_V2_MONLY`: `H1-StereoHarmNet v2` Principle-8 cut-out (`measured_only`, `include_inferred=False`).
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

RESULTS_SCHEMA = "g06_h1_results_v1.0"
PREDS_SCHEMA = "g06_h1_predictions_v1.0"
SOLE_OFFICIAL_CHAMPION = "arm5_g04_s3b_b2_b1_d15"
MIDI_LO_88 = 21
MIDI_HI_88 = 108

H1_EXPECTED_SHAS: Dict[str, str] = {
    "h1_stereo_frontend": "ea8cab4213a353640fdafb2f678b2ae714a1f1237cf14abaae55e29c22904af8",
    "h1_stereo_harmnet": "30dab80a3942c73c73a024bfc11f5f7db0d81058431c8fe4decb910d13813a82",
    "h1_synth_lab": "091bfcc08f9151cc7e897da2a28d821d367d17dbf2b376c95cc513dc45a29a45",
    "h1_train": "8abc5933e3ee351df2dd4d75415fef18bc0ecb662922e69250f86409d5d3efae",
    "h1_v2_ckpt": "d4dbecb8a2f5555e0401fea1791d9e26025ccec564a705712c2670e362e4180d",
}

H1_ARMS_ALL: Tuple[str, ...] = ("B3_REF", "H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15", "H1_V2_MONLY")
H1_CLUST_ARMS: Tuple[str, ...] = ("H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15")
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


def _assert_no_pycache_7trees(br: Path, evx: Any) -> None:
    evx._assert_no_pycache_6trees(br)
    h1_root = br / "studies" / "G06_H1_joint_scene"
    found: List[str] = []
    if h1_root.exists():
        for dp, dnames, fnames in os.walk(h1_root):
            if "__pycache__" in dnames:
                found.append(str(Path(dp) / "__pycache__"))
            for fn in fnames:
                if fn.endswith((".pyc", ".pyo")):
                    found.append(str(Path(dp) / fn))
    if found:
        raise AssertionError(f"Forbidden bytecode in G06_H1_joint_scene: {found[:8]}")


def _validate_out_dir_h1(br: Path, out_res: Path) -> Path:
    h1_root = (br / "studies" / "G06_H1_joint_scene").resolve()
    rp = out_res.resolve()
    if rp == h1_root:
        raise ValueError(f"--out-dir must be a subdir inside {h1_root}, not study root itself")
    try:
        rel = rp.relative_to(h1_root)
    except ValueError as exc:
        raise ValueError(f"--out-dir must live strictly inside {h1_root}, got {rp}") from exc
    low = str(rel).lower()
    for bad in ("blind", _PRIV_TOK, "private", "external_eval"):
        if bad in low:
            raise ValueError(f"Forbidden token {bad!r} in --out-dir: {rp}")
    return rp


def _load_h1_model(h1_dir: Path, ckpt_path: Path) -> Tuple[Any, Any]:
    import torch
    if str(h1_dir) not in sys.path:
        sys.path.insert(0, str(h1_dir))
    h1_mod = load_mod("h1_harmnet_mod", h1_dir / "h1_stereo_harmnet.py", H1_EXPECTED_SHAS["h1_stereo_harmnet"])
    dev = torch.device("cpu")
    ck = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    cfg = ck.get("config", {})
    model = h1_mod.StereoHarmNet(
        d_model=int(cfg.get("d_model", 160)),
        n_emb_sym=int(cfg.get("n_emb_sym", 10)),
        n_emb_anti=int(cfg.get("n_emb_anti", 8)),
        sr=int(cfg.get("sr", 44100)),
    ).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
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


def _run_h1_item_arms(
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
    raw_h1 = h1_mod.transcribe_waveform_h1(
        model, wav, device=dev, sr=sr,
        on_thr=0.55, fr_thr=0.38, off_thr=0.50,
        include_inferred=True, dist_thr=0.45,
    )
    raw_monly = [e for e in raw_h1 if e.get("p8_layer") == "measured"]
    n_inf = sum(1 for e in raw_h1 if e.get("p8_layer") == "inferred")

    ev_emb = _sanitize_h1_events(raw_h1, include_track=True)
    ev_monly = _sanitize_h1_events(raw_monly, include_track=True)
    unlbl = ev3a._strip_unlabeled(ev_emb)

    k_emb = len({str(e["track_id"]) for e in ev_emb}) if ev_emb else 0
    dg_emb: Dict[str, Any] = {"k_hat": int(k_emb), "n_events": len(ev_emb), "n_inferred": int(n_inf)}

    events_out: Dict[str, List[Dict[str, Any]]] = {
        "H1_V2_EMB": ev_emb,
        "H1_V2_MONLY": ev_monly,
    }
    diag_out: Dict[str, Dict[str, Any]] = {
        "H1_V2_EMB": dg_emb,
        "H1_V2_MONLY": {"k_hat": len({str(e["track_id"]) for e in ev_monly}) if ev_monly else 0, "n_events": len(ev_monly)},
    }
    drift_out: Dict[str, float] = {"H1_V2_EMB": 0.0}

    if need_s3xc and len(unlbl) > 0:
        fe_cur = s1b_m.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
        cl_ev, cl_dg = clust_m.run_all_s3x_clust_arms_for_events(
            unlbl, cal, centers_hz, fe_cur, s2b_m, clsc, forced_k=None,
        )
        events_out["H1_V2_S3XC2"] = _sanitize_h1_events(cl_ev["S3X-C2"], include_track=True)
        events_out["H1_V2_D15"] = _sanitize_h1_events(cl_ev["S3X-C0"], include_track=True)
        diag_out["H1_V2_S3XC2"] = dict(cl_dg["S3X-C2"])
        diag_out["H1_V2_D15"] = dict(cl_dg["S3X-C0"])
        drift_out["H1_V2_S3XC2"] = float(ev3a._max_event_metric_delta(unlbl, events_out["H1_V2_S3XC2"]))
        drift_out["H1_V2_D15"] = float(ev3a._max_event_metric_delta(unlbl, events_out["H1_V2_D15"]))
    else:
        events_out["H1_V2_S3XC2"] = copy.deepcopy(ev_emb)
        events_out["H1_V2_D15"] = copy.deepcopy(ev_emb)
        diag_out["H1_V2_S3XC2"] = {"k_hat": int(k_emb), "n_events": len(ev_emb)}
        diag_out["H1_V2_D15"] = {"k_hat": int(k_emb), "n_events": len(ev_emb)}
        drift_out["H1_V2_S3XC2"] = 0.0
        drift_out["H1_V2_D15"] = 0.0

    return events_out, diag_out, drift_out


def _worker_fn(wid: int, br_str: str, cal_pack: Dict[str, Any], work_q: Any, out_q: Any) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    t_init = time.perf_counter()
    try:
        import torch
        torch.set_num_threads(1)
        assert __debug__, "Worker must NOT run with -O!"
        br = Path(br_str)
        h1_dir = br / "studies" / "G06_H1_joint_scene"
        s3x_dir = br / "studies" / "G06_S3X_coupled_precision_clust"
        evx = load_mod("eval_g06_s3x_h1w", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
        evx.install_audit_guard(f"G06-H1-W{wid}", allow_public_receipts=False)

        ev6 = load_mod("eval_g06_dev_h1w", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        ev1 = load_mod("eval_g06_s1_h1w", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s1"])
        ev3a = load_mod("eval_g06_s3a_h1w", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
        clsc = load_mod("g06_s3a_clust_h1w", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", evx.EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
        clust_m = load_mod("g06_s3x_clust_h1w", s3x_dir / "g06_s3x_clust.py", evx.CLUST_S3X_SHA)
        obs_g5s3 = load_mod("g05_s3_h1w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
        par_raw = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        b1_m, s1b_m, s2b_m = par_raw["b1"], par_raw["s1b"], par_raw["s2b"]
        banks: Dict[int, Any] = {sr: par_raw["s3a"].MultiResParsevalBankS3(sr=sr) for sr in (44100, 48000)}
        cals: Dict[int, Dict[str, Any]] = {44100: cal_pack["cal441_g4"], 48000: cal_pack["cal48_g4"]}
        centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)

        h1_mod, model = _load_h1_model(h1_dir, h1_dir / "h1_v2_best.pt")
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
                events_out = {a: [] for a in ("H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15", "H1_V2_MONLY")}
                diag_out = {a: {"k_hat": 0, "n_events": 0} for a in ("H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15", "H1_V2_MONLY")}
                drift_out = {a: 0.0 for a in H1_CLUST_ARMS}
                swap_diffs: Dict[str, float] = {}
                swap_cnts: Dict[str, int] = {}
                swap_ari: Dict[str, float] = {}
            else:
                events_out, diag_out, drift_out = _run_h1_item_arms(
                    wav, sr, h1_mod, model, need_s3xc,
                    banks[sr], cals[sr], centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a,
                )
                swap_diffs = {}
                swap_cnts = {}
                swap_ari = {}
                if do_swap and not skip_flags["zero_energy"]:
                    w_sw = wav[:, ::-1].copy()
                    ev_sw, _, _ = _run_h1_item_arms(
                        w_sw, sr, h1_mod, model, need_s3xc,
                        banks[sr], cals[sr], centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a,
                    )
                    for a in ("H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15", "H1_V2_MONLY"):
                        eq_a, md_a = ev3a._events_exact_equal(events_out[a], ev_sw[a], 0.0)
                        swap_diffs[a] = float(md_a)
                        swap_cnts[a] = 0 if eq_a else max(1, abs(len(events_out[a]) - len(ev_sw[a])))
                    for ca in H1_CLUST_ARMS:
                        swap_ari[ca] = float(ev3a._clust_partition_ari(events_out[ca], ev_sw[ca])) if len(events_out[ca]) == len(ev_sw[ca]) else 0.0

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
    evx = load_mod("eval_g06_s3x_stw", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    evx.install_audit_guard(f"G06-H1-STW{wid}", allow_public_receipts=False)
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
    h1_dir = br / "studies" / "G06_H1_joint_scene"
    s3x_dir = br / "studies" / "G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_st", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    evx.install_audit_guard("G06-H1-SELFTEST", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)

    ev6 = load_mod("eval_g06_dev_st", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev3a = load_mod("eval_g06_s3a_st", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    clsc = load_mod("g06_s3a_clust_st", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", evx.EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
    clust_m = load_mod("g06_s3x_clust_st", s3x_dir / "g06_s3x_clust.py", evx.CLUST_S3X_SHA)
    obs_g5s3 = load_mod("g05_s3_st", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
    cal_pack, s3_par, _, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
    b1_m, s1b_m, s2b_m = s3_par["b1"], s3_par["s1b"], s3_par["s2b"]
    bank44 = s3_par["s3a"].MultiResParsevalBankS3(sr=44100)
    cal44 = cal_pack["cal441_g4"]
    centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)

    if str(h1_dir) not in sys.path:
        sys.path.insert(0, str(h1_dir))
    synth_m = load_mod("h1_synth_st", h1_dir / "synth_lab.py", H1_EXPECTED_SHAS["h1_synth_lab"])
    h1_mod, model = _load_h1_model(h1_dir, h1_dir / "h1_v2_best.pt")

    # ST-1: Exact c^0 (0.5x == 2.0x) and L <-> R swap symmetry + 0.0 note drift across all 4 H1 arms
    suite44 = synth_m.build_hard_torture_suite(sr=44100)
    w6 = suite44[5]["wav"]
    e05, _, d05 = _run_h1_item_arms(w6 * 0.5, 44100, h1_mod, model, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
    e20, _, _ = _run_h1_item_arms(w6 * 2.0, 44100, h1_mod, model, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
    esw, _, _ = _run_h1_item_arms(w6[:, ::-1].copy(), 44100, h1_mod, model, True, bank44, cal44, centers_hz, s1b_m, s2b_m, clsc, clust_m, ev3a)
    for a in ("H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15", "H1_V2_MONLY"):
        assert len(e05[a]) == len(e20[a]) == len(esw[a]) > 0, f"ST-1 count mismatch on {a}"
        assert ev3a._max_event_metric_delta(e05[a], e20[a]) == 0.0, f"ST-1 0.5x vs 2.0x note drift on {a}"
        assert ev3a._max_event_metric_delta(e05[a], esw[a]) == 0.0, f"ST-1 L<->R note drift on {a}"
    for ca in H1_CLUST_ARMS:
        assert d05[ca] == 0.0, f"ST-1 cluster drift != 0 on {ca}"
        assert ev3a._clust_partition_ari(e05[ca], e20[ca]) == 1.0, f"ST-1 0.5x vs 2.0x ARI != 1 on {ca}"
        assert ev3a._clust_partition_ari(e05[ca], esw[ca]) == 1.0, f"ST-1 L<->R ARI != 1 on {ca}"
    print(f"[PASS 1] ST-1: c^0 (0.5x==2.0x) & L<->R exact across H1_V2_EMB/S3XC2/D15/MONLY (n={len(e05['H1_V2_EMB'])}, drift=0.0)")

    # ST-2: Native 48 kHz parity + digital silence exact 0 (0.5/1.0/1.5/2.0 s)
    suite48 = synth_m.build_hard_torture_suite(sr=48000)
    it18_48 = suite48[17]
    import torch
    ev18_48 = h1_mod.transcribe_waveform_h1(model, it18_48["wav"], device=torch.device("cpu"), sr=48000)
    sc18_48 = synth_m.score_events(it18_48["gt"], ev18_48, float(it18_48["dur_s"]))
    assert sc18_48["m50"] >= 0.95 and sc18_48["ari"] == 1.0, f"ST-2 48 kHz T18 failed: {sc18_48}"
    for dur_z in (0.5, 1.0, 1.5, 2.0):
        wz = np.zeros((int(round(dur_z * 44100)), 2), dtype=np.float64)
        assert len(h1_mod.transcribe_waveform_h1(model, wz, device=torch.device("cpu"), sr=44100)) == 0
    print(f"[PASS 2] ST-2: Native 48 kHz T18 M50={sc18_48['m50']:.4f} ARI={sc18_48['ari']:.3f} & 4/4 digital silence == 0")

    # ST-3: ST-9c bright/dark tertian controls (T01, T02 == 1.000) & T14 2-hand solo (k_hat == 1)
    for idx_c in (0, 1):
        itc = suite44[idx_c]
        evc = h1_mod.transcribe_waveform_h1(model, itc["wav"], device=torch.device("cpu"), sr=44100)
        scc = synth_m.score_events(itc["gt"], evc, float(itc["dur_s"]))
        assert scc["m50"] == 1.0 and scc["off50"] == 1.0, f"ST-3 {itc['id']} failed: {scc}"
    it14 = suite44[13]
    ev14 = h1_mod.transcribe_waveform_h1(model, it14["wav"], device=torch.device("cpu"), sr=44100)
    sc14 = synth_m.score_events(it14["gt"], ev14, float(it14["dur_s"]))
    assert sc14["m50"] == 1.0 and sc14["k_hat"] == 1, f"ST-3 T14 solo failed: {sc14}"
    print("[PASS 3] ST-3: T01 & T02 ST-9c tertian controls == 1.000 M50/Off50, T14 36-st solo k_hat == 1")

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

    # ST-5: All 98+ frozen SHAs + H1 SHAs + 2/2 blind_v6 seals
    tr_p, exp_s = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    tr_p["eval_g06_s3x"] = s3x_dir / "eval_g06_s3x.py"
    exp_s["eval_g06_s3x"] = EVX_SHA_FROZEN
    h1_map = {
        "h1_stereo_frontend": h1_dir / "stereo_frontend.py",
        "h1_stereo_harmnet": h1_dir / "h1_stereo_harmnet.py",
        "h1_synth_lab": h1_dir / "synth_lab.py",
        "h1_train": h1_dir / "train_h1.py",
        "h1_v2_ckpt": h1_dir / "h1_v2_best.pt",
    }
    tr_p.update(h1_map)
    exp_s.update(H1_EXPECTED_SHAS)
    for ks, es in exp_s.items():
        gs = sha256_file(tr_p[ks])
        assert gs == es, f"ST-5 SHA mismatch on {ks}: got={gs} exp={es}"
    for sk in ("tier_a_g06_blind_seal_receipt.json", "tier_b_g06_blind_seal_receipt.json"):
        evx._check_seal_receipt(json.loads((br / "benchmarks/G06" / sk).read_text(encoding="utf-8")), sk)
    print(f"[PASS 5] ST-5: {len(exp_s)} frozen SHAs (incl. H1 code + h1_v2_best.pt) & 2/2 blind_v6 seals (0/False/0) exact")

    # ST-6: Hygiene, pure import (AST top_expr == []), zero __pycache__ across 7 trees
    _assert_no_pycache_7trees(br, evx)
    for mp_p in (self_p.resolve(), h1_dir / "G06_H1_PROTOCOL.md"):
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
    print(f"[PASS 6] ST-6: LF/0-at/0-forb/pure-import & 7-tree zero __pycache__ verified ({time.perf_counter()-t0:.2f}s)")
    print("ALL 6/6 G06-H1 SELFTESTS PASSED (0 real dataset audio reads, 0 board.json writes)")
    return 0


def run_dev_eval(br: Path, root: Path, self_p: Path, out_res: Path, workers: int) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    assert __debug__, "Must NOT run with -O!"
    t_all = time.perf_counter()
    h1_dir = br / "studies" / "G06_H1_joint_scene"
    s3x_dir = br / "studies" / "G06_S3X_coupled_precision_clust"
    evx = load_mod("eval_g06_s3x_m", s3x_dir / "eval_g06_s3x.py", EVX_SHA_FROZEN)
    out_res = _validate_out_dir_h1(br, out_res)
    evx.install_audit_guard("G06-H1-MAIN", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=False)

    _assert_no_pycache_7trees(br, evx)
    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    ev6 = load_mod("eval_g06_dev_m", br / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev1_m = load_mod("eval_g06_s1_m", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s1"])
    ev3a = load_mod("eval_g06_s3a_m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    s30_m = load_mod("eval_g06_s3_0_m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3_0.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_s3_0"])
    obs_g5s3 = load_mod("g05_s3_m", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])

    tracked, exp_shas = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    tracked["eval_g06_s3x"] = s3x_dir / "eval_g06_s3x.py"
    exp_shas["eval_g06_s3x"] = EVX_SHA_FROZEN
    tracked.update({
        "h1_stereo_frontend": h1_dir / "stereo_frontend.py",
        "h1_stereo_harmnet": h1_dir / "h1_stereo_harmnet.py",
        "h1_synth_lab": h1_dir / "synth_lab.py",
        "h1_train": h1_dir / "train_h1.py",
        "h1_v2_ckpt": h1_dir / "h1_v2_best.pt",
        "G06_H1_PROTOCOL": h1_dir / "G06_H1_PROTOCOL.md",
        "eval_g06_h1": self_p.resolve(),
    })
    exp_shas.update(H1_EXPECTED_SHAS)
    s0_mod = load_mod("run_g06_s0_m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])

    for sk in ("g06_seal_a", "g06_seal_b"):
        evx._check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)

    # Atomic `coordination/board.json` `cpu` lock reservation (restores byte-identically in finally!)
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
            bmod = load_mod("coord_board_h1m", root / "coordination" / "board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_before_dict = copy.deepcopy(bd)
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {"agent": "gemini", "task": "eval_g06_h1", "pid": os.getpid()}
                bd["active"]["cpu"] = dict(board_own_entry)
        out_res.mkdir(parents=True, exist_ok=True)

        cal_pack, s3_par, par_full, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
        mods: Dict[str, Any] = {
            "helpers": load_mod("g01_ad_h1m", tracked["g01_adapter"], exp_shas["g01_adapter"]),
            "ev_g02": load_mod("ev_g02_h1m", tracked["eval_g02_dev"], exp_shas["eval_g02_dev"]),
            "ev_g02_s3b": load_mod("ev_g02_s3b_h1m", tracked["eval_g02_s3b"], exp_shas["eval_g02_s3b"]),
            "ev_g03": load_mod("ev_g03_h1m", tracked["eval_g03_dev"], exp_shas["eval_g03_dev"]),
            "ev_g04": load_mod("ev_g04_h1m", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
            "ev_g05": load_mod("ev_g05_h1m", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_s2": load_mod("ev_s2_h1m", tracked["eval_g02_s2"], exp_shas["eval_g02_s2"]),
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
        pub_to_mid: Dict[str, str] = {}
        meta_by_pk: Dict[str, Mapping[str, Any]] = {}
        for j in jobs_s1:
            mid = str(j["mix_id"])
            mm = meta_s1[mid]
            pk = ev3a._public_item_key(str(mm["suite"]), str(mm["eid"]), s0_mod)
            mid_to_pub[mid] = pk
            pub_to_mid[pk] = mid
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

        # Load frozen B3 baseline predictions directly from SHA-pinned `g06_s3a_predictions.json` (`S3a-0 == B3`)
        s3a_preds = json.loads(tracked["g06_s3a_predictions"].read_text(encoding="utf-8"))
        b3_ev_by_pk = {pk: s3a_preds["track_det_events"][pk]["S3a-0"] for pk in raw_to_pub.values()}
        b3_cl_by_pk = {pk: s3a_preds["track_clust_4c_b3_events"][pk]["S3-C0"] for pk in tb_pub_keys}
        del s3a_preds

        # In-memory digital silence probes for H1
        h1_mod_m, model_m = _load_h1_model(h1_dir, h1_dir / "h1_v2_best.pt")
        import torch
        dig_h1 = 0
        for dur_z in (0.5, 1.0, 1.5, 2.0):
            wz = np.zeros((int(round(dur_z * 44100)), 2), dtype=np.float64)
            dig_h1 += len(h1_mod_m.transcribe_waveform_h1(model_m, wz, device=torch.device("cpu"), sr=44100))
        del model_m
        dig_by_arm = {"B3_REF": 0, "H1_V2_EMB": dig_h1, "H1_V2_S3XC2": dig_h1, "H1_V2_D15": dig_h1, "H1_V2_MONLY": dig_h1}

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
        print(f"[eval_g06_h1] Running 209 G06 dev items on {nw} CPU workers (blind_v6=0/False/0)...", flush=True)
        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, wq, oq)) for wid in range(nw)]
        ev1_m._write_progress_atomic(prog_p, "init", 0, len(jobs_a), nw, t_all, None)
        for p in procs:
            p.start()
        for jb in jobs_a:
            wq.put(jb)
        inits_a: List[float] = []
        raw_a = ev3a._collect_phase(procs, oq, "ITEM_A", len(jobs_a), 3600.0, prog_p, t_all, "phase_a_h1", ev1_m, inits_out=inits_a)
        for _ in range(nw):
            wq.put(None)
        _, w_blocked = ev3a._finish_workers(procs, oq, 120.0)
        procs = []
        wall_inf = round(time.perf_counter() - t_all, 2)
        print(f"[eval_g06_h1] Inference done in {wall_inf:.1f}s (w_blocked={w_blocked})", flush=True)

        # Inject SHA-pinned frozen B3 events & required zero proxy diag keys into `raw_a`
        for pk in raw_a:
            raw_a[pk]["events"]["B3_REF"] = b3_ev_by_pk[pk]
            raw_a[pk]["diag"]["B3_REF"] = {}
            for a_k in H1_ARMS_ALL:
                dg_k = raw_a[pk]["diag"].setdefault(a_k, {})
                dg_k.setdefault("n_proxy_cache_hits", 0)
                dg_k.setdefault("n_proxy_calls", 0)

        # Score detection across all arms using exact frozen `ev3a._score_det_arm` + 3-register breakdown
        det_tb: Dict[str, Any] = {}
        det_ctrl: Dict[str, Any] = {}
        det_rm: Dict[str, Dict[str, Dict[str, float]]] = {}
        for a in H1_ARMS_ALL:
            tb_o, ct_o, rm_o = ev3a._score_det_arm(a, raw_a, items_g6, meta_g6, raw_to_pub, cls_map, dig_by_arm[a], ev6, mods)
            ev_map_a = {raw_to_pub[str(it["key"])]: raw_a[raw_to_pub[str(it["key"])]]["events"][a] for it in tb_items}
            reg3_a = evx._score_det_reg3_by_arm(tb_items, meta_g6, raw_to_pub, cls_map, ev_map_a, ev6, ev3a, mods)
            tb_o["by_register"].update(reg3_a)
            det_tb[a] = tb_o
            det_ctrl[a] = ct_o
            det_rm[a] = rm_o

        # Assert exact B3 baseline parity against frozen S3X_0_VS_S3A_0_ANCHOR!
        b3_all = det_tb["B3_REF"]["all_60"]
        b3_g18 = det_tb["B3_REF"]["g06_18"]
        assert abs(float(b3_all["m50_snd"]) - evx.S3X_0_VS_S3A_0_ANCHOR["all_60_m50_snd"]) < 1e-4, f"B3 parity fail: {b3_all}"
        assert abs(float(b3_g18["m50_snd"]) - evx.S3X_0_VS_S3A_0_ANCHOR["g06_18_m50_snd"]) < 1e-4, f"B3 g18 parity fail: {b3_g18}"

        # Paired comparison vs B3_REF (`all_60` & `g06_18`, `M50`, `Off50`, `Fr100`)
        paired_vs_b3: Dict[str, Any] = {}
        for a in ("H1_V2_EMB", "H1_V2_MONLY"):
            pa_d: Dict[str, Any] = {}
            for sname, pks in (("all_60", tb_pub_keys), ("g06_18", g06_pks)):
                sm_d: Dict[str, Any] = {}
                for mk in ("m50_snd", "off50_snd", "fr100_snd"):
                    diffs = np.array([det_rm[a][mk][pk] - det_rm["B3_REF"][mk][pk] for pk in pks], dtype=np.float64)
                    ps = ev3a._paired_summary(diffs)
                    sm_d[mk] = {
                        "mean_diff": float(ps["mean_6dp"]),
                        "wtl": ps["wtl"],
                        "p1_t": round(float(ps["_p1_t_raw"]), 6) if ps["_p1_t_raw"] is not None else None,
                    }
                pa_d[sname] = sm_d
            paired_vs_b3[a] = pa_d

        # Score clustering across `B3_REF` (`S3-C0`) and `H1_V2_EMB`, `H1_V2_S3XC2`, `H1_V2_D15`
        clust_out: Dict[str, Any] = {}
        # B3_REF clustering baseline
        dg_b3_dummy = {pk: {"k_hat": len({str(e["track_id"]) for e in b3_cl_by_pk[pk]}), "n_events": len(b3_cl_by_pk[pk])} for pk in tb_pub_keys}
        b3_cl_res, am_b3, _ = ev3a._score_clust_regime(
            "B3_REF", tb_items, meta_g6, raw_to_pub, cls_map, b3_cl_by_pk, dg_b3_dummy, ev6, mods["ev_s2"], include_per_mix=True,
        )
        b3_cl_res["hijack_metrics"] = evx.compute_hijack_metrics(tb_pub_keys, meta_by_pk, b3_cl_by_pk, s30_m)
        clust_out["B3_REF"] = b3_cl_res

        clust_paired: Dict[str, Any] = {}
        for ca in H1_CLUST_ARMS:
            ev_map = {pk: raw_a[pk]["events"][ca] for pk in tb_pub_keys}
            dg_map = {pk: raw_a[pk]["diag"][ca] for pk in tb_pub_keys}
            c_res, am_c, _ = ev3a._score_clust_regime(
                ca, tb_items, meta_g6, raw_to_pub, cls_map, ev_map, dg_map, ev6, mods["ev_s2"], include_per_mix=True,
            )
            c_res["hijack_metrics"] = evx.compute_hijack_metrics(tb_pub_keys, meta_by_pk, ev_map, s30_m)
            clust_out[ca] = c_res
            d_ari = np.array([am_c[pk] - am_b3[pk] for pk in tb_pub_keys], dtype=np.float64)
            ps_a = ev3a._paired_summary(d_ari)
            clust_paired[f"{ca}_vs_B3"] = {
                "all_60_mean_diff_ari": float(ps_a["mean_6dp"]),
                "wtl": ps_a["wtl"],
            }

        # Symmetry & Principle-8 summary
        pk_r05 = raw_to_pub[evx.R0_SCALE_05X_KEY]
        pk_r20 = raw_to_pub[evx.R0_SCALE_20X_KEY]
        r0_scale_diff = {
            a: (
                float(ev3a._max_event_metric_delta(raw_a[pk_r05]["events"][a], raw_a[pk_r20]["events"][a]))
                if len(raw_a[pk_r05]["events"][a]) == len(raw_a[pk_r20]["events"][a]) else 999.0
            )
            for a in ("H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15", "H1_V2_MONLY")
        }
        r0_ari = {
            ca: (
                float(ev3a._clust_partition_ari(raw_a[pk_r05]["events"][ca], raw_a[pk_r20]["events"][ca]))
                if len(raw_a[pk_r05]["events"][ca]) == len(raw_a[pk_r20]["events"][ca]) else 0.0
            )
            for ca in H1_CLUST_ARMS
        }
        swap_pks = [raw_to_pub[k] for k in evx.SWAP_AUDIT_KEYS]
        swap_max_note_diff = {
            a: max(float(raw_a[pk]["swap_diffs_det"].get(a, 0.0)) for pk in swap_pks)
            for a in ("H1_V2_EMB", "H1_V2_MONLY")
        }
        swap_min_ari = {
            ca: min(float(raw_a[pk]["swap_ari"].get(ca, 1.0)) for pk in swap_pks)
            for ca in H1_CLUST_ARMS
        }
        max_clust_drift = {
            ca: max(float(raw_a[pk]["drift"].get(ca, 0.0)) for pk in tb_pub_keys)
            for ca in H1_CLUST_ARMS
        }
        tot_inferred_tb = sum(int(raw_a[pk]["diag"]["H1_V2_EMB"].get("n_inferred", 0)) for pk in tb_pub_keys)

        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        _assert_no_pycache_7trees(br, evx)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)

        results_obj: Dict[str, Any] = {
            "schema": RESULTS_SCHEMA,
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
            "h1_ckpt_sha256": H1_EXPECTED_SHAS["h1_v2_ckpt"],
            "c_free_gb_pre": c_free_pre,
            "c_free_gb_post": c_free_post,
            "digital_silence_events": dig_by_arm,
            "r0_scale_max_note_diff": r0_scale_diff,
            "r0_scale_clust_ari": r0_ari,
            "swap_max_note_diff": swap_max_note_diff,
            "swap_min_clust_ari": swap_min_ari,
            "max_clust_note_drift": max_clust_drift,
            "p8_total_inferred_tb_notes": int(tot_inferred_tb),
            "det_tb": det_tb,
            "det_ctrl": det_ctrl,
            "paired_vs_b3": paired_vs_b3,
            "clust_tb": clust_out,
            "clust_paired": clust_paired,
        }
        evx._check_json_hygiene(results_obj)
        res_p = out_res / "g06_h1_results.json"
        res_sha = evx._write_json_lf_strict(res_p, results_obj)

        preds_obj: Dict[str, Any] = {
            "schema": PREDS_SCHEMA,
            "h1_ckpt_sha256": H1_EXPECTED_SHAS["h1_v2_ckpt"],
            "events_by_pub_key": {
                pk: {a: raw_a[pk]["events"][a] for a in ("H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15", "H1_V2_MONLY")}
                for pk in sorted(raw_a)
            },
        }
        evx._check_json_hygiene(preds_obj)
        preds_p = out_res / "g06_h1_predictions.json"
        preds_sha = evx._write_json_lf_strict(preds_p, preds_obj)

        # Print crisp console summary
        print("\n================ G06-H1 ZERO-SHOT DEV SUMMARY (60 REAL MULTI-VST MIXES) ================")
        for a in ("B3_REF", "H1_V2_EMB", "H1_V2_MONLY"):
            s60 = det_tb[a]["all_60"]
            s18 = det_tb[a]["g06_18"]
            ct = det_ctrl[a]
            print(
                f"{a:12s} | all60 M50={s60['m50_snd']:.4f} M250={s60['m250_snd']:.4f} Off50={s60['off50_snd']:.4f} "
                f"Fr100={s60['fr100_snd']:.4f} (TP={s60['total_tp50']}/{s60['total_gt']} Pred={s60['total_pred']}) | "
                f"g18 M50={s18['m50_snd']:.4f} Off50={s18['off50_snd']:.4f} | TA10={ct['ta10']:.4f} swFP={ct['sweep_rest_fp']}"
            )
        print("--- TRACK CLUSTERING (60 TB MIXES) ---")
        for ca in ("B3_REF", "H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15"):
            c60 = clust_out[ca]["all_60"]
            c18 = clust_out[ca]["g06_18"]
            sl = clust_out[ca]["g06_18_slices"]
            print(
                f"{ca:12s} | all60 ARI={c60['ari_snd']:.4f} ExactK={c60['exact_k_n']}/60 k1={c60['k1_collapse_count']} "
                f"TrkF1={c60['track_f1_snd']:.4f} | g18 ARI={c18['ari_snd']:.4f} tight={sl['tight_pan']['ari_snd']:.4f} 4trk={sl['4trk']['ari_snd']:.4f}"
            )
        print(f"Symmetry: dig_sil={dig_h1} r0_diff={r0_scale_diff} r0_ari={r0_ari} swap_diff={swap_max_note_diff} swap_ari={swap_min_ari}")
        print(f"P8 inferred TB notes: {tot_inferred_tb} | SAVED {res_p.name} ({res_sha[:12]}) & {preds_p.name} ({preds_sha[:12]})")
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
                            fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_h1_", suffix=".tmp")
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
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    self_p = Path(__file__).resolve()
    br = self_p.parents[2]
    root = self_p.parents[4]
    if args.selftest:
        return run_selftest(br, self_p)
    if args.run_dev:
        out_res = Path(args.out_dir) if args.out_dir else (self_p.parent / "run_h1_v2")
        return run_dev_eval(br, root, self_p, out_res, args.workers)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
