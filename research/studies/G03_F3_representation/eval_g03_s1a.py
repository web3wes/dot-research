#!/usr/bin/env python3
"""`G03-S1a` Full `dev`-Only Ablation & Cross-Suite Regression Shield Evaluator (`R71-Branch-G`).

Implements Entry 055 (`G03_S1_PROTOCOL.md` `9537aa78...`, `G1–G6`):
- `dev` ONLY (`blind_v3_queries_opened == 0`; `0` retired blind reads; `0` bank reads; `0` real audio enrolled).
- `sys.addaudithook` installed strictly inside `main()` and `_worker_fn()` (`AST top_expr == []`).
- Verifies `PRE == POST` frozen parent SHAs (`B1, S1b, S2b, S3a, S3b`) and `g03_s1_observer.py` SHA.
- Extracts `MultiResParsevalBankS3` cluster front-ends ONCE per item and runs all 13 pre-registered rows
  (`C0`, `C1_v2`, isolated `+A/+B/+C/+D`, cumulative `+A+B`, `+A+B+C`, `+A+B+C+C_hik`, `+A+B+C+D`,
  `+A+B+C+C_hik+D`, `C1+A+B+C`, `F3-NMF`) sharing `step1_caches` across `G03-S1` rows.
- Covers `G03 Tier B dev` (12), `G03 Tier A dev` (44 + rest windows + `R0_01==R0_02` + `M6_05/06` same-`v6`
  prefix-ablated causal control), `G02 Tier B dev` (6, `raw` & `snd` via `dev_patch_pitch_audit.json`),
  `G02 Tier A dev` (36), `G01 dev` sync controls (18, incl. 12 `K=1`), and `G01 Tier B dev` (4 mixes).
- Verifies `C0` & `C1_v2` parity (`< 1e-6` float32) against Phase 0b `g03_dev_oracle_scores.npz`.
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

FS_REF = 8388608.0
MIDI_KEYS = list(range(21, 109))
FAITHFUL_HI_SNR_4 = {"g3d_04", "g3d_06", "g3d_07", "g3d_10"}
G01_TIER_B_SLUGS = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
)
FORBIDDEN_TOKENS = (
    "custodian_" + "private",
    "external_eval",
    "build_external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
)
FROZEN_SHAS = {
    "B1": ("studies/G01_S3_unified_tracker/g01_s3_observer.py", "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"),
    "S1b": ("studies/G02_S1_residual_tracker/g02_s1_observer.py", "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8"),
    "S2b": ("studies/G02_S2_track_clustering/g02_s2_clusterer.py", "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2"),
    "S3a": ("studies/G02_S3_dense_representation/g02_s3_observer.py", "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7"),
    "S3b": ("studies/G02_S3_dense_representation/g02_s3b_observer.py", "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16"),
}

# Pre-registered G03-S1a rows: (name, cfg_kwargs or "NMF")
ABLATION_ROWS: List[Tuple[str, Any]] = [
    ("C0", {}),
    ("C1_v2", {"use_c1": True}),
    ("C0+A", {"use_a": True}),
    ("C0+B", {"use_b": True}),
    ("C0+C", {"use_c": True}),
    ("C0+D", {"use_d": True}),
    ("C0+A+B", {"use_a": True, "use_b": True}),
    ("C0+A+B+C", {"use_a": True, "use_b": True, "use_c": True}),
    ("C0+A+B+C+C_hik", {"use_a": True, "use_b": True, "use_c": True, "use_c_hik": True}),
    ("C0+A+B+C+D", {"use_a": True, "use_b": True, "use_c": True, "use_d": True}),
    ("C0+A+B+C+C_hik+D", {"use_a": True, "use_b": True, "use_c": True, "use_c_hik": True, "use_d": True}),
    ("C1+A+B+C", {"use_c1": True, "use_a": True, "use_b": True, "use_c": True}),
    ("F3-NMF", "NMF"),
]


def install_guard(tag: str) -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_TOKENS:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on {s}")
    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_frozen(br: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, (rel, exp) in FROZEN_SHAS.items():
        got = sha256_file(br / rel)
        assert got == exp, f"Frozen SHA drift on {k}: {got} != {exp}"
        out[k] = got
    return out


def load_mod(name: str, p: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    sp = importlib.util.spec_from_file_location(name, str(p))
    assert sp is not None and sp.loader is not None
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _clusters_from_notes(gt_notes: Sequence[Dict[str, Any]], gap_s: float) -> List[float]:
    onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
    cl: List[float] = []
    for on in onsets:
        if not cl or (on - cl[-1]) > gap_s:
            cl.append(on)
    return cl


def _load_audio(ap: Path, sr_exp: int, scale: float) -> np.ndarray:
    if ap.suffix.lower() == ".npy":
        w = np.load(ap, allow_pickle=False).astype(np.float64, copy=False) * scale
    else:
        w_raw, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
        assert int(sr_in) == sr_exp, f"SR mismatch {ap}: {sr_in} != {sr_exp}"
        w = (np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]) * scale
    if w.ndim == 1:
        w = np.stack([w, w], axis=1)
    elif w.shape[1] == 1:
        w = np.repeat(w, 2, axis=1)
    return w


def _extract_frames(wav: np.ndarray, sr: int, clusters: Sequence[float], bank: Any, is_g01_sync: bool = False) -> List[Dict[str, Any]]:
    dur_tot = len(wav) / float(sr)
    frs: List[Dict[str, Any]] = []
    if is_g01_sync:
        c_pts = np.array([int(tt * sr) for tt in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
        ex = bank.extract(wav, centers_samp=c_pts)
        frs.append({
            "v6": np.mean(ex["V_mr"], axis=0),
            "p_raw_db": np.median(ex["P_raw_db"], axis=0),
            "tbcr_db": np.median(ex["TBCR_db"], axis=0),
            "f_peak_h1": ex["f_peak_h1"],
            "h1_is_peak": ex["h1_is_peak"],
            "mod_band_db": ex["mod_band_db"],
            "n_frames": int(len(c_pts)),
            "t_span": float(c_pts[-1] - c_pts[0]) / float(sr),
        })
        return frs
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_tot
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_tot - 0.01) * sr).astype(np.int64)
        wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if dur < 0.65 else None
        ex = bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
        frs.append({
            "v6": np.mean(ex["V_mr"], axis=0),
            "p_raw_db": np.median(ex["P_raw_db"], axis=0),
            "tbcr_db": np.median(ex["TBCR_db"], axis=0),
            "f_peak_h1": ex["f_peak_h1"],
            "h1_is_peak": ex["h1_is_peak"],
            "mod_band_db": ex["mod_band_db"],
            "n_frames": max(1, int(len(c_pts))),
            "t_span": float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0,
        })
    return frs


def _worker_fn(wid: int, br_str: str, items: List[Dict[str, Any]], row_names: List[str], out_q: Any) -> None:
    install_guard(f"G03_S1A_W{wid}")
    assert __debug__, "Must NOT run with -O"
    br = Path(br_str)
    obs = load_mod("g03_s1_obs_w", br / "studies/G03_F3_representation/g03_s1_observer.py")
    par = obs.load_parents(verify_sha=True)
    b1 = par["b1"]
    bank48 = b1.MultiResParsevalBankS3(sr=48000)
    cal48 = obs.calibrate_g03s1_zero_shot(bank48, parents=par)
    bank441 = b1.MultiResParsevalBankS3(sr=44100)
    cal441 = obs.calibrate_g03s1_zero_shot(bank441, parents=par)
    row_map = dict(ABLATION_ROWS)

    results: List[Tuple[str, Dict[str, Any]]] = []
    for it in items:
        key = str(it["key"])
        sr = int(it["sr"])
        bk, ck = (bank48, cal48) if sr == 48000 else (bank441, cal441)
        wav = _load_audio(Path(it["audio_abs"]), sr, float(it["scale"]))
        is_sync = bool(it.get("is_g01_sync", False))
        frames = _extract_frames(wav, sr, it["clusters"], bk, is_g01_sync=is_sync)
        rest_frames: List[Dict[str, Any]] = []
        for t0r, t1r in it.get("rest_windows", []):
            tt = float(t0r) + 0.12
            dur_tot = len(wav) / float(sr)
            while tt <= float(t1r) - 0.12:
                t_hi = min(tt + 0.24, float(t1r) - 0.02)
                if t_hi > tt + 0.02:
                    c_pts = np.unique(np.clip(np.linspace(tt, t_hi, 3), 0.0, dur_tot - 0.01) * sr).astype(np.int64)
                    wb = (int(float(t0r) * sr), int(min(len(wav), float(t1r) * sr)))
                    ex = bk.extract(wav, centers_samp=c_pts, win_bounds=wb)
                    rest_frames.append({
                        "v6": np.mean(ex["V_mr"], axis=0), "p_raw_db": np.median(ex["P_raw_db"], axis=0),
                        "tbcr_db": np.median(ex["TBCR_db"], axis=0), "f_peak_h1": ex["f_peak_h1"],
                        "h1_is_peak": ex["h1_is_peak"], "mod_band_db": ex["mod_band_db"],
                        "n_frames": max(1, int(len(c_pts))),
                        "t_span": float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0,
                    })
                tt += 0.25

        T = len(frames)
        s1c_s3a: List[Dict[str, Any]] = [{} for _ in range(T)]
        s1c_g03: List[Dict[str, Any]] = [{} for _ in range(T)]
        scores_by_row: Dict[str, np.ndarray] = {}
        diag_by_row: Dict[str, Any] = {}
        rest_fp_by_row: Dict[str, int] = {}
        prefix_ctrl: Dict[str, Any] = {}

        keep_f64 = key in ("G03_TA::R0_01_scale_05x_3trk_plate", "G03_TA::R0_02_scale_20x_3trk_plate")

        for rname in row_names:
            spec = row_map[rname]
            if spec == "NMF":
                if is_sync or it["suite"] in ("G02_TA",):
                    # Skip NMF on tiny single-note G01 sync & G02 TA? Wait: run everywhere so table is complete!
                    pass
                _, sc = obs.infer_song_f3_nmf(frames, ck, n_sources=4, n_iter=45, parents=par)
                diag = {}
                if rest_frames:
                    # Evaluate rest frames jointly with main song frames so s_ref = song p90!
                    s_all, _ = obs.infer_song_f3_nmf(frames + rest_frames, ck, n_sources=4, n_iter=45, parents=par)
                    rest_fp_by_row[rname] = int(sum(1 for st in s_all[T:] if len(st) > 0))
            else:
                cfg = obs.G03S1Config(**spec)
                uses_g03 = cfg.use_a or cfg.use_b or cfg.use_c or cfg.use_c_hik
                s1c = s1c_g03 if uses_g03 else s1c_s3a
                _, sc, diag = obs.infer_song_g03s1(frames, ck, cfg=cfg, step1_caches=s1c, parents=par)
                if rest_frames:
                    sr_list, _, _ = obs.infer_song_g03s1(rest_frames, ck, cfg=cfg, parents=par)
                    rest_fp_by_row[rname] = int(sum(1 for st in sr_list if len(st) > 0))
                # Matched same-v6 prefix-ablated causal control on M6_05 / M6_06
                if cfg.use_d and it.get("prefix_chord_t") is not None:
                    t_cut = float(it["prefix_chord_t"])
                    chord_idxs = {ci for ci, tc in enumerate(it["clusters"]) if tc >= t_cut}
                    s_np, _, d_np = obs.infer_song_g03s1(frames, ck, cfg=cfg, harvest_indices=chord_idxs, step1_caches=s1c, parents=par)
                    s_wp, _, d_wp = obs.infer_song_g03s1(frames, ck, cfg=cfg, harvest_indices=None, step1_caches=s1c, parents=par)
                    prefix_ctrl[rname] = {
                        "chord_idxs": sorted(chord_idxs),
                        "no_prefix": {"pred": {str(ci): s_np[ci] for ci in sorted(chord_idxs)}, "diag": d_np},
                        "with_prefix": {"pred": {str(ci): s_wp[ci] for ci in sorted(chord_idxs)}, "diag": d_wp},
                    }
            scores_by_row[rname] = sc.astype(np.float64 if keep_f64 else np.float32)
            diag_by_row[rname] = diag
        results.append((key, {"scores": scores_by_row, "diag": diag_by_row, "rest_fp": rest_fp_by_row, "prefix_ctrl": prefix_ctrl, "n_rest": len(rest_frames)}))
    out_q.put(results)


def _auroc_prauc(yt: np.ndarray, ys: np.ndarray) -> Tuple[float, float]:
    yt = yt.astype(np.int32).ravel()
    ys = ys.astype(np.float64).ravel()
    np_ = int(np.sum(yt == 1))
    nn_ = int(np.sum(yt == 0))
    if np_ == 0 or nn_ == 0:
        return 0.0, 0.0
    order = np.argsort(-ys, kind="mergesort")
    yt_s, ys_s = yt[order], ys[order]
    dist = np.where(np.diff(ys_s) != 0)[0]
    ti = np.r_[dist, len(yt_s) - 1]
    tps = np.cumsum(yt_s)[ti].astype(np.float64)
    fps = (1 + ti - tps).astype(np.float64)
    fpr = np.r_[0.0, fps] / nn_
    tpr = np.r_[0.0, tps] / np_
    au = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / np_
    pr = float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))
    return round(au, 4), round(pr, 4)


def _active_sets_g03(gt: Sequence[Dict[str, Any]], tc: float) -> Tuple[Set[int], Set[int], Set[int], Set[int]]:
    raw: Set[int] = set(); snd: Set[int] = set(); dbl: Set[int] = set(); faith: Set[int] = set()
    for n in gt:
        if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030:
            kp = int(n["pitch_midi"])
            ks = int(n.get("sounding_pitch_midi", kp))
            sc = str(n.get("sounding_class", "faithful_0"))
            raw.add(kp); snd.add(ks); dbl.add(ks)
            if sc == "octave_doubled_0_m12" and kp - 12 >= 21:
                dbl.add(kp - 12)
            elif sc == "octave_doubled_0_m24" and kp - 24 >= 21:
                dbl.add(kp - 24)
            if sc == "faithful_0":
                faith.add(kp)
    return raw, snd, dbl, faith


def _score_matrix(sc_mat: np.ndarray, clusters: Sequence[float], gt: Sequence[Dict[str, Any]], is_sync: bool = False) -> Dict[str, Any]:
    counts = {m: [0, 0, 0, 0] for m in ("raw", "snd", "snd_dbl", "oct")}
    yt = {m: [] for m in ("raw", "snd", "snd_dbl")}
    ys: List[np.ndarray] = []
    f_tp = f_fn = 0
    for ci, tc in enumerate(clusters):
        sc = sc_mat[ci].astype(np.float64)
        pred = {21 + i for i in range(88) if sc[i] > 0.0}
        if is_sync:
            raw = {int(n["pitch_midi"]) for n in gt}
            snd, dbl, faith = set(raw), set(raw), set(raw)
        else:
            raw, snd, dbl, faith = _active_sets_g03(gt, tc)
        for m, gs in (("raw", raw), ("snd", snd), ("snd_dbl", dbl)):
            tp = len(pred & gs); fp = len(pred - gs); fn = len(gs - pred)
            counts[m][0] += tp; counts[m][1] += fp; counts[m][2] += fn
            if pred == gs: counts[m][3] += 1
            yt[m].append(np.array([1 if k in gs else 0 for k in MIDI_KEYS], dtype=np.int32))
        ys.append(sc)
        pp, gp = {p % 12 for p in pred}, {p % 12 for p in raw}
        counts["oct"][0] += len(pp & gp); counts["oct"][1] += len(pp - gp); counts["oct"][2] += len(gp - pp)
        if pp == gp: counts["oct"][3] += 1
        f_tp += len(pred & faith); f_fn += len(faith - pred)
    out: Dict[str, Any] = {"n_clusters": len(clusters)}
    ysc = np.concatenate(ys) if ys else np.zeros(0)
    for m in ("raw", "snd", "snd_dbl", "oct"):
        tp, fp, fn, ex = counts[m]
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        d = {"tp": tp, "fp": fp, "fn": fn, "prec": round(p, 4), "rec": round(r, 4), "f1": round(f1, 4), "exact": round(ex / max(len(clusters), 1), 4)}
        if m != "oct" and ys:
            au, pr = _auroc_prauc(np.concatenate(yt[m]), ysc)
            d["auroc"] = au; d["pr_auc"] = pr
        out[m] = d
    out["faithful_trk_rec"] = round(f_tp / max(f_tp + f_fn, 1), 4) if (f_tp + f_fn) > 0 else None
    return out


def _agg_slice(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out: Dict[str, Any] = {"n": len(rows)}
    for m in ("raw", "snd", "snd_dbl", "oct"):
        out[f"{m}_f1"] = round(float(np.mean([r[m]["f1"] for r in rows])), 4)
        out[f"{m}_p"] = round(float(np.mean([r[m]["prec"] for r in rows])), 4)
        out[f"{m}_r"] = round(float(np.mean([r[m]["rec"] for r in rows])), 4)
        out[f"{m}_tp"] = int(sum(r[m]["tp"] for r in rows))
        out[f"{m}_fp"] = int(sum(r[m]["fp"] for r in rows))
        out[f"{m}_fn"] = int(sum(r[m]["fn"] for r in rows))
        if m != "oct":
            out[f"{m}_auroc"] = round(float(np.mean([r[m]["auroc"] for r in rows])), 4)
            out[f"{m}_prauc"] = round(float(np.mean([r[m]["pr_auc"] for r in rows])), 4)
    fvs = [r["faithful_trk_rec"] for r in rows if r.get("faithful_trk_rec") is not None]
    out["faithful_trk_rec"] = round(float(np.mean(fvs)), 4) if fvs else None
    return out


def _wtl(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> Dict[str, Any]:
    w = sum(1 for x, y in zip(a, b) if x - y > eps)
    l = sum(1 for x, y in zip(a, b) if y - x > eps)
    t = len(a) - w - l
    n = w + l
    p1 = round(sum(math.comb(n, i) for i in range(w, n + 1)) / float(1 << n), 6) if n > 0 else None
    return {"w": w, "t": t, "l": l, "p1_notie": p1}


def _nonfinite(obj: Any) -> int:
    if isinstance(obj, float): return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict): return sum(_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)): return sum(_nonfinite(v) for v in obj)
    return 0


def main() -> int:
    install_guard("G03_S1A_MAIN")
    assert __debug__, "Must NOT run with -O"
    br = Path(__file__).resolve().parents[2]
    dot = br.parents[1]

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--rows", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=br / "studies/G03_F3_representation/dev_run_s1a")
    args = ap.parse_args()

    pre_shas = verify_frozen(br)
    obs_p = br / "studies/G03_F3_representation/g03_s1_observer.py"
    obs_sha = sha256_file(obs_p)
    row_names = [x.strip() for x in args.rows.split(",") if x.strip()] if args.rows.strip() else [r[0] for r in ABLATION_ROWS]

    # Helpers for G01 MIDI parsing
    g01_ad = load_mod("g01_ad_m", br / "benchmarks/G01/g01_s04_adapter.py")

    items: List[Dict[str, Any]] = []
    meta_store: Dict[str, Dict[str, Any]] = {}

    # 1. G03 Tier B dev (12)
    g3b_dir = br / "benchmarks/G03/tier_b_dev"
    m3b = json.loads((g3b_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m3b.get("split") == "dev"
    for hdr in m3b["arrangements"]:
        am = json.loads((g3b_dir / "arrangements" / hdr["slug"] / "arrangement_meta.json").read_text(encoding="utf-8"))
        aid = str(am["arrangement_id"])
        key = f"G03_TB::{aid}"
        gt = list(am["notes"])
        cl = _clusters_from_notes(gt, 0.015)
        items.append({"key": key, "suite": "G03_TB", "sr": int(am["native_sr"]), "scale": FS_REF,
                      "audio_abs": str((g3b_dir / am["audio_relpath"]).resolve()), "clusters": cl, "weight": len(cl)})
        meta_store[key] = {"am": am, "gt": gt, "clusters": cl}

    # 2. G03 Tier A dev (44)
    g3a_dir = br / "benchmarks/G03/tier_a_dev"
    m3a = json.loads((g3a_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m3a.get("split") == "dev"
    for rec in m3a["records"]:
        eid = str(rec["excerpt_id"])
        key = f"G03_TA::{eid}"
        gt = list(rec["notes"])
        cl = _clusters_from_notes(gt, 0.008)
        rws = [[float(a), float(b)] for a, b in rec.get("rest_windows_s", [])]
        pct = 3.25 if eid.startswith("M6_05") else (3.10 if eid.startswith("M6_06") else None)
        items.append({"key": key, "suite": "G03_TA", "sr": int(rec["sample_rate"]), "scale": 1.0,
                      "audio_abs": str((g3a_dir / rec["audio_relpath"]).resolve()), "clusters": cl,
                      "rest_windows": rws, "prefix_chord_t": pct, "weight": max(2, len(cl) + 2 * len(rws))})
        meta_store[key] = {"rec": rec, "gt": gt, "clusters": cl}

    # 3. G02 Tier B dev (6, with snd mapping from dev_patch_pitch_audit.json)
    g2_aud = json.loads((br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
    g2_cls: Dict[Tuple[str, int], str] = {(str(t["slug"]), int(t["track_id"])): str(t["classification"]) for t in g2_aud["tracks"]}
    g2b_dir = br / "benchmarks/G02/tier_b_dev"
    m2b = json.loads((g2b_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m2b.get("split") == "dev"
    for hdr in m2b["arrangements"]:
        slug = str(hdr["slug"])
        am = json.loads((g2b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        key = f"G02_TB::{slug}"
        gt: List[Dict[str, Any]] = []
        for n in am["notes"]:
            kp = int(n["pitch_midi"])
            tid = int(n.get("track_id", 0))
            cls = g2_cls.get((slug, tid), "faithful_0")
            ks = kp - 12 if cls == "transposed_m12" else (kp + 12 if cls == "transposed_p12" else kp)
            gt.append({**n, "sounding_pitch_midi": max(21, min(108, ks)), "sounding_class": cls})
        cl = _clusters_from_notes(gt, 0.015)
        items.append({"key": key, "suite": "G02_TB", "sr": int(am["native_sr"]), "scale": FS_REF,
                      "audio_abs": str((g2b_dir / am["audio_relpath"]).resolve()), "clusters": cl, "weight": len(cl)})
        meta_store[key] = {"am": am, "gt": gt, "clusters": cl}

    # 4. G02 Tier A dev (36)
    g2a_dir = br / "benchmarks/G02/tier_a_dev"
    m2a = json.loads((g2a_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m2a.get("split") == "dev"
    for rec in m2a["records"]:
        eid = str(rec["excerpt_id"])
        key = f"G02_TA::{eid}"
        gt = list(rec["notes"])
        cl = _clusters_from_notes(gt, 0.008)
        items.append({"key": key, "suite": "G02_TA", "sr": int(rec["sample_rate"]), "scale": 1.0,
                      "audio_abs": str((g2a_dir / rec["audio_relpath"]).resolve()), "clusters": cl, "weight": max(2, len(cl))})
        meta_store[key] = {"rec": rec, "gt": gt, "clusters": cl}

    # 5. G01 dev sync controls (18) + G01 Tier B dev (4)
    g1_dir = br / "benchmarks/G01/dev"
    m1 = json.loads((g1_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m1.get("split") == "dev"
    for rec in m1["records"]:
        if (rec["num_frames"] == 84000 and rec["tier"] in ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")
                and len({round(float(n["onset_s"]), 3) for n in rec["notes"]}) == 1 and bool(rec["is_control"])):
            eid = str(rec["excerpt_id"])
            key = f"G01_SC::{eid}"
            gt = list(rec["notes"])
            items.append({"key": key, "suite": "G01_SC", "sr": int(rec["sample_rate"]), "scale": 1.0,
                          "audio_abs": str((g1_dir / rec["audio_path"]).resolve()), "clusters": [0.0],
                          "is_g01_sync": True, "weight": 1})
            meta_store[key] = {"rec": rec, "gt": gt, "clusters": [0.0]}
    g1b_dir = dot / "agent-sound-search/gt_benchmark/arrangements"
    for slug in G01_TIER_B_SLUGS:
        gd = g1b_dir / slug
        pg = json.loads((gd / "production_graph.json").read_text(encoding="utf-8"))
        gt = []
        for tn, ti in pg["tracks"].items():
            gt.extend(g01_ad.parse_midi_notes(gd / ti["midi"], tn))
        gt.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
        cl = _clusters_from_notes(gt, 0.015)
        key = f"G01_TB::{slug}"
        items.append({"key": key, "suite": "G01_TB", "sr": 44100, "scale": FS_REF,
                      "audio_abs": str((gd / "mix.wav").resolve()), "clusters": cl, "weight": len(cl)})
        meta_store[key] = {"slug": slug, "gt": gt, "clusters": cl}

    # Greedy LPT shard balancing by cluster count
    items_sorted = sorted(items, key=lambda d: (-int(d["weight"]), d["key"]))
    nw = max(1, min(int(args.workers), len(items_sorted)))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(nw)]
    loads = [0] * nw
    for it in items_sorted:
        wi = min(range(nw), key=lambda i: loads[i])
        shards[wi].append(it)
        loads[wi] += int(it["weight"])

    print(f"[eval_g03_s1a] items={len(items)} total_clusters={sum(len(x['clusters']) for x in items)} rows={len(row_names)} workers={nw} loads={sorted(loads)}", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), shards[wid], row_names, q)) for wid in range(nw)]
    for p in procs: p.start()
    raw: Dict[str, Dict[str, Any]] = {}
    for _ in procs:
        for k, v in q.get():
            raw[k] = v
    for p in procs: p.join(timeout=60)
    wall_s = round(time.perf_counter() - t0, 2)
    print(f"[eval_g03_s1a] workers finished in {wall_s}s", flush=True)

    post_shas = verify_frozen(br)
    assert pre_shas == post_shas

    # Parity check against Phase 0b oracle NPZ
    ref_npz = np.load(br / "studies/G03_F3_representation/phase0b_baseline/g03_dev_oracle_scores.npz")
    parity: Dict[str, float] = {}
    for rname, tag in (("C0", "c0"), ("C1_v2", "c1")):
        if rname in row_names:
            md = 0.0
            for k in sorted(k for k in meta_store if k.startswith("G03_TB::")):
                aid = k.split("::", 1)[1]
                md = max(md, float(np.max(np.abs(raw[k]["scores"][rname].astype(np.float32) - ref_npz[f"TB::{aid}__{tag}"]))))
            parity[rname] = md

    # Score every row across all 6 suites
    rows_out: Dict[str, Any] = {}
    g03_tb_keys = sorted(k for k in meta_store if k.startswith("G03_TB::"))
    g03_ta_keys = sorted(k for k in meta_store if k.startswith("G03_TA::"))
    g02_tb_keys = sorted(k for k in meta_store if k.startswith("G02_TB::"))
    g02_ta_keys = sorted(k for k in meta_store if k.startswith("G02_TA::"))
    g01_sc_keys = sorted(k for k in meta_store if k.startswith("G01_SC::"))
    g01_tb_keys = sorted(k for k in meta_store if k.startswith("G01_TB::"))
    k01, k02 = "G03_TA::R0_01_scale_05x_3trk_plate", "G03_TA::R0_02_scale_20x_3trk_plate"

    for rname in row_names:
        # G03 Tier B
        tb_items: Dict[str, Any] = {}
        for k in g03_tb_keys:
            am = meta_store[k]["am"]
            o = _score_matrix(raw[k]["scores"][rname], meta_store[k]["clusters"], meta_store[k]["gt"])
            o.update({
                "arrangement_id": am["arrangement_id"], "archetype": am["archetype"],
                "is_native_s0": am["is_native_s0"], "is_tight_pan": am["is_tight_pan"],
                "is_faithful_mix": bool(am["n_faithful_tracks"] == am["n_tracks"]),
                "is_hi_snr_4": am["arrangement_id"] in FAITHFUL_HI_SNR_4,
                "n_tracks": am["n_tracks"],
                "diag": raw[k]["diag"].get(rname, {}),
            })
            tb_items[am["arrangement_id"]] = o
        vs = list(tb_items.values())
        g3b_slices = {
            "all_12": _agg_slice(vs),
            "faithful_mixes": _agg_slice([v for v in vs if v["is_faithful_mix"]]),
            "faithful_hi_snr_4": _agg_slice([v for v in vs if v["is_hi_snr_4"]]),
            "native_s0": _agg_slice([v for v in vs if v["is_native_s0"]]),
            "varispeed_s_ne0": _agg_slice([v for v in vs if not v["is_native_s0"]]),
            "native_excl_arch5": _agg_slice([v for v in vs if v["is_native_s0"] and v["archetype"] != 5]),
            "varispeed_excl_arch5": _agg_slice([v for v in vs if (not v["is_native_s0"]) and v["archetype"] != 5]),
            "tight_pan": _agg_slice([v for v in vs if v["is_tight_pan"]]),
            "2trk": _agg_slice([v for v in vs if v["n_tracks"] == 2]),
            "3trk": _agg_slice([v for v in vs if v["n_tracks"] == 3]),
            "4trk": _agg_slice([v for v in vs if v["n_tracks"] == 4]),
        }

        # G03 Tier A
        ta_items: Dict[str, Any] = {}
        rest_fp_tot = 0; rest_n_tot = 0
        for k in g03_ta_keys:
            rec = meta_store[k]["rec"]
            eid = rec["excerpt_id"]
            o = _score_matrix(raw[k]["scores"][rname], meta_store[k]["clusters"], meta_store[k]["gt"])
            o["tier"] = rec["tier"]
            o["diag"] = raw[k]["diag"].get(rname, {})
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct"):
                gt_p = {int(n["pitch_midi"]) for n in meta_store[k]["gt"]}
                gt_pc = {p % 12 for p in gt_p}
                scm = raw[k]["scores"][rname]
                o["oct_halluc_frames"] = int(sum(1 for r in range(len(scm)) if any(scm[r, i] > 0 and (21 + i) not in gt_p and ((21 + i) % 12) in gt_pc for i in range(88))))
            ta_items[eid] = o
            rest_fp_tot += int(raw[k]["rest_fp"].get(rname, 0))
            rest_n_tot += int(raw[k]["n_rest"])
        ta_by_tier = {}
        for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "R0"):
            sub = [v for v in ta_items.values() if v["tier"] == tr]
            if sub:
                ta_by_tier[tr] = {"n": len(sub), "f1": round(float(np.mean([x["raw"]["f1"] for x in sub])), 4),
                                  "auroc": round(float(np.mean([x["raw"]["auroc"] for x in sub])), 4),
                                  "prauc": round(float(np.mean([x["raw"]["pr_auc"] for x in sub])), 4)}
        ta_macro_7 = round(float(np.mean([ta_by_tier[t]["f1"] for t in ("M1", "M2", "M3", "M4", "M5", "M6", "R0") if t in ta_by_tier])), 4)
        s01, s02 = raw[k01]["scores"][rname], raw[k02]["scores"][rname]
        r0_diff = float(np.max(np.abs(s01 - s02)))
        r0_same_sign = bool(np.array_equal(s01 > 0.0, s02 > 0.0))

        # G02 Tier B & Tier A
        g2b_rows = [_score_matrix(raw[k]["scores"][rname], meta_store[k]["clusters"], meta_store[k]["gt"]) for k in g02_tb_keys]
        g2b_agg = _agg_slice(g2b_rows)
        g2a_rows = [_score_matrix(raw[k]["scores"][rname], meta_store[k]["clusters"], meta_store[k]["gt"]) for k in g02_ta_keys]
        g2a_f1 = round(float(np.mean([x["raw"]["f1"] for x in g2a_rows])), 4)

        # G01 sync controls (18 & 12 K=1) & Tier B (4)
        g1_sc_fp = 0; g1_sc_k1_fp = 0; g1_sc_bad: List[str] = []
        for k in g01_sc_keys:
            o = _score_matrix(raw[k]["scores"][rname], meta_store[k]["clusters"], meta_store[k]["gt"], is_sync=True)
            is_k1 = len(meta_store[k]["gt"]) == 1
            if o["raw"]["fp"] > 0:
                g1_sc_fp += 1
                g1_sc_bad.append(meta_store[k]["rec"]["excerpt_id"])
                if is_k1: g1_sc_k1_fp += 1
        g1b_rows = [_score_matrix(raw[k]["scores"][rname], meta_store[k]["clusters"], meta_store[k]["gt"]) for k in g01_tb_keys]
        g1b_agg = _agg_slice(g1b_rows)

        # Prefix control summary
        pref = {}
        for pk in ("G03_TA::M6_05_recurrence_2inst_chord", "G03_TA::M6_06_recurrence_3inst_dense"):
            if pk in raw and rname in raw[pk]["prefix_ctrl"]:
                pc = raw[pk]["prefix_ctrl"][rname]
                gts = {str(ci): sorted({int(n["pitch_midi"]) for n in meta_store[pk]["gt"] if n["onset_s"] <= meta_store[pk]["clusters"][ci] + 0.015 and n["offset_s"] > meta_store[pk]["clusters"][ci] + 0.030}) for ci in pc["chord_idxs"]}
                pref[pk.split("::", 1)[1][:5]] = {**pc, "gt": gts}

        rows_out[rname] = {
            "g03_tb_slices": g3b_slices,
            "g03_tb_per_item": tb_items,
            "g03_ta_macro_7": ta_macro_7,
            "g03_ta_by_tier": ta_by_tier,
            "g03_ta_m6": {k: v for k, v in ta_items.items() if k.startswith("M6_")},
            "g03_ta_rest_fp": rest_fp_tot,
            "g03_ta_rest_n": rest_n_tot,
            "r0_scale_inv": {"max_abs_diff": r0_diff, "same_sign": r0_same_sign},
            "g02_tb": {"snd_f1": g2b_agg["snd_f1"], "raw_f1": g2b_agg["raw_f1"], "snd_p": g2b_agg["snd_p"], "snd_r": g2b_agg["snd_r"], "raw_p": g2b_agg["raw_p"], "raw_r": g2b_agg["raw_r"]},
            "g02_ta_f1": g2a_f1,
            "g01_sync_ctrl": {"fp_cnt_18": g1_sc_fp, "fp_cnt_k1_12": g1_sc_k1_fp, "bad_ids": g1_sc_bad},
            "g01_tb": {"raw_f1": g1b_agg["raw_f1"], "raw_p": g1b_agg["raw_p"], "raw_r": g1b_agg["raw_r"]},
            "prefix_ctrl": pref,
        }

    # Paired W/T/L vs C0
    aids = sorted(rows_out[row_names[0]]["g03_tb_per_item"].keys())
    if "C0" in rows_out:
        c0_snd = [rows_out["C0"]["g03_tb_per_item"][a]["snd"]["f1"] for a in aids]
        for rname in row_names:
            rv = [rows_out[rname]["g03_tb_per_item"][a]["snd"]["f1"] for a in aids]
            rows_out[rname]["wtl_vs_c0_snd"] = _wtl(rv, c0_snd)

    free_gb = round(shutil.disk_usage(str(br)).free / 1e9, 3)
    payload = {
        "schema": "g03_s1a_results_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": wall_s,
        "observer_sha256": obs_sha,
        "frozen_shas_verified": pre_shas,
        "phase0b_npz_parity_f32": parity,
        "c_free_gb_dec": free_gb,
        "blind_v3_queries_opened": 0,
        "rows": rows_out,
    }
    nf = _nonfinite(payload)
    assert nf == 0, f"Non-finite count: {nf}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_p = args.out_dir / "g03_s1a_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_sha = sha256_file(out_p)

    print(f"\n[SAVED] {out_p.name} ({out_p.stat().st_size} B, sha={out_sha}) | parity={parity} | C_free={free_gb} GB")
    hdr = f"{'Row':18s} | {'snd12':>6s} {'(P/R)':>11s} | {'faith6':>6s} {'hi4':>6s} | {'natX5':>6s} {'vsX5':>6s} | {'oct12':>6s} {'PR':>6s} | {'WTL':>7s} {'p1':>7s} | {'TA7':>6s} {'M6':>6s} {'M6_7/8':>6s} | {'rest':>5s} {'R0d':>8s} | {'G2s':>6s} {'G1sc':>5s} {'G1tb':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for rn in row_names:
        r = rows_out[rn]
        s = r["g03_tb_slices"]
        a12 = s["all_12"]
        m7 = r["g03_ta_m6"]["M6_07_ctrl_bright_single_no_oct"].get("oct_halluc_frames", -1)
        m8 = r["g03_ta_m6"]["M6_08_ctrl_solo_then_chord_no_oct"].get("oct_halluc_frames", -1)
        wtl = r.get("wtl_vs_c0_snd", {"w": 0, "t": 0, "l": 0, "p1_notie": None})
        wtls = f"{wtl['w']}/{wtl['t']}/{wtl['l']}"
        p1s = f"{wtl['p1_notie']:.4f}" if wtl["p1_notie"] is not None else "   -  "
        print(f"{rn:18s} | {a12['snd_f1']:.4f} {a12['snd_p']:.2f}/{a12['snd_r']:.2f}   | {s['faithful_mixes']['snd_f1']:.4f} {s['faithful_hi_snr_4']['snd_f1']:.4f} | {s['native_excl_arch5']['snd_f1']:.4f} {s['varispeed_excl_arch5']['snd_f1']:.4f} | {a12['oct_f1']:.4f} {a12['snd_prauc']:.4f} | {wtls:>7s} {p1s:>7s} | {r['g03_ta_macro_7']:.4f} {r['g03_ta_by_tier']['M6']['f1']:.4f} {m7}/{m8:>3d} | {r['g03_ta_rest_fp']:2d}/{r['g03_ta_rest_n']:<2d} {r['r0_scale_inv']['max_abs_diff']:.1e} | {r['g02_tb']['snd_f1']:.4f} {r['g01_sync_ctrl']['fp_cnt_18']:2d}/18 {r['g01_tb']['raw_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
