#!/usr/bin/env python3
"""`G04` Phase 0b Dev Baseline & Oracle Evaluator (`R71-Branch-G`, `dev` ONLY, Zero-Bank, CPU-Only).

Implements Entry 061 (`G04_CONTRACT.md` §1 & §5):
- `0` `blind_v4` queries, `0` retired blind reads (`G01/G02/G03`), `0` real audio enrolled,
  `0` `general_separator_bank` reads during inference or grading.
- `install_audit_guard()` strictly inside `main()` and `_worker_fn()` (`AST top_expr == []`).
- `allow_pickle=False` on every `np.load`; zero hardcoded private directory literals.
- Zero edits to ALL `7` frozen observer modules (`B1`, `S1b`, `S2b`, `S3a`, `S3b`, `G03_S1`, `G03_S2`),
  `3` certified `G04` Phase 0 files, and `6` public blind seal receipts (`G02`, `G03`, `G04`).
- Explicitly asserts `WINNER_S3B_CFG` (`use_s3b2_lockout=False, f1_variant="D15", max_poly=8`) and
  `F3_FRAME_CFG` (`use_a/b/c/c_fix1/c_fix2=True`, all others `False`) inside `main()` and every worker.
- Evaluates `4` baseline passes (`b1`, `b2_c1v2`, `b2_no_async`, `f3_frame` [plus cached `ild_blend`])
  and `3` frame oracles (`C0_B1`, `C1_v2`, `F3_FRAME`) — including `min_run >= 2` (`>= 40 ms` at
  `20 ms` hop) persistence-filtered oracle — across:
  * `G04 Tier A dev` (`56` excerpts incl. `M7_01..12`)
  * `G04 Tier B dev` (`8` arrangements, `24` tracks)
  * `G04 dev reverb sweep` (`72` excerpts: `2` templates × `12` semitones × `3` wet dB)
  * Optional `--include-shield`: `G03 TB (12) + TA (44)`, `G02 TB (6) + TA (36)`, `G01 TA (50) + TB (4)`
    (`30` `Tier B dev` mixes total!).
- Computes ALL `G04_CONTRACT.md §5` companion columns:
  * Decoupled `dedicated_trap` vs `mixed_reverb` `rest_fp` (raw + `R0_01/02` twin-dedup via `max`)
  * `TA8` (excluding `M4_DIAG`), `M7_01..12` individual rows (`M7_06` count/non-merge, `M7_08`
    `oct_halluc_ev`, `M7_09` rest), `M6_07/08` `oct_halluc_ev`, `R0_01/02` exact invariance
  * `2trk / 3trk / 4trk` BOTH micro (`sum(pred)/sum(gt)`) AND macro (`mean(pred/gt)`) density ratios
  * `cap_own_ora_snd` AND `cap_own_ora_snd_dbl` (both ratio-of-means and mean-of-ratios)
  * `is_short_med_release` (`<= 250 ms`) + legacy `is_crisp_release` (`<= 80 ms`) + `is_crisp_attack`
  * `tight_pan` (`1` nat + `1` vs), `vs_neg` vs `vs_pos`, `2×2` `native × short_med_release`
  * `sounding_class` per-note recall (incl. `octave_doubled_0_p12`) for every arm incl. `no_async`
  * Matched `M50_snd` & `M100_snd` onset lag (`ms`, signed & abs median/mean)
  * LOO min/max & medians + paired W/T/L + `res_q.get(timeout=...)` & worker `exitcode` crash guard.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import queue
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

FS_WAV = 8388608.0
MIDI_KEYS = list(range(21, 109))

G01_TIER_B_SLUGS = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
)
G01_SHIELD_TIERS = ("A3", "A4", "A5", "A6b")
G01_SYNC_TIERS = ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")

DEDICATED_REST_IDS = (
    "R0_03_trap_plate_rest",
    "R0_04_trap_hall_rest",
    "M7_09_ctrl_dry_rest_post_rt60",
)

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
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
    "g02_seal_a": "bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4",
    "g02_seal_b": "ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299",
    "g03_seal_a": "01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb",
    "g03_seal_b": "242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5",
    "g04_seal_a": "200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d",
    "g04_seal_b": "082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754",
}


def install_audit_guard(tag: str) -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_TOKENS:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {bad} in {s}")

    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mod(name: str, p: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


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


def _check_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_check_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_check_nonfinite(v) for v in obj)
    return 0


def _binom_ge(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(k, n + 1)) / float(1 << n)


def _binom_le(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(0, k + 1)) / float(1 << n)


def _paired_wtl(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> Dict[str, Any]:
    w = sum(1 for x, y in zip(a, b) if x - y > eps)
    l = sum(1 for x, y in zip(a, b) if y - x > eps)
    t = len(a) - w - l
    n = w + l
    if n == 0:
        return {"w": w, "t": t, "l": l, "p1_notie": None, "p2_notie": None, "mean_diff": round(float(np.mean(np.array(a) - np.array(b))), 4) if a else 0.0}
    p1 = _binom_ge(w, n)
    p2 = min(1.0, 2.0 * min(p1, _binom_le(w, n)))
    return {
        "w": w, "t": t, "l": l,
        "p1_notie": round(p1, 6), "p2_notie": round(p2, 6),
        "mean_diff": round(float(np.mean(np.array(a) - np.array(b))), 4),
    }


def _event_inv_delta(base_ev: Sequence[Dict[str, Any]], out_ev: Sequence[Dict[str, Any]]) -> float:
    sb = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in base_ev)
    so = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in out_ev)
    if len(sb) != len(so):
        return float("inf")
    md = 0.0
    for a, b in zip(sb, so):
        md = max(md, abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))
    return md


def _same_pitch_overlaps_and_dur(evs: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
    by_k: Dict[int, List[Tuple[float, float]]] = {}
    nonpos = 0
    short = 0
    for e in evs:
        on = float(e["onset_s"])
        off = float(e["offset_s"])
        d = off - on
        if d <= 0.0:
            nonpos += 1
        elif d < 0.040 - 1e-12:
            short += 1
        by_k.setdefault(int(e["pitch_midi"]), []).append((on, off))
    ov = 0
    for ivs in by_k.values():
        ivs.sort()
        for i in range(len(ivs) - 1):
            if ivs[i][1] > ivs[i + 1][0] + 1e-12:
                ov += 1
    return ov, nonpos, short


def _r0_compare(ea_raw: Sequence[Dict[str, Any]], eb_raw: Sequence[Dict[str, Any]], ari_fn: Any) -> Dict[str, Any]:
    ea = sorted(ea_raw, key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]))
    eb = sorted(eb_raw, key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]))
    if len(ea) != len(eb) or [e["pitch_midi"] for e in ea] != [e["pitch_midi"] for e in eb]:
        return {"events_identical": False, "tracks_exact": False, "track_partition_ari": 0.0, "n_05x": len(ea), "n_20x": len(eb), "max_dt_on": float("inf"), "max_dt_off": float("inf")}
    don = max((abs(x["onset_s"] - y["onset_s"]) for x, y in zip(ea, eb)), default=0.0)
    dof = max((abs(x["offset_s"] - y["offset_s"]) for x, y in zip(ea, eb)), default=0.0)
    ari = float(ari_fn([e["track_id"] for e in ea], [e["track_id"] for e in eb])) if ea else 1.0
    return {
        "events_identical": bool(don < 1e-12 and dof < 1e-12),
        "tracks_exact": [e["track_id"] for e in ea] == [e["track_id"] for e in eb],
        "track_partition_ari": round(ari, 6),
        "max_dt_on": don,
        "max_dt_off": dof,
        "n": len(ea),
    }


def _notes_variant_g04(gt_notes: Sequence[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    """Like `eval_g03_dev._notes_variant`, plus `octave_doubled_0_p12` (`kp + 12 <= 108`)."""
    out: List[Dict[str, Any]] = []
    for n in gt_notes:
        kp = int(n["pitch_midi"])
        ks = int(n.get("sounding_pitch_midi", kp))
        sc = str(n.get("sounding_class", "faithful_0"))
        if mode == "raw":
            out.append(dict(n))
        elif mode == "snd":
            out.append({**n, "pitch_midi": ks})
        elif mode == "snd_dbl":
            out.append({**n, "pitch_midi": ks})
            if sc == "octave_doubled_0_m12" and kp - 12 >= 21:
                out.append({**n, "pitch_midi": kp - 12})
            elif sc == "octave_doubled_0_p12" and kp + 12 <= 108:
                out.append({**n, "pitch_midi": kp + 12})
            elif sc == "octave_doubled_0_m24" and kp - 24 >= 21:
                out.append({**n, "pitch_midi": kp - 24})
        elif mode == "faithful_only":
            if sc == "faithful_0":
                out.append(dict(n))
        else:
            raise ValueError(mode)
    return out


def _active_sets_at_g04(gt_notes: Sequence[Dict[str, Any]], tc: float) -> Tuple[Set[int], Set[int], Set[int], Set[int]]:
    raw: Set[int] = set()
    snd: Set[int] = set()
    dbl: Set[int] = set()
    faith: Set[int] = set()
    for n in gt_notes:
        if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030:
            kp = int(n["pitch_midi"])
            ks = int(n.get("sounding_pitch_midi", kp))
            sc = str(n.get("sounding_class", "faithful_0"))
            raw.add(kp)
            snd.add(ks)
            dbl.add(ks)
            if sc == "octave_doubled_0_m12" and kp - 12 >= 21:
                dbl.add(kp - 12)
            elif sc == "octave_doubled_0_p12" and kp + 12 <= 108:
                dbl.add(kp + 12)
            elif sc == "octave_doubled_0_m24" and kp - 24 >= 21:
                dbl.add(kp - 24)
            if sc == "faithful_0":
                faith.add(kp)
    return raw, snd, dbl, faith


def _score_oracle_matrix_g04(
    sc_mat: np.ndarray,
    clusters: Sequence[float],
    gt_notes: Sequence[Dict[str, Any]],
    auroc_fn: Any,
    binary_only: bool = False,
) -> Dict[str, Any]:
    counts = {m: [0, 0, 0, 0] for m in ("raw", "snd", "snd_dbl", "oct")}
    yt = {m: [] for m in ("raw", "snd", "snd_dbl")}
    ys = []
    f_tp = f_fn = 0
    for ci, tc in enumerate(clusters):
        sc = sc_mat[ci]
        pred = {21 + i for i in range(88) if sc[i] > 0.0}
        raw, snd, dbl, faith = _active_sets_at_g04(gt_notes, tc)
        for m, gset in (("raw", raw), ("snd", snd), ("snd_dbl", dbl)):
            tp = len(pred & gset)
            fp = len(pred - gset)
            fn = len(gset - pred)
            counts[m][0] += tp
            counts[m][1] += fp
            counts[m][2] += fn
            if pred == gset:
                counts[m][3] += 1
            if not binary_only:
                yt[m].append(np.array([1 if k in gset else 0 for k in MIDI_KEYS], dtype=np.int32))
        if not binary_only:
            ys.append(sc.astype(np.float64))
        p_pc = {p % 12 for p in pred}
        g_pc = {p % 12 for p in raw}
        counts["oct"][0] += len(p_pc & g_pc)
        counts["oct"][1] += len(p_pc - g_pc)
        counts["oct"][2] += len(g_pc - p_pc)
        if p_pc == g_pc:
            counts["oct"][3] += 1
        f_tp += len(pred & faith)
        f_fn += len(faith - pred)

    out: Dict[str, Any] = {"n_clusters": len(clusters)}
    ys_cat = np.concatenate(ys) if ys else np.zeros(0)
    for m in ("raw", "snd", "snd_dbl", "oct"):
        tp, fp, fn, ex = counts[m]
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        d: Dict[str, Any] = {"tp": tp, "fp": fp, "fn": fn, "prec": round(p, 4), "rec": round(r, 4), "f1": round(f1, 4), "exact": round(ex / max(len(clusters), 1), 4)}
        if (not binary_only) and m != "oct" and ys:
            au, pr = auroc_fn(np.concatenate(yt[m]), ys_cat)
            d["auroc"] = round(float(au), 4)
            d["pr_auc"] = round(float(pr), 4)
        out[m] = d
    out["faithful_trk_rec"] = round(f_tp / max(f_tp + f_fn, 1), 4) if (f_tp + f_fn) > 0 else None
    out["faithful_trk_n"] = f_tp + f_fn
    return out


def _clusters_from_notes(gt_notes: Sequence[Dict[str, Any]], cluster_gap_s: float) -> List[float]:
    onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
    clusters: List[float] = []
    for on in onsets:
        if not clusters or (on - clusters[-1]) > cluster_gap_s:
            clusters.append(on)
    return clusters


def _match_lags_and_sc(gt_notes: Sequence[Dict[str, Any]], pred_events: Sequence[Dict[str, Any]], tol_s: float) -> Tuple[List[float], Dict[str, Tuple[int, int]]]:
    """Greedy 1-to-1 matching on sounding pitch; returns `(signed_lags_ms, {sc: (tp, tot)})`."""
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp = int(g.get("sounding_pitch_midi", g["pitch_midi"]))
        gon = float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == gp:
                err = abs(float(p["onset_s"]) - gon)
                if err <= tol_s + 1e-9:
                    pairs.append((err, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    lags_ms: List[float] = []
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
            lags_ms.append((float(pred_events[pi]["onset_s"]) - float(gt_notes[gi]["onset_s"])) * 1000.0)
    sc_cnt: Dict[str, List[int]] = {}
    for gi, g in enumerate(gt_notes):
        sc = str(g.get("sounding_class", "faithful_0"))
        box = sc_cnt.setdefault(sc, [0, 0])
        box[1] += 1
        if gi in ug:
            box[0] += 1
    return lags_ms, {k: (v[0], v[1]) for k, v in sc_cnt.items()}


def _extract_oracle_frames(wav: np.ndarray, sr: int, clusters: Sequence[float], bank: Any) -> List[Dict[str, Any]]:
    dur_total = len(wav) / float(sr)
    out: List[Dict[str, Any]] = []
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_total
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        lo_t = min(tc + 0.025, max(0.0, dur_total - 0.01))
        hi_t = max(lo_t, t_hi)
        c_pts = np.unique(np.clip(np.linspace(lo_t, hi_t, 3), 0.0, max(0.0, dur_total - 0.01)) * sr).astype(np.int64)
        wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if dur < 0.65 else None
        ex = bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
        t_sp = float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0
        out.append({
            "v6": np.mean(ex["V_mr"], axis=0),
            "p_raw_db": np.median(ex["P_raw_db"], axis=0),
            "tbcr_db": np.median(ex["TBCR_db"], axis=0),
            "f_peak_h1": ex["f_peak_h1"],
            "h1_is_peak": ex["h1_is_peak"],
            "mod_band_db": ex["mod_band_db"],
            "n_frames": max(1, int(len(c_pts))),
            "t_span": t_sp,
        })
    return out


def _eval_minrun_oracle_mats(
    wav: np.ndarray,
    sr: int,
    clusters: Sequence[float],
    bb1: Any,
    cb1: Any,
    bs3: Any,
    cs3: Any,
    b1: Any,
    s3a: Any,
    g03_s1: Any,
    f3_frame_cfg: Any,
    s1_par: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`min_run >= 2` (`>= 40 ms` at `20 ms` hop) persistence-filtered oracle at each cluster."""
    dur_total = len(wav) / float(sr)
    n_c = len(clusters)
    mr_b1 = np.zeros((n_c, 88), dtype=np.float64)
    mr_c1 = np.zeros((n_c, 88), dtype=np.float64)
    mr_f3 = np.zeros((n_c, 88), dtype=np.float64)
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < n_c) else dur_total
        t_lim = min(t_nxt - 0.005, dur_total - 0.01)
        ts = [tc + 0.020 * j for j in (1, 2, 3, 4) if tc + 0.020 * j <= t_lim + 1e-9]
        if len(ts) < 2:
            ts = [min(tc + 0.020, max(0.0, dur_total - 0.01)), min(tc + 0.040, max(0.0, dur_total - 0.01))]
            if ts[1] <= ts[0] + 1e-6:
                continue
        act_b1: List[np.ndarray] = []
        act_c1: List[np.ndarray] = []
        act_f3: List[np.ndarray] = []
        wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if (t_nxt - tc) < 0.65 else None
        for t_j in ts:
            cs = np.array([int(round(t_j * sr))], dtype=np.int64)
            exb = bb1.extract(wav, centers_samp=cs, win_bounds=wb)
            _, sb, _ = b1.infer_frame_s3a(
                exb["V_mr"][0], exb["P_raw_db"][0], exb["TBCR_db"][0], exb["f_peak_h1"], cb1,
                h1_is_peak=exb["h1_is_peak"], mod_band_db=exb["mod_band_db"],
            )
            exs = bs3.extract(wav, centers_samp=cs, win_bounds=wb)
            _, s1c, _ = s3a.infer_frame_g02s3a(
                exs["V_mr"][0], exs["P_raw_db"][0], exs["TBCR_db"][0], exs["f_peak_h1"], cs3,
                h1_is_peak=exs["h1_is_peak"], mod_band_db=exs["mod_band_db"],
                cfg=s3a.DEFAULT_CFG, n_frames=1, t_span=0.0,
            )
            _, sf3, _ = g03_s1.infer_frame_g03s1(
                exs["V_mr"][0], exs["P_raw_db"][0], exs["TBCR_db"][0], exs["f_peak_h1"], cs3,
                cfg=f3_frame_cfg, h1_is_peak=exs["h1_is_peak"], mod_band_db=exs["mod_band_db"],
                n_frames=1, t_span=0.0, parents=s1_par, return_meta=False,
            )
            act_b1.append(sb > 0.0)
            act_c1.append(s1c > 0.0)
            act_f3.append(sf3 > 0.0)
        for out_m, acts in ((mr_b1, act_b1), (mr_c1, act_c1), (mr_f3, act_f3)):
            ok = np.zeros(88, dtype=bool)
            for j in range(len(acts) - 1):
                ok |= (acts[j] & acts[j + 1])
            out_m[ci] = ok.astype(np.float64)
    return mr_b1, mr_c1, mr_f3


def _worker_fn(
    wid: int,
    obs_path_str: str,
    items: List[Dict[str, Any]],
    run_passes: List[str],
    run_minrun: bool,
    out_q: Any,
) -> None:
    install_audit_guard(f"G04_DEV_W{wid}")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    t_init = time.perf_counter()
    obs = load_mod("g03_s2_obs_g04w", Path(obs_path_str))
    par = obs.load_parents(verify_sha=True)
    b1 = par["b1"]
    s1b = par["s1b"]
    s2b = par["s2b"]
    s3a = par["s3a"]
    s3b = par["s3b"]
    g03_s1 = par["g03_s1"]
    s1_par = {"b1": b1, "s3a": s3a}

    f3_frame_cfg = obs.make_f3_frame_cfg(g03_s1, max_poly=8)
    s3b_win_cfg = obs.make_winner_s3b_cfg(s3b, use_s3a_c1=False, max_poly=8)
    cfg_b2 = obs.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8)
    cfg_na = obs.G03S2Config(frame_mode="s3a_no_async", use_s2_d=False, max_poly=8)
    cfg_fr = obs.G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)
    assert f3_frame_cfg.use_a and f3_frame_cfg.use_b and f3_frame_cfg.use_c and f3_frame_cfg.use_c_fix1 and f3_frame_cfg.use_c_fix2
    assert (not f3_frame_cfg.use_c_hik) and (not f3_frame_cfg.use_d_og) and (not f3_frame_cfg.use_d) and (not f3_frame_cfg.use_c1)
    assert (not s3b_win_cfg.use_s3b2_lockout) and s3b_win_cfg.f1_variant == "D15" and int(s3b_win_cfg.max_poly) == 8

    bank48_b1 = b1.MultiResParsevalBankS3(sr=48000)
    cal48_b1 = b1.calibrate_s3_zero_shot(bank48_b1)
    bank441_b1 = b1.MultiResParsevalBankS3(sr=44100)
    cal441_b1 = b1.calibrate_s3_zero_shot(bank441_b1)
    cals = obs.build_calibrations(par)
    N_B = int(b1.N_B)
    init_s = round(time.perf_counter() - t_init, 2)

    out_rows: List[Tuple[str, Dict[str, Any]]] = []
    for idx, it in enumerate(items):
        key = str(it["key"])
        ap = Path(it["audio_abs"])
        sr = int(it["sr"])
        scale = float(it["scale"])
        if ap.suffix.lower() == ".npy":
            wav = np.load(ap, allow_pickle=False).astype(np.float64, copy=False) * scale
        else:
            w_raw, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
            assert int(sr_in) == sr
            wav = (np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]) * scale
        bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
        bs3, cs3 = (cals["bank48"], cals["cal48"]) if sr == 48000 else (cals["bank441"], cals["cal441"])

        rec: Dict[str, Any] = {"events": {}, "diag": {}, "wall_s": {}, "f1_inv_delta": 0.0}
        want_ild = bool(it["suite"] in ("G04_TB", "G03_TB", "G02_TB", "G01_TB", "G04_TA", "G03_TA"))

        if "b1" in run_passes:
            t0 = time.perf_counter()
            ev_b1, _ = b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
            rec["events"]["b1"] = _strip_events(ev_b1)
            rec["wall_s"]["b1"] = round(time.perf_counter() - t0, 2)

        need_fe = any(p in run_passes for p in ("b2_c1v2", "b2_no_async", "f3_frame"))
        if need_fe:
            fe = s1b.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
            fe10 = s3b.extract_10ms_stereo_front_end(bs3, wav, b1._bloch6_from_z, N_B, hop_s=0.010)
            if "b2_c1v2" in run_passes:
                t0 = time.perf_counter()
                ev_b2, _, dg_b2 = obs.run_g03s2_track(wav, bs3, cs3, cfg_b2, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
                cl_b2, inv_b2 = obs.cluster_events_s2b(wav, ev_b2, bs3, cs3, par, fe=fe, variants=("D15",))
                rec["events"]["b2_c1v2_d15"] = _strip_events(cl_b2["D15"])
                rec["diag"]["b2_c1v2"] = dg_b2
                rec["wall_s"]["b2_c1v2"] = round(time.perf_counter() - t0, 2)
                rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv_b2))

            if "b2_no_async" in run_passes:
                t0 = time.perf_counter()
                ev_na, _, dg_na = obs.run_g03s2_track(wav, bs3, cs3, cfg_na, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
                cl_na, inv_na = obs.cluster_events_s2b(wav, ev_na, bs3, cs3, par, fe=fe, variants=("D15",))
                rec["events"]["b2_c1v2_no_async_d15"] = _strip_events(cl_na["D15"])
                rec["diag"]["b2_no_async"] = dg_na
                rec["wall_s"]["b2_no_async"] = round(time.perf_counter() - t0, 2)
                rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv_na))

            if "f3_frame" in run_passes:
                t0 = time.perf_counter()
                ev_fr, _, dg_fr = obs.run_g03s2_track(wav, bs3, cs3, cfg_fr, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
                v_fr = ("D15", "ild_blend") if want_ild else ("D15",)
                cl_fr, inv_fr = obs.cluster_events_s2b(wav, ev_fr, bs3, cs3, par, fe=fe, variants=v_fr)
                rec["events"]["g3s2_f3_frame_d15"] = _strip_events(cl_fr["D15"])
                if want_ild:
                    rec["events"]["g3s2_f3_frame_ild"] = _strip_events(cl_fr["ild_blend"])
                rec["diag"]["f3_frame"] = dg_fr
                rec["wall_s"]["f3_frame"] = round(time.perf_counter() - t0, 2)
                rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv_fr))
            del fe, fe10

        clusters = it.get("clusters")
        if clusters is not None:
            t0 = time.perf_counter()
            frs_b1 = _extract_oracle_frames(wav, sr, clusters, bb1)
            frs_s3 = _extract_oracle_frames(wav, sr, clusters, bs3)
            sc_b1 = np.zeros((len(clusters), 88), dtype=np.float32)
            sc_c1 = np.zeros((len(clusters), 88), dtype=np.float32)
            sc_f3 = np.zeros((len(clusters), 88), dtype=np.float32)
            for ci in range(len(clusters)):
                fb = frs_b1[ci]
                _, sb, _ = b1.infer_frame_s3a(
                    fb["v6"], fb["p_raw_db"], fb["tbcr_db"], fb["f_peak_h1"], cb1,
                    h1_is_peak=fb["h1_is_peak"], mod_band_db=fb["mod_band_db"],
                )
                sc_b1[ci] = sb.astype(np.float32)
                fs = frs_s3[ci]
                _, s1c, _ = s3a.infer_frame_g02s3a(
                    fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cs3,
                    h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                    cfg=s3a.DEFAULT_CFG, n_frames=fs["n_frames"], t_span=fs["t_span"],
                )
                sc_c1[ci] = s1c.astype(np.float32)
                _, sf3, _ = g03_s1.infer_frame_g03s1(
                    fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cs3,
                    cfg=f3_frame_cfg, h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                    n_frames=fs["n_frames"], t_span=fs["t_span"], parents=s1_par, return_meta=False,
                )
                sc_f3[ci] = sf3.astype(np.float32)
            rec["sc_b1"] = sc_b1
            rec["sc_c1"] = sc_c1
            rec["sc_f3"] = sc_f3
            if run_minrun and it.get("want_minrun"):
                mb1, mc1, mf3 = _eval_minrun_oracle_mats(
                    wav, sr, clusters, bb1, cb1, bs3, cs3, b1, s3a, g03_s1, f3_frame_cfg, s1_par
                )
                rec["mr_b1"] = mb1.astype(np.float32)
                rec["mr_c1"] = mc1.astype(np.float32)
                rec["mr_f3"] = mf3.astype(np.float32)
            rec["wall_s"]["oracle"] = round(time.perf_counter() - t0, 2)

        assert rec["f1_inv_delta"] == 0.0, f"F1 invariance violation on {key}: {rec['f1_inv_delta']}"
        del wav
        out_rows.append((key, rec))
        if it["suite"] in ("G04_TB", "G03_TB", "G02_TB", "G01_TB"):
            print(f"  [W{wid:02d}] {idx+1}/{len(items)} {key} wall={rec['wall_s']}", flush=True)

    out_q.put(("DONE", wid, init_s, out_rows))


def _build_catalog(br: Path, root: Path, helpers: Any, include_shield: bool, include_sweep: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Path]]:
    items: List[Dict[str, Any]] = []
    meta_store: Dict[str, Any] = {}
    manifest_paths: Dict[str, Path] = {}

    # 1. G04 Tier B dev (8)
    g4b_dir = br / "benchmarks" / "G04" / "tier_b_dev"
    g4b_mp = g4b_dir / "manifest.json"
    manifest_paths["g04_tb_dev_manifest"] = g4b_mp
    mb4 = json.loads(g4b_mp.read_text(encoding="utf-8"))
    assert mb4.get("split") == "dev", "G04 TB manifest must be dev!"
    for hdr in mb4["arrangements"]:
        slug = str(hdr["slug"])
        aid = str(hdr["arrangement_id"])
        am = json.loads((g4b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        gt = list(am["notes"])
        cl = _clusters_from_notes(gt, 0.015)
        key = f"G04_TB::{aid}"
        items.append({
            "key": key, "suite": "G04_TB", "eid": aid, "sr": int(am["native_sr"]),
            "dur_s": float(am["duration_s"]), "scale": FS_WAV,
            "audio_abs": str((g4b_dir / am["audio_relpath"]).resolve()),
            "is_long": True, "clusters": cl, "want_minrun": True,
        })
        meta_store[key] = {"gt": gt, "am": am, "clusters": cl}

    # 2. G04 Tier A dev (56)
    g4a_dir = br / "benchmarks" / "G04" / "tier_a_dev"
    g4a_mp = g4a_dir / "manifest.json"
    manifest_paths["g04_ta_dev_manifest"] = g4a_mp
    ma4 = json.loads(g4a_mp.read_text(encoding="utf-8"))
    assert ma4.get("split") == "dev", "G04 TA manifest must be dev!"
    for rec in ma4["records"]:
        eid = str(rec["excerpt_id"])
        gt = list(rec["notes"])
        cl = _clusters_from_notes(gt, 0.008)
        key = f"G04_TA::{eid}"
        items.append({
            "key": key, "suite": "G04_TA", "eid": eid, "sr": int(rec.get("sample_rate", 48000)),
            "dur_s": float(rec["duration_s"]), "scale": 1.0,
            "audio_abs": str((g4a_dir / rec["audio_relpath"]).resolve()),
            "is_long": False, "clusters": cl, "want_minrun": False,
        })
        meta_store[key] = {"gt": gt, "rec": rec, "rest": list(rec.get("rest_windows_s", [])), "clusters": cl}

    # 3. G04 dev reverb sweep (72)
    if include_sweep:
        sw_dir = br / "benchmarks" / "G04" / "tier_a_dev_reverb_sweep"
        sw_mp = sw_dir / "manifest.json"
        manifest_paths["g04_sweep_manifest"] = sw_mp
        msw = json.loads(sw_mp.read_text(encoding="utf-8"))
        for rec in msw["records"]:
            eid = str(rec["excerpt_id"])
            key = f"G04_SW::{eid}"
            items.append({
                "key": key, "suite": "G04_SW", "eid": eid, "sr": int(rec.get("sample_rate", 48000)),
                "dur_s": float(rec["duration_s"]), "scale": 1.0,
                "audio_abs": str((sw_dir / rec["audio_relpath"]).resolve()),
                "is_long": False, "clusters": None, "want_minrun": False,
            })
            meta_store[key] = {"gt": list(rec["notes"]), "rec": rec, "rest": list(rec.get("rest_windows_s", []))}

    if include_shield:
        # G03 TB (12) + TA (44)
        g3b_dir = br / "benchmarks" / "G03" / "tier_b_dev"
        mb3 = json.loads((g3b_dir / "manifest.json").read_text(encoding="utf-8"))
        for hdr in mb3["arrangements"]:
            slug = str(hdr["slug"])
            aid = str(hdr["arrangement_id"])
            am = json.loads((g3b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
            key = f"G03_TB::{aid}"
            items.append({
                "key": key, "suite": "G03_TB", "eid": aid, "sr": int(am["native_sr"]),
                "dur_s": float(am["duration_s"]), "scale": FS_WAV,
                "audio_abs": str((g3b_dir / am["audio_relpath"]).resolve()),
                "is_long": True, "clusters": None, "want_minrun": False,
            })
            meta_store[key] = {"gt": list(am["notes"]), "am": am}

        g3a_dir = br / "benchmarks" / "G03" / "tier_a_dev"
        ma3 = json.loads((g3a_dir / "manifest.json").read_text(encoding="utf-8"))
        for rec in ma3["records"]:
            eid = str(rec["excerpt_id"])
            key = f"G03_TA::{eid}"
            items.append({
                "key": key, "suite": "G03_TA", "eid": eid, "sr": 48000,
                "dur_s": float(rec["duration_s"]), "scale": 1.0,
                "audio_abs": str((g3a_dir / rec["audio_relpath"]).resolve()),
                "is_long": False, "clusters": None, "want_minrun": False,
            })
            meta_store[key] = {"gt": list(rec["notes"]), "rec": rec, "rest": list(rec.get("rest_windows_s", []))}

        # G02 TB (6) + TA (36)
        g2b_dir = br / "benchmarks" / "G02" / "tier_b_dev"
        mb2 = json.loads((g2b_dir / "manifest.json").read_text(encoding="utf-8"))
        for hdr in mb2["arrangements"]:
            slug = str(hdr["slug"])
            am = json.loads((g2b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
            key = f"G02_TB::{slug}"
            items.append({
                "key": key, "suite": "G02_TB", "eid": slug, "sr": 44100,
                "dur_s": float(am["duration_s"]), "scale": FS_WAV,
                "audio_abs": str((g2b_dir / am["audio_relpath"]).resolve()),
                "is_long": True, "clusters": None, "want_minrun": False,
            })
            meta_store[key] = {"gt": list(am["notes"]), "am": am}

        g2a_dir = br / "benchmarks" / "G02" / "tier_a_dev"
        ma2 = json.loads((g2a_dir / "manifest.json").read_text(encoding="utf-8"))
        for rec in ma2["records"]:
            eid = str(rec["excerpt_id"])
            key = f"G02_TA::{eid}"
            items.append({
                "key": key, "suite": "G02_TA", "eid": eid, "sr": 48000,
                "dur_s": float(rec["duration_s"]), "scale": 1.0,
                "audio_abs": str((g2a_dir / rec["audio_relpath"]).resolve()),
                "is_long": False, "clusters": None, "want_minrun": False,
            })
            meta_store[key] = {"gt": list(rec["notes"]), "rec": rec, "rest": list(rec.get("rest_windows_s", []))}

        # G01 TA shield (50) + TB (4)
        g1a_dir = br / "benchmarks" / "G01" / "dev"
        ma1 = json.loads((g1a_dir / "manifest.json").read_text(encoding="utf-8"))
        for r in ma1["records"]:
            if r["tier"] not in G01_SHIELD_TIERS:
                continue
            eid = str(r["excerpt_id"])
            gt = list(r["notes"])
            is_sync = (
                int(r["num_frames"]) == 84000
                and r["tier"] in G01_SYNC_TIERS
                and len({round(float(n["onset_s"]), 3) for n in gt}) == 1
            )
            key = f"G01_TA::{eid}"
            items.append({
                "key": key, "suite": "G01_TA", "eid": eid, "sr": 48000,
                "dur_s": float(r["num_frames"]) / 48000.0, "scale": 1.0,
                "audio_abs": str((g1a_dir / r["audio_path"]).resolve()),
                "is_long": False, "clusters": None, "want_minrun": False,
            })
            meta_store[key] = {"gt": gt, "rec": r, "is_sync": is_sync}

        g1b_dir = root / "agent-sound-search" / "gt_benchmark" / "arrangements"
        for slug in G01_TIER_B_SLUGS:
            gdir = g1b_dir / slug
            pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
            info = sf.info(str(gdir / "mix.wav"))
            gt = []
            for tn, ti in pg["tracks"].items():
                gt.extend(helpers.parse_midi_notes(gdir / ti["midi"], tn))
            gt.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
            key = f"G01_TB::{slug}"
            items.append({
                "key": key, "suite": "G01_TB", "eid": slug, "sr": 44100,
                "dur_s": float(info.duration), "scale": FS_WAV,
                "audio_abs": str((gdir / "mix.wav").resolve()),
                "is_long": True, "clusters": None, "want_minrun": False,
            })
            meta_store[key] = {"gt": gt, "slug": slug, "n_tracks": len(pg["tracks"])}

    return items, meta_store, manifest_paths


def _agg_tb_slice_g04(rows: Sequence[Dict[str, Any]], ora_map: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}

    def _m(k: str) -> Optional[float]:
        vs = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.mean(vs)), 4) if vs else None

    def _med(k: str) -> Optional[float]:
        vs = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.median(vs)), 4) if vs else None

    tot_gt = int(sum(r["n_gt"] for r in rows))
    tot_pred = int(sum(r["n_pred"] for r in rows))
    tot_tp = int(sum(r.get("m50_snd_tp", 0) for r in rows))
    m50s_vals = [float(r["m50_snd"]) for r in rows]
    loo = [float(np.mean(m50s_vals[:i] + m50s_vals[i + 1:])) for i in range(len(m50s_vals))] if len(m50s_vals) >= 2 else m50s_vals
    out: Dict[str, Any] = {
        "n": len(rows),
        "total_gt": tot_gt,
        "total_pred": tot_pred,
        "total_tp_snd": tot_tp,
        "micro_p_snd": round(tot_tp / max(tot_pred, 1), 4),
        "micro_r_snd": round(tot_tp / max(tot_gt, 1), 4),
        "density_micro": round(tot_pred / max(tot_gt, 1), 4),
        "density_macro": round(float(np.mean([r["density"] for r in rows])), 4),
        "dens_min": round(float(min(r["density"] for r in rows)), 3),
        "dens_max": round(float(max(r["density"] for r in rows)), 3),
        "m50_raw": _m("m50_raw"),
        "m50_snd": _m("m50_snd"),
        "m50_snd_med": _med("m50_snd"),
        "m50_snd_loo_min": round(min(loo), 4) if loo else None,
        "m50_snd_loo_max": round(max(loo), 4) if loo else None,
        "m50_snd_p": _m("m50_snd_p"),
        "m50_snd_r": _m("m50_snd_r"),
        "m50_snd_dbl": _m("m50_snd_dbl"),
        "m50_oct_sec": _m("m50_oct_sec"),
        "r50_faithful_trk": _m("r50_faithful_trk"),
        "m100_snd": _m("m100_snd"),
        "off50_snd": _m("off50_snd"),
        "fr100_snd": _m("fr100_snd"),
        "track_f1_raw": _m("track_f1_raw"),
        "track_f1_snd": _m("track_f1_snd"),
        "track_f1_snd_med": _med("track_f1_snd"),
        "id_switches_snd": int(sum(r["id_switches_snd"] for r in rows)),
        "ari_snd": _m("ari_snd"),
        "exact_k": f"{sum(int(r['exact_k']) for r in rows)}/{len(rows)}",
        "mean_k_hat": round(float(np.mean([r["k_hat"] for r in rows])), 2),
        "mean_k_gt": round(float(np.mean([r["k_gt"] for r in rows])), 2),
        "lag50_abs_med_ms": _med("lag50_abs_med_ms"),
        "lag50_signed_med_ms": _med("lag50_signed_med_ms"),
        "lag100_abs_med_ms": _med("lag100_abs_med_ms"),
    }
    if ora_map:
        os_vals = [ora_map[r["arrangement_id"]]["snd"]["f1"] for r in rows if r["arrangement_id"] in ora_map]
        od_vals = [ora_map[r["arrangement_id"]]["snd_dbl"]["f1"] for r in rows if r["arrangement_id"] in ora_map]
        if os_vals and np.mean(os_vals) > 0:
            ratios_s = [r["m50_snd"] / ora_map[r["arrangement_id"]]["snd"]["f1"] for r in rows if ora_map.get(r["arrangement_id"], {}).get("snd", {}).get("f1", 0) > 0]
            out["cap_own_ora_snd_rom"] = round(float(out["m50_snd"]) / float(np.mean(os_vals)), 4)
            out["cap_own_ora_snd_mor"] = round(float(np.mean(ratios_s)), 4) if ratios_s else 0.0
        if od_vals and np.mean(od_vals) > 0:
            ratios_d = [r["m50_snd_dbl"] / ora_map[r["arrangement_id"]]["snd_dbl"]["f1"] for r in rows if ora_map.get(r["arrangement_id"], {}).get("snd_dbl", {}).get("f1", 0) > 0]
            out["cap_own_ora_snd_dbl_rom"] = round(float(out["m50_snd_dbl"]) / float(np.mean(od_vals)), 4)
            out["cap_own_ora_snd_dbl_mor"] = round(float(np.mean(ratios_d)), 4) if ratios_d else 0.0
    return out


def _agg_ora_slice(rows: Sequence[Dict[str, Any]], binary_only: bool = False) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out: Dict[str, Any] = {"n": len(rows)}
    for m in ("raw", "snd", "snd_dbl", "oct"):
        out[f"{m}_f1"] = round(float(np.mean([r[m]["f1"] for r in rows])), 4)
        out[f"{m}_p"] = round(float(np.mean([r[m]["prec"] for r in rows])), 4)
        out[f"{m}_r"] = round(float(np.mean([r[m]["rec"] for r in rows])), 4)
        if (not binary_only) and m != "oct":
            out[f"{m}_auroc"] = round(float(np.mean([r[m]["auroc"] for r in rows])), 4)
            out[f"{m}_prauc"] = round(float(np.mean([r[m]["pr_auc"] for r in rows])), 4)
    fvs = [r["faithful_trk_rec"] for r in rows if r.get("faithful_trk_rec") is not None]
    out["faithful_trk_rec"] = round(float(np.mean(fvs)), 4) if fvs else None
    return out


def _build_tb_slices(rows: Sequence[Dict[str, Any]], ora_map: Optional[Dict[str, Dict[str, Any]]] = None, all_key: str = "all_8") -> Dict[str, Any]:
    return {
        all_key: _agg_tb_slice_g04(rows, ora_map),
        "native_s0": _agg_tb_slice_g04([r for r in rows if r["is_native_s0"]], ora_map),
        "varispeed_s_ne0": _agg_tb_slice_g04([r for r in rows if not r["is_native_s0"]], ora_map),
        "vs_neg": _agg_tb_slice_g04([r for r in rows if int(r["shift_semis"]) < 0], ora_map),
        "vs_pos": _agg_tb_slice_g04([r for r in rows if int(r["shift_semis"]) > 0], ora_map),
        "faithful_mixes": _agg_tb_slice_g04([r for r in rows if r["is_faithful_mix"]], ora_map),
        "tight_pan": _agg_tb_slice_g04([r for r in rows if r["is_tight_pan"]], ora_map),
        "tight_pan_nat": _agg_tb_slice_g04([r for r in rows if r["is_tight_pan"] and r["is_native_s0"]], ora_map),
        "tight_pan_vs": _agg_tb_slice_g04([r for r in rows if r["is_tight_pan"] and not r["is_native_s0"]], ora_map),
        "short_med_rel_T": _agg_tb_slice_g04([r for r in rows if r.get("is_short_med_release") is True], ora_map),
        "short_med_rel_F": _agg_tb_slice_g04([r for r in rows if r.get("is_short_med_release") is False], ora_map),
        "crisp_rel80_T": _agg_tb_slice_g04([r for r in rows if r.get("is_crisp_release") is True], ora_map),
        "crisp_rel80_F": _agg_tb_slice_g04([r for r in rows if r.get("is_crisp_release") is False], ora_map),
        "crisp_atk_T": _agg_tb_slice_g04([r for r in rows if r.get("is_crisp_attack") is True], ora_map),
        "crisp_atk_F": _agg_tb_slice_g04([r for r in rows if r.get("is_crisp_attack") is False], ora_map),
        "nat_x_short_T": _agg_tb_slice_g04([r for r in rows if r["is_native_s0"] and r.get("is_short_med_release") is True], ora_map),
        "nat_x_short_F": _agg_tb_slice_g04([r for r in rows if r["is_native_s0"] and r.get("is_short_med_release") is False], ora_map),
        "vs_x_short_T": _agg_tb_slice_g04([r for r in rows if (not r["is_native_s0"]) and r.get("is_short_med_release") is True], ora_map),
        "vs_x_short_F": _agg_tb_slice_g04([r for r in rows if (not r["is_native_s0"]) and r.get("is_short_med_release") is False], ora_map),
        "2trk": _agg_tb_slice_g04([r for r in rows if r["n_tracks"] == 2], ora_map),
        "3trk": _agg_tb_slice_g04([r for r in rows if r["n_tracks"] == 3], ora_map),
        "4trk": _agg_tb_slice_g04([r for r in rows if r["n_tracks"] == 4], ora_map),
    }


def _score_tb_item(
    eid: str,
    am: Dict[str, Any],
    gt: Sequence[Dict[str, Any]],
    ev: Sequence[Dict[str, Any]],
    g100: np.ndarray,
    ev_g03: Any,
    ev_g02: Any,
    ev_s2: Any,
    b1_m: Any,
) -> Tuple[Dict[str, Any], Dict[str, Tuple[int, int]]]:
    dur = float(am["duration_s"])
    gt_snd = _notes_variant_g04(gt, "snd")
    gt_dbl = _notes_variant_g04(gt, "snd_dbl")
    gt_f = _notes_variant_g04(gt, "faithful_only")
    m50_r = ev_g02.match_mirex_events(gt, ev, 0.050, False)
    m50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, False)
    m50_d = ev_g02.match_mirex_events(gt_dbl, ev, 0.050, False)
    m50_o = ev_g03._match_oct_folded(gt, ev, 0.050)
    m100_s = ev_g02.match_mirex_events(gt_snd, ev, 0.100, False)
    off50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, True)
    fr_s = b1_m._score_frame_grid_100ms(g100, gt_snd, hop_s=0.10)
    det_r = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
    det_s = ev_s2.score_track_detailed(gt_snd, ev, tol_s=0.060)
    r50_f = round(float(ev_g02.match_mirex_events(gt_f, ev, 0.050, False)["rec"]), 4) if gt_f else None
    lags50, sc_cnt = _match_lags_and_sc(gt, ev, 0.050)
    lags100, _ = _match_lags_and_sc(gt, ev, 0.100)
    row = {
        "arrangement_id": eid,
        "archetype": am["archetype"],
        "shift_semis": int(am["shift_semis"]),
        "bpm": am["bpm"],
        "duration_s": dur,
        "n_tracks": int(am["n_tracks"]),
        "is_faithful_mix": bool(am["n_faithful_tracks"] == am["n_tracks"]),
        "is_native_s0": bool(am["is_native_s0"]),
        "is_tight_pan": bool(am["is_tight_pan"]),
        "is_crisp_attack": bool(am["is_crisp_attack"]),
        "is_crisp_release": bool(am["is_crisp_release"]),
        "is_short_med_release": am.get("is_short_med_release"),
        "median_release_lag_ms": am.get("median_release_lag_ms"),
        "n_gt": len(gt),
        "n_pred": len(ev),
        "density": round(len(ev) / max(len(gt), 1), 3),
        "m50_raw": round(float(m50_r["f1"]), 4),
        "m50_snd": round(float(m50_s["f1"]), 4),
        "m50_snd_tp": int(m50_s["tp"]),
        "m50_snd_p": round(float(m50_s["prec"]), 4),
        "m50_snd_r": round(float(m50_s["rec"]), 4),
        "m50_snd_dbl": round(float(m50_d["f1"]), 4),
        "m50_oct_sec": m50_o["f1"],
        "r50_faithful_trk": r50_f,
        "m100_snd": round(float(m100_s["f1"]), 4),
        "off50_snd": round(float(off50_s["f1"]), 4),
        "fr100_snd": round(float(fr_s.get("frame_f1", 0.0)), 4),
        "track_f1_raw": det_r["track_f1"],
        "track_f1_snd": det_s["track_f1"],
        "id_switches_snd": det_s["id_switches"],
        "ari_snd": det_s["ari"],
        "k_gt": det_s["k_gt"],
        "k_hat": det_s["k_hat"],
        "exact_k": det_s["exact_k"],
        "lag50_abs_med_ms": round(float(np.median(np.abs(lags50))), 2) if lags50 else None,
        "lag50_signed_med_ms": round(float(np.median(lags50)), 2) if lags50 else None,
        "lag100_abs_med_ms": round(float(np.median(np.abs(lags100))), 2) if lags100 else None,
    }
    return row, sc_cnt


def _count_rest(g100: np.ndarray, rest_windows: Sequence[Sequence[float]]) -> Tuple[int, int]:
    rfp = rtot = 0
    for t0r, t1r in rest_windows:
        f0 = int(math.ceil(float(t0r) / 0.10))
        f1i = min(len(g100), int(math.floor(float(t1r) / 0.10)))
        if f1i > f0:
            rtot += (f1i - f0)
            rfp += int(np.sum(np.any(g100[f0:f1i] > 0.0, axis=1)))
    return rfp, rtot


def _summarize_rest_decoupled(ta_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ded_fp = ded_tot = 0
    mix_raw_fp = mix_raw_tot = 0
    mix_groups: Dict[str, List[Tuple[int, int]]] = {}
    per_item: Dict[str, Dict[str, Any]] = {}
    for r in ta_rows:
        if r["rest_tot"] <= 0:
            continue
        eid = r["excerpt_id"]
        rc = str(r.get("rest_class") or ("dedicated_trap" if eid in DEDICATED_REST_IDS else "mixed_reverb"))
        tg = str(r.get("rest_twin_group") or eid)
        per_item[eid] = {"rest_class": rc, "twin_group": tg, "fp": r["rest_fp"], "tot": r["rest_tot"]}
        if rc == "dedicated_trap":
            ded_fp += r["rest_fp"]
            ded_tot += r["rest_tot"]
        else:
            mix_raw_fp += r["rest_fp"]
            mix_raw_tot += r["rest_tot"]
            mix_groups.setdefault(tg, []).append((r["rest_fp"], r["rest_tot"]))
    mix_dedup_fp = mix_dedup_tot = 0
    for tg, vals in mix_groups.items():
        mix_dedup_fp += max(v[0] for v in vals)
        mix_dedup_tot += max(v[1] for v in vals)
    return {
        "total_raw_fp": ded_fp + mix_raw_fp,
        "total_raw_tot": ded_tot + mix_raw_tot,
        "dedicated_trap_fp": ded_fp,
        "dedicated_trap_tot": ded_tot,
        "mixed_reverb_raw_fp": mix_raw_fp,
        "mixed_reverb_raw_tot": mix_raw_tot,
        "mixed_reverb_dedup_fp": mix_dedup_fp,
        "mixed_reverb_dedup_tot": mix_dedup_tot,
        "n_mixed_groups": len(mix_groups),
        "per_item": per_item,
    }


def _score_arm(
    arm_id: str,
    raw_res: Dict[str, Dict[str, Any]],
    items: Sequence[Dict[str, Any]],
    meta_store: Dict[str, Any],
    ora_tb_map: Optional[Dict[str, Dict[str, Any]]],
    cls_map: Dict[Tuple[str, int], str],
    obs: Any,
    ev_g03: Any,
    ev_g02_s3b: Any,
    ev_g02: Any,
    ev_s2: Any,
    b1_m: Any,
    s3b_m: Any,
    helpers: Any,
) -> Dict[str, Any]:
    g4_ta_rows: List[Dict[str, Any]] = []
    g4_tb_rows: List[Dict[str, Any]] = []
    g4_sw_rows: List[Dict[str, Any]] = []
    g4_sc_tot: Dict[str, List[int]] = {}
    g3_ta_rows: List[Dict[str, Any]] = []
    g3_tb_rows: List[Dict[str, Any]] = []
    g2_ta_rows: List[Dict[str, Any]] = []
    g2_tb_rows: List[Dict[str, Any]] = []
    g1_ta_rows: List[Dict[str, Any]] = []
    g1_tb_rows: List[Dict[str, Any]] = []

    is_ild = arm_id.endswith("_ild")
    events_to_grid100 = obs.events_to_grid100
    tot_ov = tot_nonpos = tot_short = 0

    for it in items:
        key = it["key"]
        suite = it["suite"]
        eid = it["eid"]
        dur = float(it["dur_s"])
        if arm_id not in raw_res[key]["events"]:
            continue
        ev = raw_res[key]["events"][arm_id]
        ov, np_d, sh_d = _same_pitch_overlaps_and_dur(ev)
        tot_ov += ov
        tot_nonpos += np_d
        tot_short += sh_d
        g100 = events_to_grid100(ev, dur)
        gt = meta_store[key]["gt"]

        if suite == "G04_TB":
            row, sc_cnt = _score_tb_item(eid, meta_store[key]["am"], gt, ev, g100, ev_g03, ev_g02, ev_s2, b1_m)
            g4_tb_rows.append(row)
            for sc, (tp, tot) in sc_cnt.items():
                box = g4_sc_tot.setdefault(sc, [0, 0])
                box[0] += tp
                box[1] += tot

        elif suite == "G04_TA":
            rec = meta_store[key]["rec"]
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            rfp, rtot = _count_rest(g100, meta_store[key]["rest"])
            extra: Dict[str, Any] = {}
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async"):
                extra.update(ev_g03._octave_hallucinations(gt, ev))
            elif eid == "R0_06_trap_clack_and_tremolo":
                extra["clack_ev"] = int(sum(1 for e in ev if e["onset_s"] < 1.0))
                extra["trem_ev"] = int(sum(1 for e in ev if e["onset_s"] >= 1.0))
            elif eid == "M1_08_ctrl_2trk_mod_bed_only":
                extra["fp_ev"] = int(m50["fp"])
            elif eid == "M7_06_ctrl_staccato_restrike_no_merge":
                gt_p = sorted({int(n["pitch_midi"]) for n in gt})
                extra["same_pitch_ev"] = int(sum(1 for e in ev if int(e["pitch_midi"]) in gt_p))
                extra["non_merge_ge5"] = bool(extra["same_pitch_ev"] >= 5)
            elif eid == "M7_10_ctrl_perc_bleed_sparse":
                extra["fp_ev"] = int(m50["fp"])
            g4_ta_rows.append({
                "excerpt_id": eid,
                "tier": rec["tier"],
                "is_control": bool(rec.get("is_control", False)),
                "rest_class": rec.get("rest_class"),
                "rest_twin_group": rec.get("rest_twin_group"),
                "n_gt": len(gt),
                "n_pred": len(ev),
                "m50": round(float(m50["f1"]), 4),
                "off50": round(float(off50["f1"]), 4),
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"],
                "k_gt": det["k_gt"],
                "k_hat": det["k_hat"],
                "id_switches": det["id_switches"],
                "rest_fp": rfp,
                "rest_tot": rtot,
                "extra": extra,
            })

        elif suite == "G04_SW" and not is_ild:
            rec = meta_store[key]["rec"]
            rfp, rtot = _count_rest(g100, meta_store[key]["rest"])
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            g4_sw_rows.append({
                "excerpt_id": eid,
                "template": str(rec["template"]),
                "shift_semis": int(rec["shift_semis"]),
                "wet_db": float(rec["wet_db"]),
                "rest_fp": rfp,
                "rest_tot": rtot,
                "m50": round(float(m50["f1"]), 4),
                "n_pred": len(ev),
            })

        elif suite == "G03_TB":
            row, _ = _score_tb_item(eid, meta_store[key]["am"], gt, ev, g100, ev_g03, ev_g02, ev_s2, b1_m)
            g3_tb_rows.append(row)

        elif suite == "G03_TA":
            rec = meta_store[key]["rec"]
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            rfp, rtot = _count_rest(g100, meta_store[key]["rest"])
            g3_ta_rows.append({
                "excerpt_id": eid, "tier": rec["tier"], "m50": round(float(m50["f1"]), 4),
                "rest_fp": rfp, "rest_tot": rtot,
            })

        elif suite == "G02_TB":
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            snd_50 = ev_g02_s3b._match_snd_event_f1(gt, ev, cls_map, eid, "snd", 0.050, False)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            g2_tb_rows.append({
                "slug": eid, "n_gt": len(gt), "n_pred": len(ev),
                "m50_raw": round(float(m50["f1"]), 4), "m50_snd": snd_50["f1"],
                "off50_raw": round(float(off50["f1"]), 4), "fr100_raw": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "id_switches": det["id_switches"],
            })

        elif suite == "G02_TA" and not is_ild:
            rec = meta_store[key]["rec"]
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            rfp, rtot = _count_rest(g100, meta_store[key]["rest"])
            g2_ta_rows.append({"excerpt_id": eid, "tier": rec["tier"], "m50": round(float(m50["f1"]), 4), "rest_fp": rfp, "rest_tot": rtot})

        elif suite == "G01_TA" and not is_ild:
            r = meta_store[key]["rec"]
            is_sync = bool(meta_store[key]["is_sync"])
            m50 = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=False)
            rfp = rtot = 0
            if eid.endswith("_rest"):
                sl = g100[14:]
                rtot = int(len(sl))
                rfp = int(np.sum(np.any(sl > 0.0, axis=1)))
            sync_exact = (len(ev) == len(gt) and sorted({e["pitch_midi"] for e in ev}) == sorted({int(n["pitch_midi"]) for n in gt})) if is_sync else None
            g1_ta_rows.append({"excerpt_id": eid, "tier": r["tier"], "is_sync": is_sync, "is_control": bool(r["is_control"]), "m50": round(float(m50["f1"]), 4), "sync_exact": sync_exact, "rest_fp": rfp, "rest_tot": rtot})

        elif suite == "G01_TB":
            m50 = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=False)
            off50 = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=True)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            g1_tb_rows.append({"slug": eid, "n_gt": len(gt), "n_pred": len(ev), "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4), "fr100": round(float(fr.get("frame_f1", 0.0)), 4), "track_f1": det["track_f1"], "id_switches": det["id_switches"]})

    # G04 TB slices
    g4_tb_slices = _build_tb_slices(g4_tb_rows, ora_tb_map, all_key="all_8") if g4_tb_rows else {}
    g4_sc_summary = {
        sc: {"tp": v[0], "n": v[1], "rec": round(v[0] / max(v[1], 1), 4)}
        for sc, v in sorted(g4_sc_tot.items())
    }

    # G04 TA by tier (TA8 excludes M4_DIAG)
    g4_ta_by_tier: Dict[str, Any] = {}
    for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "M7", "R0"):
        sub = [r for r in g4_ta_rows if r["tier"] == tr]
        if sub:
            g4_ta_by_tier[tr] = {
                "n": len(sub),
                "m50": round(float(np.mean([r["m50"] for r in sub])), 4),
                "off50": round(float(np.mean([r["off50"] for r in sub])), 4),
                "fr100": round(float(np.mean([r["fr100"] for r in sub])), 4),
                "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
                "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                "rest_tot": int(sum(r["rest_tot"] for r in sub)),
            }
    g8_tiers = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "R0") if t in g4_ta_by_tier]
    g7_tiers = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "R0") if t in g4_ta_by_tier]
    ta8 = round(float(np.mean([g4_ta_by_tier[t]["m50"] for t in g8_tiers])), 4) if g8_tiers else 0.0
    ta7 = round(float(np.mean([g4_ta_by_tier[t]["m50"] for t in g7_tiers])), 4) if g7_tiers else 0.0
    rest_dec = _summarize_rest_decoupled(g4_ta_rows)

    k01 = "G04_TA::R0_01_scale_05x_3trk_plate"
    k02 = "G04_TA::R0_02_scale_20x_3trk_plate"
    r0_g04 = _r0_compare(raw_res[k01]["events"][arm_id], raw_res[k02]["events"][arm_id], s3b_m._ari) if (k01 in raw_res and arm_id in raw_res[k01]["events"]) else {}

    # Reverb sweep breakdown
    sw_summary: Dict[str, Any] = {}
    if g4_sw_rows:
        by_tmpl_wet: Dict[str, List[int]] = {}
        by_tmpl: Dict[str, List[int]] = {}
        for r in g4_sw_rows:
            tk = f"{r['template']}@{r['wet_db']:+.0f}dB"
            b1_c = by_tmpl_wet.setdefault(tk, [0, 0, 0, 0])  # fp, tot, n_nonzero_items, n_items
            b1_c[0] += r["rest_fp"]
            b1_c[1] += r["rest_tot"]
            b1_c[2] += int(r["rest_fp"] > 0)
            b1_c[3] += 1
            b2_c = by_tmpl.setdefault(r["template"], [0, 0, 0, 0])
            b2_c[0] += r["rest_fp"]
            b2_c[1] += r["rest_tot"]
            b2_c[2] += int(r["rest_fp"] > 0)
            b2_c[3] += 1
        sw_summary = {
            "n_items": len(g4_sw_rows),
            "rest_fp": int(sum(r["rest_fp"] for r in g4_sw_rows)),
            "rest_tot": int(sum(r["rest_tot"] for r in g4_sw_rows)),
            "n_items_with_fp": int(sum(1 for r in g4_sw_rows if r["rest_fp"] > 0)),
            "by_template": {k: {"fp": v[0], "tot": v[1], "items_fp": f"{v[2]}/{v[3]}"} for k, v in sorted(by_tmpl.items())},
            "by_template_wet": {k: {"fp": v[0], "tot": v[1], "items_fp": f"{v[2]}/{v[3]}"} for k, v in sorted(by_tmpl_wet.items())},
            "failing_items": [r for r in g4_sw_rows if r["rest_fp"] > 0],
        }

    # Optional shield summaries
    shield_out: Dict[str, Any] = {}
    if g3_tb_rows:
        g3_s = _agg_tb_slice_g04(g3_tb_rows)
        g3_f = _agg_tb_slice_g04([r for r in g3_tb_rows if r["is_faithful_mix"]])
        shield_out["g03_tb"] = {"all_12": g3_s, "faithful": g3_f}
    if g3_ta_rows:
        g3_bt = {tr: round(float(np.mean([r["m50"] for r in g3_ta_rows if r["tier"] == tr])), 4) for tr in ("M1", "M2", "M3", "M4", "M5", "M6", "R0") if any(r["tier"] == tr for r in g3_ta_rows)}
        shield_out["g03_ta"] = {"ta7": round(float(np.mean(list(g3_bt.values()))), 4), "rest_fp": int(sum(r["rest_fp"] for r in g3_ta_rows)), "rest_tot": int(sum(r["rest_tot"] for r in g3_ta_rows))}
    if g2_tb_rows:
        shield_out["g02_tb"] = {
            "n": len(g2_tb_rows),
            "m50_raw": round(float(np.mean([r["m50_raw"] for r in g2_tb_rows])), 4),
            "m50_snd": round(float(np.mean([r["m50_snd"] for r in g2_tb_rows])), 4),
            "track_f1": round(float(np.mean([r["track_f1"] for r in g2_tb_rows])), 4),
            "id_switches": int(sum(r["id_switches"] for r in g2_tb_rows)),
        }
    if g2_ta_rows:
        shield_out["g02_ta"] = {"n": len(g2_ta_rows), "rest_fp": int(sum(r["rest_fp"] for r in g2_ta_rows)), "rest_tot": int(sum(r["rest_tot"] for r in g2_ta_rows))}
    if g1_ta_rows:
        a5 = [r for r in g1_ta_rows if r["tier"] == "A5"]
        a5_sc = [r for r in a5 if r["is_sync"] and r["is_control"]]
        shield_out["g01_ta_a5"] = {
            "sync_ctrl_fp": int(sum(not r["sync_exact"] for r in a5_sc)),
            "sync_ctrl_n": len(a5_sc),
            "rest_fp": int(sum(r["rest_fp"] for r in a5)),
            "rest_tot": int(sum(r["rest_tot"] for r in a5)),
        }
    if g1_tb_rows:
        shield_out["g01_tb"] = {"n": len(g1_tb_rows), "m50": round(float(np.mean([r["m50"] for r in g1_tb_rows])), 4), "track_f1": round(float(np.mean([r["track_f1"] for r in g1_tb_rows])), 4)}

    key_ctrls = {
        r["excerpt_id"]: {"m50": r["m50"], "off50": r["off50"], "fr100": r["fr100"], "n_pred": r["n_pred"], "n_gt": r["n_gt"], "k_hat": r["k_hat"], "rest_fp": r["rest_fp"], "rest_tot": r["rest_tot"], "extra": r["extra"]}
        for r in g4_ta_rows
        if r["is_control"] or r["tier"] == "M7" or r["excerpt_id"].startswith(("M4_02", "M4_03", "M4_05", "M6_05", "M6_06", "M2_05", "M2_06"))
    }
    return {
        "g04_tb_slices": g4_tb_slices,
        "g04_tb_per_item": g4_tb_rows,
        "g04_tb_sounding_class": g4_sc_summary,
        "g04_ta_macro_8": ta8,
        "g04_ta_macro_7_compat": ta7,
        "g04_ta_by_tier": g4_ta_by_tier,
        "g04_ta_rest": rest_dec,
        "g04_ta_m7_rows": [r for r in g4_ta_rows if r["tier"] == "M7"],
        "g04_ta_m6_rows": [r for r in g4_ta_rows if r["tier"] == "M6"],
        "g04_ta_key_ctrls": key_ctrls,
        "g04_ta_all_rows": g4_ta_rows,
        "r0_scale_inv_g04": r0_g04,
        "reverb_sweep": sw_summary,
        "shield": shield_out,
        "same_pitch_overlaps": tot_ov,
        "nonpos_dur": tot_nonpos,
        "short_lt_40ms": tot_short,
    }


def _collect_workers(procs: Sequence[Any], q: Any, worker_timeout_s: float = 3600.0, poll_s: float = 15.0) -> Tuple[Dict[str, Dict[str, Any]], List[float]]:
    raw_res: Dict[str, Dict[str, Any]] = {}
    init_times: List[float] = []
    done_wids: Set[int] = set()
    t_start = time.perf_counter()
    nw = len(procs)
    while len(done_wids) < nw:
        if time.perf_counter() - t_start > worker_timeout_s:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            raise TimeoutError(f"Workers timed out after {worker_timeout_s}s; done={len(done_wids)}/{nw}")
        try:
            msg = q.get(timeout=poll_s)
            tag, wid, init_s, rows = msg
            assert tag == "DONE"
            done_wids.add(int(wid))
            init_times.append(float(init_s))
            for k, v in rows:
                raw_res[k] = v
        except queue.Empty:
            # Check for silent worker crashes
            for wid, p in enumerate(procs):
                if wid not in done_wids and (not p.is_alive()):
                    # Drain queue once in case result landed just before exit
                    try:
                        msg = q.get_nowait()
                        tag, rwid, init_s, rows = msg
                        done_wids.add(int(rwid))
                        init_times.append(float(init_s))
                        for k, v in rows:
                            raw_res[k] = v
                        continue
                    except queue.Empty:
                        pass
                    if wid not in done_wids:
                        for pp in procs:
                            if pp.is_alive():
                                pp.terminate()
                        raise RuntimeError(f"Worker {wid} died unexpectedly with exitcode={p.exitcode}")
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"
    return raw_res, init_times


def main() -> int:
    install_audit_guard("G04_DEV_MAIN")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_all = time.perf_counter()

    br = Path(__file__).resolve().parents[2]
    root = br.parents[1]

    ap = argparse.ArgumentParser(description="G04 Phase 0b dev baseline & oracle evaluator.")
    ap.add_argument("--out-dir", type=Path, default=br / "benchmarks" / "G04" / "phase0b_baseline")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--passes", type=str, default="b1,b2_c1v2,b2_no_async,f3_frame")
    ap.add_argument("--include-shield", action="store_true", help="Also run G03/G02/G01 dev shield suites (30 TB mixes total).")
    ap.add_argument("--no-sweep", action="store_true", help="Skip 72-excerpt dev reverb sweep.")
    ap.add_argument("--no-minrun", action="store_true", help="Skip min_run>=2 persistence-filtered oracle.")
    ap.add_argument("--worker-timeout-s", type=float, default=3600.0)
    args = ap.parse_args()
    run_passes = [x.strip() for x in args.passes.split(",") if x.strip()]

    obs_p = br / "studies" / "G03_F3_representation" / "g03_s2_observer.py"
    tracked_paths: Dict[str, Path] = {
        "eval_g04_dev": Path(__file__).resolve(),
        "B1": br / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py",
        "S1b": br / "studies" / "G02_S1_residual_tracker" / "g02_s1_observer.py",
        "S2b": br / "studies" / "G02_S2_track_clustering" / "g02_s2_clusterer.py",
        "S3a": br / "studies" / "G02_S3_dense_representation" / "g02_s3_observer.py",
        "S3b": br / "studies" / "G02_S3_dense_representation" / "g02_s3b_observer.py",
        "G03_S1": br / "studies" / "G03_F3_representation" / "g03_s1_observer.py",
        "G03_S2": obs_p,
        "G04_CONTRACT": br / "benchmarks" / "G04" / "G04_CONTRACT.md",
        "build_g04_tier_a": br / "benchmarks" / "G04" / "build_g04_tier_a.py",
        "build_g04_tier_b": br / "benchmarks" / "G04" / "build_g04_tier_b.py",
        "eval_g02_dev": br / "benchmarks" / "G02" / "eval_g02_dev.py",
        "eval_g02_s2": br / "studies" / "G02_S2_track_clustering" / "eval_g02_s2.py",
        "g02_seal_a": br / "benchmarks" / "G02" / "tier_a_g02_blind_seal_receipt.json",
        "g02_seal_b": br / "benchmarks" / "G02" / "tier_b_g02_blind_seal_receipt.json",
        "g03_seal_a": br / "benchmarks" / "G03" / "tier_a_g03_blind_seal_receipt.json",
        "g03_seal_b": br / "benchmarks" / "G03" / "tier_b_g03_blind_seal_receipt.json",
        "g04_seal_a": br / "benchmarks" / "G04" / "tier_a_g04_blind_seal_receipt.json",
        "g04_seal_b": br / "benchmarks" / "G04" / "tier_b_g04_blind_seal_receipt.json",
    }
    sha_pre = {k: sha256_file(p) for k, p in tracked_paths.items()}
    for k, exp in EXPECTED_SHAS.items():
        assert sha_pre[k] == exp, f"SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    for sk in ("g04_seal_a", "g04_seal_b"):
        rc = json.loads(tracked_paths[sk].read_text(encoding="utf-8"))
        qo = int(rc.get("blind_v4_queries_opened", rc.get("queries_opened", 0)))
        assert qo == 0, f"{sk} queries_opened={qo} != 0!"

    c_free_pre = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    obs = load_mod("g03_s2_obs_g04m", obs_p)
    par = obs.load_parents(verify_sha=True)
    b1_m = par["b1"]
    s3b_m = par["s3b"]
    _ = obs.make_f3_frame_cfg(par["g03_s1"], max_poly=8)
    _ = obs.make_winner_s3b_cfg(s3b_m, use_s3a_c1=False, max_poly=8)
    ev_g03 = load_mod("eval_g03_dev_g04m", br / "benchmarks" / "G03" / "eval_g03_dev.py")
    ev_g02_s3b = load_mod("eval_g02_s3b_g04m", br / "studies" / "G02_S3_dense_representation" / "eval_g02_s3b.py")
    ev_g02 = load_mod("eval_g02_dev_g04m", br / "benchmarks" / "G02" / "eval_g02_dev.py")
    ev_s2 = load_mod("eval_g02_s2_g04m", br / "studies" / "G02_S2_track_clustering" / "eval_g02_s2.py")
    helpers = load_mod("g01_adapter_g04m", br / "benchmarks" / "G01" / "g01_s04_adapter.py")

    cls_map: Dict[Tuple[str, int], str] = {}
    if args.include_shield:
        audit = json.loads((br / "studies" / "G02_S3_dense_representation" / "dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
        cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

    items, meta_store, mpaths = _build_catalog(br, root, helpers, args.include_shield, not args.no_sweep)
    for k, mp_p in mpaths.items():
        tracked_paths[k] = mp_p
        sha_pre[k] = sha256_file(mp_p)

    long_its = sorted([x for x in items if x["is_long"]], key=lambda d: (-d["dur_s"], d["key"]))
    short_its = sorted([x for x in items if not x["is_long"]], key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items)))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(nw)]
    for i, x in enumerate(long_its):
        shards[i % nw].append(x)
    # Place short items starting after long items to balance worker wall time
    for i, x in enumerate(short_its):
        shards[(i + len(long_its)) % nw].append(x)

    print(
        f"[eval_g04_dev] items={len(items)} (long={len(long_its)}, short={len(short_its)}) "
        f"workers={nw} passes={run_passes} shield={args.include_shield} sweep={not args.no_sweep} "
        f"minrun={not args.no_minrun} C_free={c_free_pre}GB",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_fn, args=(wid, str(obs_p), shards[wid], run_passes, not args.no_minrun, q)) for wid in range(nw)]
    for p in procs:
        p.start()
    raw_res, init_times = _collect_workers(procs, q, worker_timeout_s=args.worker_timeout_s)
    wall_workers = round(time.perf_counter() - t_all, 2)
    print(f"[eval_g04_dev] workers done in {wall_workers}s (init max={max(init_times):.1f}s)", flush=True)

    # Save G04 oracle score matrices
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_dict: Dict[str, np.ndarray] = {}
    for k in sorted(raw_res.keys()):
        if "sc_b1" in raw_res[k]:
            npz_dict[f"{k}__b1"] = raw_res[k]["sc_b1"]
            npz_dict[f"{k}__c1"] = raw_res[k]["sc_c1"]
            npz_dict[f"{k}__f3"] = raw_res[k]["sc_f3"]
            npz_dict[f"{k}__clusters"] = np.asarray(meta_store[k]["clusters"], dtype=np.float64)
            if "mr_b1" in raw_res[k]:
                npz_dict[f"{k}__mr_b1"] = raw_res[k]["mr_b1"]
                npz_dict[f"{k}__mr_c1"] = raw_res[k]["mr_c1"]
                npz_dict[f"{k}__mr_f3"] = raw_res[k]["mr_f3"]
    npz_p = args.out_dir / "g04_dev_oracle_scores.npz"
    np.savez_compressed(npz_p, **npz_dict)

    # Score frame oracles on G04
    ora_out: Dict[str, Any] = {}
    ora_tb_by_name: Dict[str, Dict[str, Dict[str, Any]]] = {}
    g4_ta_keys = sorted(k for k in meta_store if k.startswith("G04_TA::"))
    g4_tb_keys = sorted(k for k in meta_store if k.startswith("G04_TB::"))
    for oname, sfld, mrfld in (("C0_B1", "sc_b1", "mr_b1"), ("C1_v2", "sc_c1", "mr_c1"), ("F3_FRAME", "sc_f3", "mr_f3")):
        ta_o: Dict[str, Any] = {}
        for k in g4_ta_keys:
            rec = meta_store[k]["rec"]
            eid = rec["excerpt_id"]
            o = _score_oracle_matrix_g04(raw_res[k][sfld], meta_store[k]["clusters"], meta_store[k]["gt"], ev_g02.auroc_and_prauc)
            o["tier"] = rec["tier"]
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async"):
                gt_p = {int(n["pitch_midi"]) for n in meta_store[k]["gt"]}
                gt_pc = {p % 12 for p in gt_p}
                scm = raw_res[k][sfld]
                o["oct_halluc_frames"] = int(sum(1 for r_i in range(len(scm)) if any(scm[r_i, i] > 0 and (21 + i) not in gt_p and ((21 + i) % 12) in gt_pc for i in range(88))))
            ta_o[eid] = o
        ta_tier_o = {}
        for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "M7", "R0"):
            sub = [v for v in ta_o.values() if v["tier"] == tr]
            if sub:
                ta_tier_o[tr] = {
                    "n": len(sub),
                    "f1": round(float(np.mean([x["raw"]["f1"] for x in sub])), 4),
                    "auroc": round(float(np.mean([x["raw"]["auroc"] for x in sub])), 4),
                    "prauc": round(float(np.mean([x["raw"]["pr_auc"] for x in sub])), 4),
                }
        tb_o: Dict[str, Dict[str, Any]] = {}
        tb_mr: Dict[str, Dict[str, Any]] = {}
        for k in g4_tb_keys:
            am = meta_store[k]["am"]
            aid = am["arrangement_id"]
            o = _score_oracle_matrix_g04(raw_res[k][sfld], meta_store[k]["clusters"], meta_store[k]["gt"], ev_g02.auroc_and_prauc)
            for fk in ("arrangement_id", "archetype", "shift_semis", "is_native_s0", "is_tight_pan", "is_short_med_release", "is_crisp_release", "is_crisp_attack", "n_tracks"):
                o[fk] = am.get(fk)
            o["is_faithful_mix"] = bool(am["n_faithful_tracks"] == am["n_tracks"])
            tb_o[aid] = o
            if mrfld in raw_res[k]:
                om = _score_oracle_matrix_g04(raw_res[k][mrfld], meta_store[k]["clusters"], meta_store[k]["gt"], ev_g02.auroc_and_prauc, binary_only=True)
                tb_mr[aid] = om
        ora_tb_by_name[oname] = tb_o
        vals = list(tb_o.values())
        o_slices = {
            "all_8": _agg_ora_slice(vals),
            "native_s0": _agg_ora_slice([v for v in vals if v["is_native_s0"]]),
            "varispeed_s_ne0": _agg_ora_slice([v for v in vals if not v["is_native_s0"]]),
            "faithful_mixes": _agg_ora_slice([v for v in vals if v["is_faithful_mix"]]),
            "2trk": _agg_ora_slice([v for v in vals if v["n_tracks"] == 2]),
            "3trk": _agg_ora_slice([v for v in vals if v["n_tracks"] == 3]),
            "4trk": _agg_ora_slice([v for v in vals if v["n_tracks"] == 4]),
        }
        mr_agg = _agg_ora_slice(list(tb_mr.values()), binary_only=True) if tb_mr else {}
        ora_out[oname] = {
            "tier_a_by_tier": ta_tier_o,
            "tier_a_ctrls": {eid: ta_o[eid] for eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async") if eid in ta_o},
            "tier_b_slices": o_slices,
            "tier_b_per_item": tb_o,
            "tier_b_minrun2_all_8": mr_agg,
        }

    # Oracle R0 scale invariance
    ora_scale = {}
    k01, k02 = "G04_TA::R0_01_scale_05x_3trk_plate", "G04_TA::R0_02_scale_20x_3trk_plate"
    if k01 in raw_res and k02 in raw_res:
        for oname, sfld in (("C0_B1", "sc_b1"), ("C1_v2", "sc_c1"), ("F3_FRAME", "sc_f3")):
            ora_scale[oname] = float(np.max(np.abs(raw_res[k01][sfld] - raw_res[k02][sfld])))

    # Score closed-loop arms
    arm_specs: List[Tuple[str, Optional[str]]] = []
    if "b1" in run_passes:
        arm_specs.append(("b1", "C0_B1"))
    if "b2_c1v2" in run_passes:
        arm_specs.append(("b2_c1v2_d15", "C1_v2"))
    if "b2_no_async" in run_passes:
        arm_specs.append(("b2_c1v2_no_async_d15", "C1_v2"))
    if "f3_frame" in run_passes:
        arm_specs.append(("g3s2_f3_frame_d15", "F3_FRAME"))
        arm_specs.append(("g3s2_f3_frame_ild", "F3_FRAME"))

    arms_out: Dict[str, Any] = {}
    for arm_id, ora_name in arm_specs:
        arms_out[arm_id] = _score_arm(
            arm_id, raw_res, items, meta_store,
            ora_tb_by_name.get(ora_name) if ora_name else None,
            cls_map, obs, ev_g03, ev_g02_s3b, ev_g02, ev_s2, b1_m, s3b_m, helpers,
        )

    # Paired W/T/L on G04 TB (8)
    paired: Dict[str, Any] = {}
    aids_g4 = sorted(meta_store[k]["am"]["arrangement_id"] for k in g4_tb_keys)
    for ref_id in ("b2_c1v2_d15", "b1", "b2_c1v2_no_async_d15"):
        if ref_id not in arms_out:
            continue
        rmap = {r["arrangement_id"]: r for r in arms_out[ref_id]["g04_tb_per_item"]}
        for arm_id, _ in arm_specs:
            if arm_id == ref_id:
                continue
            amap = {r["arrangement_id"]: r for r in arms_out[arm_id]["g04_tb_per_item"]}
            paired[f"{arm_id}_vs_{ref_id}_m50_snd"] = _paired_wtl([amap[x]["m50_snd"] for x in aids_g4], [rmap[x]["m50_snd"] for x in aids_g4])
    paired["ora_F3_vs_C0_snd"] = _paired_wtl([ora_tb_by_name["F3_FRAME"][x]["snd"]["f1"] for x in aids_g4], [ora_tb_by_name["C0_B1"][x]["snd"]["f1"] for x in aids_g4])
    paired["ora_F3_vs_C1_snd"] = _paired_wtl([ora_tb_by_name["F3_FRAME"][x]["snd"]["f1"] for x in aids_g4], [ora_tb_by_name["C1_v2"][x]["snd"]["f1"] for x in aids_g4])
    paired["ora_C1_vs_C0_snd"] = _paired_wtl([ora_tb_by_name["C1_v2"][x]["snd"]["f1"] for x in aids_g4], [ora_tb_by_name["C0_B1"][x]["snd"]["f1"] for x in aids_g4])

    # Proxy diagnostics on G04
    proxy_sum = {"f3_g04": collections.Counter(), "na_g04": collections.Counter()}
    for k in g4_ta_keys + g4_tb_keys:
        dg = raw_res[k]["diag"]
        if "f3_frame" in dg:
            for pk, pv in dg["f3_frame"]["proxy"].items():
                if isinstance(pv, (int, np.integer)):
                    proxy_sum["f3_g04"][pk] += int(pv)
        if "b2_no_async" in dg:
            for pk, pv in dg["b2_no_async"]["proxy"].items():
                if isinstance(pv, (int, np.integer)):
                    proxy_sum["na_g04"][pk] += int(pv)

    # PRE == POST SHA check
    sha_post = {k: sha256_file(p) for k, p in tracked_paths.items()}
    assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)

    payload = {
        "schema": "g04_dev_baseline_results_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "workers": nw,
        "passes": run_passes,
        "include_shield": bool(args.include_shield),
        "include_sweep": bool(not args.no_sweep),
        "include_minrun": bool(not args.no_minrun),
        "n_items": len(items),
        "blind_v4_queries_opened": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre,
        "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True,
        "shas_verified": sha_post,
        "f1_max_inv_delta": max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0),
        "oracle_scale_inv_g04": ora_scale,
        "oracles": ora_out,
        "paired_wtl": paired,
        "proxy_summary": {k: dict(v) for k, v in proxy_sum.items()},
        "arms": arms_out,
    }
    nf = _check_nonfinite(payload)
    assert nf == 0, f"Found {nf} non-finite values!"

    out_p = args.out_dir / "g04_dev_baseline_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    ev_dump = {
        it["key"]: raw_res[it["key"]]["events"]
        for it in items
        if it["suite"] in ("G04_TB", "G04_TA")
    }
    ev_p = args.out_dir / "g04_dev_baseline_events.json"
    ev_p.write_text(json.dumps(ev_dump), encoding="utf-8")

    print(f"[SAVED] {out_p.name} ({out_p.stat().st_size} B, sha={sha256_file(out_p)})", flush=True)
    print(f"[SAVED] {ev_p.name} ({ev_p.stat().st_size} B, sha={sha256_file(ev_p)})", flush=True)
    print(f"[SAVED] {npz_p.name} ({npz_p.stat().st_size} B, sha={sha256_file(npz_p)})", flush=True)
    print(f"[SHA PRE==POST] {len(sha_post)}/{len(sha_post)} | [ORA_SCALE] {ora_scale} | [C_FREE] {c_free_post} GB", flush=True)
    print("\n=== G04 PHASE 0b ORACLES (G04 TB dev, n=8) ===", flush=True)
    for oname in ("C0_B1", "C1_v2", "F3_FRAME"):
        os8 = ora_out[oname]["tier_b_slices"]["all_8"]
        mr = ora_out[oname].get("tier_b_minrun2_all_8", {})
        c = ora_out[oname]["tier_a_ctrls"]
        o67 = c.get("M6_07_ctrl_bright_single_no_oct", {}).get("oct_halluc_frames")
        o68 = c.get("M6_08_ctrl_solo_then_chord_no_oct", {}).get("oct_halluc_frames")
        o78 = c.get("M7_08_ctrl_single_pluck_no_oct_async", {}).get("oct_halluc_frames")
        s2 = ora_out[oname]["tier_b_slices"]["2trk"].get("snd_f1")
        s3 = ora_out[oname]["tier_b_slices"]["3trk"].get("snd_f1")
        s4 = ora_out[oname]["tier_b_slices"]["4trk"].get("snd_f1")
        print(
            f"  {oname:10s} | snd_f1={os8['snd_f1']:.4f} (P={os8['snd_p']:.4f} R={os8['snd_r']:.4f}) "
            f"dbl={os8['snd_dbl_f1']:.4f} raw={os8['raw_f1']:.4f} | "
            f"2/3/4trk={s2}/{s3}/{s4} | mr2_snd={mr.get('snd_f1')} | "
            f"oct_fr(67/68/78)={o67}/{o68}/{o78}",
            flush=True,
        )
    print("\n=== G04 PHASE 0b CLOSED-LOOP ARMS (G04 TB dev n=8, TA dev n=56, Sweep n=72) ===", flush=True)
    for arm_id, _ in arm_specs:
        a = arms_out[arm_id]
        s = a["g04_tb_slices"]["all_8"]
        sf_s = a["g04_tb_slices"]["faithful_mixes"]
        rd = a["g04_ta_rest"]
        sw = a["reverb_sweep"]
        kc = a["g04_ta_key_ctrls"]
        o67 = kc.get("M6_07_ctrl_bright_single_no_oct", {}).get("extra", {}).get("oct_halluc_ev")
        o68 = kc.get("M6_08_ctrl_solo_then_chord_no_oct", {}).get("extra", {}).get("oct_halluc_ev")
        o78 = kc.get("M7_08_ctrl_single_pluck_no_oct_async", {}).get("extra", {}).get("oct_halluc_ev")
        m76 = kc.get("M7_06_ctrl_staccato_restrike_no_merge", {}).get("extra", {}).get("same_pitch_ev")
        d2 = a["g04_tb_slices"]["2trk"]
        d3 = a["g04_tb_slices"]["3trk"]
        d4 = a["g04_tb_slices"]["4trk"]
        print(
            f"  {arm_id:22s} | M50s={s['m50_snd']:.4f} faith={sf_s.get('m50_snd')} Off={s['off50_snd']:.4f} "
            f"Fr={s['fr100_snd']:.4f} TF1s={s['track_f1_snd']:.4f} sw={s['id_switches_snd']:3d} k={s['exact_k']} | "
            f"dens_mi(2/3/4)={d2.get('density_micro')}/{d3.get('density_micro')}/{d4.get('density_micro')} "
            f"ma={s['density_macro']:.3f} | cap_s={s.get('cap_own_ora_snd_rom')} cap_d={s.get('cap_own_ora_snd_dbl_rom')} | "
            f"TA8={a['g04_ta_macro_8']:.4f} M7={a['g04_ta_by_tier']['M7']['m50']:.4f} | "
            f"rest ded={rd['dedicated_trap_fp']}/{rd['dedicated_trap_tot']} mix_raw={rd['mixed_reverb_raw_fp']}/{rd['mixed_reverb_raw_tot']} "
            f"mix_dd={rd['mixed_reverb_dedup_fp']}/{rd['mixed_reverb_dedup_tot']} sw={sw.get('rest_fp')}/{sw.get('rest_tot')} | "
            f"R0={a['r0_scale_inv_g04'].get('events_identical')} oct(67/68/78)={o67}/{o68}/{o78} m76={m76}/6 ov={a['same_pitch_overlaps']}",
            flush=True,
        )
    print(f"\n[WTL] {json.dumps(paired)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
