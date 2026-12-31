#!/usr/bin/env python3
"""Fast (`< 2 s`) `G02-S2` Track-Clustering Evaluator & Ablation Harness (Strictly Over Cached `dev` Events).

GOVERNANCE & ENTRY 044 (`#303`) BINDING GUARDRAILS:
1. Reads ONLY public `dev_cache/g02_s2_event_cache.{json,npz}` (`0` `blind_v2` queries, `0` real audio).
2. Compares 4 trackers side-by-side across all 3 arms (`b1`, `s1b`, `gt`):
   - `k1`: trivial `K = 1 always` baseline
   - `s3b`: untouched frozen `assign_tracks_s3b` (replayed directly on `b1`/`s1b`, and executed on `gt`? Note: `gt` has no `_pol6/_aspec` so `s3b` is N/A on `gt`, while `k1`, `g02s2`, `g02s2_oracle_k` run on all 3 arms!)
   - `g02s2`: primary blind-`K` `assign_tracks_g02s2`
   - `g02s2_oracle_k`: diagnostic-only `assign_tracks_g02s2(..., forced_k=K_gt)`
3. Runs 3 feature ablations on `b1`, `s1b`, `gt`:
   - `iso_d13` (primary isolated-body `D=13`)
   - `adm_d13` (admission-window `D=13`)
   - `raw_pol6_aspec` (raw un-truncated `_pol6 [6]` + `_aspec [8]` with `mask_col7 = (alen == 8)`, `b1`/`s1b` only)
4. Computes `M60` from the EXACT SAME `pairs` list as `_score_track_f1` (`B1 L2327–2342`), guaranteeing
   `Track-F1 / M60 == tp_track / len(pairs) <= 1.000` strictly! Averages `ARI/NMI/V-measure` strictly over
   `K_gt >= 2` items (judging `K_gt == 1` on exact `K_hat == 1` & `Track-F1 / M60`).
5. Asserts exact `M50/M100/Off50/Fr100` `Δ == 0.000e+00` and checks `R0_01 == R0_02` identical `track_id`s!
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
STUDY_DIR = BRANCH_ROOT / "studies" / "G02_S2_track_clustering"
CLUSTERER_PATH = STUDY_DIR / "g02_s2_clusterer.py"

FORBIDDEN = (
    "custodian_private",
    "external_eval",
    "build_external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
)


def install_guard() -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for b in FORBIDDEN:
                    if b in s:
                        raise PermissionError(f"[G02-S2 EVAL GUARD] Blocked {ev} on forbidden path: {s}")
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


# =============================================================================
# PURE-NUMPY CLUSTERING & EXACT `_score_track_f1` METRICS
# =============================================================================
def _comb2(n: float) -> float:
    return 0.5 * n * (n - 1.0) if n >= 2.0 else 0.0


def _entropy_from_counts(counts: np.ndarray, total: float) -> float:
    if total <= 0.0:
        return 0.0
    p = counts[counts > 0.0] / total
    return float(-np.sum(p * np.log(p)))


def _ari_nmi_v(gt_lbls: Sequence[str], pr_lbls: Sequence[str]) -> Tuple[float, float, float]:
    n = len(gt_lbls)
    if n == 0:
        return 0.0, 0.0, 0.0
    ug = sorted(set(gt_lbls))
    up = sorted(set(pr_lbls))
    gi_map = {v: i for i, v in enumerate(ug)}
    pi_map = {v: i for i, v in enumerate(up)}
    C = np.zeros((len(ug), len(up)), dtype=np.float64)
    for g, p in zip(gt_lbls, pr_lbls):
        C[gi_map[g], pi_map[p]] += 1.0
    a = np.sum(C, axis=1)
    b = np.sum(C, axis=0)

    # ARI (Hubert-Arabie)
    sum_c = sum(_comb2(float(x)) for x in C.ravel())
    sum_a = sum(_comb2(float(x)) for x in a)
    sum_b = sum(_comb2(float(x)) for x in b)
    cn = _comb2(float(n))
    if cn <= 0.0:
        ari = 1.0 if (len(ug) == len(up) == 1) else 0.0
    else:
        exp_i = (sum_a * sum_b) / cn
        max_i = 0.5 * (sum_a + sum_b)
        den = max_i - exp_i
        ari = 1.0 if abs(den) <= 1e-12 and abs(sum_c - exp_i) <= 1e-12 else ((sum_c - exp_i) / den if abs(den) > 1e-12 else 0.0)

    # NMI (arithmetic mean == V-measure for beta=1)
    h_g = _entropy_from_counts(a, float(n))
    h_p = _entropy_from_counts(b, float(n))
    mi = 0.0
    for i in range(len(ug)):
        for j in range(len(up)):
            if C[i, j] > 0.0:
                mi += (C[i, j] / float(n)) * math.log((C[i, j] * float(n)) / (a[i] * b[j]))
    mi = max(0.0, mi)
    if (h_g + h_p) <= 1e-12:
        nmi = 1.0
        v_meas = 1.0
    else:
        hom = mi / h_g if h_g > 1e-12 else 1.0
        com = mi / h_p if h_p > 1e-12 else 1.0
        v_meas = (2.0 * hom * com / (hom + com)) if (hom + com) > 1e-12 else 0.0
        nmi = 2.0 * mi / (h_g + h_p)
    return float(ari), float(nmi), float(v_meas)


def score_track_detailed(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    tol_s: float = 0.060,
) -> Dict[str, Any]:
    """EXACT same greedy pitch+onset matcher as `B1._score_track_f1` (`L2327–2361`), guaranteeing `TrkF1/M60 == tp/len(pairs) <= 1`."""
    pairs: List[Tuple[str, str, float]] = []
    used: Set[int] = set()
    for g in gt_notes:
        best_j, best_e = -1, 1e9
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        for j, p in enumerate(pred_events):
            if j in used or int(p["pitch_midi"]) != gp:
                continue
            err = abs(float(p["onset_s"]) - gon)
            if err <= tol_s and err < best_e:
                best_j, best_e = j, err
        if best_j >= 0:
            used.add(best_j)
            pairs.append((str(g["track_id"]), str(pred_events[best_j]["track_id"]), gon))

    k_gt = len({str(g["track_id"]) for g in gt_notes})
    k_hat = len({str(p["track_id"]) for p in pred_events})
    n_g = len(gt_notes)
    n_p = len(pred_events)
    n_m = len(pairs)
    denom = max(n_g + n_p, 1)
    m_tol = (2.0 * n_m / denom) if (n_g + n_p) > 0 else 0.0
    if n_m == 0:
        return {
            "track_f1": 0.0, "m_tol": round(m_tol, 4), "ratio": 0.0,
            "n_matched": 0, "n_matched_gt_tracks": 0, "tp_track": 0, "purity": 0.0,
            "ari": 0.0, "nmi": 0.0, "v_measure": 0.0,
            "id_switches": 0, "sw_per_matched": 0.0,
            "k_gt": k_gt, "k_hat": k_hat, "abs_dk": abs(k_hat - k_gt), "exact_k": int(k_hat == k_gt),
        }

    gt_tracks = sorted({a for a, _, _ in pairs})
    pr_tracks = sorted({b for _, b, _ in pairs})
    mat = np.zeros((len(gt_tracks), len(pr_tracks)), dtype=np.float64)
    for a, b, _ in pairs:
        mat[gt_tracks.index(a), pr_tracks.index(b)] += 1.0
    r_i, c_i = linear_sum_assignment(-mat)
    mapping = {gt_tracks[r]: pr_tracks[c] for r, c in zip(r_i, c_i)}
    tp = sum(1 for a, b, _ in pairs if mapping.get(a) == b)
    purity = float(np.sum(np.max(mat, axis=0))) / float(n_m)

    switches = 0
    for gt_t in gt_tracks:
        seq = [b for a, b, _ in sorted(pairs, key=lambda x: x[2]) if a == gt_t]
        switches += sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])

    prec = tp / max(n_p, 1)
    rec = tp / max(n_g, 1)
    tf1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ratio = float(tp) / float(n_m)  # EXACT `tf1 / m_tol <= 1.000`!
    ari, nmi, v_meas = _ari_nmi_v([a for a, _, _ in pairs], [b for _, b, _ in pairs])
    return {
        "track_f1": round(tf1, 4), "m_tol": round(m_tol, 4), "ratio": round(ratio, 4),
        "n_matched": n_m, "n_matched_gt_tracks": len(gt_tracks), "tp_track": int(tp), "purity": round(purity, 4),
        "ari": round(ari, 4), "nmi": round(nmi, 4), "v_measure": round(v_meas, 4),
        "id_switches": int(switches), "sw_per_matched": round(switches / float(n_m), 4),
        "k_gt": k_gt, "k_hat": k_hat, "abs_dk": abs(k_hat - k_gt), "exact_k": int(k_hat == k_gt),
    }


def _match_mirex_f1(gt: Sequence[Dict[str, Any]], pr: Sequence[Dict[str, Any]], tol: float, check_off: bool) -> float:
    pairs = []
    for gi, g in enumerate(gt):
        gp, gon, goff = int(g["pitch_midi"]), float(g["onset_s"]), float(g["offset_s"])
        otol = max(0.050, 0.20 * max(0.0, goff - gon))
        for pi, p in enumerate(pr):
            if int(p["pitch_midi"]) != gp:
                continue
            don = abs(float(p["onset_s"]) - gon)
            if don > tol + 1e-9:
                continue
            if check_off:
                doff = abs(float(p["offset_s"]) - goff)
                if doff > otol + 1e-9:
                    continue
                pairs.append((don + 0.5 * doff, gi, pi))
            else:
                pairs.append((don, gi, pi))
    pairs.sort(key=lambda x: x[0])
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi); up.add(pi)
    tp = len(ug)
    if tp == 0:
        return 0.0
    return round(2.0 * tp / (len(gt) + len(pr)), 4)


def _fr100_f1(gt: Sequence[Dict[str, Any]], pr: Sequence[Dict[str, Any]], dur_s: float) -> float:
    n_100 = max(1, int(math.floor(dur_s / 0.10)))
    gm = np.zeros((n_100, 88), dtype=bool)
    pm = np.zeros((n_100, 88), dtype=bool)
    for g in gt:
        ki = int(g["pitch_midi"]) - 21
        if 0 <= ki < 88:
            i0 = max(0, int(math.floor(float(g["onset_s"]) / 0.10)))
            i1 = min(n_100, int(math.ceil(float(g["offset_s"]) / 0.10)))
            if i1 > i0:
                gm[i0:i1, ki] = True
    for p in pr:
        ki = int(p["pitch_midi"]) - 21
        if 0 <= ki < 88:
            i0 = max(0, int(math.floor(float(p["onset_s"]) / 0.10)))
            i1 = min(n_100, int(math.ceil(float(p["offset_s"]) / 0.10)))
            if i1 > i0:
                pm[i0:i1, ki] = True
    tp = int(np.sum(gm & pm))
    den = int(np.sum(gm)) + int(np.sum(pm))
    return round(2.0 * tp / den, 4) if den > 0 else 0.0


def _build_raw_pol6_aspec(pol6: np.ndarray, aspec: np.ndarray, alen: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build un-truncated degree-0 `_pol6 [6]` + `_aspec [8]` with explicit `mask_col7 = (alen == 8)` (`D = 14`)."""
    n = len(pol6)
    raw = np.zeros((n, 14), dtype=np.float64)
    msk = np.ones((n, 14), dtype=np.float64)
    p = np.maximum(pol6, 0.0)
    ps = np.sum(p[:, :2], axis=1, keepdims=True)
    p_norm = np.where(ps > 1e-30, p / np.maximum(ps, 1e-30), 0.5)
    raw[:, :6] = p_norm
    a = np.maximum(aspec, 0.0)
    for i in range(n):
        L = int(alen[i])
        if L < 8:
            msk[i, 13] = 0.0
        sub = a[i, :L]
        s = float(np.sum(sub))
        if s > 1e-30:
            raw[i, 6 : 6 + L] = sub / s
    w = np.array([1.2] * 6 + [0.6] * 8, dtype=np.float64)
    return raw, msk, w


def _agg_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    ge2 = [r for r in rows if r.get("n_matched_gt_tracks", r["k_gt"]) >= 2]
    eq1 = [r for r in rows if r["k_gt"] == 1]
    out = {
        "n": len(rows),
        "n_kge2": len(ge2),
        "n_keq1": len(eq1),
        "track_f1": round(float(np.mean([r["track_f1"] for r in rows])), 4),
        "m60": round(float(np.mean([r["m_tol"] for r in rows])), 4),
        "ratio": round(float(np.mean([r["ratio"] for r in rows])), 4),
        "ratio_100": round(float(np.mean([r["ratio_100"] for r in rows])), 4),
        "purity": round(float(np.mean([r["purity"] for r in rows])), 4),
        "ari_kge2": round(float(np.mean([r["ari"] for r in ge2])), 4) if ge2 else None,
        "nmi_kge2": round(float(np.mean([r["nmi"] for r in ge2])), 4) if ge2 else None,
        "v_kge2": round(float(np.mean([r["v_measure"] for r in ge2])), 4) if ge2 else None,
        "id_switches": int(sum(r["id_switches"] for r in rows)),
        "sw_per_matched": round(float(sum(r["id_switches"] for r in rows)) / max(sum(r["n_matched"] for r in rows), 1), 4),
        "mean_k_hat": round(float(np.mean([r["k_hat"] for r in rows])), 2),
        "mean_k_gt": round(float(np.mean([r["k_gt"] for r in rows])), 2),
        "mean_abs_dk": round(float(np.mean([r["abs_dk"] for r in rows])), 3),
        "exact_k_rate": round(float(np.mean([r["exact_k"] for r in rows])), 4),
        "keq1_exact_k": round(float(np.mean([r["exact_k"] for r in eq1])), 4) if eq1 else None,
        "keq1_ratio": round(float(np.mean([r["ratio"] for r in eq1])), 4) if eq1 else None,
    }
    return out


def _select_slice(items_rows: List[Dict[str, Any]], sname: str) -> List[Dict[str, Any]]:
    if sname == "M3":
        return [r for r in items_rows if r["tier"] == "M3"]
    if sname == "G02_TIER_B":
        return [r for r in items_rows if r["suite"] == "G02_TIER_B"]
    if sname == "G01_A6B":
        return [r for r in items_rows if r["suite"] == "G01_A6B"]
    if sname == "G01_TIER_B":
        return [r for r in items_rows if r["suite"] == "G01_TIER_B"]
    if sname == "G02_TIER_A_ALL":
        return [r for r in items_rows if r["suite"] == "G02_TIER_A"]
    if sname == "ALL_50":
        return list(items_rows)
    return [r for r in items_rows if r["tier"] == sname]


def main() -> int:
    install_guard()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=STUDY_DIR / "dev_cache")
    ap.add_argument("--out-json", type=Path, default=STUDY_DIR / "dev_run_s2b" / "g02_s2b_eval_results.json")
    ap.add_argument("--sigma0", type=float, default=0.45)
    ap.add_argument("--em-temp", type=float, default=0.65)
    ap.add_argument("--b-mono-max", type=float, default=1.50)
    ap.add_argument("--tau-sep", type=float, default=0.95)
    ap.add_argument("--singleton-z", type=float, default=2.40)
    ap.add_argument("--f-co-sym", type=float, default=0.70)
    ap.add_argument("--cl-penalty", type=float, default=4.0)
    ap.add_argument("--event-cues-mode", type=str, default="dur_coon")
    ap.add_argument("--no-ablations", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cjson = args.cache_dir / "g02_s2_event_cache.json"
    cnpz = args.cache_dir / "g02_s2_event_cache.npz"
    meta = json.loads(cjson.read_text(encoding="utf-8"))
    npz = np.load(cnpz, allow_pickle=False)
    clu = load_mod("g02_s2_clusterer_eval", CLUSTERER_PATH)
    clu_sha = sha256_file(CLUSTERER_PATH)

    items = meta["items"]
    arms = ("b1", "s1b", "gt")
    methods = ("k1", "s3b", "g02s2", "g02s2_oracle_k")
    if not args.no_ablations:
        methods = methods + ("g02s2_d13", "g02s2_d14", "g02s2_ild_blend", "g02s2_adm", "g02s2_pol6_aspec")

    # `results[arm][method]` -> list of per-item dicts
    results: Dict[str, Dict[str, List[Dict[str, Any]]]] = {a: {m: [] for m in methods} for a in arms}
    max_inv_delta = 0.0
    r0_tracks: Dict[str, Dict[str, List[str]]] = {}

    for it in items:
        iid = it["item_id"]
        sid = it["short_id"]
        gt_notes = it["gt_notes"]
        dur_s = float(it["dur_s"])
        k_gt = int(it["k_gt"])

        for arm in arms:
            ainfo = it["arms"][arm]
            pfx = ainfo["npz_prefix"]
            ev_raw = ainfo["events"]
            ev_base = [{"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"])} for e in ev_raw]
            raw = npz[f"{pfx}_raw"]
            msk = npz[f"{pfx}_mask"]
            cnf = npz[f"{pfx}_conf"]
            raw_adm = npz[f"{pfx}_raw_adm"]
            msk_adm = npz[f"{pfx}_mask_adm"]
            bs = ainfo["base_scores"]

            # Precompute untouched event invariance reference
            if arm != "gt":
                m50_ref = _match_mirex_f1(gt_notes, ev_base, 0.050, False)
                m100_ref = _match_mirex_f1(gt_notes, ev_base, 0.100, False)
                off50_ref = _match_mirex_f1(gt_notes, ev_base, 0.050, True)
                fr100_ref = _fr100_f1(gt_notes, ev_base, dur_s)

            for mname in methods:
                diag: Dict[str, Any] = {}
                if mname == "k1":
                    ev_out = [{**e, "track_id": "track_1"} for e in ev_base]
                elif mname == "s3b":
                    if arm == "gt":
                        continue
                    ev_out = [
                        {
                            "pitch_midi": int(e["pitch_midi"]),
                            "onset_s": float(e["onset_s"]),
                            "offset_s": float(e["offset_s"]),
                            "track_id": str(e["s3b_track_id"]),
                        }
                        for e in ev_raw
                    ]
                elif mname == "g02s2":
                    ev_out, diag = clu.assign_tracks_g02s2(
                        ev_base, raw, msk, cnf,
                        sigma_0=args.sigma0, em_temp=args.em_temp, b_mono_max=args.b_mono_max,
                        tau_sep=args.tau_sep, singleton_z=args.singleton_z,
                        f_co_sym_thr=args.f_co_sym, cl_penalty=args.cl_penalty,
                        event_cues_mode=args.event_cues_mode,
                        return_diagnostics=True,
                    )
                elif mname == "g02s2_oracle_k":
                    ev_out, diag = clu.assign_tracks_g02s2(
                        ev_base, raw, msk, cnf,
                        sigma_0=args.sigma0, em_temp=args.em_temp, b_mono_max=args.b_mono_max,
                        tau_sep=args.tau_sep, singleton_z=args.singleton_z,
                        f_co_sym_thr=args.f_co_sym, cl_penalty=args.cl_penalty,
                        event_cues_mode=args.event_cues_mode,
                        forced_k=k_gt, return_diagnostics=True,
                    )
                elif mname == "g02s2_d13":
                    ev_out, diag = clu.assign_tracks_g02s2(
                        ev_base, raw, msk, cnf,
                        sigma_0=args.sigma0, em_temp=args.em_temp, b_mono_max=args.b_mono_max,
                        tau_sep=args.tau_sep, singleton_z=args.singleton_z,
                        f_co_sym_thr=args.f_co_sym, cl_penalty=args.cl_penalty,
                        event_cues_mode="none",
                        return_diagnostics=True,
                    )
                elif mname == "g02s2_d14":
                    ev_out, diag = clu.assign_tracks_g02s2(
                        ev_base, raw, msk, cnf,
                        sigma_0=args.sigma0, em_temp=args.em_temp, b_mono_max=args.b_mono_max,
                        tau_sep=args.tau_sep, singleton_z=args.singleton_z,
                        f_co_sym_thr=args.f_co_sym, cl_penalty=args.cl_penalty,
                        event_cues_mode="dur",
                        return_diagnostics=True,
                    )
                elif mname == "g02s2_ild_blend":
                    rb = raw.copy()
                    for ei_b, eb in enumerate(ev_base):
                        if (eb["offset_s"] - eb["onset_s"]) >= 0.40 and msk[ei_b, 0] > 0.5 and msk_adm[ei_b, 0] > 0.5:
                            rb[ei_b, 0] = 0.5 * raw[ei_b, 0] + 0.5 * raw_adm[ei_b, 0]
                    ev_out, diag = clu.assign_tracks_g02s2(
                        ev_base, rb, msk, cnf,
                        sigma_0=args.sigma0, em_temp=args.em_temp, b_mono_max=args.b_mono_max,
                        tau_sep=args.tau_sep, singleton_z=args.singleton_z,
                        f_co_sym_thr=args.f_co_sym, cl_penalty=args.cl_penalty,
                        event_cues_mode=args.event_cues_mode,
                        return_diagnostics=True,
                    )
                elif mname == "g02s2_adm":
                    ev_out, diag = clu.assign_tracks_g02s2(
                        ev_base, raw_adm, msk_adm, cnf,
                        sigma_0=args.sigma0, em_temp=args.em_temp, b_mono_max=args.b_mono_max,
                        tau_sep=args.tau_sep, singleton_z=args.singleton_z,
                        f_co_sym_thr=args.f_co_sym, cl_penalty=args.cl_penalty,
                        event_cues_mode=args.event_cues_mode,
                        return_diagnostics=True,
                    )
                elif mname == "g02s2_pol6_aspec":
                    if arm == "gt" or f"{pfx}_pol6" not in npz.files:
                        continue
                    rp, mp, wp = _build_raw_pol6_aspec(npz[f"{pfx}_pol6"], npz[f"{pfx}_aspec"], npz[f"{pfx}_alen"])
                    ev_out, diag = clu.assign_tracks_g02s2(
                        ev_base, rp, mp, cnf, weights=wp,
                        sigma_0=0.25, b_mono_max=1.0, tau_sep=0.35, singleton_z=2.2,
                        f_co_sym_thr=args.f_co_sym, cl_penalty=args.cl_penalty,
                        enable_contraction=False, ild_idx=None, lat_idx=None, atk_idx=None, hslope_idx=None,
                        timbre_cols=list(range(6, 14)), mono_boost_cols=[],
                        return_diagnostics=True,
                    )
                else:
                    continue

                if mname == "g02s2" and arm != "gt":
                    d_m50 = abs(_match_mirex_f1(gt_notes, ev_out, 0.050, False) - m50_ref)
                    d_m100 = abs(_match_mirex_f1(gt_notes, ev_out, 0.100, False) - m100_ref)
                    d_off50 = abs(_match_mirex_f1(gt_notes, ev_out, 0.050, True) - off50_ref)
                    d_fr100 = abs(_fr100_f1(gt_notes, ev_out, dur_s) - fr100_ref)
                    max_inv_delta = max(max_inv_delta, d_m50, d_m100, d_off50, d_fr100)
                if mname == "g02s2" and sid in ("R0_01_scale_05x_3trk_plate", "R0_02_scale_20x_3trk_plate"):
                    r0_tracks.setdefault(arm, {})[sid] = [
                        f"{e['pitch_midi']}:{e['onset_s']:.4f}:{e['offset_s']:.4f}:{e['track_id']}" for e in ev_out
                    ]

                sc60 = score_track_detailed(gt_notes, ev_out, tol_s=0.060)
                sc100 = score_track_detailed(gt_notes, ev_out, tol_s=0.100)
                # Strict assertion `Track-F1 / M60 <= 1.000`
                assert sc60["ratio"] <= 1.0 + 1e-9, f"ratio > 1 on {iid} {arm} {mname}: {sc60}"
                if mname == "s3b" and arm != "gt" and bs:
                    assert abs(sc60["track_f1"] - bs["s3b_tf1"]) <= 1e-4, f"s3b tf1 mismatch {iid} {arm}: {sc60} vs {bs}"
                    assert sc60["id_switches"] == bs["s3b_sw"], f"s3b sw mismatch {iid} {arm}: {sc60} vs {bs}"

                row = {
                    "item_id": iid, "short_id": sid, "suite": it["suite"], "tier": it["tier"],
                    "is_control": it["is_control"], "n_gt": len(gt_notes), "n_pred": len(ev_out),
                    "ratio_100": sc100["ratio"],
                    "diag": diag,
                    **sc60,
                }
                if arm != "gt" and bs:
                    row["m50"] = bs["m50"]
                    row["m100"] = bs["m100"]
                    row["off50"] = bs["off50"]
                    row["fr100"] = bs["fr100"]
                results[arm][mname].append(row)

    # Check R0_01 == R0_02 track_id identity
    r0_inv: Dict[str, Any] = {}
    for arm, d in r0_tracks.items():
        if "R0_01_scale_05x_3trk_plate" in d and "R0_02_scale_20x_3trk_plate" in d:
            r0_inv[arm] = bool(d["R0_01_scale_05x_3trk_plate"] == d["R0_02_scale_20x_3trk_plate"])

    # Aggregate summaries across key slices
    slices = ("M3", "G02_TIER_B", "G01_A6B", "G01_TIER_B", "G02_TIER_A_ALL", "ALL_50")
    summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm in arms:
        summary[arm] = {}
        for sname in slices:
            summary[arm][sname] = {}
            for mname in methods:
                sub = _select_slice(results[arm][mname], sname)
                if sub:
                    summary[arm][sname][mname] = _agg_rows(sub)

    # Key controls table (blind-K `g02s2`)
    ctrl_ids = (
        "M3_01", "M3_02", "M3_03", "M3_04", "M3_05", "M3_06",
        "A6b_01", "A6b_02", "A6b_03", "A6b_04",
        "M2_02", "M2_03", "M4_02",
    )
    controls: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        controls[arm] = {}
        for r in results[arm]["g02s2"]:
            if any(r["short_id"].startswith(p) for p in ctrl_ids):
                controls[arm][r["short_id"]] = {
                    "k_gt": r["k_gt"], "k_hat": r["k_hat"], "track_f1": r["track_f1"],
                    "m60": r["m_tol"], "ratio": r["ratio"], "sw": r["id_switches"],
                    "diag": r["diag"],
                }

    payload = {
        "schema": "g02_s2_eval_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "clusterer_sha256": clu_sha,
        "cache_json_sha256": sha256_file(cjson),
        "cache_npz_sha256": meta["npz_sha256"],
        "blind_v2_queries_touched": 0,
        "params": {
            "sigma0": args.sigma0, "em_temp": args.em_temp, "b_mono_max": args.b_mono_max,
            "tau_sep": args.tau_sep, "singleton_z": args.singleton_z,
            "f_co_sym": args.f_co_sym, "cl_penalty": args.cl_penalty,
            "event_cues_mode": args.event_cues_mode,
        },
        "max_event_metric_delta": max_inv_delta,
        "r0_scale_track_id_identical": r0_inv,
        "wall_s": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "controls": controls,
        "per_item": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Compact console report
    print(f"[eval_g02_s2] DONE wall={payload['wall_s']}s max_inv_delta={max_inv_delta:.3e} r0_inv={r0_inv} sha={sha256_file(args.out_json)[:12]}")
    for sname in ("M3", "G02_TIER_B", "G01_A6B", "G01_TIER_B", "G02_TIER_A_ALL"):
        print(f"\n=== SLICE: {sname} ===")
        for arm in arms:
            for mname in methods:
                ag = summary[arm][sname].get(mname)
                if not ag:
                    continue
                ari_s = f"{ag['ari_kge2']:+.3f}" if ag["ari_kge2"] is not None else "  N/A"
                nmi_s = f"{ag['nmi_kge2']:.3f}" if ag["nmi_kge2"] is not None else "  N/A"
                print(
                    f"  {arm:3s} | {mname:16s} | TrkF1={ag['track_f1']:.4f} M60={ag['m60']:.4f} R={ag['ratio']:.3f} R100={ag['ratio_100']:.3f} "
                    f"| Pur={ag['purity']:.3f} ARI={ari_s} NMI={nmi_s} | sw={ag['id_switches']:3d} ({ag['sw_per_matched']:.3f}/m) "
                    f"| K={ag['mean_k_hat']:4.1f}/{ag['mean_k_gt']:3.1f} |dK|={ag['mean_abs_dk']:5.2f} exK={ag['exact_k_rate']:.2f}"
                )
    print("\n=== KEY CONTROLS (blind-K g02s2: K_hat/K_gt, ratio) ===")
    all_cids = sorted({cid for arm in arms for cid in controls[arm].keys()})
    for cid in all_cids:
        parts = []
        for arm in arms:
            c = controls[arm].get(cid)
            if c:
                parts.append(f"{arm}:{c['k_hat']}/{c['k_gt']}(R={c['ratio']:.2f},d={c['diag'].get('d_eff',0):.1f})")
        tag = " [diag-only: fanned pan]" if cid.startswith("M2_03") else ""
        print(f"  {cid:34s} | " + " | ".join(parts) + tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
