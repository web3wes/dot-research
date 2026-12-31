#!/usr/bin/env python3
"""
R71-Branch-G — Study S04 Zero-Query Stage 0b Decoupled Ablation (Director Entry 024)
====================================================================================
Lean (< 5 min CPU, 0 blind queries, 0 private files) zero-query ablation implementing
ALL 6 Director Entry 024 / Specialist (#145, #146, #148) surgical fixes:

  1. Strictly Single-Panel Conditional LOAO Calibration (`m_glob_cond` & `m_foc_cond`
     conditioned on `db_foc_trim > 0.01`, eliminating `db_foc_trim == 0` downward-ghost
     inflation of `tau_glob = 0.784` & `step2a_foc`, with ZERO cross-bank magic constants!).
  2. Singularity-Free Frozen-`g_all^*` Global Backward Guard (`dJ_bwd_frz`, `<0.4 ms`,
     10x faster, nested-cone >= 0, zero empty-mask singularity on downward octaves!).
  3. BOTH Parent-Arbitration Bug Fixes:
       (a) Wire `d_excl_trim > tau_excl_trim` (when `n_excl >= 2`),
       (b) Complete Parent Demotion Closure checking ALL eligible overtones
           `kc = chosen + delta` (`delta in {12,19,24,28,31}`), NOT just `kc in acc`!
  4. Singularity-Safe Post-Step-2B Backward Prune (`C1_foc_prune`) on `a in S_2a \\ {k1}`
     whenever Step-2B grows `|S|=2 -> |S|=3` (fixes `36_48 ti=13 -> [36,48,50]`).
  5. Optional Strictly Additive-Only `C3_addon` (shortlist <= 10 keys ONLY, ZERO veto
     on `C1_foc_prune`; Parsimony Rule: keep `E_long` ONLY IF >= +3 pairs/trios BOTH
     directions with 0 regressions on singles/EQ/true_high_20/extra_key).
  6. Complete Forensic Dumps: fixed marginal + joint top-10 worst `392` XB singles &
     `16` EQ singles, top-10 LOAO outliers (`new 4.152/2.273`), and exact true-vs-decoy
     candidate score vectors on all 10 Entry 024 diagnostic IDs!

Retired permanently in Stage 0 (dropped cleanly here): Probe 3 (`F-S04-P3`),
standalone `C2_comb`, `C1_notrim`, Step-2B `db_on_frz`, `C3a` veto & 49-key `comb` sweeps.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _tv in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_tv, "1")

import numpy as np

DOT_ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = DOT_ROOT / "R71-Branch-G" / "branch"
HANDOFF_ROOT = DOT_ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
S03_DIR = BRANCH_ROOT / "runs" / "S03_generative_eq_octaves"
S04_DIR = BRANCH_ROOT / "studies" / "S04_non_tbcr_residual"

sys.path.insert(0, str(S03_DIR))
sys.path.insert(0, str(S04_DIR))
import worker_s03 as w3  # noqa: E402
import stage0_s04_feasibility_audit as s04a  # noqa: E402

SR = w3.SR
REG_START = 498000
REG_END = 582000
LEN_REG = REG_END - REG_START
MIDI_LO = w3.MIDI_LO
MIDI_HI = w3.MIDI_HI
ALL_PITCHES = w3.ALL_PITCHES
N_KEYS = w3.N_KEYS
N_R1_BANDS = w3.N_R1_BANDS
R1_CENTERS = w3.R1_CENTERS
OVERTONE_DELTAS = s04a.OVERTONE_DELTAS
DISJOINT_PAIRS = s04a.DISJOINT_PAIRS
OCTAVE_PAIRS = s04a.OCTAVE_PAIRS
ALL_PUBLIC_PAIRS = s04a.ALL_PUBLIC_PAIRS


def sha256_file(path: Path) -> str:
    return s04a.sha256_file(path)


# =============================================================================
# 1. Fast Singularity-Free Frozen-`g_all^*` Backward Guard (`dJ_bwd_frz`)
# =============================================================================

def eval_m1_backward_guard_frz(
    V_3d: np.ndarray,
    fl: float,
    S_active: List[int],
    k2: int,
    W_for_fn,
    fit_all: Tuple[float, float, np.ndarray, np.ndarray, np.ndarray],
) -> float:
    """Singularity-free frozen-`g_all^*` global backward guard (`#148` §1, `< 0.4 ms`, 10x faster!).
    Computes `min_{a in S_active} [D_0.5(V_t || G_all^* (W_{S'\\{a}} w_{-a}^frz) + fl)
                                  - D_0.5(V_t || G_all^* (W_{S'} w_all^*) + fl)] / z_glob`.
    Strictly >= 0 (nested cones at identical fixed `g_all^*`), 0.5x-scale-invariant, and
    ZERO empty-mask singularity on downward octaves (`k1=52 -> [40, 52]`)!
    """
    S_new = list(S_active) + [k2]
    W_list = [W_for_fn(kb) for kb in S_new]
    col_counts = [W.shape[1] for W in W_list]
    offsets = []
    cur = 0
    for c in col_counts:
        offsets.append((cur, cur + c))
        cur += c

    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    w_all, g_all = fit_all[2], fit_all[3]
    g_flat = s04a._g_flat_from_g(g_all)
    W_all = np.concatenate(W_list, axis=1)
    l_all_raw = w3._beta_loss_raw_sum(V_t, g_flat * (W_all @ w_all) + fl)

    dmin = 1e9
    for idx_drop in range(len(S_active)):
        keep_W = [W_list[j] for j in range(len(S_new)) if j != idx_drop]
        keep_w = [w_all[offsets[j][0] : offsets[j][1]] for j in range(len(S_new)) if j != idx_drop]
        W_sub = np.concatenate(keep_W, axis=1)
        w_warm = np.maximum(np.concatenate(keep_w), 1e-15)
        l_sub_raw, _ = w3._fit_beta05_mm(V_t, W_sub * g_flat[:, None], fl, w_init=w_warm, max_iter=50, tol=1e-6)
        d = max(0.0, float((l_sub_raw - l_all_raw) / z_glob))
        if d < dmin:
            dmin = d
    return float(dmin)


def eval_single_member_leaveout_frz(
    V_3d: np.ndarray,
    fl: float,
    S_fin: List[int],
    drop_key: int,
    W_for_fn,
    fit_fin: Tuple[float, float, np.ndarray, np.ndarray, np.ndarray],
    U_drop_1d: np.ndarray,
) -> Tuple[float, float, float, int]:
    """Singularity-safe frozen-`g_fin^*` leave-one-out check for `drop_key in S_fin` (used for post-Step-2B
    backward prune when Step-2B grows `|S|=2 -> |S|=3`). Returns `(dJ_bwd_frz, db_foc_frz, db_foc_trim, n_u)`.
    """
    nb = N_R1_BANDS
    idx_drop = S_fin.index(drop_key)
    W_list = [W_for_fn(kb) for kb in S_fin]
    offsets = []
    cur = 0
    for W in W_list:
        offsets.append((cur, cur + W.shape[1]))
        cur += W.shape[1]

    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    w_fin, g_fin = fit_fin[2], fit_fin[3]
    g_flat = s04a._g_flat_from_g(g_fin)
    W_fin = np.concatenate(W_list, axis=1)
    Vh_fin = g_flat * (W_fin @ w_fin) + fl
    l_fin_raw = w3._beta_loss_raw_sum(V_t, Vh_fin)

    keep_W = [W_list[j] for j in range(len(S_fin)) if j != idx_drop]
    keep_w = [w_fin[offsets[j][0] : offsets[j][1]] for j in range(len(S_fin)) if j != idx_drop]
    W_sub = np.concatenate(keep_W, axis=1)
    w_warm = np.maximum(np.concatenate(keep_w), 1e-15)
    l_sub_raw, w_sub_frz = w3._fit_beta05_mm(V_t, W_sub * g_flat[:, None], fl, w_init=w_warm, max_iter=50, tol=1e-6)
    d_bwd = max(0.0, float((l_sub_raw - l_fin_raw) / z_glob))

    n_u = int(np.sum(U_drop_1d))
    if n_u < 2:
        return d_bwd, 0.0, 0.0, n_u

    Vh_sub_3d = (g_flat * (W_sub @ w_sub_frz) + fl).reshape(6, 3, 2 * nb)
    Vh_fin_3d = Vh_fin.reshape(6, 3, 2 * nb)
    Vt_3d = V_t.reshape(6, 3, 2 * nb)

    Vt_u = Vt_3d[:, :, U_drop_1d]
    sv_u = np.sqrt(Vt_u)
    sh_sub = np.sqrt(Vh_sub_3d[:, :, U_drop_1d])
    sh_fin = np.sqrt(Vh_fin_3d[:, :, U_drop_1d])
    loss_sub_b = np.sum(2.0 * ((sv_u - sh_sub) ** 2) / sh_sub, axis=(0, 1))
    loss_fin_b = np.sum(2.0 * ((sv_u - sh_fin) ** 2) / sh_fin, axis=(0, 1))
    z_reg = float(np.sum(sv_u)) + 0.15 * z_glob
    delta_b = (loss_sub_b - loss_fin_b) / max(z_reg, 1e-30)
    db_foc = max(0.0, float(np.sum(delta_b)))
    top_pos = float(np.max(np.maximum(delta_b, 0.0)))
    db_trim = max(0.0, db_foc - top_pos)
    return d_bwd, db_foc, db_trim, n_u


def eval_m1_step2a_fast(
    V_3d: np.ndarray,
    fl: float,
    W_S: np.ndarray,
    W_k2: np.ndarray,
    fit_S: Tuple[float, float, np.ndarray, np.ndarray, np.ndarray],
    U_1d: np.ndarray,
) -> Dict[str, Any]:
    """Fast `eval_m1_step2a_candidate` skipping `wS_frz` when `dJ_glob <= 0.03` (zero loss, ~25% faster)."""
    dJ_glob, fit_all = w3._eval_m1_h2(V_3d, fl, W_S, W_k2, fit_S_pre=fit_S, mu=w3.M1_MU)
    n_u = int(np.sum(U_1d))
    if n_u == 0 or dJ_glob <= 0.03:
        return {"dJ_glob": float(dJ_glob), "db_foc_frz": 0.0, "db_foc_trim": 0.0, "fit_all": fit_all, "n_u": n_u}
    nb = N_R1_BANDS
    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    w_all, g_all = fit_all[2], fit_all[3]
    g_all_flat = s04a._g_flat_from_g(g_all)
    nS = W_S.shape[1]
    _, wS_frz = w3._fit_beta05_mm(V_t, W_S * g_all_flat[:, None], fl, w_init=np.maximum(w_all[:nS], 1e-15), max_iter=50, tol=1e-6)
    W_all = np.concatenate([W_S, W_k2], axis=1)
    Vh_S_3d = (g_all_flat * (W_S @ wS_frz) + fl).reshape(6, 3, 2 * nb)
    Vh_all_3d = (g_all_flat * (W_all @ w_all) + fl).reshape(6, 3, 2 * nb)
    Vt_3d = V_t.reshape(6, 3, 2 * nb)
    Vt_u = Vt_3d[:, :, U_1d]
    sv_u = np.sqrt(Vt_u)
    sh_S = np.sqrt(Vh_S_3d[:, :, U_1d])
    sh_all = np.sqrt(Vh_all_3d[:, :, U_1d])
    loss_S_b = np.sum(2.0 * ((sv_u - sh_S) ** 2) / sh_S, axis=(0, 1))
    loss_all_b = np.sum(2.0 * ((sv_u - sh_all) ** 2) / sh_all, axis=(0, 1))
    z_reg = float(np.sum(sv_u)) + 0.15 * z_glob
    delta_b = (loss_S_b - loss_all_b) / max(z_reg, 1e-30)
    db_foc_frz = max(0.0, float(np.sum(delta_b)))
    top_pos = float(np.max(np.maximum(delta_b, 0.0)))
    db_foc_trim = max(0.0, db_foc_frz - top_pos)
    return {
        "dJ_glob": float(dJ_glob),
        "db_foc_frz": float(db_foc_frz),
        "db_foc_trim": float(db_foc_trim),
        "fit_all": fit_all,
        "n_u": n_u,
    }


def _shortlist_lean(
    s_mm: Dict[int, float],
    s_raw: Dict[int, float],
    S_active: List[int],
    coll_S: Set[int],
    bmask_S: np.ndarray,
    bmask_harm: Dict[int, np.ndarray],
) -> List[int]:
    """Lean shortlist: `Top-5(s_mm) U Top-1(s_raw)` + parent closure on top-2 (`#148` §3)
    + exact downward octaves `{a-12, a-24 : a in S_active}` (`#150` Mechanism B guarantee)."""
    pos_mm = [k for k, v in s_mm.items() if v > 0.0]
    top_mm = sorted(pos_mm, key=lambda k: s_mm[k], reverse=True)[:5]
    top_raw = sorted(s_raw.keys(), key=lambda k: s_raw[k], reverse=True)[:1]
    out = list(dict.fromkeys(top_mm + top_raw))
    for kc in top_mm[:2]:
        for d in OVERTONE_DELTAS:
            kp = kc - d
            if kp < MIDI_LO or kp in S_active or kp in coll_S or kp in out:
                continue
            if int(np.sum(bmask_harm[kp] & ~bmask_S)) >= 2:
                out.append(kp)
    for ka in S_active:
        for d in (12, 24):
            kd = ka - d
            if kd < MIDI_LO or kd in S_active or kd in coll_S or kd in out:
                continue
            if int(np.sum(bmask_harm[kd] & ~bmask_S)) >= 2:
                out.append(kd)
    return out


# =============================================================================
# 2. Strictly Single-Panel Conditional LOAO Calibration + Outlier Forensics
# =============================================================================

def calibrate_s04b_panel(cal: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly single-panel conditional LOAO calibration (`0` blind queries, ZERO cross-bank constants!).
    Logs both unconditional and `db_foc_trim > 0.01`-conditioned maxima PLUS top-10 LOAO outlier rows
    (directly resolving Director Entry 024 Defect #1: `new` `4.152/2.273` & `2.57x` `step2a_foc` asymmetry!).
    """
    t0 = time.perf_counter()
    by_lbl = cal["by_lbl"]
    cmap_k = cal["cmap_k"]
    sf_enr = cal["sf_enr"]
    W_r1 = cal["W_r1"]
    bases_k = cal["bases_k"]
    views_enr = cal["views_enr"]
    bmask_full = cal["bmask_full"]
    coll_upper = cal["coll_upper"]

    bmask_harm, b_med_k = s04a.build_pure_harmonic_masks_and_stiffness(cal)
    W_base = {k: W_r1[k][:, bases_k[k]] for k in ALL_PITCHES}

    def _keep_disj(k: int, forb: Set[int]) -> List[int]:
        return [p for p in range(10) if not (cmap_k[k][p] & forb)]

    def _row_st(k: int, pos: int) -> str:
        cset = cmap_k[k][pos]
        if len(cset) == 1:
            return "base_stereo" if sf_enr[by_lbl[(k,)][pos]] >= 1e-10 else "base_mono"
        bl = sorted(cset)
        s0 = sf_enr[by_lbl[(k,)][bl[0]]] >= 1e-10
        s1 = sf_enr[by_lbl[(k,)][bl[1]]] >= 1e-10
        return "cross_linked" if s0 != s1 else "same_inst"

    m_glob_uncond: List[float] = []
    m_foc_uncond: List[float] = []
    m_trim: List[float] = []
    m_glob_cond: List[float] = []
    m_foc_cond: List[float] = []
    m_foc_dn_oct: List[float] = []
    m_excl: List[float] = []
    m_excl_trim: List[float] = []
    loao_outliers_foc: List[Dict[str, Any]] = []
    loao_outliers_trim: List[Dict[str, Any]] = []
    loao_outliers_cond: List[Dict[str, Any]] = []
    loao_outliers_dn_oct: List[Dict[str, Any]] = []

    for k in ALL_PITCHES:
        for pos, idx in enumerate(by_lbl[(k,)]):
            st = _row_st(k, pos)
            if st == "same_inst":
                continue
            vq = views_enr[idx]
            v3 = vq["r1_bands"]
            fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
            W1_c = W_r1[k][:, _keep_disj(k, cmap_k[k][pos])]
            S_act = [k]
            coll_S = coll_upper[k]
            bmask_S = bmask_full[k]

            fit_S = w3._fit_m1_cos6(v3, W1_c, fl)
            s_mm, s_raw = s04a.screen_residual_49keys(
                v3, fl, W1_c, fit_S, S_act, coll_S, bmask_S, bmask_harm, lambda kk: W_base[kk]
            )
            cands = _shortlist_lean(s_mm, s_raw, S_act, coll_S, bmask_S, bmask_harm)

            evals: Dict[int, Dict[str, Any]] = {}
            for k2 in cands:
                U_1d = bmask_harm[k2] & ~bmask_S
                evals[k2] = eval_m1_step2a_fast(v3, fl, W1_c, W_r1[k2], fit_S, U_1d)

            top2 = sorted(evals.keys(), key=lambda z: evals[z]["dJ_glob"], reverse=True)[:2]
            for kc in top2:
                for d in OVERTONE_DELTAS:
                    kp = kc - d
                    if kp < MIDI_LO or kp == k or kp in coll_S or kp in evals:
                        continue
                    U_p = bmask_harm[kp] & ~bmask_S
                    if int(np.sum(U_p)) >= 2:
                        evals[kp] = eval_m1_step2a_fast(v3, fl, W1_c, W_r1[kp], fit_S, U_p)

            qg, qf, qt = 0.0, 0.0, 0.0
            qg_c, qf_c, qf_dn = 0.0, 0.0, 0.0
            best_foc_rec: Optional[Dict[str, Any]] = None
            best_trim_rec: Optional[Dict[str, Any]] = None
            best_cond_rec: Optional[Dict[str, Any]] = None
            best_dn_rec: Optional[Dict[str, Any]] = None

            for k2, ev in evals.items():
                dg, df, dt = ev["dJ_glob"], ev["db_foc_frz"], ev["db_foc_trim"]
                if dg > qg:
                    qg = dg
                if df > qf:
                    qf = df
                    best_foc_rec = {"k": k, "pos": pos, "st": st, "k2": k2, "dJ_glob": round(dg, 4), "db_foc": round(df, 4), "db_trim": round(dt, 4)}
                if dt > qt:
                    qt = dt
                    best_trim_rec = {"k": k, "pos": pos, "st": st, "k2": k2, "dJ_glob": round(dg, 4), "db_foc": round(df, 4), "db_trim": round(dt, 4)}
                # Conditional on db_foc_trim > 0.01 (excludes masked-band downward ghosts!)
                if dt > 0.01:
                    if dg > qg_c:
                        qg_c = dg
                        best_cond_rec = {"k": k, "pos": pos, "st": st, "k2": k2, "dJ_glob": round(dg, 4), "db_foc": round(df, 4), "db_trim": round(dt, 4)}
                    if df > qf_c:
                        qf_c = df
                # Dedicated single-panel downward-octave sub-harmonic null (`#150` Mechanism B)
                if (k - k2) in (12, 24):
                    if df > qf_dn:
                        qf_dn = df
                        best_dn_rec = {"k": k, "pos": pos, "st": st, "k2": k2, "dJ_glob": round(dg, 4), "db_foc": round(df, 4), "db_trim": round(dt, 4)}

            # Symmetric parent-exclusive calibration across top-2 evaluated candidates
            qex, qex_t = 0.0, 0.0
            for kc in top2:
                for d in OVERTONE_DELTAS:
                    kp = kc - d
                    if kp in evals:
                        m_ex = bmask_harm[kp] & ~(bmask_S | bmask_full[kc])
                        dex, dex_t = s04a.eval_frozen_parent_excl(
                            v3, fl, W1_c, W_r1[kp], W_r1[kc], evals[kc]["fit_all"], m_ex, fit_kp=evals[kp]["fit_all"]
                        )
                        if dex > qex:
                            qex = dex
                        if dex_t > qex_t:
                            qex_t = dex_t

            m_glob_uncond.append(qg)
            m_foc_uncond.append(qf)
            m_trim.append(qt)
            m_glob_cond.append(qg_c)
            m_foc_cond.append(qf_c)
            m_foc_dn_oct.append(qf_dn)
            m_excl.append(qex)
            m_excl_trim.append(qex_t)
            if best_foc_rec is not None:
                loao_outliers_foc.append(best_foc_rec)
            if best_trim_rec is not None:
                loao_outliers_trim.append(best_trim_rec)
            if best_cond_rec is not None:
                loao_outliers_cond.append(best_cond_rec)
            if best_dn_rec is not None:
                loao_outliers_dn_oct.append(best_dn_rec)

    def _stats(arr: List[float], floor: float = 0.05) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        pos = a[a > 0.0]
        p95 = float(np.percentile(a, 95))
        p98 = float(np.percentile(a, 98))
        mx = float(np.max(a))
        p75_pos = float(np.percentile(pos, 75)) if pos.size > 0 else 0.0
        p90_pos = float(np.percentile(pos, 90)) if pos.size > 0 else 0.0
        p95_pos = float(np.percentile(pos, 95)) if pos.size > 0 else 0.0
        # Zero-collapse, outlier-immune strictly single-panel conditional threshold:
        # max(p98_all, p75_pos) * 1.50 (never collapses to 0.05 when P(dt>0.01) <= 5%
        # AND ignores 1-2 single-key LOAO outliers!)
        cond_q = max(p98, p75_pos)
        return {
            "p95": round(p95, 6),
            "p98": round(p98, 6),
            "p75_pos": round(p75_pos, 6),
            "p90_pos": round(p90_pos, 6),
            "p95_pos": round(p95_pos, 6),
            "max": round(mx, 6),
            "p95x150": round(max(floor, p95 * 1.50), 6),
            "p98x150": round(max(floor, p98 * 1.50), 6),
            "cond_qx150": round(max(floor, cond_q * 1.50), 6),
            "max125": round(max(floor, mx * 1.25), 6),
            "n_pos": int(pos.size),
            "n": len(arr),
        }

    loao_outliers_foc.sort(key=lambda r: r["db_foc"], reverse=True)
    loao_outliers_trim.sort(key=lambda r: r["db_trim"], reverse=True)
    loao_outliers_cond.sort(key=lambda r: r["dJ_glob"], reverse=True)
    loao_outliers_dn_oct.sort(key=lambda r: r["db_foc"], reverse=True)

    return {
        "bmask_harm": bmask_harm,
        "b_med_k": b_med_k,
        "W_base": W_base,
        "step2a_glob_uncond": _stats(m_glob_uncond, floor=0.05),
        "step2a_glob_cond": _stats(m_glob_cond, floor=0.05),
        "step2a_foc_uncond": _stats(m_foc_uncond, floor=0.05),
        "step2a_foc_cond": _stats(m_foc_cond, floor=0.05),
        "step2a_foc_dn_oct": _stats(m_foc_dn_oct, floor=0.50),
        "step2a_trim": _stats(m_trim, floor=0.05),
        "parent_excl": _stats(m_excl, floor=0.05),
        "parent_excl_trim": _stats(m_excl_trim, floor=0.015),
        "loao_top10_foc": loao_outliers_foc[:10],
        "loao_top10_trim": loao_outliers_trim[:10],
        "loao_top10_cond_glob": loao_outliers_cond[:10],
        "loao_top10_dn_oct": loao_outliers_dn_oct[:10],
        "cal_time_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 3. Clean Decoupled Inference Engine (`C0_s03`, `C1_foc`, `C1_foc_prune`, `C3_addon`)
# =============================================================================

def infer_s04b_arms(
    seg84: np.ndarray,
    cal: Dict[str, Any],
    cal_s03: Dict[str, Any],
    cal_s04b: Dict[str, Any],
    vq_pre: Optional[Dict[str, Any]] = None,
    keep_override: Optional[Dict[int, List[int]]] = None,
    record_diag: bool = False,
) -> Dict[str, Any]:
    """Run Step-0/Step-1 (`M0`), then evaluate `C0_s03`, `C1_p95c` (`p95x150` check), `C1_foc`
    (primary `cond_qx150 = max(p98_all, p75_pos)*1.50` + `#150` Mechanism B downward-octave + BOTH parent fixes),
    `C1_foc_prune` (`C1_foc` + singularity-safe post-Step-2B prune), and strictly additive-only `C3_addon`.
    """
    arms = ("C0_s03", "C1_p95c", "C1_foc", "C1_foc_prune", "C3_addon")
    rms_q, sf_q = w3._rms_and_side_frac(seg84)
    vq = vq_pre if vq_pre is not None else w3.extract_rcasa_views(seg84, check_inv=False)[0]
    if rms_q == 0.0:
        return {a: [] for a in arms} | {"k1": None, "s2a": {a: [] for a in arms}, "max_step2a": {}, "cand_diag": []}

    # Unmodified S02/S03 Step-0 & Step-1 (`M0`)
    tb_o, tb_h1 = {}, {}
    for c in ALL_PITCHES:
        tb_o[c], tb_h1[c] = w3._dual_fine_tbcr_step1(vq, c)
    tbcr_odd_th = cal["tbcr_odd_th"]
    tbcr_h1_th = cal["tbcr_h1_th"]
    feas = [c for c in ALL_PITCHES if tb_h1[c] >= tbcr_h1_th and tb_o[c] >= tbcr_odd_th]
    if not feas:
        return {a: [] for a in arms} | {"k1": None, "s2a": {a: [] for a in arms}, "max_step2a": {}, "cand_diag": []}

    W_r1 = cal["W_r1"]
    W_r1_m = cal["W_r1_m"]
    W_base = cal_s04b["W_base"]

    def _W_for(k: int, mean_mode: bool = False) -> np.ndarray:
        Wm = W_r1_m[k] if mean_mode else W_r1[k]
        if keep_override and k in keep_override:
            return Wm[:, keep_override[k]]
        return Wm

    def _W_base_for(k: int) -> np.ndarray:
        if keep_override and k in keep_override:
            return W_r1[k][:, keep_override[k]]
        return W_base[k]

    v3 = vq["r1_bands"]
    fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
    tv_m = np.mean(v3, axis=1).reshape(-1) + fl
    z_m = max(float(np.sum(np.sqrt(tv_m))), 1e-30)
    scr = {c: w3._fit_beta05_mm(tv_m, _W_for(c, True), fl, max_iter=35, tol=1e-4)[0] / z_m for c in feas}
    top8 = sorted(feas, key=lambda c: scr[c])[:8]
    tv_f = v3.reshape(-1) + fl
    z_f = max(float(np.sum(np.sqrt(tv_f))), 1e-30)
    exact_s = {c: w3._fit_beta05_mm(tv_f, _W_for(c, False), fl, max_iter=100, tol=1e-6)[0] / z_f for c in top8}
    best_s1 = min(exact_s.values())
    tied_s1 = [c for c, v in exact_s.items() if (v - best_s1) <= 1e-10]
    if len(tied_s1) > 1:
        return {a: [-1] for a in arms} | {"k1": -1, "s2a": {a: [-1] for a in arms}, "max_step2a": {}, "cand_diag": []}
    k1 = tied_s1[0]

    ivs_full = cal["ivs_full"]
    bmask_full = cal["bmask_full"]
    coll_upper = cal["coll_upper"]
    bmask_harm = cal_s04b["bmask_harm"]
    b_med_k = cal_s04b["b_med_k"]

    # Strictly single-panel conditional thresholds (ZERO cross-bank magic constants!)
    tau_glob_uncond = cal_s04b["step2a_glob_uncond"]["p95x150"]
    tau_glob_p95 = cal_s04b["step2a_glob_cond"]["p95x150"]
    tau_foc_p95 = cal_s04b["step2a_foc_cond"]["p95x150"]
    tau_glob_cq = cal_s04b["step2a_glob_cond"]["cond_qx150"]
    tau_foc_cq = cal_s04b["step2a_foc_cond"]["cond_qx150"]
    tau_foc_dn_oct = cal_s04b["step2a_foc_dn_oct"]["p98x150"]
    tau_trim = cal_s04b["step2a_trim"]["p95x150"]
    tau_excl = cal_s04b["parent_excl"]["p95x150"]
    tau_excl_trim = cal_s04b["parent_excl_trim"]["p95x150"]

    # C0: exact S03 control
    _, _, sc_s03, _ = w3.infer_query_s03(seg84, cal, cal_s03, keep_override=keep_override, check_inv=False, vq_pre=vq)
    c0_pred = [MIDI_LO + j for j in range(N_KEYS) if sc_s03[j] > 0.0]

    eval_cache: Dict[Tuple[int, ...], Dict[str, Any]] = {}

    def _get_bundle(S_act: List[int]) -> Dict[str, Any]:
        key = tuple(sorted(S_act))
        if key in eval_cache:
            return eval_cache[key]
        ivs_S = [iv for ka in S_act for iv in ivs_full[ka]]
        bmask_S = np.zeros(2 * N_R1_BANDS, dtype=bool)
        coll_S: Set[int] = set()
        for ka in S_act:
            bmask_S |= bmask_full[ka]
            coll_S |= coll_upper[ka]
        W_S = np.concatenate([_W_for(ka, False) for ka in S_act], axis=1)
        fit_S = w3._fit_m1_cos6(v3, W_S, fl)
        s_mm, s_raw = s04a.screen_residual_49keys(v3, fl, W_S, fit_S, S_act, coll_S, bmask_S, bmask_harm, _W_base_for)
        cands = _shortlist_lean(s_mm, s_raw, S_act, coll_S, bmask_S, bmask_harm)
        ev_map: Dict[int, Dict[str, Any]] = {}
        for k2 in cands:
            U_1d = bmask_harm[k2] & ~bmask_S
            ev_map[k2] = eval_m1_step2a_fast(v3, fl, W_S, _W_for(k2, False), fit_S, U_1d)
        top2 = sorted(ev_map.keys(), key=lambda z: ev_map[z]["dJ_glob"], reverse=True)[:2]
        for kc in top2:
            for d in OVERTONE_DELTAS:
                kp = kc - d
                if kp < MIDI_LO or kp in S_act or kp in coll_S or kp in ev_map:
                    continue
                U_p = bmask_harm[kp] & ~bmask_S
                if int(np.sum(U_p)) >= 2:
                    ev_map[kp] = eval_m1_step2a_fast(v3, fl, W_S, _W_for(kp, False), fit_S, U_p)
        bd = {
            "ivs_S": ivs_S, "bmask_S": bmask_S, "coll_S": coll_S,
            "W_S": W_S, "fit_S": fit_S, "ev_map": ev_map,
            "bwd_cache": {}, "excl_cache": {}, "comb_cache": {},
        }
        eval_cache[key] = bd
        return bd

    def _run_step2a(
        tau_glob: float,
        tau_foc: float,
        allow_elong_addon: bool,
        capture_meta: bool = False,
    ) -> Tuple[List[int], Dict[str, Any], List[Dict[str, Any]]]:
        S_act = [k1]
        max_iter0: Dict[str, Any] = {}
        cand_diag: List[Dict[str, Any]] = []

        while len(S_act) < 3:
            bd = _get_bundle(S_act)
            ev_map = bd["ev_map"]
            bmask_S = bd["bmask_S"]
            coll_S = bd["coll_S"]
            ivs_S = bd["ivs_S"]
            W_S = bd["W_S"]
            fit_S = bd["fit_S"]

            def _ensure_ev(kk: int) -> Optional[Dict[str, Any]]:
                if kk in ev_map:
                    return ev_map[kk]
                U_k = bmask_harm[kk] & ~bmask_S
                if int(np.sum(U_k)) < 2:
                    return None
                ev_map[kk] = eval_m1_step2a_fast(v3, fl, W_S, _W_for(kk, False), fit_S, U_k)
                return ev_map[kk]

            def _get_bwd(kk: int) -> float:
                if kk not in bd["bwd_cache"]:
                    bd["bwd_cache"][kk] = eval_m1_backward_guard_frz(
                        v3, fl, S_act, kk, lambda z: _W_for(z, False), ev_map[kk]["fit_all"]
                    )
                return bd["bwd_cache"][kk]

            def _passes_base(kk: int) -> bool:
                ev = ev_map[kk]
                # Standard decoupled focused gate (requires multi-band db_foc_trim)
                if ev["db_foc_frz"] > tau_foc and ev["db_foc_trim"] > tau_trim and ev["dJ_glob"] > tau_glob:
                    if _get_bwd(kk) > tau_glob:
                        return True
                # `#150` Mechanism B: pure-sine `pp` MK-80 downward-octave bypass
                # (when `ka in S_act` masks all even harmonics of `kk = ka - 12 / -24`, unmasked energy lives in `h=1`)
                if any((ka - kk) in (12, 24) for ka in S_act):
                    if ev["dJ_glob"] > tau_glob_uncond and ev["db_foc_frz"] > tau_foc_dn_oct:
                        if _get_bwd(kk) > tau_glob_uncond:
                            return True
                return False

            # Capture exact iter-0 marginal & joint maxima for the fixed xb_single_ceilings logger!
            if capture_meta and len(S_act) == 1 and not max_iter0:
                mg_u, mf_u, mt_u = 0.0, 0.0, 0.0
                mg_j, mf_j, mt_j, mb_j, best_jk = 0.0, 0.0, 0.0, 0.0, -1
                mf_dn = 0.0
                for kk, ev in ev_map.items():
                    dg, df, dt = ev["dJ_glob"], ev["db_foc_frz"], ev["db_foc_trim"]
                    if dg > mg_u:
                        mg_u = dg
                    if df > mf_u:
                        mf_u = df
                    if dt > mt_u:
                        mt_u = dt
                    if (k1 - kk) in (12, 24) and df > mf_dn:
                        mf_dn = df
                    if dt > 0.01:
                        if df > mf_j:
                            mf_j = df
                        if dt > mt_j:
                            mt_j = dt
                        if dg > mg_j:
                            mg_j = dg
                            best_jk = kk
                if best_jk >= 0:
                    mb_j = _get_bwd(best_jk)
                max_iter0 = {
                    "dJ_glob_uncond": mg_u, "db_foc_uncond": mf_u, "db_trim": mt_u,
                    "dJ_glob_cond": mg_j, "db_foc_cond": mf_j, "db_trim_cond": mt_j,
                    "dJ_bwd_cond": mb_j, "db_foc_dn_oct": mf_dn, "best_k2_cond": best_jk,
                }

            if capture_meta and record_diag and len(S_act) == 1:
                for kk in sorted(ev_map.keys(), key=lambda z: ev_map[z]["dJ_glob"], reverse=True)[:8]:
                    ev = ev_map[kk]
                    cand_diag.append({
                        "k2": kk, "dJ_glob": round(ev["dJ_glob"], 4),
                        "db_foc": round(ev["db_foc_frz"], 4), "db_trim": round(ev["db_foc_trim"], 4),
                        "dJ_bwd_frz": round(_get_bwd(kk), 4), "n_u": ev["n_u"],
                    })

            acc = [kk for kk in ev_map if _passes_base(kk)]

            # Strictly additive-only C3_addon: runs ONLY if C1_foc accepted NOTHING, strictly on <= 10 shortlist!
            if (not acc) and allow_elong_addon:
                tg_add = max(0.05, 0.70 * tau_glob)
                tf_add = max(0.05, 0.70 * tau_foc)
                tt_add = max(0.035, 0.70 * tau_trim)
                for kk, ev in ev_map.items():
                    if ev["dJ_glob"] > tg_add and ev["db_foc_frz"] > tf_add and ev["db_foc_trim"] > tt_add:
                        if kk not in bd["comb_cache"]:
                            bd["comb_cache"][kk] = s04a.compute_elong_residual_comb(vq, kk, ivs_S, B_med=b_med_k[kk])["comb_all_e2"]
                        if bd["comb_cache"][kk] >= 8.0 and _get_bwd(kk) > tg_add:
                            acc.append(kk)

            if not acc:
                break

            def _excl_pair(kp: int, kc: int) -> Tuple[float, float, int]:
                pk = (kp, kc)
                if pk not in bd["excl_cache"]:
                    m_ex = bmask_harm[kp] & ~(bmask_S | bmask_full[kc])
                    n_ex = int(np.sum(m_ex))
                    dex, dex_t = s04a.eval_frozen_parent_excl(
                        v3, fl, W_S, _W_for(kp, False), _W_for(kc, False),
                        ev_map[kc]["fit_all"], m_ex, fit_kp=ev_map[kp]["fit_all"]
                    )
                    bd["excl_cache"][pk] = (dex, dex_t, n_ex)
                return bd["excl_cache"][pk]

            def _parent_supported(kp: int, kc: int) -> bool:
                dex, dex_t, n_ex = _excl_pair(kp, kc)
                if dex <= tau_excl:
                    return False
                if n_ex >= 2 and dex_t <= tau_excl_trim:
                    return False
                return True

            # Fix #3: Complete Parent Demotion Closure (`#148` §2, checking ALL eligible overtones `kc = chosen + delta`!)
            remaining = list(acc)
            chosen: Optional[int] = None
            while remaining:
                win_k, tied_k, _ = w3._select_winner_or_tie([(ev_map[kk]["dJ_glob"], kk) for kk in remaining])
                if tied_k or win_k is None:
                    chosen = None
                    break

                # Check EVERY eligible overtone `kc = win_k + delta` (NOT just `kc in acc`!)
                ov_rivals = []
                for d in OVERTONE_DELTAS:
                    kc = win_k + d
                    if kc > MIDI_HI or kc in S_act or kc in coll_S:
                        continue
                    ev_c = _ensure_ev(kc)
                    if ev_c is None:
                        continue
                    # Rival overtone if it either passed or carries meaningful focused/global support
                    if (kc in remaining) or (ev_c["db_foc_frz"] > 0.5 * tau_foc) or (ev_c["dJ_glob"] > 0.5 * ev_map[win_k]["dJ_glob"]):
                        ov_rivals.append(kc)

                demoted_to: Optional[int] = None
                failed_parent = False
                if ov_rivals:
                    # Prefer strongest passing rival overtone, else strongest rival by db_foc_frz
                    passing_ovs = [kc for kc in ov_rivals if kc in remaining]
                    best_ov = max(passing_ovs, key=lambda z: ev_map[z]["dJ_glob"]) if passing_ovs else max(ov_rivals, key=lambda z: ev_map[z]["db_foc_frz"])
                    if not _parent_supported(win_k, best_ov):
                        failed_parent = True
                        if best_ov in remaining:
                            demoted_to = best_ov
                        elif _passes_base(best_ov):
                            demoted_to = best_ov

                if failed_parent:
                    if demoted_to is not None:
                        chosen = demoted_to
                        break
                    # Drop unsupported phantom parent and re-pick from remaining `acc`!
                    remaining = [kk for kk in remaining if kk != win_k]
                    continue

                # Case B: Parent Promotion — if `win_k = kc` has accepting parent `kp in remaining` with exclusive proof & J(kp)<=J(kc)
                valid_parents = []
                for kp in remaining:
                    if (win_k - kp) in OVERTONE_DELTAS:
                        if _parent_supported(kp, win_k) and (ev_map[kp]["fit_all"][0] <= ev_map[win_k]["fit_all"][0] + 1e-9):
                            valid_parents.append(kp)
                chosen = min(valid_parents) if valid_parents else win_k
                break

            if chosen is None:
                break
            S_act.append(chosen)

        S_act = s04a._redisambiguate_midpoint_octave(vq, sf_q, v3, fl, S_act, cal, cal_s03, lambda kk: _W_for(kk, False))
        return sorted(S_act), max_iter0, cand_diag

    def _run_step2b_and_prune(S_2a: List[int], tau_glob: float, tau_foc: float, do_prune: bool) -> List[int]:
        # Run exact S03 Step-2B untouched
        S_fin = s04a._run_step2b_s03(vq, sf_q, v3, fl, S_2a, cal, cal_s03, {"bmask_harm": bmask_harm, "step2b_on2": {"p95x150": 0.0}, "step2b_on4": {"p95x150": 0.0}}, lambda kk: _W_for(kk, False), use_ontarget_guard=False)
        if not do_prune or len(S_2a) != 2 or len(S_fin) != 3:
            return S_fin
        # Singularity-safe post-Step-2B backward prune on `a in S_2a \ {k1}` (`#145` Fix #3 / Entry 024)
        a_key = [ka for ka in S_2a if ka != k1][0]
        W_fin = np.concatenate([_W_for(kb, False) for kb in S_fin], axis=1)
        fit_fin = w3._fit_m1_cos6(v3, W_fin, fl)
        bmask_rest = np.zeros(2 * N_R1_BANDS, dtype=bool)
        for kb in S_fin:
            if kb != a_key:
                bmask_rest |= bmask_full[kb]
        U_a = bmask_harm[a_key] & ~bmask_rest
        d_bwd, db_f, db_t, n_u = eval_single_member_leaveout_frz(v3, fl, S_fin, a_key, lambda z: _W_for(z, False), fit_fin, U_a)
        keep_std = (d_bwd > tau_glob) and (n_u < 2 or (db_f > tau_foc and db_t > tau_trim))
        is_dn_oct = any((kb - a_key) in (12, 24) for kb in S_fin if kb != a_key)
        keep_dn = is_dn_oct and (d_bwd > tau_glob_uncond) and (n_u < 2 or db_f > tau_foc_dn_oct)
        if not (keep_std or keep_dn):
            return sorted([kb for kb in S_fin if kb != a_key])
        return S_fin

    s2a_p95, _, _ = _run_step2a(tau_glob_p95, tau_foc_p95, allow_elong_addon=False, capture_meta=False)
    c1_p95c = _run_step2b_and_prune(s2a_p95, tau_glob_p95, tau_foc_p95, do_prune=True)

    s2a_c1, max_s2a, cand_diag = _run_step2a(tau_glob_cq, tau_foc_cq, allow_elong_addon=False, capture_meta=True)
    c1_foc = _run_step2b_and_prune(s2a_c1, tau_glob_cq, tau_foc_cq, do_prune=False)
    c1_foc_prune = _run_step2b_and_prune(s2a_c1, tau_glob_cq, tau_foc_cq, do_prune=True)

    s2a_c3, _, _ = _run_step2a(tau_glob_cq, tau_foc_cq, allow_elong_addon=True, capture_meta=False)
    c3_addon = _run_step2b_and_prune(s2a_c3, tau_glob_cq, tau_foc_cq, do_prune=True)

    return {
        "k1": k1,
        "C0_s03": c0_pred,
        "C1_p95c": c1_p95c,
        "C1_foc": c1_foc,
        "C1_foc_prune": c1_foc_prune,
        "C3_addon": c3_addon,
        "s2a": {"C0_s03": c0_pred, "C1_p95c": s2a_p95, "C1_foc": s2a_c1, "C1_foc_prune": s2a_c1, "C3_addon": s2a_c3},
        "max_step2a": max_s2a,
        "cand_diag": cand_diag,
    }


# =============================================================================
# 4. Mandatory Unit Self-Test (`--selftest`: 0.5x invariance + Downward Octave `dJ_bwd_frz`)
# =============================================================================

def run_selftest() -> None:
    t0 = time.perf_counter()
    t = np.arange(LEN_REG, dtype=np.float64) / float(SR)
    env = np.where(t < 0.75, np.exp(-1.5 * t), np.exp(-1.5 * 0.75) * np.exp(-12.0 * np.maximum(0.0, t - 0.75)))

    def _synth(midi: int, amp: float, stereo: bool) -> np.ndarray:
        f0 = w3.midi_to_hz(midi)
        sl, sr = np.zeros_like(t), np.zeros_like(t)
        for h in range(1, 11):
            if h * f0 > 4600.0:
                break
            a = amp / (h ** 1.1)
            pl = 2.0 * np.pi * h * f0 * t + 0.1 * h
            pr = pl + (0.5 if stereo else 0.0)
            sl += a * np.sin(pl)
            sr += a * np.sin(pr)
        return np.stack([sl * env, sr * env], axis=1)

    # Downward-octave unit test (`k1 = 52 ff CL`, `k2 = 40 pp MK`, `-14 dB`!)
    # Proves `dJ_bwd_frz` has ZERO empty-mask singularity (unlike unmasked `db_bwd_foc == 0`!)
    seg_52 = _synth(52, 0.25, stereo=False)
    seg_40 = _synth(40, 0.05, stereo=True)
    mix = seg_52 + seg_40
    mix_half = 0.5 * mix

    v_52 = w3.extract_rcasa_views(seg_52, check_inv=False)[0]["r1_bands"].reshape(-1, 1)
    v_40 = w3.extract_rcasa_views(seg_40, check_inv=False)[0]["r1_bands"].reshape(-1, 1)
    v3_1 = w3.extract_rcasa_views(mix, check_inv=False)[0]["r1_bands"]
    v3_2 = w3.extract_rcasa_views(mix_half, check_inv=False)[0]["r1_bands"]
    fl1 = max(float(np.mean(v3_1[2])) * 1e-4, 1e-12)
    fl2 = max(float(np.mean(v3_2[2])) * 1e-4, 1e-12)
    W_map = {52: v_52, 40: v_40}

    fit_s1 = w3._fit_m1_cos6(v3_1, v_52, fl1)
    fit_s2 = w3._fit_m1_cos6(v3_2, v_52, fl2)
    bm_52 = np.zeros(2 * N_R1_BANDS, dtype=bool)
    bm_40 = np.zeros(2 * N_R1_BANDS, dtype=bool)
    f52 = w3.midi_to_hz(52)
    f40 = w3.midi_to_hz(40)
    for h in range(1, 11):
        if h * f52 <= 4600.0:
            bm_52[int(np.argmin(np.abs(R1_CENTERS - h * f52)))] = True
    # Full harmonic mask for lower octave 40 up to 4600 Hz (mirrors bmask_full[40]!)
    h = 1
    while h * f40 <= 4600.0:
        bm_40[int(np.argmin(np.abs(R1_CENTERS - h * f40)))] = True
        h += 1
    U_40_given_52 = bm_40 & ~bm_52
    # Confirm U_52_given_40 IS EMPTY (exact trap caught by #148!)
    assert int(np.sum(bm_52 & ~bm_40)) == 0, "Expected U(52|{40}) to be empty for downward-octave test!"

    ev1 = eval_m1_step2a_fast(v3_1, fl1, v_52, v_40, fit_s1, U_40_given_52)
    ev2 = eval_m1_step2a_fast(v3_2, fl2, v_52, v_40, fit_s2, U_40_given_52)
    bwd1 = eval_m1_backward_guard_frz(v3_1, fl1, [52], 40, lambda kk: W_map[kk], ev1["fit_all"])
    bwd2 = eval_m1_backward_guard_frz(v3_2, fl2, [52], 40, lambda kk: W_map[kk], ev2["fit_all"])
    assert abs(bwd1 - bwd2) < 1e-9, f"dJ_bwd_frz 0.5x scale diff: {bwd1} vs {bwd2}"
    assert bwd1 > 1.0, f"Downward octave dJ_bwd_frz must stay strongly positive despite empty U(52|{{40}}): {bwd1}"

    # Verify `#150` Mechanism B pure-sine `pp` downward octave (`k1=64 ff`, `k2=52` pure h=1 sine!)
    seg_64 = _synth(64, 0.25, stereo=False)
    f52_s = w3.midi_to_hz(52)
    s52_sine = 0.045 * np.sin(2.0 * np.pi * f52_s * t) * env
    seg_52_pp = np.stack([s52_sine, s52_sine], axis=1)
    mix_dn = seg_64 + seg_52_pp
    v_64 = w3.extract_rcasa_views(seg_64, check_inv=False)[0]["r1_bands"].reshape(-1, 1)
    v_52pp = w3.extract_rcasa_views(seg_52_pp, check_inv=False)[0]["r1_bands"].reshape(-1, 1)
    v3_dn1 = w3.extract_rcasa_views(mix_dn, check_inv=False)[0]["r1_bands"]
    v3_dn2 = w3.extract_rcasa_views(0.5 * mix_dn, check_inv=False)[0]["r1_bands"]
    fl_dn1 = max(float(np.mean(v3_dn1[2])) * 1e-4, 1e-12)
    fl_dn2 = max(float(np.mean(v3_dn2[2])) * 1e-4, 1e-12)
    bm_64 = np.zeros(2 * N_R1_BANDS, dtype=bool)
    h = 1
    while h * w3.midi_to_hz(64) <= 4600.0:
        bm_64[int(np.argmin(np.abs(R1_CENTERS - h * w3.midi_to_hz(64))))] = True
        h += 1
    U_52_given_64 = bm_52 & ~bm_64
    ev_dn1 = eval_m1_step2a_fast(v3_dn1, fl_dn1, v_64, v_52pp, w3._fit_m1_cos6(v3_dn1, v_64, fl_dn1), U_52_given_64)
    ev_dn2 = eval_m1_step2a_fast(v3_dn2, fl_dn2, v_64, v_52pp, w3._fit_m1_cos6(v3_dn2, v_64, fl_dn2), U_52_given_64)
    W_dn = {64: v_64, 52: v_52pp}
    bwd_dn1 = eval_m1_backward_guard_frz(v3_dn1, fl_dn1, [64], 52, lambda kk: W_dn[kk], ev_dn1["fit_all"])
    bwd_dn2 = eval_m1_backward_guard_frz(v3_dn2, fl_dn2, [64], 52, lambda kk: W_dn[kk], ev_dn2["fit_all"])
    assert abs(ev_dn1["db_foc_frz"] - ev_dn2["db_foc_frz"]) < 1e-9 and abs(bwd_dn1 - bwd_dn2) < 1e-9
    assert ev_dn1["db_foc_frz"] > 1.0 and ev_dn1["db_foc_trim"] < 0.05 and bwd_dn1 > 1.0, (
        f"Expected Mechanism B pure-sine signature (huge df, tiny dt, strong bwd): {ev_dn1}, bwd={bwd_dn1}"
    )

    # Verify post-Step-2B leave-one-out scale invariance on 3-note synthetic [36, 48, 50] with phantom 50
    seg_36 = _synth(36, 0.20, stereo=True)
    seg_48 = _synth(48, 0.12, stereo=False)
    seg_50 = _synth(50, 0.10, stereo=False)
    mix3 = seg_36 + seg_48
    v3_m1 = w3.extract_rcasa_views(mix3, check_inv=False)[0]["r1_bands"]
    v3_m2 = w3.extract_rcasa_views(0.5 * mix3, check_inv=False)[0]["r1_bands"]
    flm1 = max(float(np.mean(v3_m1[2])) * 1e-4, 1e-12)
    flm2 = max(float(np.mean(v3_m2[2])) * 1e-4, 1e-12)
    W3 = {
        36: w3.extract_rcasa_views(seg_36, check_inv=False)[0]["r1_bands"].reshape(-1, 1),
        48: w3.extract_rcasa_views(seg_48, check_inv=False)[0]["r1_bands"].reshape(-1, 1),
        50: w3.extract_rcasa_views(seg_50, check_inv=False)[0]["r1_bands"].reshape(-1, 1),
    }
    bm_50 = np.zeros(2 * N_R1_BANDS, dtype=bool)
    for h in range(1, 11):
        if h * w3.midi_to_hz(50) <= 4600.0:
            bm_50[int(np.argmin(np.abs(R1_CENTERS - h * w3.midi_to_hz(50))))] = True
    f3_1 = w3._fit_m1_cos6(v3_m1, np.concatenate([W3[36], W3[48], W3[50]], axis=1), flm1)
    f3_2 = w3._fit_m1_cos6(v3_m2, np.concatenate([W3[36], W3[48], W3[50]], axis=1), flm2)
    lo1 = eval_single_member_leaveout_frz(v3_m1, flm1, [36, 48, 50], 50, lambda kk: W3[kk], f3_1, bm_50)
    lo2 = eval_single_member_leaveout_frz(v3_m2, flm2, [36, 48, 50], 50, lambda kk: W3[kk], f3_2, bm_50)
    assert abs(lo1[0] - lo2[0]) < 1e-9 and abs(lo1[1] - lo2[1]) < 1e-9 and abs(lo1[2] - lo2[2]) < 1e-9
    assert lo1[0] < 0.05 and lo1[1] < 0.05, f"Absent phantom 50 should prune cleanly: {lo1}"

    print(json.dumps({
        "selftest": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "downward_octave_k1_52_to_40": {
            "U_52_given_40_count": 0,
            "dJ_glob": round(ev1["dJ_glob"], 5),
            "db_foc_frz": round(ev1["db_foc_frz"], 5),
            "db_foc_trim": round(ev1["db_foc_trim"], 5),
            "dJ_bwd_frz": round(bwd1, 5),
            "scale_diff": abs(bwd1 - bwd2),
        },
        "mechanism_b_pure_sine_k1_64_to_52": {
            "dJ_glob": round(ev_dn1["dJ_glob"], 5),
            "db_foc_frz": round(ev_dn1["db_foc_frz"], 5),
            "db_foc_trim": round(ev_dn1["db_foc_trim"], 5),
            "dJ_bwd_frz": round(bwd_dn1, 5),
            "scale_diff": abs(bwd_dn1 - bwd_dn2),
        },
        "phantom_50_leaveout": {"d_bwd": round(lo1[0], 6), "db_foc": round(lo1[1], 6), "db_trim": round(lo1[2], 6)},
    }, indent=2))


# =============================================================================
# 5. Lean Zero-Query Stage 0b Driver (`< 5 min`, 0 Blind Queries, via `@custodian`)
# =============================================================================

DIAG_PAIR_TARGETS = {
    ("36_48", 13), ("52_64", 13), ("42_54", 8), ("40_52", 9),
    ("40_47", 2), ("42_54", 4), ("54_55", 2), ("54_55", 11), ("54_55", 14),
}


def run_stage0b() -> None:
    t_start = time.perf_counter()
    S04_DIR.mkdir(parents=True, exist_ok=True)
    arms = ("C0_s03", "C1_p95c", "C1_foc", "C1_foc_prune", "C3_addon")

    books, segs_p, eq_segs_p, cals, cals_s03, cals_s04b = {}, {}, {}, {}, {}, {}
    for panel in ("old", "new"):
        tp = time.perf_counter()
        bk, sg, eq_sg = s04a._load_panel_enrollment(panel)
        books[panel], segs_p[panel], eq_segs_p[panel] = bk, sg, eq_sg
        cals[panel] = w3.calibrate_cell_d(lambda i, _s=sg: _s[i], bk)
        cals_s03[panel] = w3.calibrate_s03_m1_cos6(cals[panel])
        cals_s04b[panel] = calibrate_s04b_panel(cals[panel])
        print(f"[{panel}] calibrated in {time.perf_counter() - tp:.1f}s (S04b cal={cals_s04b[panel]['cal_time_s']}s)", flush=True)

    report: Dict[str, Any] = {
        "study": "S04_non_tbcr_residual_stage0b_decoupled",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script_sha256": sha256_file(Path(__file__)),
        "worker_s03_sha256": sha256_file(S03_DIR / "worker_s03.py"),
        "queries_touched": 0,
        "private_files_touched": 0,
        "calibrations": {},
        "directions": {},
    }

    for panel in ("old", "new"):
        c4 = cals_s04b[panel]
        report["calibrations"][panel] = {
            k: v for k, v in c4.items() if k not in ("bmask_harm", "b_med_k", "W_base")
        }

    for src, dst in (("old", "new"), ("new", "old")):
        td = time.perf_counter()
        dname = f"{src}_on_{dst}"
        cal_s, c03_s, c04b_s = cals[src], cals_s03[src], cals_s04b[src]
        cal_d, segs_d, eq_segs_d = cals[dst], segs_p[dst], eq_segs_p[dst]
        by_lbl_d, cmap_d, sf_d, views_d = cal_d["by_lbl"], cal_d["cmap_k"], cal_d["sf_enr"], cal_d["views_enr"]

        def _row_st_d(k: int, pos: int) -> str:
            cset = cmap_d[k][pos]
            if len(cset) == 1:
                return "base_stereo" if sf_d[by_lbl_d[(k,)][pos]] >= 1e-10 else "base_mono"
            bl = sorted(cset)
            s0 = sf_d[by_lbl_d[(k,)][bl[0]]] >= 1e-10
            s1 = sf_d[by_lbl_d[(k,)][bl[1]]] >= 1e-10
            return "cross_linked" if s0 != s1 else "same_inst"

        # A. 392 TRUE Cross-Bank Singles + Fixed Marginal & Joint Ceilings Logger
        sing_exact = {a: 0 for a in arms}
        sing_fps = {a: [] for a in arms}
        k58_fps = {a: 0 for a in arms}
        k36_fps = {a: 0 for a in arms}
        s033_pulls = {a: 0 for a in arms}
        xb_sing_records: List[Dict[str, Any]] = []

        for k in ALL_PITCHES:
            for pos, idx in enumerate(by_lbl_d[(k,)]):
                st = _row_st_d(k, pos)
                if st == "same_inst":
                    continue
                vq = views_d[idx]
                out = infer_s04b_arms(segs_d[idx], cal_s, c03_s, c04b_s, vq_pre=vq)
                for a in arms:
                    pred = out[a]
                    if pred == [k]:
                        sing_exact[a] += 1
                    else:
                        sing_fps[a].append({"k": k, "pos": pos, "st": st, "pred": pred, "s2a": out["s2a"][a]})
                        if k == 58:
                            k58_fps[a] += 1
                        if k == 36:
                            k36_fps[a] += 1
                        if k == 52 and (39 in pred or 40 in pred):
                            s033_pulls[a] += 1
                ms = out["max_step2a"]
                if ms:
                    xb_sing_records.append({"k": k, "pos": pos, "st": st, **{kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in ms.items()}})

        h0_out = infer_s04b_arms(segs_d[666], cal_s, c03_s, c04b_s)
        h0_z = infer_s04b_arms(np.zeros((LEN_REG, 2), dtype=np.float64), cal_s, c03_s, c04b_s)
        empty_h0_clean = all(h0_out[a] == [] and h0_z[a] == [] for a in arms)

        # B. 16 Real 2,401-Tap EQ Singles + 16 EQ Pairs
        eq_sing_fps = {a: 0 for a in arms}
        eq_sing_details = {a: [] for a in arms}
        eq_sing_records: List[Dict[str, Any]] = []
        for k in (40, 41):
            for pos, idx in enumerate(by_lbl_d[(k,)]):
                st = _row_st_d(k, pos)
                if st == "same_inst":
                    continue
                eq_seg = eq_segs_d[idx]
                vq_eq = w3.extract_rcasa_views(eq_seg, check_inv=False)[0]
                out = infer_s04b_arms(eq_seg, cal_s, c03_s, c04b_s, vq_pre=vq_eq)
                for a in arms:
                    if out[a] != [k]:
                        eq_sing_fps[a] += 1
                        eq_sing_details[a].append({"k": k, "pos": pos, "st": st, "pred": out[a]})
                ms = out["max_step2a"]
                if ms:
                    eq_sing_records.append({"k": k, "pos": pos, "st": st, **{kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in ms.items()}})

        eq_pair_exact = {a: 0 for a in arms}
        eq_pair_by_p = {a: {} for a in arms}
        for pair in ((40, 52), (40, 53), (40, 64), (40, 47)):
            pkey = f"{pair[0]}_{pair[1]}"
            for a in arms:
                eq_pair_by_p[a][pkey] = 0
            for take_i in (0, 5, 10, 15):
                idx = by_lbl_d[pair][take_i]
                eq_seg = eq_segs_d[idx]
                vq_eq = w3.extract_rcasa_views(eq_seg, check_inv=False)[0]
                out = infer_s04b_arms(eq_seg, cal_s, c03_s, c04b_s, vq_pre=vq_eq)
                for a in arms:
                    if out[a] == list(pair):
                        eq_pair_exact[a] += 1
                        eq_pair_by_p[a][pkey] += 1

        # C. 176 TRUE Cross-Bank Public Pairs + Diagnostic Score Dumps
        pair_total = {a: 0 for a in arms}
        pair_disjoint = {a: 0 for a in arms}
        pair_extra_cases = {a: 0 for a in arms}
        pair_phantom_3rd = {a: 0 for a in arms}
        pair_by_key = {a: {f"{p[0]}_{p[1]}": 0 for p in ALL_PUBLIC_PAIRS} for a in arms}
        pair_by_inst = {a: {"CL+CL": 0, "CL+MK": 0, "MK+CL": 0, "MK+MK": 0} for a in arms}
        pair_ffpp_disj = {a: [0, 0] for a in arms}
        pair_errors = {a: [] for a in arms}
        diag_dumps: Dict[str, Any] = {}

        for pair in ALL_PUBLIC_PAIRS:
            k_lo, k_hi = pair
            pkey = f"{k_lo}_{k_hi}"
            is_disj = pair in DISJOINT_PAIRS
            is_oct = pair in OCTAVE_PAIRS
            for ti, idx in enumerate(by_lbl_d[pair]):
                vq = views_d[idx]
                inst_pair, vel_tag, db_diff = s04a._pair_stratum_info(cal_d, segs_d, k_lo, k_hi, idx)
                want_d = (pkey, ti) in DIAG_PAIR_TARGETS
                out = infer_s04b_arms(segs_d[idx], cal_s, c03_s, c04b_s, vq_pre=vq, record_diag=want_d)
                target = [k_lo, k_hi]
                if want_d:
                    diag_dumps[f"{pkey}_ti{ti}"] = {
                        "inst": inst_pair, "db": db_diff, "k1": out["k1"],
                        "C0": out["C0_s03"], "C1_p95c": out["C1_p95c"], "C1_foc": out["C1_foc"], "C1_prune": out["C1_foc_prune"], "C3_addon": out["C3_addon"],
                        "s2a": out["s2a"]["C1_foc"], "top_cands": out["cand_diag"],
                    }
                for a in arms:
                    pred = out[a]
                    if is_disj and vel_tag == "ff_pp":
                        pair_ffpp_disj[a][1] += 1
                    if pred == target:
                        pair_total[a] += 1
                        pair_by_key[a][pkey] += 1
                        if is_disj:
                            pair_disjoint[a] += 1
                            if vel_tag == "ff_pp":
                                pair_ffpp_disj[a][0] += 1
                        if is_oct:
                            pair_by_inst[a][inst_pair] += 1
                    else:
                        if any(x not in target for x in pred):
                            pair_extra_cases[a] += 1
                        if len(pred) >= 3:
                            pair_phantom_3rd[a] += 1
                        if a in ("C1_foc_prune", "C3_addon"):
                            pair_errors[a].append({
                                "pair": pkey, "ti": ti, "inst": inst_pair, "vel": vel_tag, "db": db_diff,
                                "k1": out["k1"], "s2a": out["s2a"][a], "pred": pred,
                            })

        # Direct 192 r2 + 192 r4 trio-leaks
        tl_r2, tl_r4 = 0, 0
        dummy_s04 = {"bmask_harm": c04b_s["bmask_harm"], "step2b_on2": {"p95x150": 0.0}, "step2b_on4": {"p95x150": 0.0}}
        for pair in DISJOINT_PAIRS:
            k_lo, k_hi = pair
            for idx in by_lbl_d[pair]:
                vq = views_d[idx]
                v3 = vq["r1_bands"]
                fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                _, sf_q = w3._rms_and_side_frac(segs_d[idx])
                pred_tl = s04a._run_step2b_s03(vq, sf_q, v3, fl, [k_lo, k_hi], cal_s, c03_s, dummy_s04, lambda kk: cal_s["W_r1"][kk], use_ontarget_guard=False)
                if len(pred_tl) > 2:
                    add_k = [x for x in pred_tl if x not in (k_lo, k_hi)][0]
                    if add_k in (k_lo + 12, k_hi + 12):
                        tl_r2 += 1
                    else:
                        tl_r4 += 1

        # D. 80 Synthetic 3-Note Trios + 20 True-High-Note Controls
        syn_sets = s04a._build_synthetic_trios_and_high_controls(cal_d, segs_d)
        syn_scores = {sname: {a: 0 for a in arms} for sname in syn_sets}
        syn_high_misses = {a: [] for a in ("C1_foc", "C1_foc_prune", "C3_addon")}
        syn_oct3_diag = []
        for sname, items in syn_sets.items():
            for label, target, seg_s in items:
                vq_s = w3.extract_rcasa_views(seg_s, check_inv=False)[0]
                want_d = (sname == "true_high_20" and (label.startswith("39_64") or label == "47_52_h0"))
                out = infer_s04b_arms(seg_s, cal_s, c03_s, c04b_s, vq_pre=vq_s, record_diag=want_d)
                if want_d:
                    diag_dumps[label] = {"target": target, "k1": out["k1"], "C1_prune": out["C1_foc_prune"], "top_cands": out["cand_diag"]}
                for a in arms:
                    if out[a] == target:
                        syn_scores[sname][a] += 1
                    elif sname == "true_high_20" and a in syn_high_misses:
                        syn_high_misses[a].append({"label": label, "target": target, "pred": out[a]})
                if sname == "oct_plus_3rd_32" and out["C0_s03"] == target and out["C1_foc_prune"] != target:
                    syn_oct3_diag.append({"label": label, "target": target, "k1": out["k1"], "s2a": out["s2a"]["C1_foc_prune"], "C1_foc": out["C1_foc"], "C1_prune": out["C1_foc_prune"]})

        # Sort fixed marginal & joint XB single + EQ ceilings
        xb_top10_uncond = sorted(xb_sing_records, key=lambda r: r["db_foc_uncond"], reverse=True)[:10]
        xb_top10_cond = sorted(xb_sing_records, key=lambda r: (r["db_trim_cond"], r["dJ_glob_cond"]), reverse=True)[:10]
        eq_top10_cond = sorted(eq_sing_records, key=lambda r: (r["db_trim_cond"], r["dJ_glob_cond"]), reverse=True)[:10]

        report["directions"][dname] = {
            "elapsed_s": round(time.perf_counter() - td, 1),
            "empty_h0_clean": empty_h0_clean,
            "e2e_392_singles": {
                "exact": sing_exact, "k58_fps": k58_fps, "k36_fps": k36_fps,
                "s033_pulls": s033_pulls, "fp_details": {a: sing_fps[a][:10] for a in arms},
            },
            "xb_single_ceilings_fixed": {
                "max_dJ_glob_uncond": max(r["dJ_glob_uncond"] for r in xb_sing_records),
                "max_db_foc_uncond": max(r["db_foc_uncond"] for r in xb_sing_records),
                "max_db_trim": max(r["db_trim"] for r in xb_sing_records),
                "max_dJ_glob_cond": max(r["dJ_glob_cond"] for r in xb_sing_records),
                "max_db_foc_cond": max(r["db_foc_cond"] for r in xb_sing_records),
                "max_db_foc_dn_oct": max(r["db_foc_dn_oct"] for r in xb_sing_records),
                "top10_uncond_foc": xb_top10_uncond,
                "top10_joint_cond": xb_top10_cond,
            },
            "eq_16_singles": {
                "fps": eq_sing_fps, "details": eq_sing_details, "top10_joint_cond": eq_top10_cond,
            },
            "eq_16_pairs": {"exact": eq_pair_exact, "by_pair": eq_pair_by_p},
            "direct_trio_leak_r2_r4": {"r2_fps_of_192": tl_r2, "r4_fps_of_192": tl_r4},
            "e2e_176_pairs": {
                "all_176": pair_total, "disjoint_96": pair_disjoint, "ffpp_disjoint": pair_ffpp_disj,
                "extra_key_cases": pair_extra_cases, "phantom_3rd": pair_phantom_3rd,
                "by_pair": pair_by_key, "octaves_by_inst": pair_by_inst,
                "errors_C1_foc_prune": pair_errors["C1_foc_prune"],
                "errors_C3_addon": pair_errors["C3_addon"],
            },
            "synthetic_controls": {
                "scores": syn_scores, "true_high_20_misses": syn_high_misses, "oct3_regressions_vs_C0": syn_oct3_diag,
            },
            "diagnostic_score_dumps": diag_dumps,
        }
        mk_cl_map = {k: v["MK+CL"] for k, v in pair_by_inst.items()}
        print(
            f"[{dname}] {report['directions'][dname]['elapsed_s']}s | "
            f"sing={sing_exact} | eqS={eq_sing_fps} | eqP={eq_pair_exact} | "
            f"disj={pair_disjoint} | all176={pair_total} | extra={pair_extra_cases} | "
            f"MK+CL={mk_cl_map} | syn32={syn_scores['disjoint_32']} | oct3={syn_scores['oct_plus_3rd_32']} | high20={syn_scores['true_high_20']}",
            flush=True,
        )

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    out_path = S04_DIR / "stage0b_s04_decoupled_ablation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE {out_path} (SHA256={sha256_file(out_path)}, total={report['total_elapsed_s']}s)", flush=True)


def main() -> None:
    if "--selftest" in sys.argv:
        run_selftest()
        return
    run_stage0b()


if __name__ == "__main__":
    main()
