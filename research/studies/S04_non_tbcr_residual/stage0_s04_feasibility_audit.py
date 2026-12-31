#!/usr/bin/env python3
"""
R71-Branch-G — Study S04 Zero-Query Stage 0 Feasibility Audit (Director Entry 023)
==================================================================================
Zero blind queries, zero private files! Reads ONLY public opposite-bank enrollment
(`custodian.stream(panel, "enrollment")`) and public synthetic EQ (`custodian.material`).

Tests all three Director Entry 023 authorized probes cleanly in one pass:
  - Probe 1 (Rank #1 — Observer): Non-TBCR Post-Subtraction M1_cos6 49-Key Residual OMP
      (s_res_mm + s_res_raw + parent closure) + Bug-1-fixed frozen-g_all^* focused gain
      (db_foc_frz & db_foc_trim) + Bug-2-fixed matched-unit backward guard (dJ_bwd > tau_glob)
      + Symmetric Joint Overtone-Parent Arbitration (d_excl_frz across delta in {12,19,24,28,31})
      + Step-1 Midpoint-Octave Re-Disambiguation (40_64 k1=52 fix) + unified Cal_LOAO_p95x150.
  - Probe 2 (Rank #2a — Representation): High-Resolution 0.366 Hz E_long (pm_long_bh ONLY!)
      Multi-Harmonic Residual Log-SNR Comb (empty-ring guard bg_bins >= 4, conditional <110 Hz
      1-sided wing, ALL unmasked h in {1..13} e_(2) & 0.5*(e_(2)+e_(3)) vs odd-only drop-max)
      benchmarked cleanly in a 2x2 factorial:
        C0 (exact S03 cell_d_gen_eq_casa),
        C1 (Pure Probe 1 M1_cos6 Step-2A, with/without db_foc_trim),
        C2 (Pure Probe 2 C_comb standalone — measuring EQ bell slope trapdoor),
        C3a (Probe 1 + Probe 2 shortlist/corroborator + exclusive parent comb),
        C3b (Probe 1 + Probe 2 high-SNR E_long synergy).
  - Probe 3 (Rank #2b — Bucket #2 AM-FM Beating under Hard Falsifier F-S04-P3):
        3a: Stereo per-ear 0.5*(chi_L + chi_R) M_ra_trim + Dispersion Contrast M_disp
            (MK80+Clav & MK80+MK80 vs 222 stereo/linked singles + 16 EQ + 192 trio-leaks).
        3b: Phase-coherent signed AM-FM ridge M_coh_trim (df_min=0.25 & 0.45 Hz) + M_coh_disp
            (deep ff+pp dual-mono Clav+Clav vs 74 mono singles + 16 EQ + 192 trio-leaks).

Hard Entry 023 S04 Stage 0 GO Gate:
  - 392/392 (0 FP) TRUE cross-bank singles BOTH directions (fixing old_on_new k=58->57!)
  - 0/16 real 2,401-tap EQ single FPs BOTH directions (plus 16 EQ'd 2-note pairs audited)
  - 0/192 r2 & 0/192 r4 direct trio-leaks BOTH directions
  - disjoint_96 >= 86/96 BOTH directions (up from S03 78|77)
  - all_176_pairs >= 152/176 BOTH directions (up from S03 135|136; zero 40_64/MK80 regression)
  - syn_disjoint_trios >= 26/32 BOTH directions (+ 32 oct+3rd + 16 2-oct+mid + 20 true-high-note controls)
  - e2e_176_extra_key_cases <= 4 BOTH directions (crushing 22|27)
  - Exact 0.5x scale invariance (< 1e-6) across all Probes 1-3 scores & empty_h0_clean == True.

Run `--selftest` first (fast synthetic unit tests, zero data touched), then run via `@custodian`.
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

# Enforce single-thread CPU-only before importing numpy/scipy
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
from scipy.fft import rfft

DOT_ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = DOT_ROOT / "R71-Branch-G" / "branch"
HANDOFF_ROOT = DOT_ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
S03_DIR = BRANCH_ROOT / "runs" / "S03_generative_eq_octaves"
OUT_DIR = BRANCH_ROOT / "studies" / "S04_non_tbcr_residual"

sys.path.insert(0, str(S03_DIR))
import worker_s03 as w3  # noqa: E402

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
DF_FINE = w3.DF_FINE
N_MOD_WIN = w3.N_MOD_WIN
HOP_MOD = w3.HOP_MOD
N_MOD_FFT = w3.N_MOD_FFT
DF_MOD = w3.DF_MOD
F_E = w3.F_E

OVERTONE_DELTAS = (12, 19, 24, 28, 31)
DISJOINT_PAIRS = ((39, 52), (40, 47), (40, 53), (42, 55), (52, 53), (54, 55))
OCTAVE_PAIRS = ((36, 48), (40, 52), (42, 54), (52, 64))
WIDER_PAIRS = ((40, 64),)
ALL_PUBLIC_PAIRS = DISJOINT_PAIRS + OCTAVE_PAIRS + WIDER_PAIRS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 1. Pure Stiff-String Target Mask `bmask_harm[k]` & Enrollment Median Stiffness
# =============================================================================

def build_pure_harmonic_masks_and_stiffness(cal: Dict[str, Any]) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
    """Build pure stiff-string target mask `bmask_harm[k]` (`h=1..12 <= 4800 Hz`, zero stray body resonances)
    plus enrollment median stiffness `B_med[k]` for Probe 2 `h >= 9` centering (`#136`, `#138`).
    """
    views_enr = cal["views_enr"]
    by_lbl = cal["by_lbl"]
    bases_k = cal["bases_k"]

    bmask_harm: Dict[int, np.ndarray] = {}
    b_med_k: Dict[int, float] = {}

    for k in ALL_PITCHES:
        f0 = w3.midi_to_hz(k)
        base_idxs = [by_lbl[(k,)][bp] for bp in bases_k[k]]
        b_hats: List[float] = []
        ivs_h: List[Tuple[float, float]] = []

        for idx in base_idxs:
            pm = views_enr[idx]["pm_sus_bh"]
            _, _, tb1, fp1 = w3._peak_and_bg(pm, f0, DF_FINE, hw_cap_semi=0.38)
            f1_ref = fp1 if tb1 >= 20.0 else f0
            bs = []
            for h in range(2, 13):
                fh = h * f1_ref
                if fh > 4600.0:
                    break
                _, _, tb, fp = w3._peak_and_bg(pm, fh, DF_FINE, hw_cap_semi=0.38, max_cents=90.0)
                if tb >= 20.0:
                    ratio = (fp / (h * f1_ref)) ** 2 - 1.0
                    if ratio > 0.0:
                        bs.append(ratio / float(h * h))
            B_hat = float(np.clip(np.median(bs) if bs else 0.0, 0.0, 8e-4))
            b_hats.append(B_hat)
            for h in range(1, 13):
                fh = h * f1_ref * math.sqrt(1.0 + B_hat * h * h)
                if fh > 4800.0:
                    break
                hw = min(max(3.5, 0.008 * fh), 0.35 * f0)
                ivs_h.append((fh - hw, fh + hw))

        b_med_k[k] = float(np.median(b_hats)) if b_hats else 0.0
        bm = np.zeros(2 * N_R1_BANDS, dtype=bool)
        for j, fc in enumerate(R1_CENTERS):
            if any(lo <= fc <= hi for lo, hi in ivs_h):
                bm[j] = True
        bmask_harm[k] = bm

    return bmask_harm, b_med_k


# =============================================================================
# 2. Probe 1: Non-TBCR Post-Subtraction M1_cos6 Residual OMP & Symmetric Parent Arbiter
# =============================================================================

def _fit_beta05_mm_vecfloor(
    V_t: np.ndarray,
    A_cols: np.ndarray,
    v_floor: np.ndarray,
    max_iter: int = 10,
    tol: float = 1e-5,
) -> Tuple[float, np.ndarray]:
    """Exact monotone `beta=0.5` MM minimizing `D_0.5(V_t || v_floor + A_cols @ w)` over `w >= 0`
    with FIXED positive vector floor `v_floor = V_hat_S > 0`. Strictly `0.5x`-scale-invariant!
    """
    K = A_cols.shape[1]
    excess = np.maximum(V_t - v_floor, 0.0)
    ex_sum = float(np.sum(excess))
    if ex_sum <= 1e-30:
        return w3._beta_loss_raw_sum(V_t, v_floor), np.zeros(K, dtype=np.float64)
    col_sums = np.sum(A_cols, axis=0) + 1e-30
    w = np.maximum((ex_sum / float(K)) / col_sums, 1e-18)
    for it in range(max_iter):
        Vh = v_floor + A_cols @ w
        inv_s = 1.0 / np.sqrt(Vh)
        num = A_cols.T @ (V_t * (inv_s ** 3))
        den = A_cols.T @ inv_s + 1e-30
        w_new = w * ((num / den) ** (2.0 / 3.0))
        if (it & 3) == 3:
            if float(np.max(np.abs(w_new - w))) <= tol * max(float(np.max(w_new)), 1e-30):
                w = w_new
                break
        w = w_new
    Vh = v_floor + A_cols @ w
    return w3._beta_loss_raw_sum(V_t, Vh), w


def _g_flat_from_g(g: np.ndarray) -> np.ndarray:
    nb = N_R1_BANDS
    return np.broadcast_to(np.concatenate([g, g])[None, None, :], (6, 3, 2 * nb)).reshape(-1)


def screen_residual_49keys(
    V_3d: np.ndarray,
    fl: float,
    W_S: np.ndarray,
    fit_S: Tuple[float, float, np.ndarray, np.ndarray, np.ndarray],
    S_active: List[int],
    coll_S: Set[int],
    bmask_S: np.ndarray,
    bmask_harm: Dict[int, np.ndarray],
    W_base_fn,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Fast `<0.5 ms/key` non-TBCR post-subtraction residual screen over ALL `k2 not in S U coll_S` (`|U| >= 2`).
    Returns `(s_res_mm_map, s_res_raw_map)` — BOTH strictly `0.5x`-scale-invariant (`#138` §1)!
    """
    nb = N_R1_BANDS
    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    wS, gS = fit_S[2], fit_S[3]
    gS_flat = _g_flat_from_g(gS)
    V_hat_S = gS_flat * (W_S @ wS) + fl

    # Precompute per-band positive residual excess for s_res_raw
    sv = np.sqrt(V_t)
    sh = np.sqrt(V_hat_S)
    pos_d05 = np.where(V_t > V_hat_S, 2.0 * ((sv - sh) ** 2) / sh, 0.0)
    rho_band = np.sum(pos_d05.reshape(6, 3, 2 * nb), axis=(0, 1)) / z_glob  # shape (2*nb,)
    base_d05_band = np.sum((2.0 * ((sv - sh) ** 2) / sh).reshape(6, 3, 2 * nb), axis=(0, 1))

    Vt_3d = V_t.reshape(6, 3, 2 * nb)
    Vh_3d = V_hat_S.reshape(6, 3, 2 * nb)
    gS_3d = gS_flat.reshape(6, 3, 2 * nb)

    s_mm: Dict[int, float] = {}
    s_raw: Dict[int, float] = {}

    for k2 in ALL_PITCHES:
        if k2 in S_active or k2 in coll_S:
            continue
        U_1d = bmask_harm[k2] & ~bmask_S
        n_u = int(np.sum(U_1d))
        if n_u < 2:
            continue
        raw_val = float(np.sum(rho_band[U_1d]))
        s_raw[k2] = raw_val
        if raw_val <= 1e-12:
            s_mm[k2] = 0.0
            continue
        Vt_u = Vt_3d[:, :, U_1d].reshape(-1)
        Vh_u = Vh_3d[:, :, U_1d].reshape(-1)
        gS_u = gS_3d[:, :, U_1d].reshape(-1)
        Wb = W_base_fn(k2)
        Wb_u = Wb.reshape(6, 3, 2 * nb, -1)[:, :, U_1d, :].reshape(-1, Wb.shape[1])
        A_u = Wb_u * gS_u[:, None]
        l_base = float(np.sum(base_d05_band[U_1d]))
        l_add, _ = _fit_beta05_mm_vecfloor(Vt_u, A_u, Vh_u, max_iter=10, tol=1e-5)
        s_mm[k2] = max(0.0, (l_base - l_add) / z_glob)

    return s_mm, s_raw


def eval_m1_step2a_candidate(
    V_3d: np.ndarray,
    fl: float,
    W_S: np.ndarray,
    W_k2: np.ndarray,
    fit_S: Tuple[float, float, np.ndarray, np.ndarray, np.ndarray],
    U_1d: np.ndarray,
    mu: float = w3.M1_MU,
) -> Dict[str, Any]:
    """Evaluate ONE Step-2A candidate `k2` under `M1_cos6` with Bug-1-fixed frozen-`g_all^*` focused gain
    (`w_S^frz(g_all^*)` re-optimized at fixed `g_all^*`, `#138` §0/#2)!
    Returns `dJ_glob`, `db_foc_frz`, `db_foc_trim`, `fit_all`, `n_u`.
    """
    nb = N_R1_BANDS
    dJ_glob, fit_all = w3._eval_m1_h2(V_3d, fl, W_S, W_k2, fit_S_pre=fit_S, mu=mu)
    n_u = int(np.sum(U_1d))
    if n_u == 0:
        return {"dJ_glob": dJ_glob, "db_foc_frz": 0.0, "db_foc_trim": 0.0, "fit_all": fit_all, "n_u": 0}

    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    w_all, g_all = fit_all[2], fit_all[3]
    g_all_flat = _g_flat_from_g(g_all)
    nS = W_S.shape[1]

    # Bug 1 FIX: Re-optimize w_S^frz at FIXED g_all^* (warm-started from w_all[:nS])
    wS_warm = np.maximum(w_all[:nS], 1e-15)
    _, wS_frz = w3._fit_beta05_mm(V_t, W_S * g_all_flat[:, None], fl, w_init=wS_warm, max_iter=50, tol=1e-6)

    W_all = np.concatenate([W_S, W_k2], axis=1)
    Vh_S_3d = (g_all_flat * (W_S @ wS_frz) + fl).reshape(6, 3, 2 * nb)
    Vh_all_3d = (g_all_flat * (W_all @ w_all) + fl).reshape(6, 3, 2 * nb)
    Vt_3d = V_t.reshape(6, 3, 2 * nb)

    Vt_u = Vt_3d[:, :, U_1d]
    Vh_S_u = Vh_S_3d[:, :, U_1d]
    Vh_all_u = Vh_all_3d[:, :, U_1d]
    sv_u = np.sqrt(Vt_u)
    sh_S = np.sqrt(Vh_S_u)
    sh_all = np.sqrt(Vh_all_u)

    loss_S_b = np.sum(2.0 * ((sv_u - sh_S) ** 2) / sh_S, axis=(0, 1))
    loss_all_b = np.sum(2.0 * ((sv_u - sh_all) ** 2) / sh_all, axis=(0, 1))
    z_reg = float(np.sum(sv_u)) + 0.15 * z_glob
    delta_b = (loss_S_b - loss_all_b) / max(z_reg, 1e-30)
    db_foc_frz = max(0.0, float(np.sum(delta_b)))
    top_pos = float(np.max(np.maximum(delta_b, 0.0))) if len(delta_b) > 0 else 0.0
    db_foc_trim = max(0.0, db_foc_frz - top_pos)

    return {
        "dJ_glob": float(dJ_glob),
        "db_foc_frz": float(db_foc_frz),
        "db_foc_trim": float(db_foc_trim),
        "fit_all": fit_all,
        "n_u": n_u,
    }


def eval_m1_backward_guard(
    V_3d: np.ndarray,
    fl: float,
    S_active: List[int],
    k2: int,
    W_for_fn,
    J_S_k2: float,
    mu: float = w3.M1_MU,
) -> float:
    """Bug-2-fixed matched-unit backward guard `dJ_bwd = min_{a in S} max(0, J_{(S\\{a}) U {k2}} - J_{S U {k2}})`
    evaluated strictly in global `J` units (same units as `dJ_glob` / `tau_glob`!).
    """
    if len(S_active) == 1:
        W_k2 = W_for_fn(k2)
        fit_k2 = w3._fit_m1_cos6(V_3d, W_k2, fl, mu=mu)
        return max(0.0, float(fit_k2[0] - J_S_k2))
    dmin = 1e9
    for a in S_active:
        sub_keys = [kb for kb in S_active if kb != a] + [k2]
        W_sub = np.concatenate([W_for_fn(kb) for kb in sub_keys], axis=1)
        fit_sub = w3._fit_m1_cos6(V_3d, W_sub, fl, mu=mu)
        d = max(0.0, float(fit_sub[0] - J_S_k2))
        if d < dmin:
            dmin = d
    return float(dmin)


def eval_frozen_parent_excl(
    V_3d: np.ndarray,
    fl: float,
    W_S: np.ndarray,
    W_kp: np.ndarray,
    W_kc: np.ndarray,
    fit_kc: Tuple[float, float, np.ndarray, np.ndarray, np.ndarray],
    m_excl_1d: np.ndarray,
    fit_kp: Optional[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[float, float]:
    """Symmetric frozen-`g_c^*` exclusive-band overtone-parent witness `d_excl_frz(k_p > k_c | S)` (`#138` §3).
    Freezes `g_c^*`, re-optimizes `w_p^frz` on `[W_S, W_{k_p}]`, and measures gain strictly on
    `m_excl = bmask_harm[k_p] \\ (bmask_S U bmask_full[k_c])`. Returns `(d_excl_frz, d_excl_trim)`.
    """
    if not np.any(m_excl_1d):
        return 0.0, 0.0
    nb = N_R1_BANDS
    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    w_c, g_c = fit_kc[2], fit_kc[3]
    g_c_flat = _g_flat_from_g(g_c)

    W_Sp = np.concatenate([W_S, W_kp], axis=1)
    w_p_warm = None
    if fit_kp is not None and len(fit_kp[2]) == W_Sp.shape[1]:
        w_p_warm = np.maximum(fit_kp[2], 1e-15)
    _, w_p_frz = w3._fit_beta05_mm(V_t, W_Sp * g_c_flat[:, None], fl, w_init=w_p_warm, max_iter=50, tol=1e-6)

    W_Sc = np.concatenate([W_S, W_kc], axis=1)
    Vt_3d = V_t.reshape(6, 3, 2 * nb)
    Vh_c_3d = (g_c_flat * (W_Sc @ w_c) + fl).reshape(6, 3, 2 * nb)
    Vh_p_3d = (g_c_flat * (W_Sp @ w_p_frz) + fl).reshape(6, 3, 2 * nb)

    Vt_m = Vt_3d[:, :, m_excl_1d]
    sv_m = np.sqrt(Vt_m)
    sh_c = np.sqrt(Vh_c_3d[:, :, m_excl_1d])
    sh_p = np.sqrt(Vh_p_3d[:, :, m_excl_1d])

    loss_c_b = np.sum(2.0 * ((sv_m - sh_c) ** 2) / sh_c, axis=(0, 1))
    loss_p_b = np.sum(2.0 * ((sv_m - sh_p) ** 2) / sh_p, axis=(0, 1))
    z_reg = float(np.sum(sv_m)) + 0.15 * z_glob
    delta_b = (loss_c_b - loss_p_b) / max(z_reg, 1e-30)
    d_frz = max(0.0, float(np.sum(delta_b)))
    top_pos = float(np.max(np.maximum(delta_b, 0.0))) if len(delta_b) > 0 else 0.0
    d_trim = max(0.0, d_frz - top_pos)
    return float(d_frz), float(d_trim)


def eval_step2b_ontarget_frz(
    V_3d: np.ndarray,
    fl: float,
    W_S: np.ndarray,
    W_oct: np.ndarray,
    fit_oct: Tuple[float, float, np.ndarray, np.ndarray, np.ndarray],
    m_target_1d: np.ndarray,
) -> float:
    """Step-2B frozen-`g_oct^*` on-target band gain `db_on_frz` on `bmask_harm[k_oct] \\ bmask_full[S \\ {k_base}]`
    to test whether incomplete-Step-2A octave cascades (`old_c330/441/479`) live off-target (`#138` §4).
    """
    if not np.any(m_target_1d):
        return 0.0
    nb = N_R1_BANDS
    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    w_all, g_all = fit_oct[2], fit_oct[3]
    g_flat = _g_flat_from_g(g_all)
    nS = W_S.shape[1]
    _, wS_frz = w3._fit_beta05_mm(V_t, W_S * g_flat[:, None], fl, w_init=np.maximum(w_all[:nS], 1e-15), max_iter=50, tol=1e-6)
    W_all = np.concatenate([W_S, W_oct], axis=1)
    m_full = np.broadcast_to(m_target_1d[None, None, :], (6, 3, 2 * nb)).reshape(-1)
    Vt_m = V_t[m_full]
    g_m = g_flat[m_full]
    z_reg = float(np.sum(np.sqrt(Vt_m))) + 0.15 * z_glob
    l_S = w3._beta_loss_raw_sum(Vt_m, g_m * (W_S[m_full] @ wS_frz) + fl)
    l_all = w3._beta_loss_raw_sum(Vt_m, g_m * (W_all[m_full] @ w_all) + fl)
    return max(0.0, float((l_S - l_all) / max(z_reg, 1e-30)))


# =============================================================================
# 3. Probe 2: High-Resolution 0.366 Hz E_long (pm_long_bh ONLY!) Log-SNR Comb
# =============================================================================

def compute_elong_residual_comb(
    views: Dict[str, Any],
    k2: int,
    ivs_excl: List[Tuple[float, float]],
    B_med: float = 0.0,
) -> Dict[str, float]:
    """Strictly `pm_long_bh` (`+-2.67 Hz` BH4, `-92 dB` sidelobes — NEVER `pm_sus_bh` per `#139` #1!).
    Implements:
      - Empty-ring guard (`bg_bins >= 4`, `#139` #2c — prevents `+417.8 dB` `1e-30` blowup!)
      - Conditional `< 110 Hz` 1-sided wing `bg = max(med_L, med_R)` ONLY when `fh < 110 Hz` AND
        (`fh - 24 < 60` or `keep_frac < 0.5`) (`#136` #2)
      - ALL unmasked `h in {1..13}` (`<= 4600 Hz`, stiffness-centered for `h >= 9`) ->
        `e_h = clip(s_h - 8.0, 0, 20.0)`
      - Returns:
          * `comb_all_e2`: 2nd-largest `e_h` across ALL unmasked `h in 1..13` (`#139` #2 Dual-Instrument Law)
          * `comb_all_e23`: `0.5*(e_(2)+e_(3))` (`e_(2)` if only `2` harmonics exist)
          * `comb_odd_dropmax`: `#136` odd-only `{1,3,5,7,9,11,13}` drop-max mean (direct A/B comparison!)
          * `n_all`, `n_odd`, `h1_snr`
    Strictly `0.5x`-scale-invariant (`diff == 0.0`).
    """
    pm = views["pm_long_bh"]
    n_bins = len(pm)
    f0 = w3.midi_to_hz(k2)
    # Buffer excluded intervals by +-2.7 Hz (pm_long_bh mainlobe) for background rings
    bg_excl = [(lo - 2.7, hi + 2.7) for lo, hi in ivs_excl]

    e_all: List[float] = []
    e_odd: List[float] = []
    h1_snr = -100.0

    for h in range(1, 14):
        fh = h * f0 * (math.sqrt(1.0 + B_med * h * h) if h >= 9 else 1.0)
        if fh > 4600.0:
            break
        if any(lo <= fh <= hi for lo, hi in ivs_excl):
            continue

        hw = w3._tbcr_hw(
            fh,
            hw_cap_semi=(0.28 if h == 1 else 0.35),
            max_cents=(22.0 if h == 1 else 28.0),
            min_hz=(1.0 if h == 1 else 1.5),
        )
        i_lo = max(1, int(math.floor((fh - hw) / DF_FINE)))
        i_hi = min(n_bins - 1, int(math.ceil((fh + hw) / DF_FINE)))
        if i_hi < i_lo:
            continue
        pk = float(np.max(pm[i_lo : i_hi + 1]))

        # Left & right local background rings [fh-24, fh-7] and [fh+7, fh+24] Hz
        l_lo = max(1, int(math.floor((fh - 24.0) / DF_FINE)))
        l_hi = max(0, int(math.ceil((fh - 7.0) / DF_FINE)))
        r_lo = max(1, int(math.floor((fh + 7.0) / DF_FINE)))
        r_hi = min(n_bins - 1, int(math.ceil((fh + 24.0) / DF_FINE)))

        idx_l = np.arange(l_lo, l_hi + 1, dtype=np.int64) if l_hi >= l_lo else np.empty(0, dtype=np.int64)
        idx_r = np.arange(r_lo, r_hi + 1, dtype=np.int64) if r_hi >= r_lo else np.empty(0, dtype=np.int64)
        tot_l, tot_r = len(idx_l), len(idx_r)

        def _filter_bins(idxs: np.ndarray) -> np.ndarray:
            if len(idxs) == 0 or not bg_excl:
                return idxs
            freqs = idxs * DF_FINE
            keep = np.ones(len(idxs), dtype=bool)
            for lo, hi in bg_excl:
                keep &= ~((freqs >= lo) & (freqs <= hi))
            return idxs[keep]

        kl = _filter_bins(idx_l)
        kr = _filter_bins(idx_r)
        n_l, n_r = len(kl), len(kr)
        if n_l + n_r < 4:
            # Empty-ring guard (`#139` #2c): skip harmonic instead of dividing by 1e-30!
            continue

        need_max_side = (fh < 110.0) and (
            (fh - 24.0 < 60.0)
            or (tot_l > 0 and n_l < 0.5 * tot_l)
            or (tot_r > 0 and n_r < 0.5 * tot_r)
        )
        if need_max_side:
            sides = []
            if n_l >= 2:
                sides.append(float(np.median(pm[kl])))
            if n_r >= 2:
                sides.append(float(np.median(pm[kr])))
            if not sides:
                comb_idx = np.concatenate([kl, kr])
                bg = float(np.median(pm[comb_idx]))
            else:
                bg = max(sides)
        else:
            comb_idx = np.concatenate([kl, kr])
            bg = float(np.median(pm[comb_idx]))

        s_h = 10.0 * math.log10(max(pk, 1e-30) / max(bg, 1e-30))
        if h == 1:
            h1_snr = s_h
        e_h = float(np.clip(s_h - 8.0, 0.0, 20.0))
        e_all.append(e_h)
        if (h % 2) == 1:
            e_odd.append(e_h)

    e_all_s = sorted(e_all, reverse=True)
    e_odd_s = sorted(e_odd, reverse=True)
    comb_all_e2 = float(e_all_s[1]) if len(e_all_s) >= 2 else 0.0
    if len(e_all_s) >= 3:
        comb_all_e23 = 0.5 * float(e_all_s[1] + e_all_s[2])
    elif len(e_all_s) == 2:
        comb_all_e23 = float(e_all_s[1])
    else:
        comb_all_e23 = 0.0
    comb_odd_dropmax = float(sum(e_odd_s[1:]) / max(len(e_odd_s) - 1, 2)) if len(e_odd_s) >= 2 else 0.0

    return {
        "comb_all_e2": comb_all_e2,
        "comb_all_e23": comb_all_e23,
        "comb_odd_dropmax": comb_odd_dropmax,
        "n_all": len(e_all),
        "n_odd": len(e_odd),
        "h1_snr": float(h1_snr),
    }


# =============================================================================
# 4. Probe 3: Bucket #2 AM-FM Beating (3a Stereo Per-Ear & M_disp; 3b Phase-Coherent Mono)
# =============================================================================

_CONST_LFO_BINS = np.arange(
    max(1, int(math.ceil(0.40 / DF_MOD))),
    min(N_MOD_FFT // 2, int(math.floor(12.0 / DF_MOD))) + 1,
    dtype=np.int64,
)


def _am_fm_cross_and_coh_from_frames(frames: np.ndarray, fh: float) -> Tuple[np.ndarray, np.ndarray]:
    """Returns `(chi_h(f_mod), eps_coh_signed(f_mod))` strictly `0.5x`-scale-invariant (`#136` §2).
    `eps_coh = sgn(chi_h) * sqrt(|chi_h|) * |Re(E_h F_h*)| / (|E_h||F_h| + 1e-30)`.
    """
    n_bins = N_MOD_FFT // 2 + 1
    n_frames = frames.shape[0]
    if n_frames < 16:
        z0 = np.zeros(n_bins, dtype=np.float64)
        return z0, z0.copy()
    fc = fh
    for step in range(2):
        carrier = w3.HANN_4096 * np.exp(-2j * np.pi * fc * w3.HANN_4096_T)
        z = frames @ carrier
        amp = np.abs(z)
        amp_max = float(np.max(amp))
        if amp_max <= 1e-18:
            z0 = np.zeros(n_bins, dtype=np.float64)
            return z0, z0.copy()
        amp_mid = 0.5 * (amp[:-1] + amp[1:])
        g = (amp_mid ** 2) / (amp_mid ** 2 + (0.05 * amp_max) ** 2)
        g_sum = float(np.sum(g))
        if g_sum < 4.0:
            z0 = np.zeros(n_bins, dtype=np.float64)
            return z0, z0.copy()
        derot = np.exp(-2j * np.pi * fc * (HOP_MOD / float(SR)))
        df_inst = (F_E / (2.0 * np.pi)) * np.angle(z[1:] * np.conj(z[:-1]) * derot)
        mean_df = float(np.dot(g, df_inst) / g_sum)
        if step == 0 and 0.02 < abs(mean_df) < 10.0:
            fc = fc + mean_df
        else:
            break

    g_f = (amp ** 2) / (amp ** 2 + (0.05 * amp_max) ** 2)
    gf_sum = float(np.sum(g_f)) + 1e-30
    e_raw = np.log(np.maximum(amp, 1e-3 * amp_max))
    t_f = np.arange(n_frames, dtype=np.float64) / F_E
    t_c = t_f - float(np.dot(g_f, t_f) / gf_sum)
    e_bar = float(np.dot(g_f, e_raw) / gf_sum)
    alpha_h = float(np.dot(g_f * t_c, e_raw - e_bar) / (float(np.dot(g_f, t_c * t_c)) + 1e-30))
    e_det = e_raw - (e_bar + alpha_h * t_c)
    e_mid = 0.5 * (e_det[:-1] + e_det[1:])
    df_det = np.clip(df_inst - mean_df, -20.0, 20.0)

    w_mod = np.hanning(len(e_mid)).astype(np.float64)
    sc_mod = 2.0 / max(float(np.sum(w_mod)), 1e-30)
    E_f = rfft(e_mid * g * w_mod, n=N_MOD_FFT, workers=1) * sc_mod
    F_f = rfft(df_det * g * w_mod, n=N_MOD_FFT, workers=1) * sc_mod
    freqs_mod = np.arange(len(E_f), dtype=np.float64) * DF_MOD
    re_ef = E_f.real * F_f.real + E_f.imag * F_f.imag
    chi = re_ef / np.maximum(freqs_mod, 0.20)
    collin = np.abs(re_ef) / (np.abs(E_f) * np.abs(F_f) + 1e-30)
    eps_coh = np.sign(chi) * np.sqrt(np.abs(chi)) * collin
    return chi, eps_coh


def _eval_ridge_grid(
    spec_map: Dict[int, np.ndarray],
    w_m: Dict[int, float],
    evens: List[Tuple[int, int]],
    odd_hs: List[int],
    df_grid: np.ndarray,
    db_grid: np.ndarray,
    signed_consistent: bool = False,
    min_w: float = 2.2,
    min_w_trim: float = 1.2,
) -> Tuple[float, float]:
    """Evaluate drop-max trimmed ridge over `(df_grid, db_grid)` AND constant-rate `f_LFO` ridge -> `(R_trim, R_const)`."""
    n_bins = N_MOD_FFT // 2 + 1
    n_g = len(df_grid)
    n_ev = len(evens)
    diff_a = np.zeros((n_ev, n_g), dtype=np.float64)
    w_mat = np.zeros((n_ev, n_g), dtype=np.float64)

    n_c = len(_CONST_LFO_BINS)
    diff_c = np.zeros((n_ev, n_c), dtype=np.float64)
    w_mat_c = np.zeros((n_ev, n_c), dtype=np.float64)

    for idx_e, (m, he) in enumerate(evens):
        lo_r = [ho for ho in odd_hs if ho < he]
        hi_r = [ho for ho in odd_hs if ho > he]
        if not (lo_r or hi_r):
            continue
        fm = np.abs(m * df_grid + (m ** 3) * db_grid)
        ok = (fm >= 0.40) & (fm <= 12.0)
        if lo_r and hi_r:
            w = min(w_m[he], 0.5 * (w_m[lo_r[-1]] + w_m[hi_r[0]]))
            o_vec = 0.5 * (np.abs(spec_map[lo_r[-1]]) + np.abs(spec_map[hi_r[0]]))
        elif lo_r:
            w = min(w_m[he], w_m[lo_r[-1]])
            o_vec = np.abs(spec_map[lo_r[-1]])
        else:
            w = min(w_m[he], w_m[hi_r[0]])
            o_vec = np.abs(spec_map[hi_r[0]])

        ev_vec = spec_map[he]
        if np.any(ok):
            bins = np.minimum(n_bins - 1, np.rint(fm[ok] / DF_MOD).astype(np.int64))
            if signed_consistent:
                # For signed consistent check: preserve sign of ev_vec and subtract unsigned odd baseline
                ev_b = ev_vec[bins]
                diff_a[idx_e, ok] = ev_b - np.sign(ev_b) * o_vec[bins]
            else:
                diff_a[idx_e, ok] = np.abs(ev_vec[bins]) - o_vec[bins]
            w_mat[idx_e, ok] = w

        # Constant-rate LFO grid (f_m = f_LFO independent of m)
        if signed_consistent:
            ev_c = ev_vec[_CONST_LFO_BINS]
            diff_c[idx_e, :] = ev_c - np.sign(ev_c) * o_vec[_CONST_LFO_BINS]
        else:
            diff_c[idx_e, :] = np.abs(ev_vec[_CONST_LFO_BINS]) - o_vec[_CONST_LFO_BINS]
        w_mat_c[idx_e, :] = w

    def _dropmax_best(dmat: np.ndarray, wm: np.ndarray, ncols: int) -> float:
        ws = np.sum(wm, axis=0)
        val = ws >= min_w
        if not np.any(val):
            return 0.0
        cols = np.arange(ncols)
        if not signed_consistent:
            wd = wm * dmat
            masked = np.where(wm > 0.0, dmat, -1e9)
            imax = np.argmax(masked, axis=0)
            wt = ws - wm[imax, cols]
            vt = val & (wt >= min_w_trim)
            if not np.any(vt):
                return 0.0
            dt = np.where(vt, (np.sum(wd, axis=0) - wd[imax, cols]) / np.maximum(wt, 1e-12), -1e9)
            return max(0.0, float(np.max(dt)))
        # Consistent-sign drop-max: test both +1 and -1 global beating polarity
        best = 0.0
        for sgn in (1.0, -1.0):
            ds = sgn * dmat
            # Only harmonics agreeing with polarity contribute positive support; opposite-sign penalizes
            wd = wm * ds
            masked = np.where(wm > 0.0, ds, -1e9)
            imax = np.argmax(masked, axis=0)
            wt = ws - wm[imax, cols]
            vt = val & (wt >= min_w_trim)
            if np.any(vt):
                dt = np.where(vt, (np.sum(wd, axis=0) - wd[imax, cols]) / np.maximum(wt, 1e-12), -1e9)
                v = float(np.max(dt))
                if v > best:
                    best = v
        return best

    r_trim = _dropmax_best(diff_a, w_mat, n_g)
    r_const = _dropmax_best(diff_c, w_mat_c, n_c)
    return r_trim, r_const


# Filter ridge grid for df_min = 0.45 Hz (`#136` §2b / `#139` #4)
_MASK_DF45 = np.abs(w3._RIDGE_DF_1D) >= 0.45
_RIDGE_DF_45 = w3._RIDGE_DF_1D[_MASK_DF45]
_RIDGE_DB_45 = w3._RIDGE_DB_1D[_MASK_DF45]


def compute_probe3_am_fm(
    views: Dict[str, Any],
    k: int,
    mode: str = "mono",
    exclude_ivs: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Probe 3 (`E_sus` ONLY):
      - `mode == "stereo"` (3a): per-ear `0.5*(chi_L + chi_R)` `M_ear_trim` & Dispersion Contrast `M_ear_disp`
        plus `M_ear_abs_trim` (`0.5*(sqrt|chi_L|+sqrt|chi_R|)`).
      - `mode == "mono"` (3b): phase-coherent signed ridge `M_coh_df25`, `M_coh_df45`, `M_coh_disp25`, `M_coh_disp45`.
    """
    sub = views["seg_sus"]
    PM = views["pm_sus_bh"]
    f0 = w3.midi_to_hz(k)

    def _masked(freq: float) -> bool:
        return bool(exclude_ivs) and any(lo <= freq <= hi for lo, hi in exclude_ivs)

    f_peaks: Dict[int, float] = {}
    w_m: Dict[int, float] = {}
    for h in range(1, 13):
        fh = h * f0
        if fh > 4600.0:
            break
        if _masked(fh):
            continue
        _, _, tm_db, fp = w3._peak_and_bg(PM, fh, DF_FINE, hw_cap_semi=0.38)
        wm = float(np.clip((tm_db - 12.0) / 6.0, 0.0, 1.0))
        if wm > 0.0 and not _masked(fp):
            w_m[h] = wm
            c_lo = max(1, int(math.floor((fp - 6.0) / DF_FINE)))
            c_hi = min(len(PM) - 1, int(math.ceil((fp + 6.0) / DF_FINE)))
            p_sub = PM[c_lo : c_hi + 1]
            p_sum = float(np.sum(p_sub))
            f_peaks[h] = float(np.dot(np.arange(c_lo, c_hi + 1) * DF_FINE, p_sub) / p_sum) if p_sum > 0 else fp

    n_frames = (len(sub) - N_MOD_WIN) // HOP_MOD + 1
    if n_frames < 16 or (2 not in w_m):
        if mode == "stereo":
            return {"M_ear_trim": 0.0, "M_ear_disp": 0.0, "M_ear_abs_disp": 0.0}
        return {"M_coh_df25": 0.0, "M_coh_df45": 0.0, "M_coh_disp25": 0.0, "M_coh_disp45": 0.0}

    evens = [(m, 2 * m) for m in range(1, 7) if (2 * m) in w_m]
    odd_hs = sorted([2 * m - 1 for m in range(1, 7) if (2 * m - 1) in w_m])
    if not evens or not odd_hs:
        if mode == "stereo":
            return {"M_ear_trim": 0.0, "M_ear_disp": 0.0, "M_ear_abs_disp": 0.0}
        return {"M_coh_df25": 0.0, "M_coh_df45": 0.0, "M_coh_disp25": 0.0, "M_coh_disp45": 0.0}

    if mode == "stereo":
        L_sig = np.ascontiguousarray(sub[:, 0], dtype=np.float64)
        R_sig = np.ascontiguousarray(sub[:, 1], dtype=np.float64)
        stL, stR = L_sig.strides[0], R_sig.strides[0]
        frL = np.lib.stride_tricks.as_strided(L_sig, shape=(n_frames, N_MOD_WIN), strides=(HOP_MOD * stL, stL))
        frR = np.lib.stride_tricks.as_strided(R_sig, shape=(n_frames, N_MOD_WIN), strides=(HOP_MOD * stR, stR))
        eps_ear_sgn: Dict[int, np.ndarray] = {}
        eps_ear_abs: Dict[int, np.ndarray] = {}
        for h in sorted(w_m):
            cL, _ = _am_fm_cross_and_coh_from_frames(frL, f_peaks[h])
            cR, _ = _am_fm_cross_and_coh_from_frames(frR, f_peaks[h])
            c_avg = 0.5 * (cL + cR)
            eps_ear_sgn[h] = np.sqrt(np.abs(c_avg))
            eps_ear_abs[h] = 0.5 * (np.sqrt(np.abs(cL)) + np.sqrt(np.abs(cR)))
        rt, rc = _eval_ridge_grid(eps_ear_sgn, w_m, evens, odd_hs, w3._RIDGE_DF_1D, w3._RIDGE_DB_1D, signed_consistent=False)
        at, ac = _eval_ridge_grid(eps_ear_abs, w_m, evens, odd_hs, w3._RIDGE_DF_1D, w3._RIDGE_DB_1D, signed_consistent=False)
        return {
            "M_ear_trim": float(rt),
            "M_ear_disp": float(max(0.0, rt - rc)),
            "M_ear_abs_disp": float(max(0.0, at - ac)),
        }

    M_sig = np.ascontiguousarray((sub[:, 0] + sub[:, 1]) * (1.0 / math.sqrt(2.0)), dtype=np.float64)
    stM = M_sig.strides[0]
    frM = np.lib.stride_tricks.as_strided(M_sig, shape=(n_frames, N_MOD_WIN), strides=(HOP_MOD * stM, stM))
    coh_map: Dict[int, np.ndarray] = {}
    for h in sorted(w_m):
        _, ec = _am_fm_cross_and_coh_from_frames(frM, f_peaks[h])
        coh_map[h] = ec
    r25, c25 = _eval_ridge_grid(coh_map, w_m, evens, odd_hs, w3._RIDGE_DF_1D, w3._RIDGE_DB_1D, signed_consistent=True)
    r45, c45 = _eval_ridge_grid(coh_map, w_m, evens, odd_hs, _RIDGE_DF_45, _RIDGE_DB_45, signed_consistent=True)
    return {
        "M_coh_df25": float(r25),
        "M_coh_df45": float(r45),
        "M_coh_disp25": float(max(0.0, r25 - c25)),
        "M_coh_disp45": float(max(0.0, r45 - c45)),
    }


# =============================================================================
# 5. Calibration & End-to-End Inference Engine (`C0`, `C1`, `C1_notrim`, `C2`, `C3a`, `C3b`)
# =============================================================================

def _make_shortlist_and_parents(
    s_mm: Dict[int, float],
    s_raw: Dict[int, float],
    S_active: List[int],
    coll_S: Set[int],
    bmask_S: np.ndarray,
    bmask_harm: Dict[int, np.ndarray],
    extra_cands: Optional[List[int]] = None,
) -> List[int]:
    """Top-6(s_res_mm) U Top-2(s_res_raw) U extra_cands, PLUS parent closure on top-3 (`#138` §1)."""
    pos_mm = [k for k, v in s_mm.items() if v > 0.0]
    top_mm = sorted(pos_mm, key=lambda k: s_mm[k], reverse=True)[:6]
    top_raw = sorted(s_raw.keys(), key=lambda k: s_raw[k], reverse=True)[:2]
    seeds = list(dict.fromkeys(top_mm + top_raw + (extra_cands or [])))
    out = list(seeds)
    # Parent closure on top-3 mm + any extra_cands
    for kc in list(dict.fromkeys(top_mm[:3] + (extra_cands or []))):
        for d in OVERTONE_DELTAS:
            kp = kc - d
            if kp < MIDI_LO or kp in S_active or kp in coll_S or kp in out:
                continue
            if int(np.sum(bmask_harm[kp] & ~bmask_S)) >= 2:
                out.append(kp)
    return out


def calibrate_s04_panel(cal: Dict[str, Any], cal_s03: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly single-panel zero-query calibration (`Cal_LOAO_p95x150` + read-only `p98x135`/`max125`)
    for Probe 1 (`M1_cos6` Step-2A + `d_excl_frz` parent arbiter), Probe 2 (`E_long` `pm_long_bh` comb),
    and Probe 3 (stereo per-ear & mono coherent ridge) across all `392` realistic LOAO singles!
    """
    t0 = time.perf_counter()
    by_lbl = cal["by_lbl"]
    cmap_k = cal["cmap_k"]
    sf_enr = cal["sf_enr"]
    W_r1 = cal["W_r1"]
    bases_k = cal["bases_k"]
    views_enr = cal["views_enr"]
    ivs_full = cal["ivs_full"]
    bmask_full = cal["bmask_full"]
    coll_upper = cal["coll_upper"]

    bmask_harm, b_med_k = build_pure_harmonic_masks_and_stiffness(cal)
    W_base = {k: W_r1[k][:, bases_k[k]] for k in ALL_PITCHES}

    def _keep_disj(k: int, forb: Set[int]) -> List[int]:
        return [p for p in range(10) if not (cmap_k[k][p] & forb)]

    def _is_realistic(k: int, pos: int) -> bool:
        cset = cmap_k[k][pos]
        if len(cset) == 1:
            return True
        bl = sorted(cset)
        return (sf_enr[by_lbl[(k,)][bl[0]]] >= 1e-10) != (sf_enr[by_lbl[(k,)][bl[1]]] >= 1e-10)

    # Probe 1 & Probe 2 single-panel LOAO maxima across all 392 realistic singles
    m_glob: List[float] = []
    m_foc: List[float] = []
    m_trim: List[float] = []
    m_excl: List[float] = []
    m_excl_trim: List[float] = []
    m_comb_e2: List[float] = []
    m_comb_e23: List[float] = []
    m_comb_odd: List[float] = []
    m_comb_excl_e2: List[float] = []

    # Probe 3 LOAO distributions (k=36..72: 74 mono, 222 stereo/linked)
    p3_mono_df25: List[float] = []
    p3_mono_df45: List[float] = []
    p3_mono_disp25: List[float] = []
    p3_mono_disp45: List[float] = []
    p3_ster_ear: List[float] = []
    p3_ster_disp: List[float] = []
    p3_ster_abs_disp: List[float] = []

    for k in ALL_PITCHES:
        for pos, idx in enumerate(by_lbl[(k,)]):
            if not _is_realistic(k, pos):
                continue
            vq = views_enr[idx]
            v3 = vq["r1_bands"]
            fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
            W1_c = W_r1[k][:, _keep_disj(k, cmap_k[k][pos])]
            S_act = [k]
            coll_S = coll_upper[k]
            bmask_S = bmask_full[k]
            ivs_S = ivs_full[k]

            fit_S = w3._fit_m1_cos6(v3, W1_c, fl)
            s_mm, s_raw = screen_residual_49keys(
                v3, fl, W1_c, fit_S, S_act, coll_S, bmask_S, bmask_harm, lambda kk: W_base[kk]
            )

            # Probe 2: compute E_long comb across all eligible k2 not in S U coll_S
            q_ce2, q_ce23, q_codd = 0.0, 0.0, 0.0
            comb_by_k2: Dict[int, float] = {}
            for k2 in ALL_PITCHES:
                if k2 == k or k2 in coll_S:
                    continue
                cm = compute_elong_residual_comb(vq, k2, ivs_S, B_med=b_med_k[k2])
                comb_by_k2[k2] = cm["comb_all_e2"]
                if cm["comb_all_e2"] > q_ce2:
                    q_ce2 = cm["comb_all_e2"]
                if cm["comb_all_e23"] > q_ce23:
                    q_ce23 = cm["comb_all_e23"]
                if cm["comb_odd_dropmax"] > q_codd:
                    q_codd = cm["comb_odd_dropmax"]
            m_comb_e2.append(q_ce2)
            m_comb_e23.append(q_ce23)
            m_comb_odd.append(q_codd)

            top_comb = [kk for kk in sorted(comb_by_k2, key=lambda z: comb_by_k2[z], reverse=True)[:3] if comb_by_k2[kk] > 0.0]
            cands = _make_shortlist_and_parents(s_mm, s_raw, S_act, coll_S, bmask_S, bmask_harm, extra_cands=top_comb)

            evals: Dict[int, Dict[str, Any]] = {}
            qg, qf, qt = 0.0, 0.0, 0.0
            for k2 in cands:
                U_1d = bmask_harm[k2] & ~bmask_S
                ev = eval_m1_step2a_candidate(v3, fl, W1_c, W_r1[k2], fit_S, U_1d)
                evals[k2] = ev
                if ev["dJ_glob"] > qg:
                    qg = ev["dJ_glob"]
                if ev["db_foc_frz"] > qf:
                    qf = ev["db_foc_frz"]
                if ev["db_foc_trim"] > qt:
                    qt = ev["db_foc_trim"]

            # Second-wave parent closure on top-2 evaluated candidates
            top2_ev = sorted(evals.keys(), key=lambda z: evals[z]["dJ_glob"], reverse=True)[:2]
            for kc in top2_ev:
                for d in OVERTONE_DELTAS:
                    kp = kc - d
                    if kp < MIDI_LO or kp == k or kp in coll_S or kp in evals:
                        continue
                    U_p = bmask_harm[kp] & ~bmask_S
                    if int(np.sum(U_p)) >= 2:
                        evp = eval_m1_step2a_candidate(v3, fl, W1_c, W_r1[kp], fit_S, U_p)
                        evals[kp] = evp
                        if evp["dJ_glob"] > qg:
                            qg = evp["dJ_glob"]
                        if evp["db_foc_frz"] > qf:
                            qf = evp["db_foc_frz"]
                        if evp["db_foc_trim"] > qt:
                            qt = evp["db_foc_trim"]

            # Symmetric overtone-parent exclusive calibration across top-2 evaluated candidates
            qex, qex_t, qcex = 0.0, 0.0, 0.0
            for kc in top2_ev:
                for d in OVERTONE_DELTAS:
                    kp = kc - d
                    if kp in evals:
                        m_ex = bmask_harm[kp] & ~(bmask_S | bmask_full[kc])
                        dex, dex_t = eval_frozen_parent_excl(
                            v3, fl, W1_c, W_r1[kp], W_r1[kc], evals[kc]["fit_all"], m_ex, fit_kp=evals[kp]["fit_all"]
                        )
                        if dex > qex:
                            qex = dex
                        if dex_t > qex_t:
                            qex_t = dex_t
                        cm_ex = compute_elong_residual_comb(vq, kp, ivs_S + ivs_full[kc], B_med=b_med_k[kp])
                        if cm_ex["comb_all_e2"] > qcex:
                            qcex = cm_ex["comb_all_e2"]

            m_glob.append(qg)
            m_foc.append(qf)
            m_trim.append(qt)
            m_excl.append(qex)
            m_excl_trim.append(qex_t)
            m_comb_excl_e2.append(qcex)

            # Probe 3 single-panel LOAO (`k=36..72`)
            if k <= MIDI_HI - 12:
                if sf_enr[idx] < 1e-10:
                    r3 = compute_probe3_am_fm(vq, k, mode="mono")
                    p3_mono_df25.append(r3["M_coh_df25"])
                    p3_mono_df45.append(r3["M_coh_df45"])
                    p3_mono_disp25.append(r3["M_coh_disp25"])
                    p3_mono_disp45.append(r3["M_coh_disp45"])
                else:
                    r3 = compute_probe3_am_fm(vq, k, mode="stereo")
                    p3_ster_ear.append(r3["M_ear_trim"])
                    p3_ster_disp.append(r3["M_ear_disp"])
                    p3_ster_abs_disp.append(r3["M_ear_abs_disp"])

    def _stats(arr: List[float], floor: float = 0.05) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        p95 = float(np.percentile(a, 95))
        p98 = float(np.percentile(a, 98))
        mx = float(np.max(a))
        return {
            "p95": p95,
            "p98": p98,
            "max": mx,
            "p95x150": max(floor, p95 * 1.50),
            "p98x135": max(floor, p98 * 1.35),
            "max125": max(floor, mx * 1.25),
            "n": len(arr),
        }

    # Step-2B on-target db_on_frz LOAO calibration (k=36..72, for cascade guard ablation)
    loao_on2: List[float] = []
    loao_on4: List[float] = []
    for k in range(MIDI_LO, MIDI_HI - 11):
        for pos, idx in enumerate(by_lbl[(k,)]):
            if not _is_realistic(k, pos):
                continue
            v3 = views_enr[idx]["r1_bands"]
            fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
            W1_c = W_r1[k][:, _keep_disj(k, cmap_k[k][pos])]
            fit_s = w3._fit_m1_cos6(v3, W1_c, fl)
            _, fit2 = w3._eval_m1_h2(v3, fl, W1_c, W_r1[k + 12], fit_S_pre=fit_s)
            loao_on2.append(eval_step2b_ontarget_frz(v3, fl, W1_c, W_r1[k + 12], fit2, bmask_harm[k + 12]))
            if k + 24 <= MIDI_HI:
                _, fit4 = w3._eval_m1_h2(v3, fl, W1_c, W_r1[k + 24], fit_S_pre=fit_s)
                loao_on4.append(eval_step2b_ontarget_frz(v3, fl, W1_c, W_r1[k + 24], fit4, bmask_harm[k + 24]))

    return {
        "bmask_harm": bmask_harm,
        "b_med_k": b_med_k,
        "W_base": W_base,
        "step2a_glob": _stats(m_glob, floor=0.05),
        "step2a_foc": _stats(m_foc, floor=0.05),
        "step2a_trim": _stats(m_trim, floor=0.05),
        "parent_excl": _stats(m_excl, floor=0.05),
        "parent_excl_trim": _stats(m_excl_trim, floor=0.05),
        "comb_all_e2": _stats(m_comb_e2, floor=1.0),
        "comb_all_e23": _stats(m_comb_e23, floor=1.0),
        "comb_odd_dropmax": _stats(m_comb_odd, floor=1.0),
        "comb_excl_e2": _stats(m_comb_excl_e2, floor=1.0),
        "step2b_on2": _stats(loao_on2, floor=0.05),
        "step2b_on4": _stats(loao_on4, floor=0.05),
        "probe3": {
            "mono_coh_df25": _stats(p3_mono_df25, floor=0.01),
            "mono_coh_df45": _stats(p3_mono_df45, floor=0.01),
            "mono_coh_disp25": _stats(p3_mono_disp25, floor=0.01),
            "mono_coh_disp45": _stats(p3_mono_disp45, floor=0.01),
            "ster_ear_trim": _stats(p3_ster_ear, floor=0.01),
            "ster_ear_disp": _stats(p3_ster_disp, floor=0.01),
            "ster_ear_abs_disp": _stats(p3_ster_abs_disp, floor=0.01),
        },
        "cal_time_s": round(time.perf_counter() - t0, 2),
    }


def _run_step2b_s03(
    vq: Dict[str, Any],
    sf_q: float,
    v3: np.ndarray,
    fl: float,
    S_active: List[int],
    cal: Dict[str, Any],
    cal_s03: Dict[str, Any],
    cal_s04: Dict[str, Any],
    W_for_fn,
    use_ontarget_guard: bool = False,
) -> List[int]:
    """Run exact S03 Step-2B (`cell_d_gen_eq_casa`) on top of `S_active` (with optional `db_on_frz` guard)."""
    out = list(S_active)
    if len(out) >= 3:
        return sorted(out)

    ivs_full = cal["ivs_full"]
    bmask_full = cal["bmask_full"]
    bmask_harm = cal_s04["bmask_harm"]
    tau_r2 = cal_s03["tau_r2"]
    tau_r4 = cal_s03["tau_r4"]
    tau_w2 = cal_s03["tau_w2"]
    tau_on2 = cal_s04["step2b_on2"]["p95x150"]
    tau_on4 = cal_s04["step2b_on4"]["p95x150"]
    casa_tau = cal["casa_tau"]
    is_mono = sf_q < 1e-10

    W_S = np.concatenate([W_for_fn(ka) for ka in out], axis=1)
    fit_S = w3._fit_m1_cos6(v3, W_S, fl)
    cands: List[Tuple[float, int]] = []

    for k_base in list(out):
        exc_ivs = [iv for ko in out if ko != k_base for iv in ivs_full[ko]]
        ex_mask = np.zeros(2 * N_R1_BANDS, dtype=bool)
        for ko in out:
            if ko != k_base:
                ex_mask |= bmask_full[ko]

        d2, d4 = -1.0, -1.0
        fit_r2, fit_r4 = None, None
        m_gen_raw: Dict[int, float] = {}
        if k_base + 12 <= MIDI_HI and (k_base + 12) not in out:
            d2, fit_r2 = w3._eval_m1_h2(v3, fl, W_S, W_for_fn(k_base + 12), fit_S_pre=fit_S)
            m_gen_raw[2] = (d2 - tau_r2) / max(tau_r2, 1e-6)
            if use_ontarget_guard and m_gen_raw[2] > 0.0:
                m_t = bmask_harm[k_base + 12] & ~ex_mask
                db_on = eval_step2b_ontarget_frz(v3, fl, W_S, W_for_fn(k_base + 12), fit_r2, m_t)
                if db_on <= tau_on2:
                    m_gen_raw[2] = -1e-3
        if k_base + 24 <= MIDI_HI and (k_base + 24) not in out:
            d4, fit_r4 = w3._eval_m1_h2(v3, fl, W_S, W_for_fn(k_base + 24), fit_S_pre=fit_S)
            m_gen_raw[4] = (d4 - tau_r4) / max(tau_r4, 1e-6)
            if use_ontarget_guard and m_gen_raw[4] > 0.0:
                m_t = bmask_harm[k_base + 24] & ~ex_mask
                db_on = eval_step2b_ontarget_frz(v3, fl, W_S, W_for_fn(k_base + 24), fit_r4, m_t)
                if db_on <= tau_on4:
                    m_gen_raw[4] = -1e-3

        m_casa: Dict[int, float] = {}
        if is_mono:
            if k_base + 12 <= MIDI_HI and (k_base + 12) not in out:
                rr = w3.compute_mono_am_fm_ridge(vq, k_base, r=2, witness_only=False, exclude_ivs=exc_ivs)
                tc = casa_tau["r2_mono_M_ra_trim"]
                m_casa[2] = (rr["M_ra_trim"] - tc) / max(tc, 1e-6)
        else:
            for semi, r in ((12, 2), (24, 4)):
                if k_base + semi <= MIDI_HI and (k_base + semi) not in out:
                    sr = w3.compute_clav_mk80_seo_tonal(vq, k_base, r=r, witness_only=False, exclude_ivs=exc_ivs)
                    tc = casa_tau[f"r{r}_ster_seo"]
                    m_casa[r] = (sr["seo_gated"] - tc) / max(tc, 1e-6)

        w2_frz = 0.0
        casa_w2_hit = False
        need_w2 = (k_base + 24 <= MIDI_HI) and ((k_base + 12) not in out) and (
            m_gen_raw.get(4, -1e9) > 0.0 or m_casa.get(4, -1e9) > 0.0
        )
        if need_w2 and fit_r4 is not None:
            w2_frz = w3._eval_frozen_w2_witness(
                v3, fl, W_S, W_for_fn(k_base + 12), W_for_fn(k_base + 24), fit_r4, k_base, excl_1d=ex_mask
            )
            if is_mono:
                casa_w2_hit = (
                    w3.compute_mono_am_fm_ridge(vq, k_base, r=2, witness_only=True, exclude_ivs=exc_ivs)["M_ra_trim"]
                    > casa_tau["w2_mono_M_ra_trim"]
                )
            else:
                casa_w2_hit = (
                    w3.compute_clav_mk80_seo_tonal(vq, k_base, r=2, witness_only=True, exclude_ivs=exc_ivs)["seo_gated"]
                    > casa_tau["w2_ster_seo"]
                )

        m_gc: Dict[int, float] = {}
        for semi, r in ((12, 2), (24, 4)):
            if k_base + semi <= MIDI_HI and (k_base + semi) not in out:
                mv = max(m_gen_raw.get(r, -1e9), m_casa.get(r, -1e9))
                if mv > -1e8:
                    m_gc[r] = mv
        if m_gc.get(4, -1e9) > 0.0 and (k_base + 12) not in out and (w2_frz > tau_w2 or casa_w2_hit):
            m_gc[4] = -1e-3
        if m_gc.get(2, -1e9) > 0.0 and m_gc.get(4, -1e9) > 0.0:
            if (w2_frz <= tau_w2) and (not casa_w2_hit) and ((d4 >= d2) or (m_casa.get(4, -1e9) > 0.0 and m_casa.get(2, -1e9) <= 0.0)):
                m_gc[2] = -1e-3
            else:
                m_gc[4] = -1e-3
        for semi, r in ((12, 2), (24, 4)):
            if m_gc.get(r, -1e9) > 0.0:
                cands.append((m_gc[r], k_base + semi))

    if cands:
        win_c, tied_c, _ = w3._select_winner_or_tie(cands)
        if not tied_c and win_c is not None and win_c not in out:
            out.append(win_c)
    return sorted(out)


def _redisambiguate_midpoint_octave(
    vq: Dict[str, Any],
    sf_q: float,
    v3: np.ndarray,
    fl: float,
    S_active: List[int],
    cal: Dict[str, Any],
    cal_s03: Dict[str, Any],
    W_for_fn,
) -> List[int]:
    """Step-1 Midpoint-Octave Re-Disambiguation (`#135` Trap 1C / `#138` §4):
    Whenever `{k_lo, k_lo+12} <= S_active` and `k_lo+24 <= 84` not in `S_active`, compare
    `H_2(S_root, k_lo+12, g)` vs `H_2(S_root, k_lo+24, g)` (`S_root = S_active \\ {k_lo+12}`)
    and swap `k_lo+12 -> k_lo+24` IFF ALL FOUR HOLD (zero new thresholds!):
      `(d4 > tau_r4) & (d4 >= d2) & (w2_frz <= tau_w2) & (not casa_w2_hit(k_lo))`.
    """
    out = list(S_active)
    ivs_full = cal["ivs_full"]
    bmask_full = cal["bmask_full"]
    tau_r4 = cal_s03["tau_r4"]
    tau_w2 = cal_s03["tau_w2"]
    casa_tau = cal["casa_tau"]
    is_mono = sf_q < 1e-10

    for k_lo in sorted(list(out)):
        if (k_lo + 12) in out and (k_lo + 24) <= MIDI_HI and (k_lo + 24) not in out:
            S_root = [ka for ka in out if ka != (k_lo + 12)]
            W_root = np.concatenate([W_for_fn(ka) for ka in S_root], axis=1)
            fit_root = w3._fit_m1_cos6(v3, W_root, fl)
            d2, _ = w3._eval_m1_h2(v3, fl, W_root, W_for_fn(k_lo + 12), fit_S_pre=fit_root)
            d4, fit_r4 = w3._eval_m1_h2(v3, fl, W_root, W_for_fn(k_lo + 24), fit_S_pre=fit_root)
            if d4 <= tau_r4 or d4 < d2:
                continue
            exc_ivs = [iv for ko in S_root if ko != k_lo for iv in ivs_full[ko]]
            ex_mask = np.zeros(2 * N_R1_BANDS, dtype=bool)
            for ko in S_root:
                if ko != k_lo:
                    ex_mask |= bmask_full[ko]
            w2_frz = w3._eval_frozen_w2_witness(
                v3, fl, W_root, W_for_fn(k_lo + 12), W_for_fn(k_lo + 24), fit_r4, k_lo, excl_1d=ex_mask
            )
            if w2_frz > tau_w2:
                continue
            if is_mono:
                casa_w2_hit = (
                    w3.compute_mono_am_fm_ridge(vq, k_lo, r=2, witness_only=True, exclude_ivs=exc_ivs)["M_ra_trim"]
                    > casa_tau["w2_mono_M_ra_trim"]
                )
            else:
                casa_w2_hit = (
                    w3.compute_clav_mk80_seo_tonal(vq, k_lo, r=2, witness_only=True, exclude_ivs=exc_ivs)["seo_gated"]
                    > casa_tau["w2_ster_seo"]
                )
            if not casa_w2_hit:
                out = sorted(S_root + [k_lo + 24])
    return sorted(out)


def infer_s04_arms(
    seg84: np.ndarray,
    cal: Dict[str, Any],
    cal_s03: Dict[str, Any],
    cal_s04: Dict[str, Any],
    vq_pre: Optional[Dict[str, Any]] = None,
    keep_override: Optional[Dict[int, List[int]]] = None,
    arms: Tuple[str, ...] = ("C0_s03", "C1_p1", "C1_notrim", "C2_comb", "C3a_p1p2", "C3b_synergy"),
) -> Dict[str, Any]:
    """Run Step-0/Step-1 (unmodified `M0`), then evaluate all requested S04 Stage 0 arms cleanly on one query."""
    rms_q, sf_q = w3._rms_and_side_frac(seg84)
    vq = vq_pre if vq_pre is not None else w3.extract_rcasa_views(seg84, check_inv=False)[0]
    if rms_q == 0.0:
        return {a: [] for a in arms} | {"k1": None, "s2a": {a: [] for a in arms}}

    # Exact unmodified S02/S03 Step-0 & Step-1 (`M0`)
    tb_o, tb_h1 = {}, {}
    for c in ALL_PITCHES:
        tb_o[c], tb_h1[c] = w3._dual_fine_tbcr_step1(vq, c)
    tbcr_odd_th = cal["tbcr_odd_th"]
    tbcr_h1_th = cal["tbcr_h1_th"]
    feas = [c for c in ALL_PITCHES if tb_h1[c] >= tbcr_h1_th and tb_o[c] >= tbcr_odd_th]
    if not feas:
        return {a: [] for a in arms} | {"k1": None, "s2a": {a: [] for a in arms}}

    W_r1 = cal["W_r1"]
    W_r1_m = cal["W_r1_m"]
    W_base = cal_s04["W_base"]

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
        return {a: [-1] for a in arms} | {"k1": -1, "s2a": {a: [-1] for a in arms}}
    k1 = tied_s1[0]

    ivs_full = cal["ivs_full"]
    bmask_full = cal["bmask_full"]
    coll_upper = cal["coll_upper"]
    bmask_harm = cal_s04["bmask_harm"]
    b_med_k = cal_s04["b_med_k"]

    tau_glob = cal_s04["step2a_glob"]["p95x150"]
    tau_foc = cal_s04["step2a_foc"]["p95x150"]
    tau_trim = cal_s04["step2a_trim"]["p95x150"]
    tau_excl = cal_s04["parent_excl"]["p95x150"]
    tau_comb_standalone = cal_s04["comb_all_e2"]["p95x150"]
    tau_comb_excl = cal_s04["comb_excl_e2"]["p95x150"]

    res_final: Dict[str, Any] = {"k1": k1, "s2a": {}, "diag_j_gap_parent": 0}

    # --- C0: Exact S03 cell_d_gen_eq_casa ---
    if "C0_s03" in arms:
        _, _, sc_s03, _ = w3.infer_query_s03(seg84, cal, cal_s03, keep_override=keep_override, check_inv=False, vq_pre=vq)
        res_final["C0_s03"] = [MIDI_LO + j for j in range(N_KEYS) if sc_s03[j] > 0.0]
        res_final["s2a"]["C0_s03"] = res_final["C0_s03"]

    # Cache expensive M1_cos6 + E_long Step-2A evaluations keyed by sorted tuple(S_active) so C1/C1_notrim/C3a/C3b share!
    eval_cache: Dict[Tuple[int, ...], Dict[str, Any]] = {}

    def _get_step2a_evals(S_act: List[int], include_comb_shortlist: bool) -> Dict[str, Any]:
        key = (tuple(sorted(S_act)), include_comb_shortlist)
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
        s_mm, s_raw = screen_residual_49keys(v3, fl, W_S, fit_S, S_act, coll_S, bmask_S, bmask_harm, _W_base_for)

        comb_map: Dict[int, Dict[str, float]] = {}
        extra_c: List[int] = []
        if include_comb_shortlist:
            for k2 in ALL_PITCHES:
                if k2 in S_act or k2 in coll_S:
                    continue
                comb_map[k2] = compute_elong_residual_comb(vq, k2, ivs_S, B_med=b_med_k[k2])
            extra_c = [kk for kk in sorted(comb_map, key=lambda z: comb_map[z]["comb_all_e2"], reverse=True)[:3] if comb_map[kk]["comb_all_e2"] > 0.0]

        cands = _make_shortlist_and_parents(s_mm, s_raw, S_act, coll_S, bmask_S, bmask_harm, extra_cands=extra_c)
        ev_map: Dict[int, Dict[str, Any]] = {}
        for k2 in cands:
            U_1d = bmask_harm[k2] & ~bmask_S
            ev_map[k2] = eval_m1_step2a_candidate(v3, fl, W_S, _W_for(k2, False), fit_S, U_1d)
            if k2 not in comb_map:
                comb_map[k2] = compute_elong_residual_comb(vq, k2, ivs_S, B_med=b_med_k[k2])

        # Second-wave parent closure on top-2 evaluated candidates
        top2 = sorted(ev_map.keys(), key=lambda z: ev_map[z]["dJ_glob"], reverse=True)[:2]
        for kc in top2:
            for d in OVERTONE_DELTAS:
                kp = kc - d
                if kp < MIDI_LO or kp in S_act or kp in coll_S or kp in ev_map:
                    continue
                U_p = bmask_harm[kp] & ~bmask_S
                if int(np.sum(U_p)) >= 2:
                    ev_map[kp] = eval_m1_step2a_candidate(v3, fl, W_S, _W_for(kp, False), fit_S, U_p)
                    if kp not in comb_map:
                        comb_map[kp] = compute_elong_residual_comb(vq, kp, ivs_S, B_med=b_med_k[kp])

        bundle = {
            "ivs_S": ivs_S,
            "bmask_S": bmask_S,
            "coll_S": coll_S,
            "W_S": W_S,
            "fit_S": fit_S,
            "ev_map": ev_map,
            "comb_map": comb_map,
            "bwd_cache": {},
            "excl_cache": {},
        }
        eval_cache[key] = bundle
        return bundle

    def _run_m1_step2a_mode(mode: str) -> List[int]:
        use_trim = mode != "C1_notrim"
        use_comb = mode in ("C3a_p1p2", "C3b_synergy")
        use_synergy = mode == "C3b_synergy"

        S_act = [k1]
        while len(S_act) < 3:
            bd = _get_step2a_evals(S_act, include_comb_shortlist=use_comb)
            ev_map = bd["ev_map"]
            comb_map = bd["comb_map"]
            bmask_S = bd["bmask_S"]
            ivs_S = bd["ivs_S"]
            W_S = bd["W_S"]

            # Forward pass check
            acc: List[int] = []
            for k2, ev in ev_map.items():
                dg, df, dt = ev["dJ_glob"], ev["db_foc_frz"], ev["db_foc_trim"]
                ce2 = comb_map[k2]["comb_all_e2"] if k2 in comb_map else 0.0
                # Standard Probe 1 pass
                ok_fwd = (dg > tau_glob) and (df > tau_foc) and ((not use_trim) or (dt > tau_trim))
                if use_comb and ok_fwd:
                    # Lightweight non-truncating E_long corroboration (kills pure noise/bell ripples if 0 unmasked E_long lines)
                    # Note: keep very low floor (ce2 > 0.5 dB => >=2 unmasked harmonics > 8.5 dB) or test strictly
                    if ce2 <= 0.5:
                        ok_fwd = False
                if (not ok_fwd) and use_synergy:
                    # C3b high-SNR E_long synergy: when E_long proves >=2 unmasked harmonics >=16 dB (ce2 >= 8.0 dB),
                    # allow relaxed M1_cos6 global/focused gate safely above EQ bell ceiling (0.185) & k=58->57 (0.120)!
                    t_g_syn = max(0.25, 0.70 * tau_glob)
                    t_f_syn = max(0.20, 0.70 * tau_foc)
                    t_t_syn = max(0.10, 0.60 * tau_trim)
                    if ce2 >= 8.0 and dg > t_g_syn and df > t_f_syn and dt > t_t_syn:
                        ok_fwd = True
                if not ok_fwd:
                    continue

                # Bug-2-fixed matched-unit backward guard (`dJ_bwd > tau_glob_eff`)
                if k2 not in bd["bwd_cache"]:
                    bd["bwd_cache"][k2] = eval_m1_backward_guard(v3, fl, S_act, k2, lambda kk: _W_for(kk, False), ev["fit_all"][0])
                bwd_th = max(0.25, 0.70 * tau_glob) if (use_synergy and ce2 >= 8.0 and dg <= tau_glob) else tau_glob
                if bd["bwd_cache"][k2] > bwd_th:
                    acc.append(k2)

            if not acc:
                break

            # Rank accepting candidates by dJ_glob
            win_k, tied_k, _ = w3._select_winner_or_tie([(ev_map[kk]["dJ_glob"], kk) for kk in acc])
            if tied_k or win_k is None:
                break

            # Symmetric Joint Overtone-Parent Arbitration (`#138` §3)
            def _excl_pair(kp: int, kc: int) -> Tuple[float, float]:
                pk = (kp, kc)
                if pk not in bd["excl_cache"]:
                    m_ex = bmask_harm[kp] & ~(bmask_S | bmask_full[kc])
                    dex, _ = eval_frozen_parent_excl(
                        v3, fl, W_S, _W_for(kp, False), _W_for(kc, False),
                        ev_map[kc]["fit_all"], m_ex, fit_kp=ev_map[kp]["fit_all"]
                    )
                    cex = compute_elong_residual_comb(vq, kp, ivs_S + ivs_full[kc], B_med=b_med_k[kp])["comb_all_e2"]
                    bd["excl_cache"][pk] = (dex, cex)
                return bd["excl_cache"][pk]

            chosen = win_k
            # Case A: Parent Demotion — if chosen = k_p has accepting overtone k_c in acc, keep k_p iff exclusive proof clears!
            acc_overtones = [kc for kc in acc if (kc - chosen) in OVERTONE_DELTAS]
            if acc_overtones:
                best_ov = max(acc_overtones, key=lambda kc: ev_map[kc]["dJ_glob"])
                dex, cex = _excl_pair(chosen, best_ov)
                parent_ok = (dex > tau_excl) and ((not use_comb) or (cex > 0.5))
                if not parent_ok:
                    chosen = best_ov
            else:
                # Case B: Parent Promotion — if chosen = k_c has accepting parent k_p in acc with exclusive proof & J(kp)<=J(kc)
                valid_parents = []
                for kp in acc:
                    if (chosen - kp) in OVERTONE_DELTAS:
                        dex, cex = _excl_pair(kp, chosen)
                        ex_ok = (dex > tau_excl) and ((not use_comb) or (cex > 0.5))
                        if ex_ok:
                            if ev_map[kp]["fit_all"][0] <= ev_map[chosen]["fit_all"][0] + 1e-9:
                                valid_parents.append(kp)
                            else:
                                res_final["diag_j_gap_parent"] += 1
                if valid_parents:
                    chosen = min(valid_parents)

            S_act.append(chosen)

        # Step-1 Midpoint-Octave Re-Disambiguation (`#135` Trap 1C / `#138` §4)
        S_act = _redisambiguate_midpoint_octave(vq, sf_q, v3, fl, S_act, cal, cal_s03, lambda kk: _W_for(kk, False))
        return sorted(S_act)

    for mode in ("C1_p1", "C1_notrim", "C3a_p1p2", "C3b_synergy"):
        if mode in arms:
            s2a = _run_m1_step2a_mode(mode)
            res_final["s2a"][mode] = s2a
            res_final[mode] = _run_step2b_s03(vq, sf_q, v3, fl, s2a, cal, cal_s03, cal_s04, lambda kk: _W_for(kk, False), use_ontarget_guard=False)

    # --- C2: Pure Probe 2 E_long Comb Standalone (to measure EQ bell slope trapdoor directly!) ---
    if "C2_comb" in arms:
        S_c2 = [k1]
        while len(S_c2) < 3:
            ivs_S = [iv for ka in S_c2 for iv in ivs_full[ka]]
            coll_S: Set[int] = set()
            for ka in S_c2:
                coll_S |= coll_upper[ka]
            cands_c2 = []
            for k2 in ALL_PITCHES:
                if k2 in S_c2 or k2 in coll_S:
                    continue
                ce2 = compute_elong_residual_comb(vq, k2, ivs_S, B_med=b_med_k[k2])["comb_all_e2"]
                if ce2 > tau_comb_standalone:
                    cands_c2.append((ce2, k2))
            if not cands_c2:
                break
            cands_c2.sort(reverse=True)
            S_c2.append(cands_c2[0][1])
        res_final["s2a"]["C2_comb"] = sorted(S_c2)
        res_final["C2_comb"] = _run_step2b_s03(vq, sf_q, v3, fl, S_c2, cal, cal_s03, cal_s04, lambda kk: _W_for(kk, False), use_ontarget_guard=False)

    return res_final


# =============================================================================
# 6. Synthetic Unit Self-Test (`--selftest`, zero data touched, < 5 s)
# =============================================================================

def run_selftest() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261216)

    # 1. Build synthetic 2-note & 1-note stereo signals (48 kHz, 84,000 samples)
    t = np.arange(LEN_REG, dtype=np.float64) / float(SR)
    env = np.where(t < 0.75, np.exp(-1.5 * t), np.exp(-1.5 * 0.75) * np.exp(-12.0 * np.maximum(0.0, t - 0.75)))

    def _synth_note(midi: int, amp: float, stereo: bool, detune_hz: float = 0.0) -> np.ndarray:
        f0 = w3.midi_to_hz(midi) + detune_hz
        sig_l = np.zeros_like(t)
        sig_r = np.zeros_like(t)
        for h in range(1, 11):
            if h * f0 > 4600.0:
                break
            a_h = amp / (h ** 1.1)
            ph_l = 2.0 * np.pi * h * f0 * t + 0.1 * h
            ph_r = ph_l + (0.6 if stereo and (h % 2 == 0) else (0.3 if stereo else 0.0))
            if stereo:
                ph_r = ph_r + 0.08 * np.sin(2.0 * np.pi * 1.4 * t)
            sig_l += a_h * np.sin(ph_l)
            sig_r += a_h * np.sin(ph_r)
        return np.stack([sig_l * env, sig_r * env], axis=1)

    seg_40 = _synth_note(40, 0.20, stereo=False)
    seg_53 = _synth_note(53, 0.03, stereo=False)  # -16.5 dB quiet minor-9th partner!
    seg_mix = seg_40 + seg_53
    seg_mix_half = 0.5 * seg_mix

    vq1, inv1 = w3.extract_rcasa_views(seg_mix, check_inv=True)
    vq2, _ = w3.extract_rcasa_views(seg_mix_half, check_inv=False)
    assert inv1 < 1e-6, f"rFFT/irFFT inverse failed: {inv1}"

    # 2. Check Probe 2 exact 0.5x scale invariance & empty-ring guard (`bg_bins < 4` -> 0.0, NOT +417.8 dB!)
    f40 = w3.midi_to_hz(40)
    ivs_40 = [(h * f40 - 4.0, h * f40 + 4.0) for h in range(1, 20)]
    c1 = compute_elong_residual_comb(vq1, 53, ivs_40, B_med=0.0)
    c2 = compute_elong_residual_comb(vq2, 53, ivs_40, B_med=0.0)
    assert abs(c1["comb_all_e2"] - c2["comb_all_e2"]) < 1e-9, f"Probe 2 scale diff: {c1} vs {c2}"
    assert c1["comb_all_e2"] > 10.0, f"Quiet -16.5 dB partner should score high in E_long comb: {c1}"
    # Empty-ring guard test: mask entire [0, 5000 Hz] -> must return 0.0, NEVER +417 dB!
    c_empty = compute_elong_residual_comb(vq1, 53, [(0.0, 5000.0)], B_med=0.0)
    assert c_empty["comb_all_e2"] == 0.0 and c_empty["n_all"] == 0, f"Empty-ring guard failed: {c_empty}"
    # Mask background rings only (leaving harmonic centers unmasked -> bg_bins == 0 -> must skip!)
    f53 = w3.midi_to_hz(53)
    ivs_bg_wipe = [(h * f53 - 26.0, h * f53 - 5.0) for h in range(1, 14)] + [(h * f53 + 5.0, h * f53 + 26.0) for h in range(1, 14)]
    c_bgwipe = compute_elong_residual_comb(vq1, 53, ivs_bg_wipe, B_med=0.0)
    assert c_bgwipe["comb_all_e2"] == 0.0, f"Background-wipe empty-ring guard failed: {c_bgwipe}"

    # 3. Check Probe 1 `_fit_beta05_mm_vecfloor`, `eval_m1_step2a_candidate`, `eval_frozen_parent_excl` 0.5x scale invariance!
    v_40 = w3.extract_rcasa_views(seg_40, check_inv=False)[0]["r1_bands"].reshape(-1, 1)
    v_53 = w3.extract_rcasa_views(seg_53, check_inv=False)[0]["r1_bands"].reshape(-1, 1)
    v_65 = w3.extract_rcasa_views(_synth_note(65, 0.10, stereo=False), check_inv=False)[0]["r1_bands"].reshape(-1, 1)
    v3_1 = vq1["r1_bands"]
    v3_2 = vq2["r1_bands"]
    fl1 = max(float(np.mean(v3_1[2])) * 1e-4, 1e-12)
    fl2 = max(float(np.mean(v3_2[2])) * 1e-4, 1e-12)
    fit_s1 = w3._fit_m1_cos6(v3_1, v_40, fl1)
    fit_s2 = w3._fit_m1_cos6(v3_2, v_40, fl2)

    bm_40 = np.zeros(2 * N_R1_BANDS, dtype=bool)
    bm_53 = np.zeros(2 * N_R1_BANDS, dtype=bool)
    bm_65 = np.zeros(2 * N_R1_BANDS, dtype=bool)
    for k_t, bm in ((40, bm_40), (53, bm_53), (65, bm_65)):
        fk = w3.midi_to_hz(k_t)
        for h in range(1, 11):
            if h * fk > 4600.0:
                break
            j = int(np.argmin(np.abs(R1_CENTERS - h * fk)))
            bm[j] = True

    U_53 = bm_53 & ~bm_40
    ev1 = eval_m1_step2a_candidate(v3_1, fl1, v_40, v_53, fit_s1, U_53)
    ev2 = eval_m1_step2a_candidate(v3_2, fl2, v_40, v_53, fit_s2, U_53)
    assert abs(ev1["dJ_glob"] - ev2["dJ_glob"]) < 1e-9, f"dJ_glob scale diff: {ev1['dJ_glob']} vs {ev2['dJ_glob']}"
    assert abs(ev1["db_foc_frz"] - ev2["db_foc_frz"]) < 1e-9, f"db_foc_frz scale diff: {ev1['db_foc_frz']} vs {ev2['db_foc_frz']}"
    assert abs(ev1["db_foc_trim"] - ev2["db_foc_trim"]) < 1e-9, f"db_foc_trim scale diff: {ev1['db_foc_trim']} vs {ev2['db_foc_trim']}"
    assert ev1["db_foc_frz"] > 0.2 and ev1["db_foc_trim"] > 0.1, f"Synthetic -16.5 dB 53 should clear focused gain: {ev1}"

    # Verify parent (53) beats overtone (65) on exclusive bands of 53 when true signal is 40+53
    ev_65 = eval_m1_step2a_candidate(v3_1, fl1, v_40, v_65, fit_s1, bm_65 & ~bm_40)
    m_excl_53 = bm_53 & ~(bm_40 | bm_65)
    dex1, _ = eval_frozen_parent_excl(v3_1, fl1, v_40, v_53, v_65, ev_65["fit_all"], m_excl_53, fit_kp=ev1["fit_all"])
    dex2, _ = eval_frozen_parent_excl(v3_2, fl2, v_40, v_53, v_65, w3._eval_m1_h2(v3_2, fl2, v_40, v_65, fit_S_pre=fit_s2)[1], m_excl_53, fit_kp=ev2["fit_all"])
    assert abs(dex1 - dex2) < 1e-9, f"d_excl_frz scale diff: {dex1} vs {dex2}"
    assert dex1 > 0.1, f"True parent 53 should dominate overtone 65 on exclusive bands: {dex1}"

    # Verify vector-floor MM monotonicity & 0.5x invariance
    smm1, sraw1 = screen_residual_49keys(v3_1, fl1, v_40, fit_s1, [40], set(), bm_40, {53: bm_53, **{k: np.zeros(2*N_R1_BANDS, dtype=bool) for k in ALL_PITCHES if k != 53}}, lambda kk: v_53)
    smm2, sraw2 = screen_residual_49keys(v3_2, fl2, v_40, fit_s2, [40], set(), bm_40, {53: bm_53, **{k: np.zeros(2*N_R1_BANDS, dtype=bool) for k in ALL_PITCHES if k != 53}}, lambda kk: v_53)
    assert abs(smm1[53] - smm2[53]) < 1e-9 and abs(sraw1[53] - sraw2[53]) < 1e-9, f"screen scale diff: {smm1} vs {smm2}"
    assert smm1[53] > 0.0, f"s_res_mm should be positive on true partner: {smm1[53]}"

    # 4. Check Probe 3 exact 0.5x scale invariance (mono & stereo)
    seg_oct_m = _synth_note(40, 0.20, stereo=False) + _synth_note(52, 0.04, stereo=False, detune_hz=1.8)
    vq_m1 = w3.extract_rcasa_views(seg_oct_m, check_inv=False)[0]
    vq_m2 = w3.extract_rcasa_views(0.5 * seg_oct_m, check_inv=False)[0]
    pm1 = compute_probe3_am_fm(vq_m1, 40, mode="mono")
    pm2 = compute_probe3_am_fm(vq_m2, 40, mode="mono")
    for kk in pm1:
        assert abs(pm1[kk] - pm2[kk]) < 1e-9, f"Probe 3 mono scale diff on {kk}: {pm1[kk]} vs {pm2[kk]}"
    assert pm1["M_coh_df45"] > 0.05, f"Synthetic 1.8 Hz beating octave should register in M_coh_df45: {pm1}"

    seg_oct_s = _synth_note(40, 0.20, stereo=True) + _synth_note(52, 0.08, stereo=True, detune_hz=1.8)
    vq_s1 = w3.extract_rcasa_views(seg_oct_s, check_inv=False)[0]
    vq_s2 = w3.extract_rcasa_views(0.5 * seg_oct_s, check_inv=False)[0]
    ps1 = compute_probe3_am_fm(vq_s1, 40, mode="stereo")
    ps2 = compute_probe3_am_fm(vq_s2, 40, mode="stereo")
    for kk in ps1:
        assert abs(ps1[kk] - ps2[kk]) < 1e-9, f"Probe 3 stereo scale diff on {kk}: {ps1[kk]} vs {ps2[kk]}"

    print(json.dumps({
        "selftest": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "inv_err": inv1,
        "p1_ev": {"dJ_glob": round(ev1["dJ_glob"], 6), "db_foc_frz": round(ev1["db_foc_frz"], 6), "db_foc_trim": round(ev1["db_foc_trim"], 6), "d_excl_53_vs_65": round(dex1, 6), "s_res_mm_53": round(smm1[53], 6)},
        "p2_comb_53": c1,
        "p3_mono": {k: round(v, 5) for k, v in pm1.items()},
        "p3_stereo": {k: round(v, 5) for k, v in ps1.items()},
    }, indent=2))


# =============================================================================
# 7. Zero-Query Full Audit Driver (Run ONLY via `@custodian` — 0 Blind Queries!)
# =============================================================================

_EQ_TARGET_LABELS = frozenset(((40,), (41,), (40, 52), (40, 53), (40, 64), (40, 47)))


def _load_panel_enrollment(panel: str) -> Tuple[np.ndarray, List[np.ndarray], Dict[int, np.ndarray]]:
    """Load ONLY public enrollment stream (`0` blind queries, `0` private files) with explicit `copy=True` RAM guard.
    Computes exact `2,401`-tap EQ (`custodian.material(full[6000:-6000], True)[498000:582000]`) inline for
    `E2/F2` singles and `(40,52)/(40,53)/(40,64)/(40,47)` pairs before `del full` (zero step-edge discontinuity, 0 extra RAM!).
    """
    if str(HANDOFF_ROOT) not in sys.path:
        sys.path.insert(0, str(HANDOFF_ROOT))
    import custodian  # type: ignore

    segs: List[np.ndarray] = []
    labels: List[List[float]] = []
    eq_segs: Dict[int, np.ndarray] = {}

    for idx, (full, lbl) in enumerate(custodian.stream(DOT_ROOT / "AB-Lab", panel, "enrollment")):
        # Mandatory copy=True RAM guard (prevents 11.7 GB .base pinning!)
        s84 = np.array(full[REG_START:REG_END], dtype=np.float64, copy=True)
        s84.flags.writeable = False
        segs.append(s84)
        row = [0.0] * N_KEYS
        for k in lbl:
            row[int(k) - MIDI_LO] = 1.0
        labels.append(row)
        tup_lbl = tuple(sorted(int(x) for x in lbl))
        if tup_lbl in _EQ_TARGET_LABELS:
            eq_full = custodian.material(np.array(full[6000:-6000], dtype=np.float64, copy=True), True)
            eq_s84 = np.array(eq_full[REG_START:REG_END], dtype=np.float64, copy=True)
            eq_s84.flags.writeable = False
            eq_segs[idx] = eq_s84
            del eq_full
        del full

    book = np.asarray(labels, dtype=np.float64)
    gc.collect()
    return book, segs, eq_segs


def _build_synthetic_trios_and_high_controls(cal_dst: Dict[str, Any], segs_dst: List[np.ndarray]) -> Dict[str, List[Tuple[str, List[int], np.ndarray]]]:
    """Build deterministic zero-query synthetic 3-note trios (`80`: `32` disjoint, `32` oct+3rd, `16` 2-oct+mid)
    + `20` true-high-note counterexamples (`40_65, 52_68, 39_64, 47_52, 48_55`) strictly from public `dst` enrollment!
    """
    by_lbl = cal_dst["by_lbl"]
    bases_k = cal_dst["bases_k"]

    def _base_seg(k: int, b_idx: int) -> np.ndarray:
        return segs_dst[by_lbl[(k,)][bases_k[k][b_idx]]]

    # 32 disjoint 3-note trios (4 base combos x 8 chords)
    disj_specs = [
        (39, 52, 53), (40, 47, 53), (40, 53, 55), (42, 47, 55),
        (40, 52, 55), (42, 53, 55), (39, 47, 52), (47, 52, 53),
    ]
    disj_trios = []
    for k1, k2, k3 in disj_specs:
        for bi in range(4):
            # Mix varied velocity/instrument base indices (0=pp CL, 1=ff CL, 2=pp MK, 3=ff MK)
            s = _base_seg(k1, bi) + _base_seg(k2, (bi + 1) % 4) + _base_seg(k3, (bi + 2) % 4)
            disj_trios.append((f"{k1}_{k2}_{k3}_b{bi}", sorted([k1, k2, k3]), s))

    # 32 octave + 3rd-note trios (4 chords x 8 combos)
    oct3_specs = [(40, 52, 53), (42, 54, 55), (40, 52, 55), (40, 47, 52)]
    oct3_trios = []
    for k1, k2, k3 in oct3_specs:
        for bi in range(8):
            b1 = bi % 4
            b2 = (bi // 2) % 4
            b3 = (bi + 1) % 4
            s = _base_seg(k1, b1) + _base_seg(k2, b2) + _base_seg(k3, b3)
            oct3_trios.append((f"{k1}_{k2}_{k3}_c{bi}", sorted([k1, k2, k3]), s))

    # 16 two-octave + middle-voice trios (`40_47_64`, `40_53_64` x 8 combos)
    two_oct_specs = [(40, 47, 64), (40, 53, 64)]
    two_oct_trios = []
    for k1, k2, k3 in two_oct_specs:
        for bi in range(8):
            s = _base_seg(k1, bi % 4) + _base_seg(k2, (bi // 2) % 4) + _base_seg(k3, (bi + 1) % 4)
            two_oct_trios.append((f"{k1}_{k2}_{k3}_w{bi}", sorted([k1, k2, k3]), s))

    # 20 true-high-note counterexamples (`40_65, 52_68, 39_64, 47_52, 48_55` x 4 base combos)
    # Specifically guards against overtone-parent pulling true high notes down to phantom parents!
    high_specs = [(40, 65), (52, 68), (39, 64), (47, 52), (48, 55)]
    high_pairs = []
    for k1, k2 in high_specs:
        for bi in range(4):
            s = _base_seg(k1, bi) + _base_seg(k2, (bi + 1) % 4)
            high_pairs.append((f"{k1}_{k2}_h{bi}", sorted([k1, k2]), s))

    return {
        "disjoint_32": disj_trios,
        "oct_plus_3rd_32": oct3_trios,
        "two_oct_mid_16": two_oct_trios,
        "true_high_20": high_pairs,
    }


def _pair_stratum_info(cal_dst: Dict[str, Any], segs_dst: List[np.ndarray], k_lo: int, k_hi: int, idx: int) -> Tuple[str, str, float]:
    """Identify `(inst_pair, vel_tag, rms_ratio_db)` strictly from public `dst` single-note base takes."""
    by_lbl = cal_dst["by_lbl"]
    bases_k = cal_dst["bases_k"]
    sf_enr = cal_dst["sf_enr"]
    ia, ib = w3._match_pair_bases(segs_dst[idx], by_lbl[(k_lo,)], bases_k[k_lo], by_lbl[(k_hi,)], bases_k[k_hi], lambda j: segs_dst[j])
    idx_a = by_lbl[(k_lo,)][ia]
    idx_b = by_lbl[(k_hi,)][ib]
    inst_a = "MK" if sf_enr[idx_a] >= 1e-10 else "CL"
    inst_b = "MK" if sf_enr[idx_b] >= 1e-10 else "CL"
    r_a = float(np.sqrt(np.mean(segs_dst[idx_a] ** 2))) + 1e-30
    r_b = float(np.sqrt(np.mean(segs_dst[idx_b] ** 2))) + 1e-30
    db_diff = 20.0 * math.log10(min(r_a, r_b) / max(r_a, r_b))
    vel_tag = "ff_pp" if db_diff <= -10.0 else "balanced"
    return f"{inst_a}+{inst_b}", vel_tag, round(db_diff, 2)


def run_full_audit() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arms = ("C0_s03", "C1_p1", "C1_notrim", "C2_comb", "C3a_p1p2", "C3b_synergy")

    # Load and calibrate both panels strictly from public enrollment (`0` blind queries!)
    books: Dict[str, np.ndarray] = {}
    segs_p: Dict[str, List[np.ndarray]] = {}
    eq_segs_p: Dict[str, Dict[int, np.ndarray]] = {}
    cals: Dict[str, Dict[str, Any]] = {}
    cals_s03: Dict[str, Dict[str, Any]] = {}
    cals_s04: Dict[str, Dict[str, Any]] = {}

    for panel in ("old", "new"):
        tp = time.perf_counter()
        bk, sg, eq_sg = _load_panel_enrollment(panel)
        books[panel] = bk
        segs_p[panel] = sg
        eq_segs_p[panel] = eq_sg
        cals[panel] = w3.calibrate_cell_d(lambda i, _s=sg: _s[i], bk)
        cals_s03[panel] = w3.calibrate_s03_m1_cos6(cals[panel])
        cals_s04[panel] = calibrate_s04_panel(cals[panel], cals_s03[panel])
        print(f"[{panel}] calibrated in {time.perf_counter() - tp:.1f}s (S04 cal={cals_s04[panel]['cal_time_s']}s)", flush=True)

    report: Dict[str, Any] = {
        "study": "S04_non_tbcr_residual_stage0",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script_sha256": sha256_file(Path(__file__)),
        "worker_s03_sha256": sha256_file(S03_DIR / "worker_s03.py"),
        "queries_touched": 0,
        "private_files_touched": 0,
        "calibrations": {},
        "directions": {},
    }

    for panel in ("old", "new"):
        c4 = cals_s04[panel]
        c3 = cals_s03[panel]
        report["calibrations"][panel] = {
            "s03_tau": {"r2": c3["tau_r2"], "r4": c3["tau_r4"], "w2": c3["tau_w2"]},
            "step2a_glob": c4["step2a_glob"],
            "step2a_foc": c4["step2a_foc"],
            "step2a_trim": c4["step2a_trim"],
            "parent_excl": c4["parent_excl"],
            "parent_excl_trim": c4["parent_excl_trim"],
            "comb_all_e2": c4["comb_all_e2"],
            "comb_all_e23": c4["comb_all_e23"],
            "comb_odd_dropmax": c4["comb_odd_dropmax"],
            "comb_excl_e2": c4["comb_excl_e2"],
            "step2b_on2": c4["step2b_on2"],
            "step2b_on4": c4["step2b_on4"],
            "probe3": c4["probe3"],
        }

    # Evaluate TRUE Cross-Bank BOTH directions (`old_on_new`, `new_on_old`)
    for src, dst in (("old", "new"), ("new", "old")):
        td = time.perf_counter()
        dname = f"{src}_on_{dst}"
        cal_s, c03_s, c04_s = cals[src], cals_s03[src], cals_s04[src]
        cal_d, segs_d, eq_segs_d = cals[dst], segs_p[dst], eq_segs_p[dst]
        by_lbl_d = cal_d["by_lbl"]
        cmap_d = cal_d["cmap_k"]
        sf_d = cal_d["sf_enr"]
        views_d = cal_d["views_enr"]

        def _is_real_d(k: int, pos: int) -> bool:
            cset = cmap_d[k][pos]
            if len(cset) == 1:
                return True
            bl = sorted(cset)
            return (sf_d[by_lbl_d[(k,)][bl[0]]] >= 1e-10) != (sf_d[by_lbl_d[(k,)][bl[1]]] >= 1e-10)

        def _single_stratum(k: int, pos: int) -> str:
            cset = cmap_d[k][pos]
            if len(cset) == 1:
                return "base_stereo" if sf_d[by_lbl_d[(k,)][pos]] >= 1e-10 else "base_mono"
            return "cross_linked"

        # ------------------------------------------------------------------
        # A. 392 TRUE Cross-Bank Singles + F-S04-1 Separation & k=58 / s033 Audit
        # ------------------------------------------------------------------
        sing_exact = {a: 0 for a in arms}
        sing_by_st = {a: {"base_mono": 0, "base_stereo": 0, "cross_linked": 0} for a in arms}
        sing_fps = {a: [] for a in arms}
        s033_pulls = {a: 0 for a in arms}
        k58_fps = {a: 0 for a in arms}

        # Direct F-S04-1 ceilings on TRUE XB 392 singles (read-only audit!)
        xb_sing_max = {
            "dJ_glob": 0.0, "db_foc_frz": 0.0, "db_foc_trim": 0.0,
            "comb_all_e2": 0.0, "comb_all_e23": 0.0, "comb_odd_dropmax": 0.0,
            "p3_mono_df25": 0.0, "p3_mono_df45": 0.0, "p3_mono_disp25": 0.0, "p3_mono_disp45": 0.0,
            "p3_ster_ear": 0.0, "p3_ster_disp": 0.0, "p3_ster_abs_disp": 0.0,
        }
        p3_mono_top5: List[Tuple[float, int, int, float]] = []

        for k in ALL_PITCHES:
            for pos, idx in enumerate(by_lbl_d[(k,)]):
                if not _is_real_d(k, pos):
                    continue
                st = _single_stratum(k, pos)
                vq = views_d[idx]
                out = infer_s04_arms(segs_d[idx], cal_s, c03_s, c04_s, vq_pre=vq, arms=arms)
                for a in arms:
                    pred = out[a]
                    if pred == [k]:
                        sing_exact[a] += 1
                        sing_by_st[a][st] += 1
                    else:
                        sing_fps[a].append({"k": k, "pos": pos, "st": st, "pred": pred, "s2a": out["s2a"][a]})
                        if k == 58:
                            k58_fps[a] += 1
                        if k == 52 and (39 in pred or 40 in pred):
                            s033_pulls[a] += 1

                # Direct Probe 2 & Probe 3 XB ceilings on singles
                ivs_k = cal_s["ivs_full"][k]
                coll_k = cal_s["coll_upper"][k]
                for k2 in ALL_PITCHES:
                    if k2 == k or k2 in coll_k:
                        continue
                    cm = compute_elong_residual_comb(vq, k2, ivs_k, B_med=c04_s["b_med_k"][k2])
                    if cm["comb_all_e2"] > xb_sing_max["comb_all_e2"]:
                        xb_sing_max["comb_all_e2"] = cm["comb_all_e2"]
                    if cm["comb_all_e23"] > xb_sing_max["comb_all_e23"]:
                        xb_sing_max["comb_all_e23"] = cm["comb_all_e23"]
                    if cm["comb_odd_dropmax"] > xb_sing_max["comb_odd_dropmax"]:
                        xb_sing_max["comb_odd_dropmax"] = cm["comb_odd_dropmax"]

                if k <= MIDI_HI - 12:
                    if sf_d[idx] < 1e-10:
                        r3 = compute_probe3_am_fm(vq, k, mode="mono")
                        for kk, field in (
                            ("p3_mono_df25", "M_coh_df25"),
                            ("p3_mono_df45", "M_coh_df45"),
                            ("p3_mono_disp25", "M_coh_disp25"),
                            ("p3_mono_disp45", "M_coh_disp45"),
                        ):
                            if r3[field] > xb_sing_max[kk]:
                                xb_sing_max[kk] = r3[field]
                        p3_mono_top5.append((r3["M_coh_df45"], k, pos, r3["M_coh_df25"]))
                    else:
                        r3 = compute_probe3_am_fm(vq, k, mode="stereo")
                        for kk, field in (
                            ("p3_ster_ear", "M_ear_trim"),
                            ("p3_ster_disp", "M_ear_disp"),
                            ("p3_ster_abs_disp", "M_ear_abs_disp"),
                        ):
                            if r3[field] > xb_sing_max[kk]:
                                xb_sing_max[kk] = r3[field]

        p3_mono_top5.sort(reverse=True)
        # Empty H_0 check (real row 666 + zero buffer)
        h0_out = infer_s04_arms(segs_d[666], cal_s, c03_s, c04_s, arms=arms)
        h0_z = infer_s04_arms(np.zeros((LEN_REG, 2), dtype=np.float64), cal_s, c03_s, c04_s, arms=arms)
        empty_h0_clean = all(h0_out[a] == [] and h0_z[a] == [] for a in arms)

        # ------------------------------------------------------------------
        # B. 16 Real 2,401-Tap EQ'd E2/F2 Singles + 16 EQ'd 2-Note Pairs
        # ------------------------------------------------------------------
        eq_sing_fps = {a: 0 for a in arms}
        eq_sing_details = {a: [] for a in arms}
        eq_p3_drift = {"mono_df45": 0.0, "mono_df25": 0.0, "ster_ear_disp": 0.0}
        eq_comb_max_51_54 = 0.0
        for k in (40, 41):
            for pos, idx in enumerate(by_lbl_d[(k,)]):
                if not _is_real_d(k, pos):
                    continue
                eq_seg = eq_segs_d[idx]
                vq_eq = w3.extract_rcasa_views(eq_seg, check_inv=False)[0]
                out = infer_s04_arms(eq_seg, cal_s, c03_s, c04_s, vq_pre=vq_eq, arms=arms)
                for a in arms:
                    if out[a] != [k]:
                        eq_sing_fps[a] += 1
                        eq_sing_details[a].append({"k": k, "pos": pos, "pred": out[a]})
                # Trap 1E check (`eq_s109 -> 52`, `eq_s107 -> 53`) on E_long comb
                for k_chk in (51, 52, 53, 54):
                    if k_chk not in cal_s["coll_upper"][k]:
                        cm = compute_elong_residual_comb(vq_eq, k_chk, cal_s["ivs_full"][k], B_med=c04_s["b_med_k"][k_chk])
                        if cm["comb_all_e2"] > eq_comb_max_51_54:
                            eq_comb_max_51_54 = cm["comb_all_e2"]
                # Probe 3 EQ drift
                if sf_d[idx] < 1e-10:
                    r_dry = compute_probe3_am_fm(views_d[idx], k, mode="mono")
                    r_eq = compute_probe3_am_fm(vq_eq, k, mode="mono")
                    eq_p3_drift["mono_df45"] = max(eq_p3_drift["mono_df45"], abs(r_eq["M_coh_df45"] - r_dry["M_coh_df45"]))
                    eq_p3_drift["mono_df25"] = max(eq_p3_drift["mono_df25"], abs(r_eq["M_coh_df25"] - r_dry["M_coh_df25"]))
                else:
                    r_dry = compute_probe3_am_fm(views_d[idx], k, mode="stereo")
                    r_eq = compute_probe3_am_fm(vq_eq, k, mode="stereo")
                    eq_p3_drift["ster_ear_disp"] = max(eq_p3_drift["ster_ear_disp"], abs(r_eq["M_ear_disp"] - r_dry["M_ear_disp"]))

        # 16 EQ'd 2-note pairs (40_52, 40_53, 40_64, 40_47 x 4 takes each)
        eq_pair_exact = {a: 0 for a in arms}
        eq_pair_by_p = {a: {} for a in arms}
        for pair in ((40, 52), (40, 53), (40, 64), (40, 47)):
            pkey = f"{pair[0]}_{pair[1]}"
            for a in arms:
                eq_pair_by_p[a][pkey] = 0
            idxs_p = by_lbl_d[pair]
            for take_i in (0, 5, 10, 15):
                idx = idxs_p[take_i]
                eq_seg = eq_segs_d[idx]
                vq_eq = w3.extract_rcasa_views(eq_seg, check_inv=False)[0]
                out = infer_s04_arms(eq_seg, cal_s, c03_s, c04_s, vq_pre=vq_eq, arms=arms)
                for a in arms:
                    if out[a] == list(pair):
                        eq_pair_exact[a] += 1
                        eq_pair_by_p[a][pkey] += 1

        # ------------------------------------------------------------------
        # C. All 176 TRUE Cross-Bank Public Pairs E2E + Stratification + Probe 3 Recall
        # ------------------------------------------------------------------
        pair_total = {a: 0 for a in arms}
        pair_disjoint = {a: 0 for a in arms}
        pair_extra_cases = {a: 0 for a in arms}
        pair_phantom_3rd = {a: 0 for a in arms}
        pair_by_key = {a: {f"{p[0]}_{p[1]}": 0 for p in ALL_PUBLIC_PAIRS} for a in arms}
        pair_by_inst = {a: {"CL+CL": 0, "CL+MK": 0, "MK+CL": 0, "MK+MK": 0} for a in arms}
        pair_ffpp_disj = {a: [0, 0] for a in arms}  # [exact, total]
        pair_errors = {a: [] for a in arms}
        diag_j_gap_total = 0

        # Probe 3 recall & incremental lift over S03 C0_s03
        p3_hits = {
            "mono_coh_df25_tot": 0, "mono_coh_df25_inc": 0,
            "mono_coh_df45_tot": 0, "mono_coh_df45_inc": 0,
            "mono_coh_disp45_tot": 0, "mono_coh_disp45_inc": 0,
            "ster_ear_disp_mc_tot": 0, "ster_ear_disp_mc_inc": 0,
            "ster_ear_disp_mm_tot": 0, "ster_ear_disp_mm_inc": 0,
            "ster_ear_abs_disp_mm_tot": 0, "ster_ear_abs_disp_mm_inc": 0,
        }
        p3_mono_missed_dump = []
        # Direct Probe 2 Dual-Instrument Law check on S03-missed disjoint pairs
        p2_law_missed = {"total": 0, "e2_ge_4": 0, "e2_ge_8": 0, "e23_ge_4": 0, "odd_ge_4": 0}

        # Direct 192 r2 + 192 r4 trio-leaks & incomplete-Step-2A cascade stress test
        trio_leak_p3_mono = 0
        trio_leak_p3_ster = 0
        cascade_stress = {"n_tested": 0, "s03_step2b_fp": 0, "ontarget_guard_fp": 0}
        ontarget_guard_oct_loss = 0

        for pair in ALL_PUBLIC_PAIRS:
            k_lo, k_hi = pair
            pkey = f"{k_lo}_{k_hi}"
            is_disj = pair in DISJOINT_PAIRS
            is_oct = pair in OCTAVE_PAIRS
            for ti, idx in enumerate(by_lbl_d[pair]):
                vq = views_d[idx]
                inst_pair, vel_tag, db_diff = _pair_stratum_info(cal_d, segs_d, k_lo, k_hi, idx)
                out = infer_s04_arms(segs_d[idx], cal_s, c03_s, c04_s, vq_pre=vq, arms=arms)
                diag_j_gap_total += out["diag_j_gap_parent"]
                target = [k_lo, k_hi]
                s03_hit = (out["C0_s03"] == target)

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
                        extra = [x for x in pred if x not in target]
                        if extra:
                            pair_extra_cases[a] += 1
                        if len(pred) >= 3:
                            pair_phantom_3rd[a] += 1
                        if a in ("C1_p1", "C3a_p1p2", "C3b_synergy"):
                            pair_errors[a].append({
                                "pair": pkey, "ti": ti, "inst": inst_pair, "vel": vel_tag, "db": db_diff,
                                "k1": out["k1"], "s2a": out["s2a"][a], "pred": pred,
                            })

                # Probe 2 Dual-Instrument Law check on S03-missed disjoint pairs
                if is_disj and not s03_hit and out["k1"] in target:
                    k_miss = k_hi if out["k1"] == k_lo else k_lo
                    cm = compute_elong_residual_comb(vq, k_miss, cal_s["ivs_full"][out["k1"]], B_med=c04_s["b_med_k"][k_miss])
                    p2_law_missed["total"] += 1
                    if cm["comb_all_e2"] >= 4.0:
                        p2_law_missed["e2_ge_4"] += 1
                    if cm["comb_all_e2"] >= 8.0:
                        p2_law_missed["e2_ge_8"] += 1
                    if cm["comb_all_e23"] >= 4.0:
                        p2_law_missed["e23_ge_4"] += 1
                    if cm["comb_odd_dropmax"] >= 4.0:
                        p2_law_missed["odd_ge_4"] += 1

                # Probe 3 recall on octave pairs (calibrated strictly at src single-panel 1.25x max!)
                if is_oct:
                    p3_cal = c04_s["probe3"]
                    if inst_pair == "CL+CL":
                        r3 = compute_probe3_am_fm(vq, k_lo, mode="mono")
                        if r3["M_coh_df25"] > p3_cal["mono_coh_df25"]["max125"]:
                            p3_hits["mono_coh_df25_tot"] += 1
                            if not s03_hit:
                                p3_hits["mono_coh_df25_inc"] += 1
                        if r3["M_coh_df45"] > p3_cal["mono_coh_df45"]["max125"]:
                            p3_hits["mono_coh_df45_tot"] += 1
                            if not s03_hit:
                                p3_hits["mono_coh_df45_inc"] += 1
                        if r3["M_coh_disp45"] > p3_cal["mono_coh_disp45"]["max125"]:
                            p3_hits["mono_coh_disp45_tot"] += 1
                            if not s03_hit:
                                p3_hits["mono_coh_disp45_inc"] += 1
                        if not s03_hit:
                            p3_mono_missed_dump.append({
                                "pair": pkey, "ti": ti, "db": db_diff,
                                "df25": round(r3["M_coh_df25"], 4), "df45": round(r3["M_coh_df45"], 4),
                                "disp45": round(r3["M_coh_disp45"], 4),
                                "th45": round(p3_cal["mono_coh_df45"]["max125"], 4),
                            })
                    elif inst_pair in ("MK+CL", "MK+MK"):
                        r3 = compute_probe3_am_fm(vq, k_lo, mode="stereo")
                        tag = "mc" if inst_pair == "MK+CL" else "mm"
                        if r3["M_ear_disp"] > p3_cal["ster_ear_disp"]["max125"]:
                            p3_hits[f"ster_ear_disp_{tag}_tot"] += 1
                            if not s03_hit:
                                p3_hits[f"ster_ear_disp_{tag}_inc"] += 1
                        if inst_pair == "MK+MK" and r3["M_ear_abs_disp"] > p3_cal["ster_ear_abs_disp"]["max125"]:
                            p3_hits["ster_ear_abs_disp_mm_tot"] += 1
                            if not s03_hit:
                                p3_hits["ster_ear_abs_disp_mm_inc"] += 1

                    # Check whether Step-2B on-target guard loses any S03 octave win
                    if s03_hit and out["k1"] == k_lo:
                        v3 = vq["r1_bands"]
                        fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                        _, sf_q = w3._rms_and_side_frac(segs_d[idx])
                        pred_og = _run_step2b_s03(vq, sf_q, v3, fl, [k_lo], cal_s, c03_s, c04_s, lambda kk: cal_s["W_r1"][kk], use_ontarget_guard=True)
                        if pred_og != target:
                            ontarget_guard_oct_loss += 1

                # Direct 192 trio-leak check on Probe 3 + Incomplete-Step-2A cascade stress test on 96 disjoint pairs
                if is_disj:
                    p3_cal = c04_s["probe3"]
                    _, sf_q = w3._rms_and_side_frac(segs_d[idx])
                    for kb, ko in ((k_lo, k_hi), (k_hi, k_lo)):
                        if kb <= MIDI_HI - 12:
                            exc_ivs = cal_s["ivs_full"][ko]
                            if sf_q < 1e-10:
                                r3 = compute_probe3_am_fm(vq, kb, mode="mono", exclude_ivs=exc_ivs)
                                if r3["M_coh_df45"] > p3_cal["mono_coh_df45"]["max125"]:
                                    trio_leak_p3_mono += 1
                            else:
                                r3 = compute_probe3_am_fm(vq, kb, mode="stereo", exclude_ivs=exc_ivs)
                                if r3["M_ear_disp"] > p3_cal["ster_ear_disp"]["max125"]:
                                    trio_leak_p3_ster += 1

                    # Incomplete-Step-2A stress test: withhold k2 so S_active = [k1] only, see if Step-2B fires phantom octave!
                    if out["k1"] in target:
                        k_in = out["k1"]
                        v3 = vq["r1_bands"]
                        fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                        cascade_stress["n_tested"] += 1
                        p_s03 = _run_step2b_s03(vq, sf_q, v3, fl, [k_in], cal_s, c03_s, c04_s, lambda kk: cal_s["W_r1"][kk], use_ontarget_guard=False)
                        p_og = _run_step2b_s03(vq, sf_q, v3, fl, [k_in], cal_s, c03_s, c04_s, lambda kk: cal_s["W_r1"][kk], use_ontarget_guard=True)
                        if len(p_s03) > 1:
                            cascade_stress["s03_step2b_fp"] += 1
                        if len(p_og) > 1:
                            cascade_stress["ontarget_guard_fp"] += 1

        # Direct 192 r2 + 192 r4 M1_cos6 trio-leak check (confirm 0/192 | 0/192 preserved!)
        tl_r2, tl_r4 = 0, 0
        for pair in DISJOINT_PAIRS:
            k_lo, k_hi = pair
            for idx in by_lbl_d[pair]:
                vq = views_d[idx]
                v3 = vq["r1_bands"]
                fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                _, sf_q = w3._rms_and_side_frac(segs_d[idx])
                pred_tl = _run_step2b_s03(vq, sf_q, v3, fl, [k_lo, k_hi], cal_s, c03_s, c04_s, lambda kk: cal_s["W_r1"][kk], use_ontarget_guard=False)
                if len(pred_tl) > 2:
                    add_k = [x for x in pred_tl if x not in (k_lo, k_hi)][0]
                    if add_k in (k_lo + 12, k_hi + 12):
                        tl_r2 += 1
                    else:
                        tl_r4 += 1

        # ------------------------------------------------------------------
        # D. 80 Synthetic 3-Note Trios + 20 True-High-Note Counterexample Controls
        # ------------------------------------------------------------------
        syn_sets = _build_synthetic_trios_and_high_controls(cal_d, segs_d)
        syn_scores = {sname: {a: 0 for a in arms} for sname in syn_sets}
        syn_high_pulled = {a: [] for a in arms}
        for sname, items in syn_sets.items():
            for label, target, seg_s in items:
                vq_s = w3.extract_rcasa_views(seg_s, check_inv=False)[0]
                out = infer_s04_arms(seg_s, cal_s, c03_s, c04_s, vq_pre=vq_s, arms=arms)
                for a in arms:
                    if out[a] == target:
                        syn_scores[sname][a] += 1
                    elif sname == "true_high_20" and a in ("C1_p1", "C3a_p1p2", "C3b_synergy"):
                        syn_high_pulled[a].append({"label": label, "target": target, "pred": out[a]})

        report["directions"][dname] = {
            "elapsed_s": round(time.perf_counter() - td, 1),
            "empty_h0_clean": empty_h0_clean,
            "e2e_392_singles": {
                "exact": sing_exact,
                "by_stratum": sing_by_st,
                "k58_fps": k58_fps,
                "s033_pulls_to_39_40": s033_pulls,
                "fp_details": {a: sing_fps[a][:10] for a in arms},
            },
            "xb_single_ceilings": {k: round(v, 5) for k, v in xb_sing_max.items()},
            "eq_16_singles": {
                "fps": eq_sing_fps,
                "details": eq_sing_details,
                "comb_all_e2_max_k51_54": round(eq_comb_max_51_54, 3),
                "p3_eq_drift": {k: round(v, 5) for k, v in eq_p3_drift.items()},
            },
            "eq_16_pairs": {"exact": eq_pair_exact, "by_pair": eq_pair_by_p},
            "direct_trio_leak_r2_r4": {"r2_fps_of_192": tl_r2, "r4_fps_of_192": tl_r4},
            "e2e_176_pairs": {
                "all_176": pair_total,
                "disjoint_96": pair_disjoint,
                "ffpp_disjoint": pair_ffpp_disj,
                "extra_key_cases": pair_extra_cases,
                "phantom_3rd": pair_phantom_3rd,
                "by_pair": pair_by_key,
                "octaves_by_inst": pair_by_inst,
                "diag_j_gap_parent_blocked": diag_j_gap_total,
                "errors_C1_p1": pair_errors["C1_p1"],
                "errors_C3a_p1p2": pair_errors["C3a_p1p2"],
                "errors_C3b_synergy": pair_errors["C3b_synergy"],
            },
            "probe2_dual_inst_law_on_s03_missed_disj": p2_law_missed,
            "probe3_bucket2": {
                "hits": p3_hits,
                "xb_mono_fps_at_125x": int(xb_sing_max["p3_mono_df45"] > c04_s["probe3"]["mono_coh_df45"]["max125"]),
                "xb_ster_fps_at_125x": int(xb_sing_max["p3_ster_disp"] > c04_s["probe3"]["ster_ear_disp"]["max125"]),
                "trio_leak_mono_of_192": trio_leak_p3_mono,
                "trio_leak_ster_of_192": trio_leak_p3_ster,
                "mono_top5_singles_df45": [(round(x[0], 4), x[1], x[2], round(x[3], 4)) for x in p3_mono_top5[:5]],
                "mono_missed_ffpp_dump": p3_mono_missed_dump,
            },
            "cascade_stress_and_ontarget_guard": {
                **cascade_stress,
                "ontarget_guard_oct_loss_on_s03_wins": ontarget_guard_oct_loss,
            },
            "synthetic_controls": {
                "scores": syn_scores,
                "true_high_20_misses": {a: syn_high_pulled[a] for a in ("C1_p1", "C3a_p1p2", "C3b_synergy")},
            },
        }
        print(
            f"[{dname}] done in {report['directions'][dname]['elapsed_s']}s | "
            f"singles={sing_exact} | eq16={eq_sing_fps} | disj96={pair_disjoint} | all176={pair_total} | extra={pair_extra_cases} | syn32={syn_scores['disjoint_32']}",
            flush=True,
        )

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    out_path = OUT_DIR / "stage0_s04_feasibility_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE {out_path} (SHA256={sha256_file(out_path)}, total={report['total_elapsed_s']}s)", flush=True)


def main() -> None:
    if "--selftest" in sys.argv:
        run_selftest()
        return
    run_full_audit()


if __name__ == "__main__":
    main()
