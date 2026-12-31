#!/usr/bin/env python3
"""Zero-Query Stage 0 Feasibility Audit for Study `S03_generative_eq_residual` (`R71-Branch-G`).

Strictly adheres to Director Entry 019 (`#100`) & specialist specs (`#102–#105`):
  - Runs STRICTLY via `@custodian` on public `enrollment` rows ONLY (`queries_touched = 0`, `private_files_touched = 0`).
  - Evaluates all 3 Director-authorized zero-query probes on BOTH panels (`old`, `new`), TRUE cross-bank (`old_on_new`, `new_on_old`),
    and real `2,401`-tap EQ (`custodian.material(..., True)` on all `16` realistic `E2`/`F2` singles):
      * Probe 1 (Rank #1 Gap A): Structured Generative Bloch-6 `H_1(k, g)` vs `H_2(k, k+12, g)` vs `H_2(k, k+24, g)` with explicit
        common-channel EQ nuisance `g_b(theta) > 0` (`g_L === g_R`), directly comparing:
          - `M0_no_eq`: `g === 1` (`mu = inf` control)
          - `M1_cos6`: smooth `P=6` zero-DC orthogonal cosine basis on `u = log2(f/440)` with `mu = 0.20`
          - `M2_tilt_bell`: physical smooth quadratic log-f tilt + <= 1 arbitrary-center `0.25`-oct Gaussian bell (ZERO hardcoding of `164.8 Hz`)
      * Probe 2 (Rank #1 Gap B): `bg_masked` TBCR (excluding `ivs_full[S]` from `bg` rings, `#102` #3!) + post-subtraction
        `r1_bands` residual screen `s_res(k2|S)` + sub-harmonic parent re-expansion (`k_cand - {12, 19, 24, 28, 31}`) — tested on ALL
        `392` within-panel & TRUE cross-bank singles (`0` `adj_1_2` subtraction ghosts, `0` `58->57`), all `12` disjoint directions,
        downward octaves `40_over_52`/`42_over_54`, `176` real public pairs, `64` synthetic 3-note trios, and `16` EQ'd `E2`/`F2`!
      * Probe 3 (Rank #2 Complementary Rival): Negative- & positive-tail onset attack-flux parity (`[0..35]`, `[0..80]`, `[10..70]`,
        `S_att=[0..30]/[30..90] ms`) on `MK80+Clav` vs `222` stereo singles (cross-bank BOTH ways), `16` EQ'd `E2`/`F2` (`F-S03-Rank2` `<0.05` drift),
        and exact incremental lift OVER Probe 1!
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path(r"<DOT_WORKSPACE>")
HANDOFF = ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
S02_DIR = ROOT / "R71-Branch-G" / "branch" / "runs" / "S02_casa_full_duration"
OUT_DIR = ROOT / "R71-Branch-G" / "branch" / "studies" / "S03_generative_eq_residual"
sys.path.insert(0, str(S02_DIR))

import worker_s02 as w2  # read-only reuse of verified S02 signal extractors & constants


# =============================================================================
# SMOOTH COMMON-CHANNEL EQ BASES (`g_L === g_R > 0`, ZERO-DC GAUGE)
# =============================================================================
U_BANDS = np.log2(w2.R1_CENTERS / 440.0)  # (286,) in ~[-2.75, 3.45]
U_MIN, U_MAX = float(U_BANDS.min()), float(U_BANDS.max())
U_SPAN = U_MAX - U_MIN
U_NORM = (U_BANDS - U_MIN) / U_SPAN  # [0, 1]


def _build_cos_basis(P: int) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-DC orthogonal cosine basis on `u in [U_MIN, U_MAX]` + exact 2nd-derivative roughness matrix `Omega`."""
    Psi = np.zeros((w2.N_R1_BANDS, P), dtype=np.float64)
    om_diag = np.zeros(P, dtype=np.float64)
    for m in range(1, P + 1):
        col = np.cos(m * np.pi * U_NORM)
        col = col - float(np.mean(col))
        sc = float(np.sqrt(np.mean(col * col))) + 1e-12
        Psi[:, m - 1] = col / sc
        # Exact second-derivative roughness scaling `(m * pi / U_SPAN)^4`
        om_diag[m - 1] = ((m * math.pi / U_SPAN) ** 4) * 0.5
    return Psi, np.diag(om_diag)


PSI_COS6, OMEGA_COS6 = _build_cos_basis(6)

# Physical smooth tilt (deg 2) + uniform arbitrary-center 0.25-oct Gaussian bell bank (ZERO hardcoding of 164.8 Hz!)
_U_CENT = U_BANDS - float(np.mean(U_BANDS))
_T1 = _U_CENT / (float(np.sqrt(np.mean(_U_CENT ** 2))) + 1e-12)
_T2_raw = (_U_CENT ** 2) - float(np.mean(_U_CENT ** 2))
_T2_raw = _T2_raw - float(np.dot(_T2_raw, _T1) / max(float(np.dot(_T1, _T1)), 1e-12)) * _T1
_T2 = _T2_raw / (float(np.sqrt(np.mean(_T2_raw ** 2))) + 1e-12)
PSI_TILT2 = np.stack([_T1, _T2], axis=1)  # (286, 2)
OMEGA_TILT2 = np.diag([0.05, 0.25])

BELL_CENTERS_U = np.linspace(U_MIN + 0.15, U_MAX - 0.15, 25)
BELL_SIGMA_U = 0.24  # ~0.56 oct FWHM (~Q=2.6..4)
BELL_BANK_RAW = np.exp(-0.5 * ((U_BANDS[None, :] - BELL_CENTERS_U[:, None]) / BELL_SIGMA_U) ** 2)  # (25, 286)
BELL_BANK_ZDC = BELL_BANK_RAW - np.mean(BELL_BANK_RAW, axis=1, keepdims=True)  # zero-DC bells for screening


def _fit_beta05_eq_alt(
    V_3d: np.ndarray,
    W_cols: np.ndarray,
    fl: float,
    eq_mode: str = "M0_no_eq",
    mu: float = 0.20,
    w_init: Optional[np.ndarray] = None,
    theta_init: Optional[np.ndarray] = None,
    bell_idx_init: Optional[int] = None,
    outer_iters: int = 5,
    mm_per_outer: int = 12,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
    """Scale-invariant alternating monotone solver for `J(w, theta; S)` (`g_L === g_R > 0` across all 6 Bloch channels & 3 frames).

    Returns: `(J_total, L_data_norm, w, g_286, theta, bell_idx)` where:
      - `V_3d` has shape `(6, 3, 572)` (raw power, BEFORE `+fl`), `W_cols` has shape `(10296, K)`.
      - `J_total = L_data_norm + 0.5 * mu * theta^T Omega theta` is strictly invariant to `0.5x` gain scaling!
      - Passing `(w_init, theta_init, bell_idx_init)` from `H_S` into `H_{S U {k2}}` preserves exact monotonicity (`J_all <= J_S`)
        with zero spurious bell-center hopping on singles.
    """
    nb = w2.N_R1_BANDS
    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)

    if eq_mode == "M0_no_eq":
        loss_raw, w = w2._fit_beta05_mm(V_t, W_cols, fl, w_init=w_init, max_iter=100, tol=1e-6)
        return loss_raw / z_glob, loss_raw / z_glob, w, np.ones(nb, dtype=np.float64), np.zeros(0, dtype=np.float64), None

    K = W_cols.shape[1]
    if w_init is not None and len(w_init) == K:
        w = np.maximum(w_init.astype(np.float64, copy=True), 1e-15)
    else:
        v_sum = float(np.sum(np.maximum(V_t - fl, 0.0))) + 1e-30
        w_sums = np.sum(W_cols, axis=0) + 1e-30
        w = np.maximum((v_sum / max(K, 1)) / w_sums, 1e-15)

    # Select EQ basis `Psi` & roughness matrix `Omega`
    best_bi: Optional[int] = None
    if eq_mode == "M1_cos6":
        Psi, Omega = PSI_COS6, OMEGA_COS6
        theta = np.zeros(Psi.shape[1], dtype=np.float64) if (theta_init is None or len(theta_init) != Psi.shape[1]) else theta_init.copy()
    elif eq_mode == "M2_tilt_bell":
        if bell_idx_init is not None and theta_init is not None and len(theta_init) == 3:
            # Strict warm-start from `H_S`: reuse exact bell center & initial `theta` -> guarantees `J(H_{S U {k2}}) <= J(H_S)`!
            best_bi = int(bell_idx_init)
            theta = theta_init.astype(np.float64, copy=True)
        else:
            # Fit 2-cycle smooth tilt to locate the single strongest arbitrary-center residual bell (`0` hardcoded Hz!)
            Psi_t, Omega_t = PSI_TILT2, OMEGA_TILT2
            th_t = np.zeros(2, dtype=np.float64)
            for _ in range(2):
                g_t = np.exp(np.clip(Psi_t @ th_t, -3.45, 3.45))
                g_flat = np.broadcast_to(np.concatenate([g_t, g_t])[None, None, :], (6, 3, 2 * nb)).reshape(-1)
                _, w = w2._fit_beta05_mm(V_t, W_cols * g_flat[:, None], fl, w_init=w, max_iter=12, tol=1e-5)
                u_flat = W_cols @ w
                u4 = u_flat.reshape(6, 3, 2, nb)
                V4 = V_t.reshape(6, 3, 2, nb)
                Vh4 = g_t[None, None, None, :] * u4 + fl
                inv32 = Vh4 ** (-1.5)
                r_b = g_t * np.sum(u4 * inv32 * (Vh4 - V4), axis=(0, 1, 2))
                h_b = 0.5 * g_t * np.sum(u4 * inv32 * (Vh4 + V4), axis=(0, 1, 2))
                grad = (Psi_t.T @ r_b) / z_glob + mu * (Omega_t @ th_t)
                H = (Psi_t.T * (h_b / z_glob)[None, :]) @ Psi_t + mu * Omega_t + 1e-6 * np.eye(2)
                step = np.linalg.solve(H, grad)
                th_t = np.clip(th_t - step, -2.5, 2.5)
            # Screen all 25 uniform log-f bell centers on Mid harmonic-band log-residual
            g_t = np.exp(np.clip(Psi_t @ th_t, -3.45, 3.45))
            u_m = np.mean((W_cols @ w).reshape(6, 3, 2, nb)[2, :, 0, :], axis=0) * g_t + fl
            v_m = np.mean(V_t.reshape(6, 3, 2, nb)[2, :, 0, :], axis=0)
            wt_b = np.sqrt(np.maximum(v_m - fl, 0.0))
            log_res = np.clip(np.log(v_m / np.maximum(u_m, 1e-30)), -3.0, 3.0)
            corr = np.abs(BELL_BANK_ZDC @ (wt_b * log_res)) / (np.sqrt(np.sum((BELL_BANK_ZDC ** 2) * (wt_b[None, :] ** 2), axis=1)) + 1e-12)
            best_bi = int(np.argmax(corr))
            theta = np.array([th_t[0], th_t[1], 0.0], dtype=np.float64)
        b_col = BELL_BANK_RAW[best_bi] - float(np.mean(BELL_BANK_RAW[best_bi]))
        # Orthogonalize bell against tilt so roughness penalty applies cleanly
        b_col = b_col - PSI_TILT2 @ (np.linalg.lstsq(PSI_TILT2, b_col, rcond=None)[0])
        b_sc = float(np.max(np.abs(b_col))) + 1e-12
        b_col = b_col / b_sc  # unit peak amplitude -> `theta[2]` is exact peak log-gain in nats (`1.39` = `+6 dB`!)
        Psi = np.column_stack([PSI_TILT2, b_col])  # (286, 3)
        Omega = np.diag([0.05, 0.25, 0.12])
    else:
        raise ValueError(eq_mode)

    P = Psi.shape[1]
    eta_cap = math.log(10.0 ** 1.5)  # +-15 dB cap

    def _eval_J(u_flat: np.ndarray, th: np.ndarray) -> Tuple[float, float, np.ndarray]:
        eta = np.clip(Psi @ th, -eta_cap, eta_cap)
        g = np.exp(eta)
        g_flat = np.broadcast_to(np.concatenate([g, g])[None, None, :], (6, 3, 2 * nb)).reshape(-1)
        data_n = w2._beta_loss_raw_sum(V_t, g_flat * u_flat + fl) / z_glob
        pen = 0.5 * mu * float(th @ (Omega @ th))
        return data_n + pen, data_n, g

    g = np.exp(np.clip(Psi @ theta, -eta_cap, eta_cap))
    for _ in range(outer_iters):
        g_flat = np.broadcast_to(np.concatenate([g, g])[None, None, :], (6, 3, 2 * nb)).reshape(-1)
        _, w = w2._fit_beta05_mm(V_t, W_cols * g_flat[:, None], fl, w_init=w, max_iter=mm_per_outer, tol=1e-6)
        u_flat = W_cols @ w
        u4 = u_flat.reshape(6, 3, 2, nb)
        V4 = V_t.reshape(6, 3, 2, nb)
        J_cur, _, g = _eval_J(u_flat, theta)
        for _ in range(2):
            Vh4 = g[None, None, None, :] * u4 + fl
            inv32 = Vh4 ** (-1.5)
            r_b = g * np.sum(u4 * inv32 * (Vh4 - V4), axis=(0, 1, 2))
            h_b = 0.5 * g * np.sum(u4 * inv32 * (Vh4 + V4), axis=(0, 1, 2))
            grad = (Psi.T @ r_b) / z_glob + mu * (Omega @ theta)
            H = (Psi.T * (h_b / z_glob)[None, :]) @ Psi + mu * Omega + 1e-6 * np.eye(P)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            alpha = 1.0
            improved = False
            while alpha >= 0.0625:
                th_try = theta - alpha * step
                # Cap bell amplitude for M2_tilt_bell at +-10 dB (`log(10) = 2.3026`)
                if eq_mode == "M2_tilt_bell":
                    th_try[2] = float(np.clip(th_try[2], -2.3026, 2.3026))
                J_try, _, g_try = _eval_J(u_flat, th_try)
                if J_try <= J_cur + 1e-12:
                    theta, J_cur, g = th_try, J_try, g_try
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                break

    u_flat = W_cols @ w
    J_fin, L_data, g_fin = _eval_J(u_flat, theta)
    return J_fin, L_data, w, g_fin, theta, best_bi


def eval_eq_h2_delta(
    V_3d: np.ndarray,
    fl: float,
    W_S: np.ndarray,
    W_k2: np.ndarray,
    mS_1d: np.ndarray,
    mk2_1d: np.ndarray,
    eq_mode: str = "M2_tilt_bell",
    mu: float = 0.20,
    fit_S_pre: Optional[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, Optional[int]]] = None,
    eval_bwd: bool = True,
    W_leave_one: Optional[List[np.ndarray]] = None,
    foc_override_1d: Optional[np.ndarray] = None,
    w2_witness_1d: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Warm-started `H_S -> H_{S U {k2}}` under explicit common-channel EQ `g(f)` (`dJ_glob`, `dJ_foc`, `dJ_w2`, `dJ_bwd`, monotone >= 0)."""
    nb = w2.N_R1_BANDS
    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    if fit_S_pre is not None:
        J_S, L_S, wS, gS, thS, biS = fit_S_pre
    else:
        J_S, L_S, wS, gS, thS, biS = _fit_beta05_eq_alt(V_3d, W_S, fl, eq_mode=eq_mode, mu=mu)

    W_all = np.concatenate([W_S, W_k2], axis=1)
    w_init = np.concatenate([wS, np.full(W_k2.shape[1], max(float(np.mean(wS)) * 1e-6, 1e-15))])
    J_all, L_all, wall, gall, _, _ = _fit_beta05_eq_alt(
        V_3d, W_all, fl, eq_mode=eq_mode, mu=mu, w_init=w_init, theta_init=thS, bell_idx_init=biS
    )
    J_all = min(J_S, J_all)
    dJ_glob = max(0.0, J_S - J_all)

    def _mask_delta(mask_1d: np.ndarray) -> float:
        if not np.any(mask_1d):
            return 0.0
        m_foc = np.broadcast_to(mask_1d[None, None, :], (6, 3, 2 * nb)).reshape(-1)
        gS_f = np.broadcast_to(np.concatenate([gS, gS])[None, None, :], (6, 3, 2 * nb)).reshape(-1)[m_foc]
        ga_f = np.broadcast_to(np.concatenate([gall, gall])[None, None, :], (6, 3, 2 * nb)).reshape(-1)[m_foc]
        Vt_f = V_t[m_foc]
        z_reg = float(np.sum(np.sqrt(Vt_f))) + 0.15 * z_glob
        lS_f = w2._beta_loss_raw_sum(Vt_f, gS_f * (W_S[m_foc] @ wS) + fl)
        la_f = w2._beta_loss_raw_sum(Vt_f, ga_f * (W_all[m_foc] @ wall) + fl)
        return max(0.0, (lS_f - la_f) / max(z_reg, 1e-30))

    foc_1d = foc_override_1d if foc_override_1d is not None else (mk2_1d & (~mS_1d))
    dJ_foc = _mask_delta(foc_1d)
    dJ_w2 = _mask_delta(w2_witness_1d) if w2_witness_1d is not None else 0.0

    dJ_bwd = dJ_glob
    if eval_bwd:
        dJ_bwd = float("inf")
        lo_list = W_leave_one if W_leave_one is not None else [np.zeros((V_t.size, 0))]
        for W_drop in lo_list:
            W_alt = np.concatenate([W_drop, W_k2], axis=1) if W_drop.shape[1] > 0 else W_k2
            J_alt, _, _, _, _, _ = _fit_beta05_eq_alt(V_3d, W_alt, fl, eq_mode=eq_mode, mu=mu)
            dJ_bwd = min(dJ_bwd, max(0.0, J_alt - J_all))
        if not math.isfinite(dJ_bwd):
            dJ_bwd = dJ_glob
    return {"dJ_glob": dJ_glob, "dJ_foc": dJ_foc, "dJ_w2": dJ_w2, "dJ_bwd": dJ_bwd, "J_S": J_S, "J_all": J_all}


def _octave_foc_mask(k_lo: int, r: int, witness_only: bool = False) -> np.ndarray:
    """Boolean mask over `2*286` bands picking harmonic bands for `k_lo`'s `r`-multiple target harmonics."""
    f0 = w2.midi_to_hz(k_lo)
    hs = ([2, 6, 10] if witness_only else [2, 4, 6, 8, 10, 12]) if r == 2 else [4, 8, 12]
    m = np.zeros(2 * w2.N_R1_BANDS, dtype=bool)
    for h in hs:
        fh = h * f0
        if fh > 4800.0:
            break
        j = int(np.argmin(np.abs(w2.R1_CENTERS - fh)))
        if abs(w2.R1_CENTERS[j] - fh) <= max(3.5, 0.015 * fh):
            m[j] = True
    return m


# =============================================================================
# PROBE 2: `bg_masked` TBCR (`#102` #3!) + POST-SUBTRACTION `s_res` SCREEN
# =============================================================================
def _peak_and_bg_masked(
    P_1d: np.ndarray,
    fh: float,
    df: float,
    ivs_excl: List[Tuple[float, float]],
    hw_cap_semi: float = 0.38,
    max_cents: float = 28.0,
    min_hz: float = 2.0,
) -> Tuple[float, float, float, float]:
    """`#102` #3 fix: Exclude `ivs_excl` bins OUT of the `[fh-24, fh-7] U [fh+7, fh+24] Hz` `bg` median ring!"""
    hw = w2._tbcr_hw(fh, hw_cap_semi=hw_cap_semi, max_cents=max_cents, min_hz=min_hz)
    n_p = len(P_1d)
    lo = max(1, int(math.floor((fh - hw) / df)))
    hi = min(n_p - 2, int(math.ceil((fh + hw) / df)))
    if hi < lo:
        return 0.0, 1e-30, -100.0, fh
    sub = P_1d[lo : hi + 1]
    k_rel = int(np.argmax(sub))
    pk = float(sub[k_rel])
    k_idx = lo + k_rel

    b1_lo = max(1, int(math.floor((fh - 24.0) / df)))
    b1_hi = max(b1_lo + 1, int(math.floor((fh - 7.0) / df)))
    b2_lo = min(n_p - 2, int(math.ceil((fh + 7.0) / df)))
    b2_hi = min(n_p - 1, max(b2_lo + 1, int(math.ceil((fh + 24.0) / df))))
    idx_ring = np.concatenate([np.arange(b1_lo, b1_hi), np.arange(b2_lo, b2_hi)])
    if len(idx_ring) == 0:
        bg = 1e-30
    else:
        freqs_r = idx_ring * df
        keep = np.ones(len(idx_ring), dtype=bool)
        for elo, ehi in ivs_excl:
            keep &= ~((freqs_r >= elo) & (freqs_r <= ehi))
        # Fall back to unmasked ring if fewer than 6 bins survive
        vals_bg = P_1d[idx_ring[keep]] if int(np.sum(keep)) >= 6 else P_1d[idx_ring]
        bg = max(float(np.median(vals_bg)), 1e-30)
    return pk, bg, 10.0 * math.log10(max(pk, 1e-30) / bg), k_idx * df


def _sym_bh4_tbcr_bgmask(views: Dict[str, Any], freq: float, ivs_excl: List[Tuple[float, float]], is_h1: bool = False) -> float:
    near_excl = any((lo - 6.0) <= freq <= (hi + 6.0) for lo, hi in ivs_excl)
    if is_h1:
        _, _, t_lg, _ = _peak_and_bg_masked(views["pm_long_bh"], freq, w2.DF_FINE, ivs_excl, hw_cap_semi=0.28, max_cents=22.0, min_hz=1.0)
        if near_excl:
            return t_lg
        _, _, t_bh, _ = _peak_and_bg_masked(views["pm_sus_bh"], freq, w2.DF_FINE, ivs_excl, hw_cap_semi=0.32, max_cents=24.0, min_hz=1.5)
        return max(t_bh, t_lg)
    _, _, t_lg, _ = _peak_and_bg_masked(views["pm_long_bh"], freq, w2.DF_FINE, ivs_excl, hw_cap_semi=0.38)
    if near_excl:
        return t_lg
    _, _, t_bh, _ = _peak_and_bg_masked(views["pm_sus_bh"], freq, w2.DF_FINE, ivs_excl, hw_cap_semi=0.38)
    return max(t_bh, t_lg)


def _unmasked_odd_comb_bgmask(views: Dict[str, Any], k2: int, ivs_excl: List[Tuple[float, float]]) -> Tuple[float, float, int]:
    f2 = w2.midi_to_hz(k2)
    h1_val = _sym_bh4_tbcr_bgmask(views, f2, ivs_excl, is_h1=True)
    vals = []
    for h in (1, 3, 5, 7, 9):
        fh = h * f2
        if fh > 4600.0:
            break
        if any(lo <= fh <= hi for lo, hi in ivs_excl):
            continue
        vals.append(h1_val if h == 1 else _sym_bh4_tbcr_bgmask(views, fh, ivs_excl, is_h1=False))
    return (float(np.median(vals)) if vals else -100.0), float(h1_val), len(vals)


def _post_sub_residual_scores(
    V_3d: np.ndarray,
    V_hat_S_3d: np.ndarray,
    fl: float,
    bmask_S: np.ndarray,
    bmask_full: Dict[int, np.ndarray],
    exclude_keys: Set[int],
) -> Dict[int, float]:
    """Vectorized `<0.1 ms` post-subtraction residual excess `s_res(k2 | S)` (`#105` §2.1)."""
    V_t = V_3d + fl
    Vh = V_hat_S_3d + fl
    sv = np.sqrt(V_t)
    sh = np.sqrt(Vh)
    z_glob = max(float(np.sum(sv)), 1e-30)
    # Positive unexplained excess per band summed across `(6, 3)`
    pos_exc_1d = np.sum(2.0 * (np.maximum(sv - sh, 0.0) ** 2) / sh, axis=(0, 1))  # (572,)
    sv_1d = np.sum(sv, axis=(0, 1))
    scores: Dict[int, float] = {}
    not_mS = ~bmask_S
    for k2 in w2.ALL_PITCHES:
        if k2 in exclude_keys:
            continue
        foc = bmask_full[k2] & not_mS
        if not np.any(foc):
            continue
        z_reg = float(np.sum(sv_1d[foc])) + 0.15 * z_glob
        scores[k2] = float(np.sum(pos_exc_1d[foc])) / max(z_reg, 1e-30)
    return scores


# =============================================================================
# PROBE 3 (RANK #2): NEGATIVE- & POSITIVE-TAIL ONSET ATTACK-FLUX PARITY (`#102`, `#104`)
# =============================================================================
def _band_power_window(mid_1d: np.ndarray, a_ms: float, b_ms: float, k: int) -> Dict[int, float]:
    a = max(0, int(round(a_ms * w2.SR / 1000.0)))
    b = min(len(mid_1d), int(round(b_ms * w2.SR / 1000.0)))
    seg = mid_1d[a:b]
    n = len(seg)
    win = np.hanning(n)
    Z = np.fft.rfft(seg * win, n=32768)
    P = (Z.real ** 2 + Z.imag ** 2) / max(float(np.sum(win ** 2)), 1e-30)
    df = w2.SR / 32768.0
    f0 = w2.midi_to_hz(k)
    out = {}
    for h in range(1, 12):
        fh = h * f0
        if fh > 4600.0:
            break
        hw = max(8.0, 0.025 * fh)
        lo = max(1, int(math.floor((fh - hw) / df)))
        hi = min(len(P) - 1, int(math.ceil((fh + hw) / df)))
        out[h] = max(float(np.sum(P[lo : hi + 1])), 1e-30)
    return out


def compute_rank2_onset_parity(seg84: np.ndarray, views: Dict[str, Any], k: int) -> Dict[str, float]:
    """Compute ALL 4 Rank #2 attack-flux parity variants (`#102` #1 & `#104` #3):
      - `att_0_35`: `10 log10(E[0,35] / E[120,700])` (acoustician `#104` negative-tail benchmark)
      - `att_0_80`: `10 log10(E[0,80] / E[250,650])` (perceiver `#102` Parseval-complete EQ pre-ring window)
      - `att_10_70`: `10 log10(E[10,70] / E[250,650])` (perceiver `#102` edge-trimmed window)
      - `s_att_0_30_90`: `10 log10(E[0,30] / E[30,90])` (attack-shape slope parity)
    """
    mid = (seg84[:, 0] + seg84[:, 1]) * (1.0 / math.sqrt(2.0))
    PM = views["pm_sus_bh"]
    f0 = w2.midi_to_hz(k)
    active = set()
    for h in range(1, 12):
        fh = h * f0
        if fh > 4600.0:
            break
        _, _, tb, _ = w2._peak_and_bg(PM, fh, w2.DF_FINE, hw_cap_semi=0.38)
        if tb >= 15.0:
            active.add(h)

    p0_35 = _band_power_window(mid, 0.0, 35.0, k)
    p0_80 = _band_power_window(mid, 0.0, 80.0, k)
    p10_70 = _band_power_window(mid, 10.0, 70.0, k)
    p0_30 = _band_power_window(mid, 0.0, 30.0, k)
    p30_90 = _band_power_window(mid, 30.0, 90.0, k)
    p120_700 = _band_power_window(mid, 120.0, 700.0, k)
    p250_650 = _band_power_window(mid, 250.0, 650.0, k)

    def _parity(pa: Dict[int, float], pb: Dict[int, float]) -> float:
        diffs = []
        for m in range(1, 6):
            he = 2 * m
            if he not in active or he not in pa:
                continue
            lo_h, hi_h = he - 1, he + 1
            refs = [hr for hr in (lo_h, hi_h) if hr in active and hr in pa]
            if not refs:
                continue
            ae = 10.0 * math.log10(pa[he] / pb[he])
            ar = float(np.mean([10.0 * math.log10(pa[hr] / pb[hr]) for hr in refs]))
            diffs.append(ae - ar)
        return float(np.median(diffs)) if len(diffs) >= 2 else 0.0

    return {
        "att_0_35": _parity(p0_35, p120_700),
        "att_0_80": _parity(p0_80, p250_650),
        "att_10_70": _parity(p10_70, p250_650),
        "s_att_0_30_90": _parity(p0_30, p30_90),
    }


# =============================================================================
# SYNTHETIC UNIT VERIFICATION (`--selftest`, ZERO DATA!)
# =============================================================================
def run_selftest() -> Dict[str, Any]:
    rng = np.random.default_rng(2026121603)
    t = np.arange(84000, dtype=np.float64) / float(w2.SR)
    f0 = w2.midi_to_hz(40)  # E2 = 82.41 Hz
    # Synthetic stereo MK-80 base (L != R) and mono Clavinet upper (+12)
    mk_l = sum((8000.0 / h) * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    mk_r = sum((8000.0 / h) * np.sin(2.0 * np.pi * h * f0 * t + 0.9) for h in range(1, 13))
    cl_up = sum((5000.0 / m) * np.sin(2.0 * np.pi * m * (2.0 * f0 + 0.7) * t + 0.2) for m in range(1, 7))
    w_mk = np.stack([mk_l, mk_r], axis=-1)
    w_cl_up = np.stack([cl_up, cl_up], axis=-1)
    w_mix = w_mk + w_cl_up

    # Synthetic +6 dB localized bell at 2*f0 = 164.8 Hz applied to single w_mk (common-channel L===R)
    Z_mk = np.fft.rfft(w_mk, axis=0)
    freqs = np.fft.rfftfreq(len(w_mk), d=1.0 / w2.SR)
    bell = 1.0 + np.exp(-0.5 * ((np.log2(np.maximum(freqs, 1.0) / 164.814)) / 0.24) ** 2)
    w_mk_eq = np.fft.irfft(Z_mk * bell[:, None], n=len(w_mk), axis=0)

    v_mk = w2.extract_rcasa_views(w_mk)[0]["r1_bands"]
    v_cl = w2.extract_rcasa_views(w_cl_up)[0]["r1_bands"]
    v_mix = w2.extract_rcasa_views(w_mix)[0]["r1_bands"]
    v_eq = w2.extract_rcasa_views(w_mk_eq)[0]["r1_bands"]
    v_eq_half = w2.extract_rcasa_views(0.5 * w_mk_eq)[0]["r1_bands"]

    W1 = v_mk.reshape(-1, 1)
    W2 = v_cl.reshape(-1, 1)
    fl_eq = max(float(np.mean(v_eq[2])) * 1e-4, 1e-12)
    fl_h = max(float(np.mean(v_eq_half[2])) * 1e-4, 1e-12)
    fl_m = max(float(np.mean(v_mix[2])) * 1e-4, 1e-12)

    # 1. Exact 0.5x scale invariance of M1_cos6 and M2_tilt_bell
    j1_f, _, _, _, _, _ = _fit_beta05_eq_alt(v_eq, W1, fl_eq, eq_mode="M1_cos6", mu=0.20)
    j1_h, _, _, _, _, _ = _fit_beta05_eq_alt(v_eq_half, W1, fl_h, eq_mode="M1_cos6", mu=0.20)
    j2_f, _, _, _, _, _ = _fit_beta05_eq_alt(v_eq, W1, fl_eq, eq_mode="M2_tilt_bell", mu=0.20)
    j2_h, _, _, _, _, _ = _fit_beta05_eq_alt(v_eq_half, W1, fl_h, eq_mode="M2_tilt_bell", mu=0.20)
    assert abs(j1_f - j1_h) < 1e-5 and abs(j2_f - j2_h) < 1e-5, f"Scale invariance failed: {j1_f-j1_h}, {j2_f-j2_h}"

    # 2. M2_tilt_bell absorbs +6 dB common-channel EQ bell on single note (small dJ_glob) while detecting MK80+Clav (large dJ_glob!)
    m_oct = _octave_foc_mask(40, 2)
    r_eq_m0 = eval_eq_h2_delta(v_eq, fl_eq, W1, W2, np.zeros(572, dtype=bool), m_oct, eq_mode="M0_no_eq", foc_override_1d=m_oct)
    r_eq_m2 = eval_eq_h2_delta(v_eq, fl_eq, W1, W2, np.zeros(572, dtype=bool), m_oct, eq_mode="M2_tilt_bell", mu=0.20, foc_override_1d=m_oct)
    r_mix_m2 = eval_eq_h2_delta(v_mix, fl_m, W1, W2, np.zeros(572, dtype=bool), m_oct, eq_mode="M2_tilt_bell", mu=0.20, foc_override_1d=m_oct)
    assert r_eq_m2["dJ_glob"] < 0.25 * r_eq_m0["dJ_glob"] and r_mix_m2["dJ_glob"] > 5.0 * r_eq_m2["dJ_glob"], (
        f"EQ vs MK80+Clav separation failed: eq_m0={r_eq_m0['dJ_glob']}, eq_m2={r_eq_m2['dJ_glob']}, mix_m2={r_mix_m2['dJ_glob']}"
    )
    return {
        "status": "SELFTEST_PASS",
        "half_gain_diff_M1": float(abs(j1_f - j1_h)),
        "half_gain_diff_M2": float(abs(j2_f - j2_h)),
        "syn_eq_single_dJ_M0": round(r_eq_m0["dJ_glob"], 5),
        "syn_eq_single_dJ_M2": round(r_eq_m2["dJ_glob"], 5),
        "syn_mk80_clav_dJ_M2": round(r_mix_m2["dJ_glob"], 5),
    }


# =============================================================================
# FULL ZERO-QUERY `S03` STAGE 0 AUDIT (`enrollment` ONLY, 0 BLIND QUERIES!)
# =============================================================================
def run_audit() -> None:
    sys.path.insert(0, str(HANDOFF))
    import custodian

    t0 = time.perf_counter()
    st_res = run_selftest()
    stores: Dict[str, Dict[str, Any]] = {}
    panel_out: Dict[str, Any] = {}

    for panel in ("old", "new"):
        tp = time.perf_counter()
        segs, labels, fulls_e2_f2 = [], [], {}
        for idx, (full, lbl) in enumerate(custodian.stream(ROOT / "AB-Lab", panel, "enrollment")):
            seg = np.ascontiguousarray(full[498000:582000], dtype=np.float64)
            seg.flags.writeable = False
            segs.append(seg)
            row = [0.0] * w2.N_KEYS
            for k in lbl:
                row[int(k) - w2.MIDI_LO] = 1.0
            labels.append(row)
            if tuple(sorted(int(x) for x in lbl)) in ((40,), (41,)):
                fulls_e2_f2[idx] = np.ascontiguousarray(full[6000:-6000], dtype=np.float64)
        book = np.asarray(labels, dtype=np.float64)
        cal = w2.calibrate_cell_d(lambda i: segs[i], book)
        by_lbl = cal["by_lbl"]
        all_pairs = sorted([lbl for lbl in by_lbl if len(lbl) == 2])
        disjoint_pairs = [p for p in all_pairs if (p[1] - p[0]) not in (12, 19, 24, 28, 31, 36)]
        oct_pairs = [(36, 48), (40, 52), (42, 54), (52, 64)]

        def _row_st(k: int, pos: int) -> str:
            cset = cal["cmap_k"][k][pos]
            if len(cset) == 1:
                return "base_stereo" if cal["sf_enr"][by_lbl[(k,)][pos]] >= 1e-10 else "base_mono"
            bl = sorted(cset)
            s0 = cal["sf_enr"][by_lbl[(k,)][bl[0]]] >= 1e-10
            s1 = cal["sf_enr"][by_lbl[(k,)][bl[1]]] >= 1e-10
            return "cross_linked" if s0 != s1 else ("same_inst_stereo_sum" if s0 else "same_inst_mono_sum")

        def _keep_disj(k: int, forb: Set[int]) -> List[int]:
            return [p for p in range(10) if not (cal["cmap_k"][k][p] & forb)]

        # Precompute `16` real 2,401-tap EQ'd E2/F2 singles
        eq_rows: List[Dict[str, Any]] = []
        for k_eq in (40, 41):
            for pos, idx in enumerate(by_lbl[(k_eq,)]):
                st = _row_st(k_eq, pos)
                if st not in ("base_mono", "base_stereo", "cross_linked") or idx not in fulls_e2_f2:
                    continue
                eq_seg = np.ascontiguousarray(custodian.material(fulls_e2_f2[idx], True)[498000:582000], dtype=np.float64)
                eq_rows.append({"k": k_eq, "pos": pos, "idx": idx, "st": st, "seg": eq_seg, "views": w2.extract_rcasa_views(eq_seg)[0]})

        # =====================================================================
        # PROBE 1 (RANK #1 GAP A): Smooth-EQ Generative `H_1(k,g)` vs `H_2(k, k+12/24, g)`
        # Compare `M0_no_eq`, `M1_cos6 (mu=0.20)`, `M2_tilt_bell (mu=0.20)`!
        # =====================================================================
        probe1: Dict[str, Any] = {}
        eq_models = [("M0_no_eq", 1e9), ("M1_cos6", 0.20), ("M2_tilt_bell", 0.20)]
        p1_cal_store: Dict[str, Dict[str, float]] = {}
        p1_mk80_clav_hits: Dict[str, Set[int]] = {}

        for mname, mu_val in eq_models:
            # Calibrate global_125x on realistic single-note negatives (`r=2`: k=36..72; `r=4`: k=36..60)
            # Track mono & stereo separately AND global combined + generative `{2,6,10}` witness `w2`!
            neg_max = {"r2_dJ_glob": 0.0, "r2_dJ_foc": 0.0, "r2_dJ_w2": 0.0, "r4_dJ_glob": 0.0, "r4_dJ_foc": 0.0,
                       "r2_ster_glob": 0.0, "r2_ster_foc": 0.0, "r4_ster_glob": 0.0, "r4_ster_foc": 0.0}
            for k in range(36, 73):
                m_r2 = _octave_foc_mask(k, 2)
                m_w2 = _octave_foc_mask(k, 2, witness_only=True)
                m_r4 = _octave_foc_mask(k, 4) if k + 24 <= w2.MIDI_HI else None
                for pos, idx in enumerate(by_lbl[(k,)]):
                    st = _row_st(k, pos)
                    if st not in ("base_mono", "base_stereo", "cross_linked"):
                        continue
                    v3 = cal["views_enr"][idx]["r1_bands"]
                    fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                    W1_c = cal["W_r1"][k][:, _keep_disj(k, cal["cmap_k"][k][pos])]
                    fit_s = _fit_beta05_eq_alt(v3, W1_c, fl, eq_mode=mname, mu=mu_val)
                    r2 = eval_eq_h2_delta(v3, fl, W1_c, cal["W_r1"][k + 12], np.zeros(572, dtype=bool), m_r2,
                                          eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=m_r2, w2_witness_1d=m_w2)
                    neg_max["r2_dJ_glob"] = max(neg_max["r2_dJ_glob"], r2["dJ_glob"])
                    neg_max["r2_dJ_foc"] = max(neg_max["r2_dJ_foc"], r2["dJ_foc"])
                    neg_max["r2_dJ_w2"] = max(neg_max["r2_dJ_w2"], r2["dJ_w2"])
                    if st != "base_mono":
                        neg_max["r2_ster_glob"] = max(neg_max["r2_ster_glob"], r2["dJ_glob"])
                        neg_max["r2_ster_foc"] = max(neg_max["r2_ster_foc"], r2["dJ_foc"])
                    if m_r4 is not None:
                        r4 = eval_eq_h2_delta(v3, fl, W1_c, cal["W_r1"][k + 24], np.zeros(572, dtype=bool), m_r4,
                                              eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=m_r4)
                        neg_max["r4_dJ_glob"] = max(neg_max["r4_dJ_glob"], r4["dJ_glob"])
                        neg_max["r4_dJ_foc"] = max(neg_max["r4_dJ_foc"], r4["dJ_foc"])
                        if st != "base_mono":
                            neg_max["r4_ster_glob"] = max(neg_max["r4_ster_glob"], r4["dJ_glob"])
                            neg_max["r4_ster_foc"] = max(neg_max["r4_ster_foc"], r4["dJ_foc"])

            taus = {k_n: max(0.05, v_n * 1.25) for k_n, v_n in neg_max.items()}
            p1_cal_store[mname] = taus

            # Test EQ 16 E2/F2 FPs (r=2 & r=4)
            eq_fp_r2_g, eq_fp_r2_f, eq_fp_r4_g, eq_fp_r4_f = 0, 0, 0, 0
            eq_max_r2_g, eq_max_r4_g = 0.0, 0.0
            for er in eq_rows:
                k_eq = er["k"]
                v3 = er["views"]["r1_bands"]
                fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                W1_c = cal["W_r1"][k_eq][:, _keep_disj(k_eq, cal["cmap_k"][k_eq][er["pos"]])]
                fit_s = _fit_beta05_eq_alt(v3, W1_c, fl, eq_mode=mname, mu=mu_val)
                r2 = eval_eq_h2_delta(v3, fl, W1_c, cal["W_r1"][k_eq + 12], np.zeros(572, dtype=bool), _octave_foc_mask(k_eq, 2),
                                      eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=_octave_foc_mask(k_eq, 2))
                r4 = eval_eq_h2_delta(v3, fl, W1_c, cal["W_r1"][k_eq + 24], np.zeros(572, dtype=bool), _octave_foc_mask(k_eq, 4),
                                      eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=_octave_foc_mask(k_eq, 4))
                eq_max_r2_g = max(eq_max_r2_g, r2["dJ_glob"])
                eq_max_r4_g = max(eq_max_r4_g, r4["dJ_glob"])
                if r2["dJ_glob"] > taus["r2_dJ_glob"]:
                    eq_fp_r2_g += 1
                if r2["dJ_foc"] > taus["r2_dJ_foc"]:
                    eq_fp_r2_f += 1
                if r4["dJ_glob"] > taus["r4_dJ_glob"]:
                    eq_fp_r4_g += 1
                if r4["dJ_foc"] > taus["r4_dJ_foc"]:
                    eq_fp_r4_f += 1

            # Test all 4 octave pairs (`36_48, 40_52, 42_54, 52_64`) by stratum AND `40_64`!
            oct_by_st = {s: [0, 0, 0] for s in ("Clav+Clav", "Clav+MK80", "MK80+Clav", "MK80+MK80")}  # [hit_glob, hit_foc, tot]
            oct_r4_hijack = 0
            oct_42_54_cells = []
            mk_cl_hits_m: Set[int] = set()
            for k_lo, k_hi in oct_pairs:
                m_r2 = _octave_foc_mask(k_lo, 2)
                m_w2 = _octave_foc_mask(k_lo, 2, witness_only=True)
                m_r4 = _octave_foc_mask(k_lo, 4) if k_lo + 24 <= w2.MIDI_HI else None
                for idx in by_lbl[(k_lo, k_hi)]:
                    b_lo, b_hi = w2._match_pair_bases(segs[idx], by_lbl[(k_lo,)], cal["bases_k"][k_lo], by_lbl[(k_hi,)], cal["bases_k"][k_hi], lambda i: segs[i])
                    lo_s = "MK80" if cal["sf_enr"][by_lbl[(k_lo,)][b_lo]] >= 1e-10 else "Clav"
                    hi_s = "MK80" if cal["sf_enr"][by_lbl[(k_hi,)][b_hi]] >= 1e-10 else "Clav"
                    st = f"{lo_s}+{hi_s}"
                    v3 = cal["views_enr"][idx]["r1_bands"]
                    fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                    W1_c = cal["W_r1"][k_lo][:, _keep_disj(k_lo, {b_lo})]
                    W2_c = cal["W_r1"][k_hi][:, _keep_disj(k_hi, {b_hi})]
                    fit_s = _fit_beta05_eq_alt(v3, W1_c, fl, eq_mode=mname, mu=mu_val)
                    r2 = eval_eq_h2_delta(v3, fl, W1_c, W2_c, np.zeros(572, dtype=bool), m_r2,
                                          eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=m_r2, w2_witness_1d=m_w2)
                    oct_by_st[st][2] += 1
                    hg = r2["dJ_glob"] > taus["r2_dJ_glob"]
                    hf = r2["dJ_foc"] > taus["r2_dJ_foc"]
                    if hg:
                        oct_by_st[st][0] += 1
                    if hf:
                        oct_by_st[st][1] += 1
                    if st == "MK80+Clav" and (hg or hf):
                        mk_cl_hits_m.add(idx)
                    if m_r4 is not None:
                        r4 = eval_eq_h2_delta(v3, fl, W1_c, cal["W_r1"][k_lo + 24], np.zeros(572, dtype=bool), m_r4,
                                              eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=m_r4)
                        # Check r4 hijack both raw and with generative `{2,6,10}` witness veto (`dJ_w2 <= tau_w2`)
                        if r4["dJ_glob"] > taus["r4_dJ_glob"] and r4["dJ_glob"] > r2["dJ_glob"] and r2["dJ_w2"] <= taus["r2_dJ_w2"]:
                            oct_r4_hijack += 1
                    if (k_lo, k_hi) == (42, 54) and st in ("Clav+Clav", "MK80+Clav", "MK80+MK80"):
                        r_lo = w2._rms_and_side_frac(segs[by_lbl[(k_lo,)][b_lo]])[0]
                        r_hi = w2._rms_and_side_frac(segs[by_lbl[(k_hi,)][b_hi]])[0]
                        oct_42_54_cells.append({
                            "st": st, "ratio": round(r_hi / max(r_lo, 1e-12), 3),
                            "dJ_glob": round(r2["dJ_glob"], 4), "pass_g": bool(hg),
                            "dJ_foc": round(r2["dJ_foc"], 4), "pass_f": bool(hf),
                            "dJ_w2": round(r2["dJ_w2"], 4),
                        })
            p1_mk80_clav_hits[mname] = mk_cl_hits_m

            # Test `40_64` (`p107_57` two-octave) + phantom `52` check (with `{2,6,10}` witness veto)!
            w40_64 = {s: [0, 0, 0] for s in ("Clav+Clav", "Clav+MK80", "MK80+Clav", "MK80+MK80")}
            w40_64_phantom_52 = 0
            m40_r2, m40_w2, m40_r4 = _octave_foc_mask(40, 2), _octave_foc_mask(40, 2, witness_only=True), _octave_foc_mask(40, 4)
            for idx in by_lbl[(40, 64)]:
                b_lo, b_hi = w2._match_pair_bases(segs[idx], by_lbl[(40,)], cal["bases_k"][40], by_lbl[(64,)], cal["bases_k"][64], lambda i: segs[i])
                lo_s = "MK80" if cal["sf_enr"][by_lbl[(40,)][b_lo]] >= 1e-10 else "Clav"
                hi_s = "MK80" if cal["sf_enr"][by_lbl[(64,)][b_hi]] >= 1e-10 else "Clav"
                st = f"{lo_s}+{hi_s}"
                v3 = cal["views_enr"][idx]["r1_bands"]
                fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                W1_c = cal["W_r1"][40][:, _keep_disj(40, {b_lo})]
                W2_c = cal["W_r1"][64][:, _keep_disj(64, {b_hi})]
                fit_s = _fit_beta05_eq_alt(v3, W1_c, fl, eq_mode=mname, mu=mu_val)
                r4 = eval_eq_h2_delta(v3, fl, W1_c, W2_c, np.zeros(572, dtype=bool), m40_r4,
                                      eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=m40_r4)
                r2 = eval_eq_h2_delta(v3, fl, W1_c, cal["W_r1"][52], np.zeros(572, dtype=bool), m40_r2,
                                      eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=m40_r2, w2_witness_1d=m40_w2)
                w40_64[st][2] += 1
                if r4["dJ_glob"] > taus["r4_dJ_glob"] and (r4["dJ_glob"] >= r2["dJ_glob"] or r2["dJ_w2"] <= taus["r2_dJ_w2"]):
                    w40_64[st][0] += 1
                if r4["dJ_foc"] > taus["r4_dJ_foc"] and (r4["dJ_foc"] >= r2["dJ_foc"] or r2["dJ_w2"] <= taus["r2_dJ_w2"]):
                    w40_64[st][1] += 1
                if r2["dJ_glob"] > taus["r2_dJ_glob"] and r2["dJ_glob"] > r4["dJ_glob"] and r2["dJ_w2"] > taus["r2_dJ_w2"]:
                    w40_64_phantom_52 += 1

            # Test `96` non-octave trio-leak (`H_2(k_a, k_b, g) -> H_3(k_a, k_b, k_a+12, g)`)
            trio_leak_g, trio_leak_f = 0, 0
            for k_lo, k_hi in disjoint_pairs:
                for idx in by_lbl[(k_lo, k_hi)]:
                    b_lo, b_hi = w2._match_pair_bases(segs[idx], by_lbl[(k_lo,)], cal["bases_k"][k_lo], by_lbl[(k_hi,)], cal["bases_k"][k_hi], lambda i: segs[i])
                    v3 = cal["views_enr"][idx]["r1_bands"]
                    fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                    W_pair = np.concatenate([cal["W_r1"][k_lo][:, _keep_disj(k_lo, {b_lo})], cal["W_r1"][k_hi][:, _keep_disj(k_hi, {b_hi})]], axis=1)
                    fit_p = _fit_beta05_eq_alt(v3, W_pair, fl, eq_mode=mname, mu=mu_val)
                    for kt, ko_k in ((k_lo, k_hi), (k_hi, k_lo)):
                        if kt + 12 > w2.MIDI_HI:
                            continue
                        m_foc = _octave_foc_mask(kt, 2) & (~cal["bmask_full"][ko_k])
                        rt = eval_eq_h2_delta(v3, fl, W_pair, cal["W_r1"][kt + 12], cal["bmask_full"][ko_k], m_foc,
                                              eq_mode=mname, mu=mu_val, fit_S_pre=fit_p, eval_bwd=False, foc_override_1d=m_foc)
                        if rt["dJ_glob"] > taus["r2_dJ_glob"]:
                            trio_leak_g += 1
                        if rt["dJ_foc"] > taus["r2_dJ_foc"]:
                            trio_leak_f += 1

            probe1[mname] = {
                "taus_125x": {k_n: round(v_n, 5) for k_n, v_n in taus.items()},
                "eq_16_fps": {"r2_glob": eq_fp_r2_g, "r2_foc": eq_fp_r2_f, "r4_glob": eq_fp_r4_g, "r4_foc": eq_fp_r4_f,
                              "max_r2_glob": round(eq_max_r2_g, 5), "max_r4_glob": round(eq_max_r4_g, 5)},
                "octaves_64_by_stratum_glob_foc": {s: f"glob={v[0]}/{v[2]} foc={v[1]}/{v[2]}" for s, v in oct_by_st.items()},
                "octaves_r4_hijacks": oct_r4_hijack,
                "40_64_by_stratum_glob_foc": {s: f"glob={v[0]}/{v[2]} foc={v[1]}/{v[2]}" for s, v in w40_64.items()},
                "40_64_phantom_52": w40_64_phantom_52,
                "trio_leak_96": {"glob": trio_leak_g, "foc": trio_leak_f},
                "42_54_sample_cells": oct_42_54_cells[:12],
            }

        # =====================================================================
        # PROBE 2 (RANK #1 GAP B): `bg_masked` TBCR + Post-Subtraction `s_res` + Sub-Harmonic Anti-Alias!
        # =====================================================================
        # Calibrate `tau_dbreg_p2` on ALL `392 x 48` LOAO singles using `bg_masked` (`h1>=10, tb>=12` + top-6 by `s_res`)
        p2_neg_db = []
        p2_neg_top = []
        for k1 in w2.ALL_PITCHES:
            for pos, idx in enumerate(by_lbl[(k1,)]):
                st = _row_st(k1, pos)
                if st not in ("base_mono", "base_stereo", "cross_linked"):
                    continue
                v = cal["views_enr"][idx]
                v3 = v["r1_bands"]
                fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                tv = v3.reshape(-1)
                W1_c = cal["W_r1"][k1][:, _keep_disj(k1, cal["cmap_k"][k1][pos])]
                l1_raw, w1 = w2._fit_beta05_mm(tv + fl, W1_c, fl, max_iter=100, tol=1e-6)
                Vh1 = (W1_c @ w1).reshape(6, 3, 572)
                excl = {k1} | cal["coll_upper"][k1]
                s_res_map = _post_sub_residual_scores(v3, Vh1, fl, cal["bmask_full"][k1], cal["bmask_full"], excl)
                top6 = [k2 for k2, _ in sorted(s_res_map.items(), key=lambda x: x[1], reverse=True)[:6]]
                # Also check any candidate passing strict `bg_masked` (`h1>=14, tb>=15`)
                cand_set = set(top6)
                for k2 in w2.ALL_PITCHES:
                    if k2 in excl:
                        continue
                    tbu, h1u, nu = _unmasked_odd_comb_bgmask(v, k2, cal["ivs_full"][k1])
                    if nu >= 2 and ((h1u >= 14.0 and tbu >= 15.0) or (k2 in cand_set and h1u >= 8.0 and tbu >= 10.0)):
                        dg_f, db_f, dg_b = w2.bounded_global_add_delta(
                            tv, fl, W1_c, cal["W_r1"][k2], cal["bmask_full"][k1], cal["bmask_full"][k2],
                            cal["shape_r1"], [np.zeros((tv.size, 0))], lS_pre=(l1_raw, w1)
                        )
                        p2_neg_db.append(db_f)
                        if db_f > 0.25:
                            p2_neg_top.append({"k1": k1, "k2": k2, "dk": k2 - k1, "pos": pos, "dbreg": round(db_f, 4), "dg_f": round(dg_f, 4), "h1_bm": round(h1u, 2), "tb_bm": round(tbu, 2)})

        tau_db_p2 = max(0.35, max([0.0] + p2_neg_db) * 1.25)

        def _infer_step2a_probe2(seg84: np.ndarray, cal_src: Dict[str, Any], tau_db_use: float, keep_ov: Optional[Dict[int, List[int]]] = None) -> Tuple[int, List[int]]:
            vq, _ = w2.extract_rcasa_views(seg84, check_inv=False)
            W_r1, W_r1_m = cal_src["W_r1"], cal_src["W_r1_m"]
            def _W(k: int, mm: bool = False):
                Wm = W_r1_m[k] if mm else W_r1[k]
                return Wm[:, keep_ov[k]] if (keep_ov and k in keep_ov) else Wm
            tb_o, tb_h1 = {}, {}
            for c in w2.ALL_PITCHES:
                tb_o[c], tb_h1[c] = w2._dual_fine_tbcr_step1(vq, c)
            feas = [c for c in w2.ALL_PITCHES if tb_h1[c] >= cal_src["tbcr_h1_th"] and tb_o[c] >= cal_src["tbcr_odd_th"]]
            if not feas:
                return -1, []
            v3 = vq["r1_bands"]
            fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
            tv_m = np.mean(v3, axis=1).reshape(-1) + fl
            zm = max(float(np.sum(np.sqrt(tv_m))), 1e-30)
            scr = {c: w2._fit_beta05_mm(tv_m, _W(c, True), fl, max_iter=35, tol=1e-4)[0] / zm for c in feas}
            top8 = sorted(feas, key=lambda c: scr[c])[:8]
            tv_raw = v3.reshape(-1)
            tv_f = tv_raw + fl
            zf = max(float(np.sum(np.sqrt(tv_f))), 1e-30)
            ex = {c: w2._fit_beta05_mm(tv_f, _W(c, False), fl, max_iter=100, tol=1e-6)[0] / zf for c in top8}
            k1 = min(ex, key=lambda c: ex[c])
            S_act = [k1]
            while len(S_act) < 3:
                ivs_S = [iv for ka in S_act for iv in cal_src["ivs_full"][ka]]
                bmask_S = np.zeros(572, dtype=bool)
                coll_S: Set[int] = set()
                for ka in S_act:
                    bmask_S |= cal_src["bmask_full"][ka]
                    coll_S |= cal_src["coll_upper"][ka]
                W_S = np.concatenate([_W(ka, False) for ka in S_act], axis=1)
                W_lo = [np.concatenate([_W(kb, False) for kb in S_act if kb != ka], axis=1) if len(S_act) > 1 else np.zeros((tv_raw.size, 0)) for ka in S_act]
                lS_raw, wS = w2._fit_beta05_mm(tv_f, W_S, fl, max_iter=100, tol=1e-6)
                VhS = (W_S @ wS).reshape(6, 3, 572)
                excl = set(S_act) | coll_S
                s_res_map = _post_sub_residual_scores(v3, VhS, fl, bmask_S, cal_src["bmask_full"], excl)
                top6 = set(k2 for k2, _ in sorted(s_res_map.items(), key=lambda x: x[1], reverse=True)[:6])

                cands = []
                for k2 in w2.ALL_PITCHES:
                    if k2 in excl:
                        continue
                    tbu, h1u, nu = _unmasked_odd_comb_bgmask(vq, k2, ivs_S)
                    if nu >= 2 and ((h1u >= 14.0 and tbu >= 15.0) or (k2 in top6 and h1u >= 8.0 and tbu >= 10.0)):
                        dg_f, db_f, dg_b = w2.bounded_global_add_delta(
                            tv_raw, fl, W_S, _W(k2, False), bmask_S, cal_src["bmask_full"][k2],
                            cal_src["shape_r1"], W_lo, lS_pre=(lS_raw, wS)
                        )
                        cands.append((dg_f, k2, db_f, dg_b))
                if not cands:
                    break
                cands.sort(key=lambda x: x[0], reverse=True)
                # Sub-harmonic parent re-expansion (`#105` §2.3!) for top-2 candidates!
                seen_k = {x[1] for x in cands}
                extra_parents = []
                for _, kc, _, _ in cands[:2]:
                    for delta in (12, 19, 24, 28, 31):
                        kp = kc - delta
                        if kp < w2.MIDI_LO or kp in excl or kp in seen_k:
                            continue
                        tbp, h1p, nup = _unmasked_odd_comb_bgmask(vq, kp, ivs_S)
                        # Require multi-odd support (`nu>=2`, `h1>=4`, `tb>=8`) so isolated `s033` & true `40_64` are NEVER pulled down!
                        if nup >= 2 and h1p >= 4.0 and tbp >= 8.0:
                            seen_k.add(kp)
                            dg_f, db_f, dg_b = w2.bounded_global_add_delta(
                                tv_raw, fl, W_S, _W(kp, False), bmask_S, cal_src["bmask_full"][kp],
                                cal_src["shape_r1"], W_lo, lS_pre=(lS_raw, wS)
                            )
                            extra_parents.append((dg_f, kp, db_f, dg_b))
                cands.extend(extra_parents)
                cands.sort(key=lambda x: x[0], reverse=True)
                dgf_w, wk2, db_w, dgb_w = cands[0]
                if db_w > tau_db_use and dgb_w > tau_db_use and dgf_w > 0.05:
                    S_act.append(wk2)
                else:
                    break
            return k1, sorted(S_act)

        # Evaluate Probe 2 E2E on all 12 disjoint directions, all 176 public pairs, downward octaves, 16 EQ, and 64 synthetic trios!
        p2_disj_exact = {}
        p2_oct_down = {}
        p2_extra_cases = []
        p2_phantom_3rd = 0
        for k_lo, k_hi in all_pairs:
            hc = 0
            for idx in by_lbl[(k_lo, k_hi)]:
                b_lo, b_hi = w2._match_pair_bases(segs[idx], by_lbl[(k_lo,)], cal["bases_k"][k_lo], by_lbl[(k_hi,)], cal["bases_k"][k_hi], lambda i: segs[i])
                ko = {k_lo: _keep_disj(k_lo, {b_lo}), k_hi: _keep_disj(k_hi, {b_hi})}
                _, pred = _infer_step2a_probe2(segs[idx], cal, tau_db_p2, keep_ov=ko)
                if tuple(pred) == (k_lo, k_hi):
                    hc += 1
                if len(pred) > 2:
                    p2_phantom_3rd += 1
                if set(pred) - {k_lo, k_hi}:
                    lo_s = "MK80" if cal["sf_enr"][by_lbl[(k_lo,)][b_lo]] >= 1e-10 else "Clav"
                    hi_s = "MK80" if cal["sf_enr"][by_lbl[(k_hi,)][b_hi]] >= 1e-10 else "Clav"
                    p2_extra_cases.append({"pair": f"{k_lo}_{k_hi}", "st": f"{lo_s}+{hi_s}", "pred": pred})
            if (k_lo, k_hi) in disjoint_pairs:
                p2_disj_exact[f"{k_lo}_{k_hi}"] = f"{hc}/16"
            else:
                p2_oct_down[f"{k_lo}_{k_hi}"] = f"{hc}/16"

        p2_eq_fp = 0
        for er in eq_rows:
            ko = {er["k"]: _keep_disj(er["k"], cal["cmap_k"][er["k"]][er["pos"]])}
            _, pe = _infer_step2a_probe2(er["seg"], cal, tau_db_p2, keep_ov=ko)
            if tuple(pe) != (er["k"],):
                p2_eq_fp += 1

        # Synthetic 3-note trios (`#103` & `#105`): disjoint 3-note recovery + per-key dioticity `rho_odd(k)` on `Clav+Clav+MK80`
        def _base_idx_by_type(k: int, want_stereo: bool) -> List[Tuple[int, int]]:
            return [(pos, idx) for pos, idx in enumerate(by_lbl[(k,)]) if len(cal["cmap_k"][k][pos]) == 1 and ((cal["sf_enr"][idx] >= 1e-10) == want_stereo)]

        def _per_key_rho_odd(views_q: Dict[str, Any], k_q: int, ivs_other: List[Tuple[float, float]]) -> float:
            PM, PS = views_q["pm_sus_bh"], views_q["ps_sus_bh"]
            f0 = w2.midi_to_hz(k_q)
            rhos = []
            for h in (1, 3, 5, 7, 9):
                fh = h * f0
                if fh > 4600.0:
                    break
                if any(lo <= fh <= hi for lo, hi in ivs_other):
                    continue
                pm_pk, _, tb, _ = w2._peak_and_bg(PM, fh, w2.DF_FINE, hw_cap_semi=0.38)
                if tb < 12.0:
                    continue
                ps_pk, _, _, _ = w2._peak_and_bg(PS, fh, w2.DF_FINE, hw_cap_semi=0.38)
                rhos.append(ps_pk / max(pm_pk, 1e-30))
            return float(np.mean(rhos)) if rhos else 1.0

        # Check per-key dioticity separation (`mono` vs `stereo/linked`) on all 392 enrollment singles
        rho_mono_max, rho_ster_min = 0.0, 1.0
        for k in range(36, 73):
            for pos, idx in enumerate(by_lbl[(k,)]):
                st = _row_st(k, pos)
                if st not in ("base_mono", "base_stereo", "cross_linked"):
                    continue
                rv = _per_key_rho_odd(cal["views_enr"][idx], k, [])
                if st == "base_mono":
                    rho_mono_max = max(rho_mono_max, rv)
                else:
                    rho_ster_min = min(rho_ster_min, rv)

        syn_trio_specs = [(39, 52, 53), (40, 53, 55), (40, 47, 52), (42, 55, 57)]
        syn_trio_exact, syn_trio_tot = 0, 0
        for ka, kb, kc in syn_trio_specs:
            ba = _base_idx_by_type(ka, False)[:2]
            bb = _base_idx_by_type(kb, True)[:2]
            bc = _base_idx_by_type(kc, False)[:2]
            for pa, ia in ba:
                for pb, ib in bb:
                    for pc, ic in bc:
                        seg_t = segs[ia] + segs[ib] + segs[ic]
                        ko = {ka: _keep_disj(ka, {pa}), kb: _keep_disj(kb, {pb}), kc: _keep_disj(kc, {pc})}
                        _, pred = _infer_step2a_probe2(seg_t, cal, tau_db_p2, keep_ov=ko)
                        syn_trio_tot += 1
                        if tuple(pred) == (ka, kb, kc):
                            syn_trio_exact += 1

        # Per-key dioticity check on `Clav(40)+Clav(52)+MK80(55)` & `Clav(42)+Clav(54)+MK80(55)` (`sf_q > 1e-10` globally!)
        diotic_trio_pass, diotic_trio_tot = 0, 0
        for k_lo, k_hi, k_st in ((40, 52, 55), (42, 54, 55)):
            for _, ia in _base_idx_by_type(k_lo, False)[:2]:
                for _, ib in _base_idx_by_type(k_hi, False)[:2]:
                    for _, ic in _base_idx_by_type(k_st, True)[:2]:
                        seg_t = segs[ia] + segs[ib] + segs[ic]
                        vq_t, _ = w2.extract_rcasa_views(seg_t, check_inv=False)
                        rho_klo = _per_key_rho_odd(vq_t, k_lo, cal["ivs_full"][k_st])
                        diotic_trio_tot += 1
                        if rho_klo < 0.002:
                            diotic_trio_pass += 1

        # =====================================================================
        # PROBE 3 (RANK #2 COMPLEMENTARY RIVAL): Negative- & Positive-Tail Onset Flux Parity (`#102`, `#104`)
        # =====================================================================
        r2_keys = ("att_0_35", "att_0_80", "att_10_70", "s_att_0_30_90")
        ster_min = {rk: float("inf") for rk in r2_keys}
        ster_max = {rk: float("-inf") for rk in r2_keys}
        linked_min = {rk: float("inf") for rk in r2_keys}
        for k in range(36, 73):
            for pos, idx in enumerate(by_lbl[(k,)]):
                st = _row_st(k, pos)
                if st not in ("base_stereo", "cross_linked"):
                    continue
                op = compute_rank2_onset_parity(segs[idx], cal["views_enr"][idx], k)
                for rk in r2_keys:
                    ster_min[rk] = min(ster_min[rk], op[rk])
                    ster_max[rk] = max(ster_max[rk], op[rk])
                    if st == "cross_linked":
                        linked_min[rk] = min(linked_min[rk], op[rk])
        r2_eq_drift = {rk: 0.0 for rk in r2_keys}
        for er in eq_rows:
            if er["st"] == "base_mono":
                continue
            op_d = compute_rank2_onset_parity(segs[er["idx"]], cal["views_enr"][er["idx"]], er["k"])
            op_e = compute_rank2_onset_parity(er["seg"], er["views"], er["k"])
            for rk in r2_keys:
                r2_eq_drift[rk] = max(r2_eq_drift[rk], abs(op_d[rk] - op_e[rk]))
        r2_eq_norm_drift = {rk: r2_eq_drift[rk] / max(abs(ster_min[rk]), 1.0) for rk in r2_keys}

        mk_cl_neg = {rk: 0 for rk in r2_keys}
        mk_cl_pos = {rk: 0 for rk in r2_keys}
        mk_cl_lift_over_m2 = {rk: 0 for rk in r2_keys}
        mk_cl_lift_over_m1 = {rk: 0 for rk in r2_keys}
        mk_cl_tot = 0
        for k_lo, k_hi in oct_pairs:
            for idx in by_lbl[(k_lo, k_hi)]:
                b_lo, b_hi = w2._match_pair_bases(segs[idx], by_lbl[(k_lo,)], cal["bases_k"][k_lo], by_lbl[(k_hi,)], cal["bases_k"][k_hi], lambda i: segs[i])
                lo_s = "MK80" if cal["sf_enr"][by_lbl[(k_lo,)][b_lo]] >= 1e-10 else "Clav"
                hi_s = "MK80" if cal["sf_enr"][by_lbl[(k_hi,)][b_hi]] >= 1e-10 else "Clav"
                if f"{lo_s}+{hi_s}" != "MK80+Clav":
                    continue
                mk_cl_tot += 1
                op = compute_rank2_onset_parity(segs[idx], cal["views_enr"][idx], k_lo)
                for rk in r2_keys:
                    neg_th = min(-1.0, ster_min[rk]) * 1.25
                    if op[rk] < neg_th:
                        mk_cl_neg[rk] += 1
                        if idx not in p1_mk80_clav_hits["M2_tilt_bell"]:
                            mk_cl_lift_over_m2[rk] += 1
                        if idx not in p1_mk80_clav_hits["M1_cos6"]:
                            mk_cl_lift_over_m1[rk] += 1
                    if op[rk] > max(1.0, ster_max[rk] * 1.25):
                        mk_cl_pos[rk] += 1

        panel_out[panel] = {
            "elapsed_s": round(time.perf_counter() - tp, 2),
            "probe1_smooth_eq_generative": probe1,
            "probe2_bgmask_postsub_subharm": {
                "tau_dbreg_p2_125x": round(tau_db_p2, 5),
                "n_neg_eval": len(p2_neg_db),
                "top_negs_gt_025": sorted(p2_neg_top, key=lambda x: x["dbreg"], reverse=True)[:10],
                "disjoint_96_exact": p2_disj_exact,
                "disjoint_96_total": f"{sum(int(v.split('/')[0]) for v in p2_disj_exact.values())}/96",
                "octaves_downward_exact": p2_oct_down,
                "syn_disjoint_trios_exact": f"{syn_trio_exact}/{syn_trio_tot}",
                "per_key_dioticity": {
                    "mono_max_rho": round(rho_mono_max, 6),
                    "stereo_min_rho": round(rho_ster_min, 6),
                    "clav_clav_mk80_diotic_pass": f"{diotic_trio_pass}/{diotic_trio_tot}",
                },
                "phantom_3rd_note": p2_phantom_3rd,
                "n_extra_key_cases": len(p2_extra_cases),
                "extra_key_cases": p2_extra_cases[:15],
                "eq_16_fps": p2_eq_fp,
            },
            "probe3_rank2_onset_flux": {
                "ster_222_min_db": {rk: round(ster_min[rk], 3) for rk in r2_keys},
                "ster_222_max_db": {rk: round(ster_max[rk], 3) for rk in r2_keys},
                "linked_min_db": {rk: round(linked_min[rk], 3) for rk in r2_keys},
                "eq_stereo_max_drift_db": {rk: round(r2_eq_drift[rk], 4) for rk in r2_keys},
                "eq_stereo_max_norm_drift": {rk: round(r2_eq_norm_drift[rk], 4) for rk in r2_keys},
                "mk80_clav_neg_tail_recall": {rk: f"{mk_cl_neg[rk]}/{mk_cl_tot}" for rk in r2_keys},
                "mk80_clav_pos_tail_recall": {rk: f"{mk_cl_pos[rk]}/{mk_cl_tot}" for rk in r2_keys},
                "mk80_clav_lift_over_M2": {rk: f"+{mk_cl_lift_over_m2[rk]}" for rk in r2_keys},
                "mk80_clav_lift_over_M1": {rk: f"+{mk_cl_lift_over_m1[rk]}" for rk in r2_keys},
            },
        }
        stores[panel] = {
            "segs": segs, "cal": cal, "p1_taus": p1_cal_store,
            "tau_db_p2": tau_db_p2, "ster_min": ster_min, "infer_p2": _infer_step2a_probe2,
        }

    # =========================================================================
    # TRUE CROSS-BANK ZERO-QUERY CHECKS (`old_on_new` & `new_on_old`) FOR ALL 3 PROBES!
    # =========================================================================
    xb: Dict[str, Any] = {}
    for sn, dn in (("old", "new"), ("new", "old")):
        scal, dcal, dsegs = stores[sn]["cal"], stores[dn]["cal"], stores[dn]["segs"]
        # Probe 1 cross-bank `392` singles (`r=2` k=36..72, `r=4` k=36..60) for M0, M1, M2
        p1_xb = {}
        for mname, mu_val in (("M0_no_eq", 1e9), ("M1_cos6", 0.20), ("M2_tilt_bell", 0.20)):
            taus = stores[sn]["p1_taus"][mname]
            fp_r2_g, fp_r2_f, fp_r4_g, fp_r4_f = 0, 0, 0, 0
            for k in range(36, 73):
                m_r2 = _octave_foc_mask(k, 2)
                m_r4 = _octave_foc_mask(k, 4) if k + 24 <= w2.MIDI_HI else None
                for pos, idx in enumerate(dcal["by_lbl"][(k,)]):
                    cset = dcal["cmap_k"][k][pos]
                    if len(cset) == 2:
                        bl = sorted(cset)
                        if (dcal["sf_enr"][dcal["by_lbl"][(k,)][bl[0]]] >= 1e-10) == (dcal["sf_enr"][dcal["by_lbl"][(k,)][bl[1]]] >= 1e-10):
                            continue
                    v3 = dcal["views_enr"][idx]["r1_bands"]
                    fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                    fit_s = _fit_beta05_eq_alt(v3, scal["W_r1"][k], fl, eq_mode=mname, mu=mu_val)
                    r2 = eval_eq_h2_delta(v3, fl, scal["W_r1"][k], scal["W_r1"][k + 12], np.zeros(572, dtype=bool), m_r2,
                                          eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=m_r2)
                    if r2["dJ_glob"] > taus["r2_dJ_glob"]:
                        fp_r2_g += 1
                    if r2["dJ_foc"] > taus["r2_dJ_foc"]:
                        fp_r2_f += 1
                    if m_r4 is not None:
                        r4 = eval_eq_h2_delta(v3, fl, scal["W_r1"][k], scal["W_r1"][k + 24], np.zeros(572, dtype=bool), m_r4,
                                              eq_mode=mname, mu=mu_val, fit_S_pre=fit_s, eval_bwd=False, foc_override_1d=m_r4)
                        if r4["dJ_glob"] > taus["r4_dJ_glob"]:
                            fp_r4_g += 1
                        if r4["dJ_foc"] > taus["r4_dJ_foc"]:
                            fp_r4_f += 1
            p1_xb[mname] = {"r2_glob_fp_296": fp_r2_g, "r2_foc_fp_296": fp_r2_f, "r4_glob_fp_200": fp_r4_g, "r4_foc_fp_200": fp_r4_f}

        # Probe 2 cross-bank E2E `392` singles (`0` `adj_1_2`, `0` `58->57`!)
        p2_fp, p2_ex = 0, []
        infer_fn = stores[sn]["infer_p2"]
        tau_p2 = stores[sn]["tau_db_p2"]
        for k in w2.ALL_PITCHES:
            for pos, idx in enumerate(dcal["by_lbl"][(k,)]):
                cset = dcal["cmap_k"][k][pos]
                if len(cset) == 2:
                    bl = sorted(cset)
                    if (dcal["sf_enr"][dcal["by_lbl"][(k,)][bl[0]]] >= 1e-10) == (dcal["sf_enr"][dcal["by_lbl"][(k,)][bl[1]]] >= 1e-10):
                        continue
                _, pred = infer_fn(dsegs[idx], scal, tau_p2, keep_ov=None)
                if tuple(pred) != (k,):
                    p2_fp += 1
                    p2_ex.append({"k": k, "pos": pos, "pred": pred})

        # Probe 3 cross-bank `222` stereo singles (negative tail!)
        r2_xb_fp = {rk: 0 for rk in ("att_0_35", "att_0_80", "att_10_70", "s_att_0_30_90")}
        smin = stores[sn]["ster_min"]
        for k in range(36, 73):
            for pos, idx in enumerate(dcal["by_lbl"][(k,)]):
                cset = dcal["cmap_k"][k][pos]
                if len(cset) == 1:
                    if dcal["sf_enr"][idx] < 1e-10:
                        continue
                else:
                    bl = sorted(cset)
                    if (dcal["sf_enr"][dcal["by_lbl"][(k,)][bl[0]]] >= 1e-10) == (dcal["sf_enr"][dcal["by_lbl"][(k,)][bl[1]]] >= 1e-10):
                        continue
                op = compute_rank2_onset_parity(dsegs[idx], dcal["views_enr"][idx], k)
                for rk in r2_xb_fp:
                    if op[rk] < min(-1.0, smin[rk]) * 1.25:
                        r2_xb_fp[rk] += 1

        xb[f"{sn}_on_{dn}"] = {
            "probe1_smooth_eq_xb": p1_xb,
            "probe2_e2e_392_xb": {"exact": f"{392 - p2_fp}/392", "fp": p2_fp, "examples": p2_ex[:10]},
            "probe3_rank2_ster222_neg_xb_fp": r2_xb_fp,
        }

    out = {
        "study": "S03_Stage0_GenerativeEQ_Residual_Onset_Feasibility",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script_sha256": hashlib.file_digest(Path(__file__).resolve().open("rb"), "sha256").hexdigest(),
        "queries_touched": 0, "private_files_touched": 0,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "selftest": st_res,
        "panels": panel_out,
        "true_cross_bank": xb,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "stage0_s03_feasibility_audit.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps({
        "status": "S03_STAGE0_DONE",
        "elapsed_s": out["total_elapsed_s"],
        "selftest": st_res,
        "true_cross_bank": xb,
        "old_p2_disj": panel_out["old"]["probe2_bgmask_postsub_subharm"]["disjoint_96_total"],
        "new_p2_disj": panel_out["new"]["probe2_bgmask_postsub_subharm"]["disjoint_96_total"],
    }, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        print(json.dumps(run_selftest(), indent=2))
    else:
        run_audit()
