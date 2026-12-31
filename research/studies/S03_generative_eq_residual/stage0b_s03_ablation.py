#!/usr/bin/env python3
"""Bounded Zero-Query Stage 0b Diagnostic & 1-Factor Ablation for `S03_generative_eq_residual` (`R71-Branch-G`).

Authorized by Director Entry 020 (`#112`) with all specialist fixes (`#109–#111, #113`):
  - Runs STRICTLY via `@custodian` on public `enrollment` rows ONLY (`queries_touched = 0`, `private_files_touched = 0`).
  - Rank #2 (Onset Attack-Flux Parity) is formally RETIRED under `F-S03-Rank2` (not re-run here).
  - `M2_tilt_bell` & `gS!=gall`-confounded `dJ_foc` are DROPPED; `M1_cos6` (`P=6, mu=0.20`, `dJ_glob` + frozen-`g` `dJ_w2_frozen`) is locked.

Evaluates 3 clean zero-query blocks (all thresholds 100% single-panel; TRUE cross-bank strictly read-only!):
  * Block A (Probe 1 Gap A — `M1_cos6` Single-Panel Leak-Free Calibration + 1-Factor Ablations):
      - Single-panel leak-free calibration surrogates (ZERO cross-bank leakage, ZERO `2*f0` synthetic bell per Guardrail B):
          (1) `Cal_S1_linked`: `1.25x` max on `4` cross-linked stacks fitted by `4` atomic bases `bases_k[k]` (`pp+ff` intact).
          (2) `Cal_S2_neighbor`: `1.25x` max on same-velocity pitch-shifted neighbor `k+-1 -> k` (cubic Catmull-Rom `2^(+-1/12)`).
          (3) `Cal_S12_union = max(Cal_S1_linked, Cal_S2_neighbor)` & `Cal_LOAO_p95x150 = 1.50 * p95(LOAO)`.
      - 3 Tagged 1-Factor Ablations evaluated read-only on TRUE cross-bank (`old_on_new`, `new_on_old`):
          * `A1_FreeCone_M1`: Pure `0.5x`-scale-invariant `M1_cos6` (`c_w = [1,1,1,1,1,1]`).
          * `A2_StereoUpweight_M1`: Pure `0.5x`-scale-invariant `M1_cos6` with Side channel `c_w = [1,1,1,4,1,1]` (`#112` #3).
          * `A3_LevelCoupled_M1`: Per-key unmasked-odd (`h>=3`, outside `165 Hz` EQ bell) Side-energy `E_S` cone (`#110` #2 + `#112` Guardrail C + `#113` #3),
            stress-tested on `196` cross-linked stacks, `16` EQ, `MK80(pp)+MK80(pp)+MK80(ff)` trios, and `+-3 dB` / `0.5x` gain shifts!
  * Block B (Probe 2 Gap B — Clean 1-Factor Factorial `P2a -> P2b -> P2c` + Per-Key Dioticity):
      - `bg_masked_safe` (`#102` #3 + `#111` #1 sub-`110 Hz` 1-sided wing `max(med_left, med_right)` fix).
      - `P2a_14_15` vs `P2a_12_14` (`M0`, `bg_masked_safe` alone).
      - `P2b_M1cos6_12_14` (`+M1_cos6` inside Step-2A `dbreg`).
      - `P2c_full` (`+` symmetrically calibrated exclusive sub-harmonic parent `ivs_S U ivs_full[kc]` + root-first octave re-disambiguation, logging `k1` on every `extra_key_case`).
      - Per-key dioticity (`#111` #3): peak-aligned `ps_long_bh[k_idx_pm +- 1]` + `np.median(rhos)`, audited against all `196` cross-linked stacks.
  * Block C (End-to-End Compositional `D_gen_casa` Read-Only TRUE Cross-Bank Preview):
      - Combines `P2c_full` + `A1/A2` (`M1_cos6` `r=2/4` with `dJ_w2_frozen`) + `S02` `0`-FP CASA (`M_ra_trim` `r=2` + `seo_sus & PS_long_bh`, ZERO `r=4 M_ra_lin`!)
        on ALL `392` singles, `16` unconfounded EQ, `176` pairs, and `32` synthetic 3-note trios BOTH cross-bank directions!
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.fft import rfft

ROOT = Path(r"<DOT_WORKSPACE>")
HANDOFF = ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
S02_DIR = ROOT / "R71-Branch-G" / "branch" / "runs" / "S02_casa_full_duration"
OUT_DIR = ROOT / "R71-Branch-G" / "branch" / "studies" / "S03_generative_eq_residual"
sys.path.insert(0, str(S02_DIR))

import worker_s02 as w2  # read-only reuse of verified S02 extractors & constants


# =============================================================================
# LOCKED `M1_cos6` SMOOTH COMMON-CHANNEL EQ BASIS (`g_L === g_R > 0`, ZERO-DC)
# =============================================================================
U_BANDS = np.log2(w2.R1_CENTERS / 440.0)
U_MIN, U_MAX = float(U_BANDS.min()), float(U_BANDS.max())
U_SPAN = U_MAX - U_MIN
U_NORM = (U_BANDS - U_MIN) / U_SPAN


def _build_cos_basis(P: int) -> Tuple[np.ndarray, np.ndarray]:
    Psi = np.zeros((w2.N_R1_BANDS, P), dtype=np.float64)
    om_diag = np.zeros(P, dtype=np.float64)
    for m in range(1, P + 1):
        col = np.cos(m * np.pi * U_NORM)
        col = col - float(np.mean(col))
        sc = float(np.sqrt(np.mean(col * col))) + 1e-12
        Psi[:, m - 1] = col / sc
        om_diag[m - 1] = ((m * math.pi / U_SPAN) ** 4) * 0.5
    return Psi, np.diag(om_diag)


PSI_COS6, OMEGA_COS6 = _build_cos_basis(6)
CW_UNIFORM = np.ones(6, dtype=np.float64)
CW_STEREO4 = np.array([1.0, 1.0, 1.0, 4.0, 1.0, 1.0], dtype=np.float64)  # channel 3 = Side |L-R|^2/2


def _beta05_mm_weighted(
    V_t: np.ndarray,
    W: np.ndarray,
    fl: float,
    cw_flat: np.ndarray,
    w_init: Optional[np.ndarray] = None,
    w_upper: Optional[np.ndarray] = None,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Tuple[float, np.ndarray]:
    """Channel-weighted monotone `beta=0.5` MM solver (`gamma=2/3`), with optional upper box caps `w <= w_upper`."""
    K = W.shape[1]
    if w_init is not None and len(w_init) == K:
        w = np.maximum(w_init.astype(np.float64, copy=True), 1e-15)
    else:
        v_sum = float(np.sum(cw_flat * np.maximum(V_t - fl, 0.0))) + 1e-30
        w_sums = (cw_flat @ W) + 1e-30
        w = np.maximum((v_sum / max(K, 1)) / w_sums, 1e-15)
    if w_upper is not None:
        w = np.minimum(w, w_upper)

    WT_cw = W.T * cw_flat[None, :]  # (K, M)
    prev = float("inf")
    for it in range(max_iter):
        Vh = W @ w + fl
        inv32 = Vh ** (-1.5)
        inv05 = Vh ** (-0.5)
        num = WT_cw @ (V_t * inv32)
        den = WT_cw @ inv05 + 1e-30
        w = np.maximum(w * ((num / den) ** (2.0 / 3.0)), 1e-15)
        if w_upper is not None:
            w = np.minimum(w, w_upper)
        if it % 8 == 7 or it == max_iter - 1:
            Vh2 = W @ w + fl
            svh2 = np.sqrt(Vh2)
            loss = float(np.sum(cw_flat * (2.0 * ((np.sqrt(V_t) - svh2) ** 2) / svh2)))
            if prev - loss <= tol * max(abs(prev), 1.0):
                prev = loss
                break
            prev = loss
    Vh = W @ w + fl
    svh = np.sqrt(Vh)
    loss = float(np.sum(cw_flat * (2.0 * ((np.sqrt(V_t) - svh) ** 2) / svh)))
    return max(0.0, loss), w


def _fit_m1_cos6(
    V_3d: np.ndarray,
    W_cols: np.ndarray,
    fl: float,
    mu: float = 0.20,
    cw: np.ndarray = CW_UNIFORM,
    w_init: Optional[np.ndarray] = None,
    theta_init: Optional[np.ndarray] = None,
    w_upper: Optional[np.ndarray] = None,
    outer_iters: int = 5,
    mm_per_outer: int = 12,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant alternating monotone solver for `M1_cos6` (`g_L === g_R > 0`, optional Side upweight `cw` & box cap `w_upper`)."""
    nb = w2.N_R1_BANDS
    V_t = V_3d.reshape(-1) + fl
    cw4 = cw[:, None, None, None]
    cw_flat = np.broadcast_to(cw[:, None, None], (6, 3, 2 * nb)).reshape(-1)
    z_glob = max(float(np.sum(cw_flat * np.sqrt(V_t))), 1e-30)

    K = W_cols.shape[1]
    if w_init is not None and len(w_init) == K:
        w = np.maximum(w_init.astype(np.float64, copy=True), 1e-15)
    else:
        v_sum = float(np.sum(cw_flat * np.maximum(V_t - fl, 0.0))) + 1e-30
        w_sums = (cw_flat @ W_cols) + 1e-30
        w = np.maximum((v_sum / max(K, 1)) / w_sums, 1e-15)
    if w_upper is not None:
        w = np.minimum(w, w_upper)

    Psi, Omega = PSI_COS6, OMEGA_COS6
    P = 6
    theta = np.zeros(P, dtype=np.float64) if (theta_init is None or len(theta_init) != P) else theta_init.astype(np.float64, copy=True)
    eta_cap = math.log(10.0 ** 1.5)

    def _eval_J(u_flat: np.ndarray, th: np.ndarray) -> Tuple[float, float, np.ndarray]:
        eta = np.clip(Psi @ th, -eta_cap, eta_cap)
        g = np.exp(eta)
        g_flat = np.broadcast_to(np.concatenate([g, g])[None, None, :], (6, 3, 2 * nb)).reshape(-1)
        Vh = g_flat * u_flat + fl
        svh = np.sqrt(Vh)
        raw = float(np.sum(cw_flat * (2.0 * ((np.sqrt(V_t) - svh) ** 2) / svh)))
        data_n = max(0.0, raw) / z_glob
        pen = 0.5 * mu * float(th @ (Omega @ th))
        return data_n + pen, data_n, g

    g = np.exp(np.clip(Psi @ theta, -eta_cap, eta_cap))
    V4 = V_t.reshape(6, 3, 2, nb)
    for _ in range(outer_iters):
        g_flat = np.broadcast_to(np.concatenate([g, g])[None, None, :], (6, 3, 2 * nb)).reshape(-1)
        _, w = _beta05_mm_weighted(V_t, W_cols * g_flat[:, None], fl, cw_flat, w_init=w, w_upper=w_upper, max_iter=mm_per_outer, tol=1e-6)
        u_flat = W_cols @ w
        u4 = u_flat.reshape(6, 3, 2, nb)
        J_cur, _, g = _eval_J(u_flat, theta)
        for _ in range(2):
            Vh4 = g[None, None, None, :] * u4 + fl
            inv32 = Vh4 ** (-1.5)
            r_b = g * np.sum(cw4 * u4 * inv32 * (Vh4 - V4), axis=(0, 1, 2))
            h_b = 0.5 * g * np.sum(cw4 * u4 * inv32 * (Vh4 + V4), axis=(0, 1, 2))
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
    return J_fin, L_data, w, g_fin, theta


def _octave_foc_mask(k_lo: int, r: int, witness_only: bool = False) -> np.ndarray:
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


def eval_m1_h2_and_frozen_w2(
    V_3d: np.ndarray,
    fl: float,
    W_S: np.ndarray,
    W_k2: np.ndarray,
    mu: float = 0.20,
    cw: np.ndarray = CW_UNIFORM,
    fit_S_pre: Optional[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = None,
    w_upper_S: Optional[np.ndarray] = None,
    w_upper_k2: Optional[np.ndarray] = None,
) -> Tuple[float, Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]]:
    """Warm-started `H_S -> H_{S U {k2}}` under `M1_cos6`; returns `(dJ_glob >= 0, fit_all)`."""
    if fit_S_pre is not None:
        J_S, _, wS, _, thS = fit_S_pre
    else:
        J_S, _, wS, _, thS = _fit_m1_cos6(V_3d, W_S, fl, mu=mu, cw=cw, w_upper=w_upper_S)
    W_all = np.concatenate([W_S, W_k2], axis=1)
    w_init = np.concatenate([wS, np.full(W_k2.shape[1], max(float(np.mean(wS)) * 1e-6, 1e-15))])
    w_up = None
    if w_upper_S is not None or w_upper_k2 is not None:
        uS = w_upper_S if w_upper_S is not None else np.full(W_S.shape[1], np.inf)
        u2 = w_upper_k2 if w_upper_k2 is not None else np.full(W_k2.shape[1], np.inf)
        w_up = np.concatenate([uS, u2])
    fit_all = _fit_m1_cos6(V_3d, W_all, fl, mu=mu, cw=cw, w_init=w_init, theta_init=thS, w_upper=w_up)
    J_all = min(J_S, fit_all[0])
    return max(0.0, J_S - J_all), fit_all


def eval_frozen_w2_witness(
    V_3d: np.ndarray,
    fl: float,
    W_S: np.ndarray,
    W_r2: np.ndarray,
    W_r4: np.ndarray,
    fit_r4: Tuple[float, float, np.ndarray, np.ndarray, np.ndarray],
    k_lo: int,
    cw: np.ndarray = CW_UNIFORM,
    excl_1d: Optional[np.ndarray] = None,
) -> float:
    """Director Entry 020 (`#112` #2) Frozen-`g` `{2,6,10}` Witness!

    Freezes `g = g(H_{S U {k+24}})` (`g_r4`) so `g` cannot distort `{2,6,10}` differently between models, then compares
    `H_{S U {k+24}}` vs `H_{S U {k+12}}` (re-fitting `w` under frozen `g_r4`) strictly on `{2, 6, 10}` harmonic bands!
      - True `40_64` (`r=4`): `{2,6,10}` has NO extra energy -> `dJ_w2_frozen ≈ 0`.
      - True `40_52` / `42_54` (`r=2`): `{2,6,10}` (`h=1,3,5` of `k+12`) is unexplained by `k+24` -> `dJ_w2_frozen >> 0`!
    """
    nb = w2.N_R1_BANDS
    m_w2 = _octave_foc_mask(k_lo, 2, witness_only=True)
    if excl_1d is not None:
        m_w2 = m_w2 & (~excl_1d)
    if not np.any(m_w2):
        return 0.0
    g_r4 = fit_r4[3]
    w_r4 = fit_r4[2]
    g_flat = np.broadcast_to(np.concatenate([g_r4, g_r4])[None, None, :], (6, 3, 2 * nb)).reshape(-1)
    cw_flat = np.broadcast_to(cw[:, None, None], (6, 3, 2 * nb)).reshape(-1)
    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(cw_flat * np.sqrt(V_t))), 1e-30)

    # Fit `H_{S U {k+12}}` under exact frozen `g_r4`
    W_S_r2 = np.concatenate([W_S, W_r2], axis=1)
    _, w_r2_frz = _beta05_mm_weighted(V_t, W_S_r2 * g_flat[:, None], fl, cw_flat, max_iter=60, tol=1e-6)

    m_full = np.broadcast_to(m_w2[None, None, :], (6, 3, 2 * nb)).reshape(-1)
    Vt_m = V_t[m_full]
    cw_m = cw_flat[m_full]
    g_m = g_flat[m_full]
    z_reg = float(np.sum(cw_m * np.sqrt(Vt_m))) + 0.15 * z_glob

    W_S_r4 = np.concatenate([W_S, W_r4], axis=1)
    Vh_r4 = g_m * (W_S_r4[m_full] @ w_r4) + fl
    Vh_r2 = g_m * (W_S_r2[m_full] @ w_r2_frz) + fl
    sv_m = np.sqrt(Vt_m)
    s4 = np.sqrt(Vh_r4)
    s2 = np.sqrt(Vh_r2)
    l_r4 = float(np.sum(cw_m * (2.0 * ((sv_m - s4) ** 2) / s4)))
    l_r2 = float(np.sum(cw_m * (2.0 * ((sv_m - s2) ** 2) / s2)))
    return max(0.0, (l_r4 - l_r2) / max(z_reg, 1e-30))


# =============================================================================
# LEVEL-COUPLED VELOCITY CONE (`#110` #2 + `#112` Guardrail C + `#113` #3)
# =============================================================================
def _odd3_side_energy(r1_bands: np.ndarray, k: int, excl_1d: Optional[np.ndarray] = None) -> float:
    """Side energy (`ch=3`) on unmasked odd harmonics `h in {3, 5, 7, 9}` (`>= 196 Hz` for `k >= 36`, outside `165 Hz` EQ bell!)."""
    f0 = w2.midi_to_hz(k)
    m = np.zeros(w2.N_R1_BANDS, dtype=bool)
    for h in (3, 5, 7, 9):
        fh = h * f0
        if fh > 4800.0:
            break
        j = int(np.argmin(np.abs(w2.R1_CENTERS - fh)))
        if abs(w2.R1_CENTERS[j] - fh) <= max(3.5, 0.015 * fh):
            if excl_1d is None or not excl_1d[j]:
                m[j] = True
    if not np.any(m):
        return 0.0
    # Channel 3 = Side power, frames 0..2, harmonic half `0:286`
    return float(np.sum(r1_bands[3, :, : w2.N_R1_BANDS][:, m]))


def _build_mk80_cone_meta(cal: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Precompute per-key single-panel `pp`/`ff` MK-80 odd3 Side energies and column tags (`has_mk80_ff`)."""
    meta: Dict[int, Dict[str, Any]] = {}
    for k in w2.ALL_PITCHES:
        rows = cal["by_lbl"][(k,)]
        bases = cal["bases_k"][k]
        st_bases = [b for b in bases if cal["sf_enr"][rows[b]] >= 1e-10]
        # Sort stereo bases by odd3 Side energy: [0]=pp, [1]=ff
        es_list = sorted([( _odd3_side_energy(cal["views_enr"][rows[b]]["r1_bands"], k), b) for b in st_bases])
        e_pp, b_pp = es_list[0]
        e_ff, b_ff = es_list[-1]
        has_ff = np.array([b_ff in cal["cmap_k"][k][p] for p in range(10)], dtype=bool)
        meta[k] = {"e_pp": max(e_pp, 1e-30), "e_ff": max(e_ff, 1e-30), "b_pp": b_pp, "b_ff": b_ff, "has_ff": has_ff}
    return meta


def _level_coupled_w_upper(
    r1_bands: np.ndarray,
    k: int,
    cone_meta: Dict[int, Dict[str, Any]],
    col_indices: Optional[List[int]] = None,
    excl_1d: Optional[np.ndarray] = None,
    slack: float = 0.30,
) -> np.ndarray:
    """Compute per-column upper weight cap `w_upper` for key `k` blocking `-17 dB` scaled `ff` MK-80 from spoofing `pp`!

    When query `E_S_odd3(k)` sits near `pp`, caps `ff` MK-80 columns at `alpha_cap * (E_S_q / E_S_ff)` where
    `alpha_cap = clip(alpha + slack, 0.0, 1.0)^2`, allowing `ff` smoothly only when `E_S_q` rises toward `ff`!
    """
    m = cone_meta[k]
    e_pp, e_ff = m["e_pp"], m["e_ff"]
    cols = col_indices if col_indices is not None else list(range(10))
    w_up = np.full(len(cols), np.inf, dtype=np.float64)
    if e_ff <= 2.0 * e_pp:
        return w_up
    e_q = _odd3_side_energy(r1_bands, k, excl_1d=excl_1d)
    alpha = (math.log(max(e_q, 1e-30) / e_pp) / math.log(e_ff / e_pp))
    alpha = min(1.0, max(0.0, alpha))
    # Cap `ff` share strictly when `alpha < 0.55` (near `pp`, with `slack=0.30` protecting `+-4` vel & `+-3 dB`)
    if alpha + slack < 0.85:
        # Allowed power from `ff` columns <= `max(0.02, (alpha)^2) * e_q / e_ff`
        ff_share = max(0.015, (alpha ** 2) * 0.6) if alpha < 0.25 else min(1.0, ((alpha + slack) ** 2))
        cap_val = ff_share * (max(e_q, e_pp * 0.25) / e_ff)
        has_ff = m["has_ff"]
        for i, c_idx in enumerate(cols):
            if has_ff[c_idx]:
                w_up[i] = cap_val
    return w_up


# =============================================================================
# SAME-VELOCITY PITCH-SHIFTED NEIGHBOR SURROGATE (`#110` Surrogate #2 — ZERO CROSS-BANK!)
# =============================================================================
def _fast_r1_bands_only(seg84: np.ndarray) -> np.ndarray:
    """Fast `~1.5 ms` `r1_bands` `(6, 3, 572)` extractor (matches `worker_s02.extract_rcasa_views` bit-for-bit!)."""
    sus = seg84[w2.E_SUS_A : w2.E_SUS_B]
    r1_frames = np.zeros((6, 3, 2 * w2.N_R1_BANDS), dtype=np.float64)
    for fi, st_i in enumerate((0, 4440, 8880)):
        wl = sus[st_i : st_i + 24000, 0] * w2.BLK_24000
        wr = sus[st_i : st_i + 24000, 1] * w2.BLK_24000
        ZL = rfft(wl, workers=1)[:2401]
        ZR = rfft(wr, workers=1)[:2401]
        B = w2._bloch6(ZL, ZR) / w2.BLK_24000_E
        r1_frames[:, fi, : w2.N_R1_BANDS] = B @ w2.R1_MH.T
        r1_frames[:, fi, w2.N_R1_BANDS :] = B @ w2.R1_MB.T
    return r1_frames


def _pitch_shift_seg(seg84: np.ndarray, semitones: float) -> np.ndarray:
    """Exact Catmull-Rom cubic resample shifting every harmonic `h * f0` by `2^(semitones/12)` (`< 0.005 dB` @ 4.8 kHz)."""
    ratio = 2.0 ** (semitones / 12.0)
    n = len(seg84)
    idx = np.arange(n, dtype=np.float64) * ratio
    valid = idx <= (n - 3.0)
    out = np.zeros_like(seg84)
    iv = idx[valid]
    i0 = np.floor(iv).astype(np.int64)
    t = (iv - i0)[:, None]
    im1 = np.maximum(i0 - 1, 0)
    i1 = i0 + 1
    i2 = np.minimum(i0 + 2, n - 1)
    p0, p1, p2, p3 = seg84[im1], seg84[i0], seg84[i1], seg84[i2]
    # Catmull-Rom spline
    t2 = t * t
    t3 = t2 * t
    out[valid] = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )
    return out


# =============================================================================
# PROBE 2: `bg_masked_safe` (`#102` #3 + `#111` #1 SUB-110 HZ WING FIX!) + PEAK-ALIGNED DIOTICITY
# =============================================================================
def _peak_and_bg_masked_safe(
    P_1d: np.ndarray,
    fh: float,
    df: float,
    ivs_excl: List[Tuple[float, float]],
    hw_cap_semi: float = 0.38,
    max_cents: float = 28.0,
    min_hz: float = 2.0,
) -> Tuple[float, float, float, int]:
    """`#102` #3 + `#111` #1 fix: Exclude `ivs_excl` from left/right `bg` wings separately; for `fh < 110 Hz`,
    if a wing loses `>50%` bins (e.g. `k1=38/39` wiping out `k2=36`'s right wing), take `max(med_left, med_right)`
    so sub-`60 Hz` rolloff NEVER inflates `h1_bm` to `25–35 dB`!
    """
    hw = w2._tbcr_hw(fh, hw_cap_semi=hw_cap_semi, max_cents=max_cents, min_hz=min_hz)
    n_p = len(P_1d)
    lo = max(1, int(math.floor((fh - hw) / df)))
    hi = min(n_p - 2, int(math.ceil((fh + hw) / df)))
    if hi < lo:
        return 0.0, 1e-30, -100.0, max(1, lo)
    sub = P_1d[lo : hi + 1]
    k_rel = int(np.argmax(sub))
    pk = float(sub[k_rel])
    k_idx = lo + k_rel

    b1_lo = max(1, int(math.floor((fh - 24.0) / df)))
    b1_hi = max(b1_lo + 1, int(math.floor((fh - 7.0) / df)))
    b2_lo = min(n_p - 2, int(math.ceil((fh + 7.0) / df)))
    b2_hi = min(n_p - 1, max(b2_lo + 1, int(math.ceil((fh + 24.0) / df))))
    idx_l = np.arange(b1_lo, b1_hi)
    idx_r = np.arange(b2_lo, b2_hi)

    def _keep_mask(idx_arr: np.ndarray) -> np.ndarray:
        if len(idx_arr) == 0:
            return np.zeros(0, dtype=bool)
        fr = idx_arr * df
        kp = np.ones(len(idx_arr), dtype=bool)
        for elo, ehi in ivs_excl:
            kp &= ~((fr >= elo) & (fr <= ehi))
        return kp

    kl, kr = _keep_mask(idx_l), _keep_mask(idx_r)
    nl_tot, nr_tot = len(idx_l), len(idx_r)
    nl_k, nr_k = int(np.sum(kl)), int(np.sum(kr))
    vals_l = P_1d[idx_l[kl]] if nl_k >= 3 else P_1d[idx_l]
    vals_r = P_1d[idx_r[kr]] if nr_k >= 3 else P_1d[idx_r]
    med_l = float(np.median(vals_l)) if len(vals_l) > 0 else 1e-30
    med_r = float(np.median(vals_r)) if len(vals_r) > 0 else 1e-30

    if fh < 110.0:
        # Sub-110 Hz left wing enters acoustic sub-60 Hz rolloff; never let the quiet left wing outvote right-wing floor!
        bg = max(med_l, med_r, 1e-30)
    else:
        comb = np.concatenate([P_1d[idx_l[kl]], P_1d[idx_r[kr]]]) if (nl_k + nr_k) >= 6 else np.concatenate([P_1d[idx_l], P_1d[idx_r]])
        bg = max(float(np.median(comb)) if len(comb) > 0 else 1e-30, 1e-30)
    return pk, bg, 10.0 * math.log10(max(pk, 1e-30) / bg), k_idx


def _sym_bh4_tbcr_safe(views: Dict[str, Any], freq: float, ivs_excl: List[Tuple[float, float]], is_h1: bool = False) -> float:
    near_excl = any((lo - 8.0) <= freq <= (hi + 8.0) for lo, hi in ivs_excl)
    if is_h1:
        _, _, t_lg, _ = _peak_and_bg_masked_safe(views["pm_long_bh"], freq, w2.DF_FINE, ivs_excl, hw_cap_semi=0.28, max_cents=22.0, min_hz=1.0)
        if near_excl or freq < 110.0:
            return t_lg
        _, _, t_bh, _ = _peak_and_bg_masked_safe(views["pm_sus_bh"], freq, w2.DF_FINE, ivs_excl, hw_cap_semi=0.32, max_cents=24.0, min_hz=1.5)
        return max(t_bh, t_lg)
    _, _, t_lg, _ = _peak_and_bg_masked_safe(views["pm_long_bh"], freq, w2.DF_FINE, ivs_excl, hw_cap_semi=0.38)
    if near_excl:
        return t_lg
    _, _, t_bh, _ = _peak_and_bg_masked_safe(views["pm_sus_bh"], freq, w2.DF_FINE, ivs_excl, hw_cap_semi=0.38)
    return max(t_bh, t_lg)


def _unmasked_odd_comb_safe(views: Dict[str, Any], k2: int, ivs_excl: List[Tuple[float, float]]) -> Tuple[float, float, int]:
    f2 = w2.midi_to_hz(k2)
    h1_val = _sym_bh4_tbcr_safe(views, f2, ivs_excl, is_h1=True)
    vals = []
    for h in (1, 3, 5, 7, 9):
        fh = h * f2
        if fh > 4600.0:
            break
        if any(lo <= fh <= hi for lo, hi in ivs_excl):
            continue
        vals.append(h1_val if h == 1 else _sym_bh4_tbcr_safe(views, fh, ivs_excl, is_h1=False))
    return (float(np.median(vals)) if vals else -100.0), float(h1_val), len(vals)


def _per_key_rho_odd_aligned(views_q: Dict[str, Any], k_q: int, ivs_other: List[Tuple[float, float]]) -> float:
    """`#111` #3 + `#112` #3 fix: Peak-aligned `ps_long_bh[k_idx_pm +- 1]` + `np.median(rhos)` (zero independent argmax!)."""
    PM, PS = views_q["pm_long_bh"], views_q["ps_long_bh"]
    n_p = len(PM)
    f0 = w2.midi_to_hz(k_q)
    rhos = []
    for h in (1, 3, 5, 7, 9):
        fh = h * f0
        if fh > 4600.0:
            break
        if any((lo - 4.0) <= fh <= (hi + 4.0) for lo, hi in ivs_other):
            continue
        pm_pk, _, tb, k_idx = _peak_and_bg_masked_safe(PM, fh, w2.DF_FINE, ivs_other, hw_cap_semi=0.32)
        if tb < 12.0:
            continue
        a = max(1, k_idx - 1)
        b = min(n_p - 1, k_idx + 1)
        ps_pk = float(np.max(PS[a : b + 1]))
        rhos.append(ps_pk / max(pm_pk, 1e-30))
    return float(np.median(rhos)) if rhos else 1.0


def _step2a_m1_delta(
    V_3d: np.ndarray,
    fl: float,
    W_S: np.ndarray,
    W_k2: np.ndarray,
    bmask_S: np.ndarray,
    bmask_k2: np.ndarray,
    W_lo: List[np.ndarray],
    fit_S_pre: Tuple[float, float, np.ndarray, np.ndarray, np.ndarray],
    extra_excl_mask: Optional[np.ndarray] = None,
    mu: float = 0.20,
) -> Tuple[float, float, float]:
    """`M1_cos6` Step-2A delta: `(dJ_glob, db_frozen_foc, dJ_bwd)` with frozen-`gall` focused bands (zero `gS!=gall` distortion!)."""
    nb = w2.N_R1_BANDS
    V_t = V_3d.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    dJ_glob, fit_all = eval_m1_h2_and_frozen_w2(V_3d, fl, W_S, W_k2, mu=mu, fit_S_pre=fit_S_pre)
    J_all, _, wall, gall, _ = fit_all

    foc_1d = bmask_k2 & (~bmask_S)
    if extra_excl_mask is not None:
        foc_1d = foc_1d & (~extra_excl_mask)
    if np.any(foc_1d):
        g_flat = np.broadcast_to(np.concatenate([gall, gall])[None, None, :], (6, 3, 2 * nb)).reshape(-1)
        m_full = np.broadcast_to(foc_1d[None, None, :], (6, 3, 2 * nb)).reshape(-1)
        Vt_m = V_t[m_full]
        z_reg = float(np.sum(np.sqrt(Vt_m))) + 0.15 * z_glob
        g_m = g_flat[m_full]
        W_all = np.concatenate([W_S, W_k2], axis=1)
        l_S = w2._beta_loss_raw_sum(Vt_m, g_m * (W_S[m_full] @ fit_S_pre[2]) + fl)
        l_a = w2._beta_loss_raw_sum(Vt_m, g_m * (W_all[m_full] @ wall) + fl)
        db_foc = max(0.0, (l_S - l_a) / max(z_reg, 1e-30))
    else:
        db_foc = 0.0

    dJ_bwd = float("inf")
    for W_drop in W_lo:
        W_alt = np.concatenate([W_drop, W_k2], axis=1) if W_drop.shape[1] > 0 else W_k2
        J_alt, _, _, _, _ = _fit_m1_cos6(V_3d, W_alt, fl, mu=mu)
        dJ_bwd = min(dJ_bwd, max(0.0, J_alt - J_all))
    if not math.isfinite(dJ_bwd):
        dJ_bwd = dJ_glob
    return dJ_glob, db_foc, dJ_bwd


# =============================================================================
# SYNTHETIC UNIT VERIFICATION (`--selftest`, ZERO DATA!)
# =============================================================================
def run_selftest() -> Dict[str, Any]:
    t = np.arange(84000, dtype=np.float64) / float(w2.SR)
    f40 = w2.midi_to_hz(40)
    f52 = w2.midi_to_hz(52)
    f64 = w2.midi_to_hz(64)

    mk40 = np.stack([sum((8000.0 / h) * np.sin(2 * np.pi * h * f40 * t) for h in range(1, 13)),
                     sum((8000.0 / h) * np.sin(2 * np.pi * h * f40 * t + 0.9) for h in range(1, 13))], axis=-1)
    cl52 = np.tile(sum((5000.0 / m) * np.sin(2 * np.pi * m * f52 * t + 0.2) for m in range(1, 7))[:, None], (1, 2))
    cl64 = np.tile(sum((5000.0 / m) * np.sin(2 * np.pi * m * f64 * t + 0.4) for m in range(1, 4))[:, None], (1, 2))

    v40 = _fast_r1_bands_only(mk40)
    v52 = _fast_r1_bands_only(cl52)
    v64 = _fast_r1_bands_only(cl64)
    v_40_52 = _fast_r1_bands_only(mk40 + cl52)
    v_40_64 = _fast_r1_bands_only(mk40 + cl64)
    v_half = _fast_r1_bands_only(0.5 * (mk40 + cl52))

    W40, W52, W64 = v40.reshape(-1, 1), v52.reshape(-1, 1), v64.reshape(-1, 1)
    fl_a = max(float(np.mean(v_40_52[2])) * 1e-4, 1e-12)
    fl_h = max(float(np.mean(v_half[2])) * 1e-4, 1e-12)
    fl_b = max(float(np.mean(v_40_64[2])) * 1e-4, 1e-12)

    # 1. Scale invariance of A1 & A2
    j_a1_f = _fit_m1_cos6(v_40_52, W40, fl_a, cw=CW_UNIFORM)[0]
    j_a1_h = _fit_m1_cos6(v_half, W40, fl_h, cw=CW_UNIFORM)[0]
    j_a2_f = _fit_m1_cos6(v_40_52, W40, fl_a, cw=CW_STEREO4)[0]
    j_a2_h = _fit_m1_cos6(v_half, W40, fl_h, cw=CW_STEREO4)[0]
    assert abs(j_a1_f - j_a1_h) < 1e-5 and abs(j_a2_f - j_a2_h) < 1e-5

    # 2. Frozen-g `{2,6,10}` witness cleanly separates 40+52 (`>> 0`) from 40+64 (`≈ 0`)!
    _, fit_r4_on_52 = eval_m1_h2_and_frozen_w2(v_40_52, fl_a, W40, W64)
    w2_on_40_52 = eval_frozen_w2_witness(v_40_52, fl_a, W40, W52, W64, fit_r4_on_52, 40)
    _, fit_r4_on_64 = eval_m1_h2_and_frozen_w2(v_40_64, fl_b, W40, W64)
    w2_on_40_64 = eval_frozen_w2_witness(v_40_64, fl_b, W40, W52, W64, fit_r4_on_64, 40)
    assert w2_on_40_52 > 0.10 and w2_on_40_64 < 0.005, f"Frozen w2 failed: {w2_on_40_52}, {w2_on_40_64}"
    # Verify exact parity of weighted beta=0.5 divergence with `worker_s02._beta_loss_raw_sum`
    vt_chk = v_40_52.reshape(-1) + fl_a
    vh_chk = (W40 @ np.array([1.0])) + fl_a
    l_w2_ref = w2._beta_loss_raw_sum(vt_chk, vh_chk)
    l_ours = float(np.sum(2.0 * ((np.sqrt(vt_chk) - np.sqrt(vh_chk)) ** 2) / np.sqrt(vh_chk)))
    assert abs(l_w2_ref - l_ours) / max(l_w2_ref, 1e-12) < 1e-12, f"Beta05 parity failed: {l_w2_ref} vs {l_ours}"

    # 3. Sub-110 Hz wing fix: strong 77.78 Hz (k=39) masked right next to 65.41 Hz (k=36) on tilted noise floor
    rng = np.random.default_rng(2026121604)
    freqs = np.arange(3000, dtype=np.float64) * w2.DF_FINE
    # Realistic 1/f^2 low-end rolloff floor + loud tone at 77.78 Hz (k=39)
    P_syn = 1.0 + 50.0 / (1.0 + ((freqs - 77.78) / 1.5) ** 2) + 0.02 * (freqs / 65.4) ** 2 + 0.05 * rng.random(len(freqs))
    P_syn[freqs < 60.0] *= 0.02  # sharp sub-60 Hz rolloff!
    _, _, tb_safe, _ = _peak_and_bg_masked_safe(P_syn, 65.41, w2.DF_FINE, [(74.0, 81.5)])
    assert tb_safe < 6.0, f"Sub-110 Hz wing fix failed: tb_safe={tb_safe}"

    # 4. Pitch-shift accuracy: shift 41 (F2) down -1 semitone -> matches 40 (E2) fundamental!
    f41 = w2.midi_to_hz(41)
    s41 = np.tile(np.sin(2 * np.pi * f41 * t)[:, None], (1, 2))
    s41_dn = _pitch_shift_seg(s41, -1.0)
    Z = np.abs(rfft(s41_dn[12000:60000, 0]))
    f_pk = float(np.argmax(Z[10:500]) + 10) * (w2.SR / 48000.0)
    assert abs(f_pk - f40) < 1.2, f"Pitch shift failed: {f_pk} vs {f40}"

    return {
        "status": "SELFTEST_PASS",
        "half_gain_diff_A1": float(abs(j_a1_f - j_a1_h)),
        "half_gain_diff_A2": float(abs(j_a2_f - j_a2_h)),
        "frozen_w2_on_40_52": round(w2_on_40_52, 4),
        "frozen_w2_on_40_64": round(w2_on_40_64, 5),
        "sub110_masked_tb_db": round(tb_safe, 2),
        "pitch_shift_err_hz": round(abs(f_pk - f40), 3),
    }


# =============================================================================
# FULL ZERO-QUERY `S03` STAGE 0b ABLATION (`enrollment` ONLY, 0 BLIND QUERIES!)
# =============================================================================
def run_stage0b() -> None:
    sys.path.insert(0, str(HANDOFF))
    import custodian

    t0 = time.perf_counter()
    st_res = run_selftest()
    stores: Dict[str, Dict[str, Any]] = {}
    panel_cal_out: Dict[str, Any] = {}

    oct_pairs = [(36, 48), (40, 52), (42, 54), (52, 64)]

    # -------------------------------------------------------------------------
    # STEP 1: Load both panels (`enrollment` ONLY!) & run 100% single-panel calibrations!
    # -------------------------------------------------------------------------
    for panel in ("old", "new"):
        tp = time.perf_counter()
        segs, labels, fulls_e2_f2 = [], [], {}
        for idx, (full, lbl) in enumerate(custodian.stream(ROOT / "AB-Lab", panel, "enrollment")):
            seg = np.array(full[498000:582000], dtype=np.float64, copy=True)
            seg.flags.writeable = False
            segs.append(seg)
            row = [0.0] * w2.N_KEYS
            for k in lbl:
                row[int(k) - w2.MIDI_LO] = 1.0
            labels.append(row)
            if tuple(sorted(int(x) for x in lbl)) in ((40,), (41,)):
                fulls_e2_f2[idx] = np.array(full[6000:-6000], dtype=np.float64, copy=True)
            del full
        book = np.asarray(labels, dtype=np.float64)
        cal = w2.calibrate_cell_d(lambda i: segs[i], book)
        by_lbl = cal["by_lbl"]
        cone_meta = _build_mk80_cone_meta(cal)
        all_pairs = sorted([lbl for lbl in by_lbl if len(lbl) == 2])
        disjoint_pairs = [p for p in all_pairs if (p[1] - p[0]) not in (12, 19, 24, 28, 31, 36)]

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
                eq_seg = np.array(custodian.material(fulls_e2_f2[idx], True)[498000:582000], dtype=np.float64, copy=True)
                eq_rows.append({"k": k_eq, "pos": pos, "idx": idx, "st": st, "seg": eq_seg, "views": w2.extract_rcasa_views(eq_seg)[0]})
        del fulls_e2_f2
        gc.collect()

        # Classify the `4` atomic bases per key into `(is_stereo, is_ff)` for same-velocity neighbor surrogate (`#110` S2)
        base_role_idx: Dict[Tuple[int, bool, bool], Tuple[int, int]] = {}
        for k in w2.ALL_PITCHES:
            rows = by_lbl[(k,)]
            for is_st in (False, True):
                bs = [b for b in cal["bases_k"][k] if (cal["sf_enr"][rows[b]] >= 1e-10) == is_st]
                bs.sort(key=lambda b: w2._rms_and_side_frac(segs[rows[b]])[0])
                base_role_idx[(k, is_st, False)] = (bs[0], rows[bs[0]])
                base_role_idx[(k, is_st, True)] = (bs[-1], rows[bs[-1]])

        # Precompute pitch-shifted neighbor `r1_bands` vectors (`k-1 -> +1`, `k+1 -> -1`) for `k=36..72`
        nbr_r1: Dict[Tuple[int, bool, bool], np.ndarray] = {}
        for k in range(36, 73):
            for is_st in (False, True):
                for is_ff in (False, True):
                    cols_sh = []
                    if k - 1 >= w2.MIDI_LO:
                        _, idx_n = base_role_idx[(k - 1, is_st, is_ff)]
                        cols_sh.append(_fast_r1_bands_only(_pitch_shift_seg(segs[idx_n], +1.0)).reshape(-1))
                    if k + 1 <= w2.MIDI_HI:
                        _, idx_n = base_role_idx[(k + 1, is_st, is_ff)]
                        cols_sh.append(_fast_r1_bands_only(_pitch_shift_seg(segs[idx_n], -1.0)).reshape(-1))
                    nbr_r1[(k, is_st, is_ff)] = np.column_stack(cols_sh)  # (10296, 1 or 2)

        # ---------------------------------------------------------------------
        # BLOCK A: Single-Panel Leak-Free Calibrations for A1 (Free), A2 (Stereo4), A3 (LevelCoupled)
        # ---------------------------------------------------------------------
        ab_specs = [
            ("A1_FreeCone_M1", CW_UNIFORM, False),
            ("A2_StereoUpweight_M1", CW_STEREO4, False),
            ("A3_LevelCoupled_M1", CW_UNIFORM, True),
        ]
        p1_cals: Dict[str, Dict[str, Any]] = {}
        for aname, cw_v, use_lc in ab_specs:
            s1_r2, s1_r4, s1_w2 = [], [], []
            s2_r2, s2_r4, s2_w2 = [], [], []
            loao_r2, loao_r4 = [], []
            for k in range(36, 73):
                rows = by_lbl[(k,)]
                b_cols = sorted(cal["bases_k"][k])
                W_bases = cal["W_r1"][k][:, b_cols]

                # Surrogate 1: `4` cross-linked stacks fitted by `4` atomic bases `W_bases` (`pp+ff` intact!)
                for pos, idx in enumerate(rows):
                    if _row_st(k, pos) != "cross_linked":
                        continue
                    v3 = cal["views_enr"][idx]["r1_bands"]
                    fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                    wup = _level_coupled_w_upper(v3, k, cone_meta, col_indices=b_cols) if use_lc else None
                    fit_s = _fit_m1_cos6(v3, W_bases, fl, cw=cw_v, w_upper=wup)
                    d2, _ = eval_m1_h2_and_frozen_w2(v3, fl, W_bases, cal["W_r1"][k + 12], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                    s1_r2.append(d2)
                    if k + 24 <= w2.MIDI_HI:
                        d4, fit_r4 = eval_m1_h2_and_frozen_w2(v3, fl, W_bases, cal["W_r1"][k + 24], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                        s1_r4.append(d4)
                        s1_w2.append(eval_frozen_w2_witness(v3, fl, W_bases, cal["W_r1"][k + 12], cal["W_r1"][k + 24], fit_r4, k, cw=cw_v))

                # Surrogate 2: Same-velocity pitch-shifted neighbor `k+-1 -> k` (each atomic base replaced by neighbor!)
                for is_st in (False, True):
                    for is_ff in (False, True):
                        b_pos, idx = base_role_idx[(k, is_st, is_ff)]
                        other_b = [b for b in b_cols if b != b_pos]
                        W_sub = np.concatenate([cal["W_r1"][k][:, other_b], nbr_r1[(k, is_st, is_ff)]], axis=1)
                        v3 = cal["views_enr"][idx]["r1_bands"]
                        fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                        wup = None
                        if use_lc:
                            u_oth = _level_coupled_w_upper(v3, k, cone_meta, col_indices=other_b)
                            u_nbr = np.full(nbr_r1[(k, is_st, is_ff)].shape[1], _level_coupled_w_upper(v3, k, cone_meta, col_indices=[b_pos])[0])
                            wup = np.concatenate([u_oth, u_nbr])
                        fit_s = _fit_m1_cos6(v3, W_sub, fl, cw=cw_v, w_upper=wup)
                        d2, _ = eval_m1_h2_and_frozen_w2(v3, fl, W_sub, cal["W_r1"][k + 12], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                        s2_r2.append(d2)
                        if k + 24 <= w2.MIDI_HI:
                            d4, fit_r4 = eval_m1_h2_and_frozen_w2(v3, fl, W_sub, cal["W_r1"][k + 24], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                            s2_r4.append(d4)
                            s2_w2.append(eval_frozen_w2_witness(v3, fl, W_sub, cal["W_r1"][k + 12], cal["W_r1"][k + 24], fit_r4, k, cw=cw_v))

                # Also collect LOAO `p95` for reference (`A1` & `A2` only to keep fast; `A3` uses S1/S2 directly)
                if not use_lc:
                    for pos, idx in enumerate(rows):
                        if _row_st(k, pos) not in ("base_mono", "base_stereo", "cross_linked"):
                            continue
                        v3 = cal["views_enr"][idx]["r1_bands"]
                        fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                        W1_c = cal["W_r1"][k][:, _keep_disj(k, cal["cmap_k"][k][pos])]
                        fit_s = _fit_m1_cos6(v3, W1_c, fl, cw=cw_v)
                        loao_r2.append(eval_m1_h2_and_frozen_w2(v3, fl, W1_c, cal["W_r1"][k + 12], cw=cw_v, fit_S_pre=fit_s)[0])
                        if k + 24 <= w2.MIDI_HI:
                            loao_r4.append(eval_m1_h2_and_frozen_w2(v3, fl, W1_c, cal["W_r1"][k + 24], cw=cw_v, fit_S_pre=fit_s)[0])

            # Calibrate `w2_frozen` ceiling on `40_64`? NO — strictly single-note `S1 U S2` ceiling!
            c_s1 = {"r2": max(0.05, max(s1_r2) * 1.25), "r4": max(0.05, max(s1_r4) * 1.25), "w2": max(0.05, max(s1_w2) * 1.25)}
            c_s2 = {"r2": max(0.05, max(s2_r2) * 1.25), "r4": max(0.05, max(s2_r4) * 1.25), "w2": max(0.05, max(s2_w2) * 1.25)}
            c_s12 = {"r2": max(c_s1["r2"], c_s2["r2"]), "r4": max(c_s1["r4"], c_s2["r4"]), "w2": max(c_s1["w2"], c_s2["w2"])}
            c_p95 = {
                "r2": max(0.05, float(np.percentile(loao_r2, 95)) * 1.50) if loao_r2 else c_s12["r2"],
                "r4": max(0.05, float(np.percentile(loao_r4, 95)) * 1.50) if loao_r4 else c_s12["r4"],
                "w2": c_s12["w2"],
            }
            p1_cals[aname] = {
                "Cal_S1_linked": {k_n: round(v_n, 4) for k_n, v_n in c_s1.items()},
                "Cal_S2_neighbor": {k_n: round(v_n, 4) for k_n, v_n in c_s2.items()},
                "Cal_S12_union": {k_n: round(v_n, 4) for k_n, v_n in c_s12.items()},
                "Cal_LOAO_p95x150": {k_n: round(v_n, 4) for k_n, v_n in c_p95.items()},
                "_raw_s12": c_s12, "_raw_p95": c_p95,
            }

        # ---------------------------------------------------------------------
        # BLOCK B: Probe 2 Clean 1-Factor Factorial Calibrations (`P2a_14_15`, `P2a_12_14`, `P2b_M1cos6`, `P2c_full`)
        # ---------------------------------------------------------------------
        p2_neg_a14, p2_neg_a12, p2_neg_b_foc, p2_neg_b_glob, p2_neg_c_par = [], [], [], [], []
        for k1 in w2.ALL_PITCHES:
            for pos, idx in enumerate(by_lbl[(k1,)]):
                if _row_st(k1, pos) not in ("base_mono", "base_stereo", "cross_linked"):
                    continue
                v = cal["views_enr"][idx]
                v3 = v["r1_bands"]
                fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                tv = v3.reshape(-1)
                W1_c = cal["W_r1"][k1][:, _keep_disj(k1, cal["cmap_k"][k1][pos])]
                excl = {k1} | cal["coll_upper"][k1]
                l1_m0, fit_m1 = None, None
                cands_12 = []
                for k2 in w2.ALL_PITCHES:
                    if k2 in excl:
                        continue
                    tbu, h1u, nu = _unmasked_odd_comb_safe(v, k2, cal["ivs_full"][k1])
                    if nu >= 2 and h1u >= 12.0 and tbu >= 14.0:
                        if l1_m0 is None:
                            l1_m0 = w2._fit_beta05_mm(tv + fl, W1_c, fl, max_iter=100, tol=1e-6)
                        dg_f, db_f, _ = w2.bounded_global_add_delta(
                            tv, fl, W1_c, cal["W_r1"][k2], cal["bmask_full"][k1], cal["bmask_full"][k2],
                            cal["shape_r1"], [np.zeros((tv.size, 0))], lS_pre=l1_m0
                        )
                        p2_neg_a12.append(db_f)
                        if h1u >= 14.0 and tbu >= 15.0:
                            p2_neg_a14.append(db_f)
                        if fit_m1 is None:
                            fit_m1 = _fit_m1_cos6(v3, W1_c, fl)
                        dg_m1, db_m1, _ = _step2a_m1_delta(
                            v3, fl, W1_c, cal["W_r1"][k2], cal["bmask_full"][k1], cal["bmask_full"][k2],
                            [np.zeros((tv.size, 0))], fit_m1
                        )
                        p2_neg_b_foc.append(db_m1)
                        p2_neg_b_glob.append(dg_m1)
                        cands_12.append((dg_m1, k2))
                # Director Entry 020 symmetric calibration of exclusive sub-harmonic parent (`#112` #3b!)
                if cands_12:
                    cands_12.sort(reverse=True)
                    seen_p = {x[1] for x in cands_12}
                    for _, kc in cands_12[:2]:
                        ivs_ex = cal["ivs_full"][k1] + cal["ivs_full"][kc]
                        for delta in (12, 19, 24, 28, 31):
                            kp = kc - delta
                            if kp < w2.MIDI_LO or kp in excl or kp in seen_p:
                                continue
                            tbp, h1p, nup = _unmasked_odd_comb_safe(v, kp, ivs_ex)
                            min_nu = 3 if kp <= 60 else 2
                            if nup >= min_nu and h1p >= 10.0 and tbp >= 12.0:
                                seen_p.add(kp)
                                _, db_p, _ = _step2a_m1_delta(
                                    v3, fl, W1_c, cal["W_r1"][kp], cal["bmask_full"][k1], cal["bmask_full"][kp],
                                    [np.zeros((tv.size, 0))], fit_m1, extra_excl_mask=cal["bmask_full"][kc]
                                )
                                p2_neg_c_par.append(db_p)

        tau_p2 = {
            "P2a_14_15": max(0.35, max([0.0] + p2_neg_a14) * 1.25),
            "P2a_12_14": max(0.35, max([0.0] + p2_neg_a12) * 1.25),
            "P2b_M1_foc": max(0.25, max([0.0] + p2_neg_b_foc) * 1.25),
            "P2b_M1_glob": max(0.08, max([0.0] + p2_neg_b_glob) * 1.25),
            "P2c_par_foc": max(0.25, max([0.0] + p2_neg_b_foc + p2_neg_c_par) * 1.25),
        }

        # Per-key dioticity (`#111` #3 peak-aligned + median) within panel
        rho_mono, rho_bs, rho_cl = [], [], []
        for k in range(36, 73):
            for pos, idx in enumerate(by_lbl[(k,)]):
                st = _row_st(k, pos)
                if st not in ("base_mono", "base_stereo", "cross_linked"):
                    continue
                rv = _per_key_rho_odd_aligned(cal["views_enr"][idx], k, [])
                if st == "base_mono":
                    rho_mono.append(rv)
                elif st == "base_stereo":
                    rho_bs.append(rv)
                else:
                    rho_cl.append(rv)
        diot_trio_rhos = []
        for k_lo, k_hi, k_st in ((40, 52, 55), (42, 54, 55)):
            b_lo = [idx for pos, idx in enumerate(by_lbl[(k_lo,)]) if _row_st(k_lo, pos) == "base_mono"][:2]
            b_hi = [idx for pos, idx in enumerate(by_lbl[(k_hi,)]) if _row_st(k_hi, pos) == "base_mono"][:2]
            b_st = [idx for pos, idx in enumerate(by_lbl[(k_st,)]) if _row_st(k_st, pos) == "base_stereo"][:2]
            for ia in b_lo:
                for ib in b_hi:
                    for ic in b_st:
                        vq_t, _ = w2.extract_rcasa_views(segs[ia] + segs[ib] + segs[ic], check_inv=False)
                        diot_trio_rhos.append(_per_key_rho_odd_aligned(vq_t, k_lo, cal["ivs_full"][k_st]))

        panel_cal_out[panel] = {
            "cal_elapsed_s": round(time.perf_counter() - tp, 2),
            "probe1_single_panel_cals": {an: {k_n: v_n for k_n, v_n in d.items() if not k_n.startswith("_")} for an, d in p1_cals.items()},
            "probe2_single_panel_taus": {k_n: round(v_n, 5) for k_n, v_n in tau_p2.items()},
            "probe2_n_neg_eval": {"a14": len(p2_neg_a14), "a12": len(p2_neg_a12), "b": len(p2_neg_b_foc), "c_par": len(p2_neg_c_par)},
            "per_key_dioticity_aligned_median": {
                "max_mono_rho": round(max(rho_mono), 6),
                "max_clav_trio_rho": round(max(diot_trio_rhos), 6),
                "min_base_stereo_rho": round(min(rho_bs), 6),
                "min_cross_linked_rho": round(min(rho_cl), 6),
                "safe_margin_ratio": round(max(diot_trio_rhos) / max(min(min(rho_bs), min(rho_cl)), 1e-12), 4),
            },
        }
        stores[panel] = {
            "segs": segs, "cal": cal, "eq_rows": eq_rows, "cone_meta": cone_meta,
            "p1_cals": p1_cals, "tau_p2": tau_p2, "disjoint_pairs": disjoint_pairs,
            "all_pairs": all_pairs, "base_role_idx": base_role_idx,
        }
        del nbr_r1
        gc.collect()

    # -------------------------------------------------------------------------
    # STEP 2: READ-ONLY TRUE CROSS-BANK EVALUATION (`old_on_new` & `new_on_old`) FOR BLOCKS A, B, AND C!
    # -------------------------------------------------------------------------
    xb_out: Dict[str, Any] = {}
    for sn, dn in (("old", "new"), ("new", "old")):
        tx = time.perf_counter()
        scal, dcal = stores[sn]["cal"], stores[dn]["cal"]
        dsegs, deq = stores[dn]["segs"], stores[dn]["eq_rows"]
        scone = stores[sn]["cone_meta"]
        sp1 = stores[sn]["p1_cals"]
        stau_p2 = stores[sn]["tau_p2"]
        disjoint_pairs = stores[dn]["disjoint_pairs"]
        all_pairs = stores[dn]["all_pairs"]

        def _dst_st(k: int, pos: int) -> str:
            cset = dcal["cmap_k"][k][pos]
            if len(cset) == 1:
                return "base_stereo" if dcal["sf_enr"][dcal["by_lbl"][(k,)][pos]] >= 1e-10 else "base_mono"
            bl = sorted(cset)
            s0 = dcal["sf_enr"][dcal["by_lbl"][(k,)][bl[0]]] >= 1e-10
            s1 = dcal["sf_enr"][dcal["by_lbl"][(k,)][bl[1]]] >= 1e-10
            return "cross_linked" if s0 != s1 else ("same_inst_stereo_sum" if s0 else "same_inst_mono_sum")

        # --- BLOCK A READ-ONLY TRUE CROSS-BANK (`A1_FreeCone_M1`, `A2_StereoUpweight_M1`, `A3_LevelCoupled_M1`) ---
        block_a_xb: Dict[str, Any] = {}
        for aname, cw_v, use_lc in (
            ("A1_FreeCone_M1", CW_UNIFORM, False),
            ("A2_StereoUpweight_M1", CW_STEREO4, False),
            ("A3_LevelCoupled_M1", CW_UNIFORM, True),
        ):
            th_s12 = sp1[aname]["_raw_s12"]
            th_p95 = sp1[aname]["_raw_p95"]

            # 1. `296` r2 & `200` r4 TRUE cross-bank singles (full `W_src`!)
            xb_r2_vals, xb_r4_vals, xb_cl_r2_vals = [], [], []
            for k in range(36, 73):
                for pos, idx in enumerate(dcal["by_lbl"][(k,)]):
                    st = _dst_st(k, pos)
                    if st not in ("base_mono", "base_stereo", "cross_linked"):
                        continue
                    v3 = dcal["views_enr"][idx]["r1_bands"]
                    fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                    wup = _level_coupled_w_upper(v3, k, scone) if use_lc else None
                    fit_s = _fit_m1_cos6(v3, scal["W_r1"][k], fl, cw=cw_v, w_upper=wup)
                    d2, _ = eval_m1_h2_and_frozen_w2(v3, fl, scal["W_r1"][k], scal["W_r1"][k + 12], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                    xb_r2_vals.append(d2)
                    if st == "cross_linked":
                        xb_cl_r2_vals.append(d2)
                    if k + 24 <= w2.MIDI_HI:
                        d4, _ = eval_m1_h2_and_frozen_w2(v3, fl, scal["W_r1"][k], scal["W_r1"][k + 24], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                        xb_r4_vals.append(d4)

            # 2. Unconfounded `16` real EQ'd E2/F2 singles (full `W_src`!)
            eq_r2_vals, eq_r4_vals = [], []
            for er in deq:
                k_eq = er["k"]
                v3 = er["views"]["r1_bands"]
                fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                wup = _level_coupled_w_upper(v3, k_eq, scone) if use_lc else None
                fit_s = _fit_m1_cos6(v3, scal["W_r1"][k_eq], fl, cw=cw_v, w_upper=wup)
                eq_r2_vals.append(eval_m1_h2_and_frozen_w2(v3, fl, scal["W_r1"][k_eq], scal["W_r1"][k_eq + 12], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)[0])
                eq_r4_vals.append(eval_m1_h2_and_frozen_w2(v3, fl, scal["W_r1"][k_eq], scal["W_r1"][k_eq + 24], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)[0])

            # 3. Precompute raw scores ONCE for `64` octaves, `16` `40_64`, and `96` trio-leaks (then score cleanly under BOTH `Cal_S12_union` & `Cal_LOAO_p95x150`!)
            oct_raw = []
            for k_lo, k_hi in oct_pairs:
                for idx in dcal["by_lbl"][(k_lo, k_hi)]:
                    b_lo, b_hi = w2._match_pair_bases(dsegs[idx], dcal["by_lbl"][(k_lo,)], dcal["bases_k"][k_lo], dcal["by_lbl"][(k_hi,)], dcal["bases_k"][k_hi], lambda i: dsegs[i])
                    st = f"{'MK80' if dcal['sf_enr'][dcal['by_lbl'][(k_lo,)][b_lo]] >= 1e-10 else 'Clav'}+{'MK80' if dcal['sf_enr'][dcal['by_lbl'][(k_hi,)][b_hi]] >= 1e-10 else 'Clav'}"
                    v3 = dcal["views_enr"][idx]["r1_bands"]
                    fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                    wup = _level_coupled_w_upper(v3, k_lo, scone) if use_lc else None
                    fit_s = _fit_m1_cos6(v3, scal["W_r1"][k_lo], fl, cw=cw_v, w_upper=wup)
                    d2, _ = eval_m1_h2_and_frozen_w2(v3, fl, scal["W_r1"][k_lo], scal["W_r1"][k_hi], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                    d4, w2_frz = -1.0, 1e9
                    if k_lo + 24 <= w2.MIDI_HI:
                        d4, fit_r4 = eval_m1_h2_and_frozen_w2(v3, fl, scal["W_r1"][k_lo], scal["W_r1"][k_lo + 24], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                        w2_frz = eval_frozen_w2_witness(v3, fl, scal["W_r1"][k_lo], scal["W_r1"][k_hi], scal["W_r1"][k_lo + 24], fit_r4, k_lo, cw=cw_v)
                    oct_raw.append((st, d2, d4, w2_frz))

            w40_raw = []
            for idx in dcal["by_lbl"][(40, 64)]:
                b_lo, b_hi = w2._match_pair_bases(dsegs[idx], dcal["by_lbl"][(40,)], dcal["bases_k"][40], dcal["by_lbl"][(64,)], dcal["bases_k"][64], lambda i: dsegs[i])
                st = f"{'MK80' if dcal['sf_enr'][dcal['by_lbl'][(40,)][b_lo]] >= 1e-10 else 'Clav'}+{'MK80' if dcal['sf_enr'][dcal['by_lbl'][(64,)][b_hi]] >= 1e-10 else 'Clav'}"
                v3 = dcal["views_enr"][idx]["r1_bands"]
                fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                wup = _level_coupled_w_upper(v3, 40, scone) if use_lc else None
                fit_s = _fit_m1_cos6(v3, scal["W_r1"][40], fl, cw=cw_v, w_upper=wup)
                d4, fit_r4 = eval_m1_h2_and_frozen_w2(v3, fl, scal["W_r1"][40], scal["W_r1"][64], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                d2, _ = eval_m1_h2_and_frozen_w2(v3, fl, scal["W_r1"][40], scal["W_r1"][52], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                w2_frz = eval_frozen_w2_witness(v3, fl, scal["W_r1"][40], scal["W_r1"][52], scal["W_r1"][64], fit_r4, 40, cw=cw_v)
                w40_raw.append((st, d2, d4, w2_frz))

            tl_raw = []
            for k_lo, k_hi in disjoint_pairs:
                for idx in dcal["by_lbl"][(k_lo, k_hi)]:
                    v3 = dcal["views_enr"][idx]["r1_bands"]
                    fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
                    Wp = np.concatenate([scal["W_r1"][k_lo], scal["W_r1"][k_hi]], axis=1)
                    wup_p = None
                    if use_lc:
                        wup_p = np.concatenate([
                            _level_coupled_w_upper(v3, k_lo, scone, excl_1d=scal["bmask_full"][k_hi]),
                            _level_coupled_w_upper(v3, k_hi, scone, excl_1d=scal["bmask_full"][k_lo]),
                        ])
                    fit_p = _fit_m1_cos6(v3, Wp, fl, cw=cw_v, w_upper=wup_p)
                    for kt in (k_lo, k_hi):
                        if kt + 12 > w2.MIDI_HI:
                            continue
                        d2t, _ = eval_m1_h2_and_frozen_w2(v3, fl, Wp, scal["W_r1"][kt + 12], cw=cw_v, fit_S_pre=fit_p, w_upper_S=wup_p)
                        tl_raw.append(d2t)

            def _score_octaves(taus_use: Dict[str, float]) -> Dict[str, Any]:
                by_st = {s: [0, 0] for s in ("Clav+Clav", "Clav+MK80", "MK80+Clav", "MK80+MK80")}
                r4_hij = 0
                for st, d2, d4, w2_frz in oct_raw:
                    by_st[st][1] += 1
                    hit_r2 = d2 > taus_use["r2"]
                    if d4 > taus_use["r4"] and d4 > d2 and w2_frz <= taus_use["w2"]:
                        r4_hij += 1
                        hit_r2 = False
                    if hit_r2:
                        by_st[st][0] += 1
                w40 = {s: [0, 0] for s in ("Clav+Clav", "Clav+MK80", "MK80+Clav", "MK80+MK80")}
                ph52 = 0
                for st, d2, d4, w2_frz in w40_raw:
                    w40[st][1] += 1
                    if d4 > taus_use["r4"] and (d4 >= d2 or w2_frz <= taus_use["w2"]):
                        w40[st][0] += 1
                    elif d2 > taus_use["r2"] and w2_frz > taus_use["w2"]:
                        ph52 += 1
                tl_fp = sum(1 for x in tl_raw if x > taus_use["r2"])
                mk_comb = by_st["MK80+Clav"][0] + by_st["MK80+MK80"][0]
                return {
                    "taus": {k_n: round(v_n, 4) for k_n, v_n in taus_use.items()},
                    "xb_296_r2_fp": sum(1 for x in xb_r2_vals if x > taus_use["r2"]),
                    "xb_200_r4_fp": sum(1 for x in xb_r4_vals if x > taus_use["r4"]),
                    "xb_cl_r2_fp": sum(1 for x in xb_cl_r2_vals if x > taus_use["r2"]),
                    "eq_16_r2_fp": sum(1 for x in eq_r2_vals if x > taus_use["r2"]),
                    "eq_16_r4_fp": sum(1 for x in eq_r4_vals if x > taus_use["r4"]),
                    "octaves_64": {s: f"{v[0]}/{v[1]}" for s, v in by_st.items()},
                    "mk80_clav_plus_mk80_mk80": f"{mk_comb}/32",
                    "r4_hijacks": r4_hij,
                    "40_64": f"{sum(v[0] for v in w40.values())}/16",
                    "40_64_by_st": {s: f"{v[0]}/{v[1]}" for s, v in w40.items()},
                    "40_64_phantom_52": ph52,
                    "trio_leak_96_fp": tl_fp,
                }

            res_a = {
                "xb_raw_ceilings": {
                    "r2_max_296": round(max(xb_r2_vals), 4),
                    "r2_cl_max": round(max(xb_cl_r2_vals), 4),
                    "r4_max_200": round(max(xb_r4_vals), 4),
                    "eq_16_r2_max": round(max(eq_r2_vals), 4),
                    "eq_16_r4_max": round(max(eq_r4_vals), 4),
                },
                "under_Cal_S12_union": _score_octaves(th_s12),
                "under_Cal_LOAO_p95x150": _score_octaves(th_p95),
            }

            # Director Entry 020 Guardrail C explicit stress tests for `A3_LevelCoupled_M1`!
            if use_lc:
                # (a) `+-3 dB` and `0.5x` (`-6 dB`) gain-shift FP audit on `36` stereo+linked singles (`k=40,42,52,54`)
                gain_fps = {}
                for glbl, gfac in (("plus3dB", 10.0 ** (3.0 / 20.0)), ("minus3dB", 10.0 ** (-3.0 / 20.0)), ("half_05x", 0.5)):
                    gfp, gtot = 0, 0
                    for k_g in (40, 42, 52, 54):
                        for pos, idx in enumerate(dcal["by_lbl"][(k_g,)]):
                            if _dst_st(k_g, pos) not in ("base_stereo", "cross_linked"):
                                continue
                            gtot += 1
                            v3g = _fast_r1_bands_only(gfac * dsegs[idx])
                            fl = max(float(np.mean(v3g[2])) * 1e-4, 1e-12)
                            wup = _level_coupled_w_upper(v3g, k_g, scone)
                            fit_s = _fit_m1_cos6(v3g, scal["W_r1"][k_g], fl, cw=cw_v, w_upper=wup)
                            d2, _ = eval_m1_h2_and_frozen_w2(v3g, fl, scal["W_r1"][k_g], scal["W_r1"][k_g + 12], cw=cw_v, fit_S_pre=fit_s, w_upper_S=wup)
                            if d2 > th_s12["r2"]:
                                gfp += 1
                    gain_fps[glbl] = f"{gfp}/{gtot}"
                # (b) `MK80(pp)+MK80(pp)+MK80(ff)` trio FP check (`40_pp + 53_pp + 55_ff`, check phantom `40+12=52`!)
                trio_lc_fp, trio_lc_tot = 0, 0
                bri = stores[dn]["base_role_idx"]
                for k1_t, k2_t, k3_t in ((40, 53, 55), (42, 53, 55), (39, 52, 55)):
                    i1, i2, i3 = bri[(k1_t, True, False)][1], bri[(k2_t, True, False)][1], bri[(k3_t, True, True)][1]
                    v3t = _fast_r1_bands_only(dsegs[i1] + dsegs[i2] + dsegs[i3])
                    fl = max(float(np.mean(v3t[2])) * 1e-4, 1e-12)
                    Wt = np.concatenate([scal["W_r1"][k1_t], scal["W_r1"][k2_t], scal["W_r1"][k3_t]], axis=1)
                    ex1 = scal["bmask_full"][k2_t] | scal["bmask_full"][k3_t]
                    ex2 = scal["bmask_full"][k1_t] | scal["bmask_full"][k3_t]
                    ex3 = scal["bmask_full"][k1_t] | scal["bmask_full"][k2_t]
                    wup_t = np.concatenate([
                        _level_coupled_w_upper(v3t, k1_t, scone, excl_1d=ex1),
                        _level_coupled_w_upper(v3t, k2_t, scone, excl_1d=ex2),
                        _level_coupled_w_upper(v3t, k3_t, scone, excl_1d=ex3),
                    ])
                    fit_t = _fit_m1_cos6(v3t, Wt, fl, cw=cw_v, w_upper=wup_t)
                    for kt in (k1_t, k2_t, k3_t):
                        if kt + 12 > w2.MIDI_HI:
                            continue
                        trio_lc_tot += 1
                        d2t, _ = eval_m1_h2_and_frozen_w2(v3t, fl, Wt, scal["W_r1"][kt + 12], cw=cw_v, fit_S_pre=fit_t, w_upper_S=wup_t)
                        if d2t > th_s12["r2"]:
                            trio_lc_fp += 1
                res_a["guardrail_c_stress"] = {"gain_shift_fps": gain_fps, "mk80_pp_pp_ff_trio_fp": f"{trio_lc_fp}/{trio_lc_tot}"}

            block_a_xb[aname] = res_a

        # --- BLOCK B & C READ-ONLY TRUE CROSS-BANK (`P2a -> P2b -> P2c` + Full `D_gen_casa` Preview!) ---
        def _infer_step2a_variant(seg84: np.ndarray, mode: str, vq_pre: Optional[Dict[str, Any]] = None) -> Tuple[int, List[int]]:
            vq = vq_pre if vq_pre is not None else w2.extract_rcasa_views(seg84, check_inv=False)[0]
            tb_o, tb_h1 = {}, {}
            for c in w2.ALL_PITCHES:
                tb_o[c], tb_h1[c] = w2._dual_fine_tbcr_step1(vq, c)
            feas = [c for c in w2.ALL_PITCHES if tb_h1[c] >= scal["tbcr_h1_th"] and tb_o[c] >= scal["tbcr_odd_th"]]
            if not feas:
                return -1, []
            v3 = vq["r1_bands"]
            fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
            tv_m = np.mean(v3, axis=1).reshape(-1) + fl
            zm = max(float(np.sum(np.sqrt(tv_m))), 1e-30)
            scr = {c: w2._fit_beta05_mm(tv_m, scal["W_r1_m"][c], fl, max_iter=35, tol=1e-4)[0] / zm for c in feas}
            top8 = sorted(feas, key=lambda c: scr[c])[:8]
            tv_raw = v3.reshape(-1)
            tv_f = tv_raw + fl
            zf = max(float(np.sum(np.sqrt(tv_f))), 1e-30)
            if mode in ("P2b_M1cos6", "P2c_full"):
                ex = {c: _fit_m1_cos6(v3, scal["W_r1"][c], fl)[0] for c in top8}
            else:
                ex = {c: w2._fit_beta05_mm(tv_f, scal["W_r1"][c], fl, max_iter=100, tol=1e-6)[0] / zf for c in top8}
            k1 = min(ex, key=lambda c: ex[c])
            S_act = [k1]
            h1_th = 14.0 if mode == "P2a_14_15" else 12.0
            tb_th = 15.0 if mode == "P2a_14_15" else 14.0
            tau_db = stau_p2["P2a_14_15"] if mode == "P2a_14_15" else (stau_p2["P2a_12_14"] if mode == "P2a_12_14" else (stau_p2["P2b_M1_foc"] if mode == "P2b_M1cos6" else stau_p2["P2c_par_foc"]))
            tau_g = 0.05 if mode.startswith("P2a") else stau_p2["P2b_M1_glob"]

            while len(S_act) < 3:
                ivs_S = [iv for ka in S_act for iv in scal["ivs_full"][ka]]
                bmask_S = np.zeros(572, dtype=bool)
                coll_S: Set[int] = set()
                for ka in S_act:
                    bmask_S |= scal["bmask_full"][ka]
                    coll_S |= scal["coll_upper"][ka]
                W_S = np.concatenate([scal["W_r1"][ka] for ka in S_act], axis=1)
                W_lo = [np.concatenate([scal["W_r1"][kb] for kb in S_act if kb != ka], axis=1) if len(S_act) > 1 else np.zeros((tv_raw.size, 0)) for ka in S_act]
                lS_m0, fit_S_m1 = None, None
                cands = []
                for k2 in w2.ALL_PITCHES:
                    if k2 in S_act or k2 in coll_S:
                        continue
                    tbu, h1u, nu = _unmasked_odd_comb_safe(vq, k2, ivs_S)
                    if nu >= 2 and h1u >= h1_th and tbu >= tb_th:
                        if mode.startswith("P2a"):
                            if lS_m0 is None:
                                lS_m0 = w2._fit_beta05_mm(tv_f, W_S, fl, max_iter=100, tol=1e-6)
                            dg_f, db_f, dg_b = w2.bounded_global_add_delta(
                                tv_raw, fl, W_S, scal["W_r1"][k2], bmask_S, scal["bmask_full"][k2],
                                scal["shape_r1"], W_lo, lS_pre=lS_m0
                            )
                        else:
                            if fit_S_m1 is None:
                                fit_S_m1 = _fit_m1_cos6(v3, W_S, fl)
                            dg_f, db_f, dg_b = _step2a_m1_delta(
                                v3, fl, W_S, scal["W_r1"][k2], bmask_S, scal["bmask_full"][k2], W_lo, fit_S_m1
                            )
                        cands.append((dg_f, k2, db_f, dg_b))
                if not cands:
                    break
                cands.sort(key=lambda x: x[0], reverse=True)
                if mode == "P2c_full":
                    seen_k = {x[1] for x in cands}
                    parents = []
                    for _, kc, _, _ in cands[:2]:
                        ivs_ex = ivs_S + scal["ivs_full"][kc]
                        for delta in (12, 19, 24, 28, 31):
                            kp = kc - delta
                            if kp < w2.MIDI_LO or kp in S_act or kp in coll_S or kp in seen_k:
                                continue
                            tbp, h1p, nup = _unmasked_odd_comb_safe(vq, kp, ivs_ex)
                            min_nu = 3 if kp <= 60 else 2
                            if nup >= min_nu and h1p >= 10.0 and tbp >= 12.0:
                                seen_k.add(kp)
                                dg_p, db_p, dgb_p = _step2a_m1_delta(
                                    v3, fl, W_S, scal["W_r1"][kp], bmask_S, scal["bmask_full"][kp],
                                    W_lo, fit_S_m1, extra_excl_mask=scal["bmask_full"][kc]
                                )
                                parents.append((dg_p, kp, db_p, dgb_p))
                    cands.extend(parents)
                    cands.sort(key=lambda x: x[0], reverse=True)
                dgf_w, wk2, db_w, dgb_w = cands[0]
                ok = (db_w > tau_db and dgb_w > tau_db and dgf_w > 0.05) if mode.startswith("P2a") else (db_w > tau_db and dgb_w > tau_g and dgf_w > tau_g)
                if ok:
                    S_act.append(wk2)
                else:
                    break

            # Root-first octave re-disambiguation (`#111` #2) inside `P2c_full`!
            if mode == "P2c_full":
                th_a1 = sp1["A1_FreeCone_M1"]["_raw_s12"]
                for k_lo in sorted(list(S_act)):
                    if (k_lo + 12) in S_act and k_lo != k1 and (k_lo + 24) <= w2.MIDI_HI and (k_lo + 24) not in S_act:
                        S_root = [ka for ka in S_act if ka != k_lo + 12]
                        W_rt = np.concatenate([scal["W_r1"][ka] for ka in S_root], axis=1)
                        fit_rt = _fit_m1_cos6(v3, W_rt, fl)
                        d2, _ = eval_m1_h2_and_frozen_w2(v3, fl, W_rt, scal["W_r1"][k_lo + 12], fit_S_pre=fit_rt)
                        d4, fit_r4 = eval_m1_h2_and_frozen_w2(v3, fl, W_rt, scal["W_r1"][k_lo + 24], fit_S_pre=fit_rt)
                        ex_other = np.zeros(572, dtype=bool)
                        for ka in S_root:
                            if ka != k_lo:
                                ex_other |= scal["bmask_full"][ka]
                        w2_f = eval_frozen_w2_witness(v3, fl, W_rt, scal["W_r1"][k_lo + 12], scal["W_r1"][k_lo + 24], fit_r4, k_lo, excl_1d=ex_other)
                        if d4 > th_a1["r4"] and w2_f <= th_a1["w2"] and d4 >= d2:
                            S_act = sorted(S_root + [k_lo + 24])
            return k1, sorted(S_act)

        # Build `32` synthetic 3-note disjoint trios on `dn` (pre-extract views once!)
        bri_d = stores[dn]["base_role_idx"]
        syn_trios = []
        for ka, kb, kc in ((39, 52, 53), (40, 53, 55), (40, 47, 52), (42, 55, 57)):
            for sa in (False, True):
                for sb in (False, True):
                    for fa in (False, True):
                        ia, ib, ic = bri_d[(ka, sa, fa)][1], bri_d[(kb, sb, False)][1], bri_d[(kc, not sa, True)][1]
                        st_seg = dsegs[ia] + dsegs[ib] + dsegs[ic]
                        syn_trios.append(((ka, kb, kc), st_seg, w2.extract_rcasa_views(st_seg, check_inv=False)[0]))

        block_b_xb: Dict[str, Any] = {}
        for mode in ("P2a_14_15", "P2a_12_14", "P2b_M1cos6", "P2c_full"):
            s_fp, s_ex = 0, []
            for k in w2.ALL_PITCHES:
                for pos, idx in enumerate(dcal["by_lbl"][(k,)]):
                    if _dst_st(k, pos) not in ("base_mono", "base_stereo", "cross_linked"):
                        continue
                    k1p, pred = _infer_step2a_variant(dsegs[idx], mode, vq_pre=dcal["views_enr"][idx])
                    if tuple(pred) != (k,):
                        s_fp += 1
                        s_ex.append({"k": k, "pos": pos, "k1": k1p, "pred": pred})
            eq_fp = sum(1 for er in deq if tuple(_infer_step2a_variant(er["seg"], mode, vq_pre=er["views"])[1]) != (er["k"],))
            disj_by_p, oct_dn_by_p, extra_c, ph3 = {}, {}, [], 0
            for k_lo, k_hi in all_pairs:
                hc = 0
                for idx in dcal["by_lbl"][(k_lo, k_hi)]:
                    k1p, pred = _infer_step2a_variant(dsegs[idx], mode, vq_pre=dcal["views_enr"][idx])
                    if tuple(pred) == (k_lo, k_hi):
                        hc += 1
                    if len(pred) > 2:
                        ph3 += 1
                    if set(pred) - {k_lo, k_hi}:
                        extra_c.append({"pair": f"{k_lo}_{k_hi}", "k1": k1p, "pred": pred})
                if (k_lo, k_hi) in disjoint_pairs:
                    disj_by_p[f"{k_lo}_{k_hi}"] = f"{hc}/16"
                else:
                    oct_dn_by_p[f"{k_lo}_{k_hi}"] = f"{hc}/16"
            trio_ok = sum(1 for lbl_t, seg_t, vq_t in syn_trios if tuple(_infer_step2a_variant(seg_t, mode, vq_pre=vq_t)[1]) == lbl_t)
            block_b_xb[mode] = {
                "xb_392_exact": f"{392 - s_fp}/392",
                "xb_392_fps": s_ex[:8],
                "eq_16_fp": eq_fp,
                "disjoint_96_total": f"{sum(int(v.split('/')[0]) for v in disj_by_p.values())}/96",
                "disjoint_96_by_pair": disj_by_p,
                "octaves_downward": oct_dn_by_p,
                "syn_disjoint_trios_32": f"{trio_ok}/{len(syn_trios)}",
                "phantom_3rd_note": ph3,
                "n_extra_key_cases": len(extra_c),
                "extra_key_cases": extra_c[:12],
            }

        # --- BLOCK C: FULL COMPOSITIONAL `D_gen_casa` READ-ONLY TRUE CROSS-BANK PREVIEW (`P2c_full` + `A1_FreeCone_M1` + `S02` `0`-FP CASA, NO `r=4 M_ra_lin`!) ---
        th_a1 = sp1["A1_FreeCone_M1"]["_raw_s12"]
        casa_tau = scal["casa_tau"]

        def _infer_d_gen_casa_preview(seg84: np.ndarray, vq_pre: Dict[str, Any]) -> List[int]:
            k1, S_act = _infer_step2a_variant(seg84, "P2c_full", vq_pre=vq_pre)
            if not S_act or len(S_act) >= 3:
                return S_act
            rms_q, sf_q = w2._rms_and_side_frac(seg84)
            vq = vq_pre
            v3 = vq["r1_bands"]
            fl = max(float(np.mean(v3[2])) * 1e-4, 1e-12)
            W_S = np.concatenate([scal["W_r1"][ka] for ka in S_act], axis=1)
            fit_S = _fit_m1_cos6(v3, W_S, fl)
            is_mono = sf_q < 1e-10
            cands_oct: List[Tuple[float, int]] = []
            for kb in list(S_act):
                exc_ivs = [iv for ko in S_act if ko != kb for iv in scal["ivs_full"][ko]]
                ex_mask = np.zeros(572, dtype=bool)
                for ko in S_act:
                    if ko != kb:
                        ex_mask |= scal["bmask_full"][ko]
                # 1. Generative `M1_cos6` `r=2` & `r=4`
                m_gen: Dict[int, float] = {}
                fit_r4_k = None
                if kb + 12 <= w2.MIDI_HI and (kb + 12) not in S_act:
                    d2, _ = eval_m1_h2_and_frozen_w2(v3, fl, W_S, scal["W_r1"][kb + 12], fit_S_pre=fit_S)
                    m_gen[2] = (d2 - th_a1["r2"]) / max(th_a1["r2"], 1e-6)
                if kb + 24 <= w2.MIDI_HI and (kb + 24) not in S_act:
                    d4, fit_r4_k = eval_m1_h2_and_frozen_w2(v3, fl, W_S, scal["W_r1"][kb + 24], fit_S_pre=fit_S)
                    m_gen[4] = (d4 - th_a1["r4"]) / max(th_a1["r4"], 1e-6)
                # 2. Orthogonal `S02` `0`-FP CASA (`M_ra_trim` `r=2` ONLY for mono — ZERO `r=4 M_ra_lin`!; `seo_sus` `r=2/4` for stereo)
                m_casa: Dict[int, float] = {}
                if is_mono:
                    if kb + 12 <= w2.MIDI_HI and (kb + 12) not in S_act:
                        rr = w2.compute_mono_am_fm_ridge(vq, kb, r=2, witness_only=False, exclude_ivs=exc_ivs)
                        tc = casa_tau["r2_mono_M_ra_trim"]
                        m_casa[2] = (rr["M_ra_trim"] - tc) / max(tc, 1e-6)
                else:
                    for semi, r in ((12, 2), (24, 4)):
                        if kb + semi <= w2.MIDI_HI and (kb + semi) not in S_act:
                            sr = w2.compute_clav_mk80_seo_tonal(vq, kb, r=r, witness_only=False, exclude_ivs=exc_ivs)
                            tc = casa_tau[f"r{r}_ster_seo"]
                            m_casa[r] = (sr["seo_gated"] - tc) / max(tc, 1e-6)
                m_comb = {r: max(m_gen.get(r, -1e9), m_casa.get(r, -1e9)) for r in (2, 4)}
                # Arbitrate `r=2` vs `r=4` via frozen-`g` `{2,6,10}` witness (`#112` #2) + CASA `w2`!
                if m_comb[2] > 0.0 and m_comb[4] > 0.0 and fit_r4_k is not None:
                    w2_f = eval_frozen_w2_witness(v3, fl, W_S, scal["W_r1"][kb + 12], scal["W_r1"][kb + 24], fit_r4_k, kb, excl_1d=ex_mask)
                    casa_w2_hit = False
                    if is_mono:
                        casa_w2_hit = w2.compute_mono_am_fm_ridge(vq, kb, r=2, witness_only=True, exclude_ivs=exc_ivs)["M_ra_trim"] > casa_tau["w2_mono_M_ra_trim"]
                    else:
                        casa_w2_hit = w2.compute_clav_mk80_seo_tonal(vq, kb, r=2, witness_only=True, exclude_ivs=exc_ivs)["seo_gated"] > casa_tau["w2_ster_seo"]
                    if w2_f > th_a1["w2"] or casa_w2_hit:
                        m_comb[4] = -1.0
                    else:
                        m_comb[2] = -1.0
                for semi, r in ((12, 2), (24, 4)):
                    if m_comb[r] > 0.0:
                        cands_oct.append((m_comb[r], kb + semi))
            if cands_oct:
                cands_oct.sort(reverse=True)
                S_act = sorted(S_act + [cands_oct[0][1]])
            return S_act

        c_s_fp = sum(1 for k in w2.ALL_PITCHES for pos, idx in enumerate(dcal["by_lbl"][(k,)])
                     if _dst_st(k, pos) in ("base_mono", "base_stereo", "cross_linked") and tuple(_infer_d_gen_casa_preview(dsegs[idx], dcal["views_enr"][idx])) != (k,))
        c_eq_fp = sum(1 for er in deq if tuple(_infer_d_gen_casa_preview(er["seg"], er["views"])) != (er["k"],))
        c_pair_exact, c_tot_ex, c_extra, c_ph3 = {}, 0, 0, 0
        for k_lo, k_hi in all_pairs:
            hc = 0
            for idx in dcal["by_lbl"][(k_lo, k_hi)]:
                pred = _infer_d_gen_casa_preview(dsegs[idx], dcal["views_enr"][idx])
                if tuple(pred) == (k_lo, k_hi):
                    hc += 1
                    c_tot_ex += 1
                if len(pred) > 2:
                    c_ph3 += 1
                if set(pred) - {k_lo, k_hi}:
                    c_extra += 1
            c_pair_exact[f"{k_lo}_{k_hi}"] = f"{hc}/16"
        c_trio_ok = sum(1 for lbl_t, seg_t, vq_t in syn_trios if tuple(_infer_d_gen_casa_preview(seg_t, vq_t)) == lbl_t)

        xb_out[f"{sn}_on_{dn}"] = {
            "elapsed_s": round(time.perf_counter() - tx, 2),
            "block_a_probe1_m1_cos6": block_a_xb,
            "block_b_probe2_factorial": block_b_xb,
            "block_c_d_gen_casa_preview": {
                "xb_392_exact": f"{392 - c_s_fp}/392",
                "eq_16_fp": c_eq_fp,
                "all_176_pairs_exact": f"{c_tot_ex}/176",
                "pairs_by_label": c_pair_exact,
                "syn_disjoint_trios_32": f"{c_trio_ok}/{len(syn_trios)}",
                "phantom_3rd_note": c_ph3,
                "n_extra_key_cases": c_extra,
            },
        }

    out = {
        "study": "S03_Stage0b_M1cos6_Factorial_Ablation",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script_sha256": hashlib.file_digest(Path(__file__).resolve().open("rb"), "sha256").hexdigest(),
        "queries_touched": 0, "private_files_touched": 0,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "selftest": st_res,
        "single_panel_calibrations": panel_cal_out,
        "true_cross_bank_readonly": xb_out,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "stage0b_s03_ablation.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps({
        "status": "S03_STAGE0B_DONE",
        "elapsed_s": out["total_elapsed_s"],
        "selftest": st_res,
        "old_on_new_preview": xb_out["old_on_new"]["block_c_d_gen_casa_preview"],
        "new_on_old_preview": xb_out["new_on_old"]["block_c_d_gen_casa_preview"],
    }, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        print(json.dumps(run_selftest(), indent=2))
    else:
        run_stage0b()
