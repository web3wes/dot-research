#!/usr/bin/env python3
"""`G02-S3a` Zero-Shot Dense-Mix Acoustic Frame Solver (`R71-Branch-G`, `dev` ONLY).

GOVERNANCE & ENTRY 047 v2 BINDING GUARDRAILS (`G02_S3_PROTOCOL.md` v2):
1. ZERO real audio enrolled (`0` enrollment reads; all thresholds calibrated strictly on
   the `42`-null deterministic synthetic electromechanical/modulation bank).
2. ZERO `blind_v2` queries; `install_blind_guard()` lives strictly inside `main()` /
   `run_selftest()` (`AST top_calls == []`, never at import time!), with `"composition.json"`
   in `FORBIDDEN` and `allow_pickle=False`.
3. Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), 1-thread BLAS, `python -I -B`, native
   `44.1 / 48 kHz` zero resampling.
4. Imports frozen `B1` (`g01_s3_observer.py`, SHA-verified `8a042700...`) read-only;
   ZERO edits to `B1`, `S1b` (`c659c0b3...`), or `S2b` (`cc7f49fa...`).
5. Substage `G02-S3a` modifies ONLY the static/frame acoustic solver (`infer_frame_g02s3a`).
   `G02-S3b` (crisp `46 ms` dual-clock onset anchoring + tracker) is strictly HELD until
   Entry 048 freezes `G02-S3a` bit-exact.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import signal

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
B1_PATH = BRANCH_ROOT / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py"
B1_EXPECTED_SHA = "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"

FORBIDDEN_SUBSTRINGS = (
    "custodian_private",
    "external_eval",
    "build_external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
)

MU_ZONE_TILT = 2.0
_B1_CACHE: Optional[Any] = None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def install_blind_guard() -> None:
    """Install `sys.addaudithook` strictly inside `main()` / `run_selftest()` (NEVER at import!)."""
    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if event in (
            "open", "os.listdir", "os.scandir", "os.stat",
            "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob",
        ):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_SUBSTRINGS:
                    if bad in s:
                        raise PermissionError(f"[G02-S3 BLIND GUARD] Blocked {event} on {s}")
    sys.addaudithook(_hook)


def load_frozen_b1(verify_sha: bool = True) -> Any:
    global _B1_CACHE
    if _B1_CACHE is not None:
        return _B1_CACHE
    if verify_sha:
        got = sha256_file(B1_PATH)
        if got != B1_EXPECTED_SHA:
            raise AssertionError(f"Frozen B1 SHA mismatch: {got} != {B1_EXPECTED_SHA}")
    name = "g01_s3_observer_frozen_b1"
    if name in sys.modules:
        _B1_CACHE = sys.modules[name]
        return _B1_CACHE
    spec = importlib.util.spec_from_file_location(name, str(B1_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _B1_CACHE = mod
    return mod


# Re-export `MultiResParsevalBankS3` & `build_parametric_88key_basis_s3` via factory/class alias
def MultiResParsevalBankS3(sr: int) -> Any:  # noqa: N802
    return load_frozen_b1(verify_sha=False).MultiResParsevalBankS3(sr)


def build_parametric_88key_basis_s3(bank: Any) -> Dict[str, Any]:
    b = load_frozen_b1(verify_sha=False).build_parametric_88key_basis_s3(bank)
    b["A_k_T"] = {k: np.ascontiguousarray(v.T) for k, v in b["A_k"].items()}
    return b


def _scores_to_metrics_88(scores: np.ndarray, gt_set: Set[int]) -> Dict[str, Any]:
    return load_frozen_b1(verify_sha=False)._scores_to_metrics_88(scores, gt_set)


@dataclass(frozen=True)
class S3aConfig:
    """Explicit 1-factor ablation switches (`C0` = exact frozen `B1` parity)."""
    use_c1: bool = False   # Two-regime d_asin_raw + d_dop + comb-guarded pass_ch r in {2,3,4} + r>=5
    use_c2a: bool = False  # Per-ear L/R binaural unmasking (cmask_ch=0.10, ear_dom) + 2.24 linear fix
    use_c2b: bool = False  # Neighbor-ring Mb rescue (unguarded harmonics) + tightened Step 3b
    use_c2: bool = False   # Legacy convenience alias enabling both C2a and C2b
    use_c3: bool = False   # Missing-h2 -19 ghost + widened IMD + cross-pan 1-for-2 (real-H1 safe!)
    use_c4_eq: bool = False  # RETIRED (Entry 048): 3-zone L/C/R P=1 zero-DC tilt (kept for C0/selftest parity)
    max_poly: int = 8      # max_poly=12 RETIRED (Entry 048)


def _passes_ear_dom(pol_s: np.ndarray, c_dom: int, signed_delta: float, eps: float = 1e-30) -> bool:
    """Unified `L<->R`-symmetric ear-dominance predicate (Entry 048a `R1`/`R3`)."""
    tot = max(float(pol_s[0]) + float(pol_s[1]), eps)
    sh = float(pol_s[c_dom]) / tot
    return (sh > 0.50) or (sh >= 0.45 and signed_delta >= 0.65)


# =============================================================================
# 1. EXACT FULL-BAND & 3-ZONE `P=1` TILT KRONECKER `M1_cos6` FITTER
# =============================================================================
def zone_weights_from_ild(ild: float) -> Tuple[float, float, float]:
    """Exact L<->R symmetric smooth zone weights (`+1 = Left`, `-1 = Right`)."""
    w_l = float(np.clip((ild - 0.15) / 0.25, 0.0, 1.0))
    w_r = float(np.clip((-ild - 0.15) / 0.25, 0.0, 1.0))
    w_c = max(0.0, 1.0 - w_l - w_r)
    return w_l, w_c, w_r


def _pol6_ild(p6: np.ndarray, eps: float = 1e-30) -> float:
    l_v = float(p6[0])
    r_v = float(p6[1])
    return float(np.clip((l_v - r_v) / max(l_v + r_v, eps), -1.0, 1.0))


def _fit_kronecker_inner_fast(
    v6_fl: np.ndarray,
    g_2b_list: List[np.ndarray],
    A_list: List[np.ndarray],
    AT_list: List[np.ndarray],
    w_noise: np.ndarray,
    fl: float,
    p_list: List[np.ndarray],
    a_list: List[np.ndarray],
    p_bg: np.ndarray,
    a_bg: float,
    P_POL_42: np.ndarray,
    P_POL_42_T: np.ndarray,
    N_B: int,
    max_iter: int = 16,
    tol: float = 1e-5,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, float, List[np.ndarray]]:
    """Exact full-band Kronecker MM inner solver (pre-contiguous `A_k.T`, hoisted `inv3`).

    Supports shared `g_2b` (all entries identical) or per-source scalar `g_2b_i > 0`
    applied identically across all 6 Bloch channels (preserving PSD `|C_LR|^2 <= L*R`).
    Matches frozen `B1._fit_kronecker_inner` to `< 1e-12` when `g_2b_i` is shared.
    """
    m = len(A_list)
    has_noise = float(np.sum(w_noise)) > 1e-30
    prev_loss = float("inf")
    specs = [A_list[i] @ a_list[i] for i in range(m)]
    pols = [P_POL_42 @ p_list[i] for i in range(m)]
    pol_bg = P_POL_42 @ p_bg
    shared_g = (m == 0) or all(g_2b_list[i] is g_2b_list[0] for i in range(1, m))
    g0_row = g_2b_list[0][None, :] if m > 0 else None
    sv_fl = np.sqrt(np.maximum(v6_fl, 1e-30))
    Vh = np.empty((6, 2 * N_B), dtype=np.float64)
    U_tonal = np.empty((6, 2 * N_B), dtype=np.float64)
    exp23 = 2.0 / 3.0

    for it in range(max_iter):
        U_tonal.fill(0.0)
        if shared_g:
            for i in range(m):
                U_tonal += np.outer(pols[i], specs[i])
            if m > 0:
                np.multiply(U_tonal, g0_row, out=Vh)
            else:
                Vh.fill(0.0)
        else:
            for i in range(m):
                U_tonal += np.outer(pols[i], g_2b_list[i] * specs[i])
            np.copyto(Vh, U_tonal)
        if has_noise:
            Vh += np.outer(pol_bg, a_bg * w_noise)
        Vh += fl

        inv_s = 1.0 / np.sqrt(Vh)
        inv3 = inv_s * inv_s * inv_s
        n_num = v6_fl * inv3
        n_den = inv_s

        if shared_g and m > 0:
            g_num_s = n_num * g0_row
            g_den_s = n_den * g0_row
            for i in range(m):
                num_b = pols[i] @ g_num_s
                den_b = pols[i] @ g_den_s + 1e-30
                a_list[i] = np.maximum(
                    a_list[i] * ((np.maximum(AT_list[i] @ num_b, 0.0) / (AT_list[i] @ den_b + 1e-30)) ** exp23),
                    1e-18,
                )
                specs[i] = A_list[i] @ a_list[i]
        else:
            for i in range(m):
                gi = g_2b_list[i]
                num_b = (pols[i] @ n_num) * gi
                den_b = (pols[i] @ n_den) * gi + 1e-30
                a_list[i] = np.maximum(
                    a_list[i] * ((np.maximum(AT_list[i] @ num_b, 0.0) / (AT_list[i] @ den_b + 1e-30)) ** exp23),
                    1e-18,
                )
                specs[i] = A_list[i] @ a_list[i]

        if has_noise:
            nb_bg = float(w_noise @ (pol_bg @ n_num))
            db_bg = float(w_noise @ (pol_bg @ n_den)) + 1e-30
            a_bg = float(np.clip(a_bg * ((max(nb_bg, 0.0) / db_bg) ** exp23), 1e-18, 1.0))

        U_tonal.fill(0.0)
        if shared_g:
            for i in range(m):
                U_tonal += np.outer(pols[i], specs[i])
            if m > 0:
                np.multiply(U_tonal, g0_row, out=Vh)
            else:
                Vh.fill(0.0)
        else:
            for i in range(m):
                U_tonal += np.outer(pols[i], g_2b_list[i] * specs[i])
            np.copyto(Vh, U_tonal)
        if has_noise:
            Vh += np.outer(pol_bg, a_bg * w_noise)
        Vh += fl

        inv_s = 1.0 / np.sqrt(Vh)
        inv3 = inv_s * inv_s * inv_s
        n_num = v6_fl * inv3
        n_den = inv_s

        if shared_g and m > 0:
            g_num_s = n_num * g0_row
            g_den_s = n_den * g0_row
            for i in range(m):
                num_c = g_num_s @ specs[i]
                den_c = g_den_s @ specs[i] + 1e-30
                p_new = np.maximum(
                    p_list[i] * ((np.maximum(P_POL_42_T @ num_c, 0.0) / (P_POL_42_T @ den_c + 1e-30)) ** exp23),
                    1e-18,
                )
                sp = max(float(np.sum(p_new)), 1e-30)
                p_list[i] = p_new / sp
                a_list[i] = a_list[i] * sp
                specs[i] = specs[i] * sp
                pols[i] = P_POL_42 @ p_list[i]
        else:
            for i in range(m):
                gs = g_2b_list[i] * specs[i]
                num_c = n_num @ gs
                den_c = n_den @ gs + 1e-30
                p_new = np.maximum(
                    p_list[i] * ((np.maximum(P_POL_42_T @ num_c, 0.0) / (P_POL_42_T @ den_c + 1e-30)) ** exp23),
                    1e-18,
                )
                sp = max(float(np.sum(p_new)), 1e-30)
                p_list[i] = p_new / sp
                a_list[i] = a_list[i] * sp
                specs[i] = specs[i] * sp
                pols[i] = P_POL_42 @ p_list[i]

        if has_noise:
            awn = a_bg * w_noise
            num_c = n_num @ awn
            den_c = n_den @ awn + 1e-30
            p_bg_n = np.maximum(
                p_bg * ((np.maximum(P_POL_42_T @ num_c, 0.0) / (P_POL_42_T @ den_c + 1e-30)) ** exp23),
                1e-18,
            )
            sp_bg = max(float(np.sum(p_bg_n)), 1e-30)
            p_bg = p_bg_n / sp_bg
            a_bg = float(min(1.0, a_bg * sp_bg))
            pol_bg = P_POL_42 @ p_bg

        if (it + 1) % 6 == 0 or it == max_iter - 1:
            U_tonal.fill(0.0)
            if shared_g:
                for i in range(m):
                    U_tonal += np.outer(pols[i], specs[i])
                if m > 0:
                    np.multiply(U_tonal, g0_row, out=Vh)
                else:
                    Vh.fill(0.0)
            else:
                for i in range(m):
                    U_tonal += np.outer(pols[i], g_2b_list[i] * specs[i])
                np.copyto(Vh, U_tonal)
            if has_noise:
                Vh += np.outer(pol_bg, a_bg * w_noise)
            Vh += fl
            sh = np.sqrt(np.maximum(Vh, 1e-30))
            loss = float(np.sum(2.0 * ((sv_fl - sh) ** 2) / sh))
            if abs(prev_loss - loss) <= tol * max(1.0, abs(loss)):
                return p_list, a_list, p_bg, a_bg, specs
            prev_loss = loss

    return p_list, a_list, p_bg, a_bg, specs


def fit_kronecker_g02s3(
    v6: np.ndarray,
    S: List[int],
    A_k: Dict[int, np.ndarray],
    A_k_T: Dict[int, np.ndarray],
    w_noise: np.ndarray,
    fl: float,
    b1: Any,
    theta_init: Optional[np.ndarray] = None,
    theta_zone_init: Tuple[float, float] = (0.0, 0.0),
    fixed_theta: Optional[np.ndarray] = None,
    fixed_theta_zone: Optional[Tuple[float, float]] = None,
    warm_fit: Optional[Dict[str, Any]] = None,
    n_outer: int = 3,
    mm_per_outer: int = 10,
    use_zone_eq: bool = False,
) -> Dict[str, Any]:
    """Exact Kronecker `M1_cos6` fitter with optional gated `3`-zone `P=1` zero-DC tilt (`C4`)."""
    N_B = int(b1.N_B)
    N_POL = int(b1.N_POL)
    P_POL_42 = b1.P_POL_42
    P_POL_42_T = np.ascontiguousarray(P_POL_42.T)
    PSI_COS6 = b1.PSI_COS6
    OMEGA_COS6 = b1.OMEGA_COS6
    MU_COS6 = float(b1.MU_COS6)
    ETA_CAP = float(b1.ETA_CAP)
    psi_tilt = PSI_COS6[:, 1]

    v6_fl = v6 + fl
    sv_fl = np.sqrt(np.maximum(v6_fl, 1e-30))
    z_glob = max(float(np.sum(sv_fl)), 1e-30)
    m = len(S)
    A_list = [A_k[k] for k in S]
    AT_list = [A_k_T[k] for k in S]
    v_tot = max(float(np.sum(v6[0, :N_B] + v6[1, :N_B])), 1e-30)
    has_noise = float(np.sum(w_noise)) > 1e-30

    warm_p = (warm_fit or {}).get("p_by_k", {})
    warm_a = (warm_fit or {}).get("a_by_k", {})
    p_list = [warm_p[k].copy() if k in warm_p else np.full(N_POL, 1.0 / float(N_POL), dtype=np.float64) for k in S]
    a_list = [
        warm_a[k].copy() if k in warm_a else np.full(A_list[i].shape[1], (v_tot / max(m * 4, 1)) / float(A_list[i].shape[1]), dtype=np.float64)
        for i, k in enumerate(S)
    ]
    p_bg = warm_fit["p_bg"].copy() if (warm_fit and "p_bg" in warm_fit) else np.full(N_POL, 1.0 / float(N_POL), dtype=np.float64)
    a_bg = float(warm_fit["a_bg"]) if (warm_fit and "a_bg" in warm_fit) else (0.5 if has_noise else 0.0)

    def _loss_norm(Vh_mat: np.ndarray) -> float:
        sh = np.sqrt(np.maximum(Vh_mat, 1e-30))
        return float(np.sum(2.0 * ((sv_fl - sh) ** 2) / sh)) / z_glob

    def _compute_z_weights(pl: List[np.ndarray]) -> Tuple[List[float], List[float], bool]:
        if (not use_zone_eq) or len(pl) < 2:
            return [0.0] * len(pl), [0.0] * len(pl), False
        ilds = [_pol6_ild(P_POL_42 @ p_i) for p_i in pl]
        if (max(ilds) - min(ilds)) <= 0.20:
            return [0.0] * len(pl), [0.0] * len(pl), False
        wls: List[float] = []
        wrs: List[float] = []
        for iv in ilds:
            wl, _, wr = zone_weights_from_ild(iv)
            wls.append(wl)
            wrs.append(wr)
        return wls, wrs, True

    def _build_g_list(th0: np.ndarray, th_z: Tuple[float, float], wls: List[float], wrs: List[float], active: bool) -> Tuple[np.ndarray, List[np.ndarray]]:
        eta0 = PSI_COS6 @ th0
        g_glob = np.exp(np.clip(eta0, -ETA_CAP, ETA_CAP))
        g_glob_2b = np.concatenate([g_glob, g_glob])
        if (not active) or (th_z[0] == 0.0 and th_z[1] == 0.0):
            return g_glob_2b, [g_glob_2b] * m
        out_l: List[np.ndarray] = []
        for i in range(m):
            gi = np.exp(np.clip(eta0 + (wls[i] * th_z[0] + wrs[i] * th_z[1]) * psi_tilt, -ETA_CAP, ETA_CAP))
            out_l.append(np.concatenate([gi, gi]))
        return g_glob_2b, out_l

    if fixed_theta is not None:
        theta = fixed_theta.astype(np.float64, copy=True)
        tz = fixed_theta_zone if fixed_theta_zone is not None else (0.0, 0.0)
        wls, wrs, z_act = _compute_z_weights(p_list)
        if not z_act:
            tz = (0.0, 0.0)
        g_glob_2b, g_list = _build_g_list(theta, tz, wls, wrs, z_act)
        p_list, a_list, p_bg, a_bg, specs = _fit_kronecker_inner_fast(
            v6_fl, g_list, A_list, AT_list, w_noise, fl, p_list, a_list, p_bg, a_bg,
            P_POL_42, P_POL_42_T, N_B, max_iter=24, tol=1e-6,
        )
        Vh = np.zeros((6, 2 * N_B), dtype=np.float64)
        for i in range(m):
            Vh += np.outer(P_POL_42 @ p_list[i], g_list[i] * specs[i])
        if has_noise:
            Vh += np.outer(P_POL_42 @ p_bg, a_bg * w_noise)
        Vh += fl
        L_data = _loss_norm(Vh)
        pen = 0.5 * MU_COS6 * float(theta @ (OMEGA_COS6 @ theta)) + 0.5 * MU_ZONE_TILT * (tz[0] ** 2 + tz[1] ** 2)
        return {
            "J": L_data + pen, "L_data": L_data, "theta": theta, "theta_zone": tz,
            "g_2b": g_glob_2b, "V_hat": Vh, "z_glob": z_glob,
            "p_by_k": {k: p_list[i].copy() for i, k in enumerate(S)},
            "a_by_k": {k: a_list[i].copy() for i, k in enumerate(S)},
            "pol6_by_k": {k: (P_POL_42 @ p_list[i]).copy() for i, k in enumerate(S)},
            "p_bg": p_bg.copy(), "a_bg": a_bg,
        }

    theta = np.zeros(6, dtype=np.float64) if theta_init is None else theta_init.astype(np.float64, copy=True)
    tz = (float(theta_zone_init[0]), float(theta_zone_init[1])) if (use_zone_eq and m >= 2) else (0.0, 0.0)
    V3 = v6_fl.reshape(6, 2, N_B)
    wls, wrs, z_act = _compute_z_weights(p_list)
    if not z_act:
        tz = (0.0, 0.0)

    for _ in range(n_outer):
        g_glob_2b, g_list = _build_g_list(theta, tz, wls, wrs, z_act)
        p_list, a_list, p_bg, a_bg, specs = _fit_kronecker_inner_fast(
            v6_fl, g_list, A_list, AT_list, w_noise, fl, p_list, a_list, p_bg, a_bg,
            P_POL_42, P_POL_42_T, N_B, max_iter=mm_per_outer, tol=1e-5,
        )
        # Update zone weights once per outer iter (held fixed during Newton block, `#335 #5`)
        wls, wrs, z_act = _compute_z_weights(p_list)
        if not z_act:
            tz = (0.0, 0.0)
        U_noise = np.outer(P_POL_42 @ p_bg, a_bg * w_noise) if has_noise else np.zeros((6, 2 * N_B), dtype=np.float64)
        un3 = U_noise.reshape(6, 2, N_B)

        if not z_act:
            U_tonal = np.zeros((6, 2 * N_B), dtype=np.float64)
            for i in range(m):
                U_tonal += np.outer(P_POL_42 @ p_list[i], specs[i])
            u3 = U_tonal.reshape(6, 2, N_B)
            g = np.exp(np.clip(PSI_COS6 @ theta, -ETA_CAP, ETA_CAP))
            J_cur = _loss_norm(np.concatenate([g, g])[None, :] * U_tonal + U_noise + fl) + 0.5 * MU_COS6 * float(theta @ (OMEGA_COS6 @ theta))
            for _nt in range(2):
                Vh3 = g[None, None, :] * u3 + un3 + fl
                inv32 = Vh3 ** (-1.5)
                r_b = g * np.sum(u3 * inv32 * (Vh3 - V3), axis=(0, 1))
                h_b = 0.5 * g * np.sum(u3 * inv32 * (Vh3 + V3), axis=(0, 1))
                grad = (PSI_COS6.T @ r_b) / z_glob + MU_COS6 * (OMEGA_COS6 @ theta)
                H = (PSI_COS6.T * (h_b / z_glob)[None, :]) @ PSI_COS6 + MU_COS6 * OMEGA_COS6 + 1e-6 * np.eye(6)
                try:
                    step = np.linalg.solve(H, grad)
                except np.linalg.LinAlgError:
                    break
                alpha = 1.0
                improved = False
                while alpha >= 0.0625:
                    th_try = theta - alpha * step
                    g_try = np.exp(np.clip(PSI_COS6 @ th_try, -ETA_CAP, ETA_CAP))
                    J_try = _loss_norm(np.concatenate([g_try, g_try])[None, :] * U_tonal + U_noise + fl) + 0.5 * MU_COS6 * float(th_try @ (OMEGA_COS6 @ th_try))
                    if J_try <= J_cur + 1e-12:
                        theta, J_cur, g = th_try, J_try, g_try
                        improved = True
                        break
                    alpha *= 0.5
                if not improved:
                    break
        else:
            # Joint 8-parameter Newton step for `(theta_0[6], theta_L, theta_R)` with fixed `w_L, w_R`
            u_list = [np.outer(P_POL_42 @ p_list[i], specs[i]).reshape(6, 2, N_B) for i in range(m)]
            th8 = np.array([*theta, tz[0], tz[1]], dtype=np.float64)
            omega8 = np.zeros((8, 8), dtype=np.float64)
            omega8[:6, :6] = MU_COS6 * OMEGA_COS6
            omega8[6, 6] = MU_ZONE_TILT
            omega8[7, 7] = MU_ZONE_TILT

            def _eval_8(v8: np.ndarray) -> Tuple[float, np.ndarray, List[np.ndarray]]:
                eta0 = PSI_COS6 @ v8[:6]
                gs = [np.exp(np.clip(eta0 + (wls[i] * v8[6] + wrs[i] * v8[7]) * psi_tilt, -ETA_CAP, ETA_CAP)) for i in range(m)]
                Vh3_c = un3 + fl
                for i in range(m):
                    Vh3_c = Vh3_c + gs[i][None, None, :] * u_list[i]
                dn = _loss_norm(Vh3_c.reshape(6, 2 * N_B))
                return dn + 0.5 * float(v8 @ (omega8 @ v8)), Vh3_c, gs

            J_cur, Vh3_c, gs_c = _eval_8(th8)
            for _nt in range(2):
                inv32 = Vh3_c ** (-1.5)
                d_fac = inv32 * (Vh3_c - V3)
                h_fac = inv32 * (Vh3_c + V3)
                grad8 = (omega8 @ th8).copy()
                H8 = omega8 + 1e-6 * np.eye(8)
                r_sum_0 = np.zeros(N_B, dtype=np.float64)
                h_sum_0 = np.zeros(N_B, dtype=np.float64)
                for i in range(m):
                    gu = gs_c[i][None, None, :] * u_list[i]
                    ri = np.sum(gu * d_fac, axis=(0, 1)) / z_glob
                    hi = 0.5 * np.sum(gu * h_fac, axis=(0, 1)) / z_glob
                    r_sum_0 += ri
                    h_sum_0 += hi
                    wli, wri = wls[i], wrs[i]
                    if wli != 0.0:
                        rp = float(psi_tilt @ ri)
                        grad8[6] += wli * rp
                        hp_vec = wli * (PSI_COS6.T @ (hi * psi_tilt))
                        H8[:6, 6] += hp_vec
                        H8[6, :6] += hp_vec
                        H8[6, 6] += (wli * wli) * float((hi * psi_tilt) @ psi_tilt)
                    if wri != 0.0:
                        rp = float(psi_tilt @ ri)
                        grad8[7] += wri * rp
                        hp_vec = wri * (PSI_COS6.T @ (hi * psi_tilt))
                        H8[:6, 7] += hp_vec
                        H8[7, :6] += hp_vec
                        H8[7, 7] += (wri * wri) * float((hi * psi_tilt) @ psi_tilt)
                grad8[:6] += PSI_COS6.T @ r_sum_0
                H8[:6, :6] += (PSI_COS6.T * h_sum_0[None, :]) @ PSI_COS6
                try:
                    step8 = np.linalg.solve(H8, grad8)
                except np.linalg.LinAlgError:
                    break
                alpha = 1.0
                improved = False
                while alpha >= 0.0625:
                    t_try = th8 - alpha * step8
                    t_try[6] = float(np.clip(t_try[6], -2.0, 2.0))
                    t_try[7] = float(np.clip(t_try[7], -2.0, 2.0))
                    J_try, Vh3_try, gs_try = _eval_8(t_try)
                    if J_try <= J_cur + 1e-12:
                        th8, J_cur, Vh3_c, gs_c = t_try, J_try, Vh3_try, gs_try
                        improved = True
                        break
                    alpha *= 0.5
                if not improved:
                    break
            theta = th8[:6].copy()
            tz = (float(th8[6]), float(th8[7]))

    if not z_act:
        tz = (0.0, 0.0)
    g_glob_2b, g_list = _build_g_list(theta, tz, wls, wrs, z_act)
    p_list, a_list, p_bg, a_bg, specs = _fit_kronecker_inner_fast(
        v6_fl, g_list, A_list, AT_list, w_noise, fl, p_list, a_list, p_bg, a_bg,
        P_POL_42, P_POL_42_T, N_B, max_iter=18, tol=1e-6,
    )
    Vh = np.zeros((6, 2 * N_B), dtype=np.float64)
    for i in range(m):
        Vh += np.outer(P_POL_42 @ p_list[i], g_list[i] * specs[i])
    if has_noise:
        Vh += np.outer(P_POL_42 @ p_bg, a_bg * w_noise)
    Vh += fl
    L_data = _loss_norm(Vh)
    pen = 0.5 * MU_COS6 * float(theta @ (OMEGA_COS6 @ theta)) + 0.5 * MU_ZONE_TILT * (tz[0] ** 2 + tz[1] ** 2)
    return {
        "J": L_data + pen, "L_data": L_data, "theta": theta, "theta_zone": tz,
        "g_2b": g_glob_2b, "V_hat": Vh, "z_glob": z_glob,
        "p_by_k": {k: p_list[i].copy() for i, k in enumerate(S)},
        "a_by_k": {k: a_list[i].copy() for i, k in enumerate(S)},
        "pol6_by_k": {k: (P_POL_42 @ p_list[i]).copy() for i, k in enumerate(S)},
        "p_bg": p_bg.copy(), "a_bg": a_bg,
    }


# =============================================================================
# 2. `C1` PHASE-WRAP-INVARIANT `d_asin` + `d_dop` + RESIDUAL SUBSET WITNESS
# =============================================================================
def compute_subset_spatial_witness(
    v6: np.ndarray,
    vh_base: np.ndarray,
    fl: float,
    ka: int,
    k_sub: int,
    dk_sub: int,
    other_guard: np.ndarray,
    key_h_band: np.ndarray,
    h1_band: Dict[int, int],
    midi_lo: int,
    n_b: int,
    n_frames: int = 4,
    t_span: Optional[float] = None,
) -> Dict[str, Any]:
    """Exact degree-`0`, `L<->R` symmetric (`< 1e-12`) spatial contrast for `(ka, k_sub)`."""
    ki_a = ka - midi_lo
    fl2 = max(2.0 * fl, 1e-30)
    tots_a = {}
    for h in range(1, 8):
        bj = int(key_h_band[ki_a, h - 1])
        if bj >= 0:
            tots_a[h] = float(v6[0, bj] + v6[1, bj])
    e_max = max(tots_a.values()) if tots_a else 0.0
    # Compute coprime reference `e_cop` strictly over `{1, 5, 7}` so a loud un-admitted `+12/+19` child
    # (e.g. `h3 = k+19`) cannot inflate `thr_e` and drop `h5`/`h7` (`#11` selftest catch!).
    cop_vals = [tots_a[h] for h in (1, 5, 7) if h in tots_a]
    e_cop = max(cop_vals) if cop_vals else e_max
    thr_cop = 0.03 * max(e_cop, fl2)

    # Prefer `gcd(h, 6) == 1` (`{1, 5, 7}`) whenever >= 1 valid band survives;
    # fall back to adding `h = 3` only if `b_base` is empty (or `< 2` with `h3 <= 0.5 * h1` so a loud
    # un-admitted `+19` fifth cannot hijack `h1`!) and `dk_sub != 19`.
    b_base: List[int] = []
    for h in (1, 5, 7):
        bj = int(key_h_band[ki_a, h - 1])
        if bj >= 0 and tots_a.get(h, 0.0) >= thr_cop and not bool(other_guard[bj]):
            b_base.append(bj)
    if len(b_base) < 2 and dk_sub != 19:
        bj3 = int(key_h_band[ki_a, 2])
        h1_e = tots_a.get(1, 0.0)
        h3_e = tots_a.get(3, 0.0)
        h3_safe = (len(b_base) == 0) or (h1_e > fl2 and h3_e <= 0.5 * h1_e)
        if bj3 >= 0 and h3_safe and h3_e >= thr_cop and not bool(other_guard[bj3]) and bj3 not in b_base:
            b_base.append(bj3)
    if not b_base:
        b_base = [int(h1_band[ka])]

    def _band_ild_dop(bj: int) -> Tuple[float, float, float]:
        v = v6[:, bj]
        tot = float(v[0] + v[1])
        if tot < fl2:
            return 0.0, 0.0, 0.0
        s0 = (float(v[0]) - float(v[1])) / tot
        s1 = (float(v[2]) - float(v[3])) / tot
        s2 = (float(v[4]) - float(v[5])) / tot
        ild = float(np.clip(s0, -1.0, 1.0))
        dop = float(np.clip(math.sqrt(s0 * s0 + s1 * s1 + s2 * s2), 0.0, 1.0))
        return ild, dop, tot

    w_sum = 0.0
    ild_acc = 0.0
    dop_acc = 0.0
    dops: List[float] = []
    ilds_b: List[float] = []
    for bj in b_base:
        il, dp, tt = _band_ild_dop(bj)
        w_sum += tt
        ild_acc += tt * il
        dop_acc += tt * dp
        if tt >= fl2:
            dops.append(dp)
            ilds_b.append(il)
    if w_sum > fl2:
        ild_base = float(np.clip(ild_acc / w_sum, -1.0, 1.0))
        dop_base = float(np.clip(dop_acc / w_sum, 0.0, 1.0))
    else:
        ild_base = 0.0
        dop_base = 0.0
    anchor_ild_spread = max((abs(x - ild_base) for x in ilds_b), default=0.0) if len(ilds_b) >= 2 else 0.0

    b_s = int(h1_band[k_sub])
    ild_s, dop_s, tot_s = _band_ild_dop(b_s)
    if tot_s < fl2:
        return {
            "d_asin": 0.0, "d_asin_raw": 0.0, "d_asin_res": 0.0, "d_dop": 0.0,
            "ild_base": ild_base, "ild_s": ild_s, "dop_base": dop_base, "c_dom": 0, "tot_s_rel": 0.0,
            "anchor_ild_spread": anchor_ild_spread, "n_base": len(ilds_b),
        }

    # Exact `L <-> R` symmetric dominant-ear tie-break (`#333 Q4`, `#335 #1`)
    res_l = max(float(v6[0, b_s] - vh_base[0, b_s]), 0.0)
    res_r = max(float(v6[1, b_s] - vh_base[1, b_s]), 0.0)
    bg_l = max(float(v6[0, n_b + b_s]), fl)
    bg_r = max(float(v6[1, n_b + b_s]), fl)
    diff_ild = ild_s - ild_base
    if abs(diff_ild) > 1e-12:
        c_dom = 0 if diff_ild > 0.0 else 1
    else:
        snr_l = res_l / bg_l
        snr_r = res_r / bg_r
        c_dom = 0 if snr_l >= snr_r else 1

    d_asin_raw = abs(math.asin(ild_s) - math.asin(ild_base))

    # Regularized post-subtraction residual `d_asin_res` (diagnostic only, Entry 048a `R1` —
    # damped denominator eliminates `±pi/2` half-wave clamping blowup; `d_asin` uses clean `d_asin_raw`!).
    res_dom = res_l if c_dom == 0 else res_r
    bg_dom = bg_l if c_dom == 0 else bg_r
    vh_dom = float(vh_base[c_dom, b_s])
    vh_tot = float(vh_base[0, b_s] + vh_base[1, b_s])
    res_tot = res_l + res_r
    if (res_dom >= 2.0 * vh_dom) and (res_dom / bg_dom >= 4.0) and (res_tot >= fl2):
        ild_res = float(np.clip((res_l - res_r) / (res_tot + 0.5 * vh_tot + fl2), -1.0, 1.0))
        d_asin_res = abs(math.asin(ild_res) - math.asin(ild_base))
    else:
        d_asin_res = 0.0

    d_asin = d_asin_raw

    # Bracketing `d_dop` on per-band DoP (`#332 #2`, `#333 Q2`)
    if len(dops) >= 2:
        d_dop = max(0.0, dop_s - max(dops), min(dops) - dop_s)
    elif len(dops) == 1:
        d_dop = abs(dop_s - dops[0])
    else:
        d_dop = 0.0

    # Unconditional short-span / single-frame `d_dop` disable (Entry 048a `R2`; no `dop_base` bypass!).
    eff_t_span = (0.42 if n_frames >= 3 else 0.0) if t_span is None else float(t_span)
    if n_frames < 3 or eff_t_span < 0.18:
        d_dop = 0.0

    return {
        "d_asin": float(d_asin),
        "d_asin_raw": float(d_asin_raw),
        "d_asin_res": float(d_asin_res),
        "d_dop": float(d_dop),
        "ild_base": float(ild_base),
        "ild_s": float(ild_s),
        "dop_base": float(dop_base),
        "c_dom": int(c_dom),
        "tot_s_rel": float(tot_s / max(e_max, fl2)),
        "anchor_ild_spread": float(anchor_ild_spread),
        "n_base": int(len(ilds_b)),
    }


# =============================================================================
# 3. `42`-NULL ZERO-SHOT SYNTHETIC CALIBRATION (`0` REAL AUDIO!)
# =============================================================================
def _synth_mod_null_s3(kind: str, pitch: int, sr: int, rng: np.random.Generator, phase: float = 0.0) -> np.ndarray:
    """Deterministic `16` extra stereo modulation nulls (`0` real audio touched!)."""
    b1 = load_frozen_b1(verify_sha=False)
    FS_REF = float(b1.FS_REF)
    f0 = float(b1.midi_to_hz(pitch))
    n = int(0.80 * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    out = np.zeros((n, 2), dtype=np.float64)

    if kind == "stereo_chorus_wide":
        B = 3.5e-4
        # ±12 ct -> ~0.7% freq dev around 2.5 ms delay at 1.1 Hz LFO
        d_l = 0.0025 + 0.0010 * np.sin(2.0 * math.pi * 1.1 * t)
        d_r = 0.0025 - 0.0010 * np.sin(2.0 * math.pi * 1.1 * t + 0.7)
        for h in range(1, 24):
            fh = h * f0 * math.sqrt(1.0 + B * h * h)
            if fh >= 12500.0:
                break
            ph = rng.uniform(0.0, 6.283185307179586)
            amp = 1.0 / (float(h) ** 1.05)
            out[:, 0] += amp * (0.60 * np.sin(2.0 * math.pi * fh * t + ph) + 0.60 * np.sin(2.0 * math.pi * fh * (t - d_l) + ph))
            out[:, 1] += amp * (0.60 * np.sin(2.0 * math.pi * fh * t + ph) + 0.60 * np.sin(2.0 * math.pi * fh * (t - d_r) + ph))
    elif kind == "stereo_autopan_full":
        mono = np.zeros(n, dtype=np.float64)
        for h in range(1, 20):
            fh = h * f0
            if fh >= 12500.0:
                break
            mono += (1.0 / (float(h) ** 1.0)) * np.sin(2.0 * math.pi * fh * t + rng.uniform(0.0, 6.283185307179586))
        pan = 0.5 * (1.0 + np.sin(2.0 * math.pi * 5.5 * t + phase))  # [0, 1] full-depth
        ang = 0.5 * math.pi * pan
        out[:, 0] = mono * np.cos(ang)
        out[:, 1] = mono * np.sin(ang)
    elif kind == "stereo_phaser_6":
        mono = np.zeros(n, dtype=np.float64)
        for h in range(1, 24):
            fh = h * f0
            if fh >= 12500.0:
                break
            mono += (1.0 / (float(h) ** 0.95)) * np.sin(2.0 * math.pi * fh * t + rng.uniform(0.0, 6.283185307179586))
        # Static 6-stage all-pass stereo phaser (`|H_L(f)| === |H_R(f)|`, strong `(M-S, Q+-Q-)` phase rotation!)
        # blended (`0.75` all-pass + `dry=0.25`, max notch `-6 dB`) with offset notch frequencies.
        # (Caveat `#343`: slow `0.5-1 Hz` swept 50/50 phasers can reach `d_asin ~ 0.60`, bounded by `pass_ch` comb guard.)
        def _ap6(x: np.ndarray, freqs: Tuple[float, ...]) -> np.ndarray:
            y = x.copy()
            for fc in freqs:
                wc = math.pi * fc / float(sr)
                a = (1.0 - math.tan(wc)) / max(1.0 + math.tan(wc), 1e-9)
                y = signal.lfilter([-a, 1.0], [1.0, -a], y)
            return 0.75 * y + 0.25 * x
        out[:, 0] = _ap6(mono, (400.0, 680.0, 1100.0, 1750.0, 2600.0, 3800.0))
        out[:, 1] = _ap6(mono, (460.0, 780.0, 1260.0, 2000.0, 2980.0, 4350.0))
    else:
        raise ValueError(f"Unknown mod null kind: {kind}")

    pk = max(float(np.max(np.abs(out))), 1e-12)
    return out * (FS_REF * 0.08 / pk)


def calibrate_g02s3_zero_shot(bank: Any) -> Dict[str, Any]:
    """Calibrate `G02-S3a` strictly on `42` deterministic synthetic nulls (`0` real audio!).

    Preserves `B1`'s exact `26`-null base thresholds (`tau_card..tau_mod_eo`) so `C0` matches
    frozen `B1` bit-cleanly, and computes `(tau_asin_r, tau_dop_r, tau_r2_w2_ch, tau_r34_w2_ch)`
    across all `42` nulls filtered on `tb1 >= 3.5` AND `tot(b_s) >= 0.03 * e_max`.
    """
    t0 = time.perf_counter()
    b1 = load_frozen_b1(verify_sha=True)
    cal_b1 = b1.calibrate_s3_zero_shot(bank)
    cal = dict(cal_b1)
    cal["A_k_T"] = {k: np.ascontiguousarray(v.T) for k, v in cal["A_k"].items()}

    N_B = int(b1.N_B)
    MIDI_LO = int(b1.MIDI_LO)
    MIDI_HI = int(b1.MIDI_HI)
    A_k = cal["A_k"]
    A_k_T = cal["A_k_T"]
    bmask_harm = cal["bmask_harm"]
    key_h_band = cal["key_h_band"]
    h1_band = cal["h1_band"]
    empty_guard = np.zeros(2 * N_B, dtype=bool)
    ones_2b = np.ones(2 * N_B, dtype=np.float64)

    base_specs = [
        ("dark", 24), ("dark", 40), ("dark", 72), ("dark", 108),
        ("bright_saw", 36), ("bright_saw", 45), ("bright_saw", 57),
        ("pickup_comb", 40), ("pickup_comb", 45), ("pickup_comb", 52),
        ("stiff_chorus", 40), ("stiff_chorus", 52),
        ("pwm_sweep", 52), ("tube5_single", 52),
        ("mallet_thump", 64),
        ("stiff_stereo", 28), ("stiff_stereo", 40), ("stiff_stereo", 48),
        ("b3_4gt8", 40), ("b3_4gt8", 45), ("b3_4gt8", 52),
        ("vibrato35", 48), ("vibrato35", 62),
        ("pick_noise", 45), ("formant_h3", 48), ("hollow", 43),
    ]
    ext_specs: List[Tuple[str, int, float]] = []
    for k in (36, 48, 60, 72):
        ext_specs.append(("stereo_chorus_wide", k, 0.0))
    for k in (36, 48, 60, 67, 72):
        for ph in (0.0, 0.5 * math.pi):
            ext_specs.append(("stereo_autopan_full", k, ph))
    for k in (42, 60):
        ext_specs.append(("stereo_phaser_6", k, 0.0))

    c_pts = np.array([int(t * bank.sr) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
    rng_base = np.random.default_rng(20261218)
    rng_ext = np.random.default_rng(20261219)

    null_asin: List[float] = []
    null_dop_r2: List[float] = []
    null_r2_w2_ch: List[float] = []
    null_r34_w2_ch: List[float] = []
    null_top_asin: List[Tuple[float, str, int, int]] = []
    null_top_dop: List[Tuple[float, str, int]] = []

    all_items: List[Tuple[str, int, np.ndarray]] = []
    for kind, k1 in base_specs:
        all_items.append((kind, k1, b1._synth_null_note_s3(kind, k1, bank.sr, rng_base)))
    for kind, k1, ph in ext_specs:
        all_items.append((f"{kind}_p{ph:.1f}", k1, _synth_mod_null_s3(kind, k1, bank.sr, rng_ext, phase=ph)))

    for label, k1, wav in all_items:
        ex = bank.extract(wav, centers_samp=c_pts)
        v6 = np.mean(ex["V_mr"], axis=0)
        tb = np.median(ex["TBCR_db"], axis=0)
        fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
        w_noise = b1._build_frame_w_noise(v6)
        fit1 = fit_kronecker_g02s3(v6, [k1], A_k, A_k_T, w_noise, fl, b1, n_outer=3, mm_per_outer=10)
        for dk_sub in (12, 19, 24):
            k_sub = k1 + dk_sub
            if k_sub > MIDI_HI:
                continue
            if float(tb[k_sub - MIDI_LO, 0]) < 3.5:
                continue
            w_sp = compute_subset_spatial_witness(
                v6, fit1["V_hat"], fl, k1, k_sub, dk_sub, empty_guard, key_h_band, h1_band, MIDI_LO, N_B, n_frames=len(c_pts),
            )
            if w_sp["tot_s_rel"] < 0.03:
                continue
            null_asin.append(w_sp["d_asin"])
            null_top_asin.append((w_sp["d_asin"], label, k1, dk_sub))
            if dk_sub == 12:
                null_dop_r2.append(w_sp["d_dop"])
                null_top_dop.append((w_sp["d_dop"], label, k1))
            # Calibrate single-channel `dw2_ch` strictly on `c_dom` (`#335 #4d`)
            fit_o = fit_kronecker_g02s3(v6, [k1, k_sub], A_k, A_k_T, w_noise, fl, b1, theta_init=fit1["theta"], warm_fit=fit1, n_outer=3, mm_per_outer=10)
            fit1_frz = fit_kronecker_g02s3(v6, [k1], A_k, A_k_T, w_noise, fl, b1, fixed_theta=fit_o["theta"], warm_fit=fit1)
            damp_o = max(1.0, fit1_frz["L_data"] / 2.0)
            m_pair = np.zeros(2 * N_B, dtype=bool)
            m_pair[:N_B] = bmask_harm[k1][:N_B] | bmask_harm[k_sub][:N_B]
            c_dom = int(w_sp["c_dom"])
            dw2_ch = _eval_single_ch_dw2(v6, fit1_frz["V_hat"], fit_o["V_hat"], fl, m_pair, c_dom, 1.0, damp_o)
            if dk_sub == 12:
                null_r2_w2_ch.append(dw2_ch)
            else:
                null_r34_w2_ch.append(dw2_ch)

    null_top_asin.sort(reverse=True)
    null_top_dop.sort(reverse=True)
    max_asin = float(max(null_asin)) if null_asin else 0.0
    max_dop = float(max(null_dop_r2)) if null_dop_r2 else 0.0
    max_r2_ch = float(max(null_r2_w2_ch)) if null_r2_w2_ch else 0.0
    max_r34_ch = float(max(null_r34_w2_ch)) if null_r34_w2_ch else 0.0

    # Short-span (`130 ms`, `3`-pt, `4`-phase) `stereo_autopan_full` calibration for `t_span < 0.18 s` (Entry 048a `R2`)
    c_pts_sh = np.array([int(t * bank.sr) for t in (0.025, 0.0725, 0.120)], dtype=np.int64)
    wb_sh = (0, int(0.13 * bank.sr))
    t_span_sh = float(c_pts_sh[-1] - c_pts_sh[0]) / float(bank.sr)
    rng_sh = np.random.default_rng(20261220)
    null_asin_sh: List[float] = []
    null_top_asin_sh: List[Tuple[float, str, int, int]] = []
    for k_ap in (36, 48, 60, 67, 72):
        for ph_ap in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            wav_ap = _synth_mod_null_s3("stereo_autopan_full", k_ap, bank.sr, rng_sh, phase=ph_ap)
            ex_ap = bank.extract(wav_ap, centers_samp=c_pts_sh, win_bounds=wb_sh)
            v6_ap = np.mean(ex_ap["V_mr"], axis=0)
            tb_ap = np.median(ex_ap["TBCR_db"], axis=0)
            fl_ap = max(float(np.mean(v6_ap)) * 1e-4, 1e-30)
            for dk_sub in (12, 19, 24):
                k_sub = k_ap + dk_sub
                if k_sub > MIDI_HI or float(tb_ap[k_sub - MIDI_LO, 0]) < 3.5:
                    continue
                ws_ap = compute_subset_spatial_witness(
                    v6_ap, np.zeros_like(v6_ap), fl_ap, k_ap, k_sub, dk_sub, empty_guard,
                    key_h_band, h1_band, MIDI_LO, N_B, n_frames=len(c_pts_sh), t_span=t_span_sh,
                )
                if ws_ap["tot_s_rel"] < 0.03:
                    continue
                null_asin_sh.append(ws_ap["d_asin_raw"])
                null_top_asin_sh.append((ws_ap["d_asin_raw"], f"autopan_sh_p{ph_ap:.2f}", k_ap, dk_sub))
    null_top_asin_sh.sort(reverse=True)
    max_asin_sh = float(max(null_asin_sh)) if null_asin_sh else 0.0

    # Strictly `max * 1.25` zero-shot calibration (no hand-lowering below null max!)
    tau_asin_r = max(0.40, max_asin * 1.25)
    tau_asin_short = max(tau_asin_r, max_asin_sh * 1.25)
    tau_dop_r = max(0.32, max_dop * 1.25)
    tau_r2_w2_ch = max(0.10, max_r2_ch * 1.25)
    tau_r34_w2_ch = max(0.11, max_r34_ch * 1.25)

    cal.update({
        "n_nulls_total": len(all_items),
        "n_nulls_short_autopan": 20,
        "tau_asin_r": round(tau_asin_r, 5),
        "tau_asin_short": round(tau_asin_short, 5),
        "tau_dop_r": round(tau_dop_r, 5),
        "tau_r2_w2_ch": round(tau_r2_w2_ch, 5),
        "tau_r34_w2_ch": round(tau_r34_w2_ch, 5),
        "null42_max_asin": round(max_asin, 5),
        "null20sh_max_asin": round(max_asin_sh, 5),
        "null42_max_dop_r2": round(max_dop, 5),
        "null42_max_r2_w2_ch": round(max_r2_ch, 5),
        "null42_max_r34_w2_ch": round(max_r34_ch, 5),
        "null42_top3_asin": [(round(a, 4), lb, k1, dk) for a, lb, k1, dk in null_top_asin[:3]],
        "null20sh_top3_asin": [(round(a, 4), lb, k1, dk) for a, lb, k1, dk in null_top_asin_sh[:3]],
        "null42_top3_dop": [(round(d, 4), lb, k1) for d, lb, k1 in null_top_dop[:3]],
        "cal_g02s3_wall_s": round(time.perf_counter() - t0, 2),
    })
    return cal


def calibrate_s3_zero_shot(bank: Any) -> Dict[str, Any]:
    return calibrate_g02s3_zero_shot(bank)


def _eval_single_ch_dw2(
    v6: np.ndarray,
    vh_base: np.ndarray,
    vh_try: np.ndarray,
    fl: float,
    m_pair: np.ndarray,
    c: int,
    sqrt_card: float,
    damp_o: float,
) -> float:
    """Single-ear `beta=0.5` focused gain normalized strictly by channel `c`'s `z_glob_c` (`#335 #4d`)."""
    vc_fl = np.maximum(v6[c] + fl, 1e-30)
    svc = np.sqrt(vc_fl)
    sh1 = np.sqrt(np.maximum(vh_base[c, m_pair], 1e-30))
    sh2 = np.sqrt(np.maximum(vh_try[c, m_pair], 1e-30))
    sv_m = svc[m_pair]
    b1_c = 2.0 * ((sv_m - sh1) ** 2) / sh1
    b2_c = 2.0 * ((sv_m - sh2) ** 2) / sh2
    z_glob_c = max(float(np.sum(svc)), 1e-30)
    zf_c = max(float(np.sum(sv_m)), 0.02 * z_glob_c / max(sqrt_card, 1.0))
    return max(0.0, float(np.sum(b1_c - b2_c)) / zf_c) / max(damp_o, 1.0)


def _eval_single_ch_df_dt(
    v6: np.ndarray,
    vh_base: np.ndarray,
    vh_try: np.ndarray,
    fl: float,
    u_mask: np.ndarray,
    c: int,
    sqrt_card: float,
) -> Tuple[float, float]:
    """Single-ear `beta=0.5` `(df_s, dt_s)` for binaural-unmasked Step 2 candidates (`#331 #3`, `#335 #3`)."""
    vc_fl = np.maximum(v6[c] + fl, 1e-30)
    svc = np.sqrt(vc_fl)
    sv_m = svc[u_mask]
    sh1 = np.sqrt(np.maximum(vh_base[c, u_mask], 1e-30))
    sh2 = np.sqrt(np.maximum(vh_try[c, u_mask], 1e-30))
    b1_c = 2.0 * ((sv_m - sh1) ** 2) / sh1
    b2_c = 2.0 * ((sv_m - sh2) ** 2) / sh2
    gains = np.maximum(b1_c - b2_c, 0.0)
    z_glob_c = max(float(np.sum(svc)), 1e-30)
    zf_c = max(float(np.sum(sv_m)), 0.02 * z_glob_c / max(sqrt_card, 1.0))
    g_sum = float(np.sum(gains))
    df_s = g_sum / zf_c
    dt_s = (g_sum - (float(np.max(gains)) if gains.size > 1 else 0.0)) / zf_c
    return df_s, dt_s


# =============================================================================
# 4. `G02-S3a` ZERO-SHOT `88`-KEY FRAME SOLVER (`infer_frame_g02s3a`)
# =============================================================================
def infer_frame_g02s3a(
    v6: np.ndarray,
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    cal: Dict[str, Any],
    max_poly: Optional[int] = None,
    h1_is_peak: Optional[np.ndarray] = None,
    mod_band_db: Optional[np.ndarray] = None,
    async_novelty: Optional[Set[int]] = None,
    async_sub_witness: Optional[Set[int]] = None,
    cfg: Optional[S3aConfig] = None,
    n_frames: int = 4,
    t_span: Optional[float] = None,
    step1_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
    """Zero-shot `88`-key acoustic frame solver with Entry 048a `C0..C3` ablation flags."""
    b1 = load_frozen_b1(verify_sha=False)
    if cfg is None:
        cfg = S3aConfig()
    c2a = bool(cfg.use_c2 or cfg.use_c2a)
    c2b = bool(cfg.use_c2 or cfg.use_c2b)
    eff_t_span = (0.42 if n_frames >= 3 else 0.0) if t_span is None else float(t_span)
    eff_max_poly = int(max_poly) if max_poly is not None else int(cfg.max_poly)

    N_B = int(b1.N_B)
    MIDI_LO = int(b1.MIDI_LO)
    MIDI_HI = int(b1.MIDI_HI)
    N_KEYS = int(b1.N_KEYS)
    ALL_PITCHES = b1.ALL_PITCHES

    A_k = cal["A_k"]
    A_k_T = cal.get("A_k_T") or {k: np.ascontiguousarray(v.T) for k, v in A_k.items()}
    bmask_harm = cal["bmask_harm"]
    bmask_guard = cal["bmask_guard"]
    h1_band = cal["h1_band"]
    key_h_band = cal["key_h_band"]
    flat_h1 = float(cal["flat_floor_h1"])
    tau_card = float(cal["tau_card"])
    tau_foc = float(cal["tau_foc_soft"])
    tau_trim = float(cal["tau_trim_soft"])
    tau_r2_s1 = float(cal["tau_r2_s1"])
    tau_r2_w2 = float(cal["tau_r2_w2"])
    tau_r34_s1 = float(cal["tau_r34_s1"])
    tau_r34_w2 = float(cal["tau_r34_w2"])
    tau_pol_eo = float(cal["tau_pol_eo"])
    tau_mod_eo = float(cal["tau_mod_eo"])
    tau_asin_r = float(cal.get("tau_asin_r", 0.45))
    tau_asin_short = float(cal.get("tau_asin_short", max(tau_asin_r, 0.90)))
    tau_asin_eff = tau_asin_r if (n_frames >= 3 and eff_t_span >= 0.18) else tau_asin_short
    tau_dop_r = float(cal.get("tau_dop_r", 0.50))
    tau_r2_w2_ch = float(cal.get("tau_r2_w2_ch", 0.12))
    tau_r34_w2_ch = float(cal.get("tau_r34_w2_ch", 0.14))

    scores = np.full(N_KEYS, -1.0, dtype=np.float64)
    fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
    w_noise = b1._build_frame_w_noise(v6)
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    tot_b = v6[0, N_B:] + v6[1, N_B:]
    is_pk = np.ones(N_KEYS, dtype=bool) if h1_is_peak is None else np.asarray(h1_is_peak, dtype=bool)
    async_set = async_novelty if async_novelty is not None else set()
    async_sub_set = async_sub_witness if async_sub_witness is not None else set()
    ones_2b = np.ones(2 * N_B, dtype=np.float64)

    ct_err = np.zeros(N_KEYS, dtype=np.float64)
    for ki, k in enumerate(ALL_PITCHES):
        fp = float(f_peak_h1[ki])
        ct_err[ki] = 1200.0 * math.log2(max(fp, 1.0) / float(b1.midi_to_hz(k))) if fp > 0.0 else 0.0

    # Step 0 + Step 1 (identical across C0..C4 -> cacheable bit-identically across ablation cells!)
    h1_powers = p_raw_db[:, 0]
    tb_h1 = tbcr_db[:, 0]
    p_frame_max = float(np.max(p_raw_db[:, :4]))

    if step1_cache is not None and "done" in step1_cache:
        feasible = list(step1_cache["feasible"])
        h1_pass = step1_cache["h1_pass"]
        if not feasible or step1_cache["empty"]:
            return [], scores, step1_cache["best_fit1"]
        best_k1 = int(step1_cache["best_k1"])
        best_fit1 = {
            **step1_cache["best_fit1"],
            "p_by_k": {k: v.copy() for k, v in step1_cache["best_fit1"]["p_by_k"].items()},
            "a_by_k": {k: v.copy() for k, v in step1_cache["best_fit1"]["a_by_k"].items()},
            "pol6_by_k": {k: v.copy() for k, v in step1_cache["best_fit1"]["pol6_by_k"].items()},
        }
    else:
        feasible = []
        h1_pass = np.zeros(N_KEYS, dtype=bool)
        for ki, k in enumerate(ALL_PITCHES):
            p_ref = float(np.max(p_raw_db[ki, 1:4]))
            h1_rel = float(h1_powers[ki] - p_ref) if p_ref > -190.0 else 0.0
            if k >= 97:
                ok_tonal = (tb_h1[ki] >= 12.0) and (h1_powers[ki] >= p_frame_max - 18.0)
            else:
                odd_vals = [float(tbcr_db[ki, hi]) for hi in (0, 2, 4) if tbcr_db[ki, hi] > -19.0]
                odd_med = float(np.median(odd_vals)) if odd_vals else -20.0
                n_real_h = sum(1 for hi in range(6) if tbcr_db[ki, hi] >= 7.5 and p_raw_db[ki, hi] >= p_frame_max - 36.0)
                ok_tonal = (
                    (tb_h1[ki] >= 10.0 and odd_med >= 8.0 and n_real_h >= 2)
                    or (tb_h1[ki] >= 7.5 and n_real_h >= 3 and h1_rel >= -10.0 and h1_powers[ki] >= p_frame_max - 25.0)
                    or (tb_h1[ki] >= 12.0 and n_real_h >= 2 and h1_powers[ki] >= p_frame_max - 25.0)
                    or (tb_h1[ki] >= 12.0 and h1_rel >= -8.0 and h1_powers[ki] >= p_frame_max - 3.0)
                )
            if ok_tonal:
                feasible.append(k)
            if (h1_rel >= flat_h1) and (tb_h1[ki] >= 6.0):
                h1_pass[ki] = True

        if not feasible:
            if step1_cache is not None:
                step1_cache.update({"done": True, "feasible": [], "h1_pass": h1_pass, "empty": True, "best_fit1": None})
            return [], scores, None

        v_tot_sum = max(float(np.sum(tot_h)), 1e-30)
        pre_rank: List[Tuple[float, int]] = []
        for k in feasible:
            ki = k - MIDI_LO
            if not h1_pass[ki]:
                continue
            cov = float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum
            pre_rank.append((cov + 0.05 * max(0.0, (h1_powers[ki] - p_frame_max + 25.0) / 25.0), k))
        if not pre_rank:
            pre_rank = [(float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum, k) for k in feasible]
        pre_rank.sort(reverse=True)
        cand_s1 = [k for _, k in pre_rank[:14]]
        best_k1 = cand_s1[0]
        best_fit1 = None
        best_J1 = float("inf")
        for k in cand_s1:
            fk = fit_kronecker_g02s3(v6, [k], A_k, A_k_T, w_noise, fl, b1, n_outer=3, mm_per_outer=10, use_zone_eq=False)
            if fk["J"] < best_J1:
                best_J1 = fk["J"]
                best_k1 = k
                best_fit1 = fk
        assert best_fit1 is not None

        fit0 = fit_kronecker_g02s3(v6, [], A_k, A_k_T, w_noise, fl, b1, fixed_theta=np.zeros(6, dtype=np.float64), use_zone_eq=False)
        is_empty = (fit0["J"] - best_fit1["J"]) / max(fit0["L_data"], 0.08) < 0.05
        if step1_cache is not None:
            step1_cache.update({"done": True, "feasible": list(feasible), "h1_pass": h1_pass, "empty": is_empty, "best_k1": best_k1, "best_fit1": best_fit1})
        if is_empty:
            return [], scores, best_fit1

    feasible_set = set(feasible)
    S: List[int] = [best_k1]
    fit_S = best_fit1
    scores[best_k1 - MIDI_LO] = 1.0

    def _fit(S_arg: List[int], **kw: Any) -> Dict[str, Any]:
        return fit_kronecker_g02s3(v6, S_arg, A_k, A_k_T, w_noise, fl, b1, use_zone_eq=cfg.use_c4_eq, **kw)

    def _has_own_u_coal(ki_p: int, p_up: float) -> bool:
        for hi in (4, 6, 10):
            if float(tbcr_db[ki_p, hi]) >= 12.0 and float(p_raw_db[ki_p, hi] - p_up) >= -18.0:
                return True
        return False

    def _matches_imd_peak(ki_p: int, k_oct: int, k_5th: int, p_up: float) -> bool:
        cap_db = -12.0 if cfg.use_c3 else -18.0
        if float(p_raw_db[ki_p, 0]) >= (p_up + cap_db) or _has_own_u_coal(ki_p, p_up):
            return False
        fp_lo, fp_oct, fp_5th = float(f_peak_h1[ki_p]), float(f_peak_h1[k_oct - MIDI_LO]), float(f_peak_h1[k_5th - MIDI_LO])
        if fp_lo <= 0.0 or fp_oct <= 0.0 or fp_5th <= 0.0:
            return False
        f_true = 0.5 * fp_oct
        err_true = abs(fp_lo - f_true)
        for f_imd in (fp_5th - fp_oct, 2.0 * fp_oct - fp_5th):
            if abs(f_imd - f_true) < 0.0020 * fp_lo:
                continue
            err_imd = abs(fp_lo - f_imd)
            if err_imd < 0.45 * err_true and err_imd <= max(0.45, 0.004 * fp_lo):
                return True
        return False

    def _is_fifth_imd_ghost(k_lo: int, active_S: List[int]) -> bool:
        k_oct, k_5th = k_lo + 12, k_lo + 19
        if k_oct not in active_S or k_5th not in active_S:
            return False
        ki = k_lo - MIDI_LO
        p_up = max(float(p_raw_db[k_oct - MIDI_LO, 0]), float(p_raw_db[k_5th - MIDI_LO, 0]))
        if _has_own_u_coal(ki, p_up):
            return False
        return (float(p_raw_db[ki, 0]) < (p_up - 32.0)) or _matches_imd_peak(ki, k_oct, k_5th, p_up)

    def _other_guard_mask(ka: int, active_base: List[int]) -> np.ndarray:
        s_other = np.zeros(N_B, dtype=bool)
        for ko in active_base:
            if ko != ka:
                s_other |= bmask_guard[ko][:N_B]
        return s_other

    def _subset_pair_mask(ka: int, k_sub: int, s_other: np.ndarray) -> np.ndarray:
        m_pair = np.zeros(2 * N_B, dtype=bool)
        m_pair[:N_B] = (bmask_harm[ka][:N_B] | bmask_harm[k_sub][:N_B]) & (~s_other)
        b1_sub = h1_band[k_sub]
        if not s_other[b1_sub]:
            m_pair[b1_sub] = True
        return m_pair

    def _active_ct_ref(active_S: List[int]) -> float:
        vals = [ct_err[ka - MIDI_LO] for ka in active_S if is_pk[ka - MIDI_LO]]
        if not vals:
            vals = [ct_err[ka - MIDI_LO] for ka in active_S]
        return float(np.clip(np.median(vals), -35.0, 35.0))

    def _eval_subset_gate(
        k_sub: int,
        base_S: List[int],
        fit_base_orig: Dict[str, Any],
        fit_base_frz: Dict[str, Any],
        fit_with_sub: Dict[str, Any],
        b1_vec: np.ndarray,
        b2_vec: np.ndarray,
        damp_o: float,
        dj_o: float,
        sqrt_c_base: float,
    ) -> Tuple[bool, float]:
        """Unified symmetric `r in {2,3,4}` subset gate for Step 2 & Step 5 (`C0` vs `C1`)."""
        parents = [ka for ka in base_S if (k_sub - ka) in (12, 19, 24)]
        if not parents:
            return True, dj_o
        if not cfg.use_c1:
            ka = parents[0]
            dk_sub = k_sub - ka
            s_other = _other_guard_mask(ka, base_S)
            m_pair = _subset_pair_mask(ka, k_sub, s_other)
            if not np.any(m_pair):
                return False, -1.0
            zf_w2 = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair]))), 0.02 * fit_base_orig["z_glob"] / sqrt_c_base)
            dw2 = max(0.0, float(np.sum(b1_vec[m_pair] - b2_vec[m_pair])) / zf_w2) / damp_o
            if dk_sub == 12:
                d_pol_eo, mod_eo = b1._compute_eo_witnesses(v6, ka, key_h_band, mod_band_db)
                if k_sub in async_sub_set:
                    t_s1 = (0.14 * tau_r2_s1) / sqrt_c_base
                    t_w2 = 0.14 * tau_r2_w2
                elif k_sub in async_set or (d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo):
                    t_s1 = (0.45 * tau_r2_s1) / sqrt_c_base
                    t_w2 = 0.45 * tau_r2_w2
                else:
                    t_s1 = tau_r2_s1 / sqrt_c_base
                    t_w2 = tau_r2_w2
            else:
                t_s1 = (0.55 * tau_r34_s1 if (k_sub in async_set) else tau_r34_s1) / sqrt_c_base
                t_w2 = 0.55 * tau_r34_w2 if (k_sub in async_set) else tau_r34_w2
            return ((dj_o >= t_s1) and (dw2 >= t_w2)), min(dj_o - t_s1, dw2 - t_w2)

        # `C1_v2` (Entry 048a `R1`/`R2`): evaluate ALL parents, require passing against the STRICTEST parent.
        worst_margin = float("inf")
        all_pass = True
        b_s = int(h1_band[k_sub])
        pol_sub_fit = fit_with_sub["pol6_by_k"][k_sub]
        fit_ild_sub = _pol6_ild(pol_sub_fit)
        for ka in parents:
            dk_sub = k_sub - ka
            s_other = _other_guard_mask(ka, base_S)
            m_pair = _subset_pair_mask(ka, k_sub, s_other)
            if not np.any(m_pair):
                return False, -1.0
            zf_w2 = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair]))), 0.02 * fit_base_orig["z_glob"] / sqrt_c_base)
            dw2 = max(0.0, float(np.sum(b1_vec[m_pair] - b2_vec[m_pair])) / zf_w2) / damp_o
            w_sp = compute_subset_spatial_witness(
                v6, fit_base_frz["V_hat"], fl, ka, k_sub, dk_sub, s_other, key_h_band, h1_band, MIDI_LO, N_B,
                n_frames=n_frames, t_span=eff_t_span,
            )
            d_asin = float(w_sp["d_asin_raw"])
            d_dop = float(w_sp["d_dop"])
            c_dom = int(w_sp["c_dom"])
            ild_base = float(w_sp["ild_base"])
            pol_ka_sub = fit_with_sub["pol6_by_k"][ka]
            pol_ka_orig = fit_base_orig["pol6_by_k"][ka]
            fit_ild_ka = _pol6_ild(pol_ka_sub)
            fit_ild_ka_orig = _pol6_ild(pol_ka_orig)
            # Anchor-consistency comb guard (`#340`, Entry 048a `R2`): rejects chorus/phaser harmonic ILD swings
            anchor_ok = (abs(ild_base - fit_ild_ka_orig) <= 0.45) and (
                int(w_sp["n_base"]) < 2 or float(w_sp["anchor_ild_spread"]) <= 0.35
            )
            asin_sep_ok = (d_asin >= tau_asin_eff) and (eff_t_span >= 0.35 or anchor_ok)

            if dk_sub == 12:
                _, mod_eo = b1._compute_eo_witnesses(v6, ka, key_h_band, mod_band_db)
                spatial_sep = asin_sep_ok or (d_dop >= tau_dop_r) or (mod_eo >= tau_mod_eo)
                base_s1, base_w2, base_w2_ch = tau_r2_s1, tau_r2_w2, tau_r2_w2_ch
                if k_sub in async_sub_set:
                    t_s1 = (0.14 * base_s1) / sqrt_c_base
                    t_w2 = 0.14 * base_w2
                elif k_sub in async_set:
                    t_s1 = (0.45 * base_s1) / sqrt_c_base
                    t_w2 = 0.45 * base_w2
                elif spatial_sep:
                    t_s1 = (0.35 * base_s1) / sqrt_c_base
                    t_w2 = 0.35 * base_w2
                else:
                    t_s1 = base_s1 / sqrt_c_base
                    t_w2 = base_w2
            else:
                spatial_sep = asin_sep_ok
                base_s1, base_w2, base_w2_ch = tau_r34_s1, tau_r34_w2, tau_r34_w2_ch
                if k_sub in async_set:
                    t_s1 = (0.55 * base_s1) / sqrt_c_base
                    t_w2 = 0.55 * base_w2
                elif spatial_sep:
                    t_s1 = (0.40 * base_s1) / sqrt_c_base
                    t_w2 = 0.40 * base_w2
                else:
                    t_s1 = base_s1 / sqrt_c_base
                    t_w2 = base_w2

            pass_std = (dj_o >= t_s1) and (dw2 >= t_w2)
            # Channel-local cross-pan rescue (Entry 048a `R1`/`R2`): multi-harmonic fitted `pol6` + comb guard + post-sub SNR
            tb1_ch = float(v6[c_dom, b_s]) / max(float(v6[c_dom, N_B + b_s]), fl)
            res_ch_s = max(float(v6[c_dom, b_s] - fit_base_frz["V_hat"][c_dom, b_s]), 0.0)
            res_snr_ch = res_ch_s / max(float(v6[c_dom, N_B + b_s]), fl)
            dw2_ch = _eval_single_ch_dw2(v6, fit_base_frz["V_hat"], fit_with_sub["V_hat"], fl, m_pair, c_dom, sqrt_c_base, damp_o)
            sgn = 1.0 if c_dom == 0 else -1.0
            sd_joint = (fit_ild_sub - fit_ild_ka) * sgn
            sd_orig = (fit_ild_sub - fit_ild_ka_orig) * sgn
            signed_delta = min(sd_joint, sd_orig)
            d_asin_fit = min(
                abs(math.asin(fit_ild_sub) - math.asin(fit_ild_ka)),
                abs(math.asin(fit_ild_sub) - math.asin(fit_ild_ka_orig)),
            )
            ka_dom_sh = max(
                float(pol_ka_sub[c_dom]) / max(float(pol_ka_sub[0] + pol_ka_sub[1]), 1e-30),
                float(pol_ka_orig[c_dom]) / max(float(pol_ka_orig[0] + pol_ka_orig[1]), 1e-30),
            )
            t_s1_ch = (0.18 * base_s1) / sqrt_c_base
            ch_elig = (
                anchor_ok
                and (d_asin >= 1.20 * tau_asin_eff)
                and (tb1_ch >= 4.0)
                and (res_snr_ch >= 3.0)
                and (ka_dom_sh <= 0.55)
                and (signed_delta >= 0.40)
                and (d_asin_fit >= tau_asin_eff)
                and _passes_ear_dom(pol_sub_fit, c_dom, signed_delta)
            )
            pass_ch = ch_elig and (dj_o >= t_s1_ch) and (dw2_ch >= base_w2_ch)
            p_ok = pass_std or pass_ch
            m_p = max(min(dj_o - t_s1, dw2 - t_w2), min(dj_o - t_s1_ch, dw2_ch - base_w2_ch) if ch_elig else -1e9)
            if not p_ok:
                all_pass = False
            if m_p < worst_margin:
                worst_margin = m_p
        return all_pass, worst_margin

    # Step 2: Iterative Residual-Guided Active-Set Expansion (`|S| <= eff_max_poly`)
    while len(S) < eff_max_poly:
        vh_tot = fit_S["V_hat"][0, :N_B] + fit_S["V_hat"][1, :N_B]
        vh_tot_b = fit_S["V_hat"][0, N_B:] + fit_S["V_hat"][1, N_B:]
        res_pos = np.maximum(tot_h - vh_tot, 0.0)
        bg_post = np.maximum(np.maximum(tot_b - vh_tot_b, 0.02 * tot_b), 2.0 * fl)
        s_harm_mask = np.zeros(2 * N_B, dtype=bool)
        for ka in S:
            s_harm_mask |= bmask_guard[ka]

        if c2a:
            res_ch = [np.maximum(v6[c, :N_B] - fit_S["V_hat"][c, :N_B], 0.0) for c in (0, 1)]
            bg_ch = [np.maximum(np.maximum(v6[c, N_B:] - fit_S["V_hat"][c, N_B:], 0.02 * v6[c, N_B:]), fl) for c in (0, 1)]
            cmask_ch = [np.zeros(N_B, dtype=bool), np.zeros(N_B, dtype=bool)]
            # Entry 048a `R3`: pin `cmask_ch = 0.10` (`|pan|=0.59`, NOT `0.25` cliff and NOT `0.08` masking `±0.60`)
            for ka in S:
                pk = fit_S["pol6_by_k"][ka]
                pt = max(float(pk[0] + pk[1]), 1e-30)
                if float(pk[0]) > 0.10 * pt:
                    cmask_ch[0] |= bmask_guard[ka][:N_B]
                if float(pk[1]) > 0.10 * pt:
                    cmask_ch[1] |= bmask_guard[ka][:N_B]
        else:
            res_ch = []
            bg_ch = []
            cmask_ch = []

        S_set_cur = set(S)
        s_p_h1_max = max(float(p_raw_db[ka - MIDI_LO, 0]) for ka in S)
        ct_ref = _active_ct_ref(S)
        shortlist: List[Tuple[float, int, Optional[int]]] = []  # (score, k2, best_ear_or_None)
        for k2 in ALL_PITCHES:
            if k2 in S_set_cur or b1._is_harmonic_subset_r234(k2, S) or _is_fifth_imd_ghost(k2, S):
                continue
            ki2 = k2 - MIDI_LO
            b1_idx = h1_band[k2]
            h1_free_stiff = not bool(s_harm_mask[b1_idx])
            mono_post = float(res_pos[b1_idx] / float(bg_post[b1_idx]))
            h1_post_ratio = mono_post
            if c2a:
                # Entry 048a `R3`: include ear `c` only when unmasked & `res_ch >= 2.0 * V_hat`, floored at `0.01 * bg_post`
                bg_floor_b = 0.01 * float(bg_post[b1_idx])
                for c in (0, 1):
                    if (not bool(cmask_ch[c][b1_idx])) and float(res_ch[c][b1_idx]) >= 2.0 * float(fit_S["V_hat"][c, b1_idx]):
                        rc_b = float(res_ch[c][b1_idx]) / max(float(bg_ch[c][b1_idx]), bg_floor_b)
                        if rc_b > h1_post_ratio:
                            h1_post_ratio = rc_b

            if float(p_raw_db[ki2, 0]) < (p_frame_max - 34.0):
                continue

            # `C2b` neighbor-ring `Mb` rescue (`gt_01 k=63 -> FP 75`, Entry 048a `R4` unguarded harmonics!)
            neighbor_mb_rescue = False
            b1_unmasked_nb = (not bool(s_harm_mask[b1_idx])) or (
                c2a and ((not bool(cmask_ch[0][b1_idx])) or (not bool(cmask_ch[1][b1_idx])))
            )
            if (
                c2b
                and b1_unmasked_nb
                and float(tb_h1[ki2]) < 3.5
                and float(p_raw_db[ki2, 0]) >= (p_frame_max - 20.0)
                and (k2 <= 35 or abs(ct_err[ki2] - ct_ref) <= 25.0)
            ):
                skirt_db = 12.0 if k2 >= 60 else 6.0
                nb_guard = np.zeros(N_B, dtype=bool)
                has_loud_nb = False
                for dnb in (-2, -1, 1, 2):
                    kn = k2 + dnb
                    if MIDI_LO <= kn <= MIDI_HI and ((kn in S_set_cur) or (kn in feasible_set)):
                        p_nb = float(p_raw_db[kn - MIDI_LO, 0])
                        if p_nb >= float(p_raw_db[ki2, 0]) - 3.0 and float(p_raw_db[ki2, 0]) >= p_nb - skirt_db:
                            has_loud_nb = True
                            nb_guard |= bmask_guard[kn][:N_B]
                if has_loud_nb:
                    # Require >= 2 unguarded upper harmonics in h={2,3,4} (incl. h=3 odd!) strong & residual-confirmed
                    n_up_ok = 0
                    h3_ok = False
                    for hi in (1, 2, 3):
                        bh = int(key_h_band[ki2, hi])
                        if bh < 0:
                            continue
                        bh_free = (not bool(s_harm_mask[bh])) or (
                            c2a and ((not bool(cmask_ch[0][bh])) or (not bool(cmask_ch[1][bh])))
                        )
                        if bh_free and (not bool(nb_guard[bh])) and float(tbcr_db[ki2, hi]) >= 9.0 and float(res_pos[bh] / float(bg_post[bh])) >= 4.0:
                            n_up_ok += 1
                            if hi == 2:
                                h3_ok = True
                    if n_up_ok >= 2 and h3_ok:
                        neighbor_mb_rescue = True

            if (not neighbor_mb_rescue) and (float(tb_h1[ki2]) < 3.5) and (h1_post_ratio < (2.24 if (c2a and h1_free_stiff) else 3.5)):
                continue
            if k2 >= 97 and ((not h1_free_stiff) or float(p_raw_db[ki2, 0]) < (p_frame_max - 18.0)):
                continue
            if (not neighbor_mb_rescue) and h1_free_stiff and (not h1_pass[ki2]) and (not bool(is_pk[ki2])):
                continue

            # Compute `u_excl` & `n_tonal` ABOVE `L1377` so `2.24` linear fix is LIVE (`#335 #3`)!
            u_excl = bmask_harm[k2][:N_B] & (~s_harm_mask[:N_B])
            best_ear: Optional[int] = None
            n_tonal = 0
            n_tonal_upper = 0
            if np.any(u_excl):
                ratios = res_pos[u_excl] / bg_post[u_excl]
                n_tonal = int(np.sum(ratios >= 3.0))
                u_upper = u_excl.copy()
                u_upper[b1_idx] = False
                n_tonal_upper = int(np.sum((res_pos[u_upper] / bg_post[u_upper]) >= 3.0)) if np.any(u_upper) else 0

            if c2a and ((not np.any(u_excl)) or n_tonal < 2):
                # Per-ear L/R binaural unmasking (Entry 048a `R3`): strict `nt_c >= max(2, nt_mono + 1)`, exact tie -> None!
                nt_mono = n_tonal
                cand_ears: List[Tuple[Tuple[int, float], int, np.ndarray, int]] = []
                for c in (0, 1):
                    uc = bmask_harm[k2][:N_B] & (~cmask_ch[c])
                    if not np.any(uc):
                        continue
                    den_c = np.maximum(bg_ch[c][uc], 0.01 * bg_post[uc])
                    rc = res_ch[c][uc] / den_c
                    nt_c = int(np.sum(rc >= 3.0))
                    if nt_c >= max(2, nt_mono + 1):
                        sc_c = (nt_c, round(float(np.sum(rc[rc >= 3.0])), 6))
                        cand_ears.append((sc_c, c, uc, nt_c))
                if len(cand_ears) == 1 or (len(cand_ears) == 2 and cand_ears[0][0] != cand_ears[1][0]):
                    cand_ears.sort(key=lambda x: x[0], reverse=True)
                    _, best_ear, u_excl, n_tonal = cand_ears[0]
                    uu = u_excl.copy()
                    uu[b1_idx] = False
                    if np.any(uu):
                        n_tonal_upper = int(np.sum((res_ch[best_ear][uu] / np.maximum(bg_ch[best_ear][uu], 0.01 * bg_post[uu])) >= 3.0))
                    else:
                        n_tonal_upper = 0

            if not np.any(u_excl):
                continue

            p_ref2 = float(np.max(p_raw_db[ki2, 1:4]))
            h1_rel2 = float(p_raw_db[ki2, 0] - p_ref2) if p_ref2 > -190.0 else 0.0
            upper_act = ((k2 + 12) in S_set_cur) or ((k2 + 19) in S_set_cur)
            post_thr_l1377 = 2.24 if (c2a and h1_free_stiff and n_tonal >= 3) else 4.0
            if c2a and h1_free_stiff and (not neighbor_mb_rescue) and float(tb_h1[ki2]) < 3.5 and n_tonal < 3 and h1_post_ratio < 3.5:
                continue
            h1_ok_post = (h1_rel2 >= flat_h1) and (h1_post_ratio >= post_thr_l1377)
            if not (h1_pass[ki2] or h1_ok_post or neighbor_mb_rescue):
                if not (upper_act and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 30.0 and (float(tbcr_db[ki2, 0]) >= 8.0 or h1_post_ratio >= 6.0)):
                    continue

            near_stiff_h5 = (not h1_free_stiff) or (b1_idx > 0 and bool(s_harm_mask[b1_idx - 1])) or (b1_idx + 1 < N_B and bool(s_harm_mask[b1_idx + 1]))
            suspected_alias = (k2 >= max(S) + 18) or (n_tonal_upper == 0) or near_stiff_h5
            if suspected_alias and k2 > 35 and (abs(ct_err[ki2] - ct_ref) > 25.0):
                continue

            has_upper_h = any(
                (float(p_raw_db[ki2, hi]) >= float(p_raw_db[ki2, 0]) - 25.0) and (float(tbcr_db[ki2, hi]) >= 6.0)
                for hi in (1, 2, 3)
            )
            allow_single = (
                h1_free_stiff
                and h1_post_ratio >= 10.0
                and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 24.0
                and (
                    k2 >= 97
                    or has_upper_h
                    or (k2 <= max(S) + 12 and float(p_raw_db[ki2, 0]) >= p_ref2 - 6.0)
                )
            )
            if not (n_tonal >= 2 or allow_single or neighbor_mb_rescue):
                continue
            src_res = res_ch[best_ear] if best_ear is not None else res_pos
            shortlist.append((float(np.sum(np.sqrt(src_res[u_excl]))), k2, best_ear))

        shortlist.sort(key=lambda x: (x[0], x[1]), reverse=True)
        cands = shortlist[:10]

        best_cand: Optional[Tuple[float, int, Dict[str, Any]]] = None
        sqrt_card = math.sqrt(float(len(S)))
        for _, k2, best_ear in cands:
            u_mask = np.zeros(2 * N_B, dtype=bool)
            if best_ear is not None:
                u_mask[:N_B] = bmask_harm[k2][:N_B] & (~cmask_ch[best_ear])
            else:
                u_mask = bmask_harm[k2] & (~s_harm_mask)
            if not np.any(u_mask):
                continue
            S_try = sorted(S + [k2])
            fit_try = _fit(S_try, theta_init=fit_S["theta"], theta_zone_init=fit_S.get("theta_zone", (0.0, 0.0)), warm_fit=fit_S, n_outer=3, mm_per_outer=10)
            fit_S_frz = _fit(S, fixed_theta=fit_try["theta"], fixed_theta_zone=fit_try.get("theta_zone", (0.0, 0.0)), warm_fit=fit_S)
            damp = max(1.0, fit_S_frz["L_data"] / 2.0)
            if best_ear is not None:
                df_s, dt_s = _eval_single_ch_df_dt(v6, fit_S_frz["V_hat"], fit_try["V_hat"], fl, u_mask, best_ear, sqrt_card)
            else:
                b1_v = b1._eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
                b2_v = b1._eval_beta05_weighted_bands(v6, fit_try["V_hat"], fl, ones_2b)
                gains = np.maximum(b1_v[u_mask] - b2_v[u_mask], 0.0)
                zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]))), 0.02 * fit_S["z_glob"] / sqrt_card)
                df_s = float(np.sum(gains)) / zf
                dt_s = float(np.sum(gains) - (float(np.max(gains)) if gains.size > 1 else 0.0)) / zf
            dj = max(0.0, fit_S_frz["J"] - fit_try["J"]) / damp

            ki2 = k2 - MIDI_LO
            b1_idx = h1_band[k2]
            mono_h1_free = not bool(s_harm_mask[b1_idx])
            if best_ear is None:
                h1_free_stiff = mono_h1_free
                best_ear_dom_ok = True
            else:
                # Entry 048a `R3`: verify ear dominance + residual-over-model + `|Δild|>=0.40` BEFORE relaxing `h1_free_stiff`!
                pk2_b = fit_try["pol6_by_k"][k2]
                ild_k2_b = _pol6_ild(pk2_b)
                sgn_b = 1.0 if best_ear == 0 else -1.0
                mask_ka = [ka for ka in S if bool(bmask_guard[ka][b1_idx])]
                ref_ka = mask_ka if mask_ka else [ka for ka in S if bool(bmask_harm[ka][:N_B][u_mask[:N_B]].any())] or S
                sd_list = [(ild_k2_b - _pol6_ild(fit_try["pol6_by_k"][ka])) * sgn_b for ka in ref_ka]
                min_sd_b = min(sd_list) if sd_list else 0.0
                abs_d_ok = all(abs(ild_k2_b - _pol6_ild(fit_try["pol6_by_k"][ka])) >= 0.40 for ka in mask_ka) if mask_ka else True
                res_over_vh = float(res_ch[best_ear][b1_idx]) >= 2.0 * float(fit_S["V_hat"][best_ear, b1_idx])
                best_ear_dom_ok = _passes_ear_dom(pk2_b, best_ear, min_sd_b) and res_over_vh and abs_d_ok
                h1_free_stiff = mono_h1_free or ((not bool(cmask_ch[best_ear][b1_idx])) and best_ear_dom_ok)
            has_upper_h = any(
                (float(p_raw_db[ki2, hi]) >= float(p_raw_db[ki2, 0]) - 25.0) and (float(tbcr_db[ki2, hi]) >= 6.0)
                for hi in (1, 2, 3)
            )
            post_check = (
                float(res_ch[best_ear][b1_idx]) / max(float(bg_ch[best_ear][b1_idx]), 0.01 * float(bg_post[b1_idx]))
                if best_ear is not None
                else float(res_pos[b1_idx] / float(bg_post[b1_idx]))
            )
            is_single_ok = (
                h1_free_stiff
                and (post_check >= 10.0)
                and (float(p_raw_db[ki2, 0]) >= s_p_h1_max - 24.0)
                and (k2 >= 97 or has_upper_h or k2 <= max(S) + 12)
                and (df_s >= 1.35 * tau_foc)
            )
            conc_ok = is_single_ok or (k2 >= 97) or (dt_s >= 0.05 * max(df_s, 1e-12))

            if not h1_free_stiff:
                p_k2 = fit_try["pol6_by_k"][k2]
                if cfg.use_c1:
                    # Entry 048a `R2`: require `n_frames >= 3 and t_span >= 0.18` AND `|Δild| >= 0.35` on stiff `r >= 5`
                    ild_k2 = _pol6_ild(p_k2)
                    low_ka = [ka for ka in S if ka < k2]
                    d_asins = [abs(math.asin(ild_k2) - math.asin(_pol6_ild(fit_try["pol6_by_k"][ka]))) for ka in low_ka]
                    d_ilds = [abs(ild_k2 - _pol6_ild(fit_try["pol6_by_k"][ka])) for ka in low_ka]
                    pol_ok = (min(d_asins) >= tau_asin_r and min(d_ilds) >= 0.35) if (low_ka and n_frames >= 3 and eff_t_span >= 0.18) else False
                else:
                    pol_dists = [
                        1.0 - float(np.dot(p_k2, fit_try["pol6_by_k"][ka]) / max(np.linalg.norm(p_k2) * np.linalg.norm(fit_try["pol6_by_k"][ka]), 1e-30))
                        for ka in S if ka < k2
                    ]
                    pol_ok = (min(pol_dists) >= 0.12) if pol_dists else False
                hi_thr = tau_r34_s1 / sqrt_card
                passes = (
                    (best_ear is None or best_ear_dom_ok)
                    and (dj >= hi_thr)
                    and (df_s >= tau_foc)
                    and (dt_s >= tau_trim)
                    and conc_ok
                    and (pol_ok or (k2 in async_set) or (dj >= 1.65 * hi_thr))
                )
                m_val = min(dj - hi_thr, df_s - tau_foc, dt_s - tau_trim) if (best_ear is None or best_ear_dom_ok) else -1.0
            else:
                eff_tau_card = (0.72 * tau_card if (k2 in async_set) else tau_card) / sqrt_card
                passes = (
                    (best_ear is None or best_ear_dom_ok)
                    and (dj >= eff_tau_card)
                    and (df_s >= tau_foc)
                    and ((dt_s >= tau_trim) or is_single_ok)
                    and conc_ok
                )
                m_val = min(dj - eff_tau_card, df_s - tau_foc) if (best_ear is None or best_ear_dom_ok) else -1.0
                if not is_single_ok:
                    m_val = min(m_val, dt_s - tau_trim)
            scores[ki2] = max(scores[ki2], m_val)
            if passes and (best_cand is None or dj > best_cand[0]):
                best_cand = (dj, k2, fit_try)

        if best_cand is not None:
            dj, k_add, fit_new = best_cand
            S = sorted(S + [k_add])
            fit_S = fit_new
            scores[k_add - MIDI_LO] = max(scores[k_add - MIDI_LO], dj)
            continue

        # Step 2b: Dedicated Frozen-g Paired-Union Subset Witness (`r in {2, 3, 4}`)
        best_sub: Optional[Tuple[float, int, Dict[str, Any]]] = None
        seen_sub: Set[int] = set()
        for ka in S:
            for dk_sub in (12, 19, 24):
                k_sub = ka + dk_sub
                if k_sub > MIDI_HI or k_sub in S_set_cur or k_sub in seen_sub:
                    continue
                seen_sub.add(k_sub)
                ki_s = k_sub - MIDI_LO
                b1_s = h1_band[k_sub]
                if float(p_raw_db[ki_s, 0]) < (p_frame_max - 34.0):
                    continue
                mono_s = float(res_pos[b1_s] / float(bg_post[b1_s]))
                post_s = mono_s
                if c2a:
                    bg_floor_s = 0.01 * float(bg_post[b1_s])
                    for c in (0, 1):
                        if (not bool(cmask_ch[c][b1_s])) and float(res_ch[c][b1_s]) >= 2.0 * float(fit_S["V_hat"][c, b1_s]):
                            rc_s = float(res_ch[c][b1_s]) / max(float(bg_ch[c][b1_s]), bg_floor_s)
                            if rc_s > post_s:
                                post_s = rc_s
                if float(tb_h1[ki_s]) < 3.5 and post_s < 3.5:
                    continue
                S_try = sorted(S + [k_sub])
                fit_o = _fit(S_try, theta_init=fit_S["theta"], theta_zone_init=fit_S.get("theta_zone", (0.0, 0.0)), warm_fit=fit_S, n_outer=3, mm_per_outer=10)
                fit_S_frz = _fit(S, fixed_theta=fit_o["theta"], fixed_theta_zone=fit_o.get("theta_zone", (0.0, 0.0)), warm_fit=fit_S)
                damp_o = max(1.0, fit_S_frz["L_data"] / 2.0)
                dj_o = max(0.0, fit_S_frz["J"] - fit_o["J"]) / damp_o
                b1_o = b1._eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
                b2_o = b1._eval_beta05_weighted_bands(v6, fit_o["V_hat"], fl, ones_2b)
                ok_sub, m_sub = _eval_subset_gate(k_sub, S, fit_S, fit_S_frz, fit_o, b1_o, b2_o, damp_o, dj_o, sqrt_card)
                if ok_sub:
                    if best_sub is None or dj_o > best_sub[0]:
                        best_sub = (dj_o, k_sub, fit_o)
                else:
                    scores[ki_s] = max(scores[ki_s], m_sub)

        if best_sub is not None:
            dj_o, k_sub, fit_o = best_sub
            S = sorted(S + [k_sub])
            fit_S = fit_o
            scores[k_sub - MIDI_LO] = max(scores[k_sub - MIDI_LO], dj_o)
            continue
        break

    def _is_protected_real_fundamental(ki_p: int, p_up: float, is_imd: bool) -> bool:
        """Hard acoustic-truth guard (`#327`, `#333 Q5`, `#335 #6`): NEVER suppress real `-12` bass!"""
        p_h1 = float(p_raw_db[ki_p, 0])
        tb1 = float(tbcr_db[ki_p, 0])
        return (p_h1 >= p_up - 10.0 and tb1 >= 6.0) or (tb1 >= 12.0 and not is_imd)

    # Step 3: Protected `1-for-2` Missing-Fundamental / Fifth-IMD / Cross-Pan Coalition Cure
    for k_p in list(S):
        if k_p not in S:
            continue
        k_oct, k_5th = k_p + 12, k_p + 19
        if k_5th > MIDI_HI or ((k_oct in S) and (k_5th in S)):
            continue
        ki_p = k_p - MIDI_LO
        p_oct, p_5th = float(p_raw_db[k_oct - MIDI_LO, 0]), float(p_raw_db[k_5th - MIDI_LO, 0])
        if p_oct < -180.0 or p_5th < -180.0:
            continue
        if float(tbcr_db[k_oct - MIDI_LO, 0]) < 10.0 or float(tbcr_db[k_5th - MIDI_LO, 0]) < 10.0:
            continue
        p_up = max(p_oct, p_5th)
        h1_missing = float(p_raw_db[ki_p, 0]) < (p_up - 32.0) or float(tbcr_db[ki_p, 0]) < 6.0
        is_imd_peak = _matches_imd_peak(ki_p, k_oct, k_5th, p_up)
        cross_pan_coal = False
        if cfg.use_c3:
            if _is_protected_real_fundamental(ki_p, p_up, is_imd_peak):
                continue
            b_oct, b_5th = int(h1_band[k_oct]), int(h1_band[k_5th])
            ild_oct = _pol6_ild(v6[:, b_oct])
            ild_5th = _pol6_ild(v6[:, b_5th])
            if n_frames >= 3 and eff_t_span >= 0.18 and abs(math.asin(ild_oct) - math.asin(ild_5th)) >= tau_asin_r:
                if (not _has_own_u_coal(ki_p, p_up)) and (
                    float(tbcr_db[ki_p, 0]) < 10.0 or is_imd_peak or float(p_raw_db[ki_p, 0]) < (p_up - 18.0)
                ):
                    cross_pan_coal = True
        if not (h1_missing or is_imd_peak or cross_pan_coal):
            continue
        S_rep = sorted([k for k in S if k != k_p] + [k for k in (k_oct, k_5th) if k not in S])
        if len(S_rep) > eff_max_poly:
            continue
        fit_rep = _fit(S_rep, theta_init=fit_S["theta"], theta_zone_init=fit_S.get("theta_zone", (0.0, 0.0)), n_outer=3, mm_per_outer=10)
        if cfg.use_c3 and is_imd_peak:
            # Exclude the exact IMD difference-tone `h1(k_p)` band (+ flanking bg) when verifying `(k_oct, k_5th)` explains all real harmonics
            b_imd = int(h1_band[k_p])
            lo_i, hi_i = max(0, b_imd - 2), min(N_B, b_imd + 3)
            m_no_imd = np.ones(2 * N_B, dtype=np.float64)
            m_no_imd[lo_i:hi_i] = 0.0
            m_no_imd[N_B + lo_i : N_B + hi_i] = 0.0
            j_cur_ni = float(np.sum(b1._eval_beta05_weighted_bands(v6, fit_S["V_hat"], fl, m_no_imd))) / fit_S["z_glob"]
            j_rep_ni = float(np.sum(b1._eval_beta05_weighted_bands(v6, fit_rep["V_hat"], fl, m_no_imd))) / fit_rep["z_glob"]
            if len(S_rep) > len(S):
                # Adding a note (`1-for-2`): no `+tau_card` slack (Entry 048a hygiene `#340`)
                rep_ok = (j_rep_ni <= j_cur_ni + 0.005)
            else:
                rep_ok = (j_rep_ni <= j_cur_ni + tau_card / math.sqrt(float(max(len(S_rep), 1))))
        else:
            rep_ok = (fit_rep["J"] < fit_S["J"] - 0.005)
        if rep_ok:
            S = S_rep
            fit_S = fit_rep
            scores[ki_p] = -0.5

    # Step 3a (`C3`): Missing-`h2` `-19` (`f0/3`) ghost cure (`#331 #4`, `#333 Q5`)
    if cfg.use_c3:
        for k_p in list(S):
            if k_p not in S or len(S) == 0:
                continue
            k_3 = k_p + 19
            if k_3 > MIDI_HI:
                continue
            ki_p = k_p - MIDI_LO
            ki_3 = k_3 - MIDI_LO
            p_h3 = float(p_raw_db[ki_3, 0])
            if p_h3 < -180.0 or float(tbcr_db[ki_3, 0]) < 12.0:
                continue
            if _is_protected_real_fundamental(ki_p, p_h3, False):
                continue
            if _has_own_u_coal(ki_p, p_h3):
                continue
            if (
                float(tbcr_db[ki_p, 0]) < 8.0
                and float(p_raw_db[ki_p, 0]) < p_h3 - 16.0
                and float(p_raw_db[ki_p, 1]) < p_h3 - 14.0
                and float(tbcr_db[ki_p, 1]) < 2.0
            ):
                if k_3 in S:
                    if len(S) <= 1:
                        continue
                    S_rep = [k for k in S if k != k_p]
                    fit_rep = _fit(S_rep, theta_init=fit_S["theta"], theta_zone_init=fit_S.get("theta_zone", (0.0, 0.0)), n_outer=3, mm_per_outer=10)
                    # Exclude the single weak `h1(k_p)` leak band (+ flanking bg, symmetric with Step 4 IMD)
                    # to verify `k_p` carries zero unexplained harmonic energy outside `k_3` (`h2` already absent, `u_coal` absent).
                    b_lk = int(h1_band[k_p])
                    f_lk = float(b1.S3_CENTERS[b_lk])
                    near_lk = np.abs(b1.S3_CENTERS - f_lk) <= 0.12 * f_lk  # ±2 st flanking Mb ring, 1 oct below h2
                    m_no_lk = np.ones(2 * N_B, dtype=np.float64)
                    m_no_lk[:N_B][near_lk] = 0.0
                    m_no_lk[N_B:][near_lk] = 0.0
                    j_s_nl = float(np.sum(b1._eval_beta05_weighted_bands(v6, fit_S["V_hat"], fl, m_no_lk))) / fit_S["z_glob"]
                    j_r_nl = float(np.sum(b1._eval_beta05_weighted_bands(v6, fit_rep["V_hat"], fl, m_no_lk))) / fit_rep["z_glob"]
                    # Cardinality drops |S| -> |S|-1 (symmetric with Step 4 IMD L1692)
                    m19_ok = (j_r_nl <= j_s_nl + tau_card / math.sqrt(float(len(S_rep))))
                else:
                    S_rep = sorted([k for k in S if k != k_p] + [k_3])
                    fit_rep = _fit(S_rep, theta_init=fit_S["theta"], theta_zone_init=fit_S.get("theta_zone", (0.0, 0.0)), n_outer=3, mm_per_outer=10)
                    m19_ok = (fit_rep["J"] <= fit_S["J"] + 0.005)
                if m19_ok:
                    S = S_rep
                    fit_S = fit_rep
                    scores[ki_p] = -0.5

    # Step 3b (`C2b`): tightened `1-for-1` `k_hi -> k_hi - 12` repair (Entry 048a `R4`)
    if c2b:
        for k_hi in list(S):
            if k_hi not in S:
                continue
            k_lo = k_hi - 12
            if k_lo < MIDI_LO or k_lo in S:
                continue
            ki_lo, ki_hi = k_lo - MIDI_LO, k_hi - MIDI_LO
            p_lo, p_hi = float(p_raw_db[ki_lo, 0]), float(p_raw_db[ki_hi, 0])
            if p_lo < p_frame_max - 34.0 or p_lo < p_hi - 8.0:
                continue
            # Require either an explicit tonal/active `±1/±2` neighbor masking `h1(k_lo)` OR a real local peak (`tb1 >= 3.5`)
            skirt_lo = 12.0 if k_lo >= 60 else 6.0
            has_loud_nb_lo = any(
                MIDI_LO <= (k_lo + dnb) <= MIDI_HI
                and (((k_lo + dnb) in S) or ((k_lo + dnb) in feasible_set))
                and float(p_raw_db[(k_lo + dnb) - MIDI_LO, 0]) >= p_lo - 3.0
                and p_lo >= float(p_raw_db[(k_lo + dnb) - MIDI_LO, 0]) - skirt_lo
                for dnb in (-2, -1, 1, 2)
            )
            if not (has_loud_nb_lo or (bool(is_pk[ki_lo]) and float(tbcr_db[ki_lo, 0]) >= 3.5)):
                continue
            S_minus = [k for k in S if k != k_hi]
            if _is_fifth_imd_ghost(k_lo, S) or _is_fifth_imd_ghost(k_lo, S_minus):
                continue
            if (k_lo + 19) in S:
                p_up = max(p_hi, float(p_raw_db[(k_lo + 19) - MIDI_LO, 0]))
                if p_lo < p_up - 10.0:
                    continue
            ild_lo = _pol6_ild(v6[:, int(h1_band[k_lo])])
            ild_hi = _pol6_ild(v6[:, int(h1_band[k_hi])])
            if abs(ild_lo - ild_hi) > 0.35:
                continue
            other_g = np.zeros(N_B, dtype=bool)
            for ko in S_minus:
                other_g |= bmask_guard[ko][:N_B]
            # Recompute post-subtraction residual from current `fit_S["V_hat"]` (`#342`, `Step 2b/3/3a` may mutate `fit_S`)
            vh_3b = fit_S["V_hat"]
            res_3b = np.maximum(tot_h - (vh_3b[0, :N_B] + vh_3b[1, :N_B]), 0.0)
            bg_3b = np.maximum(np.maximum(tot_b - (vh_3b[0, N_B:] + vh_3b[1, N_B:]), 0.02 * tot_b), 2.0 * fl)
            has_unexp_odd = False
            for hi in (2, 4):  # h=3, 5
                bh = int(key_h_band[ki_lo, hi])
                if bh >= 0 and (not bool(other_g[bh])) and float(tbcr_db[ki_lo, hi]) >= 10.0 and float(res_3b[bh] / bg_3b[bh]) >= 4.0:
                    has_unexp_odd = True
                    break
            if not has_unexp_odd:
                continue
            S_rep = sorted(S_minus + [k_lo])
            fit_rep = _fit(S_rep, theta_init=fit_S["theta"], theta_zone_init=fit_S.get("theta_zone", (0.0, 0.0)), n_outer=3, mm_per_outer=10)
            fit_ild_lo = _pol6_ild(fit_rep["pol6_by_k"][k_lo])
            fit_ild_hi = _pol6_ild(fit_S["pol6_by_k"][k_hi])
            if abs(fit_ild_lo - fit_ild_hi) <= 0.35 and fit_rep["J"] < fit_S["J"] - 0.015:
                S = S_rep
                fit_S = fit_rep
                scores[ki_hi] = -0.5

    # Step 4: Leave-one-out IMD cleanup
    for k_p in list(S):
        if _is_fifth_imd_ghost(k_p, S) and len(S) > 1:
            if cfg.use_c3:
                p_up = max(float(p_raw_db[(k_p + 12) - MIDI_LO, 0]), float(p_raw_db[(k_p + 19) - MIDI_LO, 0]))
                if _is_protected_real_fundamental(k_p - MIDI_LO, p_up, True):
                    continue
            S_drop = [k for k in S if k != k_p]
            fit_drop = _fit(S_drop, theta_init=fit_S["theta"], theta_zone_init=fit_S.get("theta_zone", (0.0, 0.0)), n_outer=3, mm_per_outer=10)
            p_up4 = max(float(p_raw_db[(k_p + 12) - MIDI_LO, 0]), float(p_raw_db[(k_p + 19) - MIDI_LO, 0]))
            if cfg.use_c3 and _matches_imd_peak(k_p - MIDI_LO, k_p + 12, k_p + 19, p_up4):
                b_imd = int(h1_band[k_p])
                lo_i, hi_i = max(0, b_imd - 2), min(N_B, b_imd + 3)
                m_no_imd = np.ones(2 * N_B, dtype=np.float64)
                m_no_imd[lo_i:hi_i] = 0.0
                m_no_imd[N_B + lo_i : N_B + hi_i] = 0.0
                j_s_ni = float(np.sum(b1._eval_beta05_weighted_bands(v6, fit_S["V_hat"], fl, m_no_imd))) / fit_S["z_glob"]
                j_d_ni = float(np.sum(b1._eval_beta05_weighted_bands(v6, fit_drop["V_hat"], fl, m_no_imd))) / fit_drop["z_glob"]
                drop_ok = (j_d_ni <= j_s_ni + tau_card / math.sqrt(float(len(S_drop))))
            else:
                drop_ok = (fit_drop["J"] <= fit_S["J"] + tau_card / math.sqrt(float(len(S_drop))))
            if drop_ok:
                S = S_drop
                fit_S = fit_drop
                scores[k_p - MIDI_LO] = -0.5

    # Step 5: Post-Admission Converged Backward Prune (`r in {2, 3, 4}`, symmetric w/ Step 2b!)
    pruned_any = True
    while pruned_any and len(S) > 1:
        pruned_any = False
        for k_hi in reversed(list(S)):
            parents = [k_lo for k_lo in S if (k_hi - k_lo) in (12, 19, 24)]
            if not parents:
                continue
            S_drop = [k for k in S if k != k_hi]
            fit_drop = _fit(S_drop, theta_init=fit_S["theta"], theta_zone_init=fit_S.get("theta_zone", (0.0, 0.0)), n_outer=3, mm_per_outer=12)
            fit_S_cmp = _fit(S, fixed_theta=fit_drop["theta"], fixed_theta_zone=fit_drop.get("theta_zone", (0.0, 0.0)), warm_fit=fit_S)
            damp_d = max(1.0, fit_drop["L_data"] / 2.0)
            dj_drop = max(0.0, fit_drop["J"] - fit_S_cmp["J"]) / damp_d
            b1_d = b1._eval_beta05_weighted_bands(v6, fit_drop["V_hat"], fl, ones_2b)
            b2_d = b1._eval_beta05_weighted_bands(v6, fit_S_cmp["V_hat"], fl, ones_2b)
            sqrt_c_drop = math.sqrt(float(len(S_drop)))
            ok_keep, _ = _eval_subset_gate(k_hi, S_drop, fit_drop, fit_drop, fit_S_cmp, b1_d, b2_d, damp_d, dj_drop, sqrt_c_drop)
            if not ok_keep:
                S = S_drop
                fit_S = fit_drop
                scores[k_hi - MIDI_LO] = -0.5
                pruned_any = True
                break

    # Strict score-to-set invariant (`score > 0` iff `k in S`)
    S_set = set(S)
    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        if k in S_set:
            scores[ki] = max(scores[ki], 0.5)
        else:
            scores[ki] = min(scores[ki], -1e-3)
    return sorted(S), scores, fit_S


# Default alias for evaluator compatibility (`eval_g02_dev.py`) — synced to Entry 048 winner; re-sync after Entry 049!
DEFAULT_CFG = S3aConfig(use_c1=True, use_c2a=False, use_c2b=False, use_c3=False, use_c4_eq=False, max_poly=8)


def infer_frame_s3a(
    v6: np.ndarray,
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    cal: Dict[str, Any],
    max_poly: Optional[int] = None,
    h1_is_peak: Optional[np.ndarray] = None,
    mod_band_db: Optional[np.ndarray] = None,
    async_novelty: Optional[Set[int]] = None,
    async_sub_witness: Optional[Set[int]] = None,
    cfg: Optional[S3aConfig] = None,
    n_frames: int = 4,
    t_span: Optional[float] = None,
    step1_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
    return infer_frame_g02s3a(
        v6, p_raw_db, tbcr_db, f_peak_h1, cal,
        max_poly=max_poly, h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
        async_novelty=async_novelty, async_sub_witness=async_sub_witness,
        cfg=cfg or DEFAULT_CFG, n_frames=n_frames, t_span=t_span, step1_cache=step1_cache,
    )


# =============================================================================
# 5. MANDATORY `23/23` UNIT INVARIANT SELFTEST (`0` REAL AUDIO TOUCHED!)
# =============================================================================
def _mk_tone(k: int, sr: int, dur: float, pan: float = 0.0, amp: float = 1.0, roll: float = 1.3, h_max: int = 12, odd_only: bool = False, phase: float = 0.0) -> np.ndarray:
    b1 = load_frozen_b1(verify_sha=False)
    f0 = float(b1.midi_to_hz(k))
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    m = np.zeros(n, dtype=np.float64)
    for h in range(1, h_max + 1):
        if odd_only and (h % 2 == 0):
            continue
        if h * f0 >= 12000.0:
            break
        m += (1.0 / (float(h) ** roll)) * np.sin(2.0 * math.pi * h * f0 * t + phase + 0.37 * h)
    # pan in [-1, +1] where -1 = Left, +1 = Right (constant-power)
    ang = 0.25 * math.pi * (pan + 1.0)
    out = np.zeros((n, 2), dtype=np.float64)
    out[:, 0] = amp * m * math.cos(ang)
    out[:, 1] = amp * m * math.sin(ang)
    return out


def run_selftest() -> None:
    install_blind_guard()
    t0 = time.perf_counter()
    passed = 0

    def _ok(idx: int, name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"SELFTEST #{idx} FAILED [{name}]: {detail}")
        passed += 1
        print(f"  [PASS #{idx:02d}] {name}" + (f" ({detail})" if detail else ""), flush=True)

    # #1 AST top-level calls & FORBIDDEN check
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_calls = [
        ast.unparse(n.value.func) for n in tree.body
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and "install_blind_guard" in ast.unparse(n.value)
    ]
    _ok(1, "AST no import-time blind guard + composition.json", len(top_calls) == 0 and "composition.json" in FORBIDDEN_SUBSTRINGS, f"top_calls={top_calls}")

    # #2 Frozen B1 SHA check
    b1 = load_frozen_b1(verify_sha=True)
    FS = float(b1.FS_REF)
    _ok(2, "Frozen B1 SHA verified", True, B1_EXPECTED_SHA[:12])

    bank48 = b1.MultiResParsevalBankS3(48000)
    cal = calibrate_g02s3_zero_shot(bank48)
    c_pts = np.array([int(t * 48000) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
    _ok(3, "42+20sh-null zero-shot calibration finite", cal["n_nulls_total"] == 42 and cal.get("n_nulls_short_autopan") == 20 and all(math.isfinite(cal[k]) for k in ("tau_asin_r", "tau_asin_short", "tau_dop_r", "tau_r2_w2_ch", "tau_r34_w2_ch")),
        f"tau_asin={cal['tau_asin_r']}/{cal['tau_asin_short']} tau_dop={cal['tau_dop_r']} w2ch={cal['tau_r2_w2_ch']}/{cal['tau_r34_w2_ch']} wall={cal['cal_g02s3_wall_s']}s")

    # #4 Exact Kronecker fast-inner parity vs frozen B1 with has_noise=True!
    rng = np.random.default_rng(7)
    w_ch = (_mk_tone(40, 48000, 0.8, pan=-0.5) + _mk_tone(52, 48000, 0.8, pan=0.4, amp=0.6) + _mk_tone(59, 48000, 0.8, pan=0.2, amp=0.5) + rng.normal(0, 0.015, (38400, 2))) * (FS * 0.08)
    ex_ch = bank48.extract(w_ch, centers_samp=c_pts)
    v6_ch = np.mean(ex_ch["V_mr"], axis=0)
    fl_ch = max(float(np.mean(v6_ch)) * 1e-4, 1e-30)
    wn_ch = b1._build_frame_w_noise(v6_ch)
    max_d = 0.0
    for S_t in ([], [40], [40, 52], [40, 47, 52, 59], [36, 40, 47, 52, 59, 64]):
        fa = b1.fit_kronecker_m1_cos6(v6_ch, S_t, cal["A_k"], wn_ch, fl_ch, n_outer=3, mm_per_outer=10)
        fb = fit_kronecker_g02s3(v6_ch, S_t, cal["A_k"], cal["A_k_T"], wn_ch, fl_ch, b1, n_outer=3, mm_per_outer=10, use_zone_eq=False)
        max_d = max(max_d, abs(fa["J"] - fb["J"]), abs(fa["L_data"] - fb["L_data"]), float(np.max(np.abs(fa["theta"] - fb["theta"]))), float(np.max(np.abs(fa["V_hat"] - fb["V_hat"])) / max(float(np.max(fa["V_hat"])), 1e-30)))
    _ok(4, "Fast Kronecker parity vs B1 (has_noise=True)", max_d < 1e-10, f"max_rel_diff={max_d:.2e}")

    # #5 C0 parity vs B1 infer_frame_s3a (also verifying step1_cache bit-exact!)
    pr_ch = np.median(ex_ch["P_raw_db"], axis=0); tb_ch = np.median(ex_ch["TBCR_db"], axis=0)
    sb1, scb1, _ = b1.infer_frame_s3a(v6_ch, pr_ch, tb_ch, ex_ch["f_peak_h1"], cal, h1_is_peak=ex_ch["h1_is_peak"], mod_band_db=ex_ch["mod_band_db"])
    scache: Dict[str, Any] = {}
    sc0, scc0, _ = infer_frame_g02s3a(v6_ch, pr_ch, tb_ch, ex_ch["f_peak_h1"], cal, h1_is_peak=ex_ch["h1_is_peak"], mod_band_db=ex_ch["mod_band_db"], cfg=S3aConfig(), step1_cache=scache)
    sc0b, scc0b, _ = infer_frame_g02s3a(v6_ch, pr_ch, tb_ch, ex_ch["f_peak_h1"], cal, h1_is_peak=ex_ch["h1_is_peak"], mod_band_db=ex_ch["mod_band_db"], cfg=S3aConfig(), step1_cache=scache)
    d_c0 = float(np.max(np.abs(scb1 - scc0)))
    d_cache = float(np.max(np.abs(scc0 - scc0b)))
    _ok(5, "C0 parity vs B1 + step1_cache bit-exact", sb1 == sc0 and d_c0 < 1e-9 and d_cache == 0.0, f"d_c0={d_c0:.2e} d_cache={d_cache:.1e}")

    # #6 Exact 0.5x / 2.0x degree-0 gain invariance
    cfg_full = S3aConfig(use_c1=True, use_c2=True, use_c3=True, use_c4_eq=True, max_poly=12)
    ex_lo = bank48.extract(0.5 * w_ch, centers_samp=c_pts)
    ex_hi = bank48.extract(2.0 * w_ch, centers_samp=c_pts)
    s_lo, sc_lo, _ = infer_frame_g02s3a(np.mean(ex_lo["V_mr"], 0), np.median(ex_lo["P_raw_db"], 0), np.median(ex_lo["TBCR_db"], 0), ex_lo["f_peak_h1"], cal, h1_is_peak=ex_lo["h1_is_peak"], mod_band_db=ex_lo["mod_band_db"], cfg=cfg_full)
    s_hi, sc_hi, _ = infer_frame_g02s3a(np.mean(ex_hi["V_mr"], 0), np.median(ex_hi["P_raw_db"], 0), np.median(ex_hi["TBCR_db"], 0), ex_hi["f_peak_h1"], cal, h1_is_peak=ex_hi["h1_is_peak"], mod_band_db=ex_hi["mod_band_db"], cfg=cfg_full)
    d_sc = float(np.max(np.abs(sc_lo - sc_hi)))
    _ok(6, "0.5x/2.0x degree-0 gain invariance (C1-C4)", s_lo == s_hi and d_sc < 1e-12, f"S={s_lo} diff={d_sc:.2e}")

    # #7 Cross-pan L/R +12/+19/+24 at -12 dB rescue (3 distinct pans so 60 isn't same-pan over 48!)
    w_cp = (_mk_tone(36, 48000, 0.8, pan=-0.95, amp=1.0, roll=1.2) + 0.25 * (_mk_tone(48, 48000, 0.8, pan=0.95) + _mk_tone(55, 48000, 0.8, pan=0.95))) * (FS * 0.08)
    ex_cp = bank48.extract(w_cp, centers_samp=c_pts)
    s_cp, _, _ = infer_frame_g02s3a(np.mean(ex_cp["V_mr"], 0), np.median(ex_cp["P_raw_db"], 0), np.median(ex_cp["TBCR_db"], 0), ex_cp["f_peak_h1"], cal, h1_is_peak=ex_cp["h1_is_peak"], mod_band_db=ex_cp["mod_band_db"], cfg=S3aConfig(use_c1=True, use_c2=True))
    w_cp2 = (_mk_tone(36, 48000, 0.8, pan=-0.95, amp=1.0, roll=1.2) + 0.25 * _mk_tone(60, 48000, 0.8, pan=0.95)) * (FS * 0.08)
    ex_cp2 = bank48.extract(w_cp2, centers_samp=c_pts)
    s_cp2, _, _ = infer_frame_g02s3a(np.mean(ex_cp2["V_mr"], 0), np.median(ex_cp2["P_raw_db"], 0), np.median(ex_cp2["TBCR_db"], 0), ex_cp2["f_peak_h1"], cal, h1_is_peak=ex_cp2["h1_is_peak"], mod_band_db=ex_cp2["mod_band_db"], cfg=S3aConfig(use_c1=True, use_c2=True))
    _ok(7, "Cross-pan -12 dB +12/+19/+24 rescue", all(k in s_cp for k in (36, 48, 55)) and all(k in s_cp2 for k in (36, 60)), f"S1={s_cp} S2={s_cp2}")

    # #8 Multi-pitch autopan k in {36,48,60,67,72} -> 0 overtone FPs
    ap_bad = []
    for k in (36, 48, 60, 67, 72):
        wa = _synth_mod_null_s3("stereo_autopan_full", k, 48000, np.random.default_rng(100 + k))
        exa = bank48.extract(wa, centers_samp=c_pts)
        sa, _, _ = infer_frame_g02s3a(np.mean(exa["V_mr"], 0), np.median(exa["P_raw_db"], 0), np.median(exa["TBCR_db"], 0), exa["f_peak_h1"], cal, h1_is_peak=exa["h1_is_peak"], mod_band_db=exa["mod_band_db"], cfg=cfg_full)
        if sa != [k]:
            ap_bad.append((k, sa))
    _ok(8, "Full-depth autopan k={36,48,60,67,72} 0 FP", len(ap_bad) == 0, f"bad={ap_bad}")

    # #9 Multi-octave stereo_chorus_wide k in {36,48,60,72} -> 0 overtone FPs
    ch_bad = []
    for k in (36, 48, 60, 72):
        wc = _synth_mod_null_s3("stereo_chorus_wide", k, 48000, np.random.default_rng(200 + k))
        exc = bank48.extract(wc, centers_samp=c_pts)
        sc_, _, _ = infer_frame_g02s3a(np.mean(exc["V_mr"], 0), np.median(exc["P_raw_db"], 0), np.median(exc["TBCR_db"], 0), exc["f_peak_h1"], cal, h1_is_peak=exc["h1_is_peak"], mod_band_db=exc["mod_band_db"], cfg=cfg_full)
        if sc_ != [k]:
            ch_bad.append((k, sc_))
    _ok(9, "Stereo chorus wide k={36,48,60,72} 0 FP", len(ch_bad) == 0, f"bad={ch_bad}")

    # #10 6-stage LTI stereo phaser k={42,60} + b3_4gt8 -> 0 FP
    ph_bad = []
    for k in (42, 60):
        wp = _synth_mod_null_s3("stereo_phaser_6", k, 48000, np.random.default_rng(300 + k))
        exp_ = bank48.extract(wp, centers_samp=c_pts)
        sp_, _, _ = infer_frame_g02s3a(np.mean(exp_["V_mr"], 0), np.median(exp_["P_raw_db"], 0), np.median(exp_["TBCR_db"], 0), exp_["f_peak_h1"], cal, h1_is_peak=exp_["h1_is_peak"], mod_band_db=exp_["mod_band_db"], cfg=cfg_full)
        if sp_ != [k]:
            ph_bad.append((k, sp_))
    wb3 = b1._synth_null_note_s3("b3_4gt8", 45, 48000, np.random.default_rng(45))
    exb3 = bank48.extract(wb3, centers_samp=c_pts)
    sb3, _, _ = infer_frame_g02s3a(np.mean(exb3["V_mr"], 0), np.median(exb3["P_raw_db"], 0), np.median(exb3["TBCR_db"], 0), exb3["f_peak_h1"], cal, h1_is_peak=exb3["h1_is_peak"], mod_band_db=exb3["mod_band_db"], cfg=cfg_full)
    if sb3 != [45]:
        ph_bad.append(("b3", sb3))
    _ok(10, "Stereo phaser + b3_4gt8 0 FP", len(ph_bad) == 0, f"bad={ph_bad}")

    # #11 gcd(h,6)==1 anchor immunity: 38(L) + 57(R) -> ild_base(38) stays Left (> +0.5)!
    w_anc = (_mk_tone(38, 48000, 0.8, pan=-0.9, roll=1.0) + _mk_tone(57, 48000, 0.8, pan=0.9, amp=1.2, roll=1.0)) * (FS * 0.08)
    ex_anc = bank48.extract(w_anc, centers_samp=c_pts)
    v6_anc = np.mean(ex_anc["V_mr"], 0)
    fl_anc = max(float(np.mean(v6_anc)) * 1e-4, 1e-30)
    ws_anc = compute_subset_spatial_witness(v6_anc, np.zeros_like(v6_anc), fl_anc, 38, 50, 12, np.zeros(2 * b1.N_B, dtype=bool), cal["key_h_band"], cal["h1_band"], b1.MIDI_LO, b1.N_B, n_frames=4)
    _ok(11, "gcd(h,6)==1 anchor immune to un-admitted 57(R)", ws_anc["ild_base"] > 0.5, f"ild_base={ws_anc['ild_base']:.3f}")

    # #12 Single-frame DoP & chorus-comb d_asin immunity (n_frames=1)
    wc52 = _synth_mod_null_s3("stereo_chorus_wide", 52, 48000, np.random.default_rng(52))
    exc1 = bank48.extract(wc52, centers_samp=c_pts[:1])
    v6_c1 = exc1["V_mr"][0]
    ws_1f = compute_subset_spatial_witness(v6_c1, np.zeros_like(v6_c1), 1e-6, 52, 64, 12, np.zeros(2 * b1.N_B, dtype=bool), cal["key_h_band"], cal["h1_band"], b1.MIDI_LO, b1.N_B, n_frames=1)
    _ok(12, "Single-frame n_frames=1 disables d_dop", ws_1f["d_dop"] == 0.0, f"d_dop={ws_1f['d_dop']}")

    # #13 Multi-parent strictest rule: 36(L) + 48(R) + same-pan 60? 48(R) is same-pan as 48's own +12=60 overtone -> must NOT hallucinate 60!
    w_mp = (_mk_tone(36, 48000, 0.8, pan=-0.95, amp=1.0) + _mk_tone(48, 48000, 0.8, pan=0.95, amp=0.9, roll=1.0)) * (FS * 0.08)
    ex_mp = bank48.extract(w_mp, centers_samp=c_pts)
    s_mp, _, _ = infer_frame_g02s3a(np.mean(ex_mp["V_mr"], 0), np.median(ex_mp["P_raw_db"], 0), np.median(ex_mp["TBCR_db"], 0), ex_mp["f_peak_h1"], cal, h1_is_peak=ex_mp["h1_is_peak"], mod_band_db=ex_mp["mod_band_db"], cfg=S3aConfig(use_c1=True))
    _ok(13, "Multi-parent strictest rule 36(L)+48(R) -> no ghost 60", s_mp == [36, 48], f"S={s_mp}")

    # #14 Per-ear L/R binaural unmasking (quiet Right 67 behind loud Left noise)
    w_bin = (_mk_tone(67, 48000, 0.8, pan=1.0, amp=0.18, roll=1.1) + np.column_stack([np.random.default_rng(9).normal(0, 0.45, 38400), np.zeros(38400)])) * (FS * 0.08)
    ex_bin = bank48.extract(w_bin, centers_samp=c_pts)
    s_bin, _, _ = infer_frame_g02s3a(np.mean(ex_bin["V_mr"], 0), np.median(ex_bin["P_raw_db"], 0), np.median(ex_bin["TBCR_db"], 0), ex_bin["f_peak_h1"], cal, h1_is_peak=ex_bin["h1_is_peak"], mod_band_db=ex_bin["mod_band_db"], cfg=S3aConfig(use_c2=True))
    _ok(14, "Per-ear L/R binaural unmasking quiet 67(R)", 67 in s_bin, f"S={s_bin}")

    # #15 Real -12 sounding fundamental preservation (36 at +10 dB + 48 at 0 dB -> keeps 36!)
    w_sub = (_mk_tone(36, 48000, 0.8, pan=0.0, amp=3.0) + _mk_tone(48, 48000, 0.8, pan=0.0, amp=1.0)) * (FS * 0.08)
    ex_sub = bank48.extract(w_sub, centers_samp=c_pts)
    s_sub, _, _ = infer_frame_g02s3a(np.mean(ex_sub["V_mr"], 0), np.median(ex_sub["P_raw_db"], 0), np.median(ex_sub["TBCR_db"], 0), ex_sub["f_peak_h1"], cal, h1_is_peak=ex_sub["h1_is_peak"], mod_band_db=ex_sub["mod_band_db"], cfg=cfg_full)
    _ok(15, "Real -12 sounding fundamental preserved", 36 in s_sub, f"S={s_sub}")

    # #16 Odd-only reed protection under C3 (k=48 odd harmonics -> keeps 48, NOT 67!)
    w_odd = _mk_tone(48, 48000, 0.8, pan=0.0, amp=1.0, roll=1.0, odd_only=True) * (FS * 0.08)
    ex_odd = bank48.extract(w_odd, centers_samp=c_pts)
    s_odd, _, _ = infer_frame_g02s3a(np.mean(ex_odd["V_mr"], 0), np.median(ex_odd["P_raw_db"], 0), np.median(ex_odd["TBCR_db"], 0), ex_odd["f_peak_h1"], cal, h1_is_peak=ex_odd["h1_is_peak"], mod_band_db=ex_odd["mod_band_db"], cfg=cfg_full)
    _ok(16, "Odd-only reed preserved under C3", s_odd == [48], f"S={s_odd}")

    # #17 Soft center real bass under wide L/R fifth (E2 40 center -14 dB + E3 52 L + B3 59 R -> keeps 40!)
    w_cb = (0.20 * _mk_tone(40, 48000, 0.8, pan=0.0, roll=1.3) + _mk_tone(52, 48000, 0.8, pan=-0.95) + _mk_tone(59, 48000, 0.8, pan=0.95)) * (FS * 0.08)
    ex_cb = bank48.extract(w_cb, centers_samp=c_pts)
    s_cb, _, _ = infer_frame_g02s3a(np.mean(ex_cb["V_mr"], 0), np.median(ex_cb["P_raw_db"], 0), np.median(ex_cb["TBCR_db"], 0), ex_cb["f_peak_h1"], cal, h1_is_peak=ex_cb["h1_is_peak"], mod_band_db=ex_cb["mod_band_db"], cfg=cfg_full)
    _ok(17, "Real center bass E2 retained under L/R fifth", all(k in s_cb for k in (40, 52, 59)), f"S={s_cb}")

    # #18 Saturated fifth IMD E3+B3 (52+59) + exact f_59 - f_52 at -14 dB (match cos(pi/4) center gain!) -> rejects phantom 40!
    f52, f59 = float(b1.midi_to_hz(52)), float(b1.midi_to_hz(59))
    tt = np.arange(38400, dtype=np.float64) / 48000.0
    imd = (0.20 * math.sqrt(0.5)) * np.sin(2.0 * math.pi * (f59 - f52) * tt)
    w_imd = (_mk_tone(52, 48000, 0.8, pan=0.0) + _mk_tone(59, 48000, 0.8, pan=0.0) + np.column_stack([imd, imd])) * (FS * 0.08)
    ex_imd = bank48.extract(w_imd, centers_samp=c_pts)
    s_imd, _, _ = infer_frame_g02s3a(np.mean(ex_imd["V_mr"], 0), np.median(ex_imd["P_raw_db"], 0), np.median(ex_imd["TBCR_db"], 0), ex_imd["f_peak_h1"], cal, h1_is_peak=ex_imd["h1_is_peak"], mod_band_db=ex_imd["mod_band_db"], cfg=cfg_full)
    _ok(18, "Fifth IMD at -14 dB rejected (no phantom 40)", s_imd == [52, 59], f"S={s_imd}")

    # #19 Missing-h2 -19 ghost rejection: C2 admits weak -21 dB 51 leak (tb1=7.7 < 8, NO h2),
    # Step 3a (C3) cures it back to [70]; clean noiseless +32 dB sine at 51 stays protected (`[51, 70]`).
    f51 = float(b1.midi_to_hz(51))
    g51 = (0.08 * math.sqrt(0.5)) * np.sin(2.0 * math.pi * f51 * tt)
    rng19 = np.random.default_rng(19)
    raw_n19 = rng19.normal(0.0, 1.0, (38400, 2))
    fr19 = np.fft.rfftfreq(38400, 1.0 / 48000.0)
    bp19 = np.fft.irfft(np.fft.rfft(raw_n19, axis=0) * ((fr19 >= 110.0) & (fr19 <= 210.0)).astype(float)[:, None], n=38400, axis=0)
    bp19 /= max(float(np.std(bp19)), 1e-12)
    w_m19 = (_mk_tone(70, 48000, 0.8, pan=0.0, roll=1.2) + np.column_stack([g51, g51]) + 0.070 * bp19) * (FS * 0.08)
    ex_m19 = bank48.extract(w_m19, centers_samp=c_pts)
    pr_m19, tb_m19, v6_m19 = np.median(ex_m19["P_raw_db"], 0), np.median(ex_m19["TBCR_db"], 0), np.mean(ex_m19["V_mr"], 0)
    s_m19_c2, _, _ = infer_frame_g02s3a(v6_m19, pr_m19, tb_m19, ex_m19["f_peak_h1"], cal, h1_is_peak=ex_m19["h1_is_peak"], mod_band_db=ex_m19["mod_band_db"], cfg=S3aConfig(use_c1=True, use_c2=True))
    s_m19, _, _ = infer_frame_g02s3a(v6_m19, pr_m19, tb_m19, ex_m19["f_peak_h1"], cal, h1_is_peak=ex_m19["h1_is_peak"], mod_band_db=ex_m19["mod_band_db"], cfg=cfg_full)
    tb51_clut = float(tb_m19[51 - b1.MIDI_LO, 0])
    w_m19_clean = (_mk_tone(70, 48000, 0.8, pan=0.0, roll=1.2) + np.column_stack([g51, g51])) * (FS * 0.08)
    ex_m19c = bank48.extract(w_m19_clean, centers_samp=c_pts)
    s_m19c, _, _ = infer_frame_g02s3a(np.mean(ex_m19c["V_mr"], 0), np.median(ex_m19c["P_raw_db"], 0), np.median(ex_m19c["TBCR_db"], 0), ex_m19c["f_peak_h1"], cal, h1_is_peak=ex_m19c["h1_is_peak"], mod_band_db=ex_m19c["mod_band_db"], cfg=cfg_full)
    # #19 Missing-h2 -19 ghost: hardened C2a & C3 both return [70] on cluttered -21 dB 51 leak (tb1=7.7 < 8, NO h2),
    # while Step 3a's masked-h1 J-drop also rejects [51, 70] -> [70]; clean noiseless +32 dB sine 51 stays protected (`[51, 70]`).
    fl19 = max(float(np.mean(v6_m19)) * 1e-4, 1e-30)
    f19_s = fit_kronecker_g02s3(v6_m19, [51, 70], cal["A_k"], cal["A_k_T"], b1._build_frame_w_noise(v6_m19), fl19, b1)
    f19_r = fit_kronecker_g02s3(v6_m19, [70], cal["A_k"], cal["A_k_T"], b1._build_frame_w_noise(v6_m19), fl19, b1)
    f51_c = float(b1.S3_CENTERS[int(cal["h1_band"][51])])
    near19 = np.abs(b1.S3_CENTERS - f51_c) <= 0.12 * f51_c
    mk19 = np.ones(2 * b1.N_B, dtype=np.float64); mk19[:b1.N_B][near19] = 0.0; mk19[b1.N_B:][near19] = 0.0
    dj19 = (float(np.sum(b1._eval_beta05_weighted_bands(v6_m19, f19_r["V_hat"], fl19, mk19))) / f19_r["z_glob"]) - (float(np.sum(b1._eval_beta05_weighted_bands(v6_m19, f19_s["V_hat"], fl19, mk19))) / f19_s["z_glob"])
    _ok(19, "Missing-h2 -19 leak -> [70] (C2a & C3) & clean sine kept",
        s_m19_c2 == [70] and s_m19 == [70] and tb51_clut < 8.0 and dj19 <= cal["tau_card"] and s_m19c == [51, 70],
        f"C2={s_m19_c2} C3={s_m19} tb1={tb51_clut:.1f} dj_nl={dj19:+.4f} clean={s_m19c}")

    # #20 C4 zone EQ exact theta_z == (0, 0) on mono AND on single hard-panned note!
    w_mono = _mk_tone(48, 48000, 0.8, pan=0.0) * (FS * 0.08)
    ex_mo = bank48.extract(w_mono, centers_samp=c_pts)
    v6_mo = np.mean(ex_mo["V_mr"], 0)
    f_mo = fit_kronecker_g02s3(v6_mo, [48, 55], cal["A_k"], cal["A_k_T"], b1._build_frame_w_noise(v6_mo), 1e-4, b1, use_zone_eq=True)
    w_hp = _mk_tone(48, 48000, 0.8, pan=-1.0) * (FS * 0.08)
    ex_hp = bank48.extract(w_hp, centers_samp=c_pts)
    v6_hp = np.mean(ex_hp["V_mr"], 0)
    f_hp = fit_kronecker_g02s3(v6_hp, [48], cal["A_k"], cal["A_k_T"], b1._build_frame_w_noise(v6_hp), 1e-4, b1, use_zone_eq=True)
    _ok(20, "C4 zone EQ theta_z==(0,0) on mono & single hard-pan", f_mo["theta_zone"] == (0.0, 0.0) and f_hp["theta_zone"] == (0.0, 0.0), f"mono={f_mo['theta_zone']} hp={f_hp['theta_zone']}")

    # #21 C4 zone EQ activates cleanly on dark-Left + bright-Right 2-note chord
    w_db = (_mk_tone(40, 48000, 0.8, pan=-0.9, roll=3.5) + _mk_tone(55, 48000, 0.8, pan=0.9, roll=0.5)) * (FS * 0.08)
    ex_db = bank48.extract(w_db, centers_samp=c_pts)
    v6_db = np.mean(ex_db["V_mr"], 0)
    f_db = fit_kronecker_g02s3(v6_db, [40, 55], cal["A_k"], cal["A_k_T"], b1._build_frame_w_noise(v6_db), max(float(np.mean(v6_db)) * 1e-4, 1e-30), b1, use_zone_eq=True)
    _ok(21, "C4 zone EQ differentiates dark-L vs bright-R", f_db["theta_zone"] != (0.0, 0.0) and "g_2b" in f_db, f"tz={tuple(round(x, 4) for x in f_db['theta_zone'])}")

    # #22 Exact L<->R symmetry (< 1e-12) on ALL new C1-C4 operators + <= 2e-3 on full solver (#335 #1)
    perm = [1, 0, 2, 3, 5, 4]
    ws_a = compute_subset_spatial_witness(v6_anc, np.zeros_like(v6_anc), fl_anc, 38, 50, 12, np.zeros(2 * b1.N_B, dtype=bool), cal["key_h_band"], cal["h1_band"], b1.MIDI_LO, b1.N_B, n_frames=4)
    ws_b = compute_subset_spatial_witness(v6_anc[perm], np.zeros_like(v6_anc), fl_anc, 38, 50, 12, np.zeros(2 * b1.N_B, dtype=bool), cal["key_h_band"], cal["h1_band"], b1.MIDI_LO, b1.N_B, n_frames=4)
    op_err = max(abs(ws_a["d_asin"] - ws_b["d_asin"]), abs(ws_a["d_dop"] - ws_b["d_dop"]), abs(ws_a["ild_base"] + ws_b["ild_base"]))
    wl1, wc1, wr1 = zone_weights_from_ild(0.32)
    wl2, wc2, wr2 = zone_weights_from_ild(-0.32)
    zw_err = max(abs(wl1 - wr2), abs(wr1 - wl2), abs(wc1 - wc2))
    w_sw = np.ascontiguousarray(w_ch[:, ::-1])
    ex_sw = bank48.extract(w_sw, centers_samp=c_pts)
    sa1, sca1, _ = infer_frame_g02s3a(v6_ch, pr_ch, tb_ch, ex_ch["f_peak_h1"], cal, h1_is_peak=ex_ch["h1_is_peak"], mod_band_db=ex_ch["mod_band_db"], cfg=cfg_full)
    sa2, sca2, _ = infer_frame_g02s3a(np.mean(ex_sw["V_mr"], 0), np.median(ex_sw["P_raw_db"], 0), np.median(ex_sw["TBCR_db"], 0), ex_sw["f_peak_h1"], cal, h1_is_peak=ex_sw["h1_is_peak"], mod_band_db=ex_sw["mod_band_db"], cfg=cfg_full)
    full_err = float(np.max(np.abs(sca1 - sca2)))
    _ok(22, "L<->R symmetry (ops <1e-12, full <=2e-3)", op_err < 1e-12 and zw_err < 1e-12 and sa1 == sa2 and full_err <= 2e-3, f"op={op_err:.1e} zw={zw_err:.1e} full={full_err:.2e}")

    # #23 Cross-pan k_hi -> k_hi - 12 guard (faint Left 50 bleed must NOT hijack Right 62!)
    w_xg = (_mk_tone(62, 48000, 0.8, pan=0.95, amp=1.0) + 0.30 * _mk_tone(50, 48000, 0.8, pan=-0.95, amp=1.0)) * (FS * 0.08)
    ex_xg = bank48.extract(w_xg, centers_samp=c_pts)
    s_xg, _, _ = infer_frame_g02s3a(np.mean(ex_xg["V_mr"], 0), np.median(ex_xg["P_raw_db"], 0), np.median(ex_xg["TBCR_db"], 0), ex_xg["f_peak_h1"], cal, h1_is_peak=ex_xg["h1_is_peak"], mod_band_db=ex_xg["mod_band_db"], cfg=cfg_full)
    _ok(23, "Cross-pan Step 3b guard retains 62(R)", 62 in s_xg, f"S={s_xg}")

    # #24 R0_01-style 77/23 panned triad (`38+50+57`, minor-ear ~0.23 <= old 0.25 cliff!) -> C2a MUST NOT emit phantom h=6 (`69`)!
    w_r0 = (
        _mk_tone(38, 48000, 0.8, pan=-0.38, amp=1.0, roll=1.0)
        + _mk_tone(50, 48000, 0.8, pan=-0.46, amp=0.55, roll=1.2)
        + _mk_tone(57, 48000, 0.8, pan=-0.50, amp=0.65, roll=1.1)
    ) * (FS * 0.08)
    ex_r0 = bank48.extract(w_r0, centers_samp=c_pts)
    cfg_12a = S3aConfig(use_c1=True, use_c2a=True)
    s_r0, _, _ = infer_frame_g02s3a(np.mean(ex_r0["V_mr"], 0), np.median(ex_r0["P_raw_db"], 0), np.median(ex_r0["TBCR_db"], 0), ex_r0["f_peak_h1"], cal, h1_is_peak=ex_r0["h1_is_peak"], mod_band_db=ex_r0["mod_band_db"], cfg=cfg_12a, n_frames=4, t_span=0.42)
    _ok(24, "R0_01-style 77/23 triad: C2a emits 0 phantom 69", 69 not in s_r0 and 38 in s_r0, f"S={s_r0}")

    # #25 130 ms 3-pt autopan (4 phases x 5 pitches) & 0.18 s stiff_chorus k=52 -> 0 FP (Entry 048a R2!)
    sh_bad = []
    c_sh = np.array([int(t * 48000) for t in (0.025, 0.0725, 0.120)], dtype=np.int64)
    wb_sh = (0, int(0.13 * 48000))
    ts_sh = float(c_sh[-1] - c_sh[0]) / 48000.0
    for k_ap in (36, 48, 60, 67, 72):
        for ph_ap in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            wa_s = _synth_mod_null_s3("stereo_autopan_full", k_ap, 48000, np.random.default_rng(500 + k_ap + int(ph_ap * 10)), phase=ph_ap)
            ex_as = bank48.extract(wa_s, centers_samp=c_sh, win_bounds=wb_sh)
            sa_s, _, _ = infer_frame_g02s3a(np.mean(ex_as["V_mr"], 0), np.median(ex_as["P_raw_db"], 0), np.median(ex_as["TBCR_db"], 0), ex_as["f_peak_h1"], cal, h1_is_peak=ex_as["h1_is_peak"], mod_band_db=ex_as["mod_band_db"], cfg=cfg_12a, n_frames=3, t_span=ts_sh)
            if sa_s != [k_ap]:
                sh_bad.append(("ap", k_ap, round(ph_ap, 2), sa_s))
    w_sc52 = b1._synth_null_note_s3("stiff_chorus", 52, 48000, np.random.default_rng(20261218))
    c_18 = np.array([int(t * 48000) for t in (0.10, 0.19, 0.28)], dtype=np.int64)
    ex_sc18 = bank48.extract(w_sc52, centers_samp=c_18, win_bounds=(int(0.08 * 48000), int(0.30 * 48000)))
    s_sc18, _, _ = infer_frame_g02s3a(np.mean(ex_sc18["V_mr"], 0), np.median(ex_sc18["P_raw_db"], 0), np.median(ex_sc18["TBCR_db"], 0), ex_sc18["f_peak_h1"], cal, h1_is_peak=ex_sc18["h1_is_peak"], mod_band_db=ex_sc18["mod_band_db"], cfg=cfg_12a, n_frames=3, t_span=0.18)
    if s_sc18 != [52]:
        sh_bad.append(("sc52_0.18", s_sc18))
    # Same-ear M4_06 raw/fitted edge stretch: [0.535, 0.465] with signed_delta=0.56 blocked by `_passes_ear_dom`
    dom_m406 = _passes_ear_dom(np.array([0.535, 0.465]), 1, 0.56)
    _ok(25, "130ms autopan & 0.18s stiff_chorus 0 FP + M4_06 blocked", len(sh_bad) == 0 and (not dom_m406), f"bad={sh_bad[:4]} dom_m406={dom_m406}")

    # #26 Entry 048a unified dominance + tau_asin_short hard cross-pan rescue + exact L==R tie symmetry
    dom_ctr = _passes_ear_dom(np.array([0.50, 0.50]), 1, 0.90)
    dom_c68 = _passes_ear_dom(np.array([0.50, 0.50]), 1, 0.13)
    dom_c_over = _passes_ear_dom(np.array([0.46, 0.54]), 1, 0.42)
    # Hard cross-pan 36(pan=-0.90) + 48(pan=+0.50, -12 dB) under short `t_span=0.095` (`tau_asin_short`) survives!
    w_hc = (_mk_tone(36, 48000, 0.4, pan=-0.90, amp=1.0, roll=1.2) + 0.25 * _mk_tone(48, 48000, 0.4, pan=0.50, roll=1.1)) * (FS * 0.08)
    ex_hc = bank48.extract(w_hc, centers_samp=c_sh, win_bounds=wb_sh)
    s_hc, _, _ = infer_frame_g02s3a(np.mean(ex_hc["V_mr"], 0), np.median(ex_hc["P_raw_db"], 0), np.median(ex_hc["TBCR_db"], 0), ex_hc["f_peak_h1"], cal, h1_is_peak=ex_hc["h1_is_peak"], mod_band_db=ex_hc["mod_band_db"], cfg=cfg_12a, n_frames=3, t_span=ts_sh)
    # Exact L==R symmetric input under C2a yields identical `S` and `0.0` swap score diff on C2a tie path
    w_eq_lr = (_mk_tone(48, 48000, 0.8, pan=0.0) + 0.5 * _mk_tone(55, 48000, 0.8, pan=0.0)) * (FS * 0.08)
    ex_eq = bank48.extract(w_eq_lr, centers_samp=c_pts)
    ex_eq_sw = bank48.extract(np.ascontiguousarray(w_eq_lr[:, ::-1]), centers_samp=c_pts)
    se1, sce1, _ = infer_frame_g02s3a(np.mean(ex_eq["V_mr"], 0), np.median(ex_eq["P_raw_db"], 0), np.median(ex_eq["TBCR_db"], 0), ex_eq["f_peak_h1"], cal, h1_is_peak=ex_eq["h1_is_peak"], mod_band_db=ex_eq["mod_band_db"], cfg=cfg_12a, n_frames=4, t_span=0.42)
    se2, sce2, _ = infer_frame_g02s3a(np.mean(ex_eq_sw["V_mr"], 0), np.median(ex_eq_sw["P_raw_db"], 0), np.median(ex_eq_sw["TBCR_db"], 0), ex_eq_sw["f_peak_h1"], cal, h1_is_peak=ex_eq_sw["h1_is_peak"], mod_band_db=ex_eq_sw["mod_band_db"], cfg=cfg_12a, n_frames=4, t_span=0.42)
    eq_d = float(np.max(np.abs(sce1 - sce2)))
    _ok(26, "Ear-dom + tau_asin_short cross-pan + exact L==R tie",
        dom_ctr and (not dom_c68) and dom_c_over and all(k in s_hc for k in (36, 48)) and se1 == se2 and eq_d == 0.0,
        f"ctr={dom_ctr} c68={dom_c68} hc={s_hc} eq_d={eq_d:.1e}")

    print(f"ALL {passed}/26 SELFTESTS PASS (wall={time.perf_counter()-t0:.2f}s, 0 real audio touched)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return 0
    print("Use --selftest or eval_g02_s3a.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
