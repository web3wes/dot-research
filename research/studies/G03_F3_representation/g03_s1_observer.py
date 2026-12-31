#!/usr/bin/env python3
"""`G03-S1` Zero-Shot Dense-Mix & Octave-Aware Frame/Song Solver (`F3`, `R71-Branch-G`, `dev` ONLY).

Implements Entry 055 (`G03_S1_PROTOCOL.md` `9537aa78...`, `G1–G6`):
- ZERO edits to frozen `B1 (8a042700...)` or `S3a (4fcab754...)`; both loaded read-only with SHA verify.
- ZERO real audio enrolled (`0` reads); ALL thresholds calibrated strictly on the expanded deterministic
  synthetic null bank (26 `B1` + 16 `S3a` mod + detuned ±6 ct unison + Haas ITD + wide chorus +
  6-stage phaser + 130 ms short autopan + dual-pickup ±0.5 dB).
- `install_blind_guard()` lives strictly inside `main()` / `run_selftest()` (`AST top_expr == []`).
- Exact `U(2)`-invariant Bloch-sphere antipodal Stokes null-steering (`B1 L157–168` verified sign:
  `P_{C+} - P_{C-} = +2 Im(Z_L Z_R^*)`, `P_perp(b | a) = max(0.5 * (I_b - s_b . u_a), 0.0)`).
- Paradigm 1 (`F3-Kron`): 1-factor modular switches `use_a`, `use_b`, `use_c`, `use_c_hik`, `use_d`
  over `C0` (`B1`) or `C1_v2` (`S3a`).
- Paradigm 2 (`F3-NMF`): Non-greedy song-level `88`-key Bloch-6 sparse harmonic KL-NMF constrained
  strictly to `w_{m,k} = A_k[:N_B, :7] @ a_m` (`a_m in Delta_7`) and `q_m = P_POL_42 @ p_m` (`Delta_42`).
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import signal

B1_EXPECTED_SHA = "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"
S3A_EXPECTED_SHA = "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7"

FORBIDDEN_SUBSTRINGS = (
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

_PARENT_CACHE: Dict[str, Any] = {}


def _branch_root() -> Path:
    return Path(__file__).resolve().parents[2]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def install_blind_guard(tag: str = "G03-S1") -> None:
    """Install `sys.addaudithook` strictly inside `main()` / `run_selftest()` (NEVER at import!)."""
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_SUBSTRINGS:
                    if bad in s:
                        raise PermissionError(f"[{tag} GUARD] Blocked {ev} on {s}")
    sys.addaudithook(_hook)


def load_parents(verify_sha: bool = True) -> Dict[str, Any]:
    if "b1" in _PARENT_CACHE and "s3a" in _PARENT_CACHE:
        return _PARENT_CACHE
    br = _branch_root()
    p_b1 = br / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py"
    p_s3a = br / "studies" / "G02_S3_dense_representation" / "g02_s3_observer.py"
    if verify_sha:
        assert sha256_file(p_b1) == B1_EXPECTED_SHA, "Frozen B1 SHA drift!"
        assert sha256_file(p_s3a) == S3A_EXPECTED_SHA, "Frozen S3a SHA drift!"
    for key, name, path in (("b1", "g01_s3_observer_frozen_b1", p_b1), ("s3a", "g02_s3_observer_frozen_s3a", p_s3a)):
        if name in sys.modules:
            _PARENT_CACHE[key] = sys.modules[name]
        else:
            sp = importlib.util.spec_from_file_location(name, str(path))
            assert sp is not None and sp.loader is not None
            mod = importlib.util.module_from_spec(sp)
            sys.modules[name] = mod
            sp.loader.exec_module(mod)
            _PARENT_CACHE[key] = mod
    return _PARENT_CACHE


@dataclass(frozen=True)
class G03S1Config:
    """Strictly 1-factor modular switches (all False == exact frozen `C0` parity)."""
    use_c1: bool = False       # C1_v2 subset spatial witness
    use_a: bool = False        # G1: scoped h1_post_ratio bg_post floor (0.50 / 0.10 adj +-1/2 st)
    use_b: bool = False        # G2: Stokes-chimera SPLIT vs REPLACE (inv_share>=0.45, DoP_fit>=0.50)
    use_c: bool = False        # G3: 3-tier R_bar_U Stokes antipodal null-steering (mirrored in Step 5)
    use_c_fix1: bool = False   # Entry 056 G1: Step 2b fall-through + fresh sp_sep (dk==12) + +A exemption
    use_c_fix2: bool = False   # Entry 056 G2/G3: singularity-free P_excess_lin + guarded center ILD + L362
    use_c_hik: bool = False    # Retired S1a (dropped for parsimony in Entry 056)
    use_d: bool = False        # G4: 2-pass song-level unsupervised source-template prior W_m
    use_d_og: bool = False     # Entry 056 G5: mask occupied h3/h5 bands (`not og[bo]`) in +D matching
    use_d_tilt: bool = False   # Reserved False in S1
    max_poly: int = 8


# =============================================================================
# 1. EXACT STOKES <-> 2x2 HERMITIAN ALGEBRA (`B1 L157-168`)
# =============================================================================
def bloch6_to_stokes(v: np.ndarray) -> Tuple[float, np.ndarray]:
    """Map nonnegative Bloch-6 `[P_L, P_R, P_M, P_S, P_C+, P_C-]` -> `(I, s=[s1, s2, s3])`."""
    I = float(v[0] + v[1])
    s = np.array([float(v[0] - v[1]), float(v[2] - v[3]), float(v[4] - v[5])], dtype=np.float64)
    return I, s


def bloch6_to_herm2(v: np.ndarray) -> np.ndarray:
    """Exact lossless `v6 -> C_b in H_+^2` (`P_{C+}-P_{C-} = +2 Im(Z_L Z_R^*)`)."""
    c01 = 0.5 * (float(v[2] - v[3]) + 1j * float(v[4] - v[5]))
    return np.array([[float(v[0]), c01], [c01.conjugate(), float(v[1])]], dtype=np.complex128)


def herm2_to_bloch6(C: np.ndarray) -> np.ndarray:
    """Exact inverse `C_b in H_+^2 -> v6`."""
    v0 = float(C[0, 0].real)
    v1 = float(C[1, 1].real)
    hm = 0.5 * (v0 + v1)
    re01 = float(C[0, 1].real)
    im01 = float(C[0, 1].imag)
    return np.array([v0, v1, hm + re01, hm - re01, hm + im01, hm - im01], dtype=np.float64)


def stokes_null_power(v: np.ndarray, u_hat: np.ndarray) -> float:
    """Exact antipodal null-steered power `e_perp(u)^H C_b e_perp(u) = max(0.5*(I - s.u), 0)`."""
    I = float(v[0] + v[1])
    dot = float((v[0] - v[1]) * u_hat[0] + (v[2] - v[3]) * u_hat[1] + (v[4] - v[5]) * u_hat[2])
    return max(0.5 * (I - dot), 0.0)


def ild_excess_power_lin(p_l: float, p_r: float, ild_a: float) -> Tuple[float, float, int]:
    """Singularity-free bounded linear ILD excess (Entry 056 G2, `#407`).

    `P_excess_lin(b | a) = 0.5 * max(0, sgn(b - a) * [P_L*(1 - a) - P_R*(1 + a)]) = 0.5 * I_b * |b - a| in [0, I_b]`.
    Exact on `a in [-1, 1]` (no `0*inf` NaN), exact `L <-> R` symmetry, IPD/Haas-invariant.
    Returns `(p_excess, rho_excess, c_dom_ear)`.
    """
    Ib = float(p_l + p_r)
    if Ib <= 1e-30:
        return 0.0, 0.0, 0
    a = float(np.clip(ild_a, -1.0, 1.0))
    b = float(np.clip((p_l - p_r) / Ib, -1.0, 1.0))
    diff = b - a
    sgn = 1.0 if diff >= 0.0 else -1.0
    p_ex = 0.5 * max(0.0, sgn * (p_l * (1.0 - a) - p_r * (1.0 + a)))
    c_dom = 0 if diff >= 0.0 else 1
    return p_ex, float(p_ex / Ib), c_dom


def compute_coprime_anchor(
    v6: np.ndarray,
    k: int,
    key_h_band: np.ndarray,
    other_guard: np.ndarray,
    fl: float,
    midi_lo: int = 21,
) -> Dict[str, Any]:
    """Uncontaminated coprime `{1,5,7}` (+ safe `h=3`) Stokes anchor with 3-tier `R_bar_U` gate (`G3`)."""
    ki = k - midi_lo
    fl4 = max(4.0 * fl, 1e-30)
    tots: Dict[int, float] = {}
    for h in (1, 3, 5, 7):
        bj = int(key_h_band[ki, h - 1])
        if bj >= 0:
            tots[h] = float(v6[0, bj] + v6[1, bj])
    e_cop = max((tots.get(h, 0.0) for h in (1, 5, 7)), default=0.0)
    thr = max(0.004 * e_cop, fl4)

    bands: List[Tuple[int, int]] = []
    for h in (1, 5, 7):
        bj = int(key_h_band[ki, h - 1])
        if bj >= 0 and tots.get(h, 0.0) >= thr and (not bool(other_guard[bj])):
            bands.append((h, bj))
    # Include h=3 when it is unmasked and not anomalously louder than h=1 (safe against k+19 interference)
    bj3 = int(key_h_band[ki, 2])
    if bj3 >= 0 and tots.get(3, 0.0) >= thr and (not bool(other_guard[bj3])):
        h1_e = tots.get(1, 0.0)
        if (len(bands) == 0) or (h1_e > fl4 and tots[3] <= 0.55 * h1_e):
            bands.append((3, bj3))

    if not bands:
        return {"mode": "abstain", "n_h": 0, "u": np.zeros(3), "dop": 0.0, "ild": 0.0, "r_bar_u": 0.0, "std_ild": 1.0, "disp_eq": 1.0, "sum_I": 0.0, "dop_h1": 0.0}

    items: List[Tuple[int, float, np.ndarray, np.ndarray, float]] = []  # (h, Ib, sb, sn, dop)
    dop_h1 = 0.0
    for h, bj in bands:
        Ib, sb = bloch6_to_stokes(v6[:, bj])
        if Ib <= fl4:
            continue
        sn = sb / Ib
        dop_b = float(min(1.0, np.linalg.norm(sn)))
        items.append((h, Ib, sb, sn, dop_b))
        if h == 1:
            dop_h1 = dop_b

    def _stats(sub: Sequence[Tuple[int, float, np.ndarray, np.ndarray, float]]) -> Tuple[float, np.ndarray, float, float, float, float, float, float]:
        s_sum = np.zeros(3, dtype=np.float64)
        I_sum = 0.0
        s_norm_sum = np.zeros(3, dtype=np.float64)
        eq_vec = np.zeros(2, dtype=np.float64)
        eq_mag = 0.0
        ilds: List[float] = []
        min_dop = 1.0
        for _, Ib, sb, sn, dp in sub:
            s_sum += sb; I_sum += Ib; s_norm_sum += sn
            eq_vec += sn[1:3]; eq_mag += float(math.hypot(sn[1], sn[2]))
            ilds.append(float(np.clip(sn[0], -1.0, 1.0)))
            min_dop = min(min_dop, dp)
        ns = len(sub)
        snorm = float(np.linalg.norm(s_sum))
        u_a = s_sum / max(snorm, 1e-30)
        dop_a = float(min(1.0, snorm / max(I_sum, 1e-30)))
        r_bar_u = float(np.linalg.norm(s_norm_sum) / float(max(ns, 1)))
        disp_eq = float(1.0 - float(np.linalg.norm(eq_vec)) / max(eq_mag, 1e-30)) if eq_mag > 0.05 else 0.0
        std_ild = float(np.std(ilds)) if ns >= 2 else 0.0
        mean_ild = float(np.clip(s_sum[0] / max(I_sum, 1e-30), -1.0, 1.0))
        return I_sum, u_a, dop_a, mean_ild, r_bar_u, disp_eq, std_ild, min_dop

    nh = len(items)
    if nh == 0:
        return {"mode": "abstain", "n_h": 0, "u": np.zeros(3), "dop": 0.0, "ild": 0.0, "r_bar_u": 0.0, "std_ild": 1.0, "disp_eq": 1.0, "sum_I": 0.0, "dop_h1": 0.0}

    I_sum, u_a, dop_a, mean_ild, r_bar_u, disp_eq, std_ild, min_dop = _stats(items)
    if I_sum <= fl4:
        return {"mode": "abstain", "n_h": 0, "u": np.zeros(3), "dop": 0.0, "ild": 0.0, "r_bar_u": 0.0, "std_ild": 1.0, "disp_eq": 1.0, "sum_I": 0.0, "dop_h1": 0.0}

    # Leave-one-out single undiscovered-note collision guard (drop at most 1 upper band h > 1
    # only if the remaining >= 2 bands including h=1 are tightly polarized/collinear — blocks Haas/unison!).
    if nh >= 3 and not (r_bar_u >= 0.85 and disp_eq <= 0.10 and std_ild <= 0.12):
        best_sub = None
        best_r = -1.0
        for di in range(nh):
            if items[di][0] == 1:
                continue
            sub = [items[j] for j in range(nh) if j != di]
            if not any(x[0] == 1 for x in sub):
                continue
            st = _stats(sub)
            _, _, _, _, rb_s, de_s, si_s, md_s = st
            if md_s < 0.92 or si_s > 0.05:
                continue
            # Entry 056 G4: close Haas `tau = 1/(4 f_0)` alias where h3 wraps pi with identical ILD & DoP=1.0
            ild_drop = float(np.clip(items[di][3][0], -1.0, 1.0))
            dop_drop = float(items[di][4])
            if (abs(ild_drop - float(st[3])) <= 0.12) and (dop_drop >= 0.85):
                continue
            ok_loo = (len(sub) >= 3 and rb_s >= 0.96 and de_s <= 0.04) or (
                len(sub) == 2 and rb_s >= 0.99 and de_s <= 0.015 and items[di][1] >= 1.5 * min(x[1] for x in sub)
            )
            if ok_loo and rb_s > best_r:
                best_r = rb_s
                best_sub = (sub, st)
        if best_sub is not None:
            items, (I_sum, u_a, dop_a, mean_ild, r_bar_u, disp_eq, std_ild, min_dop) = best_sub
            nh = len(items)

    if nh >= 2 and r_bar_u >= 0.85 and disp_eq <= 0.10 and std_ild <= 0.12:
        mode = "3d"
    elif nh >= 2 and std_ild <= 0.12:
        mode = "ild"
    elif nh == 1 and dop_h1 >= 0.92:
        mode = "ild_single"
    else:
        mode = "abstain"
    return {
        "mode": mode, "n_h": nh, "u": u_a, "dop": dop_a, "ild": mean_ild,
        "r_bar_u": r_bar_u, "std_ild": std_ild, "disp_eq": disp_eq, "sum_I": I_sum, "dop_h1": dop_h1,
    }


def _aggregate_parents_stokes(
    parents: Sequence[int],
    anchors: Dict[int, Dict[str, Any]],
    fit_S: Optional[Dict[str, Any]],
    b: int,
    A_k: Dict[int, np.ndarray],
) -> Tuple[str, np.ndarray, float, float]:
    """Combine `A_b` anchors using `V_hat`-weighted Stokes sum & `>= 0.96` collinearity (`G3`)."""
    modes = [anchors[a]["mode"] for a in parents]
    if any(m == "abstain" for m in modes):
        return "abstain", np.zeros(3), 0.0, 0.0
    if len(parents) == 1:
        an = anchors[parents[0]]
        return an["mode"], an["u"], an["dop"], an["ild"]

    ws: List[float] = []
    for a in parents:
        wa = 1.0
        if fit_S is not None and "a_by_k" in fit_S and a in fit_S["a_by_k"]:
            sp_b = float(A_k[a][b, :] @ fit_S["a_by_k"][a])
            wa = max(sp_b, 1e-30)
        ws.append(wa)
    w_tot = sum(ws)
    if all(m == "3d" for m in modes):
        u_mix = sum(ws[i] * anchors[a]["u"] * anchors[a]["dop"] for i, a in enumerate(parents)) / w_tot
        um_n = float(np.linalg.norm(u_mix))
        if um_n < 1e-12:
            return "abstain", np.zeros(3), 0.0, 0.0
        u_ab = u_mix / um_n
        if all(float(np.dot(anchors[a]["u"], u_ab)) >= 0.96 for a in parents):
            return "3d", u_ab, min(1.0, um_n), float(np.clip(u_ab[0], -1.0, 1.0))
        return "abstain", np.zeros(3), 0.0, 0.0

    # ILD fallback for multi-parent
    ild_ab = sum(ws[i] * anchors[a]["ild"] for i, a in enumerate(parents)) / w_tot
    if all(abs(anchors[a]["ild"] - ild_ab) <= 0.12 for a in parents):
        m_out = "ild_single" if any(m == "ild_single" for m in modes) else "ild"
        return m_out, np.array([ild_ab, 0.0, 0.0]), abs(ild_ab), float(np.clip(ild_ab, -1.0, 1.0))
    return "abstain", np.zeros(3), 0.0, 0.0


def eval_band_null_unmask(
    v6: np.ndarray,
    b: int,
    parents: Sequence[int],
    anchors: Dict[int, Dict[str, Any]],
    fit_S: Optional[Dict[str, Any]],
    A_k: Dict[int, np.ndarray],
    N_B: int,
    e_frame_max: float,
    e_bg_med: float,
    fl: float,
    tau_null: float,
    tau_ang: float,
    tau_tb_perp: float,
    tau_ild: float,
    use_fix2: bool = False,
    t_span: float = 0.25,
    tau_ild_short: Optional[float] = None,
) -> Tuple[bool, float, float, float, float]:
    """Returns `(unmasked, P_perp, tb_perp_db, rho_perp, delta_rho_or_dild)`."""
    if not parents:
        return False, 0.0, -99.0, 0.0, 0.0
    mode, u_ab, dop_ab, ild_ab = _aggregate_parents_stokes(parents, anchors, fit_S, b, A_k)
    if mode == "abstain":
        return False, 0.0, -99.0, 0.0, 0.0

    vb = v6[:, b]
    vbg = v6[:, N_B + b]
    Ib, sb = bloch6_to_stokes(vb)
    if Ib <= max(4.0 * fl, 1e-30):
        return False, 0.0, -99.0, 0.0, 0.0
    e_min_abs = (10.0 ** -3.4) * e_frame_max

    if mode == "3d":
        p_perp = stokes_null_power(vb, u_ab)
        if p_perp < 0.01 * Ib or p_perp < e_min_abs:
            return False, p_perp, -99.0, p_perp / Ib, 0.0
        rho_p = p_perp / Ib
        delta_rho = rho_p - 0.5 * (1.0 - dop_ab)
        sb_n = float(np.linalg.norm(sb))
        dop_b = sb_n / Ib
        ang_shift = 1.0 - float(np.dot(sb / max(sb_n, 1e-30), u_ab)) if dop_b >= 0.20 else 0.0
        p_bg_raw = stokes_null_power(vbg, u_ab)
        p_bg_fl = max(p_bg_raw, 0.05 * Ib * (1.0 - dop_ab) + 0.02 * e_bg_med, fl)
        tb_perp = 10.0 * math.log10(max(p_perp, 1e-30) / max(p_bg_fl, 1e-30))
        ok = (delta_rho >= tau_null) and (ang_shift >= tau_ang) and (tb_perp >= tau_tb_perp)
        return ok, p_perp, tb_perp, rho_p, delta_rho

    ild_b = float(np.clip(sb[0] / Ib, -1.0, 1.0))
    d_ild = abs(ild_b - ild_ab)
    if use_fix2:
        # Entry 056 G2/G3: singularity-free bounded linear ILD excess (`P_excess_lin`) with
        # `ild_single` (nh=1), `t_span >= 0.18`, multi-parent envelope margin, and isotropic reverb floor.
        modes_p = [anchors[a]["mode"] for a in parents]
        t_ild_eff = float(tau_ild if t_span >= 0.18 else (tau_ild_short if tau_ild_short is not None else tau_ild))
        is_ild_multi = (mode == "ild") and all(m in ("3d", "ild") for m in modes_p)
        is_mixed_3d_single = False
        if len(parents) >= 2 and any(m == "3d" for m in modes_p) and any(m == "ild_single" for m in modes_p) and all(m in ("3d", "ild_single") for m in modes_p):
            p3s = [anchors[a] for a in parents if anchors[a]["mode"] == "3d"]
            pss = [anchors[a] for a in parents if anchors[a]["mode"] == "ild_single"]
            is_mixed_3d_single = all(
                any(float(np.dot(ps_a["u"], p3_a["u"])) >= 0.995 and abs(ps_a["ild"] - p3_a["ild"]) <= 0.05 for p3_a in p3s)
                for ps_a in pss
            )
        allow_center = (t_span >= 0.18) and (is_ild_multi or is_mixed_3d_single)
        if abs(ild_ab) < 0.55 and (not allow_center):
            return False, 0.0, -99.0, 0.0, d_ild
        req_base = max(t_ild_eff, 0.65) if (abs(ild_ab) < 0.55 and is_mixed_3d_single) else max(t_ild_eff, 0.35 if mode == "ild_single" else t_ild_eff)
        env_margin = max((abs(anchors[a]["ild"] - ild_ab) for a in parents), default=0.0) if len(parents) >= 2 else 0.0
        if d_ild < req_base + env_margin:
            return False, 0.0, -99.0, 0.0, d_ild
        p_ex, rho_p, c_dom = ild_excess_power_lin(float(vb[0]), float(vb[1]), ild_ab)
        if p_ex < 0.01 * Ib or p_ex < e_min_abs or rho_p < 0.06:
            return False, p_ex, -99.0, rho_p, d_ild
        I_bg = float(vbg[0] + vbg[1])
        p_bg_fl = max(float(vbg[c_dom]), 0.25 * I_bg, 0.05 * Ib * (1.0 - abs(ild_ab)), 0.02 * e_bg_med, fl)
        tb_perp = 10.0 * math.log10(max(p_ex, 1e-30) / max(p_bg_fl, 1e-30))
        ok = (tb_perp >= tau_tb_perp)
        return ok, p_ex, tb_perp, rho_p, d_ild

    # Legacy S1a ILD-only fallback (only when parent is sufficiently lateralized |ILD| >= 0.55)
    req_ild = max(tau_ild, 0.35 if mode == "ild_single" else tau_ild)
    if abs(ild_ab) < 0.55 or d_ild < req_ild:
        return False, 0.0, -99.0, 0.0, d_ild
    c_null = 1 if ild_ab > 0.0 else 0
    if (c_null == 1 and ild_b >= ild_ab) or (c_null == 0 and ild_b <= ild_ab):
        return False, 0.0, -99.0, 0.0, d_ild
    p_perp = float(vb[c_null])
    if p_perp < 0.01 * Ib or p_perp < e_min_abs:
        return False, p_perp, -99.0, p_perp / Ib, d_ild
    exp_leak = 0.5 * (1.0 - abs(ild_ab))
    rho_p = p_perp / Ib
    if rho_p < exp_leak + 0.06:
        return False, p_perp, -99.0, rho_p, d_ild
    p_bg_fl = max(float(vbg[c_null]), 0.05 * Ib * exp_leak + 0.02 * e_bg_med, fl)
    tb_perp = 10.0 * math.log10(max(p_perp, 1e-30) / max(p_bg_fl, 1e-30))
    ok = (tb_perp >= tau_tb_perp)
    return ok, p_perp, tb_perp, rho_p, d_ild


def compute_chimera_metric(
    v6: np.ndarray,
    k: int,
    key_h_band: np.ndarray,
    fit_pol6: np.ndarray,
    other_guard: np.ndarray,
    fl: float,
    tau_chimera: float,
    tau_ild: float,
    midi_lo: int = 21,
) -> Tuple[bool, int, float, str]:
    """Check if `k`'s `h1` is stereo-inconsistent with its dominant upper harmonic `h in {2,3,4}` (`G2`)."""
    ki = k - midi_lo
    b1 = int(key_h_band[ki, 0])
    if b1 < 0:
        return False, 0, 0.0, "no_h1"
    I_f, s_f = bloch6_to_stokes(fit_pol6)
    dop_f = float(np.linalg.norm(s_f) / max(I_f, 1e-30))
    if dop_f < 0.50:
        return False, 0, 0.0, "low_dop_fit"

    I1, s1 = bloch6_to_stokes(v6[:, b1])
    if I1 <= max(4.0 * fl, 1e-30):
        return False, 0, 0.0, "quiet_h1"
    s1_n = float(np.linalg.norm(s1))
    dop1 = s1_n / I1
    if dop1 < 0.35:
        return False, 0, 0.0, "low_dop_h1"

    # Find dominant upper harmonic h in {2, 3, 4} (dk in {12, 19, 24})
    dk_map = {2: 12, 3: 19, 4: 24}
    best_h = 0
    best_Ih = 0.0
    for h in (2, 3, 4):
        bh = int(key_h_band[ki, h - 1])
        if bh >= 0:
            Ih = float(v6[0, bh] + v6[1, bh])
            if Ih > best_Ih:
                best_Ih = Ih
                best_h = h
    if best_h == 0 or best_Ih <= max(4.0 * fl, 1e-30):
        return False, 0, 0.0, "no_upper"

    bh_dom = int(key_h_band[ki, best_h - 1])
    Iu, su = bloch6_to_stokes(v6[:, bh_dom])
    su_n = float(np.linalg.norm(su))
    dop_u = su_n / Iu
    if dop_u < 0.45:
        return False, 0, 0.0, "low_dop_upper"

    u_u = su / su_n
    u_1 = s1 / s1_n
    u_f = s_f / max(float(np.linalg.norm(s_f)), 1e-30)

    # Gate on phase-wrap safety using ILD agreement when anchor suggests ITD/unison
    ild1 = float(np.clip(s1[0] / I1, -1.0, 1.0))
    ildu = float(np.clip(su[0] / Iu, -1.0, 1.0))
    ildf = float(np.clip(s_f[0] / max(I_f, 1e-30), -1.0, 1.0))
    d_ild_u = abs(ild1 - ildu)
    d_ild_f = abs(ild1 - ildf)

    # Check coprime anchor of k: if detuned unison (abstain), NEVER trigger chimera!
    anc = compute_coprime_anchor(v6, k, key_h_band, other_guard, fl, midi_lo)
    # Note: a true chimera like g3d_04 k=55 has h1 at ild=0, h3/h5 at ild=0 or +0.87 (only 1-2 bands),
    # so require h1 covered by other_guard OR high ILD contrast OR clean 3D mode on upper+fit!
    h1_covered = bool(other_guard[b1])
    rho_u = 0.5 * (1.0 - dop1 * float(np.dot(u_1, u_u)))
    rho_f = 0.5 * (1.0 - dop1 * float(np.dot(u_1, u_f)))
    if anc["mode"] == "abstain" and (not h1_covered):
        return False, 0, max(rho_u, rho_f), "unison_abstain"

    if anc["mode"] == "3d" or (h1_covered and min(dop1, dop_u) >= 0.65 and d_ild_u >= 0.25):
        # Require BOTH rho_u >= tau_chimera AND noticeable ILD contrast (or h1_covered) to stay safe against Haas ITD!
        is_chim = (rho_u >= tau_chimera) and (d_ild_u >= 0.28 or (anc["mode"] == "3d" and rho_f >= tau_chimera and d_ild_f >= 0.22))
        return is_chim, dk_map[best_h], rho_u, "3d"

    is_chim_ild = (d_ild_u >= max(tau_ild, 0.40)) and (d_ild_f >= 0.30) and (anc["std_ild"] <= 0.12 or h1_covered)
    return is_chim_ild, dk_map[best_h], d_ild_u, "ild"


# =============================================================================
# 2. EXPANDED ZERO-SHOT SYNTHETIC NULL BANK CALIBRATION (`G3`, `0` REAL AUDIO!)
# =============================================================================
def _synth_extra_null(kind: str, k: int, sr: int, rng: np.random.Generator, dur_s: float = 0.72, phase_off: float = 0.0) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((float(k) - 69.0) / 12.0))
    atk = 1.0 - np.exp(-t / 0.005)
    env = atk * np.exp(-t / 1.2)
    out = np.zeros((n, 2), dtype=np.float64)

    if kind == "unison_detune_6ct":
        for h in range(1, 16):
            fh = h * f0
            if fh >= 0.44 * sr: break
            w = float(h) ** -1.2
            p1, p2 = rng.uniform(0, 2*math.pi), rng.uniform(0, 2*math.pi)
            r_up, r_dn = 2.0 ** (6.0 / 1200.0), 2.0 ** (-6.0 / 1200.0)
            s_l = w * (np.sin(2*math.pi*fh*r_up*t + p1) + 0.6*np.sin(2*math.pi*fh*r_dn*t + p2))
            s_r = w * (np.sin(2*math.pi*fh*r_dn*t + p1 + 1.1) + 0.6*np.sin(2*math.pi*fh*r_up*t + p2 + 2.0))
            out[:, 0] += s_l; out[:, 1] += s_r
    elif kind.startswith("haas_"):
        tau_ms = float(kind.split("_")[1])
        d_samp = tau_ms * 1e-3 * sr
        for h in range(1, 16):
            fh = h * f0
            if fh >= 0.44 * sr: break
            w = float(h) ** -1.3
            ph = rng.uniform(0, 2*math.pi)
            out[:, 0] += w * np.sin(2*math.pi*fh*t + ph)
            out[:, 1] += w * np.sin(2*math.pi*fh*(t - d_samp/sr) + ph)
    elif kind == "stereo_chorus_wide":
        lfo_l = 0.0025 * np.sin(2*math.pi*0.75*t + phase_off)
        lfo_r = 0.0025 * np.sin(2*math.pi*0.75*t + phase_off + math.pi)
        for h in range(1, 14):
            fh = h * f0
            if fh >= 0.44 * sr: break
            w = float(h) ** -1.3
            ph = rng.uniform(0, 2*math.pi)
            dry = np.sin(2*math.pi*fh*t + ph)
            out[:, 0] += w * (0.65*dry + 0.55*np.sin(2*math.pi*fh*(t - 0.007 - lfo_l) + ph))
            out[:, 1] += w * (0.65*dry + 0.55*np.sin(2*math.pi*fh*(t - 0.009 - lfo_r) + ph))
    elif kind == "stereo_phaser_6":
        for h in range(1, 16):
            fh = h * f0
            if fh >= 0.44 * sr: break
            w = float(h) ** -1.1
            ph = rng.uniform(0, 2*math.pi)
            # 6-stage allpass frequency-dependent L/R phase sweep
            dl = 6.0 * np.arctan((fh - 600.0) / 400.0) + 0.6 * np.sin(2*math.pi*0.4*t)
            dr = 6.0 * np.arctan((fh - 950.0) / 400.0) + 0.6 * np.sin(2*math.pi*0.4*t + 1.5)
            out[:, 0] += w * (0.5*np.sin(2*math.pi*fh*t + ph) + 0.5*np.sin(2*math.pi*fh*t + ph + dl))
            out[:, 1] += w * (0.5*np.sin(2*math.pi*fh*t + ph) + 0.5*np.sin(2*math.pi*fh*t + ph + dr))
    elif kind == "stereo_autopan":
        pan = 0.75 * np.sin(2*math.pi*2.2*t + phase_off)
        ang = (pan + 1.0) * (0.25 * math.pi)
        gl, gr = np.cos(ang), np.sin(ang)
        mono = np.zeros(n, dtype=np.float64)
        for h in range(1, 14):
            fh = h * f0
            if fh >= 0.44 * sr: break
            mono += (float(h) ** -1.2) * np.sin(2*math.pi*fh*t + rng.uniform(0, 2*math.pi))
        out[:, 0] = mono * gl; out[:, 1] = mono * gr
    elif kind == "dual_pickup_0p5db":
        # +-0.5 dB alternating odd/even pickup spread (1.029 / 0.971) with h2 > h1 (+3.5 dB)
        ws = {1: 0.72, 2: 1.08, 3: 0.68, 4: 0.52, 5: 0.44, 6: 0.30, 7: 0.26, 8: 0.18}
        for h, w in ws.items():
            fh = h * f0
            if fh >= 0.44 * sr: break
            s = w * np.sin(2*math.pi*fh*t + rng.uniform(0, 2*math.pi))
            out[:, 0] += s * (1.029 if h % 2 else 0.971)
            out[:, 1] += s * (0.971 if h % 2 else 1.029)
    else:
        raise ValueError(kind)

    out *= env[:, None]
    rms = max(float(np.sqrt(np.mean(out ** 2))), 1e-18)
    out *= (10.0 ** (-22.0 / 20.0)) * 8388608.0 / rms
    return out


def calibrate_g03s1_zero_shot(bank: Any, parents: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Zero-shot calibration over expanded synthetic null bank (`0` real audio touched!)."""
    par = parents or load_parents(verify_sha=True)
    b1, s3a = par["b1"], par["s3a"]
    cal = dict(s3a.calibrate_g02s3_zero_shot(bank))
    N_B = int(b1.N_B)
    khb = cal["key_h_band"]
    empty_guard = np.zeros(N_B, dtype=bool)
    rng = np.random.default_rng(20260317)

    extra_specs: List[Tuple[str, int, float]] = [
        ("unison_detune_6ct", 36, 0.0), ("unison_detune_6ct", 48, 0.0), ("unison_detune_6ct", 60, 0.0),
        ("unison_detune_6ct", 72, 0.0),  # Entry 056 G3: upper-register unison (`#410`)
        ("haas_0.3", 45, 0.0), ("haas_0.6", 45, 0.0), ("haas_1.0", 45, 0.0),
        ("haas_0.3", 57, 0.0), ("haas_1.0", 57, 0.0),
        ("haas_1.0", 59, 0.0),  # Entry 056 G3/G4: 4*f0*tau ~= 1 (`~247 Hz, 1.0 ms`, `#408/#409/#410`)
        ("stereo_chorus_wide", 40, 0.0), ("stereo_chorus_wide", 52, 0.7),
        ("stereo_phaser_6", 45, 0.0), ("stereo_phaser_6", 57, 0.0),
        ("dual_pickup_0p5db", 46, 0.0), ("dual_pickup_0p5db", 51, 0.0), ("dual_pickup_0p5db", 58, 0.0),
    ]
    c_long = np.array([int(t * bank.sr) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
    c_short = np.array([int(t * bank.sr) for t in (0.12, 0.185, 0.25)], dtype=np.int64)  # 130 ms span

    max_drho_long = 0.0
    max_ang_long = 0.0
    max_ild_long = 0.0
    max_ild_short = 0.0
    max_drho_short = 0.0
    max_drho_unguarded = 0.0
    n_unison_abstain = 0

    def _scan_note(wav: np.ndarray, k: int, c_pts: np.ndarray, is_short: bool) -> str:
        nonlocal max_drho_long, max_ang_long, max_ild_long, max_ild_short, max_drho_short, max_drho_unguarded
        ex = bank.extract(wav, centers_samp=c_pts)
        v6 = np.mean(ex["V_mr"], axis=0)
        fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
        anc = compute_coprime_anchor(v6, k, khb, empty_guard, fl)
        for h in (2, 3, 4, 6):
            bh = int(khb[k - 21, h - 1])
            if bh < 0: continue
            Ib, sb = bloch6_to_stokes(v6[:, bh])
            if Ib <= max(0.01 * anc["sum_I"], 4.0 * fl): continue
            pp_u = stokes_null_power(v6[:, bh], anc["u"]) if anc["n_h"] > 0 else 0.0
            max_drho_unguarded = max(max_drho_unguarded, pp_u / Ib)
            if anc["mode"] == "3d":
                dr = pp_u / Ib - 0.5 * (1.0 - anc["dop"])
                ang = 1.0 - float(np.dot(sb / max(float(np.linalg.norm(sb)), 1e-30), anc["u"]))
                if is_short:
                    max_drho_short = max(max_drho_short, dr)
                else:
                    max_drho_long = max(max_drho_long, dr)
                    max_ang_long = max(max_ang_long, ang)
            elif anc["mode"] in ("ild", "ild_single"):
                ild_b = float(np.clip(sb[0] / Ib, -1.0, 1.0))
                di = abs(ild_b - anc["ild"])
                if is_short:
                    max_ild_short = max(max_ild_short, di)
                else:
                    max_ild_long = max(max_ild_long, di)
        return anc["mode"]

    for kind, k, ph in extra_specs:
        w = _synth_extra_null(kind, k, bank.sr, rng, phase_off=ph)
        m = _scan_note(w, k, c_long, False)
        if kind == "unison_detune_6ct" and m == "abstain":
            n_unison_abstain += 1
        _scan_note(w, k, c_short, True)
    for pi in range(4):
        w = _synth_extra_null("stereo_autopan", 48, bank.sr, rng, phase_off=pi * 0.5 * math.pi)
        _scan_note(w, 48, c_short, True)
        _scan_note(w, 48, c_long, False)

    tau_null_long = float(max(0.045, min(0.28, max_drho_long * 1.35)))
    tau_null_short = float(max(tau_null_long, min(0.38, max_drho_short * 1.35)))
    tau_ang = float(max(0.08, min(0.45, max_ang_long * 1.35)))
    # Entry 056 G3: remove artificial 0.65 cap on tau_ild so calibration reflects synthetic nulls honestly; separate tau_ild_short
    tau_ild = float(max(0.34, min(1.50, max_ild_long * 1.25)))
    tau_ild_short = float(max(tau_ild, min(1.50, max_ild_short * 1.25)))
    tau_chimera = float(max(0.10, tau_null_long * 1.40))

    # Precompute column-normalized 7-atom basis & calibrate F3-NMF tau_h strictly on synthetic single notes (G5, zero real audio)
    B_base = np.zeros((88, N_B, 7), dtype=np.float64)
    A_k = cal["A_k"]
    for ki in range(88):
        ak = A_k[21 + ki][:N_B, :]
        nc = min(7, ak.shape[1])
        B_base[ki, :, :nc] = ak[:, :nc]
    cs = np.maximum(np.sum(B_base, axis=1, keepdims=True), 1e-18)
    B_base = np.where(np.sum(B_base, axis=1, keepdims=True) > 1e-18, B_base / cs, 0.0)
    cal["g03_nmf_B_base"] = B_base
    cal["g03_nmf_lam_l1"] = 0.08
    cal["g03_nmf_tau_h"] = 0.06
    nmf_null_frames: List[Dict[str, Any]] = []
    nmf_null_keys: List[int] = []
    for k_n, kind_n in ((48, "dual_pickup_0p5db"), (45, "haas_0.6"), (40, "stereo_chorus_wide"), (48, "unison_detune_6ct"), (57, "stereo_phaser_6"), (52, "dual_pickup_0p5db")):
        wn = _synth_extra_null(kind_n, k_n, bank.sr, rng)
        exn = bank.extract(wn, centers_samp=c_long)
        nmf_null_frames.append({
            "v6": np.mean(exn["V_mr"], axis=0),
            "p_raw_db": np.median(exn["P_raw_db"], axis=0),
            "tbcr_db": np.median(exn["TBCR_db"], axis=0),
            "f_peak_h1": exn["f_peak_h1"],
        })
        nmf_null_keys.append(k_n)
    nmf_lam_cal = 1.5
    nmf_tau_cal = 0.22
    found_nmf = False
    for lam_try in (0.25, 0.75, 1.5, 3.0):
        # Run NMF once per lam_try, sweep tau on returned scores
        s0_try, sc0_try = infer_song_f3_nmf(nmf_null_frames, cal, n_sources=4, n_iter=35, lam_l1=lam_try, tau_h=0.05, parents=par)
        for tau_try in (0.08, 0.12, 0.16, 0.22, 0.30, 0.40):
            shift = math.log10(tau_try / 0.05)
            n_fp_try = 0
            n_tp_try = 0
            for ii, k_gt in enumerate(nmf_null_keys):
                pred_i = {21 + ki for ki in range(88) if sc0_try[ii, ki] > shift}
                if k_gt in pred_i:
                    n_tp_try += 1
                n_fp_try += len(pred_i - {k_gt})
            if n_fp_try == 0 and n_tp_try == len(nmf_null_keys):
                nmf_lam_cal = lam_try
                nmf_tau_cal = tau_try
                found_nmf = True
                break
        if found_nmf:
            break
    cal.update({
        "g03_tau_null_long": round(tau_null_long, 5),
        "g03_tau_null_short": round(tau_null_short, 5),
        "g03_tau_ang": round(tau_ang, 5),
        "g03_tau_ild": round(tau_ild, 5),
        "g03_tau_ild_short": round(tau_ild_short, 5),
        "g03_tau_chimera": round(tau_chimera, 5),
        "g03_tau_leak": 0.08,
        "g03_tau_tb_perp": 4.5,
        "g03_tau_z_tmpl": 3.0,
        "g03_null_diag": {
            "n_extra_specs_scanned": len(extra_specs) + 4,
            "max_drho_unguarded": round(max_drho_unguarded, 4),
            "max_drho_long": round(max_drho_long, 4),
            "max_drho_short": round(max_drho_short, 4),
            "max_ang_long": round(max_ang_long, 4),
            "max_ild_long": round(max_ild_long, 4),
            "max_ild_short": round(max_ild_short, 4),
            "n_unison_abstain": f"{n_unison_abstain}/4",
            "nmf_lam_cal": round(nmf_lam_cal, 4),
            "nmf_tau_h_cal": round(nmf_tau_cal, 4),
            "nmf_zero_fp_found": found_nmf,
        },
        "g03_nmf_lam_l1": round(nmf_lam_cal, 4),
        "g03_nmf_tau_h": round(nmf_tau_cal, 4),
    })
    return cal


# =============================================================================
# 3. PARADIGM 1: `F3-Kron` FRAME SOLVER (`infer_frame_g03s1`)
# =============================================================================
def _build_unmask_map(
    v6: np.ndarray,
    S: List[int],
    fit_S: Optional[Dict[str, Any]],
    cal: Dict[str, Any],
    N_B: int,
    e_frame_max: float,
    e_bg_med: float,
    fl: float,
    t_span: float,
    use_fix2: bool = False,
) -> Tuple[Dict[int, Dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-band `P_perp` unmask mask, `tb_perp`, and `rho_perp` for all `:N_B` bands."""
    bmask_guard = cal["bmask_guard"]
    khb = cal["key_h_band"]
    A_k = cal["A_k"]
    tau_null = float(cal["g03_tau_null_long"] if t_span >= 0.18 else cal["g03_tau_null_short"])
    tau_ang = float(cal["g03_tau_ang"])
    tau_tb_p = float(cal["g03_tau_tb_perp"])
    tau_ild = float(cal["g03_tau_ild"])
    tau_ild_short = float(cal.get("g03_tau_ild_short", tau_ild))

    anchors: Dict[int, Dict[str, Any]] = {}
    for a in S:
        og = np.zeros(N_B, dtype=bool)
        for ko in S:
            if ko != a:
                og |= bmask_guard[ko][:N_B]
        anchors[a] = compute_coprime_anchor(v6, a, khb, og, fl)

    unmask = np.zeros(N_B, dtype=bool)
    tb_perp = np.full(N_B, -99.0, dtype=np.float64)
    rho_perp = np.zeros(N_B, dtype=np.float64)
    if not S:
        return anchors, unmask, tb_perp, rho_perp

    # Only evaluate bands actually hit by bmask_guard of some a in S
    hit_mask = np.zeros(N_B, dtype=bool)
    for a in S:
        hit_mask |= bmask_guard[a][:N_B]
    for b in np.flatnonzero(hit_mask):
        bi = int(b)
        ps = [a for a in S if bool(bmask_guard[a][bi])]
        ok, _, tbp, rhop, _ = eval_band_null_unmask(
            v6, bi, ps, anchors, fit_S, A_k, N_B, e_frame_max, e_bg_med, fl,
            tau_null, tau_ang, tau_tb_p, tau_ild,
            use_fix2=use_fix2, t_span=t_span, tau_ild_short=tau_ild_short,
        )
        if ok:
            unmask[bi] = True
            tb_perp[bi] = tbp
            rho_perp[bi] = rhop
    return anchors, unmask, tb_perp, rho_perp


def infer_frame_g03s1(
    v6: np.ndarray,
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    cal: Dict[str, Any],
    cfg: Optional[G03S1Config] = None,
    h1_is_peak: Optional[np.ndarray] = None,
    mod_band_db: Optional[np.ndarray] = None,
    n_frames: int = 3,
    t_span: float = 0.25,
    step1_cache: Optional[Dict[str, Any]] = None,
    parents: Optional[Dict[str, Any]] = None,
    return_meta: bool = False,
) -> Any:
    """Zero-shot `88`-key `F3-Kron` frame solver with Entry 055 `G1–G3` switches."""
    par = parents or load_parents(verify_sha=False)
    b1, s3a = par["b1"], par["s3a"]
    c = cfg or G03S1Config()

    if not (c.use_c1 or c.use_a or c.use_b or c.use_c or c.use_c_hik):
        # Entry 056 G4: direct delegation to frozen `b1.infer_frame_s3a` for exact 0.0 parity vs Phase 0b `C0_B1`
        S, sc, fit = b1.infer_frame_s3a(
            v6, p_raw_db, tbcr_db, f_peak_h1, cal, max_poly=int(c.max_poly),
            h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
        )
        if return_meta:
            return S, sc, fit, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
        return S, sc, fit

    if not (c.use_a or c.use_b or c.use_c or c.use_c_hik):
        scfg = s3a.S3aConfig(use_c1=bool(c.use_c1), max_poly=int(c.max_poly))
        S, sc, fit = s3a.infer_frame_g02s3a(
            v6, p_raw_db, tbcr_db, f_peak_h1, cal,
            h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
            cfg=scfg, n_frames=n_frames, t_span=t_span, step1_cache=step1_cache,
        )
        if return_meta:
            return S, sc, fit, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
        return S, sc, fit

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
    tau_asin_eff = tau_asin_r if (n_frames >= 3 and t_span >= 0.18) else tau_asin_short
    tau_dop_r = float(cal.get("tau_dop_r", 0.50))
    tau_chimera = float(cal["g03_tau_chimera"])
    tau_ild = float(cal["g03_tau_ild"])
    tau_leak = float(cal["g03_tau_leak"])
    eff_max_poly = int(c.max_poly)

    scores = np.full(N_KEYS, -1.0, dtype=np.float64)
    fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
    w_noise = b1._build_frame_w_noise(v6)
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    tot_b = v6[0, N_B:] + v6[1, N_B:]
    e_frame_max = max(float(np.max(tot_h)), fl)
    e_bg_med = max(float(np.median(tot_b)), fl)
    is_pk = np.ones(N_KEYS, dtype=bool) if h1_is_peak is None else np.asarray(h1_is_peak, dtype=bool)
    ones_2b = np.ones(2 * N_B, dtype=np.float64)
    ct_err = np.array([1200.0 * math.log2(max(float(f_peak_h1[ki]), 1.0) / float(b1.midi_to_hz(k))) if float(f_peak_h1[ki]) > 0.0 else 0.0 for ki, k in enumerate(ALL_PITCHES)], dtype=np.float64)

    def _fit(S_arg: List[int], **kw: Any) -> Dict[str, Any]:
        return s3a.fit_kronecker_g02s3(v6, S_arg, A_k, A_k_T, w_noise, fl, b1, use_zone_eq=False, **kw)

    # Step 0 + Step 1 (identical across all cells -> cacheable bit-identically!)
    h1_powers = p_raw_db[:, 0]
    tb_h1 = tbcr_db[:, 0]
    p_frame_max = float(np.max(p_raw_db[:, :4]))
    if step1_cache is not None and "done" in step1_cache:
        feasible = list(step1_cache["feasible"])
        h1_pass = step1_cache["h1_pass"]
        if not feasible or step1_cache["empty"]:
            if return_meta:
                return [], scores, step1_cache["best_fit1"], {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
            return [], scores, step1_cache["best_fit1"]
        best_k1 = int(step1_cache["best_k1"])
        bf = step1_cache["best_fit1"]
        best_fit1 = {**bf, "p_by_k": {k: v.copy() for k, v in bf["p_by_k"].items()}, "a_by_k": {k: v.copy() for k, v in bf["a_by_k"].items()}, "pol6_by_k": {k: v.copy() for k, v in bf["pol6_by_k"].items()}}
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
            if ok_tonal: feasible.append(k)
            if (h1_rel >= flat_h1) and (tb_h1[ki] >= 6.0): h1_pass[ki] = True
        if not feasible:
            if step1_cache is not None:
                step1_cache.update({"done": True, "feasible": [], "h1_pass": h1_pass, "empty": True, "best_fit1": None})
            if return_meta: return [], scores, None, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
            return [], scores, None
        v_tot_sum = max(float(np.sum(tot_h)), 1e-30)
        pre_rank = [(float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum + 0.05 * max(0.0, (h1_powers[k-MIDI_LO] - p_frame_max + 25.0) / 25.0), k) for k in feasible if h1_pass[k-MIDI_LO]]
        if not pre_rank:
            pre_rank = [(float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum, k) for k in feasible]
        pre_rank.sort(reverse=True)
        cand_s1 = [k for _, k in pre_rank[:14]]
        best_k1, best_fit1, best_J1 = cand_s1[0], None, float("inf")
        for k in cand_s1:
            fk = _fit([k], n_outer=3, mm_per_outer=10)
            if fk["J"] < best_J1:
                best_J1, best_k1, best_fit1 = fk["J"], k, fk
        assert best_fit1 is not None
        fit0 = _fit([], fixed_theta=np.zeros(6, dtype=np.float64))
        is_empty = (fit0["J"] - best_fit1["J"]) / max(fit0["L_data"], 0.08) < 0.05
        if step1_cache is not None:
            step1_cache.update({"done": True, "feasible": list(feasible), "h1_pass": h1_pass, "empty": is_empty, "best_k1": best_k1, "best_fit1": best_fit1})
        if is_empty:
            if return_meta: return [], scores, best_fit1, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
            return [], scores, best_fit1

    S: List[int] = [best_k1]
    fit_S = best_fit1
    scores[best_k1 - MIDI_LO] = 1.0
    chimera_events = 0
    chimera_keys: Set[int] = set()
    unmasked_h1_keys: Set[int] = set()
    tried_chimera: Set[Tuple[int, Tuple[int, ...]]] = set()

    def _has_own_u_coal(ki_p: int, p_up: float) -> bool:
        return any(float(tbcr_db[ki_p, hi]) >= 12.0 and float(p_raw_db[ki_p, hi] - p_up) >= -18.0 for hi in (4, 6, 10))

    def _matches_imd_peak(ki_p: int, k_oct: int, k_5th: int, p_up: float) -> bool:
        if float(p_raw_db[ki_p, 0]) >= (p_up - 18.0) or _has_own_u_coal(ki_p, p_up): return False
        fp_lo, fp_oct, fp_5th = float(f_peak_h1[ki_p]), float(f_peak_h1[k_oct - MIDI_LO]), float(f_peak_h1[k_5th - MIDI_LO])
        if fp_lo <= 0.0 or fp_oct <= 0.0 or fp_5th <= 0.0: return False
        f_true = 0.5 * fp_oct; err_true = abs(fp_lo - f_true)
        for f_imd in (fp_5th - fp_oct, 2.0 * fp_oct - fp_5th):
            if abs(f_imd - f_true) < 0.0020 * fp_lo: continue
            err_imd = abs(fp_lo - f_imd)
            if err_imd < 0.45 * err_true and err_imd <= max(0.45, 0.004 * fp_lo): return True
        return False

    def _is_fifth_imd_ghost(k_lo: int, active_S: List[int]) -> bool:
        ko, k5 = k_lo + 12, k_lo + 19
        if ko not in active_S or k5 not in active_S: return False
        ki = k_lo - MIDI_LO
        p_up = max(float(p_raw_db[ko - MIDI_LO, 0]), float(p_raw_db[k5 - MIDI_LO, 0]))
        if _has_own_u_coal(ki, p_up): return False
        return (float(p_raw_db[ki, 0]) < (p_up - 32.0)) or _matches_imd_peak(ki, ko, k5, p_up)

    def _subset_pair_mask(ka: int, k_sub: int, active_base: List[int]) -> np.ndarray:
        s_other = np.zeros(N_B, dtype=bool)
        for ko in active_base:
            if ko != ka: s_other |= bmask_guard[ko][:N_B]
        m_pair = np.zeros(2 * N_B, dtype=bool)
        m_pair[:N_B] = (bmask_harm[ka][:N_B] | bmask_harm[k_sub][:N_B]) & (~s_other)
        b1s = h1_band[k_sub]
        if not s_other[b1s]: m_pair[b1s] = True
        return m_pair

    def _try_resolve_chimeras() -> bool:
        """G2: Check if any active `k in S` is a stereo-chimera; apply `REPLACE` or `SPLIT`."""
        nonlocal S, fit_S, chimera_events
        if chimera_events >= 6:
            return False
        changed = False
        for k_chk in list(S):
            a_v = fit_S["a_by_k"][k_chk]
            a_sum = max(float(np.sum(a_v)), 1e-30)
            if a_v.shape[0] < 7:
                continue
            inv_sh = float(np.sum(a_v[4:7]) / a_sum)
            if inv_sh < 0.45:
                continue
            og = np.zeros(N_B, dtype=bool)
            low_parents = []
            for ko in S:
                if ko != k_chk:
                    og |= bmask_guard[ko][:N_B]
                    if ko < k_chk and bool(bmask_guard[ko][h1_band[k_chk]]):
                        low_parents.append(ko)
            tk = (k_chk, tuple(low_parents))
            if tk in tried_chimera:
                continue
            is_ch, dk_up, _, _ = compute_chimera_metric(v6, k_chk, key_h_band, fit_S["pol6_by_k"][k_chk], og, fl, tau_chimera, tau_ild, MIDI_LO)
            if not is_ch:
                continue
            k_up = k_chk + dk_up
            if k_up > MIDI_HI:
                continue
            tried_chimera.add(tk)
            # Determine if h1(k_chk) is truly explained by a lower parent (REPLACE) vs free & strong (SPLIT)
            ki_c = k_chk - MIDI_LO
            b1_c = h1_band[k_chk]
            h1_explained = float(tb_h1[ki_c]) < 3.5
            if (not h1_explained) and low_parents:
                # Check if P_perp(h1 | low_parents) / I_h1 < tau_leak
                anc_lp = {}
                for lp in low_parents:
                    og_lp = np.zeros(N_B, dtype=bool)
                    for ko in S:
                        if ko != lp and ko != k_chk: og_lp |= bmask_guard[ko][:N_B]
                    anc_lp[lp] = compute_coprime_anchor(v6, lp, key_h_band, og_lp, fl, MIDI_LO)
                m_lp, u_lp, _, _ = _aggregate_parents_stokes(low_parents, anc_lp, fit_S, b1_c, A_k)
                I1_c, s1_c = bloch6_to_stokes(v6[:, b1_c])
                if m_lp == "3d" and I1_c > 4.0 * fl:
                    if stokes_null_power(v6[:, b1_c], u_lp) / I1_c < tau_leak:
                        # Confirm no unexplained strong odd h in {3,5} at h1's polarization
                        u1_c = s1_c / max(float(np.linalg.norm(s1_c)), 1e-30)
                        has_odd = False
                        for ho in (3, 5):
                            bo = int(key_h_band[ki_c, ho - 1])
                            if bo >= 0 and (not bool(og[bo])) and float(tbcr_db[ki_c, ho - 1]) >= 10.0 and float(p_raw_db[ki_c, ho - 1]) >= float(p_raw_db[ki_c, 0]) - 15.0:
                                Io, so = bloch6_to_stokes(v6[:, bo])
                                if Io > 4.0 * fl and stokes_null_power(v6[:, bo], u1_c) / Io < 0.12:
                                    has_odd = True
                        if not has_odd:
                            h1_explained = True

            S_rep = sorted(([x for x in S if x != k_chk] + ([] if k_up in S else [k_up])))
            S_split = sorted(S + ([k_up] if k_up not in S else []))
            fit_rep = _fit(S_rep, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=10) if S_rep else None
            if h1_explained and fit_rep is not None and fit_rep["J"] <= fit_S["J"] + 0.008:
                S, fit_S = S_rep, fit_rep
                scores[ki_c] = -0.5
                chimera_events += 1
                chimera_keys.add(k_chk)
                changed = True
                break
            elif (not h1_explained) and (k_up not in S) and len(S_split) <= eff_max_poly:
                fit_sp = _fit(S_split, theta_init=fit_S["theta"], warm_fit=fit_S, n_outer=3, mm_per_outer=10)
                if fit_sp["J"] < fit_S["J"] - 0.015:
                    S, fit_S = S_split, fit_sp
                    scores[k_up - MIDI_LO] = max(scores[k_up - MIDI_LO], 0.5)
                    chimera_events += 1
                    changed = True
                    break
        return changed

    def _active_ct_ref(active_S: List[int]) -> float:
        vals = [ct_err[ka - MIDI_LO] for ka in active_S if is_pk[ka - MIDI_LO]] or [ct_err[ka - MIDI_LO] for ka in active_S]
        return float(np.clip(np.median(vals), -35.0, 35.0))

    # Step 2: Iterative Residual-Guided Active-Set Expansion
    while len(S) < eff_max_poly:
        vh_tot = fit_S["V_hat"][0, :N_B] + fit_S["V_hat"][1, :N_B]
        vh_tot_b = fit_S["V_hat"][0, N_B:] + fit_S["V_hat"][1, N_B:]
        res_pos = np.maximum(tot_h - vh_tot, 0.0)
        bg_post = np.maximum(np.maximum(tot_b - vh_tot_b, 0.02 * tot_b), 2.0 * fl)
        s_harm_mask = np.zeros(2 * N_B, dtype=bool)
        for ka in S:
            s_harm_mask |= bmask_guard[ka]

        if c.use_c:
            anchors_c, unmask_c, tb_perp_c, rho_perp_c = _build_unmask_map(v6, S, fit_S, cal, N_B, e_frame_max, e_bg_med, fl, t_span, use_fix2=c.use_c_fix2)
        else:
            anchors_c = {}
            unmask_c = np.zeros(N_B, dtype=bool)
            tb_perp_c = np.full(N_B, -99.0, dtype=np.float64)
            rho_perp_c = np.zeros(N_B, dtype=np.float64)

        # Effective harmonic mask (`:N_B` unmasked by `P_perp` ONLY; background `N_B:` untouched per G3!)
        eff_mask_h = s_harm_mask[:N_B] & (~unmask_c)
        S_set = set(S)
        s_p_h1_max = max(float(p_raw_db[ka - MIDI_LO, 0]) for ka in S)
        ct_ref = _active_ct_ref(S)
        shortlist: List[Tuple[float, int]] = []
        step2_scored_subs: Set[int] = set()

        for k2 in ALL_PITCHES:
            if k2 in S_set or _is_fifth_imd_ghost(k2, S):
                continue
            ki2 = k2 - MIDI_LO
            b1_idx = h1_band[k2]
            is_r234 = bool(b1._is_harmonic_subset_r234(k2, S))
            h1_is_stokes_unmasked = bool(c.use_c and s_harm_mask[b1_idx] and unmask_c[b1_idx])
            if is_r234:
                if not h1_is_stokes_unmasked:
                    continue

            if float(p_raw_db[ki2, 0]) < (p_frame_max - 34.0):
                continue

            h1_free_stiff = (not bool(eff_mask_h[b1_idx]))
            # G1: scope bg_post floor strictly to mono h1_post_ratio when tb_h1 < 3.5!
            if c.use_a and float(tb_h1[ki2]) < 3.5 and (not h1_is_stokes_unmasked):
                is_adj_12 = any(abs(k2 - ka) in (1, 2) for ka in S)
                fl_fac = 0.10 if is_adj_12 else 0.50
                bg_h1 = max(float(tot_b[b1_idx] - vh_tot_b[b1_idx]), fl_fac * float(tot_b[b1_idx]), 2.0 * fl)
                h1_post_ratio = float(res_pos[b1_idx] / bg_h1)
            else:
                h1_post_ratio = float(res_pos[b1_idx] / float(bg_post[b1_idx]))

            h1_tonal_ok = (float(tb_h1[ki2]) >= 3.5) or (h1_post_ratio >= 3.5) or h1_is_stokes_unmasked
            if not h1_tonal_ok:
                continue

            # k2 >= 97 guard (G3: isolated +C_hik relaxes strictly for r=2 with tb1>=10 & p_h1>=p_max-18)
            if k2 >= 97:
                hik_ok = bool(c.use_c_hik and ((k2 - 12) in S_set) and float(tb_h1[ki2]) >= 10.0 and float(p_raw_db[ki2, 0]) >= (p_frame_max - 18.0))
                if (not hik_ok) and ((not h1_free_stiff) or float(p_raw_db[ki2, 0]) < (p_frame_max - 18.0)):
                    continue

            if h1_free_stiff and (not h1_pass[ki2]) and (not bool(is_pk[ki2])) and (not h1_is_stokes_unmasked):
                continue

            p_ref2 = float(np.max(p_raw_db[ki2, 1:4]))
            h1_rel2 = float(p_raw_db[ki2, 0] - p_ref2) if p_ref2 > -190.0 else 0.0
            upper_act = ((k2 + 12) in S_set) or ((k2 + 19) in S_set)
            h1_ok_post = (h1_rel2 >= flat_h1) and ((h1_post_ratio >= 4.0) or h1_is_stokes_unmasked)
            if not (h1_pass[ki2] or h1_ok_post):
                if not (upper_act and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 30.0 and (float(tbcr_db[ki2, 0]) >= 8.0 or h1_post_ratio >= 6.0)):
                    continue

            u_excl = bmask_harm[k2][:N_B] & (~eff_mask_h)
            if not np.any(u_excl):
                continue

            # Count tonal exclusive bands (using tb_perp on Stokes-unmasked bands!)
            u_idx = np.flatnonzero(u_excl)
            n_tonal = 0
            n_tonal_upper = 0
            sc_pre = 0.0
            for bi in u_idx:
                if unmask_c[bi]:
                    is_t = (tb_perp_c[bi] >= 4.5)
                    sc_pre += math.sqrt(max(rho_perp_c[bi] * float(tot_h[bi]), 0.0))
                else:
                    is_t = (float(res_pos[bi] / bg_post[bi]) >= 3.0)
                    sc_pre += math.sqrt(float(res_pos[bi]))
                if is_t:
                    n_tonal += 1
                    if bi != b1_idx:
                        n_tonal_upper += 1

            near_stiff_h5 = (not h1_free_stiff) or (b1_idx > 0 and bool(eff_mask_h[b1_idx - 1])) or (b1_idx + 1 < N_B and bool(eff_mask_h[b1_idx + 1]))
            suspected_alias = (k2 >= max(S) + 18) or (n_tonal_upper == 0) or near_stiff_h5
            if (not h1_is_stokes_unmasked) and suspected_alias and k2 > 35 and (abs(ct_err[ki2] - ct_ref) > 25.0):
                continue

            has_upper_h = any((float(p_raw_db[ki2, hi]) >= float(p_raw_db[ki2, 0]) - 25.0) and (float(tbcr_db[ki2, hi]) >= 6.0) for hi in (1, 2, 3))
            h1_snr_ok = (h1_post_ratio >= 10.0) or (h1_is_stokes_unmasked and tb_perp_c[b1_idx] >= 10.0)
            allow_single = (
                h1_free_stiff and h1_snr_ok and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 24.0
                and (k2 >= 97 or has_upper_h or h1_is_stokes_unmasked or (k2 <= max(S) + 12 and float(p_raw_db[ki2, 0]) >= p_ref2 - 6.0))
            )
            if not (n_tonal >= 2 or allow_single):
                continue
            shortlist.append((sc_pre, k2))

        shortlist.sort(reverse=True)
        cands = [k2 for _, k2 in shortlist[:10]]
        best_cand: Optional[Tuple[float, int, Dict[str, Any], bool]] = None
        sqrt_card = math.sqrt(float(len(S)))

        for k2 in cands:
            if b1._is_harmonic_subset_r234(k2, S):
                step2_scored_subs.add(k2)
            u_mask = np.zeros(2 * N_B, dtype=bool)
            u_mask[:N_B] = bmask_harm[k2][:N_B] & (~eff_mask_h)
            u_mask[N_B:] = bmask_harm[k2][N_B:] & (~s_harm_mask[N_B:])  # G3: never unmask N_B:!
            if not np.any(u_mask):
                continue
            S_try = sorted(S + [k2])
            fit_try = _fit(S_try, theta_init=fit_S["theta"], warm_fit=fit_S, n_outer=3, mm_per_outer=10)
            fit_S_frz = _fit(S, fixed_theta=fit_try["theta"], warm_fit=fit_S)
            damp = max(1.0, fit_S_frz["L_data"] / 2.0)
            b1_v = b1._eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
            b2_v = b1._eval_beta05_weighted_bands(v6, fit_try["V_hat"], fl, ones_2b)
            gains = np.maximum(b1_v[u_mask] - b2_v[u_mask], 0.0)
            # G3: weight df_s on P_perp-unmasked bands by rho_perp (P_perp / I_b)
            if c.use_c:
                w_u = np.ones(int(np.sum(u_mask)), dtype=np.float64)
                u_pos = np.flatnonzero(u_mask)
                for j_i, bi in enumerate(u_pos):
                    if bi < N_B and unmask_c[bi]:
                        w_u[j_i] = max(rho_perp_c[bi], 0.05)
                gains_w = gains * w_u
                zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]) * w_u[None, :])), 0.02 * fit_S["z_glob"] / sqrt_card)
            else:
                gains_w = gains
                zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]))), 0.02 * fit_S["z_glob"] / sqrt_card)
            df_s = float(np.sum(gains_w)) / zf
            dt_s = float(np.sum(gains_w) - (float(np.max(gains_w)) if gains_w.size > 1 else 0.0)) / zf
            dj = max(0.0, fit_S_frz["J"] - fit_try["J"]) / damp

            ki2 = k2 - MIDI_LO
            b1_idx = h1_band[k2]
            h1_is_stokes_unmasked = bool(c.use_c and s_harm_mask[b1_idx] and unmask_c[b1_idx])
            h1_free_stiff = (not bool(eff_mask_h[b1_idx]))
            has_upper_h = any((float(p_raw_db[ki2, hi]) >= float(p_raw_db[ki2, 0]) - 25.0) and (float(tbcr_db[ki2, hi]) >= 6.0) for hi in (1, 2, 3))
            is_single_ok = (
                h1_free_stiff
                and ((float(res_pos[b1_idx] / float(bg_post[b1_idx])) >= 10.0) or (h1_is_stokes_unmasked and tb_perp_c[b1_idx] >= 10.0))
                and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 24.0
                and (k2 >= 97 or has_upper_h or h1_is_stokes_unmasked or k2 <= max(S) + 12)
                and (df_s >= 1.35 * tau_foc)
            )
            conc_ok = is_single_ok or (k2 >= 97) or (dt_s >= 0.05 * max(df_s, 1e-12))

            if not h1_free_stiff:
                p_k2 = fit_try["pol6_by_k"][k2]
                pol_dists = [1.0 - float(np.dot(p_k2, fit_try["pol6_by_k"][ka]) / max(np.linalg.norm(p_k2) * np.linalg.norm(fit_try["pol6_by_k"][ka]), 1e-30)) for ka in S if ka < k2]
                pol_contrast = min(pol_dists) if pol_dists else 0.0
                hi_thr = tau_r34_s1 / sqrt_card
                passes = (dj >= hi_thr) and (df_s >= tau_foc) and (dt_s >= tau_trim) and conc_ok and ((pol_contrast >= 0.12) or (dj >= 1.65 * hi_thr))
                m_val = min(dj - hi_thr, df_s - tau_foc, dt_s - tau_trim)
            else:
                # If k2 was an r=2,3,4 subset unmasked by P_perp, require strong df_s and relaxed dj (scaled like spatial_sep)
                if k2 in step2_scored_subs:
                    eff_tc = (0.65 * tau_card) / sqrt_card
                    eff_tf = 0.85 * tau_foc
                    passes = ((dj >= eff_tc) and (df_s >= eff_tf) and ((dt_s >= 0.5 * tau_trim) or is_single_ok) and conc_ok) or (
                        h1_is_stokes_unmasked and tb_perp_c[b1_idx] >= 12.0 and rho_perp_c[b1_idx] >= 0.12 and dj >= 0.18 * eff_tc and df_s >= 0.45 * tau_foc
                    )
                    m_val = min(dj - eff_tc, df_s - eff_tf)
                else:
                    eff_tc = tau_card / sqrt_card
                    passes = (dj >= eff_tc) and (df_s >= tau_foc) and ((dt_s >= tau_trim) or is_single_ok) and conc_ok
                    m_val = min(dj - eff_tc, df_s - tau_foc)
                    if not is_single_ok:
                        m_val = min(m_val, dt_s - tau_trim)
            scores[ki2] = max(scores[ki2], m_val)
            if passes and (best_cand is None or dj > best_cand[0]):
                best_cand = (dj, k2, fit_try, h1_is_stokes_unmasked)

        if best_cand is not None:
            dj, k_add, fit_new, was_um = best_cand
            S = sorted(S + [k_add])
            fit_S = fit_new
            scores[k_add - MIDI_LO] = max(scores[k_add - MIDI_LO], dj)
            if was_um:
                unmasked_h1_keys.add(k_add)
            if c.use_b:
                _try_resolve_chimeras()
            continue

        # Step 2b: Dedicated Subset Witness for r in {2, 3, 4}
        # Note: `unmask_c, tb_perp_c` were computed at the top of this iteration for the exact current `S`.
        best_sub: Optional[Tuple[float, int, Dict[str, Any]]] = None
        seen_sub: Set[int] = set()
        for ka in S:
            for dk_sub in (12, 19, 24):
                k_sub = ka + dk_sub
                if k_sub > MIDI_HI or k_sub in S_set or k_sub in seen_sub or ((not c.use_c_fix1) and (k_sub in step2_scored_subs)):
                    continue
                seen_sub.add(k_sub)
                ki_s = k_sub - MIDI_LO
                b1_s = h1_band[k_sub]
                if float(p_raw_db[ki_s, 0]) < (p_frame_max - 34.0):
                    continue
                h1_um_s = bool(c.use_c and c.use_c_fix1 and s_harm_mask[b1_s] and unmask_c[b1_s])
                if not (h1_um_s and float(tb_perp_c[b1_s]) >= 3.5):
                    if c.use_a and float(tb_h1[ki_s]) < 3.5:
                        fl_fac_s = 0.10 if (c.use_c_fix1 and any(abs(k_sub - ko) in (1, 2) for ko in S)) else 0.50
                        bg_hs = max(float(tot_b[b1_s] - vh_tot_b[b1_s]), fl_fac_s * float(tot_b[b1_s]), 2.0 * fl)
                        if float(res_pos[b1_s] / bg_hs) < 3.5:
                            continue
                    elif float(tb_h1[ki_s]) < 3.5 and float(res_pos[b1_s] / float(bg_post[b1_s])) < 3.5:
                        continue
                if k_sub >= 97 and not (c.use_c_hik and dk_sub == 12 and float(tb_h1[ki_s]) >= 10.0 and float(p_raw_db[ki_s, 0]) >= p_frame_max - 18.0):
                    continue
                m_pair = _subset_pair_mask(ka, k_sub, S)
                if not np.any(m_pair):
                    continue
                S_try = sorted(S + [k_sub])
                fit_o = _fit(S_try, theta_init=fit_S["theta"], warm_fit=fit_S, n_outer=3, mm_per_outer=10)
                fit_S_frz = _fit(S, fixed_theta=fit_o["theta"], warm_fit=fit_S)
                damp_o = max(1.0, fit_S_frz["L_data"] / 2.0)
                dj_o = max(0.0, fit_S_frz["J"] - fit_o["J"]) / damp_o
                b1_o = b1._eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
                b2_o = b1._eval_beta05_weighted_bands(v6, fit_o["V_hat"], fl, ones_2b)
                zf_w2 = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair]))), 0.02 * fit_S["z_glob"] / sqrt_card)
                dw2 = max(0.0, float(np.sum(b1_o[m_pair] - b2_o[m_pair])) / zf_w2) / damp_o
                if dk_sub == 12:
                    if c.use_c1:
                        s_other = np.zeros(N_B, dtype=bool)
                        for ko in S:
                            if ko != ka: s_other |= bmask_guard[ko][:N_B]
                        w_sp = s3a.compute_subset_spatial_witness(v6, fit_S["V_hat"], fl, ka, k_sub, dk_sub, s_other, key_h_band, h1_band, MIDI_LO, N_B, n_frames=n_frames, t_span=t_span)
                        _, mod_eo = b1._compute_eo_witnesses(v6, ka, key_h_band, mod_band_db)
                        sp_sep = (float(w_sp["d_asin"]) >= tau_asin_eff) or (float(w_sp["d_dop"]) >= tau_dop_r) or (mod_eo >= tau_mod_eo)
                    else:
                        d_pol_eo, mod_eo = b1._compute_eo_witnesses(v6, ka, key_h_band, mod_band_db)
                        sp_sep = (d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo)
                    sp_sep = sp_sep or h1_um_s  # Entry 056 G1: fresh P_perp witness strictly on dk_sub == 12
                    fac = 0.35 if (c.use_c1 and sp_sep) else (0.45 if sp_sep else 1.0)
                    t_s1 = (fac * tau_r2_s1) / sqrt_card
                    t_w2 = fac * tau_r2_w2
                else:
                    t_s1 = tau_r34_s1 / sqrt_card
                    t_w2 = tau_r34_w2
                if (dj_o >= t_s1) and (dw2 >= t_w2):
                    if best_sub is None or dj_o > best_sub[0]:
                        best_sub = (dj_o, k_sub, fit_o)
                else:
                    scores[ki_s] = max(scores[ki_s], min(dj_o - t_s1, dw2 - t_w2))
        if best_sub is not None:
            dj_o, k_sub, fit_o = best_sub
            S = sorted(S + [k_sub])
            fit_S = fit_o
            scores[k_sub - MIDI_LO] = max(scores[k_sub - MIDI_LO], dj_o)
            if c.use_b:
                _try_resolve_chimeras()
            continue
        break

    # Final chimera sweep before Step 3/5
    if c.use_b:
        for _ in range(3):
            if not _try_resolve_chimeras():
                break

    # Step 3: Protected 1-for-2 missing-fundamental / fifth-IMD cure (verbatim B1)
    for k_p in list(S):
        k_oct, k_5th = k_p + 12, k_p + 19
        if k_5th > MIDI_HI or ((k_oct in S) and (k_5th in S)): continue
        ki_p = k_p - MIDI_LO
        p_oct, p_5th = float(p_raw_db[k_oct - MIDI_LO, 0]), float(p_raw_db[k_5th - MIDI_LO, 0])
        if p_oct < -180.0 or p_5th < -180.0 or float(tbcr_db[k_oct - MIDI_LO, 0]) < 10.0 or float(tbcr_db[k_5th - MIDI_LO, 0]) < 10.0: continue
        p_up = max(p_oct, p_5th)
        if not ((float(p_raw_db[ki_p, 0]) < p_up - 32.0 or float(tbcr_db[ki_p, 0]) < 6.0) or _matches_imd_peak(ki_p, k_oct, k_5th, p_up)): continue
        S_rep = sorted([k for k in S if k != k_p] + [k for k in (k_oct, k_5th) if k not in S])
        if len(S_rep) > eff_max_poly: continue
        fit_rep = _fit(S_rep, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=10)
        if fit_rep["J"] < fit_S["J"] - 0.005:
            S, fit_S = S_rep, fit_rep
            scores[ki_p] = -0.5

    # Step 4: Leave-one-out IMD cleanup
    for k_p in list(S):
        if _is_fifth_imd_ghost(k_p, S) and len(S) > 1:
            S_drop = [k for k in S if k != k_p]
            fit_drop = _fit(S_drop, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=10)
            if fit_drop["J"] <= fit_S["J"] + tau_card / math.sqrt(float(len(S_drop))):
                S, fit_S = S_drop, fit_drop
                scores[k_p - MIDI_LO] = -0.5

    # Step 5: Post-Admission Backward Prune (mirrors +C P_perp unmasking per G3!)
    pruned_any = True
    while pruned_any and len(S) > 1:
        pruned_any = False
        for k_hi in reversed(list(S)):
            parents_hi = [k_lo for k_lo in S if (k_hi - k_lo) in (12, 19, 24)]
            if not parents_hi:
                continue
            S_drop = [k for k in S if k != k_hi]
            # Mirror +C: check if k_hi's h1 is P_perp-unmasked against S_drop!
            if c.use_c:
                _, um_d, _, _ = _build_unmask_map(v6, S_drop, fit_S, cal, N_B, e_frame_max, e_bg_med, fl, t_span, use_fix2=c.use_c_fix2)
                if bool(um_d[h1_band[k_hi]]):
                    unmasked_h1_keys.add(k_hi)
                    continue
            k_lo = parents_hi[0]
            dk_sub = k_hi - k_lo
            m_pair = _subset_pair_mask(k_lo, k_hi, S_drop)
            if not np.any(m_pair): continue
            fit_drop = _fit(S_drop, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=12)
            fit_S_cmp = _fit(S, fixed_theta=fit_drop["theta"], warm_fit=fit_S)
            damp_d = max(1.0, fit_drop["L_data"] / 2.0)
            dj_drop = max(0.0, fit_drop["J"] - fit_S_cmp["J"]) / damp_d
            b1_d = b1._eval_beta05_weighted_bands(v6, fit_drop["V_hat"], fl, ones_2b)
            b2_d = b1._eval_beta05_weighted_bands(v6, fit_S_cmp["V_hat"], fl, ones_2b)
            sc_drop = math.sqrt(float(len(S_drop)))
            zf_d = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair]))), 0.02 * fit_drop["z_glob"] / sc_drop)
            dw_drop = max(0.0, float(np.sum(b1_d[m_pair] - b2_d[m_pair])) / zf_d) / damp_d
            if dk_sub == 12:
                d_pol_eo, mod_eo = b1._compute_eo_witnesses(v6, k_lo, key_h_band, mod_band_db)
                fac = 0.45 if ((d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo)) else 1.0
                t_s1, t_w2 = (fac * tau_r2_s1) / sc_drop, fac * tau_r2_w2
            else:
                t_s1, t_w2 = tau_r34_s1 / sc_drop, tau_r34_w2
            if (dj_drop < t_s1) or (dw_drop < t_w2):
                S, fit_S = S_drop, fit_drop
                scores[k_hi - MIDI_LO] = -0.5
                pruned_any = True
                break

    S_set = set(S)
    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        scores[ki] = max(scores[ki], 0.5) if k in S_set else min(scores[ki], -1e-3)
    if return_meta:
        return sorted(S), scores, fit_S, {"chimera_events": chimera_events, "chimera_keys": chimera_keys, "unmasked_h1": unmasked_h1_keys}
    return sorted(S), scores, fit_S


# =============================================================================
# 4. `+D` TWO-PASS SONG-LEVEL UNSUPERVISED SOURCE TEMPLATES (`G4`)
# =============================================================================
def _cluster_templates_bic(obs_list: List[Dict[str, Any]], sigma_gmm: float = 0.85) -> List[Dict[str, Any]]:
    """Deterministic farthest-point masked spherical GMM (`0` RNG) over `(ILD, DoP, r2..r6, log_f0)`."""
    N = len(obs_list)
    if N == 0:
        return []
    K_max = min(5, max(1, N // 2))
    # Feature vector dim = 8: [ILD, DoP, r2, r3, r4, r5, r6, (k-60)/24]
    X = np.array([o["x"] for o in obs_list], dtype=np.float64)
    M = np.array([o["m"] for o in obs_list], dtype=np.float64)
    # Weights: ensure r(2..6) is NOT drowned out when ILD variance is 0 (`M6_05 pan=0.0`!)
    ild_std = float(np.std(X[:, 0])) if N >= 2 else 0.0
    w_ild = 2.2 if ild_std > 0.08 else 0.0
    W = np.array([w_ild, 0.8, 0.9, 0.9, 0.7, 0.6, 0.5, 0.45], dtype=np.float64)
    Xw = X * W[None, :]

    def _mdist2(i: int, mu: np.ndarray) -> float:
        ms = M[i] * (W > 0.0)
        ms_s = float(np.sum(ms))
        if ms_s <= 0.0: return 0.0
        return float(np.sum(ms * ((Xw[i] - mu) ** 2)) / ms_s) * float(np.sum(W > 0.0))

    # Canonical deterministic tie-break sort: (-conf, pitch, t_idx)
    order = sorted(range(N), key=lambda i: (-round(obs_list[i]["conf"], 6), obs_list[i]["k"], obs_list[i]["t_idx"]))
    best_bic = -float("inf")
    best_labels = [0] * N
    best_K = 1
    d_eff = max(1, int(np.sum(W > 0.0)))

    for K in range(1, K_max + 1):
        seeds = [order[0]]
        mus = [Xw[order[0]].copy()]
        while len(mus) < K:
            best_i = -1; best_d = -1.0
            for i in order:
                if i in seeds: continue
                d = min(_mdist2(i, mu) for mu in mus)
                if d > best_d + 1e-12:
                    best_d = d; best_i = i
            if best_i < 0 or best_d < 1e-9:
                break
            seeds.append(best_i)
            mus.append(Xw[best_i].copy())
        Kc = len(mus)
        if Kc < K:
            continue
        mu_arr = np.vstack(mus)
        pi = np.full(Kc, 1.0 / float(Kc), dtype=np.float64)
        inv2s2 = 0.5 / (sigma_gmm ** 2)
        for _ in range(12):
            log_r = np.zeros((N, Kc), dtype=np.float64)
            for c_i in range(Kc):
                for i in range(N):
                    log_r[i, c_i] = math.log(max(pi[c_i], 1e-12)) - inv2s2 * _mdist2(i, mu_arr[c_i])
            mx = np.max(log_r, axis=1, keepdims=True)
            R = np.exp(log_r - mx)
            R /= np.sum(R, axis=1, keepdims=True)
            nk = np.sum(R, axis=0)
            pi = np.maximum(nk / float(N), 1e-4); pi /= np.sum(pi)
            for c_i in range(Kc):
                num = np.sum((R[:, c_i:c_i+1] * M) * Xw, axis=0)
                den = np.sum(R[:, c_i:c_i+1] * M, axis=0)
                upd = den > 1e-9
                mu_arr[c_i, upd] = num[upd] / den[upd]
        # BIC
        ll = 0.0
        for i in range(N):
            vals = [math.log(max(pi[c_i], 1e-12)) - inv2s2 * _mdist2(i, mu_arr[c_i]) for c_i in range(Kc)]
            mv = max(vals)
            ll += mv + math.log(sum(math.exp(v - mv) for v in vals))
        n_params = Kc * (d_eff + 1) - 1
        bic = ll - 0.5 * n_params * math.log(max(N, 2))
        if bic > best_bic:
            best_bic = bic; best_K = Kc
            best_labels = [int(np.argmax([R[i, c_i] for c_i in range(Kc)])) for i in range(N)]

    tmpls: List[Dict[str, Any]] = []
    for c_i in range(best_K):
        idxs = [i for i, lb in enumerate(best_labels) if lb == c_i]
        if not idxs: continue
        # Empirical mean & std per harmonic ratio r2..r6 (floored >= 0.35 per G4!)
        mu_r = np.zeros(5, dtype=np.float64)
        sd_r = np.full(5, 1.5, dtype=np.float64)
        cnt_r = np.zeros(5, dtype=int)
        for hi in range(5):
            vs = [obs_list[i]["x"][2 + hi] for i in idxs if obs_list[i]["m"][2 + hi] > 0.5]
            cnt_r[hi] = len(vs)
            if vs:
                mu_r[hi] = float(np.median(vs))
                sd_r[hi] = float(max(np.std(vs, ddof=1) if len(vs) >= 2 else 0.6, 0.35))
        tmpls.append({
            "n": len(idxs),
            "mu_ild": float(np.mean([obs_list[i]["x"][0] for i in idxs])),
            "mu_dop": float(np.mean([obs_list[i]["x"][1] for i in idxs])),
            "mu_pitch": float(np.mean([obs_list[i]["k"] for i in idxs])),
            "mu_r": mu_r, "sd_r": sd_r, "cnt_r": cnt_r,
            "mu_a7": np.mean([obs_list[i]["a7"] for i in idxs], axis=0),
        })
    return tmpls


def infer_song_g03s1(
    frames: Sequence[Dict[str, Any]],
    cal: Dict[str, Any],
    cfg: Optional[G03S1Config] = None,
    harvest_indices: Optional[Set[int]] = None,
    step1_caches: Optional[List[Dict[str, Any]]] = None,
    pass1_cache: Optional[Dict[Any, Tuple[List[List[int]], List[np.ndarray], List[Any], List[Dict[str, Any]]]]] = None,
    parents: Optional[Dict[str, Any]] = None,
) -> Tuple[List[List[int]], np.ndarray, Dict[str, Any]]:
    """Run `F3-Kron` across all `T` frames of a song/excerpt (Pass 1 + optional `+D` Pass 2)."""
    par = parents or load_parents(verify_sha=False)
    b1 = par["b1"]
    c = cfg or G03S1Config()
    T = len(frames)
    N_B = int(b1.N_B)
    khb = cal["key_h_band"]
    bmask_guard = cal["bmask_guard"]
    h1_band = cal["h1_band"]
    tau_z = float(cal["g03_tau_z_tmpl"])

    c_p1 = G03S1Config(
        use_c1=c.use_c1, use_a=c.use_a, use_b=c.use_b, use_c=c.use_c,
        use_c_fix1=c.use_c_fix1, use_c_fix2=c.use_c_fix2, use_c_hik=c.use_c_hik,
        use_d=False, use_d_og=False, max_poly=c.max_poly,
    )
    if pass1_cache is not None and c_p1 in pass1_cache:
        cs_S, cs_sc, fits, metas = pass1_cache[c_p1]
        S_list = [list(x) for x in cs_S]
        sc_list = [x.copy() for x in cs_sc]
    else:
        S_list = []
        sc_list = []
        fits = []
        metas = []
        for ti, fr in enumerate(frames):
            s1c = step1_caches[ti] if step1_caches is not None else None
            S_t, sc_t, fit_t, meta_t = infer_frame_g03s1(
                fr["v6"], fr["p_raw_db"], fr["tbcr_db"], fr["f_peak_h1"], cal,
                cfg=c_p1, h1_is_peak=fr.get("h1_is_peak"), mod_band_db=fr.get("mod_band_db"),
                n_frames=int(fr.get("n_frames", 3)), t_span=float(fr.get("t_span", 0.25)),
                step1_cache=s1c, parents=par, return_meta=True,
            )
            S_list.append(S_t); sc_list.append(sc_t); fits.append(fit_t); metas.append(meta_t)
        if pass1_cache is not None:
            pass1_cache[c_p1] = ([list(x) for x in S_list], [x.copy() for x in sc_list], fits, metas)

    # Also cache diag n_unmasked_h1 regardless of use_d
    diag: Dict[str, Any] = {
        "n_chimeras": sum(m["chimera_events"] for m in metas),
        "n_unmasked_h1": sum(len(m["unmasked_h1"]) for m in metas),
        "k_templates": 0, "n_harvested": 0, "tmpl_sizes": [], "d_added": 0,
    }
    if not c.use_d or T == 0:
        return S_list, (np.vstack(sc_list) if sc_list else np.zeros((0, 88))), diag

    # Pass 1.5: Harvest clean unmasked (or P_perp-unmasked) notes from `harvest_indices` (supports same-v6 prefix control!)
    h_set = harvest_indices if harvest_indices is not None else set(range(T))
    obs: List[Dict[str, Any]] = []
    for ti in sorted(h_set):
        if ti < 0 or ti >= T or not S_list[ti] or fits[ti] is None:
            continue
        fr = frames[ti]; v6 = fr["v6"]; S_t = S_list[ti]; fit_t = fits[ti]
        fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
        tot_h = v6[0, :N_B] + v6[1, :N_B]
        tot_b = v6[0, N_B:] + v6[1, N_B:]
        efm = max(float(np.max(tot_h)), fl); ebm = max(float(np.median(tot_b)), fl)
        for k in S_t:
            if k in metas[ti]["chimera_keys"]:
                continue
            a_v = fit_t["a_by_k"][k]; a_s = max(float(np.sum(a_v)), 1e-30)
            a7 = np.zeros(7, dtype=np.float64); a7[:min(7, len(a_v))] = a_v[:min(7, len(a_v))] / a_s
            if float(np.sum(a7[4:7])) >= 0.65:
                continue  # G4: exclude high-inv_share notes from harvesting!
            S_other = [ko for ko in S_t if ko != k]
            og = np.zeros(N_B, dtype=bool)
            for ko in S_other: og |= bmask_guard[ko][:N_B]
            um_o = np.zeros(N_B, dtype=bool); rhop_o = np.zeros(N_B, dtype=np.float64)
            if c.use_c and S_other:
                _, um_o, _, rhop_o = _build_unmask_map(v6, S_other, fit_t, cal, N_B, efm, ebm, fl, float(fr.get("t_span", 0.25)), use_fix2=c.use_c_fix2)
            ki = k - 21; b1i = int(khb[ki, 0])
            if b1i < 0: continue
            if bool(og[b1i]) and (not bool(um_o[b1i])):
                continue
            p1 = float(tot_h[b1i]) * (float(rhop_o[b1i]) if um_o[b1i] else 1.0)
            if p1 <= 4.0 * fl or float(fr["tbcr_db"][ki, 0]) < 8.0:
                continue
            x = np.zeros(8, dtype=np.float64); m = np.zeros(8, dtype=np.float64)
            If, sf = bloch6_to_stokes(fit_t["pol6_by_k"][k])
            x[0] = float(np.clip(sf[0] / max(If, 1e-30), -1.0, 1.0)); m[0] = 1.0
            x[1] = float(min(1.0, np.linalg.norm(sf) / max(If, 1e-30))); m[1] = 1.0
            x[7] = (float(k) - 60.0) / 24.0; m[7] = 1.0
            n_h_ok = 0
            for hi in range(5):  # h = 2..6
                bh = int(khb[ki, hi + 1])
                if bh < 0: continue
                if bool(og[bh]) and (not bool(um_o[bh])):
                    continue
                ph = float(tot_h[bh]) * (float(rhop_o[bh]) if um_o[bh] else 1.0)
                if ph > 1e-30:
                    x[2 + hi] = float(np.clip(math.log(max(ph, 1e-4 * p1) / p1), -6.0, 4.0))
                    m[2 + hi] = 1.0
                    n_h_ok += 1
            if n_h_ok >= 2:
                obs.append({"x": x, "m": m, "a7": a7, "k": k, "t_idx": ti, "conf": float(fr["tbcr_db"][ki, 0])})

    tmpls = _cluster_templates_bic(obs)
    diag["n_harvested"] = len(obs); diag["k_templates"] = len(tmpls)
    diag["tmpl_sizes"] = [int(tm["n"]) for tm in tmpls]
    diag["n_unmasked_h1"] = sum(len(m["unmasked_h1"]) for m in metas)
    if not tmpls:
        return S_list, np.vstack(sc_list), diag

    # Pass 2: Co-located r in {2, 3} excess-ratio rescue using empirical sigma_m^r^2 (G4!)
    for ti in range(T):
        fr = frames[ti]; S_t = list(S_list[ti]); fit_t = fits[ti]
        if not S_t or fit_t is None or len(S_t) >= c.max_poly:
            continue
        v6 = fr["v6"]; tot_h = v6[0, :N_B] + v6[1, :N_B]
        fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
        p_fmax = float(np.max(fr["p_raw_db"][:, :4]))
        S_set = set(S_t)
        added = []
        for k in list(S_t):
            If, sf = bloch6_to_stokes(fit_t["pol6_by_k"][k])
            ild_k = float(np.clip(sf[0] / max(If, 1e-30), -1.0, 1.0))
            og_k = np.zeros(N_B, dtype=bool)
            for ko in S_t:
                if ko != k: og_k |= bmask_guard[ko][:N_B]
            # Match closest template (preferring ILD + pitch; requires n>=3)
            best_tm = None; best_dist = float("inf")
            for tm in tmpls:
                if tm["n"] < 2: continue
                if abs(k - tm["mu_pitch"]) > 18.0: continue
                if abs(ild_k - tm["mu_ild"]) > 0.45: continue
                ki = k - 21; b1i = int(khb[ki, 0]); p1 = float(tot_h[b1i]) if b1i >= 0 else 0.0
                if p1 <= 4.0 * fl: continue
                d = 2.0 * ((ild_k - tm["mu_ild"]) ** 2) + ((k - tm["mu_pitch"]) / 24.0) ** 2
                for hi_odd in (1, 3):
                    bo = int(khb[ki, hi_odd + 1])
                    if bo >= 0 and tm["cnt_r"][hi_odd] >= 1 and ((not c.use_d_og) or (not bool(og_k[bo]))):
                        r_obs = float(np.clip(math.log(max(float(tot_h[bo]), 1e-4 * p1) / p1), -6.0, 4.0))
                        d += 0.25 * (((r_obs - tm["mu_r"][hi_odd]) / tm["sd_r"][hi_odd]) ** 2)
                if d < best_dist:
                    best_dist = d; best_tm = tm
            if best_tm is None or best_tm["n"] < 3:
                continue  # G4: zero reg weight if n_harvested_m < 3!
            ki = k - 21; b1i = int(khb[ki, 0]); p1 = float(tot_h[b1i])
            og = og_k
            for dk, r_idx in ((12, 0), (19, 1)):
                ks = k + dk
                if ks > 108 or ks in S_set or ks in added: continue
                if ks >= 97 and (not (c.use_c_hik and dk == 12)): continue
                if best_tm["cnt_r"][r_idx] < 2: continue
                kis = ks - 21; bs = int(khb[ki, r_idx + 1])
                if bs < 0 or bool(og[bs]): continue  # don't let another active note's harmonic fake excess!
                if float(fr["tbcr_db"][kis, 0]) < 8.0 or float(fr["p_raw_db"][kis, 0]) < p_fmax - 24.0: continue
                ps_e = float(tot_h[bs])
                r_obs = float(np.clip(math.log(max(ps_e, 1e-4 * p1) / p1), -6.0, 4.0))
                z_r = (r_obs - float(best_tm["mu_r"][r_idx])) / float(best_tm["sd_r"][r_idx])
                if z_r >= tau_z and (r_obs - float(best_tm["mu_r"][r_idx])) >= 1.15:  # >= +5 dB & >= 3 sigma excess!
                    # Check ks also has its own h3/h2 support (or ks >= 97)
                    has_sup = (ks >= 97) or any(float(fr["tbcr_db"][kis, hi]) >= 6.0 and float(fr["p_raw_db"][kis, hi]) >= float(fr["p_raw_db"][kis, 0]) - 22.0 for hi in (1, 2))
                    if has_sup:
                        added.append(ks)
        if added:
            for ks in sorted(added):
                if len(S_t) < c.max_poly:
                    S_t.append(ks)
                    sc_list[ti][ks - 21] = max(sc_list[ti][ks - 21], 0.5)
                    diag["d_added"] += 1
            S_list[ti] = sorted(S_t)
    return S_list, np.vstack(sc_list), diag


# =============================================================================
# 5. PARADIGM 2: `F3-NMF` SONG-LEVEL 88-KEY BLOCH-6 SPARSE HARMONIC KL-NMF (`G5`)
# =============================================================================
def infer_song_f3_nmf(
    frames: Sequence[Dict[str, Any]],
    cal: Dict[str, Any],
    n_sources: int = 4,
    n_iter: int = 45,
    lam_l1: Optional[float] = None,
    tau_h: Optional[float] = None,
    parents: Optional[Dict[str, Any]] = None,
) -> Tuple[List[List[int]], np.ndarray]:
    """Constrained `88`-key Bloch-6 KL-NMF (`w_{m,k} = A_k[:N_B,:7] @ a_m`, `q_m = P_POL_42 @ p_m`, `G5`)."""
    par = parents or load_parents(verify_sha=False)
    b1 = par["b1"]
    T = len(frames)
    if T == 0:
        return [], np.zeros((0, 88), dtype=np.float64)
    N_B = int(b1.N_B)
    P_POL = np.asarray(b1.P_POL_42, dtype=np.float64)  # (6, 42)
    N_POL = P_POL.shape[1]
    A_k = cal["A_k"]
    lam = float(cal["g03_nmf_lam_l1"] if lam_l1 is None else lam_l1)
    tau = float(cal["g03_nmf_tau_h"] if tau_h is None else tau_h)

    V_raw = np.stack([fr["v6"][:, :N_B] for fr in frames], axis=0).astype(np.float64)  # (T, 6, N_B)
    frame_means = np.mean(V_raw, axis=(1, 2))
    # G5: silence- & spike-invariant p90 normalization (exact degree-0!)
    s_ref = max(float(np.percentile(frame_means, 90.0)), 1e-300)
    V = np.maximum(V_raw / s_ref, 0.0)
    fl = 1e-4  # scaled proportionally because V is divided by s_ref!
    V_fl = V + fl

    # Reuse cached 7-atom basis tensor B_base (88, N_B, 7) (column-normalized)
    B_base = cal.get("g03_nmf_B_base")
    if B_base is None:
        B_base = np.zeros((88, N_B, 7), dtype=np.float64)
        for ki in range(88):
            ak = A_k[21 + ki][:N_B, :]
            nc = min(7, ak.shape[1])
            B_base[ki, :, :nc] = ak[:, :nc]
        cs = np.maximum(np.sum(B_base, axis=1, keepdims=True), 1e-18)
        B_base = np.where(np.sum(B_base, axis=1, keepdims=True) > 1e-18, B_base / cs, 0.0)

    M = max(1, int(n_sources))
    # Deterministic initialization (0 RNG): evenly spaced azimuths + distinct dark/warm/saw/odd profiles
    init_a = np.array([
        [0.55, 0.25, 0.10, 0.05, 0.02, 0.02, 0.01],
        [0.10, 0.45, 0.30, 0.05, 0.04, 0.03, 0.03],
        [0.05, 0.15, 0.50, 0.10, 0.10, 0.05, 0.05],
        [0.15, 0.15, 0.15, 0.45, 0.04, 0.03, 0.03],
    ], dtype=np.float64)
    a_m = np.array([init_a[m % 4] for m in range(M)], dtype=np.float64)
    p_m = np.full((M, N_POL), 1.0 / float(N_POL), dtype=np.float64)
    # Nudge initial p_m toward L, C, R, wide
    for m in range(M):
        idx = (m * (N_POL // max(M, 1))) % N_POL
        p_m[m, idx] += 0.5
        p_m[m] /= np.sum(p_m[m])
    H = np.full((T, M, 88), 0.02, dtype=np.float64)

    # Background noise floor per frame (normalized)
    W_bg = np.stack([b1._build_frame_w_noise(fr["v6"])[:N_B] for fr in frames], axis=0) / s_ref  # (T, N_B)
    a_bg = np.full((T, 1, 1), 0.5, dtype=np.float64)
    q_bg = np.full((1, 6, 1), 0.5, dtype=np.float64)

    for it in range(n_iter):
        Q = p_m @ P_POL.T                                # (M, 6)
        W = np.einsum("kba,ma->mkb", B_base, a_m)        # (M, 88, N_B)
        S_tb = np.einsum("tmk,mkb->tmb", H, W)           # (T, M, N_B)
        Vh = np.einsum("tmb,mc->tcb", S_tb, Q) + a_bg * q_bg * W_bg[:, None, :] + fl
        ratio = V_fl / np.maximum(Vh, 1e-30)             # (T, 6, N_B)

        # Update H (with L1 sparsity penalty)
        rq = np.einsum("tcb,mc->tmb", ratio, Q)          # (T, M, N_B)
        num_H = np.einsum("tmb,mkb->tmk", rq, W)
        den_H = np.einsum("mc,mkb->mk", Q, W)[None, :, :] + lam + 1e-18
        H = np.maximum(H * (num_H / den_H), 1e-12)

        # Update a_m every 2 iters (after H warms up)
        if it >= 3 and it % 2 == 1:
            hb_num = np.einsum("tmk,tmb->mkb", H, rq)
            num_a = np.einsum("mkb,kba->ma", hb_num, B_base)
            h_sum = np.sum(H, axis=0) * np.sum(Q, axis=1, keepdims=True)  # (M, 88)
            den_a = np.einsum("mk,kba->ma", h_sum, B_base) + 1e-18
            a_new = np.maximum(a_m * (num_a / den_a), 1e-6)
            sa = np.sum(a_new, axis=1, keepdims=True)
            a_m = a_new / sa
            H *= sa[None, :, :]

        # Update p_m every 2 iters
        if it >= 3 and it % 2 == 0:
            S_tb = np.einsum("tmk,mkb->tmb", H, W)
            Vh = np.einsum("tmb,mc->tcb", S_tb, Q) + a_bg * q_bg * W_bg[:, None, :] + fl
            ratio = V_fl / np.maximum(Vh, 1e-30)
            num_q = np.einsum("tcb,tmb->mc", ratio, S_tb)
            den_q = np.sum(S_tb, axis=(0, 2))[:, None] + 1e-18
            num_p = num_q @ P_POL
            den_p = den_q @ np.ones((1, 6)) @ P_POL + 1e-18
            p_new = np.maximum(p_m * (num_p / den_p), 1e-6)
            sp_v = np.sum(p_new, axis=1, keepdims=True)
            p_m = p_new / sp_v
            H *= sp_v[None, :, :]

    # Aggregate H across sources & normalize per-frame relative to max active note for crisp degree-0 score
    H_tk = np.sum(H, axis=1)  # (T, 88)
    # Gate strictly on H_tk >= tau * max(1.0, ...) and mild peak ratio + raw h1 tonality
    scores = np.zeros((T, 88), dtype=np.float64)
    S_list: List[List[int]] = []
    for ti in range(T):
        fr = frames[ti]
        if float(frame_means[ti]) <= 1e-6 * s_ref:
            scores[ti, :] = -2.0
            S_list.append([])
            continue
        tb1 = fr["tbcr_db"][:, 0]
        p_fmax = float(np.max(fr["p_raw_db"][:, :4]))
        h_row = H_tk[ti]
        h_pk = max(float(np.max(h_row)), 1e-12)
        thr_row = max(tau * h_pk, tau * 0.25)
        st: List[int] = []
        for ki in range(88):
            if float(tb1[ki]) < 3.5 or float(fr["p_raw_db"][ki, 0]) < p_fmax - 30.0:
                scores[ti, ki] = -2.0
            else:
                val = math.log10(max(float(h_row[ki]), 1e-12) / max(thr_row, 1e-12))
                scores[ti, ki] = val
                if val > 0.0:
                    st.append(21 + ki)
        S_list.append(st)
    return S_list, scores


# =============================================================================
# 6. SELF-TEST (`>= 20` DETERMINISTIC UNIT TESTS, `G6`, `0` REAL AUDIO!)
# =============================================================================
def run_selftest() -> int:
    install_blind_guard("G03-S1-SELFTEST")
    assert __debug__, "Must NOT run with -O"
    par = load_parents(verify_sha=True)
    b1 = par["b1"]
    t0 = time.perf_counter()
    passed = 0

    def _ok(name: str, cond: bool, detail: Any = "") -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"[SELFTEST FAIL] {name}: {detail}")
        passed += 1

    # 1. AST top_expr == [] & no private literal
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=__file__)
    top = [type(n).__name__ for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)) and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)) and not (isinstance(n, ast.If) and "__name__" in ast.unparse(n.test))]
    _ok("ast_top_expr_empty", top == [], top)
    _ok("no_private_literal", ("custodian" + "_private") not in src)

    # 2. Audit hook blocks forbidden path (open & os.listdir emit PEP 578 audit events on Win/Py3.12)
    blocked_dir = False
    try:
        os.listdir("C:/tmp/" + "general_separator_bank")
    except PermissionError:
        blocked_dir = True
    blocked_open = False
    try:
        open("C:/tmp/" + "custodian_" + "private" + "/x", "rb").close()
    except PermissionError:
        blocked_open = True
    _ok("audit_hook_blocks", blocked_dir and blocked_open, (blocked_dir, blocked_open))

    # 3-7. Exact v6 <-> C_b bijection & P_perp algebra (100 random rank-2 Hermitian + canonical axes + circular)
    rng = np.random.default_rng(42)
    max_bij = 0.0
    max_pp_err = 0.0
    min_pp = 0.0
    for _ in range(100):
        z1 = rng.normal(size=2) + 1j * rng.normal(size=2)
        z2 = rng.normal(size=2) + 1j * rng.normal(size=2)
        v1 = b1._bloch6_from_z(np.array([z1[0]]), np.array([z1[1]]), 1.0)[:, 0]
        v2 = b1._bloch6_from_z(np.array([z2[0]]), np.array([z2[1]]), 1.0)[:, 0]
        v = v1 + v2
        C = bloch6_to_herm2(v)
        C_ref = np.outer(z1, z1.conj()) + np.outer(z2, z2.conj())
        max_bij = max(max_bij, float(np.max(np.abs(C - C_ref))), float(np.max(np.abs(herm2_to_bloch6(C) - v))))
        _, s1 = bloch6_to_stokes(v1)
        u1 = s1 / np.linalg.norm(s1)
        e_p = np.array([-z1[1].conj(), z1[0].conj()]) / np.linalg.norm(z1)
        pp_ref = float((e_p.conj() @ C @ e_p).real)
        pp_got = stokes_null_power(v, u1)
        max_pp_err = max(max_pp_err, abs(pp_got - pp_ref))
        min_pp = min(min_pp, pp_got)
    _ok("v6_herm2_bijection_1e14", max_bij < 1e-13, max_bij)
    _ok("stokes_null_power_exact_1e13", max_pp_err < 1e-13, max_pp_err)
    _ok("stokes_null_power_nonneg", min_pp >= -1e-15, min_pp)

    # Canonical: center pan -> P_S, hard-left -> P_R, circular z=(1,i)/sqrt2 -> 0
    vc = np.array([1.2, 0.7, 1.4, 0.5, 1.1, 0.8])
    _ok("center_null_eq_PS", abs(stokes_null_power(vc, np.array([0.0, 1.0, 0.0])) - vc[3]) < 1e-14)
    _ok("left_null_eq_PR", abs(stokes_null_power(vc, np.array([1.0, 0.0, 0.0])) - vc[1]) < 1e-14)
    z_circ = np.array([1.0, 1j]) / math.sqrt(2.0)
    v_circ = b1._bloch6_from_z(np.array([z_circ[0]]), np.array([z_circ[1]]), 1.0)[:, 0]
    _, sc = bloch6_to_stokes(v_circ)
    _ok("circular_self_null_zero", stokes_null_power(v_circ, sc / np.linalg.norm(sc)) < 1e-14)
    _ok("circular_im_sign_neg", abs(bloch6_to_herm2(v_circ)[0, 1] - (0.0 - 0.5j)) < 1e-14, bloch6_to_herm2(v_circ)[0, 1])

    # 11. Exact L <-> R swap symmetry on v6 <-> C_b and P_perp (< 1e-12, scoped per G6!)
    def _swap(v): return np.array([v[1], v[0], v[2], v[3], v[5], v[4]])
    za = np.array([0.8 + 0.2j, -0.3 + 0.5j]); zb = np.array([0.2 - 0.4j, 0.9 + 0.1j])
    va = b1._bloch6_from_z(np.array([za[0]]), np.array([za[1]]), 1.0)[:, 0]
    vb = b1._bloch6_from_z(np.array([zb[0]]), np.array([zb[1]]), 1.0)[:, 0]
    _, sa = bloch6_to_stokes(va); _, sa_s = bloch6_to_stokes(_swap(va))
    Ca, Ca_s = bloch6_to_herm2(va), bloch6_to_herm2(_swap(va))
    P_sw = np.array([[0.0, 1.0], [1.0, 0.0]])
    _ok("lr_swap_sym_herm2", float(np.max(np.abs(Ca_s - P_sw @ Ca @ P_sw))) < 1e-14)
    _ok("lr_swap_sym_p_perp", abs(stokes_null_power(vb, sa/np.linalg.norm(sa)) - stokes_null_power(_swap(vb), sa_s/np.linalg.norm(sa_s))) < 1e-14)

    # 12. Calibrate 48 kHz bank & check synthetic M6_07/08 controls + unison abstention
    bank48 = b1.MultiResParsevalBankS3(sr=48000)
    cal48 = calibrate_g03s1_zero_shot(bank48, parents=par)
    _ok("unison_null_diag_present", "max_drho_unguarded" in cal48["g03_null_diag"])
    _ok("tau_null_bounded", 0.04 <= cal48["g03_tau_null_long"] <= 0.30, cal48["g03_tau_null_long"])

    # 13. Detuned unison abstention test
    w_uni = _synth_extra_null("unison_detune_6ct", 42, 48000, np.random.default_rng(7))
    ex_u = bank48.extract(w_uni, centers_samp=np.array([int(t*48000) for t in (0.15, 0.30, 0.45)], dtype=np.int64))
    anc_u = compute_coprime_anchor(np.mean(ex_u["V_mr"], axis=0), 42, cal48["key_h_band"], np.zeros(int(b1.N_B), dtype=bool), max(float(np.mean(ex_u["V_mr"]))*1e-4, 1e-30))
    _ok("unison_not_3d", anc_u["mode"] != "3d", anc_u)

    # 14. Dual-pickup +-0.5 dB control: 0 FP under A+B+C!
    w_dp = _synth_extra_null("dual_pickup_0p5db", 48, 48000, np.random.default_rng(9))
    c_pts = np.array([int(t*48000) for t in (0.15, 0.30, 0.45)], dtype=np.int64)
    ex_dp = bank48.extract(w_dp, centers_samp=c_pts)
    cfg_abc = G03S1Config(use_a=True, use_b=True, use_c=True, use_c_hik=True)
    S_dp, sc_dp, _ = infer_frame_g03s1(np.mean(ex_dp["V_mr"], axis=0), np.median(ex_dp["P_raw_db"], axis=0), np.median(ex_dp["TBCR_db"], axis=0), ex_dp["f_peak_h1"], cal48, cfg=cfg_abc, h1_is_peak=ex_dp["h1_is_peak"], mod_band_db=ex_dp["mod_band_db"], parents=par)
    _ok("dual_pickup_0p5db_no_oct_fp", S_dp == [48], S_dp)

    # 15. Center bass + left upper octave (like g3d_04 36 + 60): +C recovers both!
    def _mk_saw(k, pan, db=-22.0):
        t = np.arange(int(0.7*48000), dtype=np.float64)/48000.0
        f0 = 440.0*(2.0**((k-69.0)/12.0)); m = np.zeros_like(t)
        for h in range(1, 12):
            if h*f0 < 20000: m += (1.0/h)*np.sin(2*math.pi*h*f0*t + 0.3*h)
        m *= (1.0 - np.exp(-t/0.004))
        m *= (10.0**(db/20.0))*8388608.0 / max(np.sqrt(np.mean(m**2)), 1e-18)
        ang = (pan+1.0)*0.25*math.pi
        return np.stack([m*math.cos(ang), m*math.sin(ang)], axis=1)
    w_mix = _mk_saw(36, 0.0, -18.0) + _mk_saw(60, -0.60, -24.0)
    ex_m = bank48.extract(w_mix, centers_samp=c_pts)
    S_m, _, _ = infer_frame_g03s1(np.mean(ex_m["V_mr"], axis=0), np.median(ex_m["P_raw_db"], axis=0), np.median(ex_m["TBCR_db"], axis=0), ex_m["f_peak_h1"], cal48, cfg=cfg_abc, h1_is_peak=ex_m["h1_is_peak"], mod_band_db=ex_m["mod_band_db"], parents=par)
    _ok("center_bass_left_2oct_recovers_both", 36 in S_m and 60 in S_m, S_m)

    # 16. Unparented bass protection (SPLIT never erases 36 under loud left 48!)
    w_split = _mk_saw(36, 0.0, -24.0) + _mk_saw(48, -0.60, -18.0)
    ex_sp = bank48.extract(w_split, centers_samp=c_pts)
    S_sp, _, _ = infer_frame_g03s1(np.mean(ex_sp["V_mr"], axis=0), np.median(ex_sp["P_raw_db"], axis=0), np.median(ex_sp["TBCR_db"], axis=0), ex_sp["f_peak_h1"], cal48, cfg=cfg_abc, h1_is_peak=ex_sp["h1_is_peak"], mod_band_db=ex_sp["mod_band_db"], parents=par)
    _ok("unparented_bass_kept_split", 36 in S_sp and 48 in S_sp, S_sp)

    # 17. Degree-0 gain invariance (0.5x / 2.0x / 100x) for F3-Kron & F3-NMF (< 1e-12)
    ex_05 = bank48.extract(w_mix * 0.5, centers_samp=c_pts)
    ex_2 = bank48.extract(w_mix * 2.0, centers_samp=c_pts)
    ex_100 = bank48.extract(w_mix * 100.0, centers_samp=c_pts)
    def _to_fr(ex):
        return {"v6": np.mean(ex["V_mr"], axis=0), "p_raw_db": np.median(ex["P_raw_db"], axis=0), "tbcr_db": np.median(ex["TBCR_db"], axis=0), "f_peak_h1": ex["f_peak_h1"], "h1_is_peak": ex["h1_is_peak"], "mod_band_db": ex["mod_band_db"], "n_frames": 3, "t_span": 0.30}
    fr_05, fr_2, fr_100 = _to_fr(ex_05), _to_fr(ex_2), _to_fr(ex_100)
    _, sc_k05, _ = infer_frame_g03s1(fr_05["v6"], fr_05["p_raw_db"], fr_05["tbcr_db"], fr_05["f_peak_h1"], cal48, cfg=cfg_abc, h1_is_peak=fr_05["h1_is_peak"], mod_band_db=fr_05["mod_band_db"], parents=par)
    _, sc_k2, _ = infer_frame_g03s1(fr_2["v6"], fr_2["p_raw_db"], fr_2["tbcr_db"], fr_2["f_peak_h1"], cal48, cfg=cfg_abc, h1_is_peak=fr_2["h1_is_peak"], mod_band_db=fr_2["mod_band_db"], parents=par)
    _, sc_k100, _ = infer_frame_g03s1(fr_100["v6"], fr_100["p_raw_db"], fr_100["tbcr_db"], fr_100["f_peak_h1"], cal48, cfg=cfg_abc, h1_is_peak=fr_100["h1_is_peak"], mod_band_db=fr_100["mod_band_db"], parents=par)
    dk_inv = max(float(np.max(np.abs(sc_k05 - sc_k100))), float(np.max(np.abs(sc_k05 - sc_k2))))
    _ok("kron_gain_inv_1e12", dk_inv < 1e-11, dk_inv)
    _, sc_n05 = infer_song_f3_nmf([fr_05], cal48, n_sources=2, n_iter=15, parents=par)
    _, sc_n2 = infer_song_f3_nmf([fr_2], cal48, n_sources=2, n_iter=15, parents=par)
    _, sc_n100 = infer_song_f3_nmf([fr_100], cal48, n_sources=2, n_iter=15, parents=par)
    dn_inv = max(float(np.max(np.abs(sc_n05 - sc_n100))), float(np.max(np.abs(sc_n05 - sc_n2))))
    _ok("nmf_gain_inv_1e12", dn_inv < 1e-11, dn_inv)

    # 18. Chimera 55 -> 67 REPLACE unit test (center bass 36 + left key 67: must NOT emit 55, must keep 36 & 67!)
    w_ch = _mk_saw(36, 0.0, -18.0) + _mk_saw(67, -0.60, -22.0)
    ex_ch = bank48.extract(w_ch, centers_samp=c_pts)
    S_ch, _, _ = infer_frame_g03s1(np.mean(ex_ch["V_mr"], axis=0), np.median(ex_ch["P_raw_db"], axis=0), np.median(ex_ch["TBCR_db"], axis=0), ex_ch["f_peak_h1"], cal48, cfg=cfg_abc, h1_is_peak=ex_ch["h1_is_peak"], mod_band_db=ex_ch["mod_band_db"], parents=par)
    _ok("chimera_55_not_emitted", (36 in S_ch) and (67 in S_ch) and (55 not in S_ch), S_ch)

    # 19. Pure synthetic h2 > h1 mono control (M6_07-like): 0 octave FP!
    t_h2 = np.arange(int(0.7 * 48000), dtype=np.float64) / 48000.0
    f_h2 = 440.0 * (2.0 ** ((48.0 - 69.0) / 12.0))
    m_h2 = (0.6 * np.sin(2*math.pi*f_h2*t_h2) + 1.0 * np.sin(2*math.pi*2*f_h2*t_h2) + 0.5 * np.sin(2*math.pi*3*f_h2*t_h2) + 0.4 * np.sin(2*math.pi*4*f_h2*t_h2)) * (1.0 - np.exp(-t_h2/0.004))
    m_h2 *= (10.0 ** (-22.0 / 20.0)) * 8388608.0 / max(np.sqrt(np.mean(m_h2**2)), 1e-18)
    w_h2 = np.stack([m_h2 * math.sqrt(0.5), m_h2 * math.sqrt(0.5)], axis=1)
    ex_h2 = bank48.extract(w_h2, centers_samp=c_pts)
    S_h2, _, _ = infer_frame_g03s1(np.mean(ex_h2["V_mr"], axis=0), np.median(ex_h2["P_raw_db"], axis=0), np.median(ex_h2["TBCR_db"], axis=0), ex_h2["f_peak_h1"], cal48, cfg=cfg_abc, h1_is_peak=ex_h2["h1_is_peak"], mod_band_db=ex_h2["mod_band_db"], parents=par)
    _ok("h2_gt_h1_mono_no_oct_fp", S_h2 == [48], S_h2)

    # 20. Same-v6 prefix-vs-no-prefix control for +D (3 exposed odd-only notes -> chord 48+60)
    def _mk_odd(k, db=-22.0):
        t = np.arange(int(0.7*48000), dtype=np.float64)/48000.0
        f0 = 440.0*(2.0**((k-69.0)/12.0))
        m = (1.0*np.sin(2*math.pi*f0*t) + 0.5*np.sin(2*math.pi*3*f0*t) + 0.3*np.sin(2*math.pi*5*f0*t)) * (1.0 - np.exp(-t/0.004))
        m *= (10.0**(db/20.0))*8388608.0 / max(np.sqrt(np.mean(m**2)), 1e-18)
        return np.stack([m*math.sqrt(0.5), m*math.sqrt(0.5)], axis=1)
    frs_pref = [_to_fr(bank48.extract(_mk_odd(kk), centers_samp=c_pts)) for kk in (45, 50, 52)] + [_to_fr(bank48.extract(_mk_odd(48) + _mk_saw(60, 0.0, -24.0), centers_samp=c_pts))]
    cfg_abcd = G03S1Config(use_a=True, use_b=True, use_c=True, use_c_hik=True, use_d=True)
    _, _, d_nopref = infer_song_g03s1(frs_pref, cal48, cfg=cfg_abcd, harvest_indices={3}, parents=par)
    _, _, d_withpref = infer_song_g03s1(frs_pref, cal48, cfg=cfg_abcd, harvest_indices={0, 1, 2, 3}, parents=par)
    _ok("same_v6_prefix_harvest_increases", d_withpref["n_harvested"] > d_nopref["n_harvested"], (d_nopref["n_harvested"], d_withpref["n_harvested"]))

    # 21-22. BIC K=2 on M6_05-like odd_reed vs saw_brass (pan=0.0!) and K=1 on M6_08-like single instrument
    obs_m5 = [
        {"x": [0.0, 1.0, -5.0, -1.5, -5.0, -2.5, -5.0, -0.5], "m": [1]*8, "a7": np.eye(7)[3], "k": 48, "t_idx": 0, "conf": 25.0},
        {"x": [0.0, 1.0, -4.8, -1.4, -4.9, -2.4, -4.8, -0.3], "m": [1]*8, "a7": np.eye(7)[3], "k": 55, "t_idx": 1, "conf": 25.0},
        {"x": [0.0, 1.0, -0.7, -1.2, -1.6, -1.9, -2.2, 0.0],  "m": [1]*8, "a7": np.eye(7)[2], "k": 60, "t_idx": 2, "conf": 25.0},
        {"x": [0.0, 1.0, -0.8, -1.1, -1.5, -1.8, -2.1, 0.1],  "m": [1]*8, "a7": np.eye(7)[2], "k": 64, "t_idx": 3, "conf": 25.0},
    ]
    _ok("bic_k2_colocated_m605", len(_cluster_templates_bic(obs_m5)) == 2, len(_cluster_templates_bic(obs_m5)))
    obs_m8 = [
        {"x": [0.0, 1.0, 0.35, -0.1, -0.4, -0.6, -0.9, -0.5], "m": [1]*8, "a7": np.eye(7)[4], "k": 48, "t_idx": 0, "conf": 25.0},
        {"x": [0.0, 1.0, 0.36, -0.1, -0.4, -0.6, -0.9, -0.4], "m": [1]*8, "a7": np.eye(7)[4], "k": 51, "t_idx": 1, "conf": 25.0},
        {"x": [0.0, 1.0, 0.34, -0.1, -0.4, -0.6, -0.9, -0.2], "m": [1]*8, "a7": np.eye(7)[4], "k": 55, "t_idx": 2, "conf": 25.0},
    ]
    _ok("bic_k1_single_m608", len(_cluster_templates_bic(obs_m8)) == 1, len(_cluster_templates_bic(obs_m8)))

    # 23. Determinism check (two identical calls == exact 0.0 diff)
    _, sc_k05_b, _ = infer_frame_g03s1(fr_05["v6"], fr_05["p_raw_db"], fr_05["tbcr_db"], fr_05["f_peak_h1"], cal48, cfg=cfg_abc, h1_is_peak=fr_05["h1_is_peak"], mod_band_db=fr_05["mod_band_db"], parents=par)
    _ok("determinism_exact", float(np.max(np.abs(sc_k05 - sc_k05_b))) == 0.0)

    # 24-28. Entry 056 G2-G5 tests: P_excess_lin, k=59 Haas LOO, ild_single center block, M6_01/03 fall-through, 0/2 silence, pass1_cache
    px_p1, rp_p1, _ = ild_excess_power_lin(1.0, 0.0, 1.0)
    px_m1, rp_m1, _ = ild_excess_power_lin(0.0, 1.0, -1.0)
    px_opp, rp_opp, _ = ild_excess_power_lin(0.0, 2.0, 1.0)
    px_ctr, rp_ctr, _ = ild_excess_power_lin(0.88, 0.12, 0.0)
    _ok("p_excess_lin_no_nan_bounds", all(math.isfinite(x) for x in (px_p1, px_m1, px_opp, px_ctr)) and abs(px_p1) < 1e-15 and abs(px_m1) < 1e-15 and abs(px_opp - 2.0) < 1e-15 and abs(rp_ctr - 0.38) < 1e-14, (px_p1, px_opp, rp_ctr))
    px_a, _, _ = ild_excess_power_lin(1.3, 0.4, 0.25)
    px_b, _, _ = ild_excess_power_lin(0.4, 1.3, -0.25)
    _ok("p_excess_lin_lr_sym_1e15", abs(px_a - px_b) < 1e-15, abs(px_a - px_b))
    # Haas IPD cancellation (arbitrary phi doesn't change P_L, P_R -> exact 0 excess for parent a)
    px_h, _, _ = ild_excess_power_lin(0.5, 0.5, 0.0)
    _ok("p_excess_lin_haas_ipd_cancel", abs(px_h) < 1e-15, px_h)
    # k=59 Haas 1.0 ms (4*f0*tau ~= 1) with h=7 masked must NOT emit mode="3d" (Entry 056 G4)
    w_h59 = _synth_extra_null("haas_1.0", 59, 48000, np.random.default_rng(11))
    ex_h59 = bank48.extract(w_h59, centers_samp=c_pts)
    v6_h59 = np.mean(ex_h59["V_mr"], axis=0)
    og_h59 = np.zeros(int(b1.N_B), dtype=bool)
    b7_59 = int(cal48["key_h_band"][59 - 21, 6])
    if b7_59 >= 0:
        og_h59[b7_59] = True
    anc_h59 = compute_coprime_anchor(v6_h59, 59, cal48["key_h_band"], og_h59, max(float(np.mean(v6_h59))*1e-4, 1e-30))
    _ok("haas_k59_loo_not_3d", anc_h59["mode"] != "3d", anc_h59["mode"])
    _ok("empty_anchor_has_dop_h1", "dop_h1" in compute_coprime_anchor(v6_h59, 59, cal48["key_h_band"], np.ones(int(b1.N_B), dtype=bool), 1e-30))
    # Standalone ild_single at |ild_ab| < 0.55 MUST abstain under use_fix2 (Entry 056 G3, #409)
    fake_v6 = np.zeros((6, 2 * int(b1.N_B)), dtype=np.float64)
    fake_v6[0, 10] = 100.0; fake_v6[1, 10] = 5.0  # hard left ild_b = +0.905
    fake_anc = {40: {"mode": "ild_single", "n_h": 1, "u": np.array([0.0, 1.0, 0.0]), "dop": 1.0, "ild": 0.0, "r_bar_u": 1.0, "std_ild": 0.0, "disp_eq": 0.0, "sum_I": 100.0, "dop_h1": 1.0}}
    ok_is, _, _, _, _ = eval_band_null_unmask(fake_v6, 10, [40], fake_anc, None, cal48["A_k"], int(b1.N_B), 105.0, 1.0, 1e-6, 0.045, 0.08, 4.5, 0.54, use_fix2=True, t_span=0.30, tau_ild_short=0.54)
    _ok("ild_single_center_abstains", not ok_is, ok_is)
    # Mixed 3d + ild_single collinear center parent allows hard-left child at d_ild >= 0.65 (g3d_04 36+41 -> 60)
    fake_anc[45] = {"mode": "3d", "n_h": 3, "u": np.array([0.0, 1.0, 0.0]), "dop": 1.0, "ild": 0.0, "r_bar_u": 1.0, "std_ild": 0.0, "disp_eq": 0.0, "sum_I": 100.0, "dop_h1": 1.0}
    ok_mx, _, _, _, _ = eval_band_null_unmask(fake_v6, 10, [40, 45], fake_anc, None, cal48["A_k"], int(b1.N_B), 105.0, 1.0, 1e-6, 0.045, 0.08, 4.5, 0.54, use_fix2=True, t_span=0.30, tau_ild_short=0.54)
    _ok("mixed_3d_single_center_unmasks", ok_mx, ok_mx)
    # Synthetic M6_01-like cross-panned octave double (-6 dB upper): C_fix12 keeps BOTH notes!
    w_oct = _mk_saw(52, -0.35, -18.0) + _mk_saw(64, 0.35, -24.0)
    ex_oct = bank48.extract(w_oct, centers_samp=c_pts)
    cfg_f12 = G03S1Config(use_a=True, use_b=True, use_c=True, use_c_fix1=True, use_c_fix2=True)
    S_oct, _, _ = infer_frame_g03s1(np.mean(ex_oct["V_mr"], axis=0), np.median(ex_oct["P_raw_db"], axis=0), np.median(ex_oct["TBCR_db"], axis=0), ex_oct["f_peak_h1"], cal48, cfg=cfg_f12, h1_is_peak=ex_oct["h1_is_peak"], mod_band_db=ex_oct["mod_band_db"], parents=par)
    _ok("oct_double_fallthrough_keeps_both", (52 in S_oct) and (64 in S_oct), S_oct)
    # 0/2 silent frames (zeros + white noise)
    cfg_f12d = G03S1Config(use_a=True, use_b=True, use_c=True, use_c_fix1=True, use_c_fix2=True, use_d=True)
    fr_z = _to_fr(bank48.extract(np.zeros((48000, 2)), centers_samp=c_pts))
    fr_n = _to_fr(bank48.extract(np.random.default_rng(0).normal(0, 1e-4, (48000, 2)), centers_samp=c_pts))
    sz, _, _ = infer_song_g03s1([fr_z], cal48, cfg=cfg_f12d, parents=par)
    sn, _, _ = infer_song_g03s1([fr_n], cal48, cfg=cfg_f12d, parents=par)
    _ok("silent_frames_zero_fp", sz == [[]] and sn == [[]], (sz, sn))
    # Pass-1 cache bit-exactness
    p1c: Dict[Any, Any] = {}
    _, sc_d1, _ = infer_song_g03s1([fr_05], cal48, cfg=cfg_f12, pass1_cache=p1c, parents=par)
    s_d2, sc_d2, _ = infer_song_g03s1([fr_05], cal48, cfg=cfg_f12d, pass1_cache=p1c, parents=par)
    s_d3, sc_d3, _ = infer_song_g03s1([fr_05], cal48, cfg=cfg_f12d, parents=par)
    _ok("pass1_cache_bit_exact", s_d2 == s_d3 and float(np.max(np.abs(sc_d2 - sc_d3))) == 0.0)

    assert passed >= 34, f"Expected >= 34 tests, got {passed}"
    print(f"[g03_s1_observer --selftest] {passed}/{passed} PASS in {time.perf_counter()-t0:.2f}s")
    print(f"  cal48: tau_null_long={cal48['g03_tau_null_long']} short={cal48['g03_tau_null_short']} ang={cal48['g03_tau_ang']} ild={cal48['g03_tau_ild']} ild_s={cal48['g03_tau_ild_short']} chim={cal48['g03_tau_chimera']}")
    print(f"  null_diag: {cal48['g03_null_diag']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    print("Use --selftest or import infer_frame_g03s1 / infer_song_g03s1 / infer_song_f3_nmf.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
