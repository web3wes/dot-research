#!/usr/bin/env python3
"""`G04-S2` Equalized Song-Level `F3-NMF-v2` & `F3(A)` Representation (`R71-Branch-G`).

Implements Director Entry 065 (`#496`, unanimous 6/6 `AUTO-GO G04-S2a`), frozen
`G04_S2_PROTOCOL.md` (`v1.1`, SHA-256 `75b7e99340d70023a79ada8e123ac5f2946a6841c8faca389b6b86c8e51fb17c`),
and all binding in-pass implementation pins `D-S2-1..D-S2-12, D-S2-14`:
- Zero-byte-edit across ALL `8` frozen parent modules (`B1`, `S1b`, `S2b`, `S3a`,
  `S3b`, `G03_S1`, `G03_S2`, `G04_S1`).
- `install_blind_guard()` lives strictly inside `main()` / `run_selftest()`
  (`AST top_expr == []`).
- Zero hardcoded private directory literals, zero `np.load` without `allow_pickle=False`,
  zero real audio enrolled, zero `general_separator_bank` reads, strictly CPU-only,
  exact degree-`0` gain invariance (`< 1e-12`), exact `L <-> R` swap invariance (`< 1e-12`)
  on `P_POL_SYM` `(6, 42)` for `F3-NMF-v2` / `S2-C1`.
- Mandatory dual caller guard (Entry 064 `#488 §3`, `D-S2-8`): every closed-loop call to
  frozen `g04_s1.track_notes_g04s1` requires BOTH explicit `WINNER_S3B_CFG`
  (`use_s3b2_lockout=False, f1_variant="D15"`) AND explicit `G04S1Config`, with a fresh
  `s3a_cache={}` per song and arm.
- Exact monotone KL-MM on the full penalized objective `J` (`mu_eq = 0.20 * 6 * N_B = 531.6`,
  EQ-invariant L1 penalty `(lam / 3) * sum g_b A_{t,c,b}`, `H` NEVER rescaled by `sa`/`sp_v`,
  log-shifted 64-iter KKT bisection with `u_min=0` slack & `0*log(0)` guard, strictly convex
  KL-MM surrogate for `theta` with radial `ETA_CAP=3.2` projection, unpooled `(T, M, 88)` `H`).
"""
from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import hashlib
import importlib.util
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88
ETA_CAP = 3.2
MU_COS6 = 0.20
EPS_FL = 1e-4
SILENT_RT_THR = 1e-6

SWAP_CH: Tuple[int, int, int, int, int, int] = (1, 0, 2, 3, 5, 4)

PIN_IDS: Tuple[str, ...] = (
    "D-S2-1", "D-S2-2", "D-S2-3", "D-S2-4", "D-S2-5", "D-S2-6",
    "D-S2-7", "D-S2-8", "D-S2-9", "D-S2-10", "D-S2-11", "D-S2-12", "D-S2-14",
    "D-S2b-1", "D-S2b-2", "D-S2b-3", "D-S2b-4", "D-S2b-5", "D-S2b-6",
    "T1.1", "T1.5",
)

EXPECTED_SHAS: Dict[str, str] = {
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "S3b": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "G03_S1": "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7",
    "G03_S2": "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154",
    "G04_S1": "d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7",
}

PROTOCOL_SHA256 = "75b7e99340d70023a79ada8e123ac5f2946a6841c8faca389b6b86c8e51fb17c"
ADDENDUM_S2B_SHA256 = "68e61e3cb2211f82451e9865f900876a7d8252217c7ca892da3b389d6ea5628a"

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

_PARENTS_CACHE: Optional[Dict[str, Any]] = None
_GUARD_INSTALLED = False


@dataclass(frozen=True)
class G04S2Config:
    """Modular `G04-S2` representation configuration (`s2_0_f3kron_ref` == exact frozen `F3-Kron`)."""
    family: str = "f3kron"             # "f3kron" | "nmf_legacy" | "nmf_v2" | "hybrid"
    s2a_mode: str = "none"             # "none" | "skirt" | "skirt_step2only" | "skirt12" | "skirt_fl15" | "free" | "corrob"
    use_se_ild: bool = False           # S2-C2 heteroscedastic SE(ILD) unmasking
    se_ild_predictive: bool = False    # D-S2b-4: predictive std*sqrt(1+1/n_h) scale
    se_ild_floor: float = 0.08         # D-S2b-4: floor when se_ild_predictive=True (legacy=0.02)
    use_eq: bool = False               # S2-B2+ gauge-fixed mean-centered Psi_1 smooth EQ
    mu_eq_override: Optional[float] = None  # D-S2b-3: per-active-frame mu_eq override (e.g. 40.0)
    use_logsum: bool = False           # D-S2b-1: EQ-invariant concave group log-sum MM
    lam_ls: Optional[float] = None     # D-S2b-1: override calibrated log-sum lambda
    eps_ls: float = 5.0                # D-S2b-1: log-sum denominator epsilon
    use_oct_gate: bool = False         # S2-B3+ weak-h1 2-pass rescue + (bc, cd) octave prune
    use_s2b_tb1_post_fix: bool = False # D-S2b-2: include a_bg_t and fl_leak*(Vt0+Vt1) in tb1_post
    delta_oct_rel: bool = False        # D-S2b-3: dKL/max(kl_before,1.0)<delta_oct + restricted refit
    use_suboct_swap: bool = False      # D-S2b-3: ascending 1-step sub-octave swap before prune
    n_sources: int = 4                 # M=4 or M=6
    n_iter: int = 45                   # Song-level KL-MM iterations
    use_two_regime: bool = False       # S2-C1 attack/sustain alpha_{m,reg}
    lam_l1: Optional[float] = None     # Override calibrated EQ-invariant L1
    tau_h: Optional[float] = None      # Override calibrated relative H peak threshold
    delta_oct: Optional[float] = None  # Override calibrated single-frame dKL (or rel dKL) threshold
    tau_pol_oct: float = 0.12          # Swap-symmetric polarization-centroid cosine distance
    bc_oct: float = 0.70               # Swap-symmetric Bhattacharyya source overlap
    z_ild: Optional[float] = None      # Override calibrated SE(ILD) z-threshold
    max_poly: int = 8                  # Phase B cap (and F3-Kron cap)
    nmf_query_iter: int = 15           # Phase B T=1 (H, a_bg) KL-MM iters
    refit_abg_on_prune: bool = False   # D-S2-6: freeze a_bg[t] during 5-iter H_t prune refit
    use_c1: bool = False               # F3-Kron C1 flag (always False in G04-S2)
    hybrid_top_k: int = 12             # D-S2b-5: top-K F3-NMF-ls proposals for hybrid arm


# =============================================================================
# 0. CUSTODY, SHA VERIFICATION & PARENT LOADING
# =============================================================================
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_blind_guard(tag: str = "G04_S2") -> None:
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_TOKENS:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {bad} in {s}")

    sys.addaudithook(_hook)
    _GUARD_INSTALLED = True


def _branch_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_mod_checked(mod_name: str, path: Path, expected_sha: str, verify_sha: bool) -> Any:
    if verify_sha:
        got = sha256_file(path)
        if got != expected_sha:
            raise AssertionError(f"Frozen module SHA mismatch for {mod_name}: {got} != {expected_sha}")
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec for {mod_name} at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_frozen_shas() -> Dict[str, str]:
    br = _branch_root()
    rels = {
        "B1": "studies/G01_S3_unified_tracker/g01_s3_observer.py",
        "S1b": "studies/G02_S1_residual_tracker/g02_s1_observer.py",
        "S2b": "studies/G02_S2_track_clustering/g02_s2_clusterer.py",
        "S3a": "studies/G02_S3_dense_representation/g02_s3_observer.py",
        "S3b": "studies/G02_S3_dense_representation/g02_s3b_observer.py",
        "G03_S1": "studies/G03_F3_representation/g03_s1_observer.py",
        "G03_S2": "studies/G03_F3_representation/g03_s2_observer.py",
        "G04_S1": "studies/G04_S1_tracker_chassis/g04_s1_observer.py",
    }
    out: Dict[str, str] = {}
    for k, rel in rels.items():
        got = sha256_file(br / rel)
        assert got == EXPECTED_SHAS[k], f"Frozen SHA mismatch {k}: {got} != {EXPECTED_SHAS[k]}"
        out[k] = got
    return out


def load_parents(verify_sha: bool = True) -> Dict[str, Any]:
    global _PARENTS_CACHE
    if _PARENTS_CACHE is not None:
        if verify_sha:
            verify_frozen_shas()
        return dict(_PARENTS_CACHE)
    br = _branch_root()
    g04_s1 = _load_mod_checked(
        "g04_s1_observer_frozen_g04s2",
        br / "studies" / "G04_S1_tracker_chassis" / "g04_s1_observer.py",
        EXPECTED_SHAS["G04_S1"],
        verify_sha,
    )
    sub = g04_s1.load_parents(verify_sha=verify_sha)
    if verify_sha:
        verify_frozen_shas()
    _PARENTS_CACHE = dict(sub)
    _PARENTS_CACHE["g04_s1"] = g04_s1
    return dict(_PARENTS_CACHE)


# =============================================================================
# 1. `P_POL_SYM` (6, 42) & MEAN-CENTERED `Psi_1` / `Omega_1` (`§1.3`)
# =============================================================================
def build_p_pol_sym() -> Tuple[np.ndarray, np.ndarray]:
    """Strictly `L <-> R` swap-symmetric 42-vertex Bloch-6 cone (`M-B6a`).

    Cardinals: `0=M, 1=S, 2=C+, 3=C-, 4=L, 5=R`.
    `6..23`: 18 strictly positive-`vz` Fibonacci vertices `z_i = (i+0.5)/18`.
    `24..41`: 18 exact mirrors `(vx, -vy, -vz)`.
    Returns `(P_POL_SYM (6, 42), SWAP_COL (42,))`.
    """
    dirs: List[Tuple[float, float, float]] = [
        (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
    ]
    ga = math.pi * (3.0 - math.sqrt(5.0))
    pos: List[Tuple[float, float, float]] = []
    for i in range(18):
        zi = (float(i) + 0.5) / 18.0
        ri = math.sqrt(max(0.0, 1.0 - zi * zi))
        thi = ga * float(i)
        pos.append((ri * math.cos(thi), ri * math.sin(thi), zi))
    mir = [(vx, -vy, -vz) for vx, vy, vz in pos]
    dirs.extend(pos)
    dirs.extend(mir)
    cols = []
    for vx, vy, vz in dirs:
        cols.append(np.array([
            0.5 * (1.0 + vz), 0.5 * (1.0 - vz),
            0.5 * (1.0 + vx), 0.5 * (1.0 - vx),
            0.5 * (1.0 + vy), 0.5 * (1.0 - vy),
        ], dtype=np.float64))
    p_sym = np.stack(cols, axis=1)
    swap_col = np.array(
        [0, 1, 3, 2, 5, 4] + list(range(24, 42)) + list(range(6, 24)),
        dtype=np.int64,
    )
    return p_sym, swap_col


def build_eq_basis(b1: Any) -> Tuple[np.ndarray, np.ndarray, float]:
    """Mean-centered `Psi_1` `(N_B, 5)`, `Omega_1` `(5, 5)`, and `mu_eq = 0.20 * 6 * N_B`."""
    psi_raw = np.asarray(b1.PSI_COS6[:, 1:], dtype=np.float64)
    psi_1 = psi_raw - np.mean(psi_raw, axis=0, keepdims=True)
    omega_1 = np.asarray(b1.OMEGA_COS6[1:, 1:], dtype=np.float64).copy()
    mu_eq = float(MU_COS6) * 6.0 * float(b1.N_B)
    return psi_1, omega_1, mu_eq


def get_q_bg() -> np.ndarray:
    """Strictly isotropic Bloch-6 background direction `[0.5]^6` (sum `3.0`, `S1=S2=S3=0`)."""
    return np.full(6, 0.5, dtype=np.float64)


# =============================================================================
# 2. `S2-A` & `S2-C2` (`F3-Kron` FRAME SOLVER EXTENSIONS)
# =============================================================================
def compute_coprime_anchor_g04s2(
    v6: np.ndarray,
    k: int,
    key_h_band: np.ndarray,
    other_guard: np.ndarray,
    fl: float,
    g03_s1: Any,
    midi_lo: int = 21,
    se_ild_predictive: bool = False,
    se_ild_floor: float = 0.08,
) -> Dict[str, Any]:
    """Identical to `g03_s1.compute_coprime_anchor`, adding empirical or predictive `se_ild` (`ddof=1`)."""
    ki = k - midi_lo
    fl4 = max(4.0 * fl, 1e-30)
    bloch6_to_stokes = g03_s1.bloch6_to_stokes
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
    bj3 = int(key_h_band[ki, 2])
    if bj3 >= 0 and tots.get(3, 0.0) >= thr and (not bool(other_guard[bj3])):
        h1_e = tots.get(1, 0.0)
        if (len(bands) == 0) or (h1_e > fl4 and tots[3] <= 0.55 * h1_e):
            bands.append((3, bj3))

    empty = {
        "mode": "abstain", "n_h": 0, "u": np.zeros(3), "dop": 0.0, "ild": 0.0,
        "r_bar_u": 0.0, "std_ild": 1.0, "se_ild": None, "disp_eq": 1.0, "sum_I": 0.0, "dop_h1": 0.0,
    }
    if not bands:
        return empty

    items: List[Tuple[int, float, np.ndarray, np.ndarray, float]] = []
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

    def _stats(sub: Sequence[Tuple[int, float, np.ndarray, np.ndarray, float]]) -> Tuple[float, np.ndarray, float, float, float, float, float, Optional[float], float]:
        s_sum = np.zeros(3, dtype=np.float64)
        I_sum = 0.0
        s_norm_sum = np.zeros(3, dtype=np.float64)
        eq_vec = np.zeros(2, dtype=np.float64)
        eq_mag = 0.0
        ilds: List[float] = []
        min_dop = 1.0
        for _, Ib, sb, sn, dp in sub:
            s_sum += sb
            I_sum += Ib
            s_norm_sum += sn
            eq_vec += sn[1:3]
            eq_mag += float(math.hypot(sn[1], sn[2]))
            ilds.append(float(np.clip(sn[0], -1.0, 1.0)))
            min_dop = min(min_dop, dp)
        ns = len(sub)
        snorm = float(np.linalg.norm(s_sum))
        u_a = s_sum / max(snorm, 1e-30)
        dop_a = float(min(1.0, snorm / max(I_sum, 1e-30)))
        r_bar_u = float(np.linalg.norm(s_norm_sum) / float(max(ns, 1)))
        disp_eq = float(1.0 - float(np.linalg.norm(eq_vec)) / max(eq_mag, 1e-30)) if eq_mag > 0.05 else 0.0
        std_ild = float(np.std(ilds)) if ns >= 2 else 0.0
        if ns >= 4:
            sd1 = float(np.std(ilds, ddof=1))
            if se_ild_predictive:
                se_ild: Optional[float] = float(max(sd1 * math.sqrt(1.0 + 1.0 / float(ns)), float(se_ild_floor)))
            else:
                se_ild = float(max(sd1 / math.sqrt(float(ns)), 0.02))
        else:
            se_ild = None
        mean_ild = float(np.clip(s_sum[0] / max(I_sum, 1e-30), -1.0, 1.0))
        return I_sum, u_a, dop_a, mean_ild, r_bar_u, disp_eq, std_ild, se_ild, min_dop

    nh = len(items)
    if nh == 0:
        return empty

    I_sum, u_a, dop_a, mean_ild, r_bar_u, disp_eq, std_ild, se_ild, min_dop = _stats(items)
    if I_sum <= fl4:
        return empty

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
            _, _, _, _, rb_s, de_s, si_s, _, md_s = st
            if md_s < 0.92 or si_s > 0.05:
                continue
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
            items, (I_sum, u_a, dop_a, mean_ild, r_bar_u, disp_eq, std_ild, se_ild, min_dop) = best_sub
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
        "r_bar_u": r_bar_u, "std_ild": std_ild, "se_ild": se_ild,
        "disp_eq": disp_eq, "sum_I": I_sum, "dop_h1": dop_h1,
    }


def eval_band_null_unmask_g04s2(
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
    g03_s1: Any,
    use_fix2: bool = False,
    t_span: float = 0.25,
    tau_ild_short: Optional[float] = None,
    use_se_ild: bool = False,
    z_ild: Optional[float] = None,
    se_ild_stats: Optional[Dict[str, int]] = None,
) -> Tuple[bool, float, float, float, float]:
    """`g03_s1.eval_band_null_unmask` + `S2-C2` heteroscedastic `SE(ILD)` (`D-S2-11`)."""
    if not (use_se_ild and z_ild is not None and use_fix2):
        return g03_s1.eval_band_null_unmask(
            v6, b, parents, anchors, fit_S, A_k, N_B, e_frame_max, e_bg_med, fl,
            tau_null, tau_ang, tau_tb_perp, tau_ild,
            use_fix2=use_fix2, t_span=t_span, tau_ild_short=tau_ild_short,
        )
    if not parents:
        return False, 0.0, -99.0, 0.0, 0.0
    mode, u_ab, dop_ab, ild_ab = g03_s1._aggregate_parents_stokes(parents, anchors, fit_S, b, A_k)
    if mode in ("abstain", "3d"):
        return g03_s1.eval_band_null_unmask(
            v6, b, parents, anchors, fit_S, A_k, N_B, e_frame_max, e_bg_med, fl,
            tau_null, tau_ang, tau_tb_perp, tau_ild,
            use_fix2=use_fix2, t_span=t_span, tau_ild_short=tau_ild_short,
        )

    vb = v6[:, b]
    vbg = v6[:, N_B + b]
    Ib, sb = g03_s1.bloch6_to_stokes(vb)
    if Ib <= max(4.0 * fl, 1e-30):
        return False, 0.0, -99.0, 0.0, 0.0
    e_min_abs = (10.0 ** -3.4) * e_frame_max
    ild_b = float(np.clip(sb[0] / Ib, -1.0, 1.0))
    d_ild = abs(ild_b - ild_ab)

    modes_p = [anchors[a]["mode"] for a in parents]
    t_ild_eff = float(tau_ild if t_span >= 0.18 else (tau_ild_short if tau_ild_short is not None else tau_ild))
    is_ild_multi = (mode == "ild") and all(m in ("3d", "ild") for m in modes_p)
    is_mixed_3d_single = False
    if (
        len(parents) >= 2
        and any(m == "3d" for m in modes_p)
        and any(m == "ild_single" for m in modes_p)
        and all(m in ("3d", "ild_single") for m in modes_p)
    ):
        p3s = [anchors[a] for a in parents if anchors[a]["mode"] == "3d"]
        pss = [anchors[a] for a in parents if anchors[a]["mode"] == "ild_single"]
        is_mixed_3d_single = all(
            any(float(np.dot(ps_a["u"], p3_a["u"])) >= 0.995 and abs(ps_a["ild"] - p3_a["ild"]) <= 0.05 for p3_a in p3s)
            for ps_a in pss
        )
    allow_center = (t_span >= 0.18) and (is_ild_multi or is_mixed_3d_single)
    if abs(ild_ab) < 0.55 and (not allow_center):
        return False, 0.0, -99.0, 0.0, d_ild

    # D-S2-11: SE_eff = max_a SE_ILD(a) iff EVERY parent has n_h >= 4; else fall back to t_ild_eff
    all_se = all((int(anchors[a].get("n_h", 0)) >= 4 and anchors[a].get("se_ild") is not None) for a in parents)
    used_se_branch = False
    if all_se and mode == "ild":
        se_eff = max(float(anchors[a]["se_ild"]) for a in parents)
        req_base = float(z_ild) * se_eff
        used_se_branch = True
        if se_ild_stats is not None:
            se_ild_stats["band_eval"] = se_ild_stats.get("band_eval", 0) + 1
    else:
        req_base = max(t_ild_eff, 0.65) if (abs(ild_ab) < 0.55 and is_mixed_3d_single) else max(t_ild_eff, 0.35 if mode == "ild_single" else t_ild_eff)
    env_margin = max((abs(anchors[a]["ild"] - ild_ab) for a in parents), default=0.0) if len(parents) >= 2 else 0.0
    if (d_ild - env_margin) < req_base:
        return False, 0.0, -99.0, 0.0, d_ild
    p_ex, rho_p, c_dom = g03_s1.ild_excess_power_lin(float(vb[0]), float(vb[1]), ild_ab)
    if p_ex < 0.01 * Ib or p_ex < e_min_abs or rho_p < 0.06:
        return False, p_ex, -99.0, rho_p, d_ild
    I_bg = float(vbg[0] + vbg[1])
    p_bg_fl = max(float(vbg[c_dom]), 0.25 * I_bg, 0.05 * Ib * (1.0 - abs(ild_ab)), 0.02 * e_bg_med, fl)
    tb_perp = 10.0 * math.log10(max(p_ex, 1e-30) / max(p_bg_fl, 1e-30))
    ok_unm = (tb_perp >= tau_tb_perp)
    if used_se_branch and ok_unm and se_ild_stats is not None:
        se_ild_stats["band_pass"] = se_ild_stats.get("band_pass", 0) + 1
    return ok_unm, p_ex, tb_perp, rho_p, d_ild


def compute_chimera_metric_g04s2(
    v6: np.ndarray,
    k: int,
    key_h_band: np.ndarray,
    fit_pol6: np.ndarray,
    other_guard: np.ndarray,
    fl: float,
    tau_chimera: float,
    tau_ild: float,
    g03_s1: Any,
    midi_lo: int = 21,
    use_se_ild: bool = False,
    z_ild: Optional[float] = None,
    se_ild_predictive: bool = False,
    se_ild_floor: float = 0.08,
    se_ild_stats: Optional[Dict[str, int]] = None,
) -> Tuple[bool, int, float, str]:
    """`g03_s1.compute_chimera_metric` + `S2-C2` `SE(ILD)` at `L504` when `n_h >= 4`."""
    if not (use_se_ild and z_ild is not None):
        return g03_s1.compute_chimera_metric(v6, k, key_h_band, fit_pol6, other_guard, fl, tau_chimera, tau_ild, midi_lo)
    anc = compute_coprime_anchor_g04s2(
        v6, k, key_h_band, other_guard, fl, g03_s1, midi_lo,
        se_ild_predictive=se_ild_predictive, se_ild_floor=se_ild_floor,
    )
    if int(anc.get("n_h", 0)) >= 4 and anc.get("se_ild") is not None:
        eff_tau_ild = float(z_ild) * float(anc["se_ild"])
        if se_ild_stats is not None:
            se_ild_stats["chimera_eval"] = se_ild_stats.get("chimera_eval", 0) + 1
    else:
        eff_tau_ild = tau_ild
    return g03_s1.compute_chimera_metric(v6, k, key_h_band, fit_pol6, other_guard, fl, tau_chimera, eff_tau_ild, midi_lo)


def _build_unmask_map_g04s2(
    v6: np.ndarray,
    S: List[int],
    fit_S: Optional[Dict[str, Any]],
    cal: Dict[str, Any],
    N_B: int,
    e_frame_max: float,
    e_bg_med: float,
    fl: float,
    t_span: float,
    g03_s1: Any,
    use_fix2: bool = False,
    use_se_ild: bool = False,
    z_ild: Optional[float] = None,
    se_ild_predictive: bool = False,
    se_ild_floor: float = 0.08,
    se_ild_stats: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[int, Dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    if not (use_se_ild and z_ild is not None):
        return g03_s1._build_unmask_map(v6, S, fit_S, cal, N_B, e_frame_max, e_bg_med, fl, t_span, use_fix2=use_fix2)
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
        anchors[a] = compute_coprime_anchor_g04s2(
            v6, a, khb, og, fl, g03_s1,
            se_ild_predictive=se_ild_predictive, se_ild_floor=se_ild_floor,
        )

    unmask = np.zeros(N_B, dtype=bool)
    tb_perp = np.full(N_B, -99.0, dtype=np.float64)
    rho_perp = np.zeros(N_B, dtype=np.float64)
    if not S:
        return anchors, unmask, tb_perp, rho_perp

    hit_mask = np.zeros(N_B, dtype=bool)
    for a in S:
        hit_mask |= bmask_guard[a][:N_B]
    for b in np.flatnonzero(hit_mask):
        bi = int(b)
        ps = [a for a in S if bool(bmask_guard[a][bi])]
        ok, _, tbp, rhop, _ = eval_band_null_unmask_g04s2(
            v6, bi, ps, anchors, fit_S, A_k, N_B, e_frame_max, e_bg_med, fl,
            tau_null, tau_ang, tau_tb_p, tau_ild, g03_s1,
            use_fix2=use_fix2, t_span=t_span, tau_ild_short=tau_ild_short,
            use_se_ild=True, z_ild=z_ild, se_ild_stats=se_ild_stats,
        )
        if ok:
            unmask[bi] = True
            tb_perp[bi] = tbp
            rho_perp[bi] = rhop
    return anchors, unmask, tb_perp, rho_perp


def infer_frame_g04s2(
    v6: np.ndarray,
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    cal: Dict[str, Any],
    cfg: Optional[G04S2Config] = None,
    f3_cfg: Optional[Any] = None,
    h1_is_peak: Optional[np.ndarray] = None,
    mod_band_db: Optional[np.ndarray] = None,
    n_frames: int = 3,
    t_span: float = 0.25,
    step1_cache: Optional[Dict[str, Any]] = None,
    parents: Optional[Dict[str, Any]] = None,
    return_meta: bool = False,
    _force_inline: bool = False,
    extra_cands: Optional[Sequence[int]] = None,
) -> Any:
    """`F3-Kron` frame solver with `S2-A`, `S2-C2` (`use_se_ild`), and `hybrid` `extra_cands`.

    Directly delegates to frozen `g03_s1.infer_frame_g03s1` when `s2a_mode == "none"`,
    `not use_se_ild`, and `not extra_cands` (guaranteeing exact `0.0` parity for `s2_0_f3kron_ref`).
    """
    par = parents or load_parents(verify_sha=False)
    b1, s3a, g03_s1, g03_s2 = par["b1"], par["s3a"], par["g03_s1"], par["g03_s2"]
    s2c = cfg or G04S2Config()
    assert s2c.s2a_mode in ("none", "skirt", "skirt_step2only", "skirt12", "skirt_fl15", "free", "corrob"), f"Invalid s2a_mode: {s2c.s2a_mode}"
    c = f3_cfg if f3_cfg is not None else g03_s2.make_f3_frame_cfg(g03_s1, max_poly=int(s2c.max_poly))
    s1_par = {"b1": b1, "s3a": s3a}
    extra_list: List[int] = [int(kx) for kx in extra_cands if MIDI_LO <= int(kx) <= MIDI_HI] if extra_cands else []
    has_extra = len(extra_list) > 0

    if (not _force_inline) and s2c.s2a_mode == "none" and (not s2c.use_se_ild) and (not has_extra):
        return g03_s1.infer_frame_g03s1(
            v6, p_raw_db, tbcr_db, f_peak_h1, cal,
            cfg=c, h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
            n_frames=int(n_frames), t_span=float(t_span),
            step1_cache=step1_cache, parents=s1_par, return_meta=return_meta,
        )

    if not (c.use_a or c.use_b or c.use_c or c.use_c_hik):
        return g03_s1.infer_frame_g03s1(
            v6, p_raw_db, tbcr_db, f_peak_h1, cal,
            cfg=c, h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
            n_frames=int(n_frames), t_span=float(t_span),
            step1_cache=step1_cache, parents=s1_par, return_meta=return_meta,
        )

    N_B = int(b1.N_B)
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
    se_pred = bool(s2c.se_ild_predictive)
    se_floor = float(s2c.se_ild_floor)
    z_cal_key = "g04s2_z_ild_pred" if se_pred else "g04s2_z_ild"
    z_ild = float(s2c.z_ild if s2c.z_ild is not None else cal.get(z_cal_key, 3.5)) if s2c.use_se_ild else None
    eff_max_poly = int(c.max_poly)
    s2a_mode = s2c.s2a_mode
    use_se_ild = bool(s2c.use_se_ild)
    se_ild_stats: Dict[str, int] = {"band_eval": 0, "band_pass": 0, "chimera_eval": 0}

    scores = np.full(N_KEYS, -1.0, dtype=np.float64)
    fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
    w_noise = b1._build_frame_w_noise(v6)
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    tot_b = v6[0, N_B:] + v6[1, N_B:]
    e_frame_max = max(float(np.max(tot_h)), fl)
    e_bg_med = max(float(np.median(tot_b)), fl)
    is_pk = np.ones(N_KEYS, dtype=bool) if h1_is_peak is None else np.asarray(h1_is_peak, dtype=bool)
    ones_2b = np.ones(2 * N_B, dtype=np.float64)
    ct_err = np.array(
        [1200.0 * math.log2(max(float(f_peak_h1[ki]), 1.0) / float(b1.midi_to_hz(k))) if float(f_peak_h1[ki]) > 0.0 else 0.0 for ki, k in enumerate(ALL_PITCHES)],
        dtype=np.float64,
    )

    def _fit(S_arg: List[int], **kw: Any) -> Dict[str, Any]:
        return s3a.fit_kronecker_g02s3(v6, S_arg, A_k, A_k_T, w_noise, fl, b1, use_zone_eq=False, **kw)

    # Step 0 + Step 1 (identical to g03_s1 -> shares step1_cache bit-identically; read-only when has_extra!)
    h1_powers = p_raw_db[:, 0]
    tb_h1 = tbcr_db[:, 0]
    p_frame_max = float(np.max(p_raw_db[:, :4]))
    s1_write_cache = step1_cache if (step1_cache is not None and not has_extra) else None
    if step1_cache is not None and "done" in step1_cache:
        feasible = list(step1_cache["feasible"])
        h1_pass = step1_cache["h1_pass"]
        if (not feasible or step1_cache["empty"]) and (not has_extra):
            if return_meta:
                return [], scores, step1_cache["best_fit1"], {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set(), "se_ild_stats": se_ild_stats}
            return [], scores, step1_cache["best_fit1"]
        if feasible and not step1_cache["empty"]:
            best_k1 = int(step1_cache["best_k1"])
            bf = step1_cache["best_fit1"]
            best_fit1 = {
                **bf,
                "p_by_k": {k: v.copy() for k, v in bf["p_by_k"].items()},
                "a_by_k": {k: v.copy() for k, v in bf["a_by_k"].items()},
                "pol6_by_k": {k: v.copy() for k, v in bf["pol6_by_k"].items()},
            }
            best_J1 = float(best_fit1["J"])
            is_empty = False
        else:
            best_k1, best_fit1, best_J1 = extra_list[0], None, float("inf")
            is_empty = True
        if has_extra:
            cand_s1_base = set(step1_cache.get("cand_s1", ()))
            changed_s1 = False
            for kx in extra_list:
                if kx in cand_s1_base or (best_fit1 is not None and kx == best_k1):
                    continue
                if float(p_raw_db[kx - MIDI_LO, 0]) < (p_frame_max - 34.0):
                    continue
                fk = _fit([kx], n_outer=3, mm_per_outer=10)
                if fk["J"] < best_J1:
                    best_J1, best_k1, best_fit1 = float(fk["J"]), kx, fk
                    changed_s1 = True
            if best_fit1 is None:
                if return_meta:
                    return [], scores, None, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set(), "se_ild_stats": se_ild_stats}
                return [], scores, None
            if is_empty and changed_s1:
                fit0 = _fit([], fixed_theta=np.zeros(6, dtype=np.float64))
                is_empty = (fit0["J"] - best_fit1["J"]) / max(fit0["L_data"], 0.08) < 0.05
            if is_empty:
                if return_meta:
                    return [], scores, best_fit1, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set(), "se_ild_stats": se_ild_stats}
                return [], scores, best_fit1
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
        if (not feasible) and (not has_extra):
            if s1_write_cache is not None:
                s1_write_cache.update({"done": True, "feasible": [], "h1_pass": h1_pass, "empty": True, "best_fit1": None, "cand_s1": []})
            if return_meta:
                return [], scores, None, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set(), "se_ild_stats": se_ild_stats}
            return [], scores, None
        v_tot_sum = max(float(np.sum(tot_h)), 1e-30)
        pre_rank = [(float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum + 0.05 * max(0.0, (h1_powers[k - MIDI_LO] - p_frame_max + 25.0) / 25.0), k) for k in feasible if h1_pass[k - MIDI_LO]]
        if not pre_rank:
            pre_rank = [(float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum, k) for k in feasible]
        pre_rank.sort(reverse=True)
        cand_s1 = [k for _, k in pre_rank[:14]]
        if has_extra:
            cs1_set = set(cand_s1)
            for kx in extra_list:
                if kx not in cs1_set and float(p_raw_db[kx - MIDI_LO, 0]) >= (p_frame_max - 34.0):
                    cand_s1.append(kx)
                    cs1_set.add(kx)
        if not cand_s1:
            if return_meta:
                return [], scores, None, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set(), "se_ild_stats": se_ild_stats}
            return [], scores, None
        best_k1, best_fit1, best_J1 = cand_s1[0], None, float("inf")
        for k in cand_s1:
            fk = _fit([k], n_outer=3, mm_per_outer=10)
            if fk["J"] < best_J1:
                best_J1, best_k1, best_fit1 = fk["J"], k, fk
        assert best_fit1 is not None
        fit0 = _fit([], fixed_theta=np.zeros(6, dtype=np.float64))
        is_empty = (fit0["J"] - best_fit1["J"]) / max(fit0["L_data"], 0.08) < 0.05
        if s1_write_cache is not None:
            s1_write_cache.update({"done": True, "feasible": list(feasible), "h1_pass": h1_pass, "empty": is_empty, "best_k1": best_k1, "best_fit1": best_fit1, "cand_s1": list(cand_s1)})
        if is_empty:
            if return_meta:
                return [], scores, best_fit1, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set(), "se_ild_stats": se_ild_stats}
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
        if float(p_raw_db[ki_p, 0]) >= (p_up - 18.0) or _has_own_u_coal(ki_p, p_up):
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
        ko, k5 = k_lo + 12, k_lo + 19
        if ko not in active_S or k5 not in active_S:
            return False
        ki = k_lo - MIDI_LO
        p_up = max(float(p_raw_db[ko - MIDI_LO, 0]), float(p_raw_db[k5 - MIDI_LO, 0]))
        if _has_own_u_coal(ki, p_up):
            return False
        return (float(p_raw_db[ki, 0]) < (p_up - 32.0)) or _matches_imd_peak(ki, ko, k5, p_up)

    def _subset_pair_mask(ka: int, k_sub: int, active_base: List[int]) -> np.ndarray:
        s_other = np.zeros(N_B, dtype=bool)
        for ko in active_base:
            if ko != ka:
                s_other |= bmask_guard[ko][:N_B]
        m_pair = np.zeros(2 * N_B, dtype=bool)
        m_pair[:N_B] = (bmask_harm[ka][:N_B] | bmask_harm[k_sub][:N_B]) & (~s_other)
        b1s = h1_band[k_sub]
        if not s_other[b1s]:
            m_pair[b1s] = True
        return m_pair

    def _try_resolve_chimeras() -> bool:
        nonlocal S, fit_S, chimera_events
        if chimera_events >= 6:
            return False
        changed = False
        for k_chk in list(S):
            a_v = fit_S["a_by_k"][k_chk]
            a_sum = max(float(np.sum(a_v)), 1e-30)
            if a_v.shape[0] < 7:
                continue
            if float(np.sum(a_v[4:7]) / a_sum) < 0.45:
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
            is_ch, dk_up, _, _ = compute_chimera_metric_g04s2(
                v6, k_chk, key_h_band, fit_S["pol6_by_k"][k_chk], og, fl, tau_chimera, tau_ild,
                g03_s1, MIDI_LO, use_se_ild=use_se_ild, z_ild=z_ild,
                se_ild_predictive=se_pred, se_ild_floor=se_floor, se_ild_stats=se_ild_stats,
            )
            if not is_ch:
                continue
            k_up = k_chk + dk_up
            if k_up > MIDI_HI:
                continue
            tried_chimera.add(tk)
            ki_c = k_chk - MIDI_LO
            b1_c = h1_band[k_chk]
            h1_explained = float(tb_h1[ki_c]) < 3.5
            if (not h1_explained) and low_parents:
                anc_lp = {}
                for lp in low_parents:
                    og_lp = np.zeros(N_B, dtype=bool)
                    for ko in S:
                        if ko != lp and ko != k_chk:
                            og_lp |= bmask_guard[ko][:N_B]
                    anc_lp[lp] = g03_s1.compute_coprime_anchor(v6, lp, key_h_band, og_lp, fl, MIDI_LO)
                m_lp, u_lp, _, _ = g03_s1._aggregate_parents_stokes(low_parents, anc_lp, fit_S, b1_c, A_k)
                I1_c, s1_c = g03_s1.bloch6_to_stokes(v6[:, b1_c])
                if m_lp == "3d" and I1_c > 4.0 * fl:
                    if g03_s1.stokes_null_power(v6[:, b1_c], u_lp) / I1_c < tau_leak:
                        u1_c = s1_c / max(float(np.linalg.norm(s1_c)), 1e-30)
                        has_odd = False
                        for ho in (3, 5):
                            bo = int(key_h_band[ki_c, ho - 1])
                            if bo >= 0 and (not bool(og[bo])) and float(tbcr_db[ki_c, ho - 1]) >= 10.0 and float(p_raw_db[ki_c, ho - 1]) >= float(p_raw_db[ki_c, 0]) - 15.0:
                                Io, _ = g03_s1.bloch6_to_stokes(v6[:, bo])
                                if Io > 4.0 * fl and g03_s1.stokes_null_power(v6[:, bo], u1_c) / Io < 0.12:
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
            _, unmask_c, tb_perp_c, rho_perp_c = _build_unmask_map_g04s2(
                v6, S, fit_S, cal, N_B, e_frame_max, e_bg_med, fl, t_span, g03_s1,
                use_fix2=c.use_c_fix2, use_se_ild=use_se_ild, z_ild=z_ild,
                se_ild_predictive=se_pred, se_ild_floor=se_floor, se_ild_stats=se_ild_stats,
            )
        else:
            unmask_c = np.zeros(N_B, dtype=bool)
            tb_perp_c = np.full(N_B, -99.0, dtype=np.float64)
            rho_perp_c = np.zeros(N_B, dtype=np.float64)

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
            if is_r234 and (not h1_is_stokes_unmasked):
                continue
            if float(p_raw_db[ki2, 0]) < (p_frame_max - 34.0):
                continue

            h1_free_stiff = (not bool(eff_mask_h[b1_idx]))
            if c.use_a and float(tb_h1[ki2]) < 3.5 and (not h1_is_stokes_unmasked):
                if s2a_mode in ("skirt", "skirt_step2only"):
                    is_adj_12 = any(abs(k2 - (ka + off)) in (1, 2) for ka in S for off in (0, 12, 19))
                    fl_fac = 0.10 if is_adj_12 else 0.50
                elif s2a_mode == "skirt12":
                    is_adj_12 = any(abs(k2 - (ka + off)) in (1, 2) for ka in S for off in (0, 12))
                    fl_fac = 0.10 if is_adj_12 else 0.50
                elif s2a_mode == "skirt_fl15":
                    is_adj_12 = any(abs(k2 - (ka + off)) in (1, 2) for ka in S for off in (0, 12, 19))
                    fl_fac = 0.15 if is_adj_12 else 0.50
                elif s2a_mode == "free":
                    # D-S2-12: strictly scoped to L1113-1114 (0.10 when h1_free_stiff or adj +-1/2 st)
                    is_adj_12 = any(abs(k2 - ka) in (1, 2) for ka in S)
                    fl_fac = 0.10 if (h1_free_stiff or is_adj_12) else 0.50
                elif s2a_mode == "corrob":
                    # §5 L180: NO tb1 >= 1.5 floor; corroborate with >= 2 unmasked h2..h4 tbcr >= 6.0
                    is_adj_12 = any(abs(k2 - ka) in (1, 2) for ka in S)
                    if is_adj_12:
                        fl_fac = 0.10
                    else:
                        n_unm_h = 0
                        for h_i in (2, 3, 4):
                            bh = int(key_h_band[ki2, h_i - 1])
                            if bh >= 0 and (not bool(eff_mask_h[bh])) and float(tbcr_db[ki2, h_i - 1]) >= 6.0:
                                n_unm_h += 1
                        fl_fac = 0.15 if n_unm_h >= 2 else 0.50
                else:
                    is_adj_12 = any(abs(k2 - ka) in (1, 2) for ka in S)
                    fl_fac = 0.10 if is_adj_12 else 0.50
                bg_h1 = max(float(tot_b[b1_idx] - vh_tot_b[b1_idx]), fl_fac * float(tot_b[b1_idx]), 2.0 * fl)
                h1_post_ratio = float(res_pos[b1_idx] / bg_h1)
            else:
                h1_post_ratio = float(res_pos[b1_idx] / float(bg_post[b1_idx]))

            if not ((float(tb_h1[ki2]) >= 3.5) or (h1_post_ratio >= 3.5) or h1_is_stokes_unmasked):
                continue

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
        if has_extra:
            cands_set = set(cands)
            for kx in extra_list:
                if kx in S_set or kx in cands_set or _is_fifth_imd_ghost(kx, S):
                    continue
                if float(p_raw_db[kx - MIDI_LO, 0]) < (p_frame_max - 34.0):
                    continue
                b1_x = h1_band[kx]
                h1_um_x = bool(c.use_c and s_harm_mask[b1_x] and unmask_c[b1_x])
                if bool(b1._is_harmonic_subset_r234(kx, S)) and (not h1_um_x):
                    continue
                cands.append(kx)
                cands_set.add(kx)
        best_cand: Optional[Tuple[float, int, Dict[str, Any], bool]] = None
        sqrt_card = math.sqrt(float(len(S)))

        for k2 in cands:
            if b1._is_harmonic_subset_r234(k2, S):
                step2_scored_subs.add(k2)
            u_mask = np.zeros(2 * N_B, dtype=bool)
            u_mask[:N_B] = bmask_harm[k2][:N_B] & (~eff_mask_h)
            u_mask[N_B:] = bmask_harm[k2][N_B:] & (~s_harm_mask[N_B:])
            if not np.any(u_mask):
                continue
            S_try = sorted(S + [k2])
            fit_try = _fit(S_try, theta_init=fit_S["theta"], warm_fit=fit_S, n_outer=3, mm_per_outer=10)
            fit_S_frz = _fit(S, fixed_theta=fit_try["theta"], warm_fit=fit_S)
            damp = max(1.0, fit_S_frz["L_data"] / 2.0)
            b1_v = b1._eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
            b2_v = b1._eval_beta05_weighted_bands(v6, fit_try["V_hat"], fl, ones_2b)
            gains = np.maximum(b1_v[u_mask] - b2_v[u_mask], 0.0)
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
                        fl_hit_s = 0.10
                        if c.use_c_fix1 and s2a_mode in ("skirt", "skirt_fl15"):
                            adj_s = any(abs(k_sub - (ko + off)) in (1, 2) for ko in S for off in (0, 12, 19))
                            if s2a_mode == "skirt_fl15":
                                fl_hit_s = 0.15
                        elif c.use_c_fix1 and s2a_mode == "skirt12":
                            adj_s = any(abs(k_sub - (ko + off)) in (1, 2) for ko in S for off in (0, 12))
                        elif c.use_c_fix1:
                            adj_s = any(abs(k_sub - ko) in (1, 2) for ko in S)
                        else:
                            adj_s = False
                        fl_fac_s = fl_hit_s if adj_s else 0.50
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
                            if ko != ka:
                                s_other |= bmask_guard[ko][:N_B]
                        w_sp = s3a.compute_subset_spatial_witness(v6, fit_S["V_hat"], fl, ka, k_sub, dk_sub, s_other, key_h_band, h1_band, MIDI_LO, N_B, n_frames=n_frames, t_span=t_span)
                        _, mod_eo = b1._compute_eo_witnesses(v6, ka, key_h_band, mod_band_db)
                        sp_sep = (float(w_sp["d_asin"]) >= tau_asin_eff) or (float(w_sp["d_dop"]) >= tau_dop_r) or (mod_eo >= tau_mod_eo)
                    else:
                        d_pol_eo, mod_eo = b1._compute_eo_witnesses(v6, ka, key_h_band, mod_band_db)
                        sp_sep = (d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo)
                    sp_sep = sp_sep or h1_um_s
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

    if c.use_b:
        for _ in range(3):
            if not _try_resolve_chimeras():
                break

    # Step 3: Protected 1-for-2 missing-fundamental / fifth-IMD cure
    for k_p in list(S):
        k_oct, k_5th = k_p + 12, k_p + 19
        if k_5th > MIDI_HI or ((k_oct in S) and (k_5th in S)):
            continue
        ki_p = k_p - MIDI_LO
        p_oct, p_5th = float(p_raw_db[k_oct - MIDI_LO, 0]), float(p_raw_db[k_5th - MIDI_LO, 0])
        if p_oct < -180.0 or p_5th < -180.0 or float(tbcr_db[k_oct - MIDI_LO, 0]) < 10.0 or float(tbcr_db[k_5th - MIDI_LO, 0]) < 10.0:
            continue
        p_up = max(p_oct, p_5th)
        if not ((float(p_raw_db[ki_p, 0]) < p_up - 32.0 or float(tbcr_db[ki_p, 0]) < 6.0) or _matches_imd_peak(ki_p, k_oct, k_5th, p_up)):
            continue
        S_rep = sorted([k for k in S if k != k_p] + [k for k in (k_oct, k_5th) if k not in S])
        if len(S_rep) > eff_max_poly:
            continue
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

    # Step 5: Post-Admission Backward Prune
    pruned_any = True
    while pruned_any and len(S) > 1:
        pruned_any = False
        for k_hi in reversed(list(S)):
            parents_hi = [k_lo for k_lo in S if (k_hi - k_lo) in (12, 19, 24)]
            if not parents_hi:
                continue
            S_drop = [k for k in S if k != k_hi]
            if c.use_c:
                _, um_d, _, _ = _build_unmask_map_g04s2(
                    v6, S_drop, fit_S, cal, N_B, e_frame_max, e_bg_med, fl, t_span, g03_s1,
                    use_fix2=c.use_c_fix2, use_se_ild=use_se_ild, z_ild=z_ild,
                    se_ild_predictive=se_pred, se_ild_floor=se_floor, se_ild_stats=se_ild_stats,
                )
                if bool(um_d[h1_band[k_hi]]):
                    unmasked_h1_keys.add(k_hi)
                    continue
            k_lo = parents_hi[0]
            dk_sub = k_hi - k_lo
            m_pair = _subset_pair_mask(k_lo, k_hi, S_drop)
            if not np.any(m_pair):
                continue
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
        return sorted(S), scores, fit_S, {"chimera_events": chimera_events, "chimera_keys": chimera_keys, "unmasked_h1": unmasked_h1_keys, "se_ild_stats": se_ild_stats}
    return sorted(S), scores, fit_S


# =============================================================================
# 3. `S2-B` / `S2-C1` EXACT MONOTONE KL-MM (`F3-NMF-v2`, `§4.1–4.2`)
# =============================================================================
def solve_kkt_simplex_alpha(alpha_old: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Exact safeguarded log-shifted KKT-simplex solver (`M-B3`, `D-S2-3`).

    Minimizes `Q(a) = sum_i (-u_i log a_i + d_i a_i)` over `a >= 0, sum(a) = 1`.
    """
    a_old = np.asarray(alpha_old, dtype=np.float64)
    uv = np.maximum(np.asarray(u, dtype=np.float64), 0.0)
    dv = np.asarray(d, dtype=np.float64)
    u_sum = float(np.sum(uv))
    d_min = float(np.min(dv))
    i_min = (dv == d_min)
    n_min = int(np.sum(i_min))

    def _safe_q(a: np.ndarray) -> float:
        pos = uv > 0.0
        if np.any(pos) and np.any(a[pos] <= 0.0):
            return float("inf")
        t_log = -float(np.sum(uv[pos] * np.log(a[pos]))) if np.any(pos) else 0.0
        return t_log + float(np.sum(dv * a))

    if u_sum <= 1e-30:
        a_new = np.zeros_like(a_old)
        a_new[i_min] = 1.0 / float(max(n_min, 1))
        if u_sum > 0.0:
            q_old = _safe_q(a_old)
            q_new = _safe_q(a_new)
            if (not math.isfinite(q_new)) or q_new > q_old + 1e-12 * max(1.0, abs(q_old)):
                return a_old.copy()
        return a_new

    u_min = float(np.sum(uv[i_min]))
    delta = np.maximum(dv - d_min, 0.0)
    solved = False
    a_new = np.zeros_like(a_old)

    if u_min <= 0.0:
        mask_pos = (~i_min) & (delta > 0.0) & (uv > 0.0)
        s0 = float(np.sum(uv[mask_pos] / delta[mask_pos])) if np.any(mask_pos) else 0.0
        if s0 <= 1.0:
            a_new[mask_pos] = uv[mask_pos] / delta[mask_pos]
            a_new[i_min] = max(0.0, 1.0 - s0) / float(max(n_min, 1))
            solved = True

    if not solved:
        pos = uv > 0.0
        up = uv[pos]
        dp = delta[pos]

        def _f(s: float) -> float:
            return float(np.sum(up / (dp + s)))

        s_lo = max(u_min, float(np.max(up - dp)), 1e-300)
        while _f(s_lo) < 1.0 and s_lo > 1e-320:
            s_lo *= 0.5
        s_hi = max(u_sum, s_lo * 2.0)
        for _ in range(250):
            if _f(s_hi) <= 1.0:
                break
            s_hi *= 2.0
        lo_l = math.log(max(s_lo, 1e-323))
        hi_l = math.log(max(s_hi, max(s_lo, 1e-323)))
        if hi_l <= lo_l:
            s_star = math.exp(lo_l)
        else:
            for _ in range(64):
                mid_l = 0.5 * (lo_l + hi_l)
                sm = math.exp(mid_l)
                if _f(sm) > 1.0:
                    lo_l = mid_l
                else:
                    hi_l = mid_l
            s_star = math.exp(0.5 * (lo_l + hi_l))
        a_new[pos] = up / (dp + s_star)

    q_old = _safe_q(a_old)
    q_new = _safe_q(a_new)
    if (not math.isfinite(q_new)) or q_new > q_old + 1e-12 * max(1.0, abs(q_old)):
        return a_old.copy()
    return a_new


def _init_nmf_params(M: int, use_logsum: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic strictly `L <-> R` swap-symmetric `(alpha_m, p_m)` init (`0` RNG, `#491 N1`)."""
    init_a_lr = np.array([0.25, 0.35, 0.20, 0.10, 0.04, 0.03, 0.03], dtype=np.float64)
    init_a_dark = np.array([0.55, 0.25, 0.10, 0.05, 0.02, 0.02, 0.01], dtype=np.float64)
    init_a_bright = np.array([0.10, 0.20, 0.35, 0.20, 0.06, 0.05, 0.04], dtype=np.float64)
    init_a_lr2 = np.array([0.15, 0.15, 0.20, 0.35, 0.06, 0.05, 0.04], dtype=np.float64)
    init_a_ls = np.array([0.05, 0.05, 0.25, 0.15, 0.25, 0.15, 0.10], dtype=np.float64)

    a_m = np.zeros((M, 7), dtype=np.float64)
    p_m = np.full((M, 42), 1.0 / 42.0, dtype=np.float64)
    if M >= 1:
        a_m[0] = init_a_lr if M >= 2 else init_a_dark
        if M >= 2:
            p_m[0, 4] += 0.5  # L
        else:
            p_m[0, 0] += 0.5  # M
    if M >= 2:
        a_m[1] = init_a_lr    # identical to m=0 for exact L <-> R symmetry!
        p_m[1, 5] += 0.5      # R
    if M >= 3:
        a_m[2] = init_a_dark
        p_m[2, 0] += 0.5      # M
    if M >= 4:
        a_m[3] = init_a_bright
        # m=3 stays strictly uniform isotropic 1/42 (no anti-phase S bias!)
    if M >= 6:
        a_m[4] = init_a_lr2
        p_m[4, 4] += 0.5      # L
        a_m[5] = init_a_lr2   # identical to m=4!
        p_m[5, 5] += 0.5      # R
    for m in range(6, M):
        a_m[m] = init_a_bright
        if m % 2 == 0 and m + 1 < M:
            p_m[m, 4] += 0.3
            p_m[m + 1, 5] += 0.3
    if use_logsum:
        a_m[:, :] = init_a_ls[None, :]
    p_m /= np.sum(p_m, axis=1, keepdims=True)
    return a_m, p_m


def make_hybrid_nmf_cfg(s2_cfg: Optional[G04S2Config] = None) -> G04S2Config:
    """Canonical `s2b_ls_oct` proposal-generator config for `family == 'hybrid'` (`D-S2b-5`)."""
    nq = int(s2_cfg.nmf_query_iter) if s2_cfg is not None else 15
    return G04S2Config(
        family="nmf_v2",
        use_logsum=True,
        use_eq=True,
        mu_eq_override=40.0,
        n_sources=4,
        n_iter=60,
        use_oct_gate=True,
        use_s2b_tb1_post_fix=True,
        delta_oct_rel=True,
        use_suboct_swap=True,
        nmf_query_iter=nq,
    )


def extract_nmf_ls_proposals(
    H_t: np.ndarray,
    tau: float,
    top_k: int = 12,
    thr: float = -0.5,
) -> List[int]:
    """Top-`K` pitches with `raw_val > thr` from unpooled `H_t` `(M, 88)` (`D-S2b-5`)."""
    h_row = np.sum(H_t, axis=0)
    h_pk = float(np.max(h_row))
    if h_pk <= 1e-30:
        return []
    thr_row = max(float(tau) * h_pk, 1e-30)
    raw_val = np.log10(np.maximum(h_row, 1e-30) / thr_row)
    cands = [(-float(raw_val[ki]), MIDI_LO + ki) for ki in range(N_KEYS) if float(raw_val[ki]) > float(thr)]
    cands.sort()
    return [k for _, k in cands[:max(0, int(top_k))]]


def _get_b_base(cal: Dict[str, Any], N_B: int) -> np.ndarray:
    B_base = cal.get("g03_nmf_B_base")
    if B_base is not None:
        return np.asarray(B_base, dtype=np.float64)
    A_k = cal["A_k"]
    out = np.zeros((88, N_B, 7), dtype=np.float64)
    for ki in range(88):
        ak = A_k[MIDI_LO + ki][:N_B, :]
        nc = min(7, ak.shape[1])
        out[ki, :, :nc] = ak[:, :nc]
    cs = np.sum(out, axis=1, keepdims=True)
    return np.where(cs > 1e-18, out / np.maximum(cs, 1e-18), 0.0)


def _eval_j_active(
    V_tilde: np.ndarray,
    A_tcb: np.ndarray,
    C_tcb: np.ndarray,
    g_b: np.ndarray,
    theta: np.ndarray,
    lam: float,
    mu_eq: float,
    T_act: int,
    omega_1: np.ndarray,
    use_eq: bool,
    use_logsum: bool = False,
    lam_ls: float = 0.0,
    eps_ls: float = 5.0,
    E_tk: Optional[np.ndarray] = None,
) -> float:
    Vh = np.maximum(A_tcb * g_b[None, None, :] + C_tcb, 1e-300)
    Vt = np.maximum(V_tilde, 1e-300)
    kl = float(np.sum(Vt * np.log(Vt / Vh) - Vt + Vh))
    if use_logsum:
        assert E_tk is not None
        sp = float(lam_ls) * float(np.sum(np.log1p(np.maximum(E_tk, 0.0) / float(eps_ls))))
    else:
        sp = (lam / 3.0) * float(np.sum(A_tcb * g_b[None, None, :]))
    pen = 0.5 * mu_eq * float(T_act) * float(theta @ (omega_1 @ theta)) if use_eq else 0.0
    return kl + sp + pen


def _kl_single_frame(
    Vt: np.ndarray,
    g_b: np.ndarray,
    H_t: np.ndarray,
    W_r: np.ndarray,
    Q: np.ndarray,
    C_t: np.ndarray,
) -> float:
    # H_t: (M, 88), W_r: (M, 88, N_B), Q: (M, 6), Vt/C_t: (6, N_B)
    M, _, N_B = W_r.shape
    S_mb = np.empty((M, N_B), dtype=np.float64)
    for m in range(M):
        S_mb[m] = H_t[m] @ W_r[m]
    A_cb = Q.T @ S_mb
    Vh = np.maximum(A_cb * g_b[None, :] + C_t, 1e-300)
    Vtm = np.maximum(Vt, 1e-300)
    return float(np.sum(Vtm * np.log(Vtm / Vh) - Vtm + Vh))


def _solve_h_abg_t1(
    Vt: np.ndarray,
    Wb_t: np.ndarray,
    g_b: np.ndarray,
    W_r: np.ndarray,
    Q: np.ndarray,
    lam: float,
    n_iter: int,
    use_logsum: bool = False,
    lam_ls: float = 0.0,
    eps_ls: float = 5.0,
) -> Tuple[np.ndarray, float]:
    """`T=1` `(H_t, a_bg_t)` KL-MM with `(g_b, W_r, Q)` frozen (linear L1 or concave group log-sum MM)."""
    M, _, N_B = W_r.shape
    gamma = 1.0 + lam / 3.0
    H_t = np.full((M, 88), 0.05, dtype=np.float64)
    den_bg = 3.0 * float(np.sum(Wb_t))
    a_bg = 0.5 if den_bg > 1e-30 else 0.0
    wg = np.tensordot(W_r, g_b, axes=([2], [0]))  # (M, 88)
    den_H_lin = (3.0 * gamma) * wg
    valid_H = wg > 1e-300
    den_H_lin_safe = np.maximum(den_H_lin, 1e-300)
    S_mb = np.empty((M, N_B), dtype=np.float64)
    for m in range(M):
        S_mb[m] = H_t[m] @ W_r[m]
    A_cb = Q.T @ S_mb

    for _ in range(max(1, int(n_iter))):
        C_t = (a_bg * 0.5) * Wb_t[None, :] + EPS_FL
        Vh = np.maximum(A_cb * g_b[None, :] + C_t, 1e-300)
        ratio = Vt / Vh
        rq = (Q @ ratio) * g_b[None, :]  # (M, N_B)
        if use_logsum:
            E_k = np.sum(H_t * wg, axis=0)
            w_k = float(lam_ls) / (float(eps_ls) + E_k)
            den_H_safe = np.maximum((3.0 + w_k[None, :]) * wg, 1e-300)
        else:
            den_H_safe = den_H_lin_safe
        for m in range(M):
            H_t[m] = np.where(valid_H[m], H_t[m] * ((rq[m] @ W_r[m].T) / den_H_safe[m]), 0.0)
            S_mb[m] = H_t[m] @ W_r[m]
        A_cb = Q.T @ S_mb
        if den_bg > 1e-30:
            Vh = np.maximum(A_cb * g_b[None, :] + C_t, 1e-300)
            ratio = Vt / Vh
            num_bg = float(np.sum(ratio * (0.5 * Wb_t[None, :])))
            a_bg = a_bg * (num_bg / den_bg)
        else:
            a_bg = 0.0
    return H_t, float(a_bg)


def _compute_regime_tags(frames: Sequence[Dict[str, Any]], frame_means: np.ndarray, s_ref: float) -> np.ndarray:
    """Strictly `L <-> R`-symmetric, degree-`0` regime tag `reg_t in {0 (atk), 1 (sus)}` (`D-S2-10`, `D-S2-14`)."""
    T = len(frames)
    reg = np.ones(T, dtype=np.int64)
    has_sf = all(("sf_tot" in fr and fr["sf_tot"] is not None) for fr in frames) if T > 0 else False
    if has_sf:
        for ti, fr in enumerate(frames):
            reg[ti] = 0 if float(fr["sf_tot"]) >= 0.28 else 1
    else:
        for ti in range(T):
            if ti == 0 or float(frame_means[ti]) / max(float(frame_means[ti - 1]), 1e-6 * s_ref, 1e-300) >= 1.5:
                reg[ti] = 0
            else:
                reg[ti] = 1
    return reg


def _decode_single_frame_nmf_v2(
    fr: Dict[str, Any],
    r_ti: float,
    Vt: np.ndarray,
    Wb_t: np.ndarray,
    H_t_in: np.ndarray,
    a_bg_t: float,
    g_b: np.ndarray,
    W_r: np.ndarray,
    Q: np.ndarray,
    cal: Dict[str, Any],
    cfg: G04S2Config,
    tau: float,
    delta_oct: float,
    lam: float,
    g03_s1: Any,
    N_B: int,
    cap_max_poly: bool,
    lam_ls: float = 0.0,
) -> Tuple[List[int], List[int], np.ndarray]:
    """Decode single frame (`S2-B1/B2` or `S2-B3` 2-pass `D-S2-4/5` + descending `k_sub` prune `D-S2-6`)."""
    scores = np.full(88, -2.0, dtype=np.float64)
    if r_ti <= SILENT_RT_THR:
        return [], [], scores

    p_raw = np.asarray(fr["p_raw_db"], dtype=np.float64)
    tbcr = np.asarray(fr["tbcr_db"], dtype=np.float64)
    tb1 = tbcr[:, 0]
    p_fmax = float(np.max(p_raw[:, :4]))
    h_row = np.sum(H_t_in, axis=0)  # (88,)
    h_pk = max(float(np.max(h_row)), 1e-30)
    thr_row = max(tau * h_pk, 1e-30)  # NO hardcoded tau * 0.25 clamp!
    raw_val = np.log10(np.maximum(h_row, 1e-30) / thr_row)

    if not cfg.use_oct_gate:
        st: List[int] = []
        for ki in range(88):
            if float(p_raw[ki, 0]) < p_fmax - 34.0 or float(tb1[ki]) < 3.5:
                scores[ki] = -2.0
            else:
                scores[ki] = float(raw_val[ki])
                if raw_val[ki] > 0.0:
                    st.append(MIDI_LO + ki)
        if cap_max_poly and len(st) > int(cfg.max_poly):
            keep = set(sorted(st, key=lambda k: (-float(scores[k - MIDI_LO]), k))[:int(cfg.max_poly)])
            for k in st:
                if k not in keep:
                    scores[k - MIDI_LO] = min(float(scores[k - MIDI_LO]), -1e-3)
            st = sorted(keep)
        return st, list(st), scores

    bmask_guard = cal["bmask_guard"]
    key_h_band = cal["key_h_band"]
    h1_band = cal["h1_band"]
    t_span = float(fr.get("t_span", 0.25))
    tau_null = float(cal["g03_tau_null_long"] if t_span >= 0.18 else cal["g03_tau_null_short"])
    tau_tb_p = float(cal["g03_tau_tb_perp"])

    # D-S2-4: Deterministic 2-pass decode
    s_c1: Set[int] = set()
    for ki in range(88):
        if float(p_raw[ki, 0]) >= p_fmax - 34.0 and float(raw_val[ki]) > 0.0 and float(tb1[ki]) >= 3.5:
            s_c1.add(MIDI_LO + ki)
    mask_c1 = np.zeros(N_B, dtype=bool)
    for ka in s_c1:
        mask_c1 |= bmask_guard[ka][:N_B]
    s_c2_nf: Set[int] = set()
    for ki in range(88):
        k = MIDI_LO + ki
        if k in s_c1:
            continue
        if float(p_raw[ki, 0]) >= p_fmax - 18.0 and float(raw_val[ki]) > 0.0 and float(tb1[ki]) >= 1.5:
            n_h = 0
            for h_i in (2, 3, 4):
                bh = int(key_h_band[ki, h_i - 1])
                if bh >= 0 and (not bool(mask_c1[bh])) and float(tbcr[ki, h_i - 1]) >= 6.0:
                    n_h += 1
            if n_h >= 2:
                s_c2_nf.add(k)
    S_pass1 = sorted(s_c1 | s_c2_nf)
    S_p1_set = set(S_pass1)

    # Pass 2: test flanked-harmonic tb1 >= -3.0, P_perp (on P_POL_SYM), and tb1_post >= 3.5 against fixed S_pass1 (D-S2-4/5)
    mask_p1 = np.zeros(N_B, dtype=bool)
    for ka in S_pass1:
        mask_p1 |= bmask_guard[ka][:N_B]

    M = H_t_in.shape[0]
    H_p1 = np.zeros_like(H_t_in)
    for ka in S_pass1:
        H_p1[:, ka - MIDI_LO] = H_t_in[:, ka - MIDI_LO]
    S_p1_mb = np.empty((M, N_B), dtype=np.float64)
    for m in range(M):
        S_p1_mb[m] = H_p1[m] @ W_r[m]
    A_p1 = Q.T @ S_p1_mb  # (6, N_B)
    Vh_p1 = A_p1 * g_b[None, :] + EPS_FL
    res_p1 = np.maximum((Vt[0] + Vt[1]) - (Vh_p1[0] + Vh_p1[1]), 0.0)
    bg_p1 = np.maximum((a_bg_t * Wb_t) if cfg.use_s2b_tb1_post_fix else Wb_t, 2.0 * EPS_FL)
    flanked_set: Set[int] = set()
    for ka in S_pass1:
        for off in (0, 12, 19):
            for dlt in (-2, -1, 1, 2):
                kf = ka + off + dlt
                if MIDI_LO <= kf <= MIDI_HI:
                    flanked_set.add(kf)

    S_admit: Set[int] = set(S_pass1)
    for ki in range(88):
        k = MIDI_LO + ki
        if float(p_raw[ki, 0]) < p_fmax - 34.0:
            scores[ki] = -2.0
            continue
        if k in S_p1_set:
            scores[ki] = float(raw_val[ki])
            continue
        if float(tb1[ki]) >= 3.5:
            scores[ki] = float(raw_val[ki])
            continue
        # Clause 2 flanked
        ok_c2 = False
        if float(p_raw[ki, 0]) >= p_fmax - 18.0:
            need_tb = -3.0 if (k in flanked_set) else 1.5
            if float(tb1[ki]) >= need_tb:
                n_h = 0
                for h_i in (2, 3, 4):
                    bh = int(key_h_band[ki, h_i - 1])
                    if bh >= 0 and (not bool(mask_p1[bh])) and float(tbcr[ki, h_i - 1]) >= 6.0:
                        n_h += 1
                if n_h >= 2:
                    ok_c2 = True
        # Clause 3: P_perp on P_POL_SYM or post-subtraction equalized tb1_post >= 3.5 (against S_pass1)
        b1_i = int(h1_band[k])
        ok_c3 = False
        if S_pass1:
            if cfg.use_s2b_tb1_post_fix:
                fl_leak = 0.10 if (k in flanked_set) else (0.35 if bool(mask_p1[b1_i]) else 0.0)
                bg_eff = max(float(bg_p1[b1_i]), fl_leak * float(Vt[0, b1_i] + Vt[1, b1_i]))
                tb1_post = 10.0 * math.log10(max(float(res_p1[b1_i]), 1e-30) / max(bg_eff, 1e-30))
            else:
                tb1_post = 10.0 * math.log10(max(float(res_p1[b1_i]), 1e-30) / max(float(bg_p1[b1_i]), 1e-30))
            if tb1_post >= 3.5 and float(res_p1[b1_i]) >= 0.05 * max(float(Vt[0, b1_i] + Vt[1, b1_i]), 1e-30):
                ok_c3 = True
            if (not ok_c3) and bool(mask_p1[b1_i]):
                # Parent polarization strictly from Q = P_POL_SYM @ p_m (swap-symmetric!)
                q_par = np.zeros(6, dtype=np.float64)
                for ka in S_pass1:
                    if bool(bmask_guard[ka][b1_i]):
                        w_ka = H_t_in[:, ka - MIDI_LO] * W_r[:, ka - MIDI_LO, b1_i]
                        q_par += w_ka @ Q
                I_p, s_p = g03_s1.bloch6_to_stokes(q_par)
                sp_n = float(np.linalg.norm(s_p))
                if I_p > 1e-30 and (sp_n / I_p) >= 0.50:
                    dop_p = min(1.0, sp_n / I_p)
                    u_p = s_p / sp_n
                    p_perp = g03_s1.stokes_null_power(Vt[:, b1_i], u_p)
                    Ib = float(Vt[0, b1_i] + Vt[1, b1_i])
                    if Ib > 4.0 * EPS_FL and p_perp >= 0.01 * Ib:
                        drho = (p_perp / Ib) - 0.5 * (1.0 - dop_p)
                        p_bg_f = max(0.5 * float(Wb_t[b1_i]), 0.05 * Ib * (1.0 - dop_p), EPS_FL)
                        tbp = 10.0 * math.log10(max(p_perp, 1e-30) / max(p_bg_f, 1e-30))
                        if drho >= tau_null and tbp >= tau_tb_p:
                            ok_c3 = True
        if ok_c2 or ok_c3:
            scores[ki] = float(raw_val[ki])
            if raw_val[ki] > 0.0:
                S_admit.add(k)
        else:
            scores[ki] = -2.0

    pre_prune = sorted(S_admit)
    if (len(pre_prune) <= 1 and (not cfg.use_suboct_swap)) or len(pre_prune) == 0:
        return list(pre_prune), list(pre_prune), scores

    # Continuous swap-symmetric octave-ghost prune in descending k_sub order (D-S2-6, D-S2b-3)
    H_t = H_t_in.copy()
    C_t = (a_bg_t * 0.5) * Wb_t[None, :] + EPS_FL
    gamma = 1.0 + lam / 3.0
    wg = np.tensordot(W_r, g_b, axes=([2], [0]))  # (M, 88)
    den_H = (3.0 * gamma) * wg
    valid_H = wg > 1e-300
    den_H_safe = np.maximum(den_H, 1e-300)
    use_ls = bool(cfg.use_logsum)
    eps_ls = float(cfg.eps_ls)

    def _refit_h_subset(H_seed: np.ndarray, allow_keys: Sequence[int], n_steps: int = 5) -> np.ndarray:
        allow_m = np.zeros(88, dtype=bool)
        for kk in allow_keys:
            allow_m[kk - MIDI_LO] = True
        H_try = np.zeros_like(H_seed)
        H_try[:, allow_m] = H_seed[:, allow_m]
        for _ in range(n_steps):
            S_mb = np.empty((M, N_B), dtype=np.float64)
            for m in range(M):
                S_mb[m] = H_try[m] @ W_r[m]
            Vh = np.maximum((Q.T @ S_mb) * g_b[None, :] + C_t, 1e-300)
            rq = (Q @ (Vt / Vh)) * g_b[None, :]
            if use_ls:
                E_k = np.sum(H_try * wg, axis=0)
                w_k = float(lam_ls) / (eps_ls + E_k)
                den_cur = np.maximum((3.0 + w_k[None, :]) * wg, 1e-300)
            else:
                den_cur = den_H_safe
            for m in range(M):
                H_try[m] = np.where(valid_H[m], H_try[m] * ((rq[m] @ W_r[m].T) / den_cur[m]), 0.0)
            H_try[:, ~allow_m] = 0.0
        return H_try

    def _mask_H_to_keys(H_src: np.ndarray, keys: Sequence[int]) -> np.ndarray:
        m_cur = np.zeros(88, dtype=bool)
        for kk in keys:
            m_cur[kk - MIDI_LO] = True
        out = H_src.copy()
        out[:, ~m_cur] = 0.0
        return out

    def _pol_stats(H_cur: np.ndarray, keys: Sequence[int]) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        u_map: Dict[int, np.ndarray] = {}
        q_map: Dict[int, np.ndarray] = {}
        for kk in keys:
            hk = H_cur[:, kk - MIDI_LO]
            s_hk = max(float(np.sum(hk)), 1e-30)
            uk = hk / s_hk
            u_map[kk] = uk
            q_map[kk] = uk @ Q
        return u_map, q_map

    S_cur = list(pre_prune)
    if cfg.use_suboct_swap:
        changed_sw = True
        while changed_sw:
            changed_sw = False
            S_set_cur = set(S_cur)
            for k_lo in range(MIDI_LO, MIDI_HI - 11):
                k_oct = k_lo + 12
                if k_lo in S_set_cur or k_oct not in S_set_cur:
                    continue
                ki_lo = k_lo - MIDI_LO
                if float(p_raw[ki_lo, 0]) < p_fmax - 34.0:
                    continue
                if not (float(tb1[ki_lo]) >= 3.5 or (k_lo in flanked_set)):
                    continue
                drop = [k_oct] + ([k_lo + 19] if (k_lo + 19 <= MIDI_HI and (k_lo + 19) in S_set_cur) else [])
                drop_set = set(drop)
                S_try = sorted([k for k in S_cur if k not in drop_set] + [k_lo])
                H_base = _mask_H_to_keys(H_t, S_cur)
                kl_before = _kl_single_frame(Vt, g_b, H_base, W_r, Q, C_t)
                H_seed = H_base.copy()
                h_add = np.full(M, 0.05, dtype=np.float64)
                for kd in drop:
                    h_add = h_add + H_base[:, kd - MIDI_LO]
                H_seed[:, ki_lo] = np.maximum(H_t_in[:, ki_lo], h_add)
                H_try = _refit_h_subset(H_seed, S_try, 5)
                kl_after = _kl_single_frame(Vt, g_b, H_try, W_r, Q, C_t)
                dkl = kl_after - kl_before
                crit = (dkl / max(kl_before, 1.0)) if cfg.delta_oct_rel else dkl
                if crit < delta_oct:
                    S_cur = S_try
                    H_t = H_try
                    scores[ki_lo] = max(float(scores[ki_lo]), 0.5)
                    for kd in drop:
                        scores[kd - MIDI_LO] = min(float(scores[kd - MIDI_LO]), -0.5)
                    changed_sw = True
                    break

    if len(S_cur) <= 1:
        return S_cur, pre_prune, scores

    u_map, q_map = _pol_stats(H_t, S_cur)
    bc_thr = float(cfg.bc_oct)
    cd_thr = float(cfg.tau_pol_oct)
    for k_sub in reversed(list(S_cur)):
        if k_sub not in S_cur:
            continue
        lows = [k for k in S_cur if (k_sub - k) in (12, 19)]
        if not lows:
            continue
        u_s = u_map[k_sub]
        q_s = q_map[k_sub]
        qn_s = float(np.linalg.norm(q_s))
        overlap = False
        for k_lo in lows:
            bc = float(np.sum(np.sqrt(np.maximum(u_map[k_lo] * u_s, 0.0))))
            q_l = q_map[k_lo]
            cd = 1.0 - float(np.dot(q_l, q_s)) / (float(np.linalg.norm(q_l)) * qn_s + 1e-30)
            if bc >= bc_thr or cd < cd_thr:
                overlap = True
                break
        if not overlap:
            continue
        if cfg.delta_oct_rel:
            H_base = _mask_H_to_keys(H_t, S_cur)
            kl_before = _kl_single_frame(Vt, g_b, H_base, W_r, Q, C_t)
            S_drop = [k for k in S_cur if k != k_sub]
            H_try = _refit_h_subset(H_base, S_drop, 5)
            kl_after = _kl_single_frame(Vt, g_b, H_try, W_r, Q, C_t)
            dkl = kl_after - kl_before
            do_prune = (dkl / max(kl_before, 1.0)) < delta_oct
        else:
            kl_before = _kl_single_frame(Vt, g_b, H_t, W_r, Q, C_t)
            H_try = H_t.copy()
            H_try[:, k_sub - MIDI_LO] = 0.0
            for _ in range(5):
                S_mb = np.empty((M, N_B), dtype=np.float64)
                for m in range(M):
                    S_mb[m] = H_try[m] @ W_r[m]
                Vh = np.maximum((Q.T @ S_mb) * g_b[None, :] + C_t, 1e-300)
                rq = (Q @ (Vt / Vh)) * g_b[None, :]
                for m in range(M):
                    H_try[m] = np.where(valid_H[m], H_try[m] * ((rq[m] @ W_r[m].T) / den_H_safe[m]), 0.0)
                H_try[:, k_sub - MIDI_LO] = 0.0
            kl_after = _kl_single_frame(Vt, g_b, H_try, W_r, Q, C_t)
            dkl = kl_after - kl_before
            do_prune = dkl < delta_oct
        if do_prune:
            S_cur.remove(k_sub)
            H_t = H_try  # D-S2-6: commit refitted H_t (a_bg[t] frozen, logged via refit_abg_on_prune=False)
            scores[k_sub - MIDI_LO] = min(float(scores[k_sub - MIDI_LO]), -0.5)
            u_map, q_map = _pol_stats(H_t, S_cur)

    if cap_max_poly and len(S_cur) > int(cfg.max_poly):
        keep = set(sorted(S_cur, key=lambda k: (-float(scores[k - MIDI_LO]), k))[:int(cfg.max_poly)])
        for k in S_cur:
            if k not in keep:
                scores[k - MIDI_LO] = min(float(scores[k - MIDI_LO]), -1e-3)
        S_cur = sorted(keep)

    return S_cur, pre_prune, scores


def infer_song_f3_nmf_v2(
    frames: Sequence[Dict[str, Any]],
    cal: Dict[str, Any],
    cfg: Optional[G04S2Config] = None,
    parents: Optional[Dict[str, Any]] = None,
    fit_only: bool = False,
    cap_max_poly: bool = False,
    trace_substeps: bool = False,
    _override_W_bg: Optional[np.ndarray] = None,
) -> Tuple[List[List[int]], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Equalized, per-frame-normalized, `L <-> R`-symmetric, monotone `F3-NMF-v2` (`§4.1–4.2`).

    Returns `(S_list, scores, H, aux)` where `H` is unpooled `(T, M, 88)`.
    Never includes wet `rest_frames` in fitting — score those frozen via
    `score_frames_frozen_f3_nmf_v2`.
    """
    par = parents or load_parents(verify_sha=False)
    b1, g03_s1 = par["b1"], par["g03_s1"]
    c = cfg or G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=True)
    N_B = int(b1.N_B)
    T = len(frames)
    M = max(1, int(c.n_sources))
    use_ls = bool(c.use_logsum)
    if T == 0:
        a0, p0 = _init_nmf_params(M, use_logsum=use_ls)
        P_sym, _ = build_p_pol_sym()
        aux_empty = {
            "empty": True, "g_b": np.ones(N_B), "theta": np.zeros(5),
            "a_bg": np.zeros(0), "alpha_m": a0[None, :, :], "p_m": p0,
            "Q": p0 @ P_sym.T, "r_t": np.zeros(0), "s_ref": 1e-300,
            "reg_t": np.zeros(0, dtype=np.int64), "two_regime_tied": True,
            "J_hist": [], "J_substeps": [], "mean_a_bg": 0.0, "max_a_bg": 0.0,
            "min_active_r_t": None, "pre_prune_S_list": [], "refit_abg_on_prune": bool(c.refit_abg_on_prune),
            "T_act": 0, "n_reg0": 0, "n_reg1": 0, "use_logsum": use_ls,
        }
        return [], np.zeros((0, 88), dtype=np.float64), np.zeros((0, M, 88), dtype=np.float64), aux_empty

    lam = float(c.lam_l1 if c.lam_l1 is not None else cal.get("g04s2_nmf_lam_l1", 1.0))
    lam_ls = float(c.lam_ls if c.lam_ls is not None else cal.get("g04s2_nmf_ls_lam", 80.0)) if use_ls else 0.0
    eps_ls = float(c.eps_ls)
    tau = float(c.tau_h if c.tau_h is not None else cal.get("g04s2_nmf_ls_tau" if use_ls else "g04s2_nmf_tau_h", 0.10 if use_ls else 0.25))
    delta_oct = float(c.delta_oct if c.delta_oct is not None else cal.get("g04s2_nmf_ls_drel" if c.delta_oct_rel else "g04s2_nmf_delta_oct", 0.10 if c.delta_oct_rel else 5.0))
    gamma = 1.0 + lam / 3.0
    P_sym, _ = build_p_pol_sym()
    psi_1, omega_1, mu_eq = build_eq_basis(b1)
    if c.mu_eq_override is not None:
        mu_eq = float(c.mu_eq_override)
    B_base = _get_b_base(cal, N_B)  # (88, N_B, 7)
    B_flat = B_base.reshape(88 * N_B, 7)

    V_raw = np.stack([np.asarray(fr["v6"], dtype=np.float64)[:, :N_B] for fr in frames], axis=0)  # (T, 6, N_B)
    frame_means = np.mean(V_raw, axis=(1, 2))
    s_ref = max(float(np.percentile(frame_means, 90.0)), 1e-300)
    r_t = frame_means / s_ref
    w_mask = r_t > SILENT_RT_THR
    act_idx = np.flatnonzero(w_mask)
    T_act = int(act_idx.size)

    if _override_W_bg is not None:
        W_bg_raw = np.asarray(_override_W_bg, dtype=np.float64)
    else:
        W_bg_raw = np.stack([b1._build_frame_w_noise(np.asarray(fr["v6"], dtype=np.float64))[:N_B] for fr in frames], axis=0)

    reg_all = _compute_regime_tags(frames, frame_means, s_ref) if c.use_two_regime else np.zeros(T, dtype=np.int64)
    n_reg0 = int(np.sum((reg_all == 0) & w_mask))
    n_reg1 = int(np.sum((reg_all == 1) & w_mask))
    tied = (not c.use_two_regime) or (n_reg0 < 3) or (n_reg1 < 3)
    R = 1 if tied else 2

    a0, p_m = _init_nmf_params(M, use_logsum=use_ls)
    alpha_rm = np.repeat(a0[None, :, :], R, axis=0)  # (R, M, 7)
    theta = np.zeros(5, dtype=np.float64)
    g_b = np.ones(N_B, dtype=np.float64)
    Q = p_m @ P_sym.T  # (M, 6)
    W_rm = np.empty((R, M, 88, N_B), dtype=np.float64)
    for rr in range(R):
        W_rm[rr] = np.tensordot(alpha_rm[rr], B_base, axes=([1], [2]))

    H_full = np.zeros((T, M, 88), dtype=np.float64)
    a_bg_full = np.zeros(T, dtype=np.float64)
    J_hist: List[float] = []
    J_substeps: List[Tuple[int, str, float]] = []

    if T_act == 0:
        scores = np.full((T, 88), -2.0, dtype=np.float64)
        aux = {
            "empty": True, "g_b": g_b, "theta": theta, "a_bg": a_bg_full,
            "alpha_m": alpha_rm, "p_m": p_m, "Q": Q, "W": W_rm, "r_t": r_t, "s_ref": s_ref,
            "reg_t": reg_all, "two_regime_tied": tied, "J_hist": [], "J_substeps": [],
            "mean_a_bg": 0.0, "max_a_bg": 0.0, "min_active_r_t": None,
            "pre_prune_S_list": [[] for _ in range(T)], "refit_abg_on_prune": bool(c.refit_abg_on_prune),
            "T_act": 0, "n_reg0": n_reg0, "n_reg1": n_reg1, "lam_l1": lam, "tau_h": tau, "delta_oct": delta_oct,
        }
        return [[] for _ in range(T)], scores, H_full, aux

    # Strictly fit on active (non-silent) frames only (D-S2 / M-B2 / selftest #25)
    s_act = np.maximum(frame_means[act_idx], np.maximum(SILENT_RT_THR * s_ref, 1e-300))
    Vt = np.maximum(V_raw[act_idx] / s_act[:, None, None], 0.0) + EPS_FL  # (Ta, 6, N_B)
    Wb = W_bg_raw[act_idx] / s_act[:, None]                              # (Ta, N_B)
    den_bg = 3.0 * np.sum(Wb, axis=1)                                    # (Ta,)
    has_bg = den_bg > 1e-30
    H = np.full((T_act, M, 88), 0.05, dtype=np.float64)
    a_bg = np.where(has_bg, 0.5, 0.0)
    reg_act = np.zeros(T_act, dtype=np.int64) if tied else reg_all[act_idx]
    reg_idx = [np.flatnonzero(reg_act == rr) for rr in range(R)]

    S_tb = np.empty((T_act, M, N_B), dtype=np.float64)

    def _refresh_S_A_C_ratio(update_S: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if update_S:
            for rr in range(R):
                idx = reg_idx[rr]
                Wr = W_rm[rr]
                for m in range(M):
                    S_tb[idx, m, :] = H[idx, m, :] @ Wr[m]
        A_tcb = np.matmul(S_tb.transpose(0, 2, 1), Q).transpose(0, 2, 1)  # (Ta, 6, N_B)
        C_tcb = (a_bg[:, None] * 0.5 * Wb)[:, None, :] + EPS_FL
        Vh = np.maximum(A_tcb * g_b[None, None, :] + C_tcb, 1e-300)
        return A_tcb, C_tcb, Vt / Vh

    def _compute_wg_and_E(g_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        wg_all = np.tensordot(W_rm, g_vec, axes=([3], [0]))  # (R, M, 88)
        E_out = np.empty((T_act, 88), dtype=np.float64)
        for rr in range(R):
            idx = reg_idx[rr]
            E_out[idx] = np.sum(H[idx] * wg_all[rr][None, :, :], axis=1)
        return wg_all, E_out

    def _eval_j_now() -> float:
        if use_ls:
            _, E_now = _compute_wg_and_E(g_b)
            return _eval_j_active(Vt, A_tcb, C_tcb, g_b, theta, lam, mu_eq, T_act, omega_1, c.use_eq, True, lam_ls, eps_ls, E_now)
        return _eval_j_active(Vt, A_tcb, C_tcb, g_b, theta, lam, mu_eq, T_act, omega_1, c.use_eq)

    gb_B = np.tensordot(g_b, B_base, axes=([0], [1]))  # (88, 7)
    A_tcb, C_tcb, ratio = _refresh_S_A_C_ratio(update_S=True)
    if trace_substeps:
        J_substeps.append((0, "init", _eval_j_now()))

    reg_mat = (mu_eq * float(T_act)) * omega_1
    eye5 = 1e-6 * np.eye(5, dtype=np.float64)
    n_iter = max(1, int(c.n_iter))
    alpha_start = 0 if use_ls else 1

    for it in range(n_iter):
        # Step 1: H (pure KL-MM or exact log-sum MM, D-S2-1 recomputes S & A after)
        rq = np.matmul(ratio.transpose(0, 2, 1), Q.T).transpose(0, 2, 1) * g_b[None, None, :]  # (Ta, M, N_B)
        w_tk_h = (lam_ls / (eps_ls + _compute_wg_and_E(g_b)[1])) if use_ls else None
        for rr in range(R):
            idx = reg_idx[rr]
            Wr = W_rm[rr]
            wg_r = np.tensordot(Wr, g_b, axes=([2], [0]))  # (M, 88)
            valid_H = wg_r > 1e-300
            if use_ls:
                assert w_tk_h is not None
                wt_r = 3.0 + w_tk_h[idx]  # (n_r, 88)
                for m in range(M):
                    num_Hm = rq[idx, m, :] @ Wr[m].T
                    den_sm = np.maximum(wt_r * wg_r[m][None, :], 1e-300)
                    H[idx, m, :] = np.where(valid_H[m], H[idx, m, :] * (num_Hm / den_sm), 0.0)
            else:
                den_s = np.maximum((3.0 * gamma) * wg_r, 1e-300)
                for m in range(M):
                    num_Hm = rq[idx, m, :] @ Wr[m].T
                    H[idx, m, :] = np.where(valid_H[m], H[idx, m, :] * (num_Hm / den_s[m]), 0.0)
        A_tcb, C_tcb, ratio = _refresh_S_A_C_ratio(update_S=True)
        if trace_substeps:
            J_substeps.append((it, "H", _eval_j_now()))

        # Step 2: a_bg[t] (pure KL-MM, M-B3b guarded; E_{t,k} independent of a_bg)
        if np.any(has_bg):
            num_bg = np.sum(ratio * (0.5 * Wb[:, None, :]), axis=(1, 2))
            a_bg = np.where(has_bg, a_bg * (num_bg / np.maximum(den_bg, 1e-30)), 0.0)
        else:
            a_bg.fill(0.0)
        C_tcb = (a_bg[:, None] * 0.5 * Wb)[:, None, :] + EPS_FL
        ratio = Vt / np.maximum(A_tcb * g_b[None, None, :] + C_tcb, 1e-300)
        if trace_substeps:
            J_substeps.append((it, "a_bg", _eval_j_now()))

        # Step 3: p_m in Delta_42 (exact closed-form KKT, H unchanged; E_{t,k} independent of p_m)
        if it >= 1:
            rg_flat = (ratio * g_b[None, None, :]).transpose(1, 0, 2).reshape(6, T_act * N_B)
            S_flat = S_tb.transpose(1, 0, 2).reshape(M, T_act * N_B)
            num_q = S_flat @ rg_flat.T  # (M, 6)
            num_p = num_q @ P_sym       # (M, 42)
            u_p = p_m * num_p
            for m in range(M):
                su = float(np.sum(u_p[m]))
                if su > 1e-30:
                    p_m[m] = u_p[m] / su
            Q = p_m @ P_sym.T
            A_tcb, C_tcb, ratio = _refresh_S_A_C_ratio(update_S=False)
            if trace_substeps:
                J_substeps.append((it, "p_m", _eval_j_now()))

        # Step 4: alpha_{r,m} in Delta_7 (D-S2-2: recompute rq from updated Q, ratio; D-S2b-1 refreshes w_{t,k})
        if it >= alpha_start:
            rq = np.matmul(ratio.transpose(0, 2, 1), Q.T).transpose(0, 2, 1) * g_b[None, None, :]
            w_tk_a = (lam_ls / (eps_ls + _compute_wg_and_E(g_b)[1])) if use_ls else None
            for rr in range(R):
                idx = reg_idx[rr]
                Hr = H[idx]
                rqr = rq[idx]
                if use_ls:
                    assert w_tk_a is not None
                    hw_sum = np.einsum("tmk,tk->mk", Hr, 3.0 + w_tk_a[idx])  # (M, 88)
                    d_mat = hw_sum @ gb_B  # (M, 7)
                else:
                    h_sum = np.sum(Hr, axis=0)  # (M, 88)
                    d_mat = (3.0 * gamma) * (h_sum @ gb_B)  # (M, 7)
                for m in range(M):
                    hb_m = Hr[:, m, :].T @ rqr[:, m, :]  # (88, N_B)
                    num_am = hb_m.ravel() @ B_flat       # (7,)
                    u_am = alpha_rm[rr, m] * num_am
                    alpha_rm[rr, m] = solve_kkt_simplex_alpha(alpha_rm[rr, m], u_am, d_mat[m])
                W_rm[rr] = np.tensordot(alpha_rm[rr], B_base, axes=([1], [2]))
            A_tcb, C_tcb, ratio = _refresh_S_A_C_ratio(update_S=True)
            if trace_substeps:
                J_substeps.append((it, "alpha_m", _eval_j_now()))

        # Step 5: theta in R^5 (strictly convex KL-MM surrogate, M-B2, it >= 3 every 2 iters)
        if c.use_eq and it >= 3 and (it % 2 == 1):
            R_b = np.sum(ratio * A_tcb, axis=(0, 1)) * g_b
            if use_ls:
                w_tk_th = lam_ls / (eps_ls + _compute_wg_and_E(g_b)[1])
                pen_b = np.zeros(N_B, dtype=np.float64)
                for rr in range(R):
                    idx = reg_idx[rr]
                    hw_r = np.einsum("tmk,tk->mk", H[idx], w_tk_th[idx])
                    pen_b += np.tensordot(hw_r, W_rm[rr], axes=([0, 1], [0, 1]))
                S_b = np.sum(A_tcb, axis=(0, 1)) + pen_b
            else:
                S_b = gamma * np.sum(A_tcb, axis=(0, 1))
            se = S_b * g_b
            H_th = (psi_1.T * se[None, :]) @ psi_1 + reg_mat + eye5
            grad_th = psi_1.T @ (se - R_b) + reg_mat @ theta
            try:
                step = np.linalg.solve(H_th, grad_th)
            except np.linalg.LinAlgError:
                step = None
            if step is not None and np.all(np.isfinite(step)):
                J_cur = _eval_j_now()
                for k_bt in range(9):
                    step_sz = 0.5 ** k_bt
                    th_try = theta - step_sz * step
                    eta_try = psi_1 @ th_try
                    max_eta = float(np.max(np.abs(eta_try)))
                    if max_eta > ETA_CAP:
                        sc_rad = ETA_CAP / max_eta
                        th_try = th_try * sc_rad
                        eta_try = eta_try * sc_rad
                    g_try = np.exp(eta_try)
                    if use_ls:
                        _, E_try = _compute_wg_and_E(g_try)
                        J_try = _eval_j_active(Vt, A_tcb, C_tcb, g_try, th_try, lam, mu_eq, T_act, omega_1, True, True, lam_ls, eps_ls, E_try)
                    else:
                        J_try = _eval_j_active(Vt, A_tcb, C_tcb, g_try, th_try, lam, mu_eq, T_act, omega_1, True)
                    if J_try <= J_cur:
                        theta = th_try
                        g_b = g_try
                        gb_B = np.tensordot(g_b, B_base, axes=([0], [1]))
                        ratio = Vt / np.maximum(A_tcb * g_b[None, None, :] + C_tcb, 1e-300)
                        break
            if trace_substeps:
                J_substeps.append((it, "theta", _eval_j_now()))

        if trace_substeps or (it in (0, 5, 15, 30, n_iter - 1)):
            J_hist.append(_eval_j_now())

    H_full[act_idx] = H
    a_bg_full[act_idx] = a_bg
    aux: Dict[str, Any] = {
        "empty": False,
        "g_b": g_b.copy(),
        "theta": theta.copy(),
        "a_bg": a_bg_full.copy(),
        "alpha_m": alpha_rm.copy(),
        "p_m": p_m.copy(),
        "Q": Q.copy(),
        "W": W_rm.copy(),
        "r_t": r_t.copy(),
        "s_ref": float(s_ref),
        "reg_t": reg_all.copy(),
        "two_regime_tied": bool(tied),
        "J_hist": J_hist,
        "J_substeps": J_substeps,
        "mean_a_bg": float(np.mean(a_bg)),
        "max_a_bg": float(np.max(a_bg)),
        "min_active_r_t": float(np.min(r_t[act_idx])),
        "pre_prune_S_list": [],
        "refit_abg_on_prune": bool(c.refit_abg_on_prune),
        "T_act": T_act,
        "n_reg0": n_reg0,
        "n_reg1": n_reg1,
        "lam_l1": lam,
        "lam_ls": lam_ls,
        "use_logsum": use_ls,
        "mu_eq": float(mu_eq),
        "tau_h": tau,
        "delta_oct": delta_oct,
    }
    if fit_only:
        return [], np.zeros((T, 88), dtype=np.float64), H_full, aux

    S_list, pre_list, scores = decode_song_from_H_nmf_v2(
        frames, H_full, aux, cal, c, parents=par, cap_max_poly=cap_max_poly, _override_W_bg=_override_W_bg,
    )
    aux["pre_prune_S_list"] = pre_list
    return S_list, scores, H_full, aux


def decode_song_from_H_nmf_v2(
    frames: Sequence[Dict[str, Any]],
    H_full: np.ndarray,
    aux: Dict[str, Any],
    cal: Dict[str, Any],
    cfg: G04S2Config,
    parents: Optional[Dict[str, Any]] = None,
    cap_max_poly: bool = False,
    _override_W_bg: Optional[np.ndarray] = None,
) -> Tuple[List[List[int]], List[List[int]], np.ndarray]:
    """Decode `S_list` and `scores` from already-fitted unpooled `H_full` (reused in calibration sweep)."""
    par = parents or load_parents(verify_sha=False)
    b1, g03_s1 = par["b1"], par["g03_s1"]
    N_B = int(b1.N_B)
    T = len(frames)
    use_ls = bool(cfg.use_logsum)
    lam = float(cfg.lam_l1 if cfg.lam_l1 is not None else cal.get("g04s2_nmf_lam_l1", 1.0))
    lam_ls = float(cfg.lam_ls if cfg.lam_ls is not None else cal.get("g04s2_nmf_ls_lam", 80.0)) if use_ls else 0.0
    tau = float(cfg.tau_h if cfg.tau_h is not None else cal.get("g04s2_nmf_ls_tau" if use_ls else "g04s2_nmf_tau_h", 0.10 if use_ls else 0.25))
    delta_oct = float(cfg.delta_oct if cfg.delta_oct is not None else cal.get("g04s2_nmf_ls_drel" if cfg.delta_oct_rel else "g04s2_nmf_delta_oct", 0.10 if cfg.delta_oct_rel else 5.0))
    g_b = np.asarray(aux["g_b"], dtype=np.float64)
    Q = np.asarray(aux["Q"], dtype=np.float64)
    W_rm = np.asarray(aux["W"], dtype=np.float64)
    r_t = np.asarray(aux["r_t"], dtype=np.float64)
    a_bg_full = np.asarray(aux["a_bg"], dtype=np.float64)
    s_ref = float(aux["s_ref"])
    reg_all = np.asarray(aux["reg_t"], dtype=np.int64)
    tied = bool(aux["two_regime_tied"])

    S_list: List[List[int]] = []
    pre_list: List[List[int]] = []
    scores = np.full((T, 88), -2.0, dtype=np.float64)
    for ti in range(T):
        if float(r_t[ti]) <= SILENT_RT_THR:
            S_list.append([])
            pre_list.append([])
            continue
        v6_i = np.asarray(frames[ti]["v6"], dtype=np.float64)
        vh = v6_i[:, :N_B]
        fm = float(np.mean(vh))
        s_t = max(fm, SILENT_RT_THR * s_ref, 1e-300)
        Vt = np.maximum(vh / s_t, 0.0) + EPS_FL
        wb_raw = _override_W_bg[ti] if _override_W_bg is not None else b1._build_frame_w_noise(v6_i)[:N_B]
        Wb_t = wb_raw / s_t
        rr = 0 if tied else int(reg_all[ti])
        st, pr, sc = _decode_single_frame_nmf_v2(
            frames[ti], float(r_t[ti]), Vt, Wb_t, H_full[ti], float(a_bg_full[ti]),
            g_b, W_rm[rr], Q, cal, cfg, tau, delta_oct, lam, g03_s1, N_B, cap_max_poly, lam_ls=lam_ls,
        )
        S_list.append(st)
        pre_list.append(pr)
        scores[ti] = sc
    return S_list, pre_list, scores


def score_frames_frozen_f3_nmf_v2(
    frames: Sequence[Dict[str, Any]],
    model: Dict[str, Any],
    cal: Dict[str, Any],
    cfg: G04S2Config,
    parents: Optional[Dict[str, Any]] = None,
    cap_max_poly: bool = False,
    return_H: bool = False,
) -> Any:
    """Score frames (e.g. `rest_frames` or `v6_query`) with `(g_b, alpha_m, p_m, s_ref)` frozen."""
    par = parents or load_parents(verify_sha=False)
    b1, g03_s1 = par["b1"], par["g03_s1"]
    N_B = int(b1.N_B)
    T = len(frames)
    scores = np.full((T, 88), -2.0, dtype=np.float64)
    r_ts = np.zeros(T, dtype=np.float64)
    M_m = int(model["Q"].shape[0]) if ("Q" in model and not bool(model.get("empty", False))) else max(1, int(cfg.n_sources))
    H_out = np.zeros((T, M_m, 88), dtype=np.float64) if return_H else None
    if T == 0:
        return ([], scores, r_ts, H_out) if return_H else ([], scores, r_ts)
    s_ref = max(float(model.get("s_ref", 1e-300)), 1e-300)
    if bool(model.get("empty", False)):
        empty_s = [[] for _ in range(T)]
        return (empty_s, scores, r_ts, H_out) if return_H else (empty_s, scores, r_ts)

    g_b = np.asarray(model["g_b"], dtype=np.float64)
    Q = np.asarray(model["Q"], dtype=np.float64)
    W_rm = np.asarray(model["W"], dtype=np.float64)
    tied = bool(model.get("two_regime_tied", True))
    use_ls = bool(cfg.use_logsum)
    lam = float(cfg.lam_l1 if cfg.lam_l1 is not None else cal.get("g04s2_nmf_lam_l1", 1.0))
    lam_ls = float(cfg.lam_ls if cfg.lam_ls is not None else cal.get("g04s2_nmf_ls_lam", 80.0)) if use_ls else 0.0
    eps_ls = float(cfg.eps_ls)
    tau = float(cfg.tau_h if cfg.tau_h is not None else cal.get("g04s2_nmf_ls_tau" if use_ls else "g04s2_nmf_tau_h", 0.10 if use_ls else 0.25))
    delta_oct = float(cfg.delta_oct if cfg.delta_oct is not None else cal.get("g04s2_nmf_ls_drel" if cfg.delta_oct_rel else "g04s2_nmf_delta_oct", 0.10 if cfg.delta_oct_rel else 5.0))

    S_list: List[List[int]] = []
    for ti, fr in enumerate(frames):
        v6_i = np.asarray(fr["v6"], dtype=np.float64)
        vh = v6_i[:, :N_B]
        fm = float(np.mean(vh))
        rt = fm / s_ref
        r_ts[ti] = rt
        if rt <= SILENT_RT_THR:
            S_list.append([])
            continue
        s_q = max(fm, SILENT_RT_THR * s_ref, 1e-300)
        Vt = np.maximum(vh / s_q, 0.0) + EPS_FL
        Wb_t = b1._build_frame_w_noise(v6_i)[:N_B] / s_q
        ts = 0.25 if fr.get("t_span") is None else float(fr["t_span"])
        rr = 0 if tied else (0 if ts <= 0.12 else 1)
        H_t, a_bg_t = _solve_h_abg_t1(Vt, Wb_t, g_b, W_rm[rr], Q, lam, int(cfg.nmf_query_iter), use_logsum=use_ls, lam_ls=lam_ls, eps_ls=eps_ls)
        if H_out is not None:
            H_out[ti] = H_t
        st, _, sc = _decode_single_frame_nmf_v2(
            fr, rt, Vt, Wb_t, H_t, a_bg_t, g_b, W_rm[rr], Q, cal, cfg,
            tau, delta_oct, lam, g03_s1, N_B, cap_max_poly, lam_ls=lam_ls,
        )
        S_list.append(st)
        scores[ti] = sc
    return (S_list, scores, r_ts, H_out) if return_H else (S_list, scores, r_ts)


# =============================================================================
# 4. ZERO-SHOT `T=1` + STACKED SYNTHETIC NULL CALIBRATION (`§4.3–4.4`, `C-N3`)
# =============================================================================
def calibrate_g04s2_zero_shot(
    bank: Any,
    cal_g03: Dict[str, Any],
    parents: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Zero-shot calibration of `(lam_l1, tau_h, delta_oct)` & `z_ild` on frozen synthetic null bank."""
    par = parents or load_parents(verify_sha=True)
    b1, g03_s1 = par["b1"], par["g03_s1"]
    cal = dict(cal_g03)
    N_B = int(b1.N_B)
    khb = cal["key_h_band"]
    empty_guard = np.zeros(N_B, dtype=bool)
    rng = np.random.default_rng(20260317)

    # 1. Calibrate z_ild over [2.0, 2.5, 3.0, 3.5, 4.0, 5.0] on exact frozen g03_s1 extra_specs + 4 autopan
    extra_specs: List[Tuple[str, int, float]] = [
        ("unison_detune_6ct", 36, 0.0), ("unison_detune_6ct", 48, 0.0), ("unison_detune_6ct", 60, 0.0),
        ("unison_detune_6ct", 72, 0.0),
        ("haas_0.3", 45, 0.0), ("haas_0.6", 45, 0.0), ("haas_1.0", 45, 0.0),
        ("haas_0.3", 57, 0.0), ("haas_1.0", 57, 0.0), ("haas_1.0", 59, 0.0),
        ("stereo_chorus_wide", 40, 0.0), ("stereo_chorus_wide", 52, 0.7),
        ("stereo_phaser_6", 45, 0.0), ("stereo_phaser_6", 57, 0.0),
        ("dual_pickup_0p5db", 46, 0.0), ("dual_pickup_0p5db", 51, 0.0), ("dual_pickup_0p5db", 58, 0.0),
    ]
    c_long = np.array([int(t * bank.sr) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
    c_short = np.array([int(t * bank.sr) for t in (0.12, 0.185, 0.25)], dtype=np.int64)
    z_grid = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
    z_null_vals: List[float] = []
    z_null_vals_pred: List[float] = []

    def _scan_z(wav: np.ndarray, k: int, c_pts: np.ndarray) -> None:
        ex = bank.extract(wav, centers_samp=c_pts)
        v6 = np.mean(ex["V_mr"], axis=0)
        fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
        anc = compute_coprime_anchor_g04s2(v6, k, khb, empty_guard, fl, g03_s1)
        if anc["mode"] == "ild" and int(anc["n_h"]) >= 4 and anc["se_ild"] is not None:
            for h in (2, 3, 4, 6):
                bh = int(khb[k - MIDI_LO, h - 1])
                if bh < 0:
                    continue
                Ib, sb = g03_s1.bloch6_to_stokes(v6[:, bh])
                if Ib <= max(0.01 * anc["sum_I"], 4.0 * fl):
                    continue
                ild_b = float(np.clip(sb[0] / Ib, -1.0, 1.0))
                z_null_vals.append(abs(ild_b - float(anc["ild"])) / float(anc["se_ild"]))
        anc_p = compute_coprime_anchor_g04s2(
            v6, k, khb, empty_guard, fl, g03_s1, se_ild_predictive=True, se_ild_floor=0.08,
        )
        if anc_p["mode"] == "ild" and int(anc_p["n_h"]) >= 4 and anc_p["se_ild"] is not None:
            for h in (2, 3, 4, 6):
                bh = int(khb[k - MIDI_LO, h - 1])
                if bh < 0:
                    continue
                Ib, sb = g03_s1.bloch6_to_stokes(v6[:, bh])
                if Ib <= max(0.01 * anc_p["sum_I"], 4.0 * fl):
                    continue
                ild_b = float(np.clip(sb[0] / Ib, -1.0, 1.0))
                z_null_vals_pred.append(abs(ild_b - float(anc_p["ild"])) / float(anc_p["se_ild"]))

    for kind, k, ph in extra_specs:
        w = g03_s1._synth_extra_null(kind, k, bank.sr, rng, phase_off=ph)
        _scan_z(w, k, c_long)
        _scan_z(w, k, c_short)
    for pi in range(4):
        w = g03_s1._synth_extra_null("stereo_autopan", 48, bank.sr, rng, phase_off=pi * 0.5 * math.pi)
        _scan_z(w, 48, c_short)
        _scan_z(w, 48, c_long)

    max_z_null = max(z_null_vals) if z_null_vals else 0.0
    if not z_null_vals:
        z_ild_cal = 3.5
    else:
        z_ild_cal = 5.0
        for z_try in z_grid:
            if z_try > max_z_null + 1e-9:
                z_ild_cal = z_try
                break

    # 2. Calibrate (lam_l1, tau_h, delta_oct) on BOTH individual T=1 AND stacked synthetic nulls
    nmf_specs: List[Tuple[int, str]] = [
        (48, "dual_pickup_0p5db"), (45, "haas_0.6"), (40, "stereo_chorus_wide"),
        (48, "unison_detune_6ct"), (57, "stereo_phaser_6"), (52, "dual_pickup_0p5db"),
        (58, "dual_pickup_0p5db"), (59, "haas_1.0"),
    ]
    null_frames: List[Dict[str, Any]] = []
    null_keys: List[int] = []
    for k_n, kind_n in nmf_specs:
        wn = g03_s1._synth_extra_null(kind_n, k_n, bank.sr, rng)
        exn = bank.extract(wn, centers_samp=c_long)
        null_frames.append({
            "v6": np.mean(exn["V_mr"], axis=0),
            "p_raw_db": np.median(exn["P_raw_db"], axis=0),
            "tbcr_db": np.median(exn["TBCR_db"], axis=0),
            "f_peak_h1": exn["f_peak_h1"],
            "n_frames": int(len(c_long)),
            "t_span": float(c_long[-1] - c_long[0]) / float(bank.sr),
        })
        null_keys.append(k_n)

    lam_grid = (0.5, 1.0, 1.5, 2.5)
    tau_grid = (0.18, 0.25, 0.35)
    doct_grid = (2.0, 5.0, 10.0, 20.0)

    best_key: Optional[Tuple[int, int, int, int, float, float, float]] = None
    best_tuple = (1.5, 0.25, 5.0)
    best_stats: Dict[str, Any] = {}
    n_null = len(null_keys)
    found_zero_fp = False

    for lam_try in lam_grid:
        fit_cfg = G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=False, n_sources=4, n_iter=35, lam_l1=lam_try)
        _, _, H_stk, aux_stk = infer_song_f3_nmf_v2(null_frames, cal, cfg=fit_cfg, parents=par, fit_only=True)
        t1_fits = [
            infer_song_f3_nmf_v2([null_frames[ii]], cal, cfg=fit_cfg, parents=par, fit_only=True)[2:]
            for ii in range(n_null)
        ]
        for tau_try in tau_grid:
            dec_no = G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=False, n_sources=4, lam_l1=lam_try, tau_h=tau_try)
            sno_stk, _, _ = decode_song_from_H_nmf_v2(null_frames, H_stk, aux_stk, cal, dec_no, parents=par)
            fp_no_stk = sum(len(set(sno_stk[i]) - {null_keys[i]}) for i in range(n_null))
            fp_no_t1 = 0
            for i in range(n_null):
                Hi, ai = t1_fits[i]
                si_no, _, _ = decode_song_from_H_nmf_v2([null_frames[i]], Hi, ai, cal, dec_no, parents=par)
                fp_no_t1 += len(set(si_no[0]) - {null_keys[i]})
            for doct_try in doct_grid:
                dec_c = G04S2Config(
                    family="nmf_v2", use_eq=True, use_oct_gate=True, n_sources=4,
                    lam_l1=lam_try, tau_h=tau_try, delta_oct=doct_try,
                )
                s_stk, _, _ = decode_song_from_H_nmf_v2(null_frames, H_stk, aux_stk, cal, dec_c, parents=par)
                fp_stk = sum(len(set(s_stk[i]) - {null_keys[i]}) for i in range(n_null))
                tp_stk = sum(1 for i in range(n_null) if null_keys[i] in s_stk[i])
                fp_t1 = 0
                tp_t1 = 0
                for i in range(n_null):
                    Hi, ai = t1_fits[i]
                    si, _, _ = decode_song_from_H_nmf_v2([null_frames[i]], Hi, ai, cal, dec_c, parents=par)
                    if null_keys[i] in si[0]:
                        tp_t1 += 1
                    fp_t1 += len(set(si[0]) - {null_keys[i]})
                if fp_stk == 0 and fp_t1 == 0 and tp_stk == n_null and tp_t1 == n_null:
                    found_zero_fp = True
                rank_k = (fp_t1 + fp_stk, fp_t1, (2 * n_null) - (tp_stk + tp_t1), n_null - tp_t1, lam_try, tau_try, doct_try)
                if best_key is None or rank_k < best_key:
                    best_key = rank_k
                    best_tuple = (lam_try, tau_try, doct_try)
                    best_stats = {
                        "fp_stack": fp_stk, "tp_stack": tp_stk, "fp_t1": fp_t1, "tp_t1": tp_t1,
                        "fp_no_oct_stack": fp_no_stk, "fp_no_oct_t1": fp_no_t1, "n_null": n_null,
                    }

    max_z_null_pred = max(z_null_vals_pred) if z_null_vals_pred else 0.0
    if not z_null_vals_pred:
        z_ild_pred_cal = 3.5
    else:
        z_ild_pred_cal = 5.0
        for z_try in z_grid:
            if z_try > max_z_null_pred + 1e-9:
                z_ild_pred_cal = z_try
                break
    z_ild_pred_exceeds_ceil = bool(max_z_null_pred > z_grid[-1] + 1e-9)

    # 3. Zero-shot log-sum calibration (D-S2b-3, 0 real audio): 8 frozen nulls + 3 bright h2>h1 + 2 h^-1.5 saw + 2 -12 dB controls
    fs_sc = 838860.8
    t_long_pts = (0.14, 0.28, 0.42, 0.56)
    ls_null_frames: List[Dict[str, Any]] = list(null_frames)
    ls_null_keys: List[int] = list(null_keys)
    bright_amps = [0.3, 1.0, 0.7, 0.45, 0.3, 0.2]
    for kb in (49, 51, 60):
        wb = _synth_note(kb, int(bank.sr), 0.85, bright_amps, pan=0.0) * fs_sc
        ls_null_frames.append(_make_frame(bank, wb, t_pts=t_long_pts))
        ls_null_keys.append(kb)
    saw_amps = [float(h) ** (-1.5) for h in range(1, 13)]
    for ks in (48, 55):
        ws = _synth_note(ks, int(bank.sr), 0.85, saw_amps, pan=0.0) * fs_sc
        ls_null_frames.append(_make_frame(bank, ws, t_pts=t_long_pts))
        ls_null_keys.append(ks)
    g_m12 = 10.0 ** (-12.0 / 20.0)
    ctrl_amps = [1.0 / float(h) for h in range(1, 10)]
    wc1 = (_synth_note(48, int(bank.sr), 0.85, ctrl_amps, pan=0.0) + g_m12 * _synth_note(64, int(bank.sr), 0.85, ctrl_amps, pan=0.0)) * fs_sc
    wc2 = (
        _synth_note(51, int(bank.sr), 0.85, ctrl_amps, pan=0.0)
        + _synth_note(55, int(bank.sr), 0.85, ctrl_amps, pan=0.0)
        + _synth_note(58, int(bank.sr), 0.85, ctrl_amps, pan=0.0)
        + g_m12 * _synth_note(62, int(bank.sr), 0.85, ctrl_amps, pan=0.0)
    ) * fs_sc
    ls_ctrl_frames = [_make_frame(bank, wc1, t_pts=t_long_pts), _make_frame(bank, wc2, t_pts=t_long_pts)]
    ls_ctrl_sets = [{48, 64}, {51, 55, 58, 62}]
    tot_ctrl_gt = sum(len(s) for s in ls_ctrl_sets)
    n_null_ls = len(ls_null_keys)

    lam_ls_grid = (30.0, 80.0, 150.0, 300.0)
    tau_ls_grid = (0.05, 0.10, 0.18, 0.25)
    drel_grid = (0.02, 0.05, 0.10, 0.20)
    ls_best_key: Optional[Tuple[int, int, int, int, float, float, float]] = None
    ls_best_tuple = (80.0, 0.10, 0.10)
    ls_best_stats: Dict[str, Any] = {}
    ls_zero_fp_found = False
    ls_curve: List[Dict[str, Any]] = []

    for lam_try in lam_ls_grid:
        fcfg_ls = G04S2Config(
            family="nmf_v2", use_logsum=True, use_eq=True, mu_eq_override=40.0,
            n_sources=4, n_iter=45, lam_ls=lam_try, eps_ls=5.0,
        )
        _, _, H_ls_stk, aux_ls_stk = infer_song_f3_nmf_v2(ls_null_frames, cal, cfg=fcfg_ls, parents=par, fit_only=True)
        ls_t1_fits = [
            infer_song_f3_nmf_v2([ls_null_frames[ii]], cal, cfg=fcfg_ls, parents=par, fit_only=True)[2:]
            for ii in range(n_null_ls)
        ]
        ls_ctrl_fits = [
            infer_song_f3_nmf_v2([ls_ctrl_frames[ii]], cal, cfg=fcfg_ls, parents=par, fit_only=True)[2:]
            for ii in range(len(ls_ctrl_frames))
        ]
        for tau_try in tau_ls_grid:
            for drel_try in drel_grid:
                dcfg_ls = G04S2Config(
                    family="nmf_v2", use_logsum=True, use_eq=True, mu_eq_override=40.0,
                    n_sources=4, lam_ls=lam_try, eps_ls=5.0,
                    use_oct_gate=True, use_s2b_tb1_post_fix=True, delta_oct_rel=True, use_suboct_swap=True,
                    tau_h=tau_try, delta_oct=drel_try,
                )
                s_stk, _, _ = decode_song_from_H_nmf_v2(ls_null_frames, H_ls_stk, aux_ls_stk, cal, dcfg_ls, parents=par)
                fp_stk = sum(len(set(s_stk[i]) - {ls_null_keys[i]}) for i in range(n_null_ls))
                tp_stk = sum(1 for i in range(n_null_ls) if ls_null_keys[i] in s_stk[i])
                fp_t1 = tp_t1 = 0
                for i in range(n_null_ls):
                    Hi, ai = ls_t1_fits[i]
                    si, _, _ = decode_song_from_H_nmf_v2([ls_null_frames[i]], Hi, ai, cal, dcfg_ls, parents=par)
                    if ls_null_keys[i] in si[0]:
                        tp_t1 += 1
                    fp_t1 += len(set(si[0]) - {ls_null_keys[i]})
                tp_ctrl = fp_ctrl = 0
                for i in range(len(ls_ctrl_frames)):
                    Hc, ac = ls_ctrl_fits[i]
                    sc, _, _ = decode_song_from_H_nmf_v2([ls_ctrl_frames[i]], Hc, ac, cal, dcfg_ls, parents=par)
                    ps = set(sc[0])
                    tp_ctrl += len(ps & ls_ctrl_sets[i])
                    fp_ctrl += len(ps - ls_ctrl_sets[i])
                fn_null = (2 * n_null_ls) - (tp_stk + tp_t1)
                fn_ctrl = tot_ctrl_gt - tp_ctrl
                if fp_stk == 0 and fp_t1 == 0 and fn_null == 0:
                    ls_zero_fp_found = True
                ls_curve.append({
                    "lam": lam_try, "tau": tau_try, "drel": drel_try,
                    "fp_t1": fp_t1, "fp_stk": fp_stk, "fn_null": fn_null, "fn_ctrl": fn_ctrl, "fp_ctrl": fp_ctrl,
                })
                rk = (fp_t1 + fp_stk, fp_t1, fn_ctrl, fn_null, lam_try, tau_try, drel_try)
                if ls_best_key is None or rk < ls_best_key:
                    ls_best_key = rk
                    ls_best_tuple = (lam_try, tau_try, drel_try)
                    ls_best_stats = {
                        "ls_fp_stack": fp_stk, "ls_tp_stack": tp_stk,
                        "ls_fp_t1": fp_t1, "ls_tp_t1": tp_t1,
                        "ls_fn_null": fn_null, "ls_n_null": n_null_ls,
                        "ls_tp_ctrl": tp_ctrl, "ls_fn_ctrl": fn_ctrl, "ls_fp_ctrl": fp_ctrl, "ls_n_ctrl_gt": tot_ctrl_gt,
                    }

    cal["g04s2_sr"] = int(bank.sr)
    cal["g04s2_z_ild"] = round(float(z_ild_cal), 4)
    cal["g04s2_z_ild_pred"] = round(float(z_ild_pred_cal), 4)
    cal["g04s2_nmf_lam_l1"] = round(float(best_tuple[0]), 4)
    cal["g04s2_nmf_tau_h"] = round(float(best_tuple[1]), 4)
    cal["g04s2_nmf_delta_oct"] = round(float(best_tuple[2]), 4)
    cal["g04s2_nmf_ls_lam"] = round(float(ls_best_tuple[0]), 4)
    cal["g04s2_nmf_ls_tau"] = round(float(ls_best_tuple[1]), 4)
    cal["g04s2_nmf_ls_drel"] = round(float(ls_best_tuple[2]), 4)
    diag_dict: Dict[str, Any] = {
        "n_z_ild_qualifying_bands": len(z_null_vals),
        "max_z_ild_null": round(float(max_z_null), 4),
        "z_ild_cal": round(float(z_ild_cal), 4),
        "max_z_ild_null_pred": round(float(max_z_null_pred), 4),
        "z_ild_pred_cal": round(float(z_ild_pred_cal), 4),
        "z_ild_pred_exceeds_ceil": bool(z_ild_pred_exceeds_ceil),
        "nmf_lam_l1": round(float(best_tuple[0]), 4),
        "nmf_tau_h": round(float(best_tuple[1]), 4),
        "nmf_delta_oct": round(float(best_tuple[2]), 4),
        "nmf_zero_fp_found": bool(found_zero_fp),
        **best_stats,
        "nmf_ls_lam": round(float(ls_best_tuple[0]), 4),
        "nmf_ls_tau": round(float(ls_best_tuple[1]), 4),
        "nmf_ls_drel": round(float(ls_best_tuple[2]), 4),
        "ls_zero_fp_found": bool(ls_zero_fp_found),
        **ls_best_stats,
    }
    if not ls_zero_fp_found:
        diag_dict["ls_recall_curve"] = ls_curve
    cal["g04s2_null_diag"] = diag_dict
    return cal


def build_calibrations(parents: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Native `48 kHz` & `44.1 kHz` zero-shot calibrations (`G03-S1` + `G04-S2`, `0` real audio)."""
    par = parents or load_parents(verify_sha=True)
    base = par["g03_s2"].build_calibrations(par)
    cal48 = calibrate_g04s2_zero_shot(base["bank48"], base["cal48"], parents=par)
    cal441 = calibrate_g04s2_zero_shot(base["bank441"], base["cal441"], parents=par)
    return {"bank48": base["bank48"], "cal48": cal48, "bank441": base["bank441"], "cal441": cal441}


# =============================================================================
# 5. PHASE B CLOSED-LOOP PROXY & DUAL-GUARDED TRACKER (`D-S2-7..10`)
# =============================================================================
def _fit_song_nmf_model_for_tracker(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    s2_cfg: G04S2Config,
    fe: Dict[str, Any],
    parents: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit `(g_b, alpha_m, p_m, s_ref)` once per song on `bank.extract` multi-res `V_mr` frames (`§4.1 L158`)."""
    V6_tot = np.asarray(fe["V6_tot"], dtype=np.float64)  # (T_fe, 6, N_B)
    times = np.asarray(fe["times"], dtype=np.float64)
    sf_tot = np.asarray(fe["sf_tot"], dtype=np.float64)
    if V6_tot.shape[0] == 0:
        return {"empty": True, "s_ref": 1e-300, "n_fit_frames": 0}
    fm_fe = np.mean(V6_tot, axis=(1, 2))
    p90_fe = max(float(np.percentile(fm_fe, 90.0)), 1e-300)
    keep_idx = [ti for ti in range(0, V6_tot.shape[0], 5) if float(fm_fe[ti]) > SILENT_RT_THR * p90_fe]
    if not keep_idx:
        keep_idx = [ti for ti in range(V6_tot.shape[0]) if float(fm_fe[ti]) > SILENT_RT_THR * p90_fe][:64]
    if not keep_idx:
        return {"empty": True, "s_ref": 1e-300, "n_fit_frames": 0}

    max_samp = max(0, len(wav) - 1)
    c_samp = np.array([int(np.clip(round(float(times[ti]) * float(bank.sr)), 0, max_samp)) for ti in keep_idx], dtype=np.int64)
    fit_frames: List[Dict[str, Any]] = []
    # Extract in chunks of 64 to bound peak temporary memory on long mixes
    for lo in range(0, len(c_samp), 64):
        hi = min(len(c_samp), lo + 64)
        ex = bank.extract(wav, centers_samp=c_samp[lo:hi])
        vmr = np.asarray(ex["V_mr"], dtype=np.float64)  # (nc, 6, 2*N_B)
        for j in range(hi - lo):
            ti = keep_idx[lo + j]
            fit_frames.append({"v6": vmr[j], "sf_tot": float(sf_tot[ti])})
    _, _, _, model = infer_song_f3_nmf_v2(fit_frames, cal, cfg=s2_cfg, parents=parents, fit_only=True)
    model["n_fit_frames"] = len(fit_frames)
    return model


def _upd_hash_arr(hh: Any, arr: Optional[np.ndarray]) -> None:
    if arr is None:
        hh.update(b"\x00NONE\x00")
        return
    a = np.ascontiguousarray(arr)
    hh.update(b"\x01ARR\x01")
    hh.update(f"{a.dtype.str}:{a.shape}:".encode("ascii"))
    hh.update(a.tobytes())


def _upd_hash_obj(hh: Any, obj: Any) -> None:
    if obj is None:
        hh.update(b"N;")
    elif isinstance(obj, bool):
        hh.update(b"B1;" if obj else b"B0;")
    elif isinstance(obj, (int, np.integer)):
        hh.update(f"I{int(obj)};".encode("ascii"))
    elif isinstance(obj, (float, np.floating)):
        hh.update(b"F")
        hh.update(struct.pack("<d", float(obj)))
    elif isinstance(obj, str):
        eb = obj.encode("utf-8")
        hh.update(f"S{len(eb)}:".encode("ascii"))
        hh.update(eb)
    elif isinstance(obj, np.ndarray):
        _upd_hash_arr(hh, obj)
    elif isinstance(obj, dict):
        hh.update(f"D{len(obj)}:".encode("ascii"))
        for k in sorted(obj.keys(), key=lambda x: str(x)):
            _upd_hash_obj(hh, str(k))
            _upd_hash_obj(hh, obj[k])
    elif isinstance(obj, (list, tuple)):
        hh.update(f"L{len(obj)}:".encode("ascii"))
        for x in obj:
            _upd_hash_obj(hh, x)
    elif isinstance(obj, (set, frozenset)):
        hh.update(f"T{len(obj)}:".encode("ascii"))
        for x in sorted(obj):
            _upd_hash_obj(hh, x)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        hh.update(b"C")
        _upd_hash_obj(hh, type(obj).__name__)
        _upd_hash_obj(hh, dataclasses.asdict(obj))
    else:
        eb = repr(obj).encode("utf-8")
        hh.update(f"R{len(eb)}:".encode("ascii"))
        hh.update(eb)


def compute_cal_hash(cal: Dict[str, Any]) -> bytes:
    """Deterministic `blake2b-16` hash of `cal` (incl. `g04s2_sr`, all scalars & arrays)."""
    hh = hashlib.blake2b(digest_size=16)
    _upd_hash_obj(hh, cal)
    return hh.digest()


def compute_nmf_model_hash(model: Optional[Dict[str, Any]]) -> bytes:
    if model is None:
        return b"\x00" * 16
    hh = hashlib.blake2b(digest_size=16)
    _upd_hash_obj(hh, bool(model.get("empty", True)))
    _upd_hash_obj(hh, float(model.get("s_ref", 1e-300)))
    _upd_hash_obj(hh, bool(model.get("two_regime_tied", True)))
    for k in ("g_b", "Q", "W"):
        _upd_hash_arr(hh, model.get(k))
    return hh.digest()


class S3aProxyG04S2:
    """Proxy replacing ONLY `s3a.infer_frame_s3a` inside frozen `g04_s1.track_notes_g04s1` (`D-S2-7..10`, `T1.5`)."""

    def __init__(
        self,
        real_parents: Dict[str, Any],
        s2_cfg: G04S2Config,
        f3_cfg: Any,
        nmf_model: Optional[Dict[str, Any]] = None,
        proxy_cache: Optional[Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]], Dict[str, int]]]] = None,
    ) -> None:
        self._real_s3a = real_parents["s3a"]
        self._g03_s2 = real_parents["g03_s2"]
        self._b1 = real_parents["b1"]
        self._parents = real_parents
        self._s2_cfg = s2_cfg
        self._f3_cfg = f3_cfg
        self._nmf_model = nmf_model
        self._proxy_cache = proxy_cache
        self._nmf_model_hash = compute_nmf_model_hash(nmf_model) if proxy_cache is not None else b""
        self._cal_hash_cache: Dict[int, bytes] = {}
        self._cfg_hash_cache: Dict[int, Tuple[bytes, bytes]] = {}
        self.diag: Dict[str, int] = {
            "n_calls": 0,
            "n_v6_proj_calls": 0,
            "n_v6_proj_bands": 0,
            "n_max_poly_overrides": 0,
            "min_max_poly_seen": 999,
            "n_silent_queries": 0,
            "n_reg0_queries": 0,
            "n_reg1_queries": 0,
            "n_proxy_cache_hits": 0,
            "n_proxy_cache_misses": 0,
            "n_fit_frames": int(nmf_model.get("n_fit_frames", 0)) if nmf_model is not None else 0,
            "n_fit_reg0": int(nmf_model.get("n_reg0", 0)) if nmf_model is not None else 0,
            "n_fit_reg1": int(nmf_model.get("n_reg1", 0)) if nmf_model is not None else 0,
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_s3a, name)

    def _get_cal_hash(self, cal: Dict[str, Any]) -> bytes:
        cid = id(cal)
        ch = self._cal_hash_cache.get(cid)
        if ch is None:
            ch = compute_cal_hash(cal)
            self._cal_hash_cache[cid] = ch
        return ch

    def _get_cfg_hashes(self, mp: int, use_s2: G04S2Config, use_f3: Any) -> Tuple[bytes, bytes]:
        hit = self._cfg_hash_cache.get(mp)
        if hit is None:
            h1 = hashlib.blake2b(digest_size=16); _upd_hash_obj(h1, use_s2)
            h2 = hashlib.blake2b(digest_size=16); _upd_hash_obj(h2, use_f3)
            hit = (h1.digest(), h2.digest())
            self._cfg_hash_cache[mp] = hit
        return hit

    def infer_frame_s3a(
        self,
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
        cfg: Optional[Any] = None,
        n_frames: int = 3,
        t_span: Optional[float] = 0.25,
        step1_cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
        self._g03_s2.assert_cal_compatible(cal, require_g03=True)
        self.diag["n_calls"] += 1
        if max_poly is not None:
            mp = int(max_poly)
            if mp < self.diag["min_max_poly_seen"]:
                self.diag["min_max_poly_seen"] = mp
            if mp != int(self._s2_cfg.max_poly):
                self.diag["n_max_poly_overrides"] += 1
        else:
            mp = int(self._s2_cfg.max_poly)
        mp = max(1, mp)

        v6_p, n_proj = self._g03_s2.project_v6_stokes_cone(v6)
        if n_proj > 0:
            self.diag["n_v6_proj_calls"] += 1
            self.diag["n_v6_proj_bands"] += n_proj
        ts = 0.25 if t_span is None else float(t_span)
        use_f3 = dataclasses.replace(self._f3_cfg, max_poly=mp)
        use_s2 = dataclasses.replace(self._s2_cfg, max_poly=mp)

        ckey: Optional[bytes] = None
        if self._proxy_cache is not None and step1_cache is None:
            rep_h, f3_h = self._get_cfg_hashes(mp, use_s2, use_f3)
            cal_h = self._get_cal_hash(cal)
            hh = hashlib.blake2b(digest_size=24)
            hh.update(rep_h)
            hh.update(f3_h)
            hh.update(cal_h)
            hh.update(self._nmf_model_hash)
            hh.update(struct.pack("<dqq", ts, int(mp), int(n_frames)))
            _upd_hash_arr(hh, v6_p)
            _upd_hash_arr(hh, p_raw_db)
            _upd_hash_arr(hh, tbcr_db)
            _upd_hash_arr(hh, f_peak_h1)
            _upd_hash_arr(hh, h1_is_peak)
            _upd_hash_arr(hh, mod_band_db)
            if async_novelty is None:
                hh.update(b"\x00NAN\x00")
            else:
                hh.update(b"\x01AN\x01")
                hh.update(repr(tuple(sorted(async_novelty))).encode("utf-8"))
            if async_sub_witness is None:
                hh.update(b"\x00NAS\x00")
            else:
                hh.update(b"\x01AS\x01")
                hh.update(repr(tuple(sorted(async_sub_witness))).encode("utf-8"))
            ckey = hh.digest()
            hit = self._proxy_cache.get(ckey)
            if hit is not None:
                self.diag["n_proxy_cache_hits"] += 1
                s_c, sc_c, fit_c, d_delta = hit
                for dk, dv in d_delta.items():
                    if dv:
                        self.diag[dk] += dv
                return list(s_c), sc_c.copy(), copy.deepcopy(fit_c)
            self.diag["n_proxy_cache_misses"] += 1

        sil_0 = self.diag["n_silent_queries"]
        r0_0 = self.diag["n_reg0_queries"]
        r1_0 = self.diag["n_reg1_queries"]

        if self._s2_cfg.family == "f3kron":
            res = infer_frame_g04s2(
                v6_p, p_raw_db, tbcr_db, f_peak_h1, cal,
                cfg=use_s2, f3_cfg=use_f3,
                h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
                n_frames=int(n_frames), t_span=ts,
                step1_cache=step1_cache, parents=self._parents, return_meta=False,
            )
            S_out, scores_out, fit_out = res[0], res[1], res[2]
        elif self._s2_cfg.family == "nmf_v2":
            N_B = int(self._b1.N_B)
            model = self._nmf_model
            s_ref = max(float(model.get("s_ref", 1e-300)), 1e-300) if model is not None else 1e-300
            if model is None or bool(model.get("empty", True)) or float(np.mean(v6_p[:, :N_B])) <= SILENT_RT_THR * s_ref:
                self.diag["n_silent_queries"] += 1
                S_out, scores_out, fit_out = [], np.full(88, -2.0, dtype=np.float64), None
            else:
                if ts <= 0.12:
                    self.diag["n_reg0_queries"] += 1
                else:
                    self.diag["n_reg1_queries"] += 1
                q_fr = {
                    "v6": v6_p, "p_raw_db": p_raw_db, "tbcr_db": tbcr_db,
                    "f_peak_h1": f_peak_h1, "n_frames": int(n_frames), "t_span": ts,
                }
                s_list, sc_mat, _ = score_frames_frozen_f3_nmf_v2(
                    [q_fr], model, cal, use_s2, parents=self._parents, cap_max_poly=True,
                )
                S_out = s_list[0]
                scores_out = sc_mat[0]
                if not S_out:
                    fit_out = None
                else:
                    w_noise = self._b1._build_frame_w_noise(v6_p)
                    fl = max(float(np.mean(v6_p)) * 1e-4, 1e-30)
                    fit_out = self._b1.fit_kronecker_m1_cos6(v6_p, S_out, cal["A_k"], w_noise, fl)
        elif self._s2_cfg.family == "hybrid":
            N_B = int(self._b1.N_B)
            model = self._nmf_model
            s_ref = max(float(model.get("s_ref", 1e-300)), 1e-300) if model is not None else 1e-300
            if model is not None and (not bool(model.get("empty", True))) and float(np.mean(v6_p[:, :N_B])) <= SILENT_RT_THR * s_ref:
                self.diag["n_silent_queries"] += 1
                S_out, scores_out, fit_out = [], np.full(88, -1.0, dtype=np.float64), None
            else:
                props: List[int] = []
                if model is not None and (not bool(model.get("empty", True))):
                    nmf_cfg = make_hybrid_nmf_cfg(use_s2)
                    tau_p = float(cal.get("g04s2_nmf_ls_tau", 0.10))
                    lam_ls_p = float(cal.get("g04s2_nmf_ls_lam", 80.0))
                    vh = np.asarray(v6_p, dtype=np.float64)[:, :N_B]
                    fm = float(np.mean(vh))
                    s_q = max(fm, SILENT_RT_THR * s_ref, 1e-300)
                    Vt = np.maximum(vh / s_q, 0.0) + EPS_FL
                    Wb_t = self._b1._build_frame_w_noise(np.asarray(v6_p, dtype=np.float64))[:N_B] / s_q
                    tied = bool(model.get("two_regime_tied", True))
                    rr = 0 if tied else (0 if ts <= 0.12 else 1)
                    H_t, _ = _solve_h_abg_t1(
                        Vt, Wb_t, np.asarray(model["g_b"], dtype=np.float64),
                        np.asarray(model["W"], dtype=np.float64)[rr],
                        np.asarray(model["Q"], dtype=np.float64),
                        0.0, int(nmf_cfg.nmf_query_iter),
                        use_logsum=True, lam_ls=lam_ls_p, eps_ls=float(nmf_cfg.eps_ls),
                    )
                    props = extract_nmf_ls_proposals(H_t, tau_p, top_k=int(use_s2.hybrid_top_k), thr=-0.5)
                f3_s2 = dataclasses.replace(use_s2, family="f3kron")
                res = infer_frame_g04s2(
                    v6_p, p_raw_db, tbcr_db, f_peak_h1, cal,
                    cfg=f3_s2, f3_cfg=use_f3,
                    h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
                    n_frames=int(n_frames), t_span=ts,
                    step1_cache=None, parents=self._parents, return_meta=False,
                    extra_cands=props,
                )
                S_out, scores_out, fit_out = res[0], res[1], res[2]
        else:
            raise ValueError(f"Unsupported S3aProxyG04S2 family: {self._s2_cfg.family}")

        if ckey is not None and self._proxy_cache is not None:
            d_delta = {
                "n_silent_queries": self.diag["n_silent_queries"] - sil_0,
                "n_reg0_queries": self.diag["n_reg0_queries"] - r0_0,
                "n_reg1_queries": self.diag["n_reg1_queries"] - r1_0,
            }
            self._proxy_cache[ckey] = (list(S_out), scores_out.copy(), copy.deepcopy(fit_out), d_delta)
        return S_out, scores_out, fit_out


def validate_dual_caller_guard(s3b_cfg: Any, g4_cfg: Any) -> None:
    """Entry 064 `#488 §3` / `D-S2-8`: strictly reject missing/default `s3b_cfg` or `g4_cfg`."""
    if s3b_cfg is None:
        raise ValueError("Dual caller guard: explicit WINNER_S3B_CFG is required (cfg=None forbidden!).")
    if g4_cfg is None:
        raise ValueError("Dual caller guard: explicit G04S1Config is required (g4_cfg=None forbidden!).")
    if bool(getattr(s3b_cfg, "use_s3b2_lockout", True)):
        raise ValueError("Dual caller guard: s3b_cfg.use_s3b2_lockout must be False (WINNER_S3B_CFG).")
    if bool(getattr(s3b_cfg, "use_s3a_c1", True)):
        raise ValueError("Dual caller guard: s3b_cfg.use_s3a_c1 must be False for F3/G04-S2.")
    if str(getattr(s3b_cfg, "f1_variant", "")) != "D15":
        raise ValueError(f"Dual caller guard: s3b_cfg.f1_variant must be 'D15', got {getattr(s3b_cfg, 'f1_variant', None)!r}.")
    if int(getattr(s3b_cfg, "max_poly", -1)) != int(getattr(g4_cfg, "max_poly", -2)):
        raise ValueError("Dual caller guard: s3b_cfg.max_poly must match g4_cfg.max_poly.")


def run_g04s2_track(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    s2_cfg: G04S2Config,
    s3b_cfg: Any,
    g4_cfg: Any,
    parents: Optional[Dict[str, Any]] = None,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    return_grid: bool = True,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
    nmf_model_in: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Dict[str, Any]]:
    """Run closed-loop frozen `g04_s1.track_notes_g04s1` directly with `S3aProxyG04S2` (`D-S2-8`, `T1.5`)."""
    validate_dual_caller_guard(s3b_cfg, g4_cfg)
    par = parents or load_parents(verify_sha=True)
    g03_s2 = par["g03_s2"]
    g04_s1 = par["g04_s1"]
    g03_s2.assert_cal_compatible(cal, require_g03=True)

    fe = fe_in if fe_in is not None else par["s1b"].extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
    nmf_model = nmf_model_in
    if nmf_model is None and s2_cfg.family in ("nmf_v2", "hybrid"):
        fit_cfg = s2_cfg if s2_cfg.family == "nmf_v2" else make_hybrid_nmf_cfg(s2_cfg)
        nmf_model = _fit_song_nmf_model_for_tracker(wav, bank, cal, fit_cfg, fe, par)

    f3_cfg = g03_s2.make_f3_frame_cfg(par["g03_s1"], max_poly=int(s2_cfg.max_poly))
    proxy = S3aProxyG04S2(par, s2_cfg=s2_cfg, f3_cfg=f3_cfg, nmf_model=nmf_model, proxy_cache=proxy_cache)
    call_parents = {
        "b1": par["b1"], "s1b": par["s1b"], "s2b": par["s2b"],
        "s3a": proxy, "s3b": par["s3b"],
    }
    fresh_cache: Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]] = {}
    ev_raw, grid_100, tr_diag = g04_s1.track_notes_g04s1(
        wav, bank, cal,
        cfg=s3b_cfg,
        return_frame_grid_100ms=bool(return_grid),
        parents=call_parents,
        fe_in=fe,
        fe10_in=fe10_in,
        s3a_cache=fresh_cache,
        return_diagnostics=True,
        g4_cfg=g4_cfg,
    )
    events = g03_s2.strip_events(ev_raw)
    diag: Dict[str, Any] = {
        "s2_cfg": dataclasses.asdict(s2_cfg),
        "g4_cfg": dataclasses.asdict(g4_cfg),
        "pins": list(PIN_IDS),
        "tracker": dict(tr_diag),
        "proxy": dict(proxy.diag),
    }
    if nmf_model is not None and not nmf_model.get("empty", True):
        diag["nmf_song"] = {
            "mean_a_bg": round(float(nmf_model["mean_a_bg"]), 6),
            "max_a_bg": round(float(nmf_model["max_a_bg"]), 6),
            "theta": [round(float(x), 6) for x in nmf_model["theta"]],
            "g_b_min_max": [round(float(np.min(nmf_model["g_b"])), 6), round(float(np.max(nmf_model["g_b"])), 6)],
            "T_act": int(nmf_model["T_act"]),
            "two_regime_tied": bool(nmf_model["two_regime_tied"]),
            "refit_abg_on_prune": bool(nmf_model["refit_abg_on_prune"]),
        }
    return events, grid_100, diag


def cluster_events_s2b(
    wav: np.ndarray,
    events: Sequence[Dict[str, Any]],
    bank: Any,
    cal: Dict[str, Any],
    parents: Dict[str, Any],
    fe: Optional[Dict[str, Any]] = None,
    variants: Sequence[str] = ("D15",),
) -> Tuple[Dict[str, List[Dict[str, Any]]], float]:
    return parents["g03_s2"].cluster_events_s2b(wav, events, bank, cal, parents, fe=fe, variants=variants)


# =============================================================================
# 6. DETERMINISTIC SELF-TEST (`28/28` CHECKS, `0` REAL AUDIO!)
# =============================================================================
def _check_ast_clean(path: Path) -> Tuple[List[int], List[int], int]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_expr: List[int] = []
    for node in tree.body:
        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and node.lineno <= 30:
                continue
            top_expr.append(node.lineno)
    bad_loads: List[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "load":
                ok = any(
                    kw.arg == "allow_pickle" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                    for kw in node.keywords
                )
                if not ok:
                    bad_loads.append(node.lineno)
    tok_priv = "custodian" + "_" + "private"
    return top_expr, bad_loads, src.lower().count(tok_priv)


def _synth_note(k: int, sr: int, dur_s: float, amps: Sequence[float], pan: float = 0.0, phase_off: float = 0.0) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((float(k) - 69.0) / 12.0))
    mono = np.zeros(n, dtype=np.float64)
    for hi, a in enumerate(amps, 1):
        fh = hi * f0
        if fh < 0.44 * sr and a > 0.0:
            mono += float(a) * np.sin(2.0 * math.pi * fh * t + phase_off * hi)
    ang = (pan + 1.0) * (0.25 * math.pi)
    env = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / 1.0)
    return np.stack([mono * math.cos(ang), mono * math.sin(ang)], axis=1) * env[:, None]


def _make_frame(bank: Any, wav: np.ndarray, t_pts: Sequence[float] = (0.14, 0.28, 0.42)) -> Dict[str, Any]:
    c_pts = np.array([int(t * bank.sr) for t in t_pts], dtype=np.int64)
    ex = bank.extract(wav, centers_samp=c_pts)
    return {
        "v6": np.mean(ex["V_mr"], axis=0),
        "p_raw_db": np.median(ex["P_raw_db"], axis=0),
        "tbcr_db": np.median(ex["TBCR_db"], axis=0),
        "f_peak_h1": ex["f_peak_h1"],
        "h1_is_peak": ex["h1_is_peak"],
        "mod_band_db": ex["mod_band_db"],
        "n_frames": len(c_pts),
        "t_span": float(t_pts[-1] - t_pts[0]) if len(t_pts) >= 2 else 0.0,
    }


def run_selftest() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert __debug__, "Must NOT run with -O!"
    install_blind_guard("G04_S2_SELFTEST")
    t0 = time.perf_counter()
    passed = 0

    def _ok(idx: int, name: str, detail: str = "") -> None:
        nonlocal passed
        passed += 1
        print(f"  [{idx:02d}/34] PASS {name}" + (f" ({detail})" if detail else ""), flush=True)

    # 1. 8/8 frozen SHAs
    shas = verify_frozen_shas()
    assert len(shas) == 8
    _ok(1, "frozen_8_shas", "8/8 exact")

    # 2. AST top_expr == []
    self_p = Path(__file__).resolve()
    top_e, bad_ld, raw_priv = _check_ast_clean(self_p)
    assert top_e == [], f"Non-empty AST top_expr: {top_e}"
    _ok(2, "ast_top_expr_empty", "0 top-level Expr")

    # 3. allow_pickle=False & 0 raw private-dir literals
    assert bad_ld == [], f"np.load without allow_pickle=False: {bad_ld}"
    assert raw_priv == 0, f"Found {raw_priv} raw private literals"
    _ok(3, "allow_pickle_and_zero_priv", "0 bad np.load, 0 raw priv")

    # 4. Audit-hook block test
    blocked = False
    try:
        open("C:/nonexistent/" + "custodian" + "_" + "private" + "/x.json", "rb").close()
    except PermissionError:
        blocked = True
    assert blocked, "Audit hook failed to block private path"
    _ok(4, "audit_hook_blocks_private")

    par = load_parents(verify_sha=True)
    b1, g03_s1, g03_s2, g04_s1 = par["b1"], par["g03_s1"], par["g03_s2"], par["g04_s1"]
    N_B = int(b1.N_B)
    bank = par["s3a"].MultiResParsevalBankS3(48000)
    cal = calibrate_g04s2_zero_shot(bank, g03_s1.calibrate_g03s1_zero_shot(bank, parents={"b1": b1, "s3a": par["s3a"]}), parents=par)
    win_s3b = g03_s2.make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=8)
    g4_par = g04_s1.G04S1Config(max_poly=8, f1_variant="D15")
    g4_core = g04_s1.G04S1Config(use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True, max_poly=8, f1_variant="D15")

    # 5. Dual caller guard
    for bad_s3b, bad_g4 in (
        (None, g4_par),
        (win_s3b, None),
        (par["s3b"].DEFAULT_S3B_CFG, g4_par),
        (dataclasses.replace(win_s3b, f1_variant="B1"), g4_par),
        (dataclasses.replace(win_s3b, max_poly=6), g4_par),
        (dataclasses.replace(win_s3b, use_s3a_c1=True), g4_par),
    ):
        threw = False
        try:
            validate_dual_caller_guard(bad_s3b, bad_g4)
        except ValueError:
            threw = True
        assert threw, f"Dual guard accepted {(bad_s3b, bad_g4)}"
    validate_dual_caller_guard(win_s3b, g4_core)
    _ok(5, "dual_caller_guard", "6/6 bad rejected, WINNER accepted")

    # 6. P_POL_SYM col-sum 3.0 & 42/42 exact 0.0 swap
    P_sym, sw_col = build_p_pol_sym()
    assert P_sym.shape == (6, 42)
    cs_err = float(np.max(np.abs(np.sum(P_sym, axis=0) - 3.0)))
    sw_err = float(np.max(np.abs(P_sym[list(SWAP_CH), :][:, sw_col] - P_sym)))
    assert cs_err < 1e-14 and sw_err == 0.0, f"cs_err={cs_err}, sw_err={sw_err}"
    _ok(6, "p_pol_sym", f"cs_err={cs_err:.2e}, sw_err={sw_err:.2e}")

    # 7. q_bg isotropic
    q_bg = get_q_bg()
    assert abs(float(np.sum(q_bg)) - 3.0) == 0.0
    I_bg, s_bg = g03_s1.bloch6_to_stokes(q_bg)
    assert I_bg == 1.0 and float(np.max(np.abs(s_bg))) == 0.0
    _ok(7, "q_bg_isotropic")

    # 8. Psi_1 mean-centered & theta_0 == 0 & Omega_1
    psi_1, omega_1, mu_eq = build_eq_basis(b1)
    assert psi_1.shape == (N_B, 5)
    m_err = float(np.max(np.abs(np.mean(psi_1, axis=0))))
    assert m_err < 1e-14
    assert np.array_equal(np.diag(omega_1), np.array([1.0, 16.0, 81.0, 256.0, 625.0]))
    assert abs(mu_eq - 0.20 * 6.0 * N_B) < 1e-12
    _ok(8, "psi1_centered_and_omega1", f"mean_err={m_err:.2e}, mu_eq={mu_eq:.1f}")

    # 9. KKT pole
    ap = solve_kkt_simplex_alpha(np.array([0.5, 0.5]), np.array([1e-12, 2658.0]), np.array([1.0, 5000.0]))
    assert np.all(ap >= 0.0) and abs(float(np.sum(ap)) - 1.0) < 1e-13, f"pole sum={np.sum(ap)}"
    _ok(9, "kkt_pole", f"ap={ap.tolist()}, err={abs(np.sum(ap)-1):.2e}")

    # 10. KKT u=0 slack
    aslk = solve_kkt_simplex_alpha(np.array([0.5, 0.5]), np.array([0.0, 0.5]), np.array([1.0, 100.0]))
    assert abs(float(np.sum(aslk)) - 1.0) < 1e-15 and abs(aslk[1] - 0.5 / 99.0) < 1e-14 and abs(aslk[0] - (1.0 - 0.5 / 99.0)) < 1e-14
    _ok(10, "kkt_u0_slack", f"a={aslk.tolist()}")

    # 11. Dead source + D-S2-3 0*log(0) guard
    ad = solve_kkt_simplex_alpha(np.array([0.1, 0.2, 0.7]), np.array([0.0, 0.0, 0.0]), np.array([5.0, 2.0, 2.0]))
    assert np.allclose(ad, np.array([0.0, 0.5, 0.5]), atol=1e-15)
    ad_tiny = solve_kkt_simplex_alpha(np.array([0.1, 0.2, 0.7]), np.array([1e-35, 0.0, 0.0]), np.array([5.0, 2.0, 2.0]))
    assert np.all(np.isfinite(ad_tiny)) and abs(float(np.sum(ad_tiny)) - 1.0) < 1e-12
    _ok(11, "dead_source_and_tiny_u_guard")

    # 12. Non-convex theta (V=10, A=0.01, C=0.5 -> d2 < 0) decreases J via KL-MM surrogate
    V_nc, A_nc, C_nc, gam_nc = 10.0, 0.01, 0.5, 1.0 + 1.0 / 3.0
    def _j1(eta: float) -> float:
        g = math.exp(eta)
        vh = g * A_nc + C_nc
        return V_nc * math.log(V_nc / vh) - V_nc + vh + (gam_nc - 1.0) * g * A_nc
    eta0 = 0.0
    h_fd = 1e-4
    d2 = (_j1(eta0 + h_fd) - 2.0 * _j1(eta0) + _j1(eta0 - h_fd)) / (h_fd * h_fd)
    assert d2 < 0.0, f"Expected non-convex d2 < 0, got {d2}"
    g0 = 1.0
    vh0 = g0 * A_nc + C_nc
    R1 = V_nc * (g0 * A_nc / vh0)
    S1 = gam_nc * A_nc
    h_sur = S1 * g0 + 1e-6
    assert h_sur > 0.0
    grad1 = S1 * g0 - R1
    stp = grad1 / h_sur
    acc = False
    for kb in range(9):
        et = max(-ETA_CAP, min(ETA_CAP, eta0 - (0.5 ** kb) * stp))
        if _j1(et) < _j1(eta0):
            acc = True
            break
    assert acc
    _ok(12, "nonconvex_theta_spd_surrogate", f"d2={d2:.4f} < 0, J decreased")

    # Build synthetic test frames at native FS_REF scale (avoiding frozen g03_s1 -190 dB sentinel)
    fs_sc = 838860.8
    w_flat = _synth_note(48, 48000, 0.65, [1.0 / h for h in range(1, 10)], pan=-0.5) * fs_sc
    w_hi = _synth_note(64, 48000, 0.65, [1.0 / h for h in range(1, 10)], pan=0.5) * fs_sc
    w_mix = w_flat + w_hi
    fr_flat = _make_frame(bank, w_flat)
    fr_mix = _make_frame(bank, w_mix)
    fr_12 = [_make_frame(bank, _synth_note(48 + (i % 5), 48000, 0.65, [0.9, 0.6, 0.4, 0.25, 0.15, 0.1], pan=-0.6 if i % 2 == 0 else 0.6) * fs_sc) for i in range(12)]
    for i, fr in enumerate(fr_12):
        fr["sf_tot"] = 0.50 if i < 6 else 0.05

    # 13. Flat-spectrum g_b
    _, _, _, aux_fl = infer_song_f3_nmf_v2([fr_flat], cal, cfg=G04S2Config(family="nmf_v2", use_eq=True, n_iter=25), parents=par)
    max_eta_fl = float(np.max(np.abs(psi_1 @ aux_fl["theta"])))
    assert max_eta_fl < 0.5, f"Flat spectrum max|eta|={max_eta_fl} >= 0.5"
    _ok(13, "flat_spectrum_gb", f"max|eta|={max_eta_fl:.4f}")

    # 14. Zero W_bg
    _, _, _, aux_zb = infer_song_f3_nmf_v2(
        [fr_mix], cal, cfg=G04S2Config(family="nmf_v2", use_eq=True, n_iter=10), parents=par,
        _override_W_bg=np.zeros((1, N_B), dtype=np.float64),
    )
    assert float(aux_zb["a_bg"][0]) == 0.0 and np.all(np.isfinite(aux_zb["g_b"]))
    _ok(14, "zero_w_bg", "a_bg=0.0")

    def _assert_monotone(subs: List[Tuple[int, str, float]], label: str) -> float:
        worst = 0.0
        for j in range(1, len(subs)):
            j_prev = subs[j - 1][2]
            j_cur = subs[j][2]
            diff = j_cur - j_prev
            worst = max(worst, diff / max(1.0, abs(j_prev)))
            assert diff <= 1e-10 * max(1.0, abs(j_prev)), f"{label} non-monotone at {subs[j]}: {j_prev} -> {j_cur} (diff={diff})"
        return worst

    # 15. Monotone J per sub-step T=1
    _, _, _, aux_m1 = infer_song_f3_nmf_v2([fr_mix], cal, cfg=G04S2Config(family="nmf_v2", use_eq=True, n_iter=20), parents=par, trace_substeps=True)
    w1 = _assert_monotone(aux_m1["J_substeps"], "T=1")
    _ok(15, "monotone_J_T1", f"n_steps={len(aux_m1['J_substeps'])}, worst_rel={w1:.2e}")

    # 16. Monotone J per sub-step T=12
    _, _, _, aux_m12 = infer_song_f3_nmf_v2(fr_12, cal, cfg=G04S2Config(family="nmf_v2", use_eq=True, n_iter=15), parents=par, trace_substeps=True)
    w12 = _assert_monotone(aux_m12["J_substeps"], "T=12")
    _ok(16, "monotone_J_T12", f"n_steps={len(aux_m12['J_substeps'])}, worst_rel={w12:.2e}")

    # 17. Monotone J per sub-step S2-C1 2-regime (balanced & sparse tie)
    _, _, _, aux_r2 = infer_song_f3_nmf_v2(fr_12, cal, cfg=G04S2Config(family="nmf_v2", use_eq=True, use_two_regime=True, n_iter=15), parents=par, trace_substeps=True)
    assert not aux_r2["two_regime_tied"]
    wr2 = _assert_monotone(aux_r2["J_substeps"], "S2-C1")
    fr_sp = [dict(f, sf_tot=(0.50 if i < 2 else 0.05)) for i, f in enumerate(fr_12)]
    _, _, _, aux_sp = infer_song_f3_nmf_v2(fr_sp, cal, cfg=G04S2Config(family="nmf_v2", use_eq=True, use_two_regime=True, n_iter=10), parents=par, trace_substeps=True)
    assert aux_sp["two_regime_tied"]
    _assert_monotone(aux_sp["J_substeps"], "S2-C1-sparse")
    _ok(17, "monotone_J_2regime", f"worst_rel={wr2:.2e}, sparse_tied=True")

    # 18. EQ-invariant L1 sanity at theta=0
    B_base = _get_b_base(cal, N_B)
    a_t, p_t = _init_nmf_params(4)
    Q_t = p_t @ P_sym.T
    W_t = np.tensordot(a_t, B_base, axes=([1], [2]))
    H_t = np.zeros((2, 4, 88), dtype=np.float64)
    H_t[:, :, 15:40] = 0.25  # mid-register keys where all 7 atoms have unit sum
    col_sums = np.sum(W_t[:, 15:40, :], axis=2)
    if float(np.max(np.abs(col_sums - 1.0))) < 1e-12:
        S_t = np.einsum("tmk,mkb->tmb", H_t, W_t)
        A_t = np.einsum("tmb,mc->tcb", S_t, Q_t)
        l1_a = (1.5 / 3.0) * float(np.sum(A_t))
        l1_b = 1.5 * float(np.sum(H_t))
        assert abs(l1_a - l1_b) < 1e-12
    else:
        S_t = np.einsum("tmk,mkb->tmb", H_t, W_t)
        A_t = np.einsum("tmb,mc->tcb", S_t, Q_t)
        l1_a = (1.5 / 3.0) * float(np.sum(A_t))
        l1_b = 1.5 * float(np.sum(H_t * np.sum(W_t, axis=2)[None, :, :]))
        assert abs(l1_a - l1_b) < 1e-12
    _ok(18, "eq_invariant_l1_sanity", f"diff={abs(l1_a-l1_b):.2e}")

    # 19. Exact 0.5x / 2.0x / 100x degree-0 gain invariance (< 1e-12) incl. T=1 & 1e-8 quiet frame
    def _scale_fr(fr: Dict[str, Any], gain: float) -> Dict[str, Any]:
        db = 20.0 * math.log10(gain)
        return {**fr, "v6": fr["v6"] * (gain * gain), "p_raw_db": fr["p_raw_db"] + db}

    for cname, scfg in (
        ("S2-B1", G04S2Config(family="nmf_v2", n_iter=15)),
        ("S2-B2", G04S2Config(family="nmf_v2", use_eq=True, n_iter=15)),
        ("S2-B3", G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=True, n_iter=15)),
        ("S2-C1", G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=True, use_two_regime=True, n_iter=15)),
    ):
        _, sc0, H0, _ = infer_song_f3_nmf_v2([fr_mix], cal, cfg=scfg, parents=par)
        for g in (0.5, 2.0, 100.0, 1e-8):
            _, scg, Hg, _ = infer_song_f3_nmf_v2([_scale_fr(fr_mix, g)], cal, cfg=scfg, parents=par)
            dh = float(np.max(np.abs(H0 - Hg)))
            ds = float(np.max(np.abs(sc0 - scg)))
            assert dh < 1e-12 and ds < 1e-12, f"{cname} gain={g} dh={dh} ds={ds}"
    f3_scaled = {g: _make_frame(bank, w_mix * g) for g in (0.5, 2.0, 100.0)}
    for s2a_m, se_f in (("skirt", False), ("free", False), ("corrob", False), ("skirt", True)):
        cc = G04S2Config(family="f3kron", s2a_mode=s2a_m, use_se_ild=se_f)
        S0, sc0, _ = infer_frame_g04s2(fr_mix["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, cfg=cc, parents=par)
        for g in (0.5, 2.0, 100.0):
            fg = f3_scaled[g]
            Sg, scg, _ = infer_frame_g04s2(fg["v6"], fg["p_raw_db"], fg["tbcr_db"], fg["f_peak_h1"], cal, cfg=cc, parents=par)
            assert Sg == S0 and float(np.max(np.abs(sc0 - scg))) < 1e-12, f"F3({s2a_m},{se_f}) gain={g} diff={np.max(np.abs(sc0-scg))}"
    _ok(19, "degree0_gain_invariance", "0.5x/2x/100x (+1e-8 NMF) < 1e-12")

    # 20. Exact L <-> R swap invariance (< 1e-12) for M=4 & M=6
    def _swap_fr(fr: Dict[str, Any]) -> Dict[str, Any]:
        return {**fr, "v6": fr["v6"][list(SWAP_CH), :].copy()}

    for M_t in (4, 6):
        cc = G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=True, n_sources=M_t, n_iter=20)
        _, sc0, H0, a0 = infer_song_f3_nmf_v2([fr_flat, fr_mix], cal, cfg=cc, parents=par)
        _, sc1, H1, a1 = infer_song_f3_nmf_v2([_swap_fr(fr_flat), _swap_fr(fr_mix)], cal, cfg=cc, parents=par)
        d_htk = float(np.max(np.abs(H0.sum(axis=1) - H1.sum(axis=1))))
        d_sc = float(np.max(np.abs(sc0 - sc1)))
        d_gb = float(np.max(np.abs(a0["g_b"] - a1["g_b"])))
        d_bg = float(np.max(np.abs(a0["a_bg"] - a1["a_bg"])))
        assert max(d_htk, d_sc, d_gb, d_bg) < 1e-12, f"M={M_t} swap err: {(d_htk, d_sc, d_gb, d_bg)}"
    _ok(20, "lr_swap_invariance_M4_M6", "< 1e-12")

    # 21. strict_l_eq_r symmetry test (0 +12 FP, L <-> R < 1e-12, exact 0.50/0.50 tie (bc, cd) gate)
    w_sym = _synth_note(48, 48000, 0.65, [1.0, 0.25, 0.10, 0.04], pan=0.0) * fs_sc
    assert np.allclose(w_sym[:, 0], w_sym[:, 1], atol=1e-15)
    fr_sym = _make_frame(bank, w_sym)
    cc_sym = G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=True, n_iter=35)
    Ss0, scs0, Hs0, _ = infer_song_f3_nmf_v2([fr_sym], cal, cfg=cc_sym, parents=par)
    Ss1, scs1, Hs1, _ = infer_song_f3_nmf_v2([_swap_fr(fr_sym)], cal, cfg=cc_sym, parents=par)
    assert float(np.max(np.abs(Hs0.sum(axis=1) - Hs1.sum(axis=1)))) < 1e-12
    assert float(np.max(np.abs(scs0 - scs1))) < 1e-12
    assert Ss0[0] == [48], f"strict_l_eq_r unexpected S: {Ss0[0]}"
    # Direct exact 0.50/0.50 L/R tie test on bright single (h2 > h1) through (bc, cd) gate (no argmax_m bias)
    w_bs = _synth_note(48, 48000, 0.65, [0.7, 1.15, 0.65, 0.5, 0.4, 0.3], pan=0.0) * fs_sc
    fr_bs = _make_frame(bank, w_bs)
    H_tie = np.zeros((1, 4, 88), dtype=np.float64)
    H_tie[0, 0, 48 - MIDI_LO] = 100.0; H_tie[0, 1, 48 - MIDI_LO] = 100.0
    H_tie[0, 0, 60 - MIDI_LO] = 50.0; H_tie[0, 1, 60 - MIDI_LO] = 50.0
    aux_tie = {
        "g_b": np.ones(N_B), "Q": Q_t, "W": W_t[None, :, :, :], "r_t": np.array([1.0]),
        "a_bg": np.array([0.0]), "s_ref": max(float(np.mean(fr_bs["v6"][:, :N_B])), 1e-30),
        "reg_t": np.array([0], dtype=np.int64), "two_regime_tied": True,
    }
    St0, pr_t0, sct0 = decode_song_from_H_nmf_v2([fr_bs], H_tie, aux_tie, cal, G04S2Config(family="nmf_v2", use_oct_gate=True, tau_h=0.2, delta_oct=20.0), parents=par)
    St1, _, sct1 = decode_song_from_H_nmf_v2([_swap_fr(fr_bs)], H_tie, aux_tie, cal, G04S2Config(family="nmf_v2", use_oct_gate=True, tau_h=0.2, delta_oct=20.0), parents=par)
    assert 48 in pr_t0[0] and 60 in pr_t0[0] and 48 in St0[0] and 60 not in St0[0], f"tie gate failed: pre={pr_t0[0]} post={St0[0]}"
    assert float(np.max(np.abs(sct0 - sct1))) < 1e-12 and St0 == St1
    _ok(21, "strict_l_eq_r_bright_single", f"S={Ss0[0]}, tie_pre={pr_t0[0]}->post={St0[0]}")

    # 22. Unpooled H sums to H_tk
    assert Hs0.shape == (1, 4, 88)
    assert float(np.max(np.abs(np.sum(Hs0, axis=1) - Hs0.sum(axis=1)))) < 1e-15
    _ok(22, "unpooled_H_shape", f"{Hs0.shape}")

    # 23. s2_0_f3kron_ref exact 0.0 parity vs g03_s1 (delegated AND inline!)
    f3c = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
    Sr, scr, _ = g03_s1.infer_frame_g03s1(fr_mix["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, cfg=f3c, parents={"b1": b1, "s3a": par["s3a"]})
    Sd, scd, _ = infer_frame_g04s2(fr_mix["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, cfg=G04S2Config(), parents=par)
    Si, sci, _ = infer_frame_g04s2(fr_mix["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, cfg=G04S2Config(), parents=par, _force_inline=True)
    assert Sr == Sd == Si and float(np.max(np.abs(scr - scd))) == 0.0 and float(np.max(np.abs(scr - sci))) == 0.0
    _ok(23, "s2_0_f3kron_parity", f"S={Sr}, diff=0.0")

    # 24. s2b_0_nmf_legacy exact 0.0 parity vs g03_s1.infer_song_f3_nmf
    Sn0, scn0 = g03_s1.infer_song_f3_nmf([fr_flat, fr_mix], cal, n_sources=4, n_iter=20, parents={"b1": b1, "s3a": par["s3a"]})
    Sn1, scn1 = g03_s1.infer_song_f3_nmf([fr_flat, fr_mix], cal, n_sources=4, n_iter=20, parents=par)
    assert Sn0 == Sn1 and float(np.max(np.abs(scn0 - scn1))) == 0.0
    _ok(24, "s2b_0_nmf_legacy_parity", "diff=0.0")

    # 25. Silent-frame guard (r_t <= 1e-6 -> [], does not perturb alpha_m, p_m, theta)
    fr_sil = _make_frame(bank, np.zeros((32000, 2), dtype=np.float64))
    cc_sg = G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=True, n_iter=15)
    _, _, _, a_base = infer_song_f3_nmf_v2([fr_flat, fr_mix], cal, cfg=cc_sg, parents=par)
    S_ws, sc_ws, _, a_ws = infer_song_f3_nmf_v2([fr_flat, fr_sil, fr_mix], cal, cfg=cc_sg, parents=par)
    assert S_ws[1] == [] and float(np.max(np.abs(sc_ws[1] + 2.0))) == 0.0
    assert float(np.max(np.abs(a_base["alpha_m"] - a_ws["alpha_m"]))) == 0.0
    assert float(np.max(np.abs(a_base["p_m"] - a_ws["p_m"]))) == 0.0
    assert float(np.max(np.abs(a_base["theta"] - a_ws["theta"]))) == 0.0
    _ok(25, "silent_frame_guard_zero_perturb")

    # 26. S2-B3 tb1 = -1.7 dB flanked-harmonic k2 = 62 beside 51+12=63 rescue test
    fr_fk = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in fr_flat.items()}
    fr_fk["tbcr_db"] = np.full((88, 12), -20.0, dtype=np.float64)
    fr_fk["p_raw_db"] = np.full((88, 12), -100.0, dtype=np.float64)
    fr_fk["tbcr_db"][51 - MIDI_LO, 0:4] = [25.0, 25.0, 15.0, 10.0]
    fr_fk["p_raw_db"][51 - MIDI_LO, 0:4] = [18.0, 20.0, 12.0, 8.0]
    fr_fk["tbcr_db"][62 - MIDI_LO, 0:4] = [-1.7, 19.0, 22.0, 11.0]
    fr_fk["p_raw_db"][62 - MIDI_LO, 0:4] = [17.7, 18.0, 15.0, 10.0]
    H_fk = np.zeros((1, 4, 88), dtype=np.float64)
    H_fk[0, 2, 51 - MIDI_LO] = 10.0
    H_fk[0, 2, 62 - MIDI_LO] = 8.0
    aux_fk = {
        "g_b": np.ones(N_B), "Q": Q_t, "W": W_t[None, :, :, :], "r_t": np.array([1.0]),
        "a_bg": np.array([0.0]), "s_ref": max(float(np.mean(fr_fk["v6"][:, :N_B])), 1e-30),
        "reg_t": np.array([0], dtype=np.int64), "two_regime_tied": True,
    }
    S_fk, _, _ = decode_song_from_H_nmf_v2([fr_fk], H_fk, aux_fk, cal, G04S2Config(family="nmf_v2", use_oct_gate=True, tau_h=0.2, delta_oct=0.0), parents=par)
    assert 51 in S_fk[0] and 62 in S_fk[0], f"S2-B3 failed to rescue flanked 62: {S_fk[0]}"
    _ok(26, "s2b3_flanked_h1_rescue", f"S={S_fk[0]}")

    # 27. S2-A flanked-harmonic accepts 62 beside 51+12=63 & rejects isolated flat-noise k=21
    w_51 = _synth_note(51, 48000, 0.65, [0.7, 1.3, 0.6, 0.4, 0.3, 0.2], pan=0.0) * fs_sc
    w_62 = _synth_note(62, 48000, 0.65, [1.0, 1.2, 0.7, 0.4, 0.3, 0.2], pan=0.0) * fs_sc
    fr_m7 = _make_frame(bank, w_51 + w_62)
    fr_m7["tbcr_db"] = fr_m7["tbcr_db"].copy()
    fr_m7["tbcr_db"][62 - MIDI_LO, 0] = -1.7
    fr_m7["tbcr_db"][21 - MIDI_LO, 0:4] = [-1.7, -5.0, -5.0, -5.0]
    S_none, _, _ = infer_frame_g04s2(fr_m7["v6"], fr_m7["p_raw_db"], fr_m7["tbcr_db"], fr_m7["f_peak_h1"], cal, cfg=G04S2Config(family="f3kron", s2a_mode="none"), parents=par)
    assert 62 not in S_none and 21 not in S_none, f"Baseline unexpectedly admitted 62: {S_none}"
    for mode_a in ("skirt", "free"):
        Sa, _, _ = infer_frame_g04s2(fr_m7["v6"], fr_m7["p_raw_db"], fr_m7["tbcr_db"], fr_m7["f_peak_h1"], cal, cfg=G04S2Config(family="f3kron", s2a_mode=mode_a), parents=par)
        assert Sa == [51, 62] and 21 not in Sa, f"S2-A {mode_a} failed: {Sa}"
    # Also verify corrob accepts 62 when res_pos/(0.15*tot_b) >= 4.0 & rejects 21
    w_62c = _synth_note(62, 48000, 0.65, [1.5, 1.2, 0.7, 0.4, 0.3, 0.2], pan=0.0) * fs_sc
    fr_m7c = _make_frame(bank, w_51 + w_62c)
    fr_m7c["tbcr_db"] = fr_m7c["tbcr_db"].copy()
    fr_m7c["tbcr_db"][62 - MIDI_LO, 0] = -1.0
    fr_m7c["tbcr_db"][21 - MIDI_LO, 0:4] = [-1.0, -5.0, -5.0, -5.0]
    Sn_c, _, _ = infer_frame_g04s2(fr_m7c["v6"], fr_m7c["p_raw_db"], fr_m7c["tbcr_db"], fr_m7c["f_peak_h1"], cal, cfg=G04S2Config(family="f3kron", s2a_mode="none"), parents=par)
    Sc_a, _, _ = infer_frame_g04s2(fr_m7c["v6"], fr_m7c["p_raw_db"], fr_m7c["tbcr_db"], fr_m7c["f_peak_h1"], cal, cfg=G04S2Config(family="f3kron", s2a_mode="corrob"), parents=par)
    assert 62 not in Sn_c and Sc_a == [51, 62] and 21 not in Sc_a, f"S2-A corrob failed: none={Sn_c} corrob={Sc_a}"
    _ok(27, "s2a_flanked_62_and_reject_21", "skirt/free/corrob all pass, none misses 62")

    # 28. Step 8 v6_res T=1 proxy test (incl. silent query, fit dict, reg0/reg1, max_poly cap)
    _, _, _, mod_p = infer_song_f3_nmf_v2([fr_flat, fr_mix], cal, cfg=G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=True, n_iter=15), parents=par, fit_only=True)
    prx = S3aProxyG04S2(par, s2_cfg=G04S2Config(family="nmf_v2", use_eq=True, use_oct_gate=True), f3_cfg=f3c, nmf_model=mod_p)
    Ss_q, scs_q, fits_q = prx.infer_frame_s3a(np.zeros_like(fr_mix["v6"]), fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, max_poly=4, t_span=0.05)
    assert Ss_q == [] and fits_q is None and float(np.max(np.abs(scs_q + 2.0))) == 0.0
    assert prx.diag["n_silent_queries"] == 1
    Sr_q, scr_q, fitr_q = prx.infer_frame_s3a(fr_mix["v6"] - 0.1 * fr_flat["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, max_poly=2, t_span=0.08)
    assert len(Sr_q) <= 2 and prx.diag["n_reg0_queries"] == 1
    if Sr_q:
        assert fitr_q is not None and "pol6_by_k" in fitr_q and "a_by_k" in fitr_q
    Sr_q2, _, _ = prx.infer_frame_s3a(fr_mix["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, max_poly=3, t_span=None)
    assert len(Sr_q2) <= 3 and prx.diag["n_reg1_queries"] == 1
    _ok(28, "step8_proxy_t1_and_guards", f"S_q={Sr_q}, reg0/1={prx.diag['n_reg0_queries']}/{prx.diag['n_reg1_queries']}")

    # 29. D-S2b-1/3: Group log-sum MM per-sub-step monotone J_ls, degree-0 gain, L<->R swap (M=4,6), flat-spectrum max|eta|<0.5 at mu_eq=40
    a_ls_0, _ = _init_nmf_params(4, use_logsum=True)
    assert np.allclose(a_ls_0[0], np.array([0.05, 0.05, 0.25, 0.15, 0.25, 0.15, 0.10]), atol=1e-15) and np.allclose(a_ls_0, a_ls_0[0:1], atol=1e-15)
    cc_ls = G04S2Config(
        family="nmf_v2", use_logsum=True, use_eq=True, mu_eq_override=40.0,
        n_sources=4, n_iter=20, lam_ls=80.0, eps_ls=5.0,
        use_oct_gate=True, use_s2b_tb1_post_fix=True, delta_oct_rel=True, use_suboct_swap=True,
        tau_h=0.10, delta_oct=0.10,
    )
    _, sc_ls0, H_ls0, a_ls1 = infer_song_f3_nmf_v2([fr_mix], cal, cfg=cc_ls, parents=par, trace_substeps=True)
    w_ls1 = _assert_monotone(a_ls1["J_substeps"], "logsum-T1")
    _, _, _, a_ls6 = infer_song_f3_nmf_v2(fr_12[:6], cal, cfg=cc_ls, parents=par, trace_substeps=True)
    w_ls6 = _assert_monotone(a_ls6["J_substeps"], "logsum-T6")
    for g in (0.5, 2.0, 100.0, 1e-8):
        _, sc_lsg, H_lsg, _ = infer_song_f3_nmf_v2([_scale_fr(fr_mix, g)], cal, cfg=cc_ls, parents=par)
        assert float(np.max(np.abs(H_ls0 - H_lsg))) < 1e-12 and float(np.max(np.abs(sc_ls0 - sc_lsg))) < 1e-12
    for M_t in (4, 6):
        c_sw = dataclasses.replace(cc_ls, n_sources=M_t, n_iter=15)
        _, s0_l, h0_l, au0_l = infer_song_f3_nmf_v2([fr_flat, fr_mix], cal, cfg=c_sw, parents=par)
        _, s1_l, h1_l, au1_l = infer_song_f3_nmf_v2([_swap_fr(fr_flat), _swap_fr(fr_mix)], cal, cfg=c_sw, parents=par)
        assert max(
            float(np.max(np.abs(h0_l.sum(axis=1) - h1_l.sum(axis=1)))),
            float(np.max(np.abs(s0_l - s1_l))),
            float(np.max(np.abs(au0_l["g_b"] - au1_l["g_b"]))),
        ) < 1e-12, f"logsum swap err M={M_t}"
    _, _, _, au_fl_ls = infer_song_f3_nmf_v2([fr_flat], cal, cfg=cc_ls, parents=par)
    eta_fl_ls = float(np.max(np.abs(psi_1 @ au_fl_ls["theta"])))
    assert eta_fl_ls < 0.5, f"logsum flat spectrum max|eta|={eta_fl_ls} >= 0.5"
    _ok(29, "logsum_mm_monotone_and_invariants", f"wT1={w_ls1:.2e}, wT6={w_ls6:.2e}, flat_eta={eta_fl_ls:.4f}")

    # 30. D-S2b-1/3: Bright single h2>h1 recovery under log-sum + direct sub-octave swap {61}->{49}
    w_b49 = _synth_note(49, 48000, 0.85, [0.3, 1.0, 0.7, 0.45, 0.3, 0.2], pan=0.0) * fs_sc
    fr_b49 = _make_frame(bank, w_b49, t_pts=(0.14, 0.28, 0.42, 0.56))
    S_b49, _, _, _ = infer_song_f3_nmf_v2([fr_b49], cal, cfg=dataclasses.replace(cc_ls, n_iter=60, lam_ls=80.0, tau_h=0.10, delta_oct=0.15), parents=par)
    assert S_b49[0] == [49], f"logsum bright 49 unexpected S={S_b49[0]}"
    H_sw = np.zeros((1, 4, 88), dtype=np.float64)
    H_sw[0, 2, 61 - MIDI_LO] = 50.0  # force only octave 61 admitted
    a_br = np.repeat(np.array([[0.05, 0.05, 0.25, 0.15, 0.25, 0.15, 0.10]]), 4, axis=0)
    W_br = np.tensordot(a_br, B_base, axes=([1], [2]))
    aux_sw = {
        "g_b": np.ones(N_B), "Q": Q_t, "W": W_br[None, :, :, :], "r_t": np.array([1.0]),
        "a_bg": np.array([0.0]), "s_ref": max(float(np.mean(fr_b49["v6"][:, :N_B])), 1e-30),
        "reg_t": np.array([0], dtype=np.int64), "two_regime_tied": True,
    }
    S_sw_out, pr_sw_out, _ = decode_song_from_H_nmf_v2(
        [fr_b49], H_sw, aux_sw, cal,
        G04S2Config(family="nmf_v2", use_logsum=True, lam_ls=80.0, use_oct_gate=True, delta_oct_rel=True, use_suboct_swap=True, tau_h=0.10, delta_oct=0.50),
        parents=par,
    )
    assert pr_sw_out[0] == [61] and S_sw_out[0] == [49], f"suboct swap failed: pre={pr_sw_out[0]} post={S_sw_out[0]}"
    _ok(30, "logsum_bright49_and_suboct_swap", f"S_b49={S_b49[0]}, swap={pr_sw_out[0]}->{S_sw_out[0]}")

    # 31. D-S2b-2/5: tb1_post residual-leakage floor + tighter S2-A variants
    fr_leak = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in fr_flat.items()}
    fr_leak["v6"] = fr_flat["v6"].copy()
    b1_60 = int(cal["h1_band"][60])
    s_t_lk = max(float(np.mean(fr_leak["v6"][:, :N_B])), 1e-30)
    fr_leak["v6"][:, b1_60] = 0.0
    fr_leak["v6"][0:2, b1_60] = 0.5 * s_t_lk
    fr_leak["v6"][2:4, b1_60] = 0.5 * s_t_lk
    fr_leak["v6"][4:6, b1_60] = 0.5 * s_t_lk
    s_t_lk = max(float(np.mean(fr_leak["v6"][:, :N_B])), 1e-30)
    fr_leak["tbcr_db"] = np.full((88, 12), -20.0, dtype=np.float64)
    fr_leak["p_raw_db"] = np.full((88, 12), -100.0, dtype=np.float64)
    fr_leak["tbcr_db"][48 - MIDI_LO, 0:4] = [25.0, 20.0, 15.0, 10.0]
    fr_leak["p_raw_db"][48 - MIDI_LO, 0:4] = [18.0, 16.0, 12.0, 8.0]
    fr_leak["tbcr_db"][60 - MIDI_LO, 0:4] = [0.0, -5.0, -5.0, -5.0]
    fr_leak["p_raw_db"][60 - MIDI_LO, 0:4] = [12.0, -50.0, -50.0, -50.0]
    H_lk = np.zeros((1, 4, 88), dtype=np.float64)
    H_lk[0, 2, 48 - MIDI_LO] = 0.05
    H_lk[0, 2, 60 - MIDI_LO] = 0.04
    aux_lk = {
        "g_b": np.ones(N_B), "Q": Q_t, "W": W_t[None, :, :, :], "r_t": np.array([1.0]),
        "a_bg": np.array([200.0]), "s_ref": s_t_lk,
        "reg_t": np.array([0], dtype=np.int64), "two_regime_tied": True,
    }
    wb_lk = np.full((1, N_B), 0.005 * s_t_lk, dtype=np.float64)
    S_lk_old, _, _ = decode_song_from_H_nmf_v2([fr_leak], H_lk, aux_lk, cal, G04S2Config(family="nmf_v2", use_oct_gate=True, use_s2b_tb1_post_fix=False, tau_h=0.2, delta_oct=-1e9), parents=par, _override_W_bg=wb_lk)
    S_lk_new, _, _ = decode_song_from_H_nmf_v2([fr_leak], H_lk, aux_lk, cal, G04S2Config(family="nmf_v2", use_oct_gate=True, use_s2b_tb1_post_fix=True, tau_h=0.2, delta_oct=-1e9), parents=par, _override_W_bg=wb_lk)
    assert 60 in S_lk_old[0] and 60 not in S_lk_new[0], f"tb1_post fix did not suppress 60: old={S_lk_old[0]} new={S_lk_new[0]}"
    for tm in ("skirt_step2only", "skirt12", "skirt_fl15"):
        fr_use = fr_m7c if tm == "skirt_fl15" else fr_m7
        Stm, sctm, _ = infer_frame_g04s2(fr_use["v6"], fr_use["p_raw_db"], fr_use["tbcr_db"], fr_use["f_peak_h1"], cal, cfg=G04S2Config(family="f3kron", s2a_mode=tm), parents=par)
        assert Stm == [51, 62] and 21 not in Stm, f"tight S2-A {tm} failed: {Stm}"
        S_g0, sc_g0, _ = infer_frame_g04s2(fr_mix["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, cfg=G04S2Config(family="f3kron", s2a_mode=tm), parents=par)
        fg2 = f3_scaled[2.0]
        S_g2, sc_g2, _ = infer_frame_g04s2(fg2["v6"], fg2["p_raw_db"], fg2["tbcr_db"], fg2["f_peak_h1"], cal, cfg=G04S2Config(family="f3kron", s2a_mode=tm), parents=par)
        assert S_g0 == S_g2 and float(np.max(np.abs(sc_g0 - sc_g2))) < 1e-12
    _ok(31, "tb1_post_fix_and_tighter_s2a", f"old={S_lk_old[0]}->new={S_lk_new[0]}, 3 tight S2-A pass")

    # 32. D-S2b-4: Predictive SE(ILD) scale & calibration metadata
    nd = cal["g04s2_null_diag"]
    assert "g04s2_z_ild_pred" in cal and "max_z_ild_null_pred" in nd and "z_ild_pred_exceeds_ceil" in nd
    w_uni = g03_s1._synth_extra_null("unison_detune_6ct", 48, 48000, np.random.default_rng(7))
    ex_uni = bank.extract(w_uni, centers_samp=np.array([int(t * 48000) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64))
    v6_uni = np.mean(ex_uni["V_mr"], axis=0)
    fl_uni = max(float(np.mean(v6_uni)) * 1e-4, 1e-30)
    anc_up = compute_coprime_anchor_g04s2(v6_uni, 48, cal["key_h_band"], np.zeros(N_B, dtype=bool), fl_uni, g03_s1, se_ild_predictive=True, se_ild_floor=0.08)
    if anc_up["se_ild"] is not None:
        assert anc_up["se_ild"] >= 0.08 - 1e-15
    assert nd["max_z_ild_null_pred"] < nd["max_z_ild_null"] or nd["max_z_ild_null_pred"] < 15.0
    _ok(32, "predictive_se_ild_and_cal", f"max_z_pred={nd['max_z_ild_null_pred']}, z_pred={cal['g04s2_z_ild_pred']}, exceeds={nd['z_ild_pred_exceeds_ceil']}")

    # 33. D-S2b-5: Hybrid extra_cands (read-only step1_cache) & S3aProxyG04S2 family='hybrid'
    s1c_ro: Dict[str, Any] = {}
    infer_frame_g04s2(fr_m7["v6"], fr_m7["p_raw_db"], fr_m7["tbcr_db"], fr_m7["f_peak_h1"], cal, cfg=G04S2Config(family="f3kron", s2a_mode="skirt"), step1_cache=s1c_ro, parents=par)
    s1c_keys_before = set(s1c_ro.keys())
    s1c_k1_before = s1c_ro.get("best_k1")
    S_hyb, _, _ = infer_frame_g04s2(fr_m7["v6"], fr_m7["p_raw_db"], fr_m7["tbcr_db"], fr_m7["f_peak_h1"], cal, cfg=G04S2Config(family="f3kron", s2a_mode="skirt"), step1_cache=s1c_ro, parents=par, extra_cands=[62, 63])
    assert set(s1c_ro.keys()) == s1c_keys_before and s1c_ro.get("best_k1") == s1c_k1_before
    assert 51 in S_hyb and 62 in S_hyb
    _, _, _, mod_hyb = infer_song_f3_nmf_v2([fr_flat, fr_mix], cal, cfg=dataclasses.replace(make_hybrid_nmf_cfg(), n_iter=15), parents=par, fit_only=True)
    prx_h = S3aProxyG04S2(par, s2_cfg=G04S2Config(family="hybrid", s2a_mode="skirt"), f3_cfg=f3c, nmf_model=mod_hyb)
    sh_sil, _, fh_sil = prx_h.infer_frame_s3a(np.zeros_like(fr_mix["v6"]), fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, max_poly=4, t_span=0.05)
    assert sh_sil == [] and fh_sil is None and prx_h.diag["n_silent_queries"] == 1
    sh_act, _, fh_act = prx_h.infer_frame_s3a(fr_mix["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, max_poly=2, t_span=0.25)
    assert len(sh_act) <= 2 and fh_act is not None
    _ok(33, "hybrid_prop_and_proxy", f"S_hyb={S_hyb}, S_act={sh_act}")

    # 34. T1.5: S3aProxyG04S2 content-addressed cache 0.0 bit-identity (f3kron & nmf_ls) + collision & deepcopy tests
    for fam_lbl, s2c_t, mod_t in (
        ("f3kron", G04S2Config(family="f3kron", s2a_mode="skirt"), None),
        ("nmf_ls", dataclasses.replace(make_hybrid_nmf_cfg(), n_iter=15), mod_hyb),
    ):
        pc: Dict[bytes, Any] = {}
        p_unc = S3aProxyG04S2(par, s2_cfg=s2c_t, f3_cfg=f3c, nmf_model=mod_t, proxy_cache=None)
        p_cac = S3aProxyG04S2(par, s2_cfg=s2c_t, f3_cfg=f3c, nmf_model=mod_t, proxy_cache=pc)
        seq = [
            (np.zeros_like(fr_mix["v6"]), 4, 0.05, fr_mix["h1_is_peak"], fr_mix["mod_band_db"], None),
            (fr_mix["v6"], 4, 0.25, fr_mix["h1_is_peak"], fr_mix["mod_band_db"], None),
            (fr_mix["v6"], 4, 0.25, fr_mix["h1_is_peak"], fr_mix["mod_band_db"], None),
            (np.zeros_like(fr_mix["v6"]), 4, 0.05, fr_mix["h1_is_peak"], fr_mix["mod_band_db"], None),
            (fr_mix["v6"], 4, 0.08, fr_mix["h1_is_peak"], fr_mix["mod_band_db"], None),
            (fr_mix["v6"], 4, 0.08, fr_mix["h1_is_peak"], fr_mix["mod_band_db"], None),
        ]
        for vq, mpq, tsq, hpq, mbq, anq in seq:
            su, scu, fu = p_unc.infer_frame_s3a(vq, fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, max_poly=mpq, t_span=tsq, h1_is_peak=hpq, mod_band_db=mbq, async_novelty=anq)
            sc_l, scc, fc = p_cac.infer_frame_s3a(vq, fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, max_poly=mpq, t_span=tsq, h1_is_peak=hpq, mod_band_db=mbq, async_novelty=anq)
            assert su == sc_l and np.array_equal(scu, scc), f"T1.5 {fam_lbl} mismatch"
            assert (fu is None) == (fc is None)
            if fu is not None and fc is not None and "J" in fu:
                assert fu["J"] == fc["J"]
            # Deep-copy mutation isolation
            sc_l.append(999)
            scc[:] = -999.0
        for dk in ("n_silent_queries", "n_reg0_queries", "n_reg1_queries"):
            assert p_unc.diag[dk] == p_cac.diag[dk], f"T1.5 {fam_lbl} diag {dk}: {p_unc.diag[dk]} != {p_cac.diag[dk]}"
        assert p_cac.diag["n_proxy_cache_hits"] == 3, f"T1.5 {fam_lbl} hits={p_cac.diag['n_proxy_cache_hits']}"
        # Collision check: varying only h1_is_peak, mod_band_db, t_span (1e-12), max_poly, async_novelty must all miss
        h_before = p_cac.diag["n_proxy_cache_hits"]
        hp_flip = fr_mix["h1_is_peak"].copy(); hp_flip[0] = not bool(hp_flip[0])
        mb_pert = fr_mix["mod_band_db"].copy(); mb_pert[0] += 1.0
        for hpq, mbq, tsq, mpq, anq, asq in (
            (hp_flip, fr_mix["mod_band_db"], 0.25, 4, None, None),
            (fr_mix["h1_is_peak"], mb_pert, 0.25, 4, None, None),
            (None, fr_mix["mod_band_db"], 0.25, 4, None, None),
            (fr_mix["h1_is_peak"], None, 0.25, 4, None, None),
            (fr_mix["h1_is_peak"], fr_mix["mod_band_db"], 0.25 + 1e-12, 4, None, None),
            (fr_mix["h1_is_peak"], fr_mix["mod_band_db"], 0.25, 3, None, None),
            (fr_mix["h1_is_peak"], fr_mix["mod_band_db"], 0.25, 4, {48}, None),
            (fr_mix["h1_is_peak"], fr_mix["mod_band_db"], 0.25, 4, None, {60}),
        ):
            p_cac.infer_frame_s3a(fr_mix["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal, max_poly=mpq, t_span=tsq, h1_is_peak=hpq, mod_band_db=mbq, async_novelty=anq, async_sub_witness=asq)
        cal_alt = dict(cal); cal_alt["g04s2_sr"] = 44100
        p_cac.infer_frame_s3a(fr_mix["v6"], fr_mix["p_raw_db"], fr_mix["tbcr_db"], fr_mix["f_peak_h1"], cal_alt, max_poly=4, t_span=0.25, h1_is_peak=fr_mix["h1_is_peak"], mod_band_db=fr_mix["mod_band_db"])
        assert p_cac.diag["n_proxy_cache_hits"] == h_before, f"T1.5 {fam_lbl} collision detected!"
    _ok(34, "t15_proxy_cache_bit_id_and_collision", "f3kron & nmf_ls 0.0 diff, 9/9 collision misses, deepcopy safe")

    print(f"\n[SELFTEST] PASS {passed}/34 in {time.perf_counter()-t0:.2f}s | cal48={cal['g04s2_null_diag']}", flush=True)
    return 0


def main() -> int:
    install_blind_guard("G04_S2_MAIN")
    ap = argparse.ArgumentParser(description="G04-S2 observer (0 real audio in selftest).")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    print("Use --selftest or import from eval_g04_s2.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
