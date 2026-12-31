#!/usr/bin/env python3
"""`G06-S1R` Solver Variants (`F1/F2/F3`), Residual Complement (`S1R-RC`) & Principle 8 (`S1R-P8-G`).

Implements `studies/G06_S1R_matched_res/G06_S1R_PROTOCOL.md v1.2` (`sections 3-4`, `E89-G1..G10`):
- `13` total arms:
  - `S1R-0`     : Frozen `F3_SKIRT` on `MultiResParsevalBankS3` (`M = 3`, `ev4`, exact `S1-0` parity).
  - `S1R-0-cal` : Frozen `F3_SKIRT` on `S3SCMMatchedBank` (`M = 5`, `v6` SCM round-trip).
  - `S1R-A/C/D` : Verbatim frozen `solve_s1_a/c/d` on `S3SCMMatchedBank` (`m_core = 3`).
  - `S1R-C-f1`, `S1R-C-f2`, `S1R-C-f3` : Single-factor upstream bug fixes on `S1R-C`.
  - `S1R-C-fix`, `S1R-A-fix`, `S1R-D-fix` : Bundled upstream fixes (`F1/F2/F3` on `C`; `F1/F3` on `A/D`).
  - `S1R-RC`    : Frozen `S1R-0` backbone + physics-gated `S1R-C-fix` additions (never drops `S1R-0`).
  - `S1R-P8-G`  : Disjoint non-causal Principle 8 layer (`measured_only == S1R-0` `0.0` diff + `G_rec_p12`).
- Reuses frozen `studies/G06_S1_upstream_rep/g06_s1_solvers.py` (`sv`) helpers verbatim with zero edits.
- Enforces `[M-S1R-R2-N1..N3]`, `[P-S1R-R2-N1..N2]`, `[Mu-S1R-R2-N1..N3]`, `E89-G3` (`orig_P` in `S1R-A-fix`),
  and `E89-G10` (adaptive tie-preserving equal-mass `M = 10` `ece_tie`).
- Pure import (`AST top_expr == []`), LF `cr = 0`, trailing LF, `0` literal at-signs (`np.matmul`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO_97 = 12
MIDI_HI_97 = 108
N_KEYS_97 = 97
MIDI_LO_88 = 21
N_KEYS_88 = 88
N_HARM_MAX = 9
F_MAX_HZ = 12800.0

ALL_S1R_ARMS: Tuple[str, ...] = (
    "S1R-0", "S1R-0-cal",
    "S1R-A", "S1R-C", "S1R-D",
    "S1R-C-f1", "S1R-C-f2", "S1R-C-f3",
    "S1R-C-fix", "S1R-A-fix", "S1R-D-fix",
    "S1R-RC",
    "S1R-P8-G",
)
CORE_S1R_ARMS: Tuple[str, ...] = ("S1R-A", "S1R-C", "S1R-D")
LOCAL_NONBASE_ARMS: Tuple[str, ...] = (
    "S1R-A", "S1R-C", "S1R-D",
    "S1R-C-f1", "S1R-C-f2", "S1R-C-f3",
    "S1R-C-fix", "S1R-A-fix", "S1R-D-fix",
    "S1R-RC",
)
PURE_SCM_ARMS: Tuple[str, ...] = (
    "S1R-A", "S1R-C", "S1R-D",
    "S1R-C-f1", "S1R-C-f2", "S1R-C-f3",
    "S1R-C-fix", "S1R-A-fix", "S1R-D-fix",
)
G04_BACKED_ARMS: Tuple[str, ...] = ("S1R-0", "S1R-0-cal", "S1R-RC", "S1R-P8-G")


# ---------------------------------------------------------------------------
# Shared `F1`, `F2`, `F3` & Scalar `2x2` PSD Helpers (`c^0`, `L <-> R`)
# ---------------------------------------------------------------------------
def _p_env4(P_arr: np.ndarray, valid: np.ndarray, lo_ki: int) -> float:
    """`F3`: `max_{hi in 0..3: valid[lo_ki, hi]} P_arr[lo_ki, hi]`, fallback `P_arr[lo_ki, 0]`."""
    best = -1.0
    for hi in range(4):
        if bool(valid[lo_ki, hi]):
            v = float(P_arr[lo_ki, hi])
            if v > best:
                best = v
    if best < 0.0:
        return float(P_arr[lo_ki, 0])
    return best


def _n_h_hit(snr_arr: np.ndarray, valid: np.ndarray, is_pk: np.ndarray, ki: int) -> int:
    """Count harmonics `hi in 0..8` with `valid`, `snr >= 6.0 dB`, and (`hi == 0` or `is_pk`)."""
    cnt = 0
    for hi in range(N_HARM_MAX):
        if bool(valid[ki, hi]) and float(snr_arr[ki, hi]) >= 6.0 and (hi == 0 or bool(is_pk[ki, hi])):
            cnt += 1
    return cnt


def _f1_applies(ki: int, k_midi: int, valid: np.ndarray, f0_97: np.ndarray, f_nyq: float) -> bool:
    """`F1` applicability: `k_midi >= 84`, `valid[ki, 1]`, and `2 * f0 < min(f_nyq, 12800.0)`."""
    return bool(k_midi >= 84 and bool(valid[ki, 1]) and (2.0 * float(f0_97[ki]) < min(float(f_nyq), F_MAX_HZ)))


def _f1_fails(
    ki: int, k_midi: int, snr_arr: np.ndarray, valid: np.ndarray,
    is_pk: np.ndarray, f0_97: np.ndarray, f_nyq: float,
) -> bool:
    """Return `True` iff `F1` applies and `_n_h_hit < 2`."""
    if not _f1_applies(ki, k_midi, valid, f0_97, f_nyq):
        return False
    return _n_h_hit(snr_arr, valid, is_pk, ki) < 2


def _rank_f2(
    ki: int, snr0: np.ndarray, P_tot: np.ndarray, valid: np.ndarray,
    is_pk: np.ndarray, frame_p_max: float,
) -> float:
    """`F2` degree-`0` comb/power shortlist rank (`v1.2 section 3`, `L84`)."""
    comb = 0.0
    p_comb4 = 0.0
    for hi in range(4):
        if not bool(valid[ki, hi]):
            continue
        p_comb4 += float(P_tot[ki, hi])
        sn = float(snr0[ki, hi])
        if sn >= 6.0 and (hi == 0 or bool(is_pk[ki, hi])):
            comb += ((float(hi + 1)) ** (-0.75)) * min(sn, 25.0)
    ratio = max(p_comb4 / max(float(frame_p_max), 1e-300), 1e-6)
    p_term = 4.0 * max(0.0, math.log10(ratio) + 6.0)
    return comb + p_term + (2.0 if bool(is_pk[ki, 0]) else 0.0)


def _project_psd_2x2_scalar(c00: float, c11: float, c01: complex) -> Tuple[float, float, complex]:
    """Exact scalar counterpart of `sv._project_psd_2x2_batch` (`c^2`, `L <-> R` equivariant)."""
    tr = c00 + c11
    diff = c00 - c11
    abs2 = c01.real * c01.real + c01.imag * c01.imag
    disc = math.sqrt(max(diff * diff + 4.0 * abs2, 0.0))
    l2 = 0.5 * (tr - disc)
    if l2 >= 0.0:
        return c00, c11, c01
    l1p = max(0.5 * (tr + disc), 0.0)
    l2p = 0.0
    s_new = l1p + l2p
    d_new = ((l1p - l2p) / disc) if disc > 0.0 else 0.0
    return 0.5 * (s_new + d_new * diff), 0.5 * (s_new - d_new * diff), d_new * c01


# ---------------------------------------------------------------------------
# `S1R-A-fix` (Exact mirror of `sv.solve_s1_a` with `F1` & `F3` on `orig_P`)
# ---------------------------------------------------------------------------
def solve_s1r_a_fix(
    ex_s3: Dict[str, Any],
    geom: Any,
    fe: Any,
    sv: Any,
    use_f1: bool = True,
    use_f3: bool = True,
    max_poly: int = 16,
) -> Dict[str, Any]:
    """`S1R-A-fix`: `sv.solve_s1_a` (`ex4=None, is_short=False`) + `F1` (`snr_r`) + `F3` (`orig_P`, `E89-G3`)."""
    scores = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    p_ref = float(ex_s3["p_ref"])
    valid = ex_s3["valid"]
    P_orig = ex_s3["P_tot"]
    frame_p_max = float(np.max(P_orig[valid])) if (p_ref > 0.0 and np.any(valid)) else 0.0
    if p_ref <= 0.0 or frame_p_max <= 1e-6 * p_ref:
        return {
            "scores": scores, "selected": [], "proj": {}, "cand_res": [],
            "res_LL": np.zeros_like(P_orig), "res_RR": np.zeros_like(P_orig),
            "res_LR": np.zeros_like(ex_s3["C_LR"]), "frame_p_max": frame_p_max,
            "is_short": False,
        }

    rLL = ex_s3["C_LL"].copy()
    rRR = ex_s3["C_RR"].copy()
    rLR = ex_s3["C_LR"].copy()
    bLL, bRR, bLR = ex_s3["B_LL"], ex_s3["B_RR"], ex_s3["B_LR"]
    is_pk_0 = ex_s3["is_pk"]

    orig_LL, orig_RR, orig_LR = rLL.copy(), rRR.copy(), rLR.copy()
    orig_P = orig_LL + orig_RR
    f_nyq = float(ex_s3["f_nyq"])
    f0_97 = ex_s3["f0_97"]
    v_idx = np.nonzero(valid)
    h_wt = geom.h_wt

    def _compute_snr_res() -> np.ndarray:
        out = np.full((N_KEYS_97, N_HARM_MAX), -100.0, dtype=np.float64)
        out[v_idx] = fe.snr_sp_2x2_batch(
            rLL[v_idx], rRR[v_idx], rLR[v_idx],
            bLL[v_idx], bRR[v_idx], bLR[v_idx],
            p_ref=p_ref,
        )
        return out

    selected: List[int] = []
    sel_set: Set[int] = set()
    sel_scores: Dict[int, float] = {}
    proj_map: Dict[int, Tuple[float, float, complex, float]] = {}
    sub_recs: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    tau_score = 4.2

    for _step in range(max_poly):
        snr_r = _compute_snr_res()
        res_P = rLL + rRR
        elig_list: List[Tuple[float, int, Tuple[float, float, complex, float]]] = []
        for ki in range(N_KEYS_97):
            k_midi = MIDI_LO_97 + ki
            if k_midi in sel_set or not valid[ki, 0]:
                continue
            sn1 = float(snr_r[ki, 0])
            p1 = float(res_P[ki, 0])
            p1_o = float(orig_P[ki, 0])
            dr1 = p1 / max(frame_p_max, 1e-300)
            pk1 = bool(is_pk_0[ki, 0])

            if k_midi < 21:
                odd_h = sum(1 for hi in (2, 4, 6) if valid[ki, hi] and bool(is_pk_0[ki, hi]) and res_P[ki, hi] >= 2e-3 * frame_p_max and (float(res_P[ki, hi]) / max(float(orig_P[ki, hi]), 1e-300)) >= 0.45)
                evn_h = sum(1 for hi in (1, 3, 5) if valid[ki, hi] and bool(is_pk_0[ki, hi]) and res_P[ki, hi] >= 2e-3 * frame_p_max)
                h12_clean = (sn1 >= 10.0 and pk1) or (valid[ki, 1] and bool(is_pk_0[ki, 1]) and float(snr_r[ki, 1]) >= 10.0)
                if odd_h < 2 or (odd_h + evn_h) < 4 or not h12_clean:
                    continue
                if dr1 < 5e-4 and float(np.max(res_P[ki, 1:4])) < 5e-3 * frame_p_max:
                    continue
            elif k_midi >= 96:
                if not pk1 or sn1 < 12.5 or dr1 < 8e-4:
                    continue
                if p1_o > 0.0 and (p1 / p1_o) < 0.25:
                    continue
                if use_f1 and _f1_fails(ki, k_midi, snr_r, valid, is_pk_0, f0_97, f_nyq):
                    continue
            else:
                if not pk1 and k_midi >= 45:
                    continue
                if k_midi < 45 and not (pk1 or (valid[ki, 1] and bool(is_pk_0[ki, 1]) and valid[ki, 2] and bool(is_pk_0[ki, 2]))):
                    continue
                tau_h1 = 6.0 if k_midi < 48 else 6.2
                if sn1 < tau_h1 or dr1 < 1.5e-4:
                    continue
                if sv._is_hann_sidelobe_ghost(ki, orig_P, is_pk_0, valid, f0_97, geom.L_kh):
                    continue
                p_h24 = float(np.max(res_P[ki, 1:4])) if np.any(valid[ki, 1:4]) else 0.0
                if k_midi < 48 and sn1 >= 12.0 and (k_midi + 12) not in sel_set:
                    min_h1_frac = 0.005
                else:
                    min_h1_frac = 0.015 if k_midi < 36 else 0.045
                if p_h24 > 0.0 and p1 < min_h1_frac * p_h24:
                    continue
                if (k_midi + 12) in sel_set and (p1 / max(p1_o, 1e-300)) < 0.55:
                    continue
                n_h_hit = _n_h_hit(snr_r, valid, is_pk_0, ki)
                if use_f1 and k_midi >= 84:
                    if _f1_applies(ki, k_midi, valid, f0_97, f_nyq) and n_h_hit < 2:
                        continue
                elif k_midi < 84 and n_h_hit < 2 and sn1 < 15.0:
                    continue
                odd_hit = sum(1 for hi in (2, 4, 6) if valid[ki, hi] and snr_r[ki, hi] >= 6.5 and bool(is_pk_0[ki, hi]))
                if (k_midi + 12) in sel_set and odd_hit < 1 and sn1 < 12.0:
                    continue

            proj_k = sv._estimate_key_projector(rLL, rRR, rLR, is_pk_0, valid, snr_r, ki, p_ref, skip_h1=((k_midi - 12) in sel_set))
            proj_h1 = sv._rank1_principal_2x2(float(orig_LL[ki, 0]), float(orig_RR[ki, 0]), complex(orig_LR[ki, 0]))
            shadow_pen = 0.0
            is_shadow = False
            for off, h_rat in sv.ALL_HARM_SHADOW_OFFSETS:
                lo_k = k_midi - off
                if lo_k in sel_set and lo_k in proj_map:
                    is_shadow = True
                    plo = proj_map[lo_k]
                    lo_ki = lo_k - MIDI_LO_97
                    plo_h1 = sv._rank1_principal_2x2(float(orig_LL[lo_ki, 0]), float(orig_RR[lo_ki, 0]), complex(orig_LR[lo_ki, 0]))
                    ds = min(
                        sv._stokes_dist_itd(plo[0], plo[1], plo[2], proj_k[0], proj_k[1], proj_k[2], h_rat),
                        sv._stokes_dist_itd(plo_h1[0], plo_h1[1], plo_h1[2], proj_h1[0], proj_h1[1], proj_h1[2], h_rat),
                    )
                    frac_rem = p1 / max(p1_o, 1e-300)
                    if (lo_k - 12) in sel_set or (lo_k - 24) in sel_set:
                        roe_v = 0.0
                    else:
                        roe_lo, _, _ = fe.compute_r_oe_from_powers(orig_P[lo_ki], valid[lo_ki], float(f0_97[lo_ki]), f_nyq, p_ref)
                        roe_v = float(roe_lo) if roe_lo is not None else 0.0
                    d_ild = 0.5 * abs((plo[0] - plo[1]) - (proj_k[0] - proj_k[1]))
                    if ds < 0.18 and not (off == 12 and roe_v > 0.65 and frac_rem > 0.22):
                        shadow_pen = max(shadow_pen, 100.0)
                    elif frac_rem < 0.15:
                        shadow_pen = max(shadow_pen, 100.0)
                    elif (h_rat >= 5 or (h_rat == 4 and (lo_k - 12) in sel_set)) and (ds < 0.26 or d_ild < 0.14) and (frac_rem < 0.45 or p1_o < 0.25 * float(orig_P[lo_ki, 0])):
                        shadow_pen = max(shadow_pen, 100.0)
                    elif ds < 0.28:
                        shadow_pen = max(shadow_pen, 3.0)
            if shadow_pen < 50.0:
                for off, h_rat in sv.HIGH_HARM_SHADOW_OFFSETS:
                    lo_k = k_midi - off
                    if lo_k in sel_set and lo_k in proj_map:
                        lo_ki = lo_k - MIDI_LO_97
                        plo = proj_map[lo_k]
                        plo_h1 = sv._rank1_principal_2x2(float(orig_LL[lo_ki, 0]), float(orig_RR[lo_ki, 0]), complex(orig_LR[lo_ki, 0]))
                        d_ild = min(
                            0.5 * abs((plo[0] - plo[1]) - (proj_k[0] - proj_k[1])),
                            0.5 * abs((plo[0] - plo[1]) - (proj_h1[0] - proj_h1[1])),
                            0.5 * abs((plo_h1[0] - plo_h1[1]) - (proj_h1[0] - proj_h1[1])),
                        )
                        ds = sv._stokes_dist_itd(plo_h1[0], plo_h1[1], plo_h1[2], proj_h1[0], proj_h1[1], proj_h1[2], h_rat)
                        # `E89-G3`: strictly immutable `orig_P` (never mutated `res_P`)
                        env_lo = _p_env4(orig_P, valid, lo_ki) if use_f3 else float(orig_P[lo_ki, 0])
                        if (d_ild < 0.14 or ds < 0.22) and p1_o < 0.10 * env_lo:
                            shadow_pen = max(shadow_pen, 100.0)
                            break
            if shadow_pen >= 50.0:
                continue

            if (k_midi - 1) in sel_set or (k_midi + 1) in sel_set:
                if p1_o > 0.0 and (p1 / p1_o) < 0.35 and sn1 < 11.5:
                    continue

            sc = 0.0
            for hi in range(N_HARM_MAX):
                if not valid[ki, hi]:
                    continue
                if k_midi < 21 and hi == 0 and float(snr_r[ki, hi]) < 8.0:
                    continue
                sn = float(snr_r[ki, hi])
                if k_midi < 21 and hi >= 2 and bool(is_pk_0[ki, hi]) and float(res_P[ki, hi]) >= 2e-3 * frame_p_max:
                    sc += float(h_wt[hi]) * 2.4
                    continue
                if sn <= 3.0:
                    continue
                if not bool(is_pk_0[ki, hi]) and hi > 0:
                    continue
                lin = math.pow(10.0, min(sn, 30.0) / 10.0) - 1.0
                pk_b = 1.25 if bool(is_pk_0[ki, hi]) else 0.5
                rem_f = float(res_P[ki, hi]) / max(float(orig_P[ki, hi]), 1e-300)
                if rem_f < 0.08:
                    continue
                sc += float(h_wt[hi]) * pk_b * math.log1p(max(lin, 0.0)) * min(1.0, rem_f * 2.0)
            if pk1 and sn1 >= 10.0 and k_midi >= 21:
                sc += 0.9
            if k_midi < 21:
                sc += 2.2
            sc -= shadow_pen
            if is_shadow and sn1 < 9.5:
                continue
            if sc >= tau_score:
                elig_list.append((sc, ki, proj_k))

        if not elig_list:
            break
        elig_ks = {MIDI_LO_97 + ki for _, ki, _ in elig_list}

        def _ord_key(item: Tuple[float, int, Any]) -> Tuple[int, float, int]:
            sc_i, ki_i, _ = item
            km_i = MIDI_LO_97 + ki_i
            return (0 if (km_i - 12) in elig_ks else 1, sc_i, -km_i)

        best_sc, best_ki, best_proj = max(elig_list, key=_ord_key)
        k_win = MIDI_LO_97 + best_ki
        selected.append(k_win)
        sel_set.add(k_win)
        sel_scores[k_win] = float(best_sc - tau_score + 0.05)
        proj_map[k_win] = best_proj

        r00, r11, r01, _ = best_proj
        phi1 = math.atan2(r01.imag, r01.real) if abs(r01) > 1e-12 else 0.0
        mag1 = abs(r01)
        w_h = np.zeros(N_HARM_MAX, dtype=np.float64)
        r01_h = np.full(N_HARM_MAX, r01, dtype=np.complex128)
        for hi in range(N_HARM_MAX):
            if not valid[best_ki, hi]:
                continue
            w_raw = float(sv._mvdr_power_2x2(
                np.asarray([rLL[best_ki, hi]]), np.asarray([rRR[best_ki, hi]]), np.asarray([rLR[best_ki, hi]]),
                r00, r11, r01, p_ref,
            )[0])
            if hi >= 1 and mag1 > 1e-6:
                c_ext = complex(mag1 * math.cos(float(hi + 1) * phi1), mag1 * math.sin(float(hi + 1) * phi1))
                w_ext = float(sv._mvdr_power_2x2(
                    np.asarray([rLL[best_ki, hi]]), np.asarray([rRR[best_ki, hi]]), np.asarray([rLR[best_ki, hi]]),
                    r00, r11, c_ext, p_ref,
                )[0])
                if w_ext > w_raw:
                    w_h[hi] = w_ext
                    r01_h[hi] = c_ext
                else:
                    w_h[hi] = w_raw
            else:
                w_h[hi] = w_raw
        hs, tk, tm, kp = geom.skirt_links[best_ki]
        if len(hs) > 0:
            dw = w_h[hs] * kp
            d_ll = dw * r00
            d_rr = dw * r11
            d_lr = dw * r01_h[hs]
            sub_recs[k_win] = (tk, tm, d_ll, d_rr, d_lr)
            np.subtract.at(rLL, (tk, tm), d_ll)
            np.subtract.at(rRR, (tk, tm), d_rr)
            np.subtract.at(rLR, (tk, tm), d_lr)
            rLL, rRR, rLR = sv._project_psd_2x2_batch(rLL, rRR, rLR)

    if len(selected) >= 2:
        hr_map = {12: 2, 19: 3, 24: 4}
        dropped_set: Set[int] = set()
        for k_midi in sorted(selected, key=lambda k: (sel_scores[k], k)):
            if sel_scores[k_midi] >= 2.5:
                continue
            ki = k_midi - MIDI_LO_97
            has_close_lo = False
            for off in sv.SHADOW_OFFSETS:
                lo_k = k_midi - off
                if lo_k in sel_set and lo_k != k_midi and sel_scores.get(lo_k, 0.0) > sel_scores.get(k_midi, 0.0):
                    ds = sv._stokes_dist_itd(*proj_map[lo_k][:3], *proj_map[k_midi][:3], hr_map[off])
                    if ds < 0.12:
                        has_close_lo = True
                        break
            if not has_close_lo:
                continue
            rLL_t, rRR_t, rLR_t = rLL.copy(), rRR.copy(), rLR.copy()
            if k_midi in sub_recs:
                tk_s, tm_s, dll_s, drr_s, dlr_s = sub_recs[k_midi]
                np.add.at(rLL_t, (tk_s, tm_s), dll_s)
                np.add.at(rRR_t, (tk_s, tm_s), drr_s)
                np.add.at(rLR_t, (tk_s, tm_s), dlr_s)
                rLL_t, rRR_t, rLR_t = sv._project_psd_2x2_batch(rLL_t, rRR_t, rLR_t)
            snr_rest = float(fe.snr_sp_2x2_batch(
                np.asarray([rLL_t[ki, 0]]), np.asarray([rRR_t[ki, 0]]), np.asarray([rLR_t[ki, 0]]),
                np.asarray([bLL[ki, 0]]), np.asarray([bRR[ki, 0]]), np.asarray([bLR[ki, 0]]),
                p_ref=p_ref,
            )[0])
            if snr_rest < 7.0:
                rLL, rRR, rLR = rLL_t, rRR_t, rLR_t
                sel_set.discard(k_midi)
                dropped_set.add(k_midi)
        if dropped_set:
            selected = [k for k in selected if k not in dropped_set]

    for k_midi in selected:
        scores[k_midi - MIDI_LO_97] = float(sel_scores[k_midi])

    snr_end = _compute_snr_res()
    res_P_end = rLL + rRR
    cand_res: List[Tuple[float, int, float]] = []
    for ki in range(N_KEYS_97):
        k_midi = MIDI_LO_97 + ki
        if k_midi in sel_set or k_midi < 21 or not valid[ki, 0] or not bool(is_pk_0[ki, 0]):
            continue
        sn1 = float(snr_end[ki, 0])
        if sn1 < 4.5 or float(res_P_end[ki, 0]) < 8e-5 * frame_p_max:
            continue
        pk = sv._estimate_key_projector(rLL, rRR, rLR, is_pk_0, valid, snr_end, ki, p_ref)
        pk_h1 = sv._rank1_principal_2x2(float(orig_LL[ki, 0]), float(orig_RR[ki, 0]), complex(orig_LR[ki, 0]))
        is_ovt = False
        for off, h_rat in sv.ALL_HARM_SHADOW_OFFSETS:
            lo_k = k_midi - off
            if lo_k in sel_set and lo_k in proj_map:
                plo = proj_map[lo_k]
                lo_ki = lo_k - MIDI_LO_97
                plo_h1 = sv._rank1_principal_2x2(float(orig_LL[lo_ki, 0]), float(orig_RR[lo_ki, 0]), complex(orig_LR[lo_ki, 0]))
                ds = min(sv._stokes_dist_itd(*plo[:3], *pk[:3], h_rat), sv._stokes_dist_itd(*plo_h1[:3], *pk_h1[:3], h_rat))
                d_ild = 0.5 * abs((plo[0] - plo[1]) - (pk[0] - pk[1]))
                if ds < 0.28 or d_ild < 0.16:
                    is_ovt = True
                    break
        if not is_ovt:
            for off, h_rat in sv.HIGH_HARM_SHADOW_OFFSETS:
                lo_k = k_midi - off
                if lo_k in sel_set and lo_k in proj_map:
                    lo_ki = lo_k - MIDI_LO_97
                    plo = proj_map[lo_k]
                    plo_h1 = sv._rank1_principal_2x2(float(orig_LL[lo_ki, 0]), float(orig_RR[lo_ki, 0]), complex(orig_LR[lo_ki, 0]))
                    d_ild = min(
                        0.5 * abs((plo[0] - plo[1]) - (pk[0] - pk[1])),
                        0.5 * abs((plo[0] - plo[1]) - (pk_h1[0] - pk_h1[1])),
                        0.5 * abs((plo_h1[0] - plo_h1[1]) - (pk_h1[0] - pk_h1[1])),
                    )
                    ds = sv._stokes_dist_itd(plo_h1[0], plo_h1[1], plo_h1[2], pk_h1[0], pk_h1[1], pk_h1[2], h_rat)
                    env_lo = _p_env4(orig_P, valid, lo_ki) if use_f3 else float(orig_P[lo_ki, 0])
                    if (d_ild < 0.14 or ds < 0.22) and float(orig_P[ki, 0]) < 0.10 * env_lo:
                        is_ovt = True
                        break
        if is_ovt:
            continue
        rem_f = float(res_P_end[ki, 0]) / max(float(orig_P[ki, 0]), 1e-300)
        if rem_f < 0.20:
            continue
        cand_res.append((sn1, k_midi, rem_f))
    cand_res.sort(key=lambda x: -x[0])

    return {
        "scores": scores, "selected": selected, "proj": proj_map,
        "cand_res": cand_res[:10], "res_LL": rLL, "res_RR": rRR, "res_LR": rLR,
        "frame_p_max": frame_p_max, "is_short": False,
    }


# ---------------------------------------------------------------------------
# `S1R-C-{f1, f2, f3, fix}` (Exact mirror of `sv.solve_s1_c` + `F1/F2/F3`)
# ---------------------------------------------------------------------------
def solve_s1r_c_var(
    ex_s3: Dict[str, Any],
    geom: Any,
    fe: Any,
    sv: Any,
    use_f1: bool = False,
    use_f2: bool = False,
    use_f3: bool = False,
    n_iters: int = 25,
    max_poly: int = 12,
    canonicalize_lr: bool = True,
) -> Dict[str, Any]:
    """`sv.solve_s1_c` with single-factor toggles `F1` (`snr0`, pre-rank), `F2` (`L1189+L1201`), `F3` (`L1436`)."""
    scores = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    p_ref = float(ex_s3["p_ref"])
    valid = ex_s3["valid"]
    P_tot = ex_s3["P_tot"]
    frame_p_max = float(np.max(P_tot[valid])) if (p_ref > 0.0 and np.any(valid)) else 0.0
    if p_ref <= 0.0 or frame_p_max <= 1e-6 * p_ref:
        return {"scores": scores, "selected": [], "unison_diag": {}, "nll_final": 0.0}

    snr0 = ex_s3["snr_sp_db"]
    is_pk = ex_s3["is_pk"]
    C_LL, C_RR, C_LR = ex_s3["C_LL"], ex_s3["C_RR"], ex_s3["C_LR"]
    f_nyq = float(ex_s3["f_nyq"])
    f0_97 = ex_s3["f0_97"]
    M_fr = max(1, int(ex_s3["n_frames"]))

    cand_l: List[Tuple[float, int]] = []
    for ki in range(N_KEYS_97):
        k_midi = MIDI_LO_97 + ki
        if not valid[ki, 0]:
            continue
        sn1 = float(snr0[ki, 0])
        pk1 = bool(is_pk[ki, 0])
        if k_midi < 21:
            odd_ok = sum(1 for hi in (2, 4, 6) if valid[ki, hi] and bool(is_pk[ki, hi]) and P_tot[ki, hi] >= 2e-3 * frame_p_max)
            evn_ok = sum(1 for hi in (1, 3, 5) if valid[ki, hi] and bool(is_pk[ki, hi]) and P_tot[ki, hi] >= 2e-3 * frame_p_max)
            h12_ok = (pk1 and sn1 >= 10.0) or (valid[ki, 1] and bool(is_pk[ki, 1]) and float(snr0[ki, 1]) >= 10.0)
            if odd_ok < 2 or (odd_ok + evn_ok) < 4 or not h12_ok:
                continue
            cand_l.append((float(odd_ok + evn_ok) * 6.0 + max(sn1, float(snr0[ki, 1])), ki))
        elif k_midi >= 96:
            if pk1 and sn1 >= 11.5 and P_tot[ki, 0] >= 5e-4 * frame_p_max:
                if use_f1 and _f1_fails(ki, k_midi, snr0, valid, is_pk, f0_97, f_nyq):
                    continue
                rk = _rank_f2(ki, snr0, P_tot, valid, is_pk, frame_p_max) if use_f2 else sn1
                cand_l.append((rk, ki))
        else:
            if not pk1 and k_midi >= 45:
                continue
            if sn1 >= 6.0 and P_tot[ki, 0] >= 1e-4 * frame_p_max:
                if sv._is_hann_sidelobe_ghost(ki, P_tot, is_pk, valid, f0_97, geom.L_kh):
                    continue
                p_h24 = float(np.max(P_tot[ki, 1:4])) if np.any(valid[ki, 1:4]) else 0.0
                mh1_c = 0.003 if (k_midi < 48 and sn1 >= 12.0) else (0.015 if k_midi < 36 else 0.04)
                if p_h24 > 0.0 and P_tot[ki, 0] < mh1_c * p_h24:
                    continue
                if use_f1 and _f1_fails(ki, k_midi, snr0, valid, is_pk, f0_97, f_nyq):
                    continue
                rk = _rank_f2(ki, snr0, P_tot, valid, is_pk, frame_p_max) if use_f2 else (sn1 + (2.0 if pk1 else 0.0))
                cand_l.append((rk, ki))
    cand_l.sort(key=lambda x: (-x[0], x[1]))
    cands = [ki for _, ki in cand_l[:24]]
    K = len(cands)
    if K == 0:
        return {"scores": scores, "selected": [], "unison_diag": {}, "nll_final": 0.0}

    raw_nodes: List[Tuple[float, int, int]] = []
    for ki in cands:
        for hi in range(N_HARM_MAX):
            if not valid[ki, hi]:
                continue
            fh = float(f0_97[ki]) * float(hi + 1)
            if fh >= f_nyq - 1.0:
                continue
            raw_nodes.append((fh, ki, hi))
    raw_nodes.sort(key=lambda x: (x[0], x[1], x[2]))
    nodes: List[Tuple[int, int, float]] = []
    last_lf = -1e9
    for fh, ki, hi in raw_nodes:
        lfh = math.log(fh)
        if lfh - last_lf > 0.0035:
            nodes.append((ki, hi, fh))
            last_lf = lfh
    F = len(nodes)
    if F < 2:
        return {"scores": scores, "selected": [], "unison_diag": {}, "nll_final": 0.0}

    X00 = np.array([float(C_LL[ki, hi]) for ki, hi, _ in nodes], dtype=np.float64)
    X11 = np.array([float(C_RR[ki, hi]) for ki, hi, _ in nodes], dtype=np.float64)
    X01 = np.array([complex(C_LR[ki, hi]) for ki, hi, _ in nodes], dtype=np.complex128)
    f_nodes = np.array([fh for _, _, fh in nodes], dtype=np.float64)
    L_nodes = np.array([float(geom.L_kh[ki, hi]) for ki, hi, _ in nodes], dtype=np.float64)
    tr_X = X00 + X11
    mean_tr = float(np.mean(tr_X))
    if mean_tr <= 0.0:
        return {"scores": scores, "selected": [], "unison_diag": {}, "nll_final": 0.0}
    X00 = X00 / mean_tr
    X11 = X11 / mean_tr
    X01 = X01 / mean_tr
    tr_X = X00 + X11

    lr_flipped = False
    if canonicalize_lr:
        s0, s1 = float(np.sum(X00)), float(np.sum(X11))
        do_flip = s1 > s0
        if s1 == s0:
            sim = float(np.sum(X01.imag))
            if sim < 0.0:
                do_flip = True
            elif sim == 0.0:
                for iv in X01.imag:
                    if abs(float(iv)) > 1e-15:
                        do_flip = float(iv) < 0.0
                        break
        if do_flip:
            X00, X11, X01 = X11, X00, np.conj(X01)
            lr_flipped = True
    mean_tr_work = 1.0

    A = np.zeros((K, F), dtype=np.float64)
    for ci, ki in enumerate(cands):
        for hi in range(N_HARM_MAX):
            if not valid[ki, hi]:
                continue
            if (MIDI_LO_97 + ki) < 21 and hi == 0:
                continue
            fh = float(f0_97[ki]) * float(hi + 1)
            kp = sv._hann_kernel_sq(1.0, np.abs(f_nodes - fh) * L_nodes)
            A[ci] += float(geom.h_env[hi]) * kp
        sa = float(np.sum(A[ci]))
        if sa > 0.0:
            A[ci] /= sa

    B_LL0, B_RR0 = ex_s3["B_LL"], ex_s3["B_RR"]
    b_node = np.array([0.5 * float(B_LL0[ki, hi] + B_RR0[ki, hi]) for ki, hi, _ in nodes], dtype=np.float64) / mean_tr
    sigma0_floor = float(sv.ETA_FLOOR) * mean_tr_work
    sigma0 = np.maximum(sigma0_floor, b_node)
    v = np.maximum(np.matmul(A, tr_X) / np.maximum(np.sum(A, axis=0).mean(), 1e-12), 1e-6 * mean_tr_work)
    v_sum = float(np.sum(v))
    if v_sum > 0.0:
        v *= (mean_tr_work * float(F)) / v_sum

    lf = np.log(np.maximum(f_nodes, 1.0))
    lf_sd = max(float(np.std(lf)), 1e-6)
    u_f = (lf - float(np.mean(lf))) / lf_sd
    u2_f = u_f * u_f - float(np.mean(u_f * u_f))
    g_f = np.ones(F, dtype=np.float64)

    R00 = np.empty(K, dtype=np.float64)
    R11 = np.empty(K, dtype=np.float64)
    R01 = np.empty(K, dtype=np.complex128)
    for ci, ki in enumerate(cands):
        if lr_flipped:
            p00, p11, p01, _ = sv._estimate_key_projector(C_RR, C_LL, np.conj(C_LR), is_pk, valid, snr0, ki, p_ref)
        else:
            p00, p11, p01, _ = sv._estimate_key_projector(C_LL, C_RR, C_LR, is_pk, valid, snr0, ki, p_ref)
        R00[ci], R11[ci], R01[ci], _ = sv._normalize_r_2x2(0.85 * p00 + 0.075, 0.85 * p11 + 0.075, 0.85 * p01, 1e-6)

    def _model_xhat(v_vec: np.ndarray, g_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Ag = A * g_vec[None, :]
        return (
            np.matmul(v_vec * R00, Ag) + sigma0,
            np.matmul(v_vec * R11, Ag) + sigma0,
            np.matmul(v_vec * R01, Ag),
        )

    def _nll(h00: np.ndarray, h11: np.ndarray, h01: np.ndarray) -> float:
        det = np.maximum(h00 * h11 - (h01.real * h01.real + h01.imag * h01.imag), 1e-24 * sigma0 * sigma0)
        tr_ix = (h11 * X00 + h00 * X11 - 2.0 * (h01.real * X01.real + h01.imag * X01.imag)) / det
        return float(np.sum(tr_ix + np.log(det)))

    for it in range(n_iters):
        Ag = A * g_f[None, :]
        h00, h11, h01 = _model_xhat(v, g_f)
        det = np.maximum(h00 * h11 - (h01.real * h01.real + h01.imag * h01.imag), 1e-24 * sigma0 * sigma0)
        i00 = h11 / det
        i11 = h00 / det
        i01 = -h01 / det
        ix00 = i00 * X00 + i01 * np.conj(X01)
        ix01 = i00 * X01 + i01 * X11
        ix10 = np.conj(i01) * X00 + i11 * np.conj(X01)
        ix11 = np.conj(i01) * X01 + i11 * X11
        y00 = np.maximum((ix00 * i00 + ix01 * np.conj(i01)).real, 0.0)
        y11 = np.maximum((ix10 * i01 + ix11 * i11).real, 0.0)
        y01 = ix00 * i01 + ix01 * i11

        num_f = np.matmul(R00[:, None], y00[None, :]) + np.matmul(R11[:, None], y11[None, :]) + 2.0 * (
            np.matmul(R01.real[:, None], y01.real[None, :]) + np.matmul(R01.imag[:, None], y01.imag[None, :])
        )
        den_f = np.matmul(R00[:, None], i00[None, :]) + np.matmul(R11[:, None], i11[None, :]) + 2.0 * (
            np.matmul(R01.real[:, None], i01.real[None, :]) + np.matmul(R01.imag[:, None], i01.imag[None, :])
        )
        num_v = np.maximum(np.sum(Ag * num_f, axis=1), 0.0)
        den_v = np.maximum(np.sum(Ag * den_f, axis=1), 1e-300)
        v = np.maximum(v * np.sqrt(num_v / den_v), 1e-12 * mean_tr_work)

        if it % 2 == 1:
            vAg = v[:, None] * Ag
            Q00 = np.matmul(vAg, i00)
            Q11 = np.matmul(vAg, i11)
            Q01 = np.matmul(vAg, i01)
            S00 = np.matmul(vAg, y00)
            S11 = np.matmul(vAg, y11)
            S01 = np.matmul(vAg, y01)
            for ci in range(K):
                if v[ci] <= 1e-8 * mean_tr_work:
                    continue
                q_tr = float(Q00[ci] + Q11[ci])
                q_reg = 1e-7 * max(q_tr, 1e-300)
                qs00, qs11, qs01, qi00, qi11, qi01 = sv._inv_sqrt_2x2_herm(float(Q00[ci]) + q_reg, float(Q11[ci]) + q_reg, complex(Q01[ci]))
                rs00, rs11, rs01 = sv._mul_2x2_herm_triple(float(R00[ci]), float(R11[ci]), complex(R01[ci]), float(S00[ci]), float(S11[ci]), complex(S01[ci]))
                in00, in11, in01 = sv._mul_2x2_herm_triple(qs00, qs11, qs01, rs00, rs11, rs01)
                sq00, sq11, sq01, _, _, _ = sv._inv_sqrt_2x2_herm(in00, in11, in01)
                nr00, nr11, nr01 = sv._mul_2x2_herm_triple(qi00, qi11, qi01, sq00, sq11, sq01)
                nr_tr = max(float(nr00 + nr11), 0.0)
                R00[ci], R11[ci], R01[ci], _ = sv._normalize_r_2x2(nr00, nr11, nr01, 1e-6)
                if nr_tr > 0.0 and math.isfinite(nr_tr):
                    v[ci] = max(v[ci] * nr_tr, 1e-12 * mean_tr_work)

        if it in (4, 9, 14, 19) and F >= 6:
            h00_t, h11_t, _ = _model_xhat(v, g_f)
            lr = np.clip(np.log((tr_X + sigma0_floor) / np.maximum(h00_t + h11_t, sigma0_floor)), -2.0, 2.0)
            c1 = max(-0.8, min(0.8, float(np.dot(lr, u_f)) / max(float(np.dot(u_f, u_f)), 1e-6)))
            c2 = max(-0.5, min(0.5, float(np.dot(lr, u2_f)) / max(float(np.dot(u2_f, u2_f)), 1e-6)))
            g_new = np.clip(g_f * np.exp(0.5 * (c1 * u_f + c2 * u2_f)), 0.15, 6.0)
            g_mean = max(float(np.mean(g_new)), 1e-12)
            g_f = g_new / g_mean
            v = np.maximum(v * g_mean, 1e-12 * mean_tr_work)

    h00_f, h11_f, h01_f = _model_xhat(v, g_f)
    nll_full = _nll(h00_f, h11_f, h01_f)
    t_span_c = float(ex_s3.get("t_span", 0.0))
    med_L_c = float(np.median(L_nodes))
    m_eff = min(float(M_fr), max(1.0, 1.0 + 2.0 * t_span_c / max(med_L_c, 0.024)))
    pen_mdl = 0.5 * 4.0 * math.log(max(float(2.0 * m_eff * F), 4.0)) * 3.6
    v_max = float(np.max(v))
    deltas: List[Tuple[float, int, int]] = []
    for ci, ki in enumerate(cands):
        if v[ci] < 1e-4 * v_max:
            continue
        v_drop = v.copy()
        v_drop[ci] = 0.0
        d00, d11, d01 = _model_xhat(v_drop, g_f)
        dnll = m_eff * (_nll(d00, d11, d01) - nll_full)
        if dnll > pen_mdl:
            deltas.append((dnll, ci, ki))
    deltas.sort(key=lambda x: -x[0])

    selected: List[int] = []
    sel_ci: Dict[int, int] = {}
    unison_diag: Dict[str, Any] = {}
    for dnll, ci, ki in deltas:
        if len(selected) >= max_poly:
            break
        k_midi = MIDI_LO_97 + ki
        blocked = False
        for off, h_rat in sv.ALL_HARM_SHADOW_OFFSETS:
            lo_k = k_midi - off
            if lo_k in sel_ci:
                lci = sel_ci[lo_k]
                ds = sv._stokes_dist_itd(float(R00[lci]), float(R11[lci]), complex(R01[lci]), float(R00[ci]), float(R11[ci]), complex(R01[ci]), h_rat)
                lo_ki = lo_k - MIDI_LO_97
                roe_lo, _, _ = fe.compute_r_oe_from_powers(P_tot[lo_ki], valid[lo_ki], float(f0_97[lo_ki]), f_nyq, p_ref)
                roe_v = float(roe_lo) if roe_lo is not None else 0.0
                if ds < 0.16 and not (off == 12 and roe_v > 0.65 and dnll > 2.2 * pen_mdl):
                    blocked = True
                    break
        if not blocked:
            for off, h_rat in sv.HIGH_HARM_SHADOW_OFFSETS:
                lo_k = k_midi - off
                if lo_k in sel_ci:
                    lci = sel_ci[lo_k]
                    lo_ki = lo_k - MIDI_LO_97
                    d_ild = 0.5 * abs((float(R00[lci]) - float(R11[lci])) - (float(R00[ci]) - float(R11[ci])))
                    ds = sv._stokes_dist_itd(float(R00[lci]), float(R11[lci]), complex(R01[lci]), float(R00[ci]), float(R11[ci]), complex(R01[ci]), h_rat)
                    env_lo = _p_env4(P_tot, valid, lo_ki) if use_f3 else float(P_tot[lo_ki, 0])
                    if (d_ild < 0.14 or ds < 0.22) and float(P_tot[ki, 0]) < 0.10 * env_lo:
                        blocked = True
                        break
        if blocked:
            continue
        selected.append(k_midi)
        sel_ci[k_midi] = ci
        scores[ki] = float(math.log1p(max(0.0, (dnll - pen_mdl) / max(pen_mdl, 1.0))) + 0.05)
        _, _, _, rho2_k = sv._normalize_r_2x2(float(R00[ci]), float(R11[ci]), complex(R01[ci]), 1e-6)
        unison_diag[str(k_midi)] = {"rho2_Rk": round(float(rho2_k), 4), "rank_Rk": 2 if rho2_k > 0.18 else 1}

    return {"scores": scores, "selected": selected, "unison_diag": unison_diag, "nll_final": float(nll_full)}


# ---------------------------------------------------------------------------
# `S1R-D-fix` (Exact mirror of `sv.solve_s1_d(enable_p19=False)` + `F1/F3`)
# ---------------------------------------------------------------------------
def solve_s1r_d_fix(
    ex_s3: Dict[str, Any],
    fe: Any,
    sv: Any,
    use_f1: bool = True,
    use_f3: bool = True,
) -> Dict[str, Any]:
    """`sv.solve_s1_d(enable_p19=False)` with `F1` (`snr`, all `hi in 0..8` for `k >= 84`) and `F3` (`L1611, L1668`)."""
    scores = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    p_ref = float(ex_s3["p_ref"])
    valid = ex_s3["valid"]
    P_tot = ex_s3["P_tot"]
    frame_p_max = float(np.max(P_tot[valid])) if (p_ref > 0.0 and np.any(valid)) else 0.0
    if p_ref <= 0.0 or frame_p_max <= 1e-6 * p_ref:
        return {"scores": scores, "selected": [], "alternatives": {}}

    snr = ex_s3["snr_sp_db"]
    is_pk = ex_s3["is_pk"]
    rho2 = ex_s3["rho2"]
    C_LL, C_RR, C_LR = ex_s3["C_LL"], ex_s3["C_RR"], ex_s3["C_LR"]
    P_early, P_late = ex_s3["P_early"], ex_s3["P_late"]
    f0_97 = ex_s3["f0_97"]
    f_nyq = float(ex_s3["f_nyq"])
    eps_p = 1e-12 * p_ref

    u = np.full(N_KEYS_97, -20.0, dtype=np.float64)
    tau_u = 2.6
    for ki in range(N_KEYS_97):
        k_midi = MIDI_LO_97 + ki
        if not valid[ki, 0]:
            continue
        sn1 = float(snr[ki, 0])
        pk1 = bool(is_pk[ki, 0])
        dr1 = float(P_tot[ki, 0]) / max(frame_p_max, 1e-300)
        if k_midi < 21:
            odd_h = [float(P_tot[ki, hi]) for hi in (2, 4, 6) if valid[ki, hi] and bool(is_pk[ki, hi]) and P_tot[ki, hi] >= 2e-3 * frame_p_max]
            evn_h = [float(P_tot[ki, hi]) for hi in (1, 3, 5) if valid[ki, hi] and bool(is_pk[ki, hi]) and P_tot[ki, hi] >= 2e-3 * frame_p_max]
            h12_ok = (pk1 and sn1 >= 10.0) or (valid[ki, 1] and bool(is_pk[ki, 1]) and float(snr[ki, 1]) >= 10.0)
            if len(odd_h) >= 2 and (len(odd_h) + len(evn_h)) >= 4 and h12_ok:
                u[ki] = float(len(odd_h) + 0.5 * len(evn_h)) * 2.5 - tau_u
            continue
        if k_midi >= 96:
            if pk1 and sn1 >= 12.0 and dr1 >= 6e-4:
                if not (use_f1 and _f1_fails(ki, k_midi, snr, valid, is_pk, f0_97, f_nyq)):
                    u[ki] = math.log1p(math.pow(10.0, min(sn1, 25.0) / 10.0) - 1.0) - tau_u - 0.5
            continue
        if not pk1 and k_midi >= 45:
            continue
        if dr1 < 1.2e-4 or sn1 < (6.0 if k_midi < 48 else 6.2):
            continue
        if sv._is_hann_sidelobe_ghost(ki, P_tot, is_pk, valid, f0_97, ex_s3["L_kh"]):
            continue
        p_h24 = float(np.max(P_tot[ki, 1:4])) if np.any(valid[ki, 1:4]) else 0.0
        mh1_d = 0.003 if (k_midi < 48 and sn1 >= 12.0) else (0.015 if k_midi < 36 else 0.045)
        if p_h24 > 0.0 and float(P_tot[ki, 0]) < mh1_d * p_h24:
            continue
        odd_ev = math.log1p(max(math.pow(10.0, min(sn1, 30.0) / 10.0) - 1.0, 0.0)) * (1.2 if pk1 else 0.6)
        n_hit = 1
        p1_ki = float(P_tot[ki, 0])
        for hi in (2, 4, 6):
            if valid[ki, hi] and bool(is_pk[ki, hi]) and snr[ki, hi] >= 6.5 and float(P_tot[ki, hi]) >= 5e-4 * max(p1_ki, 1e-300):
                odd_ev += 0.45 * math.log1p(math.pow(10.0, min(float(snr[ki, hi]), 25.0) / 10.0) - 1.0)
                n_hit += 1
        if use_f1 and k_midi >= 84:
            if _f1_fails(ki, k_midi, snr, valid, is_pk, f0_97, f_nyq):
                continue
        elif k_midi < 84 and n_hit < 2 and sn1 < 13.5:
            continue
        u[ki] = odd_ev - tau_u

    def _pair_witness(ki_lo: int, h_match_idx: int) -> Tuple[float, float, float]:
        if not valid[ki_lo, h_match_idx]:
            return 0.0, 0.0, 0.0
        p0 = sv._rank1_principal_2x2(float(C_LL[ki_lo, 0]), float(C_RR[ki_lo, 0]), complex(C_LR[ki_lo, 0]))
        pm = sv._rank1_principal_2x2(float(C_LL[ki_lo, h_match_idx]), float(C_RR[ki_lo, h_match_idx]), complex(C_LR[ki_lo, h_match_idx]))
        ds = sv._stokes_dist_itd(p0[0], p0[1], p0[2], pm[0], pm[1], pm[2], h_match_idx + 1)
        drho = max(0.0, float(rho2[ki_lo, h_match_idx]) - max(float(rho2[ki_lo, 0]), 0.08))
        r_m = math.log((float(P_late[ki_lo, h_match_idx]) + eps_p) / (float(P_early[ki_lo, h_match_idx]) + eps_p))
        r_0 = math.log((float(P_late[ki_lo, 0]) + eps_p) / (float(P_early[ki_lo, 0]) + eps_p))
        return ds, drho, max(-0.5, min(1.5, r_m - r_0))

    def _run_pc_chains(u_eff: np.ndarray) -> Tuple[Dict[int, List[int]], Dict[str, List[Dict[str, Any]]]]:
        active_by_pc: Dict[int, List[int]] = {}
        alts: Dict[str, List[Dict[str, Any]]] = {}
        for pc in range(12):
            chain = [ki for ki in range(N_KEYS_97) if (MIDI_LO_97 + ki) % 12 == pc]
            R = len(chain)
            dp: List[List[Tuple[float, Tuple[int, ...]]]] = [[(0.0, (0,))], [(float(u_eff[chain[0]]), (1,))]]
            for r_i in range(1, R):
                ki_lo = chain[r_i - 1]
                ki_hi = chain[r_i]
                roe_v, _, _ = fe.compute_r_oe_from_powers(P_tot[ki_lo], valid[ki_lo], float(f0_97[ki_lo]), f_nyq, p_ref)
                roe = float(roe_v) if roe_v is not None else 0.0
                ds, drho, drise = _pair_witness(ki_lo, 1)
                w11 = 1.6 * max(0.0, roe - 0.10) + 6.0 * ds + 4.8 * drho + 0.6 * max(0.0, drise - 0.25) - max(4.2, 0.75 * max(float(u_eff[ki_hi]), 0.0) + 1.0)
                if ds < 0.14 and drho < 0.08 and roe < 0.35:
                    w11 = min(w11, -max(5.5, 1.15 * max(float(u_eff[ki_hi]), 0.0) + 1.5))
                psi = {(0, 0): 0.0, (1, 0): -0.4 * max(0.0, roe - 0.8), (0, 1): 0.0, (1, 1): w11}
                new_dp: List[List[Tuple[float, Tuple[int, ...]]]] = [[], []]
                for b_hi in (0, 1):
                    u_h = float(u_eff[ki_hi]) if b_hi == 1 else 0.0
                    cands_p: List[Tuple[float, Tuple[int, ...]]] = []
                    for b_lo in (0, 1):
                        for sc_prev, path_prev in dp[b_lo]:
                            cands_p.append((sc_prev + psi[(b_lo, b_hi)] + u_h, path_prev + (b_hi,)))
                    cands_p.sort(key=lambda x: -x[0])
                    new_dp[b_hi] = cands_p[:2]
                dp = new_dp
            all_p = sorted(dp[0] + dp[1], key=lambda x: -x[0])
            best_path = all_p[0][1]
            act_ks = [MIDI_LO_97 + chain[i] for i, b in enumerate(best_path) if b == 1]
            active_by_pc[pc] = act_ks
            if act_ks:
                alts[f"pc_{pc:02d}"] = [
                    {"pitches": [MIDI_LO_97 + chain[i] for i, b in enumerate(pt) if b == 1], "log_ev": round(float(sc), 4)}
                    for sc, pt in all_p[:2]
                ]
        return active_by_pc, alts

    act_raw, _ = _run_pc_chains(u)
    sel_raw = {k for ks in act_raw.values() for k in ks}
    sel_clean: Set[int] = set(sel_raw)
    for kh in sorted(sel_raw):
        kih = kh - MIDI_LO_97
        for off_s, hr_s in sv.ALL_HARM_SHADOW_OFFSETS:
            if off_s == 12:
                continue
            kl = kh - off_s
            if kl in sel_raw and kl >= MIDI_LO_97:
                kil = kl - MIDI_LO_97
                hm_s = hr_s - 1
                if u[kil] > u[kih] - 1.5 and hm_s < N_HARM_MAX and valid[kil, hm_s]:
                    ds_s, dr_s, _ = _pair_witness(kil, hm_s)
                    if ds_s < 0.24 and dr_s < 0.14:
                        sel_clean.discard(kh)
                        break
        if kh in sel_clean and valid[kih, 0]:
            ph_s = sv._rank1_principal_2x2(float(C_LL[kih, 0]), float(C_RR[kih, 0]), complex(C_LR[kih, 0]))
            for off_s, hr_s in sv.HIGH_HARM_SHADOW_OFFSETS:
                kl = kh - off_s
                if kl in sel_raw and kl >= MIDI_LO_97:
                    kil = kl - MIDI_LO_97
                    env_lo = _p_env4(P_tot, valid, kil) if use_f3 else float(P_tot[kil, 0])
                    if u[kil] > u[kih] - 1.5 and valid[kil, 0] and float(P_tot[kih, 0]) < 0.10 * env_lo:
                        pl_s = sv._rank1_principal_2x2(float(C_LL[kil, 0]), float(C_RR[kil, 0]), complex(C_LR[kil, 0]))
                        d_ild_s = 0.5 * abs((pl_s[0] - pl_s[1]) - (ph_s[0] - ph_s[1]))
                        ds_s = sv._stokes_dist_itd(pl_s[0], pl_s[1], pl_s[2], ph_s[0], ph_s[1], ph_s[2], hr_s)
                        dr_s = max(0.0, float(rho2[kih, 0]) - max(float(rho2[kil, 0]), 0.08))
                        if (d_ild_s < 0.14 or ds_s < 0.24) and dr_s < 0.14:
                            sel_clean.discard(kh)
                            break

    u_adj = u.copy()
    for ki_hi in range(N_KEYS_97):
        k_hi = MIDI_LO_97 + ki_hi
        if u[ki_hi] <= 0.0:
            continue
        for off, h_rat in sv.ALL_HARM_SHADOW_OFFSETS:
            if off == 12:
                continue
            hm_idx = h_rat - 1
            k_lo = k_hi - off
            if k_lo not in sel_clean or k_lo < MIDI_LO_97:
                continue
            ki_lo = k_lo - MIDI_LO_97
            if u[ki_lo] <= u[ki_hi] - 1.5 or hm_idx >= N_HARM_MAX or not valid[ki_lo, hm_idx]:
                continue
            ds, drho, _ = _pair_witness(ki_lo, hm_idx)
            p0 = sv._rank1_principal_2x2(float(C_LL[ki_lo, 0]), float(C_RR[ki_lo, 0]), complex(C_LR[ki_lo, 0]))
            pm = sv._rank1_principal_2x2(float(C_LL[ki_lo, hm_idx]), float(C_RR[ki_lo, hm_idx]), complex(C_LR[ki_lo, hm_idx]))
            d_ild = 0.5 * abs((p0[0] - p0[1]) - (pm[0] - pm[1]))
            base_pen = max(8.5, 1.35 * max(float(u[ki_hi]), 0.0) + 2.0)
            if (ds < 0.24 or (hm_idx >= 4 and d_ild < 0.14)) and drho < 0.14:
                u_adj[ki_hi] -= base_pen
        if valid[ki_hi, 0]:
            p_hi = sv._rank1_principal_2x2(float(C_LL[ki_hi, 0]), float(C_RR[ki_hi, 0]), complex(C_LR[ki_hi, 0]))
            base_pen_h = max(8.5, 1.35 * max(float(u[ki_hi]), 0.0) + 2.0)
            for off, h_rat in sv.HIGH_HARM_SHADOW_OFFSETS:
                k_lo = k_hi - off
                if k_lo not in sel_clean or k_lo < MIDI_LO_97:
                    continue
                ki_lo = k_lo - MIDI_LO_97
                if u[ki_lo] <= u[ki_hi] - 1.5 or not valid[ki_lo, 0]:
                    continue
                env_lo = _p_env4(P_tot, valid, ki_lo) if use_f3 else float(P_tot[ki_lo, 0])
                if float(P_tot[ki_hi, 0]) >= 0.10 * env_lo:
                    continue
                p_lo = sv._rank1_principal_2x2(float(C_LL[ki_lo, 0]), float(C_RR[ki_lo, 0]), complex(C_LR[ki_lo, 0]))
                d_ild = 0.5 * abs((p_lo[0] - p_lo[1]) - (p_hi[0] - p_hi[1]))
                ds = sv._stokes_dist_itd(p_lo[0], p_lo[1], p_lo[2], p_hi[0], p_hi[1], p_hi[2], h_rat)
                drho = max(0.0, float(rho2[ki_hi, 0]) - max(float(rho2[ki_lo, 0]), 0.08))
                if (d_ild < 0.14 or ds < 0.24) and drho < 0.14:
                    u_adj[ki_hi] -= base_pen_h

    act_fin, alts_out = _run_pc_chains(u_adj)
    selected = sorted(k for ks in act_fin.values() for k in ks)
    for k_midi in selected:
        ki = k_midi - MIDI_LO_97
        scores[ki] = float(max(0.05, u_adj[ki] + 0.25))
    return {"scores": scores, "selected": selected, "alternatives": alts_out}


# ---------------------------------------------------------------------------
# `S1R-0` MVDR Base & `S1R-RC` Residual Complement (`[M-S1R-R2-N1]`, `[P-S1R-R2-N1]`)
# ---------------------------------------------------------------------------
def build_s1r0_mvdr_base(
    score_s1r0_97: np.ndarray,
    ex_s3: Dict[str, Any],
    geom: Any,
    sv: Any,
) -> Dict[str, Any]:
    """Sequential `build_r4_base_for_core` (`L1922-L1943`) pass + separate non-coincident `res_P_mvdr_adj`."""
    assert len(score_s1r0_97) == N_KEYS_97, f"Expected 97-key score array, got {len(score_s1r0_97)}"
    sel_s0 = sorted(k for k in range(MIDI_LO_88, MIDI_HI_97 + 1) if float(score_s1r0_97[k - MIDI_LO_97]) > 0.0)
    p_ref = float(ex_s3["p_ref"])
    valid = ex_s3["valid"]
    is_pk = ex_s3["is_pk"]
    snr0 = ex_s3["snr_sp_db"]
    orig_LL, orig_RR, orig_LR = ex_s3["C_LL"], ex_s3["C_RR"], ex_s3["C_LR"]
    orig_P = orig_LL + orig_RR
    frame_p_max = float(np.max(orig_P[valid])) if (p_ref > 0.0 and np.any(valid)) else 0.0

    rLL, rRR, rLR = orig_LL.copy(), orig_RR.copy(), orig_LR.copy()
    rLL_adj, rRR_adj, rLR_adj = orig_LL.copy(), orig_RR.copy(), orig_LR.copy()
    proj_map: Dict[int, Tuple[float, float, complex, float]] = {}
    w_h_map: Dict[int, np.ndarray] = {}

    if p_ref > 0.0 and frame_p_max > 0.0 and sel_s0:
        f_kh = geom.f_kh
        for k_win in sel_s0:
            ki = k_win - MIDI_LO_97
            pk = sv._estimate_key_projector(rLL, rRR, rLR, is_pk, valid, snr0, ki, p_ref)
            proj_map[k_win] = pk
            r00, r11, r01, _ = pk
            w_h = np.zeros(N_HARM_MAX, dtype=np.float64)
            for hi in range(N_HARM_MAX):
                if valid[ki, hi]:
                    w_h[hi] = float(sv._mvdr_power_2x2(
                        np.asarray([rLL[ki, hi]]), np.asarray([rRR[ki, hi]]), np.asarray([rLR[ki, hi]]),
                        r00, r11, r01, p_ref,
                    )[0])
            w_h_map[k_win] = w_h
            hs, tk, tm, kp = geom.skirt_links[ki]
            if len(hs) > 0:
                dw = w_h[hs] * kp
                np.subtract.at(rLL, (tk, tm), dw * r00)
                np.subtract.at(rRR, (tk, tm), dw * r11)
                np.subtract.at(rLR, (tk, tm), dw * r01)
                rLL, rRR, rLR = sv._project_psd_2x2_batch(rLL, rRR, rLR)

                # Separate non-coincident buffer preserving sequential `w_h` & `proj_map` (`[M-S1R-R2-N1]`)
                coinc = np.abs(f_kh[ki, hs] - f_kh[tk, tm]) < 0.005 * f_kh[tk, tm]
                keep = ~coinc
                if np.any(keep):
                    dw_a = w_h[hs[keep]] * kp[keep]
                    tka = tk[keep]
                    tma = tm[keep]
                    np.subtract.at(rLL_adj, (tka, tma), dw_a * r00)
                    np.subtract.at(rRR_adj, (tka, tma), dw_a * r11)
                    np.subtract.at(rLR_adj, (tka, tma), dw_a * r01)
                    rLL_adj, rRR_adj, rLR_adj = sv._project_psd_2x2_batch(rLL_adj, rRR_adj, rLR_adj)

    return {
        "selected": sel_s0,
        "proj": proj_map,
        "w_h": w_h_map,
        "res_LL": rLL, "res_RR": rRR, "res_LR": rLR,
        "res_P_mvdr_adj": rLL_adj + rRR_adj,
        "frame_p_max": frame_p_max,
    }


def solve_s1r_rc(
    score_s1r0_97: np.ndarray,
    rc_fix_res: Dict[str, Any],
    ex_s3: Dict[str, Any],
    base_s0: Dict[str, Any],
    fe: Any,
    sv: Any,
) -> np.ndarray:
    """`S1R-RC`: Frozen `S1R-0` backbone (never drops any key) + physics-gated `S1R-C-fix` additions."""
    assert len(score_s1r0_97) == N_KEYS_97, f"Expected 97-key score array, got {len(score_s1r0_97)}"
    out = np.asarray(score_s1r0_97, dtype=np.float64).copy()
    sel_s0: List[int] = list(base_s0["selected"])
    sel_s0_set = set(sel_s0)
    rc_sel = sorted(int(k) for k in rc_fix_res.get("selected", []))
    if not rc_sel:
        return out

    p_ref = float(ex_s3["p_ref"])
    if p_ref <= 0.0:
        return out
    valid = ex_s3["valid"]
    is_pk = ex_s3["is_pk"]
    snr0 = ex_s3["snr_sp_db"]
    P_tot = ex_s3["P_tot"]
    C_LL, C_RR, C_LR = ex_s3["C_LL"], ex_s3["C_RR"], ex_s3["C_LR"]
    f0_97 = ex_s3["f0_97"]
    f_nyq = float(ex_s3["f_nyq"])
    proj_map_s0: Dict[int, Tuple[float, float, complex, float]] = base_s0["proj"]
    res_P_adj: np.ndarray = base_s0["res_P_mvdr_adj"]
    rc_scores = rc_fix_res["scores"]
    eps_p = 1e-12 * p_ref

    all_off_map = dict(sv.ALL_HARM_SHADOW_OFFSETS)
    high_off_map = dict(sv.HIGH_HARM_SHADOW_OFFSETS)
    roe_cache: Dict[int, float] = {}
    r19_cache: Dict[int, float] = {}

    def _get_roe(lo_k: int) -> float:
        if lo_k not in roe_cache:
            if (lo_k - 12) in sel_s0_set or (lo_k - 24) in sel_s0_set:
                roe_cache[lo_k] = 0.0
            else:
                lo_ki = lo_k - MIDI_LO_97
                rv, _, _ = fe.compute_r_oe_from_powers(P_tot[lo_ki], valid[lo_ki], float(f0_97[lo_ki]), f_nyq, p_ref)
                roe_cache[lo_k] = float(rv) if rv is not None else 0.0
        return roe_cache[lo_k]

    def _get_r19(lo_k: int) -> float:
        if lo_k not in r19_cache:
            lo_ki = lo_k - MIDI_LO_97
            if bool(valid[lo_ki, 0]) and bool(valid[lo_ki, 2]) and bool(valid[lo_ki, 4]):
                p1 = max(float(P_tot[lo_ki, 0]), 0.0)
                p3 = max(float(P_tot[lo_ki, 2]), 0.0)
                p5 = max(float(P_tot[lo_ki, 4]), 0.0)
                r19_cache[lo_k] = math.log((p3 + eps_p) / (math.sqrt(p1 * p5) + eps_p))
            else:
                r19_cache[lo_k] = 0.0
        return r19_cache[lo_k]

    for k in rc_sel:
        if k in sel_s0_set or not (MIDI_LO_97 <= k <= MIDI_HI_97):
            continue
        ki = k - MIDI_LO_97
        sc_add = float(rc_scores[ki])
        if sc_add <= 0.0:
            continue
        if k < MIDI_LO_88:
            out[ki] = sc_add
            continue
        # (a) Harmonic comb support
        if _n_h_hit(snr0, valid, is_pk, ki) < 2:
            continue
        # (b) Adjacent-semitone non-coincident MVDR skirt check
        if (k - 1) in sel_s0_set or (k + 1) in sel_s0_set:
            if not bool(is_pk[ki, 0]) or float(snr0[ki, 0]) < 10.0 or float(res_P_adj[ki, 0]) < 0.25 * float(P_tot[ki, 0]):
                continue
        # (c) Upper-harmonic shadow check vs every `lo_k in sel_s0`
        R_k = sv._estimate_key_projector(C_LL, C_RR, C_LR, is_pk, valid, snr0, ki, p_ref, skip_h1=((k - 12) in sel_s0_set))
        rejected = False
        for lo_k in sel_s0:
            off = k - lo_k
            if off <= 0:
                continue
            h_rat = all_off_map.get(off)
            if h_rat is not None:
                R_lo = proj_map_s0.get(lo_k)
                if R_lo is None:
                    continue
                ds = sv._stokes_dist_itd(R_lo[0], R_lo[1], R_lo[2], R_k[0], R_k[1], R_k[2], h_rat)
                if ds < 0.22:
                    if not ((off == 12 and _get_roe(lo_k) > 0.65) or (off == 19 and _get_r19(lo_k) > 0.65)):
                        rejected = True
                        break
                continue
            h_hi = high_off_map.get(off)
            if h_hi is not None:
                R_lo = proj_map_s0.get(lo_k)
                if R_lo is None:
                    continue
                lo_ki = lo_k - MIDI_LO_97
                ds = sv._stokes_dist_itd(R_lo[0], R_lo[1], R_lo[2], R_k[0], R_k[1], R_k[2], h_hi)
                d_ild = 0.5 * abs((R_lo[0] - R_lo[1]) - (R_k[0] - R_k[1]))
                if (d_ild < 0.14 or ds < 0.22) and float(P_tot[ki, 0]) < 0.10 * _p_env4(P_tot, valid, lo_ki):
                    rejected = True
                    break
        if not rejected:
            out[ki] = sc_add
    return out


# ---------------------------------------------------------------------------
# Principle 8 (`S1R-P8-G`) — Direct `G_rec_p12`, Per-Link Cap & `ece_tie` (`E89-G10`)
# ---------------------------------------------------------------------------
def compute_res_p_mvdr_p8_slot(
    ki_hi: int,
    ex_s3: Dict[str, Any],
    base_s0: Dict[str, Any],
    geom: Any,
) -> float:
    """Exact `(ki_hi, 0)` residual trace from `base_s0` sequential `w_h`/`proj`, capping strictly per link `(ki_hi, 0)`."""
    c00 = float(ex_s3["C_LL"][ki_hi, 0])
    c11 = float(ex_s3["C_RR"][ki_hi, 0])
    c01 = complex(ex_s3["C_LR"][ki_hi, 0])
    sel_s0: List[int] = base_s0["selected"]
    proj_map: Dict[int, Tuple[float, float, complex, float]] = base_s0["proj"]
    w_h_map: Dict[int, np.ndarray] = base_s0["w_h"]
    if not sel_s0:
        return max(0.0, c00 + c11)

    valid = ex_s3["valid"]
    P_tot = ex_s3["P_tot"]
    f_kh = geom.f_kh
    f_hi = float(f_kh[ki_hi, 0])

    for k_win in sel_s0:
        pk = proj_map.get(k_win)
        w_h = w_h_map.get(k_win)
        if pk is None or w_h is None:
            continue
        kw_i = k_win - MIDI_LO_97
        hs, tk, tm, kp = geom.skirt_links[kw_i]
        if len(hs) == 0:
            continue
        hit = (tk == ki_hi) & (tm == 0)
        if not np.any(hit):
            continue
        r00, r11, r01, _ = pk
        dw_tot = 0.0
        for idx in np.flatnonzero(hit):
            hj = int(hs[idx])
            w_link = float(w_h[hj])
            if abs(float(f_kh[kw_i, hj]) - f_hi) < 0.005 * f_hi:
                if 1 <= hj <= 7 and bool(valid[kw_i, hj - 1]) and bool(valid[kw_i, hj + 1]):
                    cap = math.sqrt(max(float(P_tot[kw_i, hj - 1]), 0.0) * max(float(P_tot[kw_i, hj + 1]), 0.0))
                    w_link = min(w_link, cap)
                else:
                    w_link = 0.5 * w_link
            dw_tot += w_link * float(kp[idx])
        c00 -= dw_tot * r00
        c11 -= dw_tot * r11
        c01 -= dw_tot * r01
        c00, c11, c01 = _project_psd_2x2_scalar(c00, c11, c01)
    return max(0.0, c00 + c11)


def build_s1r_p8_g_candidates(
    score_s1r0_97: np.ndarray,
    ex_s3: Dict[str, Any],
    base_s0: Dict[str, Any],
    geom: Any,
    rec_cache: Optional[Dict[str, Any]],
    tc_query: float,
    fe: Any,
) -> List[Dict[str, Any]]:
    """Emit scoped `k + 12` `G_rec_p12` inferred candidates (`v1.2 section 4`, strict 0-based `ki_hi = k`)."""
    assert len(score_s1r0_97) == N_KEYS_97
    p_ref = float(ex_s3["p_ref"])
    sel_s0: List[int] = base_s0["selected"]
    if rec_cache is None or p_ref <= 0.0 or not sel_s0 or float(base_s0.get("frame_p_max", 0.0)) <= 0.0:
        return []

    sc_g, ptrs = fe.query_recurrence_97(rec_cache, float(tc_query), min_dt_s=0.50, min_cos=0.35, top_k=3)
    if not ptrs:
        return []

    valid = ex_s3["valid"]
    P_tot = ex_s3["P_tot"]
    B_tot = ex_s3["B_tot"]
    sel_s0_set = set(sel_s0)
    out: List[Dict[str, Any]] = []
    for k in sel_s0:
        k_hi = k + 12
        if k_hi > MIDI_HI_97 or k_hi in sel_s0_set:
            continue
        ki_hi = k  # `(k + 12) - 12 == k` in strict 0-based `97`-key indexing (`[P-S1R-B1]`)
        if not bool(valid[ki_hi, 0]):
            continue
        x = float(sc_g[ki_hi])
        if x <= 0.0:
            continue
        res_p_hi = compute_res_p_mvdr_p8_slot(ki_hi, ex_s3, base_s0, geom)
        p_hi = float(P_tot[ki_hi, 0])
        b_hi = float(B_tot[ki_hi, 0])
        res_frac = res_p_hi / max(p_hi, 1e-18 * p_ref)
        improves_res_M = bool((p_hi > 1.2 * b_hi + 1e-8 * p_ref) and (res_frac > 0.02))
        out.append({
            "pitch_midi": int(k_hi),
            "anchor_lo": int(k),
            "evidence_status": "inferred",
            "inference_source": "recurrence_G",
            "non_causal_clip_context": True,
            "raw_score": x,
            "res_frac_hi": round(float(res_frac), 6),
            "improves_res_M": improves_res_M,
            "support_ptrs": ptrs[:2],
            "alternatives": [int(k_hi), "overtone_only"],
        })
    return out


def compute_ece_tie_m10(probs: np.ndarray, ys: np.ndarray, M: int = 10) -> Tuple[float, int, int]:
    """Adaptive tie-preserving equal-mass `M = 10` ECE (`E89-G10`, `v1.2 section 4`, `L104`)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    n = int(len(p))
    if n == 0:
        return 0.0, 0, 0
    vals, inv, cnts = np.unique(p, return_inverse=True, return_counts=True)
    sy = np.bincount(inv, weights=y, minlength=len(vals))
    bins: List[Tuple[int, float, float]] = []
    bn = 0
    bsy = 0.0
    bsp = 0.0
    done = 0
    for u, c_raw, s_raw in zip(vals, cnts, sy):
        c = int(c_raw)
        bn += c
        bsy += float(s_raw)
        bsp += float(c) * float(u)
        m_rem = int(M) - len(bins)
        if m_rem > 1 and bn * m_rem >= (n - done):
            bins.append((bn, bsy, bsp))
            done += bn
            bn = 0
            bsy = 0.0
            bsp = 0.0
    if bn > 0:
        bins.append((bn, bsy, bsp))
    ece = sum(abs(s_y - s_p) for _, s_y, s_p in bins) / float(n)
    return float(ece), len(bins), int(len(vals))


def calibration_metrics_s1r(probs: np.ndarray, ys: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """Always returns a `dict` (never top-level `None`, `[M-S1R-R2-N3]`) with `E89-G10` `ece_tie` fields."""
    n = int(len(ys))
    if n == 0:
        return {
            "n": 0, "low_n_flag": True,
            "brier": None, "nll": None,
            "ece_m10": None, "ece_tie": None,
            "ece_tie_n_bins": 0, "n_unique_p": 0,
            "ece_w10": None, "high_conf_fp_ge_080": 0,
        }
    p_raw = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    p = np.clip(p_raw, 1e-7, 1.0 - 1e-7)
    y = np.asarray(ys, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    hc_fp = int(np.sum((p_raw >= 0.80) & (y < 0.5)))

    order = np.argsort(p, kind="mergesort")
    ps, yss = p[order], y[order]
    edges = np.linspace(0, n, n_bins + 1).astype(np.int64)
    ece_m10 = 0.0
    for bi in range(n_bins):
        i0, i1 = int(edges[bi]), int(edges[bi + 1])
        if i1 > i0:
            ece_m10 += (float(i1 - i0) / float(n)) * abs(float(np.mean(yss[i0:i1])) - float(np.mean(ps[i0:i1])))

    ece_tie, ece_tie_n_bins, n_unique_p = compute_ece_tie_m10(p_raw, y, M=n_bins)

    bidx = np.clip(np.floor(p_raw * float(n_bins)).astype(np.int64), 0, n_bins - 1)
    ece_w10 = 0.0
    for bi in range(n_bins):
        m = bidx == bi
        if np.any(m):
            ece_w10 += abs(float(np.sum(y[m])) - float(np.sum(p_raw[m])))
    ece_w10 /= float(n)

    return {
        "n": n, "low_n_flag": bool(n < 50),
        "brier": round(brier, 4), "nll": round(nll, 4),
        "ece_m10": round(float(ece_m10), 4),
        "ece_tie": round(float(ece_tie), 4),
        "ece_tie_n_bins": int(ece_tie_n_bins),
        "n_unique_p": int(n_unique_p),
        "ece_w10": round(float(ece_w10), 4),
        "high_conf_fp_ge_080": hc_fp,
    }


def calibrate_s1r_p8_g(
    prior_rows: Sequence[Dict[str, Any]],
    g06_rows: Sequence[Dict[str, Any]],
    ctrl_rows: Sequence[Dict[str, Any]],
    n_ctrl6_slots: int,
    dig_sil_rows: Sequence[Dict[str, Any]],
    r0_rest_rows: Sequence[Dict[str, Any]],
    meas_mix_counts: Dict[str, Tuple[int, int, int]],
    sv: Any,
) -> Dict[str, Any]:
    """Fit 1D L2 Platt on `prior_42` (`a >= 0`), sweep `tau in [0.01..0.99]` (`1.01` sentinel, largest tie-break)."""
    raw_p = np.array([float(r["raw_score"]) for r in prior_rows], dtype=np.float64)
    y_p = np.array([1.0 if bool(r["is_tp"]) else 0.0 for r in prior_rows], dtype=np.float64)
    mu = float(np.mean(raw_p)) if len(raw_p) > 0 else 0.0
    sd = float(np.std(raw_p)) if len(raw_p) > 1 and float(np.std(raw_p)) > 1e-12 else 1.0
    z_p = (raw_p - mu) / sd
    a, b = sv._fit_platt_1d(z_p, y_p)

    def _pred_prob(rs: float) -> float:
        z = max(-30.0, min(30.0, a * ((float(rs) - mu) / sd) + b))
        return float(1.0 / (1.0 + math.exp(-z)))

    def _passes(r: Dict[str, Any], prob: float, tau: float) -> bool:
        return bool(prob >= tau and bool(r.get("improves_res_M", False)))

    probs_p = np.array([_pred_prob(r["raw_score"]) for r in prior_rows], dtype=np.float64)
    probs_g = np.array([_pred_prob(r["raw_score"]) for r in g06_rows], dtype=np.float64)
    probs_c = np.array([_pred_prob(r["raw_score"]) for r in ctrl_rows], dtype=np.float64)
    probs_ds = np.array([_pred_prob(r["raw_score"]) for r in dig_sil_rows], dtype=np.float64)
    probs_r0 = np.array([_pred_prob(r["raw_score"]) for r in r0_rest_rows], dtype=np.float64)

    prior_mids = sorted(k for k in meas_mix_counts if not k.startswith("G06_TB::"))
    g06_mids = sorted(k for k in meas_mix_counts if k.startswith("G06_TB::"))
    all_mids = sorted(meas_mix_counts.keys())

    def _eval_op(
        rows: Sequence[Dict[str, Any]], probs: np.ndarray,
        tau: Optional[float], mids: Sequence[str], apply_gate: bool,
    ) -> Tuple[float, Dict[str, Any]]:
        tp_add: Dict[str, int] = {m: 0 for m in mids}
        fp_add: Dict[str, int] = {m: 0 for m in mids}
        itp = ifp = 0
        for r, pr in zip(rows, probs):
            m = str(r["mix_id"])
            if m not in tp_add:
                continue
            if apply_gate and tau is not None and not _passes(r, float(pr), tau):
                continue
            if bool(r["is_tp"]):
                tp_add[m] += 1
                itp += 1
            else:
                fp_add[m] += 1
                ifp += 1
        f1s: List[float] = []
        tot_tp = tot_fp = tot_fn = 0
        for m in mids:
            btp, bfp, bfn = meas_mix_counts[m]
            tp = btp + tp_add[m]
            fp = bfp + fp_add[m]
            fn = max(0, bfn - tp_add[m])
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn
            f1s.append((2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)
        mf_raw = float(np.mean(f1s)) if f1s else 0.0
        mp = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
        mr = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
        mf1 = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
        return mf_raw, {
            "macro_f1": round(mf_raw, 4),
            "micro_f1": round(mf1, 4), "micro_p": round(mp, 4), "micro_r": round(mr, 4),
            "tp": int(tot_tp), "fp": int(tot_fp), "fn": int(tot_fn),
            "inferred_tp": int(itp), "inferred_fp": int(ifp), "inferred_n": int(itp + ifp),
        }

    base_prior_f1_raw, _ = _eval_op([], np.empty(0), None, prior_mids, False)
    ctrl6_max_fp_allowed = max(0, int(math.floor(0.01 * max(int(n_ctrl6_slots), 0))))
    best_tau = 1.01
    best_f1 = base_prior_f1_raw

    for t_int in range(1, 100):
        tau = round(t_int * 0.01, 2)
        ds_fp = sum(1 for r, pr in zip(dig_sil_rows, probs_ds) if _passes(r, float(pr), tau))
        if ds_fp > 0:
            continue
        r0_fp = sum(1 for r, pr in zip(r0_rest_rows, probs_r0) if _passes(r, float(pr), tau))
        if r0_fp > 0:
            continue
        c_fp = sum(1 for r, pr in zip(ctrl_rows, probs_c) if _passes(r, float(pr), tau) and not bool(r["is_tp"]))
        if c_fp > ctrl6_max_fp_allowed:
            continue
        raw_f1, _ = _eval_op(prior_rows, probs_p, tau, prior_mids, True)
        if raw_f1 > base_prior_f1_raw and raw_f1 >= best_f1:
            best_f1 = raw_f1
            best_tau = tau

    all_rows = list(prior_rows) + list(g06_rows)
    probs_a = np.concatenate([probs_p, probs_g]) if all_rows else np.empty(0, dtype=np.float64)
    y_g = np.array([1.0 if bool(r["is_tp"]) else 0.0 for r in g06_rows], dtype=np.float64)
    y_a = np.concatenate([y_p, y_g]) if all_rows else np.empty(0, dtype=np.float64)

    def _fmt_inf_only(itp: int, ifp: int, meas_fn: int) -> Dict[str, Any]:
        n_i = int(itp + ifp)
        rv = round(float(itp) / float(meas_fn), 4) if meas_fn > 0 else 0.0
        return {
            "n": n_i, "tp": int(itp), "fp": int(ifp),
            "fn": int(max(0, meas_fn - itp)),
            "p": round(float(itp) / float(n_i), 4) if n_i > 0 else None,
            "r": rv, "rec_vs_meas_fn": rv,
        }

    def _split_ops(rows: Sequence[Dict[str, Any]], probs: np.ndarray, mids: Sequence[str], ys: np.ndarray) -> Dict[str, Any]:
        _, meas = _eval_op([], np.empty(0), None, mids, False)
        _, cut = _eval_op(rows, probs, best_tau, mids, True)
        _, all_i = _eval_op(rows, probs, None, mids, False)
        keep_mask = np.array([_passes(r, float(pr), best_tau) for r, pr in zip(rows, probs)], dtype=bool) if rows else np.zeros(0, dtype=bool)
        meas_fn = int(meas["fn"])
        return {
            "n_candidates": int(len(rows)),
            "n_stripped_by_cutout": int(len(rows) - cut["inferred_n"]),
            "measured_only": meas,
            "measured_plus_inferred_tau": cut,
            "measured_plus_all_inferred": all_i,
            "inferred_only_all": _fmt_inf_only(all_i["inferred_tp"], all_i["inferred_fp"], meas_fn),
            "inferred_only_tau": _fmt_inf_only(cut["inferred_tp"], cut["inferred_fp"], meas_fn),
            "calibration": calibration_metrics_s1r(probs, ys, n_bins=10),
            "calibration_at_tau": calibration_metrics_s1r(probs[keep_mask], ys[keep_mask], n_bins=10),
        }

    return {
        "calibrator": {
            "type": "platt_1d_l2",
            "fit_split": "prior_42",
            "mu": round(mu, 6), "sd": round(sd, 6),
            "a": round(a, 6), "b": round(b, 6),
        },
        "tau_dev": float(best_tau),
        "n_ctrl6_slots": int(n_ctrl6_slots),
        "ctrl6_max_fp_allowed": int(ctrl6_max_fp_allowed),
        "digital_silence_inf_fp_at_tau": int(sum(1 for r, pr in zip(dig_sil_rows, probs_ds) if _passes(r, float(pr), best_tau))),
        "r0_03_04_inf_fp_at_tau": int(sum(1 for r, pr in zip(r0_rest_rows, probs_r0) if _passes(r, float(pr), best_tau))),
        "ctrl6_inf_fp_at_tau": int(sum(1 for r, pr in zip(ctrl_rows, probs_c) if _passes(r, float(pr), best_tau) and not bool(r["is_tp"]))),
        "prior_42": _split_ops(prior_rows, probs_p, prior_mids, y_p),
        "g06_18": _split_ops(g06_rows, probs_g, g06_mids, y_g),
        "all_60": _split_ops(all_rows, probs_a, all_mids, y_a),
    }
