#!/usr/bin/env python3
"""`G06-S3a` Track `S3a-Det` (`AXIS_REPRESENTATION`) Front-End Arms (`R71-Branch-G`, CPU-Only).

Implements certified byte-frozen `G06_S3a_ADDENDUM.md v1.1` (SHA-256 `2ddd41bc...`, §2)
and Director Entry 098 binding amendments (`E98-G1`, `[M-S3a-P-R2-N1]`, `[M-S3a-P-R2-N2]`):
- Zero edits to any frozen module (`B1..G06_S2`, `S3-0`) or `G06_S3a_ADDENDUM.md v1.1`.
- `S3a-0`: dispatches verbatim to frozen `g04_s3.run_g04s3_track` (sole official champion `B3`).
- `S3a-R1`: collinear-guarded `2x2` stereo-SCM orthogonal null-space residual `P_perp`
  (isotropy guard on individual `C_dom(k_d)` AND pooled `C_dom_b`, multi-masker collinearity
  `|u_i^H u_j|^2 >= 0.90`, abstain `P_perp = 0, C_perp = 0` otherwise, unified `u_perp_b`
  for `P_perp` & `B_perp`, `E98-G1` residual-frame `V_bg_view = cov_to_bloch6(0.5*B_perp*I)`).
- `S3a-R2`: convex-mean PSD pre-onset stereo positive innovation `Delta_+ C_LR`
  (guaranteed PSD `det(C_pre) >= 0`, exact decay-tail zero-leak for `gamma <= 0.85`,
  read-only `(frame_idx, V6_tot)` plumbing, `E98-G1` `H_base_innov` 12-step refit on `Delta_+ C`).
- `S3a-R3`: self-contained causal `N_B`-band `2x2` MVDR peeling directly on `v6_p` (`0 ms`
  lookahead, `c^2`-scaled ridge `1e-12 * p_ref`, isotropic skip, `w_h <= R_LL+R_RR`, `proj_psd_2x2`,
  uncollided-partial residual comb, `E98-G1` `V_hat_base = v6_p[:, N_B:] + eps`).
- `S3a-R4`: strictly causal (`t >= 10`, defensive `max(0, t - 10)` clamp) `120 ms` `>= 260 Hz`
  swell emergence (`d/dt log P > 0`, AM-tremolo guard, active-fundamental `median_gain_db < 3.0`,
  additive `swell_only=True` Step 7 path with zero `_d1_trig` side effects and causal `t_init_f = t`).
- Unified guarded `12`-step KL-MM admission (`share_k >= 0.04`, `delta_J < -1e-6 * sum(V_sub)`),
  populating `rep_admitted`, `pol6_override`, `w_h_override`, `h_override`, AND `pol6_by_k[k]`
  (`E98-G1`), with Step 7b `rep_eligible` pass-through preserving `R1_v2`, `R2a`, `active`,
  `just_closed`, `is_step8`, `is_checkpoint`, and `max_poly = 8`.
- Strictly pure import (`AST top_expr == []`), LF `cr = 0`, trailing LF, `0` literal at-signs,
  `allow_pickle = False`, `proxy_cache = None` default, fresh `s3a_cache = {}` per `(item, arm)`.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88

ADDENDUM_V11_REL = "studies/G06_S3_attribution_clustering/G06_S3a_ADDENDUM.md"
ADDENDUM_V11_SHA = "2ddd41bc5eec75ce2db81c76d1943f1cbb10687899a94dc7c7876002b7cc47a7"

ALL_DET_ARMS: Tuple[str, ...] = (
    "S3a-0",
    "S3a-R1",
    "S3a-R2",
    "S3a-R3",
    "S3a-R4",
)
CAND_DET_ARMS: Tuple[str, ...] = (
    "S3a-R1",
    "S3a-R2",
    "S3a-R3",
    "S3a-R4",
)
TRACK_DET_CAUSALITY_BY_ARM: Dict[str, str] = {
    "S3a-0": "causal-tracker-d15",
    "S3a-R1": "causal-tracker-d15",
    "S3a-R2": "causal-tracker-d15",
    "S3a-R3": "causal-tracker-d15",
    "S3a-R4": "causal-tracker-d15",
}

_COMPILED_TRACK_S3A: Optional[Any] = None
_COMPILED_TRACK_S3A_SRC: str = ""


class S3aDetConfig:
    """Frozen single-factor `G06-S3a` Track `S3a-Det` arm configuration."""

    arm: str = "S3a-0"

    def __post_init__(self) -> None:
        if type(self.arm) is not str or self.arm not in ALL_DET_ARMS:
            raise ValueError(f"S3aDetConfig.arm must be in {ALL_DET_ARMS}, got {self.arm!r}")

    def is_default_b3(self) -> bool:
        return self.arm == "S3a-0"

    def causality_tag(self) -> str:
        return "causal-tracker-d15"


S3aDetConfig = dataclasses.dataclass(frozen=True)(S3aDetConfig)

DET_CFG_BY_ARM: Dict[str, S3aDetConfig] = {a: S3aDetConfig(arm=a) for a in ALL_DET_ARMS}


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"G06-S3a patch {label!r}: expected exactly 1 match, found {cnt}.")
    return src.replace(old, new, 1)


# =============================================================================
# 1. Exact `2x2` Hermitian SCM <-> Bloch-6 Algebra (`c^0` & `L <-> R` Exact)
# =============================================================================
def bloch6_to_cov(v6: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `(6, ...)` Bloch-6 tensor `[PL, PR, PM, PS, PCp, PCm]` to `(c_ll, c_rr, c_lr)`."""
    arr = np.asarray(v6, dtype=np.float64)
    c_ll = np.maximum(arr[0], 0.0)
    c_rr = np.maximum(arr[1], 0.0)
    re_lr = 0.5 * (arr[2] - arr[3])
    im_lr = 0.5 * (arr[4] - arr[5])
    c_lr = re_lr + 1j * im_lr
    return c_ll, c_rr, c_lr


def cov_to_bloch6(
    c_ll: np.ndarray,
    c_rr: np.ndarray,
    c_lr: np.ndarray,
) -> np.ndarray:
    """Convert `(c_ll, c_rr, c_lr)` Hermitian `2x2` arrays to `(6, ...)` Bloch-6."""
    ll = np.maximum(np.asarray(c_ll, dtype=np.float64), 0.0)
    rr = np.maximum(np.asarray(c_rr, dtype=np.float64), 0.0)
    lr = np.asarray(c_lr, dtype=np.complex128)
    s = ll + rr
    re2 = 2.0 * lr.real
    im2 = 2.0 * lr.imag
    pm = np.maximum(0.5 * (s + re2), 0.0)
    ps = np.maximum(0.5 * (s - re2), 0.0)
    pcp = np.maximum(0.5 * (s + im2), 0.0)
    pcm = np.maximum(0.5 * (s - im2), 0.0)
    return np.stack([ll, rr, pm, ps, pcp, pcm], axis=0)


def proj_psd_2x2(
    c_ll: np.ndarray,
    c_rr: np.ndarray,
    c_lr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form `2x2` Hermitian PSD cone projection (`c^0` & `L <-> R` symmetric)."""
    ll = np.maximum(np.asarray(c_ll, dtype=np.float64), 0.0)
    rr = np.maximum(np.asarray(c_rr, dtype=np.float64), 0.0)
    lr = np.asarray(c_lr, dtype=np.complex128).copy()
    r_max = np.sqrt(ll * rr)
    mag = np.abs(lr)
    over = mag > r_max
    if np.any(over):
        scale = np.where(over, r_max / np.maximum(mag, 1e-300), 1.0)
        lr = lr * scale
    return ll, rr, lr


def proj_psd_2x2_scalar(
    c_ll: float,
    c_rr: float,
    c_lr: complex,
) -> Tuple[float, float, complex]:
    ll = max(float(c_ll), 0.0)
    rr = max(float(c_rr), 0.0)
    r_max = math.sqrt(ll * rr)
    mag = abs(c_lr)
    if mag > r_max:
        c_lr = c_lr * (r_max / max(mag, 1e-300))
    return ll, rr, complex(c_lr)


def eig2x2_principal(
    c_ll: float,
    c_rr: float,
    c_lr: complex,
    eps: float,
) -> Tuple[float, float, Optional[Tuple[complex, complex]], Optional[Tuple[complex, complex]]]:
    """Closed-form `2x2` Hermitian principal eigenvector + orthogonal complement.

    Returns `(lam1, lam2, u_dom, u_perp)` with `u_dom = u_perp = None` whenever
    `(lam1 - lam2) <= 1e-6 * (abs(lam1) + abs(lam2) + eps)` (exact `L <-> R` isotropy guard!).
    """
    tr = float(c_ll) + float(c_rr)
    diff = float(c_ll) - float(c_rr)
    mag = abs(c_lr)
    rad = math.hypot(0.5 * diff, mag)
    lam1 = 0.5 * tr + rad
    lam2 = 0.5 * tr - rad
    if (lam1 - lam2) <= 1e-6 * (abs(lam1) + abs(lam2) + eps):
        return lam1, lam2, None, None
    if c_ll >= c_rr:
        v0 = complex(lam1 - float(c_rr), 0.0)
        v1 = complex(c_lr.conjugate())
    else:
        v0 = complex(c_lr)
        v1 = complex(lam1 - float(c_ll), 0.0)
    nrm = math.hypot(abs(v0), abs(v1))
    if nrm <= 1e-300:
        return lam1, lam2, None, None
    u0 = v0 / nrm
    u1 = v1 / nrm
    p0 = -u1.conjugate()
    p1 = u0.conjugate()
    return lam1, lam2, (u0, u1), (p0, p1)


def quad_form_2x2(
    u: Tuple[complex, complex],
    c_ll: float,
    c_rr: float,
    c_lr: complex,
) -> float:
    """Compute real `Re(u^H C u)` for `2x2` Hermitian matrix `C`."""
    u0, u1 = u
    a = u0.real * u0.real + u0.imag * u0.imag
    b = u1.real * u1.real + u1.imag * u1.imag
    cross = (u0.conjugate() * c_lr * u1).real
    return float(a * c_ll + b * c_rr + 2.0 * cross)


def pos_part_herm2x2_arrays(
    d_ll: np.ndarray,
    d_rr: np.ndarray,
    d_lr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact positive semidefinite part `Delta_+ D` of `2x2` Hermitian arrays `D(b)`.

    Handles all 3 regimes without degeneracy:
    - `lam2 >= 0`: `Delta_+ D = D` (exact, zero eigenvector ambiguity)
    - `lam1 <= 0`: `Delta_+ D = 0` (exact decay-tail zero-leak!)
    - `lam1 > 0 > lam2`: `lam1 - lam2 > 0` strictly -> `Delta_+ D = lam1 * u1 u1^H` (exact `L <-> R` & `c^0`).
    """
    ll = np.asarray(d_ll, dtype=np.float64)
    rr = np.asarray(d_rr, dtype=np.float64)
    lr = np.asarray(d_lr, dtype=np.complex128)
    tr = ll + rr
    rad = np.hypot(0.5 * (ll - rr), np.abs(lr))
    lam1 = 0.5 * tr + rad
    lam2 = 0.5 * tr - rad

    out_ll = np.zeros_like(ll)
    out_rr = np.zeros_like(rr)
    out_lr = np.zeros_like(lr)

    both_pos = lam2 >= 0.0
    if np.any(both_pos):
        out_ll[both_pos] = np.maximum(ll[both_pos], 0.0)
        out_rr[both_pos] = np.maximum(rr[both_pos], 0.0)
        out_lr[both_pos] = lr[both_pos]

    mixed = (lam1 > 0.0) & (~both_pos)
    if np.any(mixed):
        l1 = lam1[mixed]
        m_ll = ll[mixed]
        m_rr = rr[mixed]
        m_lr = lr[mixed]
        ge = m_ll >= m_rr
        v0 = np.where(ge, (l1 - m_rr).astype(np.complex128), m_lr)
        v1 = np.where(ge, np.conj(m_lr), (l1 - m_ll).astype(np.complex128))
        nrm2 = np.maximum(v0.real * v0.real + v0.imag * v0.imag + v1.real * v1.real + v1.imag * v1.imag, 1e-300)
        scale = l1 / nrm2
        out_ll[mixed] = scale * (v0.real * v0.real + v0.imag * v0.imag)
        out_rr[mixed] = scale * (v1.real * v1.real + v1.imag * v1.imag)
        out_lr[mixed] = scale * (v0 * np.conj(v1))

    return proj_psd_2x2(out_ll, out_rr, out_lr)


def ild_from_cov_scalar(c_ll: float, c_rr: float, eps: float) -> float:
    return float((c_ll - c_rr) / (c_ll + c_rr + eps))


def norm_pol6_checked(v: np.ndarray, eps: float) -> Optional[np.ndarray]:
    """Normalize `6`-ch polarization vector; return `None` if `v0 + v1 <= eps` (`[M-S3a-P-R2-N1]`)."""
    arr = np.maximum(np.asarray(v, dtype=np.float64).ravel()[:6], 0.0)
    if arr.size < 6:
        return None
    s = float(arr[0] + arr[1])
    if s <= eps or not math.isfinite(s):
        return None
    out = arr / s
    if not np.all(np.isfinite(out)):
        return None
    return out


# =============================================================================
# 2. Shared Guard Helpers (`_is_fifth_imd_ghost`, `c5_suboct_allows` Context)
# =============================================================================
def _is_fifth_imd_ghost_frame(
    k_lo: int,
    active_S: Sequence[int],
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
) -> bool:
    ko, k5 = k_lo + 12, k_lo + 19
    if (ko not in active_S) or (k5 not in active_S):
        return False
    ki = k_lo - MIDI_LO
    p_up = max(float(p_raw_db[ko - MIDI_LO, 0]), float(p_raw_db[k5 - MIDI_LO, 0]))
    if any(float(tbcr_db[ki, hi]) >= 12.0 and float(p_raw_db[ki, hi] - p_up) >= -18.0 for hi in (4, 6, 10)):
        return False
    if float(p_raw_db[ki, 0]) < (p_up - 32.0):
        return True
    if float(p_raw_db[ki, 0]) >= (p_up - 18.0):
        return False
    fp_lo = float(f_peak_h1[ki])
    fp_oct = float(f_peak_h1[ko - MIDI_LO])
    fp_5th = float(f_peak_h1[k5 - MIDI_LO])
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


def _suboct_ctx(
    S_base: Sequence[int],
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    cal: Mapping[str, Any],
    b1_mod: Any,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    flat_h1 = float(cal["flat_floor_h1"])
    p_frame_max = float(np.max(p_raw_db[:, :4]))
    h1_pass = np.zeros(N_KEYS, dtype=bool)
    ct_err = np.zeros(N_KEYS, dtype=np.float64)
    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        p_ref_h = float(np.max(p_raw_db[ki, 1:4]))
        h1_rel = float(p_raw_db[ki, 0] - p_ref_h) if p_ref_h > -190.0 else 0.0
        if (h1_rel >= flat_h1) and (float(tbcr_db[ki, 0]) >= 6.0):
            h1_pass[ki] = True
        fp = float(f_peak_h1[ki])
        if fp > 0.0:
            ct_err[ki] = 1200.0 * math.log2(max(fp, 1.0) / float(b1_mod.midi_to_hz(k)))
    ct_ref = float(np.median([ct_err[ka - MIDI_LO] for ka in S_base])) if S_base else 0.0
    return h1_pass, ct_err, p_frame_max, ct_ref


def _valid_h_bands(key_h_band: np.ndarray, ki: int, max_h: int = 6) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for hi in range(min(max_h, key_h_band.shape[1])):
        b = int(key_h_band[ki, hi])
        if b >= 0:
            out.append((hi + 1, b))
    return out


# =============================================================================
# 3. Four Single-Factor Orthogonal Front-End Views (`S3a-R1..R4`)
# =============================================================================
def compute_s3a_r1_view_and_cands(
    v6_p: np.ndarray,
    S_base: Sequence[int],
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    h1_is_peak: Optional[np.ndarray],
    cal: Mapping[str, Any],
    b1_mod: Any,
    g04_s3_mod: Any,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, np.ndarray, float]]]:
    """Arm `S3a-R1`: collinear-guarded `2x2` stereo-SCM orthogonal null-space residual `P_perp`.

    Returns `(V_view [6, N_B], V_bg_view [6, N_B], ranked_cands [(k, pol6_k, score), ...])`.
    Implements `v1.1 §2.2 S3a-R1`, `E98-G1`, and `[M-S3a-P-R2-N1]`.
    """
    N_B = int(b1_mod.N_B)
    key_h_band = cal["key_h_band"]
    c_ll, c_rr, c_lr = bloch6_to_cov(v6_p[:, :N_B])
    b_ll, b_rr, b_lr = bloch6_to_cov(v6_p[:, N_B:])
    P_h = c_ll + c_rr
    P_b = b_ll + b_rr
    p_ref = max(float(np.mean(P_h)), 1e-30)
    eps = 1e-12 * p_ref
    p_h_max = max(float(np.max(P_h)), eps)

    if not S_base:
        v_bg = cov_to_bloch6(0.5 * np.maximum(P_b, eps), 0.5 * np.maximum(P_b, eps), np.zeros(N_B, dtype=np.complex128))
        return np.zeros((6, N_B), dtype=np.float64), v_bg, []

    s_sorted = sorted({int(k) for k in S_base if MIDI_LO <= int(k) <= MIDI_HI})
    s_set = set(s_sorted)

    # Claim map `M_b` over `h = 1..9` and `h = 1..6` occupancy for uncollided pooling
    M_b: List[List[int]] = [[] for _ in range(N_B)]
    claim_h6_cnt = np.zeros(N_B, dtype=np.int32)
    h6_by_kd: Dict[int, List[int]] = {}
    for kd in s_sorted:
        kdi = kd - MIDI_LO
        b_h6 = sorted({b for _, b in _valid_h_bands(key_h_band, kdi, 6)})
        h6_by_kd[kd] = b_h6
        for b in b_h6:
            claim_h6_cnt[b] += 1
        b_h9 = sorted({b for _, b in _valid_h_bands(key_h_band, kdi, 9)})
        for b in b_h9:
            M_b[b].append(kd)

    # Step 1: Active masker steering vectors with exact isotropy guard
    c_dom_by_kd: Dict[int, Tuple[float, float, complex]] = {}
    u_dom_by_kd: Dict[int, Optional[Tuple[complex, complex]]] = {}
    for kd in s_sorted:
        b_h6 = h6_by_kd[kd]
        b_uncoll = [b for b in b_h6 if int(claim_h6_cnt[b]) == 1]
        b_pool = b_uncoll if len(b_uncoll) >= 2 else b_h6
        if not b_pool:
            c_dom_by_kd[kd] = (0.0, 0.0, 0.0j)
            u_dom_by_kd[kd] = None
            continue
        dll = float(np.sum(c_ll[b_pool]))
        drr = float(np.sum(c_rr[b_pool]))
        dlr = complex(np.sum(c_lr[b_pool]))
        dll, drr, dlr = proj_psd_2x2_scalar(dll, drr, dlr)
        c_dom_by_kd[kd] = (dll, drr, dlr)
        _, _, u_d, _ = eig2x2_principal(dll, drr, dlr, eps)
        u_dom_by_kd[kd] = u_d

    # Step 2: Exact `C^2` collinearity guard & unified `u_perp_b` for `P_perp` and `B_perp`
    P_perp = np.zeros(N_B, dtype=np.float64)
    B_perp = np.maximum(P_b, eps).copy()
    cp_ll = np.zeros(N_B, dtype=np.float64)
    cp_rr = np.zeros(N_B, dtype=np.float64)
    cp_lr = np.zeros(N_B, dtype=np.complex128)

    for b in range(N_B):
        mb = M_b[b]
        if len(mb) == 0:
            P_perp[b] = float(P_h[b])
            B_perp[b] = max(float(P_b[b]), eps)
            cp_ll[b] = float(c_ll[b])
            cp_rr[b] = float(c_rr[b])
            cp_lr[b] = complex(c_lr[b])
            continue
        if any(u_dom_by_kd[kd] is None for kd in mb):
            continue
        collinear_ok = True
        if len(mb) >= 2:
            for i in range(len(mb)):
                ui = u_dom_by_kd[mb[i]]
                assert ui is not None
                for j in range(i + 1, len(mb)):
                    uj = u_dom_by_kd[mb[j]]
                    assert uj is not None
                    ip = ui[0].conjugate() * uj[0] + ui[1].conjugate() * uj[1]
                    if (ip.real * ip.real + ip.imag * ip.imag) < 0.90:
                        collinear_ok = False
                        break
                if not collinear_ok:
                    break
        if not collinear_ok:
            continue
        # Pool `C_dom_b` over collinear maskers & verify pooled isotropy (`[M-S3a-P-R2-N1]`)
        pll = sum(c_dom_by_kd[kd][0] for kd in mb)
        prr = sum(c_dom_by_kd[kd][1] for kd in mb)
        plr = sum(c_dom_by_kd[kd][2] for kd in mb)
        pll, prr, plr = proj_psd_2x2_scalar(pll, prr, plr)
        _, _, _, u_pb = eig2x2_principal(pll, prr, plr, eps)
        if u_pb is None:
            continue
        pp_val = max(0.0, quad_form_2x2(u_pb, float(c_ll[b]), float(c_rr[b]), complex(c_lr[b])))
        bp_val = max(eps, quad_form_2x2(u_pb, float(b_ll[b]), float(b_rr[b]), complex(b_lr[b])))
        P_perp[b] = pp_val
        B_perp[b] = bp_val
        p0, p1 = u_pb
        cp_ll[b] = pp_val * (p0.real * p0.real + p0.imag * p0.imag)
        cp_rr[b] = pp_val * (p1.real * p1.real + p1.imag * p1.imag)
        cp_lr[b] = pp_val * (p0 * p1.conjugate())

    V_view = cov_to_bloch6(cp_ll, cp_rr, cp_lr)
    V_bg_view = cov_to_bloch6(0.5 * B_perp, 0.5 * B_perp, np.zeros(N_B, dtype=np.complex128))
    rho_perp = P_perp / (P_h + eps)
    snr_perp_db = 10.0 * np.log10((P_perp + eps) / (B_perp + eps))

    # Step 4: Candidate proposal
    is_pk = np.ones(N_KEYS, dtype=bool) if h1_is_peak is None else np.asarray(h1_is_peak, dtype=bool)
    h1_pass, ct_err, p_frame_max, ct_ref = _suboct_ctx(s_sorted, p_raw_db, tbcr_db, f_peak_h1, cal, b1_mod)
    cands: List[Tuple[float, int, np.ndarray]] = []

    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        if k in s_set:
            continue
        b1 = int(key_h_band[ki, 0])
        if b1 < 0:
            continue
        h_bands = _valid_h_bands(key_h_band, ki, 6)
        if not any(len(M_b[b]) > 0 for h, b in h_bands if h <= 3):
            continue
        hit_bands: List[int] = []
        h1_hit = False
        snr_sum = 0.0
        for h, b in h_bands:
            if len(M_b[b]) >= 1:
                ok = bool(snr_perp_db[b] >= 8.0 and rho_perp[b] >= 0.12)
            else:
                ok = bool(snr_perp_db[b] >= 8.0 and (bool(is_pk[ki]) if h == 1 else True))
            if ok:
                hit_bands.append(b)
                snr_sum += float(snr_perp_db[b])
                if h == 1:
                    h1_hit = True
        if (not h1_hit) or len(hit_bands) < 2:
            continue
        if 10.0 * math.log10((float(P_perp[b1]) + eps) / p_h_max) < -34.0:
            continue
        if _is_fifth_imd_ghost_frame(k, s_sorted, p_raw_db, tbcr_db, f_peak_h1):
            continue
        if not g04_s3_mod.c5_suboct_allows(
            k, s_sorted, bool(h1_pass[ki]), float(tbcr_db[ki, 0]),
            float(p_raw_db[ki, 0]), p_frame_max, float(ct_err[ki]), ct_ref,
        ):
            continue
        pol_k = norm_pol6_checked(np.sum(V_view[:, hit_bands], axis=1), eps)
        if pol_k is None:
            continue
        cands.append((-snr_sum, k, pol_k))

    cands.sort(key=lambda x: (x[0], x[1]))
    ranked = [(k, pol_k, -neg_sc) for neg_sc, k, pol_k in cands[:3]]
    return V_view, V_bg_view, ranked


def compute_s3a_r2_view_and_cands(
    v6_p: np.ndarray,
    frame_idx: int,
    v6_pre_frames: Optional[np.ndarray],
    S_base: Sequence[int],
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    cal: Mapping[str, Any],
    b1_mod: Any,
    g04_s3_mod: Any,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, np.ndarray, float]]]:
    """Arm `S3a-R2`: convex-mean PSD pre-onset stereo positive innovation `Delta_+ C_LR`.

    `v6_pre_frames`: shape `(n_pre, 6, N_B)` sliced strictly over `pre_slice = range(max(0, t-4), max(1, t-1))`.
    Guaranteed PSD `det(C_pre) >= 0` on `100%` of inputs and exact `Delta_+ C == 0` on decaying tails `gamma <= 0.85`.
    Implements `v1.1 §2.2 S3a-R2`, `E98-G1`, and `[M-S3a-P-R2-N1]`.
    """
    N_B = int(b1_mod.N_B)
    key_h_band = cal["key_h_band"]
    c_ll, c_rr, c_lr = bloch6_to_cov(v6_p[:, :N_B])
    b_ll, b_rr, b_lr = bloch6_to_cov(v6_p[:, N_B:])
    P_h = c_ll + c_rr
    P_b = b_ll + b_rr
    p_ref = max(float(np.mean(P_h)), 1e-30)
    eps = 1e-12 * p_ref
    p_h_max = max(float(np.max(P_h)), eps)

    if frame_idx < 2 or v6_pre_frames is None or v6_pre_frames.shape[0] == 0:
        v_bg = cov_to_bloch6(0.5 * np.maximum(P_b, eps), 0.5 * np.maximum(P_b, eps), np.zeros(N_B, dtype=np.complex128))
        return np.zeros((6, N_B), dtype=np.float64), v_bg, []

    # Step 1: Convex arithmetic mean of PSD-projected `C_tot(u, b)` -> guaranteed PSD `C_pre(b)`
    n_pre = int(v6_pre_frames.shape[0])
    pre_ll = np.zeros(N_B, dtype=np.float64)
    pre_rr = np.zeros(N_B, dtype=np.float64)
    pre_lr = np.zeros(N_B, dtype=np.complex128)
    for u in range(n_pre):
        u_ll, u_rr, u_lr = proj_psd_2x2(*bloch6_to_cov(v6_pre_frames[u, :, :N_B]))
        pre_ll += u_ll
        pre_rr += u_rr
        pre_lr += u_lr
    inv_n = 1.0 / float(n_pre)
    pre_ll *= inv_n
    pre_rr *= inv_n
    pre_lr *= inv_n

    # Step 2: Closed-form positive innovation `Delta_+ C = (C_post - 0.85 * C_pre)_+`
    d_ll = c_ll - 0.85 * pre_ll
    d_rr = c_rr - 0.85 * pre_rr
    d_lr = c_lr - 0.85 * pre_lr
    dp_ll, dp_rr, dp_lr = pos_part_herm2x2_arrays(d_ll, d_rr, d_lr)
    dp_P = dp_ll + dp_rr
    V_view = cov_to_bloch6(dp_ll, dp_rr, dp_lr)

    P_pre = pre_ll + pre_rr
    B_innov = np.maximum(np.maximum(P_b, 0.10 * P_pre), eps)
    V_bg_view = cov_to_bloch6(0.5 * B_innov, 0.5 * B_innov, np.zeros(N_B, dtype=np.complex128))
    tbcr_innov_db = 10.0 * np.log10((dp_P + eps) / (B_innov + eps))
    g_innov = dp_P / (P_pre + eps)

    s_sorted = sorted({int(k) for k in S_base if MIDI_LO <= int(k) <= MIDI_HI})
    s_set = set(s_sorted)

    # Precompute `N_B`-band helpers for `lo_k in S_base`
    lo_ild_post: Dict[int, float] = {}
    lo_roe_innov: Dict[int, float] = {}
    lo_r19_innov: Dict[int, float] = {}
    lo_dp_b1: Dict[int, float] = {}
    for lo_k in s_sorted:
        lki = lo_k - MIDI_LO
        b4 = [b for _, b in _valid_h_bands(key_h_band, lki, 4)]
        if b4:
            lo_ild_post[lo_k] = ild_from_cov_scalar(float(np.sum(c_ll[b4])), float(np.sum(c_rr[b4])), eps)
        else:
            lo_ild_post[lo_k] = 0.0
        b1_lo = int(key_h_band[lki, 0])
        lo_dp_b1[lo_k] = float(dp_P[b1_lo]) if b1_lo >= 0 else 0.0
        ev_p = [float(dp_P[int(key_h_band[lki, h - 1])]) for h in (2, 4, 6) if int(key_h_band[lki, h - 1]) >= 0]
        od_p = [float(dp_P[int(key_h_band[lki, h - 1])]) for h in (1, 3, 5) if int(key_h_band[lki, h - 1]) >= 0]
        if len(ev_p) >= 2 and len(od_p) >= 2:
            lo_roe_innov[lo_k] = math.log((float(np.mean(ev_p)) + eps) / (float(np.mean(od_p)) + eps))
        else:
            lo_roe_innov[lo_k] = 0.0
        b_h1 = int(key_h_band[lki, 0])
        b_h3 = int(key_h_band[lki, 2])
        b_h5 = int(key_h_band[lki, 4])
        if b_h1 >= 0 and b_h3 >= 0 and b_h5 >= 0:
            lo_r19_innov[lo_k] = math.log((float(dp_P[b_h3]) + eps) / (math.sqrt(float(dp_P[b_h1]) * float(dp_P[b_h5])) + eps))
        else:
            lo_r19_innov[lo_k] = 0.0

    h1_pass, ct_err, p_frame_max, ct_ref = _suboct_ctx(s_sorted, p_raw_db, tbcr_db, f_peak_h1, cal, b1_mod)
    cands: List[Tuple[float, int, np.ndarray]] = []

    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        if k in s_set:
            continue
        b1 = int(key_h_band[ki, 0])
        if b1 < 0:
            continue
        if float(tbcr_innov_db[b1]) < 6.0 or float(g_innov[b1]) < 0.35:
            continue
        if 10.0 * math.log10((float(dp_P[b1]) + eps) / p_h_max) < -34.0:
            continue
        h_bands = _valid_h_bands(key_h_band, ki, 6)
        hit_bands: List[int] = []
        tb_sum = 0.0
        for _, b in h_bands:
            if float(tbcr_innov_db[b]) >= 6.0 and float(g_innov[b]) >= 0.35:
                hit_bands.append(b)
                tb_sum += float(tbcr_innov_db[b])
        if len(hit_bands) < 2:
            continue

        # Harmonic guard against every `lo_k in S_base` with `off in {12, 19, 24}`
        b4_k = [b for _, b in _valid_h_bands(key_h_band, ki, 4)]
        ild_k_innov = ild_from_cov_scalar(float(np.sum(dp_ll[b4_k])), float(np.sum(dp_rr[b4_k])), eps) if b4_k else 0.0
        harm_blocked = False
        for lo_k in s_sorted:
            off = k - lo_k
            if off not in (12, 19, 24):
                continue
            d_ild_in = 0.5 * abs(lo_ild_post[lo_k] - ild_k_innov)
            if d_ild_in >= 0.14:
                continue
            if off == 12 and lo_roe_innov[lo_k] > 0.65:
                continue
            if off == 19 and lo_r19_innov[lo_k] > 0.65:
                continue
            if off == 24 and float(dp_P[b1]) >= 0.25 * lo_dp_b1[lo_k] and lo_roe_innov[lo_k] > 0.65:
                continue
            harm_blocked = True
            break
        if harm_blocked:
            continue
        if _is_fifth_imd_ghost_frame(k, s_sorted, p_raw_db, tbcr_db, f_peak_h1):
            continue
        if not g04_s3_mod.c5_suboct_allows(
            k, s_sorted, bool(h1_pass[ki]), float(tbcr_db[ki, 0]),
            float(p_raw_db[ki, 0]), p_frame_max, float(ct_err[ki]), ct_ref,
        ):
            continue
        pol_k = norm_pol6_checked(np.sum(V_view[:, hit_bands], axis=1), eps)
        if pol_k is None:
            continue
        cands.append((-tb_sum, k, pol_k))

    cands.sort(key=lambda x: (x[0], x[1]))
    ranked = [(k, pol_k, -neg_sc) for neg_sc, k, pol_k in cands[:3]]
    return V_view, V_bg_view, ranked


def compute_s3a_r3_view_and_cands(
    v6_p: np.ndarray,
    S_base: Sequence[int],
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    h1_is_peak: Optional[np.ndarray],
    cal: Mapping[str, Any],
    b1_mod: Any,
    g04_s3_mod: Any,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, np.ndarray, float]]]:
    """Arm `S3a-R3`: self-contained causal `N_B`-band `2x2` MVDR peeling + uncollided-partial comb.

    Zero call to `(97, 9)` `build_s1r0_mvdr_base` or centered `S3SCMMatchedBank`; strictly `0 ms` lookahead.
    Implements `v1.1 §2.2 S3a-R3`, `E98-G1`, `[M-S3a-P-R2-N1]`, and `[M-S3a-P-R2-N2]`.
    """
    N_B = int(b1_mod.N_B)
    S3_CENTERS = np.asarray(b1_mod.S3_CENTERS, dtype=np.float64)
    key_h_band = cal["key_h_band"]
    c_ll, c_rr, c_lr = bloch6_to_cov(v6_p[:, :N_B])
    b_ll, b_rr, _ = bloch6_to_cov(v6_p[:, N_B:])
    P_h = c_ll + c_rr
    P_b = b_ll + b_rr
    p_ref = max(float(np.mean(P_h)), 1e-30)
    eps = 1e-12 * p_ref  # Strictly `c^2`-scaled ridge (`[M-S3a-P-R2-N2]`)
    p_h_max = max(float(np.max(P_h)), eps)
    V_bg_view = np.maximum(np.asarray(v6_p[:, N_B:], dtype=np.float64), 0.0)

    if not S_base:
        return np.zeros((6, N_B), dtype=np.float64), V_bg_view, []

    s_sorted = sorted({int(k) for k in S_base if MIDI_LO <= int(k) <= MIDI_HI})
    s_set = set(s_sorted)

    R_LL = c_ll.copy()
    R_RR = c_rr.copy()
    R_LR = c_lr.copy()

    # Step 1: Deterministic `N_B`-band `2x2` MVDR peeling over `sorted(S_base)`
    claim_h6_cnt = np.zeros(N_B, dtype=np.int32)
    h6_by_kd: Dict[int, List[int]] = {}
    for kd in s_sorted:
        b_h6 = sorted({b for _, b in _valid_h_bands(key_h_band, kd - MIDI_LO, 6)})
        h6_by_kd[kd] = b_h6
        for b in b_h6:
            claim_h6_cnt[b] += 1

    lo_ild_dom: Dict[int, float] = {}
    lo_roe_nb: Dict[int, float] = {}
    for kd in s_sorted:
        kdi = kd - MIDI_LO
        b_h6 = h6_by_kd[kd]
        b_uncoll = [b for b in b_h6 if int(claim_h6_cnt[b]) == 1]
        b_pool = b_uncoll if len(b_uncoll) >= 2 else b_h6
        # Compute `lo_ild_dom` on raw `C` and `lo_roe_nb` on raw `P_h`
        if b_pool:
            lo_ild_dom[kd] = ild_from_cov_scalar(float(np.sum(c_ll[b_pool])), float(np.sum(c_rr[b_pool])), eps)
        else:
            lo_ild_dom[kd] = 0.0
        ev_p = [float(P_h[int(key_h_band[kdi, h - 1])]) for h in (2, 4, 6) if int(key_h_band[kdi, h - 1]) >= 0]
        od_p = [float(P_h[int(key_h_band[kdi, h - 1])]) for h in (1, 3, 5) if int(key_h_band[kdi, h - 1]) >= 0]
        if len(ev_p) >= 2 and len(od_p) >= 2:
            lo_roe_nb[kd] = math.log((float(np.mean(ev_p)) + eps) / (float(np.mean(od_p)) + eps))
        else:
            lo_roe_nb[kd] = 0.0

        # Estimate steering projector from current residual `(R_LL, R_RR, R_LR)`
        if not b_pool:
            continue
        dll = float(np.sum(R_LL[b_pool]))
        drr = float(np.sum(R_RR[b_pool]))
        dlr = complex(np.sum(R_LR[b_pool]))
        dll, drr, dlr = proj_psd_2x2_scalar(dll, drr, dlr)
        _, _, u_d, _ = eig2x2_principal(dll, drr, dlr, eps)
        if u_d is None:
            continue  # Isotropic guard preserves exact `L <-> R` symmetry
        u0, u1 = u_d
        r00 = float(u0.real * u0.real + u0.imag * u0.imag)
        r11 = float(u1.real * u1.real + u1.imag * u1.imag)
        r01 = complex(u0 * u1.conjugate())

        b_h9 = sorted({b for _, b in _valid_h_bands(key_h_band, kdi, 9)})
        for b in b_h9:
            a00 = float(R_LL[b]) + eps
            a11 = float(R_RR[b]) + eps
            a01 = complex(R_LR[b])
            det = max(a00 * a11 - (a01.real * a01.real + a01.imag * a01.imag), eps * eps)
            # `A^{-1} = (1 / det) [[a11, -a01], [-conj(a01), a00]]`
            # `Re(u^H A^{-1} u) = (1 / det) * (r00 * a11 + r11 * a00 - 2 * Re(conj(u0) * a01 * u1))`
            # Note `conj(u0) * a01 * u1 = a01 * conj(r01)`
            quad_inv = (r00 * a11 + r11 * a00 - 2.0 * (a01 * r01.conjugate()).real) / det
            w_h = 1.0 / max(quad_inv, 1e-12 / max(a00 + a11, 1e-300))
            w_h = min(max(w_h, 0.0), float(R_LL[b] + R_RR[b]))
            nll, nrr, nlr = proj_psd_2x2_scalar(
                float(R_LL[b]) - w_h * r00,
                float(R_RR[b]) - w_h * r11,
                complex(R_LR[b]) - w_h * r01,
            )
            R_LL[b] = nll
            R_RR[b] = nrr
            R_LR[b] = nlr

    res_P = R_LL + R_RR
    V_view = cov_to_bloch6(R_LL, R_RR, R_LR)
    snr_res_db = 10.0 * np.log10((res_P + eps) / (P_b + eps))

    # Collision mask (`+-0.50 st` across `h = 1..12` of every `k_d in S_base`)
    log2_c = np.log2(np.maximum(S3_CENTERS, 1.0))
    coll_mask = np.zeros(N_B, dtype=bool)
    for kd in s_sorted:
        f0_d = float(b1_mod.midi_to_hz(kd))
        for h in range(1, 13):
            fh = h * f0_d
            if fh > float(S3_CENTERS[-1]) * 1.05:
                break
            coll_mask |= (np.abs(12.0 * (log2_c - math.log2(fh))) <= 0.50)

    # Step 2: Uncollided-partial comb scoring
    is_pk = np.ones(N_KEYS, dtype=bool) if h1_is_peak is None else np.asarray(h1_is_peak, dtype=bool)
    h1_pass, ct_err, p_frame_max, ct_ref = _suboct_ctx(s_sorted, p_raw_db, tbcr_db, f_peak_h1, cal, b1_mod)
    cands: List[Tuple[float, int, np.ndarray]] = []
    harm_offs = (12, 19, 24, 28, 31)

    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        if k in s_set:
            continue
        b1 = int(key_h_band[ki, 0])
        if b1 < 0:
            continue
        h_bands9 = _valid_h_bands(key_h_band, ki, 9)
        u_pairs = [(h, b) for h, b in h_bands9 if not bool(coll_mask[b])]
        if not u_pairs:
            continue

        def _is_tonal_uncoll(h_v: int, b_v: int) -> bool:
            if float(snr_res_db[b_v]) < 10.0 or float(res_P[b_v]) < 0.25 * float(P_h[b_v]):
                return False
            if h_v == 1 and (not bool(is_pk[ki])):
                return False
            return True

        hit_u = [(h, b) for h, b in u_pairs if _is_tonal_uncoll(h, b)]
        if len(hit_u) < 2:
            continue

        harm_parents = [lo_k for lo_k in s_sorted if (k - lo_k) in harm_offs]
        if harm_parents:
            odd_u = [(h, b) for h, b in u_pairs if h in (1, 3, 5, 7)]
            odd_hits = [(h, b) for h, b in odd_u if _is_tonal_uncoll(h, b)]
            if len(odd_hits) < 2:
                continue
            odd_bs = [b for _, b in odd_u]
            r_uncoll = math.log((float(np.mean(res_P[odd_bs])) + eps) / (float(np.mean(P_b[odd_bs])) + eps))
            if r_uncoll < 2.30:
                continue
            if float(P_h[b1]) < 0.01 * p_h_max:
                continue
            u_bs = [b for _, b in u_pairs]
            ild_k_res = ild_from_cov_scalar(float(np.sum(R_LL[u_bs])), float(np.sum(R_RR[u_bs])), eps)
            oct_ok = True
            for lo_k in harm_parents:
                if (k - lo_k) == 12:
                    d_ild_nb = 0.5 * abs(lo_ild_dom[lo_k] - ild_k_res)
                    if not (lo_roe_nb[lo_k] > 0.65 or d_ild_nb >= 0.14):
                        oct_ok = False
                        break
            if not oct_ok:
                continue
        else:
            u_bs = [b for _, b in u_pairs]
            if 10.0 * math.log10((float(np.max(res_P[u_bs])) + eps) / p_h_max) < -32.0:
                continue
            if ((k - 1) in s_set) or ((k + 1) in s_set):
                if not (bool(is_pk[ki]) and float(snr_res_db[b1]) >= 10.0 and float(res_P[b1]) >= 0.25 * float(P_h[b1])):
                    continue

        if _is_fifth_imd_ghost_frame(k, s_sorted, p_raw_db, tbcr_db, f_peak_h1):
            continue
        if not g04_s3_mod.c5_suboct_allows(
            k, s_sorted, bool(h1_pass[ki]), float(tbcr_db[ki, 0]),
            float(p_raw_db[ki, 0]), p_frame_max, float(ct_err[ki]), ct_ref,
        ):
            continue
        hit_bs = [b for _, b in hit_u]
        pol_k = norm_pol6_checked(np.sum(V_view[:, hit_bs], axis=1), eps)
        if pol_k is None:
            continue
        sc_sum = float(np.sum(snr_res_db[hit_bs]))
        cands.append((-sc_sum, k, pol_k))

    cands.sort(key=lambda x: (x[0], x[1]))
    ranked = [(k, pol_k, -neg_sc) for neg_sc, k, pol_k in cands[:3]]
    return V_view, V_bg_view, ranked


def detect_s3a_r4_swell_keys(
    t: int,
    P_tot: np.ndarray,
    P_bg: np.ndarray,
    V6_tot: np.ndarray,
    p_frame_pk_max: np.ndarray,
    frame_db: np.ndarray,
    floor_hom: float,
    S3_CENTERS: np.ndarray,
    key_h_band: np.ndarray,
    active_keys: Set[int],
    last_r4_trig_f: Mapping[int, int],
) -> List[Tuple[int, np.ndarray, float]]:
    """Arm `S3a-R4`: strictly causal (`t >= 10`) `120 ms` `>= 260 Hz` swell-emergence trigger.

    Returns ranked top-2 `[(k, pol6_k, mean_witness_gain_db), ...]` (`v1.1 §2.2 S3a-R4`, `[M-S3a-P-R2-N1]`).
    """
    if t < 10 or float(frame_db[t]) < -34.0:
        return []
    u_lo = max(0, t - 10)  # Defensive clamp alongside `t >= 10`
    fl = max(float(floor_hom), 1e-300)
    pk_thr = 0.004 * max(float(p_frame_pk_max[t]), fl)

    def _h_sw_pairs(k_val: int) -> List[Tuple[int, int]]:
        ki_v = k_val - MIDI_LO
        h_start = 2 if k_val < 60 else 1
        sl = key_h_band[ki_v, 1:6] if k_val < 60 else key_h_band[ki_v, 0:5]
        return [(h_start + idx, int(b)) for idx, b in enumerate(sl) if int(b) >= 0 and float(S3_CENTERS[int(b)]) >= 260.0]

    def _gain_db(b_val: int) -> float:
        return 10.0 * math.log10((float(P_tot[t, b_val]) + fl) / (float(P_tot[t - 5, b_val]) + fl))

    # Precompute `median_gain_db(ka)` for active keys
    act_med_gain: Dict[int, float] = {}
    for ka in active_keys:
        if MIDI_LO <= ka <= MIDI_HI:
            bh_a = [b for _, b in _h_sw_pairs(ka)]
            act_med_gain[ka] = float(np.median([_gain_db(b) for b in bh_a])) if bh_a else 0.0

    cands: List[Tuple[int, float, int, np.ndarray]] = []
    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        if (k in active_keys) or ((t - int(last_r4_trig_f.get(k, -999))) < 4):
            continue
        hp = _h_sw_pairs(k)
        if len(hp) < 2:
            continue
        bh = [b for _, b in hp]
        if float(np.sum(P_tot[t, bh])) < pk_thr:
            continue
        # Active-fundamental FM bloom guard (`M8_06 / M9_10 / M9_12`)
        bloom_blocked = False
        for ka in active_keys:
            if (k - ka) in (12, 19, 24) and act_med_gain.get(ka, 0.0) >= 3.0:
                bloom_blocked = True
                break
        if bloom_blocked:
            continue
        w_bands: List[int] = []
        w_hnums: List[int] = []
        w_gains: List[float] = []
        for h_num, b in hp:
            gdb = _gain_db(b)
            if gdb < 4.5:
                continue
            mono = sum(1 for j in range(5) if float(P_tot[t - j, b]) >= 0.98 * float(P_tot[t - j - 1, b]))
            if mono < 4:
                continue
            if 10.0 * math.log10((float(P_tot[t, b]) + fl) / (float(P_bg[t, b]) + fl)) < 8.0:
                continue
            pre_max = float(np.max(P_tot[u_lo : t - 4, b])) if (t - 4 > u_lo) else 0.0
            if float(P_tot[t, b]) <= 1.15 * pre_max:
                continue
            w_bands.append(b)
            w_hnums.append(h_num)
            w_gains.append(gdb)
        if len(w_bands) < 2 or not any((h % 2 == 1) for h in w_hnums):
            continue
        pol_k = norm_pol6_checked(np.sum(V6_tot[t][:, w_bands], axis=1), 1e-12 * max(float(np.mean(P_tot[t])), fl))
        if pol_k is None:
            continue
        cands.append((-len(w_bands), -float(np.mean(w_gains)), k, pol_k))

    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    return [(k, pol_k, -neg_g) for _, neg_g, k, pol_k in cands[:2]]


# =============================================================================
# 4. Unified Guarded Residual KL-MM Admission (`§2.1` + Binding `E98-G1`)
# =============================================================================
def _build_base_templates_from_fit(
    S_base: Sequence[int],
    fit_base: Optional[Mapping[str, Any]],
    cal: Mapping[str, Any],
    N_B: int,
    eps: float,
) -> Tuple[List[np.ndarray], List[float], List[List[int]]]:
    """Extract frozen `S_base` templates `M_base[i] = pol_b[:, None] * w_h_b[None, :]` & amplitudes `H_base[i]`."""
    if (not S_base) or fit_base is None:
        return [], [], []
    A_k = cal["A_k"]
    key_h6 = cal["key_h6_bands"]
    a_by_k = fit_base.get("a_by_k", {})
    pol6_by_k = fit_base.get("pol6_by_k", {})
    g_2b = fit_base.get("g_2b")
    if g_2b is None:
        return [], [], []

    M_list: List[np.ndarray] = []
    H_list: List[float] = []
    B_list: List[List[int]] = []
    for k_b in S_base:
        if (k_b not in a_by_k) or (k_b not in pol6_by_k):
            continue
        pol_b = norm_pol6_checked(np.asarray(pol6_by_k[k_b], dtype=np.float64), eps)
        if pol_b is None:
            continue
        raw_2b = np.maximum(np.asarray(g_2b, dtype=np.float64) * np.matmul(A_k[k_b], np.asarray(a_by_k[k_b], dtype=np.float64)), 0.0)
        spec_b = raw_2b[:N_B]
        s_b = float(np.sum(spec_b))
        if s_b <= eps:
            continue
        w_h_b = spec_b / s_b
        p_raw_sum = float(pol6_by_k[k_b][0] + pol6_by_k[k_b][1])
        h_b = s_b * max(p_raw_sum, 0.0)
        M_list.append(pol_b[:, None] * w_h_b[None, :])
        H_list.append(float(h_b))
        B_list.append(list(key_h6[k_b]))
    return M_list, H_list, B_list


def guarded_residual_klmm_admit(
    arm: str,
    V_view: np.ndarray,
    V_bg_view: np.ndarray,
    S_base: Sequence[int],
    scores_base: np.ndarray,
    fit_base: Optional[Mapping[str, Any]],
    ranked_cands: Sequence[Tuple[int, np.ndarray, float]],
    cal: Mapping[str, Any],
    N_B: int,
    max_poly: int,
    eps: float,
) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]], Set[int]]:
    """Unified `12`-step guarded residual KL-MM admission implementing `§2.1` + Binding **`E98-G1`**.

    Coordinate-matched `V_hat_base` per `E98-G1` (zero double-subtraction of `S_base`):
    - `S3a-R1` / `S3a-R3`: `V_hat_base = V_bg_view + eps` (already projected/peeled).
    - `S3a-R2`: refit `H_base_innov >= 0` (`12` KL-MM steps on `V_view = Delta_+ C` holding `M_base` fixed)
      so sustaining `S_base` notes vanish while newly struck `S_base` notes remain modeled.
    - `S3a-R4`: unpeeled `V_hat_base = sum_i H_base[i] M_base[i] + V_bg_view + eps`.
    Populates `rep_admitted`, `pol6_override`, `w_h_override`, `h_override`, AND `pol6_by_k[k] = pol6_k`.
    Never mutates `fit_base` or drops any `k in S_base`.
    """
    S_out = list(S_base)
    scores_out = np.asarray(scores_base, dtype=np.float64).copy()
    if fit_base is not None:
        fit_out: Optional[Dict[str, Any]] = dict(fit_base)
        fit_out["pol6_by_k"] = {int(k): np.asarray(v, dtype=np.float64).copy() for k, v in fit_base.get("pol6_by_k", {}).items()}
    else:
        fit_out = None

    if (not ranked_cands) or (arm != "S3a-R4" and len(S_out) >= max_poly):
        return S_out, scores_out, fit_out, set()

    V_v = np.maximum(np.asarray(V_view, dtype=np.float64), 0.0)
    V_hat_cur = np.maximum(np.asarray(V_bg_view, dtype=np.float64), 0.0) + eps

    # Binding `E98-G1` coordinate-frame initialization of `V_hat_base`
    if arm == "S3a-R4" and S_base and fit_base is not None:
        M_list, H_list, _ = _build_base_templates_from_fit(S_base, fit_base, cal, N_B, eps)
        for M_i, H_i in zip(M_list, H_list):
            V_hat_cur = V_hat_cur + H_i * M_i
    elif arm == "S3a-R2" and S_base and fit_base is not None:
        M_list, _, B_list = _build_base_templates_from_fit(S_base, fit_base, cal, N_B, eps)
        if M_list:
            m_n = len(M_list)
            M_stack = np.stack(M_list, axis=0)  # (m, 6, N_B)
            M_sums = np.maximum(np.sum(M_stack, axis=(1, 2)), eps)
            H_inn = np.empty(m_n, dtype=np.float64)
            for i in range(m_n):
                bi = B_list[i]
                denom_i = max(float(np.sum(M_list[i][:, bi])), eps)
                H_inn[i] = max(0.25 * float(np.sum(V_v[:, bi])) / denom_i, eps)
            V_bg_base = V_hat_cur.copy()
            for _ in range(12):
                Vh_b = np.tensordot(H_inn, M_stack, axes=(0, 0)) + V_bg_base
                ratio = V_v / np.maximum(Vh_b, eps)
                num = np.sum(M_stack * ratio[None, :, :], axis=(1, 2))
                H_inn = np.maximum(H_inn * (num / M_sums), 0.0)
            V_hat_cur = V_bg_base + np.tensordot(H_inn, M_stack, axes=(0, 0))

    key_h_band = cal["key_h_band"]
    key_h6 = cal["key_h6_bands"]
    S_set = set(S_out)
    rep_admitted: Set[int] = set()
    pol6_ovr: Dict[int, np.ndarray] = {}
    wh_ovr: Dict[int, np.ndarray] = {}
    h_ovr: Dict[int, float] = {}

    for k_cand, pol6_raw, _ in ranked_cands:
        k = int(k_cand)
        if not (MIDI_LO <= k <= MIDI_HI):
            continue
        if k in S_set:
            if arm == "S3a-R4":
                rep_admitted.add(k)
            continue
        if len(S_out) >= max_poly:
            continue
        pol6_k = norm_pol6_checked(pol6_raw, eps)
        if pol6_k is None:
            continue
        ki = k - MIDI_LO
        b_k = sorted({int(b) for b in key_h_band[ki, :6] if int(b) >= 0}) or list(key_h6[k])
        if not b_k:
            continue
        p_bk = np.maximum(V_v[0, b_k] + V_v[1, b_k], 0.0)
        sp_bk = float(np.sum(p_bk))
        if sp_bk <= eps:
            continue
        w_h_k = np.zeros(N_B, dtype=np.float64)
        w_h_k[b_k] = p_bk / sp_bk

        M_k_sub = pol6_k[:, None] * w_h_k[None, b_k]
        V_sub = V_v[:, b_k]
        Vh_sub = np.maximum(V_hat_cur[:, b_k], eps)
        v_sub_sum = float(np.sum(V_sub))
        if v_sub_sum <= eps:
            continue
        m_sum = max(float(np.sum(M_k_sub)), eps)
        h_k = max(0.25 * v_sub_sum / m_sum, eps)

        for _ in range(12):
            denom = Vh_sub + h_k * M_k_sub + eps
            h_k = h_k * (float(np.sum(V_sub * (M_k_sub / denom))) / m_sum)

        V_new_sub = Vh_sub + h_k * M_k_sub
        share_k = (h_k * m_sum) / (float(np.sum(V_new_sub)) + eps)
        j_old = float(np.sum(V_sub * np.log((V_sub + eps) / (Vh_sub + eps)) - V_sub + Vh_sub))
        j_new = float(np.sum(V_sub * np.log((V_sub + eps) / (V_new_sub + eps)) - V_sub + V_new_sub))
        delta_j = j_new - j_old

        if (share_k >= 0.04) and (delta_j < -1e-6 * v_sub_sum):
            S_out.append(k)
            S_set.add(k)
            rep_admitted.add(k)
            scores_out[ki] = max(float(scores_out[ki]), 0.5)
            V_hat_cur[:, b_k] = V_new_sub
            pol6_ovr[k] = pol6_k.copy()
            wh_ovr[k] = w_h_k
            h_ovr[k] = float(h_k)

    if rep_admitted:
        if fit_out is None:
            fit_out = {"pol6_by_k": {}, "a_by_k": {}}
        fit_out["rep_admitted"] = set(rep_admitted)
        fit_out["pol6_override"] = pol6_ovr
        fit_out["w_h_override"] = wh_ovr
        fit_out["h_override"] = h_ovr
        for ka, pk_a in pol6_ovr.items():
            fit_out["pol6_by_k"][ka] = pk_a.copy()

    return sorted(S_out), scores_out, fit_out, rep_admitted


# =============================================================================
# 5. `S3aProxyG06S3a` (Unaltered `B3` Path + Arm-Specific Derived View + Cache)
# =============================================================================
class S3aProxyG06S3a:
    """Wraps frozen `g04_s3.S3aProxyG04S3` with single-factor `S3a-R1..R4` view + guarded KL-MM."""

    def __init__(
        self,
        base_proxy: Any,
        arm: str,
        s3_par: Dict[str, Any],
        g04_s3_mod: Any,
        proxy_cache: Optional[Dict[bytes, Any]] = None,
    ) -> None:
        if arm not in ALL_DET_ARMS:
            raise ValueError(f"Unknown S3a-Det arm: {arm!r}")
        self._base = base_proxy
        self._arm = arm
        self._b1 = s3_par["b1"]
        self._g03_s2 = s3_par["g03_s2"]
        self._g04_s2 = s3_par["g04_s2"]
        self._g04_s3 = g04_s3_mod
        self._N_B = int(self._b1.N_B)
        self._proxy_cache = proxy_cache
        self._frame_idx: int = 0
        self._V6_tot_ref: Optional[np.ndarray] = None
        self.diag: Dict[str, int] = {
            "n_calls": 0,
            "n_rep_cands_proposed": 0,
            "n_rep_admitted_calls": 0,
            "n_rep_admitted_keys": 0,
            "n_proxy_cache_hits": 0,
            "n_proxy_cache_misses": 0,
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _get_nmf_model_hash(self) -> bytes:
        return getattr(self._base, "nmf_model_hash", b"")

    nmf_model_hash = property(_get_nmf_model_hash)

    def set_frame_context(self, frame_idx: int, V6_tot: Optional[np.ndarray]) -> None:
        self._frame_idx = int(frame_idx)
        self._V6_tot_ref = V6_tot

    def _get_r2_pre_slice(self) -> Optional[np.ndarray]:
        if self._arm != "S3a-R2" or self._V6_tot_ref is None or self._frame_idx < 2:
            return None
        t = self._frame_idx
        u0 = max(0, t - 4)
        u1 = max(1, t - 1)
        u1 = min(u1, int(self._V6_tot_ref.shape[0]))
        if u1 <= u0:
            return None
        return np.asarray(self._V6_tot_ref[u0:u1, :, :self._N_B], dtype=np.float64)

    def get_cache_context_bytes(
        self,
        extra_cands_rep: Optional[Sequence[Tuple[int, np.ndarray, float]]] = None,
        swell_only: bool = False,
        is_checkpoint: bool = False,
    ) -> bytes:
        """Exact context bytes hashed into tracker `s3a_cache` (`§2.1 L109`)."""
        hh = hashlib.blake2b(digest_size=16)
        hh.update(self._arm.encode("ascii"))
        hh.update(b"1" if swell_only else b"0")
        hh.update(b"1" if is_checkpoint else b"0")
        if self._arm == "S3a-R2":
            hh.update(struct.pack("<q", int(self._frame_idx)))
            pre = self._get_r2_pre_slice()
            if pre is not None:
                hh.update(b"P")
                hh.update(np.ascontiguousarray(pre, dtype=np.float64).tobytes())
            else:
                hh.update(b"N")
        if extra_cands_rep:
            hh.update(b"E")
            for k_c, pol_c, _ in extra_cands_rep:
                hh.update(struct.pack("<q", int(k_c)))
                hh.update(np.ascontiguousarray(pol_c, dtype=np.float64).tobytes())
        else:
            hh.update(b"Z")
        return hh.digest()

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
        extra_cands_rep: Optional[Sequence[Tuple[int, np.ndarray, float]]] = None,
        swell_only: bool = False,
        is_step8: bool = False,
        is_checkpoint: bool = False,
    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
        self.diag["n_calls"] += 1
        # Unaltered frozen `B3` base inference ALWAYS runs first (`EVIDENCE_PRESERVATION.md`)
        S_base, sc_base, fit_base = self._base.infer_frame_s3a(
            v6, p_raw_db, tbcr_db, f_peak_h1, cal,
            max_poly=max_poly, h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
            async_novelty=async_novelty, async_sub_witness=async_sub_witness,
            cfg=cfg, n_frames=n_frames, t_span=t_span, step1_cache=step1_cache,
        )
        if self._arm == "S3a-0" or is_step8 or is_checkpoint:
            return S_base, sc_base, fit_base

        mp = max(1, int(max_poly) if max_poly is not None else int(self._base._s2_cfg.max_poly))
        if self._arm != "S3a-R4" and len(S_base) >= mp:
            return S_base, sc_base, fit_base
        if self._arm == "S3a-R4" and (not extra_cands_rep):
            return S_base, sc_base, fit_base
        if self._arm in ("S3a-R1", "S3a-R3") and (not S_base):
            return S_base, sc_base, fit_base

        v6_p, _ = self._g03_s2.project_v6_stokes_cone(v6)
        N_B = self._N_B
        p_ref = max(float(np.mean(v6_p[0, :N_B] + v6_p[1, :N_B])), 1e-30)
        eps = 1e-12 * p_ref

        ckey: Optional[bytes] = None
        if self._proxy_cache is not None and step1_cache is None:
            hh = hashlib.blake2b(digest_size=24)
            hh.update(b"S3A_DET_V1")
            hh.update(self.get_cache_context_bytes(extra_cands_rep, swell_only, is_checkpoint))
            hh.update(struct.pack("<q?", mp, bool(is_step8)))
            hh.update(repr(tuple(sorted(S_base))).encode("ascii"))
            self._g04_s2._upd_hash_arr(hh, v6_p)
            self._g04_s2._upd_hash_arr(hh, p_raw_db)
            self._g04_s2._upd_hash_arr(hh, tbcr_db)
            self._g04_s2._upd_hash_arr(hh, f_peak_h1)
            self._g04_s2._upd_hash_arr(hh, h1_is_peak)
            self._g04_s2._upd_hash_arr(hh, mod_band_db)
            ckey = hh.digest()
            hit = self._proxy_cache.get(ckey)
            if hit is not None:
                self.diag["n_proxy_cache_hits"] += 1
                s_c, sc_c, fit_c, n_prop, n_adm = hit
                self.diag["n_rep_cands_proposed"] += int(n_prop)
                if n_adm > 0:
                    self.diag["n_rep_admitted_calls"] += 1
                    self.diag["n_rep_admitted_keys"] += int(n_adm)
                return list(s_c), sc_c.copy(), copy.deepcopy(fit_c)
            self.diag["n_proxy_cache_misses"] += 1

        if self._arm == "S3a-R1":
            V_view, V_bg_view, ranked = compute_s3a_r1_view_and_cands(
                v6_p, S_base, p_raw_db, tbcr_db, f_peak_h1, h1_is_peak, cal, self._b1, self._g04_s3,
            )
        elif self._arm == "S3a-R2":
            pre_sl = self._get_r2_pre_slice()
            V_view, V_bg_view, ranked = compute_s3a_r2_view_and_cands(
                v6_p, self._frame_idx, pre_sl, S_base, p_raw_db, tbcr_db, f_peak_h1, cal, self._b1, self._g04_s3,
            )
        elif self._arm == "S3a-R3":
            V_view, V_bg_view, ranked = compute_s3a_r3_view_and_cands(
                v6_p, S_base, p_raw_db, tbcr_db, f_peak_h1, h1_is_peak, cal, self._b1, self._g04_s3,
            )
        elif self._arm == "S3a-R4":
            V_view = np.maximum(np.asarray(v6_p[:, :N_B], dtype=np.float64), 0.0)
            V_bg_view = np.maximum(np.asarray(v6_p[:, N_B:], dtype=np.float64), 0.0)
            ranked = list(extra_cands_rep) if extra_cands_rep else []
        else:
            return S_base, sc_base, fit_base

        self.diag["n_rep_cands_proposed"] += len(ranked)
        S_out, sc_out, fit_out, rep_adm = guarded_residual_klmm_admit(
            self._arm, V_view, V_bg_view, S_base, sc_base, fit_base,
            ranked, cal, N_B, mp, eps,
        )
        if rep_adm:
            self.diag["n_rep_admitted_calls"] += 1
            self.diag["n_rep_admitted_keys"] += len(rep_adm)
        if ckey is not None and self._proxy_cache is not None:
            self._proxy_cache[ckey] = (list(S_out), sc_out.copy(), copy.deepcopy(fit_out), len(ranked), len(rep_adm))
        return S_out, sc_out, fit_out


# =============================================================================
# 6. Compiled Single-Match Tracker Patch (`track_notes_g06s3a`, Strictly Causal)
# =============================================================================
def _build_note_template_s3a(
    k: int,
    fit_loc: Optional[Dict[str, Any]],
    v6_ref: np.ndarray,
    cal: Dict[str, Any],
    bnds_h6: List[int],
    orig_fn: Any,
    norm_pol6_fn: Any,
    N_B: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Use `w_h_override`/`pol6_override` for `rep_admitted` keys, else frozen `s1b._build_note_template`."""
    if (
        fit_loc is not None
        and (k in fit_loc.get("w_h_override", {}))
        and (k in fit_loc.get("pol6_override", {}))
    ):
        w_h = np.maximum(np.asarray(fit_loc["w_h_override"][k], dtype=np.float64).copy(), 0.0)
        s_w = float(np.sum(w_h[bnds_h6]))
        if s_w > 1e-30:
            w_h = w_h / s_w
        else:
            w_h = np.zeros(N_B, dtype=np.float64)
            w_h[bnds_h6] = 1.0 / max(len(bnds_h6), 1)
        w_bg = np.zeros(N_B, dtype=np.float64)
        pol_unit = norm_pol6_fn(fit_loc["pol6_override"][k])
        h_est = float(fit_loc.get("h_override", {}).get(k, 0.0))
        if h_est <= 1e-30:
            h_est = float(np.sum(v6_ref[0, bnds_h6] + v6_ref[1, bnds_h6]))
        return w_h, w_bg, pol_unit, max(h_est, 1e-30)
    return orig_fn(k, fit_loc, v6_ref, cal, bnds_h6)


def get_track_notes_g06s3a(par: Dict[str, Any]) -> Any:
    """Compile `track_notes_g06s3a` once on top of frozen `g04_s3._COMPILED_TRACK_SRC` (`0 ms` lookahead)."""
    global _COMPILED_TRACK_S3A, _COMPILED_TRACK_S3A_SRC
    if _COMPILED_TRACK_S3A is not None:
        return _COMPILED_TRACK_S3A
    g04_s1 = par["g04_s1"]
    g04_s3 = par["g04_s3"]
    g04_s3._get_track_notes_g04s3(g04_s1)
    src = str(g04_s3._COMPILED_TRACK_SRC)
    if not src:
        raise RuntimeError("Failed to read compiled g04_s3._COMPILED_TRACK_SRC.")

    # 1. Signature: add `s3a_det_cfg`
    src = _replace_once(
        src,
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n) -> Any:\n",
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n"
        "    s3a_det_cfg: Optional[Any] = None,\n) -> Any:\n",
        "s3a_sig",
    )

    # 2. Wrap `_build_note_template` to honor `pol6_override` / `w_h_override`
    src = _replace_once(
        src,
        "    _build_note_template = s1b._build_note_template\n",
        "    _orig_build_note_template = s1b._build_note_template\n"
        "    def _build_note_template(k_t, fit_t, v6_t, cal_t, bnds_t):\n"
        "        return _build_note_template_s3a_fn(k_t, fit_t, v6_t, cal_t, bnds_t, _orig_build_note_template, _norm_pol6, N_B)\n",
        "s3a_bnt",
    )

    # 3. Local flags & diagnostics
    src = _replace_once(
        src,
        "    _s3_d2 = bool(getattr(s3_cfg, 'use_d2_s8_flank_rescue', False))\n",
        "    _s3_d2 = bool(getattr(s3_cfg, 'use_d2_s8_flank_rescue', False))\n"
        "    _s3a_arm = str(getattr(s3a_det_cfg, 'arm', 'S3a-0'))\n"
        "    _s3a_is_r4 = (_s3a_arm == 'S3a-R4')\n"
        "    last_r4_trig_f: Dict[int, int] = {}\n"
        "    diag['n_rep_admitted'] = 0\n"
        "    diag['n_r4_swell_triggers'] = 0\n"
        "    diag['n_r4_swell_admits'] = 0\n",
        "s3a_diag",
    )

    # 4. Extend `_call_s3a` with `extra_cands_rep`, `swell_only`, `is_checkpoint`, and full cache context
    src = _replace_once(
        src,
        "        async_sub_witness: Optional[Set[int]] = None,\n"
        "        is_step8: bool = False,\n"
        "    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:\n",
        "        async_sub_witness: Optional[Set[int]] = None,\n"
        "        is_step8: bool = False,\n"
        "        extra_cands_rep: Optional[Sequence[Any]] = None,\n"
        "        swell_only: bool = False,\n"
        "        is_checkpoint: bool = False,\n"
        "    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:\n",
        "s3a_call_sig",
    )
    src = _replace_once(
        src,
        "            hh.update(b'8' if is_step8 else b'7')\n"
        "            hh.update(repr((s3a_cfg_key, mp, n_frames_ex, round(t_span_ex, 9))).encode(\"ascii\"))\n",
        "            hh.update(b'8' if is_step8 else b'7')\n"
        "            _ctx_fn = getattr(s3a, 'get_cache_context_bytes', None)\n"
        "            if _ctx_fn is not None:\n"
        "                hh.update(_ctx_fn(extra_cands_rep, swell_only, is_checkpoint))\n"
        "            hh.update(repr((s3a_cfg_key, mp, n_frames_ex, round(t_span_ex, 9))).encode(\"ascii\"))\n",
        "s3a_call_hash",
    )
    src = _replace_once(
        src,
        "        res = _infer_s3a_raw(\n"
        "            v6, p_raw, tb, f_pk, cal, max_poly=mp,\n"
        "            h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,\n"
        "            async_novelty=async_novelty, async_sub_witness=async_sub_witness,\n"
        "            cfg=s3a_cfg, n_frames=n_frames_ex, t_span=t_span_ex,\n"
        "        )\n",
        "        if _s3a_arm != 'S3a-0':\n"
        "            res = _infer_s3a_raw(\n"
        "                v6, p_raw, tb, f_pk, cal, max_poly=mp,\n"
        "                h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,\n"
        "                async_novelty=async_novelty, async_sub_witness=async_sub_witness,\n"
        "                cfg=s3a_cfg, n_frames=n_frames_ex, t_span=t_span_ex,\n"
        "                extra_cands_rep=extra_cands_rep, swell_only=swell_only,\n"
        "                is_step8=is_step8, is_checkpoint=is_checkpoint,\n"
        "            )\n"
        "        else:\n"
        "            res = _infer_s3a_raw(\n"
        "                v6, p_raw, tb, f_pk, cal, max_poly=mp,\n"
        "                h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,\n"
        "                async_novelty=async_novelty, async_sub_witness=async_sub_witness,\n"
        "                cfg=s3a_cfg, n_frames=n_frames_ex, t_span=t_span_ex,\n"
        "            )\n",
        "s3a_call_fwd",
    )

    # 5. Frame-context plumbing `(t, V6_tot)` at top of main loop
    src = _replace_once(
        src,
        "        if _set_t_fn is not None:\n"
        "            _set_t_fn(t_s, t, s3a_cache)\n",
        "        if _set_t_fn is not None:\n"
        "            _set_t_fn(t_s, t, s3a_cache)\n"
        "        _set_ctx_fn = getattr(s3a, 'set_frame_context', None)\n"
        "        if _set_ctx_fn is not None:\n"
        "            _set_ctx_fn(t, V6_tot)\n",
        "s3a_frame_ctx",
    )

    # 6. Pass `swell_keys` into Step 7a (`is_disc`) for `S3a-R4` and mark checkpoint `is_checkpoint=True`
    src = _replace_once(
        src,
        "            has_new_pre = bool(stag_d) or bool(async_nov_p1) or bool(res_cand)\n"
        "            if (t == first_act) or has_new_pre:\n"
        "                ex_loc_pack = _extract_causal_s3a(t, t_s, t_next)\n"
        "                ex_l, nf_l, tsp_l = ex_loc_pack\n"
        "                v6_m = np.mean(ex_l[\"V_mr\"], axis=0)\n"
        "                pr_m = np.median(ex_l[\"P_raw_db\"], axis=0)\n"
        "                tb_m = np.median(ex_l[\"TBCR_db\"], axis=0)\n"
        "                S_solved, _, fit_loc = _call_s3a(\n"
        "                    v6_m, pr_m, tb_m, ex_l[\"f_peak_h1\"], max_poly,\n"
        "                    ex_l[\"h1_is_peak\"], ex_l[\"mod_band_db\"], nf_l, tsp_l,\n"
        "                    async_novelty=(async_nov_pre if (t > first_act) else None),\n"
        "                    async_sub_witness=(async_sub_pre if (t > first_act) else None),\n"
        "                )\n",
        "            _r4_sw_d = (\n"
        "                _detect_s3a_r4_swell_keys_fn(t, P_tot, P_bg, V6_tot, p_frame_pk_max, frame_db, floor_hom, S3_CENTERS, key_h_band, set(active.keys()), last_r4_trig_f)\n"
        "                if (_s3a_is_r4 and len(active) < max_poly) else []\n"
        "            )\n"
        "            if _r4_sw_d:\n"
        "                diag['n_r4_swell_triggers'] += len(_r4_sw_d)\n"
        "                for _ksw, _, _ in _r4_sw_d:\n"
        "                    last_r4_trig_f[_ksw] = t\n"
        "            has_new_pre = bool(stag_d) or bool(async_nov_p1) or bool(res_cand) or bool(_r4_sw_d)\n"
        "            if (t == first_act) or has_new_pre:\n"
        "                ex_loc_pack = _extract_causal_s3a(t, t_s, t_next)\n"
        "                ex_l, nf_l, tsp_l = ex_loc_pack\n"
        "                v6_m = np.mean(ex_l[\"V_mr\"], axis=0)\n"
        "                pr_m = np.median(ex_l[\"P_raw_db\"], axis=0)\n"
        "                tb_m = np.median(ex_l[\"TBCR_db\"], axis=0)\n"
        "                S_solved, _, fit_loc = _call_s3a(\n"
        "                    v6_m, pr_m, tb_m, ex_l[\"f_peak_h1\"], max_poly,\n"
        "                    ex_l[\"h1_is_peak\"], ex_l[\"mod_band_db\"], nf_l, tsp_l,\n"
        "                    async_novelty=(async_nov_pre if (t > first_act) else None),\n"
        "                    async_sub_witness=(async_sub_pre if (t > first_act) else None),\n"
        "                    extra_cands_rep=(_r4_sw_d if _r4_sw_d else None),\n"
        "                )\n",
        "s3a_step7a_r4",
    )
    src = _replace_once(
        src,
        "            S_ck, _, _ = _call_s3a(\n"
        "                np.mean(ex_ck[\"V_mr\"], axis=0), np.median(ex_ck[\"P_raw_db\"], axis=0), np.median(ex_ck[\"TBCR_db\"], axis=0),\n"
        "                ex_ck[\"f_peak_h1\"], max_poly, ex_ck[\"h1_is_peak\"], ex_ck[\"mod_band_db\"], nf_ck, tsp_ck,\n"
        "            )\n",
        "            S_ck, _, _ = _call_s3a(\n"
        "                np.mean(ex_ck[\"V_mr\"], axis=0), np.median(ex_ck[\"P_raw_db\"], axis=0), np.median(ex_ck[\"TBCR_db\"], axis=0),\n"
        "                ex_ck[\"f_peak_h1\"], max_poly, ex_ck[\"h1_is_peak\"], ex_ck[\"mod_band_db\"], nf_ck, tsp_ck,\n"
        "                is_checkpoint=True,\n"
        "            )\n",
        "s3a_ckpt_flag",
    )

    # 7. Step 7 additive `swell_only=True` path for `S3a-R4` (zero `_d1_trig` side effects, causal `t_init_f = t`)
    src = _replace_once(
        src,
        "        if not (is_disc or stag_found or has_res_trig):\n"
        "            just_closed_prev = just_closed\n"
        "            is_am_prev = is_am_map\n"
        "            continue\n",
        "        if not (is_disc or stag_found or has_res_trig):\n"
        "            if _s3a_is_r4 and (t >= 10) and (frame_db[t] >= -34.0) and (len(active) < max_poly):\n"
        "                _r4_sw = _detect_s3a_r4_swell_keys_fn(\n"
        "                    t, P_tot, P_bg, V6_tot, p_frame_pk_max, frame_db, floor_hom,\n"
        "                    S3_CENTERS, key_h_band, set(active.keys()), last_r4_trig_f,\n"
        "                )\n"
        "                if _r4_sw:\n"
        "                    diag['n_r4_swell_triggers'] += len(_r4_sw)\n"
        "                    for _ksw, _, _ in _r4_sw:\n"
        "                        last_r4_trig_f[_ksw] = t\n"
        "                    ex_sw, nf_sw, tsp_sw = _extract_causal_s3a(t, t_s, t_next)\n"
        "                    v6_sw = np.mean(ex_sw['V_mr'], axis=0)\n"
        "                    pr_sw = np.median(ex_sw['P_raw_db'], axis=0)\n"
        "                    tb_sw = np.median(ex_sw['TBCR_db'], axis=0)\n"
        "                    S_sw, _, fit_sw = _call_s3a(\n"
        "                        v6_sw, pr_sw, tb_sw, ex_sw['f_peak_h1'], max_poly,\n"
        "                        ex_sw['h1_is_peak'], ex_sw['mod_band_db'], nf_sw, tsp_sw,\n"
        "                        extra_cands_rep=_r4_sw, swell_only=True,\n"
        "                    )\n"
        "                    _sw_adm = set(fit_sw.get('rep_admitted', ())) if (fit_sw is not None) else set()\n"
        "                    if fit_sw is not None and _sw_adm:\n"
        "                        for _kn in sorted(_sw_adm):\n"
        "                            if (_kn in active) or (_kn in just_closed) or (len(active) >= max_poly):\n"
        "                                continue\n"
        "                            tot_n, hi_n, vl_n, vr_n, dop_n, _ = _key_stats(t, _kn)\n"
        "                            rev_n = 2.0 * float(np.sum(V_rev[key_h6[_kn]]))\n"
        "                            if (t > first_act + 3) and (rev_n > 0.65 * tot_n) and (dop_n < 0.55):\n"
        "                                continue\n"
        "                            w_try, _, pol_try, _ = _build_note_template(_kn, fit_sw, v6_sw[:, :N_B], cal, key_h6[_kn])\n"
        "                            cd_k_n = float(np.mean(cd_norm[t, key_h6[_kn]]))\n"
        "                            vr_ratio_n = float(np.sum(V_rev[key_h6[_kn]])) / max(float(np.sum(P_tot[t, key_h6[_kn]])), floor_hom) if g4.use_r1_plate else 0.0\n"
        "                            disp_n_w = _key_dispersion(V6_ema[t], key_h6[_kn], floor_hom) if g4.use_r1_plate else 0.0\n"
        "                            fj_n = _local_fast_jump_db(_kn, t) if g4.use_r1_plate else 99.0\n"
        "                            b1_nn = h1_band[_kn]\n"
        "                            ph1_post_n = (float(np.mean(P_tot[t + 1 : t_post_end, b1_nn])) if (t + 1 < t_post_end) else float(P_tot[t, b1_nn])) if g4.use_r1_plate else 0.0\n"
        "                            ph1_pre_n = (float(np.mean(P_tot[t_pre_lo:t, b1_nn])) if (t > t_pre_lo) else 0.0) if g4.use_r1_plate else 0.0\n"
        "                            shared_sw = any((ko != _kn) and bool(key_h_hi_set[_kn] & key_h6_set[ko]) for ko in _sw_adm) if g4.use_r1_plate else False\n"
        "                            if _wallach_echo_veto_g04s1(\n"
        "                                _kn, t_s, tot_n, hi_n, vl_n, vr_n, pol_try, w_try[key_h6[_kn]],\n"
        "                                cd_k_n, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,\n"
        "                                use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_n, dop_n=dop_n, disp_n=disp_n_w,\n"
        "                                fast_jump_db=fj_n, has_shared_other_new=shared_sw,\n"
        "                                p_h1_post=ph1_post_n, p_h1_pre=ph1_pre_n, diag_out=diag,\n"
        "                            ):\n"
        "                                continue\n"
        "                            _admit_note(_kn, t, t, t_next, fit_sw, v6_sw[:, :N_B], len(S_sw), False)\n"
        "                            if _kn in active:\n"
        "                                prev_off_sw = last_key_close_s.get(_kn, None)\n"
        "                                on_sw_c = max(t_s, prev_off_sw + 0.010) if prev_off_sw is not None else t_s\n"
        "                                on_sw_c = float(min(max(on_sw_c, 0.0), dur_s))\n"
        "                                active[_kn]['onset_s'] = on_sw_c\n"
        "                                active[_kn]['onset_f'] = t\n"
        "                                if _kn in last_tap:\n"
        "                                    last_tap[_kn]['t_s'] = on_sw_c\n"
        "                                diag['n_r4_swell_admits'] += 1\n"
        "                                diag['n_rep_admitted'] += 1\n"
        "            just_closed_prev = just_closed\n"
        "            is_am_prev = is_am_map\n"
        "            continue\n",
        "s3a_r4_swell_only",
    )

    # 8. Step 7 `has_new_sust_tonal` includes `_r4_sw_d` on `is_disc` frames
    src = _replace_once(
        src,
        "            has_new_sust_tonal = bool(stag_d) or bool(async_nov_p1) or bool(res_cand) or bool(just_restruck)\n",
        "            has_new_sust_tonal = bool(stag_d) or bool(async_nov_p1) or bool(res_cand) or bool(just_restruck) or bool(_r4_sw_d)\n",
        "s3a_s7_r4_disc",
    )

    # 9. Step 7b `rep_eligible` guarded pass-through (retaining `R1_v2`, `R2a`, `active`, `just_closed`, `max_poly = 8`, `is_step8`)
    src = _replace_once(
        src,
        "        s_new_7b: Set[int] = (\n"
        "            {\n"
        "                ko for ko in S_solved\n"
        "                if (ko not in active_pre_admit) and (ko not in just_closed) and ((t == first_act) or (ko in async_nov) or (ko in b2_eligible))\n"
        "            }\n"
        "            if (fit_loc is not None) else set()\n"
        "        )\n",
        "        rep_eligible: Set[int] = set(fit_loc.get('rep_admitted', ())) if (fit_loc is not None) else set()\n"
        "        s_new_7b: Set[int] = (\n"
        "            {\n"
        "                ko for ko in S_solved\n"
        "                if (ko not in active_pre_admit) and (ko not in just_closed) and ((t == first_act) or (ko in async_nov) or (ko in b2_eligible) or (ko in rep_eligible))\n"
        "            }\n"
        "            if (fit_loc is not None) else set()\n"
        "        )\n",
        "s3a_s7b_elig",
    )
    src = _replace_once(
        src,
        "                if (t > first_act) and (k_new not in async_nov) and (k_new not in b2_eligible):\n"
        "                    continue\n",
        "                if (t > first_act) and (k_new not in async_nov) and (k_new not in b2_eligible) and (k_new not in rep_eligible):\n"
        "                    continue\n"
        "                if (k_new in rep_eligible) and (len(active) >= max_poly):\n"
        "                    continue\n",
        "s3a_s7b_gate",
    )
    src = _replace_once(
        src,
        "                if k_new in b2_eligible:\n"
        "                    diag['n_r4_s7b_admit'] += 1\n",
        "                if k_new in b2_eligible:\n"
        "                    diag['n_r4_s7b_admit'] += 1\n"
        "                if k_new in rep_eligible:\n"
        "                    diag['n_rep_admitted'] += 1\n",
        "s3a_s7b_cnt",
    )

    ns = dict(g04_s1.__dict__)
    ns["_is_flanked_12"] = g04_s3.is_flanked_12
    ns["_eval_b2_cand"] = g04_s3.eval_b2_candidate
    ns["_eval_d2_cand"] = g04_s3.eval_d2_candidate
    ns["_build_note_template_s3a_fn"] = _build_note_template_s3a
    ns["_detect_s3a_r4_swell_keys_fn"] = detect_s3a_r4_swell_keys
    exec(compile(src, "<track_notes_g06s3a>", "exec"), ns)
    _COMPILED_TRACK_S3A_SRC = src
    _COMPILED_TRACK_S3A = ns["track_notes_g04s1"]
    return _COMPILED_TRACK_S3A


def verify_det_causality_crosscheck(par: Dict[str, Any]) -> Dict[str, Any]:
    """Programmatic `E94-G3` causality crosscheck over `S3a-0` & `S3a-R1..R4`."""
    get_track_notes_g06s3a(par)
    src = _COMPILED_TRACK_S3A_SRC
    forbidden_la = (
        "estimate_dc_slow_rise",
        "refine_offsets_hinge",
        "anchor_onset_10ms_flagged",
    )
    has_forbidden_la = any(tok in src for tok in forbidden_la)
    expected = dict(TRACK_DET_CAUSALITY_BY_ARM)
    observed: Dict[str, str] = {}
    for a in ALL_DET_ARMS:
        observed[a] = "NON_CAUSAL_VIOLATION" if has_forbidden_la else DET_CFG_BY_ARM[a].causality_tag()
    exact = bool((not has_forbidden_la) and (observed == expected))
    return {"exact": exact, "expected": expected, "observed": observed}


# =============================================================================
# 7. Public Entrypoints (`run_g06s3a_track`, `run_g06s3a_track_clustered`)
# =============================================================================
def run_g06s3a_track(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    arm: str,
    s3_par: Dict[str, Any],
    par_full: Dict[str, Any],
    ev6: Any,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    return_grid: bool = False,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
    b3_cfgs: Optional[Tuple[Any, Any, Any, Any, Any]] = None,
    use_compiled_for_default: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Dict[str, Any]]:
    """Run one `G06-S3a` Track `S3a-Det` arm (`proxy_cache = None` default; fresh `s3a_cache = {}`)."""
    if arm not in ALL_DET_ARMS:
        raise ValueError(f"Unknown Track S3a-Det arm: {arm!r}")
    g04_s3 = par_full["g04_s3"]
    g03_s2 = par_full["g03_s2"]
    g04_s2 = s3_par["g04_s2"]

    if b3_cfgs is not None:
        s3b_c, g4_c, s2_c, s3_c, f3_c = b3_cfgs
    else:
        s3b_c, g4_c, s2_c, s3_c = ev6.build_and_assert_b3_cfgs(g04_s3, s3_par)
        f3_c = g03_s2.make_f3_frame_cfg(s3_par["g03_s1"], max_poly=8)

    if arm == "S3a-0" and (not use_compiled_for_default):
        return g04_s3.run_g04s3_track(
            wav=wav, bank=bank, cal=cal,
            s2_cfg=s2_c, s3b_cfg=s3b_c, g4_cfg=g4_c, s3_cfg=s3_c,
            parents=s3_par, fe_in=fe_in, fe10_in=fe10_in,
            return_grid=bool(return_grid), proxy_cache=proxy_cache, nmf_model_in=None,
        )

    g04_s3.validate_triple_caller_guard(s3b_c, g4_c, s2_c, g04_s2)
    g03_s2.assert_cal_compatible(cal, require_g03=True)
    fe = fe_in if fe_in is not None else s3_par["s1b"].extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)

    base_proxy = g04_s3.S3aProxyG04S3(
        s3_par, s2_cfg=s2_c, f3_cfg=f3_c, s3_cfg=s3_c,
        nmf_model=None, causal_builder=None, proxy_cache=proxy_cache,
    )
    det_cfg = DET_CFG_BY_ARM[arm]
    proxy = S3aProxyG06S3a(base_proxy, arm=arm, s3_par=s3_par, g04_s3_mod=g04_s3, proxy_cache=proxy_cache)
    call_parents = {
        "b1": s3_par["b1"],
        "s1b": s3_par["s1b"],
        "s2b": s3_par["s2b"],
        "s3a": proxy,
        "s3b": s3_par["s3b"],
    }
    fresh_cache: Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]] = {}
    tr_fn = get_track_notes_g06s3a(par_full)
    ev_raw, grid_100, tr_diag = tr_fn(
        wav, bank, cal, cfg=s3b_c, return_frame_grid_100ms=bool(return_grid),
        parents=call_parents, fe_in=fe, fe10_in=fe10_in,
        s3a_cache=fresh_cache, return_diagnostics=True,
        g4_cfg=g4_c, s3_cfg=s3_c, s3a_det_cfg=det_cfg,
    )
    events = g03_s2.strip_events(ev_raw)
    diag: Dict[str, Any] = {
        "arm": arm,
        "s3a_det_cfg": dataclasses.asdict(det_cfg),
        "causality": det_cfg.causality_tag(),
        "tracker": dict(tr_diag),
        "proxy_base": dict(base_proxy.diag),
        "proxy_s3a": dict(proxy.diag),
    }
    return events, grid_100, diag


def run_g06s3a_track_clustered(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    fe: Optional[Dict[str, Any]],
    fe10: Optional[Dict[str, Any]],
    arm: str,
    need_cluster: bool,
    s3_par: Dict[str, Any],
    par_full: Dict[str, Any],
    ev6: Any,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
    b3_cfgs: Optional[Tuple[Any, Any, Any, Any, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
    """Run Track `S3a-Det` arm + frozen `D15` clustering (exact `B3` pipeline)."""
    ev_pre, _, dg = run_g06s3a_track(
        wav=wav, bank=bank, cal=cal, arm=arm,
        s3_par=s3_par, par_full=par_full, ev6=ev6,
        fe_in=fe, fe10_in=fe10, return_grid=False,
        proxy_cache=proxy_cache, b3_cfgs=b3_cfgs,
    )
    inv_delta = 0.0
    if need_cluster:
        cl, inv = par_full["g04_s2"].cluster_events_s2b(wav, ev_pre, bank, cal, s3_par, fe=fe, variants=("D15",))
        ev_fin = par_full["g03_s2"].strip_events(cl["D15"])
        inv_delta = float(inv)
    else:
        ev_fin = par_full["g03_s2"].strip_events(ev_pre)
    return ev_fin, dg, inv_delta
