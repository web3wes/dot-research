#!/usr/bin/env python3
"""`G06-S1` Joint Harmonic Solvers, Constrained `(R4)` Fusion & Principle 8 Calibration (`R71-Branch-G`).

Implements all `14` `S1a` arms from `studies/G06_S1_upstream_rep/G06_S1_PROTOCOL.md v1.1` (`2b63fdec...`)
sections 2, 3(d), and 4 (plus an `S1b` cross-core grafting hook):
  1. `S1-0`      : Frozen `F3_SKIRT` parity wrapper (`g04_s3.infer_frame_g04s3`, `MIDI [21, 108]`).
  2. `S1-0-cal`  : Frozen `F3_SKIRT` fed Parseval-matched `PACSWF3CalBank` (`MIDI [21, 108]`).
  3. `S1-A`      : `PA-CSW` + stereo harmonic-comb MVDR/Schur-complement GLRT-OMP (`<= 16` steps + `1`-step prune/swap).
  4. `S1-B`      : `CS-HSR` rotating-frame `(delta_k, B_k)` coherent waveform subtraction `r = x - x_hat`.
  5. `S1-C`      : `IS-MNMF-SC` `2x2` Hermitian MM (`<= 25` iters), homogeneous `c^2` `v_k` & `sigma_0^2` init,
                   `tr(R_k)=1`, `lambda_min(R_k)>=1e-6`, `mean(g)=1`, scale-invariant MDL (`|S|<=12`), + unison `rho_2`.
  6. `S1-D`      : `VR-Tensor` 4-state `{00,10,01,11}` exact 1D Viterbi DP per pitch class (`(k, k+12)`).
  7. `S1-D19`    : `S1-D` + `(k, k+19)` twelfth joint coupling (single-factor `enable_p19=True`).
  8. `S1-R4-B`   : Fixed `S1-A` + single pitch-scaled `B_frft_ridge` residual clause on `r`.
  9. `S1-R4-I`   : Fixed `S1-A` + single binaural `I_erb_smr` residual clause on `r` (mask = `x_hat_A`).
 10. `S1-R4-C`   : Fixed `S1-A` + single stereo `C_gd_scat` + Morlet residual clause on `r`.
 11. `S1-R4-F`   : Fixed `S1-A` + `F_1mb2_deb` / `F_hpl` witness veto/abstain on `k* + {12, 19, 24}`.
 12. `S1-R4-E`   : Fixed `S1-A` + cross-note `E_mod_plv` witness veto/abstain on `k* + {12, 19, 24}`.
 13. `S1-R4-FE`  : Fixed `S1-A` + paired `F` or `E` witness veto/abstain on `k* + {12, 19, 24}`.
 14. `S1-R4-G`   : Fixed `S1-A` `measured_only` (`0` diff!) + isolated non-causal `G_recurrence` (`x_hat_inferred`).

Hard invariants:
- Pure import (`AST top_expr == []`), LF `cr=0`, `0` literal at-signs (uses `np.matmul`), zero `NaN`/`Inf`.
- Exact degree-`0` gain invariance (`0.5x/2.0x`, `max|delta| <= 1e-12`) and exact `L <-> R` equivariance.
- Zero edits to `13/13` frozen observers; strictly zero-bank (`Internal A-I` + parametric resynthesis).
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
ETA_FLOOR = 1e-3
ALL_HARM_SHADOW_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (12, 2), (19, 3), (24, 4), (28, 5), (31, 6), (34, 7), (36, 8), (38, 9),
)
# Exact nearest-semitone high-harmonic shadow offsets for h = 10..16 (12*log2(13)=44.405 -> 44)
HIGH_HARM_SHADOW_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (40, 10), (42, 11), (43, 12), (44, 13), (46, 14), (47, 15), (48, 16),
)
SHADOW_OFFSETS: Tuple[int, ...] = (12, 19, 24)
# Subharmonic / harmonic interval offsets (semitones) for h = 1..9
HARM_SEMI: Tuple[float, ...] = tuple(12.0 * math.log2(float(h)) for h in range(1, N_HARM_MAX + 1))

ALL_S1A_ARMS: Tuple[str, ...] = (
    "S1-0", "S1-0-cal",
    "S1-A", "S1-B", "S1-C", "S1-D", "S1-D19",
    "S1-R4-B", "S1-R4-I", "S1-R4-C",
    "S1-R4-F", "S1-R4-E", "S1-R4-FE",
    "S1-R4-G",
)
CORE_S1A_ARMS: Tuple[str, ...] = ("S1-A", "S1-B", "S1-C", "S1-D", "S1-D19")
LOCAL_R4_ARMS: Tuple[str, ...] = ("S1-R4-B", "S1-R4-I", "S1-R4-C", "S1-R4-F", "S1-R4-E", "S1-R4-FE")
NON_BASE_LOCAL_ARMS: Tuple[str, ...] = CORE_S1A_ARMS + LOCAL_R4_ARMS


# ---------------------------------------------------------------------------
# Exact Closed-Form `2x2` Hermitian PSD Helpers (`c^0`, `L <-> R` equivariant)
# ---------------------------------------------------------------------------
def _hann_kernel_sq(L_s: float, df_hz: np.ndarray) -> np.ndarray:
    """Normalized Hann-window main-lobe power leakage `|W(L * df)|^2` in `[0, 1]`."""
    u = np.abs(df_hz) * float(L_s)
    out = np.zeros_like(u, dtype=np.float64)
    small = u < 1e-6
    out[small] = 1.0
    near1 = np.abs(u - 1.0) < 1e-6
    out[near1] = 0.25
    mid = (~small) & (~near1) & (u < 2.2)
    if np.any(mid):
        um = u[mid]
        w = (np.sin(math.pi * um) / (math.pi * um)) / (1.0 - um * um)
        out[mid] = np.clip(w * w, 0.0, 1.0)
    return out


def _rank1_principal_2x2(c00: float, c11: float, c01: complex) -> Tuple[float, float, complex, float]:
    """Return principal rank-1 unit-trace projector `(r00, r11, r01, rho2)` for a `2x2` Hermitian PSD matrix.

    Exact `L <-> R` equivariance (`c00 <-> c11, c01 -> conj(c01)` maps `r00 <-> r11, r01 -> conj(r01)`),
    exact `c^0` invariance, zero global-phase ambiguity (computes `R = a a^H` directly without eigenvectors!).
    """
    tr = float(c00 + c11)
    if tr <= 0.0:
        return 0.5, 0.5, 0.0j, 0.5
    diff = float(c00 - c11)
    abs2 = c01.real * c01.real + c01.imag * c01.imag
    disc = math.sqrt(max(diff * diff + 4.0 * abs2, 0.0))
    l1 = max(0.5 * (tr + disc), 0.0)
    l2 = max(0.5 * (tr - disc), 0.0)
    denom = l1 + l2
    rho2 = (l2 / denom) if denom > 0.0 else 0.5
    if disc <= 1e-15 * tr:
        return 0.5, 0.5, 0.0j, 0.5
    # Exact symmetric projector onto principal eigenvector: P_1 = 0.5 * (I + (2 C - tr I) / disc)
    r00 = 0.5 * (1.0 + diff / disc)
    r11 = 0.5 * (1.0 - diff / disc)
    r01 = c01 / disc
    return r00, r11, r01, rho2


def _project_psd_2x2_batch(c00: np.ndarray, c11: np.ndarray, c01: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project vectorized `2x2` Hermitian matrices onto the PSD cone (exact `c^2` homogeneous, `L <-> R`)."""
    tr = c00 + c11
    diff = c00 - c11
    abs2 = c01.real * c01.real + c01.imag * c01.imag
    disc = np.sqrt(np.maximum(diff * diff + 4.0 * abs2, 0.0))
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    l1p = np.maximum(l1, 0.0)
    l2p = np.maximum(l2, 0.0)
    # Only modify matrices where l2 < 0
    neg = l2 < 0.0
    if not np.any(neg):
        return c00, c11, c01
    o00 = c00.copy()
    o11 = c11.copy()
    o01 = c01.copy()
    dn = disc[neg]
    safe = dn > 0.0
    s_new = l1p[neg] + l2p[neg]
    d_new = np.where(safe, (l1p[neg] - l2p[neg]) / np.where(safe, dn, 1.0), 0.0)
    o00[neg] = 0.5 * (s_new + d_new * diff[neg])
    o11[neg] = 0.5 * (s_new - d_new * diff[neg])
    o01[neg] = d_new * c01[neg]
    return o00, o11, o01


def _mvdr_power_2x2(
    c00: np.ndarray, c11: np.ndarray, c01: np.ndarray,
    r00: float, r11: float, r01: complex,
    p_ref: float,
) -> np.ndarray:
    """Exact Schur-complement maximum rank-1 power `1 / tr((C + eps I)^{-1} R)` leaving `C - w R >= 0`."""
    tr = np.maximum(c00 + c11, 0.0)
    eps = np.maximum(1e-3 * tr, 1e-24 * max(p_ref, 0.0))
    a00 = c00 + eps
    a11 = c11 + eps
    det = np.maximum(a00 * a11 - (c01.real * c01.real + c01.imag * c01.imag), 1e-24 * eps * eps)
    # C_inv = [[a11, -c01], [-conj(c01), a00]] / det
    # tr(C_inv * R) = (a11*r00 + a00*r11 - 2 Re(c01 * conj(r01))) / det
    quad = (a11 * r00 + a00 * r11 - 2.0 * (c01.real * r01.real + c01.imag * r01.imag)) / det
    w = np.where((tr > 0.0) & (quad > 0.0), 1.0 / np.maximum(quad, 1e-300), 0.0)
    return np.minimum(w, tr)


def _stokes_dist_from_r(a00: float, a11: float, a01: complex, b00: float, b11: float, b01: complex) -> float:
    """`L <-> R` invariant chord distance `0.5 * ||u_a - u_b||_2` in `[0, 1]` for unit-trace `R`."""
    da = a00 - a11
    db = b00 - b11
    dx = da - db
    dy = 2.0 * (a01.real - b01.real)
    dz = 2.0 * (a01.imag - b01.imag)
    return 0.5 * math.sqrt(dx * dx + dy * dy + dz * dz)


def _stokes_dist_itd(
    a00: float, a11: float, a01: complex,
    b00: float, b11: float, b01: complex,
    harm_ratio: int = 1,
) -> float:
    """ITD-aware `L <-> R` invariant Stokes distance: accounts for `exp(i * h * phi_1)` phase rotation."""
    d_raw = _stokes_dist_from_r(a00, a11, a01, b00, b11, b01)
    if harm_ratio <= 1:
        return d_raw
    mag = abs(a01)
    if mag <= 1e-12:
        return d_raw
    phi = math.atan2(a01.imag, a01.real)
    a01_ext = complex(mag * math.cos(float(harm_ratio) * phi), mag * math.sin(float(harm_ratio) * phi))
    d_ext = _stokes_dist_from_r(a00, a11, a01_ext, b00, b11, b01)
    return min(d_raw, d_ext)


def _inv_sqrt_2x2_herm(q00: float, q11: float, q01: complex) -> Tuple[float, float, complex, float, float, complex]:
    """Return `(Q^{1/2}, Q^{-1/2})` entries `(s00, s11, s01, i00, i11, i01)` for `2x2` Hermitian PD `Q`."""
    tr = max(q00 + q11, 1e-300)
    diff = q00 - q11
    abs2 = q01.real * q01.real + q01.imag * q01.imag
    disc = math.sqrt(max(diff * diff + 4.0 * abs2, 0.0))
    l1 = max(0.5 * (tr + disc), 1e-18 * tr)
    l2 = max(0.5 * (tr - disc), 1e-18 * tr)
    sl1, sl2 = math.sqrt(l1), math.sqrt(l2)
    il1, il2 = 1.0 / sl1, 1.0 / sl2
    if disc <= 1e-15 * tr:
        sm = 0.5 * (sl1 + sl2)
        im = 0.5 * (il1 + il2)
        return sm, sm, 0.0j, im, im, 0.0j
    ks = (sl1 - sl2) / disc
    ki = (il1 - il2) / disc
    ms = 0.5 * (sl1 + sl2)
    mi = 0.5 * (il1 + il2)
    return ms + 0.5 * ks * diff, ms - 0.5 * ks * diff, ks * q01, mi + 0.5 * ki * diff, mi - 0.5 * ki * diff, ki * q01


def _mul_2x2_herm_triple(
    a00: float, a11: float, a01: complex,
    b00: float, b11: float, b01: complex,
) -> Tuple[float, float, complex]:
    """Compute Hermitian `M = A B A` in strictly `L <-> R`-symmetric closed form."""
    t00 = a00 * b00 + a01 * b01.conjugate()
    t01 = a00 * b01 + a01 * b11
    t10 = a01.conjugate() * b00 + a11 * b01.conjugate()
    t11 = a01.conjugate() * b01 + a11 * b11
    m00 = (t00 * a00 + t01 * a01.conjugate()).real
    m11 = (t11 * a11 + t10 * a01).real
    m01 = 0.5 * ((t00 * a01 + t01 * a11) + (t11 * a01.conjugate() + t10 * a00).conjugate())
    return float(m00), float(m11), complex(m01)


def _normalize_r_2x2(r00: float, r11: float, r01: complex, lam_floor: float = 1e-6) -> Tuple[float, float, complex, float]:
    """Enforce `tr(R) = 1.0`, Hermitian PSD, and `lambda_min(R) >= lam_floor`; return `(r00, r11, r01, rho2)`."""
    tr = float(r00 + r11)
    if tr <= 0.0 or not math.isfinite(tr):
        return 0.5, 0.5, 0.0j, 0.5
    d00 = r00 / tr
    d11 = r11 / tr
    d01 = r01 / tr
    diff = d00 - d11
    abs2 = d01.real * d01.real + d01.imag * d01.imag
    disc = math.sqrt(max(diff * diff + 4.0 * abs2, 0.0))
    l1 = max(0.5 * (1.0 + disc), lam_floor)
    l2 = max(0.5 * (1.0 - disc), lam_floor)
    s = l1 + l2
    l1 /= s
    l2 /= s
    if disc <= 1e-15:
        return 0.5, 0.5, 0.0j, 0.5
    k = (l1 - l2) / disc
    return 0.5 + 0.5 * k * diff, 0.5 - 0.5 * k * diff, k * d01, l2


# ---------------------------------------------------------------------------
# Precomputed Harmonic-Comb & Hann-Skirt Tables (`sr`-specific)
# ---------------------------------------------------------------------------
class CombGeometry:
    """Precomputed Hann-skirt overlap & harmonic-node tables for `97` keys (`MIDI [12, 108]`)."""

    def __init__(self, sr: int, bank10: Any) -> None:
        self.sr = int(sr)
        self.f_nyq = 0.5 * float(sr)
        self.f0_97 = bank10.f0_97.copy()
        self.valid = bank10.kh_map >= 0
        # Window length L_kh (97, 9)
        L_kh = np.full((N_KEYS_97, N_HARM_MAX), 0.024, dtype=np.float64)
        l_flat = np.full(bank10.n_kh, 0.024, dtype=np.float64)
        for bk in bank10.buckets:
            l_flat[bk["idxs"]] = float(bk["L_s"])
        L_kh[self.valid] = l_flat[bank10.kh_map[self.valid]]
        self.L_kh = L_kh
        self.f_kh = self.f0_97[:, None] * np.arange(1, N_HARM_MAX + 1, dtype=np.float64)[None, :]
        # For each key ki, store sparse list of (hj, target_ki, target_hm, kappa) where skirt > 0.02
        v_ki, v_hm = np.nonzero(self.valid)
        v_f = self.f_kh[v_ki, v_hm]
        v_L = self.L_kh[v_ki, v_hm]
        self.skirt_links: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for ki in range(N_KEYS_97):
            h_src_l: List[np.ndarray] = []
            tk_l: List[np.ndarray] = []
            tm_l: List[np.ndarray] = []
            kp_l: List[np.ndarray] = []
            for hi in range(N_HARM_MAX):
                if not self.valid[ki, hi]:
                    continue
                fk = float(self.f_kh[ki, hi])
                df = np.abs(v_f - fk)
                near = df < (2.2 / v_L)
                if not np.any(near):
                    continue
                kp = _hann_kernel_sq(1.0, df[near] * v_L[near])
                keep = kp > 0.02
                if np.any(keep):
                    idx = np.flatnonzero(near)[keep]
                    h_src_l.append(np.full(len(idx), hi, dtype=np.int32))
                    tk_l.append(v_ki[idx].astype(np.int32))
                    tm_l.append(v_hm[idx].astype(np.int32))
                    kp_l.append(kp[keep].astype(np.float64))
            if h_src_l:
                self.skirt_links.append((
                    np.concatenate(h_src_l), np.concatenate(tk_l),
                    np.concatenate(tm_l), np.concatenate(kp_l),
                ))
            else:
                e_i = np.empty(0, dtype=np.int32)
                self.skirt_links.append((e_i, e_i, e_i, np.empty(0, dtype=np.float64)))
        # Harmonic prior weight for comb scoring & IS-MNMF dictionary
        h_arr = np.arange(1, N_HARM_MAX + 1, dtype=np.float64)
        self.h_wt = 1.0 / np.power(h_arr, 0.75)
        self.h_env = 1.0 / np.power(h_arr, 1.35)


# ---------------------------------------------------------------------------
# Arm 1 & 2: `S1-0` & `S1-0-cal` (exact parity / Parseval-calibrated `F3_SKIRT`)
# ---------------------------------------------------------------------------
def solve_s1_0(
    fs1: Dict[str, Any],
    cal4: Dict[str, Any],
    g04_s3: Any,
    s2_skirt_cfg: Any,
    f3_cfg_8: Any,
    par: Dict[str, Any],
) -> np.ndarray:
    """Exact frozen `F3_SKIRT` parity wrapper mapped onto `97`-key `[-1.0, ...]` (`MIDI [21, 108]`)."""
    _, s88, _ = g04_s3.infer_frame_g04s3(
        fs1["v6"], fs1["p_raw_db"], fs1["tbcr_db"], fs1["f_peak_h1"], cal4,
        s2_cfg=s2_skirt_cfg, f3_cfg=f3_cfg_8,
        h1_is_peak=fs1["h1_is_peak"], mod_band_db=fs1["mod_band_db"],
        n_frames=fs1["n_frames"], t_span=fs1["t_span"], parents=par, return_meta=False,
    )
    out = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    out[9:] = np.asarray(s88, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# Arm 3: `S1-A` (`PA-CSW` + Stereo Harmonic-Comb MVDR GLRT-OMP)
# ---------------------------------------------------------------------------
def _estimate_key_projector(
    C_LL: np.ndarray, C_RR: np.ndarray, C_LR: np.ndarray,
    is_pk: np.ndarray, valid: np.ndarray, snr_db: np.ndarray,
    ki: int, p_ref: float,
    skip_h1: bool = False,
) -> Tuple[float, float, complex, float]:
    """Estimate unit-trace rank-1 spatial projector `R_k` anchored on clean uncontaminated odd harmonic.

    Uses `h=1` directly when `not skip_h1`, `k >= 36`, `snr >= 12 dB`, and `rho2 < 0.05`.
    When `skip_h1=True` (`k - 12` is already active, so `h=1` overlaps `k - 12`'s `h=2`),
    bypasses the single-`h=1` shortcut and pools residual odd harmonics (even only as fallback)
    without dividing `2*pi`-wrapped high-harmonic phase by `h`.
    """
    k_midi = MIDI_LO_97 + ki
    if not skip_h1 and k_midi >= 36 and bool(valid[ki, 0]) and float(snr_db[ki, 0]) >= 12.0:
        c0, c1, cx = float(C_LL[ki, 0]), float(C_RR[ki, 0]), complex(C_LR[ki, 0])
        if (c0 + c1) > 1e-24 * max(p_ref, 0.0):
            r00, r11, r01, r2 = _rank1_principal_2x2(c0, c1, cx)
            if r2 < 0.05:
                return r00, r11, r01, r2
    odd_pref = (1.6, 0.7, 1.3, 0.5, 1.1, 0.4, 0.9, 0.3, 0.6)
    h_sets: Tuple[Tuple[int, ...], ...] = ((2, 4, 6, 8), (0,), (1, 3, 5, 7)) if skip_h1 else ((0, 2, 4, 6, 8), (1, 3, 5, 7))
    for h_set in h_sets:
        s00 = 0.0
        s11 = 0.0
        s01 = 0.0j
        for hi in h_set:
            if not valid[ki, hi]:
                continue
            if k_midi < 36 and hi == 0:
                continue
            sn = float(snr_db[ki, hi])
            if sn < 3.0 and hi > 0:
                continue
            c0 = float(C_LL[ki, hi])
            c1 = float(C_RR[ki, hi])
            cx = complex(C_LR[ki, hi])
            tr = c0 + c1
            if tr <= 1e-24 * max(p_ref, 0.0):
                continue
            _, _, _, r2 = _rank1_principal_2x2(c0, c1, cx)
            # Net weight scales as 1/tr (unit-trace per harmonic) when skip_h1 to avoid over-weighting contaminated low h,
            # else sqrt(tr) via odd_pref (exact c^0 after normalization, exact L <-> R)
            if skip_h1:
                wt = (1.0 / (0.04 + r2)) * (1.5 if bool(is_pk[ki, hi]) else 0.35) / max(tr, 1e-300)
            else:
                wt = (odd_pref[hi] / (0.04 + r2)) * (1.5 if bool(is_pk[ki, hi]) else 0.35) / max(math.sqrt(tr), 1e-300)
            s00 += wt * c0
            s11 += wt * c1
            s01 += wt * cx
        if (s00 + s11) > 0.0:
            # Pool ILD across harmonics without letting rotating ITD phases cancel |s01| into a hard-pan snap;
            # anchor ITD phase on unwrapped h=1 (when valid) and preserve exact c^0 & L <-> R equivariance.
            st = s00 + s11
            r00 = s00 / st
            r11 = s11 / st
            _, _, _, r2 = _rank1_principal_2x2(s00, s11, s01)
            mag_r = math.sqrt(max(r00 * r11, 0.0))
            if valid[ki, 0] and abs(complex(C_LR[ki, 0])) > 1e-24 * max(p_ref, 0.0):
                cx0 = complex(C_LR[ki, 0])
                r01 = cx0 * (mag_r / abs(cx0))
            elif abs(s01) > 1e-300:
                r01 = s01 * (mag_r / abs(s01))
            else:
                r01 = 0.0j
            return r00, r11, r01, r2
    return 0.5, 0.5, 0.0j, 0.5


def _is_hann_sidelobe_ghost(
    ki: int, P_tot: np.ndarray, is_pk: np.ndarray, valid: np.ndarray, f0_97: np.ndarray, L_kh: np.ndarray,
) -> bool:
    """Reject Hann main-lobe skirts (`|u| < 2.0`, non-peak) & first sidelobes (`<= -26 dB` within `+-5 st`)."""
    p_k = float(P_tot[ki, 0])
    f_k = float(f0_97[ki])
    L_k = float(L_kh[ki, 0])
    pk_k = bool(is_pk[ki, 0])
    for d in range(-5, 6):
        if d == 0:
            continue
        kj = ki + d
        if not (0 <= kj < N_KEYS_97) or not bool(valid[kj, 0]):
            continue
        p_j = float(P_tot[kj, 0])
        if p_j <= p_k:
            continue
        u = abs(f_k - float(f0_97[kj])) * L_k
        if u < 2.0 and not pk_k and abs(d) <= 3:
            return True
        if p_k < 2.5e-3 * p_j and u < 5.0:
            return True
    return False


def solve_s1_a(
    ex10: Dict[str, Any],
    ex4: Optional[Dict[str, Any]],
    geom: CombGeometry,
    fe: Any,
    is_short: bool = False,
    max_poly: int = 16,
    geom4: Optional[CombGeometry] = None,
) -> Dict[str, Any]:
    """`S1-A`: `PA-CSW` + stereo harmonic-comb MVDR GLRT-OMP (`<= 16` steps + `1`-step prune)."""
    scores = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    p_ref = float(ex10["p_ref"])
    valid = ex10["valid"]
    is_short_used = bool(is_short and ex4 is not None)
    ex_use = ex4 if is_short_used else ex10
    geom_use = geom4 if (is_short_used and geom4 is not None) else geom
    P_orig = ex_use["P_tot"]
    frame_p_max = float(np.max(P_orig[valid])) if (p_ref > 0.0 and np.any(valid)) else 0.0
    if p_ref <= 0.0 or frame_p_max <= 1e-6 * p_ref:
        return {
            "scores": scores, "selected": [], "proj": {}, "cand_res": [],
            "res_LL": np.zeros_like(P_orig), "res_RR": np.zeros_like(P_orig),
            "res_LR": np.zeros_like(ex10["C_LR"]), "frame_p_max": frame_p_max,
            "is_short": is_short_used,
        }

    # Dual-Q: on short/staccato clusters (< 90 ms), use N_cyc=4 SCMs with matching N_cyc=4 skirt geometry
    rLL = ex_use["C_LL"].copy()
    rRR = ex_use["C_RR"].copy()
    rLR = ex_use["C_LR"].copy()
    bLL, bRR, bLR = ex_use["B_LL"], ex_use["B_RR"], ex_use["B_LR"]
    is_pk_0 = (ex4["is_pk"] | ex10["is_pk"]) if is_short_used else ex10["is_pk"]

    orig_LL, orig_RR, orig_LR = rLL.copy(), rRR.copy(), rLR.copy()
    orig_P = orig_LL + orig_RR
    f_nyq = float(ex10["f_nyq"])
    f0_97 = ex10["f0_97"]
    v_idx = np.nonzero(valid)
    h_wt = geom_use.h_wt

    def _compute_snr_res() -> np.ndarray:
        out = np.full((N_KEYS_97, N_HARM_MAX), -100.0, dtype=np.float64)
        out[v_idx] = fe.snr_sp_2x2_batch(
            rLL[v_idx], rRR[v_idx], rLR[v_idx],
            bLL[v_idx], bRR[v_idx], bLR[v_idx],
            p_ref=p_ref,
        )
        return out

    # Pre-check per-key fundamental/odd support and relative dynamic range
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
            if k_midi in sel_set:
                continue
            if not valid[ki, 0]:
                continue
            sn1 = float(snr_r[ki, 0])
            p1 = float(res_P[ki, 0])
            p1_o = float(orig_P[ki, 0])
            dr1 = p1 / max(frame_p_max, 1e-300)
            pk1 = bool(is_pk_0[ki, 0])

            # Sub-A0 (MIDI 12..20): f0 = 16..26 Hz < 1.85/L_h so h+-1 falls in Mb (self-masking!);
            # anchor on interior peaks `is_pk` + `dr` across h=2..8 (incl. >= 2 odd h in {3,5,7}) + clean h1/h2.
            if k_midi < 21:
                odd_h = sum(1 for hi in (2, 4, 6) if valid[ki, hi] and bool(is_pk_0[ki, hi]) and res_P[ki, hi] >= 2e-3 * frame_p_max and (float(res_P[ki, hi]) / max(float(orig_P[ki, hi]), 1e-300)) >= 0.45)
                evn_h = sum(1 for hi in (1, 3, 5) if valid[ki, hi] and bool(is_pk_0[ki, hi]) and res_P[ki, hi] >= 2e-3 * frame_p_max)
                h12_clean = (sn1 >= 10.0 and pk1) or (valid[ki, 1] and bool(is_pk_0[ki, 1]) and float(snr_r[ki, 1]) >= 10.0)
                if odd_h < 2 or (odd_h + evn_h) < 4 or not h12_clean:
                    continue
                if dr1 < 5e-4 and float(np.max(res_P[ki, 1:4])) < 5e-3 * frame_p_max:
                    continue
            elif k_midi >= 96:
                # High treble: few harmonics below Nyquist; require crisp interior-peak h=1
                if not pk1 or sn1 < 12.5 or dr1 < 8e-4:
                    continue
                # Guard against sitting on a lower note's harmonic
                if p1_o > 0.0 and (p1 / p1_o) < 0.25:
                    continue
            else:
                if not pk1 and k_midi >= 45:
                    continue
                if k_midi < 45 and not (pk1 or (valid[ki, 1] and bool(is_pk_0[ki, 1]) and valid[ki, 2] and bool(is_pk_0[ki, 2]))):
                    continue
                tau_h1 = 6.0 if k_midi < 48 else 6.2
                if sn1 < tau_h1 or dr1 < 1.5e-4:
                    continue
                if _is_hann_sidelobe_ghost(ki, orig_P, is_pk_0, valid, f0_97, geom_use.L_kh):
                    continue
                # Anti-subharmonic-stealing: check residual h=2..4 (not unsubtracted orig_P, so quiet bass
                # under a louder chord survives after chord subtraction; `[Mu-N7]`)
                p_h24 = float(np.max(res_P[ki, 1:4])) if np.any(valid[ki, 1:4]) else 0.0
                if k_midi < 48 and sn1 >= 12.0 and (k_midi + 12) not in sel_set:
                    min_h1_frac = 0.005
                else:
                    min_h1_frac = 0.015 if k_midi < 36 else 0.045
                if p_h24 > 0.0 and p1 < min_h1_frac * p_h24:
                    continue
                if (k_midi + 12) in sel_set and (p1 / max(p1_o, 1e-300)) < 0.55:
                    continue
                # Require real harmonic comb (>= 2 valid harmonics when k < 84, or very clean h1 >= 14 dB)
                n_h_hit = sum(1 for hi in range(N_HARM_MAX) if valid[ki, hi] and snr_r[ki, hi] >= 6.0 and (hi == 0 or bool(is_pk_0[ki, hi])))
                if k_midi < 84 and n_h_hit < 2 and sn1 < 15.0:
                    continue
                # Anti-subharmonic guard when k is purely even harmonics of k+12:
                odd_hit = sum(1 for hi in (2, 4, 6) if valid[ki, hi] and snr_r[ki, hi] >= 6.5 and bool(is_pk_0[ki, hi]))
                if (k_midi + 12) in sel_set and odd_hit < 1 and sn1 < 12.0:
                    continue

            # Guard against upper-harmonic shadow overtone FP on k* + {12, 19, 24, 28, 31, 34, 36, 38} (h=2..9)
            proj_k = _estimate_key_projector(rLL, rRR, rLR, is_pk_0, valid, snr_r, ki, p_ref, skip_h1=((k_midi - 12) in sel_set))
            proj_h1 = _rank1_principal_2x2(float(orig_LL[ki, 0]), float(orig_RR[ki, 0]), complex(orig_LR[ki, 0]))
            shadow_pen = 0.0
            is_shadow = False
            for off, h_rat in ALL_HARM_SHADOW_OFFSETS:
                lo_k = k_midi - off
                if lo_k in sel_set and lo_k in proj_map:
                    is_shadow = True
                    plo = proj_map[lo_k]
                    lo_ki = lo_k - MIDI_LO_97
                    plo_h1 = _rank1_principal_2x2(float(orig_LL[lo_ki, 0]), float(orig_RR[lo_ki, 0]), complex(orig_LR[lo_ki, 0]))
                    ds = min(
                        _stokes_dist_itd(plo[0], plo[1], plo[2], proj_k[0], proj_k[1], proj_k[2], h_rat),
                        _stokes_dist_itd(plo_h1[0], plo_h1[1], plo_h1[2], proj_h1[0], proj_h1[1], proj_h1[2], h_rat),
                    )
                    frac_rem = p1 / max(p1_o, 1e-300)
                    if (lo_k - 12) in sel_set or (lo_k - 24) in sel_set:
                        roe_v = 0.0
                    else:
                        roe_lo, _, _ = fe.compute_r_oe_from_powers(orig_P[lo_ki], valid[lo_ki], float(f0_97[lo_ki]), f_nyq, p_ref)
                        roe_v = float(roe_lo) if roe_lo is not None else 0.0
                    # For h >= 5 (28, 31, 36), also check pure ILD distance (immune to leaked h=1 ITD phase)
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
                for off, h_rat in HIGH_HARM_SHADOW_OFFSETS:
                    lo_k = k_midi - off
                    if lo_k in sel_set and lo_k in proj_map:
                        lo_ki = lo_k - MIDI_LO_97
                        plo = proj_map[lo_k]
                        plo_h1 = _rank1_principal_2x2(float(orig_LL[lo_ki, 0]), float(orig_RR[lo_ki, 0]), complex(orig_LR[lo_ki, 0]))
                        d_ild = min(
                            0.5 * abs((plo[0] - plo[1]) - (proj_k[0] - proj_k[1])),
                            0.5 * abs((plo[0] - plo[1]) - (proj_h1[0] - proj_h1[1])),
                            0.5 * abs((plo_h1[0] - plo_h1[1]) - (proj_h1[0] - proj_h1[1])),
                        )
                        ds = _stokes_dist_itd(plo_h1[0], plo_h1[1], plo_h1[2], proj_h1[0], proj_h1[1], proj_h1[2], h_rat)
                        if (d_ild < 0.14 or ds < 0.22) and p1_o < 0.10 * float(orig_P[lo_ki, 0]):
                            shadow_pen = max(shadow_pen, 100.0)
                            break
            if shadow_pen >= 50.0:
                continue

            # Block adjacent-semitone main-lobe ghost if residual power already largely explained
            if ((k_midi - 1) in sel_set or (k_midi + 1) in sel_set):
                if p1_o > 0.0 and (p1 / p1_o) < 0.35 and sn1 < 11.5:
                    continue

            # Harmonic-comb GLRT score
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
                # Only count harmonics with meaningful residual fraction
                rem_f = float(res_P[ki, hi]) / max(float(orig_P[ki, hi]), 1e-300)
                if rem_f < 0.08:
                    continue
                sc += float(h_wt[hi]) * pk_b * math.log1p(max(lin, 0.0)) * min(1.0, rem_f * 2.0)
            # Mild preference for true fundamental when h=1 is strong & interior peak; sub-A0 bonus when >= 2 odd harmonics match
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
        # Order lower fundamentals before their simultaneously eligible +12 upper octaves
        # so the upper octave's spatial projector is estimated after removing the lower h=2 overlap
        elig_ks = {MIDI_LO_97 + ki for _, ki, _ in elig_list}
        def _ord_key(item: Tuple[float, int, Any]) -> Tuple[int, float, int]:
            sc_i, ki_i, _ = item
            km_i = MIDI_LO_97 + ki_i
            has_elig_lo = 0 if (km_i - 12) in elig_ks else 1
            return (has_elig_lo, sc_i, -km_i)
        best_sc, best_ki, best_proj = max(elig_list, key=_ord_key)

        k_win = MIDI_LO_97 + best_ki
        selected.append(k_win)
        sel_set.add(k_win)
        sel_scores[k_win] = float(best_sc - tau_score + 0.05)
        proj_map[k_win] = best_proj

        # Exact ITD-aware Schur-complement (MVDR) rank-1 subtraction across h = 1..9 + Hann skirt bleed
        r00, r11, r01, _ = best_proj
        phi1 = math.atan2(r01.imag, r01.real) if abs(r01) > 1e-12 else 0.0
        mag1 = abs(r01)
        w_h = np.zeros(N_HARM_MAX, dtype=np.float64)
        r01_h = np.full(N_HARM_MAX, r01, dtype=np.complex128)
        for hi in range(N_HARM_MAX):
            if not valid[best_ki, hi]:
                continue
            w_raw = float(_mvdr_power_2x2(
                np.asarray([rLL[best_ki, hi]]), np.asarray([rRR[best_ki, hi]]), np.asarray([rLR[best_ki, hi]]),
                r00, r11, r01, p_ref,
            )[0])
            if hi >= 1 and mag1 > 1e-6:
                c_ext = complex(mag1 * math.cos(float(hi + 1) * phi1), mag1 * math.sin(float(hi + 1) * phi1))
                w_ext = float(_mvdr_power_2x2(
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
        hs, tk, tm, kp = geom_use.skirt_links[best_ki]
        if len(hs) > 0:
            dw = w_h[hs] * kp
            d_ll = dw * r00
            d_rr = dw * r11
            d_lr = dw * r01_h[hs]
            sub_recs[k_win] = (tk, tm, d_ll, d_rr, d_lr)
            np.subtract.at(rLL, (tk, tm), d_ll)
            np.subtract.at(rRR, (tk, tm), d_rr)
            np.subtract.at(rLR, (tk, tm), d_lr)
            rLL, rRR, rLR = _project_psd_2x2_batch(rLL, rRR, rLR)

    # 1-step backward prune: temporarily restore k_midi (`S \ {k_midi}`) before checking its residual SNR
    if len(selected) >= 2:
        hr_map = {12: 2, 19: 3, 24: 4}
        dropped_set: Set[int] = set()
        for k_midi in sorted(selected, key=lambda k: (sel_scores[k], k)):
            if sel_scores[k_midi] >= 2.5:
                continue
            ki = k_midi - MIDI_LO_97
            has_close_lo = False
            for off in SHADOW_OFFSETS:
                lo_k = k_midi - off
                if lo_k in sel_set and lo_k != k_midi and sel_scores.get(lo_k, 0.0) > sel_scores.get(k_midi, 0.0):
                    ds = _stokes_dist_itd(*proj_map[lo_k][:3], *proj_map[k_midi][:3], hr_map[off])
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
                rLL_t, rRR_t, rLR_t = _project_psd_2x2_batch(rLL_t, rRR_t, rLR_t)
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

    # Collect top near-miss residual candidates for `S1-R4-B/I/C` (strictly outside `sel_set`, `is_pk`, not bare shadow)
    snr_end = _compute_snr_res()
    res_P_end = rLL + rRR
    cand_res: List[Tuple[float, int, float]] = []
    for ki in range(N_KEYS_97):
        k_midi = MIDI_LO_97 + ki
        if k_midi in sel_set or k_midi < 21 or not valid[ki, 0]:
            continue
        if not bool(is_pk_0[ki, 0]):
            continue
        sn1 = float(snr_end[ki, 0])
        if sn1 < 4.5 or float(res_P_end[ki, 0]) < 8e-5 * frame_p_max:
            continue
        # Exclude bare/ITD-shifted overtone shadows of accepted lower notes (h=2..9)
        pk = _estimate_key_projector(rLL, rRR, rLR, is_pk_0, valid, snr_end, ki, p_ref)
        pk_h1 = _rank1_principal_2x2(float(orig_LL[ki, 0]), float(orig_RR[ki, 0]), complex(orig_LR[ki, 0]))
        is_ovt = False
        for off, h_rat in ALL_HARM_SHADOW_OFFSETS:
            lo_k = k_midi - off
            if lo_k in sel_set and lo_k in proj_map:
                plo = proj_map[lo_k]
                lo_ki = lo_k - MIDI_LO_97
                plo_h1 = _rank1_principal_2x2(float(orig_LL[lo_ki, 0]), float(orig_RR[lo_ki, 0]), complex(orig_LR[lo_ki, 0]))
                ds = min(_stokes_dist_itd(*plo[:3], *pk[:3], h_rat), _stokes_dist_itd(*plo_h1[:3], *pk_h1[:3], h_rat))
                d_ild = 0.5 * abs((plo[0] - plo[1]) - (pk[0] - pk[1]))
                if ds < 0.28 or d_ild < 0.16:
                    is_ovt = True
                    break
        if not is_ovt:
            for off, h_rat in HIGH_HARM_SHADOW_OFFSETS:
                lo_k = k_midi - off
                if lo_k in sel_set and lo_k in proj_map:
                    lo_ki = lo_k - MIDI_LO_97
                    plo = proj_map[lo_k]
                    plo_h1 = _rank1_principal_2x2(float(orig_LL[lo_ki, 0]), float(orig_RR[lo_ki, 0]), complex(orig_LR[lo_ki, 0]))
                    d_ild = min(
                        0.5 * abs((plo[0] - plo[1]) - (pk[0] - pk[1])),
                        0.5 * abs((plo[0] - plo[1]) - (pk_h1[0] - pk_h1[1])),
                        0.5 * abs((plo_h1[0] - plo_h1[1]) - (pk_h1[0] - pk_h1[1])),
                    )
                    ds = _stokes_dist_itd(plo_h1[0], plo_h1[1], plo_h1[2], pk_h1[0], pk_h1[1], pk_h1[2], h_rat)
                    if (d_ild < 0.14 or ds < 0.22) and float(orig_P[ki, 0]) < 0.10 * float(orig_P[lo_ki, 0]):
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
        "scores": scores,
        "selected": selected,
        "proj": proj_map,
        "cand_res": cand_res[:10],
        "res_LL": rLL, "res_RR": rRR, "res_LR": rLR,
        "frame_p_max": frame_p_max,
        "is_short": is_short_used,
    }


# ---------------------------------------------------------------------------
# Arm 4: `S1-B` (`CS-HSR` — Coherent Waveform Subspace Harmonic Residual)
# ---------------------------------------------------------------------------
def _slice_cluster_segment(wav: np.ndarray, sr: int, tc: float, t_nxt: float, dur_total: float, max_len_s: float = 0.22) -> np.ndarray:
    """Extract centered stereo segment `(N, 2)` for coherent waveform residual subtraction."""
    n_s = int(wav.shape[0])
    t0 = max(0.0, min(tc + 0.015, dur_total - 0.02))
    dur_avail = max(0.04, min(max_len_s, t_nxt - tc - 0.01, dur_total - t0))
    i0 = int(round(t0 * sr))
    i1 = min(n_s, i0 + max(64, int(round(dur_avail * sr))))
    if i1 <= i0:
        return np.zeros((64, 2), dtype=np.float64)
    return wav[i0:i1].astype(np.float64, copy=True)


def _subtract_keys_waveform(
    seg: np.ndarray, sr: int, keys: Sequence[int], f0_97: np.ndarray, f_pk_h1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hann-weighted rank-1 stereo-coupled subtraction of `keys` (`h=1..9 < f_nyq-1 Hz`, exact `seg = x_hat + r`).

    Preserves differently-panned upper octaves/partials inside `r` via ITD-aware symmetric
    rank-1 steering-vector projection with per-harmonic monotonic energy-decrease guard.
    """
    N = int(seg.shape[0])
    if N < 64 or not keys:
        return np.zeros_like(seg), seg.copy()
    f_nyq = 0.5 * float(sr)
    t = (np.arange(N, dtype=np.float64) - 0.5 * N) / float(sr)
    win = np.hanning(N).astype(np.float64)
    w_sum = max(float(np.sum(win)), 1e-30)
    r = seg.copy()
    for k_midi in keys:
        ki = int(k_midi) - MIDI_LO_97
        if not (0 <= ki < N_KEYS_97):
            continue
        fk = float(f0_97[ki])
        fp = float(f_pk_h1[ki])
        if k_midi >= 36 and abs(fp - fk) < 0.025 * fk:
            fk = fp
        h_ref = 3 if k_midi < 21 else 1
        fh_ref = float(h_ref) * fk
        if fh_ref < f_nyq - 1.0:
            osc_ref = np.exp((2j * math.pi * fh_ref) * t)
            aL0 = complex(np.dot(r[:, 0] * win, np.conj(osc_ref))) / w_sum
            aR0 = complex(np.dot(r[:, 1] * win, np.conj(osc_ref))) / w_sum
            an = math.sqrt(aL0.real * aL0.real + aL0.imag * aL0.imag + aR0.real * aR0.real + aR0.imag * aR0.imag)
            if an > 0.0:
                aL0 /= an
                aR0 /= an
                phi_lr = math.atan2((aL0 * aR0.conjugate()).imag, (aL0 * aR0.conjugate()).real)
                mL0, mR0 = abs(aL0), abs(aR0)
            else:
                mL0 = mR0 = math.sqrt(0.5)
                phi_lr = 0.0
        else:
            mL0 = mR0 = math.sqrt(0.5)
            phi_lr = 0.0
        for h in range(1, N_HARM_MAX + 1):
            fh = fk * float(h)
            if fh >= f_nyq - 1.0:
                break
            if k_midi < 21 and h == 1:
                continue
            osc = np.exp((2j * math.pi * fh) * t)
            cL = complex(np.dot(r[:, 0] * win, np.conj(osc))) / w_sum
            cR = complex(np.dot(r[:, 1] * win, np.conj(osc))) / w_sum
            ph_half = 0.5 * phi_lr * (float(h) / float(h_ref))
            uL_a = mL0 * complex(math.cos(0.5 * phi_lr), math.sin(0.5 * phi_lr))
            uR_a = mR0 * complex(math.cos(0.5 * phi_lr), -math.sin(0.5 * phi_lr))
            uL_b = mL0 * complex(math.cos(ph_half), math.sin(ph_half))
            uR_b = mR0 * complex(math.cos(ph_half), -math.sin(ph_half))
            s_a = cL * uL_a.conjugate() + cR * uR_a.conjugate()
            s_b = cL * uL_b.conjugate() + cR * uR_b.conjugate()
            if abs(s_b) > abs(s_a):
                pL, pR = s_b * uL_b, s_b * uR_b
            else:
                pL, pR = s_a * uL_a, s_a * uR_a
            candL = r[:, 0] - 2.0 * np.real(pL * osc)
            candR = r[:, 1] - 2.0 * np.real(pR * osc)
            if float(np.sum(candL * candL + candR * candR)) < float(np.sum(r[:, 0] * r[:, 0] + r[:, 1] * r[:, 1])):
                r[:, 0] = candL
                r[:, 1] = candR
    return seg - r, r


def solve_s1_b(
    wav: np.ndarray,
    sr: int,
    tc: float,
    t_nxt: float,
    dur_total: float,
    ex10: Dict[str, Any],
    max_poly: int = 12,
) -> Dict[str, Any]:
    """`S1-B`: `CS-HSR` rotating-frame `(delta_k, B_k)` exact iterative waveform subtraction `r = x - x_hat`."""
    scores = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    p_ref = float(ex10["p_ref"])
    if p_ref <= 0.0:
        return {"scores": scores, "selected": [], "res_energy_frac": 1.0}
    seg = _slice_cluster_segment(wav, sr, tc, t_nxt, dur_total, max_len_s=0.22)
    N = int(seg.shape[0])
    e0 = float(np.sum(seg[:, 0] * seg[:, 0] + seg[:, 1] * seg[:, 1]))
    if N < 128 or e0 <= 1e-6 * p_ref * float(N):
        return {"scores": scores, "selected": [], "res_energy_frac": 1.0}

    f_nyq = 0.5 * float(sr)
    f0_97 = ex10["f0_97"]
    f_pk_h1 = ex10["f_pk_h1"]
    valid = ex10["valid"]
    is_pk = ex10["is_pk"]
    snr0 = ex10["snr_sp_db"]
    P_tot_b = ex10["P_tot"]
    frame_p_max_b = float(np.max(P_tot_b[valid])) if np.any(valid) else 0.0

    # Pre-screen top <= 28 candidate keys using ex10 SNR & interior peaks
    cand_pool: List[Tuple[float, int]] = []
    for ki in range(N_KEYS_97):
        k_midi = MIDI_LO_97 + ki
        if not valid[ki, 0]:
            continue
        if k_midi >= 45 and not bool(is_pk[ki, 0]):
            continue
        if k_midi < 21:
            odd_ok = sum(1 for hi in (2, 4, 6) if valid[ki, hi] and bool(is_pk[ki, hi]) and P_tot_b[ki, hi] >= 2e-3 * frame_p_max_b)
            evn_ok = sum(1 for hi in (1, 3, 5) if valid[ki, hi] and bool(is_pk[ki, hi]) and P_tot_b[ki, hi] >= 2e-3 * frame_p_max_b)
            h12_ok = (bool(is_pk[ki, 0]) and float(snr0[ki, 0]) >= 10.0) or (valid[ki, 1] and bool(is_pk[ki, 1]) and float(snr0[ki, 1]) >= 10.0)
            if odd_ok < 2 or (odd_ok + evn_ok) < 4 or not h12_ok:
                continue
        pk_s = float(np.max(np.where(valid[ki] & (is_pk[ki] | (np.arange(N_HARM_MAX) == 0)), snr0[ki], -50.0)))
        if pk_s >= 6.5:
            cand_pool.append((pk_s, ki))
    cand_pool.sort(key=lambda x: -x[0])
    cands = [ki for _, ki in cand_pool[:28]]
    if not cands:
        return {"scores": scores, "selected": [], "res_energy_frac": 1.0}

    t = (np.arange(N, dtype=np.float64) - 0.5 * N) / float(sr)
    win = np.hanning(N).astype(np.float64)
    w_sum = max(float(np.sum(win)), 1e-30)
    w_norm = 1.0 / max(float(np.sum(win * win)), 1e-30)
    nfft = 1 << int(math.ceil(math.log2(max(8192, 2 * N))))
    df = float(sr) / float(nfft)
    nb = nfft // 2 + 1
    r = seg.copy()
    e_cur = e0
    selected: List[int] = []
    sel_set: Set[int] = set()
    b_grid = (0.0, 4e-5, 1.8e-4)
    tau_bic = max(0.015, 2.0 * math.log(max(float(N), 4.0)) / float(N) * 8.0)

    # Precomputed 6-subframe Hann slices for fast batched rfft phase coherence gamma_{k,h}
    n_sub = 6
    sub_L = max(128, min(N, N // 3))
    sub_hop = max(1, (N - sub_L) // max(n_sub - 1, 1))
    sub_starts = [m * sub_hop for m in range(n_sub) if m * sub_hop + sub_L <= N]
    sub_w = np.hanning(sub_L).astype(np.float64)
    nfft_s = 1 << int(math.ceil(math.log2(max(2048, sub_L))))
    df_s = float(sr) / float(nfft_s)
    nb_s = nfft_s // 2 + 1
    C_LL0, C_RR0, C_LR0 = ex10["C_LL"], ex10["C_RR"], ex10["C_LR"]

    r_dirty = True
    pt = np.empty(0, dtype=np.float64)
    pt_max = 0.0
    pt_floor = 0.0
    gam_spec = np.empty(0, dtype=np.float64)
    while len(selected) < max_poly and cands:
        if e_cur <= 1e-4 * e0:
            break
        if r_dirty:
            ZL = np.fft.rfft(r[:, 0] * win, n=nfft)
            ZR = np.fft.rfft(r[:, 1] * win, n=nfft)
            pt = (ZL.real * ZL.real + ZL.imag * ZL.imag + ZR.real * ZR.real + ZR.imag * ZR.imag) * (2.0 / float(nfft)) * w_norm
            pt_max = float(np.max(pt[1 : nb - 1]))
            if pt_max <= 1e-6 * e0 / float(N):
                break
            # Robust floor combining median noise floor and -36 dB dynamic range guard
            pt_floor = max(float(np.median(pt[1 : max(2, nb // 4)])) * 12.0, 2.5e-4 * pt_max)

            # Compute 6-subframe rfft once per residual update for fast gamma_{k,h} (`||z_1||_2 ||z_0||_2`, contract L123)
            if len(sub_starts) >= 3:
                bL = np.stack([r[s0 : s0 + sub_L, 0] * sub_w for s0 in sub_starts], axis=0)
                bR = np.stack([r[s0 : s0 + sub_L, 1] * sub_w for s0 in sub_starts], axis=0)
                sZL = np.fft.rfft(bL, n=nfft_s, axis=1)
                sZR = np.fft.rfft(bR, n=nfft_s, axis=1)
                cross_s = np.sum(sZL[1:] * np.conj(sZL[:-1]) + sZR[1:] * np.conj(sZR[:-1]), axis=0)
                n_prev = np.sqrt(sZL[:-1].real ** 2 + sZL[:-1].imag ** 2 + sZR[:-1].real ** 2 + sZR[:-1].imag ** 2)
                n_curr = np.sqrt(sZL[1:].real ** 2 + sZL[1:].imag ** 2 + sZR[1:].real ** 2 + sZR[1:].imag ** 2)
                den_s = np.sum(n_curr * n_prev, axis=0)
                gam_spec = np.where(den_s > 0.0, np.abs(cross_s) / np.where(den_s > 0.0, den_s, 1.0), 0.0)
            else:
                gam_spec = np.ones(nb_s, dtype=np.float64)
            r_dirty = False

        best_sc = 0.0
        best_ki = -1
        best_fk = 0.0
        best_bk = 0.0
        for ki in cands:
            k_midi = MIDI_LO_97 + ki
            if k_midi in sel_set:
                continue
            fk0 = float(f0_97[ki])
            if k_midi >= 36:
                b_c = int(np.clip(round(fk0 / df), 2, nb - 3))
                hw = max(1, int(round(0.022 * fk0 / df)))
                lo_b = max(1, b_c - hw)
                pk_b = lo_b + int(np.argmax(pt[lo_b : min(nb - 1, b_c + hw + 1)]))
                pm, pc, pp = float(pt[pk_b - 1]), float(pt[pk_b]), float(pt[pk_b + 1])
                dn = pm - 2.0 * pc + pp
                dl = max(-0.5, min(0.5, 0.5 * (pm - pp) / dn)) if dn < -1e-30 * pt_max else 0.0
                fk_ref = (float(pk_b) + dl) * df
            else:
                fk_ref = fk0
            b1 = int(np.clip(round(fk_ref / df), 1, nb - 2))
            p1_r = float(pt[b1])
            if k_midi >= 48 and p1_r < pt_floor:
                continue
            if k_midi >= 21 and snr0[ki, 0] < (7.0 if k_midi < 48 else 8.2):
                continue
            if k_midi < 21:
                odd_ok = sum(
                    1 for h in (3, 5, 7)
                    if h * fk_ref < f_nyq - 1.0 and float(pt[int(np.clip(round(h * fk_ref / df), 1, nb - 2))]) > pt_floor
                )
                if odd_ok < 2 or ((k_midi + 12) in sel_set and odd_ok < 3):
                    continue
            # Anti-subharmonic check
            if (k_midi + 12) in sel_set and p1_r < 2.0 * pt_floor:
                continue
            # Shadow check against accepted lower keys (ITD-aware)
            sh_block = False
            pk_h1 = _rank1_principal_2x2(float(C_LL0[ki, 0]), float(C_RR0[ki, 0]), complex(C_LR0[ki, 0]))
            for off, h_rat in ALL_HARM_SHADOW_OFFSETS:
                lo_k = k_midi - off
                if lo_k in sel_set:
                    lo_ki = lo_k - MIDI_LO_97
                    plo_h1 = _rank1_principal_2x2(float(C_LL0[lo_ki, 0]), float(C_RR0[lo_ki, 0]), complex(C_LR0[lo_ki, 0]))
                    ds = _stokes_dist_itd(plo_h1[0], plo_h1[1], plo_h1[2], pk_h1[0], pk_h1[1], pk_h1[2], h_rat)
                    d_ild = 0.5 * abs((plo_h1[0] - plo_h1[1]) - (pk_h1[0] - pk_h1[1]))
                    if (ds < 0.22 or (h_rat >= 5 and d_ild < 0.14)) and p1_r < 0.15 * pt_max:
                        sh_block = True
                        break
            if not sh_block:
                p_ki_o = float(C_LL0[ki, 0] + C_RR0[ki, 0])
                for off, h_rat in HIGH_HARM_SHADOW_OFFSETS:
                    lo_k = k_midi - off
                    if lo_k in sel_set:
                        lo_ki = lo_k - MIDI_LO_97
                        p_lo_o = float(C_LL0[lo_ki, 0] + C_RR0[lo_ki, 0])
                        plo_h1 = _rank1_principal_2x2(float(C_LL0[lo_ki, 0]), float(C_RR0[lo_ki, 0]), complex(C_LR0[lo_ki, 0]))
                        d_ild = 0.5 * abs((plo_h1[0] - plo_h1[1]) - (pk_h1[0] - pk_h1[1]))
                        ds = _stokes_dist_itd(plo_h1[0], plo_h1[1], plo_h1[2], pk_h1[0], pk_h1[1], pk_h1[2], h_rat)
                        if (d_ild < 0.14 or ds < 0.22) and p_ki_o < 0.10 * p_lo_o:
                            sh_block = True
                            break
            if sh_block:
                continue

            for bk in (b_grid if k_midi <= 84 else (0.0,)):
                sc_e = 0.0
                coh_ok = 0
                for h in range(1, N_HARM_MAX + 1):
                    fh = float(h) * fk_ref * math.sqrt(1.0 + bk * float(h * h))
                    if fh >= f_nyq - 1.0:
                        break
                    if k_midi < 21 and h == 1:
                        continue
                    bh = int(np.clip(round(fh / df), 1, nb - 2))
                    ph = float(pt[bh])
                    if ph <= pt_floor:
                        continue
                    bs = int(np.clip(round(fh / df_s), 1, nb_s - 2))
                    gam = float(gam_spec[bs])
                    if gam >= 0.45:
                        sc_e += ph * gam / math.sqrt(float(h))
                        coh_ok += 1
                if k_midi < 84 and coh_ok < 2 and p1_r < 0.15 * pt_max:
                    continue
                if sc_e > best_sc:
                    best_sc = sc_e
                    best_ki = ki
                    best_fk = fk_ref
                    best_bk = bk

        if best_ki < 0:
            break

        # Exact rank-1 stereo-coupled Hann-weighted subtraction r <- r - x_hat_k* (preserves cross-panned upper octave!)
        k_win = MIDI_LO_97 + best_ki
        e_before = e_cur
        # Estimate unit-norm complex steering vector from k_win's h=1 (or h=3 for k < 21)
        h_ref = 3 if k_win < 21 else 1
        fh_ref = float(h_ref) * best_fk * math.sqrt(1.0 + best_bk * float(h_ref * h_ref))
        if fh_ref < f_nyq - 1.0:
            osc_ref = np.exp((2j * math.pi * fh_ref) * t)
            aL0 = complex(np.dot(r[:, 0] * win, np.conj(osc_ref))) / w_sum
            aR0 = complex(np.dot(r[:, 1] * win, np.conj(osc_ref))) / w_sum
            an = math.sqrt(aL0.real * aL0.real + aL0.imag * aL0.imag + aR0.real * aR0.real + aR0.imag * aR0.imag)
            if an > 0.0:
                aL0 /= an
                aR0 /= an
                phi_lr = math.atan2((aL0 * aR0.conjugate()).imag, (aL0 * aR0.conjugate()).real)
                mL0, mR0 = abs(aL0), abs(aR0)
            else:
                mL0 = mR0 = math.sqrt(0.5)
                phi_lr = 0.0
        else:
            mL0 = mR0 = math.sqrt(0.5)
            phi_lr = 0.0

        r_try = r.copy()
        for h in range(1, N_HARM_MAX + 1):
            fh = float(h) * best_fk * math.sqrt(1.0 + best_bk * float(h * h))
            if fh >= f_nyq - 1.0:
                break
            if k_win < 21 and h == 1:
                continue
            osc = np.exp((2j * math.pi * fh) * t)
            cL = complex(np.dot(r_try[:, 0] * win, np.conj(osc))) / w_sum
            cR = complex(np.dot(r_try[:, 1] * win, np.conj(osc))) / w_sum
            # Project onto k_win's rank-1 steering vector (raw or ITD-extrapolated) so differently-panned h=2 survives
            # Symmetric unit-norm steering vectors (zero L <-> R bias!)
            ph_half = 0.5 * phi_lr * (float(h) / float(h_ref))
            uL_a = mL0 * complex(math.cos(0.5 * phi_lr), math.sin(0.5 * phi_lr))
            uR_a = mR0 * complex(math.cos(0.5 * phi_lr), -math.sin(0.5 * phi_lr))
            uL_b = mL0 * complex(math.cos(ph_half), math.sin(ph_half))
            uR_b = mR0 * complex(math.cos(ph_half), -math.sin(ph_half))
            s_a = cL * uL_a.conjugate() + cR * uR_a.conjugate()
            s_b = cL * uL_b.conjugate() + cR * uR_b.conjugate()
            if abs(s_b) > abs(s_a):
                pL, pR = s_b * uL_b, s_b * uR_b
            else:
                pL, pR = s_a * uL_a, s_a * uR_a
            subL = 2.0 * np.real(pL * osc)
            subR = 2.0 * np.real(pR * osc)
            candL = r_try[:, 0] - subL
            candR = r_try[:, 1] - subR
            if float(np.sum(candL * candL + candR * candR)) < float(np.sum(r_try[:, 0] * r_try[:, 0] + r_try[:, 1] * r_try[:, 1])):
                r_try[:, 0] = candL
                r_try[:, 1] = candR
        e_after = float(np.sum(r_try[:, 0] * r_try[:, 0] + r_try[:, 1] * r_try[:, 1]))
        real_gain = (e_before - e_after) / max(e_before, 1e-300)
        abs_gain = (e_before - e_after) / max(e0, 1e-300)
        if real_gain < tau_bic or abs_gain < 8e-4:
            cands = [x for x in cands if x != best_ki]
            if not cands:
                break
            continue
        r = r_try
        e_cur = e_after
        r_dirty = True
        selected.append(k_win)
        sel_set.add(k_win)
        scores[best_ki] = float(math.log1p(real_gain / max(tau_bic, 1e-6)))

    return {"scores": scores, "selected": selected, "res_energy_frac": float(e_cur / max(e0, 1e-300))}


# ---------------------------------------------------------------------------
# Arm 5: `S1-C` (`IS-MNMF-SC` — Rank-1-Safe `2x2` Hermitian MM, Homogeneous `c^2`)
# ---------------------------------------------------------------------------
def solve_s1_c(
    ex10: Dict[str, Any],
    geom: CombGeometry,
    fe: Any,
    n_iters: int = 25,
    max_poly: int = 12,
    canonicalize_lr: bool = True,
) -> Dict[str, Any]:
    """`S1-C`: `IS-MNMF-SC` on pooled `M=5` `2x2` SCMs, exact `c^0` (`E86-G5`), `L <-> R`, MDL `|S|<=12`."""
    scores = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    p_ref = float(ex10["p_ref"])
    valid = ex10["valid"]
    P_tot = ex10["P_tot"]
    frame_p_max = float(np.max(P_tot[valid])) if (p_ref > 0.0 and np.any(valid)) else 0.0
    if p_ref <= 0.0 or frame_p_max <= 1e-6 * p_ref:
        return {"scores": scores, "selected": [], "unison_diag": {}, "nll_final": 0.0}

    snr0 = ex10["snr_sp_db"]
    is_pk = ex10["is_pk"]
    C_LL, C_RR, C_LR = ex10["C_LL"], ex10["C_RR"], ex10["C_LR"]
    f_nyq = float(ex10["f_nyq"])
    f0_97 = ex10["f0_97"]
    M_fr = max(1, int(ex10["n_frames"]))

    # Coarse-to-fine candidate key shortlist (<= 24 keys)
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
                cand_l.append((sn1, ki))
        else:
            if not pk1 and k_midi >= 45:
                continue
            if sn1 >= 6.0 and P_tot[ki, 0] >= 1e-4 * frame_p_max:
                if _is_hann_sidelobe_ghost(ki, P_tot, is_pk, valid, f0_97, geom.L_kh):
                    continue
                # Reject pure subharmonic shadows (relax when k < 48 has clean >= 12 dB h=1 for quiet bass)
                p_h24 = float(np.max(P_tot[ki, 1:4])) if np.any(valid[ki, 1:4]) else 0.0
                mh1_c = 0.003 if (k_midi < 48 and sn1 >= 12.0) else (0.015 if k_midi < 36 else 0.04)
                if p_h24 > 0.0 and P_tot[ki, 0] < mh1_c * p_h24:
                    continue
                cand_l.append((sn1 + (2.0 if pk1 else 0.0), ki))
    cand_l.sort(key=lambda x: -x[0])
    cands = [ki for _, ki in cand_l[:24]]
    K = len(cands)
    if K == 0:
        return {"scores": scores, "selected": [], "unison_diag": {}, "nll_final": 0.0}

    # Build deduplicated frequency node set via sorted greedy merge within 0.0035 log-freq (~6 ct)
    # so 2-ct `(h=3, k+19)` pairs never split across a rounding boundary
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
    # Normalize working SCMs by homogeneous c^2 `mean_tr` (exact c^0 for arbitrary c > 0, not just powers of 2)
    X00 = X00 / mean_tr
    X11 = X11 / mean_tr
    X01 = X01 / mean_tr
    tr_X = X00 + X11
    # Canonicalize L <-> R orientation for bit-exact equivariance across 25 Riccati MM steps
    # (algebraic symmetry independently verified in --selftest with canonicalize_lr=False)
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

    # Fixed harmonic-comb dictionary A (K, F) normalized so sum_f A[k, f] = 1.0
    A = np.zeros((K, F), dtype=np.float64)
    for ci, ki in enumerate(cands):
        for hi in range(N_HARM_MAX):
            if not valid[ki, hi]:
                continue
            if (MIDI_LO_97 + ki) < 21 and hi == 0:
                continue
            fh = float(f0_97[ki]) * float(hi + 1)
            kp = _hann_kernel_sq(1.0, np.abs(f_nodes - fh) * L_nodes)
            A[ci] += float(geom.h_env[hi]) * kp
        sa = float(np.sum(A[ci]))
        if sa > 0.0:
            A[ci] /= sa

    # Strictly homogeneous c^2 initialization (`E86-G5`!; in normalized units mean_tr_work = 1.0)
    # Anchor per-node isotropic floor `sigma0^2(f)` on local background `0.5 * (B_LL + B_RR)` (prevents white-noise/reverb FPs)
    B_LL0, B_RR0 = ex10["B_LL"], ex10["B_RR"]
    b_node = np.array([0.5 * float(B_LL0[ki, hi] + B_RR0[ki, hi]) for ki, hi, _ in nodes], dtype=np.float64) / mean_tr
    sigma0_floor = ETA_FLOOR * mean_tr_work
    sigma0 = np.maximum(sigma0_floor, b_node)
    v = np.maximum(np.matmul(A, tr_X) / np.maximum(np.sum(A, axis=0).mean(), 1e-12), 1e-6 * mean_tr_work)
    v_sum = float(np.sum(v))
    if v_sum > 0.0:
        v *= (mean_tr_work * float(F)) / v_sum

    # Smooth shared 2-param spectral tilt g(f) pinned to mean(g) = 1.0 (exact c^0)
    lf = np.log(np.maximum(f_nodes, 1.0))
    lf_sd = max(float(np.std(lf)), 1e-6)
    u_f = (lf - float(np.mean(lf))) / lf_sd
    u2_f = u_f * u_f - float(np.mean(u_f * u_f))
    g_f = np.ones(F, dtype=np.float64)

    # Spatial covariance R_k (tr=1, lambda_min >= 1e-6)
    R00 = np.empty(K, dtype=np.float64)
    R11 = np.empty(K, dtype=np.float64)
    R01 = np.empty(K, dtype=np.complex128)
    for ci, ki in enumerate(cands):
        if lr_flipped:
            p00, p11, p01, _ = _estimate_key_projector(C_RR, C_LL, np.conj(C_LR), is_pk, valid, snr0, ki, p_ref)
        else:
            p00, p11, p01, _ = _estimate_key_projector(C_LL, C_RR, C_LR, is_pk, valid, snr0, ki, p_ref)
        R00[ci], R11[ci], R01[ci], _ = _normalize_r_2x2(0.85 * p00 + 0.075, 0.85 * p11 + 0.075, 0.85 * p01, 1e-6)

    def _model_xhat(v_vec: np.ndarray, g_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Ag = A * g_vec[None, :]
        h00 = np.matmul(v_vec * R00, Ag) + sigma0
        h11 = np.matmul(v_vec * R11, Ag) + sigma0
        h01 = np.matmul(v_vec * R01, Ag)
        return h00, h11, h01

    def _nll(h00: np.ndarray, h11: np.ndarray, h01: np.ndarray) -> float:
        det = np.maximum(h00 * h11 - (h01.real * h01.real + h01.imag * h01.imag), 1e-24 * sigma0 * sigma0)
        tr_ix = (h11 * X00 + h00 * X11 - 2.0 * (h01.real * X01.real + h01.imag * X01.imag)) / det
        return float(np.sum(tr_ix + np.log(det)))

    # MM iterations (<= 25)
    for it in range(n_iters):
        Ag = A * g_f[None, :]
        h00, h11, h01 = _model_xhat(v, g_f)
        det = np.maximum(h00 * h11 - (h01.real * h01.real + h01.imag * h01.imag), 1e-24 * sigma0 * sigma0)
        i00 = h11 / det
        i11 = h00 / det
        i01 = -h01 / det
        # Y = X_hat^{-1} X X_hat^{-1} (vectorized exact 2x2 Hermitian triple)
        ix00 = i00 * X00 + i01 * np.conj(X01)
        ix01 = i00 * X01 + i01 * X11
        ix10 = np.conj(i01) * X00 + i11 * np.conj(X01)
        ix11 = np.conj(i01) * X01 + i11 * X11
        y00 = np.maximum((ix00 * i00 + ix01 * np.conj(i01)).real, 0.0)
        y11 = np.maximum((ix10 * i01 + ix11 * i11).real, 0.0)
        y01 = ix00 * i01 + ix01 * i11

        # Update v_k (exact IS-MNMF multiplicative rule)
        num_f = np.matmul(R00[:, None], y00[None, :]) + np.matmul(R11[:, None], y11[None, :]) + 2.0 * (
            np.matmul(R01.real[:, None], y01.real[None, :]) + np.matmul(R01.imag[:, None], y01.imag[None, :])
        )
        den_f = np.matmul(R00[:, None], i00[None, :]) + np.matmul(R11[:, None], i11[None, :]) + 2.0 * (
            np.matmul(R01.real[:, None], i01.real[None, :]) + np.matmul(R01.imag[:, None], i01.imag[None, :])
        )
        num_v = np.maximum(np.sum(Ag * num_f, axis=1), 0.0)
        den_v = np.maximum(np.sum(Ag * den_f, axis=1), 1e-300)
        v = np.maximum(v * np.sqrt(num_v / den_v), 1e-12 * mean_tr_work)

        # Update R_k via exact 2x2 algebraic Riccati MM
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
                qs00, qs11, qs01, qi00, qi11, qi01 = _inv_sqrt_2x2_herm(float(Q00[ci]) + q_reg, float(Q11[ci]) + q_reg, complex(Q01[ci]))
                rs00, rs11, rs01 = _mul_2x2_herm_triple(float(R00[ci]), float(R11[ci]), complex(R01[ci]), float(S00[ci]), float(S11[ci]), complex(S01[ci]))
                in00, in11, in01 = _mul_2x2_herm_triple(qs00, qs11, qs01, rs00, rs11, rs01)
                sq00, sq11, sq01, _, _, _ = _inv_sqrt_2x2_herm(in00, in11, in01)
                nr00, nr11, nr01 = _mul_2x2_herm_triple(qi00, qi11, qi01, sq00, sq11, sq01)
                nr_tr = max(float(nr00 + nr11), 0.0)
                R00[ci], R11[ci], R01[ci], _ = _normalize_r_2x2(nr00, nr11, nr01, 1e-6)
                if nr_tr > 0.0 and math.isfinite(nr_tr):
                    v[ci] = max(v[ci] * nr_tr, 1e-12 * mean_tr_work)

        # Update smooth 2-param g(f) every 5 iters (pinned to mean(g) = 1.0, absorbing scale into v)
        if it in (4, 9, 14, 19) and F >= 6:
            h00_t, h11_t, _ = _model_xhat(v, g_f)
            lr = np.clip(np.log((tr_X + sigma0_floor) / np.maximum(h00_t + h11_t, sigma0_floor)), -2.0, 2.0)
            c1 = float(np.dot(lr, u_f)) / max(float(np.dot(u_f, u_f)), 1e-6)
            c2 = float(np.dot(lr, u2_f)) / max(float(np.dot(u2_f, u2_f)), 1e-6)
            c1 = max(-0.8, min(0.8, c1))
            c2 = max(-0.5, min(0.5, c2))
            g_new = g_f * np.exp(0.5 * (c1 * u_f + c2 * u2_f))
            g_new = np.clip(g_new, 0.15, 6.0)
            g_mean = max(float(np.mean(g_new)), 1e-12)
            g_f = g_new / g_mean
            v = np.maximum(v * g_mean, 1e-12 * mean_tr_work)

    # Scale-invariant MDL active-set selection (`|S| <= 12`, effective independent frames `M_eff <= M_fr`)
    h00_f, h11_f, h01_f = _model_xhat(v, g_f)
    nll_full = _nll(h00_f, h11_f, h01_f)
    t_span_c = float(ex10.get("t_span", 0.0))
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
    sel_set: Set[int] = set()
    sel_ci: Dict[int, int] = {}
    unison_diag: Dict[str, Any] = {}
    for dnll, ci, ki in deltas:
        if len(selected) >= max_poly:
            break
        k_midi = MIDI_LO_97 + ki
        # Anti-shadow check against stronger accepted lower note with identical spatial covariance (h=2..9)
        blocked = False
        for off, h_rat in ALL_HARM_SHADOW_OFFSETS:
            lo_k = k_midi - off
            if lo_k in sel_ci:
                lci = sel_ci[lo_k]
                ds = _stokes_dist_itd(float(R00[lci]), float(R11[lci]), complex(R01[lci]), float(R00[ci]), float(R11[ci]), complex(R01[ci]), h_rat)
                lo_ki = lo_k - MIDI_LO_97
                roe_lo, _, _ = fe.compute_r_oe_from_powers(P_tot[lo_ki], valid[lo_ki], float(f0_97[lo_ki]), f_nyq, p_ref)
                roe_v = float(roe_lo) if roe_lo is not None else 0.0
                if ds < 0.16 and not (off == 12 and roe_v > 0.65 and dnll > 2.2 * pen_mdl):
                    blocked = True
                    break
        if not blocked:
            for off, h_rat in HIGH_HARM_SHADOW_OFFSETS:
                lo_k = k_midi - off
                if lo_k in sel_ci:
                    lci = sel_ci[lo_k]
                    lo_ki = lo_k - MIDI_LO_97
                    d_ild = 0.5 * abs((float(R00[lci]) - float(R11[lci])) - (float(R00[ci]) - float(R11[ci])))
                    ds = _stokes_dist_itd(float(R00[lci]), float(R11[lci]), complex(R01[lci]), float(R00[ci]), float(R11[ci]), complex(R01[ci]), h_rat)
                    if (d_ild < 0.14 or ds < 0.22) and float(P_tot[ki, 0]) < 0.10 * float(P_tot[lo_ki, 0]):
                        blocked = True
                        break
        if blocked:
            continue
        selected.append(k_midi)
        sel_set.add(k_midi)
        sel_ci[k_midi] = ci
        scores[ki] = float(math.log1p(max(0.0, (dnll - pen_mdl) / max(pen_mdl, 1.0))) + 0.05)
        _, _, _, rho2_k = _normalize_r_2x2(float(R00[ci]), float(R11[ci]), complex(R01[ci]), 1e-6)
        unison_diag[str(k_midi)] = {"rho2_Rk": round(float(rho2_k), 4), "rank_Rk": 2 if rho2_k > 0.18 else 1}

    return {"scores": scores, "selected": selected, "unison_diag": unison_diag, "nll_final": float(nll_full)}


# ---------------------------------------------------------------------------
# Arm 6 & 7: `S1-D` / `S1-D19` (`VR-Tensor` 4-state Viterbi DP)
# ---------------------------------------------------------------------------
def solve_s1_d(
    ex10: Dict[str, Any],
    fe: Any,
    enable_p19: bool = False,
) -> Dict[str, Any]:
    """`S1-D` (`enable_p19=False`) / `S1-D19` (`True`): exact 1D Viterbi DP on `(k, k+12)` (+ `(k, k+19)`)."""
    scores = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    p_ref = float(ex10["p_ref"])
    valid = ex10["valid"]
    P_tot = ex10["P_tot"]
    frame_p_max = float(np.max(P_tot[valid])) if (p_ref > 0.0 and np.any(valid)) else 0.0
    if p_ref <= 0.0 or frame_p_max <= 1e-6 * p_ref:
        return {"scores": scores, "selected": [], "alternatives": {}}

    snr = ex10["snr_sp_db"]
    is_pk = ex10["is_pk"]
    rho2 = ex10["rho2"]
    C_LL, C_RR, C_LR = ex10["C_LL"], ex10["C_RR"], ex10["C_LR"]
    P_early, P_late = ex10["P_early"], ex10["P_late"]
    f0_97 = ex10["f0_97"]
    f_nyq = float(ex10["f_nyq"])
    eps_p = 1e-12 * p_ref

    # Estimate unary log-evidence u[ki] from fundamental + odd harmonics only (exact c^0, L <-> R)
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
                u[ki] = math.log1p(math.pow(10.0, min(sn1, 25.0) / 10.0) - 1.0) - tau_u - 0.5
            continue
        if not pk1 and k_midi >= 45:
            continue
        if dr1 < 1.2e-4 or sn1 < (6.0 if k_midi < 48 else 6.2):
            continue
        if _is_hann_sidelobe_ghost(ki, P_tot, is_pk, valid, f0_97, ex10["L_kh"]):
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
        if k_midi < 84 and n_hit < 2 and sn1 < 13.5:
            continue
        u[ki] = odd_ev - tau_u

    # Precompute pairwise (k, k+12) octave & (k, k+19) twelfth excess witnesses
    def _pair_witness(ki_lo: int, h_match_idx: int) -> Tuple[float, float, float]:
        # h_match_idx = 1 for h=2 (octave +12), 2 for h=3 (twelfth +19)
        if not valid[ki_lo, h_match_idx]:
            return 0.0, 0.0, 0.0
        p0 = _rank1_principal_2x2(float(C_LL[ki_lo, 0]), float(C_RR[ki_lo, 0]), complex(C_LR[ki_lo, 0]))
        pm = _rank1_principal_2x2(float(C_LL[ki_lo, h_match_idx]), float(C_RR[ki_lo, h_match_idx]), complex(C_LR[ki_lo, h_match_idx]))
        ds = _stokes_dist_itd(p0[0], p0[1], p0[2], pm[0], pm[1], pm[2], h_match_idx + 1)
        # DRR-gated rho2 excess over k_lo's own h=1 baseline
        drho = max(0.0, float(rho2[ki_lo, h_match_idx]) - max(float(rho2[ki_lo, 0]), 0.08))
        # Relative rise delta_rise
        r_m = math.log((float(P_late[ki_lo, h_match_idx]) + eps_p) / (float(P_early[ki_lo, h_match_idx]) + eps_p))
        r_0 = math.log((float(P_late[ki_lo, 0]) + eps_p) / (float(P_early[ki_lo, 0]) + eps_p))
        drise = max(-0.5, min(1.5, r_m - r_0))
        return ds, drho, drise

    # Exact 1D Viterbi DP on each of the 12 pitch-class octave chains
    def _run_pc_chains(u_eff: np.ndarray) -> Tuple[Dict[int, List[int]], Dict[str, List[Dict[str, Any]]]]:
        active_by_pc: Dict[int, List[int]] = {}
        alts: Dict[str, List[Dict[str, Any]]] = {}
        for pc in range(12):
            chain = [ki for ki in range(N_KEYS_97) if (MIDI_LO_97 + ki) % 12 == pc]
            R = len(chain)
            # Keep top-2 partial paths per state b in {0, 1} for ambiguity-preserving alternatives
            dp: List[List[Tuple[float, Tuple[int, ...]]]] = [[(0.0, (0,))], [(float(u_eff[chain[0]]), (1,))]]
            for r_i in range(1, R):
                ki_lo = chain[r_i - 1]
                ki_hi = chain[r_i]
                roe_v, _, _ = fe.compute_r_oe_from_powers(P_tot[ki_lo], valid[ki_lo], float(f0_97[ki_lo]), f_nyq, p_ref)
                roe = float(roe_v) if roe_v is not None else 0.0
                ds, drho, drise = _pair_witness(ki_lo, 1)
                # 4-state pairwise interaction psi(b_lo, b_hi)
                # (1, 1) requires strong spatial/rho2/r_oe witness to beat solo-overtone penalty
                w11 = 1.6 * max(0.0, roe - 0.10) + 6.0 * ds + 4.8 * drho + 0.6 * max(0.0, drise - 0.25) - max(4.2, 0.75 * max(float(u_eff[ki_hi]), 0.0) + 1.0)
                if ds < 0.14 and drho < 0.08 and roe < 0.35:
                    w11 = min(w11, -max(5.5, 1.15 * max(float(u_eff[ki_hi]), 0.0) + 1.5))
                # (0, 1) pays nothing extra; (1, 0) slightly discouraged if h2+h4 are overwhelmingly stronger
                psi = {
                    (0, 0): 0.0,
                    (1, 0): -0.4 * max(0.0, roe - 0.8),
                    (0, 1): 0.0,
                    (1, 1): w11,
                }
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
                # Emit top-2 surviving alternatives for this pitch class (Principle 8)
                top2 = all_p[:2]
                alts[f"pc_{pc:02d}"] = [
                    {"pitches": [MIDI_LO_97 + chain[i] for i, b in enumerate(pt) if b == 1], "log_ev": round(float(sc), 4)}
                    for sc, pt in top2
                ]
        return active_by_pc, alts

    # Pass 1: suppress bare +19 twelfth overtones of stronger lower pitch classes (unless S1-D19 enables joint state)
    act_raw, alts_out = _run_pc_chains(u)
    sel_raw = {k for ks in act_raw.values() for k in ks}

    # Filter out bare upper-harmonic shadows from `sel_raw` before applying D19 positive twelfth boost
    sel_clean: Set[int] = set(sel_raw)
    for kh in sorted(sel_raw):
        kih = kh - MIDI_LO_97
        for off_s, hr_s in ALL_HARM_SHADOW_OFFSETS:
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
            ph_s = _rank1_principal_2x2(float(C_LL[kih, 0]), float(C_RR[kih, 0]), complex(C_LR[kih, 0]))
            for off_s, hr_s in HIGH_HARM_SHADOW_OFFSETS:
                kl = kh - off_s
                if kl in sel_raw and kl >= MIDI_LO_97:
                    kil = kl - MIDI_LO_97
                    if u[kil] > u[kih] - 1.5 and valid[kil, 0] and float(P_tot[kih, 0]) < 0.10 * float(P_tot[kil, 0]):
                        pl_s = _rank1_principal_2x2(float(C_LL[kil, 0]), float(C_RR[kil, 0]), complex(C_LR[kil, 0]))
                        d_ild_s = 0.5 * abs((pl_s[0] - pl_s[1]) - (ph_s[0] - ph_s[1]))
                        ds_s = _stokes_dist_itd(pl_s[0], pl_s[1], pl_s[2], ph_s[0], ph_s[1], ph_s[2], hr_s)
                        dr_s = max(0.0, float(rho2[kih, 0]) - max(float(rho2[kil, 0]), 0.08))
                        if (d_ild_s < 0.14 or ds_s < 0.24) and dr_s < 0.14:
                            sel_clean.discard(kh)
                            break

    # Cross-pitch-class +19 twelfth / +24 two-octave / +28..+38 overtone suppression vs S1-D19 joint state
    u_adj = u.copy()
    for ki_hi in range(N_KEYS_97):
        k_hi = MIDI_LO_97 + ki_hi
        if u[ki_hi] <= 0.0:
            continue
        for off, h_rat in ALL_HARM_SHADOW_OFFSETS:
            if off == 12:
                continue
            hm_idx = h_rat - 1
            k_lo = k_hi - off
            if k_lo not in sel_clean or k_lo < MIDI_LO_97:
                continue
            ki_lo = k_lo - MIDI_LO_97
            if u[ki_lo] <= u[ki_hi] - 1.5:
                continue
            if hm_idx >= N_HARM_MAX or not valid[ki_lo, hm_idx]:
                continue
            ds, drho, drise = _pair_witness(ki_lo, hm_idx)
            p0 = _rank1_principal_2x2(float(C_LL[ki_lo, 0]), float(C_RR[ki_lo, 0]), complex(C_LR[ki_lo, 0]))
            pm = _rank1_principal_2x2(float(C_LL[ki_lo, hm_idx]), float(C_RR[ki_lo, hm_idx]), complex(C_LR[ki_lo, hm_idx]))
            d_ild = 0.5 * abs((p0[0] - p0[1]) - (pm[0] - pm[1]))
            base_pen = max(8.5, 1.35 * max(float(u[ki_hi]), 0.0) + 2.0)
            if off == 19 and enable_p19:
                if valid[ki_lo, 0] and valid[ki_lo, 2] and valid[ki_lo, 4]:
                    p1 = max(float(P_tot[ki_lo, 0]), 0.0)
                    p3 = max(float(P_tot[ki_lo, 2]), 0.0)
                    p5 = max(float(P_tot[ki_lo, 4]), 0.0)
                    r19 = math.log((p3 + eps_p) / (math.sqrt(p1 * p5) + eps_p))
                else:
                    r19 = 0.0
                w19 = 2.0 * max(0.0, r19 - 0.15) + 6.5 * ds + 5.0 * drho + 0.6 * max(0.0, drise - 0.25) - max(5.6, 0.95 * max(float(u[ki_hi]), 0.0) + 1.2)
                if ds < 0.14 and drho < 0.08 and r19 < 0.25:
                    w19 = min(w19, -base_pen)
                u_adj[ki_hi] += w19
            else:
                if (ds < 0.24 or (hm_idx >= 4 and d_ild < 0.14)) and drho < 0.14:
                    u_adj[ki_hi] -= base_pen
        if valid[ki_hi, 0]:
            p_hi = _rank1_principal_2x2(float(C_LL[ki_hi, 0]), float(C_RR[ki_hi, 0]), complex(C_LR[ki_hi, 0]))
            base_pen_h = max(8.5, 1.35 * max(float(u[ki_hi]), 0.0) + 2.0)
            for off, h_rat in HIGH_HARM_SHADOW_OFFSETS:
                k_lo = k_hi - off
                if k_lo not in sel_clean or k_lo < MIDI_LO_97:
                    continue
                ki_lo = k_lo - MIDI_LO_97
                if u[ki_lo] <= u[ki_hi] - 1.5 or not valid[ki_lo, 0]:
                    continue
                if float(P_tot[ki_hi, 0]) >= 0.10 * float(P_tot[ki_lo, 0]):
                    continue
                p_lo = _rank1_principal_2x2(float(C_LL[ki_lo, 0]), float(C_RR[ki_lo, 0]), complex(C_LR[ki_lo, 0]))
                d_ild = 0.5 * abs((p_lo[0] - p_lo[1]) - (p_hi[0] - p_hi[1]))
                ds = _stokes_dist_itd(p_lo[0], p_lo[1], p_lo[2], p_hi[0], p_hi[1], p_hi[2], h_rat)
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
# Arms 8-14: Constrained `(R4)` Single-Factor Arms on Fixed `S1-A` Backbone
# ---------------------------------------------------------------------------
def solve_r4_suite(
    base_res: Dict[str, Any],
    wav: np.ndarray,
    sr: int,
    tc: float,
    t_nxt: float,
    dur_total: float,
    centers: np.ndarray,
    ex10: Dict[str, Any],
    erb_bank: Any,
    rec_cache: Optional[Dict[str, Any]],
    wcache: Any,
    fe: Any,
    ex_base: Optional[Dict[str, Any]] = None,
    rec_tc: Optional[float] = None,
) -> Dict[str, Any]:
    """Run all `7` `S1-R4-*` single-factor arms on the fixed `base_res` backbone."""
    base_scores = base_res["scores"].copy()
    sel = list(base_res["selected"])
    sel_set = set(sel)
    proj_map = base_res.get("proj", {})
    cand_res = base_res.get("cand_res", [])
    p_ref = float(ex10["p_ref"])
    f0_97 = ex10["f0_97"]
    f_pk_h1 = ex10["f_pk_h1"]
    frame_p_max = float(base_res.get("frame_p_max", 0.0))

    sc_B = base_scores.copy()
    sc_I = base_scores.copy()
    sc_C = base_scores.copy()
    sc_F = base_scores.copy()
    sc_E = base_scores.copy()
    sc_FE = base_scores.copy()
    # S1-R4-G measured_only MUST equal base backbone `0` diff!
    sc_G_meas = base_scores.copy()
    g_inferred: List[Dict[str, Any]] = []
    abstained_F: List[Dict[str, Any]] = []
    abstained_E: List[Dict[str, Any]] = []
    abstained_FE: List[Dict[str, Any]] = []

    if p_ref <= 0.0 or frame_p_max <= 1e-6 * p_ref:
        return {
            "S1-R4-B": sc_B, "S1-R4-I": sc_I, "S1-R4-C": sc_C,
            "S1-R4-F": sc_F, "S1-R4-E": sc_E, "S1-R4-FE": sc_FE,
            "S1-R4-G_meas": sc_G_meas, "S1-R4-G_inferred": g_inferred,
            "abstained": {"F": abstained_F, "E": abstained_E, "FE": abstained_FE},
        }

    # --- 1. Residual-presence single-clause arms: B, I, C ---
    if cand_res:
        seg = _slice_cluster_segment(wav, sr, tc, t_nxt, dur_total, max_len_s=0.36)
        t0_seg = max(0.0, min(tc + 0.015, dur_total - 0.02))
        x_hat_seg, r_seg = _subtract_keys_waveform(seg, sr, sel, f0_97, f_pk_h1)
        dur_seg = float(len(r_seg)) / float(sr)
        # Compute ERB SCM once for I (signal = r_seg, mask = x_hat_seg — never raw self-energy!)
        c_seg = np.clip(centers - int(round(t0_seg * sr)), 0, max(0, len(r_seg) - 1))
        sig_LL, sig_RR, sig_LR = erb_bank.extract_erb_scm(r_seg, c_seg, p_ref)
        msk_LL, msk_RR, msk_LR = erb_bank.extract_erb_scm(x_hat_seg, c_seg, p_ref)
        for sn1, k_midi, _rem_f in cand_res[:6]:
            ki = k_midi - MIDI_LO_97
            fk = float(f0_97[ki])
            # B_frft_ridge on residual waveform (dechirped peak-to-flank contrast in dB, auto-centered)
            b_d = fe.compute_b_frft_ridge(r_seg, sr, fk, 0.0, wcache)
            if float(b_d["ridge_db"]) >= 12.0 and sn1 >= 5.5:
                sc_B[ki] = float(0.05 + 0.05 * float(b_d["ridge_db"]))
            # I_erb_smr on residual waveform vs accepted-note masker (stricter when masker `sel` is empty)
            b_idx = int(erb_bank.key_erb[ki])
            smr_bin, _, _, sr_db = erb_bank.smr_for_band(sig_LL, sig_RR, sig_LR, msk_LL, msk_RR, msk_LR, b_idx, p_ref)
            if len(sel) == 0:
                i_ok = False
            else:
                i_ok = ((smr_bin >= 12.0 or sr_db >= 14.0) and sn1 >= 5.5)
            if i_ok:
                sc_I[ki] = float(0.05 + 0.1 * max(smr_bin, sr_db))
            # C_gd_scat on residual waveform (cross-freq GD coherence + Hann-windowed Morlet; requires >= 16 frames)
            c_d = fe.compute_c_gd_scat(r_seg, sr, fk, 0.0, dur_seg, wcache)
            if int(c_d["n_frames_valid"]) >= 16 and float(c_d["gd_coh"]) >= 0.88 and float(c_d["scat_sum"]) <= 0.45 and sn1 >= 5.5:
                sc_C[ki] = float(0.05 + 0.5 * float(c_d["gd_coh"]))

    # --- 2. Default veto/abstain on `k* + {12, 19, 24}`: F, E, FE ---
    hr_map = {12: 2, 19: 3, 24: 4}
    shadow_pairs: List[Tuple[int, int, int, float]] = []
    for k_hi in sel:
        for off in SHADOW_OFFSETS:
            k_lo = k_hi - off
            if k_lo in sel_set and k_lo >= MIDI_LO_97:
                if k_hi in proj_map and k_lo in proj_map:
                    ds = _stokes_dist_itd(*proj_map[k_lo][:3], *proj_map[k_hi][:3], hr_map[off])
                else:
                    ds = 0.0
                shadow_pairs.append((k_hi, k_lo, off, ds))

    f_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
    span_f = min(0.60, max(0.0, float(t_nxt) - float(tc) - 0.01))
    span_e = min(0.36, max(0.0, float(t_nxt) - float(tc) - 0.01))
    seen_abs_F: Set[int] = set()
    seen_abs_E: Set[int] = set()
    seen_abs_FE: Set[int] = set()
    for k_hi, k_lo, off, ds in shadow_pairs:
        # Strongly spatially separated independent source passes directly
        if ds >= 0.35:
            continue
        f_lo = float(f0_97[k_lo - MIDI_LO_97])
        f_hi = float(f0_97[k_hi - MIDI_LO_97])
        ck = (k_lo, off)
        if ck not in f_cache:
            if off == 12:
                f_cache[ck] = fe.compute_f_bicoh_hpl(wav, sr, f_lo, [tc], dur_total, wcache, max_span_s=span_f, harm_ratio=2, strict_bounds=True)
            elif off == 19:
                f_cache[ck] = fe.compute_f_bicoh_hpl(wav, sr, f_lo, [tc], dur_total, wcache, max_span_s=span_f, harm_ratio=3, strict_bounds=True)
            else:  # off == 24 -> (2*f_lo, 4*f_lo)
                f_cache[ck] = fe.compute_f_bicoh_hpl(wav, sr, 2.0 * f_lo, [tc], dur_total, wcache, max_span_s=span_f, harm_ratio=2, strict_bounds=True)
        fd = f_cache[ck]
        ed = fe.compute_e_mod_plv_pair(wav, sr, f_lo, f_hi, tc, dur_total, wcache, max_span_s=span_e)

        # F witness: Kim-Powers debiased 1 - b2_deb (n_seg >= 4) OR 1 - F_hpl_pool
        f_nseg = int(fd.get("F_nseg", 0))
        f_1mb2_d = fd.get("F_1mb2_deb")
        f_hpl = fd.get("F_hpl_pool")
        f_obs = (f_1mb2_d is not None and f_nseg >= 4) or (f_hpl is not None)
        f_clear = False
        if f_1mb2_d is not None and f_nseg >= 4 and float(f_1mb2_d) >= 0.28:
            f_clear = True
        if f_hpl is not None and (1.0 - float(f_hpl)) >= 0.22:
            f_clear = True
        if not f_obs and ds >= 0.22:
            f_clear = True

        # E witness: cross-note PLV_mod < 0.62 when modulation depth is significant (disjoint harmonics)
        plv_c = ed.get("plv_cross")
        mf_hi = ed.get("mod_frac_hi")
        cv_hi = float(ed.get("mod_cv_hi", 0.0))
        band_depth = (math.sqrt(float(mf_hi)) * cv_hi) if (mf_hi is not None and float(mf_hi) > 0.0) else 0.0
        e_obs = (plv_c is not None) and (band_depth >= 0.03)
        e_clear = False
        if e_obs and float(plv_c) <= 0.62:
            e_clear = True
        if not e_obs and ds >= 0.22:
            e_clear = True

        ki_hi = k_hi - MIDI_LO_97
        if not f_clear:
            sc_F[ki_hi] = -1.0
            if k_hi not in seen_abs_F:
                seen_abs_F.add(k_hi)
                abstained_F.append({"pitch_midi": k_hi, "anchor_lo": k_lo, "offset": off, "alternatives": [k_lo, k_hi], "F_1mb2_deb": f_1mb2_d, "F_nseg": f_nseg})
        if not e_clear:
            sc_E[ki_hi] = -1.0
            if k_hi not in seen_abs_E:
                seen_abs_E.add(k_hi)
                abstained_E.append({"pitch_midi": k_hi, "anchor_lo": k_lo, "offset": off, "alternatives": [k_lo, k_hi], "plv_cross": plv_c, "band_depth": round(band_depth, 4)})
        if not (f_clear or e_clear):
            sc_FE[ki_hi] = -1.0
            if k_hi not in seen_abs_FE:
                seen_abs_FE.add(k_hi)
                abstained_FE.append({"pitch_midi": k_hi, "anchor_lo": k_lo, "offset": off, "alternatives": [k_lo, k_hi]})

    # --- 3. Isolated non-causal `S1-R4-G` (`x_hat_inferred`, strictly disjoint from `measured_only`) ---
    if rec_cache is not None and frame_p_max > 1e-4 * p_ref:
        tc_q = float(tc) if rec_tc is None else float(rec_tc)
        sc_g, ptrs = fe.query_recurrence_97(rec_cache, tc_q, min_dt_s=0.50, min_cos=0.45, top_k=3)
        if ptrs:
            max_cos = float(ptrs[0]["cos_sim"])
            ex_g = ex_base if ex_base is not None else ex10
            snr0 = ex_g["snr_sp_db"]
            is_pk = ex_g["is_pk"]
            valid_g = ex_g["valid"]
            res_P = base_res["res_LL"] + base_res["res_RR"]
            orig_P = ex_g["P_tot"]
            B_tot = ex_g["B_tot"]
            eps_x = 1e-18 * p_ref
            for ki in range(N_KEYS_97):
                k_midi = MIDI_LO_97 + ki
                if k_midi in sel_set or not valid_g[ki, 0]:
                    continue
                gv = float(sc_g[ki])
                if gv < 0.75:
                    continue
                sn1 = float(snr0[ki, 0])
                if sn1 < 1.0 and not bool(is_pk[ki, 0]):
                    continue
                p_o_k = float(np.sum(orig_P[ki, valid_g[ki]]))
                p_r_k = float(np.sum(res_P[ki, valid_g[ki]]))
                res_frac_k = p_r_k / max(p_o_k, eps_x)
                # Strictly GT-free per-key harmonic-comb local-SNR & residual-fraction gate
                # (proxy for `||r_total||_M <= ||r_measured||_M` on open-loop S1a SCM bins)
                improves_res_M = bool((float(res_P[ki, 0]) > 1.2 * float(B_tot[ki, 0]) + 1e-8 * p_ref) and (res_frac_k > 0.02))
                raw_score = 0.65 * gv + 1.8 * max_cos + 0.14 * max(-5.0, min(20.0, sn1)) + (0.45 if bool(is_pk[ki, 0]) else 0.0)
                g_inferred.append({
                    "pitch_midi": k_midi,
                    "evidence_status": "inferred",
                    "inference_source": "recurrence_G",
                    "non_causal_clip_context": True,
                    "raw_score": float(raw_score),
                    "g_score": round(gv, 4),
                    "max_cos": round(max_cos, 4),
                    "snr_h1_db": round(sn1, 4),
                    "res_frac_k": round(float(res_frac_k), 6),
                    "improves_res_M": improves_res_M,
                    "support_ptrs": ptrs[:2],
                    "alternatives": [k_midi],
                })
            g_inferred.sort(key=lambda d: (-d["raw_score"], d["pitch_midi"]))
            g_inferred = g_inferred[:8]

    return {
        "S1-R4-B": sc_B, "S1-R4-I": sc_I, "S1-R4-C": sc_C,
        "S1-R4-F": sc_F, "S1-R4-E": sc_E, "S1-R4-FE": sc_FE,
        "S1-R4-G_meas": sc_G_meas, "S1-R4-G_inferred": g_inferred,
        "abstained": {"F": abstained_F, "E": abstained_E, "FE": abstained_FE},
    }


def build_r4_base_for_core(
    core_res: Dict[str, Any],
    ex10: Dict[str, Any],
    geom: CombGeometry,
    fe: Any,
) -> Dict[str, Any]:
    """Build `proj`/`cand_res`/`res_*` on any core arm's selected set for `S1b` cross-core grafting."""
    if "res_LL" in core_res and "proj" in core_res and "cand_res" in core_res:
        return core_res
    p_ref = float(ex10["p_ref"])
    valid = ex10["valid"]
    is_pk = ex10["is_pk"]
    snr0 = ex10["snr_sp_db"]
    orig_LL, orig_RR, orig_LR = ex10["C_LL"], ex10["C_RR"], ex10["C_LR"]
    orig_P = orig_LL + orig_RR
    bLL, bRR, bLR = ex10["B_LL"], ex10["B_RR"], ex10["B_LR"]
    frame_p_max = float(np.max(orig_P[valid])) if (p_ref > 0.0 and np.any(valid)) else 0.0
    rLL, rRR, rLR = orig_LL.copy(), orig_RR.copy(), orig_LR.copy()
    sel = list(core_res.get("selected", []))
    sel_set = set(sel)
    proj_map: Dict[int, Tuple[float, float, complex, float]] = {}
    if p_ref > 0.0 and frame_p_max > 0.0:
        for k_win in sel:
            ki = k_win - MIDI_LO_97
            if not (0 <= ki < N_KEYS_97):
                continue
            pk = _estimate_key_projector(rLL, rRR, rLR, is_pk, valid, snr0, ki, p_ref)
            proj_map[k_win] = pk
            r00, r11, r01, _ = pk
            w_h = np.zeros(N_HARM_MAX, dtype=np.float64)
            for hi in range(N_HARM_MAX):
                if valid[ki, hi]:
                    w_h[hi] = float(_mvdr_power_2x2(
                        np.asarray([rLL[ki, hi]]), np.asarray([rRR[ki, hi]]), np.asarray([rLR[ki, hi]]),
                        r00, r11, r01, p_ref,
                    )[0])
            hs, tk, tm, kp = geom.skirt_links[ki]
            if len(hs) > 0:
                dw = w_h[hs] * kp
                np.subtract.at(rLL, (tk, tm), dw * r00)
                np.subtract.at(rRR, (tk, tm), dw * r11)
                np.subtract.at(rLR, (tk, tm), dw * r01)
                rLL, rRR, rLR = _project_psd_2x2_batch(rLL, rRR, rLR)
    v_idx = np.nonzero(valid)
    snr_end = np.full((N_KEYS_97, N_HARM_MAX), -100.0, dtype=np.float64)
    if p_ref > 0.0 and len(v_idx[0]) > 0:
        snr_end[v_idx] = fe.snr_sp_2x2_batch(rLL[v_idx], rRR[v_idx], rLR[v_idx], bLL[v_idx], bRR[v_idx], bLR[v_idx], p_ref=p_ref)
    res_P_end = rLL + rRR
    cand_res: List[Tuple[float, int, float]] = []
    if p_ref > 0.0 and frame_p_max > 1e-6 * p_ref:
        for ki in range(N_KEYS_97):
            km = MIDI_LO_97 + ki
            if km in sel_set or km < 21 or not valid[ki, 0] or not bool(is_pk[ki, 0]):
                continue
            sn1 = float(snr_end[ki, 0])
            if sn1 < 4.5 or float(res_P_end[ki, 0]) < 8e-5 * frame_p_max:
                continue
            rem_f = float(res_P_end[ki, 0]) / max(float(orig_P[ki, 0]), 1e-300)
            if rem_f >= 0.20:
                cand_res.append((sn1, km, rem_f))
        cand_res.sort(key=lambda x: -x[0])
    return {
        "scores": core_res["scores"], "selected": sel, "proj": proj_map,
        "cand_res": cand_res[:10], "res_LL": rLL, "res_RR": rRR, "res_LR": rLR,
        "frame_p_max": frame_p_max, "is_short": False,
    }


def solve_s1b_graft(
    core_res: Dict[str, Any],
    r4_res: Dict[str, Any],
    mods: Sequence[str],
    require_bic_conjunction: bool = True,
) -> np.ndarray:
    """`S1b` cross-core grafting hook (`D-E086-4`): combine verified `(R4)` modifiers onto winning core arm."""
    out = core_res["scores"].copy()
    mset = set(mods)
    if require_bic_conjunction and {"B", "I", "C"}.issubset(mset):
        add_m = (r4_res["S1-R4-B"] > 0.0) & (r4_res["S1-R4-I"] > 0.0) & (r4_res["S1-R4-C"] > 0.0) & (out <= 0.0)
        out = np.where(add_m, np.minimum(np.minimum(r4_res["S1-R4-B"], r4_res["S1-R4-I"]), r4_res["S1-R4-C"]), out)
    else:
        for tag in ("B", "I", "C"):
            if tag in mset:
                add_m = (r4_res[f"S1-R4-{tag}"] > 0.0) & (out <= 0.0)
                out = np.where(add_m, r4_res[f"S1-R4-{tag}"], out)
    for tag in ("FE", "F", "E"):
        if tag in mset:
            veto_ks = {int(d["pitch_midi"]) for d in r4_res.get("abstained", {}).get(tag, [])}
            for k in veto_ks:
                if MIDI_LO_97 <= k <= MIDI_HI_97:
                    out[k - MIDI_LO_97] = -1.0
    return out


# ---------------------------------------------------------------------------
# Principle 8 (`8.3-8.5`) Calibration & Strictly GT-Free Cut-Out
# ---------------------------------------------------------------------------
def _fit_platt_1d(xs: np.ndarray, ys: np.ndarray, l2: float = 1e-2, max_iter: int = 80) -> Tuple[float, float]:
    """Fit 1D L2-regularized logistic calibration `p = sigmoid(a * z + b)` via Newton-Raphson."""
    if len(xs) < 4 or float(np.std(xs)) < 1e-12 or float(np.sum(ys)) == 0.0 or float(np.sum(ys)) == float(len(ys)):
        p_bar = float(np.clip(np.mean(ys) if len(ys) > 0 else 0.05, 1e-3, 1.0 - 1e-3))
        return 0.0, math.log(p_bar / (1.0 - p_bar))
    a, b = 1.0, 0.0
    n = float(len(xs))
    for _ in range(max_iter):
        z = np.clip(a * xs + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-9)
        ga = float(np.dot(p - ys, xs)) / n + l2 * a
        gb = float(np.sum(p - ys)) / n + l2 * b
        haa = float(np.dot(w, xs * xs)) / n + l2
        hbb = float(np.sum(w)) / n + l2
        hab = float(np.dot(w, xs)) / n
        det = haa * hbb - hab * hab
        if det <= 1e-18:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-8:
            break
    # Enforce monotone non-decreasing raw_score -> confidence
    if a < 0.0:
        a = 0.0
        p_bar = float(np.clip(np.mean(ys), 1e-3, 1.0 - 1e-3))
        b = math.log(p_bar / (1.0 - p_bar))
    return float(a), float(b)


def _calibration_metrics(probs: np.ndarray, ys: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """Compute binary Brier, fixed `M=10` equal-mass ECE (flagged if `n < 50`), bins, NLL, and `>= 0.80` FP."""
    n = int(len(ys))
    if n == 0:
        return {
            "n": 0, "low_n_flag": True, "brier": None, "ece_m10": None,
            "nll": None, "high_conf_fp_ge_080": 0, "bins": [],
        }
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    y = ys.astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    hc_fp = int(np.sum((p >= 0.80) & (y < 0.5)))
    order = np.argsort(p, kind="mergesort")
    ps, yss = p[order], y[order]
    edges = np.linspace(0, n, n_bins + 1).astype(np.int64)
    ece = 0.0
    bins: List[Dict[str, Any]] = []
    for bi in range(n_bins):
        i0, i1 = int(edges[bi]), int(edges[bi + 1])
        if i1 <= i0:
            bins.append({"bin": bi, "n": 0, "mean_conf": None, "acc": None})
            continue
        mc = float(np.mean(ps[i0:i1]))
        ac = float(np.mean(yss[i0:i1]))
        cnt = i1 - i0
        ece += (float(cnt) / float(n)) * abs(ac - mc)
        bins.append({"bin": bi, "n": cnt, "mean_conf": round(mc, 4), "acc": round(ac, 4)})
    return {
        "n": n, "low_n_flag": bool(n < 50),
        "brier": round(brier, 4), "ece_m10": round(float(ece), 4),
        "nll": round(nll, 4), "high_conf_fp_ge_080": hc_fp, "bins": bins,
    }


def calibrate_prior42_and_cutout(
    prior_rows: Sequence[Dict[str, Any]],
    g06_rows: Sequence[Dict[str, Any]],
    ctrl_rows: Sequence[Dict[str, Any]],
    ctrl_total_frames: int,
    silence_rows: Sequence[Dict[str, Any]],
    meas_mix_counts: Dict[str, Tuple[int, int, int]],
) -> Dict[str, Any]:
    """Fit Platt calibrator & `tau_dev` strictly on `prior_42`, apply strictly GT-free cut-out (`§4`)."""
    raw_p = np.array([float(r["raw_score"]) for r in prior_rows], dtype=np.float64)
    y_p = np.array([1.0 if bool(r["is_tp"]) else 0.0 for r in prior_rows], dtype=np.float64)
    mu = float(np.mean(raw_p)) if len(raw_p) > 0 else 0.0
    sd = float(np.std(raw_p)) if len(raw_p) > 1 and float(np.std(raw_p)) > 1e-12 else 1.0
    z_p = (raw_p - mu) / sd
    a, b = _fit_platt_1d(z_p, y_p)

    def _pred_prob(rs: float) -> float:
        z = max(-30.0, min(30.0, a * ((float(rs) - mu) / sd) + b))
        return float(1.0 / (1.0 + math.exp(-z)))

    def _gt_free_pass(r: Dict[str, Any], prob: float, tau: float) -> bool:
        return bool(prob >= tau and bool(r.get("improves_res_M", False)) and float(r.get("res_frac_k", 0.0)) > 0.02)

    probs_p = np.array([_pred_prob(r["raw_score"]) for r in prior_rows], dtype=np.float64)
    probs_g = np.array([_pred_prob(r["raw_score"]) for r in g06_rows], dtype=np.float64)
    probs_c = np.array([_pred_prob(r["raw_score"]) for r in ctrl_rows], dtype=np.float64)
    probs_s = np.array([_pred_prob(r["raw_score"]) for r in silence_rows], dtype=np.float64)

    # Lock tau_dev strictly on prior_42 + hard 0 silence FP + <= 1% control FP
    prior_mids = sorted({str(r["mix_id"]) for r in prior_rows} | {k for k in meas_mix_counts if not k.startswith("G06_TB::")})
    g06_mids = sorted(k for k in meas_mix_counts if k.startswith("G06_TB::"))
    all_mids = sorted(meas_mix_counts.keys())

    def _macro_f1_with(rows: Sequence[Dict[str, Any]], probs: np.ndarray, tau: Optional[float], mids: Sequence[str], use_gt_free: bool) -> Dict[str, Any]:
        tp_add: Dict[str, int] = {m: 0 for m in mids}
        fp_add: Dict[str, int] = {m: 0 for m in mids}
        itp = ifp = 0
        for r, pr in zip(rows, probs):
            m = str(r["mix_id"])
            if m not in tp_add:
                continue
            if tau is not None:
                ok = _gt_free_pass(r, float(pr), tau) if use_gt_free else (float(pr) >= tau)
                if not ok:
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
        mp = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
        mr = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
        mf1 = 2.0 * mp * mr / (mp + mr) if (mp + mr) > 0 else 0.0
        ip = itp / (itp + ifp) if (itp + ifp) > 0 else 0.0
        mf_raw = float(np.mean(f1s)) if f1s else 0.0
        return {
            "_macro_f1_raw": mf_raw,
            "macro_f1": round(mf_raw, 4),
            "micro_f1": round(mf1, 4), "micro_p": round(mp, 4), "micro_r": round(mr, 4),
            "tp": int(tot_tp), "fp": int(tot_fp), "fn": int(tot_fn),
            "inferred_tp": int(itp), "inferred_fp": int(ifp), "inferred_n": int(itp + ifp),
            "inferred_prec": round(ip, 4),
        }

    # Grid search tau_dev in [0.10..0.99]; default 1.01 strips all inferred notes if no tau is feasible
    best_tau = 1.01
    base_prior_f1 = _macro_f1_with([], np.empty(0), 2.0, prior_mids, True)["_macro_f1_raw"]
    best_f1 = base_prior_f1
    max_ctrl_fp = max(0, int(math.floor(0.01 * max(ctrl_total_frames, 1))))
    for t_int in range(10, 100):
        tau = round(t_int * 0.01, 2)
        s_fp = sum(1 for r, pr in zip(silence_rows, probs_s) if _gt_free_pass(r, float(pr), tau))
        if s_fp > 0:
            continue
        c_fp = sum(1 for r, pr in zip(ctrl_rows, probs_c) if _gt_free_pass(r, float(pr), tau) and not bool(r["is_tp"]))
        if c_fp > max_ctrl_fp:
            continue
        st = _macro_f1_with(prior_rows, probs_p, tau, prior_mids, True)
        if st["_macro_f1_raw"] >= best_f1:
            best_f1 = st["_macro_f1_raw"]
            best_tau = tau

    all_rows = list(prior_rows) + list(g06_rows)
    probs_a = np.concatenate([probs_p, probs_g]) if all_rows else np.empty(0, dtype=np.float64)
    y_g = np.array([1.0 if bool(r["is_tp"]) else 0.0 for r in g06_rows], dtype=np.float64)
    y_a = np.concatenate([y_p, y_g]) if all_rows else np.empty(0, dtype=np.float64)

    def _clean_op(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    def _split_ops(rows: Sequence[Dict[str, Any]], probs: np.ndarray, mids: Sequence[str], ys: np.ndarray) -> Dict[str, Any]:
        meas = _clean_op(_macro_f1_with([], np.empty(0), 2.0, mids, True))
        cut = _clean_op(_macro_f1_with(rows, probs, best_tau, mids, True))
        all_i = _clean_op(_macro_f1_with(rows, probs, None, mids, False))
        inf_only_tau = {
            "tp": cut["inferred_tp"], "fp": cut["inferred_fp"],
            "fn": max(0, meas["fn"] - cut["inferred_tp"]),
            "n": cut["inferred_n"],
            "prec": cut["inferred_prec"],
            "rec_vs_meas_fn": round(cut["inferred_tp"] / max(meas["fn"], 1), 4),
        }
        inf_only_all = {
            "tp": all_i["inferred_tp"], "fp": all_i["inferred_fp"],
            "fn": max(0, meas["fn"] - all_i["inferred_tp"]),
            "n": all_i["inferred_n"],
            "prec": all_i["inferred_prec"],
            "rec_vs_meas_fn": round(all_i["inferred_tp"] / max(meas["fn"], 1), 4),
        }
        keep_mask = np.array([_gt_free_pass(r, float(pr), best_tau) for r, pr in zip(rows, probs)], dtype=bool) if rows else np.zeros(0, dtype=bool)
        n_stripped = len(rows) - cut["inferred_n"]
        return {
            "measured_only": meas,
            "measured_plus_inferred_tau": cut,
            "measured_plus_all_inferred": all_i,
            "inferred_only_tau": inf_only_tau,
            "inferred_only_all": inf_only_all,
            "n_candidates": len(rows),
            "n_stripped_by_cutout": int(n_stripped),
            "calibration": _calibration_metrics(probs, ys, n_bins=10),
            "calibration_at_tau": _calibration_metrics(probs[keep_mask], ys[keep_mask], n_bins=10),
        }

    return {
        "calibrator": {"type": "platt_1d_l2", "fit_split": "prior_42", "mu": round(mu, 6), "sd": round(sd, 6), "a": round(a, 6), "b": round(b, 6)},
        "tau_dev": float(best_tau),
        "crps_and_coverage": "N/A (binary frame-level pitch-sets in S1a)",
        "max_ctrl_fp_allowed": int(max_ctrl_fp),
        "silence_fp_at_tau": int(sum(1 for r, pr in zip(silence_rows, probs_s) if _gt_free_pass(r, float(pr), best_tau))),
        "ctrl_fp_at_tau": int(sum(1 for r, pr in zip(ctrl_rows, probs_c) if _gt_free_pass(r, float(pr), best_tau) and not bool(r["is_tp"]))),
        "prior_42": _split_ops(prior_rows, probs_p, prior_mids, y_p),
        "g06_18": _split_ops(g06_rows, probs_g, g06_mids, y_g),
        "all_60": _split_ops(all_rows, probs_a, all_mids, y_a),
    }
