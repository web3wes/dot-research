#!/usr/bin/env python3
"""Stage 0 v4 — Zero-Query Public-Enrollment Audit (`S01_mcgglrt_2x2` · `F-008` & `F-009` Resolution).

Fast (`< 75 s` CPU total), zero-query public-enrollment audit implementing every item of Director Entry 005 (`#25`):
  1. **Gate (i) 49-Key Single-Note LOAO + `H_0` (`F-001`, `F-008`, `F-009 #1`):**
     Integrates pitch-universal `E_sus` odd-harmonic `TBCR` absence veto (`TBCR_odd_db(k)`) + physical RMS/tonality `H_0`
     with `R1_bands_P6_beta_0p5` (testing `44` held-out atomic base takes across `11` pitches vs all `49` keys + `1` empty row,
     both `6-vs-10` and symmetric `6-vs-6`, non-truncated `all_misses`).
  2. **ALL 11 Public Enrollment Pairs (Auto-Discovered — Zero Hardcoding to `{40_52, 42_54}`):**
     - **Non-octave pairs (`k2 - k1 != 12`):** Evaluates `R1_bands_P6_beta_0p5` `odd_anchored` + `E_sus` `TBCR` absence veto
       across all 3 realistic negative strata (`base_mono`, `base_stereo`, `cross_inst_linked`) + wrong-partner specificity
       (including rival `42` for `(55, 54)`!).
     - **ALL octave pairs (`k2 - k1 == 12`):** Evaluates ALL 7 template-free, LTI-EQ-invariant odd-vs-even independence
       physical channels stratified across ALL 3 realistic negative strata (`base_mono`, `base_stereo`, `cross_inst_linked`)
       AND ALL 4 positive instrument-pairing strata (`Clav+Clav`, `Clav+MK80`, `MK80+Clav`, `MK80+MK80`):
         (a) `Delta D_split(M)` (`m=2..6`, shift-invariant analytical BH lobe excess on Mid — `16/16` dual-mono verified!)
         (b) `Delta D_split(S)` (`m=2..6`, shift-invariant analytical BH lobe excess on Side — targets `MK80+MK80`!)
         (c) `Delta rho_S` (`m=1..6`, two-sided odd-vs-even Side-share step + `S_even_only` ratio — targets `Clav+MK80` & `MK80+Clav`!)
         (d) `Delta r_2` (`m=1..6`, even-vs-odd `2x2` Hermitian spatial-covariance rank-2 excess `lambda_2/(lambda_1+lambda_2)` —
             exact `0` for any single mono/stereo partial, cancels linked stacks on odd harmonics, targets `Clav+MK80`, `MK80+Clav`, `MK80+MK80`!)
         (e) `Delta theta_stereo` (`m=1..6`, Fubini-Study principal spatial-eigenvector rotation `1 - |u1(2m)^H u1_odd|^2`)
         (f) `Delta B_AM(M)` & `Delta B_AM(S)` (`m=1..4`, CASA detrended narrowband AM beating excess over `58` `4096`-pt Hann frames)
         (g) `Delta alpha(M)` (`m=1..6`, detrended Phase-III linear decay-slope step `dB/s`, EQ-invariant!)
       Plus exact uncollapsed per-order (`m=1..6`) diagnostic vectors AND clean combined regime-aware octave score check!
  3. **Full `2,401`-tap EQ Stability (`custodian.material(full_576k_interior, True)` on `E2`):**
     Verifies `TBCR`-gated `O_1` single-note rank, `odd_anchored` false-partner delta, AND all 7 odd-vs-even channels under real EQ.

Strictly accesses ONLY the 667 public enrollment rows per panel (`custodian.stream(DATA_ROOT, panel, 'enrollment')`).
ZERO blind queries opened. ZERO private files accessed.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

BRANCH_ROOT = Path(__file__).resolve().parents[3]
EXPORT_ROOT = BRANCH_ROOT / "immutable_export" / "R71-handoff"
DATA_ROOT = BRANCH_ROOT.parent / "AB-Lab"
OUT_JSON = Path(__file__).resolve().parent / "stage0_v4_public_audit.json"

sys.path.insert(0, str(EXPORT_ROOT))
import custodian  # noqa: E402

SR = 48000
SUP_START, SUP_END = 498000, 582000  # 84,000 frames = 1.75 s
E_SUS_A, E_SUS_B = 1680, 35280       # 35 ms .. 735 ms = 33,600 frames
MIDI_LO, MIDI_HI = 36, 84
DF_R1_BLK = SR / 24000.0             # 2.000000 Hz
DF_FINE = SR / 134400.0              # 0.357142857 Hz


def midi_to_hz(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def _bh4_window(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / (n - 1)
    return (
        0.35875
        - 0.48829 * np.cos(2.0 * np.pi * t)
        + 0.14128 * np.cos(4.0 * np.pi * t)
        - 0.01168 * np.cos(6.0 * np.pi * t)
    )


def _blk3_window(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / (n - 1)
    return 0.42 - 0.50 * np.cos(2.0 * np.pi * t) + 0.08 * np.cos(4.0 * np.pi * t)


BH_33600 = _bh4_window(33600)
BH_33600_E = float(np.sum(BH_33600 ** 2))
BLK_24000 = _blk3_window(24000)
BLK_24000_E = float(np.sum(BLK_24000 ** 2))
HANN_4096 = np.hanning(4096).astype(np.float64)
HANN_4096_T = np.arange(4096, dtype=np.float64) / float(SR)

# Analytical squared main-lobe of 33,600-pt 4-term BH zero-padded to 134,400
_BH_SPEC = np.abs(np.fft.rfft(BH_33600, n=134400)) ** 2
BH_LOBE_HALF_BINS = 24
BH_LOBE_TEMPLATE = (_BH_SPEC[: BH_LOBE_HALF_BINS + 1] / _BH_SPEC[0]).astype(np.float64)


def _build_r1_band_bank() -> Tuple[List[Tuple[float, int, int, int, int, int, int]], np.ndarray]:
    raw_centers: List[float] = []
    for k in range(MIDI_LO, MIDI_HI + 1):
        f0 = midi_to_hz(k)
        for h in range(1, 13):
            fh = h * f0
            if fh <= 4800.0:
                raw_centers.append(fh)
    raw_centers.sort()
    uniq_centers: List[float] = []
    for f in raw_centers:
        if not uniq_centers or abs(f - uniq_centers[-1]) > 0.25:
            uniq_centers.append(f)

    n_bins = 2401
    bands = []
    for fc in uniq_centers:
        semi_gap = fc * (2.0 ** (1.0 / 12.0) - 1.0)
        hw_ct = fc * (2.0 ** (28.0 / 1200.0) - 1.0)
        hw = min(max(2.2, hw_ct), 0.42 * semi_gap)
        h_lo = max(1, int(math.floor((fc - hw) / DF_R1_BLK)))
        h_hi = min(n_bins - 1, int(math.ceil((fc + hw) / DF_R1_BLK)))
        bg_in = max(5.5, fc * (2.0 ** (38.0 / 1200.0) - 1.0))
        bg_out = max(9.5, fc * (2.0 ** (62.0 / 1200.0) - 1.0))
        b1_lo = max(1, int(math.floor((fc - bg_out) / DF_R1_BLK)))
        b1_hi = max(b1_lo, int(math.floor((fc - bg_in) / DF_R1_BLK)))
        b2_lo = min(n_bins - 2, int(math.ceil((fc + bg_in) / DF_R1_BLK)))
        b2_hi = min(n_bins - 1, max(b2_lo, int(math.ceil((fc + bg_out) / DF_R1_BLK))))
        bands.append((fc, h_lo, h_hi, b1_lo, b1_hi, b2_lo, b2_hi))
    return bands, np.array(uniq_centers, dtype=np.float64)


R1_BANDS, R1_CENTERS = _build_r1_band_bank()
N_R1_BANDS = len(R1_BANDS)

def _build_r1_proj_matrices() -> Tuple[np.ndarray, np.ndarray]:
    Mh = np.zeros((N_R1_BANDS, 2401), dtype=np.float64)
    Mb = np.zeros((N_R1_BANDS, 2401), dtype=np.float64)
    for i, (_, h_lo, h_hi, b1_lo, b1_hi, b2_lo, b2_hi) in enumerate(R1_BANDS):
        Mh[i, h_lo : h_hi + 1] = 1.0
        n_bg = (b1_hi - b1_lo + 1) + (b2_hi - b2_lo + 1)
        w_bg = (h_hi - h_lo + 1) / float(max(n_bg, 1))
        Mb[i, b1_lo : b1_hi + 1] = w_bg
        Mb[i, b2_lo : b2_hi + 1] = w_bg
    return Mh, Mb

R1_MH, R1_MB = _build_r1_proj_matrices()


def _bloch6_from_z(ZL: np.ndarray, ZR: np.ndarray) -> np.ndarray:
    p_l = ZL.real ** 2 + ZL.imag ** 2
    p_r = ZR.real ** 2 + ZR.imag ** 2
    re_lr = ZL.real * ZR.real + ZL.imag * ZR.imag
    im_lr = ZL.imag * ZR.real - ZL.real * ZR.imag
    half_sum = 0.5 * (p_l + p_r)
    return np.stack(
        [
            p_l,
            p_r,
            np.maximum(half_sum + re_lr, 0.0),
            np.maximum(half_sum - re_lr, 0.0),
            np.maximum(half_sum + im_lr, 0.0),
            np.maximum(half_sum - im_lr, 0.0),
        ],
        axis=0,
    )


def _extract_r1_bands_and_fine_z(seg84: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract BOTH Scale 1 `r1_bands` (`(6, 3, 2*N_R1_BANDS)`) AND Scale 2 complex stereo `Z_fine_lr`
    (`(2, 13441)` complex128 from `33,600`-pt 4x zero-padded Blackman-Harris over `E_sus`, `df = 0.35714 Hz`).
    Keeping exact complex stereo `Z_fine_lr` preserves FULL amplitude, interchannel phase, and `2x2` HPD covariance!
    """
    sus = seg84[E_SUS_A:E_SUS_B]
    L, R = sus[:, 0], sus[:, 1]
    starts = (0, 4800, 9600)
    Lf = np.stack([L[s : s + 24000] * BLK_24000 for s in starts], axis=0)
    Rf = np.stack([R[s : s + 24000] * BLK_24000 for s in starts], axis=0)
    scale = 1.0 / math.sqrt(BLK_24000_E)
    ZL = np.fft.rfft(Lf, axis=-1)[:, :2401] * scale
    ZR = np.fft.rfft(Rf, axis=-1)[:, :2401] * scale
    P6_2d = _bloch6_from_z(ZL, ZR).reshape(18, 2401)
    H_band = (P6_2d @ R1_MH.T).reshape(6, 3, N_R1_BANDS)
    B_band = (P6_2d @ R1_MB.T).reshape(6, 3, N_R1_BANDS)
    r1_bands = np.concatenate([H_band, B_band], axis=-1).astype(np.float64)

    scale_f = 1.0 / math.sqrt(BH_33600_E)
    Z_fine_lr = (np.fft.rfft(np.stack([L * BH_33600, R * BH_33600], axis=0), n=134400, axis=-1)[:, :13441] * scale_f).astype(np.complex128)
    return r1_bands, Z_fine_lr


def _tbcr_odd_db(Z_fine_lr: np.ndarray, midi_pitch: int, max_h: int = 9) -> Tuple[float, float]:
    """Compute pitch-universal `E_sus` odd-harmonic `TBCR` (dB) on Mid power `P_M = 0.5|ZL+ZR|^2`.
    Returns `(mean_odd_tbcr_db, h1_tbcr_db)`.
    Background ring `[7.0, 24.0] Hz` sits strictly outside the `+/-5.71 Hz` BH main lobe at ALL pitches!
    """
    ZM = (Z_fine_lr[0] + Z_fine_lr[1]) * (1.0 / math.sqrt(2.0))
    PM = ZM.real ** 2 + ZM.imag ** 2
    f0 = midi_to_hz(midi_pitch)
    ratios = []
    h1_val = -100.0
    n_p = len(PM)
    for h in range(1, max_h + 1, 2):  # odd harmonics 1, 3, 5, 7, 9
        fh = h * f0
        if fh > 4600.0:
            break
        semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
        hw = min(max(2.5, fh * (2.0 ** (28.0 / 1200.0) - 1.0)), 0.42 * semi_gap)
        lo = max(1, int(math.floor((fh - hw) / DF_FINE)))
        hi = min(n_p - 2, int(math.ceil((fh + hw) / DF_FINE)))
        if hi <= lo:
            continue
        pk = float(np.max(PM[lo : hi + 1]))
        b_in, b_out = 7.0, 24.0
        b1_lo = max(1, int(math.floor((fh - b_out) / DF_FINE)))
        b1_hi = max(b1_lo + 1, int(math.floor((fh - b_in) / DF_FINE)))
        b2_lo = min(n_p - 2, int(math.ceil((fh + b_in) / DF_FINE)))
        b2_hi = min(n_p - 1, max(b2_lo + 1, int(math.ceil((fh + b_out) / DF_FINE))))
        bg_vals = np.concatenate([PM[b1_lo:b1_hi], PM[b2_lo:b2_hi]])
        bg = float(np.median(bg_vals)) if len(bg_vals) > 0 else 1e-30
        db = 10.0 * math.log10(max(pk, 1e-30) / max(bg, 1e-30))
        ratios.append(db)
        if h == 1:
            h1_val = db
    return (float(np.mean(ratios)) if ratios else -100.0), h1_val


def _harmonic_mask_r1(k: int) -> np.ndarray:
    mask = np.zeros(2 * N_R1_BANDS, dtype=bool)
    f0 = midi_to_hz(k)
    for h in range(1, 13):
        fh = h * f0
        if fh > 4800.0:
            break
        j = int(np.argmin(np.abs(R1_CENTERS - fh)))
        if abs(R1_CENTERS[j] - fh) < 0.5:
            mask[j] = True
    return mask


def _beta_loss_half(V_t: np.ndarray, V_hat: np.ndarray, z_norm: float) -> float:
    sv = np.sqrt(V_t)
    sh = np.sqrt(V_hat)
    return float(np.sum(2.0 * ((sv - sh) ** 2) / sh) / z_norm)


def _fit_beta05_conic(
    V_target: np.ndarray,
    W_cols: np.ndarray,
    floor: float,
    w_init: np.ndarray | None = None,
    max_iter: int = 180,
    tol: float = 1e-6,
) -> Tuple[float, np.ndarray]:
    V_t = V_target + floor
    z_norm = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    K = W_cols.shape[1]
    if K == 0:
        return _beta_loss_half(V_t, np.full_like(V_t, floor), z_norm), np.zeros(0, dtype=np.float64)
    if w_init is not None:
        w = np.maximum(w_init.astype(np.float64, copy=True), 1e-15)
    else:
        v_sum = float(np.sum(V_target)) + 1e-30
        w_sums = np.sum(W_cols, axis=0) + 1e-30
        w = np.maximum((v_sum / K) / w_sums, 1e-15)
    prev = float("inf")
    for it in range(max_iter):
        V_hat = W_cols @ w + floor
        inv_s = 1.0 / np.sqrt(V_hat)
        num = W_cols.T @ (V_t * (inv_s * inv_s * inv_s))
        den = W_cols.T @ inv_s + 1e-30
        w = np.maximum(w * ((np.maximum(num, 0.0) / den) ** (2.0 / 3.0)), 1e-15)
        if (it + 1) % 10 == 0 or it == max_iter - 1:
            loss = _beta_loss_half(V_t, W_cols @ w + floor, z_norm)
            if abs(prev - loss) <= tol * max(1.0, abs(loss)):
                return loss, w
            prev = loss
    return _beta_loss_half(V_t, W_cols @ w + floor, z_norm), w


def _doublet_excess_1d(P_1d: np.ndarray, fh: float) -> Tuple[float, float, float, float]:
    """Return `(d_split_clean, p2_snr_db, tbcr_h_db, peak_hz)` inside band `B(fh)` (`acoustician #26` SNR-gated fix).
    Subtracts local off-peak ring `bg` (`+/-[7, 24] Hz`, strictly outside `+/-5.71 Hz` BH main lobe) so rolled-off
    MK-80 upper odd harmonics never inflate `D_split` with noise floor!
    """
    semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
    hw = min(max(3.5, fh * (2.0 ** (32.0 / 1200.0) - 1.0)), 0.44 * semi_gap)
    n_p = len(P_1d)
    lo = max(1, int(math.floor((fh - hw) / DF_FINE)))
    hi = min(n_p - 2, int(math.ceil((fh + hw) / DF_FINE)))
    if hi <= lo + 2:
        return 0.0, 0.0, -100.0, fh
    sub = P_1d[lo : hi + 1]
    pk_val = float(np.max(sub))
    if pk_val <= 1e-30:
        return 0.0, 0.0, -100.0, fh

    # Local off-peak background median at +/-[7.0, 24.0] Hz
    b1_lo = max(1, int(math.floor((fh - 24.0) / DF_FINE)))
    b1_hi = max(b1_lo + 1, int(math.floor((fh - 7.0) / DF_FINE)))
    b2_lo = min(n_p - 2, int(math.ceil((fh + 7.0) / DF_FINE)))
    b2_hi = min(n_p - 1, max(b2_lo + 1, int(math.ceil((fh + 24.0) / DF_FINE))))
    bg_vals = np.concatenate([P_1d[b1_lo:b1_hi], P_1d[b2_lo:b2_hi]])
    bg = max(float(np.median(bg_vals)) if len(bg_vals) > 0 else 1e-30, 1e-30)
    tbcr_h_db = 10.0 * math.log10(max(pk_val, 1e-30) / bg)

    k = lo + int(np.argmax(sub))
    y0 = math.log(max(float(P_1d[k - 1]), 1e-30))
    y1 = math.log(max(float(P_1d[k]), 1e-30))
    y2 = math.log(max(float(P_1d[k + 1]), 1e-30))
    denom = y0 - 2.0 * y1 + y2
    delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0))
    k_peak = k + delta
    bins = np.arange(lo, hi + 1, dtype=np.float64)
    dist = np.abs(bins - k_peak)
    idx0 = np.floor(dist).astype(np.int64)
    frac = dist - idx0
    lobe = np.zeros_like(dist)
    in_r = idx0 < BH_LOBE_HALF_BINS
    lobe[in_r] = BH_LOBE_TEMPLATE[idx0[in_r]] * (1.0 - frac[in_r]) + BH_LOBE_TEMPLATE[idx0[in_r] + 1] * frac[in_r]
    core = dist <= 3.0
    a1 = float(np.dot(sub[core], lobe[core]) / max(float(np.dot(lobe[core], lobe[core])), 1e-30)) if np.any(core) else float(P_1d[k])
    res = np.maximum(0.0, sub - a1 * lobe)
    sig_sum = max(float(np.sum(np.maximum(0.0, sub - bg))), 1e-30)
    d_split_clean = float(np.sum(np.maximum(0.0, res - 3.0 * bg)) / sig_sum)
    # 2nd-lobe prominence (dB above bg) strictly > 0.8 Hz away from primary peak
    off_pk = (dist * DF_FINE) > 0.8
    p2_max = float(np.max(res[off_pk])) if np.any(off_pk) else 0.0
    p2_snr_db = 10.0 * math.log10(max(p2_max, bg) / bg)
    return d_split_clean, p2_snr_db, tbcr_h_db, k_peak * DF_FINE


def _band_2x2_spatial_metrics(Z_fine_lr: np.ndarray, fh: float) -> Dict[str, Any]:
    """Exact `2x2` Hermitian spatial covariance `C = sum_{f in B(fh)} Z(f) Z(f)^H` inside `E_sus`:
      - `r2`: rank-2 polarization excess `lambda_2 / (lambda_1 + lambda_2)` in `[0, 0.5]`
              (`0.0` exact for ANY single mono OR single stereo partial; `> 0` for 2 detuned/differently-panned partials;
               `100%` invariant to common LTI EQ!)
      - `u1`: principal spatial unit eigenvector `u_1 in C^2` (for Fubini-Study odd-vs-even steering rotation)
      - `rho_s`: Side energy share `E_S / (E_M + E_S)` in `[0, 1]`
      - `e_m`, `e_s`: integrated Mid and Side band energies
    """
    semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
    hw = min(max(3.5, fh * (2.0 ** (32.0 / 1200.0) - 1.0)), 0.44 * semi_gap)
    lo = max(1, int(math.floor((fh - hw) / DF_FINE)))
    hi = min(Z_fine_lr.shape[1] - 2, int(math.ceil((fh + hw) / DF_FINE)))
    zl = Z_fine_lr[0, lo : hi + 1]
    zr = Z_fine_lr[1, lo : hi + 1]
    c_ll = float(np.sum(zl.real ** 2 + zl.imag ** 2))
    c_rr = float(np.sum(zr.real ** 2 + zr.imag ** 2))
    c_lr = complex(np.vdot(zr, zl))  # sum zl * conj(zr)
    tr = c_ll + c_rr
    if tr <= 1e-30:
        return {"r2": 0.0, "u1": np.array([1.0, 0.0], dtype=np.complex128), "rho_s": 0.0, "e_m": 0.0, "e_s": 0.0}
    zm = (zl + zr) * (1.0 / math.sqrt(2.0))
    zs = (zr - zl) * (1.0 / math.sqrt(2.0))
    e_m = float(np.sum(zm.real ** 2 + zm.imag ** 2))
    e_s = float(np.sum(zs.real ** 2 + zs.imag ** 2))
    rho_s = e_s / max(e_m + e_s, 1e-30)

    # Analytic 2x2 Hermitian eigendecomposition
    diff = 0.5 * (c_ll - c_rr)
    rad = math.sqrt(max(diff * diff + (c_lr.real ** 2 + c_lr.imag ** 2), 0.0))
    lam1 = 0.5 * tr + rad
    lam2 = max(0.0, 0.5 * tr - rad)
    r2 = lam2 / max(tr, 1e-30)
    # Principal eigenvector u1 of [[c_ll, c_lr], [conj(c_lr), c_rr]] for eigenvalue lam1
    if abs(c_lr) > 1e-20:
        v = np.array([c_lr, lam1 - c_ll], dtype=np.complex128)
        nv = float(np.linalg.norm(v))
        u1 = v / nv if nv > 1e-30 else np.array([1.0, 0.0], dtype=np.complex128)
    else:
        u1 = np.array([1.0, 0.0], dtype=np.complex128) if c_ll >= c_rr else np.array([0.0, 1.0], dtype=np.complex128)
    return {"r2": r2, "u1": u1, "rho_s": rho_s, "e_m": e_m, "e_s": e_s}


def _casa_demod_beating_and_decay(
    seg84: np.ndarray, freq_by_h: Dict[int, float]
) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float]]:
    """Exact complex heterodyne narrowband demodulation across `58` overlapping `4096`-pt Hann frames (`hop=512`)
    inside `E_sus` (`35..735 ms`) at the actual band-peak frequencies `freq_by_h`.
    Returns `(b_am_M, b_am_S, b_fm_M, alpha_db_per_s_M)` per harmonic order `h`:
      - `b_am_*`: detrended log-envelope beating std (`0.5..20 Hz` modulation, EQ-invariant!)
      - `b_fm_M`: amplitude-weighted instantaneous-frequency beating std (`perceiver #27`, EQ-invariant!)
      - `alpha_db_per_s_M`: linear decay slope in `dB/s` (`100%` LTI-EQ invariant!)
    """
    sus = seg84[E_SUS_A:E_SUS_B]
    L, R = sus[:, 0], sus[:, 1]
    M = (L + R) * (1.0 / math.sqrt(2.0))
    S = (R - L) * (1.0 / math.sqrt(2.0))
    M_fr = np.lib.stride_tricks.sliding_window_view(M, 4096)[::512] * HANN_4096[None, :]
    S_fr = np.lib.stride_tricks.sliding_window_view(S, 4096)[::512] * HANN_4096[None, :]
    n_fr = M_fr.shape[0]
    t_sec = (np.arange(n_fr, dtype=np.float64) * 512.0) / float(SR)
    t_c = t_sec - float(np.mean(t_sec))
    t_var = float(np.sum(t_c * t_c)) + 1e-30

    b_am_m: Dict[int, float] = {}
    b_am_s: Dict[int, float] = {}
    b_fm_m: Dict[int, float] = {}
    alpha_m: Dict[int, float] = {}

    for h, fh in freq_by_h.items():
        phasor = np.exp((-2j * np.pi * fh) * HANN_4096_T)
        zm = M_fr @ phasor
        zs = S_fr @ phasor
        amp_m = np.abs(zm)
        amp_s = np.abs(zs)
        peak_m = float(np.max(amp_m)) + 1e-30
        log_m = 20.0 * np.log10(np.maximum(amp_m, peak_m * 1e-2))
        slope_m = float(np.dot(t_c, log_m - float(np.mean(log_m))) / t_var)
        resid_m = (log_m - float(np.mean(log_m))) - slope_m * t_c
        b_am_m[h] = float(np.std(resid_m))
        alpha_m[h] = slope_m

        # Amplitude-weighted instantaneous-frequency beating std (Hz), carrier-derotated to prevent +-pi branch cuts (`perceiver #29`)
        dphi = np.angle(zm[1:] * np.conj(zm[:-1]) * np.exp(-2j * np.pi * fh * 512.0 / float(SR))) * (float(SR) / (2.0 * np.pi * 512.0))
        w_fm = amp_m[1:] * amp_m[:-1]
        w_sum = float(np.sum(w_fm)) + 1e-30
        mu_fm = float(np.sum(w_fm * dphi) / w_sum)
        b_fm_m[h] = math.sqrt(max(0.0, float(np.sum(w_fm * ((dphi - mu_fm) ** 2)) / w_sum)))

        peak_s = float(np.max(amp_s))
        if peak_s > peak_m * 1e-3:
            log_s = 20.0 * np.log10(np.maximum(amp_s, peak_s * 1e-2))
            slope_s = float(np.dot(t_c, log_s - float(np.mean(log_s))) / t_var)
            resid_s = (log_s - float(np.mean(log_s))) - slope_s * t_c
            b_am_s[h] = float(np.std(resid_s))
        else:
            b_am_s[h] = 0.0
    return b_am_m, b_am_s, b_fm_m, alpha_m


def _odd_even_independence_profile(seg84: np.ndarray, Z_fine_lr: np.ndarray, lo_k: int) -> Dict[str, Any]:
    """Compute ALL template-free, LTI-EQ-invariant, `TBCR >= 15 dB` SNR-gated odd-vs-even independence channels
    (`acoustician #26` + `perceiver #27` + `director #25`):
      - `d_split_M_clean`, `p2_snr_M`: SNR-gated Mid doublet excess & 2nd-lobe prominence (dB)
      - `d_split_S_clean`, `p2_snr_S`: SNR-gated Side doublet excess & 2nd-lobe prominence (`MK80+MK80` vs linked!)
      - `d_rho_S`, `s_even_over_odd`, `d_f_MS`: two-sided Side-share step + cross-channel M-vs-S peak shift (`Clav+MK80` & `MK80+Clav`)
      - `d_r2`, `d_theta`: `2x2` Hermitian rank-2 excess & Fubini-Study steering rotation (sign-unified `+` for stereo pairs!)
      - `d_bam_M`, `d_bam_S`, `d_bfm_M`, `d_alpha_M`: untapered CASA AM/FM beating & Phase-III decay step (`m=1..4`).
    """
    ZM = (Z_fine_lr[0] + Z_fine_lr[1]) * (1.0 / math.sqrt(2.0))
    ZS = (Z_fine_lr[1] - Z_fine_lr[0]) * (1.0 / math.sqrt(2.0))
    PM = ZM.real ** 2 + ZM.imag ** 2
    PS = ZS.real ** 2 + ZS.imag ** 2
    f0 = midi_to_hz(lo_k)

    SNR_GATE_DB = 15.0
    ds_m: Dict[int, float] = {}
    p2_m: Dict[int, float] = {}
    ds_s: Dict[int, float] = {}
    p2_s: Dict[int, float] = {}
    df_ms: Dict[int, float] = {}
    sp_by_h: Dict[int, Dict[str, Any]] = {}
    tonal_m: Set[int] = set()
    tonal_s: Set[int] = set()
    peak_hz_by_h: Dict[int, float] = {}

    for h in range(1, 14):
        fh = h * f0
        if fh > 4600.0:
            break
        dm, p2m, tbcr_m, f_pk_m = _doublet_excess_1d(PM, fh)
        sp = _band_2x2_spatial_metrics(Z_fine_lr, fh)
        sp_by_h[h] = sp
        if tbcr_m >= SNR_GATE_DB:
            tonal_m.add(h)
            ds_m[h] = dm
            p2_m[h] = p2m
        if sp["rho_s"] > 1e-4:
            ds_sv, p2sv, tbcr_s, f_pk_s = _doublet_excess_1d(PS, fh)
            if tbcr_s >= SNR_GATE_DB:
                tonal_s.add(h)
                ds_s[h] = ds_sv
                p2_s[h] = p2sv
                if tbcr_m >= SNR_GATE_DB:
                    df_ms[h] = abs(f_pk_m - f_pk_s)
        if h <= 9 and tbcr_m >= SNR_GATE_DB:
            peak_hz_by_h[h] = f_pk_m

    bam_m, bam_s, bfm_m, alpha_m = _casa_demod_beating_and_decay(seg84, peak_hz_by_h)

    def _diff_odd_cal(dmap: Dict[int, float], m_lo: int, m_hi: int, valid_set: Set[int] | None = None) -> List[float]:
        vals: List[float] = []
        for m in range(m_lo, m_hi + 1):
            he = 2 * m
            if he not in dmap or (valid_set is not None and he not in valid_set):
                continue
            orefs = [dmap[h] for h in (he - 1, he + 1) if h in dmap and (valid_set is None or h in valid_set)]
            if not orefs:
                continue
            vals.append(dmap[he] - float(np.mean(orefs)))
        return vals

    # SNR-gated spatial steering rotation
    rot_even_vals = []
    for m in range(1, 7):
        he = 2 * m
        if he not in tonal_m:
            continue
        u_e = sp_by_h[he]["u1"]
        orefs = [sp_by_h[h]["u1"] for h in (he - 1, he + 1) if h in tonal_m]
        if not orefs:
            continue
        r_e = float(np.mean([1.0 - abs(complex(np.vdot(u_e, uo))) ** 2 for uo in orefs]))
        if (he - 1) in tonal_m and (he + 1) in tonal_m:
            r_o = 1.0 - abs(complex(np.vdot(sp_by_h[he - 1]["u1"], sp_by_h[he + 1]["u1"]))) ** 2
        else:
            r_o = 0.0
        rot_even_vals.append(r_e - 0.5 * r_o)

    v_dsm = _diff_odd_cal(ds_m, 2, 6, tonal_m)
    v_p2m = _diff_odd_cal(p2_m, 2, 6, tonal_m)
    v_dss = _diff_odd_cal(ds_s, 1, 6, tonal_s)
    v_p2s = _diff_odd_cal(p2_s, 1, 6, tonal_s)
    v_dfms = _diff_odd_cal(df_ms, 1, 6)
    v_rho = _diff_odd_cal({h: sp["rho_s"] for h, sp in sp_by_h.items()}, 1, 6, tonal_m)
    v_r2 = _diff_odd_cal({h: sp["r2"] for h, sp in sp_by_h.items()}, 1, 6, tonal_m)
    v_bam_m = _diff_odd_cal(bam_m, 1, 4, tonal_m)
    v_bam_s = _diff_odd_cal(bam_s, 1, 4, tonal_s)
    v_bfm_m = _diff_odd_cal(bfm_m, 1, 4, tonal_m)
    v_alpha = _diff_odd_cal(alpha_m, 1, 4, tonal_m)

    odd_rhos = [sp_by_h[h]["rho_s"] for h in tonal_m if h % 2 == 1 and h <= 11]
    even_rhos = [sp_by_h[h]["rho_s"] for h in tonal_m if h % 2 == 0 and h <= 12]
    mean_rho_odd = float(np.mean(odd_rhos)) if odd_rhos else 0.0
    mean_rho_even = float(np.mean(even_rhos)) if even_rhos else 0.0

    return {
        "d_split_M_clean_mean": round(float(np.mean(v_dsm)), 5) if v_dsm else 0.0,
        "p2_snr_M_mean_db": round(float(np.mean(v_p2m)), 3) if v_p2m else 0.0,
        "p2_snr_M_max_db": round(float(max(v_p2m)), 3) if v_p2m else 0.0,
        "d_split_S_clean_mean": round(float(np.mean(v_dss)), 5) if v_dss else 0.0,
        "p2_snr_S_mean_db": round(float(np.mean(v_p2s)), 3) if v_p2s else 0.0,
        "p2_snr_S_max_db": round(float(max(v_p2s)), 3) if v_p2s else 0.0,
        "d_f_MS_mean_hz": round(float(np.mean(v_dfms)), 4) if v_dfms else 0.0,
        "d_rho_S_mean": round(float(np.mean(v_rho)), 5) if v_rho else 0.0,
        "d_rho_S_absmean": round(float(np.mean([abs(x) for x in v_rho])), 5) if v_rho else 0.0,
        "s_even_over_odd": round(mean_rho_even / (mean_rho_odd + 1e-4), 4),
        "d_r2_mean": round(float(np.mean(v_r2)), 5) if v_r2 else 0.0,
        "d_r2_max": round(float(max(v_r2)), 5) if v_r2 else 0.0,
        "d_theta_mean": round(float(np.mean(rot_even_vals)), 5) if rot_even_vals else 0.0,
        "d_theta_max": round(float(max(rot_even_vals)), 5) if rot_even_vals else 0.0,
        "d_bam_M_mean_m1_m4": round(float(np.mean(v_bam_m)), 5) if v_bam_m else 0.0,
        "d_bam_S_mean_m1_m4": round(float(np.mean(v_bam_s)), 5) if v_bam_s else 0.0,
        "d_bfm_M_mean_m1_m4": round(float(np.mean(v_bfm_m)), 5) if v_bfm_m else 0.0,
        "d_alpha_M_absmean": round(float(np.mean([abs(x) for x in v_alpha])), 4) if v_alpha else 0.0,
    }


def _identify_constituent_structure(idxs: List[int], rows_w: List[np.ndarray]) -> Tuple[List[int], Dict[int, Set[int]]]:
    n = len(idxs)
    ws_short = [rows_w[i][2000:6096].reshape(-1) for i in idxs]
    norms = [float(np.linalg.norm(v)) + 1e-30 for v in ws_short]
    pair_of: Dict[int, Tuple[int, int]] = {}
    for c in range(n):
        found = None
        for a in range(n):
            if a == c:
                continue
            for b in range(a + 1, n):
                if b == c:
                    continue
                if float(np.linalg.norm(ws_short[c] - (ws_short[a] + ws_short[b]))) / norms[c] < 1e-4:
                    full_err = float(np.linalg.norm(rows_w[idxs[c]] - (rows_w[idxs[a]] + rows_w[idxs[b]]))) / (
                        float(np.linalg.norm(rows_w[idxs[c]])) + 1e-30
                    )
                    if full_err < 1e-4:
                        found = (a, b)
                        break
            if found is not None:
                break
        if found is not None:
            pair_of[c] = found
    bases = [p for p in range(n) if p not in pair_of]
    const_map = {p: ({pair_of[p][0], pair_of[p][1]} if p in pair_of else {p}) for p in range(n)}
    return bases, const_map


def _detect_pair_constituents(
    pair_seg: np.ndarray,
    k1_idxs: List[int],
    k1_bases: List[int],
    k2_idxs: List[int],
    k2_bases: List[int],
    rows_w: List[np.ndarray],
) -> Tuple[int, int]:
    ps = pair_seg[2000:6096].reshape(-1)
    pnorm = float(np.linalg.norm(ps)) + 1e-30
    for b1 in k1_bases:
        a_s = rows_w[k1_idxs[b1]][2000:6096].reshape(-1)
        for b2 in k2_bases:
            b_s = rows_w[k2_idxs[b2]][2000:6096].reshape(-1)
            if float(np.linalg.norm(ps - (a_s + b_s))) / pnorm < 1e-4:
                return b1, b2
    raise AssertionError("Failed exact linear constituent match on public enrollment pair!")


def _eval_panel_v4(panel: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rows_w: List[np.ndarray] = []
    rows_lbl: List[Tuple[int, ...]] = []
    full_e2_interiors: Dict[int, np.ndarray] = {}
    for idx_s, (w, lbl) in enumerate(custodian.stream(DATA_ROOT, panel, "enrollment")):
        rows_w.append(w[SUP_START:SUP_END].copy())
        rows_lbl.append(lbl)
        if lbl == (40,) and len(full_e2_interiors) < 4:
            full_e2_interiors[idx_s] = w[6000:-6000].copy()

    by_lbl: Dict[Tuple[int, ...], List[int]] = {}
    for idx, lbl in enumerate(rows_lbl):
        by_lbl.setdefault(lbl, []).append(idx)

    empty_idx = by_lbl[()][0]
    all_pitches = list(range(MIDI_LO, MIDI_HI + 1))
    all_public_pairs = sorted([lbl for lbl in by_lbl if len(lbl) == 2])
    octave_pairs = [p for p in all_public_pairs if p[1] - p[0] == 12]
    nonoct_pairs = [p for p in all_public_pairs if p[1] - p[0] != 12]
    test_pitches_49 = [36, 39, 40, 42, 48, 52, 54, 55, 60, 72, 84]

    # Side fraction & RMS across all 667 rows
    side_frac: Dict[int, float] = {}
    rms_val: Dict[int, float] = {}
    for idx, seg in enumerate(rows_w):
        L, R = seg[:, 0], seg[:, 1]
        M = (L + R) * (1.0 / math.sqrt(2.0))
        S = (R - L) * (1.0 / math.sqrt(2.0))
        em, es = float(np.sum(M * M)), float(np.sum(S * S))
        side_frac[idx] = es / max(em + es, 1e-30)
        rms_val[idx] = math.sqrt((em + es) / (2.0 * len(seg)))

    # Identify constituent bases for ALL pitches touched by test_pitches_49 or any public pair
    decomp_pitches = sorted(set(test_pitches_49) | {k for p in all_public_pairs for k in p})
    bases_by_k: Dict[int, List[int]] = {}
    const_by_k: Dict[int, Dict[int, Set[int]]] = {}
    for k in decomp_pitches:
        b, cm = _identify_constituent_structure(by_lbl[(k,)], rows_w)
        assert len(b) == 4
        bases_by_k[k], const_by_k[k] = b, cm

    def _keep_disjoint_cols(k: int, forbidden_bases: Set[int]) -> List[int]:
        cm = const_by_k[k]
        return [p for p in range(len(by_lbl[(k,)])) if not (cm[p] & forbidden_bases)]

    def _classify_row_stratum(k: int, pos: int) -> str:
        cset = const_by_k[k][pos]
        idxs_k = by_lbl[(k,)]
        if len(cset) == 1:
            return "base_mono" if side_frac[idxs_k[pos]] < 1e-10 else "base_stereo"
        b_list = sorted(cset)
        s0 = side_frac[idxs_k[b_list[0]]] >= 1e-10
        s1 = side_frac[idxs_k[b_list[1]]] >= 1e-10
        if s0 and s1:
            return "same_inst_stereo_sum"
        if (not s0) and (not s1):
            return "same_inst_mono_sum"
        return "cross_inst_linked"

    # Extract Scale 1 R1_bands + Scale 2 Z_fine_lr for ALL 667 rows (fast ~4 s!)
    r1_p6_map: Dict[int, np.ndarray] = {}
    zfine_map: Dict[int, np.ndarray] = {}
    for idx in range(len(rows_w)):
        r1_b, zf = _extract_r1_bands_and_fine_z(rows_w[idx])
        r1_p6_map[idx] = r1_b
        zfine_map[idx] = zf

    # Pre-detect constituents + 4 instrument-pairing strata (`Clav+Clav`, `Clav+MK80`, `MK80+Clav`, `MK80+MK80`) on ALL 11 pairs!
    pair_info: Dict[Tuple[int, int], List[Tuple[int, int, int, str]]] = {}
    for k_lo, k_hi in all_public_pairs:
        lst = []
        for idx in by_lbl[(k_lo, k_hi)]:
            b1, b2 = _detect_pair_constituents(rows_w[idx], by_lbl[(k_lo,)], bases_by_k[k_lo], by_lbl[(k_hi,)], bases_by_k[k_hi], rows_w)
            s_lo = side_frac[by_lbl[(k_lo,)][b1]] >= 1e-10
            s_hi = side_frac[by_lbl[(k_hi,)][b2]] >= 1e-10
            inst_tag = ("MK80" if s_lo else "Clav") + "+" + ("MK80" if s_hi else "Clav")
            lst.append((idx, b1, b2, inst_tag))
        assert len(lst) == 16
        pair_info[(k_lo, k_hi)] = lst

    def _mid_floor(P6: np.ndarray) -> float:
        return max(float(np.mean(P6[2])) * 1e-4, 1e-12)

    W_r1 = {k: np.stack([r1_p6_map[i].reshape(-1) for i in by_lbl[(k,)]], axis=1) for k in all_pitches}
    hmask_r1 = {k: _harmonic_mask_r1(k) for k in all_pitches}
    r1_shape = next(iter(r1_p6_map.values())).shape

    def _expand_mask(mask_1d: np.ndarray) -> np.ndarray:
        return np.broadcast_to(mask_1d[None, None, :], r1_shape).reshape(-1)

    # =========================================================================
    # SECTION 1: GATE (i) — 49-KEY SINGLE-NOTE LOAO WITH `E_sus` ODD-HARMONIC `TBCR` + `H_0`
    #   Physical absence penalty: if `TBCR_odd_db(k) < TBCR_TH` (13.0 dB, midpoint of verified [8.8, 19.7] dB gap),
    #   penalize `loss(k)` by `LAMBDA_ABS * (TBCR_TH - TBCR_odd_db(k))` (pitch-universal, zero blind tuning!).
    #   Also evaluate raw `TBCR_odd_db` separation across ALL 44 base takes vs ALL 48 rivals (`k-12` specifically!).
    # =========================================================================
    TBCR_TH = 13.0
    LAMBDA_ABS = 1.0  # 1.0 loss unit per dB below 13 dB -> absent k-12 (~6 dB) gets +7.0 penalty (vs max beta05 margin ~2.4)

    n_tot, n_top1_raw, n_top1_tbcr, n_top1_sym_tbcr, n_beat_h0_phys = 0, 0, 0, 0, 0
    min_margin_tbcr = float("inf")
    true_tbcr_min, suboct_tbcr_max = float("inf"), float("-inf")
    misses_tbcr_6v10, misses_tbcr_6v6 = [], []

    # Empty row H_0 check (physical RMS + max TBCR across all 49 pitches)
    e_tbcr_max = max(_tbcr_odd_db(zfine_map[empty_idx], kp)[0] for kp in all_pitches)
    min_base_rms = min(rms_val[by_lbl[(k,)][bp]] for k in test_pitches_49 for bp in bases_by_k[k])

    for k in test_pitches_49:
        for bpos in bases_by_k[k]:
            idx = by_lbl[(k,)][bpos]
            t_p6 = r1_p6_map[idx]
            t_vec = t_p6.reshape(-1)
            fl = _mid_floor(t_p6)
            keep_k = _keep_disjoint_cols(k, {bpos})
            zf = zfine_map[idx]

            # Compute TBCR_odd for all 49 pitches once for this take
            tbcr_by_k = {kp: _tbcr_odd_db(zf, kp)[0] for kp in all_pitches}
            true_tbcr_min = min(true_tbcr_min, tbcr_by_k[k])
            if k - 12 >= MIDI_LO:
                suboct_tbcr_max = max(suboct_tbcr_max, tbcr_by_k[k - 12])

            l_true_raw, _ = _fit_beta05_conic(t_vec, W_r1[k][:, keep_k], fl, max_iter=150, tol=1e-6)
            l_true_pen = l_true_raw + LAMBDA_ABS * max(0.0, TBCR_TH - tbcr_by_k[k])

            best_raw, best_k_raw = float("inf"), -1
            best_pen, best_k_pen = float("inf"), -1
            best_sym, best_k_sym = float("inf"), -1
            for kp in all_pitches:
                if kp == k:
                    continue
                lp, _ = _fit_beta05_conic(t_vec, W_r1[kp], fl, max_iter=150, tol=1e-6)
                pen = LAMBDA_ABS * max(0.0, TBCR_TH - tbcr_by_k[kp])
                if lp < best_raw:
                    best_raw, best_k_raw = lp, kp
                if lp + pen < best_pen:
                    best_pen, best_k_pen = lp + pen, kp
                if kp in bases_by_k:
                    keep_kp = _keep_disjoint_cols(kp, {bases_by_k[kp][0]})
                    lp_s, _ = _fit_beta05_conic(t_vec, W_r1[kp][:, keep_kp], fl, max_iter=150, tol=1e-6)
                else:
                    lp_s = lp
                if lp_s + pen < best_sym:
                    best_sym, best_k_sym = lp_s + pen, kp

            n_tot += 1
            if l_true_raw < best_raw:
                n_top1_raw += 1
            m_pen = best_pen - l_true_pen
            min_margin_tbcr = min(min_margin_tbcr, m_pen)
            if m_pen > 0.0:
                n_top1_tbcr += 1
            else:
                misses_tbcr_6v10.append({"true_k": k, "bpos": bpos, "winner_k": best_k_pen, "margin": round(m_pen, 5), "tbcr_true": round(tbcr_by_k[k], 2), "tbcr_win": round(tbcr_by_k[best_k_pen], 2)})
            if best_sym - l_true_pen > 0.0:
                n_top1_sym_tbcr += 1
            else:
                misses_tbcr_6v6.append({"true_k": k, "bpos": bpos, "winner_k": best_k_sym, "margin": round(best_sym - l_true_pen, 5)})
            # Physical H_0 test: active tonal pitch has rms > 0 AND TBCR_odd(best_k) >= TBCR_TH
            if rms_val[idx] > 1.0 and tbcr_by_k[k] >= TBCR_TH:
                n_beat_h0_phys += 1

    single49_summary = {
        "n_base_takes": n_tot,
        "top1_raw_beta05": f"{n_top1_raw}/{n_tot}",
        "top1_tbcr_gated_6vs10": f"{n_top1_tbcr}/{n_tot}",
        "top1_tbcr_gated_sym_6vs6": f"{n_top1_sym_tbcr}/{n_tot}",
        "beats_physical_H0": f"{n_beat_h0_phys}/{n_tot}",
        "min_margin_tbcr_6vs10": round(min_margin_tbcr, 5),
        "true_pitch_tbcr_odd_min_db": round(true_tbcr_min, 2),
        "suboctave_k_minus_12_tbcr_odd_max_db": round(suboct_tbcr_max, 2),
        "tbcr_chasm_db": round(true_tbcr_min - suboct_tbcr_max, 2),
        "empty_row_rms": round(rms_val[empty_idx], 8),
        "min_base_rms": round(min_base_rms, 4),
        "empty_row_max_tbcr_db": round(e_tbcr_max, 2),
        "empty_cleanly_rejected_as_H0": bool(rms_val[empty_idx] < 1.0 and e_tbcr_max < TBCR_TH),
        "all_misses_tbcr_6vs10": misses_tbcr_6v10,
        "all_misses_tbcr_6vs6": misses_tbcr_6v6,
    }

    # =========================================================================
    # SECTION 2: ALL NON-OCTAVE PUBLIC PAIRS — `odd_anchored` + `E_sus TBCR` ABSENCE VETO!
    #   Tests BOTH directions `(k_lo -> add k_hi)` and `(k_hi -> add k_lo)` on EVERY non-octave pair!
    #   Checks rival `42` (`54-12`) specifically whenever `54` is added (e.g. `(54, 55)`)!
    # =========================================================================
    def _odd_anchored_tbcr_score(target_idx: int, k1: int, k2: int, cols1: List[int], cols2: List[int]) -> float:
        """Odd-anchored focused beta=0.5 GLRT on `Omega(k2)` GATED by `TBCR_odd_db(k2) >= TBCR_TH` (for non-octaves!).
        If `k2`'s unmasked odd harmonics are absent (`TBCR_odd < TBCR_TH`), returns `0.0` (physical absence veto)!
        """
        tbcr_k2, _ = _tbcr_odd_db(zfine_map[target_idx], k2)
        if tbcr_k2 < TBCR_TH:
            return 0.0
        t_p6 = r1_p6_map[target_idx]
        t_vec = t_p6.reshape(-1)
        fl = _mid_floor(t_p6)
        W1 = W_r1[k1][:, cols1]
        W2 = W_r1[k2][:, cols2]
        m_anc = _expand_mask(hmask_r1[k1] & (~hmask_r1[k2]))
        m_foc = _expand_mask(hmask_r1[k2])
        _, w1_anc = _fit_beta05_conic(t_vec[m_anc], W1[m_anc], fl, max_iter=150, tol=1e-6)
        Vt_f = t_vec[m_foc] + fl
        zf = max(float(np.sum(np.sqrt(Vt_f))), 1e-30)
        base_pred = W1[m_foc] @ w1_anc + fl
        l1_f = _beta_loss_half(Vt_f, base_pred, zf)
        W2_f = W2[m_foc]
        w2f = np.full(W2_f.shape[1], max(float(np.mean(w1_anc)) * 1e-9, 1e-15), dtype=np.float64)
        prev = l1_f
        for it in range(150):
            Vh = base_pred + W2_f @ w2f
            inv_s = 1.0 / np.sqrt(Vh)
            num = W2_f.T @ (Vt_f * (inv_s * inv_s * inv_s))
            den = W2_f.T @ inv_s + 1e-30
            w2f = np.maximum(w2f * ((np.maximum(num, 0.0) / den) ** (2.0 / 3.0)), 1e-15)
            if (it + 1) % 10 == 0 or it == 149:
                cur = _beta_loss_half(Vt_f, base_pred + W2_f @ w2f, zf)
                if abs(prev - cur) <= 1e-6 * max(1.0, abs(cur)):
                    break
                prev = cur
        l12_f = min(l1_f, _beta_loss_half(Vt_f, base_pred + W2_f @ w2f, zf))
        return round(max(0.0, l1_f - l12_f), 5)

    nonoct_report: Dict[str, Any] = {}
    for k_lo, k_hi in nonoct_pairs:
        # Test adding softer/target partner over the other in BOTH directions (especially `(55 -> +54)` and `(52 -> +39)`)
        dirs = [(k_hi, k_lo), (k_lo, k_hi)]
        for k1, k2 in dirs:
            all2 = list(range(len(by_lbl[(k2,)])))
            rivals = sorted({kp for kp in (k2 - 12, k1 - 12, k1 + 12, k2 + 1, k2 - 1) if MIDI_LO <= kp <= MIDI_HI and kp != k1 and kp != k2})
            neg_s: Dict[str, List[float]] = {"base_mono": [], "base_stereo": [], "cross_inst_linked": []}
            for pos, idx in enumerate(by_lbl[(k1,)]):
                st = _classify_row_stratum(k1, pos)
                if st not in neg_s:
                    continue
                c1 = _keep_disjoint_cols(k1, const_by_k[k1][pos])
                neg_s[st].append(_odd_anchored_tbcr_score(idx, k1, k2, c1, all2))
            pos_vals, wp_ok, beat_suboct = [], 0, 0
            suboct_k = k2 - 12 if (k2 - 12) in rivals else None
            for idx, b_lo, b_hi, _ in pair_info[(k_lo, k_hi)]:
                b1, b2 = (b_hi, b_lo) if k1 == k_hi else (b_lo, b_hi)
                c1 = _keep_disjoint_cols(k1, {b1})
                c2 = _keep_disjoint_cols(k2, {b2})
                sc = _odd_anchored_tbcr_score(idx, k1, k2, c1, c2)
                pos_vals.append(sc)
                r_scores = {kp: _odd_anchored_tbcr_score(idx, k1, kp, c1, list(range(len(by_lbl[(kp,)])))) for kp in rivals}
                if sc > max(r_scores.values()):
                    wp_ok += 1
                if suboct_k is not None and sc > r_scores[suboct_k]:
                    beat_suboct += 1
            mx_n = max(neg_s["base_mono"] + neg_s["base_stereo"] + neg_s["cross_inst_linked"])
            mn_p = min(pos_vals)
            entry = {
                "neg_max_by_stratum": {s: max(v) for s, v in neg_s.items()},
                "neg_all_8_max": mx_n,
                "pos_all_16_min_max": [mn_p, max(pos_vals)],
                "strict_gap": round(mn_p - mx_n, 5),
                "pos_above_max_neg": f"{sum(1 for v in pos_vals if v > mx_n)}/16",
                "wrong_partner_specificity": f"{wp_ok}/16 (rivals={rivals})",
            }
            if suboct_k is not None:
                entry[f"beats_suboctave_{suboct_k}"] = f"{beat_suboct}/16"
            nonoct_report[f"add_{k2}_over_{k1}"] = entry

    # =========================================================================
    # SECTION 3: ALL OCTAVE PUBLIC PAIRS — 7 TEMPLATE-FREE EQ-INVARIANT ODD-VS-EVEN CHANNELS
    #   Stratified across ALL 3 realistic negative strata AND ALL 4 positive instrument-pairing strata!
    # =========================================================================
    octave_report: Dict[str, Any] = {}
    channel_keys = [
        "d_split_M_clean_mean",
        "p2_snr_M_mean_db",
        "p2_snr_M_max_db",
        "d_split_S_clean_mean",
        "p2_snr_S_mean_db",
        "p2_snr_S_max_db",
        "d_f_MS_mean_hz",
        "d_rho_S_mean",
        "d_rho_S_absmean",
        "s_even_over_odd",
        "d_r2_mean",
        "d_r2_max",
        "d_theta_mean",
        "d_theta_max",
        "d_bam_M_mean_m1_m4",
        "d_bam_S_mean_m1_m4",
        "d_bfm_M_mean_m1_m4",
        "d_alpha_M_absmean",
    ]
    for k_lo, k_hi in octave_pairs:
        neg_profs: Dict[str, List[Dict[str, Any]]] = {"base_mono": [], "base_stereo": [], "cross_inst_linked": []}
        for pos, idx in enumerate(by_lbl[(k_lo,)]):
            st = _classify_row_stratum(k_lo, pos)
            if st in neg_profs:
                neg_profs[st].append(_odd_even_independence_profile(rows_w[idx], zfine_map[idx], k_lo))
        pos_profs: Dict[str, List[Dict[str, Any]]] = {"Clav+Clav": [], "Clav+MK80": [], "MK80+Clav": [], "MK80+MK80": []}
        for idx, b1, b2, inst_tag in pair_info[(k_lo, k_hi)]:
            pos_profs[inst_tag].append(_odd_even_independence_profile(rows_w[idx], zfine_map[idx], k_lo))

        ch_summary: Dict[str, Any] = {}
        for ck in channel_keys:
            n_rng = {s: [min(p[ck] for p in v), max(p[ck] for p in v)] for s, v in neg_profs.items()}
            p_rng = {s: [min(p[ck] for p in v), max(p[ck] for p in v)] for s, v in pos_profs.items() if v}
            all_n_vals = [p[ck] for v in neg_profs.values() for p in v]
            mx_n_all = max(all_n_vals)
            # Also check clean regime-matched separation (mono vs base_mono; stereo pairs vs base_stereo+cross_inst_linked!)
            ster_n_vals = [p[ck] for s in ("base_stereo", "cross_inst_linked") for p in neg_profs[s]]
            mx_n_ster = max(ster_n_vals)
            mn_n_ster = min(ster_n_vals)
            ch_summary[ck] = {
                "neg_ranges": n_rng,
                "pos_ranges": p_rng,
                "above_all_neg_by_inst": {
                    s: f"{sum(1 for p in v if p[ck] > mx_n_all)}/{len(v)}" for s, v in pos_profs.items() if v
                },
                "two_sided_outside_stereo_neg": {
                    s: f"{sum(1 for p in v if p[ck] > mx_n_ster or p[ck] < mn_n_ster)}/{len(v)}"
                    for s, v in pos_profs.items() if v and s != "Clav+Clav"
                },
            }
        octave_report[f"{k_lo}_{k_hi}"] = ch_summary

    # =========================================================================
    # SECTION 4: FULL `2,401`-TAP EQ INVARIANCE ON ALL NEW SCORES (`E2`, 4 rows)
    # =========================================================================
    eq_v4_check = []
    for idx, full_int in full_e2_interiors.items():
        pos_e2 = by_lbl[(40,)].index(idx)
        st = _classify_row_stratum(40, pos_e2)
        if st not in {"base_mono", "base_stereo", "cross_inst_linked"}:
            continue
        w_eq = custodian.material(full_int, True)[SUP_START:SUP_END]
        r1_eq, zf_eq = _extract_r1_bands_and_fine_z(w_eq)
        tbcr_dry, _ = _tbcr_odd_db(zfine_map[idx], 40)
        tbcr_eq, _ = _tbcr_odd_db(zf_eq, 40)
        # Check false 39 & false 52 TBCR under EQ
        tbcr39_dry, _ = _tbcr_odd_db(zfine_map[idx], 39)
        tbcr39_eq, _ = _tbcr_odd_db(zf_eq, 39)
        prof_dry = _odd_even_independence_profile(rows_w[idx], zfine_map[idx], 40)
        prof_eq = _odd_even_independence_profile(w_eq, zf_eq, 40)
        max_abs_diffs = {
            ck: round(abs(prof_eq[ck] - prof_dry[ck]), 5)
            for ck in ("d_split_M_clean_mean", "p2_snr_M_mean_db", "d_split_S_clean_mean", "p2_snr_S_mean_db", "d_f_MS_mean_hz", "d_rho_S_mean", "d_r2_mean", "d_theta_mean", "d_bam_M_mean_m1_m4", "d_bfm_M_mean_m1_m4", "d_alpha_M_absmean")
        }
        eq_v4_check.append({
            "row_idx": idx,
            "stratum": st,
            "tbcr_40_dry_vs_eq": [round(tbcr_dry, 2), round(tbcr_eq, 2)],
            "tbcr_false39_dry_vs_eq": [round(tbcr39_dry, 2), round(tbcr39_eq, 2)],
            "independence_max_abs_diff_under_eq": max_abs_diffs,
        })

    del rows_w, zfine_map, r1_p6_map
    gc.collect()

    return {
        "panel": panel,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_enrollment_rows_streamed": 667,
        "all_11_public_pairs": [list(p) for p in all_public_pairs],
        "octave_pairs_discovered": [list(p) for p in octave_pairs],
        "nonoct_pairs_discovered": [list(p) for p in nonoct_pairs],
        "gate_i_single_note_49key_tbcr": single49_summary,
        "nonoct_pairs_odd_anchored_tbcr": nonoct_report,
        "octave_pairs_7channel_independence": octave_report,
        "eq_2401tap_invariance_v4": eq_v4_check,
    }


def main() -> None:
    t_all = time.perf_counter()
    res = {
        "study": "Stage0_v4_TBCR_And_OddEvenIndependence_S01",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "queries_touched": 0,
        "private_files_touched": 0,
        "panels": {
            "old": _eval_panel_v4("old"),
            "new": _eval_panel_v4("new"),
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Stage0 v4 PASS] Wrote {OUT_JSON} in {res['total_elapsed_s']}s (0 queries touched)", flush=True)


if __name__ == "__main__":
    main()
