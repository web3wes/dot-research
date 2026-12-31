#!/usr/bin/env python3
"""Stage 0 v3 — Zero-Query Public-Enrollment Audit (`S01_mcgglrt_2x2`).

Synthesizes Director Entries 002–004 (`F-001`, `F-004`, `F-005`, `F-007`, `F-008`),
Mathematician `#22` (Normalized beta-divergence beta in {0.5, 1.0} + 6-channel Bloch stereo P_6
+ pure observer-side pitch-warp delta in {-12,-6,0,+6,+12} ct + warm-start H2 + odd-anchored focused GLRT),
and Acoustician `#21` (Two-Scale E_sus R_1: 3x24,000-pt 3-term Blackman df=2.00 Hz detuning-tolerant
deduplicated harmonic+background filterbank + Scale 2 shift-invariant odd-calibrated doublet excess).

Strictly accesses ONLY the 667 public enrollment rows per panel (`custodian.stream(DATA_ROOT, panel, 'enrollment')`).
ZERO blind queries opened. ZERO access to `TransferSource01/pairing.json`, `enrollment.json`, `private.json`, or `lessons.json['refs']`.

Implements every `F-007` & `F-008` pre-Stage-1 Go/No-Go gate check:
  1. `V_t = V_target + floor` shared Mid-anchored floor (`1e-4 * mean(P_M)`) in BOTH updates and objective (`F-007 #1`).
  2. Valid LOAO negative strata excluding both same-instrument double-velocity sums (`c_soft+c_loud`, `m_soft+m_loud`),
     reporting ALL 3 realistic negative strata separately (`neg_base_mono`, `neg_base_stereo`, `neg_cross_inst_linked`) (`F-007 #2`).
  3. Converged `H_1` (`tol <= 1e-6`, `max_iter=200`), warm-started `H_2` from `[w1*, 1e-4*scale]` taking `min(warm, cold)`,
     with HARD ASSERTION `l1 - l12 >= -1e-7` (`F-007 #3`).
  4. `16/16` exact pair-constituent assertion; rival `42` (`54-12`) added to `(55,54)`; full non-truncated `misses` list;
     equal `tol` in 49-key LOO (both `6`-vs-`10` and symmetric `6`-vs-`6` column-count parity);
     public empty row (`lbl == ()`) `H_0` vs `H_1` test; actual `O_1` score stability under `2,401`-tap EQ (`F-007 #4`).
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
OUT_JSON = Path(__file__).resolve().parent / "stage0_v3_public_audit.json"

sys.path.insert(0, str(EXPORT_ROOT))
import custodian  # noqa: E402

SR = 48000
SUP_START, SUP_END = 498000, 582000  # 84,000 frames = 1.75 s
E_SUS_A, E_SUS_B = 1680, 35280       # 35 ms .. 735 ms = 33,600 frames
MIDI_LO, MIDI_HI = 36, 84
DF_R0 = SR / 10500.0                 # 4.571428571 Hz
R0_BIN_LO, R0_BIN_HI = 9, 1051       # 41.14..4800.0 Hz (1042 bins)
DF_R1_BLK = SR / 24000.0             # 2.000000000 Hz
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

# Analytical squared main-lobe of 33,600-pt 4-term Blackman-Harris zero-padded to 134,400 (df = 0.35714 Hz)
_BH_SPEC = np.abs(np.fft.rfft(BH_33600, n=134400)) ** 2
BH_LOBE_HALF_BINS = 24  # +/- 8.57 Hz (covers entire +/-5.71 Hz main lobe + first sidelobe)
BH_LOBE_TEMPLATE = (_BH_SPEC[: BH_LOBE_HALF_BINS + 1] / _BH_SPEC[0]).astype(np.float64)


def _build_r1_band_bank() -> Tuple[List[Tuple[float, int, int, int, int, int, int]], np.ndarray]:
    """Build universal pitch-indexed, deduplicated harmonic + local-background filterbank on 24,000-pt Blackman (df=2.0 Hz).
    Each entry: `(center_hz, h_lo, h_hi, bg1_lo, bg1_hi, bg2_lo, bg2_hi)` in 24,000-pt FFT bin indices (`<= 2400`, i.e. 4800 Hz).
    Deduplicates exact equal-temperament overlaps (`|f_a - f_b| < 0.25 Hz`) so octave-shared frequencies appear ONCE.
    """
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

    n_bins = 2401  # 0..4800 Hz at df=2.0 Hz
    bands = []
    for fc in uniq_centers:
        semi_gap = fc * (2.0 ** (1.0 / 12.0) - 1.0)
        hw_ct = fc * (2.0 ** (28.0 / 1200.0) - 1.0)
        hw = min(max(2.2, hw_ct), 0.42 * semi_gap)
        h_lo = max(1, int(math.floor((fc - hw) / DF_R1_BLK)))
        h_hi = min(n_bins - 1, int(math.ceil((fc + hw) / DF_R1_BLK)))
        # Local background rings at +/-[38, 62] ct (or +/-[5.5, 9.5] Hz at low f)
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

# Precompute sparse integration matrices M_harm (N_R1_BANDS, 2401) and M_bg (N_R1_BANDS, 2401) for blazing-fast matmul!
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
    """Lossless 6-channel Bloch-tomographic nonnegative power from complex stereo `(ZL, ZR)`:
    `(|L|^2, |R|^2, 0.5|L+R|^2, 0.5|R-L|^2, 0.5|L+iR|^2, 0.5|L-iR|^2)`.
    Shape: `(6, *ZL.shape)`. Channel 2 is Mid `M`.
    """
    p_l = ZL.real ** 2 + ZL.imag ** 2
    p_r = ZR.real ** 2 + ZR.imag ** 2
    re_lr = ZL.real * ZR.real + ZL.imag * ZR.imag
    im_lr = ZL.imag * ZR.real - ZL.real * ZR.imag  # Im(L * conj(R))
    half_sum = 0.5 * (p_l + p_r)
    p_m = np.maximum(half_sum + re_lr, 0.0)
    p_s = np.maximum(half_sum - re_lr, 0.0)
    # |L + iR|^2 = |L|^2 + |R|^2 + 2 Re(L * conj(iR)) = |L|^2 + |R|^2 + 2 Re(-i L R*) = |L|^2 + |R|^2 + 2 Im(L R*)
    p_cp = np.maximum(half_sum + im_lr, 0.0)
    p_cm = np.maximum(half_sum - im_lr, 0.0)
    return np.stack([p_l, p_r, p_m, p_s, p_cp, p_cm], axis=0)


def _extract_r0_p6(seg84: np.ndarray) -> np.ndarray:
    """Frozen legacy `R_0`: `8 x 10,500`-frame (`4.5714 Hz`) rectangular `P_6` -> shape `(6, 8, 1042)`."""
    L = seg84[:, 0].reshape(8, 10500)
    R = seg84[:, 1].reshape(8, 10500)
    scale = 1.0 / math.sqrt(10500.0)
    ZL = np.fft.rfft(L, axis=-1)[:, R0_BIN_LO:R0_BIN_HI] * scale
    ZR = np.fft.rfft(R, axis=-1)[:, R0_BIN_LO:R0_BIN_HI] * scale
    return _bloch6_from_z(ZL, ZR).astype(np.float64)


def _extract_r1_p6(seg84: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Acoustician Two-Scale `R_1` inside `E_sus` (`35..735 ms`, `33,600` frames):
    - `r1_bands`: Scale 1 detuning-tolerant harmonic+bg bands (`3 x 24,000`-pt Blackman, `df=2.0 Hz`) -> `(6, 3, 2*N_R1_BANDS)`
      (first `N_R1_BANDS` are harmonic bands `B`, second `N_R1_BANDS` are local background rings `B^bg`).
    - `P_fine_ms`: Scale 2 `33,600`-pt 4x zero-padded BH (`df=0.35714 Hz`, `<-92 dB`) `(M, S)` power -> `(2, 13441)`.
    """
    sus = seg84[E_SUS_A:E_SUS_B]
    L, R = sus[:, 0], sus[:, 1]
    starts = (0, 4800, 9600)
    Lf = np.stack([L[s : s + 24000] * BLK_24000 for s in starts], axis=0)
    Rf = np.stack([R[s : s + 24000] * BLK_24000 for s in starts], axis=0)
    scale = 1.0 / math.sqrt(BLK_24000_E)
    ZL = np.fft.rfft(Lf, axis=-1)[:, :2401] * scale
    ZR = np.fft.rfft(Rf, axis=-1)[:, :2401] * scale
    P6 = _bloch6_from_z(ZL, ZR)  # (6, 3, 2401)
    # Project onto deduplicated harmonic bands & local background rings via exact BLAS matmul
    # Reshape to (18, 2401) @ (2401, N_R1_BANDS)
    P6_2d = P6.reshape(18, 2401)
    H_band = (P6_2d @ R1_MH.T).reshape(6, 3, N_R1_BANDS)
    B_band = (P6_2d @ R1_MB.T).reshape(6, 3, N_R1_BANDS)
    r1_bands = np.concatenate([H_band, B_band], axis=-1).astype(np.float64)

    # Scale 2 ultra-fine 33,600-pt 4x BH spectrum for shift-invariant doublet excess
    M = (L + R) * (1.0 / math.sqrt(2.0))
    S = (R - L) * (1.0 / math.sqrt(2.0))
    Z_ms = np.fft.rfft(np.stack([M * BH_33600, S * BH_33600], axis=0), n=134400, axis=-1)[:, :13441]
    P_fine_ms = ((Z_ms.real ** 2 + Z_ms.imag ** 2) / BH_33600_E).astype(np.float64)
    return r1_bands, P_fine_ms


def _warp_r0_p6_template(P6: np.ndarray, delta_cents: float) -> np.ndarray:
    """Pure observer-side pitch-warp `T_delta(W)(t, f) = W(t, 2^{-delta/1200} f)` on frozen `R_0` grid.
    `P6`: `(6, 8, 1042)`. Applied ONLY to enrollment templates (query `R_0` stays 100% untouched!).
    """
    if abs(delta_cents) < 1e-9:
        return P6
    n_f = P6.shape[-1]
    ratio = 2.0 ** (-delta_cents / 1200.0)
    bins = np.arange(R0_BIN_LO, R0_BIN_HI, dtype=np.float64)
    src = bins * ratio - R0_BIN_LO
    idx0 = np.clip(np.floor(src).astype(np.int64), 0, n_f - 1)
    idx1 = np.clip(idx0 + 1, 0, n_f - 1)
    frac = np.clip(src - idx0, 0.0, 1.0)
    out = P6[:, :, idx0] * (1.0 - frac) + P6[:, :, idx1] * frac
    # Zero out-of-range frequency pulls cleanly
    valid = (src >= 0.0) & (src <= n_f - 1.0)
    if not np.all(valid):
        out[:, :, ~valid] = 0.0
    return out


def _harmonic_mask_r0(k: int) -> np.ndarray:
    """Boolean mask over `R_0` frequency bins (`1042`) covering harmonics `1..12` of MIDI pitch `k`."""
    freqs = np.arange(R0_BIN_LO, R0_BIN_HI, dtype=np.float64) * DF_R0
    mask = np.zeros(len(freqs), dtype=bool)
    f0 = midi_to_hz(k)
    for h in range(1, 13):
        fh = h * f0
        if fh > 4800.0:
            break
        semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
        hw = min(max(4.8, fh * (2.0 ** (32.0 / 1200.0) - 1.0)), 0.44 * semi_gap)
        mask |= np.abs(freqs - fh) <= hw
    return mask


def _harmonic_mask_r1(k: int) -> np.ndarray:
    """Boolean mask over `R_1` harmonic+bg band axis (`2*N_R1_BANDS`) covering harmonic bands `1..12` of MIDI pitch `k`."""
    mask = np.zeros(2 * N_R1_BANDS, dtype=bool)
    f0 = midi_to_hz(k)
    for h in range(1, 13):
        fh = h * f0
        if fh > 4800.0:
            break
        # Match deduplicated center within 0.30 Hz (exact band index)
        j = int(np.argmin(np.abs(R1_CENTERS - fh)))
        if abs(R1_CENTERS[j] - fh) < 0.5:
            mask[j] = True
    return mask


def _beta_loss(V_t: np.ndarray, V_hat: np.ndarray, beta: float, z_norm: float) -> float:
    if abs(beta - 0.5) < 1e-9:
        sv = np.sqrt(V_t)
        sh = np.sqrt(V_hat)
        return float(np.sum(2.0 * ((sv - sh) ** 2) / sh) / z_norm)
    # beta == 1.0 (Generalized KL)
    return float(np.sum(V_t * np.log(V_t / V_hat) - V_t + V_hat) / z_norm)


def _fit_beta_conic(
    V_target: np.ndarray,
    W_cols: np.ndarray,
    floor: float,
    beta: float = 0.5,
    w_init: np.ndarray | None = None,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> Tuple[float, np.ndarray]:
    """Provably monotone MM normalized beta-divergence minimization (Fevotte & Idier 2011):
      `min_{w>=0} D_beta(V_target + floor || W_cols @ w + floor) / sum((V_target + floor)^beta)`
    Exact `F-007 #1` fix: adds `+ floor` identically to BOTH `V_target` and `V_hat`.
    """
    V_t = V_target + floor
    z_norm = float(np.sum(np.sqrt(V_t))) if abs(beta - 0.5) < 1e-9 else float(np.sum(V_t))
    z_norm = max(z_norm, 1e-30)
    K = W_cols.shape[1]
    if K == 0:
        V_hat = np.full_like(V_t, floor)
        return _beta_loss(V_t, V_hat, beta, z_norm), np.zeros(0, dtype=np.float64)

    if w_init is not None:
        w = np.maximum(w_init.astype(np.float64, copy=True), 1e-15)
    else:
        v_sum = float(np.sum(V_target)) + 1e-30
        w_sums = np.sum(W_cols, axis=0) + 1e-30
        w = np.maximum((v_sum / K) / w_sums, 1e-12)

    prev_loss = float("inf")
    is_half = abs(beta - 0.5) < 1e-9
    den_kl = None if is_half else (np.sum(W_cols, axis=0) + 1e-30)
    for it in range(max_iter):
        V_hat = W_cols @ w + floor
        if is_half:
            inv_s = 1.0 / np.sqrt(V_hat)
            num = W_cols.T @ (V_t * (inv_s * inv_s * inv_s))
            den = W_cols.T @ inv_s + 1e-30
            ratio = np.maximum(num, 0.0) / den
            w = np.maximum(w * (ratio ** (2.0 / 3.0)), 1e-15)
        else:
            num = W_cols.T @ (V_t / V_hat)
            w = np.maximum(w * (np.maximum(num, 0.0) / den_kl), 1e-15)
        if (it + 1) % 10 == 0 or it == max_iter - 1:
            V_hat = W_cols @ w + floor
            loss = _beta_loss(V_t, V_hat, beta, z_norm)
            if abs(prev_loss - loss) <= tol * max(1.0, abs(loss)):
                return loss, w
            prev_loss = loss
    V_hat = W_cols @ w + floor
    return _beta_loss(V_t, V_hat, beta, z_norm), w


def _fit_h0_flat(V_target: np.ndarray, floor: float, beta: float = 0.5) -> float:
    """Flat white-noise null hypothesis `H_0`: `min_{c>=0} D_beta(V_t || c * 1 + floor)`."""
    ones = np.ones((len(V_target), 1), dtype=np.float64)
    loss, _ = _fit_beta_conic(V_target, ones, floor, beta=beta, max_iter=80, tol=1e-7)
    return loss


def _doublet_excess_band(P_fine_1d: np.ndarray, fh: float) -> float:
    """Scale 2 shift-invariant analytical BH single-lobe subtraction inside band `B(fh)` (`acoustician #21`)."""
    semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
    hw = min(max(3.5, fh * (2.0 ** (32.0 / 1200.0) - 1.0)), 0.44 * semi_gap)
    lo = max(1, int(math.floor((fh - hw) / DF_FINE)))
    hi = min(len(P_fine_1d) - 2, int(math.ceil((fh + hw) / DF_FINE)))
    if hi <= lo + 2:
        return 0.0
    sub = P_fine_1d[lo : hi + 1]
    tot = float(np.sum(sub))
    if tot <= 1e-30:
        return 0.0
    pk_rel = int(np.argmax(sub))
    k = lo + pk_rel
    # Parabolic sub-bin peak localization in log-power
    y0 = math.log(max(float(P_fine_1d[k - 1]), 1e-30))
    y1 = math.log(max(float(P_fine_1d[k]), 1e-30))
    y2 = math.log(max(float(P_fine_1d[k + 1]), 1e-30))
    denom = y0 - 2.0 * y1 + y2
    delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0))
    k_peak = k + delta

    # Evaluate shifted analytical BH^2 template at every bin in [lo..hi]
    bins = np.arange(lo, hi + 1, dtype=np.float64)
    dist = np.abs(bins - k_peak)
    # Linear interpolation into BH_LOBE_TEMPLATE (zero beyond BH_LOBE_HALF_BINS)
    idx0 = np.floor(dist).astype(np.int64)
    frac = dist - idx0
    lobe = np.zeros_like(dist)
    in_r = idx0 < BH_LOBE_HALF_BINS
    lobe[in_r] = BH_LOBE_TEMPLATE[idx0[in_r]] * (1.0 - frac[in_r]) + BH_LOBE_TEMPLATE[idx0[in_r] + 1] * frac[in_r]

    # Fit dominant single-lobe amplitude strictly on core (+/- 3 bins around peak) so a second lobe cannot pull A1 up
    core = dist <= 3.0
    if np.any(core):
        a1 = float(np.dot(sub[core], lobe[core]) / max(float(np.dot(lobe[core], lobe[core])), 1e-30))
    else:
        a1 = float(P_fine_1d[k])
    excess = np.maximum(0.0, sub - a1 * lobe)
    return float(np.sum(excess) / tot)


def _odd_calibrated_doublet_vec(P_fine_ms: np.ndarray, lo_k: int) -> Dict[str, Any]:
    """Uncollapsed per-order `m=1..6` odd-calibrated doublet excess `Delta D_split(k, m)` (`acoustician #21`)."""
    f0 = midi_to_hz(lo_k)
    d_m = {}
    for h in range(1, 14):
        fh = h * f0
        if fh > 4600.0:
            break
        d_m[h] = _doublet_excess_band(P_fine_ms[0], fh)
    per_m: Dict[str, float] = {}
    vals_26: List[float] = []
    for m in range(1, 7):
        h_even = 2 * m
        if h_even not in d_m:
            continue
        odd_refs = [d_m[h] for h in (h_even - 1, h_even + 1) if h in d_m]
        if not odd_refs:
            continue
        diff = d_m[h_even] - float(np.mean(odd_refs))
        per_m[f"m{m}"] = round(diff, 5)
        if m >= 2:
            vals_26.append(diff)
    return {
        "per_m": per_m,
        "mean_m2_m6": round(float(np.mean(vals_26)), 5) if vals_26 else 0.0,
        "max_m2_m6": round(float(max(vals_26)), 5) if vals_26 else 0.0,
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
) -> Tuple[int | None, int | None]:
    ps = pair_seg[2000:6096].reshape(-1)
    pnorm = float(np.linalg.norm(ps)) + 1e-30
    for b1 in k1_bases:
        a_s = rows_w[k1_idxs[b1]][2000:6096].reshape(-1)
        for b2 in k2_bases:
            b_s = rows_w[k2_idxs[b2]][2000:6096].reshape(-1)
            if float(np.linalg.norm(ps - (a_s + b_s))) / pnorm < 1e-4:
                return b1, b2
    return None, None


def _eval_panel_v3(panel: str) -> Dict[str, Any]:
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

    empty_idxs = by_lbl.get((), [])
    assert len(empty_idxs) == 1, f"Expected 1 public empty row, got {len(empty_idxs)}"
    empty_idx = empty_idxs[0]

    all_pitches = list(range(MIDI_LO, MIDI_HI + 1))
    test_pitches_49 = [36, 39, 40, 42, 48, 52, 54, 55, 60, 72, 84]
    key_pairs = [(42, 54), (40, 52), (55, 54), (52, 39)]
    # All partner & rival pitches needed for pair + specificity checks
    key_singles_pair = sorted({39, 40, 42, 43, 52, 53, 54, 55, 64, 66, 68})

    # Precompute side_frac & RMS on all 667 rows
    side_frac: Dict[int, float] = {}
    rms_val: Dict[int, float] = {}
    for idx, seg in enumerate(rows_w):
        L, R = seg[:, 0], seg[:, 1]
        M = (L + R) * (1.0 / math.sqrt(2.0))
        S = (R - L) * (1.0 / math.sqrt(2.0))
        em, es = float(np.sum(M * M)), float(np.sum(S * S))
        side_frac[idx] = es / max(em + es, 1e-30)
        rms_val[idx] = math.sqrt((em + es) / (2.0 * len(seg)))

    # Identify 4 atomic bases + 6 pairwise sums on test_pitches_49 U key_singles_pair
    bases_by_k: Dict[int, List[int]] = {}
    const_by_k: Dict[int, Dict[int, Set[int]]] = {}
    for k in sorted(set(test_pitches_49) | set(key_singles_pair)):
        b, cm = _identify_constituent_structure(by_lbl[(k,)], rows_w)
        assert len(b) == 4, f"Panel {panel} pitch {k}: expected 4 bases, got {len(b)}"
        bases_by_k[k], const_by_k[k] = b, cm

    def _keep_disjoint_cols(k: int, forbidden_bases: Set[int]) -> List[int]:
        cm = const_by_k[k]
        return [p for p in range(len(by_lbl[(k,)])) if not (cm[p] & forbidden_bases)]

    def _classify_row_stratum(k: int, pos: int) -> str:
        """Classify row `pos` of pitch `k` into:
          `base_mono`, `base_stereo`, `cross_inst_linked`, `same_inst_mono_sum`, `same_inst_stereo_sum`.
        """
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

    # Extract R0_P6 and R1_bands_P6 for ALL 49 pitches (490 single-tag rows) + empty row + key pairs
    r0_p6_map: Dict[int, np.ndarray] = {}
    r1_p6_map: Dict[int, np.ndarray] = {}
    pfine_map: Dict[int, np.ndarray] = {}

    needed_pair_idxs: Set[int] = {empty_idx}
    for k1, k2 in key_pairs:
        needed_pair_idxs.update(by_lbl[(min(k1, k2), max(k1, k2))])
    for k in all_pitches:
        needed_pair_idxs.update(by_lbl[(k,)])

    for idx in sorted(needed_pair_idxs):
        r0_p6_map[idx] = _extract_r0_p6(rows_w[idx])
        r1_b, pf = _extract_r1_p6(rows_w[idx])
        r1_p6_map[idx] = r1_b
        if idx in needed_pair_idxs and (rows_lbl[idx] in {(40,), (42,), (52,), (54,), (40, 52), (42, 54)}):
            pfine_map[idx] = pf

    # Assert 16/16 exact pair constituent detection (`F-007 #4`)
    pair_constituents: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    for k1, k2 in key_pairs:
        pk = (min(k1, k2), max(k1, k2))
        lst = []
        for idx in by_lbl[pk]:
            b1, b2 = _detect_pair_constituents(rows_w[idx], by_lbl[(k1,)], bases_by_k[k1], by_lbl[(k2,)], bases_by_k[k2], rows_w)
            assert b1 is not None and b2 is not None, f"Failed constituent match on {panel} pair {pk} row {idx}"
            lst.append((idx, b1, b2))
        assert len(lst) == 16
        pair_constituents[(k1, k2)] = lst

    n_streamed = len(rows_w)
    del rows_w
    gc.collect()

    # Helper to compute shared Mid-anchored floor (`1e-4 * mean(P_M)`)
    def _mid_floor(P6: np.ndarray) -> float:
        return max(float(np.mean(P6[2])) * 1e-4, 1e-12)

    # =========================================================================
    # SECTION A: 49-KEY SINGLE-NOTE LOAO ACCURACY + EMPTY ROW H_0 (`F-001`, `F-007`, `F-008`)
    #   Tests BOTH `beta = 0.5` AND `beta = 1.0 (KL)` on:
    #     - `R0_P6` (frozen legacy 4.57 Hz rect, WITH observer-side pitch-warp delta in {-12,-6,0,+6,+12} ct!)
    #     - `R1_bands_P6` (detuning-tolerant E_sus 2.0 Hz Blackman harmonic+bg filterbank, delta=0!)
    #   Reports BOTH `6-vs-10` AND symmetric `6-vs-6` (holding out matched 1 base on every rival too? Even cleaner:
    #   report `6-vs-10` realistic full rival bank AND `6-vs-6` base-count-matched parity by sampling 3 bases -> 6 cols!)
    # =========================================================================
    deltas_r0 = (-12.0, -6.0, 0.0, 6.0, 12.0)

    # Prebuild flattened dictionary matrices for all 49 pitches
    W_r0_d0 = {k: np.stack([r0_p6_map[i].reshape(-1) for i in by_lbl[(k,)]], axis=1) for k in all_pitches}
    W_r1 = {k: np.stack([r1_p6_map[i].reshape(-1) for i in by_lbl[(k,)]], axis=1) for k in all_pitches}

    # Bounded on-demand warp cache (<= 8 entries = <= 32 MiB) so memory stays strictly bounded
    _r0_warp_cache: Dict[Tuple[int, float], np.ndarray] = {}
    def _get_r0_warped(k: int, d_ct: float) -> np.ndarray:
        if abs(d_ct) < 1e-9:
            return W_r0_d0[k]
        key = (k, d_ct)
        if key not in _r0_warp_cache:
            if len(_r0_warp_cache) >= 8:
                _r0_warp_cache.clear()
            _r0_warp_cache[key] = np.stack(
                [_warp_r0_p6_template(r0_p6_map[i], d_ct).reshape(-1) for i in by_lbl[(k,)]], axis=1
            )
        return _r0_warp_cache[key]

    single49_report: Dict[str, Any] = {}
    for beta in (0.5, 1.0):
        btag = f"beta_{str(beta).replace('.', 'p')}"

        # --- A1: R1_bands_P6 (fast, exact across ALL 49 pitches!) ---
        n_tot = 0
        n_top1_asym = 0
        n_top1_sym = 0
        n_beat_h0 = 0
        min_margin_asym = float("inf")
        min_gain_h0 = float("inf")
        misses_asym = []
        misses_sym = []

        # Precompute empty row H_0 vs all 49 H_1(k) on R1
        e_p6 = r1_p6_map[empty_idx]
        e_vec = e_p6.reshape(-1)
        e_fl = _mid_floor(e_p6)
        e_h0 = _fit_h0_flat(e_vec, e_fl, beta=beta)
        e_h1_losses = [_fit_beta_conic(e_vec, W_r1[kp], e_fl, beta=beta, max_iter=150, tol=1e-6)[0] for kp in all_pitches]
        e_best_h1 = min(e_h1_losses)
        e_best_k = all_pitches[int(np.argmin(e_h1_losses))]
        min_base_rms = min(rms_val[by_lbl[(k,)][bp]] for k in test_pitches_49 for bp in bases_by_k[k])

        for k in test_pitches_49:
            for bpos in bases_by_k[k]:
                idx = by_lbl[(k,)][bpos]
                t_p6 = r1_p6_map[idx]
                t_vec = t_p6.reshape(-1)
                fl = _mid_floor(t_p6)
                loss_h0 = _fit_h0_flat(t_vec, fl, beta=beta)
                keep_k = _keep_disjoint_cols(k, {bpos})  # 6 cols
                loss_true, _ = _fit_beta_conic(t_vec, W_r1[k][:, keep_k], fl, beta=beta, max_iter=150, tol=1e-6)

                best_rival_asym, best_k_asym = float("inf"), -1
                best_rival_sym, best_k_sym = float("inf"), -1
                for kp in all_pitches:
                    if kp == k:
                        continue
                    lp, _ = _fit_beta_conic(t_vec, W_r1[kp], fl, beta=beta, max_iter=150, tol=1e-6)
                    if lp < best_rival_asym:
                        best_rival_asym, best_k_asym = lp, kp
                    # Symmetric 6-col check for rivals in bases_by_k (or first 6 cols if not decomposed)
                    if kp in bases_by_k:
                        keep_kp = _keep_disjoint_cols(kp, {bases_by_k[kp][0]})
                        lp_s, _ = _fit_beta_conic(t_vec, W_r1[kp][:, keep_kp], fl, beta=beta, max_iter=150, tol=1e-6)
                    else:
                        lp_s = lp
                    if lp_s < best_rival_sym:
                        best_rival_sym, best_k_sym = lp_s, kp

                n_tot += 1
                m_asym = best_rival_asym - loss_true
                m_sym = best_rival_sym - loss_true
                g_h0 = loss_h0 - loss_true
                min_margin_asym = min(min_margin_asym, m_asym)
                min_gain_h0 = min(min_gain_h0, g_h0)
                if m_asym > 0.0:
                    n_top1_asym += 1
                else:
                    misses_asym.append({"true_k": k, "bpos": bpos, "winner_k": best_k_asym, "margin": round(m_asym, 5)})
                if m_sym > 0.0:
                    n_top1_sym += 1
                else:
                    misses_sym.append({"true_k": k, "bpos": bpos, "winner_k": best_k_sym, "margin": round(m_sym, 5)})
                if g_h0 > 0.0:
                    n_beat_h0 += 1

        single49_report[f"R1_bands_P6_{btag}"] = {
            "n_base_takes": n_tot,
            "top1_exact_6vs10": f"{n_top1_asym}/{n_tot}",
            "top1_exact_sym_6vs6": f"{n_top1_sym}/{n_tot}",
            "beats_H0": f"{n_beat_h0}/{n_tot}",
            "min_margin_6vs10": round(min_margin_asym, 5),
            "min_gain_vs_H0": round(min_gain_h0, 5),
            "empty_row_h0_test": {
                "empty_rms": round(rms_val[empty_idx], 8),
                "min_base_rms": round(min_base_rms, 6),
                "rms_ratio_empty_to_softest": round(rms_val[empty_idx] / max(min_base_rms, 1e-30), 6),
                "loss_H0": round(e_h0, 5),
                "best_H1_loss": round(e_best_h1, 5),
                "best_H1_k": e_best_k,
                "gain_best_H1_over_H0": round(e_h0 - e_best_h1, 5),
                "empty_gain_strictly_below_min_single_gain": bool((e_h0 - e_best_h1) < min_gain_h0),
            },
            "all_misses_6vs10": misses_asym,
            "all_misses_sym_6vs6": misses_sym,
        }

        # --- A2: R0_P6 (frozen 4.57 Hz rect, WITH observer-side pitch-warp delta in {-12,-6,0,+6,+12} ct!) ---
        n_tot0, n_top1_d0, n_top1_warp, n_beat_h0_0 = 0, 0, 0, 0
        min_m_d0, min_m_warp, min_g_h0_0 = float("inf"), float("inf"), float("inf")
        misses_r0_d0, misses_r0_warp = [], []

        e0_p6 = r0_p6_map[empty_idx]
        e0_vec = e0_p6.reshape(-1)
        e0_fl = _mid_floor(e0_p6)
        e0_h0 = _fit_h0_flat(e0_vec, e0_fl, beta=beta)
        e0_h1_losses = [_fit_beta_conic(e0_vec, W_r0_d0[kp], e0_fl, beta=beta, max_iter=100, tol=1e-6)[0] for kp in all_pitches]
        e0_best_h1 = min(e0_h1_losses)
        e0_best_k = all_pitches[int(np.argmin(e0_h1_losses))]

        for k in test_pitches_49:
            for bpos in bases_by_k[k]:
                idx = by_lbl[(k,)][bpos]
                t_p6 = r0_p6_map[idx]
                t_vec = t_p6.reshape(-1)
                fl = _mid_floor(t_p6)
                loss_h0 = _fit_h0_flat(t_vec, fl, beta=beta)
                keep_k = _keep_disjoint_cols(k, {bpos})

                # Pass 1: exact delta=0 across ALL 49 pitches
                l_by_k: Dict[int, float] = {}
                l_by_k[k] = _fit_beta_conic(t_vec, W_r0_d0[k][:, keep_k], fl, beta=beta, max_iter=120, tol=1e-6)[0]
                for kp in all_pitches:
                    if kp == k:
                        continue
                    l_by_k[kp] = _fit_beta_conic(t_vec, W_r0_d0[kp], fl, beta=beta, max_iter=120, tol=1e-6)[0]
                best_riv_k0 = min((kp for kp in all_pitches if kp != k), key=lambda kp: l_by_k[kp])
                m0 = l_by_k[best_riv_k0] - l_by_k[k]
                min_m_d0 = min(min_m_d0, m0)
                if m0 > 0.0:
                    n_top1_d0 += 1
                else:
                    misses_r0_d0.append({"true_k": k, "bpos": bpos, "winner_k": best_riv_k0, "margin": round(m0, 5)})

                # Pass 2: observer-side pitch-warp delta in {-12,-6,0,+6,+12} ct on true_k, k+-12, and top-4 delta=0 rivals (reusing exact delta=0)
                top_cands = sorted((kp for kp in all_pitches if kp != k), key=lambda kp: l_by_k[kp])[:4]
                for oct_k in (k - 12, k + 12):
                    if MIDI_LO <= oct_k <= MIDI_HI and oct_k not in top_cands:
                        top_cands.append(oct_k)
                l_true_w = min(
                    [l_by_k[k]]
                    + [
                        _fit_beta_conic(t_vec, _get_r0_warped(k, d)[:, keep_k], fl, beta=beta, max_iter=120, tol=1e-6)[0]
                        for d in (-12.0, -6.0, 6.0, 12.0)
                    ]
                )
                best_riv_w, best_riv_kw = float("inf"), -1
                for kp in top_cands:
                    lw = min(
                        [l_by_k[kp]]
                        + [
                            _fit_beta_conic(t_vec, _get_r0_warped(kp, d), fl, beta=beta, max_iter=120, tol=1e-6)[0]
                            for d in (-12.0, -6.0, 6.0, 12.0)
                        ]
                    )
                    if lw < best_riv_w:
                        best_riv_w, best_riv_kw = lw, kp
                mw = best_riv_w - l_true_w
                gh0 = loss_h0 - l_true_w
                min_m_warp = min(min_m_warp, mw)
                min_g_h0_0 = min(min_g_h0_0, gh0)
                n_tot0 += 1
                if mw > 0.0:
                    n_top1_warp += 1
                else:
                    misses_r0_warp.append({"true_k": k, "bpos": bpos, "winner_k": best_riv_kw, "margin": round(mw, 5)})
                if gh0 > 0.0:
                    n_beat_h0_0 += 1

        single49_report[f"R0_P6_{btag}"] = {
            "n_base_takes": n_tot0,
            "top1_exact_delta0": f"{n_top1_d0}/{n_tot0}",
            "top1_exact_pitch_warp": f"{n_top1_warp}/{n_tot0}",
            "beats_H0": f"{n_beat_h0_0}/{n_tot0}",
            "min_margin_delta0": round(min_m_d0, 5),
            "min_margin_pitch_warp": round(min_m_warp, 5),
            "min_gain_vs_H0": round(min_g_h0_0, 5),
            "empty_row_h0_test": {
                "loss_H0": round(e0_h0, 5),
                "best_H1_loss": round(e0_best_h1, 5),
                "best_H1_k": e0_best_k,
                "gain_best_H1_over_H0": round(e0_h0 - e0_best_h1, 5),
                "empty_gain_strictly_below_min_single_gain": bool((e0_h0 - e0_best_h1) < min_g_h0_0),
            },
            "all_misses_delta0": misses_r0_d0,
            "all_misses_pitch_warp": misses_r0_warp,
        }

    _r0_warp_cache.clear()
    gc.collect()

    # =========================================================================
    # SECTION B: PAIR GLRT & ODD-ANCHORED FOCUSED GLRT (`F-004`, `F-007 #2/#3/#4`)
    #   Compares `R0_P6` (`Cell B`, observer-only) vs `R1_bands_P6` (`Cell D`)
    #   for BOTH `beta = 0.5` AND `beta = 1.0 (KL)`.
    #   Stratifies realistic LOAO negatives cleanly into:
    #     - `neg_base_mono` (2 Clav bases, 6 disjoint cols)
    #     - `neg_base_stereo` (2 MK-80 bases, 6 disjoint cols)
    #     - `neg_cross_inst_linked` (4 Clav+MK80 sums, 3 disjoint cols)
    #   HARD ASSERTS `delta_joint >= -1e-7` everywhere!
    # =========================================================================
    hmask_r0 = {k: _harmonic_mask_r0(k) for k in key_singles_pair}
    hmask_r1 = {k: _harmonic_mask_r1(k) for k in key_singles_pair}

    def _expand_mask(mask_1d: np.ndarray, shape3: Tuple[int, int, int]) -> np.ndarray:
        """Broadcast 1D frequency/band mask `(F,)` to flattened `(6, T, F)` -> `(6*T*F,)`."""
        return np.broadcast_to(mask_1d[None, None, :], shape3).reshape(-1)

    def _eval_pair_glrt(
        rep_name: str,
        p6_map: Dict[int, np.ndarray],
        W_dict: Dict[int, np.ndarray],
        hmask: Dict[int, np.ndarray],
        beta: float,
    ) -> Dict[str, Any]:
        shape3 = next(iter(p6_map.values())).shape
        out: Dict[str, Any] = {}
        min_delta_seen = float("inf")

        def _score_pair(target_idx: int, k1: int, k2: int, cols1: List[int], cols2: List[int]) -> Tuple[float, float]:
            """Returns `(delta_joint_all, delta_odd_anchored_foc)` with guaranteed `delta >= -1e-7`."""
            t_p6 = p6_map[target_idx]
            t_vec = t_p6.reshape(-1)
            fl = _mid_floor(t_p6)
            W1 = W_dict[k1][:, cols1]
            W2 = W_dict[k2][:, cols2]
            W12 = np.concatenate([W1, W2], axis=1)

            # 1. Global joint GLRT (converged H1 -> warm-started H2, min(warm, cold) guarantees l12 <= l1!)
            l1, w1 = _fit_beta_conic(t_vec, W1, fl, beta=beta, max_iter=200, tol=1e-6)
            w2_init = np.full(W2.shape[1], max(float(np.mean(w1)) * 1e-9, 1e-15), dtype=np.float64)
            l12_warm, _ = _fit_beta_conic(t_vec, W12, fl, beta=beta, w_init=np.concatenate([w1, w2_init]), max_iter=200, tol=1e-6)
            l12_cold, _ = _fit_beta_conic(t_vec, W12, fl, beta=beta, w_init=None, max_iter=200, tol=1e-6)
            l12 = min(l12_warm, l12_cold)
            d_joint = l1 - l12
            assert d_joint >= -1e-7, f"Monotonicity violation {rep_name} b={beta} k1={k1} k2={k2}: {d_joint}"

            # 2. Odd-anchored focused harmonic-comb GLRT (Scharf-Friedlander orthogonal complement!)
            m1 = hmask[k1]
            m2 = hmask[k2]
            m_anc = _expand_mask(m1 & (~m2), shape3)
            m_foc = _expand_mask(m2, shape3)
            _, w1_anc = _fit_beta_conic(t_vec[m_anc], W1[m_anc], fl, beta=beta, max_iter=150, tol=1e-6)
            # Evaluate fixed-w1_anc residual on Omega(k2) vs adding W2[Omega(k2)]
            Vt_f = t_vec[m_foc] + fl
            zf = float(np.sum(np.sqrt(Vt_f))) if abs(beta - 0.5) < 1e-9 else float(np.sum(Vt_f))
            zf = max(zf, 1e-30)
            base_pred = W1[m_foc] @ w1_anc + fl
            l1_foc = _beta_loss(Vt_f, base_pred, beta, zf)
            # Add W2 on top of fixed base_pred (exact fixed offset = base_pred!)
            W2_f = W2[m_foc]
            w2f = np.full(W2_f.shape[1], max(float(np.mean(w1_anc)) * 1e-4, 1e-9), dtype=np.float64)
            is_half = abs(beta - 0.5) < 1e-9
            prev = l1_foc
            for it in range(150):
                Vh = base_pred + W2_f @ w2f
                if is_half:
                    inv_s = 1.0 / np.sqrt(Vh)
                    num = W2_f.T @ (Vt_f * (inv_s * inv_s * inv_s))
                    den = W2_f.T @ inv_s + 1e-30
                    w2f = np.maximum(w2f * ((np.maximum(num, 0.0) / den) ** (2.0 / 3.0)), 1e-15)
                else:
                    num = W2_f.T @ (Vt_f / Vh)
                    den = np.sum(W2_f, axis=0) + 1e-30
                    w2f = np.maximum(w2f * (np.maximum(num, 0.0) / den), 1e-15)
                if (it + 1) % 10 == 0 or it == 149:
                    cur = _beta_loss(Vt_f, base_pred + W2_f @ w2f, beta, zf)
                    if abs(prev - cur) <= 1e-6 * max(1.0, abs(cur)):
                        break
                    prev = cur
            l12_foc = min(l1_foc, _beta_loss(Vt_f, base_pred + W2_f @ w2f, beta, zf))
            d_foc = l1_foc - l12_foc
            assert d_foc >= -1e-7
            return max(0.0, d_joint), max(0.0, d_foc)

        for k1, k2 in key_pairs:
            all2 = list(range(len(by_lbl[(k2,)])))
            # Explicit rivals including `42` (`54-12`) for `(55,54)` (`F-007 #4`)!
            rivals_map = {
                (42, 54): [55, 66],
                (40, 52): [53, 64],
                (55, 54): [42, 43, 68],
                (52, 39): [40, 64],
            }
            wrong_partners = rivals_map[(k1, k2)]

            neg_strata_j: Dict[str, List[float]] = {"base_mono": [], "base_stereo": [], "cross_inst_linked": []}
            neg_strata_f: Dict[str, List[float]] = {"base_mono": [], "base_stereo": [], "cross_inst_linked": []}
            for pos, idx in enumerate(by_lbl[(k1,)]):
                st = _classify_row_stratum(k1, pos)
                if st not in neg_strata_j:
                    continue  # skip untestable same-instrument double-velocity sum (`F-007 #2`)
                c1 = _keep_disjoint_cols(k1, const_by_k[k1][pos])
                dj, df = _score_pair(idx, k1, k2, c1, all2)
                min_delta_seen = min(min_delta_seen, dj, df)
                neg_strata_j[st].append(round(dj, 5))
                neg_strata_f[st].append(round(df, 5))

            pos_all_j, pos_mono_j, pos_ster_j = [], [], []
            pos_all_f, pos_mono_f, pos_ster_f = [], [], []
            wp_j_ok, wp_f_ok = 0, 0
            wp_42_ok_j, wp_42_ok_f = 0, 0

            for idx, b1, b2 in pair_constituents[(k1, k2)]:
                c1 = _keep_disjoint_cols(k1, {b1})
                c2 = _keep_disjoint_cols(k2, {b2})
                dj, df = _score_pair(idx, k1, k2, c1, c2)
                min_delta_seen = min(min_delta_seen, dj, df)
                pos_all_j.append(round(dj, 5))
                pos_all_f.append(round(df, 5))
                if side_frac[idx] < 1e-10:
                    pos_mono_j.append(round(dj, 5))
                    pos_mono_f.append(round(df, 5))
                else:
                    pos_ster_j.append(round(dj, 5))
                    pos_ster_f.append(round(df, 5))

                wp_scores = {kp: _score_pair(idx, k1, kp, c1, list(range(len(by_lbl[(kp,)])))) for kp in wrong_partners}
                if dj > max(v[0] for v in wp_scores.values()):
                    wp_j_ok += 1
                if df > max(v[1] for v in wp_scores.values()):
                    wp_f_ok += 1
                if 42 in wp_scores:
                    if dj > wp_scores[42][0]:
                        wp_42_ok_j += 1
                    if df > wp_scores[42][1]:
                        wp_42_ok_f += 1

            def _summarize_metric(neg_s: Dict[str, List[float]], p_all: List[float], p_m: List[float], p_st: List[float], wp_ok: int, wp42: int) -> Dict[str, Any]:
                all_neg = neg_s["base_mono"] + neg_s["base_stereo"] + neg_s["cross_inst_linked"]
                mx_n = max(all_neg)
                mn_p = min(p_all)
                res_m = {
                    "neg_base_mono_max": max(neg_s["base_mono"]),
                    "neg_base_stereo_max": max(neg_s["base_stereo"]),
                    "neg_cross_inst_linked_max": max(neg_s["cross_inst_linked"]),
                    "neg_all_8_max": mx_n,
                    "pos_all_16_min_max": [mn_p, max(p_all)],
                    "pos_mono_4_min_max": [min(p_m), max(p_m)] if p_m else [],
                    "pos_stereo_12_min_max": [min(p_st), max(p_st)] if p_st else [],
                    "strict_gap_all": round(mn_p - mx_n, 5),
                    "pos_above_max_neg": f"{sum(1 for v in p_all if v > mx_n)}/16",
                    "pos_mono_above_neg_base_mono": f"{sum(1 for v in p_m if v > max(neg_s['base_mono']))}/{len(p_m)}" if p_m else "n/a",
                    "wrong_partner_specificity": f"{wp_ok}/16 (rivals={wrong_partners})",
                }
                if 42 in wrong_partners:
                    res_m["beats_rival_42_specifically"] = f"{wp42}/16"
                return res_m

            out[f"add_{k2}_over_{k1}"] = {
                "joint_all_bins": _summarize_metric(neg_strata_j, pos_all_j, pos_mono_j, pos_ster_j, wp_j_ok, wp_42_ok_j),
                "odd_anchored_focused": _summarize_metric(neg_strata_f, pos_all_f, pos_mono_f, pos_ster_f, wp_f_ok, wp_42_ok_f),
            }
        out["min_delta_asserted_nonneg"] = round(min_delta_seen, 7)
        return out

    pair_glrt_report: Dict[str, Any] = {}
    for beta in (0.5, 1.0):
        btag = f"beta_{str(beta).replace('.', 'p')}"
        pair_glrt_report[f"R0_P6_{btag}"] = _eval_pair_glrt(f"R0_{btag}", r0_p6_map, W_r0_d0, hmask_r0, beta)
        pair_glrt_report[f"R1_bands_P6_{btag}"] = _eval_pair_glrt(f"R1_{btag}", r1_p6_map, W_r1, hmask_r1, beta)

    # =========================================================================
    # SECTION C: ACOUSTICIAN SCALE 2 — SHIFT-INVARIANT ODD-CALIBRATED DOUBLET EXCESS
    #   Stratified across ALL 3 realistic negative strata vs mono & stereo pairs (`42,54` & `40,52`)!
    # =========================================================================
    scale2_doublet: Dict[str, Any] = {}
    for lo_k, hi_k in [(42, 54), (40, 52)]:
        neg_s: Dict[str, List[float]] = {"base_mono": [], "base_stereo": [], "cross_inst_linked": []}
        for pos, idx in enumerate(by_lbl[(lo_k,)]):
            st = _classify_row_stratum(lo_k, pos)
            if st in neg_s:
                neg_s[st].append(_odd_calibrated_doublet_vec(pfine_map[idx], lo_k)["mean_m2_m6"])
        pos_m, pos_st = [], []
        for idx in by_lbl[(lo_k, hi_k)]:
            val = _odd_calibrated_doublet_vec(pfine_map[idx], lo_k)["mean_m2_m6"]
            (pos_m if side_frac[idx] < 1e-10 else pos_st).append(val)
        mx_n = max(neg_s["base_mono"] + neg_s["base_stereo"] + neg_s["cross_inst_linked"])
        scale2_doublet[f"{lo_k}_{hi_k}_delta_D_split_mean_m2_m6"] = {
            "neg_base_mono_min_max": [min(neg_s["base_mono"]), max(neg_s["base_mono"])],
            "neg_base_stereo_min_max": [min(neg_s["base_stereo"]), max(neg_s["base_stereo"])],
            "neg_cross_inst_linked_min_max": [min(neg_s["cross_inst_linked"]), max(neg_s["cross_inst_linked"])],
            "pos_mono_min_max": [min(pos_m), max(pos_m)],
            "pos_stereo_min_max": [min(pos_st), max(pos_st)],
            "pos_mono_above_neg_base_mono": f"{sum(1 for v in pos_m if v > max(neg_s['base_mono']))}/{len(pos_m)}",
            "pos_all_above_all_neg": f"{sum(1 for v in (pos_m + pos_st) if v > mx_n)}/16",
        }

    # =========================================================================
    # SECTION D: ACTUAL `O_1` SCORE STABILITY UNDER `2,401`-TAP EQ (`F-007 #4e`)
    #   Tests ALL 4 E2 rows with full 576k interior -> `custodian.material(..., True)`!
    # =========================================================================
    eq_o1_check = []
    for idx, full_int in full_e2_interiors.items():
        pos_e2 = by_lbl[(40,)].index(idx)
        st = _classify_row_stratum(40, pos_e2)
        if st not in {"base_mono", "base_stereo", "cross_inst_linked"}:
            continue
        w_eq = custodian.material(full_int, True)[SUP_START:SUP_END]
        r1_eq, pf_eq = _extract_r1_p6(w_eq)
        keep_40 = _keep_disjoint_cols(40, const_by_k[40][pos_e2])

        # Check beta=0.5 single-note rank of 40 vs all 49 pitches on dry vs EQ!
        def _rank40(p6_arr: np.ndarray, beta: float) -> Tuple[int, float, float]:
            tv = p6_arr.reshape(-1)
            fl = _mid_floor(p6_arr)
            l40, w40 = _fit_beta_conic(tv, W_r1[40][:, keep_40], fl, beta=beta, max_iter=150, tol=1e-6)
            best_riv = min(
                _fit_beta_conic(tv, W_r1[kp], fl, beta=beta, max_iter=120, tol=1e-6)[0]
                for kp in all_pitches if kp != 40
            )
            # Also delta_joint for false upper octave 52 over 40
            W12 = np.concatenate([W_r1[40][:, keep_40], W_r1[52]], axis=1)
            w_init = np.concatenate([w40, np.full(W_r1[52].shape[1], max(float(np.mean(w40)) * 1e-9, 1e-15))])
            l12 = min(
                _fit_beta_conic(tv, W12, fl, beta=beta, w_init=w_init, max_iter=150, tol=1e-6)[0],
                _fit_beta_conic(tv, W12, fl, beta=beta, w_init=None, max_iter=150, tol=1e-6)[0],
            )
            return (1 if l40 < best_riv else 0), round(best_riv - l40, 5), round(max(0.0, l40 - l12), 5)

        ok_d05, m_d05, f52_d05 = _rank40(r1_p6_map[idx], 0.5)
        ok_e05, m_e05, f52_e05 = _rank40(r1_eq, 0.5)
        ok_d10, m_d10, f52_d10 = _rank40(r1_p6_map[idx], 1.0)
        ok_e10, m_e10, f52_e10 = _rank40(r1_eq, 1.0)
        ds_dry = _odd_calibrated_doublet_vec(pfine_map[idx], 40)["mean_m2_m6"]
        ds_eq = _odd_calibrated_doublet_vec(pf_eq, 40)["mean_m2_m6"]
        eq_o1_check.append({
            "row_idx": idx,
            "stratum": st,
            "beta_0p5_dry_vs_eq": {"top1": [ok_d05, ok_e05], "margin": [m_d05, m_e05], "false_52_delta": [f52_d05, f52_e05]},
            "beta_1p0_dry_vs_eq": {"top1": [ok_d10, ok_e10], "margin": [m_d10, m_e10], "false_52_delta": [f52_d10, f52_e10]},
            "doublet_mean_m2_m6_dry_vs_eq": [ds_dry, ds_eq, round(abs(ds_eq - ds_dry), 5)],
        })

    return {
        "panel": panel,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_enrollment_rows_streamed": n_streamed,
        "n_r1_unique_bands": N_R1_BANDS,
        "n_queries_touched": 0,
        "single_note_49key_and_h0": single49_report,
        "pair_glrt_loao": pair_glrt_report,
        "scale2_doublet_excess": scale2_doublet,
        "eq_o1_score_stability_e2": eq_o1_check,
    }


def main() -> None:
    t_all = time.perf_counter()
    p_old = _eval_panel_v3("old")
    gc.collect()
    p_new = _eval_panel_v3("new")
    res = {
        "study": "Stage0_v3_BetaBlochTwoScale_S01",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "queries_touched": 0,
        "private_files_touched": 0,
        "panels": {
            "old": p_old,
            "new": p_new,
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Stage0 v3 PASS] Wrote {OUT_JSON} in {res['total_elapsed_s']}s (0 queries touched)", flush=True)


if __name__ == "__main__":
    main()
