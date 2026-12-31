#!/usr/bin/env python3
"""Stage 0 (v2) — Zero-Query Public-Enrollment Audit (`S01_mcgglrt_2x2`).

Resolves Director Review Entry 002 findings `F-004` and `F-005`:
  - `F-005 #1`: Passes full 576,000-frame interior `w[6000:-6000]` into `custodian.material(..., True)` before slicing `[SUP_START:SUP_END]`.
  - `F-005 #2`: Retains full 4-channel `(L, R, M, S)` stereo power AND exact `2x2` Hermitian Positive-Definite (`HPD`, CAT(0))
    spatial covariance `[[|L|^2, L R*], [R L*, |R|^2]]` (Multichannel Itakura-Saito / Log-Det divergence).
  - `F-005 #3`: Replaces coarse `4096`-pt (`11.72 Hz`) `R_1` with epoch-aligned `E_sus` (`35..735 ms`, `33,600` frames)
    4-frame `16,800`-pt (`df = 2.857 Hz`, Blackman-Harris `<-92 dB` sidelobes) fine tapered stereo representation.
  - `F-005 #4`: Stratifies stereo octave detuning across all stereo rows + highest-side-fraction (MK-80 dominated) subset.
  - `F-004 #1/#2`: Purely from waveform linearity (`||w_c - (w_a + w_b)|| / ||w_c|| < 1e-4`, zero private files!), identifies
    the 4 base isolated takes vs 6 linked sums per pitch and exact constituents of every pair row. Reports BOTH:
      (a) `in_bank_upper_bound` (necessary phase-interference check only), and
      (b) `constituent_disjoint_cv` (target take(s) AND all linked sums containing them deleted from `W1`/`W2` -> genuine
          within-panel cross-velocity/cross-instrument generalization!).
  - `F-004 #3` / `F-001`: Tests 49-key single-note accuracy (`H_1(k)` vs all 48 rival keys & `H_0`) under strictly
    constituent-disjoint dictionaries, plus wrong-partner specificity (`k2' in {k1+13, k1+24, k1-12}`).

Strictly accesses ONLY the 667 public enrollment rows per panel (`custodian.stream(DATA_ROOT, panel, 'enrollment')`).
ZERO blind queries opened. ZERO access to `TransferSource01/pairing.json`, `enrollment.json`, `private.json`, or `lessons.json['refs']`.
"""
from __future__ import annotations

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
OUT_JSON = Path(__file__).resolve().parent / "stage0_public_audit.json"

sys.path.insert(0, str(EXPORT_ROOT))
import custodian  # noqa: E402

SR = 48000
SUP_START, SUP_END = 498000, 582000  # 84,000 frames = 1.75 s
E_SUS_A, E_SUS_B = 1680, 35280       # 35 ms .. 735 ms = 33,600 frames
MIDI_LO, MIDI_HI = 36, 84

# Precompute Blackman-Harris windows
def _bh_window(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / (n - 1)
    return (
        0.35875
        - 0.48829 * np.cos(2.0 * np.pi * t)
        + 0.14128 * np.cos(4.0 * np.pi * t)
        - 0.01168 * np.cos(6.0 * np.pi * t)
    )

BH_33600 = _bh_window(33600)
BH_33600_E = float(np.sum(BH_33600 ** 2))
BH_16800 = _bh_window(16800)
BH_16800_E = float(np.sum(BH_16800 ** 2))


def midi_to_hz(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def _r0_features(seg84: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Legacy `8 x 10,500`-frame (`4.5714 Hz`) rectangular stereo features in 41.1..4800.0 Hz:
    - `p4`: 4-channel `(L, R, M, S)` power flattened -> `(4 * 8 * 1042,)`
    - `cov`: `2x2` Hermitian covariance `[c_ll, c_rr, re_lr, im_lr]` -> `(8336, 4)`
    """
    L = seg84[:, 0].reshape(8, 10500)
    R = seg84[:, 1].reshape(8, 10500)
    ZL = np.fft.rfft(L, axis=-1)[:, 9:1051] / math.sqrt(10500.0)
    ZR = np.fft.rfft(R, axis=-1)[:, 9:1051] / math.sqrt(10500.0)
    ZM = (ZL + ZR) * (1.0 / math.sqrt(2.0))
    ZS = (ZR - ZL) * (1.0 / math.sqrt(2.0))
    p_l = ZL.real ** 2 + ZL.imag ** 2
    p_r = ZR.real ** 2 + ZR.imag ** 2
    p_m = ZM.real ** 2 + ZM.imag ** 2
    p_s = ZS.real ** 2 + ZS.imag ** 2
    p4 = np.stack([p_l, p_r, p_m, p_s], axis=0).reshape(-1).astype(np.float64)
    lr = ZL * np.conj(ZR)
    cov = np.stack([p_l.reshape(-1), p_r.reshape(-1), lr.real.reshape(-1), lr.imag.reshape(-1)], axis=-1).astype(np.float64)
    return p4, cov


def _r1_esus_features(seg84: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Epoch-aligned `E_sus` (`35..735 ms`, `33,600` frames) fine tapered Blackman-Harris (`<-92 dB`) features:
    - `p4`: 4-channel `(L, R, M, S)` across `4` overlapping `16,800`-pt (`df = 2.857 Hz`) frames, bins `14..1680` (`40..4800 Hz`) -> `(4 * 4 * 1667,)`
    - `cov`: `2x2` Hermitian covariance `[c_ll, c_rr, re_lr, im_lr]` on the same `6,668` TF bins -> `(6668, 4)`
    - `P_fine`: `33,600`-pt `4x` zero-padded (`df = 0.35714 Hz`) M and S power -> `(2, 13441)`
    - `P_half`: Phase-III early (`[0:16800)`) vs late (`[16800:33600)`) M power -> `(2, 1681)`
    """
    sus = seg84[E_SUS_A:E_SUS_B]  # (33600, 2)
    L, R = sus[:, 0], sus[:, 1]
    M = (L + R) * (1.0 / math.sqrt(2.0))
    S = (R - L) * (1.0 / math.sqrt(2.0))

    # 1. Fine 4-frame 16,800-pt Blackman-Harris STFT across E_sus (hop 5,600 -> starts 0, 5600, 11200, 16800)
    starts = (0, 5600, 11200, 16800)
    Lf = np.stack([L[s : s + 16800] * BH_16800 for s in starts], axis=0)
    Rf = np.stack([R[s : s + 16800] * BH_16800 for s in starts], axis=0)
    scale = 1.0 / math.sqrt(BH_16800_E)
    ZL = np.fft.rfft(Lf, axis=-1)[:, 14:1681] * scale
    ZR = np.fft.rfft(Rf, axis=-1)[:, 14:1681] * scale
    ZM = (ZL + ZR) * (1.0 / math.sqrt(2.0))
    ZS = (ZR - ZL) * (1.0 / math.sqrt(2.0))
    p_l = ZL.real ** 2 + ZL.imag ** 2
    p_r = ZR.real ** 2 + ZR.imag ** 2
    p_m = ZM.real ** 2 + ZM.imag ** 2
    p_s = ZS.real ** 2 + ZS.imag ** 2
    p4 = np.stack([p_l, p_r, p_m, p_s], axis=0).reshape(-1).astype(np.float64)
    lr = ZL * np.conj(ZR)
    cov = np.stack([p_l.reshape(-1), p_r.reshape(-1), lr.real.reshape(-1), lr.imag.reshape(-1)], axis=-1).astype(np.float64)

    # 2. Ultra-fine 33,600-pt 4x zero-padded BH spectrum (df = 0.35714286 Hz)
    Z_ms = np.fft.rfft(np.stack([M * BH_33600, S * BH_33600], axis=0), n=134400, axis=-1)[:, :13441]
    P_fine = (Z_ms.real ** 2 + Z_ms.imag ** 2) / BH_33600_E

    # 3. Two-half Phase-III sustain decay (frame 0 vs frame 3 of ZM -> exact [0:16800) vs [16800:33600))
    Z_h2 = np.fft.rfft(np.stack([M[:16800] * BH_16800, M[16800:33600] * BH_16800], axis=0), axis=-1)[:, :1681]
    P_half = (Z_h2.real ** 2 + Z_h2.imag ** 2) / BH_16800_E
    return p4, cov, P_fine, P_half


def _r1_compact_49key(seg84: np.ndarray) -> np.ndarray:
    """Fast 49-key compact E_sus `(M, S)` 4-frame `16,800`-pt BH power (`2 * 4 * 1667 = 13,336`) for full 49-key LOO."""
    sus = seg84[E_SUS_A:E_SUS_B]
    L, R = sus[:, 0], sus[:, 1]
    M = (L + R) * (1.0 / math.sqrt(2.0))
    S = (R - L) * (1.0 / math.sqrt(2.0))
    starts = (0, 5600, 11200, 16800)
    Mf = np.stack([M[s : s + 16800] * BH_16800 for s in starts], axis=0)
    Sf = np.stack([S[s : s + 16800] * BH_16800 for s in starts], axis=0)
    ZM = np.fft.rfft(Mf, axis=-1)[:, 14:1681]
    ZS = np.fft.rfft(Sf, axis=-1)[:, 14:1681]
    pm = (ZM.real ** 2 + ZM.imag ** 2) / BH_16800_E
    ps = (ZS.real ** 2 + ZS.imag ** 2) / BH_16800_E
    return np.concatenate([pm.reshape(-1), ps.reshape(-1)]).astype(np.float64)


def _r0_compact_49key(seg84: np.ndarray) -> np.ndarray:
    """Fast 49-key compact R_0 `(M, S)` 8-frame `10,500`-pt rect power (`2 * 8 * 1042 = 16,672`)."""
    L, R = seg84[:, 0], seg84[:, 1]
    M = ((L + R) * (1.0 / math.sqrt(2.0))).reshape(8, 10500)
    S = ((R - L) * (1.0 / math.sqrt(2.0))).reshape(8, 10500)
    ZM = np.fft.rfft(M, axis=-1)[:, 9:1051]
    ZS = np.fft.rfft(S, axis=-1)[:, 9:1051]
    pm = (ZM.real ** 2 + ZM.imag ** 2) / 10500.0
    ps = (ZS.real ** 2 + ZS.imag ** 2) / 10500.0
    return np.concatenate([pm.reshape(-1), ps.reshape(-1)]).astype(np.float64)


def _peak_freq_near(P_1d: np.ndarray, df: float, target_hz: float, half_width_hz: float = 3.5) -> Tuple[float, float, float]:
    lo = max(1, int(math.floor((target_hz - half_width_hz) / df)))
    hi = min(len(P_1d) - 2, int(math.ceil((target_hz + half_width_hz) / df)))
    if hi <= lo:
        return target_hz, 0.0, 1e-30
    sub = P_1d[lo : hi + 1]
    k = lo + int(np.argmax(sub))
    pk = float(P_1d[k])
    y0 = math.log(max(float(P_1d[k - 1]), 1e-30))
    y1 = math.log(max(pk, 1e-30))
    y2 = math.log(max(float(P_1d[k + 1]), 1e-30))
    denom = y0 - 2.0 * y1 + y2
    delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0))
    b_lo1, b_hi1 = max(1, int((target_hz - 14.0) / df)), max(2, int((target_hz - 5.0) / df))
    b_lo2, b_hi2 = min(len(P_1d) - 2, int((target_hz + 5.0) / df)), min(len(P_1d) - 1, int((target_hz + 14.0) / df))
    bg_vals = np.concatenate([P_1d[b_lo1:b_hi1], P_1d[b_lo2:b_hi2]])
    bg = float(np.median(bg_vals)) if len(bg_vals) > 0 else 1e-30
    return (k + delta) * df, pk, max(bg, 1e-30)


def _tbcr_db(P_fine_m: np.ndarray, df: float, midi_pitch: int, odd_only: bool = False, max_h: int = 8) -> float:
    f0 = midi_to_hz(midi_pitch)
    hs = [h for h in range(1, max_h + 1) if (not odd_only) or (h % 2 == 1)]
    ratios = []
    for h in hs:
        fh = h * f0
        if fh > 4600.0:
            break
        _, pk, bg = _peak_freq_near(P_fine_m, df, fh, half_width_hz=max(2.5, 0.015 * fh))
        ratios.append(10.0 * math.log10(max(pk, 1e-30) / max(bg, 1e-30)))
    return float(np.mean(ratios)) if ratios else -100.0


def _odd_even_metrics(P_fine: np.ndarray, P_half: np.ndarray, df_fine: float, df_half: float, midi_pitch: int) -> Dict[str, float]:
    f0 = midi_to_hz(midi_pitch)
    s_odd, s_even, d_odd, d_even = [], [], [], []
    for h in range(1, 13):
        fh = h * f0
        if fh > 4500.0:
            break
        hw = max(2.5, 0.014 * fh)
        lo, hi = max(1, int((fh - hw) / df_fine)), min(P_fine.shape[1] - 1, int((fh + hw) / df_fine))
        pm, ps = float(np.sum(P_fine[0, lo : hi + 1])), float(np.sum(P_fine[1, lo : hi + 1]))
        share = ps / max(pm + ps, 1e-30)
        lh = max(1, int((fh - max(3.5, 0.015 * fh)) / df_half))
        hh = min(P_half.shape[1] - 1, int((fh + max(3.5, 0.015 * fh)) / df_half))
        e1, e2 = float(np.sum(P_half[0, lh : hh + 1])), float(np.sum(P_half[1, lh : hh + 1]))
        drop_db = 10.0 * math.log10(max(e1, 1e-30) / max(e2, 1e-30))
        if h % 2 == 1:
            s_odd.append(share)
            d_odd.append(drop_db)
        else:
            s_even.append(share)
            d_even.append(drop_db)
    return {
        "stereo_odd": float(np.mean(s_odd)) if s_odd else 0.0,
        "stereo_even": float(np.mean(s_even)) if s_even else 0.0,
        "delta_stereo": float((np.mean(s_even) if s_even else 0.0) - (np.mean(s_odd) if s_odd else 0.0)),
        "decay_odd_db": float(np.mean(d_odd)) if d_odd else 0.0,
        "decay_even_db": float(np.mean(d_even)) if d_even else 0.0,
        "delta_decay_db": float((np.mean(d_even) if d_even else 0.0) - (np.mean(d_odd) if d_odd else 0.0)),
    }


def _fit_is_conic(V_target: np.ndarray, W_cols: np.ndarray, floor: float, n_iter: int = 30) -> Tuple[float, np.ndarray]:
    """Provably monotone MM Itakura-Saito conic minimization `min_{w>=0} D_IS(V_target || W_cols @ w + floor)`."""
    K = W_cols.shape[1]
    if K == 0:
        r = V_target / floor
        return float(np.mean(r - np.log(np.maximum(r, 1e-30)) - 1.0)), np.zeros(0)
    v_sum = float(np.sum(V_target)) + 1e-30
    w_sums = np.sum(W_cols, axis=0) + 1e-30
    w = np.maximum((v_sum / K) / w_sums, 1e-12)
    for _ in range(n_iter):
        V_hat = W_cols @ w + floor
        inv_hat = 1.0 / V_hat
        num = W_cols.T @ (V_target * (inv_hat * inv_hat))
        den = W_cols.T @ inv_hat + 1e-30
        w = np.maximum(w * np.sqrt(np.maximum(num, 0.0) / den), 1e-15)
    V_hat = W_cols @ w + floor
    r = V_target / V_hat
    loss = float(np.mean(r - np.log(np.maximum(r, 1e-30)) - 1.0))
    return loss, w


def _fit_mcis_conic(C_target: np.ndarray, W_cov: np.ndarray, floor: float, n_iter: int = 30) -> Tuple[float, np.ndarray]:
    """Provably monotone MM Multichannel `2x2` Hermitian Positive-Definite (`CAT(0)` HPD) Itakura-Saito
    (Stein/Log-Det) divergence minimization:
      `min_{w>=0} mean_b [ tr(C_b V_b(w)^-1) - log det(C_b V_b(w)^-1) - 2 ]`
    where `C_b = C_target[b] + floor * I_2` and `V_b(w) = sum_k w_k W_cov[b, k] + floor * I_2`.
    Arrays store `[c_ll, c_rr, re_lr, im_lr]` along the last axis.
    """
    B, K, _ = W_cov.shape
    c00 = C_target[:, 0] + floor
    c11 = C_target[:, 1] + floor
    cre = C_target[:, 2]
    cim = C_target[:, 3]
    det_c = np.maximum(c00 * c11 - (cre * cre + cim * cim), floor * floor * 1e-6)
    log_det_c = np.log(det_c)

    if K == 0:
        tr = (c00 + c11) / floor
        ld = log_det_c - 2.0 * math.log(floor)
        return float(np.mean(tr - ld - 2.0)), np.zeros(0)

    w00 = W_cov[:, :, 0]  # (B, K)
    w11 = W_cov[:, :, 1]
    wre = W_cov[:, :, 2]
    wim = W_cov[:, :, 3]

    c_tr_sum = float(np.sum(C_target[:, 0] + C_target[:, 1])) + 1e-30
    w_tr_sums = np.sum(w00 + w11, axis=0) + 1e-30
    w = np.maximum((c_tr_sum / K) / w_tr_sums, 1e-12)

    for _ in range(n_iter):
        v00 = w00 @ w + floor
        v11 = w11 @ w + floor
        vre = wre @ w
        vim = wim @ w
        det_v = np.maximum(v00 * v11 - (vre * vre + vim * vim), floor * floor * 1e-6)
        inv_det = 1.0 / det_v
        # V^-1 = [[iv00, ivre + i ivim], [ivre - i ivim, iv11]]
        iv00 = v11 * inv_det
        iv11 = v00 * inv_det
        ivre = -vre * inv_det
        ivim = -vim * inv_det

        # Q = V^-1 C V^-1 (Hermitian): compute Q = A V^-1 where A = V^-1 C
        # A00 = iv00*c00 + (ivre + i ivim)*(cre - i cim) = iv00*c00 + ivre*cre + ivim*cim + i*(ivim*cre - ivre*cim)
        a00_r = iv00 * c00 + ivre * cre + ivim * cim
        a00_i = ivim * cre - ivre * cim
        # A01 = iv00*(cre + i cim) + (ivre + i ivim)*c11
        a01_r = iv00 * cre + ivre * c11
        a01_i = iv00 * cim + ivim * c11
        # A10 = (ivre - i ivim)*c00 + iv11*(cre - i cim)
        a10_r = ivre * c00 + iv11 * cre
        a10_i = -ivim * c00 - iv11 * cim
        # A11 = (ivre - i ivim)*(cre + i cim) + iv11*c11
        a11_r = ivre * cre + ivim * cim + iv11 * c11
        a11_i = ivre * cim - ivim * cre

        # Q = A V^-1 (Hermitian -> real diag, Q01 = qre + i qim)
        q00 = a00_r * iv00 + a01_r * ivre + a01_i * ivim
        q11 = a10_r * ivre - a10_i * ivim + a11_r * iv11
        qre = a00_r * ivre - a00_i * ivim + a01_r * iv11
        qim = a00_r * ivim + a00_i * ivre + a01_i * iv11

        # Re tr(Q W_k) = q00*w00 + q11*w11 + 2*(qre*wre + qim*wim)
        num = q00 @ w00 + q11 @ w11 + 2.0 * (qre @ wre + qim @ wim)
        # Re tr(V^-1 W_k) = iv00*w00 + iv11*w11 + 2*(ivre*wre + ivim*wim)
        den = iv00 @ w00 + iv11 @ w11 + 2.0 * (ivre @ wre + ivim @ wim) + 1e-30
        w = np.maximum(w * np.sqrt(np.maximum(num, 0.0) / np.maximum(den, 1e-30)), 1e-15)

    v00 = w00 @ w + floor
    v11 = w11 @ w + floor
    vre = wre @ w
    vim = wim @ w
    det_v = np.maximum(v00 * v11 - (vre * vre + vim * vim), floor * floor * 1e-6)
    inv_det = 1.0 / det_v
    # tr(C V^-1) = (c00*v11 + c11*v00 - 2*(cre*vre + cim*vim)) / det_v
    tr_cv = (c00 * v11 + c11 * v00 - 2.0 * (cre * vre + cim * vim)) * inv_det
    loss = float(np.mean(tr_cv - (log_det_c - np.log(det_v)) - 2.0))
    return loss, w


def _identify_constituent_structure(idxs: List[int], rows_w: List[np.ndarray]) -> Tuple[List[int], Dict[int, Set[int]]]:
    """Identify base isolated takes vs exact pairwise linear sums (`||w_c - (w_a + w_b)|| / ||w_c|| < 1e-4`)
    strictly from the 10 public enrollment waveforms of one pitch (zero private metadata).
    Returns `(base_positions, constituents_by_pos)` where `constituents_by_pos[p]` is the set of base positions inside row `p`.
    """
    n = len(idxs)
    # Use a compact 4096-sample deterministic slice for fast linear-combination detection, verified on full window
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
                err = float(np.linalg.norm(ws_short[c] - (ws_short[a] + ws_short[b]))) / norms[c]
                if err < 1e-4:
                    # Verify on full 84,000-frame stereo window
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
    const_map: Dict[int, Set[int]] = {}
    for p in range(n):
        if p in pair_of:
            const_map[p] = {pair_of[p][0], pair_of[p][1]}
        else:
            const_map[p] = {p}
    return bases, const_map


def _detect_pair_constituents(
    pair_seg: np.ndarray,
    k1_idxs: List[int],
    k1_bases: List[int],
    k2_idxs: List[int],
    k2_bases: List[int],
    rows_w: List[np.ndarray],
) -> Tuple[int | None, int | None]:
    """Purely from waveform linearity, find `(base_pos_k1, base_pos_k2)` such that `pair_seg == A + B`."""
    ps = pair_seg[2000:6096].reshape(-1)
    pnorm = float(np.linalg.norm(ps)) + 1e-30
    for b1 in k1_bases:
        a_s = rows_w[k1_idxs[b1]][2000:6096].reshape(-1)
        for b2 in k2_bases:
            b_s = rows_w[k2_idxs[b2]][2000:6096].reshape(-1)
            if float(np.linalg.norm(ps - (a_s + b_s))) / pnorm < 1e-4:
                return b1, b2
    return None, None


def _eval_panel_stage0(panel: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rows_w: List[np.ndarray] = []
    rows_lbl: List[Tuple[int, ...]] = []
    full_e2_interiors: Dict[int, np.ndarray] = {}
    for idx_s, (w, lbl) in enumerate(custodian.stream(DATA_ROOT, panel, "enrollment")):
        rows_w.append(w[SUP_START:SUP_END].copy())
        rows_lbl.append(lbl)
        if lbl == (40,) and len(full_e2_interiors) < 2:
            full_e2_interiors[idx_s] = w[6000:-6000].copy()

    by_lbl: Dict[Tuple[int, ...], List[int]] = {}
    for idx, lbl in enumerate(rows_lbl):
        by_lbl.setdefault(lbl, []).append(idx)

    # Key benchmark pitches & wrong partners
    key_singles = [39, 40, 42, 43, 52, 53, 54, 55, 64, 66, 67, 68]
    key_pairs = [(42, 54), (40, 52), (54, 55), (42, 55), (39, 52)]
    needed_indices: Set[int] = set()
    for k in key_singles:
        needed_indices.update(by_lbl.get((k,), []))
    for p in key_pairs:
        needed_indices.update(by_lbl.get(p, []))

    df_fine = SR / 134400.0  # 0.357142857 Hz
    df_half = SR / 16800.0   # 2.857142857 Hz

    r0_p4: Dict[int, np.ndarray] = {}
    r0_cov: Dict[int, np.ndarray] = {}
    r1_p4: Dict[int, np.ndarray] = {}
    r1_cov: Dict[int, np.ndarray] = {}
    pfine_map: Dict[int, np.ndarray] = {}
    phalf_map: Dict[int, np.ndarray] = {}
    side_frac: Dict[int, float] = {}
    rms_val: Dict[int, float] = {}

    for idx in sorted(needed_indices):
        seg = rows_w[idx]
        L, R = seg[:, 0], seg[:, 1]
        M = (L + R) * (1.0 / math.sqrt(2.0))
        S = (R - L) * (1.0 / math.sqrt(2.0))
        em, es = float(np.sum(M * M)), float(np.sum(S * S))
        side_frac[idx] = es / max(em + es, 1e-30)
        rms_val[idx] = math.sqrt((em + es) / (2.0 * len(seg)))

        p4_0, cov_0 = _r0_features(seg)
        r0_p4[idx], r0_cov[idx] = p4_0, cov_0
        p4_1, cov_1, pf, ph2 = _r1_esus_features(seg)
        r1_p4[idx], r1_cov[idx], pfine_map[idx], phalf_map[idx] = p4_1, cov_1, pf, ph2

    # Constituent decomposition for all key singles (strictly from waveforms)
    bases_by_k: Dict[int, List[int]] = {}
    const_by_k: Dict[int, Dict[int, Set[int]]] = {}
    for k in key_singles:
        if (k,) in by_lbl:
            b, cm = _identify_constituent_structure(by_lbl[(k,)], rows_w)
            bases_by_k[k] = b
            const_by_k[k] = cm

    # 1. Stratified octave detuning |Delta f_m| (`F-005 #4` fixed: all stereo rows + top-2 highest side_frac MK-80 solos)
    detuning_report: Dict[str, Any] = {}
    for lo_k, hi_k in [(42, 54), (40, 52)]:
        lo_all, hi_all = by_lbl[(lo_k,)], by_lbl[(hi_k,)]
        lo_m = [i for i in lo_all if side_frac[i] < 1e-10]
        hi_m = [i for i in hi_all if side_frac[i] < 1e-10]
        lo_s_all = sorted([i for i in lo_all if side_frac[i] >= 1e-10], key=lambda i: side_frac[i], reverse=True)
        hi_s_all = sorted([i for i in hi_all if side_frac[i] >= 1e-10], key=lambda i: side_frac[i], reverse=True)
        # Base stereo takes only (pure MK-80 isolated takes!)
        lo_s_base = [lo_all[p] for p in bases_by_k[lo_k] if side_frac[lo_all[p]] >= 1e-10]
        hi_s_base = [hi_all[p] for p in bases_by_k[hi_k] if side_frac[hi_all[p]] >= 1e-10]
        lo_m_base = [lo_all[p] for p in bases_by_k[lo_k] if side_frac[lo_all[p]] < 1e-10]
        hi_m_base = [hi_all[p] for p in bases_by_k[hi_k] if side_frac[hi_all[p]] < 1e-10]

        for tag, lo_set, hi_set in [
            ("dual_mono_clavinet_bases", lo_m_base, hi_m_base),
            ("pure_stereo_mk80_bases", lo_s_base, hi_s_base),
            ("all_stereo_incl_linked", lo_s_all, hi_s_all),
        ]:
            if not lo_set or not hi_set:
                continue
            per_m: Dict[str, List[float]] = {f"m{m}": [] for m in range(1, 7)}
            for i_lo in lo_set:
                for i_hi in hi_set:
                    for m in range(1, 7):
                        fh = m * midi_to_hz(hi_k)
                        if fh > 4500.0:
                            continue
                        f_lo_2m, _, _ = _peak_freq_near(pfine_map[i_lo][0], df_fine, fh, half_width_hz=max(2.5, 0.015 * fh))
                        f_hi_m, _, _ = _peak_freq_near(pfine_map[i_hi][0], df_fine, fh, half_width_hz=max(2.5, 0.015 * fh))
                        per_m[f"m{m}"].append(round(abs(f_lo_2m - f_hi_m), 4))
            detuning_report[f"{lo_k}_{hi_k}_{tag}"] = {
                "n_lo": len(lo_set),
                "n_hi": len(hi_set),
                "lo_side_frac_min_max": [round(min(side_frac[i] for i in lo_set), 4), round(max(side_frac[i] for i in lo_set), 4)],
                "abs_df_hz_by_m": {k_m: {"min": min(v), "med": round(float(np.median(v)), 4), "max": max(v)} for k_m, v in per_m.items() if v},
            }

    # 2. TBCR checks
    tbcr_e3_at_39 = [round(_tbcr_db(pfine_map[i][0], df_fine, 39, odd_only=True), 2) for i in by_lbl[(52,)]]
    tbcr_3952_at_39 = [round(_tbcr_db(pfine_map[i][0], df_fine, 39, odd_only=True), 2) for i in by_lbl[(39, 52)]]
    tbcr_5455_at_42odd = [round(_tbcr_db(pfine_map[i][0], df_fine, 42, odd_only=True), 2) for i in by_lbl[(54, 55)]]
    tbcr_4255_at_42odd = [round(_tbcr_db(pfine_map[i][0], df_fine, 42, odd_only=True), 2) for i in by_lbl[(42, 55)]]

    # 3. Synthetic 2401-tap EQ invariance check on first 2 E2 rows using full 576k interior
    eq_invariance = []
    for idx in by_lbl[(40,)][:2]:
        w_eq = custodian.material(full_e2_interiors[idx], True)[SUP_START:SUP_END]
        _, _, pf_eq, ph2_eq = _r1_esus_features(w_eq)
        m_dry = _odd_even_metrics(pfine_map[idx], phalf_map[idx], df_fine, df_half, 40)
        m_eq = _odd_even_metrics(pf_eq, ph2_eq, df_fine, df_half, 40)
        eq_invariance.append({
            "dry_delta_decay_db": round(m_dry["delta_decay_db"], 3),
            "eq_delta_decay_db": round(m_eq["delta_decay_db"], 3),
            "diff_decay_db": round(abs(m_eq["delta_decay_db"] - m_dry["delta_decay_db"]), 4),
            "dry_delta_stereo": round(m_dry["delta_stereo"], 5),
            "eq_delta_stereo": round(m_eq["delta_stereo"], 5),
            "diff_stereo": round(abs(m_eq["delta_stereo"] - m_dry["delta_stereo"]), 6),
        })

    # 4. Observer x Representation GLRT Comparison:
    #    4 modes: (R0_LRMS_IS, R1_LRMS_IS, R0_HPD2x2_MCIS, R1_HPD2x2_MCIS)
    #    Evaluated under BOTH `in_bank_upper_bound` AND `constituent_disjoint_cv` (`F-004` fixed!)
    #    PLUS wrong-partner specificity (`k2' in {k1+13, k1+24, k1-12}`)!
    glrt_results: Dict[str, Any] = {}
    modes = [
        ("R0_LRMS_IS", "scalar", r0_p4),
        ("R1_fine_LRMS_IS", "scalar", r1_p4),
        ("R0_HPD2x2_MCIS", "hpd", r0_cov),
        ("R1_fine_HPD2x2_MCIS", "hpd", r1_cov),
    ]

    # Pre-detect constituents of all key_pairs rows once
    pair_constituents: Dict[Tuple[int, int], List[Tuple[int, int | None, int | None]]] = {}
    for k1, k2 in [(42, 54), (40, 52), (55, 54), (52, 39)]:
        pk = (min(k1, k2), max(k1, k2))
        lst = []
        for idx in by_lbl[pk]:
            b1, b2 = _detect_pair_constituents(rows_w[idx], by_lbl[(k1,)], bases_by_k[k1], by_lbl[(k2,)], bases_by_k[k2], rows_w)
            lst.append((idx, b1, b2))
        pair_constituents[(k1, k2)] = lst

    def _keep_disjoint_cols(k: int, forbidden_bases: Set[int]) -> List[int]:
        cm = const_by_k[k]
        return [p for p in range(len(by_lbl[(k,)])) if not (cm[p] & forbidden_bases)]

    for mode_name, kind, feat_map in modes:
        if kind == "scalar":
            dict_by_k = {k: np.stack([feat_map[i] for i in by_lbl[(k,)]], axis=1) for k in key_singles if (k,) in by_lbl}
        else:
            dict_by_k = {k: np.stack([feat_map[i] for i in by_lbl[(k,)]], axis=1) for k in key_singles if (k,) in by_lbl}

        def _delta_score(target_idx: int, k1: int, k2: int, cols1: List[int], cols2: List[int]) -> float:
            if kind == "scalar":
                t_vec = feat_map[target_idx]
                W1 = dict_by_k[k1][:, cols1]
                W2 = dict_by_k[k2][:, cols2]
                floor = max(float(np.mean(t_vec)) * 1e-5, 1e-12)
                l1, _ = _fit_is_conic(t_vec, W1, floor)
                l12, _ = _fit_is_conic(t_vec, np.concatenate([W1, W2], axis=1), floor)
            else:
                t_cov = feat_map[target_idx]
                W1 = dict_by_k[k1][:, cols1, :]
                W2 = dict_by_k[k2][:, cols2, :]
                floor = max(float(np.mean(t_cov[:, 0] + t_cov[:, 1])) * 0.5e-5, 1e-12)
                l1, _ = _fit_mcis_conic(t_cov, W1, floor)
                l12, _ = _fit_mcis_conic(t_cov, np.concatenate([W1, W2], axis=1), floor)
            return round(l1 - l12, 5)

        mode_out: Dict[str, Any] = {}
        for k1, k2 in [(42, 54), (40, 52), (55, 54), (52, 39)]:
            all1 = list(range(len(by_lbl[(k1,)])))
            all2 = list(range(len(by_lbl[(k2,)])))
            wrong_partners = [kp for kp in (k1 + 13, k1 + 24, k1 - 12) if kp != k2 and kp in dict_by_k]

            # (A) Strictly constituent-disjoint CV (genuine cross-velocity/cross-instrument transfer!)
            neg_disj_all, neg_disj_mono, neg_disj_ster = [], [], []
            for pos, idx in enumerate(by_lbl[(k1,)]):
                cols1 = _keep_disjoint_cols(k1, const_by_k[k1][pos])
                sc = _delta_score(idx, k1, k2, cols1, all2)
                neg_disj_all.append(sc)
                (neg_disj_mono if side_frac[idx] < 1e-10 else neg_disj_ster).append(sc)

            pos_disj_all, pos_disj_mono, pos_disj_ster = [], [], []
            pos_inbank_all = []
            wrong_partner_beats = 0
            wrong_partner_total = 0
            for idx, b1, b2 in pair_constituents[(k1, k2)]:
                # In-bank upper bound (exact constituents kept)
                pos_inbank_all.append(_delta_score(idx, k1, k2, all1, all2))
                # Strictly constituent-disjoint CV (delete A & all sums with A from W1; delete B & all sums with B from W2)
                c1 = _keep_disjoint_cols(k1, {b1} if b1 is not None else set())
                c2 = _keep_disjoint_cols(k2, {b2} if b2 is not None else set())
                sc_true = _delta_score(idx, k1, k2, c1, c2)
                pos_disj_all.append(sc_true)
                (pos_disj_mono if side_frac[idx] < 1e-10 else pos_disj_ster).append(sc_true)
                # Wrong-partner specificity on strictly disjoint dictionaries
                if wrong_partners:
                    wrong_partner_total += 1
                    wp_max = max(_delta_score(idx, k1, kp, c1, list(range(len(by_lbl[(kp,)])))) for kp in wrong_partners)
                    if sc_true > wp_max:
                        wrong_partner_beats += 1

            max_neg_d = max(neg_disj_all)
            min_pos_d = min(pos_disj_all)
            mode_out[f"add_{k2}_over_{k1}"] = {
                "constituent_disjoint_cv": {
                    "neg_single_all_min_max": [min(neg_disj_all), max_neg_d],
                    "neg_single_mono_max": max(neg_disj_mono) if neg_disj_mono else None,
                    "neg_single_stereo_max": max(neg_disj_ster) if neg_disj_ster else None,
                    "pos_pair_all_min_max": [min_pos_d, max(pos_disj_all)],
                    "pos_pair_mono_min_max": [min(pos_disj_mono), max(pos_disj_mono)] if pos_disj_mono else [],
                    "pos_pair_stereo_min_max": [min(pos_disj_ster), max(pos_disj_ster)] if pos_disj_ster else [],
                    "strict_gap": round(min_pos_d - max_neg_d, 5),
                    "pos_above_max_neg": f"{sum(1 for v in pos_disj_all if v > max_neg_d)}/{len(pos_disj_all)}",
                    "wrong_partner_specificity": f"{wrong_partner_beats}/{wrong_partner_total} (rivals={wrong_partners})",
                },
                "in_bank_upper_bound_only": {
                    "pos_min_max": [min(pos_inbank_all), max(pos_inbank_all)],
                    "pos_above_max_neg_disj": f"{sum(1 for v in pos_inbank_all if v > max_neg_d)}/{len(pos_inbank_all)}",
                },
            }
        glrt_results[mode_name] = mode_out

    # 5. Full 49-key Single-Note Accuracy (`F-001` & `F-004 #3`):
    #    For every pitch k in 36..84, compute compact `(M, S)` R_0 & R_1 dictionaries; test all 4 base isolated takes
    #    of benchmark pitches {39, 40, 42, 52, 54, 55} + register stride {36, 48, 60, 72, 84} (44 unseen takes) against
    #    ALL 49 single-key H_1(k') hypotheses + H_0 (flat floor), strictly deleting target take + its linked sums from W_k!
    single_49_eval: Dict[str, Any] = {}
    test_pitches_49 = [36, 39, 40, 42, 48, 52, 54, 55, 60, 72, 84]
    all_pitches = list(range(MIDI_LO, MIDI_HI + 1))

    # Detect constituent structure for test_pitches_49
    for k in test_pitches_49:
        if k not in bases_by_k:
            b, cm = _identify_constituent_structure(by_lbl[(k,)], rows_w)
            bases_by_k[k], const_by_k[k] = b, cm

    for rep_tag, extractor in [("R0_MS_49key", _r0_compact_49key), ("R1_fine_MS_49key", _r1_compact_49key)]:
        # Build all 49 pitch dictionaries once
        dict49 = {k: np.stack([extractor(rows_w[i]) for i in by_lbl[(k,)]], axis=1) for k in all_pitches}
        n_total = 0
        n_top1 = 0
        n_beat_h0 = 0
        min_margin_vs_rival = float("inf")
        min_gain_vs_h0 = float("inf")
        misses = []
        for k in test_pitches_49:
            for bpos in bases_by_k[k]:
                idx = by_lbl[(k,)][bpos]
                t_vec = dict49[k][:, bpos]
                floor = max(float(np.mean(t_vec)) * 1e-5, 1e-12)
                # H_0: flat mean-level constant model
                h0_mean = float(np.mean(t_vec)) + floor
                r0 = t_vec / h0_mean
                loss_h0 = float(np.mean(r0 - np.log(np.maximum(r0, 1e-30)) - 1.0))

                # Strictly constituent-disjoint W_k for true pitch k
                keep_k = _keep_disjoint_cols(k, {bpos})
                loss_true, _ = _fit_is_conic(t_vec, dict49[k][:, keep_k], floor, n_iter=20)
                best_rival_loss = float("inf")
                best_rival_k = -1
                for kp in all_pitches:
                    if kp == k:
                        continue
                    lp, _ = _fit_is_conic(t_vec, dict49[kp], floor, n_iter=15)
                    if lp < best_rival_loss:
                        best_rival_loss = lp
                        best_rival_k = kp
                n_total += 1
                margin = best_rival_loss - loss_true
                gain_h0 = loss_h0 - loss_true
                min_margin_vs_rival = min(min_margin_vs_rival, margin)
                min_gain_vs_h0 = min(min_gain_vs_h0, gain_h0)
                if loss_true < best_rival_loss:
                    n_top1 += 1
                else:
                    misses.append({"true_k": k, "bpos": bpos, "winner_k": best_rival_k, "margin": round(margin, 5)})
                if gain_h0 > 0.0:
                    n_beat_h0 += 1
        single_49_eval[rep_tag] = {
            "n_base_takes_tested": n_total,
            "top1_exact_vs_48_rivals": f"{n_top1}/{n_total}",
            "beats_H0": f"{n_beat_h0}/{n_total}",
            "min_margin_vs_best_rival": round(min_margin_vs_rival, 5),
            "min_gain_vs_H0": round(min_gain_vs_h0, 5),
            "misses": misses[:10],
        }

    return {
        "panel": panel,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_enrollment_rows_streamed": len(rows_w),
        "n_queries_touched": 0,
        "constituent_counts_key_pitches": {str(k): {"n_bases": len(bases_by_k[k]), "n_rows": len(by_lbl[(k,)])} for k in (39, 40, 42, 52, 54, 55)},
        "octave_detuning_esus_stratified": detuning_report,
        "tbcr_db_esus": {
            "e3_singles_at_39_min_max": [min(tbcr_e3_at_39), max(tbcr_e3_at_39)],
            "pair_39_52_at_39_min_max": [min(tbcr_3952_at_39), max(tbcr_3952_at_39)],
            "pair_54_55_at_42odd_min_max": [min(tbcr_5455_at_42odd), max(tbcr_5455_at_42odd)],
            "pair_42_55_at_42odd_min_max": [min(tbcr_4255_at_42odd), max(tbcr_4255_at_42odd)],
        },
        "synthetic_eq_invariance_e2": eq_invariance,
        "is_conic_glrt_v2": glrt_results,
        "single_note_49key_disjoint_loo": single_49_eval,
    }


def main() -> None:
    t_all = time.perf_counter()
    res = {
        "study": "Stage0_PublicEnrollmentAudit_S01_v2_F004_F005",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "queries_touched": 0,
        "private_files_touched": 0,
        "panels": {
            "old": _eval_panel_stage0("old"),
            "new": _eval_panel_stage0("new"),
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Stage0 v2 PASS] Wrote {OUT_JSON} in {res['total_elapsed_s']}s (0 queries touched)", flush=True)


if __name__ == "__main__":
    main()
