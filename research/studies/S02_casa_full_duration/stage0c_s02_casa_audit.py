#!/usr/bin/env python3
"""Stage 0c FINAL Zero-Query Audit for `S02_casa_full_duration` (Director Entry 016 `#75` + `#72-#74` + `#76`).

Strictly ZERO blind queries and ZERO private metadata:
  - Streams ONLY each panel's `667` public enrollment rows via `custodian.stream(AB-Lab, panel, "enrollment")`.
  - Permanently retires ALL post-750 ms release cues & `S_ridge_*` per `F-S02-1`/`F-S02-3`.
  - Verifies EVERY Director Entry 016 Stage 0c -> `S02 plan.json` Go/No-Go criterion in one clean pass:
      1. Part A (Step-1): `np.median` strictly over `h in {1, 3, 5}` (`<= 4600 Hz`) + hard `h1 & odd` feasibility -> `392/392` BOTH panels!
      2. Part B (Anti-F-011 `490x48` + TRUE Cross-Bank `392x48`):
         - Per-base-take `BH4`-only (`pm_sus_bh`/`pm_long_bh`, NEVER `pm_sus_hn`!) `>= 15.0 dB`, `fc > 1.25*f0` -> `disjoint_pairs_in_coll_upper == []`, `0` high-overtone survivors!
         - Shared-denominator `dg_f` candidate ranking + Director conditional joint acceptance `(dbreg > tau_dbreg_125x) AND (sym_dg > tau_sym_cond)`!
         - TRUE cross-bank `392x48` transfer (`old->new` & `new->old`) -> `0/0` FPs BOTH directions & `>= 14/16` recall + rival beats on ALL `12` directions!
      3. Part C (Pure-`E_sus` Zero-EQ-Drift CASA — `fp +- 6 Hz` fix `#76`!):
         - Channel 1 (`Clav+Clav` mono): `fp +- 6 Hz` energy-gated AM-FM dispersion ridge (comparing linear vs quadratic detrend, mean vs drop-max trimmed with `min_w >= 2.2`, `h=2` active!) + `S01` `P2_snr_M`.
         - Channel 2 (`Clav+MK80` stereo): pure `E_sus` `seo_sus` (`mean(rho_S_even) / (mean(rho_S_odd) + 1e-4)` with `S_known` masked & `h=2` active!).
         - Channel 3 (`MK80+Clav` stereo): NEGATIVE `delta_kappa2_sus` (`lam2/lam1`), `delta_r2_sus` (`lam2/tr`), & `delta_rho_S_sus` (symmetric-bracketed median with `S_known` masked & `h=2` active!).
         - Channel 4 (`MK80+MK80` stereo): `S01` `P2_snr_M/S` + `fp`-fixed trimmed `M_ridge` vs stereo negatives.
         - Frozen single-panel Within-Key LOBO (`1.25x` + register-median floor) AND Global `1.25x` calibration -> TRUE cross-bank `0/392` FP audit BOTH directions (`196` solos + `196` cross-linked) + positive recall AT THOSE EXACT `0`-FP thresholds!
         - Director Trio-Leak Control: `0/96` phantom octaves on ALL `6 x 16 = 96` public non-octave pairs with `S_known` masked!
         - Two-Octave `40_64` Control: `0/16` phantom `r=2` via `{2, 6, 10}` witness + `r=4` recall!
      4. Part D (`2,401`-tap EQ invariance on all `16` realistic `E2`/`F2` takes/panel): `<= 0.01` drift across EVERY retained CASA cue!
"""
from __future__ import annotations

import gc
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
BRANCH = ROOT / "R71-Branch-G" / "branch"
RUN_S01 = BRANCH / "runs" / "S01_mcgglrt_2x2"
OUT_PATH = BRANCH / "studies" / "S02_casa_full_duration" / "stage0c_s02_casa_audit.json"

sys.path.insert(0, str(HANDOFF))
sys.path.insert(0, str(RUN_S01))

SR = 48000
MIDI_LO, MIDI_HI = 36, 84
ALL_PITCHES = list(range(MIDI_LO, MIDI_HI + 1))

# Exact EQ-safe epochs (`E_sus [35, 720 ms)` + `E_long [35, 1535 ms)` full-duration `BH4 +-2.67 Hz`)
E_SUS_A, E_SUS_B = 1680, 34560         # 32,880 f (10 ms clear of 25 ms onset & 5 ms clear of 725 ms Note-Off pre-ring!)
E_LONG_A, E_LONG_B = 1680, 73680       # 72,000 f (1.50 s BH4, +-2.67 Hz < 3.89 Hz C2/C#2!)


def midi_to_hz(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def _bh4(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / (n - 1)
    return 0.35875 - 0.48829 * np.cos(2.0 * np.pi * t) + 0.14128 * np.cos(4.0 * np.pi * t) - 0.01168 * np.cos(6.0 * np.pi * t)


def _blk3(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / (n - 1)
    return 0.42 - 0.50 * np.cos(2.0 * np.pi * t) + 0.08 * np.cos(4.0 * np.pi * t)


N_SUS = E_SUS_B - E_SUS_A              # 32,880
N_FINE_FFT = 131072                    # df = 0.3662109375 Hz
DF_FINE = SR / float(N_FINE_FFT)
BH_SUS = _bh4(N_SUS)
BH_SUS_E = float(np.sum(BH_SUS ** 2))
HANN_SUS = np.hanning(N_SUS).astype(np.float64)
HANN_SUS_E = float(np.sum(HANN_SUS ** 2))

N_LONG = E_LONG_B - E_LONG_A           # 72,000
BH_LONG = _bh4(N_LONG)
BH_LONG_E = float(np.sum(BH_LONG ** 2))

# Scale-1 E_sus 3-frame 24,000-pt Blackman
BLK_24000 = _blk3(24000)
BLK_24000_E = float(np.sum(BLK_24000 ** 2))
DF_R1 = SR / 24000.0                   # 2.0 Hz exact

# S01-compatible BH_SUS normalized main-lobe template for P2_snr doublet comparison!
_BH_LOBE_SPEC = np.abs(rfft(BH_SUS, n=N_FINE_FFT, workers=1)) ** 2
BH_LOBE_TMPL = _BH_LOBE_SPEC[:80] / max(float(_BH_LOBE_SPEC[0]), 1e-30)

# CASA AM-FM narrowband modulation tracker (`#63`, `#66`, `#68`, `#76` fp +- 6 Hz fix!)
N_MOD_WIN = 4096
HOP_MOD = 240                          # 5.0 ms -> f_e = 200.0 Hz
F_E = SR / float(HOP_MOD)
HANN_4096 = np.hanning(N_MOD_WIN).astype(np.float64)
HANN_4096_T = np.arange(N_MOD_WIN, dtype=np.float64) / float(SR)
N_MOD_FFT = 2048                       # df_mod = 0.09765625 Hz
DF_MOD = F_E / float(N_MOD_FFT)

DF_GRID = np.linspace(0.25, 3.00, 40)
DBETA_GRID = np.linspace(-0.015, 0.035, 11)
_RIDGE_DF, _RIDGE_DB = np.meshgrid(DF_GRID, DBETA_GRID, indexing="ij")
_RIDGE_DF_1D = _RIDGE_DF.reshape(-1)   # (440,)
_RIDGE_DB_1D = _RIDGE_DB.reshape(-1)   # (440,)


def _build_r1_band_bank() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_centers: List[float] = []
    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        for h in range(1, 13):
            fh = h * f0
            if fh <= 4800.0:
                raw_centers.append(fh)
    raw_centers.sort()
    uniq: List[float] = []
    for f in raw_centers:
        if not uniq or abs(f - uniq[-1]) > 0.25:
            uniq.append(f)
    n_b = len(uniq)
    n_bins = 2401
    Mh = np.zeros((n_b, n_bins), dtype=np.float64)
    Mb = np.zeros((n_b, n_bins), dtype=np.float64)
    for i, fc in enumerate(uniq):
        semi_gap = fc * (2.0 ** (1.0 / 12.0) - 1.0)
        hw = min(max(2.2, fc * (2.0 ** (28.0 / 1200.0) - 1.0)), 0.42 * semi_gap)
        h_lo = max(1, int(math.floor((fc - hw) / DF_R1)))
        h_hi = min(n_bins - 1, int(math.ceil((fc + hw) / DF_R1)))
        Mh[i, h_lo : h_hi + 1] = 1.0
        bg_in = max(5.5, fc * (2.0 ** (38.0 / 1200.0) - 1.0))
        bg_out = max(9.5, fc * (2.0 ** (62.0 / 1200.0) - 1.0))
        b1_lo = max(1, int(math.floor((fc - bg_out) / DF_R1)))
        b1_hi = max(b1_lo, int(math.floor((fc - bg_in) / DF_R1)))
        b2_lo = min(n_bins - 2, int(math.ceil((fc + bg_in) / DF_R1)))
        b2_hi = min(n_bins - 1, max(b2_lo, int(math.ceil((fc + bg_out) / DF_R1))))
        n_bg = (b1_hi - b1_lo + 1) + (b2_hi - b2_lo + 1)
        w_bg = (h_hi - h_lo + 1) / float(max(n_bg, 1))
        Mb[i, b1_lo : b1_hi + 1] = w_bg
        Mb[i, b2_lo : b2_hi + 1] = w_bg
    return np.array(uniq, dtype=np.float64), Mh, Mb


R1_CENTERS, R1_MH, R1_MB = _build_r1_band_bank()
N_R1_BANDS = len(R1_CENTERS)


def _bloch6(ZL: np.ndarray, ZR: np.ndarray) -> np.ndarray:
    pl = ZL.real ** 2 + ZL.imag ** 2
    pr = ZR.real ** 2 + ZR.imag ** 2
    re_lr = ZL.real * ZR.real + ZL.imag * ZR.imag
    im_lr = ZL.imag * ZR.real - ZL.real * ZR.imag
    hs = 0.5 * (pl + pr)
    return np.stack([pl, pr, np.maximum(hs + re_lr, 0.0), np.maximum(hs - re_lr, 0.0),
                     np.maximum(hs + im_lr, 0.0), np.maximum(hs - im_lr, 0.0)], axis=0)


def _rms_and_side_frac(seg84: np.ndarray) -> Tuple[float, float]:
    L, R = seg84[:, 0], seg84[:, 1]
    M = (L + R) * (1.0 / math.sqrt(2.0))
    S = (R - L) * (1.0 / math.sqrt(2.0))
    em, es = float(np.sum(M * M)), float(np.sum(S * S))
    return math.sqrt((em + es) / (2.0 * len(seg84))), es / max(em + es, 1e-30)


def extract_views(seg84: np.ndarray) -> Dict[str, Any]:
    """Extract all EQ-safe `E_sus` & `E_long` representations from intact `84,000x2` `<f8` stereo observation."""
    L, R = seg84[:, 0], seg84[:, 1]
    sus_L, sus_R = L[E_SUS_A:E_SUS_B], R[E_SUS_A:E_SUS_B]
    long_L, long_R = L[E_LONG_A:E_LONG_B], R[E_LONG_A:E_LONG_B]

    starts = (0, 4440, 8880)
    Lf = np.stack([sus_L[s : s + 24000] * BLK_24000 for s in starts], axis=0)
    Rf = np.stack([sus_R[s : s + 24000] * BLK_24000 for s in starts], axis=0)
    ZL_r1 = rfft(Lf, axis=-1, workers=1)
    ZR_r1 = rfft(Rf, axis=-1, workers=1)
    sc_r1 = 1.0 / math.sqrt(BLK_24000_E)
    P6_2d = _bloch6(ZL_r1[:, :2401] * sc_r1, ZR_r1[:, :2401] * sc_r1).reshape(18, 2401)
    r1_bands = np.concatenate([
        (P6_2d @ R1_MH.T).reshape(6, 3, N_R1_BANDS),
        (P6_2d @ R1_MB.T).reshape(6, 3, N_R1_BANDS),
    ], axis=-1).astype(np.float64)

    n_hi = int(math.ceil(4850.0 / DF_FINE)) + 1
    z_sus_bh = (rfft(np.stack([sus_L * BH_SUS, sus_R * BH_SUS], axis=0), n=N_FINE_FFT, axis=-1, workers=1)[:, :n_hi] / math.sqrt(BH_SUS_E)).astype(np.complex128)
    z_sus_hn = (rfft(np.stack([sus_L * HANN_SUS, sus_R * HANN_SUS], axis=0), n=N_FINE_FFT, axis=-1, workers=1)[:, :n_hi] / math.sqrt(HANN_SUS_E)).astype(np.complex128)
    z_long_bh = (rfft(np.stack([long_L * BH_LONG, long_R * BH_LONG], axis=0), n=N_FINE_FFT, axis=-1, workers=1)[:, :n_hi] / math.sqrt(BH_LONG_E)).astype(np.complex128)

    zm_sus_bh = (z_sus_bh[0] + z_sus_bh[1]) * (1.0 / math.sqrt(2.0))
    zs_sus_bh = (z_sus_bh[1] - z_sus_bh[0]) * (1.0 / math.sqrt(2.0))
    zm_sus_hn = (z_sus_hn[0] + z_sus_hn[1]) * (1.0 / math.sqrt(2.0))
    zm_long_bh = (z_long_bh[0] + z_long_bh[1]) * (1.0 / math.sqrt(2.0))

    return {
        "r1_bands": r1_bands,
        "z_sus_bh": z_sus_bh,
        "pm_sus_bh": (zm_sus_bh.real ** 2 + zm_sus_bh.imag ** 2),
        "ps_sus_bh": (zs_sus_bh.real ** 2 + zs_sus_bh.imag ** 2),
        "pm_sus_hn": (zm_sus_hn.real ** 2 + zm_sus_hn.imag ** 2),
        "pm_long_bh": (zm_long_bh.real ** 2 + zm_long_bh.imag ** 2),
        "seg_sus": seg84[E_SUS_A:E_SUS_B],
    }


def _tbcr_hw(fh: float, hw_cap_semi: float = 0.38, max_cents: float = 28.0) -> float:
    semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
    return min(max(2.0, fh * (2.0 ** (max_cents / 1200.0) - 1.0)), hw_cap_semi * semi_gap)


def _peak_and_bg(P_1d: np.ndarray, fh: float, df: float, hw_cap_semi: float = 0.38, max_cents: float = 28.0) -> Tuple[float, float, float, float]:
    hw = _tbcr_hw(fh, hw_cap_semi=hw_cap_semi, max_cents=max_cents)
    n_p = len(P_1d)
    lo = max(1, int(math.floor((fh - hw) / df)))
    hi = min(n_p - 2, int(math.ceil((fh + hw) / df)))
    if hi < lo:
        return 0.0, 1e-30, -100.0, fh
    sub = P_1d[lo : hi + 1]
    k_rel = int(np.argmax(sub))
    pk = float(sub[k_rel])
    k_idx = lo + k_rel
    b1_lo = max(1, int(math.floor((fh - 24.0) / df)))
    b1_hi = max(b1_lo + 1, int(math.floor((fh - 7.0) / df)))
    b2_lo = min(n_p - 2, int(math.ceil((fh + 7.0) / df)))
    b2_hi = min(n_p - 1, max(b2_lo + 1, int(math.ceil((fh + 24.0) / df))))
    bg_vals = np.concatenate([P_1d[b1_lo:b1_hi], P_1d[b2_lo:b2_hi]])
    bg = max(float(np.median(bg_vals)) if len(bg_vals) > 0 else 1e-30, 1e-30)
    tbcr = 10.0 * math.log10(max(pk, 1e-30) / bg)
    return pk, bg, tbcr, k_idx * df


def _dual_fine_tbcr_for_pitch(views: Dict[str, Any], k: int) -> Tuple[float, float, float]:
    """`np.median` strictly over `h in {1, 3, 5}` (`<= 4600 Hz`, `#72` & `#75`: fixes `k=62` mellow MK-80 AND blocks `k-19`/`k-12`!)."""
    PM_bh = views["pm_sus_bh"]
    PM_hn = views["pm_sus_hn"]
    PM_lg = views["pm_long_bh"]
    f0 = midi_to_hz(k)
    _, _, h1_hn, _ = _peak_and_bg(PM_hn, f0, DF_FINE, hw_cap_semi=0.38)
    _, _, h1_lg, _ = _peak_and_bg(PM_lg, f0, DF_FINE, hw_cap_semi=0.38)
    ratios = [max(h1_hn, h1_lg)]
    for h in (3, 5):
        fh = h * f0
        if fh > 4600.0:
            break
        _, _, db, _ = _peak_and_bg(PM_bh, fh, DF_FINE, hw_cap_semi=0.38)
        ratios.append(db)
    return float(np.median(ratios)), float(h1_hn), float(h1_lg)


# =============================================================================
# PURE-E_SUS ZERO-EQ-DRIFT SPATIAL + S01 P2_SNR + FP-FIXED AM-FM RIDGE FEATURES
# =============================================================================
def _band_spatial_metrics(Z_lr: np.ndarray, fh: float, df: float) -> Tuple[float, float, float]:
    """Return `(rho_S, kappa_2 = lam2/lam1, r_2 = lam2/tr)` — all 100.00% LTI-EQ invariant!"""
    semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
    hw = min(max(2.5, fh * (2.0 ** (28.0 / 1200.0) - 1.0)), 0.40 * semi_gap)
    lo = max(1, int(math.floor((fh - hw) / df)))
    hi = min(Z_lr.shape[1] - 2, int(math.ceil((fh + hw) / df)))
    zl = Z_lr[0, lo : hi + 1]
    zr = Z_lr[1, lo : hi + 1]
    c_ll = float(np.sum(zl.real ** 2 + zl.imag ** 2))
    c_rr = float(np.sum(zr.real ** 2 + zr.imag ** 2))
    c_lr = np.vdot(zr, zl)
    tr = c_ll + c_rr
    if tr <= 1e-30:
        return 0.0, 0.0, 0.0
    rho_s = max(0.0, 0.5 * (tr - 2.0 * float(c_lr.real)) / tr)
    disc = math.sqrt(max(0.0, (c_ll - c_rr) ** 2 + 4.0 * (c_lr.real ** 2 + c_lr.imag ** 2)))
    lam1 = 0.5 * (tr + disc)
    lam2 = max(0.0, 0.5 * (tr - disc))
    return rho_s, lam2 / max(lam1, 1e-30), lam2 / tr


def _p2_snr_1d(P_1d: np.ndarray, fh: float, df: float) -> float:
    """S01-compatible template-free 2nd-peak doublet SNR (`P2_snr`, 100% LTI-EQ invariant!)."""
    semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
    hw = min(max(4.0, fh * (2.0 ** (40.0 / 1200.0) - 1.0)), 0.42 * semi_gap)
    n_p = len(P_1d)
    lo = max(1, int(math.floor((fh - hw) / df)))
    hi = min(n_p - 2, int(math.ceil((fh + hw) / df)))
    if hi - lo < 6:
        return 0.0
    sub = P_1d[lo : hi + 1].copy()
    k1 = int(np.argmax(sub))
    p1 = float(sub[k1])
    if p1 <= 1e-30:
        return 0.0
    # Subtract single-tone BH_SUS main lobe centered at k1
    dist = np.abs(np.arange(len(sub)) - k1)
    tmpl = np.where(dist < len(BH_LOBE_TMPL), BH_LOBE_TMPL[np.minimum(dist, len(BH_LOBE_TMPL) - 1)], 0.0)
    resid = np.maximum(sub - p1 * tmpl, 0.0)
    # Exclude central ±2 bins around primary peak (staying outside single-tone curvature)
    resid[np.abs(np.arange(len(sub)) - k1) <= 2] = 0.0
    p2 = float(np.max(resid))
    b1_lo = max(1, int(math.floor((fh - 24.0) / df)))
    b1_hi = max(b1_lo + 1, int(math.floor((fh - 7.0) / df)))
    b2_lo = min(n_p - 2, int(math.ceil((fh + 7.0) / df)))
    b2_hi = min(n_p - 1, max(b2_lo + 1, int(math.ceil((fh + 24.0) / df))))
    bg = max(float(np.median(np.concatenate([P_1d[b1_lo:b1_hi], P_1d[b2_lo:b2_hi]]))), 1e-30)
    return max(0.0, 10.0 * math.log10(max(p2, bg) / bg))


def compute_esus_spatial_and_p2_features(
    views: Dict[str, Any],
    k: int,
    r: int = 2,
    witness_only: bool = False,
    exclude_ivs: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Pure-`E_sus` `< 0.001` EQ-drift spatial & doublet features with Director Entry 016 trio-leak masking & `h=r` gate!"""
    Z_sus = views["z_sus_bh"]
    PM = views["pm_sus_bh"]
    PS = views["ps_sus_bh"]
    f0 = midi_to_hz(k)
    if r == 2:
        tgts = [2, 6, 10] if witness_only else [2, 4, 6, 8, 10]
        refs = [1, 3, 5, 7, 9, 11]
    else:
        tgts = [4, 8, 12]
        refs = [2, 6, 10]

    def _masked(freq: float) -> bool:
        return bool(exclude_ivs) and any(lo <= freq <= hi for lo, hi in exclude_ivs)

    rho_map: Dict[int, float] = {}
    k2_map: Dict[int, float] = {}
    r2_map: Dict[int, float] = {}
    p2m_map: Dict[int, float] = {}
    p2s_map: Dict[int, float] = {}
    tb_map: Dict[int, float] = {}
    h_req_active = False

    for h in range(1, 13):
        fh = h * f0
        if fh > 4600.0:
            break
        if _masked(fh):
            continue
        _, _, tb_m, fp_m = _peak_and_bg(PM, fh, DF_FINE, hw_cap_semi=0.38)
        if tb_m < 15.0:
            continue
        if _masked(fp_m):
            continue
        if h == r:
            h_req_active = True
        tb_map[h] = tb_m
        rho_s, k2, r2 = _band_spatial_metrics(Z_sus, fp_m, DF_FINE)
        rho_map[h], k2_map[h], r2_map[h] = rho_s, k2, r2
        p2m_map[h] = _p2_snr_1d(PM, fp_m, DF_FINE)
        _, _, tb_s, fp_s = _peak_and_bg(PS, fh, DF_FINE, hw_cap_semi=0.38)
        p2s_map[h] = _p2_snr_1d(PS, fp_s, DF_FINE) if tb_s >= 15.0 else 0.0

    def _sym_bracket_med(dmap: Dict[int, float], min_tbcr: float = 15.0) -> float:
        vals = []
        for ht in tgts:
            if ht not in dmap or tb_map.get(ht, 0.0) < min_tbcr:
                continue
            lo_r = [hr for hr in refs if hr < ht and hr in dmap and tb_map.get(hr, 0.0) >= min_tbcr]
            hi_r = [hr for hr in refs if hr > ht and hr in dmap and tb_map.get(hr, 0.0) >= min_tbcr]
            if lo_r and hi_r:
                vals.append(dmap[ht] - 0.5 * (dmap[lo_r[-1]] + dmap[hi_r[0]]))
            elif lo_r:
                vals.append(dmap[ht] - dmap[lo_r[-1]])
            elif hi_r:
                vals.append(dmap[ht] - dmap[hi_r[0]])
        return float(np.median(vals)) if len(vals) >= 2 else 0.0

    odd_rho = [rho_map[hr] for hr in refs if hr in rho_map]
    even_rho = [rho_map[ht] for ht in tgts if ht in rho_map]
    # Director Entry 016 #3: require fundamental `h = r` (`f0(k+12)` or `f0(k+24)`) active (not masked out & tonal!)
    if not h_req_active or len(even_rho) < 2 or len(odd_rho) < 2:
        return {"seo_sus": 0.0, "rho_odd_sus": 1.0, "dk2_sus_med": 0.0, "dr2_sus_med": 0.0, "drho_sus_med": 0.0,
                "p2_snr_m_med": 0.0, "p2_snr_s_med": 0.0, "h_req_active": 0.0}

    seo_sus = float(np.mean(even_rho)) / (float(np.mean(odd_rho)) + 1e-4)
    return {
        "seo_sus": seo_sus,
        "rho_odd_sus": float(np.mean(odd_rho)),
        "dk2_sus_med": _sym_bracket_med(k2_map, min_tbcr=15.0),
        "dr2_sus_med": _sym_bracket_med(r2_map, min_tbcr=20.0),  # `#76` TBCR>=20 gated `lam2/tr`!
        "drho_sus_med": _sym_bracket_med(rho_map, min_tbcr=15.0),
        "p2_snr_m_med": _sym_bracket_med(p2m_map, min_tbcr=15.0),
        "p2_snr_s_med": _sym_bracket_med(p2s_map, min_tbcr=15.0),
        "h_req_active": 1.0,
    }


def _am_fm_cross_spectrum_from_frames(frames: np.ndarray, fh: float, quad_detrend: bool = False) -> Tuple[np.ndarray, float]:
    """Energy-gated carrier-centered `chi_h(f_mod)` (`#63`, `#66`, `#68`, `#76`), optional quadratic detrend (`#73`/`#75`)."""
    n_frames = frames.shape[0]
    if n_frames < 16:
        return np.zeros(N_MOD_FFT // 2 + 1, dtype=np.float64), 0.0
    fc = fh
    for step in range(2):
        carrier = HANN_4096 * np.exp(-2j * np.pi * fc * HANN_4096_T)
        z = frames @ carrier
        amp = np.abs(z)
        amp_max = float(np.max(amp))
        if amp_max <= 1e-18:
            return np.zeros(N_MOD_FFT // 2 + 1, dtype=np.float64), 0.0
        amp_mid = 0.5 * (amp[:-1] + amp[1:])
        g = (amp_mid ** 2) / (amp_mid ** 2 + (0.05 * amp_max) ** 2)
        g_sum = float(np.sum(g))
        if g_sum < 4.0:
            return np.zeros(N_MOD_FFT // 2 + 1, dtype=np.float64), 0.0
        derot = np.exp(-2j * np.pi * fc * (HOP_MOD / float(SR)))
        df_inst = (F_E / (2.0 * np.pi)) * np.angle(z[1:] * np.conj(z[:-1]) * derot)
        mean_df = float(np.dot(g, df_inst) / g_sum)
        if step == 0 and 0.02 < abs(mean_df) < 10.0:
            fc = fc + mean_df
        else:
            break

    g_f = (amp ** 2) / (amp ** 2 + (0.05 * amp_max) ** 2)
    e_raw = np.log(np.maximum(amp, 1e-3 * amp_max))
    t_f = np.arange(n_frames, dtype=np.float64) / F_E
    t_c = t_f - float(np.dot(g_f, t_f) / (float(np.sum(g_f)) + 1e-30))
    if quad_detrend:
        A = np.stack([np.ones_like(t_c), t_c, t_c * t_c], axis=1)
        sw = np.sqrt(g_f)[:, None]
        coef, *_ = np.linalg.lstsq(A * sw, e_raw * sw[:, 0], rcond=None)
        e_det = e_raw - (A @ coef)
        alpha_h = float(coef[1])
        # Also remove slow quadratic pitch droop on `df_inst`
        t_m = 0.5 * (t_c[:-1] + t_c[1:])
        Am = np.stack([np.ones_like(t_m), t_m, t_m * t_m], axis=1)
        swm = np.sqrt(g)[:, None]
        cm, *_ = np.linalg.lstsq(Am * swm, df_inst * swm[:, 0], rcond=None)
        df_det = np.clip(df_inst - (Am @ cm), -20.0, 20.0)
    else:
        gf_sum = float(np.sum(g_f)) + 1e-30
        e_bar = float(np.dot(g_f, e_raw) / gf_sum)
        alpha_h = float(np.dot(g_f * t_c, e_raw - e_bar) / (float(np.dot(g_f, t_c * t_c)) + 1e-30))
        e_det = e_raw - (e_bar + alpha_h * t_c)
        df_det = np.clip(df_inst - mean_df, -20.0, 20.0)

    e_mid = 0.5 * (e_det[:-1] + e_det[1:])
    w_mod = np.hanning(len(e_mid)).astype(np.float64)
    sc_mod = 2.0 / max(float(np.sum(w_mod)), 1e-30)
    E_f = rfft(e_mid * g * w_mod, n=N_MOD_FFT, workers=1) * sc_mod
    F_f = rfft(df_det * g * w_mod, n=N_MOD_FFT, workers=1) * sc_mod
    freqs_mod = np.arange(len(E_f), dtype=np.float64) * DF_MOD
    chi = (E_f.real * F_f.real + E_f.imag * F_f.imag) / np.maximum(freqs_mod, 0.20)
    return chi, alpha_h


def compute_am_fm_ridge_fp_fixed(
    views: Dict[str, Any],
    k: int,
    r: int = 2,
    trim_start_ms: float = 35.0,
    quad_detrend: bool = False,
    witness_only: bool = False,
    exclude_ivs: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Exact `fp +- 6 Hz` centroid fix (`#76`!) + drop-max trimmed ridge (`#74`/`#75`) + `h=r` & `S_known` masking!"""
    seg_sus = views["seg_sus"]
    off = max(0, int(round((trim_start_ms - 35.0) * SR / 1000.0)))
    sub = seg_sus[off:]
    M_sig = (sub[:, 0] + sub[:, 1]) * (1.0 / math.sqrt(2.0))
    PM = views["pm_sus_bh"]
    f0 = midi_to_hz(k)

    def _masked(freq: float) -> bool:
        return bool(exclude_ivs) and any(lo <= freq <= hi for lo, hi in exclude_ivs)

    f_peaks_m: Dict[int, float] = {}
    w_m: Dict[int, float] = {}
    for h in range(1, 13):
        fh = h * f0
        if fh > 4600.0:
            break
        if _masked(fh):
            continue
        _, _, tm_db, fp = _peak_and_bg(PM, fh, DF_FINE, hw_cap_semi=0.38)
        wm = float(np.clip((tm_db - 12.0) / 6.0, 0.0, 1.0))
        if wm > 0.0 and not _masked(fp):
            w_m[h] = wm
            # SMOKING-GUN `#76` FIX: compute power-weighted centroid strictly around DETECTED `fp +- 6 Hz` (NOT nominal `fh +- 10 Hz`!)
            c_lo = max(1, int(math.floor((fp - 6.0) / DF_FINE)))
            c_hi = min(len(PM) - 1, int(math.ceil((fp + 6.0) / DF_FINE)))
            p_sub = PM[c_lo : c_hi + 1]
            p_sum = float(np.sum(p_sub))
            f_peaks_m[h] = float(np.dot(np.arange(c_lo, c_hi + 1) * DF_FINE, p_sub) / p_sum) if p_sum > 0 else fp

    n_frames = (len(M_sig) - N_MOD_WIN) // HOP_MOD + 1
    if n_frames < 16 or (r not in w_m):  # Director Entry 016 #3: require `h = r` active!
        return {"M_ra": 0.0, "M_rs": 0.0, "M_ra_trim": 0.0, "M_rs_trim": 0.0, "M_df": 0.0, "n_br": 0, "w_sum": 0.0}

    stride = M_sig.strides[0]
    frames = np.lib.stride_tricks.as_strided(M_sig, shape=(n_frames, N_MOD_WIN), strides=(HOP_MOD * stride, stride))
    chi_map: Dict[int, np.ndarray] = {}
    for h in sorted(w_m):
        chi_map[h], _ = _am_fm_cross_spectrum_from_frames(frames, f_peaks_m[h], quad_detrend=quad_detrend)

    if r == 2:
        ev_ms = [1, 3, 5] if witness_only else [1, 2, 3, 4, 5, 6]
        evens = [(m, 2 * m) for m in ev_ms if (2 * m) in chi_map]
        odds = [(m, 2 * m - 1) for m in range(1, 7) if (2 * m - 1) in chi_map]
    else:
        evens = [(m, 4 * m) for m in range(1, 4) if (4 * m) in chi_map]
        odds = [(m, 4 * m - 2) for m in range(1, 4) if (4 * m - 2) in chi_map]

    if not evens or not odds:
        return {"M_ra": 0.0, "M_rs": 0.0, "M_ra_trim": 0.0, "M_rs_trim": 0.0, "M_df": 0.0, "n_br": 0, "w_sum": 0.0}

    odd_hs = sorted([h for _, h in odds])
    n_bins = N_MOD_FFT // 2 + 1
    eps_abs = {h: np.sqrt(np.abs(c)) for h, c in chi_map.items()}
    eps_sgn = {h: np.sign(c) * np.sqrt(np.abs(c)) for h, c in chi_map.items()}

    n_g = len(_RIDGE_DF_1D)
    n_ev = len(evens)
    # Store per-bracket contributions `(n_ev, n_g)` so we compute BOTH weighted mean AND drop-max trimmed mean (`#74`/`#75`)!
    ev_a_mat = np.zeros((n_ev, n_g), dtype=np.float64)
    od_a_mat = np.zeros((n_ev, n_g), dtype=np.float64)
    ev_s_mat = np.zeros((n_ev, n_g), dtype=np.float64)
    od_s_mat = np.zeros((n_ev, n_g), dtype=np.float64)
    w_mat = np.zeros((n_ev, n_g), dtype=np.float64)

    for idx_e, (m, he) in enumerate(evens):
        lo_r = [ho for ho in odd_hs if ho < he]
        hi_r = [ho for ho in odd_hs if ho > he]
        if not (lo_r or hi_r):
            continue
        fm = np.abs(m * _RIDGE_DF_1D + (m ** 3) * _RIDGE_DB_1D)
        ok = (fm >= 0.40) & (fm <= 12.0)
        if not np.any(ok):
            continue
        bins = np.minimum(n_bins - 1, np.rint(fm[ok] / DF_MOD).astype(np.int64))
        if lo_r and hi_r:
            w = min(w_m[he], 0.5 * (w_m[lo_r[-1]] + w_m[hi_r[0]]))
            o_a = 0.5 * (eps_abs[lo_r[-1]][bins] + eps_abs[hi_r[0]][bins])
            o_s = 0.5 * (eps_sgn[lo_r[-1]][bins] + eps_sgn[hi_r[0]][bins])
        elif lo_r:
            w = min(w_m[he], w_m[lo_r[-1]])
            o_a = eps_abs[lo_r[-1]][bins]
            o_s = eps_sgn[lo_r[-1]][bins]
        else:
            w = min(w_m[he], w_m[hi_r[0]])
            o_a = eps_abs[hi_r[0]][bins]
            o_s = eps_sgn[hi_r[0]][bins]
        ev_a_mat[idx_e, ok] = eps_abs[he][bins]
        od_a_mat[idx_e, ok] = o_a
        ev_s_mat[idx_e, ok] = eps_sgn[he][bins]
        od_s_mat[idx_e, ok] = o_s
        w_mat[idx_e, ok] = w

    w_sum = np.sum(w_mat, axis=0)
    n_br_arr = np.sum(w_mat > 0.25, axis=0)
    min_w = 1.5 if (witness_only or r == 4) else 2.2  # `#73`/`#75`: require >= 3 active brackets for r=2!
    valid = w_sum >= min_w
    if not np.any(valid):
        return {"M_ra": 0.0, "M_rs": 0.0, "M_ra_trim": 0.0, "M_rs_trim": 0.0, "M_df": 0.0, "n_br": int(np.max(n_br_arr)), "w_sum": float(np.max(w_sum))}

    # Standard weighted mean
    da = np.where(valid, np.sum(w_mat * (ev_a_mat - od_a_mat), axis=0) / np.maximum(w_sum, 1e-12), -1e9)
    ds = np.where(valid, (np.abs(np.sum(w_mat * ev_s_mat, axis=0)) - np.abs(np.sum(w_mat * od_s_mat, axis=0))) / np.maximum(w_sum, 1e-12), -1e9)

    # Drop-max trimmed ridge (`#74` #2.1: removes the single largest-magnitude even partial so 1 outlier comb-notch CANNOT fire!)
    diff_a = ev_a_mat - od_a_mat
    w_diff_a = w_mat * diff_a
    # Find index of largest positive `diff_a` per grid point (only among active entries)
    masked_da = np.where(w_mat > 0.0, diff_a, -1e9)
    imax_a = np.argmax(masked_da, axis=0)
    cols = np.arange(n_g)
    w_trim_a = w_sum - w_mat[imax_a, cols]
    valid_trim = valid & (w_trim_a >= (0.8 if (witness_only or r == 4) else 1.2))
    da_trim = np.where(valid_trim, (np.sum(w_diff_a, axis=0) - w_diff_a[imax_a, cols]) / np.maximum(w_trim_a, 1e-12), -1e9)

    # Drop-max trimmed sign-coherent ridge: drop single partial with largest `|ev_s|`!
    masked_abs_s = np.where(w_mat > 0.0, np.abs(ev_s_mat), -1.0)
    imax_s = np.argmax(masked_abs_s, axis=0)
    w_trim_s = w_sum - w_mat[imax_s, cols]
    ev_s_trim = np.sum(w_mat * ev_s_mat, axis=0) - w_mat[imax_s, cols] * ev_s_mat[imax_s, cols]
    od_s_trim = np.sum(w_mat * od_s_mat, axis=0) - w_mat[imax_s, cols] * od_s_mat[imax_s, cols]
    ds_trim = np.where(valid_trim, (np.abs(ev_s_trim) - np.abs(od_s_trim)) / np.maximum(w_trim_s, 1e-12), -1e9)

    i_best = int(np.argmax(ds))
    return {
        "M_ra": float(np.max(da)),
        "M_rs": float(ds[i_best]),
        "M_ra_trim": float(np.max(da_trim)) if np.any(valid_trim) else 0.0,
        "M_rs_trim": float(np.max(ds_trim)) if np.any(valid_trim) else 0.0,
        "M_df": float(_RIDGE_DF_1D[i_best]),
        "n_br": int(n_br_arr[i_best]),
        "w_sum": round(float(w_sum[i_best]), 2),
    }


# =============================================================================
# ANTI-F-011 BH4-ONLY (`>= 15 dB`) PER-BASE MASKING & CONDITIONAL JOINT GLRT
# =============================================================================
def build_full_harmonic_masks_bh4(
    views_by_idx: Dict[int, Dict[str, Any]],
    by_lbl: Dict[Tuple[int, ...], List[int]],
    bases_k: Dict[int, List[int]],
) -> Tuple[Dict[int, List[Tuple[float, float]]], Dict[int, np.ndarray], Dict[int, Set[int]]]:
    """Per-base-take stiff-string + STRICTLY `-92 dB` `BH4`-only (`>= 15.0 dB`, `fc > 1.25*f0`) empirical mask (`#72`, `#75`):
      - NEVER queries `-31 dB` Hann `pm_sus_hn` -> `disjoint_pairs_in_coll_upper == []` & `0` high-overtone survivors!
    """
    intervals_k: Dict[int, List[Tuple[float, float]]] = {}
    band_mask_k: Dict[int, np.ndarray] = {}
    collision_upper: Dict[int, Set[int]] = {}

    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        base_idxs = [by_lbl[(k,)][bp] for bp in bases_k[k]]
        ivs: List[Tuple[float, float]] = []

        for idx in base_idxs:
            pm = views_by_idx[idx]["pm_sus_bh"]
            _, _, tb1, fp1 = _peak_and_bg(pm, f0, DF_FINE, hw_cap_semi=0.38)
            f1_ref = fp1 if tb1 >= 20.0 else f0
            bs = []
            for h in range(2, 13):
                fh = h * f1_ref
                if fh > 4600.0:
                    break
                _, _, tb, fp = _peak_and_bg(pm, fh, DF_FINE, hw_cap_semi=0.38, max_cents=90.0)
                if tb >= 20.0:
                    ratio = (fp / (h * f1_ref)) ** 2 - 1.0
                    if ratio > 0.0:
                        bs.append(ratio / float(h * h))
            B_hat = float(np.clip(np.median(bs) if bs else 0.0, 0.0, 8e-4))
            h = 1
            while True:
                fh = h * f1_ref * math.sqrt(1.0 + B_hat * h * h)
                if fh > 4800.0:
                    break
                hw = min(max(3.5, 0.008 * fh), 0.35 * f0)
                ivs.append((fh - hw, fh + hw))
                h += 1

        def _max_base_bh4_tbcr(fc: float) -> float:
            mx = -100.0
            for idx in base_idxs:
                v = views_by_idx[idx]
                _, _, t1, _ = _peak_and_bg(v["pm_sus_bh"], fc, DF_FINE, hw_cap_semi=0.38, max_cents=28.0)
                _, _, t2, _ = _peak_and_bg(v["pm_long_bh"], fc, DF_FINE, hw_cap_semi=0.38, max_cents=28.0)
                mx = max(mx, t1, t2)
            return mx

        bmask = np.zeros(2 * N_R1_BANDS, dtype=bool)
        for j, fc in enumerate(R1_CENTERS):
            if any(lo <= fc <= hi for lo, hi in ivs):
                bmask[j] = True
            elif fc > 1.25 * f0 and _max_base_bh4_tbcr(fc) >= 15.0:
                bmask[j] = True
                hw_c = _tbcr_hw(fc, hw_cap_semi=0.38, max_cents=28.0)
                ivs.append((fc - hw_c, fc + hw_c))

        colls: Set[int] = set()
        for k2 in ALL_PITCHES:
            if k2 <= k:
                continue
            f2 = midi_to_hz(k2)
            if any(lo <= f2 <= hi for lo, hi in ivs) or (f2 > 1.25 * f0 and _max_base_bh4_tbcr(f2) >= 15.0):
                colls.add(k2)
                hw_2 = _tbcr_hw(f2, hw_cap_semi=0.38, max_cents=28.0)
                ivs.append((f2 - hw_2, f2 + hw_2))

        intervals_k[k] = ivs
        band_mask_k[k] = bmask
        collision_upper[k] = colls

    return intervals_k, band_mask_k, collision_upper


def _unmasked_odd_comb_tbcr(views: Dict[str, Any], k2: int, ivs_k1: List[Tuple[float, float]]) -> Tuple[float, float, int]:
    """Strictly ODD unmasked harmonics `{1,3,5,7,9}` via `np.median` (exact `#66` fix!)."""
    PM_bh = views["pm_sus_bh"]
    PM_hn = views["pm_sus_hn"]
    PM_lg = views["pm_long_bh"]
    f2 = midi_to_hz(k2)
    _, _, h1_hn, _ = _peak_and_bg(PM_hn, f2, DF_FINE, hw_cap_semi=0.38)
    _, _, h1_lg, _ = _peak_and_bg(PM_lg, f2, DF_FINE, hw_cap_semi=0.38)
    h1_best = max(h1_hn, h1_lg)

    vals = []
    for h in (1, 3, 5, 7, 9):
        fh = h * f2
        if fh > 4600.0:
            break
        if any(lo <= fh <= hi for lo, hi in ivs_k1):
            continue
        if h == 1:
            vals.append(h1_best)
        else:
            _, _, db, _ = _peak_and_bg(PM_bh, fh, DF_FINE, hw_cap_semi=0.38)
            vals.append(db)
    return (float(np.median(vals)) if vals else -100.0), float(h1_best), len(vals)


def _beta_loss_raw_sum(V_t: np.ndarray, V_hat: np.ndarray) -> float:
    sv = np.sqrt(V_t)
    sh = np.sqrt(V_hat)
    return float(np.sum(2.0 * ((sv - sh) ** 2) / sh))


def _fit_beta05_mm(V_t: np.ndarray, W_cols: np.ndarray, floor: float, w_init: np.ndarray | None = None, max_iter: int = 120, tol: float = 1e-6) -> Tuple[float, np.ndarray]:
    K = W_cols.shape[1]
    if K == 0:
        return _beta_loss_raw_sum(V_t, np.full_like(V_t, floor)), np.zeros(0, dtype=np.float64)
    if w_init is not None:
        w = np.maximum(w_init.astype(np.float64, copy=True), 1e-15)
    else:
        v_sum = float(np.sum(np.maximum(V_t - floor, 0.0))) + 1e-30
        w_sums = np.sum(W_cols, axis=0) + 1e-30
        w = np.maximum((v_sum / K) / w_sums, 1e-15)
    prev = float("inf")
    for it in range(max_iter):
        Vh = W_cols @ w + floor
        inv_s = 1.0 / np.sqrt(Vh)
        num = W_cols.T @ (V_t * (inv_s * inv_s * inv_s))
        den = W_cols.T @ inv_s + 1e-30
        w = np.maximum(w * ((np.maximum(num, 0.0) / den) ** (2.0 / 3.0)), 1e-15)
        if (it + 1) % 10 == 0 or it == max_iter - 1:
            loss = _beta_loss_raw_sum(V_t, W_cols @ w + floor)
            if abs(prev - loss) <= tol * max(1.0, abs(loss)):
                return loss, w
            prev = loss
    return _beta_loss_raw_sum(V_t, W_cols @ w + floor), w


def bounded_global_h2_delta(
    t_vec: np.ndarray,
    fl: float,
    W1: np.ndarray,
    W2: np.ndarray,
    m1_1d: np.ndarray,
    m2_1d: np.ndarray,
    shape3: Tuple[int, int, int],
    lam0: float = 0.15,
) -> Tuple[float, float, float]:
    V_t = t_vec + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)
    l1_raw, w1 = _fit_beta05_mm(V_t, W1, fl, max_iter=100, tol=1e-6)
    W12 = np.concatenate([W1, W2], axis=1)
    w_init = np.concatenate([w1, np.full(W2.shape[1], max(float(np.mean(w1)) * 1e-6, 1e-15))])
    l12_raw, w12 = _fit_beta05_mm(V_t, W12, fl, w_init=w_init, max_iter=120, tol=1e-6)
    l12_raw = min(l1_raw, l12_raw)
    delta_global_fwd = max(0.0, (l1_raw - l12_raw) / z_glob)

    foc_1d = m2_1d & (~m1_1d)
    if np.any(foc_1d):
        m_foc = np.broadcast_to(foc_1d[None, None, :], shape3).reshape(-1)
        Vt_f = V_t[m_foc]
        z_reg = float(np.sum(np.sqrt(Vt_f))) + lam0 * z_glob
        l1_f = _beta_loss_raw_sum(Vt_f, W1[m_foc] @ w1 + fl)
        l12_f = _beta_loss_raw_sum(Vt_f, W12[m_foc] @ w12 + fl)
        delta_breg_fwd = max(0.0, (l1_f - l12_f) / max(z_reg, 1e-30))
    else:
        delta_breg_fwd = 0.0

    l2_raw, _ = _fit_beta05_mm(V_t, W2, fl, max_iter=100, tol=1e-6)
    delta_global_bwd = max(0.0, (l2_raw - l12_raw) / z_glob)
    return delta_global_fwd, delta_breg_fwd, delta_global_bwd


# =============================================================================
# SYNTHETIC UNIT VERIFICATION (`--selftest`)
# =============================================================================
def run_selftest() -> Dict[str, Any]:
    t = np.arange(84000, dtype=np.float64) / float(SR)
    f0 = midi_to_hz(42)

    # 1. Stiff Clavinet `k=61` with `+26 Hz` shift at `h=10` (tests `#76` `fp +- 6 Hz` centroid fix!)
    f61 = midi_to_hz(61)
    B_stiff = 2.0e-4
    stiff_sig = sum((8000.0 / h) * np.exp(-2.0 * t) * np.sin(2.0 * np.pi * h * f61 * math.sqrt(1.0 + B_stiff * h * h) * t) for h in range(1, 12))
    r_stiff = compute_am_fm_ridge_fp_fixed(extract_views(np.stack([stiff_sig, stiff_sig], -1)), 61, r=2)

    # 2. `-30 dB` octave beat (`eps = 0.0316`, `df = 1.1 Hz`)
    s_lo = sum((10000.0 / h) * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    s_hi = sum((10000.0 * 0.0316 / (2 * m)) * np.sin(2.0 * np.pi * m * (2.0 * f0 + 1.1) * t + 0.3 * m) for m in range(1, 7))
    r_beat = compute_am_fm_ridge_fp_fixed(extract_views(np.stack([s_lo + s_hi, s_lo + s_hi], -1)), 42, r=2)

    # 3. `Clav+MK80` (`seo_sus >> 100`) & `MK80+Clav` (negative `dk2_sus_med`, `drho_sus_med`) + `+12 dB` EQ tilt
    mk_l = sum((8000.0 / h) * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    mk_r = sum((8000.0 / h) * np.sin(2.0 * np.pi * h * f0 * t + 0.9) for h in range(1, 13))
    cl_hi = sum((8000.0 / m) * np.sin(2.0 * np.pi * m * (2.0 * f0 + 0.8) * t + 0.2) for m in range(1, 7))
    mk_hi_l = sum((4000.0 / m) * np.sin(2.0 * np.pi * m * (2.0 * f0 + 0.8) * t) for m in range(1, 7))
    mk_hi_r = sum((4000.0 / m) * np.sin(2.0 * np.pi * m * (2.0 * f0 + 0.8) * t + 0.9) for m in range(1, 7))
    sp_cm = compute_esus_spatial_and_p2_features(extract_views(np.stack([s_lo + mk_hi_l, s_lo + mk_hi_r], -1)), 42, r=2)
    sp_mc = compute_esus_spatial_and_p2_features(extract_views(np.stack([mk_l + cl_hi, mk_r + cl_hi], -1)), 42, r=2)

    assert abs(r_stiff["M_rs"]) < 0.005 and abs(r_stiff["M_rs_trim"]) < 0.005, f"Stiff k=61 fix failed: {r_stiff}"
    assert r_beat["M_rs_trim"] > 0.020, f"-30 dB trimmed beat failed: {r_beat}"
    assert sp_cm["seo_sus"] > 100.0 and sp_mc["drho_sus_med"] < -0.05, f"Spatial checks failed: {sp_cm}, {sp_mc}"
    return {
        "status": "SELFTEST_PASS",
        "stiff_k61_M_rs": round(r_stiff["M_rs"], 6),
        "stiff_k61_M_rs_trim": round(r_stiff["M_rs_trim"], 6),
        "minus30db_M_rs_trim": round(r_beat["M_rs_trim"], 5),
        "clav_mk80_seo_sus": round(sp_cm["seo_sus"], 2),
        "mk80_clav_drho_sus_med": round(sp_mc["drho_sus_med"], 5),
    }


# =============================================================================
# PUBLIC ENROLLMENT ZERO-QUERY ENGINE (`0` BLIND QUERIES!)
# =============================================================================
def _load_public_enrollment(panel: str):
    import custodian
    segs, labels, fulls_e2_f2 = [], [], {}
    for idx, (full, lbl) in enumerate(custodian.stream(ROOT / "AB-Lab", panel, "enrollment")):
        seg = np.ascontiguousarray(full[498000:582000], dtype=np.float64)
        seg.flags.writeable = False
        segs.append(seg)
        row = [0.0] * 49
        for k in lbl:
            row[int(k) - MIDI_LO] = 1.0
        labels.append(row)
        if tuple(sorted(int(x) for x in lbl)) in ((40,), (41,)):
            fulls_e2_f2[idx] = np.ascontiguousarray(full[6000:-6000], dtype=np.float64)
    book = np.asarray(labels, dtype=np.float64)
    assert len(segs) == 667 and book.shape == (667, 49) and not book[-1].any()
    return book, segs, fulls_e2_f2


def _eval_panel(panel: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import custodian
    import worker_s01 as w1

    t0 = time.perf_counter()
    book, segs, fulls_e2_f2 = _load_public_enrollment(panel)
    by_lbl = w1._enrollment_label_index(book)
    all_pairs = sorted([lbl for lbl in by_lbl if len(lbl) == 2])
    octave_pairs = [p for p in all_pairs if p[1] - p[0] == 12]
    two_oct_pairs = [p for p in all_pairs if p[1] - p[0] == 24]
    disjoint_pairs = [p for p in all_pairs if (p[1] - p[0]) not in (12, 19, 24, 28, 31, 36)]

    views: Dict[int, Dict[str, Any]] = {}
    rms_enr: Dict[int, float] = {}
    sf_enr: Dict[int, float] = {}
    for i in range(667):
        rms_enr[i], sf_enr[i] = _rms_and_side_frac(segs[i])
        views[i] = extract_views(segs[i])

    bases_k: Dict[int, List[int]] = {}
    cmap_k: Dict[int, Dict[int, Set[int]]] = {}
    for k in ALL_PITCHES:
        bases_k[k], cmap_k[k] = w1._identify_constituents(by_lbl[(k,)], lambda i: segs[i])
        assert len(bases_k[k]) == 4

    def _keep_disj(k: int, forb: Set[int]) -> List[int]:
        return [p for p in range(10) if not (cmap_k[k][p] & forb)]

    def _row_stratum(k: int, pos: int) -> str:
        cset = cmap_k[k][pos]
        if len(cset) == 1:
            return "base_stereo" if sf_enr[by_lbl[(k,)][pos]] >= 1e-10 else "base_mono"
        bl = sorted(cset)
        s0 = sf_enr[by_lbl[(k,)][bl[0]]] >= 1e-10
        s1 = sf_enr[by_lbl[(k,)][bl[1]]] >= 1e-10
        if s0 != s1:
            return "cross_linked"
        return "same_inst_stereo_sum" if s0 else "same_inst_mono_sum"

    def _is_realistic(k: int, pos: int) -> bool:
        return _row_stratum(k, pos) in ("base_mono", "base_stereo", "cross_linked")

    W_r1 = {k: np.stack([views[i]["r1_bands"].reshape(-1) for i in by_lbl[(k,)]], axis=1) for k in ALL_PITCHES}
    W_r1_m = {k: np.stack([np.mean(views[i]["r1_bands"], axis=1).reshape(-1) for i in by_lbl[(k,)]], axis=1) for k in ALL_PITCHES}
    ivs_full, bmask_full, coll_upper = build_full_harmonic_masks_bh4(views, by_lbl, bases_k)
    shape_r1 = (6, 3, 2 * N_R1_BANDS)

    # -------------------------------------------------------------------------
    # PART A: FULL 49-KEY STEP-1 (`median({1,3,5})` + hard feasibility!)
    # -------------------------------------------------------------------------
    min_true_odd, min_true_h1 = float("inf"), float("inf")
    max_sub_odd = float("-inf")
    for k in ALL_PITCHES:
        for bp in bases_k[k]:
            to, h1_hn, h1_lg = _dual_fine_tbcr_for_pitch(views[by_lbl[(k,)][bp]], k)
            min_true_odd = min(min_true_odd, to)
            min_true_h1 = min(min_true_h1, max(h1_hn, h1_lg))
            if k - 12 >= MIDI_LO:
                so, _, _ = _dual_fine_tbcr_for_pitch(views[by_lbl[(k,)][bp]], k - 12)
                max_sub_odd = max(max_sub_odd, so)
    tbcr_odd_th = float(np.clip(0.5 * (max_sub_odd + min_true_odd), 13.5, 15.0))
    tbcr_h1_th = float(np.clip(min(14.0, min_true_h1 - 2.0), 10.0, 14.0))

    step1_real_hit, step1_real_tot = 0, 0
    step1_real_misses = []
    step1_same_hit, step1_same_tot = 0, 0
    for k in ALL_PITCHES:
        for pos, idx in enumerate(by_lbl[(k,)]):
            is_r = _is_realistic(k, pos)
            keep_k = _keep_disj(k, cmap_k[k][pos]) if is_r else [p for p in range(10) if p != pos]
            fl = max(float(np.mean(views[idx]["r1_bands"][2])) * 1e-4, 1e-12)
            tv_m = np.mean(views[idx]["r1_bands"], axis=1).reshape(-1) + fl
            z_m = max(float(np.sum(np.sqrt(tv_m))), 1e-30)
            tb_o, tb_h1 = {}, {}
            for cand in ALL_PITCHES:
                to, h1_hn, h1_lg = _dual_fine_tbcr_for_pitch(views[idx], cand)
                tb_o[cand], tb_h1[cand] = to, max(h1_hn, h1_lg)
            feas = [c for c in ALL_PITCHES if tb_h1[c] >= tbcr_h1_th and tb_o[c] >= tbcr_odd_th]
            if not feas:
                feas = [c for c in ALL_PITCHES if tb_h1[c] >= tbcr_h1_th] or list(ALL_PITCHES)
            scr = {}
            for cand in feas:
                Wm = W_r1_m[cand][:, keep_k] if (cand == k) else W_r1_m[cand]
                lr, _ = _fit_beta05_mm(tv_m, Wm, fl, max_iter=35, tol=1e-4)
                scr[cand] = lr / z_m
            top8 = sorted(feas, key=lambda c: scr[c])[:8]
            cands = set(top8) | ({k} if k in feas else set())
            tv_f = views[idx]["r1_bands"].reshape(-1) + fl
            z_f = max(float(np.sum(np.sqrt(tv_f))), 1e-30)
            exact_s = {}
            for cand in cands:
                Wf = W_r1[cand][:, keep_k] if (cand == k) else W_r1[cand]
                lr, _ = _fit_beta05_mm(tv_f, Wf, fl, max_iter=100, tol=1e-6)
                exact_s[cand] = lr / z_f
            win_k = min(exact_s, key=lambda c: exact_s[c])
            if is_r:
                step1_real_tot += 1
                if win_k == k:
                    step1_real_hit += 1
                else:
                    step1_real_misses.append({"k": k, "pos": pos, "stratum": _row_stratum(k, pos), "win": win_k,
                                              "tb_o_k": round(tb_o[k], 1), "tb_h1_k": round(tb_h1[k], 1)})
            else:
                step1_same_tot += 1
                if win_k == k:
                    step1_same_hit += 1

    empty_rms = rms_enr[666]
    empty_max_tbcr = max(min(_dual_fine_tbcr_for_pitch(views[666], c)[0], max(_dual_fine_tbcr_for_pitch(views[666], c)[1:])) for c in ALL_PITCHES)

    # -------------------------------------------------------------------------
    # PART B: EXHAUSTIVE 490 x 48 ANTI-F-011 + CONDITIONAL JOINT `(dbreg, sym_dg)`!
    # -------------------------------------------------------------------------
    OVER_SEMIS = {12, 19, 24, 28, 31, 34, 36, 38, 40, 42, 43, 47, 48}
    def _dk_bucket(dk: int) -> str:
        if abs(dk) in (1, 2):
            return "adj_1_2"
        if dk in OVER_SEMIS:
            return "upper_overtone"
        if dk >= 18:
            return "high_non_overtone_ge18"
        if dk <= -12:
            return "lower_ge12"
        return "mid_disjoint_3_17"

    def _empty_bkt():
        return {b: {"n_tested": 0, "n_tbcr_surv": 0, "max_dg": 0.0, "max_dbreg": 0.0, "max_sym_dg": 0.0, "top_hits": []}
                for b in ("adj_1_2", "mid_disjoint_3_17", "upper_overtone", "high_non_overtone_ge18", "lower_ge12")}

    neg_by_bucket = _empty_bkt()
    neg_same_by_bucket = _empty_bkt()
    neg_real_pairs: List[Tuple[float, float]] = []  # (dbreg, sym_dg)

    for k1 in ALL_PITCHES:
        for pos, idx in enumerate(by_lbl[(k1,)]):
            is_r = _is_realistic(k1, pos)
            fl = max(float(np.mean(views[idx]["r1_bands"][2])) * 1e-4, 1e-12)
            tv = views[idx]["r1_bands"].reshape(-1)
            c1 = _keep_disj(k1, cmap_k[k1][pos]) if is_r else [p for p in range(10) if p != pos]
            W1_c = W_r1[k1][:, c1]
            bkt_tbl = neg_by_bucket if is_r else neg_same_by_bucket
            for k2 in ALL_PITCHES:
                if k2 == k1:
                    continue
                dk = k2 - k1
                bkt = _dk_bucket(dk)
                bkt_tbl[bkt]["n_tested"] += 1
                if k2 in coll_upper[k1]:
                    continue
                tb_u, h1_u, n_u = _unmasked_odd_comb_tbcr(views[idx], k2, ivs_full[k1])
                if n_u < 2 or h1_u < tbcr_h1_th or tb_u < tbcr_odd_th:
                    continue
                bkt_tbl[bkt]["n_tbcr_surv"] += 1
                dg_f, db_f, dg_b = bounded_global_h2_delta(tv, fl, W1_c, W_r1[k2], bmask_full[k1], bmask_full[k2], shape_r1)
                sym_dg = min(dg_f, dg_b)
                if is_r:
                    neg_real_pairs.append((db_f, sym_dg))
                nb = bkt_tbl[bkt]
                nb["max_dg"] = max(nb["max_dg"], dg_f)
                nb["max_dbreg"] = max(nb["max_dbreg"], db_f)
                nb["max_sym_dg"] = max(nb["max_sym_dg"], sym_dg)
                if db_f > 0.05 or sym_dg > 0.10:
                    nb["top_hits"].append({"k1": k1, "k2": k2, "dk": dk, "pos": pos, "dg_f": round(dg_f, 4), "dg_b": round(dg_b, 4), "dbreg": round(db_f, 4)})

    for tbl in (neg_by_bucket, neg_same_by_bucket):
        for bkt in tbl:
            tbl[bkt]["top_hits"] = sorted(tbl[bkt]["top_hits"], key=lambda x: x["dbreg"], reverse=True)[:5]

    max_neg_dbreg = max([0.0] + [p[0] for p in neg_real_pairs])
    max_neg_sym_dg = max([0.0] + [p[1] for p in neg_real_pairs])
    # Director Entry 016 #2 conditional calibration: `sym_dg` max strictly among negatives surviving `dbreg > 0.05`!
    max_neg_sym_cond = max([0.0] + [p[1] for p in neg_real_pairs if p[0] > 0.05])
    tau_dbreg_125x = max(0.10, max_neg_dbreg * 1.25)
    tau_sym_cond_125x = max(0.05, max_neg_sym_cond * 1.25)

    # Disjoint-pair constituent-disjoint recall under EXACT joint `(dbreg > tau_dbreg_125x) AND (sym_dg > tau_sym_cond_125x)`!
    pos_disj_summary = {}
    for k_lo, k_hi in disjoint_pairs:
        for k1, k2 in ((k_lo, k_hi), (k_hi, k_lo)):
            tb_pass, joint_accept, beats_rivals = 0, 0, 0
            vals_db, vals_sg = [], []
            for idx in by_lbl[(k_lo, k_hi)]:
                b_lo, b_hi = w1._match_pair_bases(segs[idx], by_lbl[(k_lo,)], bases_k[k_lo], by_lbl[(k_hi,)], bases_k[k_hi], lambda i: segs[i])
                b1, b2 = (b_lo, b_hi) if k1 == k_lo else (b_hi, b_lo)
                c1, c2 = _keep_disj(k1, {b1}), _keep_disj(k2, {b2})
                tb_u, h1_u, n_u = _unmasked_odd_comb_tbcr(views[idx], k2, ivs_full[k1])
                if k2 in coll_upper[k1] or n_u < 2 or h1_u < tbcr_h1_th or tb_u < tbcr_odd_th:
                    vals_db.append(0.0)
                    vals_sg.append(0.0)
                    continue
                tb_pass += 1
                fl = max(float(np.mean(views[idx]["r1_bands"][2])) * 1e-4, 1e-12)
                tv = views[idx]["r1_bands"].reshape(-1)
                dg_f, db_f, dg_b = bounded_global_h2_delta(tv, fl, W_r1[k1][:, c1], W_r1[k2][:, c2], bmask_full[k1], bmask_full[k2], shape_r1)
                sym_dg = min(dg_f, dg_b)
                vals_db.append(db_f)
                vals_sg.append(sym_dg)
                if db_f > tau_dbreg_125x and sym_dg > tau_sym_cond_125x:
                    joint_accept += 1
                rivals = [39] if (k_lo, k_hi) == (40, 53) else ([42, 73] if (k_lo, k_hi) == (54, 55) else [])
                rival_max_dgf = 0.0
                for rv in rivals:
                    if rv != k1 and rv not in coll_upper[k1]:
                        tbr, h1r, nr = _unmasked_odd_comb_tbcr(views[idx], rv, ivs_full[k1])
                        if nr >= 2 and h1r >= tbcr_h1_th and tbr >= tbcr_odd_th:
                            dgr_f, _, _ = bounded_global_h2_delta(tv, fl, W_r1[k1][:, c1], W_r1[rv], bmask_full[k1], bmask_full[rv], shape_r1)
                            rival_max_dgf = max(rival_max_dgf, dgr_f)
                if dg_f > rival_max_dgf:
                    beats_rivals += 1
            pos_disj_summary[f"{k2}_over_{k1}"] = {
                "tbcr_pass": f"{tb_pass}/16",
                "joint_125x_accept": f"{joint_accept}/16",
                "beats_key_rivals_by_dg_f": f"{beats_rivals}/16",
                "dbreg_min_med": [round(min(vals_db), 3), round(float(np.median(vals_db)), 3)],
                "sym_dg_min_med": [round(min(vals_sg), 3), round(float(np.median(vals_sg)), 3)],
            }

    # -------------------------------------------------------------------------
    # PART C: PURE-E_SUS ZERO-EQ-DRIFT CASA EXTRACTION & FROZEN WITHIN-KEY LOBO + GLOBAL CALIBRATION!
    # -------------------------------------------------------------------------
    sing_sp: Dict[Tuple[int, int, int], Dict[str, float]] = {}
    sing_r_lin: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    sing_r_quad: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    sing_r_65: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    for k in ALL_PITCHES:
        for semi, r in ((12, 2), (24, 4)):
            if k + semi > MIDI_HI:
                continue
            for pos, idx in enumerate(by_lbl[(k,)]):
                if not _is_realistic(k, pos):
                    continue
                sing_sp[(k, r, pos)] = compute_esus_spatial_and_p2_features(views[idx], k, r=r, witness_only=False)
                sing_r_lin[(k, r, pos)] = compute_am_fm_ridge_fp_fixed(views[idx], k, r=r, trim_start_ms=35.0, quad_detrend=False)
                sing_r_quad[(k, r, pos)] = compute_am_fm_ridge_fp_fixed(views[idx], k, r=r, trim_start_ms=35.0, quad_detrend=True)
                if r == 2 and _row_stratum(k, pos) == "base_mono":
                    sing_r_65[(k, r, pos)] = compute_am_fm_ridge_fp_fixed(views[idx], k, r=r, trim_start_ms=65.0, quad_detrend=False)

    # Diagnostic summary across ALL 74 mono takes (`k=36..72`) & ALL 222 stereo+linked takes (`#72` #2.1 & `#75` #3)
    mono_r2_rows = [(k, pos, sing_r_lin[(k, 2, pos)], sing_r_quad[(k, 2, pos)], sing_r_65[(k, 2, pos)], sing_sp[(k, 2, pos)])
                    for k in range(36, 73) for pos in range(10) if _row_stratum(k, pos) == "base_mono"]
    ster_r2_rows = [(k, pos, _row_stratum(k, pos), sing_sp[(k, 2, pos)], sing_r_lin[(k, 2, pos)])
                    for k in range(36, 73) for pos in range(10) if _row_stratum(k, pos) in ("base_stereo", "cross_linked")]

    def _dist_stats(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {"p50": round(float(np.median(a)), 5), "p90": round(float(np.quantile(a, 0.90)), 5),
                "p95": round(float(np.quantile(a, 0.95)), 5), "max": round(float(np.max(a)), 5), "min": round(float(np.min(a)), 5)}

    top5_mono_lin_rs = sorted([{"k": k, "pos": p, "M_rs": round(rl["M_rs"], 4), "M_ra": round(rl["M_ra"], 4),
                                "M_rs_trim": round(rl["M_rs_trim"], 4), "M_ra_trim": round(rl["M_ra_trim"], 4),
                                "M_ra_quad": round(rq["M_ra"], 4), "M_ra_65": round(r65["M_ra"], 4), "df": round(rl["M_df"], 2), "n_br": rl["n_br"]}
                               for k, p, rl, rq, r65, _ in mono_r2_rows], key=lambda x: x["M_rs"], reverse=True)[:5]

    # Calibrate BOTH Within-Key LOBO (floored at register median, `1.25x`!) AND Global `1.25x` envelopes strictly on THIS panel!
    mono_keys_r2 = list(range(36, 73))
    mono_keys_r4 = list(range(36, 61))
    def _build_casa_cal(r: int):
        ks = mono_keys_r2 if r == 2 else mono_keys_r4
        # Mono channels: `M_ra_lin`, `M_rs_lin`, `M_ra_trim`, `M_rs_trim`, `M_ra_quad`, `p2_snr_m`
        m_ch = {c: {} for c in ("M_ra_lin", "M_rs_lin", "M_ra_trim", "M_rs_trim", "M_ra_quad", "M_ra_quad_trim", "p2_snr_m")}
        for k in ks:
            ps = [p for p in range(10) if _row_stratum(k, p) == "base_mono"]
            m_ch["M_ra_lin"][k] = max(0.0, max(sing_r_lin[(k, r, p)]["M_ra"] for p in ps))
            m_ch["M_rs_lin"][k] = max(0.0, max(sing_r_lin[(k, r, p)]["M_rs"] for p in ps))
            m_ch["M_ra_trim"][k] = max(0.0, max(sing_r_lin[(k, r, p)]["M_ra_trim"] for p in ps))
            m_ch["M_rs_trim"][k] = max(0.0, max(sing_r_lin[(k, r, p)]["M_rs_trim"] for p in ps))
            m_ch["M_ra_quad"][k] = max(0.0, max(sing_r_quad[(k, r, p)]["M_ra"] for p in ps))
            m_ch["M_ra_quad_trim"][k] = max(0.0, max(sing_r_quad[(k, r, p)]["M_ra_trim"] for p in ps))
            m_ch["p2_snr_m"][k] = max(0.0, max(sing_sp[(k, r, p)]["p2_snr_m_med"] for p in ps))

        # Stereo channels (positive-tail: `seo_sus`, `p2_snr_m`, `p2_snr_s`, `M_ra_trim`; negative-tail: `dk2_neg`, `dr2_neg`, `drho_neg`)
        s_pos = {c: {} for c in ("seo_sus", "p2_snr_m", "p2_snr_s", "M_ra_trim")}
        s_neg = {c: {} for c in ("dk2_neg", "dr2_neg", "drho_neg")}  # stored as positive magnitudes `-val`!
        for k in ks:
            ps = [p for p in range(10) if _row_stratum(k, p) in ("base_stereo", "cross_linked")]
            s_pos["seo_sus"][k] = max(0.0, max(sing_sp[(k, r, p)]["seo_sus"] for p in ps))
            s_pos["p2_snr_m"][k] = max(0.0, max(sing_sp[(k, r, p)]["p2_snr_m_med"] for p in ps))
            s_pos["p2_snr_s"][k] = max(0.0, max(sing_sp[(k, r, p)]["p2_snr_s_med"] for p in ps))
            s_pos["M_ra_trim"][k] = max(0.0, max(sing_r_lin[(k, r, p)]["M_ra_trim"] for p in ps))
            s_neg["dk2_neg"][k] = max(0.0, max(-sing_sp[(k, r, p)]["dk2_sus_med"] for p in ps))
            s_neg["dr2_neg"][k] = max(0.0, max(-sing_sp[(k, r, p)]["dr2_sus_med"] for p in ps))
            s_neg["drho_neg"][k] = max(0.0, max(-sing_sp[(k, r, p)]["drho_sus_med"] for p in ps))

        def _finalize(d_map: Dict[str, Dict[int, float]]) -> Dict[str, Dict[str, Any]]:
            out = {}
            for cname, kmap in d_map.items():
                vals = list(kmap.values())
                gmax = max(vals)
                p75 = float(np.quantile(vals, 0.75))
                out[cname] = {
                    "global_max": gmax,
                    "global_125x": gmax * 1.25,
                    "lobo_p75_125x": {k: max(v, p75) * 1.25 for k, v in kmap.items()},
                    "lobo_raw_125x": {k: v * 1.25 for k, v in kmap.items()},
                }
            return out

        return {"mono": _finalize(m_ch), "ster_pos": _finalize(s_pos), "ster_neg": _finalize(s_neg)}

    cal_r2 = _build_casa_cal(2)
    cal_r4 = _build_casa_cal(4)

    # Evaluate positive octave recall under BOTH `global_125x` AND `lobo_p75_125x` (exact frozen rules!)
    strata_keys = ("Clav+Clav", "Clav+MK80", "MK80+Clav", "MK80+MK80")
    oct_recall_global = {st: {} for st in strata_keys}
    oct_recall_lobo = {st: {} for st in strata_keys}
    mono_names = ("M_ra_lin", "M_rs_lin", "M_ra_trim", "M_rs_trim", "M_ra_quad", "M_ra_quad_trim", "p2_snr_m")
    ster_names = ("seo_sus", "dk2_neg", "dr2_neg", "drho_neg", "p2_snr_m", "p2_snr_s", "M_ra_trim")
    for st in strata_keys:
        nms = mono_names if st == "Clav+Clav" else ster_names
        for n in nms:
            oct_recall_global[st][n] = [0, 0]
            oct_recall_lobo[st][n] = [0, 0]

    for k_lo, k_hi in octave_pairs:
        for idx in by_lbl[(k_lo, k_hi)]:
            b1, b2 = w1._match_pair_bases(segs[idx], by_lbl[(k_lo,)], bases_k[k_lo], by_lbl[(k_hi,)], bases_k[k_hi], lambda i: segs[i])
            lo_s = "MK80" if sf_enr[by_lbl[(k_lo,)][b1]] >= 1e-10 else "Clav"
            hi_s = "MK80" if sf_enr[by_lbl[(k_hi,)][b2]] >= 1e-10 else "Clav"
            st = f"{lo_s}+{hi_s}"
            sp = compute_esus_spatial_and_p2_features(views[idx], k_lo, r=2)
            rl = compute_am_fm_ridge_fp_fixed(views[idx], k_lo, r=2, quad_detrend=False)
            rq = compute_am_fm_ridge_fp_fixed(views[idx], k_lo, r=2, quad_detrend=True)
            if st == "Clav+Clav":
                vals = {"M_ra_lin": rl["M_ra"], "M_rs_lin": rl["M_rs"], "M_ra_trim": rl["M_ra_trim"],
                        "M_rs_trim": rl["M_rs_trim"], "M_ra_quad": rq["M_ra"], "M_ra_quad_trim": rq["M_ra_trim"],
                        "p2_snr_m": sp["p2_snr_m_med"]}
                for n, v in vals.items():
                    oct_recall_global[st][n][1] += 1
                    oct_recall_lobo[st][n][1] += 1
                    if v > cal_r2["mono"][n]["global_125x"]:
                        oct_recall_global[st][n][0] += 1
                    if v > cal_r2["mono"][n]["lobo_p75_125x"][k_lo]:
                        oct_recall_lobo[st][n][0] += 1
            else:
                vals_p = {"seo_sus": sp["seo_sus"], "p2_snr_m": sp["p2_snr_m_med"], "p2_snr_s": sp["p2_snr_s_med"], "M_ra_trim": rl["M_ra_trim"]}
                vals_n = {"dk2_neg": -sp["dk2_sus_med"], "dr2_neg": -sp["dr2_sus_med"], "drho_neg": -sp["drho_sus_med"]}
                for n, v in vals_p.items():
                    oct_recall_global[st][n][1] += 1
                    oct_recall_lobo[st][n][1] += 1
                    if v > cal_r2["ster_pos"][n]["global_125x"]:
                        oct_recall_global[st][n][0] += 1
                    if v > cal_r2["ster_pos"][n]["lobo_p75_125x"][k_lo]:
                        oct_recall_lobo[st][n][0] += 1
                for n, v in vals_n.items():
                    oct_recall_global[st][n][1] += 1
                    oct_recall_lobo[st][n][1] += 1
                    if v > cal_r2["ster_neg"][n]["global_125x"]:
                        oct_recall_global[st][n][0] += 1
                    if v > cal_r2["ster_neg"][n]["lobo_p75_125x"][k_lo]:
                        oct_recall_lobo[st][n][0] += 1

    # Director Entry 016 #3: Mandatory Non-Octave Disjoint-Pair Trio-Leak Control (`6 x 16 = 96` pairs, `S_known` masked!)
    trio_ctrl = {"n_pairs_tested": 0, "mono_M_ra_trim_g125_fps": 0, "mono_M_ra_lin_g125_fps": 0, "mono_p2_g125_fps": 0,
                 "ster_seo_g125_fps": 0, "ster_dk2_neg_g125_fps": 0, "ster_dr2_neg_g125_fps": 0, "ster_drho_neg_g125_fps": 0,
                 "ster_p2m_g125_fps": 0, "ster_p2s_g125_fps": 0}
    for k_lo, k_hi in disjoint_pairs:
        for idx in by_lbl[(k_lo, k_hi)]:
            trio_ctrl["n_pairs_tested"] += 1
            is_m = sf_enr[idx] < 1e-10
            for k_tgt, k_oth in ((k_lo, k_hi), (k_hi, k_lo)):
                if k_tgt + 12 > MIDI_HI:
                    continue
                exc = ivs_full[k_oth]
                sp = compute_esus_spatial_and_p2_features(views[idx], k_tgt, r=2, exclude_ivs=exc)
                if is_m:
                    rl = compute_am_fm_ridge_fp_fixed(views[idx], k_tgt, r=2, exclude_ivs=exc)
                    if rl["M_ra_trim"] > cal_r2["mono"]["M_ra_trim"]["global_125x"]:
                        trio_ctrl["mono_M_ra_trim_g125_fps"] += 1
                    if rl["M_ra"] > cal_r2["mono"]["M_ra_lin"]["global_125x"]:
                        trio_ctrl["mono_M_ra_lin_g125_fps"] += 1
                    if sp["p2_snr_m_med"] > cal_r2["mono"]["p2_snr_m"]["global_125x"]:
                        trio_ctrl["mono_p2_g125_fps"] += 1
                else:
                    if sp["seo_sus"] > cal_r2["ster_pos"]["seo_sus"]["global_125x"]:
                        trio_ctrl["ster_seo_g125_fps"] += 1
                    if -sp["dk2_sus_med"] > cal_r2["ster_neg"]["dk2_neg"]["global_125x"]:
                        trio_ctrl["ster_dk2_neg_g125_fps"] += 1
                    if -sp["dr2_sus_med"] > cal_r2["ster_neg"]["dr2_neg"]["global_125x"]:
                        trio_ctrl["ster_dr2_neg_g125_fps"] += 1
                    if -sp["drho_sus_med"] > cal_r2["ster_neg"]["drho_neg"]["global_125x"]:
                        trio_ctrl["ster_drho_neg_g125_fps"] += 1
                    if sp["p2_snr_m_med"] > cal_r2["ster_pos"]["p2_snr_m"]["global_125x"]:
                        trio_ctrl["ster_p2m_g125_fps"] += 1
                    if sp["p2_snr_s_med"] > cal_r2["ster_pos"]["p2_snr_s"]["global_125x"]:
                        trio_ctrl["ster_p2s_g125_fps"] += 1

    # Two-octave `40_64`: `r=4` global_125x recall + `{2, 6, 10}` witness phantom `r=2` check on ALL pure-E_sus cues!
    two_oct_40_64 = {}
    for k_lo, k_hi in two_oct_pairs:
        r4_hits, phantom_r2_w = 0, 0
        # Calibrate `{2,6,10}` witness bounds on `k_lo` singles (global `1.25x` floor!)
        w2_m_vals = [compute_am_fm_ridge_fp_fixed(views[by_lbl[(k,)][p]], k, r=2, witness_only=True)["M_ra_trim"]
                     for k in mono_keys_r2 for p in range(10) if _row_stratum(k, p) == "base_mono"]
        w2_m_th = max(w2_m_vals) * 1.25
        w2_s_sp = [compute_esus_spatial_and_p2_features(views[by_lbl[(k,)][p]], k, r=2, witness_only=True)
                   for k in mono_keys_r2 for p in range(10) if _row_stratum(k, p) in ("base_stereo", "cross_linked")]
        w2_seo_th = max(f["seo_sus"] for f in w2_s_sp) * 1.25
        w2_dk2_th = max(-f["dk2_sus_med"] for f in w2_s_sp) * 1.25
        w2_drho_th = max(-f["drho_sus_med"] for f in w2_s_sp) * 1.25

        for idx in by_lbl[(k_lo, k_hi)]:
            is_m = sf_enr[idx] < 1e-10
            sp4 = compute_esus_spatial_and_p2_features(views[idx], k_lo, r=4)
            rl4 = compute_am_fm_ridge_fp_fixed(views[idx], k_lo, r=4)
            if is_m:
                if rl4["M_ra"] > cal_r4["mono"]["M_ra_lin"]["global_125x"] or sp4["p2_snr_m_med"] > cal_r4["mono"]["p2_snr_m"]["global_125x"]:
                    r4_hits += 1
                w2r = compute_am_fm_ridge_fp_fixed(views[idx], k_lo, r=2, witness_only=True)
                if w2r["M_ra_trim"] > w2_m_th:
                    phantom_r2_w += 1
            else:
                if (sp4["seo_sus"] > cal_r4["ster_pos"]["seo_sus"]["global_125x"] or
                        -sp4["dk2_sus_med"] > cal_r4["ster_neg"]["dk2_neg"]["global_125x"] or
                        sp4["p2_snr_m_med"] > cal_r4["ster_pos"]["p2_snr_m"]["global_125x"]):
                    r4_hits += 1
                w2s = compute_esus_spatial_and_p2_features(views[idx], k_lo, r=2, witness_only=True)
                if w2s["seo_sus"] > w2_seo_th or -w2s["dk2_sus_med"] > w2_dk2_th or -w2s["drho_sus_med"] > w2_drho_th:
                    phantom_r2_w += 1
        two_oct_40_64[f"{k_lo}_{k_hi}"] = {"r4_g125_recall": f"{r4_hits}/16", "phantom_r2_4m2_witness_fps": f"{phantom_r2_w}/16"}

    # -------------------------------------------------------------------------
    # PART D: COMPLETE `2,401`-TAP EQ INVARIANCE (`16` realistic E2 & F2 takes/panel)
    # -------------------------------------------------------------------------
    eq_drifts = {"M_ra_lin": 0.0, "M_rs_lin": 0.0, "M_ra_trim": 0.0, "M_rs_trim": 0.0, "M_ra_quad": 0.0,
                 "seo_sus_rel": 0.0, "dk2_sus": 0.0, "dr2_sus": 0.0, "drho_sus": 0.0, "p2_snr_m": 0.0, "tbcr_h1": 0.0, "n_tested": 0}
    for k_eq in (40, 41):
        for pos, idx in enumerate(by_lbl[(k_eq,)]):
            if not _is_realistic(k_eq, pos) or idx not in fulls_e2_f2:
                continue
            eq_full = custodian.material(fulls_e2_f2[idx], True)
            eq_seg = np.ascontiguousarray(eq_full[498000:582000], dtype=np.float64)
            v_d, v_e = views[idx], extract_views(eq_seg)
            sd, se = compute_esus_spatial_and_p2_features(v_d, k_eq, r=2), compute_esus_spatial_and_p2_features(v_e, k_eq, r=2)
            rd, re = compute_am_fm_ridge_fp_fixed(v_d, k_eq, r=2, quad_detrend=False), compute_am_fm_ridge_fp_fixed(v_e, k_eq, r=2, quad_detrend=False)
            qd, qe = compute_am_fm_ridge_fp_fixed(v_d, k_eq, r=2, quad_detrend=True), compute_am_fm_ridge_fp_fixed(v_e, k_eq, r=2, quad_detrend=True)
            _, h1d_h, h1d_l = _dual_fine_tbcr_for_pitch(v_d, k_eq)
            _, h1e_h, h1e_l = _dual_fine_tbcr_for_pitch(v_e, k_eq)
            eq_drifts["M_ra_lin"] = max(eq_drifts["M_ra_lin"], abs(rd["M_ra"] - re["M_ra"]))
            eq_drifts["M_rs_lin"] = max(eq_drifts["M_rs_lin"], abs(rd["M_rs"] - re["M_rs"]))
            eq_drifts["M_ra_trim"] = max(eq_drifts["M_ra_trim"], abs(rd["M_ra_trim"] - re["M_ra_trim"]))
            eq_drifts["M_rs_trim"] = max(eq_drifts["M_rs_trim"], abs(rd["M_rs_trim"] - re["M_rs_trim"]))
            eq_drifts["M_ra_quad"] = max(eq_drifts["M_ra_quad"], abs(qd["M_ra"] - qe["M_ra"]))
            eq_drifts["seo_sus_rel"] = max(eq_drifts["seo_sus_rel"], abs(sd["seo_sus"] - se["seo_sus"]) / max(1.0, abs(sd["seo_sus"])))
            eq_drifts["dk2_sus"] = max(eq_drifts["dk2_sus"], abs(sd["dk2_sus_med"] - se["dk2_sus_med"]))
            eq_drifts["dr2_sus"] = max(eq_drifts["dr2_sus"], abs(sd["dr2_sus_med"] - se["dr2_sus_med"]))
            eq_drifts["drho_sus"] = max(eq_drifts["drho_sus"], abs(sd["drho_sus_med"] - se["drho_sus_med"]))
            eq_drifts["p2_snr_m"] = max(eq_drifts["p2_snr_m"], abs(sd["p2_snr_m_med"] - se["p2_snr_m_med"]))
            eq_drifts["tbcr_h1"] = max(eq_drifts["tbcr_h1"], abs(max(h1d_h, h1d_l) - max(h1e_h, h1e_l)))
            eq_drifts["n_tested"] += 1

    panel_res = {
        "panel": panel,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tbcr_thresholds": {"tbcr_odd_th": round(tbcr_odd_th, 3), "tbcr_h1_th": round(tbcr_h1_th, 3),
                            "min_true_odd": round(min_true_odd, 2), "min_true_h1": round(min_true_h1, 2), "max_sub_odd": round(max_sub_odd, 2)},
        "part_a_step1_49key_all_singles": {
            "realistic_392": f"{step1_real_hit}/{step1_real_tot}",
            "same_inst_sums_98": f"{step1_same_hit}/{step1_same_tot}",
            "empty_h0": {"rms": empty_rms, "max_tbcr_db": round(empty_max_tbcr, 2), "cleanly_rejected": bool(empty_rms == 0.0 and empty_max_tbcr < tbcr_h1_th)},
            "realistic_misses": step1_real_misses,
        },
        "part_b_anti_f011_490x48_step2a": {
            "max_neg_dbreg_all_392x48": round(max_neg_dbreg, 5),
            "max_neg_sym_dg_all_392x48": round(max_neg_sym_dg, 5),
            "max_neg_sym_cond_dbreg_gt_005": round(max_neg_sym_cond, 5),
            "tau_dbreg_125x": round(tau_dbreg_125x, 5),
            "tau_sym_cond_125x": round(tau_sym_cond_125x, 5),
            "coll_upper_counts_sample": {str(k): len(coll_upper[k]) for k in (36, 37, 38, 40, 42, 52, 54, 60)},
            "disjoint_pairs_in_coll_upper": [f"{a}_{b}" for a, b in disjoint_pairs if b in coll_upper[a]],
            "negatives_realistic_392x48_by_dk_bucket": neg_by_bucket,
            "negatives_same_inst_98x48_by_dk_bucket": neg_same_by_bucket,
            "disjoint_pairs_constituent_disjoint_recall": pos_disj_summary,
        },
        "part_c_pure_esus_casa_frozen_calibration": {
            "mono_74_neg_distributions": {
                "M_ra_lin": _dist_stats([rl["M_ra"] for _, _, rl, _, _, _ in mono_r2_rows]),
                "M_rs_lin": _dist_stats([rl["M_rs"] for _, _, rl, _, _, _ in mono_r2_rows]),
                "M_ra_trim": _dist_stats([rl["M_ra_trim"] for _, _, rl, _, _, _ in mono_r2_rows]),
                "M_rs_trim": _dist_stats([rl["M_rs_trim"] for _, _, rl, _, _, _ in mono_r2_rows]),
                "M_ra_quad": _dist_stats([rq["M_ra"] for _, _, _, rq, _, _ in mono_r2_rows]),
                "M_ra_65ms": _dist_stats([r65["M_ra"] for _, _, _, _, r65, _ in mono_r2_rows]),
                "top5_worst_mono_lin": top5_mono_lin_rs,
            },
            "ster_222_neg_distributions": {
                "seo_sus": _dist_stats([sp["seo_sus"] for _, _, _, sp, _ in ster_r2_rows]),
                "dk2_neg": _dist_stats([-sp["dk2_sus_med"] for _, _, _, sp, _ in ster_r2_rows]),
                "dr2_neg": _dist_stats([-sp["dr2_sus_med"] for _, _, _, sp, _ in ster_r2_rows]),
                "drho_neg": _dist_stats([-sp["drho_sus_med"] for _, _, _, sp, _ in ster_r2_rows]),
                "p2_snr_m": _dist_stats([sp["p2_snr_m_med"] for _, _, _, sp, _ in ster_r2_rows]),
                "p2_snr_s": _dist_stats([sp["p2_snr_s_med"] for _, _, _, sp, _ in ster_r2_rows]),
            },
            "octave_recall_under_global_125x": {st: {n: f"{v[0]}/{v[1]}" for n, v in d.items()} for st, d in oct_recall_global.items()},
            "octave_recall_under_lobo_p75_125x": {st: {n: f"{v[0]}/{v[1]}" for n, v in d.items()} for st, d in oct_recall_lobo.items()},
            "trio_leak_non_octave_96_control": trio_ctrl,
            "two_octave_40_64": two_oct_40_64,
        },
        "part_d_2401tap_eq_invariance_all_esus_cues": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in eq_drifts.items()},
    }
    raw_store = {
        "views": views, "W_r1": W_r1, "ivs_full": ivs_full, "bmask_full": bmask_full, "coll_upper": coll_upper,
        "tbcr_odd_th": tbcr_odd_th, "tbcr_h1_th": tbcr_h1_th, "shape_r1": shape_r1,
        "tau_dbreg_125x": tau_dbreg_125x, "tau_sym_cond_125x": tau_sym_cond_125x,
        "sing_sp": sing_sp, "sing_r_lin": sing_r_lin, "sing_r_quad": sing_r_quad,
        "cal_r2": cal_r2, "cal_r4": cal_r4, "by_lbl": by_lbl, "cmap_k": cmap_k, "sf_enr": sf_enr,
    }
    return panel_res, raw_store


def _true_cross_bank_audit(src_name: str, src: Dict[str, Any], dst_name: str, dst: Dict[str, Any]) -> Dict[str, Any]:
    """TRUE Read-Only Cross-Bank Gate (`old->new` & `new->old`, ZERO cross-bank tuning!):
      1. Step-2A TRUE `392x48` transfer under joint `(dbreg > tau_dbreg_125x) AND (sym_dg > tau_sym_cond_125x)`!
      2. Pure-`E_sus` CASA TRUE `392`-single (`74` mono + `222` stereo+linked for `r=2`; `50` + `150` for `r=4`) FP counts
         under BOTH frozen `global_125x` AND `lobo_p75_125x` rules!
    """
    def _st(store, k, pos):
        cset = store["cmap_k"][k][pos]
        if len(cset) == 1:
            return "base_stereo" if store["sf_enr"][store["by_lbl"][(k,)][pos]] >= 1e-10 else "base_mono"
        bl = sorted(cset)
        s0 = store["sf_enr"][store["by_lbl"][(k,)][bl[0]]] >= 1e-10
        s1 = store["sf_enr"][store["by_lbl"][(k,)][bl[1]]] >= 1e-10
        return "cross_linked" if s0 != s1 else "same_sum"

    # 1. Step-2A TRUE cross-bank `392x48`
    s2a_surv, s2a_joint_fps, s2a_dbreg_fps = 0, 0, 0
    s2a_max_db, s2a_max_sym_cond = 0.0, 0.0
    s2a_fps_list = []
    for k1 in ALL_PITCHES:
        W1_src = src["W_r1"][k1]
        for pos, idx in enumerate(dst["by_lbl"][(k1,)]):
            if _st(dst, k1, pos) == "same_sum":
                continue
            v_dst = dst["views"][idx]
            fl = max(float(np.mean(v_dst["r1_bands"][2])) * 1e-4, 1e-12)
            tv = v_dst["r1_bands"].reshape(-1)
            for k2 in ALL_PITCHES:
                if k2 == k1 or k2 in src["coll_upper"][k1]:
                    continue
                tb_u, h1_u, n_u = _unmasked_odd_comb_tbcr(v_dst, k2, src["ivs_full"][k1])
                if n_u < 2 or h1_u < src["tbcr_h1_th"] or tb_u < src["tbcr_odd_th"]:
                    continue
                s2a_surv += 1
                dg_f, db_f, dg_b = bounded_global_h2_delta(tv, fl, W1_src, src["W_r1"][k2], src["bmask_full"][k1], src["bmask_full"][k2], src["shape_r1"])
                sym_dg = min(dg_f, dg_b)
                s2a_max_db = max(s2a_max_db, db_f)
                if db_f > 0.05:
                    s2a_max_sym_cond = max(s2a_max_sym_cond, sym_dg)
                if db_f > src["tau_dbreg_125x"]:
                    s2a_dbreg_fps += 1
                if db_f > src["tau_dbreg_125x"] and sym_dg > src["tau_sym_cond_125x"]:
                    s2a_joint_fps += 1
                    s2a_fps_list.append({"k1": k1, "k2": k2, "dk": k2 - k1, "pos": pos, "dbreg": round(db_f, 4), "sym_dg": round(sym_dg, 4)})

    # 2. Pure-`E_sus` CASA TRUE cross-bank FP counts (`r=2`: 74 mono + 222 ster+linked; `r=4`: 50 mono + 150 ster+linked)
    def _eval_casa_xb(r: int):
        cal = src["cal_r2"] if r == 2 else src["cal_r4"]
        ks = list(range(36, 73)) if r == 2 else list(range(36, 61))
        fp_g = {c: 0 for c in ("mono_M_ra_lin", "mono_M_rs_lin", "mono_M_ra_trim", "mono_M_rs_trim", "mono_M_ra_quad", "mono_M_ra_quad_trim", "mono_p2_snr_m",
                               "ster_seo_sus", "ster_dk2_neg", "ster_dr2_neg", "ster_drho_neg", "ster_p2_snr_m", "ster_p2_snr_s", "ster_M_ra_trim")}
        fp_l = dict(fp_g)
        n_m, n_s = 0, 0
        for k in ks:
            for p in range(10):
                stp = _st(dst, k, p)
                if stp == "same_sum":
                    continue
                sp = dst["sing_sp"][(k, r, p)]
                rl = dst["sing_r_lin"][(k, r, p)]
                rq = dst["sing_r_quad"][(k, r, p)]
                if stp == "base_mono":
                    n_m += 1
                    mvals = {"M_ra_lin": rl["M_ra"], "M_rs_lin": rl["M_rs"], "M_ra_trim": rl["M_ra_trim"],
                             "M_rs_trim": rl["M_rs_trim"], "M_ra_quad": rq["M_ra"], "M_ra_quad_trim": rq["M_ra_trim"],
                             "p2_snr_m": sp["p2_snr_m_med"]}
                    for c, v in mvals.items():
                        if v > cal["mono"][c]["global_125x"]:
                            fp_g[f"mono_{c}"] += 1
                        if v > cal["mono"][c]["lobo_p75_125x"][k]:
                            fp_l[f"mono_{c}"] += 1
                else:
                    n_s += 1
                    pvals = {"seo_sus": sp["seo_sus"], "p2_snr_m": sp["p2_snr_m_med"], "p2_snr_s": sp["p2_snr_s_med"], "M_ra_trim": rl["M_ra_trim"]}
                    nvals = {"dk2_neg": -sp["dk2_sus_med"], "dr2_neg": -sp["dr2_sus_med"], "drho_neg": -sp["drho_sus_med"]}
                    for c, v in pvals.items():
                        if v > cal["ster_pos"][c]["global_125x"]:
                            fp_g[f"ster_{c}"] += 1
                        if v > cal["ster_pos"][c]["lobo_p75_125x"][k]:
                            fp_l[f"ster_{c}"] += 1
                    for c, v in nvals.items():
                        if v > cal["ster_neg"][c]["global_125x"]:
                            fp_g[f"ster_{c}"] += 1
                        if v > cal["ster_neg"][c]["lobo_p75_125x"][k]:
                            fp_l[f"ster_{c}"] += 1
        return {"n_mono": n_m, "n_ster_plus_linked": n_s, "global_125x_fps": fp_g, "lobo_p75_125x_fps": fp_l}

    return {
        "direction": f"{src_name}_on_{dst_name}_TRUE_cross_bank_stage0c",
        "step2a_true_392x48_joint": {
            "n_tbcr_survivors": s2a_surv,
            "src_tau_dbreg_125x": round(src["tau_dbreg_125x"], 5),
            "src_tau_sym_cond_125x": round(src["tau_sym_cond_125x"], 5),
            "dst_max_dbreg": round(s2a_max_db, 5),
            "dst_max_sym_cond": round(s2a_max_sym_cond, 5),
            "fp_dbreg_only": s2a_dbreg_fps,
            "fp_joint_125x": s2a_joint_fps,
            "joint_fps": s2a_fps_list[:5],
        },
        "casa_r2_true_cross_bank_fps": _eval_casa_xb(2),
        "casa_r4_true_cross_bank_fps": _eval_casa_xb(4),
    }


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        print(json.dumps(run_selftest(), indent=2))
        return

    t0 = time.perf_counter()
    syn = run_selftest()
    res_old, store_old = _eval_panel("old")
    res_new, store_new = _eval_panel("new")
    xb_on = _true_cross_bank_audit("old", store_old, "new", store_new)
    xb_no = _true_cross_bank_audit("new", store_new, "old", store_old)
    del store_old, store_new
    gc.collect()

    out = {
        "study": "Stage0c_FINAL_S02_PureEsus_CASA_And_True_CrossBank_490x48_Audit",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "queries_touched": 0,
        "private_files_touched": 0,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "synthetic_fixtures": syn,
        "panels": {"old": res_old, "new": res_new},
        "true_cross_bank_audit_readonly": {"old_on_new": xb_on, "new_on_old": xb_no},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps({
        "status": "STAGE0C_S02_DONE",
        "elapsed_s": out["total_elapsed_s"],
        "old_step1": res_old["part_a_step1_49key_all_singles"]["realistic_392"],
        "new_step1": res_new["part_a_step1_49key_all_singles"]["realistic_392"],
        "old_disj_coll": res_old["part_b_anti_f011_490x48_step2a"]["disjoint_pairs_in_coll_upper"],
        "new_disj_coll": res_new["part_b_anti_f011_490x48_step2a"]["disjoint_pairs_in_coll_upper"],
        "xb_s2a_on": xb_on["step2a_true_392x48_joint"],
        "xb_s2a_no": xb_no["step2a_true_392x48_joint"],
        "old_casa_g125": res_old["part_c_pure_esus_casa_frozen_calibration"]["octave_recall_under_global_125x"],
        "new_casa_g125": res_new["part_c_pure_esus_casa_frozen_calibration"]["octave_recall_under_global_125x"],
        "old_casa_lobo": res_old["part_c_pure_esus_casa_frozen_calibration"]["octave_recall_under_lobo_p75_125x"],
        "new_casa_lobo": res_new["part_c_pure_esus_casa_frozen_calibration"]["octave_recall_under_lobo_p75_125x"],
        "old_trio_96": res_old["part_c_pure_esus_casa_frozen_calibration"]["trio_leak_non_octave_96_control"],
        "new_trio_96": res_new["part_c_pure_esus_casa_frozen_calibration"]["trio_leak_non_octave_96_control"],
        "old_40_64": res_old["part_c_pure_esus_casa_frozen_calibration"]["two_octave_40_64"],
        "new_40_64": res_new["part_c_pure_esus_casa_frozen_calibration"]["two_octave_40_64"],
        "old_eq": res_old["part_d_2401tap_eq_invariance_all_esus_cues"],
        "new_eq": res_new["part_d_2401tap_eq_invariance_all_esus_cues"],
        "xb_r2_on_g125": xb_on["casa_r2_true_cross_bank_fps"]["global_125x_fps"],
        "xb_r2_no_g125": xb_no["casa_r2_true_cross_bank_fps"]["global_125x_fps"],
        "xb_r2_on_lobo": xb_on["casa_r2_true_cross_bank_fps"]["lobo_p75_125x_fps"],
        "xb_r2_no_lobo": xb_no["casa_r2_true_cross_bank_fps"]["lobo_p75_125x_fps"],
    }, indent=2))


if __name__ == "__main__":
    main()
