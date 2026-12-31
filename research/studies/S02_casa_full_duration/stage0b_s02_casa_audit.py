#!/usr/bin/env python3
"""Stage 0b Audit for `S02_casa_full_duration` (`F-012` Complete Fix Verification — ZERO Blind Queries!).

Integrates EVERY interdisciplinary & Director Entry 015 (`#62-#68`) fix from Stage 0 (`d629a254...`):
  1. Step-1 49-key (`#66`, `#67`): `np.median` odd TBCR + hard `h1 >= tbcr_h1_th` feasibility pre-filter (targets `392/392` BOTH panels!).
  2. Anti-`F-011` (`#63`, `#65`, `#66`):
     - Per-base-take stiffness `B_hat` (`max_cents=90`, `h=2..12`) + per-base-take empirical TBCR (`>= 12.0 dB`, matched `hw_tbcr`, ZERO `pm_max` pooling!).
     - Odd-only unmasked comb TBCR `{1,3,5,7,9}` via `np.median` (fixes `42` sub-octave leak on `54_over_55`!).
     - Shared-denominator `delta_global_fwd` (`Z_glob` ONLY) rival ranking (fixes `73` subset beating `54`!) + pure `sym_dg = min(dg_f, dg_b)` audit!
     - TRUE cross-bank Step-2A evaluation (`src` templates, masks & thresholds applied directly to `dst` `392 x 48` singles BOTH directions!).
  3. Active-Envelope Energy-Gated AM-FM Dispersion Ridge (`#63`, `#66`, `#68`):
     - Power-weighted carrier recentering & linear detrend (`g_f`, `g` with `0.05*amp_max` scale), `|df_det| <= 20 Hz`, fixed `sc_mod = 2/sum(w_mod)` (kills `k=52,66,67,72` dead-tail phase noise!).
     - Smooth SNR weights `w_h = clip((tbcr - 12)/6, 0, 1)` (eliminates `S_ra = 0.1306` binary EQ cliff!).
     - Widened `DBETA_GRID [-0.015, +0.035]` (`11` pts) + `witness_only=True` (`{2,6,10}`) for `40_64` anti-phantom check.
  4. Full-Duration CASA Release & Spatial Grouping (`F-S02-1` resolution, `#64`, `#65`, `#67`, `#68`):
     - Retires `delta_r_reb` / `r_reb_odd` completely.
     - Matched `E_sus_late [470, 720 ms)` vs `E_post_early [830, 1080 ms)` (`12,000` f each, past `826.8 ms` EQ post-ring!) with Lipschitz-smooth `-80 dB` censoring -> `delta_L_tail_early`, `L_tail_odd_early`, `delta_tbcr_post_early`, `seo_post_early`.
     - Peak-relative `[-60, 0] dB`, `300 ms`-stride (`env_rel[3:] - env_rel[:-3]`) `delta_slide_drop_gated` (jumps over `[720, 830 ms)` clack+EQ guard, gated on surviving odd tail `tbcr_post_early_odd >= 8 dB`!).
     - Orthogonal `E_sus` `2x2` Hermitian spatial decoherence jump `delta_kappa2_sus` (zero extra FFTs!).
  5. Fair Matched-Stratum Baselines (`Clav+Clav` vs `neg_mono`; ALL stereo strata strictly vs `neg_ster = base_stereo + cross_linked`),
     complete `Part D` `2,401`-tap EQ audit across ALL active cues, `40_64` `4m-2` witness check across ALL `r=2` cues,
     and FULL `49`-key Within-Key LOBO + true cross-bank (`old <-> new`) FP & recall audit across all `392` realistic singles (`196` cross-linked included)!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy.fft import rfft

ROOT = Path(r"<DOT_WORKSPACE>")
HANDOFF = ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
BRANCH = ROOT / "R71-Branch-G" / "branch"
RUN_S01 = BRANCH / "runs" / "S01_mcgglrt_2x2"
OUT_PATH = BRANCH / "studies" / "S02_casa_full_duration" / "stage0b_s02_casa_audit.json"

sys.path.insert(0, str(HANDOFF))
sys.path.insert(0, str(RUN_S01))

SR = 48000
MIDI_LO, MIDI_HI = 36, 84
ALL_PITCHES = list(range(MIDI_LO, MIDI_HI + 1))

# Exact EQ-safe full-duration epochs preserving 100% of `84,000` frames
E_SUS_A, E_SUS_B = 1680, 34560         # [35, 720 ms) = 32,880 f
E_SUSL_A, E_SUSL_B = 22560, 34560      # [470, 720 ms) = 12,000 f (matched pre-release!)
E_POSTE_A, E_POSTE_B = 39840, 51840    # [830, 1080 ms) = 12,000 f (matched high-SNR early release past 826.8 ms EQ ring!)
E_LONG_A, E_LONG_B = 1680, 73680       # [35, 1535 ms) = 72,000 f (+-2.67 Hz BH4!)


def midi_to_hz(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def _bh4(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / (n - 1)
    return 0.35875 - 0.48829 * np.cos(2.0 * np.pi * t) + 0.14128 * np.cos(4.0 * np.pi * t) - 0.01168 * np.cos(6.0 * np.pi * t)


def _blk3(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / (n - 1)
    return 0.42 - 0.50 * np.cos(2.0 * np.pi * t) + 0.08 * np.cos(4.0 * np.pi * t)


# Precomputed windows & FFT parameters
N_SUS = E_SUS_B - E_SUS_A              # 32,880
N_FINE_FFT = 131072                    # df = 0.3662109375 Hz
DF_FINE = SR / float(N_FINE_FFT)
BH_SUS = _bh4(N_SUS)
BH_SUS_E = float(np.sum(BH_SUS ** 2))
HANN_SUS = np.hanning(N_SUS).astype(np.float64)
HANN_SUS_E = float(np.sum(HANN_SUS ** 2))

N_MATCH = E_POSTE_B - E_POSTE_A        # 12,000 (250 ms)
N_MATCH_FFT = 65536                    # df = 0.732421875 Hz
DF_MATCH = SR / float(N_MATCH_FFT)
BH_MATCH = _bh4(N_MATCH)
BH_MATCH_E = float(np.sum(BH_MATCH ** 2))

N_LONG = E_LONG_B - E_LONG_A           # 72,000
BH_LONG = _bh4(N_LONG)
BH_LONG_E = float(np.sum(BH_LONG ** 2))

# Scale-1 E_sus 3-frame 24,000-pt Blackman
BLK_24000 = _blk3(24000)
BLK_24000_E = float(np.sum(BLK_24000 ** 2))
DF_R1 = SR / 24000.0                   # 2.0 Hz exact

# CASA AM-FM narrowband modulation tracker (`#63`, `#66`, `#68`)
N_MOD_WIN = 4096
HOP_MOD = 240                          # 5.0 ms -> f_e = 200.0 Hz
F_E = SR / float(HOP_MOD)
HANN_4096 = np.hanning(N_MOD_WIN).astype(np.float64)
HANN_4096_T = np.arange(N_MOD_WIN, dtype=np.float64) / float(SR)
N_MOD_FFT = 2048                       # df_mod = 0.09765625 Hz
DF_MOD = F_E / float(N_MOD_FFT)

# Widened physical dispersion grid (`#68` #1c: 40 x 11 covering MK-80 super-linear stiffness!)
DF_GRID = np.linspace(0.25, 3.00, 40)
DBETA_GRID = np.linspace(-0.015, 0.035, 11)
_RIDGE_DF, _RIDGE_DB = np.meshgrid(DF_GRID, DBETA_GRID, indexing="ij")
_RIDGE_DF_1D = _RIDGE_DF.reshape(-1)   # (440,)
_RIDGE_DB_1D = _RIDGE_DB.reshape(-1)   # (440,)

# Clock-agnostic sliding envelope bank (`100 ms` hop, `300 ms` stride jumping `[720, 830 ms)` clack+EQ guard!)
SLIDE_WIN = 8192
SLIDE_HOP = 4800
HANN_SLIDE = np.hanning(SLIDE_WIN).astype(np.float64)
HANN_SLIDE_E = float(np.sum(HANN_SLIDE ** 2))
SLIDE_STARTS = list(range(E_SUS_A, 73440 - SLIDE_WIN + 1, SLIDE_HOP))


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


def extract_full_duration_views(seg84: np.ndarray) -> Dict[str, Any]:
    """Extract all full-duration representations strictly from intact `84,000x2` `<f8` stereo observation."""
    L, R = seg84[:, 0], seg84[:, 1]
    sus_L, sus_R = L[E_SUS_A:E_SUS_B], R[E_SUS_A:E_SUS_B]
    susl_L, susl_R = L[E_SUSL_A:E_SUSL_B], R[E_SUSL_A:E_SUSL_B]
    poste_L, poste_R = L[E_POSTE_A:E_POSTE_B], R[E_POSTE_A:E_POSTE_B]
    long_L, long_R = L[E_LONG_A:E_LONG_B], R[E_LONG_A:E_LONG_B]

    # 1. Scale-1 E_sus 3-frame 24,000-pt Blackman Bloch-6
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

    # 2. Fine complex spectra (`df = 0.3662 Hz` up to 4850 Hz) + Matched 250 ms (`df = 0.7324 Hz`) pre/post release
    n_hi_f = int(math.ceil(4850.0 / DF_FINE)) + 1
    z_sus_bh = (rfft(np.stack([sus_L * BH_SUS, sus_R * BH_SUS], axis=0), n=N_FINE_FFT, axis=-1, workers=1)[:, :n_hi_f] / math.sqrt(BH_SUS_E)).astype(np.complex128)
    z_sus_hn = (rfft(np.stack([sus_L * HANN_SUS, sus_R * HANN_SUS], axis=0), n=N_FINE_FFT, axis=-1, workers=1)[:, :n_hi_f] / math.sqrt(HANN_SUS_E)).astype(np.complex128)
    z_long_bh = (rfft(np.stack([long_L * BH_LONG, long_R * BH_LONG], axis=0), n=N_FINE_FFT, axis=-1, workers=1)[:, :n_hi_f] / math.sqrt(BH_LONG_E)).astype(np.complex128)

    n_hi_m = int(math.ceil(4850.0 / DF_MATCH)) + 1
    z_susl_bh = (rfft(np.stack([susl_L * BH_MATCH, susl_R * BH_MATCH], axis=0), n=N_MATCH_FFT, axis=-1, workers=1)[:, :n_hi_m] / math.sqrt(BH_MATCH_E)).astype(np.complex128)
    z_poste_bh = (rfft(np.stack([poste_L * BH_MATCH, poste_R * BH_MATCH], axis=0), n=N_MATCH_FFT, axis=-1, workers=1)[:, :n_hi_m] / math.sqrt(BH_MATCH_E)).astype(np.complex128)

    # 3. Clock-agnostic sliding Mid power spectrogram (`100 ms` hop, `300 ms` stride)
    M_full = (L + R) * (1.0 / math.sqrt(2.0))
    sl_frames = np.stack([M_full[s : s + SLIDE_WIN] * HANN_SLIDE for s in SLIDE_STARTS], axis=0)
    z_sl = rfft(sl_frames, axis=-1, workers=1)[:, :821]
    p_slide = (z_sl.real ** 2 + z_sl.imag ** 2) / HANN_SLIDE_E

    zm_sus_bh = (z_sus_bh[0] + z_sus_bh[1]) * (1.0 / math.sqrt(2.0))
    zs_sus_bh = (z_sus_bh[1] - z_sus_bh[0]) * (1.0 / math.sqrt(2.0))
    zm_sus_hn = (z_sus_hn[0] + z_sus_hn[1]) * (1.0 / math.sqrt(2.0))
    zm_long_bh = (z_long_bh[0] + z_long_bh[1]) * (1.0 / math.sqrt(2.0))
    zm_susl_bh = (z_susl_bh[0] + z_susl_bh[1]) * (1.0 / math.sqrt(2.0))
    zm_poste_bh = (z_poste_bh[0] + z_poste_bh[1]) * (1.0 / math.sqrt(2.0))

    return {
        "r1_bands": r1_bands,
        "z_sus_bh": z_sus_bh,
        "z_poste_bh": z_poste_bh,
        "pm_sus_bh": (zm_sus_bh.real ** 2 + zm_sus_bh.imag ** 2),
        "ps_sus_bh": (zs_sus_bh.real ** 2 + zs_sus_bh.imag ** 2),
        "pm_sus_hn": (zm_sus_hn.real ** 2 + zm_sus_hn.imag ** 2),
        "pm_long_bh": (zm_long_bh.real ** 2 + zm_long_bh.imag ** 2),
        "pm_susl_bh": (zm_susl_bh.real ** 2 + zm_susl_bh.imag ** 2),
        "pm_poste_bh": (zm_poste_bh.real ** 2 + zm_poste_bh.imag ** 2),
        "p_slide": p_slide,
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


def _band_rho_s_and_kappa2(Z_lr: np.ndarray, fh: float, df: float) -> Tuple[float, float]:
    """Return `(rho_S, kappa_2)` (rank-2 spatial decoherence ratio `lambda_2 / lambda_1`, 100% LTI-EQ invariant!)."""
    semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
    hw = min(max(2.5, fh * (2.0 ** (28.0 / 1200.0) - 1.0)), 0.40 * semi_gap)
    lo = max(1, int(math.floor((fh - hw) / df)))
    hi = min(Z_lr.shape[1] - 2, int(math.ceil((fh + hw) / df)))
    zl = Z_lr[0, lo : hi + 1]
    zr = Z_lr[1, lo : hi + 1]
    c_ll = float(np.sum(zl.real ** 2 + zl.imag ** 2))
    c_rr = float(np.sum(zr.real ** 2 + zr.imag ** 2))
    c_lr = np.vdot(zr, zl)  # sum(zl * conj(zr))
    tr = c_ll + c_rr
    if tr <= 1e-30:
        return 0.0, 0.0
    # Side fraction rho_S = (tr - 2*Re(c_lr)) / (2*tr)
    rho_s = max(0.0, 0.5 * (tr - 2.0 * float(c_lr.real)) / tr)
    # 2x2 Hermitian eigenvalues: 0.5*(tr +- sqrt((c_ll - c_rr)^2 + 4*|c_lr|^2))
    disc = math.sqrt(max(0.0, (c_ll - c_rr) ** 2 + 4.0 * (c_lr.real ** 2 + c_lr.imag ** 2)))
    lam1 = 0.5 * (tr + disc)
    lam2 = max(0.0, 0.5 * (tr - disc))
    kappa2 = lam2 / max(lam1, 1e-30)
    return rho_s, kappa2


def _dual_fine_tbcr_for_pitch(views: Dict[str, Any], k: int, max_h: int = 9) -> Tuple[float, float, float]:
    """Return `(median_odd_tbcr_db, h1_sus_hann_tbcr_db, h1_long_bh_tbcr_db)` (`#66`: `np.median` fixes `k-19` miss!)."""
    PM_bh = views["pm_sus_bh"]
    PM_hn = views["pm_sus_hn"]
    PM_lg = views["pm_long_bh"]
    f0 = midi_to_hz(k)
    _, _, h1_hn, _ = _peak_and_bg(PM_hn, f0, DF_FINE, hw_cap_semi=0.38)
    _, _, h1_lg, _ = _peak_and_bg(PM_lg, f0, DF_FINE, hw_cap_semi=0.38)
    ratios = [max(h1_hn, h1_lg)]
    for h in range(3, max_h + 1, 2):
        fh = h * f0
        if fh > 4600.0:
            break
        _, _, db, _ = _peak_and_bg(PM_bh, fh, DF_FINE, hw_cap_semi=0.38)
        ratios.append(db)
    return float(np.median(ratios)), float(h1_hn), float(h1_lg)


# =============================================================================
# CASA MECHANISM #1: MATCHED EARLY RELEASE (`[470,720]->[830,1080]`), BOUNDED SLIDE & `E_sus` `kappa_2`
# =============================================================================
def _band_energy_and_tbcr(P_1d: np.ndarray, fh: float, df: float, hw_cap_semi: float = 0.38, max_cents: float = 28.0) -> Tuple[float, float]:
    """Return `(band_net_energy, peak_tbcr_db)` — integrates ALL detuned doublet energy inside `[fh-hw, fh+hw]`!"""
    hw = _tbcr_hw(fh, hw_cap_semi=hw_cap_semi, max_cents=max_cents)
    n_p = len(P_1d)
    lo = max(1, int(math.floor((fh - hw) / df)))
    hi = min(n_p - 2, int(math.ceil((fh + hw) / df)))
    if hi < lo:
        return 1e-30, -100.0
    sub = P_1d[lo : hi + 1]
    pk = float(np.max(sub))
    b1_lo = max(1, int(math.floor((fh - 24.0) / df)))
    b1_hi = max(b1_lo + 1, int(math.floor((fh - 7.0) / df)))
    b2_lo = min(n_p - 2, int(math.ceil((fh + 7.0) / df)))
    b2_hi = min(n_p - 1, max(b2_lo + 1, int(math.ceil((fh + 24.0) / df))))
    bg_vals = np.concatenate([P_1d[b1_lo:b1_hi], P_1d[b2_lo:b2_hi]])
    bg = max(float(np.median(bg_vals)) if len(bg_vals) > 0 else 1e-30, 1e-30)
    tbcr = 10.0 * math.log10(max(pk, 1e-30) / bg)
    net_e = max(float(np.sum(np.maximum(sub - bg, 0.0))), 1e-30)
    return net_e, tbcr


def compute_release_and_spatial_features(views: Dict[str, Any], k: int, r: int = 2, witness_only: bool = False) -> Dict[str, float]:
    """Full-duration EQ-invariant release & spatial CASA features (retiring `delta_r_reb` per `F-S02-1` `#64-#68`):
      - `delta_L_tail_early`: Lipschitz-smooth `-80 dB` censored band-integrated survival parity `[470,720 ms) -> [830,1080 ms)`!
      - `L_tail_odd_early`: chorus-immune Mid-power odd tail survival (linked-stack indicator!).
      - `delta_tbcr_post_early`: symmetric-bracketed post-release TBCR parity on `[830,1080 ms)`!
      - `seo_post_early`: post-release even-to-odd Side-share ratio (`Clav+MK80` `32/32` witness!).
      - `delta_slide_drop_gated`: peak-relative `[-60,0] dB` `300 ms`-stride band-sum drop parity gated on surviving odd tail!
      - `delta_kappa2_sus`: symmetric-bracketed `E_sus` `2x2` Hermitian rank-2 spatial decoherence excess (`MK80+Clav`!).
    """
    Z_sus, Z_poste = views["z_sus_bh"], views["z_poste_bh"]
    PM_sus = views["pm_sus_bh"]
    PM_susl = views["pm_susl_bh"]
    PM_poste = views["pm_poste_bh"]
    p_slide = views["p_slide"]
    df_sl = SR / float(SLIDE_WIN)

    f0 = midi_to_hz(k)
    if r == 2:
        tgts = [2, 6, 10] if witness_only else [2, 4, 6, 8, 10]
        refs = [1, 3, 5, 7, 9, 11]
    else:  # r == 4
        tgts = [4, 8, 12]
        refs = [2, 6, 10]

    l_tail: Dict[int, float] = {}
    tb_post: Dict[int, float] = {}
    rho_pe: Dict[int, float] = {}
    k2_sus: Dict[int, float] = {}
    slide_drop: Dict[int, float] = {}
    w_sus: Dict[int, float] = {}

    for h in range(1, 13):
        fh = h * f0
        if fh > 4600.0:
            break
        _, _, tbcr_s, fp_s = _peak_and_bg(PM_sus, fh, DF_FINE, hw_cap_semi=0.38)
        wh = float(np.clip((tbcr_s - 12.0) / 6.0, 0.0, 1.0))
        if wh <= 0.0:
            continue
        w_sus[h] = wh
        # Full `E_sus [35, 720 ms)` -> high-SNR `E_post_early [830, 1080 ms)` using Parseval-matched BAND-INTEGRATED energy!
        # Using full `E_sus` averages out `0.5-1.5 Hz` destructive beat phase AND preserves Clavinet's early `[35..470 ms]` energy!
        e_sus_net, _ = _band_energy_and_tbcr(PM_sus, fp_s, DF_FINE, hw_cap_semi=0.38)
        e_pe_net, tbcr_pe = _band_energy_and_tbcr(PM_poste, fp_s, DF_MATCH, hw_cap_semi=0.38)
        tb_post[h] = max(0.0, tbcr_pe)

        # Parseval time-average power ratio (`sum(|Z|^2) * df` normalized by window energy `sum(w^2)`)
        r_db = float(np.clip(10.0 * math.log10((e_pe_net * DF_MATCH) / max(e_sus_net * DF_FINE, 1e-30)), -80.0, 0.0))
        # Lipschitz-smooth censoring blend (`#68` #2): eliminates `-35 dB` flattening AND binary `8 dB` EQ cliff!
        u_p = float(np.clip((tbcr_pe - 5.0) / 6.0, 0.0, 1.0))
        l_tail[h] = u_p * r_db + (1.0 - u_p) * (-80.0)

        # Stereo cues: smooth weighted post-early rho_S & E_sus 2x2 rank-2 kappa2
        rho_s_sus, kap2_s = _band_rho_s_and_kappa2(Z_sus, fp_s, DF_FINE)
        rho_s_pe, _ = _band_rho_s_and_kappa2(Z_poste, fp_s, DF_MATCH)
        rho_pe[h] = u_p * rho_s_pe + (1.0 - u_p) * rho_s_sus
        k2_sus[h] = kap2_s

        # Bounded peak-relative `[-60, 0] dB`, `300 ms`-stride band-sum (`t+3 - t`, jumping `[720,830]` clack+EQ guard!)
        b_sl = int(round(fp_s / df_sl))
        b_lo, b_hi = max(1, b_sl - 2), min(p_slide.shape[1] - 1, b_sl + 2)
        env_t = np.sum(p_slide[:, b_lo : b_hi + 1], axis=1)
        env_db = 10.0 * np.log10(np.maximum(env_t, 1e-30))
        env_rel = np.maximum(env_db - float(np.max(env_db)), -60.0)
        if len(env_rel) > 3:
            act = env_rel[:-3] >= -35.0
            drops = env_rel[3:] - env_rel[:-3]
            slide_drop[h] = float(np.min(drops[act])) if np.any(act) else 0.0
        else:
            slide_drop[h] = 0.0

    def _sym_bracket_w(dmap: Dict[int, float]) -> float:
        num, den = 0.0, 0.0
        for ht in tgts:
            if ht not in dmap:
                continue
            lo_r = [hr for hr in refs if hr < ht and hr in dmap]
            hi_r = [hr for hr in refs if hr > ht and hr in dmap]
            if lo_r and hi_r:
                w = min(w_sus[ht], 0.5 * (w_sus[lo_r[-1]] + w_sus[hi_r[0]]))
                val = dmap[ht] - 0.5 * (dmap[lo_r[-1]] + dmap[hi_r[0]])
            elif lo_r:
                w = min(w_sus[ht], w_sus[lo_r[-1]])
                val = dmap[ht] - dmap[lo_r[-1]]
            elif hi_r:
                w = min(w_sus[ht], w_sus[hi_r[0]])
                val = dmap[ht] - dmap[hi_r[0]]
            else:
                continue
            num += w * val
            den += w
        return (num / den) if den >= 1.0 else 0.0

    odd_l = [l_tail[hr] for hr in refs if hr in l_tail]
    odd_tb = [tb_post[hr] for hr in refs if hr in tb_post]
    odd_rp = [rho_pe[hr] for hr in refs if hr in rho_pe]
    even_rp = [rho_pe[ht] for ht in tgts if ht in rho_pe]
    odd_sl = [slide_drop[hr] for hr in refs if hr in slide_drop]

    odd_tb_med = float(np.median(odd_tb)) if odd_tb else 0.0
    # Smooth odd-tail survival gate for `delta_slide_drop` (`#67` Hazard A: kills mono Clavinet pickup-comb floor artifact!)
    g_odd_tail = float(np.clip((odd_tb_med - 5.0) / 6.0, 0.0, 1.0))

    return {
        "delta_L_tail_early": _sym_bracket_w(l_tail),
        "L_tail_odd_early": float(np.mean(odd_l)) if odd_l else -80.0,
        "delta_tbcr_post_early": _sym_bracket_w(tb_post),
        "seo_post_early": (float(np.mean(even_rp)) / (float(np.mean(odd_rp)) + 1e-4)) if (odd_rp and even_rp) else 0.0,
        "delta_slide_drop_gated": g_odd_tail * _sym_bracket_w(slide_drop),
        "slide_drop_odd": float(np.mean(odd_sl)) if odd_sl else 0.0,
        "delta_kappa2_sus": _sym_bracket_w(k2_sus),
        "odd_tbcr_post_med": odd_tb_med,
    }


# =============================================================================
# CASA MECHANISM #2: ACTIVE-ENVELOPE ENERGY-GATED AM-FM DISPERSION RIDGE
# =============================================================================
def _am_fm_cross_spectrum_from_frames(frames: np.ndarray, fh: float) -> Tuple[np.ndarray, float]:
    """Energy-gated carrier-centered dimensionless `chi_h(f_mod)` (`#63`, `#66`, `#68`):
      - Power gate `g_f = amp^2 / (amp^2 + (0.05*amp_max)^2)` weights carrier recentering, linear detrend, AND `e_mid`/`df_det`!
      - Keeps FIXED `sc_mod = 2.0 / sum(w_mod)` so sustained notes stay exact `1.000x` while fast-dying treble tails shrink to `0`!
      - Clips `|df_det| <= 20 Hz` to eliminate dead-tail phase-wrap noise on treble keys `k=52..72`!
    """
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

    # Weighted natural-log linear detrend (`g_f`-weighted so dead tail cannot pull slope `alpha_h`!)
    g_f = (amp ** 2) / (amp ** 2 + (0.05 * amp_max) ** 2)
    gf_sum = float(np.sum(g_f)) + 1e-30
    e_raw = np.log(np.maximum(amp, 1e-3 * amp_max))
    t_f = np.arange(n_frames, dtype=np.float64) / F_E
    t_bar = float(np.dot(g_f, t_f) / gf_sum)
    e_bar = float(np.dot(g_f, e_raw) / gf_sum)
    t_c = t_f - t_bar
    alpha_h = float(np.dot(g_f * t_c, e_raw - e_bar) / (float(np.dot(g_f, t_c * t_c)) + 1e-30))
    e_det = e_raw - (e_bar + alpha_h * t_c)
    e_mid = 0.5 * (e_det[:-1] + e_det[1:])

    df_det = np.clip(df_inst - mean_df, -20.0, 20.0)
    w_mod = np.hanning(len(e_mid)).astype(np.float64)
    sc_mod = 2.0 / max(float(np.sum(w_mod)), 1e-30)  # FIXED denominator (`#68` #1b)!
    E_f = rfft(e_mid * g * w_mod, n=N_MOD_FFT, workers=1) * sc_mod
    F_f = rfft(df_det * g * w_mod, n=N_MOD_FFT, workers=1) * sc_mod
    freqs_mod = np.arange(len(E_f), dtype=np.float64) * DF_MOD
    chi = (E_f.real * F_f.real + E_f.imag * F_f.imag) / np.maximum(freqs_mod, 0.20)
    return chi, alpha_h


def compute_am_fm_ridge_features(views: Dict[str, Any], k: int, r: int = 2, trim_start_ms: float = 35.0, witness_only: bool = False) -> Dict[str, float]:
    """Smooth SNR-weighted, energy-gated, symmetrically-bracketed AM-FM dispersion ridge (`#63`, `#66`, `#68`)."""
    seg_sus = views["seg_sus"]
    off = max(0, int(round((trim_start_ms - 35.0) * SR / 1000.0)))
    sub = seg_sus[off:]
    M_sig = (sub[:, 0] + sub[:, 1]) * (1.0 / math.sqrt(2.0))
    S_sig = (sub[:, 1] - sub[:, 0]) * (1.0 / math.sqrt(2.0))

    PM = views["pm_sus_bh"]
    PS = views["ps_sus_bh"]
    s_active = float(np.sum(S_sig * S_sig)) > 1e-10 * max(float(np.sum(M_sig * M_sig)), 1e-30)

    f0 = midi_to_hz(k)
    f_peaks_m: Dict[int, float] = {}
    w_m: Dict[int, float] = {}
    w_s: Dict[int, float] = {}
    for h in range(1, 13):
        fh = h * f0
        if fh > 4600.0:
            break
        _, _, tm_db, fp = _peak_and_bg(PM, fh, DF_FINE, hw_cap_semi=0.38)
        wm = float(np.clip((tm_db - 12.0) / 6.0, 0.0, 1.0))
        if wm > 0.0:
            w_m[h] = wm
            c_lo = max(1, int(math.floor((fh - 10.0) / DF_FINE)))
            c_hi = min(len(PM) - 1, int(math.ceil((fh + 10.0) / DF_FINE)))
            p_sub = PM[c_lo : c_hi + 1]
            p_sum = float(np.sum(p_sub))
            f_peaks_m[h] = float(np.dot(np.arange(c_lo, c_hi + 1) * DF_FINE, p_sub) / p_sum) if p_sum > 0 else fp
        if s_active:
            _, _, ts_db, fp_s = _peak_and_bg(PS, fh, DF_FINE, hw_cap_semi=0.38)
            ws = float(np.clip((ts_db - 12.0) / 6.0, 0.0, 1.0))
            if ws > 0.0:
                w_s[h] = ws
                if h not in f_peaks_m:
                    c_lo = max(1, int(math.floor((fh - 10.0) / DF_FINE)))
                    c_hi = min(len(PS) - 1, int(math.ceil((fh + 10.0) / DF_FINE)))
                    p_sub = PS[c_lo : c_hi + 1]
                    p_sum = float(np.sum(p_sub))
                    f_peaks_m[h] = float(np.dot(np.arange(c_lo, c_hi + 1) * DF_FINE, p_sub) / p_sum) if p_sum > 0 else fp_s

    def _channel_ridge(sig_1d: np.ndarray, w_map: Dict[int, float]) -> Dict[str, float]:
        n_frames = (len(sig_1d) - N_MOD_WIN) // HOP_MOD + 1
        if n_frames < 16 or not w_map:
            return {"ridge_abs": 0.0, "ridge_sgn": 0.0, "const_lfo_diff": 0.0, "delta_alpha": 0.0, "best_df": 0.0}
        stride = sig_1d.strides[0]
        frames = np.lib.stride_tricks.as_strided(sig_1d, shape=(n_frames, N_MOD_WIN), strides=(HOP_MOD * stride, stride))
        chi_map: Dict[int, np.ndarray] = {}
        alpha_map: Dict[int, float] = {}
        for h in sorted(w_map):
            chi_map[h], alpha_map[h] = _am_fm_cross_spectrum_from_frames(frames, f_peaks_m[h])

        if r == 2:
            ev_ms = [1, 3, 5] if witness_only else [1, 2, 3, 4, 5, 6]
            evens = [(m, 2 * m) for m in ev_ms if (2 * m) in chi_map]
            odds = [(m, 2 * m - 1) for m in range(1, 7) if (2 * m - 1) in chi_map]
        else:
            evens = [(m, 4 * m) for m in range(1, 4) if (4 * m) in chi_map]
            odds = [(m, 4 * m - 2) for m in range(1, 4) if (4 * m - 2) in chi_map]

        if not evens or not odds:
            return {"ridge_abs": 0.0, "ridge_sgn": 0.0, "const_lfo_diff": 0.0, "delta_alpha": 0.0, "best_df": 0.0}

        odd_hs = sorted([h for _, h in odds])
        da_num, da_den = 0.0, 0.0
        for _, he in evens:
            lo_r = [ho for ho in odd_hs if ho < he]
            hi_r = [ho for ho in odd_hs if ho > he]
            if lo_r and hi_r:
                w = min(w_map[he], 0.5 * (w_map[lo_r[-1]] + w_map[hi_r[0]]))
                da_num += w * (alpha_map[he] - 0.5 * (alpha_map[lo_r[-1]] + alpha_map[hi_r[0]]))
                da_den += w
            elif lo_r:
                w = min(w_map[he], w_map[lo_r[-1]])
                da_num += w * (alpha_map[he] - alpha_map[lo_r[-1]])
                da_den += w

        n_bins = N_MOD_FFT // 2 + 1
        eps_abs = {h: np.sqrt(np.abs(c)) for h, c in chi_map.items()}
        eps_sgn = {h: np.sign(c) * np.sqrt(np.abs(c)) for h, c in chi_map.items()}

        n_g = len(_RIDGE_DF_1D)
        ev_sa = np.zeros(n_g, dtype=np.float64)
        ev_ss = np.zeros(n_g, dtype=np.float64)
        od_sa = np.zeros(n_g, dtype=np.float64)
        od_ss = np.zeros(n_g, dtype=np.float64)
        w_sum = np.zeros(n_g, dtype=np.float64)

        for m, he in evens:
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
                w = min(w_map[he], 0.5 * (w_map[lo_r[-1]] + w_map[hi_r[0]]))
                o_a = 0.5 * (eps_abs[lo_r[-1]][bins] + eps_abs[hi_r[0]][bins])
                o_s = 0.5 * (eps_sgn[lo_r[-1]][bins] + eps_sgn[hi_r[0]][bins])
            elif lo_r:
                w = min(w_map[he], w_map[lo_r[-1]])
                o_a = eps_abs[lo_r[-1]][bins]
                o_s = eps_sgn[lo_r[-1]][bins]
            else:
                w = min(w_map[he], w_map[hi_r[0]])
                o_a = eps_abs[hi_r[0]][bins]
                o_s = eps_sgn[hi_r[0]][bins]
            ev_sa[ok] += w * eps_abs[he][bins]
            ev_ss[ok] += w * eps_sgn[he][bins]
            od_sa[ok] += w * o_a
            od_ss[ok] += w * o_s
            w_sum[ok] += w

        min_w = 1.5 if not witness_only else 1.0
        valid = w_sum >= min_w
        if np.any(valid):
            da = np.where(valid, (ev_sa - od_sa) / np.maximum(w_sum, 1e-12), -1e9)
            ds = np.where(valid, (np.abs(ev_ss) - np.abs(od_ss)) / np.maximum(w_sum, 1e-12), -1e9)
            best_abs = float(np.max(da))
            i_s = int(np.argmax(ds))
            best_sgn = float(ds[i_s])
            best_df = float(_RIDGE_DF_1D[i_s])
        else:
            best_abs, best_sgn, best_df = 0.0, 0.0, 0.0

        b_lo = int(math.ceil(0.40 / DF_MOD))
        b_hi = min(n_bins - 1, int(math.floor(12.0 / DF_MOD)))
        ew = np.array([w_map[he] for _, he in evens], dtype=np.float64)
        ow = np.array([w_map[ho] for _, ho in odds], dtype=np.float64)
        ev_mean = np.average(np.stack([eps_abs[he][b_lo : b_hi + 1] for _, he in evens], axis=0), axis=0, weights=ew)
        od_mean = np.average(np.stack([eps_abs[ho][b_lo : b_hi + 1] for _, ho in odds], axis=0), axis=0, weights=ow)
        const_lfo_diff = float(np.max(ev_mean - od_mean))

        return {
            "ridge_abs": best_abs,
            "ridge_sgn": best_sgn,
            "const_lfo_diff": const_lfo_diff,
            "delta_alpha": (da_num / da_den) if da_den >= 1.0 else 0.0,
            "best_df": best_df,
        }

    m_res = _channel_ridge(M_sig, w_m)
    s_res = _channel_ridge(S_sig, w_s) if s_active else {"ridge_abs": 0.0, "ridge_sgn": 0.0, "const_lfo_diff": 0.0, "delta_alpha": 0.0, "best_df": 0.0}
    return {
        "M_ridge_abs": m_res["ridge_abs"],
        "M_ridge_sgn": m_res["ridge_sgn"],
        "M_const_lfo": m_res["const_lfo_diff"],
        "M_delta_alpha": m_res["delta_alpha"],
        "M_best_df": m_res["best_df"],
        "S_ridge_abs": s_res["ridge_abs"],
        "S_ridge_sgn": s_res["ridge_sgn"],
        "S_const_lfo": s_res["const_lfo_diff"],
        "S_delta_alpha": s_res["delta_alpha"],
        "S_best_df": s_res["best_df"],
    }


# =============================================================================
# ANTI-F-011 PER-BASE-TAKE FULL-HARMONIC MASKING & SHARED-DENOMINATOR GLOBAL GLRT
# =============================================================================
def build_full_harmonic_masks_per_base(
    views_by_idx: Dict[int, Dict[str, Any]],
    by_lbl: Dict[Tuple[int, ...], List[int]],
    bases_k: Dict[int, List[int]],
) -> Tuple[Dict[int, List[Tuple[float, float]]], Dict[int, np.ndarray], Dict[int, Set[int]]]:
    """Zero-pooling per-base-take stiff-string + empirical `m_full(k1)` (`#63`, `#65`, `#66`):
      1. Fits `B_hat` individually on each of `k1`'s 4 base takes (`max_cents=90`, `h=2..12`, `B in [0, 8e-4]`).
      2. Unions stiff-string harmonics `h = 1..floor(4800/f0)` across all 4 base takes with `hw <= 0.35*f0`.
      3. Unions empirical tonal peaks per base take (`max_{b in base_4} max(tb_hn, tb_lg, tb_bh) >= 12.0 dB`,
         strictly below `tbcr_h1_th = 14.0 dB`, `max_cents=28`, padded by exact matched `hw_tbcr`!)
         across ALL `R1_CENTERS` and ALL `49` `f0(k2)` (`k2 > k1`).
    """
    intervals_k: Dict[int, List[Tuple[float, float]]] = {}
    band_mask_k: Dict[int, np.ndarray] = {}
    collision_upper: Dict[int, Set[int]] = {}

    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        base_idxs = [by_lbl[(k,)][bp] for bp in bases_k[k]]
        ivs: List[Tuple[float, float]] = []

        # 1. Per-base-take stiff-string fit (Clavinet stiffness never diluted by MK-80!)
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

        # 2. Per-base-take empirical tonal peak union (`>= 12.0 dB` with exact matched `hw_tbcr`, ZERO `pm_max` pooling!)
        def _max_base_tbcr(fc: float) -> float:
            mx = -100.0
            for idx in base_idxs:
                v = views_by_idx[idx]
                _, _, t1, _ = _peak_and_bg(v["pm_sus_hn"], fc, DF_FINE, hw_cap_semi=0.38, max_cents=28.0)
                _, _, t2, _ = _peak_and_bg(v["pm_long_bh"], fc, DF_FINE, hw_cap_semi=0.38, max_cents=28.0)
                _, _, t3, _ = _peak_and_bg(v["pm_sus_bh"], fc, DF_FINE, hw_cap_semi=0.38, max_cents=28.0)
                mx = max(mx, t1, t2, t3)
            return mx

        bmask = np.zeros(2 * N_R1_BANDS, dtype=bool)
        for j, fc in enumerate(R1_CENTERS):
            if any(lo <= fc <= hi for lo, hi in ivs):
                bmask[j] = True
            elif fc > 1.2 * f0:
                if _max_base_tbcr(fc) >= 12.0:
                    bmask[j] = True
                    hw_c = _tbcr_hw(fc, hw_cap_semi=0.38, max_cents=28.0)
                    ivs.append((fc - hw_c, fc + hw_c))

        # 3. Direct fundamental-collision check on ALL `k2 > k1` using exact `_unmasked_comb_tbcr` detector!
        colls: Set[int] = set()
        for k2 in ALL_PITCHES:
            if k2 <= k:
                continue
            f2 = midi_to_hz(k2)
            if any(lo <= f2 <= hi for lo, hi in ivs) or _max_base_tbcr(f2) >= 12.0:
                colls.add(k2)
                hw_2 = _tbcr_hw(f2, hw_cap_semi=0.38, max_cents=28.0)
                ivs.append((f2 - hw_2, f2 + hw_2))

        intervals_k[k] = ivs
        band_mask_k[k] = bmask
        collision_upper[k] = colls

    return intervals_k, band_mask_k, collision_upper


def _unmasked_odd_comb_tbcr(views: Dict[str, Any], k2: int, ivs_k1: List[Tuple[float, float]], max_h: int = 9) -> Tuple[float, float, int]:
    """Strictly ODD unmasked harmonics `{1,3,5,7,9}` via `np.median` (`#66` Bug A: eliminates `42` sub-octave leak!)."""
    PM_bh = views["pm_sus_bh"]
    PM_hn = views["pm_sus_hn"]
    PM_lg = views["pm_long_bh"]
    f2 = midi_to_hz(k2)
    _, _, h1_hn, _ = _peak_and_bg(PM_hn, f2, DF_FINE, hw_cap_semi=0.38)
    _, _, h1_lg, _ = _peak_and_bg(PM_lg, f2, DF_FINE, hw_cap_semi=0.38)
    h1_best = max(h1_hn, h1_lg)

    vals = []
    for h in range(1, max_h + 1, 2):  # STRICTLY ODD {1, 3, 5, 7, 9}!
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
# SYNTHETIC UNIT VERIFICATION (`--selftest` incl. dead-tail treble noise guard!)
# =============================================================================
def run_selftest() -> Dict[str, Any]:
    t = np.arange(84000, dtype=np.float64) / float(SR)
    f0 = midi_to_hz(42)

    # 1. Pure AM tremolo & pure FM chorus LFO
    am_sig = sum((10000.0 / h) * (1.0 + 0.15 * np.sin(2.0 * np.pi * 5.0 * t)) * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    r_am = compute_am_fm_ridge_features(extract_full_duration_views(np.stack([am_sig, am_sig], -1)), 42, r=2)
    fm_sig = sum((10000.0 / h) * np.sin(2.0 * np.pi * h * f0 * t + 0.15 * h * np.sin(2.0 * np.pi * 5.0 * t)) for h in range(1, 13))
    r_fm = compute_am_fm_ridge_features(extract_full_duration_views(np.stack([fm_sig, fm_sig], -1)), 42, r=2)

    # 2. Fast-decaying treble key `k=67` hitting noise floor at `250 ms` (verifies energy-gating kills dead-tail explosion!)
    rng = np.random.default_rng(7)
    f67 = midi_to_hz(67)
    env_fast = np.exp(-22.0 * t)
    tr_sig = sum((8000.0 / h) * env_fast * np.sin(2.0 * np.pi * h * f67 * t) for h in range(1, 10)) + rng.normal(0.0, 2.0, size=len(t))
    r_treble = compute_am_fm_ridge_features(extract_full_duration_views(np.stack([tr_sig, tr_sig], -1)), 67, r=2)

    # 3. Soft -30 dB octave doublet (`eps=0.0316`, `df=1.1 Hz`)
    s_lo = sum((10000.0 / h) * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    s_hi = sum((10000.0 * 0.0316 / (2 * m)) * np.sin(2.0 * np.pi * m * (2.0 * f0 + 1.1) * t + 0.3 * m) for m in range(1, 7))
    r_beat = compute_am_fm_ridge_features(extract_full_duration_views(np.stack([s_lo + s_hi, s_lo + s_hi], -1)), 42, r=2)

    # 4. MK80+Clav realistic release + `0.8 Hz` detuning (`delta_L_tail_early`, `300 ms` `delta_slide`, `delta_kappa2_sus`) + `+12 dB` EQ tilt
    env_mk = np.where(t < 0.75, np.exp(-0.5 * t), np.exp(-0.5 * 0.75) * np.exp(-5.0 * (t - 0.75)))
    env_cl = np.where(t < 0.75, np.exp(-1.5 * t), np.exp(-1.5 * 0.75) * np.exp(-80.0 * (t - 0.75)))
    mk_l = sum((8000.0 / h) * env_mk * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    mk_r = sum((8000.0 / h) * env_mk * np.sin(2.0 * np.pi * h * f0 * t + 0.8) for h in range(1, 13))
    cl_m = sum((8000.0 / m) * env_cl * np.sin(2.0 * np.pi * m * (2.0 * f0 + 0.8) * t + 0.2) for m in range(1, 7))
    mk_l_eq = sum((8000.0 * (1 + 0.3 * h) / h) * env_mk * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    mk_r_eq = sum((8000.0 * (1 + 0.3 * h) / h) * env_mk * np.sin(2.0 * np.pi * h * f0 * t + 0.8) for h in range(1, 13))
    cl_m_eq = sum((8000.0 * (1 + 0.3 * 2 * m) / m) * env_cl * np.sin(2.0 * np.pi * m * (2.0 * f0 + 0.8) * t + 0.2) for m in range(1, 7))
    t_dry = compute_release_and_spatial_features(extract_full_duration_views(np.stack([mk_l + cl_m, mk_r + cl_m], -1)), 42, r=2)
    t_eq = compute_release_and_spatial_features(extract_full_duration_views(np.stack([mk_l_eq + cl_m_eq, mk_r_eq + cl_m_eq], -1)), 42, r=2)

    assert abs(r_am["M_ridge_abs"]) < 1e-3 and abs(r_fm["M_ridge_abs"]) < 3e-3, f"AM/FM null failed: {r_am}, {r_fm}"
    assert abs(r_treble["M_ridge_abs"]) < 0.015, f"Treble dead-tail guard failed: {r_treble}"
    assert r_beat["M_ridge_sgn"] > 0.020 and r_beat["M_ridge_abs"] > r_beat["M_const_lfo"], f"-30 dB ridge failed: {r_beat}"
    assert t_dry["delta_L_tail_early"] < -4.0 and t_dry["delta_slide_drop_gated"] < -2.0 and t_dry["delta_kappa2_sus"] > 0.01, f"Deep-tail/spatial failed: {t_dry}"
    assert abs(t_dry["delta_L_tail_early"] - t_eq["delta_L_tail_early"]) < 0.05 and abs(t_dry["delta_kappa2_sus"] - t_eq["delta_kappa2_sus"]) < 1e-4
    return {
        "status": "SELFTEST_PASS",
        "pure_am_ridge": round(r_am["M_ridge_abs"], 6),
        "pure_fm_ridge": round(r_fm["M_ridge_abs"], 6),
        "treble_dead_tail_k67_ridge": round(r_treble["M_ridge_abs"], 5),
        "minus30db_beat_ridge_sgn": round(r_beat["M_ridge_sgn"], 5),
        "mk80_clav_deep_delta_L_early_db": round(t_dry["delta_L_tail_early"], 3),
        "mk80_clav_delta_slide_300ms_db": round(t_dry["delta_slide_drop_gated"], 3),
        "mk80_clav_delta_kappa2_sus": round(t_dry["delta_kappa2_sus"], 5),
        "eq_tilt_dL_early_drift_db": round(abs(t_dry["delta_L_tail_early"] - t_eq["delta_L_tail_early"]), 5),
        "eq_tilt_kappa2_drift": round(abs(t_dry["delta_kappa2_sus"] - t_eq["delta_kappa2_sus"]), 6),
    }


# =============================================================================
# PUBLIC ENROLLMENT ZERO-QUERY AUDIT ENGINE (`0` BLIND QUERIES!)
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
            fulls_e2_f2[idx] = np.ascontiguousarray(full[6000:-6000], dtype=np.float64)  # exact (576000, 2) interior!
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
        views[i] = extract_full_duration_views(segs[i])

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
    ivs_full, bmask_full, coll_upper = build_full_harmonic_masks_per_base(views, by_lbl, bases_k)
    shape_r1 = (6, 3, 2 * N_R1_BANDS)

    # -------------------------------------------------------------------------
    # PART A: FULL 49-KEY STEP-1 (`np.median` + hard `h1 >= tbcr_h1_th` feasibility!)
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
            # Hard feasibility pre-filter (`#67` #4): require `tb_h1 >= tbcr_h1_th` AND `tb_o >= tbcr_odd_th` (fallback if none)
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
                                              "tb_o_k": round(tb_o[k], 1), "tb_h1_k": round(tb_h1[k], 1),
                                              "tb_o_w": round(tb_o[win_k], 1), "tb_h1_w": round(tb_h1[win_k], 1)})
            else:
                step1_same_tot += 1
                if win_k == k:
                    step1_same_hit += 1

    empty_rms = rms_enr[666]
    empty_max_tbcr = max(min(_dual_fine_tbcr_for_pitch(views[666], c)[0], max(_dual_fine_tbcr_for_pitch(views[666], c)[1:])) for c in ALL_PITCHES)

    # -------------------------------------------------------------------------
    # PART B: EXHAUSTIVE 490 x 48 ANTI-F-011 AUDIT (`_unmasked_odd_comb_tbcr` + `dg_f` ranking!)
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
    neg_all_real_sym_dg, neg_all_real_dbreg = [], []
    neg_all_same_sym_dg, neg_all_same_dbreg = [], []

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
                    neg_all_real_sym_dg.append(sym_dg)
                    neg_all_real_dbreg.append(db_f)
                else:
                    neg_all_same_sym_dg.append(sym_dg)
                    neg_all_same_dbreg.append(db_f)
                nb = bkt_tbl[bkt]
                nb["max_dg"] = max(nb["max_dg"], dg_f)
                nb["max_dbreg"] = max(nb["max_dbreg"], db_f)
                nb["max_sym_dg"] = max(nb["max_sym_dg"], sym_dg)
                if sym_dg > 0.01 or db_f > 0.05:
                    nb["top_hits"].append({"k1": k1, "k2": k2, "dk": dk, "pos": pos, "dg_f": round(dg_f, 4), "dg_b": round(dg_b, 4), "dbreg": round(db_f, 4), "tb_u": round(tb_u, 1), "h1_u": round(h1_u, 1)})

    for tbl in (neg_by_bucket, neg_same_by_bucket):
        for bkt in tbl:
            tbl[bkt]["top_hits"] = sorted(tbl[bkt]["top_hits"], key=lambda x: x["sym_dg"] if "sym_dg" in x else x["dg_f"], reverse=True)[:5]

    max_neg_dbreg = max([0.0] + neg_all_real_dbreg)
    max_neg_sym_dg = max([0.0] + neg_all_real_sym_dg)

    # Disjoint-pair constituent-disjoint recall + shared-denominator `dg_f` rival check (`#66` Bug A & B!)
    pos_disj_summary = {}
    for k_lo, k_hi in disjoint_pairs:
        for k1, k2 in ((k_lo, k_hi), (k_hi, k_lo)):
            tb_pass, above_dbreg, above_sym, beats_rivals_dgf = 0, 0, 0, 0
            vals_sg, vals_db = [], []
            for idx in by_lbl[(k_lo, k_hi)]:
                b_lo, b_hi = w1._match_pair_bases(segs[idx], by_lbl[(k_lo,)], bases_k[k_lo], by_lbl[(k_hi,)], bases_k[k_hi], lambda i: segs[i])
                b1, b2 = (b_lo, b_hi) if k1 == k_lo else (b_hi, b_lo)
                c1, c2 = _keep_disj(k1, {b1}), _keep_disj(k2, {b2})
                tb_u, h1_u, n_u = _unmasked_odd_comb_tbcr(views[idx], k2, ivs_full[k1])
                if k2 in coll_upper[k1] or n_u < 2 or h1_u < tbcr_h1_th or tb_u < tbcr_odd_th:
                    vals_sg.append(0.0)
                    vals_db.append(0.0)
                    continue
                tb_pass += 1
                fl = max(float(np.mean(views[idx]["r1_bands"][2])) * 1e-4, 1e-12)
                tv = views[idx]["r1_bands"].reshape(-1)
                dg_f, db_f, dg_b = bounded_global_h2_delta(tv, fl, W_r1[k1][:, c1], W_r1[k2][:, c2], bmask_full[k1], bmask_full[k2], shape_r1)
                sym_dg = min(dg_f, dg_b)
                vals_sg.append(sym_dg)
                vals_db.append(db_f)
                if db_f > max_neg_dbreg:
                    above_dbreg += 1
                if sym_dg > max_neg_sym_dg:
                    above_sym += 1
                rivals = [39] if (k_lo, k_hi) == (40, 53) else ([42, 73] if (k_lo, k_hi) == (54, 55) else [])
                rival_max_dgf = 0.0
                for rv in rivals:
                    if rv != k1 and rv not in coll_upper[k1]:
                        tbr, h1r, nr = _unmasked_odd_comb_tbcr(views[idx], rv, ivs_full[k1])
                        if nr >= 2 and h1r >= tbcr_h1_th and tbr >= tbcr_odd_th:
                            dgr_f, _, _ = bounded_global_h2_delta(tv, fl, W_r1[k1][:, c1], W_r1[rv], bmask_full[k1], bmask_full[rv], shape_r1)
                            rival_max_dgf = max(rival_max_dgf, dgr_f)
                if dg_f > rival_max_dgf:
                    beats_rivals_dgf += 1
            pos_disj_summary[f"{k2}_over_{k1}"] = {
                "tbcr_pass": f"{tb_pass}/16",
                "above_all_392x48_neg_sym_dg": f"{above_sym}/16",
                "above_all_392x48_neg_dbreg": f"{above_dbreg}/16",
                "beats_key_rivals_by_dg_f": f"{beats_rivals_dgf}/16",
                "sym_dg_min_med_max": [round(min(vals_sg), 4), round(float(np.median(vals_sg)), 4), round(max(vals_sg), 4)],
            }

    # -------------------------------------------------------------------------
    # PART C: FULL-DURATION CASA SEPARATION WITH FAIR MATCHED-STRATUM BASELINES!
    # -------------------------------------------------------------------------
    sing_rel: Dict[Tuple[int, int, int], Dict[str, float]] = {}
    sing_ridge: Dict[Tuple[int, int, int], Dict[str, float]] = {}
    for k in ALL_PITCHES:
        for semi, r in ((12, 2), (24, 4)):
            if k + semi > MIDI_HI:
                continue
            for pos, idx in enumerate(by_lbl[(k,)]):
                sing_rel[(k, r, pos)] = compute_release_and_spatial_features(views[idx], k, r=r, witness_only=False)
                sing_ridge[(k, r, pos)] = compute_am_fm_ridge_features(views[idx], k, r=r, trim_start_ms=35.0, witness_only=False)

    strata_keys = ("Clav+Clav", "Clav+MK80", "MK80+Clav", "MK80+MK80")
    metrics_list = ("M_ridge_sgn", "M_ridge_abs", "S_ridge_sgn", "S_ridge_abs",
                    "delta_L_early_neg", "delta_L_early_pos", "delta_tbcr_post_neg", "delta_tbcr_post_pos",
                    "seo_post_early", "delta_slide_gated_neg", "delta_kappa2_sus", "M_delta_alpha_neg")
    agg_sep_fair = {st: {m: [0, 0] for m in metrics_list} for st in strata_keys}
    casa_octave_report = {}

    for k_lo, k_hi in octave_pairs:
        neg_mono_r = [sing_ridge[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) == "base_mono"]
        neg_mono_t = [sing_rel[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) == "base_mono"]
        neg_ster_r = [sing_ridge[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) in ("base_stereo", "cross_linked")]
        neg_ster_t = [sing_rel[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) in ("base_stereo", "cross_linked")]

        # Matched negative bounds:
        #   - Mono query (`side_frac < 1e-10`) -> STRICTLY `neg_mono` (`Clav+Clav`!)
        #   - Stereo query (`side_frac >= 1e-10`) -> STRICTLY `neg_ster` (`base_stereo + cross_linked`, ALL 6 realistic stereo takes!)
        def _bounds(r_list, t_list):
            return {
                "M_rs_max": max(f["M_ridge_sgn"] for f in r_list),
                "M_ra_max": max(f["M_ridge_abs"] for f in r_list),
                "S_rs_max": max(f["S_ridge_sgn"] for f in r_list),
                "S_ra_max": max(f["S_ridge_abs"] for f in r_list),
                "M_alpha_min": min(f["M_delta_alpha"] for f in r_list),
                "dL_min": min(f["delta_L_tail_early"] for f in t_list),
                "dL_max": max(f["delta_L_tail_early"] for f in t_list),
                "dTB_min": min(f["delta_tbcr_post_early"] for f in t_list),
                "dTB_max": max(f["delta_tbcr_post_early"] for f in t_list),
                "seo_max": max(f["seo_post_early"] for f in t_list),
                "d_sl_min": min(f["delta_slide_drop_gated"] for f in t_list),
                "dk2_max": max(f["delta_kappa2_sus"] for f in t_list),
            }

        b_mono = _bounds(neg_mono_r, neg_mono_t)
        b_ster = _bounds(neg_ster_r, neg_ster_t)

        per_st = {st: [] for st in strata_keys}
        for idx in by_lbl[(k_lo, k_hi)]:
            b1, b2 = w1._match_pair_bases(segs[idx], by_lbl[(k_lo,)], bases_k[k_lo], by_lbl[(k_hi,)], bases_k[k_hi], lambda i: segs[i])
            lo_s = "MK80" if sf_enr[by_lbl[(k_lo,)][b1]] >= 1e-10 else "Clav"
            hi_s = "MK80" if sf_enr[by_lbl[(k_hi,)][b2]] >= 1e-10 else "Clav"
            st = f"{lo_s}+{hi_s}"
            # FAIR MATCHED REGIME BASELINE (`#60`, `#62`, `#65`, `#68`): `sf < 1e-10 -> b_mono`, else `b_ster`!
            bnd = b_mono if sf_enr[idx] < 1e-10 else b_ster
            tf = compute_release_and_spatial_features(views[idx], k_lo, r=2, witness_only=False)
            rf = compute_am_fm_ridge_features(views[idx], k_lo, r=2, trim_start_ms=35.0, witness_only=False)
            per_st[st].append({
                "M_rs": round(rf["M_ridge_sgn"], 4), "M_ra": round(rf["M_ridge_abs"], 4), "M_df": round(rf["M_best_df"], 2),
                "S_rs": round(rf["S_ridge_sgn"], 4), "S_ra": round(rf["S_ridge_abs"], 4),
                "dL_e": round(tf["delta_L_tail_early"], 2), "L_odd": round(tf["L_tail_odd_early"], 2),
                "dTB": round(tf["delta_tbcr_post_early"], 2), "seo_p": round(tf["seo_post_early"], 1),
                "d_sl": round(tf["delta_slide_drop_gated"], 2), "dk2": round(tf["delta_kappa2_sus"], 4),
            })
            checks = {
                "M_ridge_sgn": rf["M_ridge_sgn"] > bnd["M_rs_max"],
                "M_ridge_abs": rf["M_ridge_abs"] > bnd["M_ra_max"],
                "S_ridge_sgn": rf["S_ridge_sgn"] > bnd["S_rs_max"],
                "S_ridge_abs": rf["S_ridge_abs"] > bnd["S_ra_max"],
                "delta_L_early_neg": tf["delta_L_tail_early"] < bnd["dL_min"],
                "delta_L_early_pos": tf["delta_L_tail_early"] > bnd["dL_max"],
                "delta_tbcr_post_neg": tf["delta_tbcr_post_early"] < bnd["dTB_min"],
                "delta_tbcr_post_pos": tf["delta_tbcr_post_early"] > bnd["dTB_max"],
                "seo_post_early": tf["seo_post_early"] > bnd["seo_max"],
                "delta_slide_gated_neg": tf["delta_slide_drop_gated"] < bnd["d_sl_min"],
                "delta_kappa2_sus": tf["delta_kappa2_sus"] > bnd["dk2_max"],
                "M_delta_alpha_neg": rf["M_delta_alpha"] < bnd["M_alpha_min"],
            }
            for mk, ok in checks.items():
                agg_sep_fair[st][mk][1] += 1
                if ok:
                    agg_sep_fair[st][mk][0] += 1

        casa_octave_report[f"{k_lo}_{k_hi}"] = {
            "mono_neg_bounds": {k: round(v, 4) for k, v in b_mono.items()},
            "ster_neg_bounds": {k: round(v, 4) for k, v in b_ster.items()},
            "positives_by_stratum": per_st,
        }

    # Two-octave `40_64`: r=4 recall + COMPLETE `4m-2` (`{2,6,10}`) witness check across ALL active r=2 cues!
    two_oct_40_64 = {}
    for k_lo, k_hi in two_oct_pairs:
        r4_m = [sing_ridge[(k_lo, 4, p)] for p in range(10) if _row_stratum(k_lo, p) == "base_mono"]
        r4_s_r = [sing_ridge[(k_lo, 4, p)] for p in range(10) if _row_stratum(k_lo, p) in ("base_stereo", "cross_linked")]
        r4_s_t = [sing_rel[(k_lo, 4, p)] for p in range(10) if _row_stratum(k_lo, p) in ("base_stereo", "cross_linked")]
        b4_m_rs = max(f["M_ridge_sgn"] for f in r4_m)
        b4_s_rs = max(f["M_ridge_sgn"] for f in r4_s_r)
        b4_s_dl_min = min(f["delta_L_tail_early"] for f in r4_s_t)
        b4_s_dl_max = max(f["delta_L_tail_early"] for f in r4_s_t)
        b4_s_seo = max(f["seo_post_early"] for f in r4_s_t)
        b4_s_dk2 = max(f["delta_kappa2_sus"] for f in r4_s_t)
        b4_s_sl = min(f["delta_slide_drop_gated"] for f in r4_s_t)

        # `{2,6,10}` witness bounds on `k_lo=40` realistic singles (using uniform `1.25x` LOBO margin!)
        w2_m_r = [compute_am_fm_ridge_features(views[by_lbl[(k_lo,)][p]], k_lo, r=2, witness_only=True) for p in range(10) if _row_stratum(k_lo, p) == "base_mono"]
        w2_s_t = [compute_release_and_spatial_features(views[by_lbl[(k_lo,)][p]], k_lo, r=2, witness_only=True) for p in range(10) if _row_stratum(k_lo, p) in ("base_stereo", "cross_linked")]
        w2_m_rs_th = max(0.03, max(f["M_ridge_sgn"] for f in w2_m_r) * 1.25)
        w2_s_dl_lo = min(-3.0, min(f["delta_L_tail_early"] for f in w2_s_t) - 3.0)
        w2_s_dl_hi = max(3.0, max(f["delta_L_tail_early"] for f in w2_s_t) + 3.0)
        w2_s_seo_th = max(3.0, max(f["seo_post_early"] for f in w2_s_t) * 1.5)
        w2_s_sl_th = min(-3.0, min(f["delta_slide_drop_gated"] for f in w2_s_t) - 3.0)

        hits_r4_any, hits_r4_m_rs, hits_r4_tail, phantom_r2_w = 0, 0, 0, 0
        for idx in by_lbl[(k_lo, k_hi)]:
            is_m = sf_enr[idx] < 1e-10
            tf4 = compute_release_and_spatial_features(views[idx], k_lo, r=4, witness_only=False)
            rf4 = compute_am_fm_ridge_features(views[idx], k_lo, r=4, witness_only=False)
            ok_rs = rf4["M_ridge_sgn"] > (b4_m_rs if is_m else b4_s_rs)
            ok_tl = (not is_m) and (tf4["delta_L_tail_early"] < b4_s_dl_min or tf4["delta_L_tail_early"] > b4_s_dl_max or tf4["seo_post_early"] > b4_s_seo or tf4["delta_kappa2_sus"] > b4_s_dk2 or tf4["delta_slide_drop_gated"] < b4_s_sl)
            if ok_rs:
                hits_r4_m_rs += 1
            if ok_tl:
                hits_r4_tail += 1
            if ok_rs or ok_tl:
                hits_r4_any += 1
            # Check `{2,6,10}` witness (phantom r=2 test!)
            if is_m:
                w2r = compute_am_fm_ridge_features(views[idx], k_lo, r=2, witness_only=True)
                if w2r["M_ridge_sgn"] > w2_m_rs_th:
                    phantom_r2_w += 1
            else:
                w2t = compute_release_and_spatial_features(views[idx], k_lo, r=2, witness_only=True)
                if (w2t["delta_L_tail_early"] < w2_s_dl_lo or w2t["delta_L_tail_early"] > w2_s_dl_hi or
                        w2t["seo_post_early"] > w2_s_seo_th or w2t["delta_slide_drop_gated"] < w2_s_sl_th):
                    phantom_r2_w += 1
        two_oct_40_64[f"{k_lo}_{k_hi}"] = {
            "r4_any_fair_sep": f"{hits_r4_any}/16",
            "r4_M_ridge_sgn_fair": f"{hits_r4_m_rs}/16",
            "r4_release_or_spatial_fair": f"{hits_r4_tail}/16",
            "phantom_r2_4m2_witness_fps": f"{phantom_r2_w}/16",
        }

    # -------------------------------------------------------------------------
    # PART D: COMPLETE `2,401`-TAP EQ INVARIANCE ACROSS ALL ACTIVE CUES (`16` realistic E2 & F2 takes!)
    # -------------------------------------------------------------------------
    eq_drifts = {"M_rs": 0.0, "M_ra": 0.0, "S_rs": 0.0, "S_ra": 0.0, "dL_early": 0.0, "L_odd_early": 0.0,
                 "dTB_early": 0.0, "seo_p_rel": 0.0, "d_sl_gated": 0.0, "dk2_sus": 0.0, "tbcr_h1": 0.0, "n_tested": 0}
    for k_eq in (40, 41):
        for pos, idx in enumerate(by_lbl[(k_eq,)]):
            if not _is_realistic(k_eq, pos) or idx not in fulls_e2_f2:
                continue
            eq_full = custodian.material(fulls_e2_f2[idx], True)
            eq_seg = np.ascontiguousarray(eq_full[498000:582000], dtype=np.float64)
            v_dry = views[idx]
            v_eq = extract_full_duration_views(eq_seg)
            t_d = compute_release_and_spatial_features(v_dry, k_eq, r=2)
            t_e = compute_release_and_spatial_features(v_eq, k_eq, r=2)
            r_d = compute_am_fm_ridge_features(v_dry, k_eq, r=2)
            r_e = compute_am_fm_ridge_features(v_eq, k_eq, r=2)
            _, h1d_h, h1d_l = _dual_fine_tbcr_for_pitch(v_dry, k_eq)
            _, h1e_h, h1e_l = _dual_fine_tbcr_for_pitch(v_eq, k_eq)
            eq_drifts["M_rs"] = max(eq_drifts["M_rs"], abs(r_d["M_ridge_sgn"] - r_e["M_ridge_sgn"]))
            eq_drifts["M_ra"] = max(eq_drifts["M_ra"], abs(r_d["M_ridge_abs"] - r_e["M_ridge_abs"]))
            eq_drifts["S_rs"] = max(eq_drifts["S_rs"], abs(r_d["S_ridge_sgn"] - r_e["S_ridge_sgn"]))
            eq_drifts["S_ra"] = max(eq_drifts["S_ra"], abs(r_d["S_ridge_abs"] - r_e["S_ridge_abs"]))
            eq_drifts["dL_early"] = max(eq_drifts["dL_early"], abs(t_d["delta_L_tail_early"] - t_e["delta_L_tail_early"]))
            eq_drifts["L_odd_early"] = max(eq_drifts["L_odd_early"], abs(t_d["L_tail_odd_early"] - t_e["L_tail_odd_early"]))
            eq_drifts["dTB_early"] = max(eq_drifts["dTB_early"], abs(t_d["delta_tbcr_post_early"] - t_e["delta_tbcr_post_early"]))
            eq_drifts["seo_p_rel"] = max(eq_drifts["seo_p_rel"], abs(t_d["seo_post_early"] - t_e["seo_post_early"]) / max(1.0, abs(t_d["seo_post_early"])))
            eq_drifts["d_sl_gated"] = max(eq_drifts["d_sl_gated"], abs(t_d["delta_slide_drop_gated"] - t_e["delta_slide_drop_gated"]))
            eq_drifts["dk2_sus"] = max(eq_drifts["dk2_sus"], abs(t_d["delta_kappa2_sus"] - t_e["delta_kappa2_sus"]))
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
            "max_neg_sym_dg_all_392x48": round(max_neg_sym_dg, 5),
            "max_neg_dbreg_all_392x48": round(max_neg_dbreg, 5),
            "max_neg_sym_dg_same98x48": round(max([0.0] + neg_all_same_sym_dg), 5),
            "max_neg_dbreg_same98x48": round(max([0.0] + neg_all_same_dbreg), 5),
            "coll_upper_counts_sample": {str(k): len(coll_upper[k]) for k in (36, 37, 38, 40, 42, 52, 54, 60)},
            "disjoint_pairs_in_coll_upper": [f"{a}_{b}" for a, b in disjoint_pairs if b in coll_upper[a]],
            "negatives_realistic_392x48_by_dk_bucket": neg_by_bucket,
            "negatives_same_inst_98x48_by_dk_bucket": neg_same_by_bucket,
            "disjoint_pairs_constituent_disjoint_recall": pos_disj_summary,
        },
        "part_c_casa_octave_fair_matched_baselines": {
            "aggregate_zero_overlap_fair_matched_negs": {st: {m: f"{v[0]}/{v[1]}" for m, v in d.items()} for st, d in agg_sep_fair.items()},
            "by_pair": casa_octave_report,
            "two_octave_40_64": two_oct_40_64,
        },
        "part_d_2401tap_eq_invariance_all_active_cues": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in eq_drifts.items()},
    }
    raw_store = {
        "views": views, "W_r1": W_r1, "ivs_full": ivs_full, "bmask_full": bmask_full, "coll_upper": coll_upper,
        "tbcr_odd_th": tbcr_odd_th, "tbcr_h1_th": tbcr_h1_th, "shape_r1": shape_r1,
        "sing_rel": sing_rel, "sing_ridge": sing_ridge, "by_lbl": by_lbl,
        "bases_k": bases_k, "cmap_k": cmap_k, "sf_enr": sf_enr,
        "max_neg_sym_dg": max_neg_sym_dg, "max_neg_dbreg": max_neg_dbreg,
    }
    return panel_res, raw_store


def _true_cross_bank_audit(src_name: str, src: Dict[str, Any], dst_name: str, dst: Dict[str, Any]) -> Dict[str, Any]:
    """TRUE Read-Only Cross-Bank Evaluation (`#65` #4, `#66`, `#68`, ZERO cross-bank tuning!):
      1. Step-2A TRUE transfer: applies `src` (`W_r1`, `ivs_full`, `bmask_full`, `coll_upper`, `tbcr_*_th`, `max_neg_sym_dg`)
         DIRECTLY onto ALL `392 x 48` realistic `dst` single-tag rows (reporting exact raw FPs & `1.25x`-margin FPs by bucket!).
      2. Full CASA transfer (`r=2` & `r=4`): measures max cross-bank overshoot across ALL `392` realistic singles (`196` solos
         + `196` cross-linked stacks) for EVERY active Stage 0b CASA cue (`M_ridge_sgn`, `M_ridge_abs`, `S_ridge_sgn`,
         `delta_L_tail_early` neg/pos, `delta_tbcr_post_early` neg/pos, `seo_post_early`, `delta_slide_drop_gated`, `delta_kappa2_sus`)!
    """
    def _st(store, k, pos):
        cset = store["cmap_k"][k][pos]
        if len(cset) == 1:
            return "base_stereo" if store["sf_enr"][store["by_lbl"][(k,)][pos]] >= 1e-10 else "base_mono"
        bl = sorted(cset)
        s0 = store["sf_enr"][store["by_lbl"][(k,)][bl[0]]] >= 1e-10
        s1 = store["sf_enr"][store["by_lbl"][(k,)][bl[1]]] >= 1e-10
        return "cross_linked" if s0 != s1 else "same_sum"

    # 1. TRUE Cross-Bank Step-2A (`src` templates & masks directly on ALL `392 x 48` `dst` singles!)
    tau_sym_raw = src["max_neg_sym_dg"]
    tau_sym_125 = max(0.05, tau_sym_raw * 1.25)
    tau_db_raw = src["max_neg_dbreg"]
    tau_db_125 = max(0.10, tau_db_raw * 1.25)
    s2a_surv, s2a_fp_sym_raw, s2a_fp_sym_125, s2a_fp_db_raw, s2a_fp_db_125 = 0, 0, 0, 0, 0
    s2a_adj_fps, s2a_hi_fps = 0, 0
    s2a_max_sym, s2a_max_db = 0.0, 0.0
    s2a_worst = []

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
                s2a_max_sym = max(s2a_max_sym, sym_dg)
                s2a_max_db = max(s2a_max_db, db_f)
                if sym_dg > tau_sym_raw:
                    s2a_fp_sym_raw += 1
                if sym_dg > tau_sym_125:
                    s2a_fp_sym_125 += 1
                    if abs(k2 - k1) in (1, 2):
                        s2a_adj_fps += 1
                    if (k2 - k1) >= 18:
                        s2a_hi_fps += 1
                    s2a_worst.append({"k1": k1, "k2": k2, "dk": k2 - k1, "pos": pos, "sym_dg": round(sym_dg, 4), "dbreg": round(db_f, 4)})
                if db_f > tau_db_raw:
                    s2a_fp_db_raw += 1
                if db_f > tau_db_125:
                    s2a_fp_db_125 += 1

    # 2. Full Cross-Bank CASA Overshoot (`r=2` across ALL 392 realistic singles + `196` cross-linked!)
    cues = ("M_rs_mono", "M_ra_mono", "M_rs_ster", "S_rs_ster", "S_ra_ster",
            "dL_early_neg_ster", "dL_early_pos_ster", "dTB_early_neg_ster", "dTB_early_pos_ster",
            "seo_post_ster", "d_sl_gated_neg_ster", "dk2_sus_ster", "r4_M_rs_mono", "r4_dL_neg_ster")
    max_ov = {c: 0.0 for c in cues}
    worst = {}

    for k in ALL_PITCHES:
        if k + 12 > MIDI_HI:
            continue
        sm_r = [src["sing_ridge"][(k, 2, p)] for p in range(10) if _st(src, k, p) == "base_mono"]
        ss_r = [src["sing_ridge"][(k, 2, p)] for p in range(10) if _st(src, k, p) in ("base_stereo", "cross_linked")]
        ss_t = [src["sing_rel"][(k, 2, p)] for p in range(10) if _st(src, k, p) in ("base_stereo", "cross_linked")]

        b_mrs_m = max(0.0, max(f["M_ridge_sgn"] for f in sm_r))
        b_mra_m = max(0.0, max(f["M_ridge_abs"] for f in sm_r))
        b_mrs_s = max(0.0, max(f["M_ridge_sgn"] for f in ss_r))
        b_srs_s = max(0.0, max(f["S_ridge_sgn"] for f in ss_r))
        b_sra_s = max(0.0, max(f["S_ridge_abs"] for f in ss_r))
        b_dl_lo = min(0.0, min(f["delta_L_tail_early"] for f in ss_t))
        b_dl_hi = max(0.0, max(f["delta_L_tail_early"] for f in ss_t))
        b_tb_lo = min(0.0, min(f["delta_tbcr_post_early"] for f in ss_t))
        b_tb_hi = max(0.0, max(f["delta_tbcr_post_early"] for f in ss_t))
        b_seo = max(0.0, max(f["seo_post_early"] for f in ss_t))
        b_sl = min(0.0, min(f["delta_slide_drop_gated"] for f in ss_t))
        b_dk2 = max(0.0, max(f["delta_kappa2_sus"] for f in ss_t))

        def _rec(name: str, ov: float, val: float, pos: int, stp: str):
            if ov > max_ov[name]:
                max_ov[name] = ov
                worst[name] = {"k": k, "pos": pos, "st": stp, "ov": round(ov, 5), "val": round(val, 5)}

        for p in range(10):
            stp = _st(dst, k, p)
            if stp == "same_sum":
                continue
            rd = dst["sing_ridge"][(k, 2, p)]
            td = dst["sing_rel"][(k, 2, p)]
            if stp == "base_mono":
                _rec("M_rs_mono", rd["M_ridge_sgn"] - b_mrs_m, rd["M_ridge_sgn"], p, stp)
                _rec("M_ra_mono", rd["M_ridge_abs"] - b_mra_m, rd["M_ridge_abs"], p, stp)
            else:
                _rec("M_rs_ster", rd["M_ridge_sgn"] - b_mrs_s, rd["M_ridge_sgn"], p, stp)
                _rec("S_rs_ster", rd["S_ridge_sgn"] - b_srs_s, rd["S_ridge_sgn"], p, stp)
                _rec("S_ra_ster", rd["S_ridge_abs"] - b_sra_s, rd["S_ridge_abs"], p, stp)
                _rec("dL_early_neg_ster", b_dl_lo - td["delta_L_tail_early"], td["delta_L_tail_early"], p, stp)
                _rec("dL_early_pos_ster", td["delta_L_tail_early"] - b_dl_hi, td["delta_L_tail_early"], p, stp)
                _rec("dTB_early_neg_ster", b_tb_lo - td["delta_tbcr_post_early"], td["delta_tbcr_post_early"], p, stp)
                _rec("dTB_early_pos_ster", td["delta_tbcr_post_early"] - b_tb_hi, td["delta_tbcr_post_early"], p, stp)
                _rec("seo_post_ster", td["seo_post_early"] - b_seo, td["seo_post_early"], p, stp)
                _rec("d_sl_gated_neg_ster", b_sl - td["delta_slide_drop_gated"], td["delta_slide_drop_gated"], p, stp)
                _rec("dk2_sus_ster", td["delta_kappa2_sus"] - b_dk2, td["delta_kappa2_sus"], p, stp)

        if k + 24 <= MIDI_HI:
            s4_m = [src["sing_ridge"][(k, 4, p)] for p in range(10) if _st(src, k, p) == "base_mono"]
            s4_t = [src["sing_rel"][(k, 4, p)] for p in range(10) if _st(src, k, p) in ("base_stereo", "cross_linked")]
            b4_m = max(0.0, max(f["M_ridge_sgn"] for f in s4_m))
            b4_dl = min(0.0, min(f["delta_L_tail_early"] for f in s4_t))
            for p in range(10):
                stp = _st(dst, k, p)
                if stp == "base_mono":
                    _rec("r4_M_rs_mono", dst["sing_ridge"][(k, 4, p)]["M_ridge_sgn"] - b4_m, dst["sing_ridge"][(k, 4, p)]["M_ridge_sgn"], p, stp)
                elif stp in ("base_stereo", "cross_linked"):
                    _rec("r4_dL_neg_ster", b4_dl - dst["sing_rel"][(k, 4, p)]["delta_L_tail_early"], dst["sing_rel"][(k, 4, p)]["delta_L_tail_early"], p, stp)

    return {
        "direction": f"{src_name}_on_{dst_name}_TRUE_cross_bank_step2a_and_casa",
        "step2a_true_392x48_transfer": {
            "n_tbcr_survivors": s2a_surv,
            "src_tau_sym_raw_vs_125x": [round(tau_sym_raw, 5), round(tau_sym_125, 5)],
            "dst_max_sym_dg": round(s2a_max_sym, 5),
            "fp_sym_raw": s2a_fp_sym_raw,
            "fp_sym_125x": s2a_fp_sym_125,
            "fp_sym_125x_adj_1_2": s2a_adj_fps,
            "fp_sym_125x_high_ge18": s2a_hi_fps,
            "src_tau_dbreg_raw_vs_125x": [round(tau_db_raw, 5), round(tau_db_125, 5)],
            "dst_max_dbreg": round(s2a_max_db, 5),
            "fp_dbreg_raw": s2a_fp_db_raw,
            "fp_dbreg_125x": s2a_fp_db_125,
            "worst_sym_125x_fps": sorted(s2a_worst, key=lambda x: x["sym_dg"], reverse=True)[:5],
        },
        "casa_max_cross_bank_overshoot_all_392": {k: round(v, 5) for k, v in max_ov.items()},
        "casa_worst_cases": worst,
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
        "study": "Stage0b_S02_FullDuration_CASA_And_True_CrossBank_490x48_Audit",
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
        "status": "STAGE0B_S02_DONE",
        "elapsed_s": out["total_elapsed_s"],
        "old_step1": res_old["part_a_step1_49key_all_singles"]["realistic_392"],
        "new_step1": res_new["part_a_step1_49key_all_singles"]["realistic_392"],
        "old_s2a_max_sym": res_old["part_b_anti_f011_490x48_step2a"]["max_neg_sym_dg_all_392x48"],
        "new_s2a_max_sym": res_new["part_b_anti_f011_490x48_step2a"]["max_neg_sym_dg_all_392x48"],
        "xb_s2a_old_on_new": xb_on["step2a_true_392x48_transfer"],
        "xb_s2a_new_on_old": xb_no["step2a_true_392x48_transfer"],
        "old_casa_fair": res_old["part_c_casa_octave_fair_matched_baselines"]["aggregate_zero_overlap_fair_matched_negs"],
        "new_casa_fair": res_new["part_c_casa_octave_fair_matched_baselines"]["aggregate_zero_overlap_fair_matched_negs"],
        "old_eq": res_old["part_d_2401tap_eq_invariance_all_active_cues"],
        "new_eq": res_new["part_d_2401tap_eq_invariance_all_active_cues"],
        "xb_casa_old_on_new": xb_on["casa_max_cross_bank_overshoot_all_392"],
        "xb_casa_new_on_old": xb_no["casa_max_cross_bank_overshoot_all_392"],
    }, indent=2))


if __name__ == "__main__":
    main()
