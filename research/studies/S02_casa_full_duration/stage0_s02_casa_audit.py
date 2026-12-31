#!/usr/bin/env python3
"""Stage 0 Audit for `S02_casa_full_duration` (`Rank #3` Auditory Perception & Continuous CASA + Anti-`F-011` `490x48` Gate).

Strictly ZERO blind queries and ZERO private metadata:
  - Streams ONLY each panel's `667` public enrollment rows via `custodian.stream(AB-Lab, panel, "enrollment")`.
  - Evaluates ALL four specialist specifications (`#53/#55` perceiver, `#56` acoustician, `#57` musician, `#58` mathematician):
      1. 5-epoch full-duration partition preserving 100% of `84,000` frames:
         `E_att [0, 35)`, `E_sus [35, 720)` (32,880 f), `E_rel_guard [720, 830)` (110 ms isolating 51.8 ms clack + +-25 ms EQ),
         `E_post [830, 1530)` (33,600 f, plus `early [830, 1180)` / `late [1180, 1530)`), `E_end [1530, 1750)`.
      2. Dual fine spectral windows: `32,880`-pt `E_sus` Hann (`+-2.92 Hz < 3.89 Hz` C2/C#2, zero `p36_137` dilution)
         alongside `72,000`-pt `[35, 1535 ms]` BH4 (`+-2.67 Hz`, <-92 dB sidelobes).
      3. CASA Mechanism #1: Censored (`TBCR_post < 8 dB -> -35 dB`) symmetric-bracketed post-`830 ms` tail survival parity
         `Delta L_tail`, stereo-rebound parity `Delta r_reb`, mandatory linked-stack odd-partial veto (`r_reb_odd`, `L_tail_odd`),
         plus clock-agnostic sliding-window release-knee & within-sustain decay slope `Delta alpha_sus`.
      4. CASA Mechanism #2: Carrier-derotated dimensionless linear-in-epsilon AM-FM cross-spectral dispersion ridge
         `chi_h(f_mod) = Re(E_h F_h*) / max(f_mod, 0.20)` stacked along `f_mod(m; df, dbeta) = m*df + m^3*dbeta`
         (both unsigned & sign-coherent, both Mid & Side, both `[35, 720]` & pluck-droop-trimmed `[60, 720]` ms),
         contrasted against constant-rate LFO control `R_const(f_LFO)` + synthetic pure-AM/pure-FM `0.0` null & `-30 dB` beat test.
      5. Anti-`F-011` Full-Harmonic Stiff-String + Empirical Mask `m_full(k1)` (`h=1..floor(4800/f0)`, `hw <= 0.35*f0`)
         + fundamental-disjointness gate + bounded-denominator / global-norm joint `H_2` GLRT + symmetric backward pruning.
      6. Mandatory `490 x 48` (`392` realistic + `98` same-instrument) all-non-target-key Step-2A negative audit,
         full 49-key Step-1 accuracy across all `392` realistic singles + `1/1` empty row, constituent-disjoint recall across
         ALL `11` enrollment pair families (`176` pairs/panel), cross-bank read-only transfer (`old <-> new`),
         and `2,401`-tap EQ invariance on all `8` realistic `E2` & `F2` takes (`custodian.material(full_576k_interior, True)`).
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy.fft import rfft, irfft

ROOT = Path(r"<DOT_WORKSPACE>")
HANDOFF = ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
BRANCH = ROOT / "R71-Branch-G" / "branch"
RUN_S01 = BRANCH / "runs" / "S01_mcgglrt_2x2"
OUT_PATH = BRANCH / "studies" / "S02_casa_full_duration" / "stage0_s02_casa_audit.json"

sys.path.insert(0, str(HANDOFF))
sys.path.insert(0, str(RUN_S01))

SR = 48000
MIDI_LO, MIDI_HI = 36, 84
ALL_PITCHES = list(range(MIDI_LO, MIDI_HI + 1))

# Exact 5-epoch partition (`acoustician #56` + `perceiver #55` + `musician #57`)
E_SUS_A, E_SUS_B = 1680, 34560      # [35, 720 ms) = 32,880 frames (10 ms clear of 25 ms onset & 725 ms pre-ring!)
E_POST_A, E_POST_B = 39840, 73440   # [830, 1530 ms) = 33,600 frames (past 51.8 ms clack + 25 ms EQ post-ring!)
E_LONG_A, E_LONG_B = 1680, 73680    # [35, 1535 ms) = 72,000 frames (1.50 s full-duration BH4, +-2.67 Hz main lobe!)


def midi_to_hz(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def _bh4(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / (n - 1)
    return 0.35875 - 0.48829 * np.cos(2.0 * np.pi * t) + 0.14128 * np.cos(4.0 * np.pi * t) - 0.01168 * np.cos(6.0 * np.pi * t)


def _blk3(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / (n - 1)
    return 0.42 - 0.50 * np.cos(2.0 * np.pi * t) + 0.08 * np.cos(4.0 * np.pi * t)


# Precomputed windows & FFT parameters
N_SUS = E_SUS_B - E_SUS_A            # 32,880
N_SUS_FFT = 131072                   # df = 0.3662109375 Hz
DF_SUS = SR / float(N_SUS_FFT)
BH_SUS = _bh4(N_SUS)
BH_SUS_E = float(np.sum(BH_SUS ** 2))
HANN_SUS = np.hanning(N_SUS).astype(np.float64)
HANN_SUS_E = float(np.sum(HANN_SUS ** 2))

N_POST = E_POST_B - E_POST_A         # 33,600
N_POST_FFT = 131072
DF_POST = SR / float(N_POST_FFT)
BH_POST = _bh4(N_POST)
BH_POST_E = float(np.sum(BH_POST ** 2))

N_LONG = E_LONG_B - E_LONG_A         # 72,000
N_LONG_FFT = 131072                  # df = 0.3662109375 Hz
DF_LONG = SR / float(N_LONG_FFT)
BH_LONG = _bh4(N_LONG)
BH_LONG_E = float(np.sum(BH_LONG ** 2))

# Scale-1 E_sus 3-frame 24,000-pt Blackman (strictly inside [35, 720 ms]: starts 0, 4440, 8880 -> ends 32880!)
BLK_24000 = _blk3(24000)
BLK_24000_E = float(np.sum(BLK_24000 ** 2))
DF_R1 = SR / 24000.0                 # 2.0 Hz exact

# CASA AM-FM short-time modulation tracker (`perceiver #55`, `acoustician #56`)
N_MOD_WIN = 4096
HOP_MOD = 240                        # 5.0 ms -> f_e = 200.0 Hz
F_E = SR / float(HOP_MOD)
HANN_4096 = np.hanning(N_MOD_WIN).astype(np.float64)
HANN_4096_T = np.arange(N_MOD_WIN, dtype=np.float64) / float(SR)
N_MOD_FFT = 2048                     # df_mod = 200 / 2048 = 0.09765625 Hz
DF_MOD = F_E / float(N_MOD_FFT)

# Precompute AM-FM dispersion ridge grid (`f_mod(m; df, dbeta) = m*df + m^3*dbeta`, 40 x 7 grid)
DF_GRID = np.linspace(0.25, 3.00, 40)
DBETA_GRID = np.linspace(-0.012, 0.012, 7)

# Clock-agnostic sliding-window envelope bank (`100 ms` hop across `[35, 1530 ms]`, 8,192-pt Hann)
SLIDE_WIN = 8192
SLIDE_HOP = 4800                     # 100 ms
HANN_SLIDE = np.hanning(SLIDE_WIN).astype(np.float64)
HANN_SLIDE_E = float(np.sum(HANN_SLIDE ** 2))
SLIDE_STARTS = list(range(E_SUS_A, E_POST_B - SLIDE_WIN + 1, SLIDE_HOP))  # 14 frames spanning 35..1530 ms

# Deduplicated 286-harmonic + background filterbank (matching S01 Scale-1 for direct comparability)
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
    # 1. Scale-1 E_sus [35, 720 ms) 3-frame Blackman Bloch-6 bands + 1-frame E_post [830, 1530 ms) Blackman Bloch-6 bands
    sus_L, sus_R = L[E_SUS_A:E_SUS_B], R[E_SUS_A:E_SUS_B]
    post_L, post_R = L[E_POST_A:E_POST_B], R[E_POST_A:E_POST_B]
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

    # 2. Fine complex spectra (`df = 0.3662 Hz`, up to 4850 Hz -> bin 13245)
    n_hi = int(math.ceil(4850.0 / DF_SUS)) + 1
    z_sus_bh = (rfft(np.stack([sus_L * BH_SUS, sus_R * BH_SUS], axis=0), n=N_SUS_FFT, axis=-1, workers=1)[:, :n_hi] / math.sqrt(BH_SUS_E)).astype(np.complex128)
    z_sus_hn = (rfft(np.stack([sus_L * HANN_SUS, sus_R * HANN_SUS], axis=0), n=N_SUS_FFT, axis=-1, workers=1)[:, :n_hi] / math.sqrt(HANN_SUS_E)).astype(np.complex128)
    z_post_bh = (rfft(np.stack([post_L * BH_POST, post_R * BH_POST], axis=0), n=N_POST_FFT, axis=-1, workers=1)[:, :n_hi] / math.sqrt(BH_POST_E)).astype(np.complex128)
    long_L, long_R = L[E_LONG_A:E_LONG_B], R[E_LONG_A:E_LONG_B]
    z_long_bh = (rfft(np.stack([long_L * BH_LONG, long_R * BH_LONG], axis=0), n=N_LONG_FFT, axis=-1, workers=1)[:, :n_hi] / math.sqrt(BH_LONG_E)).astype(np.complex128)

    # 3. Clock-agnostic sliding-window Mid power spectrogram (14 frames x 820 bins up to 4800 Hz)
    M_full = (L + R) * (1.0 / math.sqrt(2.0))
    sl_frames = np.stack([M_full[s : s + SLIDE_WIN] * HANN_SLIDE for s in SLIDE_STARTS], axis=0)
    z_sl = rfft(sl_frames, axis=-1, workers=1)[:, :821]
    p_slide = (z_sl.real ** 2 + z_sl.imag ** 2) / HANN_SLIDE_E

    # Precompute Mid & Side fine power spectra once (avoids 98,000 redundant complex squarings!)
    zm_sus_bh = (z_sus_bh[0] + z_sus_bh[1]) * (1.0 / math.sqrt(2.0))
    zs_sus_bh = (z_sus_bh[1] - z_sus_bh[0]) * (1.0 / math.sqrt(2.0))
    zm_sus_hn = (z_sus_hn[0] + z_sus_hn[1]) * (1.0 / math.sqrt(2.0))
    zm_post_bh = (z_post_bh[0] + z_post_bh[1]) * (1.0 / math.sqrt(2.0))
    zm_long_bh = (z_long_bh[0] + z_long_bh[1]) * (1.0 / math.sqrt(2.0))

    return {
        "r1_bands": r1_bands,
        "z_sus_bh": z_sus_bh,
        "z_post_bh": z_post_bh,
        "pm_sus_bh": (zm_sus_bh.real ** 2 + zm_sus_bh.imag ** 2),
        "ps_sus_bh": (zs_sus_bh.real ** 2 + zs_sus_bh.imag ** 2),
        "pm_sus_hn": (zm_sus_hn.real ** 2 + zm_sus_hn.imag ** 2),
        "pm_post_bh": (zm_post_bh.real ** 2 + zm_post_bh.imag ** 2),
        "pm_long_bh": (zm_long_bh.real ** 2 + zm_long_bh.imag ** 2),
        "p_slide": p_slide,
        "seg_sus": seg84[E_SUS_A:E_SUS_B],  # read-only view for AM-FM narrowband carrier demodulation!
    }


# =============================================================================
# FINE-SPECTRUM PEAK / TBCR / SPATIAL HELPERS
# =============================================================================
def _peak_and_bg(P_1d: np.ndarray, fh: float, df: float, hw_cap_semi: float = 0.38, max_cents: float = 28.0) -> Tuple[float, float, float, float]:
    """Return `(pk_val, bg_val, tbcr_db, f_peak_hz)` with tight `hw <= hw_cap_semi * semi_gap`."""
    semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
    hw = min(max(2.0, fh * (2.0 ** (max_cents / 1200.0) - 1.0)), hw_cap_semi * semi_gap)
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


def _band_rho_s(Z_lr: np.ndarray, fh: float, df: float) -> float:
    semi_gap = fh * (2.0 ** (1.0 / 12.0) - 1.0)
    hw = min(max(2.5, fh * (2.0 ** (28.0 / 1200.0) - 1.0)), 0.40 * semi_gap)
    lo = max(1, int(math.floor((fh - hw) / df)))
    hi = min(Z_lr.shape[1] - 2, int(math.ceil((fh + hw) / df)))
    zl = Z_lr[0, lo : hi + 1]
    zr = Z_lr[1, lo : hi + 1]
    zm = (zl + zr) * (1.0 / math.sqrt(2.0))
    zs = (zr - zl) * (1.0 / math.sqrt(2.0))
    em = float(np.sum(zm.real ** 2 + zm.imag ** 2))
    es = float(np.sum(zs.real ** 2 + zs.imag ** 2))
    return es / max(em + es, 1e-30)


def _dual_fine_tbcr_for_pitch(views: Dict[str, Any], k: int, max_h: int = 9) -> Tuple[float, float, float]:
    """Return `(mean_odd_tbcr_db, h1_sus_hann_tbcr_db, h1_long_bh_tbcr_db)` using narrow-lobe bass windows (`p9_34` fix!)."""
    PM_bh = views["pm_sus_bh"]
    PM_hn = views["pm_sus_hn"]
    PM_lg = views["pm_long_bh"]

    f0 = midi_to_hz(k)
    _, _, h1_hn, _ = _peak_and_bg(PM_hn, f0, DF_SUS, hw_cap_semi=0.38)
    _, _, h1_lg, _ = _peak_and_bg(PM_lg, f0, DF_LONG, hw_cap_semi=0.38)
    ratios = [max(h1_hn, h1_lg)]
    for h in range(3, max_h + 1, 2):
        fh = h * f0
        if fh > 4600.0:
            break
        _, _, db, _ = _peak_and_bg(PM_bh, fh, DF_SUS, hw_cap_semi=0.38)
        ratios.append(db)
    return float(np.mean(ratios)), float(h1_hn), float(h1_lg)


# =============================================================================
# CASA MECHANISM #1: CENSORED FULL-DURATION POST-830ms TAIL & STEREO REBOUND
# =============================================================================
def compute_tail_rebound_features(views: Dict[str, Any], k: int, r: int = 2, witness_only: bool = False) -> Dict[str, float]:
    """Compute EQ-invariant censored post-830 ms tail survival (`Delta L_tail`), stereo rebound (`Delta r_reb`),
    mandatory linked-stack odd-partial guard (`r_reb_odd`, `L_tail_odd`), and clock-agnostic sliding knee!
    """
    Z_sus, Z_post = views["z_sus_bh"], views["z_post_bh"]
    PM_sus = views["pm_sus_bh"]
    PM_post = views["pm_post_bh"]

    f0 = midi_to_hz(k)
    if r == 2:
        tgts = [2, 6, 10] if witness_only else [2, 4, 6, 8, 10]
        refs = [1, 3, 5, 7, 9, 11]
    else:  # r == 4
        tgts = [4, 8, 12]
        refs = [2, 6, 10]

    l_tail: Dict[int, float] = {}
    r_reb: Dict[int, float] = {}
    rho_post: Dict[int, float] = {}
    rho_sus: Dict[int, float] = {}
    tbcr_post_map: Dict[int, float] = {}
    slide_drop: Dict[int, float] = {}
    p_slide = views["p_slide"]
    df_sl = SR / float(SLIDE_WIN)

    for h in range(1, 13):
        fh = h * f0
        if fh > 4600.0:
            break
        pk_s, bg_s, tbcr_s, fp_s = _peak_and_bg(PM_sus, fh, DF_SUS, hw_cap_semi=0.38)
        if tbcr_s < 15.0:
            continue
        # Evaluate post-830 ms strictly at the detected sustain peak frequency `fp_s` (handles stiffness!)
        pk_p, bg_p, tbcr_p, _ = _peak_and_bg(PM_post, fp_s, DF_POST, hw_cap_semi=0.38)
        tbcr_post_map[h] = tbcr_p
        p_s_net = max(pk_s - bg_s, 1e-30)
        if tbcr_p < 8.0:
            l_tail[h] = -35.0
        else:
            p_p_net = max(pk_p - bg_p, 1e-30)
            l_tail[h] = max(-35.0, 10.0 * math.log10(p_p_net / p_s_net))
        rs = _band_rho_s(Z_sus, fp_s, DF_SUS)
        rp = _band_rho_s(Z_post, fp_s, DF_POST) if tbcr_p >= 8.0 else rs
        rho_sus[h], rho_post[h] = rs, rp
        r_reb[h] = rp - rs

        # Clock-agnostic sliding-window maximum 200 ms step drop across [35..1530 ms]
        b_sl = int(round(fp_s / df_sl))
        b_lo, b_hi = max(1, b_sl - 1), min(p_slide.shape[1] - 1, b_sl + 1)
        env_t = np.max(p_slide[:, b_lo : b_hi + 1], axis=1)
        env_db = 10.0 * np.log10(np.maximum(env_t, 1e-30))
        # Max drop between frame t and t+2 (200 ms) normalized to peak
        drops = env_db[2:] - env_db[:-2]
        slide_drop[h] = float(np.min(drops)) if len(drops) > 0 else 0.0

    def _sym_bracket(dmap: Dict[int, float]) -> List[float]:
        """Strict symmetric bracketing `d(ht) - 0.5*(d(lo) + d(hi))` (or nearest if boundary, per musician #57 A1)."""
        vals = []
        for ht in tgts:
            if ht not in dmap:
                continue
            lo_r = [hr for hr in refs if hr < ht and hr in dmap]
            hi_r = [hr for hr in refs if hr > ht and hr in dmap]
            if lo_r and hi_r:
                vals.append(dmap[ht] - 0.5 * (dmap[lo_r[-1]] + dmap[hi_r[0]]))
            elif lo_r:
                vals.append(dmap[ht] - dmap[lo_r[-1]])
            elif hi_r:
                vals.append(dmap[ht] - dmap[hi_r[0]])
        return vals

    dl_vals = _sym_bracket(l_tail)
    dr_vals = _sym_bracket(r_reb)
    ds_vals = _sym_bracket(slide_drop)
    odd_l = [l_tail[hr] for hr in refs if hr in l_tail]
    even_l = [l_tail[ht] for ht in tgts if ht in l_tail]
    odd_r = [r_reb[hr] for hr in refs if hr in r_reb]
    odd_rp = [rho_post[hr] for hr in refs if hr in rho_post]
    even_rp = [rho_post[ht] for ht in tgts if ht in rho_post]
    odd_tbcr_p = [tbcr_post_map[hr] for hr in refs if hr in tbcr_post_map]
    even_tbcr_p = [tbcr_post_map[ht] for ht in tgts if ht in tbcr_post_map]

    return {
        "delta_L_tail": float(np.mean(dl_vals)) if dl_vals else 0.0,
        "delta_r_reb": float(np.mean(dr_vals)) if dr_vals else 0.0,
        "delta_slide_drop": float(np.mean(ds_vals)) if ds_vals else 0.0,
        "L_tail_odd": float(np.mean(odd_l)) if odd_l else -35.0,
        "L_tail_even": float(np.mean(even_l)) if even_l else -35.0,
        "r_reb_odd": float(np.mean(odd_r)) if odd_r else 0.0,
        "rho_post_odd": float(np.mean(odd_rp)) if odd_rp else 0.0,
        "rho_post_even": float(np.mean(even_rp)) if even_rp else 0.0,
        "seo_post": (float(np.mean(even_rp)) / (float(np.mean(odd_rp)) + 1e-4)) if (odd_rp and even_rp) else 0.0,
        "tbcr_post_odd_mean": float(np.mean(odd_tbcr_p)) if odd_tbcr_p else 0.0,
        "tbcr_post_even_mean": float(np.mean(even_tbcr_p)) if even_tbcr_p else 0.0,
    }


# =============================================================================
# CASA MECHANISM #2: DIMENSIONLESS LINEAR-IN-EPSILON AM-FM DISPERSION RIDGE
# =============================================================================
def _am_fm_cross_spectrum_from_frames(frames: np.ndarray, fh: float) -> Tuple[np.ndarray, float]:
    """Exact carrier-centered dimensionless `chi_h(f_mod) = Re(E_h F_h*) / max(f_mod, 0.20)` and slope `alpha_h` (`nepers/s`).
    Performs 1-step exact mean-IF carrier centering so a symmetric Hann demodulator induces ZERO linear FM->AM slope leakage!
    """
    n_frames = frames.shape[0]
    if n_frames < 16:
        return np.zeros(N_MOD_FFT // 2 + 1, dtype=np.float64), 0.0
    fc = fh
    for step in range(2):
        carrier = HANN_4096 * np.exp(-2j * np.pi * fc * HANN_4096_T)
        z = frames @ carrier  # (n_frames,) complex baseband!
        amp = np.abs(z)
        amp_max = float(np.max(amp))
        if amp_max <= 1e-18:
            return np.zeros(N_MOD_FFT // 2 + 1, dtype=np.float64), 0.0
        derot = np.exp(-2j * np.pi * fc * (HOP_MOD / float(SR)))
        df_inst = (F_E / (2.0 * np.pi)) * np.angle(z[1:] * np.conj(z[:-1]) * derot)
        mean_df = float(np.mean(df_inst))
        if step == 0 and 0.02 < abs(mean_df) < 10.0:
            fc = fc + mean_df
        else:
            break

    # Natural-log amplitude envelope + exact linear slope detrend (`nepers/s`)
    e_raw = np.log(np.maximum(amp, 1e-3 * amp_max))
    t_f = np.arange(n_frames, dtype=np.float64) / F_E
    t_c = t_f - float(np.mean(t_f))
    denom_t = float(np.dot(t_c, t_c)) + 1e-30
    alpha_h = float(np.dot(t_c, e_raw - float(np.mean(e_raw))) / denom_t)
    e_det = e_raw - (float(np.mean(e_raw)) + alpha_h * t_c)
    e_mid = 0.5 * (e_det[:-1] + e_det[1:])

    df_det = df_inst - mean_df
    w_mod = np.hanning(len(e_mid)).astype(np.float64)
    sc_mod = 2.0 / max(float(np.sum(w_mod)), 1e-30)
    E_f = rfft(e_mid * w_mod, n=N_MOD_FFT, workers=1) * sc_mod
    F_f = rfft(df_det * w_mod, n=N_MOD_FFT, workers=1) * sc_mod
    freqs_mod = np.arange(len(E_f), dtype=np.float64) * DF_MOD
    chi = (E_f.real * F_f.real + E_f.imag * F_f.imag) / np.maximum(freqs_mod, 0.20)
    return chi, alpha_h


# Precompute vectorized 280-point dispersion ridge parameter pairs `(df, dbeta)`
_RIDGE_DF, _RIDGE_DB = np.meshgrid(DF_GRID, DBETA_GRID, indexing="ij")
_RIDGE_DF_1D = _RIDGE_DF.reshape(-1)   # (280,)
_RIDGE_DB_1D = _RIDGE_DB.reshape(-1)   # (280,)


def compute_am_fm_ridge_features(views: Dict[str, Any], k: int, r: int = 2, trim_start_ms: float = 35.0) -> Dict[str, float]:
    """Compute coherent harmonic-order AM-FM dispersion ridge excess (`R_even - R_odd`, unsigned & sign-coherent),
    within-sustain decay slope parity `Delta alpha_sus`, and constant-rate LFO control on BOTH Mid and Side!
    """
    seg_sus = views["seg_sus"]  # starts at 35 ms
    off = max(0, int(round((trim_start_ms - 35.0) * SR / 1000.0)))
    sub = seg_sus[off:]
    M_sig = (sub[:, 0] + sub[:, 1]) * (1.0 / math.sqrt(2.0))
    S_sig = (sub[:, 1] - sub[:, 0]) * (1.0 / math.sqrt(2.0))

    PM = views["pm_sus_bh"]
    PS = views["ps_sus_bh"]
    s_active = float(np.sum(S_sig * S_sig)) > 1e-10 * max(float(np.sum(M_sig * M_sig)), 1e-30)

    f0 = midi_to_hz(k)
    max_h = 12
    f_peaks_m: Dict[int, float] = {}
    tonal_m: Set[int] = set()
    tonal_s: Set[int] = set()
    for h in range(1, max_h + 1):
        fh = h * f0
        if fh > 4600.0:
            break
        _, _, tm_db, fp = _peak_and_bg(PM, fh, DF_SUS, hw_cap_semi=0.38)
        if tm_db >= 15.0:
            tonal_m.add(h)
            # Power-weighted centroid within +-10 Hz around nominal fh (locks on true FM carrier, not a Bessel sideband!)
            c_lo = max(1, int(math.floor((fh - 10.0) / DF_SUS)))
            c_hi = min(len(PM) - 1, int(math.ceil((fh + 10.0) / DF_SUS)))
            p_sub = PM[c_lo : c_hi + 1]
            p_sum = float(np.sum(p_sub))
            f_peaks_m[h] = float(np.dot(np.arange(c_lo, c_hi + 1) * DF_SUS, p_sub) / p_sum) if p_sum > 0 else fp
        if s_active:
            _, _, ts_db, fp_s = _peak_and_bg(PS, fh, DF_SUS, hw_cap_semi=0.38)
            if ts_db >= 15.0:
                tonal_s.add(h)
                if h not in f_peaks_m:
                    c_lo = max(1, int(math.floor((fh - 10.0) / DF_SUS)))
                    c_hi = min(len(PS) - 1, int(math.ceil((fh + 10.0) / DF_SUS)))
                    p_sub = PS[c_lo : c_hi + 1]
                    p_sum = float(np.sum(p_sub))
                    f_peaks_m[h] = float(np.dot(np.arange(c_lo, c_hi + 1) * DF_SUS, p_sub) / p_sum) if p_sum > 0 else fp_s

    def _channel_ridge(sig_1d: np.ndarray, tset: Set[int]) -> Dict[str, float]:
        n_frames = (len(sig_1d) - N_MOD_WIN) // HOP_MOD + 1
        if n_frames < 16 or not tset:
            return {"ridge_abs": 0.0, "ridge_sgn": 0.0, "const_lfo_diff": 0.0, "delta_alpha": 0.0, "best_df": 0.0, "best_dbeta": 0.0}
        # Stride-trick zero-copy frame view `(n_frames, 4096)` built ONCE per channel!
        stride = sig_1d.strides[0]
        frames = np.lib.stride_tricks.as_strided(sig_1d, shape=(n_frames, N_MOD_WIN), strides=(HOP_MOD * stride, stride))
        chi_map: Dict[int, np.ndarray] = {}
        alpha_map: Dict[int, float] = {}
        for h in sorted(tset):
            chi_map[h], alpha_map[h] = _am_fm_cross_spectrum_from_frames(frames, f_peaks_m[h])

        if r == 2:
            evens = [(m, 2 * m) for m in range(1, 7) if (2 * m) in chi_map]
            odds = [(m, 2 * m - 1) for m in range(1, 7) if (2 * m - 1) in chi_map]
        else:
            evens = [(m, 4 * m) for m in range(1, 4) if (4 * m) in chi_map]
            odds = [(m, 4 * m - 2) for m in range(1, 4) if (4 * m - 2) in chi_map]

        if not evens or not odds:
            return {"ridge_abs": 0.0, "ridge_sgn": 0.0, "const_lfo_diff": 0.0, "delta_alpha": 0.0, "best_df": 0.0, "best_dbeta": 0.0}

        # Within-sustain slope parity `Delta alpha_sus` (symmetric bracketing!)
        d_alpha = []
        odd_hs = sorted([h for _, h in odds])
        for _, he in evens:
            lo_r = [ho for ho in odd_hs if ho < he]
            hi_r = [ho for ho in odd_hs if ho > he]
            if lo_r and hi_r:
                d_alpha.append(alpha_map[he] - 0.5 * (alpha_map[lo_r[-1]] + alpha_map[hi_r[0]]))
            elif lo_r:
                d_alpha.append(alpha_map[he] - alpha_map[lo_r[-1]])

        # Fully vectorized 280-point SYMMETRICALLY-BRACKETED dispersion ridge (`even 2m` vs `0.5*(odd 2m-1 + odd 2m+1)`)!
        # Eliminates harmonic-order slope bias (`mean(even) == mean(bracketed odd)` identically)!
        n_bins = N_MOD_FFT // 2 + 1
        eps_abs = {h: np.sqrt(np.abs(c)) for h, c in chi_map.items()}
        eps_sgn = {h: np.sign(c) * np.sqrt(np.abs(c)) for h, c in chi_map.items()}

        n_g = len(_RIDGE_DF_1D)
        ev_sa = np.zeros(n_g, dtype=np.float64)
        ev_ss = np.zeros(n_g, dtype=np.float64)
        od_sa = np.zeros(n_g, dtype=np.float64)
        od_ss = np.zeros(n_g, dtype=np.float64)
        cnt_br = np.zeros(n_g, dtype=np.int32)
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
            ev_sa[ok] += eps_abs[he][bins]
            ev_ss[ok] += eps_sgn[he][bins]
            if lo_r and hi_r:
                od_sa[ok] += 0.5 * (eps_abs[lo_r[-1]][bins] + eps_abs[hi_r[0]][bins])
                od_ss[ok] += 0.5 * (eps_sgn[lo_r[-1]][bins] + eps_sgn[hi_r[0]][bins])
            elif lo_r:
                od_sa[ok] += eps_abs[lo_r[-1]][bins]
                od_ss[ok] += eps_sgn[lo_r[-1]][bins]
            else:
                od_sa[ok] += eps_abs[hi_r[0]][bins]
                od_ss[ok] += eps_sgn[hi_r[0]][bins]
            cnt_br[ok] += 1

        valid = cnt_br >= 2
        if np.any(valid):
            da = np.where(valid, (ev_sa - od_sa) / np.maximum(cnt_br, 1), -1e9)
            ds = np.where(valid, (np.abs(ev_ss) - np.abs(od_ss)) / np.maximum(cnt_br, 1), -1e9)
            i_best = int(np.argmax(da))
            best_abs = float(da[i_best])
            best_df = float(_RIDGE_DF_1D[i_best])
            best_db = float(_RIDGE_DB_1D[i_best])
            best_sgn = float(np.max(ds))
        else:
            best_abs, best_sgn, best_df, best_db = 0.0, 0.0, 0.0, 0.0

        # Constant-rate LFO control `f_mod(h) = f_LFO` independent of `m` (`0.40..12.0 Hz`)
        b_lo = int(math.ceil(0.40 / DF_MOD))
        b_hi = min(n_bins - 1, int(math.floor(12.0 / DF_MOD)))
        ev_mean = np.mean(np.stack([eps_abs[he][b_lo : b_hi + 1] for _, he in evens], axis=0), axis=0)
        od_mean = np.mean(np.stack([eps_abs[ho][b_lo : b_hi + 1] for _, ho in odds], axis=0), axis=0)
        const_lfo_diff = float(np.max(ev_mean - od_mean))

        return {
            "ridge_abs": best_abs,
            "ridge_sgn": best_sgn,
            "const_lfo_diff": const_lfo_diff,
            "delta_alpha": float(np.mean(d_alpha)) if d_alpha else 0.0,
            "best_df": best_df,
            "best_dbeta": best_db,
        }

    m_res = _channel_ridge(M_sig, tonal_m)
    s_res = _channel_ridge(S_sig, tonal_s) if s_active else {"ridge_abs": 0.0, "ridge_sgn": 0.0, "const_lfo_diff": 0.0, "delta_alpha": 0.0, "best_df": 0.0, "best_dbeta": 0.0}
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
# ANTI-F-011 FULL-HARMONIC STIFF-STRING MASK & BOUNDED-DENOMINATOR GLOBAL GLRT
# =============================================================================
def build_full_harmonic_masks(views_by_idx: Dict[int, Dict[str, Any]], by_lbl: Dict[Tuple[int, ...], List[int]]) -> Tuple[Dict[int, List[Tuple[float, float]]], Dict[int, np.ndarray], Dict[int, Set[int]]]:
    """Build stiff-string + empirical enrollment `m_full(k1)` up to `4800 Hz` (`acoustician #56` + `mathematician #58`):
      1. Fit `B_k1` from enrollment peaks `h=1..12` across `k1`'s single-tag rows.
      2. Extend harmonics `h = 1..floor(4800 / f0)` centered at `h*f0*sqrt(1 + B*h^2)` with bounded `hw <= 0.35*f0`.
      3. Union with all R1 band centers where `k1` enrollment carries tonal `TBCR >= 12 dB` energy.
      4. Derive `collision_upper[k1]` = all `k2 > k1` whose `f0(k2)` lands inside `m_full(k1)` (blocks ALL `+18/+23/+40/+42`!).
    """
    intervals_k: Dict[int, List[Tuple[float, float]]] = {}
    band_mask_k: Dict[int, np.ndarray] = {}
    collision_upper: Dict[int, Set[int]] = {}

    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        # Aggregate max Mid fine spectrum over pitch k's 10 single-tag enrollment rows
        pm_max = np.zeros(len(views_by_idx[by_lbl[(k,)][0]]["pm_sus_bh"]), dtype=np.float64)
        for idx in by_lbl[(k,)]:
            pm_max = np.maximum(pm_max, views_by_idx[idx]["pm_sus_bh"])

        # Fit stiffness B from clean harmonics h=2..10
        bs = []
        _, _, tb1, fp1 = _peak_and_bg(pm_max, f0, DF_SUS, hw_cap_semi=0.38)
        f1_ref = fp1 if tb1 >= 20.0 else f0
        for h in range(2, 11):
            fh = h * f1_ref
            if fh > 4600.0:
                break
            _, _, tb, fp = _peak_and_bg(pm_max, fh, DF_SUS, hw_cap_semi=0.38, max_cents=45.0)
            if tb >= 20.0:
                ratio = (fp / (h * f1_ref)) ** 2 - 1.0
                if ratio > 0.0:
                    bs.append(ratio / float(h * h))
        B_hat = float(np.clip(np.median(bs) if bs else 0.0, 0.0, 5e-4))

        ivs: List[Tuple[float, float]] = []
        h = 1
        while True:
            fh = h * f1_ref * math.sqrt(1.0 + B_hat * h * h)
            if fh > 4800.0:
                break
            hw = min(max(3.5, 0.008 * fh), 0.35 * f0)
            ivs.append((fh - hw, fh + hw))
            h += 1

        # Map intervals onto 286-band R1 mask + union genuinely tonal empirical bands (`TBCR >= 18 dB`)
        bmask = np.zeros(2 * N_R1_BANDS, dtype=bool)
        for j, fc in enumerate(R1_CENTERS):
            if any(lo <= fc <= hi for lo, hi in ivs):
                bmask[j] = True
            else:
                _, _, tb_c, _ = _peak_and_bg(pm_max, fc, DF_SUS, hw_cap_semi=0.35, max_cents=20.0)
                if tb_c >= 18.0:
                    bmask[j] = True
                    ivs.append((fc - 3.5, fc + 3.5))

        # Fundamental-disjointness set: any k2 > k1 whose f0(k2) lands in m_full(k1)
        colls: Set[int] = set()
        for k2 in ALL_PITCHES:
            if k2 <= k:
                continue
            f2 = midi_to_hz(k2)
            if any(lo <= f2 <= hi for lo, hi in ivs):
                colls.add(k2)
        intervals_k[k] = ivs
        band_mask_k[k] = bmask
        collision_upper[k] = colls

    return intervals_k, band_mask_k, collision_upper


def _unmasked_comb_tbcr(views: Dict[str, Any], k2: int, ivs_k1: List[Tuple[float, float]], max_h: int = 9) -> Tuple[float, float, int]:
    """Compute `(mean_unmasked_tbcr, h1_narrow_tbcr, n_unmasked)` strictly on `k2` harmonics OUTSIDE `m_full(k1)`!"""
    PM_bh = views["pm_sus_bh"]
    PM_hn = views["pm_sus_hn"]
    PM_lg = views["pm_long_bh"]

    f2 = midi_to_hz(k2)
    _, _, h1_hn, _ = _peak_and_bg(PM_hn, f2, DF_SUS, hw_cap_semi=0.38)
    _, _, h1_lg, _ = _peak_and_bg(PM_lg, f2, DF_LONG, hw_cap_semi=0.38)
    h1_best = max(h1_hn, h1_lg)

    vals = []
    for h in range(1, max_h + 1):
        fh = h * f2
        if fh > 4600.0:
            break
        if any(lo <= fh <= hi for lo, hi in ivs_k1):
            continue
        if h == 1:
            vals.append(h1_best)
        else:
            _, _, db, _ = _peak_and_bg(PM_bh, fh, DF_SUS, hw_cap_semi=0.38)
            vals.append(db)
    return (float(np.mean(vals)) if vals else -100.0), float(h1_best), len(vals)


def _beta_loss_raw_sum(V_t: np.ndarray, V_hat: np.ndarray) -> float:
    sv = np.sqrt(V_t)
    sh = np.sqrt(V_hat)
    return float(np.sum(2.0 * ((sv - sh) ** 2) / sh))


def _fit_beta05_mm(V_t: np.ndarray, W_cols: np.ndarray, floor: float, w_init: np.ndarray | None = None, max_iter: int = 120, tol: float = 1e-6) -> Tuple[float, np.ndarray]:
    """Minimize raw unnormalized beta=0.5 sum (monotone MM), returning `(raw_sum, w)`."""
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
    """Anti-`F-011` observer (`mathematician #58`):
      Returns `(delta_global_fwd, delta_breg_fwd, delta_global_bwd)` —
      * `delta_global_fwd`: true warm-started joint `H_1(k1) -> H_2(k1, k2)` improvement normalized by GLOBAL `Z_global`!
      * `delta_breg_fwd`: unmasked-focus `m2 & ~m1` improvement normalized by bounded denominator `Z_local + 0.15*Z_global` (max 6.7x gain, zero 140x blowup!).
      * `delta_global_bwd`: symmetric backward pruning `L(H_1(k2)) - L(H_2(k1, k2))` normalized by `Z_global`!
    """
    V_t = t_vec + fl
    z_glob = max(float(np.sum(np.sqrt(V_t))), 1e-30)

    # Fit H_1(k1) globally
    l1_raw, w1 = _fit_beta05_mm(V_t, W1, fl, max_iter=100, tol=1e-6)
    # Fit joint H_2(k1, k2) warm-started from [w1, eps] -> provably monotone >= 0!
    W12 = np.concatenate([W1, W2], axis=1)
    w_init = np.concatenate([w1, np.full(W2.shape[1], max(float(np.mean(w1)) * 1e-6, 1e-15))])
    l12_raw, w12 = _fit_beta05_mm(V_t, W12, fl, w_init=w_init, max_iter=120, tol=1e-6)
    l12_raw = min(l1_raw, l12_raw)
    delta_global_fwd = max(0.0, (l1_raw - l12_raw) / z_glob)

    # Unmasked focus `m2 & ~m1` with bounded denominator `Z_loc + lam0 * Z_glob`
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

    # Symmetric backward check: does k1 also genuinely improve over H_1(k2)?
    l2_raw, _ = _fit_beta05_mm(V_t, W2, fl, max_iter=100, tol=1e-6)
    delta_global_bwd = max(0.0, (l2_raw - l12_raw) / z_glob)
    return delta_global_fwd, delta_breg_fwd, delta_global_bwd


# =============================================================================
# SYNTHETIC UNIT VERIFICATION (`--selftest`)
# =============================================================================
def run_selftest() -> Dict[str, Any]:
    """Verify: (1) pure AM tremolo -> chi==0; (2) pure FM chorus LFO -> chi==0;
    (3) -30 dB octave doublet (`eps=0.0316`, `df=1.1 Hz`) recovers linear-in-eps ridge peak;
    (4) static 2,401-tap-like LTI gain tilt cancels identically (`0.000 dB`) in `Delta L_tail` and `Delta r_reb`!
    """
    t = np.arange(84000, dtype=np.float64) / float(SR)
    f0 = midi_to_hz(42)

    # 1. Pure AM tremolo (5 Hz AM, zero FM)
    am_sig = sum((10000.0 / h) * (1.0 + 0.15 * np.sin(2.0 * np.pi * 5.0 * t)) * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    w_am = np.stack([am_sig, am_sig], axis=-1)
    r_am = compute_am_fm_ridge_features(extract_full_duration_views(w_am), 42, r=2)

    # 2. Pure FM chorus LFO (5 Hz FM, zero AM)
    fm_sig = sum((10000.0 / h) * np.sin(2.0 * np.pi * h * f0 * t + 0.15 * h * np.sin(2.0 * np.pi * 5.0 * t)) for h in range(1, 13))
    w_fm = np.stack([fm_sig, fm_sig], axis=-1)
    r_fm = compute_am_fm_ridge_features(extract_full_duration_views(w_fm), 42, r=2)

    # 3. Soft -30 dB (`eps = 0.0316`) octave doublet (`df = 1.1 Hz`)
    s_lo = sum((10000.0 / h) * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    s_hi = sum((10000.0 * 0.0316 / (2 * m)) * np.sin(2.0 * np.pi * m * (2.0 * f0 + 1.1) * t + 0.3 * m) for m in range(1, 7))
    w_beat = np.stack([s_lo + s_hi, s_lo + s_hi], axis=-1)
    r_beat = compute_am_fm_ridge_features(extract_full_duration_views(w_beat), 42, r=2)

    # 4. Synthetic MK80+Clav post-750 ms tail release & stereo rebound (dry vs +12 dB spectral tilt EQ!)
    env_mk = np.exp(-0.5 * t)
    env_cl = np.where(t < 0.75, np.exp(-1.2 * t), np.exp(-1.2 * 0.75) * np.exp(-60.0 * (t - 0.75)))
    mk_l = sum((8000.0 / h) * env_mk * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    mk_r = sum((8000.0 / h) * env_mk * np.sin(2.0 * np.pi * h * f0 * t + 0.8) for h in range(1, 13))
    cl_m = sum((4000.0 / m) * env_cl * np.sin(2.0 * np.pi * (2 * m) * f0 * t + 0.2) for m in range(1, 7))
    # Also simulate +12 dB spectral tilt per harmonic (`eq_g(h) = 1 + 0.3*h`)
    mk_l_eq = sum((8000.0 * (1 + 0.3 * h) / h) * env_mk * np.sin(2.0 * np.pi * h * f0 * t) for h in range(1, 13))
    mk_r_eq = sum((8000.0 * (1 + 0.3 * h) / h) * env_mk * np.sin(2.0 * np.pi * h * f0 * t + 0.8) for h in range(1, 13))
    cl_m_eq = sum((4000.0 * (1 + 0.3 * 2 * m) / m) * env_cl * np.sin(2.0 * np.pi * (2 * m) * f0 * t + 0.2) for m in range(1, 7))
    t_dry = compute_tail_rebound_features(extract_full_duration_views(np.stack([mk_l + cl_m, mk_r + cl_m], -1)), 42, r=2)
    t_eq = compute_tail_rebound_features(extract_full_duration_views(np.stack([mk_l_eq + cl_m_eq, mk_r_eq + cl_m_eq], -1)), 42, r=2)

    assert abs(r_am["M_ridge_abs"]) < 1e-3 and abs(r_fm["M_ridge_abs"]) < 3e-3, f"AM/FM null failed: {r_am}, {r_fm}"
    assert r_fm["M_ridge_abs"] < r_fm["M_const_lfo"], f"FM const-LFO contrast failed: {r_fm}"
    assert r_beat["M_ridge_abs"] > 0.020 and r_beat["M_ridge_abs"] > r_beat["M_const_lfo"] and 0.70 <= r_beat["M_best_df"] <= 1.40, f"-30 dB ridge failed: {r_beat}"
    assert t_dry["delta_L_tail"] < -3.0 and t_dry["delta_r_reb"] > 0.03 and abs(t_dry["r_reb_odd"]) < 1e-3, f"Tail/reb failed: {t_dry}"
    assert abs(t_dry["delta_L_tail"] - t_eq["delta_L_tail"]) < 0.05 and abs(t_dry["delta_r_reb"] - t_eq["delta_r_reb"]) < 1e-3, f"EQ tilt failed: {t_dry} vs {t_eq}"
    return {
        "status": "SELFTEST_PASS",
        "pure_am_ridge": round(r_am["M_ridge_abs"], 6),
        "pure_fm_ridge": round(r_fm["M_ridge_abs"], 6),
        "minus30db_beat_ridge": round(r_beat["M_ridge_abs"], 5),
        "minus30db_beat_best_df": round(r_beat["M_best_df"], 3),
        "mk80_clav_delta_L_tail_db": round(t_dry["delta_L_tail"], 3),
        "mk80_clav_delta_r_reb": round(t_dry["delta_r_reb"], 4),
        "mk80_clav_r_reb_odd": round(t_dry["r_reb_odd"], 6),
        "eq_tilt_delta_L_drift_db": round(abs(t_dry["delta_L_tail"] - t_eq["delta_L_tail"]), 5),
        "eq_tilt_delta_r_reb_drift": round(abs(t_dry["delta_r_reb"] - t_eq["delta_r_reb"]), 6),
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
            fulls_e2_f2[idx] = np.ascontiguousarray(full, dtype=np.float64)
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

    # Extract full-duration views for all 667 public enrollment rows
    views: Dict[int, Dict[str, Any]] = {}
    rms_enr: Dict[int, float] = {}
    sf_enr: Dict[int, float] = {}
    for i in range(667):
        rms_enr[i], sf_enr[i] = _rms_and_side_frac(segs[i])
        views[i] = extract_full_duration_views(segs[i])

    # Waveform-linearity constituent decomposition across all 49 pitches
    bases_k: Dict[int, List[int]] = {}
    cmap_k: Dict[int, Dict[int, Set[int]]] = {}
    for k in ALL_PITCHES:
        bases_k[k], cmap_k[k] = w1._identify_constituents(by_lbl[(k,)], lambda i: segs[i])
        assert len(bases_k[k]) == 4

    def _keep_disj(k: int, forb: Set[int]) -> List[int]:
        return [p for p in range(10) if not (cmap_k[k][p] & forb)]

    def _is_realistic(k: int, pos: int) -> bool:
        cset = cmap_k[k][pos]
        if len(cset) == 1:
            return True
        bl = sorted(cset)
        return (sf_enr[by_lbl[(k,)][bl[0]]] >= 1e-10) != (sf_enr[by_lbl[(k,)][bl[1]]] >= 1e-10)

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

    # Build W_r1 full (10296, 10) & temporal mean (3432, 10) + anti-F-011 full-harmonic masks
    W_r1 = {k: np.stack([views[i]["r1_bands"].reshape(-1) for i in by_lbl[(k,)]], axis=1) for k in ALL_PITCHES}
    W_r1_m = {k: np.stack([np.mean(views[i]["r1_bands"], axis=1).reshape(-1) for i in by_lbl[(k,)]], axis=1) for k in ALL_PITCHES}
    ivs_full, bmask_full, coll_upper = build_full_harmonic_masks(views, by_lbl)
    shape_r1 = (6, 3, 2 * N_R1_BANDS)

    # -------------------------------------------------------------------------
    # PART A: FULL 49-KEY STEP-1 ACCURACY ACROSS ALL 392 REALISTIC SINGLES + 98 SUMS + EMPTY H_0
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
            keep_k = _keep_disj(k, cmap_k[k][pos]) if is_r else list(range(10))
            fl = max(float(np.mean(views[idx]["r1_bands"][2])) * 1e-4, 1e-12)
            tv_m = np.mean(views[idx]["r1_bands"], axis=1).reshape(-1) + fl
            z_m = max(float(np.sum(np.sqrt(tv_m))), 1e-30)
            # Precompute narrow-lobe TBCR across 49 keys
            tb_o, tb_h1 = {}, {}
            for cand in ALL_PITCHES:
                to, h1_hn, h1_lg = _dual_fine_tbcr_for_pitch(views[idx], cand)
                tb_o[cand], tb_h1[cand] = to, max(h1_hn, h1_lg)
            # Fast screen on 3-frame mean (top-8 + +-12, +-19 + true k) -> exact 3-frame refine
            scr = {}
            for cand in ALL_PITCHES:
                Wm = W_r1_m[cand][:, keep_k] if (cand == k and is_r) else W_r1_m[cand]
                lr, _ = _fit_beta05_mm(tv_m, Wm, fl, max_iter=35, tol=1e-4)
                pen = max(0.0, tbcr_odd_th - tb_o[cand]) + max(0.0, tbcr_h1_th - tb_h1[cand])
                scr[cand] = lr / z_m + pen
            top8 = sorted(ALL_PITCHES, key=lambda c: scr[c])[:8]
            cands = set(top8) | {k}
            for c0 in list(top8)[:4]:
                for off in (-19, -12, 12, 19):
                    if MIDI_LO <= c0 + off <= MIDI_HI:
                        cands.add(c0 + off)
            tv_f = views[idx]["r1_bands"].reshape(-1) + fl
            z_f = max(float(np.sum(np.sqrt(tv_f))), 1e-30)
            exact_s = {}
            for cand in cands:
                Wf = W_r1[cand][:, keep_k] if (cand == k and is_r) else W_r1[cand]
                lr, _ = _fit_beta05_mm(tv_f, Wf, fl, max_iter=100, tol=1e-6)
                pen = max(0.0, tbcr_odd_th - tb_o[cand]) + max(0.0, tbcr_h1_th - tb_h1[cand])
                exact_s[cand] = lr / z_f + pen
            win_k = min(exact_s, key=lambda c: exact_s[c])
            if is_r:
                step1_real_tot += 1
                if win_k == k:
                    step1_real_hit += 1
                else:
                    step1_real_misses.append({"k": k, "pos": pos, "stratum": _row_stratum(k, pos), "win": win_k, "diff": round(exact_s[win_k] - exact_s[k], 4)})
            else:
                step1_same_tot += 1
                if win_k == k:
                    step1_same_hit += 1

    # Check empty row H_0
    empty_rms = rms_enr[666]
    empty_max_tbcr = max(min(_dual_fine_tbcr_for_pitch(views[666], c)[0], max(_dual_fine_tbcr_for_pitch(views[666], c)[1:])) for c in ALL_PITCHES)

    # -------------------------------------------------------------------------
    # PART B: EXHAUSTIVE 490 x 48 ANTI-F-011 ALL-NON-TARGET-KEY STEP-2A AUDIT
    # -------------------------------------------------------------------------
    # Stratified max negatives across ALL 48 non-target keys for ALL 392 realistic singles (plus 98 sums!)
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

    # Track unmasked TBCR survivors and their (delta_global_fwd, delta_breg_fwd, delta_global_bwd) across ALL 490 x 48!
    def _empty_bkt():
        return {b: {"n_tested": 0, "n_tbcr_surv": 0, "max_dg": 0.0, "max_dbreg": 0.0, "max_sym_dg": 0.0, "top_hits": []}
                for b in ("adj_1_2", "mid_disjoint_3_17", "upper_overtone", "high_non_overtone_ge18", "lower_ge12")}

    neg_by_bucket = _empty_bkt()       # 392 x 48 realistic singles & cross-instrument linked stacks
    neg_same_by_bucket = _empty_bkt()  # 98 x 48 same-instrument sums (completing full 490 x 48 table!)
    neg_all_real_sym_dg = []
    neg_all_real_dbreg = []
    neg_all_same_sym_dg = []
    neg_all_same_dbreg = []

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
                # Fundamental-disjointness gate: skip k2 if f0(k2) lands inside m_full(k1)!
                if k2 in coll_upper[k1]:
                    continue
                tb_u, h1_u, n_u = _unmasked_comb_tbcr(views[idx], k2, ivs_full[k1])
                # Require BOTH narrow-lobe h1 >= tbcr_h1_th AND >=2 unmasked harmonics with mean >= tbcr_odd_th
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
            tbl[bkt]["top_hits"] = sorted(tbl[bkt]["top_hits"], key=lambda x: x["dbreg"], reverse=True)[:5]

    # Measure positive disjoint-pair recall (constituent-disjoint across ALL 7 non-octave pairs!)
    max_neg_dbreg = max([0.0] + neg_all_real_dbreg)
    max_neg_sym_dg = max([0.0] + neg_all_real_sym_dg)
    pos_disj_summary = {}
    for k_lo, k_hi in disjoint_pairs:
        for k1, k2 in ((k_lo, k_hi), (k_hi, k_lo)):
            tb_pass, above_neg_dbreg, above_neg_sym, beats_39_or_42_73 = 0, 0, 0, 0
            vals_db, vals_sg = [], []
            for idx in by_lbl[(k_lo, k_hi)]:
                b_lo, b_hi = w1._match_pair_bases(segs[idx], by_lbl[(k_lo,)], bases_k[k_lo], by_lbl[(k_hi,)], bases_k[k_hi], lambda i: segs[i])
                b1, b2 = (b_lo, b_hi) if k1 == k_lo else (b_hi, b_lo)
                c1, c2 = _keep_disj(k1, {b1}), _keep_disj(k2, {b2})
                tb_u, h1_u, n_u = _unmasked_comb_tbcr(views[idx], k2, ivs_full[k1])
                if k2 in coll_upper[k1] or n_u < 2 or h1_u < tbcr_h1_th or tb_u < tbcr_odd_th:
                    vals_db.append(0.0)
                    vals_sg.append(0.0)
                    continue
                tb_pass += 1
                fl = max(float(np.mean(views[idx]["r1_bands"][2])) * 1e-4, 1e-12)
                tv = views[idx]["r1_bands"].reshape(-1)
                dg_f, db_f, dg_b = bounded_global_h2_delta(tv, fl, W_r1[k1][:, c1], W_r1[k2][:, c2], bmask_full[k1], bmask_full[k2], shape_r1)
                vals_db.append(db_f)
                vals_sg.append(min(dg_f, dg_b))
                if db_f > max_neg_dbreg:
                    above_neg_dbreg += 1
                if min(dg_f, dg_b) > max_neg_sym_dg:
                    above_neg_sym += 1
                # Specific rival checks: on (40,53) beat 39; on (54,55) beat 42 & 73
                rivals = [39] if (k_lo, k_hi) == (40, 53) else ([42, 73] if (k_lo, k_hi) == (54, 55) else [])
                rival_max = 0.0
                for rv in rivals:
                    if rv != k1 and rv not in coll_upper[k1]:
                        tbr, h1r, nr = _unmasked_comb_tbcr(views[idx], rv, ivs_full[k1])
                        if nr >= 2 and h1r >= tbcr_h1_th and tbr >= tbcr_odd_th:
                            _, dbr, _ = bounded_global_h2_delta(tv, fl, W_r1[k1][:, c1], W_r1[rv], bmask_full[k1], bmask_full[rv], shape_r1)
                            rival_max = max(rival_max, dbr)
                if db_f > rival_max:
                    beats_39_or_42_73 += 1
            pos_disj_summary[f"{k2}_over_{k1}"] = {
                "tbcr_pass": f"{tb_pass}/16",
                "above_all_392x48_neg_dbreg": f"{above_neg_dbreg}/16",
                "above_all_392x48_neg_sym_dg": f"{above_neg_sym}/16",
                "beats_key_rivals": f"{beats_39_or_42_73}/16",
                "dbreg_min_med_max": [round(min(vals_db), 4), round(float(np.median(vals_db)), 4), round(max(vals_db), 4)],
            }

    # -------------------------------------------------------------------------
    # PART C: FULL-DURATION CASA MECHANISMS (#1 TAIL-REBOUND + #2 AM-FM RIDGE)
    # -------------------------------------------------------------------------
    # Extract CASA features for ALL 490 single-tag rows (r=2 & r=4) + ALL 4 octave pairs + 40_64
    sing_tail: Dict[Tuple[int, int, int], Dict[str, float]] = {}  # (k, r, pos)
    sing_ridge_35: Dict[Tuple[int, int, int], Dict[str, float]] = {}
    sing_ridge_60: Dict[Tuple[int, int, int], Dict[str, float]] = {}
    for k in ALL_PITCHES:
        for semi, r in ((12, 2), (24, 4)):
            if k + semi > MIDI_HI:
                continue
            for pos, idx in enumerate(by_lbl[(k,)]):
                sing_tail[(k, r, pos)] = compute_tail_rebound_features(views[idx], k, r=r, witness_only=False)
                sing_ridge_35[(k, r, pos)] = compute_am_fm_ridge_features(views[idx], k, r=r, trim_start_ms=35.0)
                if k in (36, 40, 42, 52) and r == 2:
                    sing_ridge_60[(k, r, pos)] = compute_am_fm_ridge_features(views[idx], k, r=r, trim_start_ms=60.0)

    # Stratify ALL 4 public octave pairs into (Clav+Clav, Clav+MK80, MK80+Clav, MK80+MK80) and compare vs ALL 3 negative strata!
    casa_octave_report = {}
    strata_keys = ("Clav+Clav", "Clav+MK80", "MK80+Clav", "MK80+MK80")
    agg_sep = {st: {m: [0, 0] for m in ("M_ridge_abs", "M_ridge_sgn", "S_ridge_abs", "S_ridge_sgn", "delta_L_tail_neg", "delta_L_tail_pos", "delta_r_reb_vetoed", "delta_slide_neg", "M_delta_alpha")} for st in strata_keys}

    for k_lo, k_hi in octave_pairs:
        neg_mono_r35 = [sing_ridge_35[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) == "base_mono"]
        neg_mono_r60 = [sing_ridge_60[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) == "base_mono"]
        neg_st_r35 = [sing_ridge_35[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) in ("base_stereo", "cross_linked")]
        neg_st_tail = [sing_tail[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) in ("base_stereo", "cross_linked")]
        neg_all8_tail = [sing_tail[(k_lo, 2, p)] for p in range(10) if _is_realistic(k_lo, p)]
        neg_linked_tail = [sing_tail[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) == "cross_linked"]
        neg_mk_tail = [sing_tail[(k_lo, 2, p)] for p in range(10) if _row_stratum(k_lo, p) == "base_stereo"]

        # Linked-stack odd-partial veto threshold (`musician #57` A1 + `perceiver #55`)
        # On MK80 alone, r_reb_odd is ~0; on linked Clav_k+MK80_k, Clav_k damps odd partials -> r_reb_odd > 0!
        max_mk_rreb_odd = max(f["r_reb_odd"] for f in neg_mk_tail)
        min_lk_rreb_odd = min(f["r_reb_odd"] for f in neg_linked_tail)

        max_neg_m_ra = max(f["M_ridge_abs"] for f in neg_mono_r35)
        max_neg_m_rs = max(f["M_ridge_sgn"] for f in neg_mono_r35)
        max_neg_m_ra60 = max(f["M_ridge_abs"] for f in neg_mono_r60)
        max_neg_s_ra = max(f["S_ridge_abs"] for f in neg_st_r35)
        max_neg_s_rs = max(f["S_ridge_sgn"] for f in neg_st_r35)
        min_neg_dl = min(f["delta_L_tail"] for f in neg_st_tail)
        max_neg_dl = max(f["delta_L_tail"] for f in neg_all8_tail)
        max_neg_dr = max(f["delta_r_reb"] for f in neg_st_tail)
        # Vetoed delta_r_reb: set to 0 if r_reb_odd > max_mk_rreb_odd + 0.03 (linked stack!)
        veto_th = max(0.03, max_mk_rreb_odd + 0.03)
        max_neg_dr_vetoed = max((f["delta_r_reb"] if f["r_reb_odd"] <= veto_th else -1.0) for f in neg_st_tail)
        min_neg_slide = min(f["delta_slide_drop"] for f in neg_st_tail)
        min_neg_alpha = min(f["M_delta_alpha"] for f in neg_mono_r35)

        per_st = {st: [] for st in strata_keys}
        for idx in by_lbl[(k_lo, k_hi)]:
            b1, b2 = w1._match_pair_bases(segs[idx], by_lbl[(k_lo,)], bases_k[k_lo], by_lbl[(k_hi,)], bases_k[k_hi], lambda i: segs[i])
            lo_s = "MK80" if sf_enr[by_lbl[(k_lo,)][b1]] >= 1e-10 else "Clav"
            hi_s = "MK80" if sf_enr[by_lbl[(k_hi,)][b2]] >= 1e-10 else "Clav"
            st = f"{lo_s}+{hi_s}"
            tf = compute_tail_rebound_features(views[idx], k_lo, r=2, witness_only=False)
            r35 = compute_am_fm_ridge_features(views[idx], k_lo, r=2, trim_start_ms=35.0)
            r60 = compute_am_fm_ridge_features(views[idx], k_lo, r=2, trim_start_ms=60.0)
            dr_v = tf["delta_r_reb"] if tf["r_reb_odd"] <= veto_th else -1.0
            per_st[st].append({
                "M_ra": round(r35["M_ridge_abs"], 4), "M_ra60": round(r60["M_ridge_abs"], 4), "M_rs": round(r35["M_ridge_sgn"], 4),
                "M_df": round(r35["M_best_df"], 2), "M_alpha": round(r35["M_delta_alpha"], 3),
                "S_ra": round(r35["S_ridge_abs"], 4), "S_rs": round(r35["S_ridge_sgn"], 4), "S_df": round(r35["S_best_df"], 2),
                "dL": round(tf["delta_L_tail"], 2), "dr": round(tf["delta_r_reb"], 4), "r_odd": round(tf["r_reb_odd"], 4),
                "d_sl": round(tf["delta_slide_drop"], 2), "seo_p": round(tf["seo_post"], 1),
            })
            checks = {
                "M_ridge_abs": r35["M_ridge_abs"] > max_neg_m_ra,
                "M_ridge_sgn": r35["M_ridge_sgn"] > max_neg_m_rs,
                "S_ridge_abs": r35["S_ridge_abs"] > max_neg_s_ra,
                "S_ridge_sgn": r35["S_ridge_sgn"] > max_neg_s_rs,
                "delta_L_tail_neg": tf["delta_L_tail"] < min_neg_dl,
                "delta_L_tail_pos": tf["delta_L_tail"] > max_neg_dl,
                "delta_r_reb_vetoed": dr_v > max_neg_dr_vetoed,
                "delta_slide_neg": tf["delta_slide_drop"] < min_neg_slide,
                "M_delta_alpha": r35["M_delta_alpha"] < min_neg_alpha,
            }
            for mk, ok in checks.items():
                agg_sep[st][mk][1] += 1
                if ok:
                    agg_sep[st][mk][0] += 1

        casa_octave_report[f"{k_lo}_{k_hi}"] = {
            "neg_bounds": {
                "mono_M_ra_max_35_vs_60": [round(max_neg_m_ra, 4), round(max_neg_m_ra60, 4)],
                "ster_S_ra_max": round(max_neg_s_ra, 4),
                "ster_dL_min_all8_max": [round(min_neg_dl, 2), round(max_neg_dl, 2)],
                "ster_dr_max_raw_vs_vetoed": [round(max_neg_dr, 4), round(max_neg_dr_vetoed, 4)],
                "mk_rreb_odd_max_vs_linked_rreb_odd_min": [round(max_mk_rreb_odd, 4), round(min_lk_rreb_odd, 4)],
            },
            "positives_by_stratum": per_st,
        }

    # Check two-octave 40_64 (r=4 tail & ridge + explicit `4m-2` (`{2,6,10}`) witness anti-phantom r=2 check!)
    two_oct_40_64 = {}
    for k_lo, k_hi in two_oct_pairs:
        r4_neg_st = [sing_tail[(k_lo, 4, p)] for p in range(10) if _row_stratum(k_lo, p) in ("base_stereo", "cross_linked")]
        r4_neg_m = [sing_ridge_35[(k_lo, 4, p)] for p in range(10) if _row_stratum(k_lo, p) == "base_mono"]
        min_r4_dl = min(f["delta_L_tail"] for f in r4_neg_st)
        max_r4_dl = max(f["delta_L_tail"] for f in r4_neg_st)
        max_r4_dr = max(f["delta_r_reb"] for f in r4_neg_st)
        max_r4_mra = max(f["M_ridge_abs"] for f in r4_neg_m)
        # Witness-only `{2,6,10}` negative envelope on `k_lo` singles (checks `phantom_r2 == 0/16` on `40_64`!)
        w2_negs = [compute_tail_rebound_features(views[by_lbl[(k_lo,)][p]], k_lo, r=2, witness_only=True)
                   for p in range(10) if _is_realistic(k_lo, p)]
        min_w2_dl = min(f["delta_L_tail"] for f in w2_negs)
        max_w2_dl = max(f["delta_L_tail"] for f in w2_negs)
        max_w2_dr = max(f["delta_r_reb"] for f in w2_negs)
        hits_tail, hits_mra, phantom_r2_w = 0, 0, 0
        for idx in by_lbl[(k_lo, k_hi)]:
            tf4 = compute_tail_rebound_features(views[idx], k_lo, r=4, witness_only=False)
            rf4 = compute_am_fm_ridge_features(views[idx], k_lo, r=4, trim_start_ms=35.0)
            w2 = compute_tail_rebound_features(views[idx], k_lo, r=2, witness_only=True)
            if tf4["delta_L_tail"] < min_r4_dl or tf4["delta_L_tail"] > max_r4_dl or tf4["delta_r_reb"] > max_r4_dr:
                hits_tail += 1
            if rf4["M_ridge_abs"] > max_r4_mra:
                hits_mra += 1
            if w2["delta_L_tail"] < min_w2_dl - 1.0 or w2["delta_L_tail"] > max_w2_dl + 1.0 or w2["delta_r_reb"] > max_w2_dr + 0.03:
                phantom_r2_w += 1
        two_oct_40_64[f"{k_lo}_{k_hi}"] = {
            "tail_or_reb_sep": f"{hits_tail}/16",
            "M_ridge_r4_sep": f"{hits_mra}/16",
            "phantom_r2_4m2_witness_fps": f"{phantom_r2_w}/16",
        }

    # -------------------------------------------------------------------------
    # PART D: 2,401-TAP EQ INVARIANCE ON ALL 8 REALISTIC E2 & F2 ENROLLMENT TAKES
    # -------------------------------------------------------------------------
    eq_drifts = {"dL": 0.0, "dr": 0.0, "M_ra": 0.0, "S_ra": 0.0, "tbcr_h1": 0.0, "n_tested": 0}
    for k_eq in (40, 41):
        for pos, idx in enumerate(by_lbl[(k_eq,)]):
            if not _is_realistic(k_eq, pos) or idx not in fulls_e2_f2:
                continue
            full_w = fulls_e2_f2[idx]
            eq_full = custodian.material(full_w[6000:-6000], True)
            eq_seg = np.ascontiguousarray(eq_full[498000:582000], dtype=np.float64)
            v_dry = views[idx]
            v_eq = extract_full_duration_views(eq_seg)
            t_d = compute_tail_rebound_features(v_dry, k_eq, r=2)
            t_e = compute_tail_rebound_features(v_eq, k_eq, r=2)
            r_d = compute_am_fm_ridge_features(v_dry, k_eq, r=2)
            r_e = compute_am_fm_ridge_features(v_eq, k_eq, r=2)
            _, h1d_h, h1d_l = _dual_fine_tbcr_for_pitch(v_dry, k_eq)
            _, h1e_h, h1e_l = _dual_fine_tbcr_for_pitch(v_eq, k_eq)
            eq_drifts["dL"] = max(eq_drifts["dL"], abs(t_d["delta_L_tail"] - t_e["delta_L_tail"]))
            eq_drifts["dr"] = max(eq_drifts["dr"], abs(t_d["delta_r_reb"] - t_e["delta_r_reb"]))
            eq_drifts["M_ra"] = max(eq_drifts["M_ra"], abs(r_d["M_ridge_abs"] - r_e["M_ridge_abs"]))
            eq_drifts["S_ra"] = max(eq_drifts["S_ra"], abs(r_d["S_ridge_abs"] - r_e["S_ridge_abs"]))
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
            "max_neg_dbreg_same98x48": round(max([0.0] + neg_all_same_dbreg), 5),
            "max_neg_sym_dg_same98x48": round(max([0.0] + neg_all_same_sym_dg), 5),
            "coll_upper_counts_sample": {str(k): len(coll_upper[k]) for k in (36, 40, 42, 52, 54, 60)},
            "disjoint_pairs_in_coll_upper": [f"{a}_{b}" for a, b in disjoint_pairs if b in coll_upper[a]],
            "negatives_realistic_392x48_by_dk_bucket": neg_by_bucket,
            "negatives_same_inst_98x48_by_dk_bucket": neg_same_by_bucket,
            "disjoint_pairs_constituent_disjoint_recall": pos_disj_summary,
        },
        "part_c_casa_octave_separation": {
            "aggregate_zero_overlap_vs_in_key_negs": {st: {m: f"{v[0]}/{v[1]}" for m, v in d.items()} for st, d in agg_sep.items()},
            "by_pair": casa_octave_report,
            "two_octave_40_64": two_oct_40_64,
        },
        "part_d_2401tap_eq_invariance_e2_f2": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in eq_drifts.items()},
    }
    raw_store = {
        "sing_tail": sing_tail, "sing_ridge_35": sing_ridge_35, "by_lbl": by_lbl,
        "bases_k": bases_k, "cmap_k": cmap_k, "sf_enr": sf_enr,
        "neg_all_real_dbreg": neg_all_real_dbreg, "neg_all_real_sym_dg": neg_all_real_sym_dg,
        "max_neg_dbreg": max_neg_dbreg, "max_neg_sym_dg": max_neg_sym_dg,
    }
    return panel_res, raw_store


def _cross_bank_casa_stability(src_name: str, src: Dict[str, Any], dst_name: str, dst: Dict[str, Any]) -> Dict[str, Any]:
    """Read-only cross-bank diagnostic (`old <-> new`, ZERO tuning!): measure max cross-bank overshoot on ALL 392 realistic
    single-tag rows (incl. ALL 196 cross-instrument linked stacks!) for Step-2A + `r=2` & `r=4` CASA features!
    """
    max_ov = {"M_ridge_abs_mono": 0.0, "S_ridge_abs_ster": 0.0, "dL_tail_neg_ster": 0.0, "dL_tail_pos_all": 0.0, "dr_reb_vetoed_ster": 0.0,
              "r4_M_ridge_abs_mono": 0.0, "r4_dL_tail_neg_ster": 0.0, "r4_dr_reb_vetoed_ster": 0.0}
    worst_cases = {}
    for k in ALL_PITCHES:
        if k + 12 > MIDI_HI:
            continue
        def _st(store, pos):
            cset = store["cmap_k"][k][pos]
            if len(cset) == 1:
                return "base_stereo" if store["sf_enr"][store["by_lbl"][(k,)][pos]] >= 1e-10 else "base_mono"
            bl = sorted(cset)
            s0 = store["sf_enr"][store["by_lbl"][(k,)][bl[0]]] >= 1e-10
            s1 = store["sf_enr"][store["by_lbl"][(k,)][bl[1]]] >= 1e-10
            return "cross_linked" if s0 != s1 else "same_sum"

        src_mono_r = [src["sing_ridge_35"][(k, 2, p)] for p in range(10) if _st(src, p) == "base_mono"]
        src_ster_r = [src["sing_ridge_35"][(k, 2, p)] for p in range(10) if _st(src, p) in ("base_stereo", "cross_linked")]
        src_ster_t = [src["sing_tail"][(k, 2, p)] for p in range(10) if _st(src, p) in ("base_stereo", "cross_linked")]
        src_mk_t = [src["sing_tail"][(k, 2, p)] for p in range(10) if _st(src, p) == "base_stereo"]
        src_all8_t = [src["sing_tail"][(k, 2, p)] for p in range(10) if _st(src, p) != "same_sum"]

        b_mra = max(0.0, max(f["M_ridge_abs"] for f in src_mono_r))
        b_sra = max(0.0, max(f["S_ridge_abs"] for f in src_ster_r))
        b_dl_min = min(0.0, min(f["delta_L_tail"] for f in src_ster_t))
        b_dl_max = max(0.0, max(f["delta_L_tail"] for f in src_all8_t))
        veto_th = max(0.03, max(f["r_reb_odd"] for f in src_mk_t) + 0.03)
        b_dr_v = max(0.0, max((f["delta_r_reb"] if f["r_reb_odd"] <= veto_th else 0.0) for f in src_ster_t))

        for p in range(10):
            stp = _st(dst, p)
            if stp == "same_sum":
                continue
            r_d = dst["sing_ridge_35"][(k, 2, p)]
            t_d = dst["sing_tail"][(k, 2, p)]
            if stp == "base_mono":
                ov = r_d["M_ridge_abs"] - b_mra
                if ov > max_ov["M_ridge_abs_mono"]:
                    max_ov["M_ridge_abs_mono"] = ov
                    worst_cases["M_ridge_abs_mono"] = {"k": k, "pos": p, "ov": round(ov, 5), "val": round(r_d["M_ridge_abs"], 5)}
            else:
                ov_s = r_d["S_ridge_abs"] - b_sra
                if ov_s > max_ov["S_ridge_abs_ster"]:
                    max_ov["S_ridge_abs_ster"] = ov_s
                    worst_cases["S_ridge_abs_ster"] = {"k": k, "pos": p, "st": stp, "ov": round(ov_s, 5), "val": round(r_d["S_ridge_abs"], 5)}
                ov_dln = b_dl_min - t_d["delta_L_tail"]
                if ov_dln > max_ov["dL_tail_neg_ster"]:
                    max_ov["dL_tail_neg_ster"] = ov_dln
                    worst_cases["dL_tail_neg_ster"] = {"k": k, "pos": p, "st": stp, "ov": round(ov_dln, 3), "val": round(t_d["delta_L_tail"], 3)}
                dr_v = t_d["delta_r_reb"] if t_d["r_reb_odd"] <= veto_th else 0.0
                ov_dr = dr_v - b_dr_v
                if ov_dr > max_ov["dr_reb_vetoed_ster"]:
                    max_ov["dr_reb_vetoed_ster"] = ov_dr
                    worst_cases["dr_reb_vetoed_ster"] = {"k": k, "pos": p, "st": stp, "ov": round(ov_dr, 4), "val": round(dr_v, 4), "r_odd": round(t_d["r_reb_odd"], 4)}
            ov_dlp = t_d["delta_L_tail"] - b_dl_max
            if ov_dlp > max_ov["dL_tail_pos_all"]:
                max_ov["dL_tail_pos_all"] = ov_dlp
                worst_cases["dL_tail_pos_all"] = {"k": k, "pos": p, "st": stp, "ov": round(ov_dlp, 3), "val": round(t_d["delta_L_tail"], 3)}

        if k + 24 <= MIDI_HI:
            s4_m = [src["sing_ridge_35"][(k, 4, p)] for p in range(10) if _st(src, p) == "base_mono"]
            s4_t = [src["sing_tail"][(k, 4, p)] for p in range(10) if _st(src, p) in ("base_stereo", "cross_linked")]
            s4_mk = [src["sing_tail"][(k, 4, p)] for p in range(10) if _st(src, p) == "base_stereo"]
            b4_m = max(0.0, max(f["M_ridge_abs"] for f in s4_m))
            b4_dln = min(0.0, min(f["delta_L_tail"] for f in s4_t))
            v4_th = max(0.03, max(f["r_reb_odd"] for f in s4_mk) + 0.03)
            b4_dr = max(0.0, max((f["delta_r_reb"] if f["r_reb_odd"] <= v4_th else 0.0) for f in s4_t))
            for p in range(10):
                stp = _st(dst, p)
                if stp == "same_sum":
                    continue
                if stp == "base_mono":
                    max_ov["r4_M_ridge_abs_mono"] = max(max_ov["r4_M_ridge_abs_mono"], dst["sing_ridge_35"][(k, 4, p)]["M_ridge_abs"] - b4_m)
                else:
                    t4 = dst["sing_tail"][(k, 4, p)]
                    max_ov["r4_dL_tail_neg_ster"] = max(max_ov["r4_dL_tail_neg_ster"], b4_dln - t4["delta_L_tail"])
                    dr4 = t4["delta_r_reb"] if t4["r_reb_odd"] <= v4_th else 0.0
                    max_ov["r4_dr_reb_vetoed_ster"] = max(max_ov["r4_dr_reb_vetoed_ster"], dr4 - b4_dr)

    xb_step2a_dbreg_fps = sum(1 for x in dst["neg_all_real_dbreg"] if x > src["max_neg_dbreg"])
    xb_step2a_sym_fps = sum(1 for x in dst["neg_all_real_sym_dg"] if x > src["max_neg_sym_dg"])
    return {
        "direction": f"{src_name}_on_{dst_name}_realistic_r2_r4_and_step2a",
        "step2a_392x48_cross_bank_fps_above_src_max": {"dbreg_fps": xb_step2a_dbreg_fps, "sym_dg_fps": xb_step2a_sym_fps,
                                                        "src_max_dbreg": round(src["max_neg_dbreg"], 5), "dst_max_dbreg": round(dst["max_neg_dbreg"], 5),
                                                        "src_max_sym_dg": round(src["max_neg_sym_dg"], 5), "dst_max_sym_dg": round(dst["max_neg_sym_dg"], 5)},
        "max_cross_bank_overshoot": {k: round(v, 5) for k, v in max_ov.items()},
        "worst_cases": worst_cases,
    }


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        print(json.dumps(run_selftest(), indent=2))
        return

    t0 = time.perf_counter()
    syn = run_selftest()
    res_old, store_old = _eval_panel("old")
    gc.collect()
    res_new, store_new = _eval_panel("new")
    gc.collect()
    xb_on = _cross_bank_casa_stability("old", store_old, "new", store_new)
    xb_no = _cross_bank_casa_stability("new", store_new, "old", store_old)
    out = {
        "study": "Stage0_S02_FullDuration_CASA_And_490x48_AntiF011_Audit",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "queries_touched": 0,
        "private_files_touched": 0,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "synthetic_fixtures": syn,
        "panels": {"old": res_old, "new": res_new},
        "cross_bank_casa_stability_readonly": {"old_on_new": xb_on, "new_on_old": xb_no},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps({
        "status": "STAGE0_S02_DONE",
        "elapsed_s": out["total_elapsed_s"],
        "old_step1_392": res_old["part_a_step1_49key_all_singles"]["realistic_392"],
        "new_step1_392": res_new["part_a_step1_49key_all_singles"]["realistic_392"],
        "old_casa_agg": res_old["part_c_casa_octave_separation"]["aggregate_zero_overlap_vs_in_key_negs"],
        "new_casa_agg": res_new["part_c_casa_octave_separation"]["aggregate_zero_overlap_vs_in_key_negs"],
        "old_eq_drifts": res_old["part_d_2401tap_eq_invariance_e2_f2"],
        "new_eq_drifts": res_new["part_d_2401tap_eq_invariance_e2_f2"],
        "cross_bank_overshoot": {"old_on_new": xb_on["max_cross_bank_overshoot"], "new_on_old": xb_no["max_cross_bank_overshoot"]},
    }, indent=2))


if __name__ == "__main__":
    main()
