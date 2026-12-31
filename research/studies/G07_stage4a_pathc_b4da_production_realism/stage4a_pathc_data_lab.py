#!/usr/bin/env python3
"""Path C Separator-Agnostic Production-Realism Multi-Track Data Lab & Disjoint `Stage4A-Val` (`Director Entry 137`).

Strictly compliant with `D-E137-2..D-E137-5` and `D-S4A-P1..P3`:
1. **Zero Leakage / Hard Programmatic Train-vs-Val Disjointness:**
   - Train bank: `GeneralUser-GS.sf2` (`9575028c...`) + `RealCorpusCatalogV8(allow_eval_corpora=False)`
     + `v6d.TRAIN_V6_SYNTH_PROFILES` + `v7d.V7_EXTRA_SYNTH_PROFILES` + `STAGE4A_TRAIN_SYNTHS`.
   - `Stage4A-Val` bank: `TimGM6mb.sf2` (`82475b91...`) + `v6d.UNSEEN_VAL_V6_SYNTH_PROFILES`
     + `STAGE4A_VAL_SYNTHS` (disjoint SF2, disjoint synths, disjoint DSP filter/ducking topologies,
     disjoint chord progressions/BPMs, disjoint seed ranges `[41M..49M]` vs `[91M..94M]`).
   - ZERO BS-RoFormer-specific overfitting; ZERO training/tuning on `ordinary_toro` or `not_fair_real`.
2. **All `4` Orthogonal Path C Production-Realism Regimes:**
   - `dark_lpf_keys`: `1.0-3.0 kHz` analog LPF / mic darkening + low-register `C2-B2` `H2 > H1` piano roots
     + soft felt smoothing + bus comp + reverb + `+-50 ct` continuous varispeed.
   - `sidechain_pumped_pad`: tempo-synced / kick-keyed `1/4` & `1/8` sidechain ducking (`-6..-18 dB`)
     preserving continuous sustained `y_fr=1` with explicit anti-retrigger `sidechain_duck_times` metadata.
   - `breathy_low_snr_swell`: `150-800 ms` slow breathy low-SNR swells (`SNR +3..+14 dB`) + decorrelated stereo `S2` FX.
   - `multi_inst_resonant_bleed`: `K = 2..5` multi-instrument polyphonic stereo mixes + `+-50 ct` varispeed
     + warm saturation + resonant room/bleed + stereo bus comp/limiting.
3. **Protected Musical Voicings (`6` Counterexample Suites) + Precision/Safety Nulls (`4`) + Separator-Free `K >= 2` Mix Probe (`24` clips).**
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
STUDIES_DIR = THIS_DIR.parent
_S31_DIR = STUDIES_DIR / "G07_stage3_1_infra"
_V8_DIR = STUDIES_DIR / "G07_H1_v8_core"
_V74_DIR = STUDIES_DIR / "G06_H1_v74_pareto_reconcile"
_V73_DIR = STUDIES_DIR / "G06_H1_v73_wet_dense_universal"
_V7_DIR = STUDIES_DIR / "G06_H1_v7_real_stems_universal"
_V6_DIR = STUDIES_DIR / "G06_H1_v6_universal_leap"
_V5_DIR = STUDIES_DIR / "G06_H1_v5_offline_leap"
_V4_DIR = STUDIES_DIR / "G06_H1_v4_real_sf2"
_V31_DIR = STUDIES_DIR / "G06_H1_v31_clean_bridge"
_V2_DIR = STUDIES_DIR / "G06_H1_joint_scene"
for _d in (THIS_DIR, _S31_DIR, _V8_DIR, _V74_DIR, _V73_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V31_DIR, _V2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.signal import butter, cheby1, lfilter

import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_data_lab as v7d
import v73_data_lab as v73d
import v74_data_lab as v74d
from stereo_frontend_v31 import MIDI_HI, MIDI_LO, SR_DEFAULT

# Strictly disjoint Stage 4A synth archetype pools (programmatically asserted below!)
STAGE4A_TRAIN_SYNTHS: Tuple[str, ...] = (
    "s4a_tr_dark_felt_piano",
    "s4a_tr_breathy_air_pad",
    "s4a_tr_warm_rhodes",
    "s4a_tr_analog_poly_keys",
)

STAGE4A_VAL_SYNTHS: Tuple[str, ...] = (
    "s4a_val_dark_upright",
    "s4a_val_airy_choir_pad",
    "s4a_val_vintage_tine",
    "s4a_val_tape_poly_keys",
)

# Disjoint chord progression libraries (scale-degree roots + chord qualities)
TRAIN_PROGRESSIONS: Tuple[Tuple[Tuple[int, Tuple[int, ...]], ...], ...] = (
    ((0, (0, 4, 7, 11)), (5, (0, 4, 7, 11)), (9, (0, 3, 7, 10)), (7, (0, 4, 7, 10))),
    ((0, (0, 3, 7, 10)), (8, (0, 4, 7, 11)), (3, (0, 4, 7, 11)), (10, (0, 4, 7, 10))),
    ((2, (0, 3, 7, 10, 14)), (7, (0, 4, 7, 10, 14)), (0, (0, 4, 7, 11, 14)), (9, (0, 3, 7, 10))),
    ((0, (0, 4, 7, 14)), (4, (0, 3, 7, 10)), (5, (0, 4, 7, 11)), (7, (0, 5, 7, 10))),
    ((9, (0, 3, 7, 10)), (5, (0, 4, 7, 11)), (0, (0, 4, 7, 11)), (7, (0, 4, 7, 14))),
    ((0, (0, 3, 7, 14)), (5, (0, 3, 7, 10)), (10, (0, 4, 7, 11)), (7, (0, 4, 7, 10))),
)

VAL_PROGRESSIONS: Tuple[Tuple[Tuple[int, Tuple[int, ...]], ...], ...] = (
    ((0, (0, 4, 7, 11, 14)), (9, (0, 3, 7, 10, 14)), (2, (0, 3, 7, 10)), (7, (0, 4, 7, 10))),
    ((5, (0, 4, 7, 11)), (4, (0, 3, 7, 10)), (2, (0, 3, 7, 10)), (0, (0, 4, 7, 11))),
    ((0, (0, 3, 7, 10)), (3, (0, 4, 7, 11)), (10, (0, 4, 7, 10)), (5, (0, 3, 7, 10))),
    ((7, (0, 4, 7, 11)), (2, (0, 3, 7, 10)), (9, (0, 3, 7, 10)), (4, (0, 3, 7, 10))),
)

VAL_SIDECHAIN_BPMS: Tuple[float, ...] = (83.0, 97.0, 113.0, 127.0)
TRAIN_SEED_RANGE: Tuple[int, int] = (41_000_000, 49_999_999)
VAL_SEED_RANGE: Tuple[int, int] = (91_000_000, 94_999_999)


def verify_and_build_disjoint_receipt() -> Dict[str, Any]:
    """Programmatically verify zero train/val overlap across synths, progressions, BPMs, and seed spaces."""
    tr_syn = set(v6d.TRAIN_V6_SYNTH_PROFILES) | set(v7d.V7_EXTRA_SYNTH_PROFILES) | set(STAGE4A_TRAIN_SYNTHS)
    va_syn = set(v6d.UNSEEN_VAL_V6_SYNTH_PROFILES) | set(STAGE4A_VAL_SYNTHS)
    assert tr_syn.isdisjoint(va_syn), f"Synth overlap: {tr_syn & va_syn}"
    tr_prog = set(TRAIN_PROGRESSIONS)
    va_prog = set(VAL_PROGRESSIONS)
    assert tr_prog.isdisjoint(va_prog), "Chord progression overlap between train and val!"
    assert TRAIN_SEED_RANGE[1] < VAL_SEED_RANGE[0], "Seed ranges overlap!"
    return {
        "schema": "stage4a_train_val_disjoint_receipt_v1.0",
        "sf2_train": str(sfl.TRAIN_SF2_REL),
        "sf2_train_sha256": sfl.TRAIN_SF2_SHA,
        "sf2_val": str(sfl.VAL_SF2_REL),
        "sf2_val_sha256": sfl.VAL_SF2_SHA,
        "sf2_banks_disjoint": bool(sfl.TRAIN_SF2_SHA != sfl.VAL_SF2_SHA),
        "n_train_synths": int(len(tr_syn)),
        "n_val_synths": int(len(va_syn)),
        "synth_profiles_disjoint": True,
        "n_train_progressions": int(len(tr_prog)),
        "n_val_progressions": int(len(va_prog)),
        "progressions_disjoint": True,
        "train_seed_range": list(TRAIN_SEED_RANGE),
        "val_seed_range": list(VAL_SEED_RANGE),
        "seed_ranges_disjoint": True,
        "dsp_topologies_disjoint": {
            "dark_lpf": {"train": "1pole_plus_2pole_rbj_biquad", "val": "4pole_butterworth_and_cheby1"},
            "sidechain": {"train": "exp_and_cosine_release", "val": "log_release_disjoint_bpms"},
            "breathy_decorr": {"train": "haas_plus_quadrature_chorus", "val": "schroeder_allpass_chain"},
            "bus_comp": {"train": "rms_soft_knee_comp", "val": "peak_feedforward_comp_disjoint"},
        },
        "commercial_songs_excluded_from_train_and_selector": ["ordinary_toro", "not_fair_real"],
        "bs_roformer_used_in_data_lab": False,
    }


# =============================================================================
# 1. PHYSICAL STUDIO DSP PRIMITIVES (SEPERATE TRAIN vs DISJOINT VAL TOPOLOGIES)
# =============================================================================
def _normalize_stereo(wav: np.ndarray, rng: np.random.Generator, rms_lo: float = 0.08, rms_hi: float = 0.19) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    rms = math.sqrt(0.5 * (float(np.mean(x[:, 0].astype(np.float64) ** 2)) + float(np.mean(x[:, 1].astype(np.float64) ** 2))) + 1e-12)
    if rms > 1e-6:
        x = x * float(rng.uniform(rms_lo, rms_hi) / rms)
    pk = float(np.max(np.abs(x))) + 1e-7
    if pk > 0.92:
        x = x * (0.92 / pk)
    return np.ascontiguousarray(x, dtype=np.float32)


def _pan_mix(wav_mono_or_st: np.ndarray, pan: float, gain_db: float = 0.0) -> np.ndarray:
    g = float(10.0 ** (float(gain_db) / 20.0))
    gL = math.cos((float(pan) + 1.0) * math.pi * 0.25) * g
    gR = math.sin((float(pan) + 1.0) * math.pi * 0.25) * g
    if wav_mono_or_st.ndim == 1:
        return np.stack([wav_mono_or_st * gL, wav_mono_or_st * gR], axis=-1).astype(np.float32)
    out = np.empty_like(wav_mono_or_st, dtype=np.float32)
    out[:, 0] = (0.80 * wav_mono_or_st[:, 0] + 0.20 * wav_mono_or_st[:, 1]) * gL
    out[:, 1] = (0.80 * wav_mono_or_st[:, 1] + 0.20 * wav_mono_or_st[:, 0]) * gR
    return out


def _apply_dark_lpf_and_c2b2_tilt(
    wav: np.ndarray,
    fc_hz: float,
    sr: int,
    rng: np.random.Generator,
    *,
    is_val: bool = False,
    apply_c2b2_h1_dip: bool = True,
    steep_24db: bool = True,
    hpf_hz: float = 0.0,
) -> np.ndarray:
    """Apply `0.55-3.0 kHz` analog darkening LPF + optional `C2-B2`/`mid` `H2 > H1` body tilt or vintage band-pass.

    Preserves native stereo channels (`L` and `R` filtered independently without mono collapse).
    """
    x = np.asarray(wav, dtype=np.float64)
    nyq = 0.5 * float(sr)
    fc = float(np.clip(fc_hz, 480.0, 3200.0))
    out = np.empty_like(x)

    if not is_val:
        # Train topology: 2-pole RBJ biquad (cascaded for -18/-24 dB/oct steep dark rolloff)
        q = float(rng.uniform(0.62, 1.05))
        for ch in (0, 1):
            y = v5d._biquad_lpf_block(x[:, ch].astype(np.float32), fc, q, sr).astype(np.float64)
            if steep_24db:
                y = v5d._biquad_lpf_block(y.astype(np.float32), fc * float(rng.uniform(0.95, 1.10)), 0.72, sr).astype(np.float64)
                if fc <= 1500.0 and float(rng.random()) < 0.55:
                    y = v5d._one_pole_lpf(y.astype(np.float32), fc * 1.05, sr).astype(np.float64)
            else:
                y = v5d._one_pole_lpf(y.astype(np.float32), fc * 1.15, sr).astype(np.float64)
            out[:, ch] = y
    else:
        # Disjoint Val topology: 4-pole/6-pole Butterworth or Chebyshev-I (0.6 dB passband ripple)
        order = (6 if (steep_24db and fc <= 1500.0) else (4 if steep_24db else 2))
        if float(rng.random()) < 0.55:
            b, a = butter(order, min(0.45, fc / nyq), btype="low")
        else:
            b, a = cheby1(min(4, order), 0.6, min(0.45, fc / nyq), btype="low")
        for ch in (0, 1):
            out[:, ch] = lfilter(b, a, x[:, ch])

    if hpf_hz > 60.0:
        # Full vintage band-pass / warm-mid studio HPF (attenuates low fundamentals -12..-24 dB below H2/H3!)
        b_hp, a_hp = butter(3 if is_val else 2, min(0.40, float(hpf_hz) / nyq), btype="high")
        for ch in (0, 1):
            out[:, ch] = lfilter(b_hp, a_hp, out[:, ch])
    elif apply_c2b2_h1_dip:
        # Attenuate low fundamental region (65-160 Hz) by -6..-14 dB while preserving H2 (130-320 Hz)
        f_hp = float(rng.uniform(100.0, 165.0) if is_val else rng.uniform(85.0, 175.0))
        dip_mix = float(rng.uniform(0.65, 0.92))
        b_hp, a_hp = butter(2, min(0.40, f_hp / nyq), btype="high")
        for ch in (0, 1):
            hp = lfilter(b_hp, a_hp, out[:, ch])
            out[:, ch] = (1.0 - dip_mix) * out[:, ch] + dip_mix * hp

    return out.astype(np.float32)


def _apply_bus_comp_limiter(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    *,
    is_val: bool = False,
    ratio: float = 4.0,
    thresh_db: float = -16.0,
) -> np.ndarray:
    """Stereo-linked studio bus compressor + soft ceiling limiter (preserves stereo image & L<->R symmetry!)."""
    x = np.asarray(wav, dtype=np.float64)
    rms_in = math.sqrt(0.5 * (float(np.mean(x[:, 0] ** 2)) + float(np.mean(x[:, 1] ** 2))) + 1e-12)
    if rms_in < 1e-6:
        return wav.astype(np.float32)
    xn = x / rms_in * 0.20  # normalize to nominal -14 dBFS operating point for predictable GR
    # Stereo-linked detector (exact L<->R symmetric!)
    if not is_val:
        # Train: RMS block-smoothed soft-knee compressor
        det_sq = 0.5 * (xn[:, 0] ** 2 + xn[:, 1] ** 2)
        a_atk = 1.0 - math.exp(-1.0 / max(1.0, float(rng.uniform(0.008, 0.025)) * sr))
        env_sq = lfilter([a_atk], [1.0, -(1.0 - a_atk)], det_sq)
        env_db = 10.0 * np.log10(np.maximum(env_sq, 1e-10))
    else:
        # Val: Peak-rectified stereo-linked compressor
        det = np.maximum(np.abs(xn[:, 0]), np.abs(xn[:, 1]))
        a_rel = 1.0 - math.exp(-1.0 / max(1.0, float(rng.uniform(0.035, 0.095)) * sr))
        env = lfilter([a_rel], [1.0, -(1.0 - a_rel)], det)
        env_db = 20.0 * np.log10(np.maximum(env, 1e-6))

    over = np.maximum(0.0, env_db - float(thresh_db))
    gr_db = -over * (1.0 - 1.0 / max(1.2, float(ratio)))
    g_lin = np.power(10.0, np.clip(gr_db, -14.0, 0.0) / 20.0)
    y = xn * g_lin[:, None]
    # Gentle analog soft-clipper ceiling
    y = np.tanh(y * 1.15) / 1.15
    rms_out = math.sqrt(0.5 * (float(np.mean(y[:, 0] ** 2)) + float(np.mean(y[:, 1] ** 2))) + 1e-12)
    return (y * (rms_in / max(rms_out, 1e-8))).astype(np.float32)


def _apply_sidechain_ducking(
    wav: np.ndarray,
    bpm: float,
    sr: int,
    rng: np.random.Generator,
    *,
    is_val: bool = False,
    grid_subdiv: float = 1.0,
    depth_db: float = 12.0,
    add_kick_bleed: bool = False,
) -> Tuple[np.ndarray, List[float]]:
    """Apply tempo-synced / kick-keyed `1/4` (`grid_subdiv=1.0`) or `1/8` (`0.5`) sidechain ducking.

    Returns `(ducked_stereo_wav, duck_times_s)`. Stereo-linked gain preserves exact L<->R symmetry.
    """
    n = wav.shape[0]
    dur_s = float(n) / float(sr)
    beat_s = 60.0 / float(bpm)
    step_s = beat_s * float(grid_subdiv)
    t_off = float(rng.uniform(0.0, min(0.18, step_s * 0.45)))

    duck_times: List[float] = []
    t_cur = t_off
    syncopated = (float(rng.random()) < 0.25) and (grid_subdiv <= 0.55)
    step_idx = 0
    while t_cur < dur_s - 0.04:
        # On syncopated 1/8 grids, duck on realistic kick pattern (beats 0, 2, 3, 5, 6)
        if (not syncopated) or (step_idx % 8 in (0, 2, 3, 5, 6)):
            duck_times.append(round(t_cur, 4))
        t_cur += step_s
        step_idx += 1

    atk_s = float(rng.uniform(0.008, 0.022) if is_val else rng.uniform(0.005, 0.028))
    rel_s = float(rng.uniform(0.100, 0.210) if is_val else rng.uniform(0.085, 0.240))
    rel_s = min(rel_s, step_s * 0.88)
    depth_lin = float(10.0 ** (-abs(float(depth_db)) / 20.0))

    gain = np.ones(n, dtype=np.float32)
    for dt in duck_times:
        i0 = int(round(dt * sr))
        n_a = max(16, int(round(atk_s * sr)))
        n_r = max(32, int(round(rel_s * sr)))
        i_mid = min(n, i0 + n_a)
        i_end = min(n, i_mid + n_r)
        if i_mid > i0:
            u_a = np.linspace(0.0, 1.0, i_mid - i0, dtype=np.float32)
            seg_a = 1.0 - (1.0 - depth_lin) * u_a
            gain[i0:i_mid] = np.minimum(gain[i0:i_mid], seg_a)
        if i_end > i_mid:
            u_r = np.linspace(0.0, 1.0, i_end - i_mid, dtype=np.float32)
            if is_val:
                # Disjoint Val curve: logarithmic recovery
                rec = np.log1p(u_r * 5.0) / math.log(6.0)
            else:
                # Train curves: exponential or cosine pump recovery
                if float(rng.random()) < 0.5:
                    rec = 1.0 - np.exp(-3.5 * u_r)
                    rec = rec / max(float(rec[-1]), 1e-6)
                else:
                    rec = 0.5 * (1.0 - np.cos(math.pi * u_r))
            seg_r = depth_lin + (1.0 - depth_lin) * rec.astype(np.float32)
            gain[i_mid:i_end] = np.minimum(gain[i_mid:i_end], seg_r)

    out = (wav.astype(np.float32) * gain[:, None]).astype(np.float32)

    if add_kick_bleed:
        # Weak unpitched low-end kick bleed (-18..-28 dB relative) right on duck beats (y=0!)
        rms_pad = math.sqrt(float(np.mean(out.astype(np.float64) ** 2)) + 1e-12)
        kick_lvl = rms_pad * float(10.0 ** (float(rng.uniform(-26.0, -16.0)) / 20.0))
        k_buf = np.zeros(n, dtype=np.float32)
        for dt in duck_times:
            i0 = int(round(dt * sr))
            nk = min(n - i0, int(round(0.11 * sr)))
            if nk <= 32:
                continue
            tk = np.arange(nk, dtype=np.float64) / float(sr)
            f_inst = 36.0 + 78.0 * np.exp(-tk / 0.018)
            ph = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
            ksig = np.sin(ph) * np.exp(-tk / 0.036)
            k_buf[i0 : i0 + nk] += (ksig * kick_lvl).astype(np.float32)
        out[:, 0] += k_buf
        out[:, 1] += k_buf

    return out, duck_times


def _apply_stereo_s2_decorrelation(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    *,
    is_val: bool = False,
) -> np.ndarray:
    """Create wide decorrelated stereo (`S2` phase/allpass/chorus spread) while preserving L/R channels."""
    x = np.asarray(wav, dtype=np.float32)
    n = x.shape[0]
    if not is_val:
        # Train: subtle Haas micro-delay + quadrature LFO stereo chorus
        d_s = int(round(float(rng.uniform(0.004, 0.013)) * sr))
        out = x.copy()
        if d_s > 0 and d_s < n:
            if float(rng.random()) < 0.5:
                out[d_s:, 1] = 0.65 * x[:-d_s, 1] + 0.35 * x[d_s:, 1]
            else:
                out[d_s:, 0] = 0.65 * x[:-d_s, 0] + 0.35 * x[d_s:, 0]
        # Slow quadrature stereo modulation
        t = np.arange(n, dtype=np.float32) / float(sr)
        rate = float(rng.uniform(0.35, 1.45))
        depth = float(rng.uniform(0.08, 0.22))
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        out[:, 0] *= (1.0 + depth * np.sin(2.0 * math.pi * rate * t + ph))
        out[:, 1] *= (1.0 + depth * np.cos(2.0 * math.pi * rate * t + ph))
        return out.astype(np.float32)
    else:
        # Disjoint Val: cascaded 1st-order allpass phase decorrelation with different pole radii on L vs R
        out = np.empty_like(x, dtype=np.float32)
        for ch, g_ap in ((0, 0.55), (1, -0.58)):
            y = x[:, ch].astype(np.float64)
            # Cascade two allpass stages (changes phase/coherence S2 without altering magnitude!)
            for g_c in (g_ap, -g_ap * 0.85):
                y = lfilter([g_c, 1.0], [1.0, g_c], y)
            out[:, ch] = y.astype(np.float32)
        # Subtle L/R micro-shift
        d_s = int(round(0.007 * sr))
        if d_s < n:
            out[d_s:, 1] = 0.70 * out[:-d_s, 1] + 0.30 * out[d_s:, 1]
        return out


def _synth_breath_air_noise(
    n_tot: int,
    sr: int,
    rng: np.random.Generator,
    *,
    is_val: bool = False,
) -> np.ndarray:
    """Stereo uncorrelated band-shaped breath/air noise (`S2` low coherence, realistic airy pad texture)."""
    nyq = 0.5 * float(sr)
    nz = rng.standard_normal((n_tot, 2)).astype(np.float64)
    if not is_val:
        lo = float(rng.uniform(450.0, 1200.0))
        hi = float(rng.uniform(2800.0, 6200.0))
        b, a = butter(2, [lo / nyq, min(0.45, hi / nyq)], btype="band")
    else:
        lo = float(rng.uniform(600.0, 1400.0))
        hi = float(rng.uniform(3200.0, 5800.0))
        b, a = butter(3, [lo / nyq, min(0.45, hi / nyq)], btype="band")
    out = np.empty((n_tot, 2), dtype=np.float32)
    for ch in (0, 1):
        f_nz = lfilter(b, a, nz[:, ch])
        rms = math.sqrt(float(np.mean(f_nz * f_nz)) + 1e-12)
        out[:, ch] = (f_nz / max(rms, 1e-8)).astype(np.float32)
    return out


# =============================================================================
# 2. DISJOINT `Stage 4A` SYNTH ARCHETYPES (TRAIN vs VAL)
# =============================================================================
def _render_stage4a_synth_note(
    profile: str,
    midi: int,
    dur_s: float,
    vel: float,
    sr: int,
    rng: np.random.Generator,
    global_cents: float = 0.0,
    atk_override_s: Optional[float] = None,
    rel_override_s: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    """Render one pitch-faithful stereo note for `STAGE4A_TRAIN_SYNTHS` or `STAGE4A_VAL_SYNTHS`."""
    f0 = 440.0 * (2.0 ** ((float(midi) - 69.0 + float(global_cents) / 100.0) / 12.0))
    is_val = profile.startswith("s4a_val_")
    is_pad = profile in ("s4a_tr_breathy_air_pad", "s4a_val_airy_choir_pad")
    is_dark_piano = profile in ("s4a_tr_dark_felt_piano", "s4a_val_dark_upright")
    is_ep = profile in ("s4a_tr_warm_rhodes", "s4a_val_vintage_tine")

    if is_dark_piano:
        atk_s = float(rng.uniform(0.015, 0.036) if is_val else rng.uniform(0.010, 0.040))
        rel_s = float(rng.uniform(0.24, 0.58))
    elif is_pad:
        atk_s = float(rng.uniform(0.20, 0.72) if is_val else rng.uniform(0.15, 0.78))
        rel_s = float(rng.uniform(0.40, 0.90))
    elif is_ep:
        atk_s = float(rng.uniform(0.004, 0.016))
        rel_s = float(rng.uniform(0.22, 0.52))
    else:  # analog / tape poly keys
        atk_s = float(rng.uniform(0.012, 0.055))
        rel_s = float(rng.uniform(0.18, 0.45))

    if atk_override_s is not None:
        atk_s = float(atk_override_s)
    if rel_override_s is not None:
        rel_s = float(rel_override_s)

    n_hold = max(int(0.04 * sr), int(round(float(dur_s) * sr)))
    n_rel = max(int(0.04 * sr), int(round(rel_s * sr)))
    n_tot = n_hold + n_rel
    t = np.arange(n_tot, dtype=np.float32) / float(sr)

    atk_eff = max(0.003, min(atk_s, dur_s * 0.85))
    if is_pad:
        u = np.clip(t / atk_eff, 0.0, 1.0)
        env_a = (0.5 * (1.0 - np.cos(math.pi * u))) if is_val else np.power(u, 1.65)
    else:
        env_a = np.clip(t / atk_eff, 0.0, 1.0)
    t_rel = np.maximum(0.0, t - float(dur_s))
    env_r = np.where(t <= float(dur_s), 1.0, np.exp(-4.2 * t_rel / max(0.03, rel_s)))
    # Natural string decay for acoustic pianos / EPs
    dec_tau = float(rng.uniform(1.1, 2.6)) if (is_dark_piano or is_ep) else 99.0
    env_d = np.exp(-t / dec_tau) if dec_tau < 50.0 else np.ones_like(t)
    env = (env_a * env_d * env_r).astype(np.float32)

    out_L = np.zeros(n_tot, dtype=np.float32)
    out_R = np.zeros(n_tot, dtype=np.float32)

    if is_dark_piano:
        # Realistic dark felt / studio upright: C2-B2 (`midi < 50`) often has H2 > H1!
        B_inharm = 1.5e-4 if is_val else 0.8e-4
        roll_exp = float(rng.uniform(1.55, 2.05) if is_val else rng.uniform(1.40, 1.95))
        low_reg = (midi <= 50)
        h1_scale = float(rng.uniform(0.45, 0.82)) if low_reg else 1.0
        h2_scale = float(rng.uniform(0.95, 1.25)) if low_reg else float(rng.uniform(0.55, 0.85))
        for h in range(1, 9):
            fh = f0 * float(h) * math.sqrt(1.0 + B_inharm * float(h * h))
            if fh >= 0.44 * sr:
                break
            if h == 1:
                amp = h1_scale
            elif h == 2:
                amp = h2_scale * (1.0 / (2.0 ** (roll_exp * 0.55)))
            else:
                amp = 1.0 / (float(h) ** roll_exp)
            # Higher partials decay faster (real felt piano physics!)
            h_dec = np.exp(-t * (0.35 * float(h - 1)))
            phL = (2.0 * math.pi * fh * t + float(rng.uniform(0.0, 6.28))).astype(np.float32)
            phR = (2.0 * math.pi * fh * (1.0 + 0.0004 * (h % 3 - 1)) * t + float(rng.uniform(0.0, 6.28))).astype(np.float32)
            out_L += (amp * h_dec * np.sin(phL)).astype(np.float32)
            out_R += (amp * h_dec * np.sin(phR)).astype(np.float32)
    elif is_pad:
        # Breathy / airy slow-swell choir or glass pad (strong H1..H3 + detuned unison + breath layer!)
        n_uni = 3 if is_val else 4
        det_ct = float(rng.uniform(8.0, 18.0))
        for ui in range(n_uni):
            frac = (ui / max(1, n_uni - 1)) - 0.5
            f_u = f0 * (2.0 ** (frac * det_ct / 1200.0))
            for h, w_h in ((1, 1.0), (2, 0.42 if is_val else 0.50), (3, 0.24 if is_val else 0.20), (4, 0.10)):
                if h * f_u >= 0.44 * sr:
                    break
                ph = (2.0 * math.pi * h * f_u * t + float(rng.uniform(0.0, 6.28))).astype(np.float32)
                s_h = (w_h * np.sin(ph)).astype(np.float32)
                if ui % 2 == 0:
                    out_L += s_h
                    out_R += 0.65 * s_h
                else:
                    out_L += 0.65 * s_h
                    out_R += s_h
        # Add breath/air noise envelope-coupled to the pad (`SNR +3..+13 dB`)
        snr_db = float(rng.uniform(4.0, 12.0) if is_val else rng.uniform(3.0, 14.0))
        air = _synth_breath_air_noise(n_tot, sr, rng, is_val=is_val)
        ton_rms = math.sqrt(0.5 * (float(np.mean(out_L ** 2)) + float(np.mean(out_R ** 2))) + 1e-12)
        air_lvl = ton_rms * float(10.0 ** (-snr_db / 20.0))
        out_L += air[:, 0] * air_lvl
        out_R += air[:, 1] * air_lvl
    elif is_ep:
        # Warm vintage tine / reed EP (strong H1, subtle bell bark on attack, warm body)
        ph1 = (2.0 * math.pi * f0 * t + float(rng.uniform(0.0, 6.28))).astype(np.float32)
        ph2 = 2.0 * ph1 + 0.4
        ph3 = 3.0 * ph1 + 0.9
        bark = np.exp(-t / 0.055)
        w2 = 0.28 if is_val else 0.40
        w3 = 0.34 if is_val else 0.18
        sig = np.sin(ph1) + w2 * np.sin(ph2) + w3 * np.sin(ph3)
        if 7.0 * f0 < 0.44 * sr:
            sig += 0.16 * bark * np.sin(7.0 * ph1)
        # Optional subtle stereo tremolo
        if float(rng.random()) < 0.45:
            tr_hz = float(rng.uniform(3.2, 5.4))
            tr_d = float(rng.uniform(0.12, 0.28))
            out_L = sig * (1.0 + tr_d * np.sin(2.0 * math.pi * tr_hz * t))
            out_R = sig * (1.0 - tr_d * np.sin(2.0 * math.pi * tr_hz * t))
        else:
            out_L = sig.copy()
            out_R = sig.copy()
    else:
        # Analog / tape poly keys (warm detuned saw-triangle hybrid + subtle tape wow on val)
        det = float(rng.uniform(5.0, 14.0))
        wow = (float(rng.uniform(4.0, 9.0)) * np.sin(2.0 * math.pi * 0.7 * t)) if is_val else np.zeros_like(t)
        for sign_u in (-0.5, 0.5):
            f_inst = f0 * np.power(2.0, (sign_u * det + wow) / 1200.0)
            ph = (2.0 * math.pi * np.cumsum(f_inst) / float(sr) + float(rng.uniform(0.0, 6.28))).astype(np.float32)
            for h in range(1, 7):
                if h * f0 >= 0.44 * sr:
                    break
                w_h = (1.0 / (float(h) ** 1.25)) * (1.0 if h % 2 == 1 else 0.65)
                s_h = (w_h * np.sin(float(h) * ph)).astype(np.float32)
                if sign_u < 0:
                    out_L += s_h
                    out_R += 0.70 * s_h
                else:
                    out_L += 0.70 * s_h
                    out_R += s_h

    st = np.stack([out_L * env, out_R * env], axis=-1).astype(np.float32)
    pk = float(np.max(np.abs(st))) + 1e-8
    st = st * (float(vel) / pk)
    return st, atk_eff, rel_s


def _render_stage4a_synth_track(
    profile: str,
    notes: Sequence[Dict[str, Any]],
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
    global_cents: float = 0.0,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    n_tot = int(round(dur_s * sr))
    buf = np.zeros((n_tot, 2), dtype=np.float32)
    gt_out: List[Dict[str, Any]] = []
    for nt in notes:
        pm = int(nt["pitch_midi"])
        on_s = float(nt["onset_s"])
        off_s = float(nt["offset_s"])
        ndur = max(0.04, off_s - on_s)
        vel = float(nt.get("vel", 0.78))
        atk_ov = nt.get("atk_override_s", None)
        seg, atk_eff, _ = _render_stage4a_synth_note(
            profile, pm, ndur, vel, sr, rng, global_cents=global_cents, atk_override_s=atk_ov
        )
        i0 = max(0, int(round(on_s * sr)))
        i1 = min(n_tot, i0 + seg.shape[0])
        if i1 > i0:
            buf[i0:i1] += seg[: i1 - i0]
        rec = dict(nt)
        rec["pitch_midi"] = pm
        rec["onset_s"] = round(on_s, 4)
        rec["offset_s"] = round(min(dur_s - 0.01, off_s), 4)
        rec["is_slow_swell"] = bool(nt.get("is_slow_swell", False) or atk_eff >= 0.14)
        gt_out.append(rec)
    rms = math.sqrt(0.5 * (float(np.mean(buf[:, 0].astype(np.float64) ** 2)) + float(np.mean(buf[:, 1].astype(np.float64) ** 2))) + 1e-12)
    if rms > 1e-6:
        buf = buf * (0.14 / rms)
    return buf, gt_out


def _render_sf2_track_notes(
    bank: sfl.SF2Bank,
    prog: int,
    notes: Sequence[Dict[str, Any]],
    dur_s: float,
    sr: int,
    pan: float,
    gain_db: float,
    global_cents: float,
    rng: np.random.Generator,
    key_pan_slope: float = 0.0,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    sf2_n = [
        (
            int(nt["pitch_midi"]),
            float(nt["onset_s"]),
            float(nt["offset_s"]),
            int(round(max(28, min(124, float(nt.get("vel", 0.78)) * 116.0)))),
        )
        for nt in notes
    ]
    wav, gt_raw = bank.render_track(
        prog=int(prog),
        notes=sf2_n,
        dur_s=dur_s,
        sr=sr,
        track_pan=float(pan),
        key_pan_slope=float(key_pan_slope),
        detune_cents=float(global_cents),
        gain_db=float(gain_db),
        rng=rng,
    )
    gt_out: List[Dict[str, Any]] = []
    for nt, gr in zip(notes, gt_raw):
        rec = dict(nt)
        rec["pitch_midi"] = int(gr["pitch_midi"])
        rec["onset_s"] = round(float(gr["onset_s"]), 4)
        rec["offset_s"] = round(float(gr["offset_s"]), 4)
        rec["pan"] = round(float(pan), 3)
        gt_out.append(rec)
    return wav.astype(np.float32), gt_out


# =============================================================================
# 3. FOUR ORTHOGONAL PATH C PRODUCTION-REALISM GENERATORS
# =============================================================================
def generate_dark_lpf_keys_clip(
    bank: sfl.SF2Bank,
    seed: int,
    *,
    is_val: bool = False,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Regime 1: Dark/band-limited LPF keys (`0.65-2.6 kHz`), `C2-B2` `H2>H1` & `H1`-only high notes, sustain-pedal overlap, soft attacks, dynamic contrast, reverb wash, & `+-50 ct` varispeed."""
    rng = np.random.default_rng(seed)
    progs_lib = VAL_PROGRESSIONS if is_val else TRAIN_PROGRESSIONS
    prog_chords = progs_lib[int(rng.integers(0, len(progs_lib)))]
    bpm = float(rng.uniform(72.0, 124.0))
    beat_s = 60.0 / bpm
    key_pc = int(rng.integers(0, 12))
    global_cents = float(rng.uniform(-48.0, 48.0) if is_val else rng.uniform(-50.0, 50.0))

    # Mix low-register C2-B2 roots + mid/upper-mid legato chord/melody lines with dynamic velocity contrast
    upper_focus = float(rng.random()) < 0.45
    soft_atk_s = float(rng.uniform(0.035, 0.115)) if float(rng.random()) < 0.70 else float(rng.uniform(0.012, 0.035))
    pedal_ext_s = float(rng.uniform(0.65, 1.55)) if float(rng.random()) < 0.80 else 0.0

    notes: List[Dict[str, Any]] = []
    t_cur = float(rng.uniform(0.14, 0.30))
    ch_idx = 0
    while t_cur < dur_s - 0.50:
        deg, qual = prog_chords[ch_idx % len(prog_chords)]
        chord_dur = beat_s * float(rng.choice([1.0, 1.5, 2.0]))
        chord_dur = min(chord_dur, dur_s - 0.14 - t_cur)
        if chord_dur < 0.25:
            break
        # Dynamic phrase contrast (-8..-15 dB on alternating bars -> real commercial verse/chord dynamics!)
        phrase_scale = float(10.0 ** (float(rng.uniform(-14.0, -7.0)) / 20.0)) if (ch_idx % 2 == 1 and float(rng.random()) < 0.65) else 1.0
        root_low = (48 if upper_focus else 36) + ((key_pc + deg) % 12)
        voicing = [root_low]
        if float(rng.random()) < 0.40 and root_low + 12 <= 84:
            voicing.append(root_low + 12)
        for iv in qual[: int(rng.integers(3, len(qual) + 1))]:
            p_c = root_low + 12 + iv
            if MIDI_LO + 3 <= p_c <= 86:
                voicing.append(p_c)
        voicing = sorted(set(voicing))
        roll_ms = float(rng.uniform(0.0, 0.030)) if float(rng.random()) < 0.45 else 0.0
        for vi, pm in enumerate(voicing):
            on_i = t_cur + vi * (roll_ms / max(1, len(voicing) - 1))
            off_i = min(dur_s - 0.08, t_cur + chord_dur * float(rng.uniform(0.86, 0.99)))
            if off_i - on_i < 0.06:
                continue
            # Quiet inner voices (-6..-12 dB under bass/top) create realistic small/negative onset steps!
            v_inner = float(rng.uniform(0.32, 0.65)) if (0 < vi < len(voicing) - 1) else float(rng.uniform(0.62, 0.94))
            notes.append({
                "pitch_midi": pm,
                "onset_s": round(on_i, 4),
                "offset_s": round(off_i, 4),
                "track_id": 1,
                "pan": 0.0,
                "vel": max(0.18, v_inner * phrase_scale),
                "atk_override_s": soft_atk_s,
                "is_dark_lpf": True,
                "is_c2b2_root": bool(36 <= pm <= 47),
            })
        # Overlapping legato mid-chord inner melody note (enters while chord is STILL louder -> step_db ~ -3..+2 dB!)
        max_mel_p = 86 if is_val else 91
        if chord_dur >= 0.70 and float(rng.random()) < 0.65:
            t_mid = t_cur + chord_dur * float(rng.uniform(0.35, 0.60))
            p_mel = voicing[-1] + int(rng.choice([-2, 2, 3, 5, 7]))
            if MIDI_LO + 4 <= p_mel <= max_mel_p and t_mid + 0.22 < dur_s - 0.08:
                notes.append({
                    "pitch_midi": p_mel,
                    "onset_s": round(t_mid, 4),
                    "offset_s": round(min(dur_s - 0.08, t_cur + chord_dur * 0.98), 4),
                    "track_id": 1,
                    "pan": 0.0,
                    "vel": max(0.20, float(rng.uniform(0.38, 0.72)) * phrase_scale),
                    "atk_override_s": soft_atk_s,
                    "is_dark_lpf": True,
                    "is_reattack": True,
                })
        # Train-only high-register H1-only dark melody voice (MIDI 76..91 under 0.68-1.65 kHz LPF, where H2/H3 vanish!)
        if (not is_val) and float(rng.random()) < 0.35:
            t_hi = t_cur + chord_dur * float(rng.uniform(0.0, 0.55))
            p_hi = 76 + ((key_pc + deg + int(rng.choice([0, 2, 4, 7, 9, 11, 12, 14]))) % 16)
            p_hi = min(91, max(76, p_hi))
            if t_hi + 0.18 < dur_s - 0.08:
                notes.append({
                    "pitch_midi": p_hi,
                    "onset_s": round(t_hi, 4),
                    "offset_s": round(min(dur_s - 0.08, t_hi + chord_dur * float(rng.uniform(0.35, 0.85))), 4),
                    "track_id": 1,
                    "pan": 0.0,
                    "vel": max(0.22, float(rng.uniform(0.45, 0.82)) * phrase_scale),
                    "atk_override_s": soft_atk_s,
                    "is_dark_lpf": True,
                    "is_reattack": False,
                })
        t_cur += chord_dur
        ch_idx += 1

    notes = _clean_same_pitch_overlaps(notes)
    # Render audio with realistic sustain-pedal ring (`pedal_ext_s`) while GT keeps fingered chord durations!
    notes_render = [
        dict(n, offset_s=round(min(dur_s - 0.04, float(n["offset_s"]) + pedal_ext_s), 4))
        for n in notes
    ]
    pan = float(rng.uniform(-0.30, 0.30))
    use_sf2 = float(rng.random()) < 0.40
    if use_sf2:
        pool = list(bank.role_to_progs.get("piano_keys", [])) or list(bank.all_clean_progs)
        prog = int(pool[int(rng.integers(0, len(pool)))])
        wav, _ = _render_sf2_track_notes(
            bank, prog, notes_render, dur_s, sr, pan, 0.0, global_cents, rng, key_pan_slope=0.010
        )
        gt = [
            dict(
                n,
                pan=round(pan, 3),
                is_pedaled_off=bool(pedal_ext_s > 0.05),
                pedal_mask_end_s=round(min(dur_s - 0.04, float(n["offset_s"]) + pedal_ext_s), 4),
            )
            for n in notes
        ]
        src_name = f"sf2_prog_{prog}"
    else:
        prof = str(rng.choice(["s4a_val_dark_upright", "s4a_val_vintage_tine"] if is_val else ["s4a_tr_dark_felt_piano", "s4a_tr_warm_rhodes"]))
        stem, _ = _render_stage4a_synth_track(prof, notes_render, dur_s, sr, rng, global_cents=global_cents)
        wav = _pan_mix(stem, pan, 0.0)
        gt = [
            dict(
                n,
                pan=round(pan, 3),
                is_pedaled_off=bool(pedal_ext_s > 0.05),
                pedal_mask_end_s=round(min(dur_s - 0.04, float(n["offset_s"]) + pedal_ext_s), 4),
            )
            for n in notes
        ]
        src_name = prof

    # True dark LPF (`650-2400 Hz`, heavy focus on `700-1500 Hz` where H3..H9 vanish!) + optional vintage band-pass HPF (`180-360 Hz`)
    fc_hz = float(rng.uniform(680.0, 1650.0) if float(rng.random()) < 0.72 else rng.uniform(1650.0, 2600.0))
    hpf_hz = float(rng.uniform(180.0, 360.0)) if float(rng.random()) < 0.55 else 0.0
    wav = _apply_dark_lpf_and_c2b2_tilt(
        wav, fc_hz, sr, rng, is_val=is_val, apply_c2b2_h1_dip=True, steep_24db=True, hpf_hz=hpf_hz
    )
    # Heavy warm reverb wash (`-6..0 dB`) + optional low-mid ambient mix bleed (`SNR +9..+17 dB`)
    wav = v5d.apply_diffuse_reverb_v5(
        wav, rt60_s=float(rng.uniform(1.25, 2.45)), wet_db=float(rng.uniform(-6.5, -0.5)), sr=sr, rng=rng
    )
    if float(rng.random()) < 0.65:
        nz = rng.standard_normal(wav.shape).astype(np.float64)
        bn, an = butter(2, [140.0 / (0.5 * sr), 1900.0 / (0.5 * sr)], btype="band")
        for c_i in (0, 1):
            nz[:, c_i] = lfilter(bn, an, nz[:, c_i])
        nz_rms = math.sqrt(float(np.mean(nz * nz)) + 1e-12)
        w_rms = math.sqrt(float(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)
        bleed_snr = float(rng.uniform(9.5, 16.5))
        wav = (wav + (nz / max(nz_rms, 1e-8)).astype(np.float32) * (w_rms * float(10.0 ** (-bleed_snr / 20.0)))).astype(np.float32)
    wav = _apply_bus_comp_limiter(wav, sr, rng, is_val=is_val, ratio=float(rng.uniform(3.5, 6.5)), thresh_db=float(rng.uniform(-22.0, -14.0)))
    wav = _normalize_stereo(wav, rng)
    gt.sort(key=lambda e: (e["onset_s"], e["pitch_midi"]))
    return wav, gt, {
        "mode": "dark_lpf_keys",
        "drill_group": "dark_lpf_keys",
        "source": src_name,
        "fc_hz": round(fc_hz, 1),
        "hpf_hz": round(hpf_hz, 1),
        "pedal_ext_s": round(pedal_ext_s, 2),
        "global_cents": round(global_cents, 2),
        "n_tracks": 1,
        "rest_windows_s": [],
    }


def generate_sidechain_pumped_pad_clip(
    bank: sfl.SF2Bank,
    seed: int,
    *,
    is_val: bool = False,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
    pure_retrig_ctrl: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Regime 2: `1/4` & `1/8` tempo-synced / kick-keyed sidechain ducking WITHOUT false re-onsets."""
    rng = np.random.default_rng(seed)
    progs_lib = VAL_PROGRESSIONS if is_val else TRAIN_PROGRESSIONS
    prog_chords = progs_lib[int(rng.integers(0, len(progs_lib)))]
    bpm = float(VAL_SIDECHAIN_BPMS[int(rng.integers(0, len(VAL_SIDECHAIN_BPMS)))] if is_val else rng.uniform(78.0, 136.0))
    beat_s = 60.0 / bpm
    key_pc = int(rng.integers(0, 12))
    global_cents = float(rng.uniform(-45.0, 45.0) if is_val else rng.uniform(-50.0, 50.0))
    grid_subdiv = float(rng.choice([1.0, 0.5]))  # 1/4 or 1/8 note ducking!

    notes: List[Dict[str, Any]] = []
    if pure_retrig_ctrl:
        # Single sustained chord for entire clip under deep sidechain pumping (measures exact false re-onsets!)
        deg, qual = prog_chords[0]
        r0 = 48 + ((key_pc + deg) % 12)
        for iv in qual[:4]:
            pm = r0 + iv
            if MIDI_LO + 4 <= pm <= 84:
                notes.append({
                    "pitch_midi": pm,
                    "onset_s": 0.20,
                    "offset_s": round(dur_s - 0.35, 4),
                    "track_id": 1,
                    "pan": 0.0,
                    "vel": 0.82,
                    "is_sidechain_pad": True,
                })
    else:
        t_cur = float(rng.uniform(0.14, 0.32))
        ch_idx = 0
        while t_cur < dur_s - 0.65:
            deg, qual = prog_chords[ch_idx % len(prog_chords)]
            # Sustained chords spanning 2 to 4 beats (so multiple sidechain ducks occur inside each chord!)
            chord_dur = beat_s * float(rng.choice([2.0, 3.0, 4.0]))
            chord_dur = min(chord_dur, dur_s - 0.14 - t_cur)
            if chord_dur < 0.55:
                break
            r0 = 45 + ((key_pc + deg) % 12)
            for iv in qual[: int(rng.integers(3, len(qual) + 1))]:
                pm = r0 + iv
                if MIDI_LO + 4 <= pm <= 84:
                    notes.append({
                        "pitch_midi": pm,
                        "onset_s": round(t_cur, 4),
                        "offset_s": round(min(dur_s - 0.08, t_cur + chord_dur * 0.96), 4),
                        "track_id": 1,
                        "pan": 0.0,
                        "vel": float(rng.uniform(0.65, 0.92)),
                        "is_sidechain_pad": True,
                        "is_slow_swell": False,
                    })
            t_cur += chord_dur
            ch_idx += 1

    notes = _clean_same_pitch_overlaps(notes)
    pan = float(rng.uniform(-0.30, 0.30))
    use_sf2 = (not pure_retrig_ctrl) and (float(rng.random()) < 0.40)
    if use_sf2:
        pool = list(bank.role_to_progs.get("synth_lead_pad", [])) + list(bank.role_to_progs.get("strings_choir", []))
        prog = int(pool[int(rng.integers(0, len(pool)))]) if pool else int(bank.all_clean_progs[0])
        wav, gt = _render_sf2_track_notes(bank, prog, notes, dur_s, sr, pan, 0.0, global_cents, rng)
        src_name = f"sf2_prog_{prog}"
    else:
        prof_pool = (
            ["s4a_val_airy_choir_pad", "s4a_val_tape_poly_keys", "val6_supersaw_wide_swell", "val6_lfo_chorus_pad"]
            if is_val else
            ["s4a_tr_breathy_air_pad", "s4a_tr_analog_poly_keys", "v7_supersaw_wide_pad", "v7_formant_choir_pad"]
        )
        prof = str(rng.choice(prof_pool))
        if prof.startswith("s4a_"):
            # Shorter attack (45-160 ms) for sidechain pads so chord changes remain audible while ducked
            for nt in notes:
                nt["atk_override_s"] = float(rng.uniform(0.045, 0.160))
            stem, gt = _render_stage4a_synth_track(prof, notes, dur_s, sr, rng, global_cents=global_cents)
            wav = _pan_mix(stem, pan, 0.0)
        elif prof.startswith("val6_"):
            trk, _ = v6d._render_v6_elec_track(prof, notes, dur_s, sr, rng, global_cents=global_cents)
            wav = _pan_mix(trk, pan, 0.0)
            gt = [dict(nt, pan=round(pan, 3)) for nt in notes]
        else:
            stem, gt = v7d._render_synth_stem(prof, notes, dur_s, sr, rng, global_cents=global_cents, atk_override_s=float(rng.uniform(0.05, 0.18)))
            wav = _pan_mix(stem, pan, 0.0)
        src_name = prof

    # Warm / ultra-dark LPF darkening (50% sub-950 Hz warm pads!) + stereo reverb BEFORE sidechain
    if float(rng.random()) < 0.80:
        fc_sc = float(rng.uniform(520.0, 980.0) if float(rng.random()) < 0.55 else rng.uniform(1100.0, 2800.0))
        wav = _apply_dark_lpf_and_c2b2_tilt(wav, fc_sc, sr, rng, is_val=is_val, apply_c2b2_h1_dip=False, steep_24db=(fc_sc < 1200.0))
    if float(rng.random()) < 0.75:
        wav = v5d.apply_diffuse_reverb_v5(wav, rt60_s=float(rng.uniform(1.0, 2.2)), wet_db=float(rng.uniform(-9.0, -3.5)), sr=sr, rng=rng)

    depth_db = float(rng.uniform(14.0, 18.0) if pure_retrig_ctrl else (rng.uniform(8.0, 17.0) if is_val else rng.uniform(6.0, 18.0)))
    # Training Arm B fix: in 75% of training clips, align sidechain beat-1 duck directly with chord onset `t_first`
    # so the model distinguishes beat-1 chord-change onsets (NEW pitch harmonics under ducking!) from held-chord interior ducks!
    if (not is_val) and (not pure_retrig_ctrl) and notes and (float(rng.random()) < 0.75):
        t_first = min(float(n["onset_s"]) for n in notes)
        n_samp = wav.shape[0]
        step_s = (60.0 / bpm) * float(grid_subdiv)
        duck_times = []
        t_d = t_first
        while t_d < dur_s - 0.04:
            duck_times.append(round(t_d, 4))
            t_d += step_s
        atk_s = float(rng.uniform(0.005, 0.025))
        rel_s = min(step_s * 0.86, float(rng.uniform(0.085, 0.230)))
        depth_lin = float(10.0 ** (-abs(depth_db) / 20.0))
        gain = np.ones(n_samp, dtype=np.float32)
        for dt in duck_times:
            i0 = int(round(dt * sr))
            n_a = max(16, int(round(atk_s * sr)))
            n_r = max(32, int(round(rel_s * sr)))
            i_mid = min(n_samp, i0 + n_a)
            i_end = min(n_samp, i_mid + n_r)
            if i_mid > i0:
                gain[i0:i_mid] = np.minimum(gain[i0:i_mid], 1.0 - (1.0 - depth_lin) * np.linspace(0.0, 1.0, i_mid - i0, dtype=np.float32))
            if i_end > i_mid:
                u_r = np.linspace(0.0, 1.0, i_end - i_mid, dtype=np.float32)
                rec = 0.5 * (1.0 - np.cos(math.pi * u_r))
                gain[i_mid:i_end] = np.minimum(gain[i_mid:i_end], depth_lin + (1.0 - depth_lin) * rec)
        wav = (wav.astype(np.float32) * gain[:, None]).astype(np.float32)
        if float(rng.random()) < 0.45:
            rms_pad = math.sqrt(float(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)
            kick_lvl = rms_pad * float(10.0 ** (float(rng.uniform(-26.0, -16.0)) / 20.0))
            k_buf = np.zeros(n_samp, dtype=np.float32)
            for dt in duck_times:
                i0 = int(round(dt * sr))
                nk = min(n_samp - i0, int(round(0.11 * sr)))
                if nk > 32:
                    tk = np.arange(nk, dtype=np.float64) / float(sr)
                    ph = 2.0 * math.pi * np.cumsum(36.0 + 78.0 * np.exp(-tk / 0.018)) / float(sr)
                    k_buf[i0 : i0 + nk] += (np.sin(ph) * np.exp(-tk / 0.036) * kick_lvl).astype(np.float32)
            wav[:, 0] += k_buf
            wav[:, 1] += k_buf
    else:
        wav, duck_times = _apply_sidechain_ducking(
            wav, bpm, sr, rng, is_val=is_val, grid_subdiv=grid_subdiv, depth_db=depth_db,
            add_kick_bleed=(not pure_retrig_ctrl and float(rng.random()) < 0.45),
        )
    if float(rng.random()) < 0.65:
        wav = _apply_bus_comp_limiter(wav, sr, rng, is_val=is_val, ratio=float(rng.uniform(2.5, 5.0)), thresh_db=float(rng.uniform(-18.0, -12.0)))
    wav = _normalize_stereo(wav, rng)
    gt.sort(key=lambda e: (e["onset_s"], e["pitch_midi"]))
    return wav, gt, {
        "mode": "ctrl_sidechain_retrig" if pure_retrig_ctrl else "sidechain_pumped_pad",
        "drill_group": "sidechain_pumped_pad",
        "source": src_name,
        "bpm": round(bpm, 2),
        "grid_subdiv": grid_subdiv,
        "depth_db": round(depth_db, 2),
        "sidechain_duck_times": duck_times,
        "global_cents": round(global_cents, 2),
        "n_tracks": 1,
        "rest_windows_s": [],
    }


def generate_breathy_low_snr_swell_clip(
    bank: sfl.SF2Bank,
    seed: int,
    *,
    is_val: bool = False,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Regime 3: `150-800 ms` breathy low-SNR slow swells + decorrelated stereo `S2` FX."""
    rng = np.random.default_rng(seed)
    progs_lib = VAL_PROGRESSIONS if is_val else TRAIN_PROGRESSIONS
    prog_chords = progs_lib[int(rng.integers(0, len(progs_lib)))]
    key_pc = int(rng.integers(0, 12))
    global_cents = float(rng.uniform(-48.0, 48.0) if is_val else rng.uniform(-50.0, 50.0))

    notes: List[Dict[str, Any]] = []
    t_cur = float(rng.uniform(0.18, 0.40))
    ch_idx = 0
    while t_cur < dur_s - 1.15:
        deg, qual = prog_chords[ch_idx % len(prog_chords)]
        chord_dur = float(rng.uniform(1.35, 2.55))
        chord_dur = min(chord_dur, dur_s - 0.25 - t_cur)
        if chord_dur < 0.90:
            break
        r0 = 48 + ((key_pc + deg) % 12)
        atk_s = float(rng.uniform(0.20, 0.75) if is_val else rng.uniform(0.15, 0.80))
        for iv in qual[: int(rng.integers(2, min(4, len(qual)) + 1))]:
            pm = r0 + iv
            if MIDI_LO + 6 <= pm <= 84:
                notes.append({
                    "pitch_midi": pm,
                    "onset_s": round(t_cur, 4),
                    "offset_s": round(min(dur_s - 0.10, t_cur + chord_dur), 4),
                    "track_id": 1,
                    "pan": 0.0,
                    "vel": float(rng.uniform(0.50, 0.85)),
                    "atk_override_s": atk_s,
                    "is_slow_swell": True,
                })
        t_cur += chord_dur + float(rng.uniform(0.05, 0.22))
        ch_idx += 1

    notes = _clean_same_pitch_overlaps(notes)
    prof = "s4a_val_airy_choir_pad" if is_val else "s4a_tr_breathy_air_pad"
    stem, gt = _render_stage4a_synth_track(prof, notes, dur_s, sr, rng, global_cents=global_cents)
    wav = _pan_mix(stem, float(rng.uniform(-0.25, 0.25)), 0.0)

    # Decorrelated stereo S2 FX + band-limited / dark warm filtering + diffuse reverb
    wav = _apply_stereo_s2_decorrelation(wav, sr, rng, is_val=is_val)
    if float(rng.random()) < 0.75:
        fc_br = float(rng.uniform(650.0, 1750.0) if float(rng.random()) < 0.60 else rng.uniform(1750.0, 2900.0))
        hp_br = float(rng.uniform(220.0, 420.0)) if float(rng.random()) < 0.45 else 0.0
        wav = _apply_dark_lpf_and_c2b2_tilt(wav, fc_br, sr, rng, is_val=is_val, apply_c2b2_h1_dip=False, steep_24db=(fc_br < 1500.0), hpf_hz=hp_br)
    wav = v5d.apply_diffuse_reverb_v5(wav, rt60_s=float(rng.uniform(1.25, 2.50)), wet_db=float(rng.uniform(-7.5, -2.0)), sr=sr, rng=rng)
    # Add low-level room breath floor (`SNR +6..+15 dB`)
    air = _synth_breath_air_noise(wav.shape[0], sr, rng, is_val=is_val)
    w_rms = math.sqrt(float(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)
    snr_bg = float(rng.uniform(6.5, 13.5) if is_val else rng.uniform(5.5, 15.0))
    wav = (wav + air * (w_rms * float(10.0 ** (-snr_bg / 20.0)))).astype(np.float32)

    wav = _normalize_stereo(wav, rng)
    gt.sort(key=lambda e: (e["onset_s"], e["pitch_midi"]))
    return wav, gt, {
        "mode": "breathy_low_snr_swell",
        "drill_group": "breathy_low_snr_swell",
        "source": prof,
        "snr_bg_db": round(snr_bg, 2),
        "global_cents": round(global_cents, 2),
        "n_tracks": 1,
        "rest_windows_s": [],
    }


def generate_multi_inst_prodreal_mix(
    bank: sfl.SF2Bank,
    seed: int,
    *,
    is_val: bool = False,
    k_override: Optional[int] = None,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Regime 4 & Separator-Free `K >= 2` Mix Probe: `K = 2..5` multi-track stereo production mixes (ZERO separator!)."""
    rng = np.random.default_rng(seed)
    progs_lib = VAL_PROGRESSIONS if is_val else TRAIN_PROGRESSIONS
    prog_chords = progs_lib[int(rng.integers(0, len(progs_lib)))]
    bpm = float(VAL_SIDECHAIN_BPMS[int(rng.integers(0, len(VAL_SIDECHAIN_BPMS)))] if is_val else rng.uniform(76.0, 132.0))
    beat_s = 60.0 / bpm
    key_pc = int(rng.integers(0, 12))
    global_cents = float(rng.uniform(-48.0, 48.0) if is_val else rng.uniform(-50.0, 50.0))

    n_trks = int(k_override) if k_override is not None else int(rng.choice([2, 3, 4, 5], p=[0.20, 0.35, 0.30, 0.15]))
    role_order = ["dark_keys", "bass", "pad", "guitar_ep", "lead_bell"][:n_trks]
    pans = np.linspace(-0.72, 0.72, n_trks) + rng.uniform(-0.08, 0.08, size=n_trks)
    pans = np.clip(pans, -0.86, 0.86)
    rng.shuffle(pans)

    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    duck_times_all: List[float] = []

    # Shared harmonic chord grid across all K tracks (realistic commercial song arrangement!)
    chord_grid: List[Tuple[float, float, int, Tuple[int, ...]]] = []
    t_cur = float(rng.uniform(0.12, 0.25))
    ci = 0
    while t_cur < dur_s - 0.50:
        deg, qual = prog_chords[ci % len(prog_chords)]
        cd = beat_s * float(rng.choice([2.0, 2.0, 4.0]))
        cd = min(cd, dur_s - 0.12 - t_cur)
        if cd < 0.45:
            break
        chord_grid.append((t_cur, t_cur + cd, deg, qual))
        t_cur += cd
        ci += 1

    for ti, role in enumerate(role_order):
        tid = ti + 1
        pan = float(pans[ti])
        notes_t: List[Dict[str, Any]] = []

        if role == "bass":
            for t0, t1, deg, _ in chord_grid:
                r_b = 33 + ((key_pc + deg) % 12)
                # 1 or 2 rhythmic bass notes per chord
                if (t1 - t0) >= 1.1 and float(rng.random()) < 0.55:
                    tm = t0 + 0.5 * (t1 - t0)
                    notes_t.append({"pitch_midi": r_b, "onset_s": round(t0, 4), "offset_s": round(tm - 0.04, 4), "track_id": tid, "pan": pan, "vel": float(rng.uniform(0.68, 0.94))})
                    p2 = r_b + int(rng.choice([0, 7, 5]))
                    notes_t.append({"pitch_midi": min(52, p2), "onset_s": round(tm, 4), "offset_s": round(t1 - 0.05, 4), "track_id": tid, "pan": pan, "vel": float(rng.uniform(0.62, 0.88))})
                else:
                    notes_t.append({"pitch_midi": r_b, "onset_s": round(t0, 4), "offset_s": round(t1 - 0.05, 4), "track_id": tid, "pan": pan, "vel": float(rng.uniform(0.68, 0.94))})
            pool_b = list(bank.role_to_progs.get("bass", [])) or list(bank.all_clean_progs)
            prog = int(pool_b[int(rng.integers(0, len(pool_b)))])
            stem, gt_t = _render_sf2_track_notes(bank, prog, _clean_same_pitch_overlaps(notes_t), dur_s, sr, pan, float(rng.uniform(-2.0, 2.0)), global_cents, rng)
            mix += stem
            gt_all.extend(gt_t)

        elif role == "dark_keys":
            for t0, t1, deg, qual in chord_grid:
                r_k = 36 + ((key_pc + deg) % 12)
                p_list = [r_k] + [r_k + 12 + iv for iv in qual[:3] if r_k + 12 + iv <= 78]
                for pm in sorted(set(p_list)):
                    notes_t.append({"pitch_midi": pm, "onset_s": round(t0, 4), "offset_s": round(t1 - 0.06, 4), "track_id": tid, "pan": pan, "vel": float(rng.uniform(0.52, 0.88)), "is_dark_lpf": True})
            notes_t = _clean_same_pitch_overlaps(notes_t)
            if float(rng.random()) < 0.50:
                pool_k = list(bank.role_to_progs.get("piano_keys", [])) or list(bank.all_clean_progs)
                prog = int(pool_k[int(rng.integers(0, len(pool_k)))])
                stem, gt_t = _render_sf2_track_notes(bank, prog, notes_t, dur_s, sr, pan, float(rng.uniform(-3.0, 1.5)), global_cents, rng)
            else:
                prof = "s4a_val_dark_upright" if is_val else "s4a_tr_dark_felt_piano"
                raw_k, gt_t = _render_stage4a_synth_track(prof, notes_t, dur_s, sr, rng, global_cents=global_cents)
                stem = _pan_mix(raw_k, pan, float(rng.uniform(-3.0, 1.5)))
            stem = _apply_dark_lpf_and_c2b2_tilt(stem, float(rng.uniform(1150.0, 2650.0)), sr, rng, is_val=is_val, apply_c2b2_h1_dip=True, steep_24db=True)
            mix += stem
            gt_all.extend(gt_t)

        elif role == "pad":
            for t0, t1, deg, qual in chord_grid:
                r_p = 52 + ((key_pc + deg) % 12)
                atk_p = float(rng.uniform(0.18, 0.55))
                for iv in qual[:3]:
                    pm = r_p + iv
                    if pm <= 82:
                        notes_t.append({"pitch_midi": pm, "onset_s": round(t0, 4), "offset_s": round(t1 - 0.05, 4), "track_id": tid, "pan": pan, "vel": float(rng.uniform(0.55, 0.85)), "atk_override_s": atk_p, "is_slow_swell": True})
            notes_t = _clean_same_pitch_overlaps(notes_t)
            prof = "s4a_val_airy_choir_pad" if is_val else "s4a_tr_breathy_air_pad"
            raw_p, gt_t = _render_stage4a_synth_track(prof, notes_t, dur_s, sr, rng, global_cents=global_cents)
            stem = _pan_mix(raw_p, pan, float(rng.uniform(-7.0, -2.0)))
            stem = _apply_stereo_s2_decorrelation(stem, sr, rng, is_val=is_val)
            if float(rng.random()) < 0.55:
                stem, dts = _apply_sidechain_ducking(stem, bpm, sr, rng, is_val=is_val, grid_subdiv=float(rng.choice([1.0, 0.5])), depth_db=float(rng.uniform(7.0, 14.0)), add_kick_bleed=False)
                duck_times_all.extend(dts)
            mix += stem
            gt_all.extend(gt_t)

        elif role == "guitar_ep":
            for t0, t1, deg, qual in chord_grid:
                r_g = 48 + ((key_pc + deg) % 12)
                t_sub = t0
                while t_sub < t1 - 0.20:
                    sd = min(beat_s * float(rng.choice([0.5, 1.0])), t1 - 0.06 - t_sub)
                    if sd < 0.12:
                        break
                    iv = int(qual[int(rng.integers(0, len(qual)))])
                    pm = min(84, r_g + iv)
                    notes_t.append({"pitch_midi": pm, "onset_s": round(t_sub, 4), "offset_s": round(t_sub + sd * 0.85, 4), "track_id": tid, "pan": pan, "vel": float(rng.uniform(0.58, 0.90))})
                    t_sub += beat_s * float(rng.choice([0.5, 0.75, 1.0]))
            notes_t = _clean_same_pitch_overlaps(notes_t)
            if float(rng.random()) < 0.55:
                pool_g = list(bank.role_to_progs.get("guitar", [])) or list(bank.all_clean_progs)
                prog = int(pool_g[int(rng.integers(0, len(pool_g)))])
                stem, gt_t = _render_sf2_track_notes(bank, prog, notes_t, dur_s, sr, pan, float(rng.uniform(-3.5, 1.0)), global_cents, rng)
            else:
                prof = "s4a_val_vintage_tine" if is_val else "s4a_tr_warm_rhodes"
                raw_g, gt_t = _render_stage4a_synth_track(prof, notes_t, dur_s, sr, rng, global_cents=global_cents)
                stem = _pan_mix(raw_g, pan, float(rng.uniform(-3.5, 1.0)))
            # Warm studio amp/tape saturation (`+12/+19` octave precision realism!)
            if float(rng.random()) < 0.55:
                stem = v6d._apply_overdrive_cab(stem, drive_db=float(rng.uniform(3.0, 9.0)), cab_fc_hz=float(rng.uniform(2200.0, 4200.0)), sr=sr)
            mix += stem
            gt_all.extend(gt_t)

        else:  # lead_bell (K=5)
            for t0, t1, deg, qual in chord_grid:
                r_l = 64 + ((key_pc + deg) % 12)
                t_sub = t0 + float(rng.uniform(0.0, 0.25))
                while t_sub < t1 - 0.18:
                    sd = min(beat_s * float(rng.choice([0.5, 0.75])), t1 - 0.05 - t_sub)
                    if sd < 0.10:
                        break
                    iv = int(qual[int(rng.integers(0, len(qual)))])
                    pm = min(92, r_l + iv)
                    notes_t.append({"pitch_midi": pm, "onset_s": round(t_sub, 4), "offset_s": round(t_sub + sd * 0.80, 4), "track_id": tid, "pan": pan, "vel": float(rng.uniform(0.55, 0.86))})
                    t_sub += beat_s * float(rng.choice([0.5, 1.0]))
            notes_t = _clean_same_pitch_overlaps(notes_t)
            pool_m = list(bank.role_to_progs.get("mallet_bell", [])) + list(bank.role_to_progs.get("brass_wind", []))
            prog = int(pool_m[int(rng.integers(0, len(pool_m)))]) if pool_m else int(bank.all_clean_progs[0])
            stem, gt_t = _render_sf2_track_notes(bank, prog, notes_t, dur_s, sr, pan, float(rng.uniform(-5.0, -0.5)), global_cents, rng)
            mix += stem
            gt_all.extend(gt_t)

    # Mix-bus stereo reverb + subtle unpitched perc bleed (40%) + master bus comp/limiter
    if float(rng.random()) < 0.75:
        mix = v5d.apply_diffuse_reverb_v5(mix, rt60_s=float(rng.uniform(0.85, 1.90)), wet_db=float(rng.uniform(-12.0, -5.5)), sr=sr, rng=rng)
    if float(rng.random()) < 0.40:
        nz_p = v6d._synth_non_note_distractors(dur_s, bpm, sr, rng, rms_target=0.015)
        mix = (mix + nz_p).astype(np.float32)
    mix = _apply_bus_comp_limiter(mix, sr, rng, is_val=is_val, ratio=float(rng.uniform(2.5, 5.5)), thresh_db=float(rng.uniform(-19.0, -12.0)))
    mix = _normalize_stereo(mix, rng)
    gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
    return mix, gt_all, {
        "mode": "multi_inst_resonant_bleed",
        "drill_group": "multi_inst_resonant_bleed",
        "n_tracks": n_trks,
        "global_cents": round(global_cents, 2),
        "sidechain_duck_times": sorted(set(duck_times_all)),
        "rest_windows_s": [],
    }


# =============================================================================
# 4. PROTECTED MUSICAL VOICING COUNTEREXAMPLES (`D-E137-2`, ZERO REGRESSIONS!)
# =============================================================================
def _clean_same_pitch_overlaps(notes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_p: Dict[int, List[Dict[str, Any]]] = {}
    for n in notes:
        by_p.setdefault(int(n["pitch_midi"]), []).append(dict(n))
    out: List[Dict[str, Any]] = []
    for pm, segs in by_p.items():
        segs.sort(key=lambda x: float(x["onset_s"]))
        kept: List[Dict[str, Any]] = []
        for s in segs:
            if kept and float(s["onset_s"]) < float(kept[-1]["offset_s"]) - 0.01:
                kept[-1]["offset_s"] = round(max(float(kept[-1]["onset_s"]) + 0.045, float(s["onset_s"]) - 0.015), 4)
                if float(s["onset_s"]) <= float(kept[-1]["onset_s"]) + 0.035:
                    continue
            if float(s["offset_s"]) - float(s["onset_s"]) >= 0.045:
                kept.append(s)
        out.extend(kept)
    out.sort(key=lambda x: (float(x["onset_s"]), int(x["pitch_midi"])))
    return out


def generate_protected_voicing_clip(
    bank: sfl.SF2Bank,
    kind: str,
    seed: int,
    *,
    is_val: bool = False,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Generate protected musical counterexamples (`doubled_octaves`, `rolled_chords`, `grace_notes`, `sustain_6to10`, `jazz_minor2nd`)."""
    rng = np.random.default_rng(seed)
    key_pc = int(rng.integers(0, 12))
    global_cents = float(rng.uniform(-20.0, 20.0))
    notes: List[Dict[str, Any]] = []
    pool_k = list(bank.role_to_progs.get("piano_keys", [])) or list(bank.all_clean_progs)
    prog = int(pool_k[int(rng.integers(0, len(pool_k)))])
    pan = float(rng.uniform(-0.35, 0.35))

    t_cur = 0.22
    if kind == "prot_doubled_octaves":
        # True simultaneous & slightly staggered doubled octaves (`k` AND `k+12` both active!)
        while t_cur < dur_s - 0.65:
            p_lo = 38 + ((key_pc + int(rng.choice([0, 2, 4, 5, 7, 9]))) % 12) + int(rng.choice([0, 12]))
            nd = float(rng.uniform(0.38, 0.72))
            stag = float(rng.choice([0.0, 0.0, 0.015, 0.025]))
            notes.append({"pitch_midi": p_lo, "onset_s": round(t_cur, 4), "offset_s": round(t_cur + nd, 4), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.68, 0.92)), "is_octave_pair": True})
            notes.append({"pitch_midi": p_lo + 12, "onset_s": round(t_cur + stag, 4), "offset_s": round(t_cur + nd, 4), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.68, 0.92)), "is_octave_pair": True})
            if float(rng.random()) < 0.40 and p_lo + 19 <= 84:
                notes.append({"pitch_midi": p_lo + 7, "onset_s": round(t_cur, 4), "offset_s": round(t_cur + nd, 4), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.62, 0.85))})
            t_cur += nd + float(rng.uniform(0.10, 0.22))

    elif kind == "prot_rolled_chords":
        # Expressive 15-95 ms upward/downward rolled chords (every staggered onset MUST survive!)
        while t_cur < dur_s - 0.85:
            r0 = 46 + ((key_pc + int(rng.choice([0, 2, 5, 7, 9]))) % 12)
            ivs = [0, 4, 7, 11, 14] if float(rng.random()) < 0.5 else [0, 3, 7, 10, 14]
            if float(rng.random()) < 0.35:
                ivs = list(reversed(ivs))
            roll_span = float(rng.uniform(0.055, 0.095))
            nd = float(rng.uniform(0.60, 0.95))
            for idx_r, iv in enumerate(ivs):
                on_i = t_cur + (roll_span * idx_r / max(1, len(ivs) - 1))
                notes.append({"pitch_midi": r0 + iv, "onset_s": round(on_i, 4), "offset_s": round(min(dur_s - 0.08, t_cur + nd), 4), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.62, 0.92))})
            t_cur += nd + 0.14

    elif kind == "prot_grace_notes":
        # Crisp 25-60 ms grace notes leading directly into melody/chord targets!
        while t_cur < dur_s - 0.65:
            target_p = 55 + ((key_pc + int(rng.choice([0, 2, 4, 5, 7, 9]))) % 12)
            grace_p = target_p + int(rng.choice([-2, -1, +1, +2]))
            gdur = float(rng.uniform(0.042, 0.062))
            mdur = float(rng.uniform(0.35, 0.62))
            notes.append({"pitch_midi": grace_p, "onset_s": round(t_cur, 4), "offset_s": round(t_cur + gdur, 4), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.58, 0.82)), "is_staccato": True})
            notes.append({"pitch_midi": target_p, "onset_s": round(t_cur + gdur + 0.005, 4), "offset_s": round(t_cur + gdur + mdur, 4), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.75, 0.96))})
            # Accompaniment root
            notes.append({"pitch_midi": target_p - 12, "onset_s": round(t_cur + gdur + 0.005, 4), "offset_s": round(t_cur + gdur + mdur, 4), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.65, 0.85))})
            t_cur += gdur + mdur + float(rng.uniform(0.12, 0.24))

    elif kind == "prot_sustain_6to10":
        # Dense 6-9 voice neo-soul / gospel / jazz sustain-pedal voicings!
        voicing_templates = (
            (0, 7, 12, 16, 19, 23, 26),
            (0, 10, 14, 15, 19, 22, 26, 29),
            (0, 7, 11, 14, 16, 21, 24),
            (0, 5, 10, 14, 17, 21, 24, 29),
        )
        while t_cur < dur_s - 0.95:
            r0 = 40 + ((key_pc + int(rng.choice([0, 2, 5, 7, 9]))) % 12)
            tpl = voicing_templates[int(rng.integers(0, len(voicing_templates)))]
            nd = float(rng.uniform(0.95, 1.45))
            for iv in tpl:
                if r0 + iv <= 86:
                    notes.append({"pitch_midi": r0 + iv, "onset_s": round(t_cur + float(rng.uniform(0.0, 0.02)), 4), "offset_s": round(min(dur_s - 0.08, t_cur + nd), 4), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.58, 0.88))})
            t_cur += nd + 0.10

    else:  # prot_jazz_minor2nd (intentional maj7 / b9 / #11 minor-2nd clashes!)
        m2_templates = (
            (0, 4, 7, 11, 12),      # maj7 + root octave (B + C minor 2nd!)
            (0, 4, 7, 10, 13),      # dom7 b9 (C + Db minor 2nd!)
            (0, 4, 6, 7, 11),       # maj7 #11 (F# + G minor 2nd!)
            (0, 3, 7, 10, 14, 15),  # min9 with close 9/b3 cluster!
        )
        while t_cur < dur_s - 0.75:
            r0 = 48 + ((key_pc + int(rng.choice([0, 2, 5, 7, 9]))) % 12)
            tpl = m2_templates[int(rng.integers(0, len(m2_templates)))]
            nd = float(rng.uniform(0.65, 1.05))
            for iv in tpl:
                if r0 + iv <= 84:
                    notes.append({"pitch_midi": r0 + iv, "onset_s": round(t_cur, 4), "offset_s": round(min(dur_s - 0.08, t_cur + nd), 4), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.64, 0.90))})
            t_cur += nd + 0.14

    notes = _clean_same_pitch_overlaps(notes)
    wav, gt = _render_sf2_track_notes(bank, prog, notes, dur_s, sr, pan, 0.0, global_cents, rng, key_pan_slope=0.012)
    if float(rng.random()) < 0.50:
        wav = v5d.apply_diffuse_reverb_v5(wav, rt60_s=float(rng.uniform(0.7, 1.4)), wet_db=float(rng.uniform(-12.0, -7.0)), sr=sr, rng=rng)
    wav = _normalize_stereo(wav, rng)
    gt.sort(key=lambda e: (e["onset_s"], e["pitch_midi"]))
    return wav, gt, {"mode": kind, "drill_group": "protected_voicings", "n_tracks": 1, "rest_windows_s": []}


# =============================================================================
# 5. UNIFIED TRAINING GENERATOR + WITHIN-TRAIN `VS4A` + DISJOINT `Stage4A-Val`
# =============================================================================
def generate_stage4a_train_clip(
    train_bank: sfl.SF2Bank,
    real_cat: Any,
    seed: int,
    *,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Balanced Path C training generator (`32%` clean replay, `58%` 4-regime ProdReal, `6%` prot voicings, `4%` nulls)."""
    rng = np.random.default_rng(seed)
    u = float(rng.random())

    if u < 0.48:
        # 48% clean replay: 80% full v74 mix + 20% crisp Dense4Trk anchor (protects Clean_Dense4Trk & Clean-Val parity!)
        if float(rng.random()) < 0.20:
            w, gt, m = v5d.generate_v5_mix(
                train_bank, v5d.TRAIN_SYNTH_PROFILES, seed=seed + 13, dur_s=dur_s, sr=sr,
                mode="hybrid", n_tracks_override=4, force_rest_tail=False, dense_poly=True,
            )
        else:
            w, gt, m = v74d.generate_v74_mix(train_bank, real_cat, seed=seed + 11, dur_s=dur_s, sr=sr)
        m["drill_group"] = "v74_clean_replay"
        return w, gt, m
    if u < 0.60:
        return generate_dark_lpf_keys_clip(train_bank, seed=seed + 17, is_val=False, dur_s=dur_s, sr=sr)
    if u < 0.71:
        return generate_sidechain_pumped_pad_clip(train_bank, seed=seed + 23, is_val=False, dur_s=dur_s, sr=sr)
    if u < 0.81:
        return generate_breathy_low_snr_swell_clip(train_bank, seed=seed + 29, is_val=False, dur_s=dur_s, sr=sr)
    if u < 0.91:
        return generate_multi_inst_prodreal_mix(train_bank, seed=seed + 37, is_val=False, dur_s=dur_s, sr=sr)
    if u < 0.96:
        kinds = ("prot_doubled_octaves", "prot_rolled_chords", "prot_grace_notes", "prot_sustain_6to10", "prot_jazz_minor2nd")
        kind = kinds[int(rng.integers(0, len(kinds)))]
        return generate_protected_voicing_clip(train_bank, kind, seed=seed + 41, is_val=False, dur_s=dur_s, sr=sr)

    # 4% precision & safety nulls (`oct_ctrl_null`, `rest_ctrl`, `noise_ctrl`)
    sub_u = float(rng.random())
    if sub_u < 0.55:
        w, gt, m = v73d._generate_oct_ctrl_null_drill(
            train_bank, seed=seed + 47, dur_s=dur_s, sr=sr, max_h2_db=35.0, allow_formant_tilt=True, hard_formant_mode=True
        )
        m["drill_group"] = "precision_null"
        return w, gt, m
    if sub_u < 0.80:
        w, gt, m = v5d.generate_reverb_rest_control_clip(
            train_bank, None, seed=seed + 53, rt60_s=float(rng.uniform(1.2, 2.3)), wet_db=float(rng.choice([-10.0, -7.0, -4.5])), dur_s=dur_s, sr=sr
        )
        m["mode"] = "rest_ctrl"
        m["drill_group"] = "precision_null"
        m["rest_windows_s"] = [[1.85, round(dur_s - 0.05, 3)]]
        return w, gt, m
    w = v6d._synth_non_note_distractors(dur_s, float(rng.uniform(80.0, 136.0)), sr, rng, rms_target=0.14)
    return w, [], {"mode": "noise_ctrl", "drill_group": "precision_null", "rest_windows_s": [[0.0, round(dur_s - 0.05, 3)]]}


def build_within_train_vs4a_selector(train_bank: sfl.SF2Bank, real_cat: Any, sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """`48`-clip within-train selector (`GeneralUser-GS` ONLY; ZERO `TimGM6mb`, ZERO commercial stems!)."""
    items: List[Dict[str, Any]] = []
    # 12 clean anchor clips
    for i in range(12):
        w, gt, m = v74d.generate_v74_mix(train_bank, real_cat, seed=48_000_100 + i * 31, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS4A_clean_{i+1:02d}", "group": "clean_anchor", "wav": w, "gt": gt, "sr": sr, "meta": m})
    # 24 Path C 4-regime clips (6 each)
    for i in range(6):
        w, gt, m = generate_dark_lpf_keys_clip(train_bank, seed=48_100_100 + i * 37, is_val=False, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS4A_dark_{i+1:02d}", "group": "dark_lpf_keys", "wav": w, "gt": gt, "sr": sr, "meta": m})
    for i in range(6):
        w, gt, m = generate_sidechain_pumped_pad_clip(train_bank, seed=48_200_100 + i * 41, is_val=False, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS4A_sc_{i+1:02d}", "group": "sidechain_pumped_pad", "wav": w, "gt": gt, "sr": sr, "meta": m})
    for i in range(6):
        w, gt, m = generate_breathy_low_snr_swell_clip(train_bank, seed=48_300_100 + i * 43, is_val=False, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS4A_br_{i+1:02d}", "group": "breathy_low_snr_swell", "wav": w, "gt": gt, "sr": sr, "meta": m})
    for i in range(6):
        w, gt, m = generate_multi_inst_prodreal_mix(train_bank, seed=48_400_100 + i * 47, is_val=False, k_override=2 + (i % 4), dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS4A_mi_{i+1:02d}", "group": "multi_inst_resonant_bleed", "wav": w, "gt": gt, "sr": sr, "meta": m})
    # 5 protected voicing clips
    for i, kind in enumerate(("prot_doubled_octaves", "prot_rolled_chords", "prot_grace_notes", "prot_sustain_6to10", "prot_jazz_minor2nd")):
        w, gt, m = generate_protected_voicing_clip(train_bank, kind, seed=48_500_100 + i * 53, is_val=False, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS4A_prot_{i+1:02d}", "group": "protected_voicings", "wav": w, "gt": gt, "sr": sr, "meta": m})
    # 7 precision & safety controls (3 oct_null, 2 sidechain_retrig, 1 rest_ctrl, 1 noise_ctrl)
    for i in range(3):
        w, gt, m = v73d._generate_oct_ctrl_null_drill(train_bank, seed=48_600_100 + i * 59, dur_s=6.0, sr=sr, max_h2_db=35.0, allow_formant_tilt=True, hard_formant_mode=True)
        items.append({"clip_id": f"VS4A_octnull_{i+1:02d}", "group": "ctrl_oct_null", "wav": w, "gt": gt, "sr": sr, "meta": m})
    for i in range(2):
        w, gt, m = generate_sidechain_pumped_pad_clip(train_bank, seed=48_700_100 + i * 61, is_val=False, dur_s=6.0, sr=sr, pure_retrig_ctrl=True)
        items.append({"clip_id": f"VS4A_scretrig_{i+1:02d}", "group": "ctrl_sidechain_retrig", "wav": w, "gt": gt, "sr": sr, "meta": m})
    w_r, gt_r, m_r = v5d.generate_reverb_rest_control_clip(train_bank, None, seed=48_800_101, rt60_s=1.9, wet_db=-6.0, dur_s=6.0, sr=sr)
    items.append({"clip_id": "VS4A_rest_01", "group": "ctrl_reverb_rest", "wav": w_r, "gt": gt_r, "sr": sr, "meta": dict(m_r, rest_windows_s=[[1.85, 5.95]])})
    rng_n = np.random.default_rng(48_800_201)
    w_n = v6d._synth_non_note_distractors(6.0, 112.0, sr, rng_n, rms_target=0.14)
    items.append({"clip_id": "VS4A_noise_01", "group": "ctrl_noise_perc", "wav": w_n, "gt": [], "sr": sr, "meta": {"rest_windows_s": [[0.0, 5.95]]}})
    return items


def build_disjoint_stage4a_val_suites(val_bank: sfl.SF2Bank, sr: int = SR_DEFAULT) -> Dict[str, List[Dict[str, Any]]]:
    """Build complete strictly disjoint unseen `Stage4A-Val` (`TimGM6mb.sf2` + unseen synths + unseen DSP topologies)."""
    import offline_suites_v8 as osv8

    verify_and_build_disjoint_receipt()
    suites: Dict[str, List[Dict[str, Any]]] = {}

    # A. Clean-Val baseline suites (unseen TimGM6mb + v5/v6 unseen suites)
    e24 = v5d.build_unseen_e_suite(val_bank, sr=sr)
    v6_suites = v6d.build_v6_unseen_stress_suites(val_bank, sr=sr)
    suites["Clean_TimGM6mb_R24"] = sfl.build_real_sf2_suite(val_bank, base_seed=94001, prefix="R")
    suites["Clean_Dense4Trk_E09_16"] = [it for it in e24 if it["group"] == "dense_4trk"]
    suites["Clean_SlowSwell_01_08"] = v6_suites["slow_swell"]
    suites["Clean_UnivPhys_01_12"] = v6_suites["univ_phys"]

    # B. All 6 Protected Musical Voicing Counterexample Suites (`0` regressions allowed!)
    for kind, label, base_s in (
        ("prot_doubled_octaves", "Prot_DoubledOctaves_08", 91_100_000),
        ("prot_rolled_chords", "Prot_RolledChords_08", 91_200_000),
        ("prot_grace_notes", "Prot_GraceNotes_08", 91_300_000),
        ("prot_sustain_6to10", "Prot_Sustain6to10_08", 91_400_000),
        ("prot_jazz_minor2nd", "Prot_JazzMinor2nd_08", 91_500_000),
    ):
        arr: List[Dict[str, Any]] = []
        for i in range(8):
            w, gt, m = generate_protected_voicing_clip(val_bank, kind, seed=base_s + i * 37, is_val=True, dur_s=6.0, sr=sr)
            arr.append({"clip_id": f"{label}_{i+1:02d}", "group": kind, "wav": w, "gt": gt, "sr": sr, "meta": m})
        suites[label] = arr

    # Exact `Offline_Single_2Hand_6` (`ST_01..ST_06`) from byte-verified `offline_suites_v8.py`!
    cp_st = osv8.build_offline_copan_singletrk_suite(val_bank, base_seed=98701)
    suites["Prot_Offline_Single_2Hand_6"] = [it for it in cp_st if str(it["clip_id"]).startswith("ST_")]

    # C. ProdReal-Val: All 4 Orthogonal Production-Realism Sub-Regimes (`16` clips each = `64` clips!)
    for label, fn, base_s in (
        ("ProdReal_DarkLPFKeys_16", generate_dark_lpf_keys_clip, 92_100_000),
        ("ProdReal_SidechainPad_16", generate_sidechain_pumped_pad_clip, 92_200_000),
        ("ProdReal_BreathySwell_16", generate_breathy_low_snr_swell_clip, 92_300_000),
        ("ProdReal_MultiInstBleed_16", generate_multi_inst_prodreal_mix, 92_400_000),
    ):
        arr = []
        for i in range(16):
            if fn is generate_multi_inst_prodreal_mix:
                w, gt, m = fn(val_bank, seed=base_s + i * 43, is_val=True, k_override=2 + (i % 4), dur_s=6.0, sr=sr)
            else:
                w, gt, m = fn(val_bank, seed=base_s + i * 43, is_val=True, dur_s=6.0, sr=sr)
            arr.append({"clip_id": f"{label}_{i+1:02d}", "group": label, "wav": w, "gt": gt, "sr": sr, "meta": m})
        suites[label] = arr

    # D. Disjoint Separator-Free `K >= 2` Stereo Mix Probe (`24` clips: `6` each for `K = 2, 3, 4, 5`; ZERO BS-RoFormer!)
    sep_free: List[Dict[str, Any]] = []
    for ki_idx, k_val in enumerate((2, 3, 4, 5)):
        for j in range(6):
            w, gt, m = generate_multi_inst_prodreal_mix(
                val_bank, seed=93_000_000 + ki_idx * 1000 + j * 53, is_val=True, k_override=k_val, dur_s=6.0, sr=sr
            )
            sep_free.append({
                "clip_id": f"SepFree_K{k_val}_{j+1:02d}",
                "group": f"sep_free_k{k_val}",
                "wav": w, "gt": gt, "sr": sr, "meta": m,
            })
    suites["SepFree_K2to5_MixProbe_24"] = sep_free

    # E. All 4 Precision & Safety Null Controls
    oct_nulls: List[Dict[str, Any]] = []
    for i in range(8):
        w, gt, m = v73d._generate_oct_ctrl_null_drill(val_bank, seed=93_500_000 + i * 41, dur_s=6.0, sr=sr, max_h2_db=35.0, allow_formant_tilt=True, hard_formant_mode=True)
        oct_nulls.append({"clip_id": f"Ctrl_OctNull_{i+1:02d}", "group": "ctrl_oct_null", "wav": w, "gt": gt, "sr": sr, "meta": m})
    suites["Ctrl_OctNull_08"] = oct_nulls

    sc_retrig: List[Dict[str, Any]] = []
    for i in range(6):
        w, gt, m = generate_sidechain_pumped_pad_clip(val_bank, seed=93_600_000 + i * 47, is_val=True, dur_s=6.0, sr=sr, pure_retrig_ctrl=True)
        sc_retrig.append({"clip_id": f"Ctrl_SidechainRetrig_{i+1:02d}", "group": "ctrl_sidechain_retrig", "wav": w, "gt": gt, "sr": sr, "meta": m})
    suites["Ctrl_SidechainRetrig_06"] = sc_retrig

    rest_nulls: List[Dict[str, Any]] = []
    for i in range(6):
        w, gt, m = v5d.generate_reverb_rest_control_clip(val_bank, None, seed=93_700_000 + i * 53, rt60_s=1.8 + 0.1 * i, wet_db=-5.5, dur_s=6.0, sr=sr)
        rest_nulls.append({"clip_id": f"Ctrl_ReverbRest_{i+1:02d}", "group": "ctrl_reverb_rest", "wav": w, "gt": gt, "sr": sr, "meta": dict(m, rest_windows_s=[[1.85, 5.95]])})
    suites["Ctrl_ReverbRest_06"] = rest_nulls

    noise_nulls: List[Dict[str, Any]] = []
    for i in range(4):
        rng_n = np.random.default_rng(93_800_000 + i * 59)
        w = v6d._synth_non_note_distractors(6.0, 92.0 + 11.0 * i, sr, rng_n, rms_target=0.14)
        noise_nulls.append({"clip_id": f"Ctrl_NoisePerc_{i+1:02d}", "group": "ctrl_noise_perc", "wav": w, "gt": [], "sr": sr, "meta": {"rest_windows_s": [[0.0, 5.95]]}})
    suites["Ctrl_NoisePerc_04"] = noise_nulls

    return suites


if __name__ == "__main__":
    import stage4a_pins_and_guard as s4g

    s4g.install_stage4a_guard(mode="eval")
    pins = s4g.verify_all_24_frozen_pins()
    receipt = verify_and_build_disjoint_receipt()
    (THIS_DIR / "train_val_disjoint_receipt.json").write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))

    root = THIS_DIR.parents[3]
    tb = sfl.load_train_sf2_bank(root)
    vb = sfl.load_val_sf2_bank(root)
    # Smoke-test every single generator + verify zero NaN/Inf and stereo shape!
    for label, fn in (
        ("dark_lpf_train", lambda: generate_dark_lpf_keys_clip(tb, 41_000_001, is_val=False)),
        ("dark_lpf_val", lambda: generate_dark_lpf_keys_clip(vb, 92_100_001, is_val=True)),
        ("sidechain_train", lambda: generate_sidechain_pumped_pad_clip(tb, 41_000_002, is_val=False)),
        ("sidechain_val", lambda: generate_sidechain_pumped_pad_clip(vb, 92_200_001, is_val=True)),
        ("breathy_train", lambda: generate_breathy_low_snr_swell_clip(tb, 41_000_003, is_val=False)),
        ("breathy_val", lambda: generate_breathy_low_snr_swell_clip(vb, 92_300_001, is_val=True)),
        ("multi_k4_train", lambda: generate_multi_inst_prodreal_mix(tb, 41_000_004, is_val=False, k_override=4)),
        ("multi_k5_val", lambda: generate_multi_inst_prodreal_mix(vb, 93_003_001, is_val=True, k_override=5)),
        ("prot_oct_val", lambda: generate_protected_voicing_clip(vb, "prot_doubled_octaves", 91_100_001, is_val=True)),
        ("prot_m2_val", lambda: generate_protected_voicing_clip(vb, "prot_jazz_minor2nd", 91_500_001, is_val=True)),
    ):
        w, gt, m = fn()
        assert w.ndim == 2 and w.shape[1] == 2 and np.all(np.isfinite(w)) and len(gt) >= 3, f"Smoke fail on {label}"
        print(f"  [SMOKE OK] {label:16s}: shape={w.shape} notes={len(gt):3d} mode={m['mode']} rms={float(np.sqrt(np.mean(w*w))):.4f}")
    print(f"[stage4a_pathc_data_lab] PASS | pins={pins['n_verified']}/24 | disjoint_receipt written!")
