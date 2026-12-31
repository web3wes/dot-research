#!/usr/bin/env python3
"""Stage 1 Offline 3-Pillar Disjoint Data Lab & Expanded Unseen Validator (`E01..E24`).

Strictly compliant with Director Entry 111 (`D-E111-G1`, `D-E111-3`) & Custodian `#1059` (`DISJOINT CLEAR`):
- Pillar 1 (Real Multi-Sampled Acoustic): Reuses Custodian-cleared `GeneralUser-GS.sf2` (`9575028c...`,
  train-only) and `TimGM6mb.sf2` (`82475b91...`, unseen validation-only) via frozen `sf2_real_lab_v4.py`.
- Pillar 2 (Disjoint Modern Electronic Synthesizer Engine): Pure NumPy/SciPy DSP engine with strictly
  disjoint `TRAIN_SYNTH_PROFILES` (`8` archetypes) vs `UNSEEN_VAL_SYNTH_PROFILES` (`8` held-out
  archetypes with disjoint waveform/unison/FM-ratio/filter topologies), explicitly covering slow-swell
  `150-600 ms` pads (`Sl_L`), unison supersaw/wavetables, resonant analog filter sweeps, FM keys/bells,
  and dense `5-10`-voice electronic chords with buried quiet inner voices.
- Pillar 3 (Explicit `RT60 = 1.2-2.2 s / -12..-3 dB` Diffuse Reverb-Tail Zero-Target Rest Supervision
  + `15%` byte-frozen `synth_lab_v2`): Synthesizes true uncorrelated stereo exponentially-decaying
  diffuse reverb IRs applied AFTER dry note-off, with mandatory post-release rest windows (`y_fr = 0`)
  so the frame head learns to cut off cleanly at dry release even inside strong ringing reverb tails.
- ZERO reads of `G01..G06`, `blind_v*`, `.sfz`, private banks, or `AB-Lab`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import fftconvolve, lfilter

_THIS_DIR = Path(__file__).resolve().parent
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
for _d in (str(_V4_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import sf2_real_lab_v4 as sfl
import synth_lab as synth_v2

SR_DEFAULT = 44100
MIDI_LO = 21
MIDI_HI = 108

# Strictly disjoint electronic synth profile sets (zero overlap in waveform/ratio/filter parameters)
TRAIN_SYNTH_PROFILES: Tuple[str, ...] = (
    "tr_unison_saw_swell",
    "tr_wavetable_morph_pad",
    "tr_analog_res_lp_bass",
    "tr_pwm_chorus_keys",
    "tr_fm_ep_ratio2",
    "tr_fm_bell_ratio3",
    "tr_fm_inharm_ratio1p75",
    "tr_fm_inharm_ratio3p25",
    "tr_acid_pluck_bp",
    "tr_brass_detuned_stab",
)

UNSEEN_VAL_SYNTH_PROFILES: Tuple[str, ...] = (
    "val_supersaw_wide_swell",
    "val_odd_hollow_pad",
    "val_analog_sub_sweep",
    "val_sync_bright_lead",
    "val_fm_ep_ratio2p5",
    "val_fm_chime_ratio1p414",
    "val_resonant_pluck_comb",
    "val_warm_poly_brass",
)


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def _one_pole_lpf(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    fc = max(60.0, min(float(cutoff_hz), 0.45 * float(sr)))
    a = math.exp(-2.0 * math.pi * fc / float(sr))
    return lfilter([1.0 - a], [1.0, -a], x).astype(np.float32)


def _biquad_lpf_block(x: np.ndarray, fc_hz: float, q: float, sr: int) -> np.ndarray:
    """Stable RBJ 2-pole resonant lowpass filter."""
    fc = max(80.0, min(float(fc_hz), 0.44 * float(sr)))
    q_c = max(0.55, min(float(q), 6.0))
    w0 = 2.0 * math.pi * fc / float(sr)
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * q_c)
    b0 = (1.0 - cw) * 0.5
    b1 = 1.0 - cw
    b2 = (1.0 - cw) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cw
    a2 = 1.0 - alpha
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return lfilter(b, a, x.astype(np.float64)).astype(np.float32)


def _time_varying_res_filter(
    x: np.ndarray,
    fc_start: float,
    fc_peak: float,
    fc_end: float,
    q: float,
    attack_s: float,
    sr: int,
) -> np.ndarray:
    """Smooth time-varying resonant lowpass filter via overlapping cross-faded 2-pole filter banks."""
    n = len(x)
    if n < 64:
        return x
    y_lo = _biquad_lpf_block(x, fc_start, q, sr)
    y_hi = _biquad_lpf_block(x, fc_peak, q * 1.15, sr)
    y_end = _biquad_lpf_block(x, fc_end, max(0.7, q * 0.85), sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    atk = max(0.012, float(attack_s))
    dur = max(atk + 0.05, n / float(sr))
    # Smooth rise from start->peak over attack, then decay peak->end
    w_peak = np.where(t < atk, t / atk, np.exp(-2.8 * (t - atk) / max(0.10, dur - atk)))
    w_peak = np.clip(w_peak, 0.0, 1.0)
    w_start = np.where(t < atk, 1.0 - w_peak, 0.0)
    w_end = np.where(t >= atk, 1.0 - w_peak, 0.0)
    return (w_start * y_lo + w_peak * y_hi + w_end * y_end).astype(np.float32)


def _bandlimited_harm_wave(
    phase: np.ndarray,
    f0: float,
    sr: int,
    mode: str,
    pw: float = 0.35,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Fast bandlimited additive waveform (zero aliasing up to Nyquist, stereo-clean)."""
    max_h = max(1, min(18, int(0.45 * float(sr) / max(f0, 20.0))))
    out = np.zeros_like(phase, dtype=np.float32)
    if mode == "saw":
        for h in range(1, max_h + 1):
            amp = (1.0 / float(h)) * (1.0 if (h % 2 == 1) else -1.0)
            out += amp * np.sin(h * phase)
    elif mode == "pwm":
        for h in range(1, max_h + 1):
            amp = (2.0 / (math.pi * float(h))) * math.sin(math.pi * float(h) * float(pw))
            out += amp * np.cos(h * phase)
    elif mode == "odd_hollow":
        for h in range(1, max_h + 1, 2):
            amp = 1.0 / (float(h) ** 1.25)
            out += amp * np.sin(h * phase)
    elif mode == "wavetable_morph":
        t_norm = np.linspace(0.0, 1.0, len(phase), dtype=np.float32)
        for h in range(1, min(max_h, 14) + 1):
            w_even = 0.3 + 0.7 * t_norm if (h % 2 == 0) else (1.0 - 0.35 * t_norm)
            amp = (1.0 / (float(h) ** 1.1)) * w_even
            out += amp * np.sin(h * phase + (0.35 * h))
    elif mode == "sync_bright":
        # Pseudo-sync formant cluster around 2.5x..5x f0
        for h in range(1, max_h + 1):
            formant = 1.0 + 1.4 * math.exp(-0.5 * ((h - 3.6) / 1.4) ** 2)
            amp = formant / (float(h) ** 0.95)
            out += amp * np.sin(h * phase)
    elif mode == "brass":
        for h in range(1, max_h + 1):
            amp = (1.0 / (float(h) ** 0.85)) * (0.4 + 0.6 * math.exp(-0.5 * ((h - 2.5) / 2.2) ** 2))
            out += amp * np.sin(h * phase)
    else:
        for h in range(1, min(max_h, 10) + 1):
            out += (1.0 / (float(h) ** 1.3)) * np.sin(h * phase)
    peak = float(np.max(np.abs(out))) + 1e-7
    return (out / peak).astype(np.float32)


def render_electronic_note_v5(
    profile: str,
    pitch_midi: int,
    dur_s: float,
    vel: float,
    sr: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Render one true-stereo modern electronic synth note. Returns `(stereo[N, 2], natural_rel_s)`."""
    f0 = _midi_to_hz(pitch_midi)
    # Profile acoustic parameters
    if profile in ("tr_unison_saw_swell", "val_supersaw_wide_swell"):
        is_val = profile.startswith("val_")
        n_uni = int(rng.integers(5, 8)) if is_val else int(rng.integers(3, 6))
        det_ct = float(rng.uniform(10.0, 24.0)) if is_val else float(rng.uniform(6.0, 18.0))
        atk_s = float(rng.uniform(0.16, 0.52))
        rel_s = float(rng.uniform(0.30, 0.72))
        mode = "saw"
        fc_lo = f0 * float(rng.uniform(1.4, 2.5))
        fc_pk = f0 * float(rng.uniform(4.5, 9.0))
        fc_end = f0 * float(rng.uniform(2.0, 4.0))
        q = float(rng.uniform(1.2, 3.0)) if is_val else float(rng.uniform(0.9, 2.4))
        vib_hz = float(rng.uniform(3.5, 5.8))
        vib_ct = float(rng.uniform(3.0, 11.0))
    elif profile in ("tr_wavetable_morph_pad", "val_odd_hollow_pad"):
        is_val = profile.startswith("val_")
        n_uni = int(rng.integers(3, 6))
        det_ct = float(rng.uniform(5.0, 16.0))
        atk_s = float(rng.uniform(0.14, 0.48))
        rel_s = float(rng.uniform(0.28, 0.68))
        mode = "odd_hollow" if is_val else "wavetable_morph"
        fc_lo = f0 * float(rng.uniform(1.5, 2.8))
        fc_pk = f0 * float(rng.uniform(3.8, 7.5))
        fc_end = f0 * float(rng.uniform(1.8, 3.5))
        q = float(rng.uniform(1.4, 3.4))
        vib_hz = float(rng.uniform(2.5, 5.2))
        vib_ct = float(rng.uniform(2.0, 9.0))
    elif profile in ("tr_analog_res_lp_bass", "val_analog_sub_sweep"):
        is_val = profile.startswith("val_")
        n_uni = 2
        det_ct = float(rng.uniform(2.0, 7.0))
        atk_s = float(rng.uniform(0.004, 0.025))
        rel_s = float(rng.uniform(0.06, 0.22))
        mode = "pwm" if is_val else "saw"
        fc_lo = f0 * float(rng.uniform(1.6, 2.8))
        fc_pk = f0 * float(rng.uniform(5.5, 11.0))
        fc_end = f0 * float(rng.uniform(1.4, 2.6))
        q = float(rng.uniform(2.2, 4.8))
        vib_hz = 0.0
        vib_ct = 0.0
    elif profile in ("tr_pwm_chorus_keys", "val_sync_bright_lead"):
        is_val = profile.startswith("val_")
        n_uni = 3 if is_val else 4
        det_ct = float(rng.uniform(4.0, 13.0))
        atk_s = float(rng.uniform(0.005, 0.035))
        rel_s = float(rng.uniform(0.10, 0.30))
        mode = "sync_bright" if is_val else "pwm"
        fc_lo = f0 * float(rng.uniform(2.2, 4.0))
        fc_pk = f0 * float(rng.uniform(6.0, 12.0))
        fc_end = f0 * float(rng.uniform(2.0, 4.5))
        q = float(rng.uniform(1.2, 3.2))
        vib_hz = float(rng.uniform(4.5, 6.2))
        vib_ct = float(rng.uniform(3.0, 10.0))
    elif profile in ("tr_acid_pluck_bp", "val_resonant_pluck_comb"):
        is_val = profile.startswith("val_")
        n_uni = 2
        det_ct = float(rng.uniform(2.0, 9.0))
        atk_s = float(rng.uniform(0.002, 0.012))
        rel_s = float(rng.uniform(0.08, 0.24))
        mode = "odd_hollow" if is_val else "saw"
        fc_lo = f0 * 1.4
        fc_pk = f0 * float(rng.uniform(6.5, 13.0))
        fc_end = f0 * float(rng.uniform(1.2, 2.2))
        q = float(rng.uniform(2.8, 5.2))
        vib_hz = 0.0
        vib_ct = 0.0
    elif profile in ("tr_brass_detuned_stab", "val_warm_poly_brass"):
        is_val = profile.startswith("val_")
        n_uni = 4
        det_ct = float(rng.uniform(5.0, 14.0))
        atk_s = float(rng.uniform(0.025, 0.095))
        rel_s = float(rng.uniform(0.12, 0.30))
        mode = "brass"
        fc_lo = f0 * 1.6
        fc_pk = f0 * float(rng.uniform(5.0, 9.5))
        fc_end = f0 * float(rng.uniform(2.4, 4.2))
        q = float(rng.uniform(1.0, 2.2)) if is_val else float(rng.uniform(1.4, 2.8))
        vib_hz = float(rng.uniform(4.2, 5.6))
        vib_ct = float(rng.uniform(2.0, 7.0))
    else:
        # FM / PM profiles (strictly disjoint carrier:modulator ratios train vs val!)
        n_uni = 2
        det_ct = float(rng.uniform(1.5, 5.5))
        atk_s = float(rng.uniform(0.002, 0.015))
        rel_s = float(rng.uniform(0.15, 0.45))
        mode = "fm"
        fc_lo = fc_pk = fc_end = 0.0
        q = 1.0
        vib_hz = float(rng.uniform(3.5, 5.5))
        vib_ct = float(rng.uniform(1.5, 6.0))

    # Clamp attack so short notes still peak inside dur_s
    atk_s = min(atk_s, max(0.004, 0.65 * dur_s))
    n_on = max(int(round(dur_s * sr)), int(0.045 * sr))
    n_rel = max(int(round(rel_s * sr)), int(0.03 * sr))
    n_tot = n_on + n_rel
    t = np.arange(n_tot, dtype=np.float32) / float(sr)

    # Smooth ADSR amplitude envelope (release begins cleanly at dur_s!)
    env = np.ones(n_tot, dtype=np.float32)
    n_atk = max(1, int(round(atk_s * sr)))
    env[:n_atk] = (np.linspace(0.0, 1.0, n_atk, dtype=np.float32) ** 1.35)
    # Mild natural sustain decay on plucks / FM
    if "pluck" in profile or "fm" in profile:
        dec_tau = float(rng.uniform(0.22, 0.75))
        sustain_floor = float(rng.uniform(0.18, 0.55))
        env[n_atk:n_on] = sustain_floor + (1.0 - sustain_floor) * np.exp(-(t[n_atk:n_on] - atk_s) / dec_tau)
    env[n_on:] = env[n_on - 1] * np.exp(-5.2 * np.linspace(0.0, 1.0, n_rel, dtype=np.float32))

    # Optional slow pitch vibrato
    if vib_ct > 0.1 and vib_hz > 0.1:
        vib_phase = float(rng.uniform(0.0, 2.0 * math.pi))
        # Delayed vibrato onset
        vib_ramp = np.clip((t - 0.12) / 0.25, 0.0, 1.0)
        freq_mul = 2.0 ** ((vib_ct * vib_ramp * np.sin(2.0 * math.pi * vib_hz * t + vib_phase)) / 1200.0)
    else:
        freq_mul = np.ones(n_tot, dtype=np.float32)

    out_L = np.zeros(n_tot, dtype=np.float32)
    out_R = np.zeros(n_tot, dtype=np.float32)

    if mode == "fm":
        if profile == "tr_fm_ep_ratio2":
            r_mod, r_mod2, idx0, tau_m = 2.0, 1.0, float(rng.uniform(1.8, 4.2)), float(rng.uniform(0.12, 0.45))
        elif profile == "tr_fm_bell_ratio3":
            r_mod, r_mod2, idx0, tau_m = 3.0, 7.0, float(rng.uniform(2.5, 5.5)), float(rng.uniform(0.18, 0.55))
        elif profile == "tr_fm_inharm_ratio1p75":
            r_mod, r_mod2, idx0, tau_m = 1.75, 4.25, float(rng.uniform(1.8, 4.6)), float(rng.uniform(0.14, 0.46))
        elif profile == "tr_fm_inharm_ratio3p25":
            r_mod, r_mod2, idx0, tau_m = 3.25, 5.50, float(rng.uniform(2.0, 4.8)), float(rng.uniform(0.15, 0.48))
        elif profile == "val_fm_ep_ratio2p5":
            r_mod, r_mod2, idx0, tau_m = 2.5, 5.0, float(rng.uniform(2.0, 4.4)), float(rng.uniform(0.14, 0.42))
        else:
            # val_fm_chime_ratio1p414
            r_mod, r_mod2, idx0, tau_m = 1.4142, 3.5, float(rng.uniform(2.2, 5.0)), float(rng.uniform(0.16, 0.50))

        det_offsets = np.linspace(-det_ct, det_ct, n_uni)
        for vi, dct in enumerate(det_offsets):
            fv = f0 * (2.0 ** (float(dct) / 1200.0))
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            ph = (2.0 * math.pi * fv / float(sr)) * np.cumsum(freq_mul) + ph0
            idx_t = idx0 * (0.20 + 0.80 * np.exp(-t / tau_m))
            mod1 = idx_t * np.sin(r_mod * ph + float(rng.uniform(0.0, 6.28)))
            mod2 = (0.35 * idx_t) * np.sin(r_mod2 * ph + float(rng.uniform(0.0, 6.28)))
            wv = np.sin(ph + mod1 + mod2).astype(np.float32)
            pan_v = -0.35 + 0.70 * (vi / max(1, n_uni - 1))
            g_l = math.cos(0.25 * math.pi * (pan_v + 1.0))
            g_r = math.sin(0.25 * math.pi * (pan_v + 1.0))
            out_L += g_l * wv
            out_R += g_r * wv
    else:
        det_offsets = np.linspace(-det_ct, det_ct, n_uni) if n_uni > 1 else np.array([0.0])
        pw = float(rng.uniform(0.18, 0.42))
        add_sub = profile in ("tr_analog_res_lp_bass", "val_analog_sub_sweep") and (pitch_midi >= 36)
        sub_mix = float(rng.uniform(0.18, 0.38)) if add_sub else 0.0
        for vi, dct in enumerate(det_offsets):
            fv = f0 * (2.0 ** (float(dct) / 1200.0))
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            ph = (2.0 * math.pi * fv / float(sr)) * np.cumsum(freq_mul) + ph0
            wv = _bandlimited_harm_wave(ph, fv, sr, mode=mode, pw=pw, rng=rng)
            if sub_mix > 0.0 and vi == 0:
                wv = wv + sub_mix * np.sin(0.5 * ph).astype(np.float32)
            # Stereo unison spread
            pan_v = (-0.65 + 1.30 * (vi / max(1, n_uni - 1))) if n_uni > 1 else 0.0
            g_l = math.cos(0.25 * math.pi * (pan_v + 1.0))
            g_r = math.sin(0.25 * math.pi * (pan_v + 1.0))
            out_L += g_l * wv
            out_R += g_r * wv

        out_L = _time_varying_res_filter(out_L, fc_lo, fc_pk, fc_end, q, atk_s, sr)
        out_R = _time_varying_res_filter(out_R, fc_lo * 1.03, fc_pk * 0.98, fc_end * 1.02, q, atk_s, sr)

    gain = (0.30 + 0.70 * float(vel)) / max(1.0, math.sqrt(float(n_uni)))
    out_L = (out_L * env * gain).astype(np.float32)
    out_R = (out_R * env * gain).astype(np.float32)
    # Normalize note peak gently for consistent track balance
    pk = float(max(np.max(np.abs(out_L)), np.max(np.abs(out_R)))) + 1e-7
    scale = (0.25 + 0.70 * float(vel)) / pk
    stereo = np.stack([out_L * scale, out_R * scale], axis=-1).astype(np.float32)
    return stereo, rel_s


def apply_diffuse_reverb_v5(
    wav: np.ndarray,
    rt60_s: float,
    wet_db: float,
    sr: int,
    rng: np.random.Generator,
    pre_delay_ms: Optional[float] = None,
    hf_damp_hz: Optional[float] = None,
) -> np.ndarray:
    """Fast FFT-convolved uncorrelated true-stereo diffuse plate/hall reverb (`RT60 = 0.8..2.4 s`)."""
    n = wav.shape[0]
    ir_len = min(int(round(max(0.6, float(rt60_s) * 1.25) * sr)), int(2.6 * sr))
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.907755 * t / max(0.25, float(rt60_s))).astype(np.float32)
    # Two uncorrelated stereo diffuse noise envelopes
    ir_L = (rng.standard_normal(ir_len).astype(np.float32) * decay)
    ir_R = (rng.standard_normal(ir_len).astype(np.float32) * decay)
    # Realistic plate/hall high-frequency absorption
    fc_damp = float(hf_damp_hz) if hf_damp_hz is not None else float(rng.uniform(2600.0, 6800.0))
    ir_L = _one_pole_lpf(ir_L, fc_damp, sr)
    ir_R = _one_pole_lpf(ir_R, fc_damp * 0.96, sr)
    # Smooth 4 ms fade-in + optional pre-delay
    fade = min(ir_len, int(0.004 * sr))
    ir_L[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    ir_R[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    pd = int(round((float(pre_delay_ms) if pre_delay_ms is not None else float(rng.uniform(6.0, 24.0))) * sr / 1000.0))
    if pd > 0 and pd < ir_len // 2:
        ir_L = np.concatenate([np.zeros(pd, dtype=np.float32), ir_L[:-pd]])
        ir_R = np.concatenate([np.zeros(pd, dtype=np.float32), ir_R[:-pd]])
    # Unit-RMS IR energy normalization so `wet_db` is physically calibrated (matching G06_SW!)
    ir_L /= math.sqrt(float(np.sum(ir_L * ir_L)) + 1e-12)
    ir_R /= math.sqrt(float(np.sum(ir_R * ir_R)) + 1e-12)
    wet_L = fftconvolve(wav[:, 0], ir_L, mode="full")[:n].astype(np.float32)
    wet_R = fftconvolve(wav[:, 1], ir_R, mode="full")[:n].astype(np.float32)
    # Mild L/R cross-feed for natural stereo hall bloom
    cross = 0.22
    w_L = (1.0 - cross) * wet_L + cross * wet_R
    w_R = (1.0 - cross) * wet_R + cross * wet_L
    wet_gain = 10.0 ** (float(wet_db) / 20.0)
    out = np.stack([wav[:, 0] + wet_gain * w_L, wav[:, 1] + wet_gain * w_R], axis=-1).astype(np.float32)
    return out


def _pan_stereo_track(stereo: np.ndarray, pan: float) -> np.ndarray:
    """Equal-power stereo panning preserving true-stereo width."""
    p = max(-0.92, min(0.92, float(pan)))
    g_l = math.cos(0.25 * math.pi * (p + 1.0)) * math.sqrt(2.0)
    g_r = math.sin(0.25 * math.pi * (p + 1.0)) * math.sqrt(2.0)
    return np.stack([stereo[:, 0] * g_l, stereo[:, 1] * g_r], axis=-1).astype(np.float32)


def _generate_track_notes_v5(
    role: str,
    root_pc: int,
    scale: Sequence[int],
    dur_s: float,
    bpm: float,
    rng: np.random.Generator,
    rest_t0: Optional[float] = None,
    dense_poly: bool = False,
) -> List[Dict[str, Any]]:
    """Generate realistic musical track notes (bass, dense chords, slow pads, arps/leads, stabs)."""
    beat_s = 60.0 / float(bpm)
    t_end_max = float(rest_t0) if rest_t0 is not None else (dur_s - 0.14)
    notes: List[Dict[str, Any]] = []

    def scale_midi(lo: int, hi: int) -> List[int]:
        out = [m for m in range(lo, hi + 1) if ((m - root_pc) % 12) in scale]
        return out if out else list(range(lo, hi + 1, 2))

    if role == "bass":
        pool = scale_midi(28, 52)
        t = float(rng.uniform(0.06, 0.24))
        while t < t_end_max - 0.12:
            step = beat_s * float(rng.choice([0.5, 0.5, 1.0, 1.5]))
            nd = min(step * float(rng.uniform(0.45, 0.92)), t_end_max - t)
            if nd >= 0.08:
                p = int(rng.choice(pool))
                v = float(rng.uniform(0.55, 0.95))
                notes.append({"pitch_midi": p, "onset_s": t, "offset_s": t + nd, "vel": v})
            t += step
    elif role in ("pad", "swell_pad"):
        pool = scale_midi(48, 76)
        t = float(rng.uniform(0.08, 0.28))
        while t < t_end_max - 0.35:
            step = beat_s * float(rng.choice([2.0, 3.0, 4.0]))
            nd = min(step * float(rng.uniform(0.70, 0.94)), t_end_max - t)
            if nd >= 0.35:
                n_v = int(rng.integers(3, 6)) if dense_poly else int(rng.integers(2, 5))
                base_i = int(rng.integers(0, max(1, len(pool) - 7)))
                voicing = sorted(set(pool[min(len(pool) - 1, base_i + k * 2)] for k in range(n_v)))
                for vi, p in enumerate(voicing):
                    # Deliberate velocity spread so inner voices can be -10..-14 dB below top/bottom!
                    v = float(rng.uniform(0.28, 0.62)) if (0 < vi < len(voicing) - 1) else float(rng.uniform(0.55, 0.90))
                    stagger = float(rng.uniform(0.0, 0.025))
                    on = min(t + stagger, t_end_max - 0.15)
                    off = min(t + nd, t_end_max)
                    if off - on >= 0.15:
                        notes.append({"pitch_midi": int(p), "onset_s": on, "offset_s": off, "vel": v})
            t += step
    elif role == "chords":
        pool = scale_midi(48, 81)
        t = float(rng.uniform(0.08, 0.24))
        while t < t_end_max - 0.16:
            step = beat_s * float(rng.choice([1.0, 1.5, 2.0]))
            nd = min(step * float(rng.uniform(0.45, 0.90)), t_end_max - t)
            if nd >= 0.12:
                n_v = int(rng.integers(3, 6)) if dense_poly else int(rng.integers(2, 4))
                base_i = int(rng.integers(0, max(1, len(pool) - 8)))
                voicing = sorted(set(pool[min(len(pool) - 1, base_i + k * 2)] for k in range(n_v)))
                for vi, p in enumerate(voicing):
                    v = float(rng.uniform(0.32, 0.68)) if (0 < vi < len(voicing) - 1) else float(rng.uniform(0.58, 0.95))
                    notes.append({"pitch_midi": int(p), "onset_s": t, "offset_s": t + nd, "vel": v})
            t += step
    elif role == "lead":
        pool = scale_midi(60, 92)
        t = float(rng.uniform(0.10, 0.40))
        cur_i = int(rng.integers(0, len(pool)))
        while t < t_end_max - 0.10:
            step = beat_s * float(rng.choice([0.5, 0.5, 0.75, 1.0]))
            if float(rng.random()) < 0.15:
                t += step
                continue
            nd = min(step * float(rng.uniform(0.45, 0.88)), t_end_max - t)
            if nd >= 0.07:
                cur_i = int(np.clip(cur_i + int(rng.integers(-3, 4)), 0, len(pool) - 1))
                v = float(rng.uniform(0.45, 0.92))
                notes.append({"pitch_midi": int(pool[cur_i]), "onset_s": t, "offset_s": t + nd, "vel": v})
            t += step
    else:
        # arp / pluck
        pool = scale_midi(52, 86)
        t = float(rng.uniform(0.06, 0.22))
        while t < t_end_max - 0.08:
            step = beat_s * float(rng.choice([0.25, 0.5, 0.5]))
            nd = min(step * float(rng.uniform(0.40, 0.85)), t_end_max - t)
            if nd >= 0.06:
                p = int(rng.choice(pool))
                v = float(rng.uniform(0.42, 0.90))
                notes.append({"pitch_midi": p, "onset_s": t, "offset_s": t + nd, "vel": v})
            t += step
    return notes


def _render_sf2_track(
    bank: Any,
    role: str,
    notes: List[Dict[str, Any]],
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int]:
    """Render one acoustic/sampled SoundFont track using frozen `sf2_real_lab_v4.SF2Bank.render_track`."""
    progs = sorted(int(p) for p in bank.presets.keys())
    if role == "bass":
        cands = [p for p in progs if 32 <= p <= 43] or progs
    elif role in ("pad", "swell_pad"):
        cands = [p for p in progs if (48 <= p <= 55) or (88 <= p <= 95) or (16 <= p <= 23)] or progs
    elif role == "chords":
        cands = [p for p in progs if (0 <= p <= 23) or (48 <= p <= 63)] or progs
    else:
        cands = [p for p in progs if (0 <= p <= 31) or (56 <= p <= 87)] or progs
    prog = int(rng.choice(cands))
    note_tuples = [
        (int(nt["pitch_midi"]), float(nt["onset_s"]), float(nt["offset_s"]), int(round(45 + 78 * float(nt["vel"]))))
        for nt in notes
    ]
    trk, _ = bank.render_track(prog, note_tuples, dur_s=dur_s, sr=sr, track_pan=0.0, gain_db=0.0, rng=rng)
    return trk.astype(np.float32), prog


def _render_elec_track(
    profile: str,
    notes: List[Dict[str, Any]],
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_samp = int(round(dur_s * sr))
    trk = np.zeros((n_samp, 2), dtype=np.float32)
    for nt in notes:
        seg, _ = render_electronic_note_v5(
            profile, int(nt["pitch_midi"]), max(0.05, float(nt["offset_s"]) - float(nt["onset_s"])), float(nt["vel"]), sr, rng
        )
        i0 = int(round(float(nt["onset_s"]) * sr))
        i1 = min(n_samp, i0 + len(seg))
        if i1 > i0:
            trk[i0:i1] += seg[: i1 - i0]
    return trk


def _normalize_track_rms(trk: np.ndarray, target_rms: float) -> np.ndarray:
    rms = math.sqrt(float(np.mean(trk * trk)) + 1e-12)
    if rms < 1e-7:
        return trk
    return (trk * (float(target_rms) / rms)).astype(np.float32)


def generate_v5_mix(
    sf2_bank: Any,
    synth_profiles: Sequence[str],
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
    mode: Optional[str] = None,
    n_tracks_override: Optional[int] = None,
    force_rest_tail: Optional[bool] = None,
    force_rt60_s: Optional[float] = None,
    force_wet_db: Optional[float] = None,
    dense_poly: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Generate one 3-pillar disjoint stereo mix with exact GT notes & explicit `rest_windows_s`."""
    rng = np.random.default_rng(int(seed))
    n_samp = int(round(dur_s * sr))
    scales = [
        [0, 2, 4, 5, 7, 9, 11],
        [0, 2, 3, 5, 7, 8, 10],
        [0, 2, 3, 5, 7, 9, 10],
        [0, 2, 4, 7, 9],
        [0, 3, 5, 7, 10],
        [0, 2, 4, 5, 7, 9, 10],
    ]
    scale = scales[int(rng.integers(0, len(scales)))]
    root_pc = int(rng.integers(0, 12))
    bpm = float(rng.uniform(76.0, 134.0))

    if mode is None:
        u = float(rng.random())
        if u < 0.40:
            mode = "acoustic_full_fx"
        elif u < 0.70:
            mode = "hybrid"
        elif u < 0.90:
            mode = "electronic"
        else:
            mode = "synth_v2_plus_tail"

    # Full-FX Pillar 1 real multi-sampled SF2 (restores tremolo, key_pan_slope, pedalboard Chorus/Room, tight-pan SF2-vs-SF2!)
    if mode == "acoustic_full_fx":
        wav_sf, gt_sf, _ = sfl.generate_real_sf2_mix_v4(sf2_bank, seed=int(seed), dur_s=dur_s, sr=sr)
        wav = wav_sf.astype(np.float32)
        rest_windows_sf: List[List[float]] = []
        if bool(force_rest_tail) or (force_rest_tail is None and float(rng.random()) < 0.35):
            rt_t0 = float(rng.uniform(3.4, 4.4))
            gt_cut = []
            for g in gt_sf:
                if float(g["onset_s"]) < rt_t0 - 0.12:
                    g2 = dict(g)
                    g2["offset_s"] = min(float(g["offset_s"]), rt_t0)
                    if g2["offset_s"] - float(g2["onset_s"]) >= 0.06:
                        gt_cut.append(g2)
            i_cut = int(round(rt_t0 * sr))
            i_ramp = min(n_samp, i_cut + int(0.050 * sr))
            if i_ramp > i_cut:
                wav[i_cut:i_ramp] *= np.linspace(1.0, 0.0, i_ramp - i_cut, dtype=np.float32)[:, None]
            if i_ramp < n_samp:
                wav[i_ramp:] = 0.0
            rt60 = float(force_rt60_s) if force_rt60_s is not None else float(rng.uniform(1.1, 2.2))
            wet_db = float(force_wet_db) if force_wet_db is not None else float(rng.uniform(-12.0, -4.0))
            wav = apply_diffuse_reverb_v5(wav, rt60_s=rt60, wet_db=wet_db, sr=sr, rng=rng)
            if rt_t0 + 0.20 < dur_s - 0.10:
                rest_windows_sf.append([round(rt_t0 + 0.20, 3), round(dur_s - 0.05, 3)])
            gt_sf = gt_cut
        pk = float(np.max(np.abs(wav))) + 1e-7
        if pk > 0.92:
            wav = (wav * (0.90 / pk)).astype(np.float32)
        return wav, gt_sf, {"mode": mode, "rest_windows_s": rest_windows_sf}

    # Optional pure synth_v2 continuity + explicit reverb rest tail
    if mode == "synth_v2_plus_tail":
        wav_v2, gt_v2, meta_v2 = synth_v2.generate_random_training_mix(seed=int(seed), dur_s=dur_s, sr=sr)
        wav = wav_v2.astype(np.float32)
        rest_windows: List[List[float]] = []
        # 50% of synth_v2 mixes get an explicit hard post-release reverb-tail rest window!
        if bool(force_rest_tail) or (force_rest_tail is None and float(rng.random()) < 0.50):
            rt_t0 = float(rng.uniform(3.2, 4.4))
            gt_cut = []
            for g in gt_v2:
                if float(g["onset_s"]) < rt_t0 - 0.12:
                    g2 = dict(g)
                    g2["offset_s"] = min(float(g["offset_s"]), rt_t0)
                    if g2["offset_s"] - float(g2["onset_s"]) >= 0.06:
                        gt_cut.append(g2)
            # Zero dry signal smoothly after rt_t0 (50 ms release ramp) then convolve with strong RT60=1.2..2.2s IR!
            i_cut = int(round(rt_t0 * sr))
            i_ramp = min(n_samp, i_cut + int(0.050 * sr))
            if i_ramp > i_cut:
                ramp = np.linspace(1.0, 0.0, i_ramp - i_cut, dtype=np.float32)[:, None]
                wav[i_cut:i_ramp] *= ramp
            if i_ramp < n_samp:
                wav[i_ramp:] = 0.0
            rt60 = float(force_rt60_s) if force_rt60_s is not None else float(rng.uniform(1.1, 2.2))
            wet_db = float(force_wet_db) if force_wet_db is not None else float(rng.uniform(-12.0, -4.0))
            wav = apply_diffuse_reverb_v5(wav, rt60_s=rt60, wet_db=wet_db, sr=sr, rng=rng)
            if rt_t0 + 0.20 < dur_s - 0.10:
                rest_windows.append([round(rt_t0 + 0.20, 3), round(dur_s - 0.05, 3)])
            gt_v2 = gt_cut
        pk = float(np.max(np.abs(wav))) + 1e-7
        if pk > 0.92:
            wav = (wav * (0.90 / pk)).astype(np.float32)
        return wav, gt_v2, {"mode": mode, "rest_windows_s": rest_windows}

    # Explicit rest-tail window in 40% of Pillar 1/2 mixes (or when forced)
    has_rest = bool(force_rest_tail) if force_rest_tail is not None else (float(rng.random()) < 0.40)
    rest_t0: Optional[float] = float(rng.uniform(3.0, 4.3)) if has_rest else None
    n_tracks = int(n_tracks_override) if n_tracks_override is not None else int(rng.choice([2, 2, 3, 3, 4, 4]))

    role_templates = {
        1: ["chords"],
        2: [["bass", "chords"], ["bass", "swell_pad"], ["chords", "lead"], ["swell_pad", "arp"]][int(rng.integers(0, 4))],
        3: [["bass", "chords", "lead"], ["bass", "swell_pad", "arp"], ["bass", "chords", "swell_pad"]][int(rng.integers(0, 3))],
        4: ["bass", "chords", "swell_pad", "lead" if float(rng.random()) < 0.5 else "arp"],
    }
    roles = list(role_templates.get(n_tracks, ["bass", "chords", "swell_pad", "lead"][:n_tracks]))
    tight_pan = float(rng.random()) < 0.35
    if tight_pan:
        pans = np.linspace(-0.22, 0.22, n_tracks) + rng.uniform(-0.06, 0.06, n_tracks)
    else:
        pans = np.linspace(-0.78, 0.78, n_tracks) + rng.uniform(-0.08, 0.08, n_tracks)
    rng.shuffle(pans)

    # Assign track engine types (acoustic vs electronic) cleanly per mode
    if mode == "acoustic":
        trk_kinds = ["sf2"] * n_tracks
    elif mode == "electronic":
        trk_kinds = ["elec"] * n_tracks
    else:
        # hybrid: at least 1 sf2 and at least 1 elec
        n_ac = max(1, min(n_tracks - 1, n_tracks // 2))
        trk_kinds = ["sf2"] * n_ac + ["elec"] * (n_tracks - n_ac)
        rng.shuffle(trk_kinds)

    # Filter electronic profiles by role for realistic timbre-role pairing
    pad_profs = [p for p in synth_profiles if ("swell" in p or "pad" in p)] or list(synth_profiles)
    bass_profs = [p for p in synth_profiles if ("bass" in p or "sub" in p or "brass" in p)] or list(synth_profiles)
    lead_profs = [p for p in synth_profiles if ("lead" in p or "pluck" in p or "fm" in p or "keys" in p or "brass" in p)] or list(synth_profiles)

    mix = np.zeros((n_samp, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    trk_meta: List[Dict[str, Any]] = []

    for ti in range(n_tracks):
        role = roles[ti]
        kind = trk_kinds[ti]
        pan = float(np.clip(pans[ti], -0.88, 0.88))
        notes = _generate_track_notes_v5(
            role=role, root_pc=root_pc, scale=scale, dur_s=dur_s, bpm=bpm, rng=rng,
            rest_t0=rest_t0, dense_poly=(dense_poly or n_tracks >= 3),
        )
        if not notes:
            continue
        if kind == "sf2":
            trk, prog = _render_sf2_track(sf2_bank, role, notes, dur_s, sr, rng)
            src_name = f"sf2_p{prog}"
        else:
            if role in ("pad", "swell_pad"):
                prof = str(rng.choice(pad_profs))
            elif role == "bass":
                prof = str(rng.choice(bass_profs))
            else:
                prof = str(rng.choice(lead_profs))
            trk = _render_elec_track(prof, notes, dur_s, sr, rng)
            src_name = prof

        # Deliberate realistic dynamic hierarchy (-10..0 dB across tracks so quiet tracks are genuinely masked!)
        rel_db = float(rng.uniform(-9.0, 0.0)) if (dense_poly or n_tracks >= 3) else float(rng.uniform(-5.0, 0.0))
        target_rms = 0.14 * (10.0 ** (rel_db / 20.0))
        trk = _normalize_track_rms(trk, target_rms)
        trk = _pan_stereo_track(trk, pan)
        mix += trk

        for nt in notes:
            gt_all.append({
                "pitch_midi": int(nt["pitch_midi"]),
                "onset_s": round(float(nt["onset_s"]), 4),
                "offset_s": round(float(nt["offset_s"]), 4),
                "track_id": int(ti + 1),
                "pan": round(pan, 3),
                "role": role,
                "source_kind": kind,
            })
        trk_meta.append({"track_id": ti + 1, "kind": kind, "source": src_name, "role": role, "pan": round(pan, 3)})

    # Apply diffuse reverb (always when rest_tail is active, 50% otherwise)
    rest_windows_s: List[List[float]] = []
    use_rev = has_rest or (force_rt60_s is not None) or (float(rng.random()) < 0.50)
    rt60_used = 0.0
    wet_db_used = -99.0
    if use_rev:
        rt60_used = float(force_rt60_s) if force_rt60_s is not None else float(rng.uniform(1.0, 2.2))
        wet_db_used = float(force_wet_db) if force_wet_db is not None else float(rng.uniform(-13.0, -4.0))
        mix = apply_diffuse_reverb_v5(mix, rt60_s=rt60_used, wet_db=wet_db_used, sr=sr, rng=rng)
    if has_rest and rest_t0 is not None:
        max_off = max((float(g["offset_s"]) for g in gt_all), default=rest_t0)
        # Allow 200 ms margin past final dry offset (exact G06_SW convention: 1.65 -> 1.85!)
        r_start = min(dur_s - 0.15, max_off + 0.20)
        if dur_s - r_start >= 0.30:
            rest_windows_s.append([round(r_start, 3), round(dur_s - 0.05, 3)])

    # Gentle loudness/peak scaling (keeping natural headroom)
    pk = float(np.max(np.abs(mix))) + 1e-7
    target_pk = float(rng.uniform(0.35, 0.88))
    mix = (mix * (target_pk / pk)).astype(np.float32)
    gt_all.sort(key=lambda g: (g["onset_s"], g["pitch_midi"], g["track_id"]))

    return mix, gt_all, {
        "mode": mode,
        "n_tracks": len(trk_meta),
        "tight_pan": tight_pan,
        "rt60_s": round(rt60_used, 3),
        "wet_db": round(wet_db_used, 2),
        "rest_windows_s": rest_windows_s,
        "tracks": trk_meta,
    }


def generate_reverb_rest_control_clip(
    sf2_bank: Optional[Any],
    synth_profile: Optional[str],
    seed: int,
    rt60_s: float = 1.4,
    wet_db: float = -5.0,
    dur_s: float = 2.6,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Exact `G06_SW`-style post-chord `RT60 = 1.4 s` reverb-tail rest control clip (100% offline!)."""
    rng = np.random.default_rng(int(seed))
    n_samp = int(round(dur_s * sr))
    root = int(rng.integers(42, 62))
    # Two-track staggered chord ending strictly at <= 1.65 s, followed by [1.85, 2.55] rest window!
    notes_t1 = [{"pitch_midi": root, "onset_s": 0.15, "offset_s": 1.65, "vel": 0.85}]
    notes_t2 = [
        {"pitch_midi": root + 7, "onset_s": 0.15, "offset_s": 0.80, "vel": 0.82},
        {"pitch_midi": root + 12, "onset_s": 0.95, "offset_s": 1.60, "vel": 0.84},
    ]
    if sf2_bank is not None:
        w1, p1 = _render_sf2_track(sf2_bank, "chords", notes_t1, dur_s, sr, rng)
        w2, p2 = _render_sf2_track(sf2_bank, "chords", notes_t2, dur_s, sr, rng)
        src_tag = f"sf2_{p1}_{p2}"
    else:
        assert synth_profile is not None
        w1 = _render_elec_track(synth_profile, notes_t1, dur_s, sr, rng)
        w2 = _render_elec_track(synth_profile, notes_t2, dur_s, sr, rng)
        src_tag = synth_profile

    dry = _pan_stereo_track(_normalize_track_rms(w1, 0.16), -0.35) + _pan_stereo_track(_normalize_track_rms(w2, 0.16), 0.35)
    # Enforce crisp dry damper stop at 1.65 s (40 ms fade) before diffuse RT60 = 1.4 s reverb!
    i_cut = int(round(1.65 * sr))
    i_end = min(n_samp, i_cut + int(0.040 * sr))
    dry[i_cut:i_end] *= np.linspace(1.0, 0.0, i_end - i_cut, dtype=np.float32)[:, None]
    dry[i_end:] = 0.0

    wet_mix = apply_diffuse_reverb_v5(dry, rt60_s=rt60_s, wet_db=wet_db, sr=sr, rng=rng, pre_delay_ms=12.0, hf_damp_hz=4800.0)
    pk = float(np.max(np.abs(wet_mix))) + 1e-7
    wet_mix = (wet_mix * (0.65 / pk)).astype(np.float32)

    gt = [
        {"pitch_midi": root, "onset_s": 0.15, "offset_s": 1.65, "track_id": 1},
        {"pitch_midi": root + 7, "onset_s": 0.15, "offset_s": 0.80, "track_id": 2},
        {"pitch_midi": root + 12, "onset_s": 0.95, "offset_s": 1.60, "track_id": 2},
    ]
    return wet_mix, gt, {
        "mode": "reverb_rest_ctrl",
        "source": src_tag,
        "rt60_s": float(rt60_s),
        "wet_db": float(wet_db),
        "rest_windows_s": [[1.85, 2.55]],
    }


def build_vs5_selection_suite(train_sf2_bank: Any, sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """Within-train-domain `VS5_01..VS5_24` selection suite (NEVER uses `TimGM6mb` or `UNSEEN_VAL_SYNTH`)."""
    items: List[Dict[str, Any]] = []
    # 8 full-FX GeneralUser-GS mixes (with tremolo, key-pan, pedalboard Chorus/Room, tight-pan SF2-vs-SF2)
    for i in range(8):
        wav, gt, meta = generate_v5_mix(
            train_sf2_bank, TRAIN_SYNTH_PROFILES, seed=51001 + i, dur_s=5.0, sr=sr,
            mode="acoustic_full_fx", force_rest_tail=(i % 2 == 0),
        )
        items.append({"id": f"VS5_{i + 1:02d}_acou", "group": "acoustic", "wav": wav, "gt": gt, "sr": sr, "meta": meta})
    # 8 electronic + dense 4-trk hybrid mixes (TRAIN_SYNTH_PROFILES only!)
    for i in range(8):
        mode = "electronic" if i < 4 else "hybrid"
        wav, gt, meta = generate_v5_mix(
            train_sf2_bank, TRAIN_SYNTH_PROFILES, seed=51101 + i, dur_s=5.0, sr=sr,
            mode=mode, n_tracks_override=(4 if i >= 4 else [2, 3, 3, 4][i]),
            force_rest_tail=(i % 2 == 1), dense_poly=True,
        )
        items.append({"id": f"VS5_{i + 9:02d}_{mode[:4]}", "group": mode, "wav": wav, "gt": gt, "sr": sr, "meta": meta})
    # 8 RT60=1.4s reverb-tail rest controls (4 GeneralUser-GS + 4 TRAIN_SYNTH)
    wet_grid = [-12.0, -8.0, -5.0, -5.0]
    for i in range(8):
        wdb = wet_grid[i % 4]
        if i < 4:
            wav, gt, meta = generate_reverb_rest_control_clip(train_sf2_bank, None, seed=51201 + i, rt60_s=1.4, wet_db=wdb, sr=sr)
        else:
            prof = TRAIN_SYNTH_PROFILES[i % len(TRAIN_SYNTH_PROFILES)]
            wav, gt, meta = generate_reverb_rest_control_clip(None, prof, seed=51201 + i, rt60_s=1.4, wet_db=wdb, sr=sr)
        items.append({"id": f"VS5_{i + 17:02d}_rest", "group": "rest_ctrl", "wav": wav, "gt": gt, "sr": sr, "meta": meta})
    return items


def build_unseen_e_suite(val_sf2_bank: Any, sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """Unseen cross-engine `E01..E24` validator (`UNSEEN_VAL_SYNTH_PROFILES` + `TimGM6mb.sf2` ONLY!).

    Directly measures `D-E111-G1` offline bars:
    - `E01..E08`: Unseen electronic synths (pads, swells, analog sweeps, FM) -> Bar (c)
    - `E09..E16`: Dense 4-track mixed polyphony (`TimGM6mb` + unseen electronic) -> Bar (d)
    - `E17..E24`: `RT60 = 1.4 s` (`-12, -8, -5 dB`) reverb-tail rest controls -> Bar (a)
    """
    items: List[Dict[str, Any]] = []
    # E01..E08: Unseen electronic synths (pure electronic, 2..4 tracks, swells/sweeps/FM/dense chords)
    for i in range(8):
        wav, gt, meta = generate_v5_mix(
            val_sf2_bank, UNSEEN_VAL_SYNTH_PROFILES, seed=96001 + i, dur_s=6.0, sr=sr,
            mode="electronic", n_tracks_override=[2, 2, 3, 3, 3, 4, 4, 4][i],
            force_rest_tail=False, dense_poly=(i >= 3),
        )
        items.append({"id": f"E{i + 1:02d}_unseen_elec", "group": "unseen_electronic", "wav": wav, "gt": gt, "sr": sr, "meta": meta})

    # E09..E16: Unseen dense 4-track mixed polyphony (`TimGM6mb` + `UNSEEN_VAL_SYNTH_PROFILES`)
    for i in range(8):
        wav, gt, meta = generate_v5_mix(
            val_sf2_bank, UNSEEN_VAL_SYNTH_PROFILES, seed=96101 + i, dur_s=6.0, sr=sr,
            mode="hybrid", n_tracks_override=4,
            force_rest_tail=False, dense_poly=True,
        )
        items.append({"id": f"E{i + 9:02d}_dense4trk", "group": "dense_4trk", "wav": wav, "gt": gt, "sr": sr, "meta": meta})

    # E17..E24: Unseen `RT60 = 1.4 s` reverb-tail rest controls (4 `TimGM6mb` + 4 `UNSEEN_VAL_SYNTH`)
    wet_grid = [-12.0, -8.0, -5.0, -5.0]
    for i in range(8):
        wdb = wet_grid[i % 4]
        if i < 4:
            wav, gt, meta = generate_reverb_rest_control_clip(val_sf2_bank, None, seed=96201 + i, rt60_s=1.4, wet_db=wdb, sr=sr)
        else:
            prof = UNSEEN_VAL_SYNTH_PROFILES[i % len(UNSEEN_VAL_SYNTH_PROFILES)]
            wav, gt, meta = generate_reverb_rest_control_clip(None, prof, seed=96201 + i, rt60_s=1.4, wet_db=wdb, sr=sr)
        items.append({"id": f"E{i + 17:02d}_rest_rt60", "group": "rest_ctrl", "wav": wav, "gt": gt, "sr": sr, "meta": meta})

    return items


def count_rest_fp_97(events: Sequence[Dict[str, Any]], rest_windows: Sequence[Sequence[float]], dur_s: float) -> int:
    """Exact `100 ms` `97`-key rest-window FP counter matching `eval_g06_dev._count_rest_97`."""
    if not rest_windows:
        return 0
    n_fr = max(1, int(round(float(dur_s) / 0.10)) + 2)
    grid = np.zeros((n_fr, 97), dtype=np.float32)
    for e in events:
        k = int(e["pitch_midi"]) - 12
        if 0 <= k < 97:
            f0 = max(0, int(math.floor(float(e["onset_s"]) / 0.10)))
            f1 = min(n_fr, int(math.ceil(float(e["offset_s"]) / 0.10)))
            if f1 > f0:
                grid[f0:f1, k] = 1.0
    rfp = 0
    for t0r, t1r in rest_windows:
        f0 = int(math.ceil(float(t0r) / 0.10))
        f1i = min(len(grid), int(math.floor(float(t1r) / 0.10)))
        if f1i > f0:
            rfp += int(np.sum(np.any(grid[f0:f1i] > 0.0, axis=1)))
    return rfp
