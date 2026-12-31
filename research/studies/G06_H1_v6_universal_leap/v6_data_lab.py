#!/usr/bin/env python3
"""`H1 v6` Universal Acoustic Physics Offline Data Lab & Expanded 6-Suite Unseen Validator (`0` `G06 dev` Reads).

Strict zero-leakage offline generator (`D-E114-1` Option B Step 1 — zero external downloads):
1. Reuses Custodian `#1059` `DISJOINT CLEAR` `GeneralUser-GS.sf2` (train-only) & `TimGM6mb.sf2` (val-only),
   frozen `sf2_real_lab_v4.py`, frozen `synth_lab.py` (`v2`), and frozen `v5_data_lab.py` primitives.
2. Adds universal acoustic & production physics across ALL instrument families (not single-instrument):
   - Continuous pitch motion: smooth bends, portamento slides, and expressive vibrato (`+-15..65 ct`).
   - Extreme slow-swell / onset-less pads & bowed swells (`250..1050 ms` S-curve/exp attacks buried `-10..-16 dB`).
   - Directional chord rolls / strums (`18..95 ms` up/down ramps) AND tight rapid same-pitch repeats (`80..220 ms` IOI).
   - Genuine octave-doubled bass + chord voicings (`35%` of mixes) to resolve `fn_octave_pm12` cleanly.
   - Complex multi-oscillator modern synth stacks (detuned saw+sub, wavetable+FM-attack, supersaw+LFO filter, phaser/delay).
   - Nonlinear tube/amp overdrive saturation + cabinet resonance (teaches rejection of `f2 - f1` IMD ghost bass).
   - Non-note unpitched percussive / pick-swipe / bow-scratch / breath transient distractors (`y = 0`).
   - Rhythmic mix-bus sidechain pumping (`-3..-7 dB` ducking on sustained chords/pads/bass) + global tuning drift (`+-30 ct`).
   - Explicit `RT60 = 1.1..2.4 s / -12..-3.5 dB` diffuse reverb-tail zero-target rest windows (`swFP == 0`).
3. Strictly disjoint `TRAIN_V6_SYNTH_PROFILES` vs `UNSEEN_VAL_V6_SYNTH_PROFILES` (all FFT-audited `h1..3 >= 50%`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

_THIS_DIR = Path(__file__).resolve().parent
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
for _d in (str(_V5_DIR), str(_V4_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import sf2_real_lab_v4 as sfl
import synth_lab as synth_v2
import v5_data_lab as v5d

SR_DEFAULT = 44100
MIDI_LO = 21
MIDI_HI = 108

# All profiles strictly FFT-pitched (`h1..3 >= 50%`, zero Bessel-null clangs) & disjoint train vs unseen val
TRAIN_V6_SYNTH_PROFILES: Tuple[str, ...] = (
    "tr6_unison_saw_swell",
    "tr6_ultra_slow_pad_lfo",
    "tr6_wavetable_morph_pad",
    "tr6_analog_res_lp_bass",
    "tr6_sub_octave_fat_bass",
    "tr6_pwm_chorus_keys",
    "tr6_fm_ep_ratio2",
    "tr6_fm_bell_ratio3",
    "tr6_acid_pluck_bp",
    "tr6_brass_detuned_stab",
    "tr6_dual_stack_pad_keys",
    "tr6_overdrive_lead_synth",
)

UNSEEN_VAL_V6_SYNTH_PROFILES: Tuple[str, ...] = (
    "val6_supersaw_wide_swell",
    "val6_odd_hollow_slow_pad",
    "val6_analog_sub_sweep",
    "val6_sync_bright_lead",
    "val6_resonant_pluck_comb",
    "val6_warm_poly_brass",
    "val6_lfo_chorus_pad",
    "val6_fm_glass_ratio2p0_det",
)


def _midi_to_hz(midi: float, global_cents: float = 0.0) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0 + float(global_cents) / 100.0) / 12.0))


def _apply_overdrive_cab(wav: np.ndarray, drive_db: float, cab_fc_hz: float, sr: int) -> np.ndarray:
    """Smooth asymmetric tube/amp saturation + cabinet lowpass filter (creates realistic odd+even IMD)."""
    g = float(10.0 ** (float(drive_db) / 20.0))
    rms_in = math.sqrt(float(np.mean(wav * wav)) + 1e-12)
    if rms_in < 1e-6:
        return wav
    x = (wav / rms_in) * (0.28 * g)
    # Asymmetric soft saturation (`tanh(x + 0.15*x^2)` clipped safely) -> generates both 2nd & 3rd order IMD
    y = np.tanh(x + 0.14 * np.clip(x * x, 0.0, 4.0) - 0.14 * 0.25)
    y = y - np.mean(y, axis=0, keepdims=True)
    # Cabinet resonance lowpass (2-pole RBJ)
    out = np.empty_like(wav, dtype=np.float32)
    for ch in (0, 1):
        out[:, ch] = v5d._biquad_lpf_block(y[:, ch].astype(np.float32), cab_fc_hz, 1.35, sr)
    rms_out = math.sqrt(float(np.mean(out * out)) + 1e-12)
    return (out * (rms_in / rms_out)).astype(np.float32)


def _apply_tempo_delay(
    wav: np.ndarray,
    delay_s: float,
    feedback: float,
    wet_mix: float,
    sr: int,
    ping_pong: bool = True,
) -> np.ndarray:
    """Stereo / ping-pong tempo-synced damped delay (common in modern synth & guitar production)."""
    n = wav.shape[0]
    d_samp = max(256, min(n // 2, int(round(float(delay_s) * sr))))
    wet = np.zeros_like(wav, dtype=np.float32)
    src = wav.copy()
    gain = float(wet_mix)
    for tap in range(1, 5):
        off = tap * d_samp
        if off >= n:
            break
        src_l = v5d._one_pole_lpf(src[:, 0], 3400.0, sr)
        src_r = v5d._one_pole_lpf(src[:, 1], 3100.0, sr)
        if ping_pong and (tap % 2 == 1):
            wet[off:, 0] += gain * src_r[: n - off]
            wet[off:, 1] += gain * src_l[: n - off]
        else:
            wet[off:, 0] += gain * src_l[: n - off]
            wet[off:, 1] += gain * src_r[: n - off]
        src = np.stack([src_l, src_r], axis=-1)
        gain *= float(feedback)
        if gain < 0.02:
            break
    return (wav + wet).astype(np.float32)


def _apply_stereo_chorus_lfo(wav: np.ndarray, rate_hz: float, depth_ms: float, wet: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Fast true-stereo modulated delay chorus/flanger (vectorized linear interpolation)."""
    n = wav.shape[0]
    t = np.arange(n, dtype=np.float32) / float(sr)
    idx = np.arange(n, dtype=np.float32)
    phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
    base_d = max(1.5, depth_ms * 1.4) * sr / 1000.0
    amp_d = depth_ms * sr / 1000.0
    out = np.empty_like(wav, dtype=np.float32)
    for ch, ph_off in ((0, 0.0), (1, 0.5 * math.pi)):
        d = base_d + amp_d * np.sin(2.0 * math.pi * float(rate_hz) * t + phi0 + ph_off)
        pos = np.clip(idx - d, 0.0, float(n - 2))
        i0 = pos.astype(np.int32)
        frac = pos - i0
        del_sig = (1.0 - frac) * wav[i0, ch] + frac * wav[i0 + 1, ch]
        out[:, ch] = ((1.0 - wet) * wav[:, ch] + wet * del_sig).astype(np.float32)
    return out


def _apply_sidechain_pump(wav: np.ndarray, bpm: float, depth_db: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Rhythmic quarter-note mix-bus sidechain pumping (`-3..-7 dB` recovery envelope)."""
    n = wav.shape[0]
    beat_s = 60.0 / max(60.0, float(bpm))
    t = np.arange(n, dtype=np.float32) / float(sr)
    phase_t = np.mod(t + float(rng.uniform(0.0, beat_s)), beat_s) / beat_s
    min_g = float(10.0 ** (-abs(float(depth_db)) / 20.0))
    # Sharp 8 ms duck then smooth exponential recovery over 45% of beat
    env = np.where(phase_t < 0.02, 1.0 - (1.0 - min_g) * (phase_t / 0.02), min_g + (1.0 - min_g) * (1.0 - np.exp(-5.5 * (phase_t - 0.02))))
    env = np.clip(env, min_g, 1.0).astype(np.float32)
    return (wav * env[:, None]).astype(np.float32)


def _synth_non_note_distractors(
    dur_s: float,
    bpm: float,
    sr: int,
    rng: np.random.Generator,
    rest_t0: Optional[float] = None,
    rms_target: float = 0.055,
) -> np.ndarray:
    """Synthesize universal unpitched transient distractors (percussive clicks, muted scrapes/swipes, breath bursts; `y = 0`)."""
    n_samp = int(round(dur_s * sr))
    out = np.zeros((n_samp, 2), dtype=np.float32)
    beat_s = 60.0 / float(bpm)
    t_max = float(rest_t0) - 0.10 if rest_t0 is not None else (dur_s - 0.15)
    t = float(rng.uniform(0.08, 0.35))
    while t < t_max:
        kind = int(rng.integers(0, 3))
        i0 = int(round(t * sr))
        pan = float(rng.uniform(-0.7, 0.7))
        gl = math.cos(0.25 * math.pi * (pan + 1.0))
        gr = math.sin(0.25 * math.pi * (pan + 1.0))
        if kind == 0:
            # Broadband muted string swipe / pick scrape / brush (`25-75 ms` bandpass noise burst)
            nd = int(float(rng.uniform(0.025, 0.075)) * sr)
            nz = rng.standard_normal(nd).astype(np.float32)
            fc = float(rng.uniform(900.0, 4200.0))
            nz = v5d._biquad_lpf_block(nz, fc, 1.6, sr) - v5d._biquad_lpf_block(nz, fc * 0.42, 1.1, sr)
            tt = np.linspace(0.0, 1.0, nd, dtype=np.float32)
            env = np.sin(math.pi * tt) * np.exp(-2.8 * tt)
            seg = nz * env
        elif kind == 1:
            # Unpitched kick/thump body (`45-90 ms` fast downward pitch chirp `150 -> 45 Hz` — not a steady note!)
            nd = int(float(rng.uniform(0.045, 0.095)) * sr)
            tt = np.arange(nd, dtype=np.float32) / float(sr)
            f_inst = 42.0 + 135.0 * np.exp(-32.0 * tt)
            ph = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
            seg = (np.sin(ph) * np.exp(-18.0 * tt) + 0.18 * rng.standard_normal(nd).astype(np.float32) * np.exp(-65.0 * tt)).astype(np.float32)
        else:
            # High-frequency hi-hat / snare / breath burst (`18-65 ms`)
            nd = int(float(rng.uniform(0.018, 0.065)) * sr)
            nz = rng.standard_normal(nd).astype(np.float32)
            nz = nz - v5d._one_pole_lpf(nz, 2800.0, sr)
            tt = np.arange(nd, dtype=np.float32) / float(sr)
            seg = (nz * np.exp(-35.0 * tt)).astype(np.float32)
        pk = float(np.max(np.abs(seg))) + 1e-7
        seg = seg * (float(rng.uniform(0.4, 1.0)) / pk)
        i1 = min(n_samp, i0 + len(seg))
        if i1 > i0:
            out[i0:i1, 0] += seg[: i1 - i0] * gl
            out[i0:i1, 1] += seg[: i1 - i0] * gr
        t += beat_s * float(rng.choice([0.5, 0.75, 1.0, 1.5]))
    rms = math.sqrt(float(np.mean(out * out)) + 1e-12)
    if rms > 1e-6:
        out *= float(rms_target) / rms
    return out


def render_v6_electronic_note(
    profile: str,
    pitch_midi: int,
    dur_s: float,
    vel: float,
    sr: int,
    rng: np.random.Generator,
    global_cents: float = 0.0,
    bend_cents: float = 0.0,
    atk_override_s: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    """Render one expressive true-stereo v6 electronic synth note with continuous pitch motion & rich modulation.

    Returns `(stereo[N, 2], natural_rel_s, atk_s)`.
    """
    f0 = _midi_to_hz(pitch_midi, global_cents=global_cents)
    is_val = profile.startswith("val6_")

    lfo_filt_hz = 0.0
    lfo_filt_depth = 0.0
    sub_mix = 0.0
    fm_mix = 0.0
    fm_ratio = 2.0
    fm_idx0 = 1.6
    overdrive_db = 0.0

    if profile in ("tr6_unison_saw_swell", "val6_supersaw_wide_swell"):
        n_uni = int(rng.integers(5, 8)) if is_val else int(rng.integers(3, 7))
        det_ct = float(rng.uniform(10.0, 24.0)) if is_val else float(rng.uniform(6.0, 20.0))
        atk_s = float(rng.uniform(0.18, 0.65))
        rel_s = float(rng.uniform(0.30, 0.72))
        mode = "saw"
        fc_lo, fc_pk, fc_end = f0 * 1.4, f0 * float(rng.uniform(4.2, 8.8)), f0 * 2.2
        q = float(rng.uniform(1.1, 2.8))
        vib_hz, vib_ct = float(rng.uniform(3.2, 5.6)), float(rng.uniform(4.0, 16.0))
        lfo_filt_hz, lfo_filt_depth = float(rng.uniform(0.6, 2.4)), 0.30
    elif profile in ("tr6_ultra_slow_pad_lfo", "val6_odd_hollow_slow_pad", "val6_lfo_chorus_pad"):
        n_uni = int(rng.integers(4, 7))
        det_ct = float(rng.uniform(7.0, 18.0))
        atk_s = float(rng.uniform(0.32, 0.95))
        rel_s = float(rng.uniform(0.35, 0.80))
        mode = "odd_hollow" if "odd_hollow" in profile else ("wavetable_morph" if not is_val else "saw")
        fc_lo, fc_pk, fc_end = f0 * 1.25, f0 * float(rng.uniform(3.2, 6.8)), f0 * 1.6
        q = float(rng.uniform(1.2, 3.2))
        vib_hz, vib_ct = float(rng.uniform(2.8, 5.4)), float(rng.uniform(5.0, 22.0))
        lfo_filt_hz, lfo_filt_depth = float(rng.uniform(0.4, 2.8)), 0.42
    elif profile in ("tr6_wavetable_morph_pad", "tr6_dual_stack_pad_keys"):
        n_uni = int(rng.integers(3, 6))
        det_ct = float(rng.uniform(5.0, 15.0))
        atk_s = float(rng.uniform(0.08, 0.42)) if "dual" in profile else float(rng.uniform(0.18, 0.62))
        rel_s = float(rng.uniform(0.25, 0.65))
        mode = "wavetable_morph"
        fc_lo, fc_pk, fc_end = f0 * 1.6, f0 * float(rng.uniform(4.5, 8.5)), f0 * 2.0
        q = float(rng.uniform(1.2, 3.0))
        vib_hz, vib_ct = float(rng.uniform(3.0, 5.5)), float(rng.uniform(3.0, 14.0))
        fm_mix = 0.28 if "dual" in profile else 0.0
    elif profile in ("tr6_analog_res_lp_bass", "tr6_sub_octave_fat_bass", "val6_analog_sub_sweep"):
        n_uni = 2
        det_ct = float(rng.uniform(2.0, 8.0))
        atk_s = float(rng.uniform(0.004, 0.028))
        rel_s = float(rng.uniform(0.06, 0.22))
        mode = "pwm" if is_val else "saw"
        fc_lo, fc_pk, fc_end = f0 * 1.6, f0 * float(rng.uniform(4.8, 10.5)), f0 * 1.5
        q = float(rng.uniform(2.0, 4.4))
        vib_hz, vib_ct = 0.0, 0.0
        # NOTE: keep `sub_mix = 0.0` (never inject -12 sub-octave ghost that confuses GT pitch!), instead reinforce h1!
        sub_mix = 0.35 if ("sub" in profile) else 0.15  # fundamental h1 boost!
        overdrive_db = float(rng.uniform(3.0, 8.0)) if float(rng.random()) < 0.45 else 0.0
    elif profile in ("tr6_pwm_chorus_keys", "val6_sync_bright_lead", "tr6_overdrive_lead_synth"):
        n_uni = 3 if is_val else 4
        det_ct = float(rng.uniform(4.0, 14.0))
        atk_s = float(rng.uniform(0.005, 0.045))
        rel_s = float(rng.uniform(0.10, 0.32))
        mode = "sync_bright" if is_val else ("saw" if "overdrive" in profile else "pwm")
        fc_lo, fc_pk, fc_end = f0 * 2.0, f0 * float(rng.uniform(5.5, 11.5)), f0 * 2.2
        q = float(rng.uniform(1.2, 3.2))
        vib_hz, vib_ct = float(rng.uniform(4.5, 6.4)), float(rng.uniform(6.0, 28.0))
        overdrive_db = float(rng.uniform(5.0, 12.0)) if "overdrive" in profile else 0.0
    elif profile in ("tr6_acid_pluck_bp", "val6_resonant_pluck_comb"):
        n_uni = 2
        det_ct = float(rng.uniform(2.0, 9.0))
        atk_s = float(rng.uniform(0.002, 0.015))
        rel_s = float(rng.uniform(0.08, 0.24))
        mode = "odd_hollow" if is_val else "saw"
        fc_lo, fc_pk, fc_end = f0 * 1.4, f0 * float(rng.uniform(6.0, 12.0)), f0 * 1.3
        q = float(rng.uniform(2.5, 4.8))
        vib_hz, vib_ct = 0.0, 0.0
    elif profile in ("tr6_brass_detuned_stab", "val6_warm_poly_brass"):
        n_uni = 4
        det_ct = float(rng.uniform(5.0, 14.0))
        atk_s = float(rng.uniform(0.025, 0.11))
        rel_s = float(rng.uniform(0.12, 0.30))
        mode = "brass"
        fc_lo, fc_pk, fc_end = f0 * 1.6, f0 * float(rng.uniform(5.0, 9.5)), f0 * 2.4
        q = float(rng.uniform(1.0, 2.4))
        vib_hz, vib_ct = float(rng.uniform(4.2, 5.8)), float(rng.uniform(4.0, 14.0))
    else:
        # Pitch-faithful FM (`h1..3 >= 65%` guaranteed via integer ratio + moderate index + clean carrier!)
        n_uni = 2
        det_ct = float(rng.uniform(2.0, 7.0))
        atk_s = float(rng.uniform(0.003, 0.022))
        rel_s = float(rng.uniform(0.18, 0.45))
        mode = "fm"
        fm_ratio = 3.0 if "ratio3" in profile else 2.0
        fm_idx0 = float(rng.uniform(1.1, 2.4)) if "bell" in profile else float(rng.uniform(0.9, 2.0))
        fc_lo = fc_pk = fc_end = f0 * 8.0
        q = 1.0
        vib_hz, vib_ct = float(rng.uniform(3.5, 5.5)), float(rng.uniform(3.0, 10.0))

    if atk_override_s is not None:
        atk_s = float(atk_override_s)

    n_hold = max(int(0.04 * sr), int(round(float(dur_s) * sr)))
    n_rel = max(int(0.04 * sr), int(round(rel_s * sr)))
    n_tot = n_hold + n_rel
    t = np.arange(n_tot, dtype=np.float32) / float(sr)

    # Smooth S-curve/power attack envelope for realistic slow swells (pads, bowed strings, brass)
    atk_eff = max(0.002, min(atk_s, dur_s * 0.88))
    if atk_eff >= 0.14:
        p_exp = float(rng.uniform(1.2, 2.0))
        env_a = np.where(t < atk_eff, np.power(np.clip(t / atk_eff, 0.0, 1.0), p_exp), 1.0)
    else:
        env_a = np.where(t < atk_eff, t / atk_eff, 1.0)
    t_rel = np.maximum(0.0, t - float(dur_s))
    env_r = np.exp(-4.8 * t_rel / max(0.03, rel_s))
    env = (env_a * np.where(t <= float(dur_s), 1.0, env_r)).astype(np.float32)

    # Continuous pitch trajectory: optional scoop/bend (`bend_cents`) + smooth vibrato (ALWAYS 1-D length `n_tot`!)
    vib_delay = np.clip((t - 0.12) / 0.20, 0.0, 1.0)
    vib_mod = (vib_ct * vib_delay * np.sin(2.0 * math.pi * vib_hz * t + float(rng.uniform(0.0, 6.28)))) if vib_ct > 0 else np.zeros(n_tot, dtype=np.float32)
    if abs(bend_cents) > 1.0:
        # Expressive scoop into pitch over first 60-160 ms (like guitar bend/slide, violin scoop, vocal/synth glide)
        b_dur = float(rng.uniform(0.06, 0.18))
        bend_mod = (float(bend_cents) * np.exp(-4.5 * t / b_dur)).astype(np.float32)
    else:
        bend_mod = np.zeros(n_tot, dtype=np.float32)
    f_curve = (f0 * np.power(2.0, (vib_mod + bend_mod) / 1200.0)).astype(np.float32)

    out_L = np.zeros(n_tot, dtype=np.float32)
    out_R = np.zeros(n_tot, dtype=np.float32)

    if mode == "fm":
        for vi in range(n_uni):
            dc = (-0.5 + vi / max(1, n_uni - 1)) * det_ct if n_uni > 1 else 0.0
            fi = f_curve * (2.0 ** (dc / 1200.0))
            ph_c = (2.0 * math.pi * np.cumsum(fi) / float(sr) + float(rng.uniform(0.0, 6.28))).astype(np.float32)
            ph_m = fm_ratio * ph_c
            idx_env = fm_idx0 * np.exp(-3.2 * t / max(0.15, float(dur_s)))
            # Blend clean fundamental carrier so `h1` is ALWAYS pitched & never Bessel-nulled!
            wv = (0.45 * np.sin(ph_c) + 0.55 * np.sin(ph_c + idx_env * np.sin(ph_m))).astype(np.float32)
            pan_v = -0.35 + 0.70 * vi
            out_L += math.cos(0.25 * math.pi * (pan_v + 1.0)) * wv
            out_R += math.sin(0.25 * math.pi * (pan_v + 1.0)) * wv
    else:
        pw = float(rng.uniform(0.22, 0.44))
        for vi in range(n_uni):
            dc = (-0.5 + vi / max(1, n_uni - 1)) * det_ct if n_uni > 1 else 0.0
            fi = f_curve * (2.0 ** (dc / 1200.0))
            ph = (2.0 * math.pi * np.cumsum(fi) / float(sr) + float(rng.uniform(0.0, 6.28))).astype(np.float32)
            wv = v5d._bandlimited_harm_wave(ph, f0, sr, mode, pw=pw, rng=rng)
            if sub_mix > 0.0 and vi == 0:
                # Reinforce fundamental `h1` (pure sine at `f0`) for warm analog bass/pad body
                wv = wv + sub_mix * np.sin(ph).astype(np.float32)
            if fm_mix > 0.0 and vi == 0:
                wv = wv + fm_mix * np.sin(ph + 1.4 * np.exp(-7.0 * t) * np.sin(2.0 * ph)).astype(np.float32)
            pan_v = (-0.65 + 1.30 * (vi / max(1, n_uni - 1))) if n_uni > 1 else 0.0
            out_L += math.cos(0.25 * math.pi * (pan_v + 1.0)) * wv
            out_R += math.sin(0.25 * math.pi * (pan_v + 1.0)) * wv

        out_L = v5d._time_varying_res_filter(out_L, fc_lo, fc_pk, fc_end, q, atk_eff, sr)
        out_R = v5d._time_varying_res_filter(out_R, fc_lo * 1.03, fc_pk * 0.97, fc_end * 1.02, q, atk_eff, sr)
        if lfo_filt_hz > 0.0 and lfo_filt_depth > 0.0:
            # Smooth LFO timbre/amplitude shimmer (models filter-LFO synth pads without altering pitch!)
            lfo_lo = v5d._one_pole_lpf(out_L, max(180.0, f0 * 2.2), sr)
            lfo_ro = v5d._one_pole_lpf(out_R, max(180.0, f0 * 2.2), sr)
            w_lfo = (0.5 * lfo_filt_depth * (1.0 + np.sin(2.0 * math.pi * lfo_filt_hz * t + float(rng.uniform(0.0, 6.28))))).astype(np.float32)
            out_L = (1.0 - w_lfo) * out_L + w_lfo * lfo_lo
            out_R = (1.0 - w_lfo) * out_R + w_lfo * lfo_ro

    gain = (0.30 + 0.70 * float(vel)) / max(1.0, math.sqrt(float(n_uni)))
    out_L = (out_L * env * gain).astype(np.float32)
    out_R = (out_R * env * gain).astype(np.float32)
    pk = float(max(np.max(np.abs(out_L)), np.max(np.abs(out_R)))) + 1e-7
    scale = (0.25 + 0.70 * float(vel)) / pk
    stereo = np.stack([out_L * scale, out_R * scale], axis=-1).astype(np.float32)
    if overdrive_db > 0.5:
        stereo = _apply_overdrive_cab(stereo, overdrive_db, float(rng.uniform(2400.0, 5200.0)), sr)
    return stereo, rel_s, atk_eff


def _generate_v6_track_notes(
    role: str,
    root_pc: int,
    scale: Sequence[int],
    dur_s: float,
    bpm: float,
    rng: np.random.Generator,
    rest_t0: Optional[float] = None,
    dense_poly: bool = False,
    bass_ref_notes: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Generate expressive multi-role notes including slow pads, directional rolls, repeated-pitch patterns, and octave doublings."""
    beat_s = 60.0 / float(bpm)
    t_end_max = float(rest_t0) if rest_t0 is not None else (dur_s - 0.14)
    notes: List[Dict[str, Any]] = []

    def scale_midi(lo: int, hi: int) -> List[int]:
        out = [m for m in range(lo, hi + 1) if ((m - root_pc) % 12) in scale]
        return out if out else list(range(lo, hi + 1, 2))

    if role == "bass":
        pool = scale_midi(28, 52)
        t = float(rng.uniform(0.06, 0.24))
        last_p = int(rng.choice(pool))
        while t < t_end_max - 0.12:
            # 35% rapid repeated-pitch groove (directly trains separation against `fn_sustain_glue`!)
            is_rep = float(rng.random()) < 0.35
            step = beat_s * (float(rng.choice([0.25, 0.5])) if is_rep else float(rng.choice([0.5, 1.0, 1.5])))
            nd = min(step * (float(rng.uniform(0.55, 0.78)) if is_rep else float(rng.uniform(0.50, 0.90))), t_end_max - t)
            if nd >= 0.065:
                p = last_p if is_rep else int(rng.choice(pool))
                last_p = p
                v = float(rng.uniform(0.55, 0.95))
                bend = float(rng.choice([-100.0, -50.0, 0.0, 0.0, 0.0])) if float(rng.random()) < 0.20 else 0.0
                notes.append({"pitch_midi": p, "onset_s": t, "offset_s": t + nd, "vel": v, "bend_cents": bend})
            t += step
    elif role in ("swell_pad", "ultra_slow_pad"):
        pool = scale_midi(48, 76)
        t = float(rng.uniform(0.08, 0.28))
        while t < t_end_max - 0.55:
            step = beat_s * float(rng.choice([2.5, 3.0, 4.0]))
            nd = min(step * float(rng.uniform(0.76, 0.95)), t_end_max - t)
            if nd >= 0.55:
                n_v = int(rng.integers(3, 6)) if dense_poly else int(rng.integers(2, 5))
                base_i = int(rng.integers(0, max(1, len(pool) - 7)))
                voicing = sorted(set(pool[min(len(pool) - 1, base_i + k * 2)] for k in range(n_v)))
                # Occasionally double root +12 (genuine octave voicing!)
                if float(rng.random()) < 0.35 and voicing[0] + 12 <= 80:
                    voicing = sorted(set(voicing + [voicing[0] + 12]))
                for vi, p in enumerate(voicing):
                    v = float(rng.uniform(0.28, 0.62)) if (0 < vi < len(voicing) - 1) else float(rng.uniform(0.55, 0.92))
                    stagger = float(rng.uniform(0.0, 0.030))
                    on = min(t + stagger, t_end_max - 0.25)
                    off = min(t + nd, t_end_max)
                    if off - on >= 0.30:
                        notes.append({"pitch_midi": int(p), "onset_s": on, "offset_s": off, "vel": v, "bend_cents": 0.0, "is_slow_swell": True})
            t += step
    elif role == "chords":
        pool = scale_midi(48, 81)
        t = float(rng.uniform(0.08, 0.24))
        last_voicing: Optional[List[int]] = None
        while t < t_end_max - 0.16:
            # 30% repeated chord comping (fights `fn_sustain_glue`!) + 35% directional roll/strum (`18..85 ms`)
            rep_ch = (last_voicing is not None) and (float(rng.random()) < 0.30)
            step = beat_s * (float(rng.choice([0.5, 1.0])) if rep_ch else float(rng.choice([1.0, 1.5, 2.0])))
            nd = min(step * (float(rng.uniform(0.50, 0.78)) if rep_ch else float(rng.uniform(0.45, 0.88))), t_end_max - t)
            if nd >= 0.09:
                if rep_ch and last_voicing is not None:
                    voicing = list(last_voicing)
                else:
                    n_v = int(rng.integers(3, 6)) if dense_poly else int(rng.integers(2, 5))
                    base_i = int(rng.integers(0, max(1, len(pool) - 8)))
                    voicing = sorted(set(pool[min(len(pool) - 1, base_i + k * 2)] for k in range(n_v)))
                    # Explicitly anchor octave above bass (`35%`) so octave-doubled bass/chord pairs are richly supervised!
                    if bass_ref_notes and float(rng.random()) < 0.35:
                        near_b = [b["pitch_midi"] for b in bass_ref_notes if abs(float(b["onset_s"]) - t) < 0.35]
                        if near_b and near_b[0] + 12 <= 72:
                            voicing = sorted(set(voicing + [int(near_b[0]) + 12]))
                    last_voicing = list(voicing)
                is_roll = (len(voicing) >= 3) and (float(rng.random()) < 0.35)
                roll_span = float(rng.uniform(0.018, 0.085)) if is_roll else 0.0
                roll_down = float(rng.random()) < 0.30
                ord_v = list(reversed(voicing)) if roll_down else list(voicing)
                for vi, p in enumerate(ord_v):
                    st = (roll_span * (vi / max(1, len(ord_v) - 1))) if is_roll else 0.0
                    v = float(rng.uniform(0.32, 0.68)) if (0 < vi < len(ord_v) - 1) else float(rng.uniform(0.58, 0.95))
                    on = min(t + st, t_end_max - 0.07)
                    off = min(t + nd, t_end_max)
                    if off - on >= 0.07:
                        notes.append({"pitch_midi": int(p), "onset_s": on, "offset_s": off, "vel": v, "bend_cents": 0.0})
            t += step
    else:
        # Expressive lead / arp with continuous bends/scoops & repeated-note motifs
        pool = scale_midi(58, 92)
        t = float(rng.uniform(0.10, 0.35))
        cur_i = int(rng.integers(0, len(pool)))
        while t < t_end_max - 0.10:
            step = beat_s * float(rng.choice([0.25, 0.5, 0.5, 0.75, 1.0]))
            if float(rng.random()) < 0.14:
                t += step
                continue
            nd = min(step * float(rng.uniform(0.48, 0.85)), t_end_max - t)
            if nd >= 0.065:
                if float(rng.random()) >= 0.25:
                    cur_i = int(np.clip(cur_i + int(rng.integers(-3, 4)), 0, len(pool) - 1))
                v = float(rng.uniform(0.45, 0.92))
                bend = float(rng.choice([-150.0, -75.0, 75.0, 0.0, 0.0, 0.0])) if float(rng.random()) < 0.28 else 0.0
                notes.append({"pitch_midi": int(pool[cur_i]), "onset_s": t, "offset_s": t + nd, "vel": v, "bend_cents": bend})
            t += step
    return notes


def _render_v6_elec_track(
    profile: str,
    notes: Sequence[Dict[str, Any]],
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
    global_cents: float = 0.0,
    atk_override_s: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    n_samp = int(round(dur_s * sr))
    trk = np.zeros((n_samp, 2), dtype=np.float32)
    atks: List[float] = []
    for nt in notes:
        seg, _, atk_u = render_v6_electronic_note(
            profile,
            int(nt["pitch_midi"]),
            max(0.05, float(nt["offset_s"]) - float(nt["onset_s"])),
            float(nt["vel"]),
            sr,
            rng,
            global_cents=global_cents,
            bend_cents=float(nt.get("bend_cents", 0.0)),
            atk_override_s=atk_override_s,
        )
        atks.append(atk_u)
        i0 = int(round(float(nt["onset_s"]) * sr))
        i1 = min(n_samp, i0 + len(seg))
        if i1 > i0:
            trk[i0:i1] += seg[: i1 - i0]
    return trk, (float(np.median(atks)) if atks else 0.02)


def generate_v6_mix(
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
    force_slow_pad: bool = False,
    force_univ_phys: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Generate one `H1 v6` universal-physics stereo mix with exact GT notes & explicit `rest_windows_s`."""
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
    bpm = float(rng.uniform(74.0, 136.0))
    # Global song tuning jitter (`+-30 ct` on 35% of mixes)
    global_cents = float(rng.uniform(-30.0, 30.0)) if (force_univ_phys or float(rng.random()) < 0.35) else 0.0

    if mode is None:
        u = float(rng.random())
        if u < 0.35:
            mode = "acoustic_full_fx"
        elif u < 0.68:
            mode = "hybrid"
        elif u < 0.92:
            mode = "electronic"
        else:
            mode = "synth_v2_plus_tail"

    # Full-FX Pillar 1 real SF2 + optional overdrive/distractors/reverb rest tail
    if mode in ("acoustic_full_fx", "synth_v2_plus_tail"):
        wav, gt, meta = v5d.generate_v5_mix(
            sf2_bank, v5d.TRAIN_SYNTH_PROFILES, seed=seed, dur_s=dur_s, sr=sr,
            mode=mode, force_rest_tail=force_rest_tail, force_rt60_s=force_rt60_s, force_wet_db=force_wet_db,
        )
        # Optionally inject mild unpitched transient distractors (25%) when NOT inside rest windows
        if not meta.get("rest_windows_s") and float(rng.random()) < 0.25:
            dist = _synth_non_note_distractors(dur_s, bpm, sr, rng, rms_target=float(rng.uniform(0.025, 0.065)))
            wav = (wav + dist).astype(np.float32)
            pk = float(np.max(np.abs(wav))) + 1e-7
            if pk > 0.92:
                wav *= 0.90 / pk
        return wav, gt, meta

    has_rest = bool(force_rest_tail) if force_rest_tail is not None else (float(rng.random()) < 0.35)
    rest_t0: Optional[float] = float(rng.uniform(3.1, 4.3)) if has_rest else None
    n_tracks = int(n_tracks_override) if n_tracks_override is not None else int(rng.choice([2, 2, 3, 3, 4, 4]))

    if force_slow_pad:
        roles = ["bass", "ultra_slow_pad", "chords", "lead"][:n_tracks]
    else:
        role_templates = {
            1: ["chords"],
            2: [["bass", "chords"], ["bass", "ultra_slow_pad"], ["chords", "lead"], ["swell_pad", "lead"]][int(rng.integers(0, 4))],
            3: [["bass", "chords", "lead"], ["bass", "ultra_slow_pad", "chords"], ["bass", "swell_pad", "lead"]][int(rng.integers(0, 3))],
            4: ["bass", "chords", "ultra_slow_pad" if float(rng.random()) < 0.60 else "swell_pad", "lead"],
        }
        roles = list(role_templates.get(n_tracks, ["bass", "chords", "ultra_slow_pad", "lead"][:n_tracks]))

    tight_pan = float(rng.random()) < 0.35
    pans = (np.linspace(-0.22, 0.22, n_tracks) + rng.uniform(-0.06, 0.06, n_tracks)) if tight_pan else (np.linspace(-0.78, 0.78, n_tracks) + rng.uniform(-0.08, 0.08, n_tracks))
    rng.shuffle(pans)

    if mode == "electronic":
        trk_kinds = ["elec"] * n_tracks
    else:
        n_ac = max(1, min(n_tracks - 1, n_tracks // 2))
        trk_kinds = ["sf2"] * n_ac + ["elec"] * (n_tracks - n_ac)
        rng.shuffle(trk_kinds)
        # Ensure slow pads use electronic synth when `force_slow_pad=True`
        if force_slow_pad:
            for idx_r, r_nm in enumerate(roles):
                if "pad" in r_nm:
                    trk_kinds[idx_r] = "elec"

    pad_profs = [p for p in synth_profiles if ("pad" in p or "swell" in p)] or list(synth_profiles)
    bass_profs = [p for p in synth_profiles if ("bass" in p or "sub" in p or "brass" in p)] or list(synth_profiles)
    lead_profs = [p for p in synth_profiles if ("lead" in p or "pluck" in p or "fm" in p or "keys" in p or "brass" in p)] or list(synth_profiles)

    mix = np.zeros((n_samp, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    bass_notes_ref: List[Dict[str, Any]] = []

    # Generate bass track first if present so chords can intentionally double octaves
    order = sorted(range(n_tracks), key=lambda i: 0 if roles[i] == "bass" else 1)
    for ti in order:
        role = roles[ti]
        kind = trk_kinds[ti]
        pan = float(np.clip(pans[ti], -0.88, 0.88))
        notes = _generate_v6_track_notes(
            role=role, root_pc=root_pc, scale=scale, dur_s=dur_s, bpm=bpm, rng=rng,
            rest_t0=rest_t0, dense_poly=(dense_poly or n_tracks >= 3),
            bass_ref_notes=bass_notes_ref,
        )
        if not notes:
            continue
        if role == "bass":
            bass_notes_ref = list(notes)

        atk_used = 0.01
        if kind == "sf2":
            sf_role = "swell_pad" if "pad" in role else ("arp" if role == "lead" else role)
            trk, _ = v5d._render_sf2_track(sf2_bank, sf_role, notes, dur_s, sr, rng)
            if abs(global_cents) > 1.0:
                # Re-render with global detune directly via SF2Bank when jitter active
                progs = sorted(sf2_bank.presets.keys())
                prog_sel = int(rng.choice(progs))
                tups = [(int(nt["pitch_midi"]), float(nt["onset_s"]), float(nt["offset_s"]), int(round(45 + 75 * float(nt["vel"])))) for nt in notes]
                trk, _ = sf2_bank.render_track(prog_sel, tups, dur_s, sr, track_pan=0.0, detune_cents=global_cents, rng=rng)
            # Optional overdrive on acoustic/electric guitar or organ/bass tracks (20% or forced)
            if (force_univ_phys or float(rng.random()) < 0.18) and role in ("chords", "lead", "bass"):
                trk = _apply_overdrive_cab(trk, float(rng.uniform(4.0, 10.0)), float(rng.uniform(2200.0, 4800.0)), sr)
        else:
            if "pad" in role:
                prof = str(rng.choice(pad_profs))
                atk_ov = float(rng.uniform(0.38, 0.92)) if (role == "ultra_slow_pad" or force_slow_pad) else None
            elif role == "bass":
                prof = str(rng.choice(bass_profs))
                atk_ov = None
            else:
                prof = str(rng.choice(lead_profs))
                atk_ov = None
            trk, atk_used = _render_v6_elec_track(prof, notes, dur_s, sr, rng, global_cents=global_cents, atk_override_s=atk_ov)

        # Optional per-track stereo chorus (30%) or sidechain pumping on pads/chords (25% or forced)
        if float(rng.random()) < 0.30:
            trk = _apply_stereo_chorus_lfo(trk, float(rng.uniform(0.4, 2.2)), float(rng.uniform(2.0, 6.5)), float(rng.uniform(0.25, 0.50)), sr, rng)
        if ("pad" in role or role == "chords") and (force_univ_phys or float(rng.random()) < 0.22):
            trk = _apply_sidechain_pump(trk, bpm, float(rng.uniform(3.0, 6.5)), sr, rng)

        # Realistic buried-voice dynamic hierarchy (`-11..0 dB`, pads intentionally quieter `-11..-3 dB`)
        if "pad" in role and (force_slow_pad or n_tracks >= 3):
            rel_db = float(rng.uniform(-11.0, -2.5))
        elif dense_poly or n_tracks >= 3:
            rel_db = float(rng.uniform(-9.0, 0.0))
        else:
            rel_db = float(rng.uniform(-5.0, 0.0))
        trk = v5d._normalize_track_rms(trk, 0.14 * (10.0 ** (rel_db / 20.0)))
        trk = v5d._pan_stereo_track(trk, pan)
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
                "is_slow_swell": bool(nt.get("is_slow_swell", False) or atk_used >= 0.20),
            })

    # Optional non-note transient distractors (30% or forced, never inside explicit rest windows)
    if (force_univ_phys or float(rng.random()) < 0.28) and not has_rest:
        mix = (mix + _synth_non_note_distractors(dur_s, bpm, sr, rng, rest_t0=rest_t0, rms_target=float(rng.uniform(0.03, 0.07)))).astype(np.float32)

    # Optional tempo-synced stereo delay (22% when no rest tail)
    if not has_rest and (force_univ_phys or float(rng.random()) < 0.22):
        d_s = (60.0 / bpm) * float(rng.choice([0.375, 0.5, 0.75]))
        mix = _apply_tempo_delay(mix, d_s, float(rng.uniform(0.22, 0.42)), float(rng.uniform(0.14, 0.28)), sr, ping_pong=True)

    rest_windows_s: List[List[float]] = []
    use_rev = has_rest or (force_rt60_s is not None) or (float(rng.random()) < 0.50)
    if use_rev:
        rt60_u = float(force_rt60_s) if force_rt60_s is not None else float(rng.uniform(1.1, 2.3))
        wet_u = float(force_wet_db) if force_wet_db is not None else float(rng.uniform(-12.5, -3.5))
        mix = v5d.apply_diffuse_reverb_v5(mix, rt60_s=rt60_u, wet_db=wet_u, sr=sr, rng=rng)
    if has_rest and rest_t0 is not None:
        max_off = max((float(g["offset_s"]) for g in gt_all), default=rest_t0)
        r_start = min(dur_s - 0.15, max_off + 0.20)
        if dur_s - r_start >= 0.30:
            rest_windows_s.append([round(r_start, 3), round(dur_s - 0.05, 3)])

    pk = float(np.max(np.abs(mix))) + 1e-7
    if pk > 0.92:
        mix = (mix * (0.90 / pk)).astype(np.float32)
    gt_all.sort(key=lambda g: (float(g["onset_s"]), int(g["pitch_midi"]), int(g["track_id"])))
    return mix, gt_all, {"mode": mode, "n_tracks": n_tracks, "global_cents": round(global_cents, 2), "rest_windows_s": rest_windows_s}


def build_vs6_selection_suite(train_sf2_bank: Any, sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """Deterministic within-train-domain `VS6_01..VS6_30` checkpoint-selection suite (ZERO `TimGM6mb`, ZERO `G06`)."""
    items: List[Dict[str, Any]] = []
    # 1..8: Full-FX SF2 & hybrid dense mixes
    for i in range(8):
        md = "acoustic_full_fx" if i < 4 else "hybrid"
        w, gt, meta = generate_v6_mix(train_sf2_bank, TRAIN_V6_SYNTH_PROFILES, seed=62_000_100 + i * 37, dur_s=6.0, sr=sr, mode=md, dense_poly=(i % 2 == 1))
        items.append({"clip_id": f"VS6_{i+1:02d}", "group": md, "wav": w, "gt": gt, "sr": sr, "meta": meta})
    # 9..14: Buried ultra-slow-swell pad mixes (`380..920 ms` atk)
    for i in range(6):
        w, gt, meta = generate_v6_mix(train_sf2_bank, TRAIN_V6_SYNTH_PROFILES, seed=62_001_100 + i * 41, dur_s=6.0, sr=sr, mode="hybrid" if i < 3 else "electronic", n_tracks_override=3, force_slow_pad=True, force_rest_tail=False)
        items.append({"clip_id": f"VS6_{i+9:02d}", "group": "slow_pad", "wav": w, "gt": gt, "sr": sr, "meta": meta})
    # 15..20: Universal physics stress (rolls, bends, overdrive, pumping, tuning jitter, distractors)
    for i in range(6):
        w, gt, meta = generate_v6_mix(train_sf2_bank, TRAIN_V6_SYNTH_PROFILES, seed=62_002_100 + i * 43, dur_s=6.0, sr=sr, mode="hybrid" if i < 3 else "electronic", n_tracks_override=3, force_univ_phys=True, force_rest_tail=False)
        items.append({"clip_id": f"VS6_{i+15:02d}", "group": "univ_phys", "wav": w, "gt": gt, "sr": sr, "meta": meta})
    # 21..26: Explicit diffuse reverb-tail rest controls (`swFP == 0` guard!)
    for i in range(6):
        rt60 = [1.2, 1.5, 1.8, 2.0, 2.2, 2.4][i]
        wdb = [-12.0, -8.0, -5.0, -8.0, -5.0, -3.5][i]
        if i % 2 == 0:
            w, gt, meta = v5d.generate_reverb_rest_control_clip(train_sf2_bank, None, seed=62_003_100 + i * 53, rt60_s=rt60, wet_db=wdb, dur_s=4.5, sr=sr)
        else:
            prof = v5d.TRAIN_SYNTH_PROFILES[i % len(v5d.TRAIN_SYNTH_PROFILES)]
            w, gt, meta = v5d.generate_reverb_rest_control_clip(None, prof, seed=62_003_100 + i * 53, rt60_s=rt60, wet_db=wdb, dur_s=4.5, sr=sr)
        items.append({"clip_id": f"VS6_{i+21:02d}", "group": "rest_ctrl", "wav": w, "gt": gt, "sr": sr, "meta": meta})
    # 27..30: Pure unpitched swipe/percussion distractor null controls (`0` GT notes -> MUST emit `0` FPs!)
    for i in range(4):
        rng_n = np.random.default_rng(62_004_100 + i * 59)
        w = _synth_non_note_distractors(4.0, 108.0 + i * 8.0, sr, rng_n, rms_target=0.14)
        items.append({"clip_id": f"VS6_{i+27:02d}", "group": "noise_ctrl", "wav": w, "gt": [], "sr": sr, "meta": {"rest_windows_s": [[0.0, 4.0]]}})
    return items


def build_v6_unseen_stress_suites(val_sf2_bank: Any, sr: int = SR_DEFAULT) -> Dict[str, List[Dict[str, Any]]]:
    """Build strictly unseen `SlowSwell_01..08`, `UnivPhys_01..12`, and `NoiseNull_01..04` using `TimGM6mb` + `UNSEEN_VAL_V6`."""
    slow_items: List[Dict[str, Any]] = []
    for i in range(8):
        w, gt, meta = generate_v6_mix(
            val_sf2_bank, UNSEEN_VAL_V6_SYNTH_PROFILES, seed=86_001_000 + i * 67, dur_s=6.0, sr=sr,
            mode="hybrid" if i < 4 else "electronic", n_tracks_override=3 if i < 6 else 4,
            force_slow_pad=True, force_rest_tail=False, dense_poly=True,
        )
        slow_items.append({"clip_id": f"SlowSwell_{i+1:02d}", "wav": w, "gt": gt, "sr": sr, "meta": meta})

    phys_items: List[Dict[str, Any]] = []
    for i in range(12):
        w, gt, meta = generate_v6_mix(
            val_sf2_bank, UNSEEN_VAL_V6_SYNTH_PROFILES, seed=86_002_000 + i * 71, dur_s=6.0, sr=sr,
            mode="hybrid" if i < 6 else "electronic", n_tracks_override=3 if i < 8 else 4,
            force_univ_phys=True, force_rest_tail=False, dense_poly=(i % 2 == 1),
        )
        phys_items.append({"clip_id": f"UnivPhys_{i+1:02d}", "wav": w, "gt": gt, "sr": sr, "meta": meta})

    noise_items: List[Dict[str, Any]] = []
    for i in range(4):
        rng_n = np.random.default_rng(86_003_000 + i * 73)
        w = _synth_non_note_distractors(4.0, 96.0 + i * 11.0, sr, rng_n, rms_target=0.14)
        noise_items.append({"clip_id": f"NoiseNull_{i+1:02d}", "wav": w, "gt": [], "sr": sr, "meta": {"rest_windows_s": [[0.0, 4.0]]}})

    return {"slow_swell": slow_items, "univ_phys": phys_items, "noise_null": noise_items}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4]
    bank = sfl.load_train_sf2_bank(root)
    # Audit all 12 train + 8 unseen val profiles for clean h1..3 >= 50% pitch fidelity!
    for label, profs in (("TRAIN", TRAIN_V6_SYNTH_PROFILES), ("UNSEEN_VAL", UNSEEN_VAL_V6_SYNTH_PROFILES)):
        for pr in profs:
            rng = np.random.default_rng(1234)
            seg, _, _ = render_v6_electronic_note(pr, 69, 0.75, 0.85, 44100, rng, atk_override_s=0.05)
            mono = 0.5 * (seg[:, 0] + seg[:, 1]).astype(np.float64)
            s = mono[int(0.10 * 44100) : int(0.65 * 44100)]
            n_fft = 16384
            sp = np.abs(np.fft.rfft(s[:n_fft] * np.hanning(min(len(s), n_fft)), n=n_fft)) ** 2
            fr = np.fft.rfftfreq(n_fft, 1.0 / 44100.0)
            tot = float(np.sum(sp)) + 1e-18
            h13 = sum(float(np.sum(sp[(fr >= h * 440.0 * 0.96) & (fr <= h * 440.0 * 1.04)])) for h in (1, 2, 3)) / tot
            assert h13 >= 0.50, f"Profile {pr} failed pitch audit: h1..3={h13:.3f}"
            print(f"  [OK] {label:10s} {pr:28s}: h1..3={h13*100:5.1f}%")
    w, gt, meta = generate_v6_mix(bank, TRAIN_V6_SYNTH_PROFILES, seed=6001, force_slow_pad=True, force_univ_phys=True)
    assert np.all(np.isfinite(w)) and len(gt) > 0
    print(f"[PASS] v6_data_lab.py self-test OK (20/20 profiles pitch-audited, mix notes={len(gt)}, meta={meta})")
