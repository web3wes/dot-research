#!/usr/bin/env python3
"""Zero-Leak Procedural Multi-Physics Audio Synthesizer v3 (`E105-R4` / `E105-R6` Driven).

Strictly pure mathematical / physical synthesis (`0` file reads, `0` benchmark audio, `0` VSTs,
`0` sample libraries, `0` banks, `0` blind files; imports ONLY `math`, `dataclasses`, `typing`,
`numpy`, `scipy.signal`).

Physics & training upgrades directly addressing `E105-R6` diagnosis:
1. True MIDI key-down onset clock (`onset_s = on_s`, zero `-6 dB` lag shift — fixes v2's L662 lag bug!).
2. `16` pure-math acoustic families: v2's `12` families + `supersaw_pad`, `pwm_strings`,
   `sub_oct_linked` (`16'+8'` linked single-gesture organ/sub-osc synth), and `resonant_body_ir`.
3. `4` attack envelope shapes (`linear`, `convex` `t^p`, `scurve`, `lpf_sweep`) up to `600 ms` +
   velocity-to-brightness coupling + slow LFO filter-cutoff wobble + coupled Leslie rotary AM/FM/pan.
4. Calibrated realistic `weak_fund` (`8%` only, `-5..-11 dB`, odd-partial verified — cures v2's `-12`
   missing-fundamental hallucination FPs!).
5. High-polyphony musical arrangements (`6.0 s` chunks, `1..5` tracks, `poly = 1..14`, dense repeated
   chord comping + sustain-pedal re-articulations, `-20..+4 dB` track dynamic spread, `35%` tight-pan).
6. 2-band frequency-dependent stereo plate/hall reverb (`RT60 0.4-3.8 s` + early reflections `10-45 ms`).
7. Strictly disjoint synthetic benchmarks (`E105-R4`):
   - `build_selection_suite_v3()` (`S01..S24`, seeds `19001..19024`): used for checkpoint selection.
   - `build_heldout_test_suite_v3()` (`H01..H24`, seeds `99001..99024`): NEVER touched during training!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import fftconvolve

SR_DEFAULT = 44100
MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88

SYNTH_FAMILIES_V3: Tuple[str, ...] = (
    "power_harm",
    "stiff_struck",
    "pickup_comb",
    "tine_body",
    "drawbar_add",
    "fm_2op",
    "formant_sub",
    "oct_linked",
    "brass_filter_env",
    "bowed_unison",
    "mallet_modal",
    "plucked_body",
    "supersaw_pad",      # 3-5 detuned stereo sawtooth + slow resonant LPF cutoff sweep + chorus
    "pwm_strings",       # PWM-modulated stereo string ensemble + slow swell + deep vibrato + bow noise
    "sub_oct_linked",    # 16'+8' linked single-gesture organ/sub-osc synth (GT = primary pitch ONLY!)
    "resonant_body_ir",  # Velocity-to-brightness coupled string + 3-mode wooden/cabinet resonance
)


def midi_to_hz(k: float) -> float:
    return 440.0 * (2.0 ** ((float(k) - 69.0) / 12.0))


@dataclass(frozen=True)
class InstrumentPatchV3:
    family: str
    roll: float
    inharm_b: float
    pickup_x: float
    tine_ratio: float
    tine_gain: float
    tine_tau: float
    fm_ratio: float
    fm_idx0: float
    fm_idx_sus: float
    fm_tau: float
    formants_hz: Tuple[float, ...]
    formants_q: Tuple[float, ...]
    atk_s: float
    atk_shape: str       # "linear", "convex", "scurve", "lpf_sweep"
    atk_pow: float       # exponent for convex swell (1.4..2.5)
    dec_tau: float
    sus_lvl: float
    rel_s: float
    harm_dec_exp: float
    strike_noise: float
    clack_gain: float
    vib_hz: float
    vib_cents: float
    trem_hz: float
    trem_depth: float
    drive: float
    pan: float
    itd_s: float
    chorus_depth_s: float
    chorus_hz: float
    detune_cents: float
    gain_db: float
    drawbars: Tuple[float, ...] = (1.0, 0.8, 0.5, 0.4, 0.0, 0.25, 0.0, 0.15)
    h1_atten_db: float = 0.0
    sub_oct_db: float = -99.0   # > -20 dB: linked 0.5*f0 sub-octave (single-gesture 16'+8'!)
    unison_voices: int = 1
    unison_spread_ct: float = 0.0
    scoop_cents: float = 0.0
    scoop_tau: float = 0.035
    filt_bloom_s: float = 0.0
    lfo_filt_hz: float = 0.0    # > 0: slow filter-cutoff wobble on held notes (retrigger trap!)
    lfo_filt_depth: float = 0.0
    pwm_duty: float = 0.5
    pwm_lfo_hz: float = 0.0
    breath_noise: float = 0.0
    key_pan_slope: float = 0.0
    asym_drive: float = 0.0
    stereo_width_s: float = 0.0
    autopan_hz: float = 0.0
    autopan_depth: float = 0.0
    rotary_hz: float = 0.0      # > 0: coupled Leslie rotary AM + FM + stereo pan


def sample_random_patch_v3(
    rng: np.random.Generator,
    family: Optional[str] = None,
    role: Optional[str] = None,
    pan_override: Optional[float] = None,
    atk_range: Optional[Tuple[float, float]] = None,
) -> InstrumentPatchV3:
    if family is not None:
        fam = family
    elif role == "pad_chords":
        fam = str(rng.choice(["supersaw_pad", "pwm_strings", "bowed_unison", "formant_sub", "brass_filter_env", "sub_oct_linked"]))
    elif role == "bass_groove":
        fam = str(rng.choice(["plucked_body", "formant_sub", "sub_oct_linked", "power_harm", "fm_2op", "supersaw_pad", "resonant_body_ir"]))
    elif role == "keys_comp":
        fam = str(rng.choice(["stiff_struck", "tine_body", "pickup_comb", "drawbar_add", "sub_oct_linked", "resonant_body_ir", "fm_2op", "oct_linked"]))
    elif role == "high_chime":
        fam = str(rng.choice(["mallet_modal", "fm_2op", "tine_body", "oct_linked"]))
    elif role == "pluck_riff":
        fam = str(rng.choice(["plucked_body", "pickup_comb", "resonant_body_ir", "stiff_struck", "fm_2op"]))
    elif role == "brass_stabs":
        fam = str(rng.choice(["brass_filter_env", "formant_sub", "supersaw_pad", "power_harm"]))
    else:
        fam = str(SYNTH_FAMILIES_V3[int(rng.integers(0, len(SYNTH_FAMILIES_V3)))])

    roll = float(rng.uniform(0.55, 2.35))
    if fam in ("supersaw_pad", "pwm_strings"):
        roll = float(rng.uniform(0.65, 1.55))
    inharm_b = float(10.0 ** rng.uniform(-5.2, -3.3)) if (fam in ("stiff_struck", "plucked_body", "resonant_body_ir") or rng.random() < 0.22) else 0.0
    pickup_x = float(rng.uniform(0.06, 0.44))
    tine_ratio = float(rng.uniform(6.5, 13.5))
    tine_gain = float(rng.uniform(0.15, 0.55)) if fam == "tine_body" else 0.0
    tine_tau = float(rng.uniform(0.020, 0.095))
    fm_ratios = (1.0, 1.414, 2.0, 2.756, 3.0, 1.5, 3.5, 4.0, 4.18, 5.40, 7.0)
    fm_ratio = float(fm_ratios[int(rng.integers(0, len(fm_ratios)))])
    fm_idx0 = float(rng.uniform(0.8, 4.4)) if fam == "fm_2op" else 0.0
    fm_idx_sus = float(fm_idx0 * rng.uniform(0.06, 0.45))
    fm_tau = float(rng.uniform(0.04, 0.35))

    n_form = 3 if fam == "resonant_body_ir" else int(rng.integers(2, 4))
    formants_hz = tuple(float(10.0 ** rng.uniform(math.log10(180.0), math.log10(4800.0))) for _ in range(n_form))
    formants_q = tuple(float(rng.uniform(1.5, 6.5)) for _ in range(n_form))

    # Rich attack duration & shape coverage (directly covering crisp + 60..600 ms slow swells!)
    if atk_range is not None:
        atk_s = float(10.0 ** rng.uniform(math.log10(atk_range[0]), math.log10(atk_range[1])))
    elif fam in ("supersaw_pad", "pwm_strings", "bowed_unison") or role == "pad_chords":
        atk_s = float(10.0 ** rng.uniform(math.log10(0.045), math.log10(0.580)))
    elif fam in ("brass_filter_env",):
        atk_s = float(10.0 ** rng.uniform(math.log10(0.020), math.log10(0.240)))
    elif fam in ("formant_sub",) and rng.random() < 0.50:
        atk_s = float(10.0 ** rng.uniform(math.log10(0.040), math.log10(0.450)))
    elif fam in ("drawbar_add", "mallet_modal", "plucked_body", "resonant_body_ir"):
        atk_s = float(rng.uniform(0.002, 0.018))
    elif rng.random() < 0.16:
        atk_s = float(10.0 ** rng.uniform(math.log10(0.080), math.log10(0.450)))
    else:
        atk_s = float(10.0 ** rng.uniform(math.log10(0.002), math.log10(0.070)))

    if atk_s >= 0.045:
        atk_shape = str(rng.choice(["convex", "scurve", "lpf_sweep", "linear"], p=[0.35, 0.30, 0.25, 0.10]))
    else:
        atk_shape = "lpf_sweep" if (fam in ("brass_filter_env", "supersaw_pad") and rng.random() < 0.45) else "linear"
    atk_pow = float(rng.uniform(1.40, 2.45)) if atk_shape == "convex" else 1.0

    dec_tau = float(10.0 ** rng.uniform(math.log10(0.08), math.log10(3.2)))
    if fam in ("drawbar_add", "formant_sub", "bowed_unison", "brass_filter_env", "supersaw_pad", "pwm_strings", "sub_oct_linked"):
        sus_lvl = float(rng.uniform(0.65, 1.0))
    elif fam in ("mallet_modal", "plucked_body"):
        sus_lvl = float(rng.uniform(0.02, 0.25))
    else:
        sus_lvl = float(rng.uniform(0.08, 0.58))

    if fam in ("supersaw_pad", "pwm_strings", "bowed_unison") or role == "pad_chords":
        rel_s = float(10.0 ** rng.uniform(math.log10(0.15), math.log10(1.20)))
    else:
        rel_s = float(10.0 ** rng.uniform(math.log10(0.020), math.log10(0.70)))

    if fam in ("plucked_body", "resonant_body_ir"):
        harm_dec_exp = float(rng.uniform(0.65, 1.55))
    elif fam in ("stiff_struck", "pickup_comb", "tine_body", "mallet_modal"):
        harm_dec_exp = float(rng.uniform(0.25, 0.90))
    else:
        harm_dec_exp = float(rng.uniform(0.0, 0.30))

    strike_noise = (
        float(rng.uniform(0.025, 0.15))
        if (fam in ("stiff_struck", "pickup_comb", "drawbar_add", "plucked_body", "mallet_modal", "resonant_body_ir") and rng.random() < 0.60)
        else 0.0
    )
    clack_gain = float(rng.uniform(0.02, 0.08)) if rng.random() < 0.16 else 0.0

    # Deep vibrato on bowed/PWM strings & pads (retrigger immunity!)
    if fam in ("pwm_strings", "bowed_unison") and rng.random() < 0.80:
        vib_hz = float(rng.uniform(4.2, 7.2))
        vib_cents = float(rng.uniform(14.0, 44.0))
    elif rng.random() < 0.24:
        vib_hz = float(rng.uniform(3.8, 7.2))
        vib_cents = float(rng.uniform(7.0, 34.0))
    else:
        vib_hz, vib_cents = 0.0, 0.0

    trem_hz = float(rng.uniform(3.5, 8.5)) if rng.random() < 0.16 else 0.0
    trem_depth = float(rng.uniform(0.18, 0.58)) if trem_hz > 0.0 else 0.0
    drive = float(rng.uniform(1.0, 3.4)) if rng.random() < 0.30 else 1.0
    pan = float(pan_override) if pan_override is not None else float(rng.uniform(-0.90, 0.90))
    itd_s = float(rng.uniform(-0.00038, 0.00038)) if rng.random() < 0.42 else 0.0

    if fam in ("supersaw_pad", "pwm_strings") or rng.random() < 0.34:
        chorus_depth_s = float(rng.uniform(0.0018, 0.0075))
        chorus_hz = float(rng.uniform(0.35, 2.4))
    else:
        chorus_depth_s, chorus_hz = 0.0, 0.0

    detune_cents = float(rng.uniform(-14.0, 14.0))
    # Wide realistic dynamic spread (`-20..+4 dB`, directly training `-45..-68 dB` inner voices!)
    gain_db = float(rng.uniform(-20.0, 4.0))

    db_vec = tuple(float(rng.choice([0.0, 0.0, 0.25, 0.5, 0.8, 1.0])) for _ in range(8))
    if max(db_vec) <= 0.0:
        db_vec = (1.0, 0.6, 0.0, 0.4, 0.0, 0.2, 0.0, 0.1)

    # E105-R6 FIX #2: Realistic calibrated `weak_fund` (`8%` only, `-5..-11 dB`, NEVER rampant `-18 dB`!)
    h1_atten_db = float(rng.uniform(-11.0, -5.0)) if (fam in ("stiff_struck", "pickup_comb", "brass_filter_env", "plucked_body") and rng.random() < 0.18) else 0.0
    # Linked 16'+8' sub-octave (single-gesture instrument where weaker `0.5*f0` rides beneath `f0`!)
    sub_oct_db = float(rng.uniform(-13.5, -5.0)) if fam == "sub_oct_linked" else (-99.0)

    if fam == "supersaw_pad":
        unison_voices = int(rng.choice([3, 3, 4]))
        unison_spread_ct = float(rng.uniform(10.0, 26.0))
    elif fam in ("pwm_strings", "bowed_unison") or rng.random() < 0.22:
        unison_voices = int(rng.choice([2, 3]))
        unison_spread_ct = float(rng.uniform(5.0, 22.0))
    else:
        unison_voices, unison_spread_ct = 1, 0.0

    if fam in ("plucked_body", "resonant_body_ir") and rng.random() < 0.45:
        scoop_cents = float(rng.uniform(16.0, 52.0))
        scoop_tau = float(rng.uniform(0.015, 0.042))
    elif fam in ("brass_filter_env", "bowed_unison", "pwm_strings") and rng.random() < 0.30:
        scoop_cents = float(rng.uniform(-65.0, -16.0))
        scoop_tau = float(rng.uniform(0.030, 0.085))
    else:
        scoop_cents, scoop_tau = 0.0, 0.035

    if fam in ("brass_filter_env", "supersaw_pad") or atk_shape == "lpf_sweep":
        filt_bloom_s = float(rng.uniform(0.055, 0.480))
    else:
        filt_bloom_s = 0.0

    # LFO filter-cutoff wobble on pads/synths (anti-retrigger training!)
    if fam in ("supersaw_pad", "pwm_strings", "formant_sub") and rng.random() < 0.45:
        lfo_filt_hz = float(rng.uniform(0.45, 4.2))
        lfo_filt_depth = float(rng.uniform(0.20, 0.55))
    else:
        lfo_filt_hz, lfo_filt_depth = 0.0, 0.0

    pwm_duty = float(rng.uniform(0.18, 0.45)) if fam == "pwm_strings" else 0.5
    pwm_lfo_hz = float(rng.uniform(0.35, 2.5)) if fam == "pwm_strings" else 0.0
    breath_noise = float(rng.uniform(0.015, 0.065)) if fam in ("bowed_unison", "pwm_strings", "brass_filter_env") else 0.0
    asym_drive = float(rng.uniform(0.15, 0.50)) if (drive > 1.2 and rng.random() < 0.48) else 0.0
    stereo_width_s = float(rng.uniform(0.0010, 0.0075)) if (fam in ("supersaw_pad", "pwm_strings") or rng.random() < 0.38) else 0.0
    autopan_hz = float(rng.uniform(0.6, 4.5)) if rng.random() < 0.14 else 0.0
    autopan_depth = float(rng.uniform(0.15, 0.55)) if autopan_hz > 0.0 else 0.0
    rotary_hz = float(rng.uniform(0.8, 6.8)) if (fam in ("drawbar_add", "sub_oct_linked") and rng.random() < 0.42) else 0.0

    return InstrumentPatchV3(
        family=fam, roll=roll, inharm_b=inharm_b, pickup_x=pickup_x,
        tine_ratio=tine_ratio, tine_gain=tine_gain, tine_tau=tine_tau,
        fm_ratio=fm_ratio, fm_idx0=fm_idx0, fm_idx_sus=fm_idx_sus, fm_tau=fm_tau,
        formants_hz=formants_hz, formants_q=formants_q,
        atk_s=atk_s, atk_shape=atk_shape, atk_pow=atk_pow,
        dec_tau=dec_tau, sus_lvl=sus_lvl, rel_s=rel_s,
        harm_dec_exp=harm_dec_exp, strike_noise=strike_noise, clack_gain=clack_gain,
        vib_hz=vib_hz, vib_cents=vib_cents, trem_hz=trem_hz, trem_depth=trem_depth,
        drive=drive, pan=pan, itd_s=itd_s, chorus_depth_s=chorus_depth_s, chorus_hz=chorus_hz,
        detune_cents=detune_cents, gain_db=gain_db, drawbars=db_vec,
        h1_atten_db=h1_atten_db, sub_oct_db=sub_oct_db,
        unison_voices=unison_voices, unison_spread_ct=unison_spread_ct,
        scoop_cents=scoop_cents, scoop_tau=scoop_tau,
        filt_bloom_s=filt_bloom_s, lfo_filt_hz=lfo_filt_hz, lfo_filt_depth=lfo_filt_depth,
        pwm_duty=pwm_duty, pwm_lfo_hz=pwm_lfo_hz, breath_noise=breath_noise,
        asym_drive=asym_drive, stereo_width_s=stereo_width_s,
        autopan_hz=autopan_hz, autopan_depth=autopan_depth, rotary_hz=rotary_hz,
    )


def _formant_gain(f_hz: float, formants_hz: Tuple[float, ...], formants_q: Tuple[float, ...]) -> float:
    g = 0.18
    for fc, q in zip(formants_hz, formants_q):
        x = (f_hz - fc) / max(fc / max(q, 0.5), 25.0)
        g += 1.0 / (1.0 + x * x)
    return g


def synth_note_mono_v3(
    pitch_midi: int,
    dur_s: float,
    vel: float,
    patch: InstrumentPatchV3,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    max_harm: int = 16,
    global_tuning_cents: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Render one physical mono note waveform + metadata `-6 dB` lag (GT onset stays exact `t_cmd`!)."""
    tail_s = min(1.80, max(0.030, 2.4 * patch.rel_s))
    tot_s = dur_s + tail_s
    n = max(16, int(round(tot_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)

    f0 = midi_to_hz(float(pitch_midi) + (patch.detune_cents + global_tuning_cents) / 100.0)
    f_nyq = 0.45 * float(sr)

    # 4 physical attack shapes (`linear`, `convex`, `scurve`, `lpf_sweep`)
    atk_s = max(0.0015, min(patch.atk_s, 0.85 * dur_s))
    u = np.minimum(1.0, t / atk_s)
    if patch.atk_shape == "convex":
        env_atk = u ** max(1.1, patch.atk_pow)
    elif patch.atk_shape == "scurve":
        env_atk = 0.5 * (1.0 - np.cos(math.pi * u))
    elif patch.atk_shape == "lpf_sweep":
        # Fundamental enters gently while filter sweeps upper harmonics open!
        env_atk = np.minimum(1.0, t / max(0.015, 0.35 * atk_s)) ** 1.25
    else:
        env_atk = u

    env_dec = patch.sus_lvl + (1.0 - patch.sus_lvl) * np.exp(-np.maximum(t - atk_s, 0.0) / max(patch.dec_tau, 0.02))
    env_rel = np.where(t <= dur_s, 1.0, np.exp(-np.maximum(t - dur_s, 0.0) / max(patch.rel_s / 3.0, 0.005)))
    env = env_atk * env_dec * env_rel

    pk_e = float(np.max(env))
    atk_lag_m6 = (float(int(np.argmax(env >= 0.5 * pk_e))) / float(sr)) if pk_e > 1e-12 else 0.0

    # Instantaneous phase with vibrato + rotary FM + attack scoop
    phase_mod = np.zeros(n, dtype=np.float64)
    if patch.vib_hz > 0.0 and patch.vib_cents > 0.0:
        vib_phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        vib_depth_rad = (patch.vib_cents / 1200.0) * math.log(2.0)
        # Vibrato often swells in smoothly over ~120 ms on strings/pads!
        vib_ramp = np.minimum(1.0, t / 0.14) if patch.atk_s >= 0.05 else 1.0
        phase_mod += -(vib_depth_rad / (2.0 * math.pi * patch.vib_hz)) * vib_ramp * (
            np.cos(2.0 * math.pi * patch.vib_hz * t + vib_phi0) - math.cos(vib_phi0)
        )
    if patch.rotary_hz > 0.1:
        rot_phi = float(rng.uniform(0.0, 2.0 * math.pi))
        rot_fm_rad = (16.0 / 1200.0) * math.log(2.0)
        phase_mod += -(rot_fm_rad / (2.0 * math.pi * patch.rotary_hz)) * (
            np.cos(2.0 * math.pi * patch.rotary_hz * t + rot_phi) - math.cos(rot_phi)
        )
    if abs(patch.scoop_cents) > 1.0:
        sc_rad = (patch.scoop_cents / 1200.0) * math.log(2.0)
        tau_sc = max(0.008, patch.scoop_tau)
        phase_mod += sc_rad * tau_sc * (1.0 - np.exp(-t / tau_sc))

    # Velocity-to-brightness tilt (soft notes darker, loud notes brighter — real acoustic physics!)
    vel_roll_shift = 0.55 * (0.75 - float(np.clip(vel, 0.2, 1.0)))
    eff_roll = max(0.35, patch.roll + vel_roll_shift)

    # LFO filter wobble factor on upper harmonics (`h >= 2`)
    lfo_wob = None
    if patch.lfo_filt_hz > 0.0 and patch.lfo_filt_depth > 0.0:
        phi_lfo = float(rng.uniform(0.0, 2.0 * math.pi))
        lfo_wob = 1.0 + patch.lfo_filt_depth * np.sin(2.0 * math.pi * patch.lfo_filt_hz * t + phi_lfo)

    nv = max(1, min(5, int(patch.unison_voices)))
    if nv == 1:
        voice_offsets = (0.0,)
    else:
        voice_offsets = tuple(np.linspace(-patch.unison_spread_ct, patch.unison_spread_ct, nv).tolist())

    y = np.zeros(n, dtype=np.float32)
    env_f32 = env.astype(np.float32)
    t_f32 = t.astype(np.float32)
    h1_g = 10.0 ** (patch.h1_atten_db / 20.0) if patch.h1_atten_db < -0.05 else 1.0
    lfo_f32 = (lfo_wob - 1.0).astype(np.float32) if lfo_wob is not None else None

    # Optional linked single-gesture sub-octave (`16'+8'` organ / sub-osc synth bass!)
    if patch.sub_oct_db > -25.0 and 0.5 * f0 >= 24.0:
        sub_g = float(10.0 ** (patch.sub_oct_db / 20.0))
        phi_s = float(rng.uniform(0.0, 2.0 * math.pi))
        ps = np.remainder(2.0 * math.pi * (0.5 * f0) * (t + phase_mod) + phi_s, 2.0 * math.pi).astype(np.float32)
        s1 = np.sin(ps)
        # sin(3x) = 3*sin(x) - 4*sin^3(x) (exact, zero extra trig!)
        s3 = 3.0 * s1 - 4.0 * (s1 * s1 * s1)
        y += (sub_g * env_f32) * (s1 + 0.25 * s3)

    # Fast exact Chebyshev harmonic recurrence (for inharm_b == 0) + float32 vectorized trig!
    max_h_eff = min(max_harm, 12 if nv >= 3 else max_harm)
    has_inharm = patch.inharm_b > 1e-9
    for v_ct in voice_offsets:
        f_v = f0 * (2.0 ** (v_ct / 1200.0))
        phase_base_64 = 2.0 * math.pi * f_v * (t + phase_mod)
        if patch.family == "fm_2op":
            phi_c0 = float(rng.uniform(0.0, 2.0 * math.pi))
            phi_m0 = float(rng.uniform(0.0, 2.0 * math.pi))
            idx_t = (patch.fm_idx_sus + (patch.fm_idx0 - patch.fm_idx_sus) * np.exp(-t_f32 / max(patch.fm_tau, 0.015))).astype(np.float32)
            max_safe_idx = float(max(0.2, min(4.8, (f_nyq / max(f_v, 20.0) - 1.0) / max(patch.fm_ratio, 0.5))))
            idx_t = np.minimum(idx_t, max_safe_idx)
            pb_c = np.remainder(phase_base_64 + phi_c0, 2.0 * math.pi).astype(np.float32)
            pb_m = np.remainder(patch.fm_ratio * phase_base_64 + phi_m0, 2.0 * math.pi).astype(np.float32)
            y += np.sin(pb_c + idx_t * np.sin(pb_m)) * env_f32
        else:
            n_h = min(max_h_eff, int(f_nyq // max(f_v, 15.0)))
            if patch.family == "drawbar_add":
                n_h = min(n_h, len(patch.drawbars))
            elif patch.family == "mallet_modal":
                n_h = min(n_h, 6)

            # Precompute exact cos/sin recurrence for `h = 1..n_h` when `inharm_b == 0` (1 trig call vs 16!)
            if not has_inharm:
                pb1 = np.remainder(phase_base_64, 2.0 * math.pi).astype(np.float32)
                c1 = np.cos(pb1)
                s1 = np.sin(pb1)
                ch_cur, sh_cur = c1, s1
            else:
                pb1 = None
                c1 = s1 = ch_cur = sh_cur = None

            yv = np.zeros(n, dtype=np.float32)
            for h in range(1, max(1, n_h) + 1):
                if has_inharm:
                    fh_ratio = float(h) * math.sqrt(1.0 + patch.inharm_b * float(h * h))
                else:
                    fh_ratio = float(h)
                fh = f_v * fh_ratio
                if fh >= f_nyq:
                    break
                if patch.family == "drawbar_add":
                    amp_h = float(patch.drawbars[h - 1])
                    if amp_h <= 1e-6:
                        if not has_inharm and h < n_h:
                            ch_cur, sh_cur = ch_cur * c1 - sh_cur * s1, sh_cur * c1 + ch_cur * s1
                        continue
                elif patch.family == "pickup_comb":
                    comb = abs(math.sin(math.pi * float(h) * patch.pickup_x))
                    amp_h = (0.15 + 0.85 * comb) / (float(h) ** eff_roll)
                elif patch.family == "tine_body":
                    amp_h = 1.0 / (float(h) ** max(1.65, eff_roll))
                elif patch.family in ("formant_sub", "plucked_body", "resonant_body_ir"):
                    amp_h = _formant_gain(fh, patch.formants_hz, patch.formants_q) / (float(h) ** min(1.35, eff_roll))
                elif patch.family == "oct_linked":
                    amp_h = (1.0 / (float(h) ** eff_roll)) * (1.55 if (h % 2 == 0) else 0.85)
                elif patch.family == "pwm_strings":
                    duty_mod = abs(math.sin(math.pi * float(h) * patch.pwm_duty))
                    amp_h = (0.20 + 0.80 * duty_mod) / (float(h) ** eff_roll)
                elif patch.family == "mallet_modal":
                    amp_h = 1.0 / (float(h) ** max(1.8, eff_roll))
                else:
                    amp_h = 1.0 / (float(h) ** eff_roll)

                if h == 1:
                    amp_h *= h1_g
                amp_h *= float(10.0 ** (rng.uniform(-0.10, 0.10)))
                phi_h = float(rng.uniform(0.0, 2.0 * math.pi))

                if has_inharm:
                    sig_h = np.sin(np.remainder(fh_ratio * phase_base_64 + phi_h, 2.0 * math.pi).astype(np.float32))
                else:
                    # sin(h*x + phi_h) = sin(h*x)*cos(phi_h) + cos(h*x)*sin(phi_h)
                    sig_h = sh_cur * math.cos(phi_h) + ch_cur * math.sin(phi_h)
                    if h < n_h:
                        ch_cur, sh_cur = ch_cur * c1 - sh_cur * s1, sh_cur * c1 + ch_cur * s1

                if patch.filt_bloom_s > 1e-4 and h > 1:
                    bloom = 1.0 - np.exp(-t_f32 / float(patch.filt_bloom_s * (0.45 + 0.25 * float(h))))
                    if lfo_f32 is not None:
                        w_h = np.maximum(0.15, 1.0 + lfo_f32 * min(1.0, 0.25 * float(h)))
                        yv += (amp_h * bloom * w_h) * sig_h
                    else:
                        yv += (amp_h * bloom) * sig_h
                elif patch.harm_dec_exp > 0.0 and h > 1:
                    hdec = np.exp(-t_f32 * float((float(h - 1) ** patch.harm_dec_exp) / max(patch.dec_tau * 2.5, 0.12)))
                    yv += (amp_h * hdec) * sig_h
                elif lfo_f32 is not None and h >= 2:
                    w_h = np.maximum(0.15, 1.0 + lfo_f32 * min(1.0, 0.25 * float(h)))
                    yv += (amp_h * w_h) * sig_h
                else:
                    yv += amp_h * sig_h

            y += yv * env_f32

            if patch.family == "tine_body" and patch.tine_gain > 0.0 and patch.tine_ratio * f_v < f_nyq:
                phi_t = float(rng.uniform(0.0, 2.0 * math.pi))
                pt = np.remainder(2.0 * math.pi * (patch.tine_ratio * f_v) * t + phi_t, 2.0 * math.pi).astype(np.float32)
                y += (float(patch.tine_gain) * np.exp(-t_f32 / max(patch.tine_tau, 0.01)) * env_atk.astype(np.float32)) * np.sin(pt)
            elif patch.family == "mallet_modal":
                for m_ratio, m_gain, m_tau in ((2.756, 0.35, 0.055), (5.404, 0.22, 0.032)):
                    if m_ratio * f_v < f_nyq:
                        phi_m = float(rng.uniform(0.0, 2.0 * math.pi))
                        pm = np.remainder(2.0 * math.pi * (m_ratio * f_v) * t + phi_m, 2.0 * math.pi).astype(np.float32)
                        y += (float(m_gain) * np.exp(-t_f32 / m_tau) * env_atk.astype(np.float32)) * np.sin(pm)

    y = y.astype(np.float64)

    if nv > 1:
        y /= math.sqrt(float(nv))

    if patch.strike_noise > 0.0:
        n_stk = min(n, max(8, int(round(0.018 * sr))))
        stk_env = np.exp(-np.arange(n_stk, dtype=np.float64) / max(0.004 * sr, 1.0))
        nz = rng.normal(0.0, 1.0, size=n_stk)
        nz = 0.5 * nz + 0.5 * np.roll(nz, 1)
        y[:n_stk] += patch.strike_noise * stk_env * nz

    if patch.breath_noise > 0.0:
        bn = rng.normal(0.0, 1.0, size=n)
        bn = 0.5 * bn + 0.5 * np.roll(bn, 1)
        bn = 0.5 * bn + 0.5 * np.roll(bn, 2)
        y += patch.breath_noise * env * bn

    if patch.clack_gain > 0.0:
        c0 = int(round(dur_s * sr))
        if 0 < c0 < n - 8:
            nc = min(n - c0, max(8, int(round(0.012 * sr))))
            c_env = np.exp(-np.arange(nc, dtype=np.float64) / max(0.0025 * sr, 1.0))
            cnz = rng.normal(0.0, 1.0, size=nc)
            cnz = cnz - 0.7 * np.roll(cnz, 1)
            y[c0 : c0 + nc] += patch.clack_gain * c_env * cnz

    if patch.trem_hz > 0.0 and patch.trem_depth > 0.0:
        phi_tr = float(rng.uniform(0.0, 2.0 * math.pi))
        y *= (1.0 - 0.5 * patch.trem_depth) + 0.5 * patch.trem_depth * np.sin(2.0 * math.pi * patch.trem_hz * t + phi_tr)

    if patch.drive > 1.02:
        if patch.asym_drive > 0.01:
            y_d = np.tanh(patch.drive * (y + patch.asym_drive * y * y))
            y = (y_d - np.mean(y_d)) / math.tanh(patch.drive)
        else:
            y = np.tanh(patch.drive * y) / math.tanh(patch.drive)

    rms_y = math.sqrt(float(np.mean(y[: max(1, int(round(dur_s * sr)))] ** 2)) + 1e-12)
    if rms_y > 1e-8:
        y = y * (0.20 * float(vel) * (10.0 ** (patch.gain_db / 20.0)) / rms_y)
    return y, atk_lag_m6


def _apply_track_fx_stereo_v3(
    trk_wav: np.ndarray,
    patch: InstrumentPatchV3,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    already_panned: bool = False,
) -> np.ndarray:
    n = trk_wav.shape[0]
    t = np.arange(n, dtype=np.float64) / float(sr)
    if already_panned and trk_wav.ndim == 2:
        L = trk_wav[:, 0].astype(np.float64, copy=True)
        R = trk_wav[:, 1].astype(np.float64, copy=True)
    else:
        ang = (float(np.clip(patch.pan, -0.95, 0.95)) + 1.0) * (math.pi / 4.0)
        L = math.cos(ang) * trk_wav
        R = math.sin(ang) * trk_wav

    if abs(patch.itd_s) > 1e-6:
        idx = np.arange(n, dtype=np.float64)
        shift = patch.itd_s * float(sr)
        if shift > 0:
            R = np.interp(idx - shift, idx, R, left=0.0, right=0.0)
        else:
            L = np.interp(idx + shift, idx, L, left=0.0, right=0.0)

    if patch.chorus_depth_s > 0.0 and patch.chorus_hz > 0.0:
        idx = np.arange(n, dtype=np.float64)
        base_d = 0.009 * float(sr)
        dep = patch.chorus_depth_s * float(sr)
        phi_c = float(rng.uniform(0.0, 2.0 * math.pi))
        d_l = base_d + dep * np.sin(2.0 * math.pi * patch.chorus_hz * t + phi_c)
        d_r = base_d - dep * np.sin(2.0 * math.pi * patch.chorus_hz * t + phi_c)
        L = 0.70 * L + 0.38 * np.interp(idx - d_l, idx, L, left=0.0, right=0.0)
        R = 0.70 * R + 0.38 * np.interp(idx - d_r, idx, R, left=0.0, right=0.0)

    if patch.stereo_width_s > 1e-5:
        d_s = max(1, int(round(patch.stereo_width_s * float(sr))))
        if d_s < n:
            L_del = np.zeros_like(L)
            R_del = np.zeros_like(R)
            L_del[d_s:] = R[:-d_s]
            R_del[d_s:] = L[:-d_s]
            L = 0.84 * L + 0.24 * L_del - 0.14 * np.roll(L, 1)
            R = 0.84 * R - 0.24 * R_del + 0.14 * np.roll(R, 1)

    if patch.autopan_hz > 0.0 and patch.autopan_depth > 0.0:
        phi_a = float(rng.uniform(0.0, 2.0 * math.pi))
        lfo = patch.autopan_depth * np.sin(2.0 * math.pi * patch.autopan_hz * t + phi_a)
        L *= (1.0 + 0.45 * lfo)
        R *= (1.0 - 0.45 * lfo)

    if patch.rotary_hz > 0.1:
        phi_r = float(rng.uniform(0.0, 2.0 * math.pi))
        lfo_r = np.sin(2.0 * math.pi * patch.rotary_hz * t + phi_r)
        L *= (1.0 + 0.38 * lfo_r)
        R *= (1.0 - 0.38 * lfo_r)

    return np.column_stack([L, R])


def _synth_unpitched_percussion_clutter(
    dur_s: float, rng: np.random.Generator, sr: int = SR_DEFAULT, gain: float = 0.22
) -> np.ndarray:
    n = int(round(dur_s * sr))
    out = np.zeros((n, 2), dtype=np.float64)
    step_s = float(rng.uniform(0.18, 0.34))
    t_cur = float(rng.uniform(0.04, 0.18))
    while t_cur < dur_s - 0.08:
        i0 = int(round(t_cur * sr))
        kind = int(rng.integers(0, 3))
        pan = float(rng.uniform(-0.35, 0.35))
        ang = (pan + 1.0) * (math.pi / 4.0)
        if kind == 0:
            ln = min(n - i0, int(0.095 * sr))
            tt = np.arange(ln, dtype=np.float64) / float(sr)
            ph = 2.0 * math.pi * (42.0 * tt + 125.0 * 0.022 * (1.0 - np.exp(-tt / 0.022)))
            hit = gain * 0.90 * np.exp(-tt / 0.036) * np.sin(ph)
        elif kind == 1:
            ln = min(n - i0, int(0.075 * sr))
            tt = np.arange(ln, dtype=np.float64) / float(sr)
            nz = rng.normal(0.0, 1.0, size=ln)
            nz = nz - 0.45 * np.roll(nz, 1)
            hit = gain * 0.48 * np.exp(-tt / 0.024) * nz
        else:
            ln = min(n - i0, int(0.032 * sr))
            tt = np.arange(ln, dtype=np.float64) / float(sr)
            nz = rng.normal(0.0, 1.0, size=ln)
            nz = nz - 0.85 * np.roll(nz, 1)
            hit = gain * 0.30 * np.exp(-tt / 0.009) * nz
        out[i0 : i0 + ln, 0] += math.cos(ang) * hit
        out[i0 : i0 + ln, 1] += math.sin(ang) * hit
        t_cur += step_s * float(rng.choice([0.5, 1.0, 1.0, 1.5]))
    return out


def apply_stereo_reverb_and_eq_v3(
    wav: np.ndarray,
    rng: np.random.Generator,
    rt60_s: float = 0.0,
    wet: float = 0.0,
    eq_db: float = 0.0,
    noise_db: float = -80.0,
    delay_s: float = 0.0,
    delay_wet: float = 0.0,
    delay_fb: float = 0.25,
    bus_comp_ratio: float = 1.0,
    hpf_hz: float = 0.0,
    lpf_hz: float = 0.0,
    sr: int = SR_DEFAULT,
) -> np.ndarray:
    """Apply stereo delay, 2-band frequency-dependent diffused plate/hall reverb + ERs, EQ, bus comp, noise."""
    n = wav.shape[0]
    out = wav.astype(np.float64, copy=True)

    if delay_s > 0.05 and delay_wet > 1e-4:
        d_samp = max(1, int(round(delay_s * sr)))
        if d_samp < n:
            echo = np.zeros_like(out)
            g = float(delay_wet)
            src = out.copy()
            for tap in range(1, 4):
                off = tap * d_samp
                if off >= n:
                    break
                tap_sig = src[: n - off, [1, 0]] if (tap % 2 == 1) else src[: n - off]
                echo[off:] += g * tap_sig
                g *= float(delay_fb)
            out = (1.0 - 0.35 * delay_wet) * out + echo

    if rt60_s > 0.05 and wet > 1e-4:
        # 2-band frequency-dependent stereo plate/hall IR (HF decays 2.2x faster than LF) + early reflections!
        ir_len = min(n, int(round(min(rt60_s * 1.20, 4.0) * sr)))
        t_ir = np.arange(ir_len, dtype=np.float64) / float(sr)
        dec_lf = np.exp(-6.907755 * t_ir / max(rt60_s, 0.05))
        dec_hf = np.exp(-6.907755 * t_ir / max(rt60_s * 0.45, 0.03))
        pre_n = min(ir_len - 1, int(round(float(rng.uniform(0.008, 0.032)) * sr)))
        irs = []
        for _ in range(2):
            nz_lf = rng.normal(0.0, 1.0, size=ir_len)
            # Simple 2-pass LP for warm LF tail + HP for fast-damping HF tail
            nz_lf = 0.5 * nz_lf + 0.5 * np.roll(nz_lf, 1)
            nz_lf = 0.5 * nz_lf + 0.5 * np.roll(nz_lf, 2)
            nz_hf = rng.normal(0.0, 1.0, size=ir_len)
            nz_hf = nz_hf - 0.65 * np.roll(nz_hf, 1)
            ir = 0.72 * nz_lf * dec_lf + 0.38 * nz_hf * dec_hf
            ir[:pre_n] = 0.0
            # Add 4 stereo early reflections (10..48 ms)
            for _er in range(4):
                er_i = int(round(float(rng.uniform(0.010, 0.048)) * sr))
                if er_i < ir_len:
                    ir[er_i] += float(rng.uniform(-0.8, 0.8)) * math.exp(-er_i / (0.045 * sr))
            ir[0] = 0.0
            nrm = math.sqrt(float(np.sum(ir * ir)) + 1e-18)
            irs.append(ir / nrm)
        rev_l = fftconvolve(out[:, 0], irs[0], mode="full")[:n]
        rev_r = fftconvolve(out[:, 1], irs[1], mode="full")[:n]
        out[:, 0] = (1.0 - wet) * out[:, 0] + wet * rev_l
        out[:, 1] = (1.0 - wet) * out[:, 1] + wet * rev_r

    if eq_db > 0.1 or hpf_hz > 15.0 or (lpf_hz > 500.0 and lpf_hz < 19500.0):
        n_fft = 1 << int(math.ceil(math.log2(max(n, 256))))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
        eq_lin = np.ones_like(freqs, dtype=np.float64)
        if eq_db > 0.1:
            log_f = np.clip(np.log2(np.maximum(freqs, 20.0) / 20.0) / math.log2(20000.0 / 20.0), 0.0, 1.0)
            coeffs = rng.uniform(-eq_db, eq_db, size=6) / 3.0
            eq_curve_db = np.zeros_like(log_f)
            for m in range(1, 7):
                eq_curve_db += coeffs[m - 1] * np.cos(math.pi * float(m) * log_f)
            eq_lin *= 10.0 ** (np.clip(eq_curve_db, -10.0, 10.0) / 20.0)
        if hpf_hz > 15.0:
            eq_lin *= 1.0 / np.sqrt(1.0 + (hpf_hz / np.maximum(freqs, 1.0)) ** 4)
        if lpf_hz > 500.0 and lpf_hz < 19500.0:
            eq_lin *= 1.0 / np.sqrt(1.0 + (freqs / lpf_hz) ** 4)
        for ch in range(2):
            X = np.fft.rfft(out[:, ch], n=n_fft)
            out[:, ch] = np.fft.irfft(X * eq_lin, n=n_fft)[:n]

    if bus_comp_ratio > 1.1:
        sig_rms = math.sqrt(float(np.mean(out * out)) + 1e-18)
        if sig_rms > 1e-9:
            win = max(64, int(0.035 * sr))
            p_inst = 0.5 * (out[:, 0] ** 2 + out[:, 1] ** 2)
            csum = np.cumsum(np.insert(p_inst, 0, 0.0))
            p_sm = np.empty(n, dtype=np.float64)
            p_sm[:win] = csum[1 : win + 1] / np.arange(1, win + 1)
            p_sm[win:] = (csum[win + 1 :] - csum[1 : n - win + 1]) / float(win)
            env_r = np.sqrt(np.maximum(p_sm, 1e-18))
            thr = 0.65 * sig_rms
            over = np.maximum(env_r / thr, 1.0)
            gain_red = over ** (1.0 / float(bus_comp_ratio) - 1.0)
            out *= gain_red[:, None]

    if noise_db > -78.0:
        sig_rms = math.sqrt(float(np.mean(out * out)) + 1e-18)
        n_amp = sig_rms * (10.0 ** (noise_db / 20.0))
        out += rng.normal(0.0, n_amp, size=out.shape)

    return out


def render_tracks_to_mix_v3(
    dur_s: float,
    tracks: Sequence[Tuple[int, InstrumentPatchV3, Sequence[Tuple[int, float, float, float]]]],
    rng: np.random.Generator,
    rt60_s: float = 0.0,
    wet: float = 0.0,
    eq_db: float = 0.0,
    noise_db: float = -80.0,
    delay_s: float = 0.0,
    delay_wet: float = 0.0,
    delay_fb: float = 0.25,
    bus_comp_ratio: float = 1.0,
    hpf_hz: float = 0.0,
    lpf_hz: float = 0.0,
    global_tuning_cents: float = 0.0,
    perc_clutter_gain: float = 0.0,
    target_peak: float = 0.72,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Render tracks -> `(stereo_wav, gt_notes)` using TRUE MIDI KEY-DOWN ONSET CLOCK (`0 ms` lag!)."""
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float64)
    gt_notes: List[Dict[str, Any]] = []

    for tid, patch, note_list in tracks:
        use_key_pan = abs(patch.key_pan_slope) > 1e-5
        trk_buf = np.zeros((n_tot, 2), dtype=np.float64) if use_key_pan else np.zeros(n_tot, dtype=np.float64)
        for pitch, on_s, off_s, vel in note_list:
            if not (MIDI_LO <= int(pitch) <= MIDI_HI):
                continue
            ndur = max(0.040, float(off_s) - float(on_s))
            nw, lag_m6 = synth_note_mono_v3(
                int(pitch), ndur, float(vel), patch, rng, sr=sr, global_tuning_cents=global_tuning_cents,
            )
            i0 = int(round(float(on_s) * sr))
            if i0 >= n_tot:
                continue
            i1 = min(n_tot, i0 + len(nw))
            if i1 <= i0:
                continue
            if use_key_pan:
                p_k = float(np.clip(patch.pan + patch.key_pan_slope * (float(pitch) - 60.0), -0.92, 0.92))
                ang = (p_k + 1.0) * (math.pi / 4.0)
                trk_buf[i0:i1, 0] += math.cos(ang) * nw[: i1 - i0]
                trk_buf[i0:i1, 1] += math.sin(ang) * nw[: i1 - i0]
            else:
                trk_buf[i0:i1] += nw[: i1 - i0]

            # E105-R6 SMOKING GUN #1 FIX: TRUE MIDI KEY-DOWN ONSET (`onset_s = on_s`, ZERO `-6 dB` lag!)
            on_cmd = float(on_s)
            off_cmd = min(float(dur_s), max(on_cmd + 0.040, float(off_s)))
            if on_cmd < float(dur_s) - 0.040:
                gt_notes.append({
                    "pitch_midi": int(pitch),
                    "onset_s": round(on_cmd, 5),
                    "offset_s": round(off_cmd, 5),
                    "onset_m6_s": round(on_cmd + float(lag_m6), 5),
                    "atk_s": round(float(patch.atk_s), 4),
                    "track_id": int(tid),
                    "pan": round(float(patch.pan), 3),
                    "vel": round(float(vel), 4),
                })
        mix += _apply_track_fx_stereo_v3(trk_buf, patch, rng, sr=sr, already_panned=use_key_pan)

    if perc_clutter_gain > 1e-4:
        mix += _synth_unpitched_percussion_clutter(dur_s, rng, sr=sr, gain=perc_clutter_gain)

    mix = apply_stereo_reverb_and_eq_v3(
        mix, rng, rt60_s=rt60_s, wet=wet, eq_db=eq_db, noise_db=noise_db,
        delay_s=delay_s, delay_wet=delay_wet, delay_fb=delay_fb,
        bus_comp_ratio=bus_comp_ratio, hpf_hz=hpf_hz, lpf_hz=lpf_hz, sr=sr,
    )
    pk = float(np.max(np.abs(mix)))
    if pk > 1e-9:
        mix = mix * (float(target_peak) / pk)
    gt_notes.sort(key=lambda r: (r["onset_s"], r["pitch_midi"], r["track_id"]))
    return mix.astype(np.float32), gt_notes


# Musical scales & chord voicings
SCALES: Tuple[Tuple[int, ...], ...] = (
    (0, 2, 4, 5, 7, 9, 11),
    (0, 2, 3, 5, 7, 8, 10),
    (0, 2, 3, 5, 7, 9, 10),
    (0, 2, 4, 5, 7, 9, 10),
    (0, 3, 5, 7, 10),
    (0, 2, 3, 5, 7, 8, 11),
    (0, 1, 3, 5, 7, 8, 10),
)
CHORD_SHAPES: Tuple[Tuple[int, ...], ...] = (
    (0, 4, 7),
    (0, 3, 7),
    (0, 4, 7, 11),
    (0, 3, 7, 10),
    (0, 4, 7, 10),
    (0, 4, 7, 11, 14),
    (0, 3, 7, 10, 14),
    (0, 5, 7, 12),
    (0, 7, 12, 16),
    (0, 4, 7, 12, 16, 19),
    (0, 3, 7, 12, 15, 19),
    (0, 4, 7, 10, 14, 17),
)


def _generate_role_notes(
    role: str,
    root_pc: int,
    scale: Tuple[int, ...],
    beat_s: float,
    dur_s: float,
    rng: np.random.Generator,
    allow_rest_tail: bool = False,
) -> List[Tuple[int, float, float, float]]:
    """Generate musically structured notes covering dense `poly_7plus`, repeated chords, swells & rests."""
    notes: List[Tuple[int, float, float, float]] = []
    t_end_limit = (dur_s - float(rng.uniform(1.0, 2.0))) if allow_rest_tail else (dur_s - 0.12)
    t_cur = float(rng.uniform(0.03, 0.25))

    if role == "bass_groove":
        reg_lo, reg_hi = 26, 48
        while t_cur < t_end_limit:
            deg = int(scale[int(rng.integers(0, len(scale)))])
            p = int(np.clip(24 + root_pc + deg + 12 * int(rng.choice([0, 1])), reg_lo, reg_hi))
            ioi = beat_s * float(rng.choice([0.5, 0.5, 1.0, 1.0, 1.5, 2.0]))
            nd = max(0.06, min(ioi * float(rng.uniform(0.55, 1.05)), t_end_limit - t_cur + 0.15))
            vel = float(rng.uniform(0.55, 1.0))
            notes.append((p, t_cur, min(dur_s - 0.03, t_cur + nd), vel))
            # Frequent octave bass bounce or same-pitch re-strike (`fn_sustain_glue` training!)
            if rng.random() < 0.28 and t_cur + 0.5 * beat_s < t_end_limit:
                p2 = p if rng.random() < 0.65 else min(reg_hi + 6, p + 12)
                t2 = t_cur + 0.5 * beat_s
                notes.append((p2, t2, min(dur_s - 0.03, t2 + 0.42 * beat_s), float(rng.uniform(0.50, 0.95))))
            t_cur += ioi

    elif role == "pad_chords":
        reg_lo, reg_hi = 45, 76
        while t_cur < t_end_limit:
            deg = int(scale[int(rng.integers(0, len(scale)))])
            base = int(np.clip(48 + root_pc + deg + 12 * int(rng.choice([0, 1])), reg_lo, reg_hi - 12))
            shape = CHORD_SHAPES[int(rng.integers(0, len(CHORD_SHAPES)))]
            n_v = min(len(shape), int(rng.choice([3, 4, 4, 5])))
            ioi = beat_s * float(rng.choice([2.0, 3.0, 4.0]))
            nd = max(0.45, min(ioi * float(rng.uniform(0.80, 1.15)), t_end_limit - t_cur + 0.25))
            vel = float(rng.uniform(0.40, 0.95))
            for iv in shape[:n_v]:
                pk = base + iv
                if MIDI_LO <= pk <= MIDI_HI:
                    jt = float(rng.uniform(0.0, 0.025))
                    notes.append((pk, t_cur + jt, min(dur_s - 0.04, t_cur + jt + nd), vel * float(rng.uniform(0.85, 1.0))))
            t_cur += ioi

    elif role == "keys_comp":
        # Dense 3-6 note chord comping with frequent SAME-PITCH RE-STRIKES & sustain pedal!
        reg_lo, reg_hi = 45, 81
        while t_cur < t_end_limit:
            deg = int(scale[int(rng.integers(0, len(scale)))])
            base = int(np.clip(48 + root_pc + deg + 12 * int(rng.choice([0, 1])), reg_lo, reg_hi - 14))
            shape = CHORD_SHAPES[int(rng.integers(0, len(CHORD_SHAPES)))]
            n_v = min(len(shape), int(rng.choice([3, 4, 4, 5, 6])))
            voiced = [base + iv for iv in shape[:n_v] if MIDI_LO <= base + iv <= MIDI_HI]
            # Repeat same chord 1..3 times (`fn_sustain_glue` killer!)
            n_rep = int(rng.choice([1, 2, 2, 3]))
            rep_ioi = beat_s * float(rng.choice([0.5, 0.75, 1.0]))
            is_rolled = rng.random() < 0.22
            for r_i in range(n_rep):
                if t_cur >= t_end_limit:
                    break
                nd = max(0.08, min(rep_ioi * float(rng.uniform(0.65, 1.25)), t_end_limit - t_cur + 0.20))
                vel = float(rng.uniform(0.45, 1.0))
                for vi, pk in enumerate(voiced):
                    stag = (vi * float(rng.uniform(0.015, 0.045))) if is_rolled else float(rng.uniform(0.0, 0.012))
                    if t_cur + stag < dur_s - 0.05:
                        notes.append((pk, t_cur + stag, min(dur_s - 0.03, t_cur + stag + nd), vel * float(rng.uniform(0.82, 1.0))))
                t_cur += rep_ioi

    elif role == "brass_stabs":
        reg_lo, reg_hi = 52, 82
        while t_cur < t_end_limit:
            deg = int(scale[int(rng.integers(0, len(scale)))])
            base = int(np.clip(54 + root_pc + deg, reg_lo, reg_hi - 12))
            shape = CHORD_SHAPES[int(rng.integers(0, 6))]
            ioi = beat_s * float(rng.choice([1.0, 1.5, 2.0, 3.0]))
            nd = max(0.09, min(ioi * float(rng.uniform(0.30, 0.75)), t_end_limit - t_cur + 0.10))
            vel = float(rng.uniform(0.55, 1.0))
            for iv in shape[: int(rng.choice([2, 3, 4]))]:
                pk = base + iv
                if MIDI_LO <= pk <= MIDI_HI:
                    notes.append((pk, t_cur, min(dur_s - 0.03, t_cur + nd), vel))
            t_cur += ioi

    elif role == "pluck_riff":
        reg_lo, reg_hi = 48, 86
        while t_cur < t_end_limit:
            deg = int(scale[int(rng.integers(0, len(scale)))])
            p = int(np.clip(48 + root_pc + deg + 12 * int(rng.choice([0, 1, 2])), reg_lo, reg_hi))
            ioi = beat_s * float(rng.choice([0.25, 0.5, 0.5, 0.75, 1.0]))
            nd = max(0.05, min(ioi * float(rng.uniform(0.50, 1.35)), t_end_limit - t_cur + 0.15))
            vel = float(rng.uniform(0.45, 1.0))
            notes.append((p, t_cur, min(dur_s - 0.03, t_cur + nd), vel))
            if rng.random() < 0.25 and p + 12 <= MIDI_HI:
                notes.append((p + 12, t_cur + 0.004, min(dur_s - 0.03, t_cur + nd), vel * 0.85))
            t_cur += ioi

    elif role == "high_chime":
        reg_lo, reg_hi = 72, 104
        while t_cur < t_end_limit:
            deg = int(scale[int(rng.integers(0, len(scale)))])
            p = int(np.clip(72 + root_pc + deg + 12 * int(rng.choice([0, 1, 2])), reg_lo, reg_hi))
            ioi = beat_s * float(rng.choice([0.5, 1.0, 1.5, 2.0]))
            nd = max(0.08, min(ioi * float(rng.uniform(0.55, 1.20)), t_end_limit - t_cur + 0.20))
            notes.append((p, t_cur, min(dur_s - 0.03, t_cur + nd), float(rng.uniform(0.40, 0.95))))
            t_cur += ioi

    else:  # melodic_lead
        reg_lo, reg_hi = 57, 90
        p_prev = int(np.clip(64 + root_pc, reg_lo, reg_hi))
        while t_cur < t_end_limit:
            step = int(rng.choice([-4, -2, -1, 0, 1, 2, 3, 5, 7]))
            p = int(np.clip(p_prev + step, reg_lo, reg_hi))
            ioi = beat_s * float(rng.choice([0.25, 0.5, 0.75, 1.0, 1.5]))
            nd = max(0.055, min(ioi * float(rng.uniform(0.65, 1.05)), t_end_limit - t_cur + 0.15))
            notes.append((p, t_cur, min(dur_s - 0.03, t_cur + nd), float(rng.uniform(0.45, 1.0))))
            p_prev = p
            t_cur += ioi

    # Clean same-pitch overlaps within a single track (realistic MIDI track physics!)
    by_p: Dict[int, List[Tuple[int, float, float, float]]] = {}
    for nt in notes:
        by_p.setdefault(nt[0], []).append(nt)
    cleaned: List[Tuple[int, float, float, float]] = []
    for p, lst in by_p.items():
        lst.sort(key=lambda x: x[1])
        prev_on = -1.0
        for nt in lst:
            if nt[1] - prev_on < 0.045:
                continue
            cleaned.append(nt)
            prev_on = nt[1]
    cleaned.sort(key=lambda x: (x[1], x[0]))
    return cleaned


def generate_random_mix_v3(
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Generate one unique zero-leak `6.0 s` multi-instrument polyphonic training mix."""
    rng = np.random.default_rng(int(seed))

    # 2% pure silence / noise-floor control
    if rng.random() < 0.02:
        n_s = int(round(dur_s * sr))
        if rng.random() < 0.5:
            return np.zeros((n_s, 2), dtype=np.float32), [], {"kind": "digital_silence"}
        return rng.normal(0.0, 10.0 ** (rng.uniform(-65.0, -45.0) / 20.0), size=(n_s, 2)).astype(np.float32), [], {"kind": "noise"}

    # 1..5 tracks weighted toward dense 2..4 track mixes (matching real poly_7plus density!)
    n_tracks = int(rng.choice([1, 2, 3, 4, 5], p=[0.10, 0.24, 0.30, 0.28, 0.08]))
    bpm = float(rng.uniform(68.0, 152.0))
    beat_s = 60.0 / bpm
    root_pc = int(rng.integers(0, 12))
    scale = SCALES[int(rng.integers(0, len(SCALES)))]
    global_tuning = float(rng.uniform(-28.0, 28.0)) if rng.random() < 0.55 else 0.0
    is_tight_pan = (n_tracks >= 2) and (rng.random() < 0.35)
    allow_rest_tail = rng.random() < 0.22

    # Choose musical roles without duplicating identical roles excessively
    role_pools = [
        ["keys_comp"],
        ["bass_groove", "keys_comp"],
        ["bass_groove", "pad_chords"],
        ["pad_chords", "keys_comp"],
        ["bass_groove", "keys_comp", "pad_chords"],
        ["bass_groove", "keys_comp", "melodic_lead"],
        ["bass_groove", "pad_chords", "pluck_riff"],
        ["bass_groove", "keys_comp", "pad_chords", "brass_stabs"],
        ["bass_groove", "keys_comp", "pad_chords", "high_chime"],
        ["bass_groove", "keys_comp", "pad_chords", "pluck_riff"],
        ["bass_groove", "keys_comp", "pad_chords", "melodic_lead", "high_chime"],
    ]
    cand_pools = [rp for rp in role_pools if len(rp) == n_tracks]
    roles = list(cand_pools[int(rng.integers(0, len(cand_pools)))])
    rng.shuffle(roles)

    # Pan layout: tight-pan cluster vs wide stereo spread
    if is_tight_pan:
        c_pan = float(rng.uniform(-0.35, 0.35))
        pans = [float(np.clip(c_pan + rng.uniform(-0.08, 0.08), -0.85, 0.85)) for _ in range(n_tracks)]
    elif n_tracks == 1:
        pans = [float(rng.uniform(-0.4, 0.4))]
    else:
        grid = np.linspace(-0.78, 0.78, n_tracks)
        rng.shuffle(grid)
        pans = [float(np.clip(g + rng.uniform(-0.12, 0.12), -0.90, 0.90)) for g in grid]

    tracks: List[Tuple[int, InstrumentPatchV3, List[Tuple[int, float, float, float]]]] = []
    used_fams = set()
    for ti in range(n_tracks):
        role = roles[ti]
        pan_t = 0.0 if (role == "bass_groove" and not is_tight_pan and rng.random() < 0.55) else pans[ti]
        patch = sample_random_patch_v3(rng, role=role, pan_override=pan_t)
        # Encourage distinct timbres across tracks in tight-pan mixes!
        if patch.family in used_fams and rng.random() < 0.70:
            patch = sample_random_patch_v3(rng, role=role, pan_override=pan_t)
        used_fams.add(patch.family)
        if n_tracks == 1 and rng.random() < 0.30:
            # Solo piano stereo key-tracking (`k_gt = 1`)
            patch = InstrumentPatchV3(**{**patch.__dict__, "key_pan_slope": float(rng.uniform(0.015, 0.032))})
        nts = _generate_role_notes(role, root_pc, scale, beat_s, dur_s, rng, allow_rest_tail=allow_rest_tail)
        tracks.append((ti + 1, patch, nts))

    # Realistic reverb / delay / EQ / bus comp / perc clutter
    has_rev = rng.random() < 0.72
    rt60 = float(rng.uniform(0.45, 3.80)) if has_rev else 0.0
    wet = float(rng.uniform(0.10, 0.42)) if has_rev else 0.0
    has_del = rng.random() < 0.18
    del_s = float(rng.uniform(0.12, 0.42)) if has_del else 0.0
    del_wet = float(rng.uniform(0.12, 0.30)) if has_del else 0.0
    eq_db = float(rng.uniform(2.0, 7.0)) if rng.random() < 0.65 else 0.0
    bus_comp = float(rng.uniform(1.8, 4.5)) if rng.random() < 0.35 else 1.0
    hpf_hz = float(rng.uniform(25.0, 90.0)) if rng.random() < 0.25 else 0.0
    lpf_hz = float(rng.uniform(4500.0, 14000.0)) if rng.random() < 0.25 else 0.0
    noise_db = float(rng.uniform(-65.0, -40.0)) if rng.random() < 0.30 else -80.0
    perc_gain = float(rng.uniform(0.12, 0.32)) if rng.random() < 0.22 else 0.0

    wav, gt = render_tracks_to_mix_v3(
        dur_s, tracks, rng, rt60_s=rt60, wet=wet, eq_db=eq_db, noise_db=noise_db,
        delay_s=del_s, delay_wet=del_wet, bus_comp_ratio=bus_comp,
        hpf_hz=hpf_hz, lpf_hz=lpf_hz, global_tuning_cents=global_tuning,
        perc_clutter_gain=perc_gain, sr=sr,
    )
    meta = {
        "seed": int(seed), "n_tracks": n_tracks, "tight_pan": is_tight_pan,
        "rt60": round(rt60, 2), "n_gt": len(gt),
    }
    return wav, gt, meta


def _build_structured_suite_v3(prefix: str, base_seed: int) -> List[Dict[str, Any]]:
    """Build a 24-clip hard multi-physics synthetic suite (`S01..S24` or `H01..H24`).

    Covers every E105-R6 stress regime with deterministic disjoint seeds:
    - 01-02: `ST-9c` bright minor & dark major tertian triads
    - 03-04: Slow-attack `250-550 ms` `supersaw_pad` & `pwm_strings` (`Sl_L` stress!)
    - 05-06: `sub_oct_linked` (`16'+8'` church/rotary organ + sub-osc bass, GT = primary pitch ONLY!)
    - 07-08: Dense `poly_7plus` `4`-track mixes with repeated-chord re-strikes over sustain pedal
    - 09-10: Heavy `3.2-3.8 s` plate/hall reverb + `1.8 s` trailing rest traps (`0` rest FPs!)
    - 11-12: Tight-pan `3`-track & `4`-track distinct-timbre separation (`|d_pan| < 0.07`)
    - 13: Pure digital silence (`0` GT)
    - 14: Solo key-tracked stereo piano (`k_gt = 1`, `36`-st span)
    - 15: Deep string vibrato (`±40 ct`) + Leslie rotary organ + LFO filter wobble (retrigger trap!)
    - 16: Ping-pong stereo delay + unpitched drum clutter + bus compression pumping
    - 17: Quiet `-18 dB` buried melody under loud `4`-note bright chord comping (`-50 dB` range test!)
    - 18: Native `48.0 kHz` dense `3`-track mix (`±24 ct` tuning offset)
    - 19-24: `6` diverse `2..4`-track full procedural mixes (covering `16` families & mixed envelopes).
    """
    clips: List[Dict[str, Any]] = []

    def _add(idx: int, name: str, wav: np.ndarray, gt: List[Dict[str, Any]], sr: int = SR_DEFAULT, k_gt: Optional[int] = None) -> None:
        clips.append({
            "clip_id": f"{prefix}{idx:02d}_{name}",
            "wav": wav,
            "gt": gt,
            "sr": int(sr),
            "k_gt": int(k_gt) if k_gt is not None else len({int(g["track_id"]) for g in gt}),
        })

    # 01: ST-9c bright minor triad (A2-C3-E3 + upper chord)
    rng = np.random.default_rng(base_seed + 1)
    p1 = sample_random_patch_v3(rng, family="power_harm", pan_override=-0.2, atk_range=(0.005, 0.015))
    p1 = InstrumentPatchV3(**{**p1.__dict__, "roll": 0.95, "gain_db": 0.0, "h1_atten_db": 0.0})
    w, g = render_tracks_to_mix_v3(3.0, [(1, p1, [(45, 0.25, 1.45, 0.9), (48, 0.25, 1.45, 0.9), (52, 0.25, 1.45, 0.9), (57, 1.65, 2.75, 0.9), (60, 1.65, 2.75, 0.9), (64, 1.65, 2.75, 0.9)])], rng)
    _add(1, "st9c_bright_minor", w, g)

    # 02: ST-9c dark major triad
    rng = np.random.default_rng(base_seed + 2)
    p2 = sample_random_patch_v3(rng, family="stiff_struck", pan_override=0.25, atk_range=(0.004, 0.012))
    p2 = InstrumentPatchV3(**{**p2.__dict__, "roll": 1.35, "gain_db": 0.0, "h1_atten_db": 0.0})
    w, g = render_tracks_to_mix_v3(3.0, [(1, p2, [(48, 0.20, 1.40, 0.9), (52, 0.20, 1.40, 0.9), (55, 0.20, 1.40, 0.9), (60, 1.60, 2.70, 0.9), (64, 1.60, 2.70, 0.9), (67, 1.60, 2.70, 0.9)])], rng)
    _add(2, "st9c_dark_major", w, g)

    # 03: Slow-attack supersaw pad (`250-500 ms` convex/LPF sweep)
    rng = np.random.default_rng(base_seed + 3)
    p3a = sample_random_patch_v3(rng, family="supersaw_pad", role="pad_chords", pan_override=-0.45, atk_range=(0.22, 0.48))
    p3b = sample_random_patch_v3(rng, family="pwm_strings", role="pad_chords", pan_override=0.45, atk_range=(0.25, 0.52))
    n3a = _generate_role_notes("pad_chords", int(rng.integers(0, 12)), SCALES[0], 0.55, 6.0, rng)
    n3b = _generate_role_notes("pad_chords", int(rng.integers(0, 12)), SCALES[0], 0.55, 6.0, rng)
    w, g = render_tracks_to_mix_v3(6.0, [(1, p3a, n3a), (2, p3b, n3b)], rng, rt60_s=1.8, wet=0.25)
    _add(3, "slow_supersaw_pwm_pad", w, g)

    # 04: Slow bowed strings + bass (`Sl_L` multi-role)
    rng = np.random.default_rng(base_seed + 4)
    p4a = sample_random_patch_v3(rng, family="bowed_unison", role="pad_chords", pan_override=-0.5, atk_range=(0.18, 0.42))
    p4b = sample_random_patch_v3(rng, family="plucked_body", role="bass_groove", pan_override=0.0, atk_range=(0.004, 0.015))
    p4c = sample_random_patch_v3(rng, family="brass_filter_env", role="brass_stabs", pan_override=0.55, atk_range=(0.09, 0.22))
    rpc = int(rng.integers(0, 12))
    w, g = render_tracks_to_mix_v3(6.0, [
        (1, p4a, _generate_role_notes("pad_chords", rpc, SCALES[1], 0.52, 6.0, rng)),
        (2, p4b, _generate_role_notes("bass_groove", rpc, SCALES[1], 0.52, 6.0, rng)),
        (3, p4c, _generate_role_notes("brass_stabs", rpc, SCALES[1], 0.52, 6.0, rng)),
    ], rng, rt60_s=1.6, wet=0.22)
    _add(4, "slow_bowed_brass_bass", w, g)

    # 05-06: Linked `16'+8'` sub-octave church/rotary organ + sub-osc bass (no `-12` ghost FPs!)
    for idx_sub, nm in ((5, "sub_oct_church_organ"), (6, "sub_oct_bass_keys")):
        rng = np.random.default_rng(base_seed + idx_sub)
        rpc = int(rng.integers(0, 12))
        pa = sample_random_patch_v3(rng, family="sub_oct_linked", role="keys_comp", pan_override=-0.4)
        pb = sample_random_patch_v3(rng, family="sub_oct_linked" if idx_sub == 6 else "pwm_strings", role="bass_groove" if idx_sub == 6 else "pad_chords", pan_override=0.4)
        na = _generate_role_notes("keys_comp", rpc, SCALES[idx_sub % len(SCALES)], 0.50, 6.0, rng)
        nb = _generate_role_notes("bass_groove" if idx_sub == 6 else "pad_chords", rpc, SCALES[idx_sub % len(SCALES)], 0.50, 6.0, rng)
        w, g = render_tracks_to_mix_v3(6.0, [(1, pa, na), (2, pb, nb)], rng, rt60_s=1.9, wet=0.24)
        _add(idx_sub, nm, w, g)

    # 07-08: Dense `poly_7plus` 4-track mixes with heavy repeated-chord re-strikes & sustain pedal
    for idx_d, nm in ((7, "dense_poly7_4trk_crisp"), (8, "dense_poly7_4trk_reverb")):
        rng = np.random.default_rng(base_seed + idx_d)
        rpc = int(rng.integers(0, 12))
        sc = SCALES[idx_d % len(SCALES)]
        t_specs = [
            (1, sample_random_patch_v3(rng, role="bass_groove", pan_override=0.0), _generate_role_notes("bass_groove", rpc, sc, 0.46, 6.0, rng)),
            (2, sample_random_patch_v3(rng, role="keys_comp", pan_override=-0.55), _generate_role_notes("keys_comp", rpc, sc, 0.46, 6.0, rng)),
            (3, sample_random_patch_v3(rng, role="pad_chords", pan_override=0.55), _generate_role_notes("pad_chords", rpc, sc, 0.46, 6.0, rng)),
            (4, sample_random_patch_v3(rng, role="high_chime" if idx_d == 7 else "pluck_riff", pan_override=0.25), _generate_role_notes("high_chime" if idx_d == 7 else "pluck_riff", rpc, sc, 0.46, 6.0, rng)),
        ]
        w, g = render_tracks_to_mix_v3(6.0, t_specs, rng, rt60_s=(0.9 if idx_d == 7 else 2.8), wet=(0.15 if idx_d == 7 else 0.34))
        _add(idx_d, nm, w, g)

    # 09-10: Heavy 3.5s plate/hall reverb + long trailing rest traps
    for idx_r, nm in ((9, "reverb_rest_trap_keys"), (10, "reverb_rest_trap_pad")):
        rng = np.random.default_rng(base_seed + idx_r)
        rpc = int(rng.integers(0, 12))
        pa = sample_random_patch_v3(rng, family="stiff_struck" if idx_r == 9 else "supersaw_pad", pan_override=-0.3)
        pb = sample_random_patch_v3(rng, family="tine_body" if idx_r == 9 else "bowed_unison", pan_override=0.35)
        w, g = render_tracks_to_mix_v3(
            6.0,
            [(1, pa, _generate_role_notes("keys_comp", rpc, SCALES[0], 0.50, 6.0, rng, allow_rest_tail=True)),
             (2, pb, _generate_role_notes("pad_chords", rpc, SCALES[0], 0.50, 6.0, rng, allow_rest_tail=True))],
            rng, rt60_s=3.5, wet=0.38,
        )
        _add(idx_r, nm, w, g)

    # 11-12: Tight-pan 3-track and 4-track separation (`|d_pan| < 0.07`)
    for idx_tp, n_tp, nm in ((11, 3, "tight_pan_3trk"), (12, 4, "tight_pan_4trk")):
        rng = np.random.default_rng(base_seed + idx_tp)
        rpc = int(rng.integers(0, 12))
        fams = ["plucked_body", "tine_body", "pwm_strings", "mallet_modal"][:n_tp]
        rls = ["bass_groove", "keys_comp", "pad_chords", "high_chime"][:n_tp]
        c_p = float(rng.uniform(-0.15, 0.15))
        t_specs = []
        for ti in range(n_tp):
            pt = sample_random_patch_v3(rng, family=fams[ti], role=rls[ti], pan_override=c_p + (ti - 1.5) * 0.03)
            t_specs.append((ti + 1, pt, _generate_role_notes(rls[ti], rpc, SCALES[2], 0.50, 6.0, rng)))
        w, g = render_tracks_to_mix_v3(6.0, t_specs, rng, rt60_s=1.2, wet=0.18)
        _add(idx_tp, nm, w, g)

    # 13: Pure digital silence (`0` GT)
    _add(13, "digital_silence", np.zeros((SR_DEFAULT * 2, 2), dtype=np.float32), [], k_gt=0)

    # 14: Solo key-tracked stereo piano (`k_gt = 1`, wide 36-st span)
    rng = np.random.default_rng(base_seed + 14)
    p14 = sample_random_patch_v3(rng, family="stiff_struck", pan_override=0.0, atk_range=(0.003, 0.010))
    p14 = InstrumentPatchV3(**{**p14.__dict__, "key_pan_slope": 0.025, "gain_db": 0.0})
    n14 = [(36 + 3 * k, 0.15 + 0.35 * k, 0.45 + 0.35 * k, 0.85) for k in range(13)]
    w, g = render_tracks_to_mix_v3(5.2, [(1, p14, n14)], rng, rt60_s=1.0, wet=0.14)
    _add(14, "solo_keytracked_piano", w, g, k_gt=1)

    # 15: Deep vibrato + Leslie rotary + LFO filter wobble (retrigger trap!)
    rng = np.random.default_rng(base_seed + 15)
    p15a = sample_random_patch_v3(rng, family="pwm_strings", pan_override=-0.4, atk_range=(0.08, 0.16))
    p15a = InstrumentPatchV3(**{**p15a.__dict__, "vib_hz": 5.8, "vib_cents": 40.0, "lfo_filt_hz": 2.4, "lfo_filt_depth": 0.48})
    p15b = sample_random_patch_v3(rng, family="drawbar_add", pan_override=0.4, atk_range=(0.005, 0.012))
    p15b = InstrumentPatchV3(**{**p15b.__dict__, "rotary_hz": 5.4, "trem_hz": 5.4, "trem_depth": 0.45})
    w, g = render_tracks_to_mix_v3(5.5, [
        (1, p15a, [(57, 0.20, 2.40, 0.85), (60, 0.20, 2.40, 0.85), (64, 0.20, 2.40, 0.85), (55, 2.80, 5.00, 0.85), (59, 2.80, 5.00, 0.85), (62, 2.80, 5.00, 0.85)]),
        (2, p15b, [(45, 0.40, 2.20, 0.85), (43, 2.90, 4.90, 0.85)]),
    ], rng, rt60_s=1.3, wet=0.18)
    _add(15, "vibrato_rotary_lfo_trap", w, g)

    # 16: Ping-pong delay + unpitched percussion clutter + bus compression
    rng = np.random.default_rng(base_seed + 16)
    rpc = int(rng.integers(0, 12))
    p16a = sample_random_patch_v3(rng, family="pickup_comb", role="pluck_riff", pan_override=-0.5)
    p16b = sample_random_patch_v3(rng, family="resonant_body_ir", role="bass_groove", pan_override=0.1)
    w, g = render_tracks_to_mix_v3(
        6.0,
        [(1, p16a, _generate_role_notes("pluck_riff", rpc, SCALES[4], 0.48, 6.0, rng)),
         (2, p16b, _generate_role_notes("bass_groove", rpc, SCALES[4], 0.48, 6.0, rng))],
        rng, rt60_s=1.1, wet=0.16, delay_s=0.24, delay_wet=0.26, bus_comp_ratio=3.5, perc_clutter_gain=0.26,
    )
    _add(16, "delay_perc_buscomp", w, g)

    # 17: Quiet `-18 dB` buried melody under loud bright chord comping (`-50 dB` range test!)
    rng = np.random.default_rng(base_seed + 17)
    rpc = int(rng.integers(0, 12))
    p17a = sample_random_patch_v3(rng, family="stiff_struck", role="keys_comp", pan_override=-0.2)
    p17a = InstrumentPatchV3(**{**p17a.__dict__, "gain_db": 2.0})
    p17b = sample_random_patch_v3(rng, family="tine_body", role="melodic_lead", pan_override=0.35)
    p17b = InstrumentPatchV3(**{**p17b.__dict__, "gain_db": -16.0})
    w, g = render_tracks_to_mix_v3(
        6.0,
        [(1, p17a, _generate_role_notes("keys_comp", rpc, SCALES[0], 0.50, 6.0, rng)),
         (2, p17b, _generate_role_notes("melodic_lead", rpc, SCALES[0], 0.50, 6.0, rng))],
        rng, rt60_s=1.0, wet=0.15,
    )
    _add(17, "quiet_m18db_buried_melody", w, g)

    # 18: Native 48.0 kHz 3-track mix with +24 ct global tuning offset
    rng = np.random.default_rng(base_seed + 18)
    rpc = int(rng.integers(0, 12))
    w, g = render_tracks_to_mix_v3(
        5.5,
        [(1, sample_random_patch_v3(rng, role="bass_groove", pan_override=0.0), _generate_role_notes("bass_groove", rpc, SCALES[3], 0.48, 5.5, rng)),
         (2, sample_random_patch_v3(rng, role="keys_comp", pan_override=-0.6), _generate_role_notes("keys_comp", rpc, SCALES[3], 0.48, 5.5, rng)),
         (3, sample_random_patch_v3(rng, role="pad_chords", pan_override=0.6), _generate_role_notes("pad_chords", rpc, SCALES[3], 0.48, 5.5, rng))],
        rng, rt60_s=1.4, wet=0.20, global_tuning_cents=24.0, sr=48000,
    )
    _add(18, "native_48khz_plus24ct", w, g, sr=48000)

    # 19-24: 6 full random multi-track procedural mixes (guaranteed non-silence)
    for k_i in range(19, 25):
        w, g, _ = generate_random_mix_v3(base_seed + 100 + k_i, dur_s=6.0, sr=SR_DEFAULT)
        while not g:
            w, g, _ = generate_random_mix_v3(base_seed + 500 + k_i, dur_s=6.0, sr=SR_DEFAULT)
        _add(k_i, f"full_mix_{k_i:02d}", w, g)

    return clips


def build_selection_suite_v3() -> List[Dict[str, Any]]:
    """24-clip Selection Dev Suite (`S01..S24`, seeds `19001..19024`) used during training selection."""
    return _build_structured_suite_v3("S", 19000)


def build_heldout_test_suite_v3() -> List[Dict[str, Any]]:
    """24-clip Untouched Held-Out Synthetic Test Suite (`H01..H24`, seeds `99001..99024`, `E105-R4`).

    NEVER accessed during training, hyperparameter tuning, or checkpoint selection!
    """
    return _build_structured_suite_v3("H", 99000)


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    s_suite = build_selection_suite_v3()
    t1 = time.perf_counter()
    h_suite = build_heldout_test_suite_v3()
    t2 = time.perf_counter()
    n_s = sum(len(c["gt"]) for c in s_suite)
    n_h = sum(len(c["gt"]) for c in h_suite)
    print(f"Selection S01..S24: {len(s_suite)} clips, {n_s} notes in {t1 - t0:.2f}s")
    print(f"Held-Out  H01..H24: {len(h_suite)} clips, {n_h} notes in {t2 - t1:.2f}s")
    t3 = time.perf_counter()
    for sd in range(10):
        generate_random_mix_v3(7000000 + sd, dur_s=6.0)
    print(f"10 random 6.0s mixes generated in {time.perf_counter() - t3:.2f}s ({(time.perf_counter() - t3)*100:.1f} ms/mix)")
