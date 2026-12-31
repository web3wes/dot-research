#!/usr/bin/env python3
"""Zero-Leak Procedural Multi-Physics Audio Synthesizer v2 & 20-Clip Hard Polyphonic Torture Suite.

Strictly mathematical / physical synthesis (`0` benchmark audio, `0` VSTs, `0` banks, `0` blind files).
Generates diverse 44.1 kHz stereo multi-instrument polyphonic audio + exact sound-clock ground truth
`(pitch_midi, onset_s, offset_s, track_id)` covering real-world physical & musical pathologies:
- 12 pure-physics acoustic families: power_harm, stiff_struck, pickup_comb, tine_body, drawbar_add,
  fm_2op, formant_sub, oct_linked, brass_filter_env, bowed_unison, mallet_modal, plucked_body
- Weak / missing fundamentals (`h1` attenuated up to `-20 dB`) + stiff-string inharmonicity
- Time-varying filter bloom (`brass_filter_env`), fast high-harmonic decay (`plucked_body`),
  multi-voice detuned unison (`bowed_unison`), non-harmonic modal overtones (`mallet_modal`)
- Attack pitch scoop/sag, vibrato, global mix tuning offset (`±30 ct`), AM tremolo, release clacks
- Tertian major/minor/extended triads (`ST-9c`), simultaneous octaves/12ths, rolled arpeggios,
  sustain-pedal ring-over, same-pitch re-articulations, slow attacks (`150..350 ms`), fast staccato
- Wide loudness spread (`-14..+4 dB`), tight-pan (`|d_pan| < 0.08`) & wide-pan `1..4`-track mixes,
  key-tracked stereo solo piano (`k_gt = 1`), unpitched percussive transient clutter (`0` pitched GT)
- Stereo chorus, diffused stereo plate/hall reverb + rest traps, stereo slapback/ping-pong delay,
  RMS mix-bus compression pumping, HPF/LPF/cosine EQ, noise floor, and pure digital silence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import fftconvolve

SR_DEFAULT = 44100
MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88

# 12 pure-physics synthesis families (zero recorded audio, zero VSTs, zero banks)
SYNTH_FAMILIES: Tuple[str, ...] = (
    "power_harm",       # Smooth power-law harmonic with spectral jitter
    "stiff_struck",     # Stiff-string inharmonicity + harmonic-dependent decay + strike transient
    "pickup_comb",      # Plucked string with pickup-position comb filtering
    "tine_body",        # Warm low harmonics + decaying high inharmonic metallic tine
    "drawbar_add",      # Sparse fixed harmonic drawbars + key click + flat sustain
    "fm_2op",           # 2-operator FM with decaying modulation index
    "formant_sub",      # Subtractive harmonic comb shaped by 2-3 formant resonances
    "oct_linked",       # Linked octave-doubled single-gesture instrument
    "brass_filter_env", # Time-varying resonant LPF envelope (upper harmonics bloom after h1)
    "bowed_unison",     # 2-3 detuned unison voices + bow/breath noise + smooth swell
    "mallet_modal",     # Warm fundamental + fast-decaying non-harmonic modal bar/bell partials
    "plucked_body",     # Steep harmonic decay + wooden body formants + pick scrape + pitch sag
)


def midi_to_hz(k: float) -> float:
    return 440.0 * (2.0 ** ((float(k) - 69.0) / 12.0))


@dataclass(frozen=True)
class InstrumentPatch:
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
    pan: float          # in [-0.95, +0.95]
    itd_s: float        # in [-0.00045, +0.00045]
    chorus_depth_s: float
    chorus_hz: float
    detune_cents: float
    gain_db: float
    drawbars: Tuple[float, ...] = (1.0, 0.8, 0.5, 0.4, 0.0, 0.25, 0.0, 0.15)
    # v2 physical realism fields (defaulting cleanly so v1 T01..T16 stay identical!)
    h1_atten_db: float = 0.0        # <= 0 dB fundamental attenuation (missing/weak fundamental!)
    h2_atten_db: float = 0.0        # <= 0 dB 2nd harmonic attenuation
    unison_voices: int = 1          # 1..3 detuned voices
    unison_spread_ct: float = 0.0   # cents spread across unison voices
    scoop_cents: float = 0.0        # attack pitch scoop/sag (signed cents)
    scoop_tau: float = 0.035        # decay time of pitch scoop (seconds)
    filt_bloom_s: float = 0.0       # > 0: upper harmonics bloom smoothly over this duration
    breath_noise: float = 0.0       # continuous sustained bow/breath noise level
    key_pan_slope: float = 0.0      # optional stereo key-tracking (e.g., solo piano bass-L/treble-R)
    asym_drive: float = 0.0         # > 0: asymmetric tube/amp saturation (adds BOTH even & odd harmonics!)
    stereo_width_s: float = 0.0     # > 0: intrinsic stereo instrument decorrelation / micro-Haas spread
    autopan_hz: float = 0.0         # > 0: rotary / Rhodes stereo auto-pan LFO
    autopan_depth: float = 0.0


def sample_random_patch(
    rng: np.random.Generator,
    family: Optional[str] = None,
    pan_override: Optional[float] = None,
    atk_range: Optional[Tuple[float, float]] = None,
) -> InstrumentPatch:
    fam = family if family is not None else str(SYNTH_FAMILIES[int(rng.integers(0, len(SYNTH_FAMILIES)))])
    roll = float(rng.uniform(0.50, 2.55))
    inharm_b = float(10.0 ** rng.uniform(-5.2, -3.2)) if (fam in ("stiff_struck", "plucked_body") or rng.random() < 0.25) else 0.0
    pickup_x = float(rng.uniform(0.06, 0.44))
    tine_ratio = float(rng.uniform(6.5, 13.5))
    tine_gain = float(rng.uniform(0.15, 0.58)) if fam == "tine_body" else 0.0
    tine_tau = float(rng.uniform(0.020, 0.095))
    fm_ratios = (1.0, 1.414, 2.0, 2.756, 3.0, 0.5, 1.5, 3.5, 4.0, 4.18, 5.40, 7.0)
    fm_ratio = float(fm_ratios[int(rng.integers(0, len(fm_ratios)))])
    fm_idx0 = float(rng.uniform(0.8, 4.6)) if fam == "fm_2op" else 0.0
    fm_idx_sus = float(fm_idx0 * rng.uniform(0.05, 0.45))
    fm_tau = float(rng.uniform(0.04, 0.35))

    n_form = int(rng.integers(2, 4))
    formants_hz = tuple(float(10.0 ** rng.uniform(math.log10(200.0), math.log10(4500.0))) for _ in range(n_form))
    formants_q = tuple(float(rng.uniform(1.4, 6.2)) for _ in range(n_form))

    if atk_range is not None:
        atk_s = float(10.0 ** rng.uniform(math.log10(atk_range[0]), math.log10(atk_range[1])))
    elif fam in ("bowed_unison",):
        atk_s = float(10.0 ** rng.uniform(math.log10(0.050), math.log10(0.350)))
    elif fam in ("brass_filter_env",):
        atk_s = float(10.0 ** rng.uniform(math.log10(0.020), math.log10(0.180)))
    elif fam in ("formant_sub",) and rng.random() < 0.55:
        atk_s = float(10.0 ** rng.uniform(math.log10(0.040), math.log10(0.350)))
    elif fam in ("drawbar_add", "mallet_modal", "plucked_body"):
        atk_s = float(rng.uniform(0.002, 0.016))
    elif rng.random() < 0.14:
        atk_s = float(10.0 ** rng.uniform(math.log10(0.090), math.log10(0.320)))
    else:
        atk_s = float(10.0 ** rng.uniform(math.log10(0.002), math.log10(0.080)))

    dec_tau = float(10.0 ** rng.uniform(math.log10(0.07), math.log10(2.8)))
    if fam in ("drawbar_add", "formant_sub", "bowed_unison", "brass_filter_env"):
        sus_lvl = float(rng.uniform(0.65, 1.0))
    elif fam in ("mallet_modal", "plucked_body"):
        sus_lvl = float(rng.uniform(0.02, 0.25))
    else:
        sus_lvl = float(rng.uniform(0.05, 0.55))

    rel_s = float(10.0 ** rng.uniform(math.log10(0.018), math.log10(0.55)))
    if fam == "plucked_body":
        harm_dec_exp = float(rng.uniform(0.70, 1.65))
    elif fam in ("stiff_struck", "pickup_comb", "tine_body", "mallet_modal"):
        harm_dec_exp = float(rng.uniform(0.25, 0.95))
    else:
        harm_dec_exp = float(rng.uniform(0.0, 0.35))

    strike_noise = (
        float(rng.uniform(0.025, 0.16))
        if (fam in ("stiff_struck", "pickup_comb", "drawbar_add", "plucked_body", "mallet_modal") and rng.random() < 0.65)
        else 0.0
    )
    clack_gain = float(rng.uniform(0.02, 0.09)) if rng.random() < 0.18 else 0.0
    vib_hz = float(rng.uniform(4.0, 7.0)) if (fam in ("bowed_unison", "brass_filter_env") and rng.random() < 0.65) or rng.random() < 0.22 else 0.0
    vib_cents = float(rng.uniform(6.0, 36.0)) if vib_hz > 0.0 else 0.0
    trem_hz = float(rng.uniform(3.5, 8.5)) if rng.random() < 0.16 else 0.0
    trem_depth = float(rng.uniform(0.18, 0.60)) if trem_hz > 0.0 else 0.0
    drive = float(rng.uniform(1.0, 3.6)) if rng.random() < 0.32 else 1.0
    pan = float(pan_override) if pan_override is not None else float(rng.uniform(-0.90, 0.90))
    itd_s = float(rng.uniform(-0.00038, 0.00038)) if rng.random() < 0.42 else 0.0
    chorus_depth_s = float(rng.uniform(0.0015, 0.0065)) if rng.random() < 0.28 else 0.0
    chorus_hz = float(rng.uniform(0.4, 2.2)) if chorus_depth_s > 0.0 else 0.0
    detune_cents = float(rng.uniform(-16.0, 16.0))
    # Wide realistic gain spread (`-14..+4 dB`) so quiet melodies under loud chords are well-trained!
    gain_db = float(rng.uniform(-14.0, 4.0))
    db_vec = tuple(float(rng.choice([0.0, 0.0, 0.25, 0.5, 0.8, 1.0])) for _ in range(8))
    if max(db_vec) <= 0.0:
        db_vec = (1.0, 0.6, 0.0, 0.4, 0.0, 0.2, 0.0, 0.1)

    # Weak / missing fundamental (`35%` of patches, realistic piano bass / Clavinet / brass / guitar!)
    h1_atten_db = float(rng.uniform(-18.0, -5.0)) if rng.random() < 0.35 else 0.0
    h2_atten_db = float(rng.uniform(-9.0, -3.0)) if (h1_atten_db < -1.0 and rng.random() < 0.20) else 0.0
    unison_voices = int(rng.choice([2, 3])) if (fam == "bowed_unison" or rng.random() < 0.24) else 1
    unison_spread_ct = float(rng.uniform(4.5, 21.0)) if unison_voices > 1 else 0.0
    if fam == "plucked_body" and rng.random() < 0.55:
        scoop_cents = float(rng.uniform(18.0, 62.0))
        scoop_tau = float(rng.uniform(0.015, 0.045))
    elif fam in ("brass_filter_env", "bowed_unison") and rng.random() < 0.35:
        scoop_cents = float(rng.uniform(-75.0, -18.0))
        scoop_tau = float(rng.uniform(0.030, 0.085))
    else:
        scoop_cents = 0.0
        scoop_tau = 0.035
    filt_bloom_s = float(rng.uniform(0.035, 0.220)) if fam == "brass_filter_env" else 0.0
    breath_noise = float(rng.uniform(0.015, 0.065)) if fam in ("bowed_unison", "brass_filter_env") else 0.0
    asym_drive = float(rng.uniform(0.15, 0.55)) if (drive > 1.2 and rng.random() < 0.50) else 0.0
    stereo_width_s = float(rng.uniform(0.0008, 0.0065)) if rng.random() < 0.35 else 0.0
    autopan_hz = float(rng.uniform(0.6, 4.5)) if rng.random() < 0.14 else 0.0
    autopan_depth = float(rng.uniform(0.15, 0.55)) if autopan_hz > 0.0 else 0.0

    return InstrumentPatch(
        family=fam, roll=roll, inharm_b=inharm_b, pickup_x=pickup_x,
        tine_ratio=tine_ratio, tine_gain=tine_gain, tine_tau=tine_tau,
        fm_ratio=fm_ratio, fm_idx0=fm_idx0, fm_idx_sus=fm_idx_sus, fm_tau=fm_tau,
        formants_hz=formants_hz, formants_q=formants_q,
        atk_s=atk_s, dec_tau=dec_tau, sus_lvl=sus_lvl, rel_s=rel_s,
        harm_dec_exp=harm_dec_exp, strike_noise=strike_noise, clack_gain=clack_gain,
        vib_hz=vib_hz, vib_cents=vib_cents, trem_hz=trem_hz, trem_depth=trem_depth,
        drive=drive, pan=pan, itd_s=itd_s, chorus_depth_s=chorus_depth_s, chorus_hz=chorus_hz,
        detune_cents=detune_cents, gain_db=gain_db, drawbars=db_vec,
        h1_atten_db=h1_atten_db, h2_atten_db=h2_atten_db,
        unison_voices=unison_voices, unison_spread_ct=unison_spread_ct,
        scoop_cents=scoop_cents, scoop_tau=scoop_tau,
        filt_bloom_s=filt_bloom_s, breath_noise=breath_noise,
        asym_drive=asym_drive, stereo_width_s=stereo_width_s,
        autopan_hz=autopan_hz, autopan_depth=autopan_depth,
    )


def _formant_gain(f_hz: float, formants_hz: Tuple[float, ...], formants_q: Tuple[float, ...]) -> float:
    g = 0.18
    for fc, q in zip(formants_hz, formants_q):
        x = (f_hz - fc) / max(fc / max(q, 0.5), 25.0)
        g += 1.0 / (1.0 + x * x)
    return g


def synth_note_mono(
    pitch_midi: int,
    dur_s: float,
    vel: float,
    patch: InstrumentPatch,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    max_harm: int = 16,
    global_tuning_cents: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Render one physical mono note waveform + exact sound-clock `-6 dB` attack lag (seconds)."""
    tail_s = min(1.25, max(0.025, 2.2 * patch.rel_s))
    tot_s = dur_s + tail_s
    n = max(16, int(round(tot_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)

    f0 = midi_to_hz(float(pitch_midi) + (patch.detune_cents + global_tuning_cents) / 100.0)
    f_nyq = 0.45 * float(sr)

    # Smooth ADSR envelope
    atk_s = max(0.0015, min(patch.atk_s, 0.75 * dur_s))
    env_atk = np.minimum(1.0, t / atk_s)
    if atk_s >= 0.040:
        env_atk = env_atk ** 1.35
    env_dec = patch.sus_lvl + (1.0 - patch.sus_lvl) * np.exp(-np.maximum(t - atk_s, 0.0) / max(patch.dec_tau, 0.02))
    env_rel = np.where(t <= dur_s, 1.0, np.exp(-np.maximum(t - dur_s, 0.0) / max(patch.rel_s / 3.0, 0.005)))
    env = env_atk * env_dec * env_rel

    # Exact `-6 dB` (`0.5 * peak`) sound-clock attack lag
    pk_e = float(np.max(env))
    if pk_e > 1e-12:
        idx_m6 = int(np.argmax(env >= 0.5 * pk_e))
        atk_lag_s = float(idx_m6) / float(sr)
    else:
        atk_lag_s = 0.0

    # Instantaneous phase with optional pitch vibrato + attack pitch scoop/sag
    phase_mod = np.zeros(n, dtype=np.float64)
    if patch.vib_hz > 0.0 and patch.vib_cents > 0.0:
        vib_phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        vib_depth_rad = (patch.vib_cents / 1200.0) * math.log(2.0)
        phase_mod += -(vib_depth_rad / (2.0 * math.pi * patch.vib_hz)) * (
            np.cos(2.0 * math.pi * patch.vib_hz * t + vib_phi0) - math.cos(vib_phi0)
        )
    if abs(patch.scoop_cents) > 1.0:
        sc_rad = (patch.scoop_cents / 1200.0) * math.log(2.0)
        tau_sc = max(0.008, patch.scoop_tau)
        # Integral of sc_rad * exp(-t / tau_sc) = sc_rad * tau_sc * (1 - exp(-t / tau_sc))
        phase_mod += sc_rad * tau_sc * (1.0 - np.exp(-t / tau_sc))

    # Support `1..3` detuned unison voices (strings/chorus/accordion/honky-tonk!)
    nv = max(1, min(3, int(patch.unison_voices)))
    if nv == 1:
        voice_offsets = (0.0,)
    elif nv == 2:
        voice_offsets = (-0.5 * patch.unison_spread_ct, +0.5 * patch.unison_spread_ct)
    else:
        voice_offsets = (-patch.unison_spread_ct, 0.0, +patch.unison_spread_ct)

    y = np.zeros(n, dtype=np.float64)
    h1_g = 10.0 ** (patch.h1_atten_db / 20.0) if patch.h1_atten_db < -0.05 else 1.0
    h2_g = 10.0 ** (patch.h2_atten_db / 20.0) if patch.h2_atten_db < -0.05 else 1.0

    for v_ct in voice_offsets:
        f_v = f0 * (2.0 ** (v_ct / 1200.0))
        phase_base = 2.0 * math.pi * f_v * (t + phase_mod)
        if patch.family == "fm_2op":
            phi_c0 = float(rng.uniform(0.0, 2.0 * math.pi))
            phi_m0 = float(rng.uniform(0.0, 2.0 * math.pi))
            idx_t = patch.fm_idx_sus + (patch.fm_idx0 - patch.fm_idx_sus) * np.exp(-t / max(patch.fm_tau, 0.015))
            max_safe_idx = max(0.2, min(5.0, (f_nyq / max(f_v, 20.0) - 1.0) / max(patch.fm_ratio, 0.5)))
            idx_t = np.minimum(idx_t, max_safe_idx)
            y += np.sin(phase_base + phi_c0 + idx_t * np.sin(patch.fm_ratio * phase_base + phi_m0)) * env
        else:
            n_h = min(max_harm, int(f_nyq // max(f_v, 15.0)))
            if patch.family == "drawbar_add":
                n_h = min(n_h, len(patch.drawbars))
            elif patch.family == "mallet_modal":
                n_h = min(n_h, 6)
            for h in range(1, max(1, n_h) + 1):
                fh_ratio = float(h) * math.sqrt(1.0 + patch.inharm_b * float(h * h))
                fh = f_v * fh_ratio
                if fh >= f_nyq:
                    break
                if patch.family == "drawbar_add":
                    amp_h = float(patch.drawbars[h - 1])
                    if amp_h <= 1e-6:
                        continue
                elif patch.family == "pickup_comb":
                    comb = abs(math.sin(math.pi * float(h) * patch.pickup_x))
                    amp_h = (0.15 + 0.85 * comb) / (float(h) ** patch.roll)
                elif patch.family == "tine_body":
                    amp_h = 1.0 / (float(h) ** max(1.7, patch.roll))
                elif patch.family in ("formant_sub", "plucked_body"):
                    amp_h = _formant_gain(fh, patch.formants_hz, patch.formants_q) / (float(h) ** min(1.35, patch.roll))
                elif patch.family == "oct_linked":
                    amp_h = (1.0 / (float(h) ** patch.roll)) * (1.55 if (h % 2 == 0) else 0.85)
                elif patch.family == "mallet_modal":
                    amp_h = 1.0 / (float(h) ** max(1.8, patch.roll))
                else:
                    amp_h = 1.0 / (float(h) ** patch.roll)

                if h == 1:
                    amp_h *= h1_g
                elif h == 2:
                    amp_h *= h2_g
                amp_h *= float(10.0 ** (rng.uniform(-0.12, 0.12)))
                phi_h = float(rng.uniform(0.0, 2.0 * math.pi))

                if patch.filt_bloom_s > 1e-4 and h > 1:
                    # Resonant filter-envelope bloom: upper harmonics rise slower than fundamental!
                    bloom = 1.0 - np.exp(-t / (patch.filt_bloom_s * (0.55 + 0.25 * float(h))))
                    h_env = env * bloom
                elif patch.harm_dec_exp > 0.0 and h > 1:
                    h_env = env * np.exp(-t * (float(h - 1) ** patch.harm_dec_exp) / max(patch.dec_tau * 2.5, 0.12))
                else:
                    h_env = env
                y += amp_h * h_env * np.sin(fh_ratio * phase_base + phi_h)

            # Metallic tine transient (`tine_body`)
            if patch.family == "tine_body" and patch.tine_gain > 0.0 and patch.tine_ratio * f_v < f_nyq:
                phi_t = float(rng.uniform(0.0, 2.0 * math.pi))
                env_t = env_atk * np.exp(-t / max(patch.tine_tau, 0.015))
                y += patch.tine_gain * env_t * np.sin(patch.tine_ratio * phase_base + phi_t)

            # Non-harmonic modal bar/bell overtones (`mallet_modal`)
            if patch.family == "mallet_modal":
                modes = ((2.756, 0.42, 0.090), (5.404, 0.22, 0.045), (8.933, 0.10, 0.025))
                for m_rat, m_g, m_tau in modes:
                    if m_rat * f_v < f_nyq:
                        phi_m = float(rng.uniform(0.0, 2.0 * math.pi))
                        y += m_g * env_atk * np.exp(-t / m_tau) * np.sin(m_rat * phase_base + phi_m)

    # Sustained bow / breath noise (band-smoothed white noise following note envelope)
    if patch.breath_noise > 0.0:
        bn = rng.normal(0.0, 1.0, size=n)
        bn = 0.5 * bn + 0.5 * np.roll(bn, 1)
        y += patch.breath_noise * env * bn

    # Strike / pick transient burst
    if patch.strike_noise > 0.0:
        n_burst = np.exp(-t / 0.007)
        y += patch.strike_noise * n_burst * rng.normal(0.0, 1.0, size=n)

    # Release damper clack burst
    if patch.clack_gain > 0.0 and dur_s < tot_s - 0.015:
        clack_env = np.exp(-0.5 * ((t - dur_s) / 0.004) ** 2)
        y += patch.clack_gain * clack_env * rng.normal(0.0, 1.0, size=n)

    mx = float(np.max(np.abs(y)))
    if mx > 1e-12:
        y = y / mx
    if patch.drive > 1.01:
        if patch.asym_drive > 1e-4:
            # Asymmetric tube/amp saturation adds BOTH even and odd harmonics!
            y = np.tanh(patch.drive * (y + patch.asym_drive)) - math.tanh(patch.drive * patch.asym_drive)
            mx2 = float(np.max(np.abs(y)))
            if mx2 > 1e-12:
                y = y / mx2
        else:
            y = np.tanh(patch.drive * y) / math.tanh(patch.drive)

    gain = float(vel) * (10.0 ** (patch.gain_db / 20.0))
    return (gain * y).astype(np.float64), atk_lag_s


def _synth_unpitched_percussion_clutter(
    dur_s: float,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    gain: float = 0.25,
) -> np.ndarray:
    """Synthesize unpitched kick-sweep + snare/hat noise clutter (`0` pitched GT notes!)."""
    n_tot = int(round(dur_s * sr))
    out = np.zeros((n_tot, 2), dtype=np.float64)
    step = float(rng.uniform(0.18, 0.42))
    t_cur = float(rng.uniform(0.05, 0.20))
    idx_hit = 0
    while t_cur < dur_s - 0.12:
        i0 = int(round(t_cur * sr))
        kind = idx_hit % 4
        if kind == 0:
            # Kick-like fast pitch drop `135 -> 42 Hz` in `55 ms`
            nh = min(n_tot - i0, int(0.14 * sr))
            if nh > 16:
                th = np.arange(nh, dtype=np.float64) / float(sr)
                f_inst = 42.0 + 95.0 * np.exp(-th / 0.022)
                ph = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
                hit = 0.9 * np.sin(ph) * np.exp(-th / 0.055)
                out[i0 : i0 + nh, 0] += gain * hit
                out[i0 : i0 + nh, 1] += gain * hit
        elif kind == 2:
            # Snare-like broadband burst
            nh = min(n_tot - i0, int(0.12 * sr))
            if nh > 16:
                th = np.arange(nh, dtype=np.float64) / float(sr)
                nz = rng.normal(0.0, 1.0, size=nh)
                nz = nz - np.roll(nz, 1)  # high-pass crispness
                hit = 0.55 * nz * np.exp(-th / 0.035)
                out[i0 : i0 + nh, 0] += gain * 0.95 * hit
                out[i0 : i0 + nh, 1] += gain * 1.05 * hit
        else:
            # Hi-hat-like metallic HF tick
            nh = min(n_tot - i0, int(0.05 * sr))
            if nh > 16:
                th = np.arange(nh, dtype=np.float64) / float(sr)
                nz = rng.normal(0.0, 1.0, size=nh)
                nz = nz - 1.5 * np.roll(nz, 1) + 0.5 * np.roll(nz, 2)
                hit = 0.30 * nz * np.exp(-th / 0.015)
                pan_h = float(rng.uniform(-0.45, 0.45))
                ang = (pan_h + 1.0) * (math.pi / 4.0)
                out[i0 : i0 + nh, 0] += gain * math.cos(ang) * hit
                out[i0 : i0 + nh, 1] += gain * math.sin(ang) * hit
        t_cur += step
        idx_hit += 1
    return out


def _apply_track_fx_stereo(
    stereo_or_mono: np.ndarray,
    patch: InstrumentPatch,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    already_panned: bool = False,
) -> np.ndarray:
    """Apply track-level AM tremolo, stereo chorus, constant-power pan, and ITD -> `(N, 2)`."""
    n = stereo_or_mono.shape[0]
    t = np.arange(n, dtype=np.float64) / float(sr)

    if already_panned:
        L = stereo_or_mono[:, 0].copy()
        R = stereo_or_mono[:, 1].copy()
    else:
        x = stereo_or_mono.copy()
        ang = (float(np.clip(patch.pan, -1.0, 1.0)) + 1.0) * (math.pi / 4.0)
        L = math.cos(ang) * x
        R = math.sin(ang) * x

    if patch.trem_hz > 0.0 and patch.trem_depth > 0.0:
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        mod = (1.0 - 0.5 * patch.trem_depth) + 0.5 * patch.trem_depth * np.sin(2.0 * math.pi * patch.trem_hz * t + phi0)
        L *= mod
        R *= mod

    if abs(patch.itd_s) > 1e-6:
        shift = patch.itd_s * float(sr)
        idx = np.arange(n, dtype=np.float64)
        if shift > 0.0:
            R = np.interp(idx - shift, idx, R, left=0.0, right=0.0)
        else:
            L = np.interp(idx + shift, idx, L, left=0.0, right=0.0)

    if patch.chorus_depth_s > 0.0 and patch.chorus_hz > 0.0:
        idx = np.arange(n, dtype=np.float64)
        base_d = 0.008 * float(sr)
        dep = patch.chorus_depth_s * float(sr)
        phi_c = float(rng.uniform(0.0, 2.0 * math.pi))
        d_l = base_d + dep * np.sin(2.0 * math.pi * patch.chorus_hz * t + phi_c)
        d_r = base_d - dep * np.sin(2.0 * math.pi * patch.chorus_hz * t + phi_c)
        L = 0.72 * L + 0.35 * np.interp(idx - d_l, idx, L, left=0.0, right=0.0)
        R = 0.72 * R + 0.35 * np.interp(idx - d_r, idx, R, left=0.0, right=0.0)

    # Intrinsic stereo instrument decorrelation / micro-Haas spread (models real stereo VST patches!)
    if patch.stereo_width_s > 1e-5:
        d_s = max(1, int(round(patch.stereo_width_s * float(sr))))
        if d_s < n:
            L_del = np.zeros_like(L)
            R_del = np.zeros_like(R)
            L_del[d_s:] = R[:-d_s]
            R_del[d_s:] = L[:-d_s]
            L = 0.86 * L + 0.22 * L_del - 0.14 * np.roll(L, 1)
            R = 0.86 * R - 0.22 * R_del + 0.14 * np.roll(R, 1)

    # Optional stereo rotary / auto-pan LFO
    if patch.autopan_hz > 0.0 and patch.autopan_depth > 0.0:
        phi_a = float(rng.uniform(0.0, 2.0 * math.pi))
        lfo = patch.autopan_depth * np.sin(2.0 * math.pi * patch.autopan_hz * t + phi_a)
        L *= (1.0 + 0.45 * lfo)
        R *= (1.0 - 0.45 * lfo)

    return np.column_stack([L, R])


def apply_stereo_reverb_and_eq(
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
    """Apply algorithmic stereo delay, diffused reverb, HPF/LPF + cosine EQ, bus compressor, and noise floor."""
    n = wav.shape[0]
    out = wav.astype(np.float64, copy=True)

    # Optional stereo ping-pong / slapback delay (onset-FP trap!)
    if delay_s > 0.05 and delay_wet > 1e-4:
        d_samp = max(1, int(round(delay_s * sr)))
        if d_samp < n:
            echo = np.zeros_like(out)
            # 3 ping-pong feedback taps (fast vectorized!)
            g = float(delay_wet)
            src = out.copy()
            for tap in range(1, 4):
                off = tap * d_samp
                if off >= n:
                    break
                # Ping-pong L <-> R swap on odd taps + mild HF damping
                if tap % 2 == 1:
                    tap_sig = src[: n - off, [1, 0]]
                else:
                    tap_sig = src[: n - off]
                echo[off:] += g * tap_sig
                g *= float(delay_fb)
            out = (1.0 - 0.35 * delay_wet) * out + echo

    if rt60_s > 0.05 and wet > 1e-4:
        ir_len = min(n, int(round(min(rt60_s * 1.15, 3.0) * sr)))
        t_ir = np.arange(ir_len, dtype=np.float64) / float(sr)
        decay = np.exp(-6.907755 * t_ir / max(rt60_s, 0.05))
        pre_n = min(ir_len - 1, int(round(float(rng.uniform(0.008, 0.028)) * sr)))
        ir_l = rng.normal(0.0, 1.0, size=ir_len) * decay
        ir_r = rng.normal(0.0, 1.0, size=ir_len) * decay
        ir_l[:pre_n] = 0.0
        ir_r[:pre_n] = 0.0
        for arr in (ir_l, ir_r):
            arr[:] = 0.55 * arr + 0.45 * np.roll(arr, 1)
            arr[0] = 0.0
            nrm = math.sqrt(float(np.sum(arr * arr)) + 1e-18)
            arr /= nrm
        rev_l = fftconvolve(out[:, 0], ir_l, mode="full")[:n]
        rev_r = fftconvolve(out[:, 1], ir_r, mode="full")[:n]
        out[:, 0] = (1.0 - wet) * out[:, 0] + wet * rev_l
        out[:, 1] = (1.0 - wet) * out[:, 1] + wet * rev_r

    if eq_db > 0.1 or hpf_hz > 15.0 or (lpf_hz > 500.0 and lpf_hz < 19500.0):
        n_fft = 1 << int(math.ceil(math.log2(max(n, 256))))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
        eq_lin = np.ones_like(freqs, dtype=np.float64)
        if eq_db > 0.1:
            log_f = np.log2(np.maximum(freqs, 20.0) / 20.0) / math.log2(20000.0 / 20.0)
            log_f = np.clip(log_f, 0.0, 1.0)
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

    # Optional fast RMS mix-bus compressor (pumping modulation!)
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


def render_tracks_to_mix(
    dur_s: float,
    tracks: Sequence[Tuple[int, InstrumentPatch, Sequence[Tuple[int, float, float, float]]]],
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
    """Render `[(track_id, patch, [(pitch, on_s, off_s, vel), ...])]` -> `(stereo_wav, gt_notes)`."""
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float64)
    gt_notes: List[Dict[str, Any]] = []

    for tid, patch, note_list in tracks:
        use_key_pan = abs(patch.key_pan_slope) > 1e-5
        trk_buf = np.zeros((n_tot, 2), dtype=np.float64) if use_key_pan else np.zeros(n_tot, dtype=np.float64)
        for pitch, on_s, off_s, vel in note_list:
            if not (MIDI_LO <= int(pitch) <= MIDI_HI):
                continue
            ndur = max(0.035, float(off_s) - float(on_s))
            nw, lag_s = synth_note_mono(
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
            on_snd = float(on_s) + float(lag_s)
            off_snd = min(float(dur_s), max(on_snd + 0.030, float(off_s)))
            if on_snd < float(dur_s) - 0.025:
                gt_notes.append({
                    "pitch_midi": int(pitch),
                    "onset_cmd_s": round(float(on_s), 5),
                    "onset_s": round(on_snd, 5),
                    "offset_s": round(off_snd, 5),
                    "track_id": int(tid),
                    "vel": round(float(vel), 4),
                })
        mix += _apply_track_fx_stereo(trk_buf, patch, rng, sr=sr, already_panned=use_key_pan)

    if perc_clutter_gain > 1e-4:
        mix += _synth_unpitched_percussion_clutter(dur_s, rng, sr=sr, gain=perc_clutter_gain)

    mix = apply_stereo_reverb_and_eq(
        mix, rng, rt60_s=rt60_s, wet=wet, eq_db=eq_db, noise_db=noise_db,
        delay_s=delay_s, delay_wet=delay_wet, delay_fb=delay_fb,
        bus_comp_ratio=bus_comp_ratio, hpf_hz=hpf_hz, lpf_hz=lpf_hz, sr=sr,
    )
    pk = float(np.max(np.abs(mix)))
    if pk > 1e-12:
        mix = (float(target_peak) / pk) * mix
    gt_notes.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
    return mix, gt_notes


def generate_random_training_mix(
    seed: int,
    dur_s: float = 4.0,
    sr: int = SR_DEFAULT,
    allow_silence_prob: float = 0.04,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Generate one richly varied v2 procedural multi-instrument polyphonic training clip."""
    rng = np.random.default_rng(int(seed))
    if rng.random() < allow_silence_prob:
        r_s = rng.random()
        if r_s < 0.40:
            return np.zeros((int(round(dur_s * sr)), 2), dtype=np.float64), [], {"kind": "silence", "n_tracks": 0}
        if r_s < 0.75:
            nz = rng.normal(0.0, 1e-4, size=(int(round(dur_s * sr)), 2))
            return nz, [], {"kind": "noise_floor", "n_tracks": 0}
        # Pure unpitched percussion clutter clip (`0` pitched GT notes!)
        perc = _synth_unpitched_percussion_clutter(dur_s, rng, sr=sr, gain=0.45)
        pk = float(np.max(np.abs(perc)))
        if pk > 1e-9:
            perc = 0.65 * perc / pk
        return perc, [], {"kind": "perc_only", "n_tracks": 0}

    n_tracks = int(rng.choice([1, 2, 3, 4, 5], p=[0.20, 0.34, 0.24, 0.14, 0.08]))
    tight_pan = bool(n_tracks >= 2 and rng.random() < 0.30)
    base_pan = float(rng.uniform(-0.4, 0.4))
    if n_tracks == 1:
        pans = [float(rng.uniform(-0.7, 0.7))]
    elif tight_pan:
        pans = [float(np.clip(base_pan + rng.uniform(-0.07, 0.07), -0.9, 0.9)) for _ in range(n_tracks)]
    else:
        grid = np.linspace(-0.82, 0.82, n_tracks)
        rng.shuffle(grid)
        pans = [float(np.clip(g + rng.uniform(-0.12, 0.12), -0.95, 0.95)) for g in grid]

    fams = list(SYNTH_FAMILIES)
    rng.shuffle(fams)
    step_s = float(rng.uniform(0.11, 0.34))
    has_rest_gap = bool(rng.random() < 0.35)
    rest_t0 = float(rng.uniform(0.55 * dur_s, 0.72 * dur_s)) if has_rest_gap else 99.0
    rest_t1 = rest_t0 + float(rng.uniform(0.45, 0.95)) if has_rest_gap else 99.0

    # Global clip tuning jitter (`±28 ct` on `50%` of clips -> robust to real detuned VSTs/recordings!)
    global_tuning_cents = float(rng.uniform(-28.0, 28.0)) if rng.random() < 0.50 else 0.0

    root = int(rng.integers(36, 60))
    scales = (
        (0, 2, 4, 5, 7, 9, 11),
        (0, 2, 3, 5, 7, 8, 10),
        (0, 2, 3, 5, 7, 9, 10),
        (0, 2, 4, 7, 9),
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    )
    sc = scales[int(rng.integers(0, len(scales)))]
    tracks: List[Tuple[int, InstrumentPatch, List[Tuple[int, float, float, float]]]] = []

    for ti in range(n_tracks):
        fam = fams[ti % len(fams)]
        patch = sample_random_patch(rng, family=fam, pan_override=pans[ti])
        # Optional key-tracked stereo solo piano (`n_tracks == 1`, `k_gt = 1` across wide stereo image!)
        if n_tracks == 1 and rng.random() < 0.40:
            role = "piano_2hand"
            p_lo, p_hi = 30, 88
            if rng.random() < 0.50:
                patch = InstrumentPatch(**{**patch.__dict__, "pan": 0.0, "key_pan_slope": float(rng.uniform(0.012, 0.024))})
        elif ti == 0 and n_tracks >= 2 and rng.random() < 0.65:
            role = "bass"
            p_lo, p_hi = 26, 55
        elif rng.random() < 0.34:
            role = "chords"
            p_lo, p_hi = 40, 76
        elif rng.random() < 0.25:
            role = "staccato"
            p_lo, p_hi = 48, 86
        else:
            role = "melody"
            p_lo, p_hi = 52, 94

        notes_t: List[Tuple[int, float, float, float]] = []
        active_idx: Dict[int, int] = {}

        def _push_note(p: int, ton: float, toff: float, vel: float) -> None:
            if not (MIDI_LO <= p <= MIDI_HI) or ton >= dur_s - 0.06:
                return
            toff = min(dur_s - 0.03, max(ton + 0.04, toff))
            # Support realistic same-pitch re-articulation by truncating any overlapping prior note!
            if p in active_idx:
                pi_old = active_idx[p]
                po, ono, offo, vo = notes_t[pi_old]
                if ton - ono < 0.055:
                    return
                if offo > ton - 0.005:
                    notes_t[pi_old] = (po, ono, max(ono + 0.035, ton - 0.005), vo)
            active_idx[p] = len(notes_t)
            notes_t.append((p, ton, toff, vel))

        t_cur = float(rng.uniform(0.06, 0.25))
        while t_cur < dur_s - 0.16:
            if rest_t0 <= t_cur < rest_t1:
                t_cur = rest_t1 + float(rng.uniform(0.02, 0.12))
                continue
            if role in ("chords", "piano_2hand"):
                c_root = int(rng.integers(max(MIDI_LO, p_lo), min(MIDI_HI - 18, max(p_lo + 12, p_hi - 16))))
                voicings = (
                    (0, 4, 7), (0, 3, 7), (0, 4, 7, 11), (0, 3, 7, 10),
                    (0, 4, 7, 12), (0, 3, 7, 12), (0, 5, 7, 10), (0, 7, 12, 16),
                    (0, 4, 7, 14), (0, 12), (0, 7), (0, 3, 6, 10), (0, 7, 12, 15, 19),
                )
                vo = voicings[int(rng.integers(0, len(voicings)))]
                cdur = float(rng.uniform(0.30, 1.45))
                if t_cur < rest_t0:
                    cdur = min(cdur, max(0.08, rest_t0 - t_cur))
                stagger = float(rng.uniform(0.015, 0.065)) if rng.random() < 0.45 else 0.0
                for vi, off in enumerate(vo):
                    _push_note(c_root + off, t_cur + vi * stagger, t_cur + vi * stagger + cdur, float(rng.uniform(0.35, 1.0)))
                if role == "piano_2hand":
                    # Add right-hand melody notes over the left-hand chord (`36`-st span in `1` track!)
                    n_mel = int(rng.integers(1, 4))
                    for mi in range(n_mel):
                        pm = int(np.clip(c_root + 24 + int(sc[int(rng.integers(0, len(sc)))]), 60, 92))
                        tm = t_cur + float(mi) * float(rng.uniform(0.14, 0.28))
                        _push_note(pm, tm, tm + float(rng.uniform(0.12, 0.45)), float(rng.uniform(0.45, 0.95)))
                t_cur += float(rng.uniform(max(0.26, cdur * 0.65), max(0.42, cdur + 0.30)))
            elif role == "staccato":
                p = int(rng.integers(p_lo, p_hi + 1))
                n_rep = int(rng.integers(2, 6))
                ioi = float(rng.uniform(0.11, 0.22))
                nd = float(rng.uniform(0.045, min(0.105, 0.70 * ioi)))
                for r_i in range(n_rep):
                    ton = t_cur + r_i * ioi
                    if ton >= dur_s - 0.10 or (rest_t0 <= ton < rest_t1):
                        break
                    p_cur = p if rng.random() < 0.7 else int(np.clip(p + int(rng.choice([-2, -1, 1, 2, 3, 5, 7])), MIDI_LO, MIDI_HI))
                    _push_note(p_cur, ton, ton + nd, float(rng.uniform(0.45, 1.0)))
                t_cur += n_rep * ioi + float(rng.uniform(0.10, 0.42))
            else:
                if rng.random() < 0.18:
                    p = int(rng.integers(p_lo, p_hi + 1))
                else:
                    oct_b = int(rng.integers(max(1, p_lo // 12), max(2, p_hi // 12)))
                    p = int(np.clip(oct_b * 12 + (root % 12) + int(sc[int(rng.integers(0, len(sc)))]), p_lo, p_hi))
                nd = float(rng.uniform(0.12, 1.15))
                if t_cur < rest_t0:
                    nd = min(nd, max(0.06, rest_t0 - t_cur))
                vel = float(rng.uniform(0.28, 1.0))
                _push_note(p, t_cur, t_cur + nd, vel)
                if rng.random() < 0.22:
                    p2 = p + int(rng.choice([3, 4, 7, 12, 19]))
                    _push_note(p2, t_cur, t_cur + nd, float(vel * rng.uniform(0.45, 1.0)))
                t_cur += float(rng.uniform(step_s * 0.70, max(step_s * 2.1, nd * 0.92)))
        tracks.append((ti + 1, patch, notes_t))

    rt60 = float(rng.uniform(0.25, 2.6)) if rng.random() < 0.65 else 0.0
    wet = float(rng.uniform(0.08, 0.42)) if rt60 > 0.0 else 0.0
    eq_db = float(rng.uniform(0.0, 5.5)) if rng.random() < 0.65 else 0.0
    noise_db = float(rng.uniform(-68.0, -42.0)) if rng.random() < 0.45 else -80.0
    delay_s = float(rng.uniform(0.10, 0.36)) if rng.random() < 0.35 else 0.0
    delay_wet = float(rng.uniform(0.12, 0.28)) if delay_s > 0.0 else 0.0
    delay_fb = float(rng.uniform(0.15, 0.38)) if delay_s > 0.0 else 0.0
    bus_comp_ratio = float(rng.uniform(2.2, 5.5)) if rng.random() < 0.35 else 1.0
    hpf_hz = float(rng.uniform(30.0, 150.0)) if rng.random() < 0.25 else 0.0
    lpf_hz = float(rng.uniform(3200.0, 14000.0)) if rng.random() < 0.25 else 0.0
    perc_gain = float(rng.uniform(0.08, 0.32)) if rng.random() < 0.30 else 0.0
    target_pk = float(rng.uniform(0.25, 0.92))

    wav, gt = render_tracks_to_mix(
        dur_s, tracks, rng, rt60_s=rt60, wet=wet, eq_db=eq_db, noise_db=noise_db,
        delay_s=delay_s, delay_wet=delay_wet, delay_fb=delay_fb,
        bus_comp_ratio=bus_comp_ratio, hpf_hz=hpf_hz, lpf_hz=lpf_hz,
        global_tuning_cents=global_tuning_cents, perc_clutter_gain=perc_gain,
        target_peak=target_pk, sr=sr,
    )
    meta = {
        "kind": "random_mix", "n_tracks": n_tracks, "tight_pan": tight_pan,
        "rt60": round(rt60, 2), "wet": round(wet, 2), "tune_ct": round(global_tuning_cents, 1),
    }
    return wav, gt, meta


def _fixed_patch(family: str, **kw: Any) -> InstrumentPatch:
    defaults: Dict[str, Any] = dict(
        family=family, roll=1.1, inharm_b=0.0, pickup_x=0.18,
        tine_ratio=9.2, tine_gain=0.35 if family == "tine_body" else 0.0, tine_tau=0.045,
        fm_ratio=2.0, fm_idx0=2.8 if family == "fm_2op" else 0.0, fm_idx_sus=0.4, fm_tau=0.12,
        formants_hz=(520.0, 1450.0, 2900.0), formants_q=(3.0, 3.5, 4.0),
        atk_s=0.008, dec_tau=0.75, sus_lvl=0.35, rel_s=0.08,
        harm_dec_exp=0.30, strike_noise=0.0, clack_gain=0.0,
        vib_hz=0.0, vib_cents=0.0, trem_hz=0.0, trem_depth=0.0,
        drive=1.0, pan=0.0, itd_s=0.0, chorus_depth_s=0.0, chorus_hz=0.0,
        detune_cents=0.0, gain_db=0.0,
    )
    defaults.update(kw)
    return InstrumentPatch(**defaults)


def build_hard_torture_suite(sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """Deterministic `20`-clip hard synthetic polyphonic torture suite (held-out seeds `9001..9020`)."""
    items: List[Dict[str, Any]] = []

    def _add(cid: str, cat: str, dur_s: float, seed: int, tracks: Any, **fx: Any) -> None:
        rng = np.random.default_rng(seed)
        if not tracks:
            wav = np.zeros((int(round(dur_s * sr)), 2), dtype=np.float64)
            gt: List[Dict[str, Any]] = []
        else:
            wav, gt = render_tracks_to_mix(dur_s, tracks, rng, sr=sr, **fx)
        items.append({"id": cid, "category": cat, "dur_s": dur_s, "wav": wav, "gt": gt})

    # T01..T16: Original 16 torture clips (preserved byte-for-byte in structure/seeds for continuity!)
    p_bright = _fixed_patch("power_harm", roll=1.0, atk_s=0.006, dec_tau=0.9, sus_lvl=0.5, harm_dec_exp=0.0, pan=0.0)
    _add("T01_min_triad_st9c", "tertian_ctrl", 2.4, 9001, [
        (1, p_bright, [(45, 0.20, 1.00, 0.9), (48, 0.20, 1.00, 0.9), (52, 0.20, 1.00, 0.9),
                       (45, 1.30, 2.05, 0.9), (48, 1.30, 2.05, 0.9), (52, 1.30, 2.05, 0.9)]),
    ])

    p_dark = _fixed_patch("power_harm", roll=1.8, atk_s=0.008, dec_tau=0.9, sus_lvl=0.5, harm_dec_exp=0.0, pan=0.0)
    _add("T02_maj_triad_dark", "tertian_ctrl", 2.4, 9002, [
        (1, p_dark, [(48, 0.20, 1.00, 0.9), (52, 0.20, 1.00, 0.9), (55, 0.20, 1.00, 0.9),
                     (50, 1.30, 2.05, 0.9), (54, 1.30, 2.05, 0.9), (57, 1.30, 2.05, 0.9)]),
    ])

    p_ep = _fixed_patch("tine_body", roll=1.5, tine_gain=0.40, atk_s=0.005, dec_tau=0.9, sus_lvl=0.35, pan=-0.15)
    _add("T03_extended_chords", "dense_chords", 4.0, 9003, [
        (1, p_ep, [
            (48, 0.15, 1.10, 0.85), (52, 0.15, 1.10, 0.80), (55, 0.15, 1.10, 0.80), (59, 0.15, 1.10, 0.78), (62, 0.15, 1.10, 0.75),
            (45, 1.30, 2.25, 0.85), (52, 1.30, 2.25, 0.80), (55, 1.30, 2.25, 0.80), (60, 1.30, 2.25, 0.78), (64, 1.30, 2.25, 0.75),
            (41, 2.45, 3.60, 0.85), (48, 2.45, 3.60, 0.80), (53, 2.45, 3.60, 0.80), (57, 2.45, 3.60, 0.78), (60, 2.45, 3.60, 0.75), (67, 2.45, 3.60, 0.70),
        ]),
    ], rt60_s=0.6, wet=0.14)

    p_o1 = _fixed_patch("stiff_struck", roll=1.2, inharm_b=2e-4, pan=-0.60, atk_s=0.006, dec_tau=0.7)
    p_o2 = _fixed_patch("formant_sub", roll=1.0, pan=+0.60, atk_s=0.015, dec_tau=0.8, sus_lvl=0.6)
    _add("T04_simul_oct_2trk", "octave_2trk", 4.0, 9004, [
        (1, p_o1, [(48, 0.20, 0.90, 0.85), (50, 1.10, 1.80, 0.85), (52, 2.00, 2.70, 0.85), (48, 2.90, 3.60, 0.85)]),
        (2, p_o2, [(60, 0.20, 0.90, 0.80), (62, 1.10, 1.80, 0.80), (64, 2.00, 2.70, 0.80), (60, 2.90, 3.60, 0.80)]),
    ])

    p_tp1 = _fixed_patch("pickup_comb", roll=0.95, pickup_x=0.14, pan=-0.02, atk_s=0.004, dec_tau=0.35)
    p_tp2 = _fixed_patch("formant_sub", roll=1.35, formants_hz=(380.0, 1100.0), pan=+0.02, atk_s=0.045, dec_tau=1.2, sus_lvl=0.75)
    _add("T05_tight_pan_2trk", "tight_pan", 4.5, 9005, [
        (1, p_tp1, [(45, 0.15, 0.55, 0.85), (48, 0.65, 1.05, 0.85), (52, 1.15, 1.55, 0.85), (50, 1.75, 2.15, 0.85), (45, 2.35, 2.85, 0.85), (52, 3.05, 3.55, 0.85)]),
        (2, p_tp2, [(64, 0.30, 1.10, 0.78), (67, 1.25, 2.05, 0.78), (69, 2.20, 3.00, 0.78), (64, 3.15, 4.00, 0.78)]),
    ], rt60_s=0.5, wet=0.12)

    p_b = _fixed_patch("power_harm", roll=1.6, pan=-0.10, atk_s=0.008, dec_tau=0.8, sus_lvl=0.55, gain_db=1.0)
    p_k = _fixed_patch("tine_body", roll=1.4, pan=-0.75, atk_s=0.005, dec_tau=0.7, sus_lvl=0.35)
    p_g = _fixed_patch("pickup_comb", roll=0.9, pickup_x=0.19, pan=+0.78, atk_s=0.004, dec_tau=0.30, sus_lvl=0.15)
    p_p = _fixed_patch("formant_sub", roll=1.2, pan=+0.25, atk_s=0.140, dec_tau=1.6, sus_lvl=0.80, gain_db=-2.5)
    _add("T06_dense_4trk_wide", "dense_4trk", 5.0, 9006, [
        (1, p_b, [(36, 0.15, 1.10, 0.90), (38, 1.25, 2.20, 0.90), (41, 2.35, 3.30, 0.90), (43, 3.45, 4.45, 0.90)]),
        (2, p_k, [(52, 0.15, 1.05, 0.78), (55, 0.15, 1.05, 0.75), (60, 0.15, 1.05, 0.72),
                  (53, 1.25, 2.15, 0.78), (57, 1.25, 2.15, 0.75), (62, 1.25, 2.15, 0.72),
                  (57, 2.35, 3.25, 0.78), (60, 2.35, 3.25, 0.75), (65, 2.35, 3.25, 0.72),
                  (55, 3.45, 4.40, 0.78), (59, 3.45, 4.40, 0.75), (62, 3.45, 4.40, 0.72)]),
        (3, p_g, [(67, 0.40, 0.75, 0.80), (72, 0.85, 1.15, 0.80), (69, 1.55, 1.90, 0.80), (74, 2.00, 2.30, 0.80),
                  (72, 2.65, 3.00, 0.80), (77, 3.10, 3.40, 0.80), (74, 3.75, 4.15, 0.80), (79, 4.25, 4.65, 0.80)]),
        (4, p_p, [(64, 0.20, 2.15, 0.65), (65, 2.35, 4.45, 0.65)]),
    ], eq_db=3.0)

    _add("T07_dense_4trk_reverb", "dense_reverb", 5.5, 9007, [
        (1, p_b, [(36, 0.15, 1.05, 0.90), (41, 1.30, 2.20, 0.90), (43, 2.45, 3.40, 0.90)]),
        (2, p_k, [(52, 0.15, 1.00, 0.78), (55, 0.15, 1.00, 0.75), (57, 1.30, 2.15, 0.78), (60, 1.30, 2.15, 0.75), (59, 2.45, 3.35, 0.78), (62, 2.45, 3.35, 0.75)]),
        (3, p_g, [(67, 0.45, 0.85, 0.80), (72, 1.60, 2.00, 0.80), (74, 2.75, 3.20, 0.80)]),
        (4, p_p, [(60, 0.20, 2.10, 0.62), (67, 2.45, 3.55, 0.62)]),
    ], rt60_s=2.2, wet=0.35, eq_db=3.5)

    p_sl1 = _fixed_patch("formant_sub", roll=1.25, atk_s=0.220, dec_tau=2.0, sus_lvl=0.85, rel_s=0.30, pan=-0.40)
    p_sl2 = _fixed_patch("formant_sub", roll=1.45, formants_hz=(320.0, 980.0, 2400.0), atk_s=0.300, dec_tau=2.2, sus_lvl=0.85, rel_s=0.32, pan=+0.45)
    _add("T08_slow_pad_strings", "slow_attack", 5.0, 9008, [
        (1, p_sl1, [(48, 0.20, 2.10, 0.85), (55, 0.20, 2.10, 0.80), (50, 2.45, 4.35, 0.85), (57, 2.45, 4.35, 0.80)]),
        (2, p_sl2, [(64, 0.40, 2.20, 0.78), (69, 2.60, 4.45, 0.78)]),
    ], rt60_s=1.4, wet=0.22)

    p_stac = _fixed_patch("stiff_struck", roll=1.1, inharm_b=1.5e-4, atk_s=0.004, dec_tau=0.045, sus_lvl=0.05, rel_s=0.025, pan=0.0)
    _add("T09_staccato_fast", "staccato", 2.2, 9009, [
        (1, p_stac, [(62, 0.20 + 0.15 * i, 0.255 + 0.15 * i, 0.88) for i in range(6)]
         + [(67, 1.25 + 0.14 * i, 1.30 + 0.14 * i, 0.85) for i in range(5)]),
    ])

    p_trem = _fixed_patch("tine_body", roll=1.3, trem_hz=7.0, trem_depth=0.55, clack_gain=0.07, atk_s=0.006, dec_tau=1.5, sus_lvl=0.65, pan=0.0)
    _add("T10_am_tremolo_clack", "tremolo_clack", 3.2, 9010, [
        (1, p_trem, [(52, 0.20, 1.55, 0.85), (59, 0.20, 1.55, 0.80), (55, 1.85, 2.95, 0.85), (62, 1.85, 2.95, 0.80)]),
    ])

    p_fm = _fixed_patch("fm_2op", fm_ratio=3.5, fm_idx0=3.4, fm_idx_sus=0.35, fm_tau=0.14, atk_s=0.004, dec_tau=0.65, sus_lvl=0.20, pan=-0.55)
    p_stf = _fixed_patch("stiff_struck", roll=1.05, inharm_b=4.5e-4, strike_noise=0.08, atk_s=0.004, dec_tau=0.80, sus_lvl=0.15, pan=+0.55)
    _add("T11_fm_bell_inharm", "fm_inharm", 4.0, 9011, [
        (1, p_fm, [(60, 0.20, 1.05, 0.85), (67, 0.60, 1.50, 0.80), (64, 1.70, 2.60, 0.85), (71, 2.10, 3.10, 0.80)]),
        (2, p_stf, [(43, 0.20, 1.40, 0.90), (47, 1.70, 3.00, 0.90), (50, 2.80, 3.70, 0.85)]),
    ], rt60_s=0.8, wet=0.15)

    p_rev = _fixed_patch("stiff_struck", roll=1.1, atk_s=0.006, dec_tau=0.7, sus_lvl=0.45, rel_s=0.05, pan=0.15)
    _add("T12_reverb_rest_trap", "reverb_rest", 4.0, 9012, [
        (1, p_rev, [(48, 0.20, 1.15, 0.95), (55, 0.20, 1.15, 0.90), (64, 0.20, 1.15, 0.85)]),
    ], rt60_s=2.6, wet=0.42)

    _add("T13_digital_silence", "silence", 2.0, 9013, [])

    p_solo = _fixed_patch("stiff_struck", roll=1.25, inharm_b=2.2e-4, pan=0.0, atk_s=0.006, dec_tau=0.95, sus_lvl=0.25)
    _add("T14_2hand_solo_36st", "solo_2hand", 4.0, 9014, [
        (1, p_solo, [
            (39, 0.15, 1.55, 0.88), (46, 0.15, 1.55, 0.84), (42, 1.75, 3.25, 0.88), (49, 1.75, 3.25, 0.84),
            (75, 0.50, 0.82, 0.80), (78, 0.95, 1.28, 0.80), (82, 1.40, 1.72, 0.80),
            (77, 2.05, 2.38, 0.80), (80, 2.50, 2.82, 0.80), (84, 2.95, 3.30, 0.80),
        ]),
    ], rt60_s=0.7, wet=0.12)

    p_ch = _fixed_patch("formant_sub", roll=1.1, vib_hz=5.5, vib_cents=30.0, chorus_depth_s=0.0045, chorus_hz=1.1, drive=2.6, atk_s=0.025, dec_tau=1.2, sus_lvl=0.70, pan=-0.20)
    p_dr = _fixed_patch("drawbar_add", drawbars=(1.0, 0.9, 0.6, 0.7, 0.0, 0.4, 0.0, 0.3), chorus_depth_s=0.003, chorus_hz=0.8, atk_s=0.005, sus_lvl=0.95, rel_s=0.03, pan=+0.35)
    _add("T15_chorus_vibrato", "chorus_vib", 4.0, 9015, [
        (1, p_ch, [(57, 0.20, 1.60, 0.85), (60, 1.80, 3.30, 0.85)]),
        (2, p_dr, [(45, 0.20, 1.60, 0.80), (52, 0.20, 1.60, 0.75), (48, 1.80, 3.30, 0.80), (55, 1.80, 3.30, 0.75)]),
    ])

    p_loud = _fixed_patch("power_harm", roll=1.15, pan=-0.25, gain_db=3.0, atk_s=0.006, dec_tau=0.9, sus_lvl=0.55)
    p_soft = _fixed_patch("tine_body", roll=1.35, pan=+0.45, gain_db=-11.0, atk_s=0.005, dec_tau=0.5, sus_lvl=0.30)
    _add("T16_soft_masked_melody", "soft_masked", 4.0, 9016, [
        (1, p_loud, [(40, 0.15, 1.85, 0.95), (47, 0.15, 1.85, 0.90), (52, 0.15, 1.85, 0.85),
                     (43, 2.00, 3.65, 0.95), (50, 2.00, 3.65, 0.90), (55, 2.00, 3.65, 0.85)]),
        (2, p_soft, [(64, 0.45, 0.95, 0.85), (67, 1.10, 1.60, 0.85), (69, 2.25, 2.75, 0.85), (71, 2.95, 3.45, 0.85)]),
    ], rt60_s=0.6, wet=0.14)

    # T17..T20: Brutal v2 Real-World Acoustic Pathologies (weak fundamental, unison/brass bloom, delay+perc+comp, pedal arpeggio)
    p_wf_bass = _fixed_patch("plucked_body", roll=1.05, h1_atten_db=-15.0, inharm_b=1.8e-4, strike_noise=0.09, scoop_cents=35.0, atk_s=0.005, dec_tau=0.55, sus_lvl=0.20, pan=-0.10)
    p_wf_keys = _fixed_patch("stiff_struck", roll=0.95, h1_atten_db=-12.0, inharm_b=3.5e-4, strike_noise=0.08, atk_s=0.005, dec_tau=0.80, sus_lvl=0.25, pan=+0.55)
    _add("T17_weak_fund_piano_bass", "weak_fund", 4.5, 9017, [
        (1, p_wf_bass, [(33, 0.15, 1.10, 0.90), (36, 1.25, 2.20, 0.90), (38, 2.35, 3.30, 0.90), (40, 3.45, 4.20, 0.90)]),
        (2, p_wf_keys, [(48, 0.15, 1.10, 0.82), (52, 0.15, 1.10, 0.80), (55, 0.15, 1.10, 0.78),
                        (50, 1.25, 2.20, 0.82), (53, 1.25, 2.20, 0.80), (57, 1.25, 2.20, 0.78),
                        (45, 2.35, 3.30, 0.82), (52, 2.35, 3.30, 0.80), (57, 2.35, 3.30, 0.78),
                        (47, 3.45, 4.20, 0.82), (52, 3.45, 4.20, 0.80), (56, 3.45, 4.20, 0.78)]),
    ], rt60_s=0.9, wet=0.18, hpf_hz=65.0)

    p_str = _fixed_patch("bowed_unison", roll=1.15, unison_voices=3, unison_spread_ct=15.0, breath_noise=0.04, vib_hz=5.2, vib_cents=18.0, atk_s=0.175, dec_tau=1.8, sus_lvl=0.85, rel_s=0.35, pan=-0.50)
    p_brs = _fixed_patch("brass_filter_env", roll=0.85, filt_bloom_s=0.13, breath_noise=0.03, scoop_cents=-45.0, atk_s=0.065, dec_tau=1.5, sus_lvl=0.80, rel_s=0.14, pan=+0.50)
    _add("T18_unison_strings_brass", "unison_bloom", 5.0, 9018, [
        (1, p_str, [(52, 0.20, 2.20, 0.82), (59, 0.20, 2.20, 0.78), (55, 2.50, 4.50, 0.82), (62, 2.50, 4.50, 0.78)]),
        (2, p_brs, [(64, 0.50, 1.90, 0.85), (67, 2.10, 3.30, 0.85), (71, 3.45, 4.60, 0.85)]),
    ], rt60_s=1.5, wet=0.25, global_tuning_cents=+24.0)

    p_mal = _fixed_patch("mallet_modal", roll=1.4, strike_noise=0.07, atk_s=0.003, dec_tau=0.35, sus_lvl=0.08, rel_s=0.18, pan=-0.55)
    p_plk = _fixed_patch("plucked_body", roll=1.0, harm_dec_exp=1.25, strike_noise=0.09, atk_s=0.004, dec_tau=0.45, sus_lvl=0.12, rel_s=0.12, pan=+0.55)
    p_sub = _fixed_patch("power_harm", roll=1.8, atk_s=0.010, dec_tau=0.9, sus_lvl=0.65, pan=0.0, gain_db=2.0)
    _add("T19_delay_echo_perc_clutter", "delay_perc", 5.0, 9019, [
        (1, p_sub, [(38, 0.20, 1.35, 0.90), (41, 1.55, 2.75, 0.90), (43, 2.95, 4.20, 0.90)]),
        (2, p_mal, [(62, 0.20, 0.55, 0.82), (69, 0.85, 1.25, 0.80), (65, 1.55, 1.95, 0.82), (72, 2.25, 2.65, 0.80), (67, 2.95, 3.35, 0.82), (74, 3.65, 4.05, 0.80)]),
        (3, p_plk, [(53, 0.45, 1.05, 0.78), (57, 0.45, 1.05, 0.75), (57, 1.85, 2.45, 0.78), (60, 1.85, 2.45, 0.75), (55, 3.25, 3.85, 0.78), (59, 3.25, 3.85, 0.75)]),
    ], delay_s=0.210, delay_wet=0.25, delay_fb=0.35, bus_comp_ratio=4.0, perc_clutter_gain=0.26, rt60_s=1.0, wet=0.18)

    p_ped = _fixed_patch("stiff_struck", roll=1.15, inharm_b=2.4e-4, h1_atten_db=-8.0, atk_s=0.005, dec_tau=1.1, sus_lvl=0.22, rel_s=0.80, pan=0.0, key_pan_slope=0.018)
    p_cm = _fixed_patch("bowed_unison", roll=1.3, unison_voices=2, unison_spread_ct=9.0, atk_s=0.055, dec_tau=1.0, sus_lvl=0.75, gain_db=-10.5, pan=+0.35)
    _add("T20_sustain_pedal_arpeggio", "pedal_arp", 4.5, 9020, [
        (1, p_ped, [
            (48, 0.15, 1.35, 0.88), (55, 0.19, 1.35, 0.82), (60, 0.23, 1.35, 0.80), (64, 0.27, 1.35, 0.78),
            (60, 0.75, 1.35, 0.82),  # same-pitch re-strike during pedal ring!
            (45, 1.50, 2.75, 0.88), (52, 1.54, 2.75, 0.82), (57, 1.58, 2.75, 0.80), (60, 1.62, 2.75, 0.78),
            (57, 2.15, 2.75, 0.82),  # same-pitch re-strike during pedal ring!
            (41, 2.90, 4.10, 0.88), (48, 2.94, 4.10, 0.82), (53, 2.98, 4.10, 0.80), (57, 3.02, 4.10, 0.78),
        ]),
        (2, p_cm, [(72, 0.45, 1.25, 0.85), (71, 1.75, 2.55, 0.85), (69, 3.15, 3.95, 0.85)]),
    ], rt60_s=1.2, wet=0.22)

    return items


# =============================================================================
# Fast Exact MIREX (`M50`, `M250`, `Off50`, `Fr100`) & Track-ARI Scorer
# =============================================================================
def _greedy_bipartite_match(
    gt: Sequence[Mapping[str, Any]],
    pred: Sequence[Mapping[str, Any]],
    on_tol: float = 0.050,
    check_offset: bool = False,
) -> List[Tuple[int, int]]:
    cands: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt):
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        goff = float(g["offset_s"])
        otol = max(0.050, 0.20 * max(goff - gon, 0.0)) if check_offset else 0.0
        for pi, p in enumerate(pred):
            if int(p["pitch_midi"]) != gp:
                continue
            d_on = abs(float(p["onset_s"]) - gon)
            if d_on > on_tol + 1e-9:
                continue
            if check_offset and abs(float(p["offset_s"]) - goff) > otol + 1e-9:
                continue
            cands.append((d_on, gi, pi))
    cands.sort()
    ug: set[int] = set()
    up: set[int] = set()
    pairs: List[Tuple[int, int]] = []
    for _, gi, pi in cands:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
            pairs.append((gi, pi))
    return pairs


def _f1_from_counts(tp: int, n_pred: int, n_gt: int) -> Tuple[float, float, float]:
    if n_gt == 0 and n_pred == 0:
        return 1.0, 1.0, 1.0
    if tp == 0:
        return 0.0, 0.0, 0.0
    p = float(tp) / float(n_pred)
    r = float(tp) / float(n_gt)
    return 2.0 * p * r / (p + r), p, r


def _ari(gt_lbl: Sequence[Any], pr_lbl: Sequence[Any]) -> float:
    n = len(gt_lbl)
    if n <= 1:
        return 1.0
    g_map: Dict[Any, int] = {}
    p_map: Dict[Any, int] = {}
    gi = [g_map.setdefault(x, len(g_map)) for x in gt_lbl]
    pi = [p_map.setdefault(x, len(p_map)) for x in pr_lbl]
    ng, np_ = len(g_map), len(p_map)
    if ng == 1 and np_ == 1:
        return 1.0
    tab = np.zeros((ng, np_), dtype=np.int64)
    for a, b in zip(gi, pi):
        tab[a, b] += 1
    def _c2(x: np.ndarray) -> float:
        return float(np.sum(x * (x - 1) // 2))
    sum_ij = _c2(tab)
    sum_i = _c2(np.sum(tab, axis=1))
    sum_j = _c2(np.sum(tab, axis=0))
    tot = float(n * (n - 1) // 2)
    exp_i = (sum_i * sum_j) / max(tot, 1.0)
    max_i = 0.5 * (sum_i + sum_j)
    den = max_i - exp_i
    if abs(den) < 1e-12:
        return 1.0 if abs(sum_ij - exp_i) < 1e-12 else 0.0
    return float((sum_ij - exp_i) / den)


def score_events(
    gt: Sequence[Mapping[str, Any]],
    pred: Sequence[Mapping[str, Any]],
    dur_s: float,
) -> Dict[str, Any]:
    p50 = _greedy_bipartite_match(gt, pred, on_tol=0.050, check_offset=False)
    p250 = _greedy_bipartite_match(gt, pred, on_tol=0.250, check_offset=False)
    poff = _greedy_bipartite_match(gt, pred, on_tol=0.050, check_offset=True)
    m50, pr50, rc50 = _f1_from_counts(len(p50), len(pred), len(gt))
    m250, _, _ = _f1_from_counts(len(p250), len(pred), len(gt))
    off50, _, _ = _f1_from_counts(len(poff), len(pred), len(gt))

    n_fr = max(1, int(math.ceil(dur_s / 0.10)))
    g_grid = np.zeros((n_fr, N_KEYS), dtype=bool)
    p_grid = np.zeros((n_fr, N_KEYS), dtype=bool)
    for e in gt:
        k = int(e["pitch_midi"]) - MIDI_LO
        if 0 <= k < N_KEYS:
            f0 = max(0, int(math.floor(float(e["onset_s"]) / 0.10)))
            f1 = min(n_fr, max(f0 + 1, int(math.ceil(float(e["offset_s"]) / 0.10))))
            g_grid[f0:f1, k] = True
    for e in pred:
        k = int(e["pitch_midi"]) - MIDI_LO
        if 0 <= k < N_KEYS:
            f0 = max(0, int(math.floor(float(e["onset_s"]) / 0.10)))
            f1 = min(n_fr, max(f0 + 1, int(math.ceil(float(e["offset_s"]) / 0.10))))
            p_grid[f0:f1, k] = True
    fr_tp = int(np.sum(g_grid & p_grid))
    fr100, _, _ = _f1_from_counts(fr_tp, int(np.sum(p_grid)), int(np.sum(g_grid)))

    ari_v = _ari([gt[g]["track_id"] for g, _ in p50], [pred[p].get("track_id", 1) for _, p in p50]) if len(p50) >= 2 else (1.0 if len(gt) == 0 else 0.0)
    k_gt = len({int(e["track_id"]) for e in gt})
    k_hat = len({str(e.get("track_id", 1)) for e in pred})
    return {
        "m50": round(m50, 4), "p50": round(pr50, 4), "r50": round(rc50, 4),
        "m250": round(m250, 4), "off50": round(off50, 4), "fr100": round(fr100, 4),
        "ari": round(ari_v, 4), "tp50": len(p50), "pred": len(pred), "gt": len(gt),
        "k_gt": k_gt, "k_hat": k_hat,
    }


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    suite = build_hard_torture_suite()
    dt = time.perf_counter() - t0
    tot_gt = sum(len(x["gt"]) for x in suite)
    print(f"Built {len(suite)} torture clips ({tot_gt} GT notes) in {dt:.2f} s")
    for it in suite:
        print(f"  {it['id']:28s} cat={it['category']:14s} dur={it['dur_s']:.1f}s gt={len(it['gt']):2d} rms={math.sqrt(float(np.mean(it['wav']**2))):.4f}")
    t1 = time.perf_counter()
    for s in range(10):
        w, g, m = generate_random_training_mix(1000 + s)
    print(f"Generated 10 random 4.0s v2 training mixes in {time.perf_counter() - t1:.2f} s")
