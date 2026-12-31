#!/usr/bin/env python3
"""`H1 v7` Unified Real-Human-Stems + Rich-Electronic + Counterexample-Drill Data Lab (`0` `G06 dev` Reads).

Combines:
1. Custodian `#1077` `DISJOINT CLEAR` real human performances (`<USER_HOME>\\r71_external_corpora_h1v7\\`:
   `GuitarSet`, `URMP` dry individual stems & ensembles, `MusicNet` curated, `MAESTRO` curated; ZERO `Slakh2100`).
2. `8` NEW FFT-audited modern electronic DAW synth/pad archetypes (`supersaw`, `drawbar organ`, `FM e-piano`,
   `FM high bell`, `formant choir pad`, `shimmer oct pad`, `acid resonant lead`, `club sub-bass`) layered atop
   all `12` `v6` profiles (`20` total electronic train profiles).
3. Explicit Entry 117 (`D-E117-2`) physical drills:
   - Overlapping sustain-pedal same-pitch re-attacks (`0 ms` silent gap, tail still ringing -> `fn_sustain_glue = 819`).
   - Simultaneous & staggered cross-pan + same-pan octave doublings (`fn_octave_pm12 = 924` + `pan_disagree_oct`).
   - High-register (`MIDI 76..102`) bell/piano/woodwind lines (`high_84_108 -3.87 pts`).
   - `35%+` `4`-track scenes (`4trkARI 0.5554`) + sustained filter/vibrato bloom nulls (`bloom_m8_06 -> 0`).
4. Strictly disjoint `RealHuman_01..16` held-out offline benchmark (unseen `GuitarSet` player `05`, unseen `URMP`
   pieces `38..44`, `MusicNet test_data`, `MAESTRO validation`) for `D-E117-G1`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
for _d in (str(_THIS_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_real_corpus_loader as v7r

SR_DEFAULT = 44100
MIDI_LO = 21
MIDI_HI = 108

V7_EXTRA_SYNTH_PROFILES: Tuple[str, ...] = (
    "v7_supersaw_wide_pad",
    "v7_drawbar_rotary_organ",
    "v7_fm_epiano_tine",
    "v7_fm_high_bell",
    "v7_formant_choir_pad",
    "v7_shimmer_oct_pad",
    "v7_acid_res_sweep_lead",
    "v7_sub_club_bass",
)
ALL_V7_TRAIN_SYNTHS: Tuple[str, ...] = tuple(v6d.TRAIN_V6_SYNTH_PROFILES) + V7_EXTRA_SYNTH_PROFILES


def _render_v7_extra_note(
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
    """Render one pitch-faithful stereo note for the 8 new modern DAW electronic archetypes (`h1..3 >= 55%`)."""
    f0 = v6d._midi_to_hz(midi, global_cents)
    is_pad = profile in ("v7_supersaw_wide_pad", "v7_formant_choir_pad", "v7_shimmer_oct_pad")
    if profile == "v7_supersaw_wide_pad":
        n_uni, det_ct = 5, float(rng.uniform(14.0, 28.0))
        atk_s, rel_s = float(rng.uniform(0.32, 0.85)), float(rng.uniform(0.45, 0.90))
    elif profile == "v7_formant_choir_pad":
        n_uni, det_ct = 4, float(rng.uniform(10.0, 22.0))
        atk_s, rel_s = float(rng.uniform(0.28, 0.78)), float(rng.uniform(0.40, 0.85))
    elif profile == "v7_shimmer_oct_pad":
        n_uni, det_ct = 4, float(rng.uniform(12.0, 24.0))
        atk_s, rel_s = float(rng.uniform(0.35, 0.85)), float(rng.uniform(0.50, 0.95))
    elif profile == "v7_drawbar_rotary_organ":
        n_uni, det_ct = 1, 0.0
        atk_s, rel_s = float(rng.uniform(0.004, 0.018)), float(rng.uniform(0.05, 0.14))
    elif profile == "v7_fm_epiano_tine":
        n_uni, det_ct = 2, float(rng.uniform(1.5, 5.0))
        atk_s, rel_s = float(rng.uniform(0.002, 0.010)), float(rng.uniform(0.25, 0.55))
    elif profile == "v7_fm_high_bell":
        n_uni, det_ct = 2, float(rng.uniform(2.0, 6.0))
        atk_s, rel_s = float(rng.uniform(0.002, 0.008)), float(rng.uniform(0.35, 0.80))
    elif profile == "v7_acid_res_sweep_lead":
        n_uni, det_ct = 2, float(rng.uniform(4.0, 12.0))
        atk_s, rel_s = float(rng.uniform(0.004, 0.025)), float(rng.uniform(0.10, 0.25))
    else:  # v7_sub_club_bass
        n_uni, det_ct = 2, float(rng.uniform(3.0, 9.0))
        atk_s, rel_s = float(rng.uniform(0.003, 0.018)), float(rng.uniform(0.08, 0.22))

    if atk_override_s is not None:
        atk_s = float(atk_override_s)
    if rel_override_s is not None:
        rel_s = float(rel_override_s)

    n_hold = max(int(0.04 * sr), int(round(float(dur_s) * sr)))
    n_rel = max(int(0.04 * sr), int(round(rel_s * sr)))
    n_tot = n_hold + n_rel
    t = np.arange(n_tot, dtype=np.float32) / float(sr)

    atk_eff = max(0.002, min(atk_s, dur_s * 0.86))
    env_a = np.where(t < atk_eff, np.power(np.clip(t / atk_eff, 0.0, 1.0), 1.5 if is_pad else 1.0), 1.0)
    t_rel = np.maximum(0.0, t - float(dur_s))
    env_r = np.exp(-4.5 * t_rel / max(0.03, rel_s))
    env = (env_a * np.where(t <= float(dur_s), 1.0, env_r)).astype(np.float32)

    out_L = np.zeros(n_tot, dtype=np.float32)
    out_R = np.zeros(n_tot, dtype=np.float32)

    if profile == "v7_drawbar_rotary_organ":
        ph = (2.0 * math.pi * f0 * t + float(rng.uniform(0.0, 6.28))).astype(np.float32)
        # Pitch-true drawbar weights (`h1` dominant + `h2`, `h3`, `h4`) + Leslie rotary amplitude/pan swirl
        w1 = float(rng.uniform(0.80, 1.00))
        w2 = float(rng.uniform(0.25, 0.55)) if 2.0 * f0 < 0.45 * sr else 0.0
        w3 = float(rng.uniform(0.10, 0.30)) if 3.0 * f0 < 0.45 * sr else 0.0
        w4 = float(rng.uniform(0.05, 0.20)) if 4.0 * f0 < 0.45 * sr else 0.0
        wv = (w1 * np.sin(ph) + w2 * np.sin(2.0 * ph) + w3 * np.sin(3.0 * ph) + w4 * np.sin(4.0 * ph)).astype(np.float32)
        rot_hz = float(rng.uniform(0.8, 6.2))
        rot_ph = 2.0 * math.pi * rot_hz * t + float(rng.uniform(0.0, 6.28))
        out_L = wv * (0.85 + 0.15 * np.sin(rot_ph)).astype(np.float32)
        out_R = wv * (0.85 - 0.15 * np.sin(rot_ph)).astype(np.float32)
    elif profile in ("v7_fm_epiano_tine", "v7_fm_high_bell"):
        ratio = 2.0 if profile == "v7_fm_epiano_tine" else 3.0
        idx0 = float(rng.uniform(1.2, 2.2)) if profile == "v7_fm_epiano_tine" else float(rng.uniform(1.0, 1.9))
        tau_m = float(rng.uniform(0.09, 0.24)) if profile == "v7_fm_epiano_tine" else float(rng.uniform(0.18, 0.45))
        idx_env = idx0 * np.exp(-t / tau_m)
        for vi in range(n_uni):
            dc = (-0.5 + vi) * det_ct
            fi = f0 * (2.0 ** (dc / 1200.0))
            ph_c = (2.0 * math.pi * fi * t + float(rng.uniform(0.0, 6.28))).astype(np.float32)
            # Clean carrier blend ensures exact fundamental pitch
            wv = (0.52 * np.sin(ph_c) + 0.48 * np.sin(ph_c + idx_env * np.sin(ratio * ph_c))).astype(np.float32)
            if profile == "v7_fm_epiano_tine":
                # Subtle tine decay + exponential body decay
                wv = wv * np.exp(-1.2 * t / max(0.3, dur_s)).astype(np.float32)
            p_v = -0.3 + 0.6 * vi
            out_L += math.cos(0.25 * math.pi * (p_v + 1.0)) * wv
            out_R += math.sin(0.25 * math.pi * (p_v + 1.0)) * wv
    elif profile == "v7_sub_club_bass":
        for vi in range(n_uni):
            dc = (-0.5 + vi) * det_ct
            fi = f0 * (2.0 ** (dc / 1200.0))
            ph = (2.0 * math.pi * fi * t + float(rng.uniform(0.0, 6.28))).astype(np.float32)
            wv = (0.85 * np.sin(ph) + 0.45 * np.sin(2.0 * ph) + 0.22 * np.tanh(1.8 * np.sin(ph))).astype(np.float32)
            out_L += wv
            out_R += wv
    else:
        mode = "odd_hollow" if profile == "v7_formant_choir_pad" else "saw"
        for vi in range(n_uni):
            dc = (-0.5 + vi / max(1, n_uni - 1)) * det_ct if n_uni > 1 else 0.0
            fi = f0 * (2.0 ** (dc / 1200.0))
            ph = (2.0 * math.pi * fi * t + float(rng.uniform(0.0, 6.28))).astype(np.float32)
            wv = v5d._bandlimited_harm_wave(ph, f0, sr, mode, pw=0.35, rng=rng)
            if profile == "v7_shimmer_oct_pad" and 2.0 * f0 < 0.44 * sr:
                wv = wv + 0.30 * np.sin(2.0 * ph + 0.4 * np.sin(2.0 * math.pi * 1.3 * t)).astype(np.float32)
            wv = wv + 0.35 * np.sin(ph).astype(np.float32)
            p_v = (-0.70 + 1.40 * (vi / max(1, n_uni - 1))) if n_uni > 1 else 0.0
            out_L += math.cos(0.25 * math.pi * (p_v + 1.0)) * wv
            out_R += math.sin(0.25 * math.pi * (p_v + 1.0)) * wv
        fc_lo = f0 * (1.4 if is_pad else 1.8)
        fc_pk = f0 * float(rng.uniform(3.2, 6.5) if is_pad else rng.uniform(5.5, 11.0))
        fc_end = f0 * (2.0 if is_pad else 2.2)
        q = float(rng.uniform(2.0, 4.2) if profile == "v7_acid_res_sweep_lead" else rng.uniform(0.9, 2.2))
        out_L = v5d._time_varying_res_filter(out_L, fc_lo, fc_pk, fc_end, q, atk_eff, sr)
        out_R = v5d._time_varying_res_filter(out_R, fc_lo * 1.04, fc_pk * 0.96, fc_end * 1.03, q, atk_eff, sr)

    out_L = (out_L * env).astype(np.float32)
    out_R = (out_R * env).astype(np.float32)
    pk = float(max(np.max(np.abs(out_L)), np.max(np.abs(out_R)))) + 1e-7
    scale = (0.25 + 0.70 * float(vel)) / pk
    return np.stack([out_L * scale, out_R * scale], axis=-1).astype(np.float32), rel_s, atk_eff


def render_any_v7_note(
    profile: str,
    midi: int,
    dur_s: float,
    vel: float,
    sr: int,
    rng: np.random.Generator,
    global_cents: float = 0.0,
    bend_cents: float = 0.0,
    atk_override_s: Optional[float] = None,
    rel_override_s: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    if profile in V7_EXTRA_SYNTH_PROFILES:
        return _render_v7_extra_note(profile, midi, dur_s, vel, sr, rng, global_cents, atk_override_s, rel_override_s)
    return v6d.render_v6_electronic_note(profile, midi, dur_s, vel, sr, rng, global_cents=global_cents, bend_cents=bend_cents, atk_override_s=atk_override_s)


def _render_synth_stem(
    profile: str,
    notes: Sequence[Dict[str, Any]],
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
    global_cents: float = 0.0,
    rel_override_s: Optional[float] = None,
    atk_override_s: Optional[float] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    n_tot = int(round(dur_s * sr))
    stem = np.zeros((n_tot, 2), dtype=np.float32)
    gt_out: List[Dict[str, Any]] = []
    for ev in notes:
        pm = int(ev["pitch_midi"])
        on_s = float(ev["onset_s"])
        off_s = float(ev["offset_s"])
        vel = float(ev.get("vel", rng.uniform(0.55, 0.92)))
        ndur = max(0.05, off_s - on_s)
        w_n, _, atk_eff = render_any_v7_note(
            profile, pm, ndur, vel, sr, rng,
            global_cents=global_cents,
            bend_cents=float(ev.get("bend_cents", 0.0)),
            atk_override_s=ev.get("atk_override_s", atk_override_s),
            rel_override_s=rel_override_s,
        )
        i0 = int(round(on_s * sr))
        i1 = min(n_tot, i0 + w_n.shape[0])
        if i1 > i0:
            stem[i0:i1] += w_n[: i1 - i0]
        gt_out.append({
            "pitch_midi": pm,
            "onset_s": round(on_s, 4),
            "offset_s": round(min(dur_s - 0.01, off_s), 4),
            "track_id": int(ev["track_id"]),
            "pan": float(ev.get("pan", 0.0)),
            "is_slow_swell": bool(atk_eff >= 0.16 or ev.get("is_slow_swell", False)),
            "is_reattack": bool(ev.get("is_reattack", False)),
            "is_octave_pair": bool(ev.get("is_octave_pair", False)),
        })
    return stem, gt_out


def _pan_mix_stem(stem: np.ndarray, pan: float, gain_db: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(stem * stem) + 1e-12))
    if rms < 1e-6:
        return np.zeros_like(stem, dtype=np.float32)
    g = float(10.0 ** (gain_db / 20.0)) * (0.11 / rms)
    gL = math.cos((pan + 1.0) * math.pi * 0.25)
    gR = math.sin((pan + 1.0) * math.pi * 0.25)
    out = np.empty_like(stem, dtype=np.float32)
    out[:, 0] = (0.75 * stem[:, 0] + 0.25 * stem[:, 1]) * g * gL
    out[:, 1] = (0.75 * stem[:, 1] + 0.25 * stem[:, 0]) * g * gR
    return out


def _apply_mix_bus_fx(mix: np.ndarray, bpm: float, sr: int, rng: np.random.Generator, allow_fx: bool = True) -> np.ndarray:
    out = mix.astype(np.float32)
    if allow_fx and float(rng.random()) < 0.45:
        rt60 = float(rng.uniform(0.35, 1.35))
        wet_db = float(rng.uniform(-16.0, -7.5))
        out = v5d.apply_diffuse_reverb_v5(out, rt60_s=rt60, wet_db=wet_db, sr=sr, rng=rng)
    if allow_fx and float(rng.random()) < 0.22:
        beat_s = 60.0 / float(bpm)
        d_s = beat_s * float(rng.choice([0.5, 0.75]))
        out = v6d._apply_tempo_delay(out, delay_s=d_s, feedback=0.35, wet_mix=float(rng.uniform(0.12, 0.25)), sr=sr, ping_pong=True)
    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    if rms > 1e-6:
        out = out * (float(rng.uniform(0.08, 0.20)) / rms)
    pk = float(np.max(np.abs(out))) + 1e-7
    if pk > 0.92:
        out = out * (0.92 / pk)
    return out.astype(np.float32)


def _generate_sustain_glue_drill(bank: Any, seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Overlapping sustain-pedal same-pitch re-attacks (`0 ms` silent gap, tail still ringing -> `fn_sustain_glue`)."""
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(76.0, 128.0))
    beat_s = 60.0 / bpm
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    n_trks = int(rng.choice([2, 3]))
    pans = np.linspace(-0.65, 0.65, n_trks)
    rng.shuffle(pans)
    for ti in range(n_trks):
        tid = ti + 1
        pan = float(pans[ti])
        prof = str(rng.choice(["v7_fm_epiano_tine", "v7_drawbar_rotary_organ", "v7_supersaw_wide_pad", "tr6_pwm_chorus_keys", "v7_fm_high_bell"]))
        base_oct = 48 if ti == 0 else (60 if ti == 1 else 72)
        t_cur = float(rng.uniform(0.15, 0.45))
        # Repeat same pitch 3-5 times with LONG release tails overlapping right through next onset!
        pitch = base_oct + root_pc + int(rng.choice(scale))
        notes_t: List[Dict[str, Any]] = []
        rep_left = int(rng.integers(3, 6))
        prev_p = -1
        while t_cur < dur_s - 0.35:
            if rep_left <= 0:
                pitch = base_oct + root_pc + int(rng.choice(scale))
                rep_left = int(rng.integers(2, 5))
            ioi = beat_s * float(rng.choice([0.5, 0.75, 1.0]))
            ndur = max(0.12, ioi * float(rng.uniform(0.92, 0.99)))  # virtually 0 ms gap!
            notes_t.append({
                "pitch_midi": int(np.clip(pitch, MIDI_LO, MIDI_HI)),
                "onset_s": t_cur,
                "offset_s": min(dur_s - 0.08, t_cur + ndur),
                "track_id": tid,
                "pan": pan,
                "vel": float(rng.uniform(0.60, 0.95)),
                "is_reattack": bool(pitch == prev_p),
            })
            prev_p = pitch
            rep_left -= 1
            t_cur += ioi
        # Long acoustic release tail (`0.45-0.90 s`) rings RIGHT THROUGH subsequent same-pitch attack!
        stem, gt_t = _render_synth_stem(prof, notes_t, dur_s, sr, rng, rel_override_s=float(rng.uniform(0.45, 0.90)))
        mix += _pan_mix_stem(stem, pan, float(rng.uniform(-4.0, 2.0)))
        gt_all.extend(gt_t)
    mix = _apply_mix_bus_fx(mix, bpm, sr, rng, allow_fx=True)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "sustain_glue_drill", "rest_windows_s": []}


def _generate_octave_and_high_drill(seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Simultaneous & staggered octave doublings (same-pan & cross-pan) + upper register `MIDI 76..102`."""
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(82.0, 132.0))
    beat_s = 60.0 / bpm
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []

    # Track 1: Low bass/keys (`MIDI 36..56`)
    # Track 2: Octave-doubled companion (`+12`, distinct pan -> `pan_disagree_oct > 0`, 50% sync / 50% staggered!)
    # Track 3: High register bell/lead (`MIDI 76..100` -> `high_84_108` protection!)
    pans = [-0.62, 0.58, 0.05]
    rng.shuffle(pans)
    profs = [
        str(rng.choice(["v7_sub_club_bass", "v7_drawbar_rotary_organ", "tr6_sub_octave_fat_bass"])),
        str(rng.choice(["v7_fm_epiano_tine", "v7_supersaw_wide_pad", "tr6_pwm_chorus_keys", "v7_acid_res_sweep_lead"])),
        str(rng.choice(["v7_fm_high_bell", "tr6_fm_bell_ratio3", "v7_acid_res_sweep_lead"])),
    ]
    n1, n2, n3 = [], [], []
    t_cur = float(rng.uniform(0.15, 0.35))
    while t_cur < dur_s - 0.40:
        ioi = beat_s * float(rng.choice([0.5, 1.0, 1.5]))
        p_lo = int(np.clip(36 + root_pc + int(rng.choice(scale)), 28, 56))
        nd = min(dur_s - 0.10 - t_cur, ioi * float(rng.uniform(0.65, 0.95)))
        if nd >= 0.09:
            n1.append({"pitch_midi": p_lo, "onset_s": t_cur, "offset_s": t_cur + nd, "track_id": 1, "pan": pans[0], "is_octave_pair": True})
            # 60% cross-track octave +12 (distinct pan), 40% same-track octave +12 (same pan)
            stag = 0.0 if rng.random() < 0.55 else float(rng.uniform(0.06, 0.22))
            if t_cur + stag + 0.08 < dur_s - 0.08:
                if rng.random() < 0.65:
                    n2.append({"pitch_midi": p_lo + 12, "onset_s": t_cur + stag, "offset_s": min(dur_s - 0.08, t_cur + stag + nd), "track_id": 2, "pan": pans[1], "is_octave_pair": True})
                else:
                    n1.append({"pitch_midi": p_lo + 12, "onset_s": t_cur + stag, "offset_s": min(dur_s - 0.08, t_cur + stag + nd), "track_id": 1, "pan": pans[0], "is_octave_pair": True})
        if rng.random() < 0.72:
            p_hi = int(np.clip(78 + root_pc + int(rng.choice(scale)) + int(rng.choice([0, 12])), 76, 102))
            t_hi = t_cur + float(rng.uniform(0.0, 0.25))
            if t_hi + 0.10 < dur_s - 0.08:
                n3.append({"pitch_midi": p_hi, "onset_s": t_hi, "offset_s": min(dur_s - 0.08, t_hi + beat_s * float(rng.uniform(0.4, 1.0))), "track_id": 3, "pan": pans[2]})
        t_cur += ioi

    for ti, (prof, nlist, pan) in enumerate(zip(profs, (n1, n2, n3), pans)):
        if not nlist:
            continue
        stem, gt_t = _render_synth_stem(prof, nlist, dur_s, sr, rng)
        mix += _pan_mix_stem(stem, float(pan), float(rng.uniform(-4.5, 2.0)))
        gt_all.extend(gt_t)
    mix = _apply_mix_bus_fx(mix, bpm, sr, rng, allow_fx=True)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "octave_high_drill", "rest_windows_s": []}


def _generate_bloom_null_drill(seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Single sustained note with slow vibrato/rotary/filter bloom -> 1 GT note (`bloom_m8_06 -> 0`)."""
    rng = np.random.default_rng(seed)
    prof = str(rng.choice(["v7_drawbar_rotary_organ", "v7_supersaw_wide_pad", "v7_formant_choir_pad", "tr6_ultra_slow_pad_lfo"]))
    pm = int(rng.integers(40, 76))
    on_s = float(rng.uniform(0.35, 0.75))
    off_s = float(rng.uniform(3.2, 4.4))
    pan = float(rng.uniform(-0.5, 0.5))
    notes = [{"pitch_midi": pm, "onset_s": on_s, "offset_s": off_s, "track_id": 1, "pan": pan}]
    stem, gt_t = _render_synth_stem(prof, notes, dur_s, sr, rng)
    mix = _pan_mix_stem(stem, pan, 0.0)
    mix = _apply_mix_bus_fx(mix, 100.0, sr, rng, allow_fx=True)
    return mix, gt_t, {"mode": "bloom_null_drill", "rest_windows_s": [[min(dur_s - 0.1, off_s + 0.40), dur_s - 0.05]]}


def _generate_pure_electronic_v7_mix(seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Pure 2..4-track modern electronic synth + slow-pad mix (targets `pure_electronic_synth 43.9%` & `pad_chords 28.1%`)."""
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(74.0, 134.0))
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    global_cents = float(rng.uniform(-25.0, 25.0))
    n_trks = int(rng.choice([2, 3, 4], p=[0.25, 0.35, 0.40]))  # heavy 4-track for `4trkARI`!
    pans = np.linspace(-0.78, 0.78, n_trks) + rng.uniform(-0.08, 0.08, size=n_trks)
    pans = np.clip(pans, -0.88, 0.88)
    rng.shuffle(pans)

    roles_pool = ["bass", "slow_pad", "keys_comp", "lead_high"]
    chosen_roles = roles_pool[:n_trks]
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []

    for ti, role in enumerate(chosen_roles):
        tid = ti + 1
        pan = float(pans[ti])
        if role == "bass":
            prof = str(rng.choice(["v7_sub_club_bass", "tr6_analog_res_lp_bass", "tr6_sub_octave_fat_bass"]))
            ns = v6d._generate_v6_track_notes("bass", root_pc, scale, dur_s, bpm, rng)
        elif role == "slow_pad":
            prof = str(rng.choice(["v7_supersaw_wide_pad", "v7_formant_choir_pad", "v7_shimmer_oct_pad", "tr6_ultra_slow_pad_lfo"]))
            ns = v6d._generate_v6_track_notes("slow_pad", root_pc, scale, dur_s, bpm, rng)
        elif role == "keys_comp":
            prof = str(rng.choice(["v7_fm_epiano_tine", "v7_drawbar_rotary_organ", "tr6_pwm_chorus_keys", "tr6_brass_detuned_stab"]))
            ns = v6d._generate_v6_track_notes("comp", root_pc, scale, dur_s, bpm, rng)
        else:
            prof = str(rng.choice(["v7_fm_high_bell", "v7_acid_res_sweep_lead", "tr6_overdrive_lead_synth", "tr6_acid_pluck_bp"]))
            ns = v6d._generate_v6_track_notes("lead", root_pc, scale, dur_s, bpm, rng)
        for e in ns:
            e["track_id"] = tid
            e["pan"] = pan
        if not ns:
            continue
        stem, gt_t = _render_synth_stem(prof, ns, dur_s, sr, rng, global_cents=global_cents)
        gdb = float(rng.uniform(-10.0, -3.5) if role == "slow_pad" else rng.uniform(-3.5, 2.0))
        mix += _pan_mix_stem(stem, pan, gdb)
        gt_all.extend(gt_t)

    mix = _apply_mix_bus_fx(mix, bpm, sr, rng, allow_fx=True)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "pure_electronic_v7", "n_tracks": n_trks, "rest_windows_s": []}


def _generate_hybrid_real_plus_synth_mix(
    bank: Any,
    real_cat: v7r.RealCorpusCatalog,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]]:
    """Mix 1-2 REAL human stems (GuitarSet / URMP / MAESTRO) + 1-2 electronic synths or SF2 tracks in stereo."""
    if not real_cat.train_stems:
        return None
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(76.0, 128.0))
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11]
    n_real = int(rng.choice([1, 2], p=[0.45, 0.55]))
    n_syn = int(rng.choice([1, 2], p=[0.45, 0.55]))
    n_trks = min(4, n_real + n_syn)
    pans = np.linspace(-0.78, 0.78, n_trks) + rng.uniform(-0.08, 0.08, size=n_trks)
    pans = np.clip(pans, -0.88, 0.88)
    rng.shuffle(pans)

    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    used_families = set()
    tid = 0

    for _ in range(n_real):
        rec = real_cat.train_stems[int(rng.integers(0, len(real_cat.train_stems)))]
        # Prefer distinct instrument families when sampling 2 real stems
        for _try in range(4):
            if rec["family"] not in used_families:
                break
            rec = real_cat.train_stems[int(rng.integers(0, len(real_cat.train_stems)))]
        res = real_cat.sample_stem_clip(rec, rng, dur_s=dur_s, sr=sr, track_id=tid + 1)
        if res is None:
            continue
        w_s, gt_s = res
        pan = float(pans[tid])
        tid += 1
        used_families.add(rec["family"])
        mix += _pan_mix_stem(w_s.astype(np.float32), pan, float(rng.uniform(-4.0, 2.5)))
        for e in gt_s:
            e["pan"] = round(pan, 3)
            gt_all.append(e)

    if tid == 0:
        return None

    for si in range(n_trks - tid):
        t_now = tid + 1
        pan = float(pans[tid])
        tid += 1
        role = "slow_pad" if (si == 0 and rng.random() < 0.55) else str(rng.choice(["bass", "comp", "lead"]))
        if role == "slow_pad":
            prof = str(rng.choice(["v7_supersaw_wide_pad", "v7_formant_choir_pad", "v7_shimmer_oct_pad", "tr6_ultra_slow_pad_lfo"]))
        elif role == "bass":
            prof = str(rng.choice(["v7_sub_club_bass", "tr6_sub_octave_fat_bass"]))
        elif role == "comp":
            prof = str(rng.choice(["v7_fm_epiano_tine", "v7_drawbar_rotary_organ", "tr6_pwm_chorus_keys"]))
        else:
            prof = str(rng.choice(["v7_fm_high_bell", "v7_acid_res_sweep_lead"]))
        ns = v6d._generate_v6_track_notes(role, root_pc, scale, dur_s, bpm, rng)
        for e in ns:
            e["track_id"] = t_now
            e["pan"] = pan
        if not ns:
            continue
        stem, gt_t = _render_synth_stem(prof, ns, dur_s, sr, rng)
        gdb = float(rng.uniform(-9.5, -3.5) if role == "slow_pad" else rng.uniform(-4.5, 1.5))
        mix += _pan_mix_stem(stem, pan, gdb)
        gt_all.extend(gt_t)

    if len(gt_all) < 4:
        return None
    mix = _apply_mix_bus_fx(mix, bpm, sr, rng, allow_fx=True)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "hybrid_real_synth", "n_tracks": tid, "rest_windows_s": []}


def generate_v7_mix(
    bank: Any,
    real_cat: v7r.RealCorpusCatalog,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Balanced `H1 v7.1` generator: 50% full v6+GeneralUser-GS physics, 24% real human stems/ensembles, 16% rich v7 synths, 10% drills."""
    rng = np.random.default_rng(seed)
    u = float(rng.random())
    has_ens = len(real_cat.train_ensembles) > 0
    has_stems = len(real_cat.train_stems) > 0

    # 50% full v6 universal physics + GeneralUser-GS multi-sampled SF2 + dense 4-track + buried slow pads (eliminates v7.0 7x starvation!)
    if u < 0.50:
        return v6d.generate_v6_mix(
            bank, v6d.TRAIN_V6_SYNTH_PROFILES, seed=seed + 37, dur_s=dur_s, sr=sr,
            force_slow_pad=(rng.random() < 0.26),
        )

    # 10% native real human multi-instrument ensembles (`URMP` 01..37 + `MusicNet` train)
    if u < 0.60 and has_ens:
        ens = real_cat.train_ensembles[int(rng.integers(0, len(real_cat.train_ensembles)))]
        res = real_cat.sample_ensemble_clip(ens, rng, dur_s=dur_s, sr=sr)
        if res is not None:
            w, gt, m = res
            w = _apply_mix_bus_fx(w.astype(np.float32), 100.0, sr, rng, allow_fx=(ens["corpus"] == "urmp_ensemble"))
            m["rest_windows_s"] = []
            return w, gt, m

    # 14% cross-corpus real human stems (`GuitarSet` + `URMP` + `MAESTRO`) + modern synth/pad hybrids
    if u < 0.74 and has_stems:
        res_h = _generate_hybrid_real_plus_synth_mix(bank, real_cat, seed=seed + 7, dur_s=dur_s, sr=sr)
        if res_h is not None:
            return res_h

    # 16% pure rich modern electronic DAW synth + slow-pad scenes
    if u < 0.90:
        return _generate_pure_electronic_v7_mix(seed=seed + 13, dur_s=dur_s, sr=sr)

    # 10% targeted Entry 117 counterexample drills
    sub_u = float(rng.random())
    if sub_u < 0.42:
        return _generate_sustain_glue_drill(bank, seed=seed + 19, dur_s=dur_s, sr=sr)
    if sub_u < 0.84:
        return _generate_octave_and_high_drill(seed=seed + 23, dur_s=dur_s, sr=sr)
    return _generate_bloom_null_drill(seed=seed + 29, dur_s=dur_s, sr=sr)


def build_real_human_heldout_suite(real_cat: v7r.RealCorpusCatalog, sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """Deterministic `RealHuman_01..16` held-out offline benchmark strictly from `val` real human splits (`D-E117-G1`)."""
    rng = np.random.default_rng(77_202_601)
    items: List[Dict[str, Any]] = []
    cid = 1

    # Up to 8 unseen real multi-instrument chamber ensembles (`URMP 38..44` + `MusicNet test_data`)
    val_ens = list(real_cat.val_ensembles)
    if val_ens:
        for i in range(min(8, max(len(val_ens), 6))):
            ens = val_ens[i % len(val_ens)]
            res = real_cat.sample_ensemble_clip(ens, rng, dur_s=8.0, sr=sr)
            if res is None:
                continue
            w, gt, m = res
            items.append({
                "clip_id": f"RealHuman_{cid:02d}_{ens['corpus']}",
                "group": "real_ensemble",
                "wav": w.astype(np.float32),
                "gt": gt,
                "sr": sr,
                "meta": m,
            })
            cid += 1

    # Up to 8 unseen real human stem clips (`GuitarSet player 05`, `URMP 38..44` paired stems, `MAESTRO val`)
    val_stems = list(real_cat.val_stems)
    if val_stems:
        gs_val = [s for s in val_stems if s["corpus"] == "guitarset"]
        other_val = [s for s in val_stems if s["corpus"] != "guitarset"]
        # 4 unseen GuitarSet solo/duo clips + 4 unseen mixed real-stem duos
        for gi in range(min(4, len(gs_val))):
            rec = gs_val[(gi * 7) % len(gs_val)]
            res = real_cat.sample_stem_clip(rec, rng, dur_s=8.0, sr=sr, track_id=1)
            if res is None:
                continue
            w, gt = res
            items.append({
                "clip_id": f"RealHuman_{cid:02d}_guitarset",
                "group": "real_guitar",
                "wav": w.astype(np.float32),
                "gt": gt,
                "sr": sr,
                "meta": {"source": "guitarset_val", "item_id": rec["item_id"]},
            })
            cid += 1
        # 4 unseen 2-stem real human duos (e.g., GuitarSet player 05 + URMP unseen string/wind or MAESTRO val)
        for di in range(4):
            if not (gs_val and other_val):
                break
            r1 = gs_val[(di * 11 + 3) % len(gs_val)]
            r2 = other_val[(di * 5) % len(other_val)]
            s1 = real_cat.sample_stem_clip(r1, rng, dur_s=8.0, sr=sr, track_id=1)
            s2 = real_cat.sample_stem_clip(r2, rng, dur_s=8.0, sr=sr, track_id=2)
            if s1 is None or s2 is None:
                continue
            mix = _pan_mix_stem(s1[0].astype(np.float32), -0.55, 0.0) + _pan_mix_stem(s2[0].astype(np.float32), 0.55, 0.0)
            gt_all = s1[1] + s2[1]
            gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
            items.append({
                "clip_id": f"RealHuman_{cid:02d}_duo",
                "group": "real_duo",
                "wav": mix.astype(np.float32),
                "gt": gt_all,
                "sr": sr,
                "meta": {"source": "real_val_duo", "items": [r1["item_id"], r2["item_id"]]},
            })
            cid += 1
    return items


def build_vs7_selection_suite(train_bank: Any, real_cat: v7r.RealCorpusCatalog, sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """Balanced within-train-domain `VS7_01..44` selection suite (`0` `TimGM6mb`, `0` `val` real splits, `0` `G06 dev`)."""
    items: List[Dict[str, Any]] = []
    cid = 1
    # 12 full v6 universal-physics + GeneralUser-GS dense/slow-pad scenes (mirrors TimGM/Dense4Trk/SlowSwell/UnivPhys!)
    for i in range(12):
        is_sp = (i < 4)
        w, gt, m = v6d.generate_v6_mix(train_bank, v6d.TRAIN_V6_SYNTH_PROFILES, seed=705_000 + i * 13, dur_s=6.0, sr=sr, force_slow_pad=is_sp)
        items.append({"clip_id": f"VS7_{cid:02d}", "group": "slow_pad" if is_sp else "v6_univ", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    # 8 real-human train-domain ensemble/hybrid scenes
    for i in range(8):
        rng_i = np.random.default_rng(710_000 + i * 17)
        if i < 4 and real_cat.train_ensembles:
            ens = real_cat.train_ensembles[(i * 11) % len(real_cat.train_ensembles)]
            res = real_cat.sample_ensemble_clip(ens, rng_i, dur_s=6.0, sr=sr)
            if res is not None:
                w, gt, m = res
                items.append({"clip_id": f"VS7_{cid:02d}", "group": "real_train", "wav": w.astype(np.float32), "gt": gt, "sr": sr, "meta": m})
                cid += 1
                continue
        res_h = _generate_hybrid_real_plus_synth_mix(train_bank, real_cat, seed=710_000 + i * 17, dur_s=6.0, sr=sr)
        if res_h is not None:
            w, gt, m = res_h
            items.append({"clip_id": f"VS7_{cid:02d}", "group": "real_train", "wav": w, "gt": gt, "sr": sr, "meta": m})
            cid += 1
    # 4 rich pure electronic + slow pad scenes
    for i in range(4):
        w, gt, m = _generate_pure_electronic_v7_mix(seed=720_000 + i * 19, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS7_{cid:02d}", "group": "slow_pad" if i < 2 else "elec_v7", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    # 4 sustain-glue drills + 4 octave/high drills + 2 bloom-null drills
    for i in range(4):
        w, gt, m = _generate_sustain_glue_drill(train_bank, seed=730_000 + i * 23, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS7_{cid:02d}", "group": "sustain_glue", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(4):
        w, gt, m = _generate_octave_and_high_drill(seed=740_000 + i * 29, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS7_{cid:02d}", "group": "oct_high", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(2):
        w, gt, m = _generate_bloom_null_drill(seed=750_000 + i * 31, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS7_{cid:02d}", "group": "bloom_null", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    # 6 RT60 reverb-tail rest controls (`swFP == 0`) + 4 unpitched distractor nulls (`nzFP == 0`)
    for i in range(6):
        rng_r = np.random.default_rng(760_000 + i * 37)
        rt60 = float(rng_r.uniform(1.3, 2.3))
        wdb = float([-10.0, -7.0, -5.0, -4.0, -8.0, -6.0][i])
        prof = v5d.TRAIN_SYNTH_PROFILES[i % len(v5d.TRAIN_SYNTH_PROFILES)]
        w, gt, m = v5d.generate_reverb_rest_control_clip(train_bank if i % 2 == 0 else None, None if i % 2 == 0 else prof, seed=760_000 + i * 37, rt60_s=rt60, wet_db=wdb, dur_s=6.0, sr=sr)
        m["rest_windows_s"] = [[1.85, 5.95]]
        items.append({"clip_id": f"VS7_{cid:02d}", "group": "rest_ctrl", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(4):
        rng_n = np.random.default_rng(770_000 + i * 41)
        w = v6d._synth_non_note_distractors(6.0, 95.0 + i * 10.0, sr, rng_n, rms_target=0.14)
        items.append({"clip_id": f"VS7_{cid:02d}", "group": "noise_ctrl", "wav": w, "gt": [], "sr": sr, "meta": {"rest_windows_s": [[0.0, 5.95]]}})
        cid += 1
    return items


def audit_v7_extra_synth_profiles(sr: int = SR_DEFAULT) -> Dict[str, float]:
    """FFT pitch fidelity audit (`h1..3` energy fraction) on all 8 new `V7_EXTRA_SYNTH_PROFILES`."""
    res: Dict[str, float] = {}
    for pi, prof in enumerate(V7_EXTRA_SYNTH_PROFILES):
        rng = np.random.default_rng(77700 + pi)
        fracs = []
        for pm in (45, 60, 76):
            w, _, _ = _render_v7_extra_note(prof, pm, 1.0, 0.85, sr, rng)
            mono = 0.5 * (w[:sr, 0] + w[:sr, 1])
            spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
            freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
            f0 = v6d._midi_to_hz(pm)
            h_e = 0.0
            for h in (1, 2, 3):
                fh = f0 * h
                if fh < 0.45 * sr:
                    m = np.abs(freqs - fh) <= max(6.0, fh * 0.035)
                    h_e += float(np.sum(spec[m]))
            tot_e = float(np.sum(spec[freqs >= 25.0])) + 1e-12
            fracs.append(h_e / tot_e)
        res[prof] = round(float(np.mean(fracs)), 4)
        assert res[prof] >= 0.55, f"Pitch audit FAILED on {prof}: h1..3={res[prof]}"
    return res


if __name__ == "__main__":
    aud = audit_v7_extra_synth_profiles()
    print("[v7_data_lab] 8/8 NEW V7 synth profiles FFT pitch audit PASS:", aud)
