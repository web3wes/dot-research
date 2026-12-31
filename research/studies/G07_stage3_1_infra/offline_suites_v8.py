#!/usr/bin/env python3
"""Four Missing Strictly Offline Suites & Exact Scorers Mandated by Entry 126 (`D-E126-5`).

Strictly zero `G01..G06` dev or blind reads (`offline_guard_v126` installed at module top
BEFORE any study imports). Uses exclusively held-out `TimGM6mb.sf2` melodic bank-0 patches:
  1. `Offline_Undamped_CL_01_12`: True post-key-off undamped free-ringing tails (`> 300 ms`),
     synthesizing acoustic decay after fingered `note_off` to test `+60..+120 ms` late bias.
  2. `Offline_M909_QuietBass_01_08`: True `M9_09` quiet-bass failure reproducer (`-16..-21 dB`
     low bass masked under loud dense low-mid chords on tight pan).
  3. `Offline_CoPan_SingleTrk_01_12`: `6` non-center co-panned distinct-timbre `2`-track pairs
     (`pan = [-0.65, -0.65]` or `[+0.65, +0.65] -> k_gt == 2`) + `6` single-track cross-register
     two-hand piano/keys/guitar mixes (`k_gt == 1`, mirroring `M9_05`).
  4. `Offline_LongSong60s_01_04`: `4` full `60.0 s` multi-section stereo mixes with dynamic
     `K(t)` track entry/exit (Verse -> Chorus -> Bridge -> Final Chorus) for cross-chunk
     track-stitching verification (`F4` / `D-E126-3`).
  5. Exact non-GT pitch-matched `bloom_null` counter (`count_bloom_null_exact`) + paired-`t` /
     `W/T/L` / `95%` CI inference helper (`paired_stats_summary`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import offline_guard_v126 as og126

og126.install_guard_v126()

_STUDIES = _THIS_DIR.parent
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"
_V2_DIR = _STUDIES / "G06_H1_joint_scene"
for _d in (_V4_DIR, _V31_DIR, _V2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.stats import t as t_dist

import sf2_real_lab_v4 as sfl
from stereo_frontend_v31 import SR_DEFAULT
from train_h1_v31 import _greedy_match_f1


def _render_undamped_note_tail(
    bank: sfl.SF2Bank,
    prog: int,
    notes: Sequence[Tuple[int, float, float, int]],
    dur_s: float,
    sr: int,
    track_pan: float,
    detune_cents: float,
    gain_db: float,
    tail_tau_s: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Render notes with true undamped free-ringing acoustic tail after fingered `offset_s`.

    Physically models undamped harp, sustain-pedal piano, vibraphone, or resonant guitar:
    each note continues sounding past fingered `off_s` with exponential acoustic decay
    `exp(-(t - off_s) / tail_tau_s)` for `0.45..1.10 s` (clipped before next same-pitch onset),
    while GT records the exact fingered `(onset_s, offset_s)`.
    """
    n_tot = int(round(dur_s * sr))
    out = np.zeros((n_tot, 2), dtype=np.float32)
    gt_out: List[Dict[str, Any]] = []
    by_pitch: Dict[int, List[int]] = {}
    sorted_notes = sorted(notes, key=lambda x: (x[1], x[0]))
    for idx, nt in enumerate(sorted_notes):
        by_pitch.setdefault(int(nt[0]), []).append(idx)

    _, zones, atk_est = bank.presets[int(prog)]
    g_lin = float(10.0 ** (float(gain_db) / 20.0))
    ext_max = min(1.10, max(0.45, 2.8 * float(tail_tau_s)))
    for idx, (p_m, on_s, off_s, vel) in enumerate(sorted_notes):
        # Stop ringing tail cleanly before next same-pitch restrike
        next_on = dur_s - 0.04
        for j in by_pitch[int(p_m)]:
            if j > idx:
                next_on = min(next_on, float(sorted_notes[j][1]) - 0.015)
                break
        ring_end = min(next_on, float(off_s) + ext_max)
        ring_end = max(float(off_s) + 0.05, ring_end)
        i0 = int(round(float(on_s) * sr))
        if i0 < 0 or i0 >= n_tot - 64:
            continue
        hold_s = max(0.04, float(ring_end) - float(on_s))
        seg, atk_z = bank._render_zones_note(
            zones, int(p_m), hold_s, int(vel), sr, detune_cents=float(detune_cents), track_pan=float(track_pan)
        )
        if seg.shape[0] == 0:
            continue
        stem_1 = np.zeros((n_tot, 2), dtype=np.float32)
        n_copy = min(seg.shape[0], n_tot - i0)
        stem_1[i0 : i0 + n_copy] = seg[:n_copy]
        # Apply smooth exponential acoustic decay ONLY after fingered `off_s`
        s_off = max(0, min(n_tot, int(round(float(off_s) * sr))))
        s_end = max(s_off, min(n_tot, int(round(float(ring_end) * sr))))
        if s_end > s_off:
            t_post = np.arange(s_end - s_off, dtype=np.float32) / float(sr)
            env = np.exp(-t_post / max(0.12, float(tail_tau_s)))
            # Smooth 20 ms cosine fade-out at tail end to prevent clicks
            n_fade = min(len(env), int(round(0.020 * sr)))
            if n_fade > 1:
                env[-n_fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, n_fade, dtype=np.float32)))
            stem_1[s_off:s_end] *= env[:, None]
            if s_end < n_tot:
                stem_1[s_end:] = 0.0
        out += stem_1
        eff_atk = max(atk_z, atk_est)
        gt_on = min(float(off_s) - 0.04, float(on_s) + min(0.025, 0.25 * eff_atk))
        gt_out.append({
            "pitch_midi": int(p_m),
            "onset_s": round(float(max(0.0, gt_on)), 4),
            "offset_s": round(float(min(dur_s, float(off_s))), 4),
            "pan": round(float(track_pan), 4),
            "vel": int(vel),
            "undamped_tau_s": round(float(tail_tau_s), 3),
        })
    # Normalize ONCE at track level (preserving relative within-track velocity & duration amplitude!)
    rms = math.sqrt(0.5 * (float(np.mean(out[:, 0] ** 2)) + float(np.mean(out[:, 1] ** 2))) + 1e-16)
    if rms > 1e-6:
        out *= (0.14 * g_lin) / rms
    return out, gt_out


def build_offline_undamped_cl_suite(bank: sfl.SF2Bank, base_seed: int = 98501) -> List[Dict[str, Any]]:
    """`12` mixes with true post-key-off undamped free-ringing acoustic tails (`> 300 ms`)."""
    configs = [
        ("UCL_01_piano_bass_dry", "piano_keys", "bass", "dry", 0.30),
        ("UCL_02_mallet_bass_dry", "mallet_bell", "bass", "dry", 0.38),
        ("UCL_03_guitar_piano_room", "guitar", "piano_keys", "room", 0.32),
        ("UCL_04_piano_mallet_room", "piano_keys", "mallet_bell", "room", 0.40),
        ("UCL_05_guitar_bass_wet", "guitar", "bass", "wet", 0.34),
        ("UCL_06_mallet_piano_wet", "mallet_bell", "piano_keys", "wet", 0.42),
        ("UCL_07_piano_guitar_dry", "piano_keys", "guitar", "dry", 0.36),
        ("UCL_08_mallet_guitar_room", "mallet_bell", "guitar", "room", 0.44),
        ("UCL_09_piano_brass_wet", "piano_keys", "brass_wind", "wet", 0.35),
        ("UCL_10_guitar_strings_room", "guitar", "strings_choir", "room", 0.33),
        ("UCL_11_mallet_bass_wet", "mallet_bell", "bass", "wet", 0.45),
        ("UCL_12_piano_solo_pedal_room", "piano_keys", "piano_keys", "room", 0.40),
    ]
    items: List[Dict[str, Any]] = []
    sr = SR_DEFAULT
    dur_s = 6.0
    n_tot = int(round(dur_s * sr))
    scales = ((0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10), (0, 2, 3, 5, 7, 9, 10))
    for i, (cid, r_a, r_b, fx_m, tau_rel) in enumerate(configs):
        rng = np.random.default_rng(base_seed + i * 37)
        root_pc = int(rng.integers(0, 12))
        sc = scales[i % len(scales)]
        pans = [-0.62, +0.62] if (i % 2 == 0) else [+0.58, -0.58]
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        gt_all: List[Dict[str, Any]] = []
        trks: List[Dict[str, Any]] = []
        used: set[int] = set()
        for ti, role in enumerate((r_a, r_b)):
            pool = bank.role_to_progs.get(role, bank.all_clean_progs)
            cands = [p for p in pool if p not in used] or pool
            prog = int(cands[int(rng.integers(0, len(cands)))])
            used.add(prog)
            notes = sfl._sample_musical_notes_for_role(rng, role, dur_s, root_pc, sc, dur_s + 5.0, dur_s + 6.0)
            # Crisp fingered durations (0.14..0.38 s) followed by long undamped tail!
            fingered: List[Tuple[int, float, float, int]] = []
            for p_n, on_n, off_n, v_n in notes:
                nd = float(np.clip((off_n - on_n) * 0.55, 0.14, 0.36))
                if on_n + nd < dur_s - 0.55:
                    fingered.append((int(p_n), float(on_n), round(on_n + nd, 4), int(v_n)))
            gain_db = float(rng.uniform(-3.0, +2.0))
            det_c = float(rng.uniform(-4.0, 4.0))
            stem, gt_t = _render_undamped_note_tail(
                bank, prog, fingered, dur_s, sr, pans[ti], det_c, gain_db, tau_rel, rng
            )
            mix += stem
            for e in gt_t:
                e["track_id"] = int(ti + 1)
                e["prog"] = int(prog)
                e["role"] = role
                gt_all.append(e)
            trks.append({"track_id": ti + 1, "role": role, "prog": prog, "pan": pans[ti], "gain_db": round(gain_db, 2), "tail_tau_s": tau_rel})
        wav = sfl._apply_studio_fx_v4(mix, rng, sr=sr, fx_mode=fx_m)
        gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
        items.append({
            "clip_id": cid, "wav": wav, "gt": gt_all, "sr": sr, "k_gt": 2,
            "meta": {"env_tag": "C_L_undamped", "fx_mode": fx_m, "tail_tau_s": tau_rel, "tracks": trks, "n_tracks": 2},
        })
    return items


def build_offline_m909_quiet_bass_suite(bank: sfl.SF2Bank, base_seed: int = 98601) -> List[Dict[str, Any]]:
    """`8` true `M9_09` quiet-bass reproducer mixes (`-16..-21 dB` bass masked under loud low-mid chords)."""
    items: List[Dict[str, Any]] = []
    sr = SR_DEFAULT
    dur_s = 6.0
    n_tot = int(round(dur_s * sr))
    bass_progs = bank.role_to_progs["bass"]
    keys_progs = bank.role_to_progs["piano_keys"]
    organ_progs = bank.role_to_progs["organ"]
    brass_progs = bank.role_to_progs["brass_wind"]
    for i in range(8):
        rng = np.random.default_rng(base_seed + i * 41)
        root_pc = int(rng.integers(0, 12))
        prog_b = int(bass_progs[i % len(bass_progs)])
        prog_k = int(keys_progs[(i * 2) % len(keys_progs)])
        pool_o = organ_progs if i % 2 == 0 else brass_progs
        prog_o = int(pool_o[i % len(pool_o)])
        bass_gain_db = -17.0 - 1.0 * (i % 5)  # -17 to -21 dB relative!
        t_cur = 0.25
        notes_b, notes_k, notes_o = [], [], []
        chords = ((12, 15, 19, 24), (12, 16, 19, 23, 26), (12, 16, 19, 24), (12, 15, 19, 22, 26))
        while t_cur < dur_s - 0.85:
            # Low bass fundamental MIDI 31..43 (G1..G2), synchronous with loud upper-octave + fifth chords!
            r_p = 31 + (root_pc % 7) + int(rng.choice([0, 2, 4, 5]))
            nd = float(rng.uniform(0.55, 0.90))
            notes_b.append((int(r_p), round(t_cur, 4), round(t_cur + nd, 4), int(rng.integers(42, 62))))
            ch = chords[int(rng.integers(0, len(chords)))]
            for iv in ch:
                notes_k.append((int(r_p + iv), round(t_cur, 4), round(t_cur + nd * 0.92, 4), int(rng.integers(104, 122))))
            for iv in (12, 19):
                notes_o.append((int(r_p + iv), round(t_cur, 4), round(min(dur_s - 0.08, t_cur + nd), 4), int(rng.integers(96, 118))))
            t_cur += nd + 0.14

        specs = [
            (1, "bass", prog_b, notes_b, 0.0, bass_gain_db),
            (2, "piano_keys", prog_k, notes_k, -0.12, +2.5),
            (3, "organ" if i % 2 == 0 else "brass_wind", prog_o, notes_o, +0.12, +1.5),
        ]
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        gt_all: List[Dict[str, Any]] = []
        trks: List[Dict[str, Any]] = []
        for tid, role, prog, nts, pan_v, g_db in specs:
            stem, gt_t = bank.render_track(
                prog=prog, notes=nts, dur_s=dur_s, sr=sr,
                track_pan=pan_v, key_pan_slope=0.0, detune_cents=0.0,
                gain_db=g_db, trem_hz=0.0, trem_depth=0.0, rng=rng,
            )
            mix += stem
            for idx_e, e in enumerate(gt_t):
                e["track_id"] = int(tid)
                e["prog"] = int(prog)
                e["role"] = role
                e["is_quiet_bass"] = bool(tid == 1)
                if idx_e < len(nts):
                    e["vel"] = int(nts[idx_e][3])
                gt_all.append(e)
            trks.append({"track_id": tid, "role": role, "prog": prog, "pan": pan_v, "gain_db": g_db})
        fx_m = "room" if (i % 2 == 0) else "dry"
        wav = sfl._apply_studio_fx_v4(mix, rng, sr=sr, fx_mode=fx_m)
        gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
        items.append({
            "clip_id": f"M909Q_{i+1:02d}_qb_{abs(int(bass_gain_db))}dB",
            "wav": wav, "gt": gt_all, "sr": sr, "k_gt": 3,
            "meta": {"bass_gain_db": bass_gain_db, "fx_mode": fx_m, "tracks": trks, "n_tracks": 3},
        })
    return items


def build_offline_copan_singletrk_suite(bank: sfl.SF2Bank, base_seed: int = 98701) -> List[Dict[str, Any]]:
    """`12` clustering controls: `6` non-center co-panned `2`-track pairs + `6` single-track 2-hand (`M9_05`)."""
    items: List[Dict[str, Any]] = []
    sr = SR_DEFAULT
    dur_s = 6.0
    n_tot = int(round(dur_s * sr))
    scales = ((0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10))
    copan_pairs = [
        ("CP_01_bass_brass_L65", "bass", "brass_wind", -0.65, "dry"),
        ("CP_02_guitar_piano_R65", "guitar", "piano_keys", +0.65, "room"),
        ("CP_03_strings_mallet_L65", "strings_choir", "mallet_bell", -0.65, "room"),
        ("CP_04_organ_guitar_R65", "organ", "guitar", +0.65, "dry"),
        ("CP_05_bass_synth_L65", "bass", "synth_lead_pad", -0.65, "wet"),
        ("CP_06_brass_mallet_R65", "brass_wind", "mallet_bell", +0.65, "room"),
    ]
    for i, (cid, r_a, r_b, pan_shared, fx_m) in enumerate(copan_pairs):
        rng = np.random.default_rng(base_seed + i * 29)
        root_pc = int(rng.integers(0, 12))
        sc = scales[i % len(scales)]
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        gt_all: List[Dict[str, Any]] = []
        trks: List[Dict[str, Any]] = []
        for ti, role in enumerate((r_a, r_b)):
            pool = bank.role_to_progs.get(role, bank.all_clean_progs)
            prog = int(pool[int(rng.integers(0, len(pool)))])
            nts = sfl._sample_musical_notes_for_role(rng, role, dur_s, root_pc, sc, dur_s + 5.0, dur_s + 6.0)
            g_db = float(rng.uniform(-2.0, +1.5))
            stem, gt_t = bank.render_track(
                prog=prog, notes=nts, dur_s=dur_s, sr=sr,
                track_pan=pan_shared, key_pan_slope=0.0, detune_cents=0.0,
                gain_db=g_db, trem_hz=0.0, trem_depth=0.0, rng=rng,
            )
            mix += stem
            for idx_e, e in enumerate(gt_t):
                e["track_id"] = int(ti + 1)
                e["prog"] = int(prog)
                e["role"] = role
                if idx_e < len(nts):
                    e["vel"] = int(nts[idx_e][3])
                gt_all.append(e)
            trks.append({"track_id": ti + 1, "role": role, "prog": prog, "pan": pan_shared, "gain_db": round(g_db, 2)})
        wav = sfl._apply_studio_fx_v4(mix, rng, sr=sr, fx_mode=fx_m)
        gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
        items.append({
            "clip_id": cid, "wav": wav, "gt": gt_all, "sr": sr, "k_gt": 2,
            "meta": {"control_type": "copan_2trk", "shared_pan": pan_shared, "fx_mode": fx_m, "tracks": trks, "n_tracks": 2},
        })

    # 6 single-track wide-register 2-hand controls (`k_gt == 1`, mirroring `M9_05`)
    single_specs = [
        ("ST_01_2hand_piano_C", "piano_keys", 0.0, "dry"),
        ("ST_02_2hand_piano_L50", "piano_keys", -0.50, "room"),
        ("ST_03_2hand_ep_R45", "piano_keys", +0.45, "room"),
        ("ST_04_2hand_organ_C", "organ", 0.0, "wet"),
        ("ST_05_2hand_guitar_L35", "guitar", -0.35, "room"),
        ("ST_06_2hand_mallet_R40", "mallet_bell", +0.40, "dry"),
    ]
    for j, (cid, role, pan_v, fx_m) in enumerate(single_specs):
        rng = np.random.default_rng(base_seed + 500 + j * 31)
        root_pc = int(rng.integers(0, 12))
        pool = bank.role_to_progs.get(role, bank.all_clean_progs)
        prog = int(pool[j % len(pool)])
        nts: List[Tuple[int, float, float, int]] = []
        t_cur = 0.20
        while t_cur < dur_s - 0.65:
            # Left hand low bass/fifth (MIDI 36..52) + right hand melody/triad (MIDI 64..84) on ONE instrument!
            lh_r = 36 + root_pc + int(rng.choice([0, 2, 4, 5, 7]))
            nd = float(rng.uniform(0.35, 0.65))
            nts.append((int(lh_r), round(t_cur, 4), round(t_cur + nd, 4), int(rng.integers(72, 102))))
            nts.append((int(lh_r + 7), round(t_cur + 0.01, 4), round(t_cur + nd, 4), int(rng.integers(68, 96))))
            rh_p = lh_r + 24 + int(rng.choice([0, 4, 7, 11]))
            nts.append((int(rh_p), round(t_cur + 0.12, 4), round(min(dur_s - 0.08, t_cur + nd + 0.08), 4), int(rng.integers(76, 108))))
            nts.append((int(rh_p + 4), round(t_cur + 0.12, 4), round(min(dur_s - 0.08, t_cur + nd + 0.08), 4), int(rng.integers(74, 104))))
            t_cur += nd + 0.12
        kps = 0.015 if (role == "piano_keys" and abs(pan_v) < 0.1) else (0.010 if role == "piano_keys" else 0.0)
        stem, gt_t = bank.render_track(
            prog=prog, notes=nts, dur_s=dur_s, sr=sr,
            track_pan=pan_v, key_pan_slope=kps,
            detune_cents=0.0, gain_db=0.0, trem_hz=0.0, trem_depth=0.0, rng=rng,
        )
        for idx_e, e in enumerate(gt_t):
            e["track_id"] = 1
            e["prog"] = int(prog)
            e["role"] = role
            if idx_e < len(nts):
                e["vel"] = int(nts[idx_e][3])
        wav = sfl._apply_studio_fx_v4(stem, rng, sr=sr, fx_mode=fx_m)
        gt_t.sort(key=lambda e: (e["onset_s"], e["pitch_midi"]))
        items.append({
            "clip_id": cid, "wav": wav, "gt": gt_t, "sr": sr, "k_gt": 1,
            "meta": {"control_type": "single_2hand", "pan": pan_v, "fx_mode": fx_m,
                     "tracks": [{"track_id": 1, "role": role, "prog": prog, "pan": pan_v, "gain_db": 0.0}], "n_tracks": 1},
        })
    return items


def build_offline_long_song_60s_suite(bank: sfl.SF2Bank, base_seed: int = 98801) -> List[Dict[str, Any]]:
    """`4` full `60.0 s` multi-section songs with dynamic `K(t)` track entry/exit (Verse/Chorus/Bridge/Chorus)."""
    items: List[Dict[str, Any]] = []
    sr = SR_DEFAULT
    dur_s = 60.0
    n_tot = int(round(dur_s * sr))
    scales = ((0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10))
    # Section activity masks per track across 4 sections:
    # S0 [0..15s] Verse, S1 [15..30s] Chorus, S2 [30..45s] Bridge (bass drops out, pad enters!), S3 [45..60s] Final Chorus (bass re-enters!)
    sec_bounds = ((0.2, 14.8), (15.2, 29.8), (30.2, 44.8), (45.2, 59.4))
    role_plans = [
        [("bass", -0.10, (1, 1, 0, 1)), ("piano_keys", -0.55, (1, 1, 1, 1)), ("guitar", +0.55, (0, 1, 0, 1)), ("strings_choir", +0.25, (0, 0, 1, 1))],
        [("bass", +0.05, (1, 1, 0, 1)), ("guitar", -0.60, (1, 1, 1, 1)), ("brass_wind", +0.60, (0, 1, 0, 1)), ("organ", -0.25, (0, 1, 1, 1))],
        [("bass", 0.00, (1, 1, 0, 1)), ("piano_keys", +0.50, (1, 1, 1, 1)), ("mallet_bell", -0.55, (0, 1, 1, 1)), ("synth_lead_pad", +0.20, (0, 0, 1, 1))],
        [("bass", -0.08, (1, 1, 0, 1)), ("organ", -0.58, (1, 1, 1, 1)), ("guitar", +0.58, (1, 1, 0, 1)), ("brass_wind", +0.30, (0, 1, 1, 1))],
    ]
    for i, plan in enumerate(role_plans):
        rng = np.random.default_rng(base_seed + i * 53)
        root_pc = int(rng.integers(0, 12))
        sc = scales[i % len(scales)]
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        gt_all: List[Dict[str, Any]] = []
        trks: List[Dict[str, Any]] = []
        used: set[int] = set()
        for ti, (role, pan_v, sec_mask) in enumerate(plan):
            pool = bank.role_to_progs.get(role, bank.all_clean_progs)
            cands = [p for p in pool if p not in used] or pool
            prog = int(cands[int(rng.integers(0, len(cands)))])
            used.add(prog)
            all_nts: List[Tuple[int, float, float, int]] = []
            for si, act in enumerate(sec_mask):
                if not act:
                    continue
                t0_s, t1_s = sec_bounds[si]
                seg_dur = t1_s - t0_s
                seg_nts = sfl._sample_musical_notes_for_role(rng, role, seg_dur, root_pc, sc, seg_dur + 5.0, seg_dur + 6.0)
                for p_n, on_n, off_n, v_n in seg_nts:
                    on_g = round(t0_s + float(on_n), 4)
                    off_g = round(min(t1_s, t0_s + float(off_n)), 4)
                    if off_g - on_g >= 0.06:
                        all_nts.append((int(p_n), on_g, off_g, int(v_n)))
            g_db = float(rng.uniform(-2.5, +1.5))
            stem, gt_t = bank.render_track(
                prog=prog, notes=all_nts, dur_s=dur_s, sr=sr,
                track_pan=pan_v, key_pan_slope=0.0, detune_cents=float(rng.uniform(-3.0, 3.0)),
                gain_db=g_db, trem_hz=0.0, trem_depth=0.0, rng=rng,
            )
            mix += stem
            for idx_e, e in enumerate(gt_t):
                e["track_id"] = int(ti + 1)
                e["prog"] = int(prog)
                e["role"] = role
                if idx_e < len(all_nts):
                    e["vel"] = int(all_nts[idx_e][3])
                gt_all.append(e)
            trks.append({"track_id": ti + 1, "role": role, "prog": prog, "pan": pan_v, "gain_db": round(g_db, 2), "sections": list(sec_mask)})
        fx_m = "room" if (i % 2 == 0) else "dry"
        wav = sfl._apply_studio_fx_v4(mix, rng, sr=sr, fx_mode=fx_m)
        gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
        items.append({
            "clip_id": f"LS60_{i+1:02d}_4trk_dynamic",
            "wav": wav, "gt": gt_all, "sr": sr, "k_gt": len(plan),
            "meta": {"dur_s": dur_s, "fx_mode": fx_m, "tracks": trks, "n_tracks": len(plan), "reentry_track_id": 1},
        })
    return items


def count_bloom_null_exact(pred_events: Sequence[Dict[str, Any]], gt_events: Sequence[Dict[str, Any]], tol_s: float = 0.050) -> int:
    """Exact non-GT pitch-matched bloom-null FP counter (`D-E126-5(d)` — never masks a ghost via a missed GT)."""
    _, _, pairs = _greedy_match_f1(list(gt_events), list(pred_events), tol_s, False)
    matched_pred = {pi for _, pi in pairs}
    return int(len(pred_events) - len(matched_pred))


def paired_stats_summary(xs_cand: Sequence[float], xs_base: Sequence[float]) -> Dict[str, Any]:
    """Paired-`t`, `W/T/L`, median diff, and analytic `95%` CI (`D-E126-5(d)`)."""
    a = np.asarray(xs_cand, dtype=np.float64)
    b = np.asarray(xs_base, dtype=np.float64)
    assert len(a) == len(b) and len(a) >= 2
    d = a - b
    n = len(d)
    mean_d = float(np.mean(d))
    med_d = float(np.median(d))
    sd = float(np.std(d, ddof=1))
    wins = int(np.sum(d > 1e-12))
    ties = int(np.sum(np.abs(d) <= 1e-12))
    losses = int(np.sum(d < -1e-12))
    if sd < 1e-12:
        t_val, p2, ci_lo, ci_hi = 0.0, 1.0, mean_d, mean_d
    else:
        se = sd / math.sqrt(float(n))
        t_val = mean_d / se
        p2 = float(2.0 * t_dist.sf(abs(t_val), df=n - 1))
        t_crit = float(t_dist.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean_d - t_crit * se, mean_d + t_crit * se
    return {
        "n": n,
        "mean_cand": round(float(np.mean(a)), 4),
        "mean_base": round(float(np.mean(b)), 4),
        "mean_diff": round(mean_d, 4),
        "median_diff": round(med_d, 4),
        "t": round(t_val, 4),
        "p2": round(p2, 6),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "wtl": f"{wins}/{ties}/{losses}",
    }
