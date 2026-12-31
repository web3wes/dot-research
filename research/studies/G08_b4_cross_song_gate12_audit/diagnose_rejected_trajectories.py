#!/usr/bin/env python3
"""G08 Exact Decoder Rejection & Ordinary-Toro + Varispeed-Not-Fair Trajectory Audit (Read-Only)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

DOT_ROOT = Path(__file__).resolve().parents[4]
ASS_ROOT = DOT_ROOT / "agent-sound-search"
SMP_ROOT = DOT_ROOT / "soul-midi-pipeline"
S34A_DIR = DOT_ROOT / "R71-Branch-G" / "branch" / "studies" / "G07_stage3_4a_b4_step3_compat"

for _p in (ASS_ROOT, S34A_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import soundfile as sf
import torch

import audio_midi_pro as amp
import b4_step3_bridge as b4_mod
import hybrid_b4_step3_bridge as hbr
import hybrid_b4_step3_worker as wkr
from h1_v6_model import DECODE_PARAMS_V6, HOP_S, MIDI_LO, compute_body_measured_snr_db

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def nn(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def trace_key_rejection(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    ki: int,
    f0: int,
    f1: int,
) -> Dict[str, Any]:
    """Trace EXACTLY why `_decode_v6_guarded_soft_k1` rejected every local peak of `ki` in `[f0, f1]`."""
    cfg = dict(wkr.GUARDED_SOFT_DECODE_CFG)
    T = int(p_fr.shape[0])
    fr_k = p_fr[:, ki]
    on_k = p_on[:, ki]

    fr_sl = fr_k[f0:f1]
    on_sl = on_k[f0:f1]
    if len(fr_sl) == 0:
        return {"empty": True}

    pk_fr_t = f0 + int(np.argmax(fr_sl))
    pk_on_t = f0 + int(np.argmax(on_sl))

    # Find continuous span around pk_fr_t where fr_k >= 0.26
    s_l = pk_fr_t
    while s_l > 0 and float(fr_k[s_l - 1]) >= 0.26:
        s_l -= 1
    s_r = pk_fr_t
    while s_r + 1 < T and float(fr_k[s_r + 1]) >= 0.26:
        s_r += 1

    # Also find crossing of sw_fr_start=0.34
    s34 = pk_fr_t
    while s34 > 0 and float(fr_k[s34 - 1]) >= 0.34:
        s34 -= 1

    # Compute exact metrics checked by 3A (around pk_on_t) and 3B (around s34)
    # REDUCTION_OK: axis=140ms_pre_window_diagnostic | risk=masks_micro_dip | preserved=p90_and_min_also_reported
    pre_3a_w = fr_k[max(0, pk_on_t - 14) : max(0, pk_on_t - 1)]
    pre_3a_m = float(np.mean(pre_3a_w)) if len(pre_3a_w) else 0.0
    body_3a_sl = fr_k[pk_on_t : min(T, pk_on_t + 26)]
    # REDUCTION_OK: axis=160ms_body_window_diagnostic | risk=masks_decay | preserved=max_and_hold_count_also_reported
    body_3a_m = float(np.mean(fr_k[pk_on_t : min(T, pk_on_t + 16)]))
    n_hold_3a = int(np.sum(body_3a_sl >= cfg["soft_fr_hold"]))
    snr_3a = float(compute_body_measured_snr_db(s0_med, s0_long, ki, pk_on_t, min(T, pk_on_t + 20)))

    # 3B metrics around s34
    pre_3b_s = fr_k[max(0, s34 - 12) : s34]
    pre_3b_l = fr_k[max(0, s34 - 28) : s34]
    # REDUCTION_OK: axis=120ms_pre_window_diagnostic | risk=masks_spike | preserved=p90_and_min_also_reported
    pre_3b_m = float(np.mean(pre_3b_s)) if len(pre_3b_s) else 0.0
    pre_3b_p90 = float(np.percentile(pre_3b_l, 90)) if len(pre_3b_l) else 0.0
    # REDUCTION_OK: axis=180ms_body_window_diagnostic | risk=masks_decay | preserved=span_len_and_max_also_reported
    body_3b_m = float(np.mean(fr_k[s34 : min(s_r + 1, s34 + 18)]))
    snr_3b = float(compute_body_measured_snr_db(s0_med, s0_long, ki, s34, max(s34 + 2, s_r)))

    # Acoustic slope of s0_med across the active span [s_l..s_r] (dB per second, non-decaying vs reverb tail!)
    span_s0 = s0_med[s_l : min(T, s_r + 1), ki]
    if len(span_s0) >= 6:
        half = len(span_s0) // 2
        # Compare 75th pct of 2nd half vs 1st half (positive/flat = sustained; strongly negative = decaying reverb!)
        e_early = 10.0 * math.log10(max(float(np.percentile(span_s0[:half], 75)), 1e-12))
        e_late = 10.0 * math.log10(max(float(np.percentile(span_s0[half:], 75)), 1e-12))
        slope_db = round(e_late - e_early, 1)
    else:
        slope_db = 0.0

    # List exact reasons 3A and 3B failed
    fail_3a = []
    if float(on_k[pk_on_t]) < cfg["soft_on_thr"]:
        fail_3a.append(f"on={float(on_k[pk_on_t]):.2f}<{cfg['soft_on_thr']}")
    if pre_3a_m >= cfg["soft_pre_max"]:
        fail_3a.append(f"pre_m={pre_3a_m:.2f}>={cfg['soft_pre_max']}")
    if float(np.max(body_3a_sl)) < cfg["soft_fr_peak"]:
        fail_3a.append(f"fr_pk={float(np.max(body_3a_sl)):.2f}<{cfg['soft_fr_peak']}")
    if n_hold_3a < cfg["soft_min_frames"]:
        fail_3a.append(f"n_hold={n_hold_3a}<{cfg['soft_min_frames']}")
    if (body_3a_m - pre_3a_m) < cfg["soft_rise_margin"]:
        fail_3a.append(f"rise={body_3a_m-pre_3a_m:.2f}<{cfg['soft_rise_margin']}")
    if snr_3a < cfg["soft_snr_min_db"]:
        fail_3a.append(f"snr={snr_3a:.1f}<{cfg['soft_snr_min_db']}")

    fail_3b = []
    if float(fr_k[pk_fr_t]) < cfg["sw_fr_peak"]:
        fail_3b.append(f"fr_pk={float(fr_k[pk_fr_t]):.2f}<{cfg['sw_fr_peak']}")
    if (s_r - s34) < cfg["sw_min_frames"]:
        fail_3b.append(f"len={s_r-s34}<{cfg['sw_min_frames']}")
    if pre_3b_m > cfg["sw_pre_max"]:
        fail_3b.append(f"pre_m={pre_3b_m:.2f}>{cfg['sw_pre_max']}")
    if pre_3b_p90 > cfg["sw_pre_max"] + 0.14:
        fail_3b.append(f"pre_p90={pre_3b_p90:.2f}>{cfg['sw_pre_max']+0.14:.2f}")
    if (body_3b_m - pre_3b_m) < cfg["sw_rise_margin"]:
        fail_3b.append(f"rise={body_3b_m-pre_3b_m:.2f}<{cfg['sw_rise_margin']}")
    if snr_3b < cfg["sw_snr_min_db"]:
        fail_3b.append(f"snr={snr_3b:.1f}<{cfg['sw_snr_min_db']}")

    return {
        "pk_fr": round(float(fr_k[pk_fr_t]), 3),
        "pk_fr_t_rel": round(pk_fr_t * HOP_S, 2),
        "span_26_s": [round(s_l * HOP_S, 2), round(s_r * HOP_S, 2)],
        "span_26_frames": int(s_r - s_l + 1),
        "pk_on": round(float(on_k[pk_on_t]), 3),
        "pk_on_t_rel": round(pk_on_t * HOP_S, 2),
        "s0_slope_late_minus_early_db": slope_db,
        "fail_3a": fail_3a,
        "fail_3b": fail_3b,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridge = b4_mod.HybridB4Step3Bridge(device=device)
    swapper = wkr._B4CheckpointSwapper(bridge)
    swapper.select("b4_sepfree_6b")

    cases = [
        # (label, wav, pre_tune_ct, clip_lo, clip_hi, focus_lo, focus_hi, focus_midis)
        (
            "GIRL_warm_pad_57_62s",
            SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/10_other_warm_pad.wav",
            0.0, 52.0, 68.0, 57.0, 62.0, [61, 63, 64, 66, 68, 69],
        ),
        (
            "GIRL_warm_pad_127_133s",
            SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/10_other_warm_pad.wav",
            0.0, 122.0, 136.0, 127.5, 132.5, [61, 63, 64, 66, 68],
        ),
        (
            "ORD_TORO_piano_64_80s",
            SMP_ROOT / "handoff_ordinary_toro_v6/stems_wet/06_piano_acoustic_keys.wav",
            0.0, 62.0, 82.0, 64.0, 80.0, list(range(48, 76)),
        ),
        (
            "ORD_TORO_mallet_plucks_16_32s",
            SMP_ROOT / "handoff_ordinary_toro_v6/stems_wet/07_other_mallet_plucks.wav",
            0.0, 14.0, 34.0, 16.0, 32.0, list(range(48, 84)),
        ),
        (
            "ORD_TORO_synth_pad_16_32s",
            SMP_ROOT / "handoff_ordinary_toro_v6/stems_wet/08_other_synth_pad.wav",
            0.0, 14.0, 34.0, 16.0, 32.0, list(range(48, 84)),
        ),
        (
            "NOT_FAIR_synth_pad_0_16s_A440_CENTERED",
            SMP_ROOT / "handoff_not_fair_real_v6/stems_wet/08_other_synth_pad.wav",
            +42.0, 0.0, 18.0, 1.0, 15.0, list(range(48, 84)),
        ),
        (
            "NOT_FAIR_rhodes_16_32s_A440_CENTERED",
            SMP_ROOT / "handoff_not_fair_real_v6/stems_wet/07_piano_rhodes_ep.wav",
            +42.0, 14.0, 34.0, 16.0, 32.0, list(range(48, 84)),
        ),
    ]

    for label, wav_p, pt_ct, c0, c1, f0_s, f1_s, f_midis in cases:
        if not wav_p.is_file():
            print(f"[MISSING] {label}: {wav_p}")
            continue
        x_full, sr = sf.read(str(wav_p), dtype="float32", always_2d=True)
        if x_full.shape[1] == 1:
            x_full = np.repeat(x_full, 2, axis=1)
        seg_raw = x_full[max(0, int(round(c0 * sr))) : min(len(x_full), int(round(c1 * sr)))]
        seg, r_tune = hbr.varispeed_center_audio_to_a440(seg_raw, pt_ct, sr=sr)
        # REDUCTION_OK: axis=clip_rms_telemetry | risk=hides_dynamics | preserved=per_key_trajectories_printed_below
        rms_db = 10.0 * math.log10(0.5 * float(np.mean(seg[:, 0].astype(np.float64) ** 2 + seg[:, 1].astype(np.float64) ** 2)) + 1e-18)

        raw = wkr._run_b4_raw_prob_pass(bridge, seg, sr=sr, chunk_s=12.0, long_chunk_s=6.0)
        p_on, p_off, p_fr = raw["p_on"], raw["p_off"], raw["p_fr"]
        s0_med, s0_long = raw["s0_med"], raw["s0_long"]
        evs_soft = wkr._decode_v6_guarded_soft_k1(p_on, p_off, p_fr, s0_med, s0_long, float(raw["dur_s"]))

        t_lo = (f0_s - c0) * r_tune
        t_hi = (f1_s - c0) * r_tune
        ff0 = max(0, int(round(t_lo / HOP_S)))
        ff1 = min(p_fr.shape[0], int(round(t_hi / HOP_S)))

        dec_in_win = {}
        for e in evs_soft:
            if float(e["offset_s"]) > t_lo and float(e["onset_s"]) < t_hi:
                pm = int(e["pitch_midi"])
                dec_in_win[pm] = dec_in_win.get(pm, 0) + 1

        # Also check hygiene delta
        daw_soft = [{"pitch": int(e["pitch_midi"]), "start": float(e["onset_s"]), "end": float(e["offset_s"]), "vel": 96} for e in evs_soft if (float(e["offset_s"]) - float(e["onset_s"])) >= 0.035]
        daw_hyg, hyg_st = amp.prune_acoustic_midi_ghosts(daw_soft, seg, sr=int(sr), is_bass=False, pre_tune_cents=0.0)
        hyg_in_win = {}
        for e in daw_hyg:
            if float(e["end"]) > t_lo and float(e["start"]) < t_hi:
                pm = int(e["pitch"])
                hyg_in_win[pm] = hyg_in_win.get(pm, 0) + 1

        print(f"\n=== {label} (tune={pt_ct:+.0f}ct, RMS={rms_db:+.1f}dB, soft_n={sum(dec_in_win.values())}, hyg_n={sum(hyg_in_win.values())}) ===", flush=True)
        # Print any key with p_fr >= 0.35 or p_on >= 0.32 that had 0 decoded notes (DROPPED BY DECODER!)
        # OR had decoded notes pruned by hygiene (DROPPED BY HYGIENE!)
        dropped_dec = []
        dropped_hyg = []
        for pm in f_midis:
            ki = pm - MIDI_LO
            if ki < 0 or ki >= p_fr.shape[1]:
                continue
            max_fr = float(np.max(p_fr[ff0:ff1, ki])) if ff1 > ff0 else 0.0
            max_on = float(np.max(p_on[ff0:ff1, ki])) if ff1 > ff0 else 0.0
            if dec_in_win.get(pm, 0) == 0 and (max_fr >= 0.38 or max_on >= 0.32):
                tr = trace_key_rejection(p_on, p_off, p_fr, s0_med, s0_long, ki, ff0, ff1)
                dropped_dec.append((pm, tr))
            elif dec_in_win.get(pm, 0) > hyg_in_win.get(pm, 0):
                dropped_hyg.append((pm, dec_in_win.get(pm, 0), hyg_in_win.get(pm, 0), round(max_fr, 2), round(max_on, 2)))

        if dropped_dec:
            print(f"  [DROPPED BY DECODER ({len(dropped_dec)} keys with p_fr>=0.38 or p_on>=0.32)]:", flush=True)
            for pm, tr in dropped_dec[:12]:
                print(
                    f"    {nn(pm):4s} | fr={tr['pk_fr']:.2f}@{tr['pk_fr_t_rel']}s (span={tr['span_26_frames']}f {tr['span_26_s']}, dE={tr['s0_slope_late_minus_early_db']:+.1f}dB) "
                    f"on={tr['pk_on']:.2f}@{tr['pk_on_t_rel']}s | 3A_fail={tr['fail_3a']} | 3B_fail={tr['fail_3b']}",
                    flush=True,
                )
        else:
            print("  [DROPPED BY DECODER]: none", flush=True)
        if dropped_hyg:
            print(f"  [KILLED BY HYGIENE]: {[(nn(pm), f'{a}->{b}', f'fr={fr}', f'on={on}') for pm, a, b, fr, on in dropped_hyg]}", flush=True)
        print(f"  [HYG STATS]: { {k: hyg_st.get(k) for k in ('n_in','n_out','pruned_silent_rest','pruned_zero_energy','pruned_chord_ghost','pruned_h1_ghosts','trimmed_h1_tails')} }", flush=True)

    print(f"\nDONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
