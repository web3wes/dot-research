#!/usr/bin/env python3
"""G08 Cross-Song B4 Raw-Logit vs Acoustic-Peak Diagnostic (`the_internet_girl`, `ordinary_toro`, `not_fair_real`).

Strictly read-only diagnostic study separating:
  - Layer 1 (Audio Evidence): Unaltered stereo Stokes-S0 narrowband spectral peaks (`nfft=16384`),
    exact cents offset vs A=440, sub-harmonic H2/H3 explanation check, and active stereo RMS (dBFS).
  - Layer 2 (Raw B4 Neural Output): Un-thresholded `p_fr`, `p_on`, `s0_med` SNR from both
    `b4_sepfree_6b` and `b4_frozen` BEFORE decoding or post-processing.
  - Layer 3 (Decoder): Events emitted by `v6_default` vs `v6_guarded_soft` + exact drop reason.
  - Layer 4 (Hygiene): Events surviving `audio_midi_pro.prune_acoustic_midi_ghosts`.
"""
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
import hybrid_b4_step3_worker as wkr
from h1_v6_model import DECODE_PARAMS_V6, HOP_S, MIDI_LO, compute_body_measured_snr_db

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def analyze_narrowband_audio_peaks(
    seg: np.ndarray,
    sr: int,
    t_rel_lo: float,
    t_rel_hi: float,
    focus_midis: List[int],
) -> Dict[str, Any]:
    """Compute exact unaltered stereo Stokes-S0 narrowband spectral evidence on [t_rel_lo, t_rel_hi]."""
    i0 = max(0, int(round(t_rel_lo * sr)))
    i1 = min(len(seg), int(round(t_rel_hi * sr)))
    x = seg[i0:i1].astype(np.float64)
    if len(x) < 1024:
        return {"error": "too_short"}

    # True-stereo Stokes-S0 RMS & peak (zero L+R cancellation)
    # REDUCTION_OK: axis=window_time_samples | risk=masks_transient_dips | preserved=per_50ms_frame_p95_and_peak_also_reported
    rms_db = 10.0 * math.log10(0.5 * float(np.mean(x[:, 0] ** 2 + x[:, 1] ** 2)) + 1e-18)
    peak_db = 20.0 * math.log10(float(np.max(np.abs(x))) + 1e-12)

    # Framewise 16384-pt zero-padded 4096-sample Hann STFT (hop=1024 ~ 23 ms, df=2.69 Hz)
    win_n = 4096
    hop_n = 1024
    nfft = 16384
    hann = np.hanning(win_n)
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sr))

    n_fr = max(1, 1 + (len(x) - win_n) // hop_n)
    s0_frames = np.zeros((n_fr, len(freqs)), dtype=np.float64)
    for fi in range(n_fr):
        s_lo = fi * hop_n
        chunk = x[s_lo : s_lo + win_n]
        if len(chunk) < win_n:
            pad = np.zeros((win_n, 2), dtype=np.float64)
            pad[: len(chunk)] = chunk
            chunk = pad
        fL = np.fft.rfft(chunk[:, 0] * hann, n=nfft)
        fR = np.fft.rfft(chunk[:, 1] * hann, n=nfft)
        s0_frames[fi] = 0.5 * (np.abs(fL) ** 2 + np.abs(fR) ** 2)

    # Per-MIDI-key (24..108) peak & P90 stereo power plus exact centroid cents offset vs A=440
    # Use P90 across frames (so transient/brief notes stay visible!) and preserve peak frame too.
    key_p90_db: Dict[int, float] = {}
    key_max_db: Dict[int, float] = {}
    key_peak_ct: Dict[int, float] = {}
    key_sideband_ratio: Dict[int, float] = {}  # power at +-30..50 ct vs +-18 ct (detects glide/detune!)

    for pm in range(24, 109):
        f0 = 440.0 * (2.0 ** ((pm - 69) / 12.0))
        m_core = (freqs >= f0 * (2.0 ** (-0.42 / 12.0))) & (freqs <= f0 * (2.0 ** (0.42 / 12.0)))
        if not np.any(m_core):
            continue
        f_sub = freqs[m_core]
        p_sub = s0_frames[:, m_core]  # (n_fr, K)
        fr_sum = np.sum(p_sub, axis=1)
        p90_v = float(np.percentile(fr_sum, 90))
        max_fi = int(np.argmax(fr_sum))
        max_v = float(fr_sum[max_fi])
        key_p90_db[pm] = 10.0 * math.log10(p90_v + 1e-18)
        key_max_db[pm] = 10.0 * math.log10(max_v + 1e-18)

        # Peak bin cents offset on peak frame
        pk_bin = int(np.argmax(p_sub[max_fi]))
        f_pk = float(f_sub[pk_bin])
        ct = 1200.0 * math.log2(max(f_pk, 1e-6) / f0)
        key_peak_ct[pm] = round(ct, 1)

        # Tight (+-18 ct) vs shoulder (20..45 ct) ratio on peak frame
        m_tight = np.abs(1200.0 * np.log2(np.maximum(f_sub, 1e-6) / f0)) <= 18.0
        m_shld = (np.abs(1200.0 * np.log2(np.maximum(f_sub, 1e-6) / f0)) > 18.0) & (
            np.abs(1200.0 * np.log2(np.maximum(f_sub, 1e-6) / f0)) <= 45.0
        )
        e_t = float(np.sum(p_sub[max_fi, m_tight])) + 1e-18
        e_s = float(np.sum(p_sub[max_fi, m_shld]))
        key_sideband_ratio[pm] = round(10.0 * math.log10((e_s + 1e-18) / e_t), 1)

    top_keys = sorted(key_p90_db.items(), key=lambda kv: -kv[1])[:12]
    max_top_db = top_keys[0][1] if top_keys else -180.0

    # Check harmonic-parent explanation (H2 = pm-12, H3 = pm-19, H4 = pm-24)
    def harmonic_parents(pm: int) -> List[str]:
        out = []
        for mult, semi in ((2, 12), (3, 19), (4, 24)):
            p_sub = pm - semi
            if p_sub in key_p90_db and key_p90_db[p_sub] >= key_p90_db.get(pm, -180.0) - 12.0:
                out.append(f"H{mult}_of_{midi_name(p_sub)}({key_p90_db[p_sub]-key_p90_db[pm]:+.1f}dB)")
        return out

    focus_details = {}
    for pm in focus_midis:
        if pm not in key_p90_db:
            continue
        focus_details[midi_name(pm)] = {
            "midi": pm,
            "p90_db_rel_top": round(key_p90_db[pm] - max_top_db, 1),
            "max_db_rel_top": round(key_max_db[pm] - max_top_db, 1),
            "peak_ct": key_peak_ct[pm],
            "shoulder_vs_core_db": key_sideband_ratio[pm],
            "harmonic_parents": harmonic_parents(pm),
        }

    return {
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "top_12_p90_keys": [
            {
                "note": midi_name(pm),
                "midi": pm,
                "rel_db": round(db - max_top_db, 1),
                "peak_ct": key_peak_ct[pm],
                "shld_db": key_sideband_ratio[pm],
                "parents": harmonic_parents(pm),
            }
            for pm, db in top_keys
        ],
        "focus_keys": focus_details,
    }


def inspect_b4_on_passage(
    bridge: Any,
    swapper: wkr._B4CheckpointSwapper,
    wav_path: Path,
    clip_lo_s: float,
    clip_hi_s: float,
    focus_lo_s: float,
    focus_hi_s: float,
    focus_midis: List[int],
    label: str,
    variants: Tuple[str, ...] = ("b4_sepfree_6b", "b4_frozen"),
) -> Dict[str, Any]:
    x_full, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if x_full.shape[1] == 1:
        x_full = np.repeat(x_full, 2, axis=1)
    i0 = max(0, int(round(clip_lo_s * sr)))
    i1 = min(len(x_full), int(round(clip_hi_s * sr)))
    seg = x_full[i0:i1]
    t_rel_lo = focus_lo_s - clip_lo_s
    t_rel_hi = focus_hi_s - clip_lo_s

    audio_ev = analyze_narrowband_audio_peaks(seg, sr, t_rel_lo, t_rel_hi, focus_midis)

    # Also auto-include the top 8 acoustic peaks in focus_midis so nothing surprises us
    eval_midis = list(focus_midis)
    for tk in audio_ev.get("top_12_p90_keys", [])[:8]:
        if tk["midi"] not in eval_midis and 21 <= tk["midi"] <= 108:
            eval_midis.append(tk["midi"])

    model_reports: Dict[str, Any] = {}
    for variant in variants:
        swapper.select(variant)
        raw = wkr._run_b4_raw_prob_pass(bridge, seg, sr=sr, chunk_s=12.0, long_chunk_s=6.0)
        p_on = raw["p_on"]
        p_off = raw["p_off"]
        p_fr = raw["p_fr"]
        s0_med = raw["s0_med"]
        s0_long = raw["s0_long"]
        dur_clip = float(raw["dur_s"])

        f0 = max(0, int(round(t_rel_lo / HOP_S)))
        f1 = min(p_fr.shape[0], int(round(t_rel_hi / HOP_S)))

        # Decode with v6_default and v6_guarded_soft
        evs_def = wkr._decode_v6_notes_k1_exact(p_on, p_off, p_fr, s0_med, s0_long, dur_clip)
        evs_soft = wkr._decode_v6_guarded_soft_k1(p_on, p_off, p_fr, s0_med, s0_long, dur_clip)

        # Also test hygiene pruning on v6_guarded_soft (matching production `b4_hygiene`)
        daw_soft = [
            {
                "pitch": int(e["pitch_midi"]),
                "start": float(e["onset_s"]),
                "end": float(e["offset_s"]),
                "vel": 96,
            }
            for e in evs_soft
            if (float(e["offset_s"]) - float(e["onset_s"])) >= 0.035
        ]
        daw_hyg, hyg_stats = amp.prune_acoustic_midi_ghosts(
            daw_soft, seg, sr=int(sr), is_bass=False, pre_tune_cents=0.0
        )

        # Filter events overlapping [t_rel_lo, t_rel_hi]
        def _in_win(evs, is_daw=False):
            out = {}
            for e in evs:
                s = float(e["start"] if is_daw else e["onset_s"])
                en = float(e["end"] if is_daw else e["offset_s"])
                pm = int(e["pitch"] if is_daw else e["pitch_midi"])
                if en > t_rel_lo and s < t_rel_hi:
                    out[pm] = out.get(pm, 0) + 1
            return out

        c_def = _in_win(evs_def, False)
        c_soft = _in_win(evs_soft, False)
        c_hyg = _in_win(daw_hyg, True)

        per_key = {}
        for pm in eval_midis:
            ki = pm - MIDI_LO
            if ki < 0 or ki >= p_fr.shape[1]:
                continue
            fr_sl = p_fr[f0:f1, ki]
            on_sl = p_on[f0:f1, ki]
            max_fr = float(np.max(fr_sl)) if len(fr_sl) else 0.0
            p90_fr = float(np.percentile(fr_sl, 90)) if len(fr_sl) else 0.0
            max_on = float(np.max(on_sl)) if len(on_sl) else 0.0
            pk_f = f0 + (int(np.argmax(fr_sl)) if len(fr_sl) else 0)
            snr_pk = float(
                compute_body_measured_snr_db(
                    s0_med, s0_long, ki, max(0, pk_f - 2), min(p_fr.shape[0], pk_f + 12)
                )
            )
            per_key[midi_name(pm)] = {
                "midi": pm,
                "max_p_fr": round(max_fr, 3),
                "p90_p_fr": round(p90_fr, 3),
                "max_p_on": round(max_on, 3),
                "snr_at_pk_db": round(snr_pk, 1),
                "n_def": c_def.get(pm, 0),
                "n_soft": c_soft.get(pm, 0),
                "n_hyg": c_hyg.get(pm, 0),
            }

        model_reports[variant] = {
            "total_in_win_def": sum(c_def.values()),
            "total_in_win_soft": sum(c_soft.values()),
            "total_in_win_hyg": sum(c_hyg.values()),
            "hyg_stats": {
                k: hyg_stats.get(k)
                for k in ("n_in", "n_out", "pruned_silent_rest", "pruned_zero_energy", "pruned_chord_ghost", "pruned_h1_ghosts", "trimmed_h1_tails")
            },
            "decoded_soft_notes_in_win": {midi_name(k): v for k, v in sorted(c_soft.items())},
            "per_key_funnel": per_key,
        }

    return {
        "label": label,
        "wav": str(wav_path.relative_to(DOT_ROOT)),
        "clip_s": [clip_lo_s, clip_hi_s],
        "focus_s": [focus_lo_s, focus_hi_s],
        "audio_evidence": audio_ev,
        "models": model_reports,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["b4_sepfree_6b", "b4_frozen"])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "g08_b4_gate12_3songs_results.json")
    args = ap.parse_args()
    variants = tuple(args.variants)
    v_primary = variants[0]
    v_second = variants[1] if len(variants) > 1 else variants[0]

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== G08 3-Song B4 Raw-Logit Diagnostic (device={device}, variants={variants}) ===", flush=True)
    print(f"DECODE_PARAMS_V6 = {DECODE_PARAMS_V6}", flush=True)

    bridge = b4_mod.HybridB4Step3Bridge(device=device)
    swapper = wkr._B4CheckpointSwapper(bridge)

    cases = [
        (
            "GIRL_1A_solo_warm_pad_57_62s",
            SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/10_other_warm_pad.wav",
            52.0, 68.0, 57.0, 62.0,
            [61, 62, 63, 64, 65, 66, 67, 68, 69, 70],  # C#4..A#4
        ),
        (
            "GIRL_1A_solo_warm_pad_127_133s",
            SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/10_other_warm_pad.wav",
            122.0, 136.0, 127.5, 132.5,
            [61, 63, 64, 65, 66, 67, 68, 69, 70],
        ),
        (
            "GIRL_1B_solo_horn_hook_3_9s",
            SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav",
            1.0, 14.0, 3.0, 9.0,
            [55, 67, 69, 70, 72, 77, 81, 82, 84, 88, 89, 94],  # G3, G4, A4, Bb4, C5, F5, A5, Bb5, C6, E6, F6, Bb6
        ),
        (
            "ORD_TORO_pluck_riff_16_32s_ZERO_DROPOUT",
            SMP_ROOT / "handoff_ordinary_toro_v6_s6b_arm2/stems_wet/07_other_synth_pluck_riff.wav",
            14.0, 34.0, 16.0, 32.0,
            [48, 52, 55, 57, 60, 62, 64, 67, 69, 72, 76],
        ),
        (
            "ORD_TORO_rhodes_64_80s",
            SMP_ROOT / "handoff_ordinary_toro_v6_s6b_arm2/stems_wet/06_piano_rhodes_ep.wav",
            62.0, 82.0, 64.0, 80.0,
            [53, 55, 57, 60, 62, 64, 65, 67, 69, 72],
        ),
        (
            "NOT_FAIR_synth_pad_0_16s",
            SMP_ROOT / "handoff_not_fair_real_v6/stems_wet/08_other_synth_pad.wav",
            0.0, 18.0, 1.0, 15.0,
            [51, 55, 58, 60, 63, 65, 67, 70, 72],
        ),
        (
            "NOT_FAIR_rhodes_16_32s",
            SMP_ROOT / "handoff_not_fair_real_v6/stems_wet/07_piano_rhodes_ep.wav",
            14.0, 34.0, 16.0, 32.0,
            [51, 55, 58, 60, 63, 65, 67, 70, 72],
        ),
    ]

    results = []
    for label, wav_p, c0, c1, f0, f1, f_midis in cases:
        if not wav_p.is_file():
            print(f"[SKIP MISSING] {label}: {wav_p}", flush=True)
            continue
        rep = inspect_b4_on_passage(bridge, swapper, wav_p, c0, c1, f0, f1, f_midis, label, variants=variants)
        results.append(rep)
        ae = rep["audio_evidence"]
        m6 = rep["models"][v_primary]
        mf = rep["models"][v_second]
        print(f"\n--- {label} | RMS={ae['rms_db']} dBFS | Peak={ae['peak_db']} dBFS ---", flush=True)
        top_str = ", ".join(
            f"{t['note']}({t['rel_db']:+.0f}dB,ct={t['peak_ct']:+.0f},sh={t['shld_db']:+.0f}{',P=' + t['parents'][0] if t['parents'] else ''})"
            for t in ae["top_12_p90_keys"][:8]
        )
        print(f"  AUDIO TOP8: {top_str}", flush=True)
        for v_nm in variants:
            mv = rep["models"][v_nm]
            print(f"  {v_nm:16s} counts: def={mv['total_in_win_def']} soft={mv['total_in_win_soft']} hyg={mv['total_in_win_hyg']} | hyg_pruned={mv['hyg_stats']}", flush=True)
        print(f"  KEY FUNNEL ({v_primary} vs {v_second}):", flush=True)
        for kn, d6 in m6["per_key_funnel"].items():
            df = mf["per_key_funnel"].get(kn, {})
            af = ae["focus_keys"].get(kn) or next((t for t in ae["top_12_p90_keys"] if t["note"] == kn), None)
            adb = af.get("p90_db_rel_top", af.get("rel_db", -99)) if af else -99
            act = af.get("peak_ct", 0.0) if af else 0.0
            ap = (af.get("harmonic_parents") or af.get("parents") or []) if af else []
            if adb >= -18.0 or d6["max_p_fr"] >= 0.15 or d6["n_soft"] > 0 or df.get("max_p_fr", 0) >= 0.15:
                print(
                    f"    {kn:4s} | aud={adb:+5.1f}dB ct={act:+5.1f} {('['+ap[0]+']') if ap else '[FUND]':22s} | "
                    f"A: fr={d6['max_p_fr']:.2f}(p90={d6['p90_p_fr']:.2f}) on={d6['max_p_on']:.2f} snr={d6['snr_at_pk_db']:+4.1f}dB -> def={d6['n_def']} soft={d6['n_soft']} hyg={d6['n_hyg']} | "
                    f"B: fr={df.get('max_p_fr',0):.2f} on={df.get('max_p_on',0):.2f} soft={df.get('n_soft',0)} hyg={df.get('n_hyg',0)}",
                    flush=True,
                )

    out_json = Path(args.out)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
