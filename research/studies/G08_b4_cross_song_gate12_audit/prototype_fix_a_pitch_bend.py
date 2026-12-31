#!/usr/bin/env python3
"""CPU-only prototype & negative-control test for Fix A:
Consensus Multi-Voice Common-Mode MIDI Pitch-Bend / Vibrato Extractor.
Tests synthetic straight/vibrato controls + real stems across 3 songs (Girl, Ordinary Toro, Not Fair)."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True

DOT_ROOT = Path(__file__).resolve().parents[4]
ASS_ROOT = DOT_ROOT / "agent-sound-search"
SMP_ROOT = DOT_ROOT / "soul-midi-pipeline"
if str(ASS_ROOT) not in sys.path:
    sys.path.insert(0, str(ASS_ROOT))

import numpy as np
import soundfile as sf

import audio_midi_pro as amp


def extract_common_mode_pitch_bends(
    notes: Sequence[Dict[str, Any]],
    ref_wet_stereo: np.ndarray,
    *,
    sr: int = 44100,
    a4_ref_hz: float = 440.0,
    pb_range_sections: Sequence[Tuple[float, float, float]] | None = None,
    default_pb_range: float = 2.0,
    hop_s: float = 0.025,
    max_dev_ct: float = 65.0,
    max_voice_mad_ct: float = 16.0,
    min_span_p90_p10_ct: float = 22.0,
    min_lag1_corr: float = 0.45,
) -> Tuple[List[Tuple[float, int]], Dict[str, Any]]:
    """Extract zero-centered common-mode continuous MIDI pitch-bend curves (`(t_s, pb_int)`).

    Engages ONLY when active notes show temporally smooth (`r_lag1 >= 0.45`), coherent
    (`polyphonic MAD <= 16 ct`), musically significant (`P90 - P10 >= 22 ct`) pitch modulation
    (vibrato / tape wow / chord scoop / monophonic bend). Straight instruments emit `[]`.
    """
    t0_w = time.perf_counter()
    if not notes or ref_wet_stereo is None or len(ref_wet_stereo) < 4096:
        return [], {"engaged": False, "reason": "empty_input"}

    arr = np.asarray(ref_wet_stereo, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        ch_l = np.nan_to_num(arr[:, 0], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        ch_r = np.nan_to_num(arr[:, 1], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        is_st = True
    else:
        ch_l = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        ch_r = ch_l
        is_st = False

    sr_i = int(sr)
    n_s = len(ch_l)
    dur_s = float(n_s) / float(sr_i)

    clean_n = [
        (float(n["start"]), max(float(n["start"]) + 0.04, float(n["end"])), int(n["pitch"]))
        for n in notes
        if 28 <= int(n["pitch"]) <= 96
    ]
    if len(clean_n) < 2:
        return [], {"engaged": False, "reason": "too_few_notes"}

    max_p = max(p for _, _, p in clean_n)
    f_max_need = min(float(sr_i) * 0.44, 2.0 * float(a4_ref_hz) * (2.0 ** ((max_p - 69.0) / 12.0)) * 1.15 + 120.0)
    if f_max_need < 0.21 * sr_i and sr_i >= 22050:
        decim, n_fft, win_len = 2, 8192, 2048
    else:
        decim, n_fft, win_len = 1, 16384, 4096

    t_span0 = max(0.0, min(s for s, _, _ in clean_n) - 0.10)
    t_span1 = min(dur_s, max(e for _, e, _ in clean_n) + 0.15)
    s0 = max(0, int(math.floor(t_span0 * sr_i)))
    s1 = min(n_s, max(s0 + 4096, int(math.ceil(t_span1 * sr_i))))
    t_off = float(s0) / float(sr_i)

    if decim > 1 and (s1 - s0) >= decim * 64:
        from scipy.signal import butter, sosfilt
        sos_aa = butter(4, 0.42 / float(decim), btype="low", output="sos")
        x_l = sosfilt(sos_aa, ch_l[s0:s1])[::decim].astype(np.float32, copy=False)
        x_r = sosfilt(sos_aa, ch_r[s0:s1])[::decim].astype(np.float32, copy=False) if is_st else x_l
        sr_eff = float(sr_i) / float(decim)
    else:
        x_l = ch_l[s0:s1]
        x_r = ch_r[s0:s1] if is_st else x_l
        sr_eff = float(sr_i)

    hop = max(64, int(round(float(hop_s) * sr_eff)))
    freqs, _, mag_l = amp._stft_mag_band_f32(
        x_l, int(round(sr_eff)), win_len=min(win_len, len(x_l)), hop=hop, n_fft=n_fft, f_max_hz=max(400.0, f_max_need),
    )
    if is_st:
        _, _, mag_r = amp._stft_mag_band_f32(
            x_r, int(round(sr_eff)), win_len=min(win_len, len(x_r)), hop=hop, n_fft=n_fft, f_max_hz=max(400.0, f_max_need),
        )
        pow_st = 0.5 * (mag_l * mag_l + mag_r * mag_r)
    else:
        pow_st = mag_l * mag_l

    n_fr = int(pow_st.shape[1])
    if n_fr < 8:
        return [], {"engaged": False, "reason": "too_short"}
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else (sr_eff / float(n_fft))
    dt = float(hop) / sr_eff
    n_bins = len(freqs)

    # Pre-build active pitches per frame (trim 25ms onset transient on notes >= 150ms)
    act_pitches_per_fr: List[List[int]] = [[] for _ in range(n_fr)]
    for st, en, pm in clean_n:
        st_use = (st + 0.025) if (en - st) >= 0.15 else st
        en_use = (en - 0.015) if (en - st) >= 0.15 else en
        fa = max(0, int(math.floor((st_use - t_off) / dt)))
        fb = min(n_fr, int(math.ceil((en_use - t_off) / dt)))
        for fi in range(fa, fb):
            act_pitches_per_fr[fi].append(pm)

    c_srch_lo = 2.0 ** (-68.0 / 1200.0)
    c_srch_hi = 2.0 ** (+68.0 / 1200.0)
    bg_l0, bg_l1 = 2.0 ** (-2.4 / 12.0), 2.0 ** (-1.1 / 12.0)
    bg_r0, bg_r1 = 2.0 ** (+1.1 / 12.0), 2.0 ** (+2.4 / 12.0)

    def _measure_partial_ct(col: np.ndarray, f_nom: float, min_snr_db: float) -> Tuple[bool, float, float]:
        if f_nom < 45.0 or f_nom * c_srch_hi >= float(freqs[-1]):
            return False, 0.0, 0.0
        b0 = max(1, int(math.floor((f_nom * c_srch_lo) / df)))
        b1 = min(n_bins - 2, int(math.ceil((f_nom * c_srch_hi) / df)))
        if b1 < b0:
            return False, 0.0, 0.0
        sl = col[b0 : b1 + 1]
        k_rel = int(np.argmax(sl))
        kb = b0 + k_rel
        p_pk = float(col[kb])
        if p_pk <= 1e-16:
            return False, 0.0, 0.0
        if not (p_pk > float(col[kb - 1]) and p_pk >= float(col[kb + 1])):
            return False, 0.0, 0.0
        s_l0, s_l1 = max(1, int(math.floor((f_nom * bg_l0) / df))), max(1, int(math.floor((f_nom * bg_l1) / df)))
        s_r0, s_r1 = min(n_bins - 1, int(math.ceil((f_nom * bg_r0) / df))), min(n_bins - 1, int(math.ceil((f_nom * bg_r1) / df)))
        bg_parts = []
        if s_l1 > s_l0:
            bg_parts.append(col[s_l0:s_l1])
        if s_r1 > s_r0:
            bg_parts.append(col[s_r0:s_r1])
        if not bg_parts:
            return False, 0.0, 0.0
        bg_p = float(np.percentile(np.concatenate(bg_parts), 35))
        snr_db = 10.0 * math.log10(max(p_pk, 1e-18) / max(bg_p, 1e-18))
        if snr_db < min_snr_db:
            return False, 0.0, snr_db
        y0 = math.log(max(float(col[kb - 1]), 1e-20))
        y1 = math.log(max(p_pk, 1e-20))
        y2 = math.log(max(float(col[kb + 1]), 1e-20))
        den = (y0 - 2.0 * y1 + y2)
        dk = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if abs(den) > 1e-12 else 0.0
        f_est = (float(kb) + dk) * df
        ct = 1200.0 * math.log2(max(f_est, 1.0) / f_nom)
        if abs(ct) > max_dev_ct:
            return False, 0.0, snr_db
        return True, float(ct), float(snr_db)

    raw_ct = np.full(n_fr, np.nan, dtype=np.float64)
    n_poly_frames = 0
    n_poly_consensus = 0
    n_mono_consensus = 0
    mads_poly: List[float] = []

    for fi in range(n_fr):
        ps = sorted(set(act_pitches_per_fr[fi]))
        if not ps:
            continue
        col = pow_st[:, fi]
        vals: List[float] = []
        min_snr = 10.0 if len(ps) == 1 else 6.5
        for pm in ps:
            f0 = float(a4_ref_hz) * (2.0 ** ((float(pm) - 69.0) / 12.0))
            ok, ct, _ = _measure_partial_ct(col, f0, min_snr)
            if not ok and (2.0 * f0) < float(freqs[-1]) * 0.95:
                ok, ct, _ = _measure_partial_ct(col, 2.0 * f0, min_snr + 1.5)
            if ok:
                vals.append(ct)
        if len(ps) >= 2:
            if len(vals) >= 2:
                n_poly_frames += 1
                # REDUCTION_OK: axis=polyphonic_voices_at_frame | risk=opposing_per_voice_glides | preserved=explicit_MAD_gate_abstains_whenever_voices_disagree
                med = float(np.median(vals))
                # REDUCTION_OK: axis=inter_voice_absolute_deviation | risk=none_dispersion_guard | preserved=per_frame_mad_gating_at_16ct
                mad = float(np.median([abs(v - med) for v in vals]))
                mads_poly.append(mad)
                if mad <= max_voice_mad_ct:
                    raw_ct[fi] = med
                    n_poly_consensus += 1
        elif len(vals) == 1:
            raw_ct[fi] = vals[0]
            n_mono_consensus += 1

    valid_idx = np.where(np.isfinite(raw_ct))[0]
    if len(valid_idx) < 20:
        return [], {"engaged": False, "reason": "too_few_valid_frames", "n_valid": int(len(valid_idx))}

    # REDUCTION_OK: axis=stem_dc_baseline_centering | risk=hiding_static_tuning_drift | preserved=sync_midi_tuning_lock_handles_DC_while_full_AC_trajectory_kept
    c_dc = float(np.median(raw_ct[valid_idx]))
    ac_ct = raw_ct - c_dc
    ac_vals = ac_ct[valid_idx]
    span_p90_p10 = float(np.percentile(ac_vals, 90) - np.percentile(ac_vals, 10))
    span_p95_p05 = float(np.percentile(ac_vals, 95) - np.percentile(ac_vals, 5))

    pair_a, pair_b = [], []
    for k in range(len(valid_idx) - 1):
        i0, i1 = int(valid_idx[k]), int(valid_idx[k + 1])
        if i1 - i0 <= 2:
            pair_a.append(float(ac_ct[i0]))
            pair_b.append(float(ac_ct[i1]))
    r_lag1 = 0.0
    if len(pair_a) >= 16:
        va = np.asarray(pair_a, dtype=np.float64)
        vb = np.asarray(pair_b, dtype=np.float64)
        sa, sb = float(np.std(va)), float(np.std(vb))
        if sa > 1e-6 and sb > 1e-6:
            # REDUCTION_OK: axis=lag1_temporal_autocorrelation | risk=none_scalar_smoothness_gate | preserved=full_frame_trajectory
            r_lag1 = float(np.mean((va - np.mean(va)) * (vb - np.mean(vb))) / (sa * sb))

    poly_cons_frac = (float(n_poly_consensus) / float(max(1, n_poly_frames))) if n_poly_frames > 0 else 1.0
    # REDUCTION_OK: axis=telemetry_summary_mad | risk=none_diagnostic_only | preserved=per_frame_mad_gating_already_enforced
    med_poly_mad = round(float(np.median(mads_poly)), 2) if mads_poly else 0.0
    stats: Dict[str, Any] = {
        "n_valid": int(len(valid_idx)),
        "n_poly_frames": int(n_poly_frames),
        "n_poly_consensus": int(n_poly_consensus),
        "n_mono_consensus": int(n_mono_consensus),
        "poly_cons_frac": round(poly_cons_frac, 3),
        "med_poly_mad_ct": med_poly_mad,
        "dc_ct": round(c_dc, 2),
        "span_p90_p10_ct": round(span_p90_p10, 2),
        "span_p95_p05_ct": round(span_p95_p05, 2),
        "r_lag1": round(r_lag1, 3),
        "elapsed_s": round(time.perf_counter() - t0_w, 3),
    }

    if span_p90_p10 < min_span_p90_p10_ct or r_lag1 < min_lag1_corr:
        stats["engaged"] = False
        stats["reason"] = "below_mod_or_coherence_gate"
        return [], stats

    sm_ct = np.copy(ac_ct)
    for fi in valid_idx:
        v_c = float(ac_ct[fi])
        v_l = float(ac_ct[fi - 1]) if (fi > 0 and np.isfinite(ac_ct[fi - 1])) else v_c
        v_r = float(ac_ct[fi + 1]) if (fi + 1 < n_fr and np.isfinite(ac_ct[fi + 1])) else v_c
        sm_ct[fi] = float(np.clip(0.25 * v_l + 0.50 * v_c + 0.25 * v_r, -max_dev_ct, max_dev_ct))

    secs = sorted(pb_range_sections or [], key=lambda x: x[0])

    def _pbr_at(t_q: float) -> float:
        for s_a, s_b, pbr in secs:
            if s_a - 0.02 <= t_q < s_b:
                return max(float(pbr), 0.5)
        return max(float(default_pb_range), 0.5)

    pbs: List[Tuple[float, int]] = [(0.0, 0)]
    last_pb = 0
    last_valid_t = -10.0
    for fi in range(n_fr):
        t_s = t_off + (fi + 0.5) * dt
        if np.isfinite(sm_ct[fi]):
            pbr = _pbr_at(t_s)
            pb_v = int(round(float(np.clip((sm_ct[fi] / 100.0) / pbr, -1.0, 1.0)) * 8191.0))
            if abs(pb_v - last_pb) >= 45:
                pbs.append((round(t_s, 4), pb_v))
                last_pb = pb_v
            last_valid_t = t_s
        elif last_pb != 0 and (t_s - last_valid_t) >= 0.30 and (not act_pitches_per_fr[fi]):
            pbs.append((round(t_s, 4), 0))
            last_pb = 0

    stats["engaged"] = True
    stats["n_bends"] = len(pbs)
    stats["elapsed_s"] = round(time.perf_counter() - t0_w, 3)
    return pbs, stats


def main() -> None:
    SR = 44100
    print("=== SYNTHETIC CONTROLS ===", flush=True)
    n_s = int(4.0 * SR)
    t = np.arange(n_s, dtype=np.float64) / float(SR)
    notes_syn = [{"pitch": p, "start": 0.2, "end": 3.6, "vel": 96} for p in (60, 64, 67)]

    y_str = np.zeros(n_s, dtype=np.float64)
    for pm in (60, 64, 67):
        f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
        y_str += 0.2 * np.sin(2.0 * math.pi * f0 * t) + 0.08 * np.sin(4.0 * math.pi * f0 * t)
    pbs_s, st_s = extract_common_mode_pitch_bends(notes_syn, np.column_stack([y_str, y_str]).astype(np.float32), sr=SR)
    print(f"  SYNTH_STRAIGHT_TRIAD: engaged={st_s['engaged']} n_bends={len(pbs_s)} stats={st_s}", flush=True)

    vib_ct = 30.0 * np.sin(2.0 * math.pi * 2.0 * t)
    ratio = 2.0 ** (vib_ct / 1200.0)
    phase_scale = np.cumsum(ratio) / float(SR)
    y_vib = np.zeros(n_s, dtype=np.float64)
    for pm in (60, 64, 67):
        f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
        y_vib += 0.2 * np.sin(2.0 * math.pi * f0 * phase_scale) + 0.08 * np.sin(4.0 * math.pi * f0 * phase_scale)
    pbs_v, st_v = extract_common_mode_pitch_bends(notes_syn, np.column_stack([y_vib, y_vib]).astype(np.float32), sr=SR)
    errs = []
    for ts_p, pb_v in pbs_v:
        if 0.35 <= ts_p <= 3.45:
            pred_ct = (pb_v / 8191.0) * 200.0
            true_ct = 30.0 * math.sin(2.0 * math.pi * 2.0 * ts_p)
            errs.append(abs(pred_ct - true_ct))
    mae = (sum(errs) / len(errs)) if errs else 999.0
    print(f"  SYNTH_VIB_2HZ_30CT  : engaged={st_v['engaged']} n_bends={len(pbs_v)} MAE={mae:.2f}ct stats={st_v}", flush=True)

    print("\n=== REAL COMMERCIAL STEMS (3 SONGS) ===", flush=True)
    cases = [
        ("GIRL_10_warm_pad", SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/10_other_warm_pad.wav", SMP_ROOT / "handoff_the_internet_girl_macro4/midi/tracks/05_other_warm_pad.mid", 0.0),
        ("GIRL_09_lead_hook", SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav", SMP_ROOT / "handoff_the_internet_girl_macro4/midi/tracks/04_other_lead_hook.mid", 0.0),
        ("ORD_TORO_06_piano", SMP_ROOT / "handoff_ordinary_toro_v6/stems_wet/06_piano_acoustic_keys.wav", SMP_ROOT / "handoff_ordinary_toro_v6/midi/tracks/03_piano_acoustic_keys.mid", 0.0),
        ("NOT_FAIR_07_rhodes", SMP_ROOT / "handoff_not_fair_real_v6/stems_wet/07_piano_rhodes_ep.wav", SMP_ROOT / "handoff_not_fair_real_v6/midi/tracks/04_piano_rhodes_ep.mid", +41.6),
        ("NOT_FAIR_08_pad", SMP_ROOT / "handoff_not_fair_real_v6/stems_wet/08_other_synth_pad.wav", SMP_ROOT / "handoff_not_fair_real_v6/midi/tracks/05_other_synth_pad.mid", +41.6),
    ]
    for lbl, wp, mp, pt_ct in cases:
        if not wp.is_file() or not mp.is_file():
            print(f"  {lbl:20s}: missing file ({wp.is_file()}, {mp.is_file()})", flush=True)
            continue
        x_w, sr_w = sf.read(str(wp), dtype="float32", always_2d=True)
        ns, _, _, _, _ = amp._load_midi_full_events(mp)
        a4 = 440.0 * (2.0 ** (pt_ct / 1200.0))
        pbs, st = extract_common_mode_pitch_bends(ns, x_w, sr=sr_w, a4_ref_hz=a4)
        print(f"  {lbl:20s}: engaged={st['engaged']} n_bends={len(pbs):4d} | span90_10={st.get('span_p90_p10_ct')}ct r1={st.get('r_lag1')} mad={st.get('med_poly_mad_ct')}ct cons={st.get('poly_cons_frac')} ({st.get('elapsed_s')}s)", flush=True)


if __name__ == "__main__":
    main()
