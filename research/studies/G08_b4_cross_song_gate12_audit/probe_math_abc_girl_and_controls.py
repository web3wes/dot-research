#!/usr/bin/env python3
"""Read-only physics & math verification probe for Option 1 (G08):
Tests three pure-math mechanisms on real audio + protected controls BEFORE writing production code:
  Probe 0: Baseline c9cc209 hygiene delta on Girl 09 & Girl 11
  Probe A: Common-Fate Harmonic Cent-Lock + Envelope Co-Modulation (formant-boosted H2/H3 > H1
           overtones on Girl 09 vs protected real doubled octaves/12ths on not_fair_real 07 & d_angelo_lady 06)
  Probe B: Multi-Pitch Source-Filter Deconvolution (log|X_n(k f0)| = a_n + S(k) + H_formant(f))
           on Girl 09 (harmon-muted trumpet) vs key-tracked controls (not_fair_real 07, Girl 10)
  Probe C: Synchrosqueezed Instantaneous-Frequency Ridge Count (H1/H2/H3) + Semitone Beat-Frequency
           Verification + Stereo Cross-Spectrum on Girl 11 (±33 ct chorused wide stereo polysynth:
           112 m2 ghosts vs 61 real Maj7/add9 rubs + missing-tone rescue) & protected real m2 controls.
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
if str(ASS_ROOT) not in sys.path:
    sys.path.insert(0, str(ASS_ROOT))

import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt, hilbert

import audio_diagnostics_pro as adp
import audio_midi_pro as amp

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def nn(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def midi_to_hz(m: float, a4_hz: float = 440.0) -> float:
    return float(a4_hz * (2.0 ** ((float(m) - 69.0) / 12.0)))


def load_stereo(path: Path) -> Tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return x[:, :2].astype(np.float32), int(sr)


def compute_sst_stft(
    x_st: np.ndarray,
    sr: int,
    n_fft: int = 8192,
    win_len: int = 4096,
    hop: int = 512,
    f_max_hz: float = 6500.0,
) -> Dict[str, Any]:
    """Compute separate-channel complex STFT + exact phase-derivative instantaneous frequency (reassignment).

    Preserves separate L and R power (`pL`, `pR`), Stokes S0 (`pL + pR`), L/R coherence (`coh_lr`),
    L/R cross-spectral phase (`ph_lr`), and separate + energy-weighted instantaneous frequency `f_inst(k, t)`.
    """
    n_s = len(x_st)
    if n_s < win_len:
        pad = np.zeros((win_len - n_s, 2), dtype=np.float32)
        x_st = np.vstack([x_st, pad])
        n_s = len(x_st)
    n_fr = 1 + (n_s - win_len) // hop
    n_ax = np.arange(win_len, dtype=np.float64)
    w = 0.5 - 0.5 * np.cos(2.0 * math.pi * n_ax / float(win_len))
    dw = (math.pi / float(win_len)) * np.sin(2.0 * math.pi * n_ax / float(win_len)) * float(sr)
    w32 = w.astype(np.float32)
    dw32 = dw.astype(np.float32)

    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    k_max = min(int(np.searchsorted(freqs, f_max_hz)) + 2, len(freqs))
    freqs_b = freqs[:k_max].astype(np.float32)

    idx = np.arange(win_len)[None, :] + (np.arange(n_fr) * hop)[:, None]
    fL = x_st[idx, 0]
    fR = x_st[idx, 1]

    chunk = 512
    p_st = np.empty((k_max, n_fr), dtype=np.float32)
    f_inst = np.empty((k_max, n_fr), dtype=np.float32)
    f_inst_lr_diff = np.empty((k_max, n_fr), dtype=np.float32)
    coh_lr = np.empty((k_max, n_fr), dtype=np.float32)
    ph_lr = np.empty((k_max, n_fr), dtype=np.float32)

    f_col = freqs_b[:, None].astype(np.float64)
    inv_2pi = 1.0 / (2.0 * math.pi)
    df_bin = float(sr) / float(n_fft)

    for c0 in range(0, n_fr, chunk):
        c1 = min(n_fr, c0 + chunk)
        XL = np.fft.rfft(fL[c0:c1] * w32[None, :], n=n_fft, axis=1)[:, :k_max].T
        XR = np.fft.rfft(fR[c0:c1] * w32[None, :], n=n_fft, axis=1)[:, :k_max].T
        dXL = np.fft.rfft(fL[c0:c1] * dw32[None, :], n=n_fft, axis=1)[:, :k_max].T
        dXR = np.fft.rfft(fR[c0:c1] * dw32[None, :], n=n_fft, axis=1)[:, :k_max].T

        pL = (XL.real * XL.real + XL.imag * XL.imag).astype(np.float64)
        pR = (XR.real * XR.real + XR.imag * XR.imag).astype(np.float64)
        pS = 0.5 * (pL + pR)

        numL = dXL.imag * XL.real - dXL.real * XL.imag
        numR = dXR.imag * XR.real - dXR.real * XR.imag
        dfL = np.clip(-inv_2pi * (numL / (pL + 1e-24)), -3.5 * df_bin, 3.5 * df_bin)
        dfR = np.clip(-inv_2pi * (numR / (pR + 1e-24)), -3.5 * df_bin, 3.5 * df_bin)
        df_off = np.clip(-inv_2pi * ((numL + numR) / (pL + pR + 1e-24)), -3.5 * df_bin, 3.5 * df_bin)
        fi = np.maximum(1.0, f_col + df_off)

        cross = XL * np.conj(XR)
        coh = np.abs(cross) / (np.sqrt(pL * pR) + 1e-24)
        ang = np.angle(cross)

        p_st[:, c0:c1] = pS.astype(np.float32)
        f_inst[:, c0:c1] = fi.astype(np.float32)
        f_inst_lr_diff[:, c0:c1] = np.abs(dfL - dfR).astype(np.float32)
        coh_lr[:, c0:c1] = coh.astype(np.float32)
        ph_lr[:, c0:c1] = ang.astype(np.float32)

    times = (np.arange(n_fr, dtype=np.float64) * hop + 0.5 * win_len) / float(sr)
    return {
        "sr": sr,
        "n_fft": n_fft,
        "win_len": win_len,
        "hop": hop,
        "df": df_bin,
        "freqs": freqs_b,
        "times": times,
        "p_st": p_st,
        "f_inst": f_inst,
        "f_inst_lr_diff": f_inst_lr_diff,
        "coh_lr": coh_lr,
        "ph_lr": ph_lr,
    }


def track_partial_trajectory(
    sst: Dict[str, Any],
    f_nom_hz: float,
    t0: float,
    t1: float,
    half_width_ct: float = 42.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract full per-frame trajectory `(p_band[t], f_inst_ct[t], t_frames)` around `f_nom_hz`."""
    times = sst["times"]
    fa = int(np.searchsorted(times, t0))
    fb = int(np.searchsorted(times, t1))
    if fb <= fa + 1:
        return np.empty(0), np.empty(0), np.empty(0)
    df = sst["df"]
    f_lo = f_nom_hz * (2.0 ** (-half_width_ct / 1200.0))
    f_hi = f_nom_hz * (2.0 ** (+half_width_ct / 1200.0))
    b0 = max(1, int(math.floor(f_lo / df)))
    b1 = min(sst["p_st"].shape[0] - 1, int(math.ceil(f_hi / df)))
    if b1 < b0:
        return np.empty(0), np.empty(0), np.empty(0)
    p_sub = sst["p_st"][b0 : b1 + 1, fa:fb].astype(np.float64)
    fi_sub = sst["f_inst"][b0 : b1 + 1, fa:fb].astype(np.float64)
    in_mask = (fi_sub >= f_lo) & (fi_sub <= f_hi)
    w_eff = p_sub * in_mask
    p_tot = np.sum(w_eff, axis=0)
    f_est = np.sum(w_eff * fi_sub, axis=0) / (p_tot + 1e-30)
    empty = p_tot <= 1e-24
    if np.any(empty):
        pk_i = np.argmax(p_sub[:, empty], axis=0)
        f_est[empty] = fi_sub[pk_i, np.where(empty)[0]]
        p_tot[empty] = np.max(p_sub[:, empty], axis=0)
    ct = 1200.0 * np.log2(np.maximum(f_est, 1.0) / float(f_nom_hz))
    return p_tot, ct, times[fa:fb]


def read_notes(path: Path) -> List[Dict[str, Any]]:
    notes, _, _ = amp.parse_midi_notes(path)
    return notes


def eval_g14_m2_pairs(notes: List[Dict[str, Any]], x_st: np.ndarray, sr: int, a4_hz: float = 440.0) -> Dict[str, Any]:
    """Count simultaneous m2 pairs and partner-avoiding ±24ct acoustic verification."""
    tun_st = 12.0 * math.log2(a4_hz / 440.0)
    ns = sorted(notes, key=lambda n: (n["start"], n["pitch"]))
    n_tot = 0
    n_ver = 0
    n_unv = 0
    seen = set()
    for i, n1 in enumerate(ns):
        for j in range(i + 1, min(len(ns), i + 40)):
            n2 = ns[j]
            if n2["start"] >= n1["end"] - 0.05:
                break
            if abs(int(n1["pitch"]) - int(n2["pitch"])) != 1:
                continue
            p_lo = min(int(n1["pitch"]), int(n2["pitch"]))
            ov_s = max(float(n1["start"]), float(n2["start"]))
            ov_e = min(float(n1["end"]), float(n2["end"]))
            if ov_e - ov_s < 0.06:
                continue
            key = (p_lo, round(ov_s, 2))
            if key in seen:
                continue
            seen.add(key)
            n_tot += 1
            h_lo, s_lo, _ = amp._nb_own_stem_peak_and_snr_db(x_st, sr, p_lo, ov_s, ov_e, tun_st, scan_cents=24.0, avoid_dir=+1)
            h_hi, s_hi, _ = amp._nb_own_stem_peak_and_snr_db(x_st, sr, p_lo + 1, ov_s, ov_e, tun_st, scan_cents=24.0, avoid_dir=-1)
            if h_lo > -62.0 and h_hi > -62.0 and s_lo >= 7.0 and s_hi >= 7.0 and abs(h_lo - h_hi) <= 16.0:
                n_ver += 1
            else:
                n_unv += 1
    return {"m2_total": n_tot, "m2_verified_24ct": n_ver, "m2_unverified_24ct": n_unv}


def run_probe_0_c9cc209_baseline() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PROBE 0: CURRENT c9cc209 HYGIENE BASELINE ON GIRL 09 & GIRL 11")
    print("=" * 78)
    out = {}
    for label, wav_rel, mid_rel in [
        ("Girl_09_lead_hook", "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav", "handoff_the_internet_girl_macro4/midi/tracks/04_other_lead_hook.mid"),
        ("Girl_11_chorus_polysynth", "handoff_the_internet_girl_macro4/stems_wet/11_other_chorus_polysynth.wav", "handoff_the_internet_girl_macro4/midi/tracks/06_other_chorus_polysynth.mid"),
    ]:
        x, sr = load_stereo(SMP_ROOT / wav_rel)
        notes = read_notes(SMP_ROOT / mid_rel)
        kept, stats = amp.prune_acoustic_midi_ghosts(
            notes, x, sr=sr, is_bass=False,
        )
        g14_pre = eval_g14_m2_pairs(notes, x, sr, a4_hz=440.0)
        g14_post = eval_g14_m2_pairs(kept, x, sr, a4_hz=440.0)
        rec = {
            "n_in": len(notes),
            "n_out": len(kept),
            "hyg_stats": stats,
            "g14_pre": g14_pre,
            "g14_post": g14_post,
        }
        out[label] = rec
        print(f"  {label:28s} | notes {len(notes)} -> {len(kept)} | stats={ {k: stats[k] for k in ('pruned_silent_rest','rescued_quiet_tonal','pruned_zero_energy','pruned_chord_ghost','pruned_overtone','pruned_m2_ghost','trimmed_m2','pruned_h1_ghosts')} }")
        print(f"    Gate14 PRE : {rec['g14_pre']}")
        print(f"    Gate14 POST: {rec['g14_post']}")
    return out


def analyze_overtone_pairs_for_stem(
    label: str,
    wav_path: Path,
    mid_path: Path,
    a4_hz: float = 440.0,
) -> Dict[str, Any]:
    x, sr = load_stereo(wav_path)
    notes = read_notes(mid_path)
    sst = compute_sst_stft(x, sr)

    pairs = []
    notes_s = sorted(notes, key=lambda n: (n["start"], n["pitch"]))
    harm_map = {12: 2, 19: 3, 24: 4}
    for i, n1 in enumerate(notes_s):
        p1, s1, e1 = int(n1["pitch"]), float(n1["start"]), float(n1["end"])
        for j in range(max(0, i - 40), min(len(notes_s), i + 80)):
            if i == j:
                continue
            n2 = notes_s[j]
            p2 = int(n2["pitch"])
            dp = p2 - p1
            if dp not in harm_map:
                continue
            s2, e2 = float(n2["start"]), float(n2["end"])
            ov_s, ov_e = max(s1, s2), min(e1, e2)
            ov = ov_e - ov_s
            if ov < 0.06:
                continue
            k_h = harm_map[dp]
            f1 = midi_to_hz(p1, a4_hz)
            f2 = midi_to_hz(p2, a4_hz)
            f_exact_h = k_h * f1
            p_arr1, ct1, _ = track_partial_trajectory(sst, f1, ov_s, ov_e, half_width_ct=42.0)
            p_arr2, ct2, _ = track_partial_trajectory(sst, f_exact_h, ov_s, ov_e, half_width_ct=42.0)
            if len(p_arr1) < 3 or len(p_arr2) < 3:
                continue
            m_act = (p_arr1 > np.max(p_arr1) * 0.01) & (p_arr2 > np.max(p_arr2) * 0.01)
            if int(np.sum(m_act)) < 3:
                continue
            dct_harm = ct2[m_act] - ct1[m_act]
            # Per-frame distribution preserved via p50, p90, and IQR alongside raw trajectory check
            p50_abs_dct = float(np.percentile(np.abs(dct_harm), 50))
            p90_abs_dct = float(np.percentile(np.abs(dct_harm), 90))
            iqr_dct = float(np.percentile(dct_harm, 75) - np.percentile(dct_harm, 25))
            # Framewise Hk/H1 ratio distribution (p10, p50, p90) — never a single average!
            ratio_frames_db = 10.0 * np.log10((p_arr2[m_act] + 1e-24) / (p_arr1[m_act] + 1e-24))
            h_ratio_p50_db = float(np.percentile(ratio_frames_db, 50))
            h_ratio_p90_db = float(np.percentile(ratio_frames_db, 90))
            l1 = np.log10(p_arr1[m_act] + 1e-24)
            l2 = np.log10(p_arr2[m_act] + 1e-24)
            r_env = float(np.corrcoef(l1, l2)[0, 1]) if (np.std(l1) > 1e-4 and np.std(l2) > 1e-4) else 0.0
            onset_diff_ms = abs(s2 - s1) * 1000.0
            dur2 = e2 - s2
            cov_of_n2 = ov / max(dur2, 1e-4)
            # Peak independent tail / lead ratios (using p75 energy vs overlap p50 energy)
            indep_tail_db = -99.0
            if e2 > e1 + 0.08:
                p_tail, _, _ = track_partial_trajectory(sst, f2, e1 + 0.04, e2, half_width_ct=42.0)
                if len(p_tail) >= 2:
                    indep_tail_db = float(10.0 * math.log10((float(np.percentile(p_tail, 75)) + 1e-24) / (float(np.percentile(p_arr2[m_act], 50)) + 1e-24)))
            indep_lead_db = -99.0
            if s2 < s1 - 0.06:
                p_lead, _, _ = track_partial_trajectory(sst, f2, s2, s1 - 0.02, half_width_ct=42.0)
                if len(p_lead) >= 2:
                    indep_lead_db = float(10.0 * math.log10((float(np.percentile(p_lead, 75)) + 1e-24) / (float(np.percentile(p_arr2[m_act], 50)) + 1e-24)))
            pairs.append({
                "t": round(ov_s, 3),
                "ov_s": round(ov, 3),
                "p1": nn(p1),
                "p2": nn(p2),
                "k": k_h,
                "p50_abs_dct": round(p50_abs_dct, 2),
                "p90_abs_dct": round(p90_abs_dct, 2),
                "iqr_dct": round(iqr_dct, 2),
                "h_ratio_p50_db": round(h_ratio_p50_db, 2),
                "h_ratio_p90_db": round(h_ratio_p90_db, 2),
                "r_env": round(r_env, 3),
                "onset_diff_ms": round(onset_diff_ms, 1),
                "cov_of_n2": round(cov_of_n2, 3),
                "indep_tail_db": round(indep_tail_db, 1),
                "indep_lead_db": round(indep_lead_db, 1),
                "n_act_fr": int(np.sum(m_act)),
            })

    def qstats(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {}
        a = np.array(vals, dtype=np.float64)
        return {
            "n": len(vals),
            "p10": round(float(np.percentile(a, 10)), 2),
            "p25": round(float(np.percentile(a, 25)), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p75": round(float(np.percentile(a, 75)), 2),
            "p90": round(float(np.percentile(a, 90)), 2),
        }

    flagged_all = [
        p for p in pairs
        if p["p50_abs_dct"] <= 5.0
        and p["iqr_dct"] <= 6.0
        and p["cov_of_n2"] >= 0.72
        and p["indep_lead_db"] < -12.0
        and p["indep_tail_db"] < -12.0
        and (p["r_env"] >= 0.78 or (p["onset_diff_ms"] <= 45.0 and p["r_env"] >= 0.65))
    ]
    inv_pairs = [p for p in pairs if p["h_ratio_p50_db"] > 0.0]
    flagged_inv = [p for p in flagged_all if p["h_ratio_p50_db"] > 0.0]
    # Also test stricter formant-inverted-only rule (requires Hk > H1 + tight cent-lock + containment)
    flagged_strict_inv = [
        p for p in inv_pairs
        if p["p50_abs_dct"] <= 5.0
        and p["p90_abs_dct"] <= 12.0
        and p["cov_of_n2"] >= 0.75
        and p["indep_lead_db"] < -12.0
        and p["indep_tail_db"] < -12.0
        and p["r_env"] >= 0.60
    ]

    res = {
        "label": label,
        "n_notes": len(notes),
        "n_harm_pairs": len(pairs),
        "n_formant_inverted_pairs": len(inv_pairs),
        "flagged_common_fate": len(flagged_all),
        "flagged_common_fate_pct": round(100.0 * len(flagged_all) / max(1, len(pairs)), 1),
        "flagged_inverted_only": len(flagged_inv),
        "flagged_strict_inv": len(flagged_strict_inv),
        "p50_abs_dct": qstats([p["p50_abs_dct"] for p in pairs]),
        "p90_abs_dct": qstats([p["p90_abs_dct"] for p in pairs]),
        "iqr_dct": qstats([p["iqr_dct"] for p in pairs]),
        "h_ratio_p50_db": qstats([p["h_ratio_p50_db"] for p in pairs]),
        "r_env": qstats([p["r_env"] for p in pairs]),
        "cov_of_n2": qstats([p["cov_of_n2"] for p in pairs]),
        "onset_diff_ms": qstats([p["onset_diff_ms"] for p in pairs]),
        "sample_pairs": pairs[:12],
    }
    print(f"\n  [{label}] notes={len(notes)} | harm_pairs={len(pairs)} (H_k>H_1 inverted={len(inv_pairs)})")
    print(f"    p50_abs_dct : {res['p50_abs_dct']}")
    print(f"    p90_abs_dct : {res['p90_abs_dct']}")
    print(f"    iqr_dct     : {res['iqr_dct']}")
    print(f"    h_ratio_db  : {res['h_ratio_p50_db']}")
    print(f"    r_env       : {res['r_env']}")
    print(f"    cov_of_n2   : {res['cov_of_n2']}")
    print(f"    onset_diff  : {res['onset_diff_ms']}")
    print(f"    Common-Fate flagged: {len(flagged_all)}/{len(pairs)} ({res['flagged_common_fate_pct']}%) | inverted flagged: {len(flagged_inv)}/{len(inv_pairs)} | strict_inv: {len(flagged_strict_inv)}/{len(inv_pairs)}")
    for sp in pairs[:6]:
        print(f"      t={sp['t']:6.2f}s {sp['p1']:3s}->{sp['p2']:3s}(H{sp['k']}) | dct={sp['p50_abs_dct']:4.1f}(p90={sp['p90_abs_dct']:4.1f})ct | Hk/H1={sp['h_ratio_p50_db']:+5.1f}dB | r_env={sp['r_env']:+.2f} | cov={sp['cov_of_n2']:.2f} | dt_on={sp['onset_diff_ms']:4.0f}ms")
    # Case A2: Check EVERY high note `p2 >= 76` for an ORPHANED audio sub-harmonic (`p2-12` or `p2-19`)
    # that is physically present in the audio AND cent-locked + envelope-locked to `p2`!
    orphans = []
    tun_st = 12.0 * math.log2(a4_hz / 440.0)
    for n2 in notes_s:
        p2, s2, e2 = int(n2["pitch"]), float(n2["start"]), float(n2["end"])
        if p2 < 76 or (e2 - s2) < 0.06:
            continue
        # Check if p2 already has an overlapping MIDI parent at p2-12 or p2-19
        has_midi_parent = any(
            int(n1["pitch"]) in (p2 - 12, p2 - 19) and float(n1["start"]) < e2 - 0.03 and float(n1["end"]) > s2 + 0.03
            for n1 in notes_s
        )
        best_sub = None
        for dp, k_h in ((12, 2), (19, 3)):
            p1 = p2 - dp
            if p1 < 36:
                continue
            h1_db, snr1_db, _ = amp._nb_own_stem_peak_and_snr_db(x, sr, p1, s2, e2, tun_st, scan_cents=24.0)
            if h1_db <= -68.0 or snr1_db < 8.0:
                continue
            f1 = midi_to_hz(p1, a4_hz)
            p_arr1, ct1, _ = track_partial_trajectory(sst, f1, s2, e2, half_width_ct=42.0)
            p_arr2, ct2, _ = track_partial_trajectory(sst, k_h * f1, s2, e2, half_width_ct=42.0)
            if len(p_arr1) < 3 or len(p_arr2) < 3:
                continue
            m_act = (p_arr1 > np.max(p_arr1) * 0.01) & (p_arr2 > np.max(p_arr2) * 0.01)
            if int(np.sum(m_act)) < 3:
                continue
            dct = ct2[m_act] - ct1[m_act]
            p50_dct = float(np.percentile(np.abs(dct), 50))
            iqr_d = float(np.percentile(dct, 75) - np.percentile(dct, 25))
            l1 = np.log10(p_arr1[m_act] + 1e-24)
            l2 = np.log10(p_arr2[m_act] + 1e-24)
            r_e = float(np.corrcoef(l1, l2)[0, 1]) if (np.std(l1) > 1e-4 and np.std(l2) > 1e-4) else 0.0
            hr_db = float(np.percentile(10.0 * np.log10((p_arr2[m_act] + 1e-24) / (p_arr1[m_act] + 1e-24)), 50))
            p_odd = p1 + 19 if k_h == 2 else p1 + 12
            _, snr_odd, _ = amp._nb_own_stem_peak_and_snr_db(x, sr, p_odd, s2, e2, tun_st, scan_cents=24.0)
            cand = {
                "t": round(s2, 3),
                "p2": nn(p2),
                "p1_sub": nn(p1),
                "k": k_h,
                "has_midi_parent": has_midi_parent,
                "snr1_db": round(snr1_db, 1),
                "snr_odd_db": round(snr_odd, 1),
                "p50_abs_dct": round(p50_dct, 2),
                "iqr_dct": round(iqr_d, 2),
                "r_env": round(r_e, 3),
                "hk_over_h1_db": round(hr_db, 1),
            }
            if best_sub is None or (cand["p50_abs_dct"] < best_sub["p50_abs_dct"]):
                best_sub = cand
        if best_sub is not None:
            orphans.append(best_sub)

    n_high = sum(1 for n2 in notes_s if int(n2["pitch"]) >= 76 and (float(n2["end"]) - float(n2["start"])) >= 0.06)
    orph_locked = [
        o for o in orphans
        if (not o["has_midi_parent"])
        and o["snr1_db"] >= 10.0
        and o["snr_odd_db"] >= 10.0
        and o["p50_abs_dct"] <= 6.0
        and o["r_env"] >= 0.72
    ]
    res["n_high_notes_ge76"] = n_high
    res["n_high_with_audio_sub"] = len(orphans)
    res["n_orphaned_overtone_jumps_locked"] = len(orph_locked)
    res["sample_orphans"] = orph_locked[:8]
    print(f"    Case A2 (high notes >=E5={n_high}): with audio sub={len(orphans)} | ORPHANED overtone-jumps (cent+env+odd-harm locked, no MIDI parent): {len(orph_locked)}")
    for so in orph_locked[:5]:
        print(f"      ORPHAN t={so['t']:6.2f}s {so['p2']:3s} == H{so['k']}({so['p1_sub']:3s}) | snr1={so['snr1_db']:.1f}dB odd={so['snr_odd_db']:.1f}dB | dct={so['p50_abs_dct']:.1f}ct | r_env={so['r_env']:+.2f} | Hk/H1={so['hk_over_h1_db']:+.1f}dB")
    return res


def run_probe_b_source_filter_deconv() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PROBE B: MULTI-PITCH SOURCE-FILTER DECONVOLUTION (log|X_n(k f0)| = a_n + S(k) + H(f))")
    print("=" * 78)
    out = {}
    f_knots = np.array([150.0 * (2.0 ** (i / 3.0)) for i in range(17)], dtype=np.float64)
    n_k = len(f_knots)
    k_max_h = 16

    for label, wav_rel, mid_rel, a4_hz, max_poly_filter in [
        ("Girl_09_lead_hook_DRY", "handoff_the_internet_girl_macro4/stems_dry/09_other_lead_hook.wav", "handoff_the_internet_girl_macro4/midi/tracks/04_other_lead_hook.mid", 440.0, 2),
        ("Girl_09_lead_hook_WET", "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav", "handoff_the_internet_girl_macro4/midi/tracks/04_other_lead_hook.mid", 440.0, 2),
        ("NotFair_07_rhodes_DRY_CTRL", "handoff_not_fair_real_v6/stems_dry/07_piano_rhodes_ep.wav", "handoff_not_fair_real_v6/midi/tracks/04_piano_rhodes_ep.mid", 440.0 * (2.0 ** (41.6 / 1200.0)), 3),
        ("Girl_10_warm_pad_DRY_CTRL", "handoff_the_internet_girl_macro4/stems_dry/10_other_warm_pad.wav", "handoff_the_internet_girl_macro4/midi/tracks/05_other_warm_pad.mid", 440.0, 4),
    ]:
        x, sr = load_stereo(SMP_ROOT / wav_rel)
        notes = read_notes(SMP_ROOT / mid_rel)
        sst = compute_sst_stft(x, sr)

        obs_rows = []  # (note_id, pitch, k, f_hz, raw_db_rel_note_max)
        by_pitch: Dict[int, List[Dict[str, Any]]] = {}
        for n in notes:
            p = int(n["pitch"])
            dur = float(n["end"]) - float(n["start"])
            if 45 <= p <= 76 and dur >= 0.08:
                ov_cnt = sum(1 for m in notes if m is not n and m["start"] < n["end"] - 0.02 and m["end"] > n["start"] + 0.02)
                if ov_cnt <= max_poly_filter:
                    by_pitch.setdefault(p, []).append(n)

        note_id = 0
        for p in sorted(by_pitch.keys()):
            for n in by_pitch[p][:12]:
                f0 = midi_to_hz(p, a4_hz)
                t0, t1 = float(n["start"]) + 0.015, float(n["end"]) - 0.01
                if t1 <= t0 + 0.03:
                    continue
                hs = []
                for k in range(1, k_max_h + 1):
                    fk = k * f0
                    if fk < 140.0 or fk > 5800.0:
                        continue
                    pa, _, _ = track_partial_trajectory(sst, fk, t0, t1, half_width_ct=38.0)
                    if len(pa) < 2:
                        continue
                    db = float(10.0 * math.log10(float(np.percentile(pa, 75)) + 1e-24))
                    hs.append((k, fk, db))
                if len(hs) < 4:
                    continue
                max_db = max(h[2] for h in hs)
                if max_db < -65.0:
                    continue
                # Keep raw per-partial dB relative to note's strongest partial (exact invertible anchor, no mean subtraction!)
                for k, fk, db in hs:
                    if db > max_db - 42.0:
                        obs_rows.append((note_id, p, k, fk, db - max_db))
                note_id += 1

        pitches_seen = sorted(set(r[1] for r in obs_rows))
        if len(pitches_seen) < 3 or len(obs_rows) < 20:
            print(f"  [{label}] insufficient multi-pitch notes (pitches={len(pitches_seen)}, obs={len(obs_rows)})")
            out[label] = {"pitches": len(pitches_seen), "obs": len(obs_rows)}
            continue

        # Held-out pitch split (even vs odd pitches) — evaluate per-note centered partial shape error!
        train_p = set(pitches_seen[::2])
        val_p = set(pitches_seen[1::2])
        tr = [r for r in obs_rows if r[1] in train_p]
        va = [r for r in obs_rows if r[1] in val_p]

        def build_design(rows: List[Tuple[int, int, int, float, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            n_r = len(rows)
            A_s = np.zeros((n_r, k_max_h), dtype=np.float64)
            A_h = np.zeros((n_r, n_k), dtype=np.float64)
            y = np.zeros(n_r, dtype=np.float64)
            nids = np.zeros(n_r, dtype=np.int64)
            log_knots = np.log2(f_knots)
            for idx_r, (nid, _, k, fk, yv) in enumerate(rows):
                A_s[idx_r, k - 1] = 1.0
                lf = math.log2(fk)
                pos = float(np.interp(lf, log_knots, np.arange(n_k, dtype=np.float64)))
                j0 = min(n_k - 2, max(0, int(math.floor(pos))))
                frac = pos - j0
                A_h[idx_r, j0] = 1.0 - frac
                A_h[idx_r, j0 + 1] = frac
                y[idx_r] = yv
                nids[idx_r] = nid
            return A_s, A_h, y, nids

        def fit_with_note_offsets(A_feat: np.ndarray, y: np.ndarray, nids: np.ndarray, reg_feat: np.ndarray) -> np.ndarray:
            """Exact Frisch-Waugh projection removing per-note gain offset a_n without prior averaging."""
            u_nids = np.unique(nids)
            Af = A_feat.copy()
            yf = y.copy()
            for nid in u_nids:
                m = nids == nid
                if int(np.sum(m)) > 1:
                    # REDUCTION_OK: axis=within_note_partials | risk=absolute_note_loudness_removed_from_shape_regression | preserved=max_db_anchor_retained_per_note
                    Af[m] -= np.mean(Af[m], axis=0, keepdims=True)
                    # REDUCTION_OK: axis=within_note_partials | risk=absolute_note_loudness_removed_from_shape_regression | preserved=max_db_anchor_retained_per_note
                    yf[m] -= float(np.mean(yf[m]))
            return np.linalg.solve(Af.T @ Af + reg_feat, Af.T @ yf)

        def eval_per_note_err(A_feat: np.ndarray, y: np.ndarray, nids: np.ndarray, w_feat: np.ndarray) -> Tuple[float, float]:
            pred = A_feat @ w_feat
            errs = []
            for nid in np.unique(nids):
                m = nids == nid
                r = y[m] - pred[m]
                # Remove optimal scalar gain offset per validation note to score pure spectral shape fidelity
                r = r - float(np.percentile(r, 50))
                errs.append(np.abs(r))
            all_e = np.concatenate(errs)
            return float(np.percentile(all_e, 50)), float(np.percentile(all_e, 90))

        As_tr, Ah_tr, y_tr, nid_tr = build_design(tr)
        As_va, Ah_va, y_va, nid_va = build_design(va)

        w_s_only = fit_with_note_offsets(As_tr, y_tr, nid_tr, 0.5 * np.eye(k_max_h))
        p50_s_va, p90_s_va = eval_per_note_err(As_va, y_va, nid_va, w_s_only)

        A_tr = np.hstack([As_tr, Ah_tr])
        A_va = np.hstack([As_va, Ah_va])
        D2 = np.zeros((n_k - 2, n_k), dtype=np.float64)
        for i in range(n_k - 2):
            D2[i, i : i + 3] = [1.0, -2.0, 1.0]
        reg = np.zeros((k_max_h + n_k, k_max_h + n_k), dtype=np.float64)
        reg[:k_max_h, :k_max_h] = 0.5 * np.eye(k_max_h)
        reg[k_max_h:, k_max_h:] = 2.0 * (D2.T @ D2) + 0.25 * np.eye(n_k)
        one_h = np.zeros((1, k_max_h + n_k), dtype=np.float64)
        one_h[0, k_max_h:] = 1.0
        reg += 10.0 * (one_h.T @ one_h)
        w_joint = fit_with_note_offsets(A_tr, y_tr, nid_tr, reg)
        p50_j_va, p90_j_va = eval_per_note_err(A_va, y_va, nid_va, w_joint)

        As_all, Ah_all, y_all, nid_all = build_design(obs_rows)
        w_all = fit_with_note_offsets(np.hstack([As_all, Ah_all]), y_all, nid_all, reg)
        H_all = w_all[k_max_h:]
        pk_idx = int(np.argmax(H_all))
        tr_idx = int(np.argmin(H_all))
        h_span_db = float(H_all[pk_idx] - H_all[tr_idx])
        improv_p50 = round(100.0 * (p50_s_va - p50_j_va) / max(p50_s_va, 1e-6), 1)
        improv_p90 = round(100.0 * (p90_s_va - p90_j_va) / max(p90_s_va, 1e-6), 1)

        rec = {
            "n_notes": note_id,
            "n_pitches": len(pitches_seen),
            "pitches": [nn(p) for p in pitches_seen],
            "val_err_source_only_p50_p90_db": [round(p50_s_va, 2), round(p90_s_va, 2)],
            "val_err_source_filter_p50_p90_db": [round(p50_j_va, 2), round(p90_j_va, 2)],
            "val_improv_p50_p90_pct": [improv_p50, improv_p90],
            "formant_span_db": round(h_span_db, 2),
            "formant_peak_hz": round(float(f_knots[pk_idx]), 1),
            "formant_peak_db": round(float(H_all[pk_idx]), 2),
            "formant_trough_hz": round(float(f_knots[tr_idx]), 1),
            "formant_trough_db": round(float(H_all[tr_idx]), 2),
            "H_curve": {f"{int(round(f_knots[i]))}Hz": round(float(H_all[i]), 1) for i in range(n_k)},
        }
        out[label] = rec
        print(f"  [{label}] notes={note_id} pitches={len(pitches_seen)} | Held-out Pitch Shape Err (p50 / p90 dB): Source-only={p50_s_va:.2f}/{p90_s_va:.2f} -> Source+Formant={p50_j_va:.2f}/{p90_j_va:.2f} ({improv_p50:+.1f}% / {improv_p90:+.1f}%)")
        print(f"    Recovered H_formant(f): span={h_span_db:.1f} dB | peak={f_knots[pk_idx]:.0f}Hz ({H_all[pk_idx]:+.1f}dB) | trough={f_knots[tr_idx]:.0f}Hz ({H_all[tr_idx]:+.1f}dB)")
    return out


def measure_m2_pair_physics(
    x_st: np.ndarray,
    sst: Dict[str, Any],
    p_lo: int,
    p_hi: int,
    ov_s: float,
    ov_e: float,
    a4_hz: float = 440.0,
) -> Dict[str, Any]:
    """Compute Synchrosqueezed Ridge Count (H1, H2, H3) + Semitone Beat-Frequency SNR + Stereo Phase."""
    sr = sst["sr"]
    f_lo = midi_to_hz(p_lo, a4_hz)
    f_hi = midi_to_hz(p_hi, a4_hz)
    df_beat = f_hi - f_lo

    times = sst["times"]
    fa = int(np.searchsorted(times, ov_s))
    fb = int(np.searchsorted(times, ov_e))
    df = sst["df"]

    ct_edges = np.linspace(-55.0, 155.0, 106)
    ct_centers = 0.5 * (ct_edges[:-1] + ct_edges[1:])

    def sst_profile_for_harm(k_h: int) -> Tuple[int, float, float, float, float, float]:
        f0_ref = k_h * f_lo
        if f0_ref * 1.12 > float(sst["freqs"][-1]) or fb <= fa + 1:
            return 0, 0.0, 0.0, 0.0, 0.0, 0.0
        f_a = f0_ref * (2.0 ** (-65.0 / 1200.0))
        f_b = f0_ref * (2.0 ** (+165.0 / 1200.0))
        b0 = max(1, int(math.floor(f_a / df)))
        b1 = min(sst["p_st"].shape[0] - 1, int(math.ceil(f_b / df)))
        if b1 <= b0:
            return 0, 0.0, 0.0, 0.0, 0.0, 0.0
        p_sub = sst["p_st"][b0 : b1 + 1, fa:fb].astype(np.float64)
        fi_sub = sst["f_inst"][b0 : b1 + 1, fa:fb].astype(np.float64)
        ct_sub = 1200.0 * np.log2(np.maximum(fi_sub, 1.0) / f0_ref)
        m_ok = (ct_sub >= -55.0) & (ct_sub <= 155.0)
        if not np.any(m_ok):
            return 0, 0.0, 0.0, 0.0, 0.0, 0.0
        hist, _ = np.histogram(ct_sub[m_ok], bins=ct_edges, weights=p_sub[m_ok])
        kern = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        h_sm = np.convolve(hist, kern, mode="same")
        pk_all = float(np.max(h_sm))
        if pk_all <= 1e-24:
            return 0, 0.0, 0.0, 0.0, 0.0, 0.0
        m_lo = (ct_centers >= -42.0) & (ct_centers <= 42.0)
        m_hi = (ct_centers >= 58.0) & (ct_centers <= 142.0)
        pk_lo_i = int(np.where(m_lo)[0][np.argmax(h_sm[m_lo])])
        pk_hi_i = int(np.where(m_hi)[0][np.argmax(h_sm[m_hi])])
        pk_lo = float(h_sm[pk_lo_i])
        pk_hi = float(h_sm[pk_hi_i])
        c_lo = float(ct_centers[pk_lo_i])
        c_hi = float(ct_centers[pk_hi_i])
        sep_ct = c_hi - c_lo
        weaker_db = float(10.0 * math.log10((min(pk_lo, pk_hi) + 1e-24) / (max(pk_lo, pk_hi) + 1e-24)))
        if pk_hi_i > pk_lo_i + 2:
            v_min = float(np.min(h_sm[pk_lo_i + 1 : pk_hi_i]))
            valley_db = float(10.0 * math.log10((min(pk_lo, pk_hi) + 1e-24) / (v_min + 1e-24)))
        else:
            valley_db = 0.0
        n_r = 2 if (weaker_db >= -14.0 and sep_ct >= 62.0 and valley_db >= 3.5) else 1
        in_lo_f = np.sum(p_sub * ((ct_sub >= c_lo - 24.0) & (ct_sub <= c_lo + 24.0)), axis=0)
        in_hi_f = np.sum(p_sub * ((ct_sub >= c_hi - 24.0) & (ct_sub <= c_hi + 24.0)), axis=0)
        # REDUCTION_OK: axis=overlap_frames | risk=brief_simultaneous_burst_vs_sustained_overlap | preserved=n_r_and_valley_db_reported_separately
        sim_frac = float(np.mean((in_lo_f > 0.05 * np.max(in_lo_f + in_hi_f + 1e-24)) & (in_hi_f > 0.05 * np.max(in_lo_f + in_hi_f + 1e-24))))
        return n_r, round(sep_ct, 1), round(weaker_db, 1), round(valley_db, 1), round(sim_frac, 2), round(c_lo, 1)

    r1 = sst_profile_for_harm(1)
    r2 = sst_profile_for_harm(2)
    r3 = sst_profile_for_harm(3)

    beat_snr_db = -99.0
    s0 = max(0, int(round(ov_s * sr)))
    s1 = min(len(x_st), int(round(ov_e * sr)))
    if df_beat >= 9.0 and (s1 - s0) >= int(0.18 * sr):
        seg = x_st[s0:s1]
        bp_lo = max(20.0, f_lo * (2.0 ** (-45.0 / 1200.0))) / (0.5 * sr)
        bp_hi = min(0.95, f_hi * (2.0 ** (+45.0 / 1200.0)) / (0.5 * sr))
        if bp_hi > bp_lo + 1e-4:
            try:
                b, a = butter(3, [bp_lo, bp_hi], btype="band")
                best_snr = -99.0
                for sig in (seg[:, 0], seg[:, 1], 0.5 * (seg[:, 0] + seg[:, 1])):
                    y_bp = filtfilt(b, a, sig.astype(np.float64))
                    env = np.abs(hilbert(y_bp)) ** 2
                    # REDUCTION_OK: axis=envelope_dc_removal | risk=dc_leakage_into_beat_fft | preserved=raw_bandpass_energy_in_sst_profile
                    env = env - float(np.mean(env))
                    step = 64
                    e_dec = env[::step]
                    if len(e_dec) < 32:
                        continue
                    sr_e = float(sr) / float(step)
                    nfft_e = max(256, 1 << int(math.ceil(math.log2(len(e_dec) * 2))))
                    win_e = np.hanning(len(e_dec))
                    spec_e = np.abs(np.fft.rfft(e_dec * win_e, n=nfft_e)) ** 2
                    fr_e = np.fft.rfftfreq(nfft_e, 1.0 / sr_e)
                    m_sig = (fr_e >= df_beat * 0.80) & (fr_e <= df_beat * 1.20)
                    m_bg = ((fr_e >= max(5.5, df_beat * 0.45)) & (fr_e < df_beat * 0.72)) | ((fr_e > df_beat * 1.28) & (fr_e <= df_beat * 1.85))
                    if np.any(m_sig) and np.sum(m_bg) >= 4:
                        pk_s = float(np.max(spec_e[m_sig]))
                        bg_p50 = float(np.percentile(spec_e[m_bg], 50))
                        snr = float(10.0 * math.log10((pk_s + 1e-24) / (bg_p50 + 1e-24)))
                        if snr > best_snr:
                            best_snr = snr
                beat_snr_db = round(best_snr, 1)
            except Exception:
                beat_snr_db = -99.0

    tun_st = 12.0 * math.log2(a4_hz / 440.0)
    h_lo_g, s_lo_g, _ = amp._nb_own_stem_peak_and_snr_db(x_st, sr, p_lo, ov_s, ov_e, tun_st, scan_cents=24.0, avoid_dir=+1)
    h_hi_g, s_hi_g, _ = amp._nb_own_stem_peak_and_snr_db(x_st, sr, p_hi, ov_s, ov_e, tun_st, scan_cents=24.0, avoid_dir=-1)
    g14_both_real = (
        h_lo_g > -62.0 and h_hi_g > -62.0
        and s_lo_g >= 7.0 and s_hi_g >= 7.0
        and abs(h_lo_g - h_hi_g) <= 16.0
    )

    return {
        "t": round(ov_s, 3),
        "ov_s": round(ov_e - ov_s, 3),
        "pair": f"{nn(p_lo)}+{nn(p_hi)}",
        "p_lo": p_lo,
        "df_beat": round(df_beat, 1),
        "g14_both_real": bool(g14_both_real),
        "g14_snr": (round(s_lo_g, 1), round(s_hi_g, 1)),
        "h1": {"n_r": r1[0], "sep": r1[1], "wk_db": r1[2], "val_db": r1[3], "sim": r1[4], "c_lo": r1[5]},
        "h2": {"n_r": r2[0], "sep": r2[1], "wk_db": r2[2], "val_db": r2[3], "sim": r2[4], "c_lo": r2[5]},
        "h3": {"n_r": r3[0], "sep": r3[1], "wk_db": r3[2], "val_db": r3[3], "sim": r3[4], "c_lo": r3[5]},
        "beat_snr_db": beat_snr_db,
        "any_2_ridges": bool(r1[0] == 2 or r2[0] == 2 or r3[0] == 2),
        "h1_and_h2_2_ridges": bool(r1[0] == 2 and r2[0] == 2),
    }


def run_probe_c_chorused_m2_and_missing() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PROBE C: SYNCHROSQUEEZED RIDGE COUNT + SEMITONE BEAT-FREQ ON CHORUSED m2 & CONTROLS")
    print("=" * 78)
    out = {}
    for label, wav_rel, mid_rel, a4_hz in [
        ("Girl_11_chorus_polysynth", "handoff_the_internet_girl_macro4/stems_wet/11_other_chorus_polysynth.wav", "handoff_the_internet_girl_macro4/midi/tracks/06_other_chorus_polysynth.mid", 440.0),
        ("NotFair_07_rhodes_CTRL", "handoff_not_fair_real_v6/stems_wet/07_piano_rhodes_ep.wav", "handoff_not_fair_real_v6/midi/tracks/04_piano_rhodes_ep.mid", 440.0 * (2.0 ** (41.6 / 1200.0))),
        ("Lady_06_rhodes_CTRL", "handoff_d_angelo_lady_v6/stems_wet/06_piano_rhodes_ep.wav", "handoff_d_angelo_lady_v6/midi/tracks/03_piano_rhodes_ep.mid", 440.0),
    ]:
        x, sr = load_stereo(SMP_ROOT / wav_rel)
        notes = read_notes(SMP_ROOT / mid_rel)
        sst = compute_sst_stft(x, sr)
        notes_s = sorted(notes, key=lambda n: (n["start"], n["pitch"]))
        m2_rows = []
        seen = set()
        for i, n1 in enumerate(notes_s):
            for j in range(i + 1, min(len(notes_s), i + 40)):
                n2 = notes_s[j]
                if n2["start"] >= n1["end"] - 0.05:
                    break
                if abs(int(n1["pitch"]) - int(n2["pitch"])) != 1:
                    continue
                p_lo = min(int(n1["pitch"]), int(n2["pitch"]))
                p_hi = p_lo + 1
                ov_s = max(float(n1["start"]), float(n2["start"]))
                ov_e = min(float(n1["end"]), float(n2["end"]))
                if ov_e - ov_s < 0.06:
                    continue
                key = (p_lo, round(ov_s, 2))
                if key in seen:
                    continue
                seen.add(key)
                m2_rows.append(measure_m2_pair_physics(x, sst, p_lo, p_hi, ov_s, ov_e, a4_hz))

        real_r = [r for r in m2_rows if r["g14_both_real"]]
        ghost_r = [r for r in m2_rows if not r["g14_both_real"]]

        def summarize(grp: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not grp:
                return {"n": 0}
            b_valid = [r["beat_snr_db"] for r in grp if r["beat_snr_db"] > -50.0]
            return {
                "n": len(grp),
                "h1_2r_pct": round(100.0 * sum(r["h1"]["n_r"] == 2 for r in grp) / len(grp), 1),
                "h2_2r_pct": round(100.0 * sum(r["h2"]["n_r"] == 2 for r in grp) / len(grp), 1),
                "any_2r_pct": round(100.0 * sum(r["any_2_ridges"] for r in grp) / len(grp), 1),
                "h1_val_p50": round(float(np.percentile([r["h1"]["val_db"] for r in grp], 50)), 1),
                "h2_val_p50": round(float(np.percentile([r["h2"]["val_db"] for r in grp], 50)), 1),
                "beat_n": len(b_valid),
                "beat_p50_db": round(float(np.percentile(b_valid, 50)), 1) if b_valid else None,
                "beat_ge8_pct": round(100.0 * sum(b >= 8.0 for b in b_valid) / max(1, len(b_valid)), 1) if b_valid else None,
            }

        ghost_but_2r = [r for r in ghost_r if r["h1"]["n_r"] == 2 and (r["h2"]["n_r"] == 2 or r["beat_snr_db"] >= 8.0)]
        ghost_1r_confirmed = [r for r in ghost_r if not r["any_2_ridges"]]
        rec = {
            "n_m2_pairs": len(m2_rows),
            "g14_real_summary": summarize(real_r),
            "g14_ghost_summary": summarize(ghost_r),
            "ghost_confirmed_1ridge": len(ghost_1r_confirmed),
            "ghost_rescued_as_true_2ridge_chorus": len(ghost_but_2r),
            "sample_real": real_r[:5],
            "sample_ghost": ghost_r[:8],
            "sample_ghost_2r": ghost_but_2r[:5],
        }
        out[label] = rec
        print(f"\n  [{label}] total m2 pairs={len(m2_rows)} (g14_real={len(real_r)}, g14_ghost={len(ghost_r)})")
        print(f"    g14_REAL  group: {rec['g14_real_summary']}")
        print(f"    g14_GHOST group: {rec['g14_ghost_summary']}")
        print(f"    Of g14_GHOST: confirmed 1-ridge ghost={len(ghost_1r_confirmed)} | 2-ridge+beat TRUE chorused rub={len(ghost_but_2r)}")
        for sp in ghost_r[:5]:
            print(f"      GHOST t={sp['t']:6.2f}s {sp['pair']:8s} | H1(nr={sp['h1']['n_r']},sep={sp['h1']['sep']},val={sp['h1']['val_db']}dB,wk={sp['h1']['wk_db']}dB) | H2(nr={sp['h2']['n_r']},val={sp['h2']['val_db']}dB) | beat={sp['beat_snr_db']}dB | g14_snr={sp['g14_snr']}")
        for sp in real_r[:3]:
            print(f"      REAL  t={sp['t']:6.2f}s {sp['pair']:8s} | H1(nr={sp['h1']['n_r']},sep={sp['h1']['sep']},val={sp['h1']['val_db']}dB,wk={sp['h1']['wk_db']}dB) | H2(nr={sp['h2']['n_r']},val={sp['h2']['val_db']}dB) | beat={sp['beat_snr_db']}dB | g14_snr={sp['g14_snr']}")

    print("\n  --- GIRL 11 MISSING-TONE DIAGNOSTIC (27.0-31.0s & 148.0-156.0s) ---")
    x11, sr11 = load_stereo(SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/11_other_chorus_polysynth.wav")
    notes11 = read_notes(SMP_ROOT / "handoff_the_internet_girl_macro4/midi/tracks/06_other_chorus_polysynth.mid")
    sst11 = compute_sst_stft(x11, sr11)
    miss_diag = {}
    for w_lbl, ta, tb in [("27.0-31.0s", 27.0, 31.0), ("148.0-156.0s", 148.0, 156.0)]:
        w_notes = [n for n in notes11 if n["start"] < tb and n["end"] > ta]
        midi_pitches = sorted(set(int(n["pitch"]) for n in w_notes))
        fa = int(np.searchsorted(sst11["times"], ta))
        fb = int(np.searchsorted(sst11["times"], tb))
        b0 = int(math.floor(130.0 / sst11["df"]))
        b1 = int(math.ceil(1200.0 / sst11["df"]))
        p_sub = sst11["p_st"][b0 : b1 + 1, fa:fb].astype(np.float64)
        fi_sub = sst11["f_inst"][b0 : b1 + 1, fa:fb].astype(np.float64)
        mf_sub = 69.0 + 12.0 * np.log2(np.maximum(fi_sub, 1.0) / 440.0)
        pc_rows = []
        for m in range(48, 86):
            mm = (mf_sub >= m - 0.45) & (mf_sub <= m + 0.45)
            w_m = p_sub * mm
            tot = float(np.sum(w_m))
            if tot <= 1e-24:
                continue
            ct_m = float(np.sum(w_m * ((mf_sub - m) * 100.0)) / tot)
            pc_rows.append((tot, m, round(ct_m, 1)))
        pc_rows.sort(reverse=True)
        top_tot = pc_rows[0][0] if pc_rows else 1.0
        top_audio = [(nn(m), round(10.0 * math.log10(tot / top_tot), 1), ct_m, m in midi_pitches) for tot, m, ct_m in pc_rows[:12]]
        miss_diag[w_lbl] = {"midi_pitches": [nn(m) for m in midi_pitches], "top_audio_sst": top_audio}
        print(f"    Window {w_lbl}:")
        print(f"      MIDI pitches present: {[nn(m) for m in midi_pitches]}")
        print(f"      Top SST audio peaks (note, rel_dB, cent_off, in_MIDI): {top_audio[:10]}")
    out["girl_11_missing_diag"] = miss_diag
    return out


def main() -> None:
    t0 = time.perf_counter()
    results = {}
    results["probe_0"] = run_probe_0_c9cc209_baseline()

    print("\n" + "=" * 78)
    print("PROBE A: COMMON-FATE HARMONIC CENT-LOCK + ENVELOPE CO-MODULATION")
    print("=" * 78)
    results["probe_a"] = {
        "Girl_09_lead_hook": analyze_overtone_pairs_for_stem(
            "Girl_09_lead_hook",
            SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav",
            SMP_ROOT / "handoff_the_internet_girl_macro4/midi/tracks/04_other_lead_hook.mid",
            a4_hz=440.0,
        ),
        "NotFair_07_rhodes_CTRL": analyze_overtone_pairs_for_stem(
            "NotFair_07_rhodes_CTRL",
            SMP_ROOT / "handoff_not_fair_real_v6/stems_wet/07_piano_rhodes_ep.wav",
            SMP_ROOT / "handoff_not_fair_real_v6/midi/tracks/04_piano_rhodes_ep.mid",
            a4_hz=440.0 * (2.0 ** (41.6 / 1200.0)),
        ),
        "Lady_06_rhodes_CTRL": analyze_overtone_pairs_for_stem(
            "Lady_06_rhodes_CTRL",
            SMP_ROOT / "handoff_d_angelo_lady_v6/stems_wet/06_piano_rhodes_ep.wav",
            SMP_ROOT / "handoff_d_angelo_lady_v6/midi/tracks/03_piano_rhodes_ep.mid",
            a4_hz=440.0,
        ),
    }

    results["probe_b"] = run_probe_b_source_filter_deconv()
    results["probe_c"] = run_probe_c_chorused_m2_and_missing()

    out_p = Path(__file__).resolve().parent / "g08_math_abc_probe_results.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON results to {out_p} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
