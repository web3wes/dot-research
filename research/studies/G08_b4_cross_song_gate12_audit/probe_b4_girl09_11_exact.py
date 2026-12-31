#!/usr/bin/env python3
"""Focused read-only probe on ACTUAL `b4_tier2_zeeman` (`v6_survival_bond`) outputs for Girl 09 & Girl 11:
  1. Decodes `Girl 09` (0-25s, 144-164s) and `Girl 11` (24-44s, 144-164s) with `b4_tier2_zeeman` + `v6_survival_bond`.
  2. Measures EXACTLY what `c9cc209` `prune_acoustic_midi_ghosts` keeps vs prunes (especially `pruned_dead_f0`
     on Harmon-muted `Girl 09` when `p+19` is missing from `p_to_idx`!).
  3. Prints unreduced 10-cent spectral profiles of `Girl 09` high notes (`A5/C6/E6`) and `Girl 11` `m2` pairs
     so we see exact physical ground truth before touching any production code.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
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

import audio_midi_pro as amp
import hybrid_b4_step3_bridge as b4b

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def nn(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def midi_to_hz(m: float, a4: float = 440.0) -> float:
    return float(a4 * (2.0 ** ((float(m) - 69.0) / 12.0)))


def exact_dft_profile_db(
    x_st: np.ndarray, sr: int, f_ref: float, t0: float, t1: float, ct_grid: np.ndarray
) -> np.ndarray:
    """Exact Hann-windowed stereo power DFT evaluated directly at every cent offset in `ct_grid`."""
    s0 = max(0, int(round(t0 * sr)))
    s1 = min(len(x_st), int(round(t1 * sr)))
    seg = x_st[s0:s1]
    n = len(seg)
    if n < 256:
        return np.full(len(ct_grid), -120.0, dtype=np.float64)
    win = np.hanning(n).astype(np.float64)
    w_sum = float(np.sum(win)) + 1e-12
    xl = seg[:, 0].astype(np.float64) * win
    xr = seg[:, 1].astype(np.float64) * win
    t_ax = np.arange(n, dtype=np.float64) / float(sr)
    out = np.empty(len(ct_grid), dtype=np.float64)
    for idx, ct in enumerate(ct_grid):
        f = f_ref * (2.0 ** (float(ct) / 1200.0))
        ang = -2.0 * math.pi * f * t_ax
        c, s = np.cos(ang), np.sin(ang)
        rl = float(np.dot(xl, c)) / w_sum
        il = float(np.dot(xl, s)) / w_sum
        rr = float(np.dot(xr, c)) / w_sum
        ir = float(np.dot(xr, s)) / w_sum
        p = 0.5 * (rl * rl + il * il + rr * rr + ir * ir)
        out[idx] = 10.0 * math.log10(p + 1e-24)
    return out


def decode_clip_b4(wav_path: Path, t_start: float, t_end: float, stem_key: str) -> Tuple[np.ndarray, int, List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    x, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    seg = x[int(t_start * sr) : int(t_end * sr), :2].copy()
    with tempfile.TemporaryDirectory() as td:
        out_raw = Path(td) / f"{stem_key}_raw.mid"
        out_hyg = Path(td) / f"{stem_key}_hyg.mid"
        b4b.transcribe_melodic_stem_to_b4_midi(
            seg, out_raw, sr=sr, stem_key=stem_key, is_bass=False,
            apply_hygiene=False, b4_model_variant="b4_tier2_zeeman", b4_decode_mode="v6_survival_bond",
        )
        raw_notes, _, _ = amp.parse_midi_notes(out_raw)
        hyg_notes, hyg_stats = amp.prune_acoustic_midi_ghosts(raw_notes, seg, sr=sr, is_bass=False)
    return seg, sr, raw_notes, hyg_notes, hyg_stats


def main() -> None:
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}

    # 1. GIRL 09_other_lead_hook (0-25s)
    print("=" * 78)
    print("PART 1: GIRL 09_other_lead_hook (0.0-25.0s) — ACTUAL b4_tier2_zeeman + v6_survival_bond")
    print("=" * 78)
    w09 = SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav"
    seg09, sr09, raw09, hyg09, st09 = decode_clip_b4(w09, 0.0, 25.0, "09_other_lead_hook")
    print(f"  raw={len(raw09)} -> hyg={len(hyg09)} | stats={st09}")
    raw09_by_p: Dict[str, int] = {}
    hyg09_by_p: Dict[str, int] = {}
    for n in raw09:
        raw09_by_p[nn(n["pitch"])] = raw09_by_p.get(nn(n["pitch"]), 0) + 1
    for n in hyg09:
        hyg09_by_p[nn(n["pitch"])] = hyg09_by_p.get(nn(n["pitch"]), 0) + 1
    print("  Pitch histogram RAW:", sorted(raw09_by_p.items(), key=lambda kv: -kv[1]))
    print("  Pitch histogram HYG:", sorted(hyg09_by_p.items(), key=lambda kv: -kv[1]))

    # Inspect which RAW notes were pruned by hygiene (and check H1/H2/H3 in audio!)
    hyg_keys = {(n["pitch"], round(n["start"], 2)) for n in hyg09}
    pruned09 = [n for n in raw09 if (n["pitch"], round(n["start"], 2)) not in hyg_keys]
    print(f"\n  Sample RAW notes PRUNED by c9cc209 hygiene ({len(pruned09)} total, first 12):")
    for n in pruned09[:12]:
        p, s, e = int(n["pitch"]), float(n["start"]), float(n["end"])
        h1, s1, pk = amp._nb_own_stem_peak_and_snr_db(seg09, sr09, p, s, e, 0.0, scan_cents=24.0)
        h2, s2, _ = amp._nb_own_stem_peak_and_snr_db(seg09, sr09, p + 12, s, e, 0.0, scan_cents=24.0)
        h3, s3, _ = amp._nb_own_stem_peak_and_snr_db(seg09, sr09, p + 19, s, e, 0.0, scan_cents=24.0)
        print(f"    PRUNED {nn(p):4s} [{s:5.2f}-{e:5.2f}s] | H1={h1:5.1f}dB(snr={s1:4.1f}) H2={h2:5.1f}dB(snr={s2:4.1f}) H3={h3:5.1f}dB(snr={s3:4.1f}) stemPk={pk:5.1f}dB")

    # Inspect ALL kept high notes >= MIDI 76 (E5) on Girl 09 (0-25s) and check their audio sub-harmonics!
    hi09 = [n for n in hyg09 if int(n["pitch"]) >= 76]
    print(f"\n  ALL KEPT high notes >= E5 on Girl 09 (0-25s): {len(hi09)} notes (first 15):")
    for n in hi09[:15]:
        p, s, e = int(n["pitch"]), float(n["start"]), float(n["end"])
        h0, s0, pk = amp._nb_own_stem_peak_and_snr_db(seg09, sr09, p, s, e, 0.0, scan_cents=24.0)
        # Check f/2 (p-12), f/3 (p-19), f/4 (p-24), and 2*f (p+12)
        h_o, s_o, _ = amp._nb_own_stem_peak_and_snr_db(seg09, sr09, p - 12, s, e, 0.0, scan_cents=24.0)
        h_t, s_t, _ = amp._nb_own_stem_peak_and_snr_db(seg09, sr09, p - 19, s, e, 0.0, scan_cents=24.0)
        h_up, s_up, _ = amp._nb_own_stem_peak_and_snr_db(seg09, sr09, p + 12, s, e, 0.0, scan_cents=24.0)
        print(f"    KEPT_HI {nn(p):4s} [{s:5.2f}-{e:5.2f}s] | self={h0:5.1f}(snr={s0:4.1f}) | p-12({nn(p-12)})={h_o:5.1f}(snr={s_o:4.1f}) | p-19({nn(p-19)})={h_t:5.1f}(snr={s_t:4.1f}) | p+12={h_up:5.1f}(snr={s_up:4.1f})")

    # 2. GIRL 11_other_chorus_polysynth (24-44s)
    print("\n" + "=" * 78)
    print("PART 2: GIRL 11_other_chorus_polysynth (24.0-44.0s) — ACTUAL b4_tier2_zeeman + v6_survival_bond")
    print("=" * 78)
    w11 = SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/11_other_chorus_polysynth.wav"
    seg11, sr11, raw11, hyg11, st11 = decode_clip_b4(w11, 24.0, 44.0, "11_other_chorus_polysynth")
    print(f"  raw={len(raw11)} -> hyg={len(hyg11)} | stats={st11}")

    # Check Dry-VST H1 missing tones window: [27.0-31.0s] -> clip local [3.0-7.0s]
    print("\n  Notes active during [27.0-31.0s] (clip local 3.0-7.0s):")
    for tag, nlist in [("RAW_B4", raw11), ("HYG_c9cc209", hyg11)]:
        act = sorted(set(nn(n["pitch"]) for n in nlist if n["start"] < 7.0 and n["end"] > 3.0))
        print(f"    {tag:12s}: {act}")

    # Inspect ALL simultaneous m2 pairs surviving HYG_c9cc209 on Girl 11 (24-44s) with UNREDUCED 20-ct DFT profile!
    ct_grid = np.array([-40, -20, 0, 20, 40, 50, 60, 80, 100, 120, 140], dtype=np.float64)
    ns11 = sorted(hyg11, key=lambda n: (n["start"], n["pitch"]))
    m2_list = []
    seen = set()
    for i, n1 in enumerate(ns11):
        for j in range(i + 1, min(len(ns11), i + 30)):
            n2 = ns11[j]
            if n2["start"] >= n1["end"] - 0.05:
                break
            if abs(int(n1["pitch"]) - int(n2["pitch"])) != 1:
                continue
            p_lo = min(int(n1["pitch"]), int(n2["pitch"]))
            ov_s = max(float(n1["start"]), float(n2["start"]))
            ov_e = min(float(n1["end"]), float(n2["end"]))
            if ov_e - ov_s < 0.06:
                continue
            k_id = (p_lo, round(ov_s, 2))
            if k_id in seen:
                continue
            seen.add(k_id)
            m2_list.append((p_lo, ov_s, ov_e, abs(float(n1["start"]) - float(n2["start"]))))

    print(f"\n  Surviving HYG_c9cc209 m2 pairs in 24-44s: {len(m2_list)} (showing up to 14 with exact 20-ct DFT profile):")
    print("    ct_grid = [-40, -20,   0, +20, +40, +50, +60, +80,+100,+120,+140]  (0=p_lo, +100=p_hi)")
    pair_records = []
    for p_lo, ov_s, ov_e, dt_on in m2_list[:14]:
        f_lo = midi_to_hz(p_lo)
        prof1 = exact_dft_profile_db(seg11, sr11, f_lo, ov_s, ov_e, ct_grid)
        prof2 = exact_dft_profile_db(seg11, sr11, 2.0 * f_lo, ov_s, ov_e, ct_grid)
        pk1 = float(np.max(prof1))
        rel1 = [round(float(v - pk1), 1) for v in prof1]
        pk2 = float(np.max(prof2))
        rel2 = [round(float(v - pk2), 1) for v in prof2]
        h_lo, s_lo, _ = amp._nb_own_stem_peak_and_snr_db(seg11, sr11, p_lo, ov_s, ov_e, 0.0, scan_cents=24.0, avoid_dir=+1)
        h_hi, s_hi, _ = amp._nb_own_stem_peak_and_snr_db(seg11, sr11, p_lo + 1, ov_s, ov_e, 0.0, scan_cents=24.0, avoid_dir=-1)
        # Check exact saddle dip at +50ct relative to weaker of (max[-20..+20], max[+80..+120])
        m_lo_pk = max(rel1[1], rel1[2], rel1[3])
        m_hi_pk = max(rel1[7], rel1[8], rel1[9])
        dip1 = min(m_lo_pk, m_hi_pk) - rel1[5]
        m2_lo_pk = max(rel2[1], rel2[2], rel2[3])
        m2_hi_pk = max(rel2[7], rel2[8], rel2[9])
        dip2 = min(m2_lo_pk, m2_hi_pk) - rel2[5]
        print(f"    t={24.0+ov_s:5.2f}s (dur={ov_e-ov_s:.2f}s, dt={dt_on*1000:3.0f}ms) {nn(p_lo)}+{nn(p_lo+1):3s} | g14_snr=({s_lo:4.1f},{s_hi:4.1f}) | dipH1={dip1:+5.1f} dipH2={dip2:+5.1f}")
        print(f"      H1 rel: {rel1}")
        print(f"      H2 rel: {rel2}")
        pair_records.append({
            "t_song": round(24.0 + ov_s, 3), "dur": round(ov_e - ov_s, 3), "pair": f"{nn(p_lo)}+{nn(p_lo+1)}",
            "g14_snr": [round(s_lo, 1), round(s_hi, 1)], "dipH1": round(dip1, 1), "dipH2": round(dip2, 1),
            "H1_rel": rel1, "H2_rel": rel2,
        })

    results["girl09_raw_vs_hyg"] = {"raw": len(raw09), "hyg": len(hyg09), "stats": st09, "raw_by_p": raw09_by_p, "hyg_by_p": hyg09_by_p}
    results["girl11_raw_vs_hyg"] = {"raw": len(raw11), "hyg": len(hyg11), "stats": st11, "n_m2_surv": len(m2_list), "m2_profiles": pair_records}
    out_p = Path(__file__).resolve().parent / "g08_b4_girl09_11_exact.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> {out_p}")


if __name__ == "__main__":
    main()
