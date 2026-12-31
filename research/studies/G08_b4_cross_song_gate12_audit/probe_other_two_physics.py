#!/usr/bin/env python3
"""Read-only 3-second physics probe distinguishing:
  Issue #1 (`10_other_warm_pad`): H1a (common-mode pitch bend / LFO vibrato) vs
      H1b (static symmetric MicroPitch detune FWHM) vs H1c (independent voice portamento / chromatic chords).
  Issue #2 (`09_other_lead_hook`): H2a (fixed HPF + formant tilt exceeding DDSP EQ clamp) vs
      H2b (multi-instrument / per-pitch harmonic mismatch) vs H2c (dry patch filter cutoff).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

DOT_ROOT = Path(__file__).resolve().parents[4]
ASS_ROOT = DOT_ROOT / "agent-sound-search"
SMP_ROOT = DOT_ROOT / "soul-midi-pipeline"
if str(ASS_ROOT) not in sys.path:
    sys.path.insert(0, str(ASS_ROOT))

import numpy as np
import soundfile as sf

import audio_diagnostics_pro as adp
import fx_chain_inverter as fxi

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def nn(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def probe_warm_pad_pitch_motion() -> None:
    print("=== PROBE 1: `10_other_warm_pad` (55.0-64.0s) PITCH TRAJECTORY & FWHM ===", flush=True)
    wp = SMP_ROOT / "handoff_the_internet_girl_macro4" / "stems_wet" / "10_other_warm_pad.wav"
    x, sr = sf.read(str(wp), dtype="float32", always_2d=True)
    seg = x[int(55.0 * sr) : int(64.0 * sr)]
    mono = 0.5 * (seg[:, 0] + seg[:, 1])

    # 1. Check what `fx_chain_inverter`'s own FWHM detector measures on `10_other_warm_pad`!
    try:
        spr = fxi._measure_harmonic_pitch_spread_ct(x, sr)
    except Exception as e:
        spr = {"err": str(e)}
    print("  fx_chain_inverter FWHM measurement (full stem):", spr, flush=True)

    # 2. High-res STFT (`nfft=16384`, `win=4096`, `hop=1102` = 25ms) frame-by-frame peak tracking
    nfft, win_n, hop_n = 16384, 4096, int(round(0.025 * sr))
    hann = np.hanning(win_n).astype(np.float32)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    df = float(sr) / float(nfft)
    n_fr = 1 + (len(seg) - win_n) // hop_n
    # Compute stereo power spectrum per frame in [180 Hz, 1200 Hz]
    b_lo = int(math.floor(180.0 / df))
    b_hi = int(math.ceil(1200.0 / df))
    f_band = freqs[b_lo : b_hi + 1]

    print("  Frame-by-frame top 5 spectral peaks (every 200ms, 55.2s..63.0s) with exact cents offset from nearest MIDI:", flush=True)
    # Also measure pairwise cent-shift correlation across active chord tones within each 1.2s chord hold!
    peak_series = []
    for fi in range(0, n_fr):
        t_s = 55.0 + (fi * hop_n + win_n * 0.5) / float(sr)
        s0 = fi * hop_n
        pL = np.abs(np.fft.rfft(seg[s0 : s0 + win_n, 0] * hann, n=nfft)) ** 2
        pR = np.abs(np.fft.rfft(seg[s0 : s0 + win_n, 1] * hann, n=nfft)) ** 2
        p_st = 0.5 * (pL + pR)
        band = p_st[b_lo : b_hi + 1]
        # Find local maxima separated by >= 18 Hz (~0.6 st at 500 Hz)
        loc = []
        for k in range(1, len(band) - 1):
            if band[k] > band[k - 1] and band[k] >= band[k + 1] and band[k] > 1e-10:
                # parabolic log-power interpolation
                y0, y1, y2 = math.log(band[k - 1] + 1e-20), math.log(band[k] + 1e-20), math.log(band[k + 1] + 1e-20)
                den = (y0 - 2.0 * y1 + y2)
                dk = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
                fk = float(f_band[k]) + float(np.clip(dk, -0.5, 0.5)) * df
                loc.append((float(band[k]), fk))
        loc.sort(reverse=True)
        picked = []
        for pw, fk in loc:
            if all(abs(1200.0 * math.log2(fk / pf)) >= 75.0 for _, pf in picked):
                picked.append((pw, fk))
            if len(picked) >= 6:
                break
        if not picked:
            continue
        p_top = picked[0][0]
        p_list = []
        for pw, fk in picked:
            db_rel = 10.0 * math.log10(max(pw, 1e-20) / max(p_top, 1e-20))
            if db_rel < -14.0:
                continue
            mf = 69.0 + 12.0 * math.log2(fk / 440.0)
            mi = int(round(mf))
            ct = (mf - mi) * 100.0
            p_list.append((mi, round(ct, 1), round(db_rel, 1), round(fk, 1)))
        peak_series.append((round(t_s, 3), p_list))
        if fi % 8 == 0 and 55.2 <= t_s <= 63.0:
            s_p = ", ".join(f"{nn(m)}({ct:+.0f}ct,{db:.0f}dB)" for m, ct, db, _ in sorted(p_list)[:5])
            print(f"    t={t_s:5.2f}s: {s_p}", flush=True)

    # Measure common-mode vs differential cents motion inside steady holds (55.5-57.0s, 57.3-58.2s, 58.5-59.6s, 60.2-61.2s)
    print("\n  Common-mode vs differential cents motion across sustained holds:", flush=True)
    for w_lbl, ta, tb in [("Chord1 55.5-57.0s", 55.5, 57.0), ("Chord2 57.3-58.2s", 57.3, 58.2), ("Chord3 58.5-59.6s", 58.5, 59.6), ("Chord4 60.2-61.2s", 60.2, 61.2)]:
        by_m = {}
        for ts, pl in peak_series:
            if ta <= ts <= tb:
                for m, ct, db, _ in pl:
                    by_m.setdefault(m, []).append((ts, ct))
        tracks = {m: pts for m, pts in by_m.items() if len(pts) >= 12}
        print(f"    {w_lbl}:", flush=True)
        for m in sorted(tracks):
            pts = tracks[m]
            cts = [c for _, c in pts]
            t_start_c = sum(cts[:4]) / 4.0
            t_end_c = sum(cts[-4:]) / 4.0
            print(f"      {nn(m):4s} (n={len(cts):2d}): min={min(cts):+5.1f}ct max={max(cts):+5.1f}ct span={max(cts)-min(cts):5.1f}ct start->end={t_start_c:+5.1f}->{t_end_c:+5.1f}ct", flush=True)


def probe_horn_spectral_envelope() -> None:
    print("\n=== PROBE 2: `09_other_lead_hook` (3.0-11.0s) PER-NOTE H1..H4 & BAND ENVELOPE ===", flush=True)
    wp = SMP_ROOT / "handoff_the_internet_girl_macro4" / "stems_wet" / "09_other_lead_hook.wav"
    x, sr = sf.read(str(wp), dtype="float32", always_2d=True)
    nfft = 16384
    df = float(sr) / float(nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)

    # Check specific clean note spans observed in #3B log (`G4`, `A4`, `Bb4`, `C6`)
    spans = [
        ("G4_3.25-3.85s", 67, 3.25, 3.85),
        ("A4_3.93-4.08s", 69, 3.93, 4.08),
        ("Bb4_4.13-4.24s", 70, 4.13, 4.24),
        ("A4_4.70-4.84s", 69, 4.70, 4.84),
        ("Bb4_4.88-5.04s", 70, 4.88, 5.04),
        ("A4_5.07-5.19s", 69, 5.07, 5.19),
        ("A4_5.44-5.57s", 69, 5.44, 5.57),
        ("Bb4_5.62-5.76s", 70, 5.62, 5.76),
        ("C6_6.00-6.15s", 84, 6.00, 6.15),
        ("G4_6.55-7.10s", 67, 6.55, 7.10),
    ]
    for lbl, m, t0, t1 in spans:
        seg = x[int(t0 * sr) : int(t1 * sr)]
        if len(seg) < 512:
            continue
        win = np.hanning(len(seg)).astype(np.float32)
        pL = np.abs(np.fft.rfft(seg[:, 0] * win, n=nfft)) ** 2
        pR = np.abs(np.fft.rfft(seg[:, 1] * win, n=nfft)) ** 2
        p_st = 0.5 * (pL + pR)
        f0 = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
        hs = []
        for k in (1, 2, 3, 4, 5):
            fk = k * f0
            b0 = max(1, int(math.floor(fk * (2.0 ** (-35.0 / 1200.0)) / df)))
            b1 = min(len(freqs) - 1, int(math.ceil(fk * (2.0 ** (+35.0 / 1200.0)) / df)))
            pk = float(np.max(p_st[b0 : b1 + 1])) if b1 >= b0 else 1e-20
            hs.append(10.0 * math.log10(max(pk, 1e-20)))
        h_max = max(hs)
        rel = [round(h - h_max, 1) for h in hs]
        print(f"  {lbl:18s} (f0={f0:6.1f}Hz): H1..H5 rel max = {rel} dB | H2-H1={hs[1]-hs[0]:+5.1f}dB, H3-H1={hs[2]-hs[0]:+5.1f}dB", flush=True)

    # Global active PSD in octave/Bark bands for `09_other_lead_hook`
    bands = [(100, 250), (250, 400), (400, 550), (550, 800), (800, 1100), (1100, 1600), (1600, 2400), (2400, 4000), (4000, 8000)]
    seg_all = x[int(3.0 * sr) : int(30.0 * sr)]
    hop = 2048
    n_fr = max(1, (len(seg_all) - 4096) // hop)
    w4 = np.hanning(4096).astype(np.float32)
    f4 = np.fft.rfftfreq(4096, 1.0 / sr)
    acc = np.zeros(len(f4), dtype=np.float64)
    for i in range(n_fr):
        s0 = i * hop
        sl = seg_all[s0 : s0 + 4096]
        acc += 0.5 * (np.abs(np.fft.rfft(sl[:, 0] * w4)) ** 2 + np.abs(np.fft.rfft(sl[:, 1] * w4)) ** 2)
    b_dbs = []
    for fa, fb in bands:
        msk = (f4 >= fa) & (f4 < fb)
        b_dbs.append((f"{fa}-{fb}Hz", 10.0 * math.log10(max(float(np.sum(acc[msk])), 1e-20))))
    mx = max(v for _, v in b_dbs)
    print("  09_other_lead_hook (3-30s) band energy rel peak:", ", ".join(f"{k}:{v-mx:+.1f}dB" for k, v in b_dbs), flush=True)


if __name__ == "__main__":
    probe_warm_pad_pitch_motion()
    probe_horn_spectral_envelope()
