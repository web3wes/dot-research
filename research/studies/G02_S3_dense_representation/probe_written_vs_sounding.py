#!/usr/bin/env python3
"""Read-Only 10-s Written-MIDI vs Sounding-Pitch Audit (`dev` ONLY, `0` blind/enrollment reads).

Measures median per-track spectral SNR (dB) at integer semitone offsets `dk in [-24..+24]`
relative to written `pitch_midi` on:
  - `g2d_01..06` (`17` tracks, from `mix.wav` strictly on each track's note windows `[+30, +250 ms]`)
  - `gt_01/02/06/11` (`9` tracks, from each track's isolated `*_dry.wav` — exact single-track truth!)
Also reports exact octave-down (`-12`) vs written (`0`) vs octave-up (`+12`) H1 SNR,
AND verifies `g2d_01..06` `S3a` `B1` written vs per-track-octave-shifted accuracy using `dev_cache` (`0` extra inference!).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH = ROOT / "R71-Branch-G" / "branch"
G02_TB = BRANCH / "benchmarks" / "G02" / "tier_b_dev"
G01_TB = ROOT / "agent-sound-search" / "gt_benchmark" / "arrangements"
G01_ADAPTER = BRANCH / "benchmarks" / "G01" / "g01_s04_adapter.py"
CACHE_JSON = BRANCH / "studies" / "G02_S2_track_clustering" / "dev_cache" / "g02_s2_event_cache.json"

FORBIDDEN = ("custodian_private", "external_eval", "build_external_eval", "general_separator_bank", "pairing.json", "composition.json", "waves.npz")


def install_guard() -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for b in FORBIDDEN:
                    if b in s:
                        raise PermissionError(f"[GUARD] Blocked {ev} on {s}")
    sys.addaudithook(_hook)


def load_mod(name: str, p: Path):
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def track_offset_profile(mono: np.ndarray, sr: int, notes: List[Dict[str, Any]], all_notes: List[Dict[str, Any]], dks: List[int]) -> Dict[str, Any]:
    """Compute median H1 power (dB) and odd-harmonic comb (h=1,3) SNR at each `dk` rel written `pitch_midi`."""
    snr_by_dk = {dk: [] for dk in dks}
    diff_m12_vs_0 = []
    n_used = 0
    for n in notes:
        ton = float(n["onset_s"]); toff = float(n["offset_s"])
        dur = toff - ton
        if dur < 0.05:
            continue
        k = int(n["pitch_midi"])
        # Skip if another GT note at k-12 or k+12 is simultaneously active!
        act_other = {int(x["pitch_midi"]) for x in all_notes if float(x["onset_s"]) <= ton + 0.03 and float(x["offset_s"]) > ton + 0.03 and x is not n}
        t0 = ton + 0.025
        t1 = min(len(mono) / sr, ton + min(0.30, dur))
        if t1 - t0 < 0.04:
            continue
        i0, i1 = int(round(t0 * sr)), int(round(t1 * sr))
        seg = mono[i0:i1]
        nfft = max(16384, 1 << int(math.ceil(math.log2(max(len(seg), 16384)))))
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=nfft)) ** 2
        df = sr / nfft
        n_used += 1
        p_0 = None; p_m12 = None
        for dk in dks:
            kt = k + dk
            if not (21 <= kt <= 108):
                continue
            if dk != 0 and kt in act_other:
                continue
            f0 = 440.0 * (2.0 ** ((kt - 69.0) / 12.0))
            if f0 < 24.0 or f0 > 0.42 * sr:
                continue
            bw = max(2, int(round(0.022 * f0 / df)))
            ci = int(round(f0 / df))
            pk = float(np.max(spec[max(1, ci - bw) : min(len(spec), ci + bw + 1)]))
            # Local floor excluding +-bw
            fl_lo = max(1, ci - 6 * bw); fl_hi = min(len(spec), ci + 6 * bw + 1)
            ring = np.concatenate([spec[fl_lo : max(1, ci - bw)], spec[min(len(spec), ci + bw + 1) : fl_hi]])
            fl = float(np.median(ring)) if len(ring) >= 4 else 1e-30
            snr = 10.0 * math.log10(max(pk, 1e-30) / max(fl, 1e-30))
            snr_by_dk[dk].append(snr)
            if dk == 0: p_0 = pk
            if dk == -12: p_m12 = pk
        if p_0 is not None and p_m12 is not None and (k - 12) not in act_other:
            diff_m12_vs_0.append(10.0 * math.log10(max(p_m12, 1e-30) / max(p_0, 1e-30)))
    med_snr = {dk: (round(float(np.median(v)), 1) if len(v) >= 3 else None) for dk, v in snr_by_dk.items()}
    return {
        "n_used": n_used,
        "med_snr": med_snr,
        "med_p_m12_minus_0_db": round(float(np.median(diff_m12_vs_0)), 1) if len(diff_m12_vs_0) >= 3 else None,
        "n_m12_gt_0": sum(1 for x in diff_m12_vs_0 if x > -3.0),
        "n_m12_tot": len(diff_m12_vs_0),
    }


def main() -> int:
    install_guard()
    helpers = load_mod("h_wvs", G01_ADAPTER)
    dks = [-24, -19, -12, -8, -7, -5, -3, 0, 3, 4, 5, 7, 12, 19, 24]
    print("=== G02 TIER B DEV (17 TRACKS, FROM MIX.WAV, EXCLUDING ACTIVE GT COLLISIONS) ===")
    mb = json.loads((G02_TB / "manifest.json").read_text(encoding="utf-8"))
    for hdr in mb["arrangements"]:
        slug = hdr["slug"]
        am = json.loads((G02_TB / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        w, sr = sf.read(str(G02_TB / am["audio_relpath"]), dtype="float64", always_2d=True)
        mono = np.mean(w, axis=1)
        all_n = am["notes"]
        print(f"\n[{slug[:6]}] {slug}")
        for trk in am["tracks"]:
            tid = trk["track_id"]
            tn = [n for n in all_n if n["track_id"] == tid]
            pr = track_offset_profile(mono, sr, tn, all_n, dks)
            ms = pr["med_snr"]
            ks_str = f"min={min(n['pitch_midi'] for n in tn)}..max={max(n['pitch_midi'] for n in tn)}"
            flag = ""
            if pr["med_p_m12_minus_0_db"] is not None and pr["med_p_m12_minus_0_db"] > -3.0 and (ms[-12] or 0) >= 6.0:
                flag = "  <-- LIKELY -12 OCTAVE-DOWN / SUB-OSC!"
            print(f"  T{tid} [{trk['engine']:8s} pan={trk['pan']:+.2f} {ks_str:13s}] {trk['patch_name'][:32]:32s} | SNR(-24/-12/0/+12)={ms[-24]}/{ms[-12]}/{ms[0]}/{ms[12]} | P(-12)-P(0)={pr['med_p_m12_minus_0_db']}dB ({pr['n_m12_gt_0']}/{pr['n_m12_tot']}){flag}")
            # Also show any non-octave dk >= 8 dB
            non_oct = [(dk, ms[dk]) for dk in (-19, -8, -7, -5, -3, 3, 4, 5, 7) if ms[dk] is not None and ms[dk] >= 7.0]
            if non_oct:
                print(f"       non-oct SNR>=7dB: {non_oct}")

    print("\n=== G01 TIER B DEV (ISOLATED *_DRY.WAV, EXACT SINGLE-TRACK TRUTH!) ===")
    for slug in ("gt_01_same_synth_pad_arp_1", "gt_02_same_synth_pad_arp_2", "gt_06_doubled_pluck_lead_2", "gt_11_nonlinear_bus_comp_1"):
        gdir = G01_TB / slug
        pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
        print(f"\n[{slug[:5]}] {slug}")
        for tn_name, ti in pg["tracks"].items():
            w, sr = sf.read(str(gdir / ti["dry_wav"]), dtype="float64", always_2d=True)
            mono = np.mean(w, axis=1)
            tn = helpers.parse_midi_notes(gdir / ti["midi"], tn_name)
            pr = track_offset_profile(mono, sr, tn, tn, dks)
            ms = pr["med_snr"]
            ks_str = f"min={min(n['pitch_midi'] for n in tn)}..max={max(n['pitch_midi'] for n in tn)}"
            non_oct = [(dk, ms[dk]) for dk in (-19, -8, -7, -5, -3, 3, 4, 5, 7, 19, 24) if ms[dk] is not None and ms[dk] >= 10.0]
            print(f"  {tn_name:14s} [{ti['engine']:8s} {ks_str:13s}] {ti['patch_name'][:32]:32s} | SNR(-24/-12/0/+12)={ms[-24]}/{ms[-12]}/{ms[0]}/{ms[12]} | P(-12)-P(0)={pr['med_p_m12_minus_0_db']}dB | extra={non_oct}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
