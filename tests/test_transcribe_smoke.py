#!/usr/bin/env python3
"""Self-contained synthetic smoke tests for `transcribe.py` (CPU-safe, zero commercial audio)."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import mido
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI = REPO_ROOT / "transcribe.py"
SR = 44100


def _synth_note(t: np.ndarray, f0: float, t0: float, dur: float, pan: float = 0.0, amp: float = 0.22) -> np.ndarray:
    out = np.zeros((len(t), 2), dtype=np.float64)
    m = (t >= t0) & (t <= t0 + dur + 0.15)
    lt = t[m] - t0
    env = np.minimum(1.0, lt / 0.015) * np.exp(-1.2 * np.maximum(0.0, lt))
    env *= np.where(lt > dur, np.exp(-25.0 * (lt - dur)), 1.0)
    sig = np.zeros_like(lt)
    for h, w in ((1, 1.0), (2, 0.55), (3, 0.30), (4, 0.18), (5, 0.10)):
        sig += w * np.sin(2.0 * math.pi * f0 * h * lt)
    sig *= env * amp
    g_l = math.cos((pan + 1.0) * math.pi / 4.0)
    g_r = math.sin((pan + 1.0) * math.pi / 4.0)
    out[m, 0] = sig * g_l
    out[m, 1] = sig * g_r
    return out


def _read_midi_notes(path: Path) -> List[Tuple[int, int, int, float, float, int]]:
    mid = mido.MidiFile(str(path))
    tpb = mid.ticks_per_beat
    tempo = 500000
    notes: List[Tuple[int, int, int, float, float, int]] = []
    for ti, tr in enumerate(mid.tracks):
        t = 0.0
        act = {}
        for msg in tr:
            t += mido.tick2second(msg.time, tpb, tempo)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                act[(msg.channel, msg.note)] = (t, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                k = (msg.channel, msg.note)
                if k in act:
                    st, vel = act.pop(k)
                    notes.append((ti, msg.channel, msg.note, round(st, 3), round(t, 3), vel))
    return notes


def run_smoke_tests(checkpoint: str | None = None, device: str = "cpu", skip_melodic: bool = False) -> None:
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="dot_research_smoke_") as td_str:
        td = Path(td_str)
        t = np.arange(int(4.0 * SR)) / float(SR)

        # 1. Synthetic stereo Cmaj7 chord WAV
        y_ch = np.zeros((len(t), 2), dtype=np.float64)
        for p, pan in ((60, -0.3), (64, -0.1), (67, 0.1), (71, 0.3)):
            y_ch += _synth_note(t, 440.0 * (2.0 ** ((p - 69) / 12.0)), 0.4, 1.4, pan=pan)
        wav_ch = td / "cmaj7.wav"
        sf.write(str(wav_ch), y_ch, SR)

        # 2. Pure-DSP `--clean-only` test (no PyTorch needed)
        raw_mid = td / "corrupted.mid"
        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        evs = []
        for p, st, en in [(60, 0.4, 1.8), (64, 0.4, 1.8), (67, 0.4, 1.8), (71, 0.4, 1.8), (61, 0.4, 1.8), (75, 3.2, 3.6)]:
            evs.append((int(round(st * 960)), 1, mido.Message("note_on", note=p, velocity=90, time=0)))
            evs.append((int(round(en * 960)), 0, mido.Message("note_off", note=p, velocity=0, time=0)))
        evs.sort(key=lambda x: (x[0], x[1]))
        prev = 0
        for tk, _, msg in evs:
            msg.time = tk - prev
            tr.append(msg)
            prev = tk
        mid.tracks.append(tr)
        mid.save(str(raw_mid))

        out_cl = td / "cleaned.mid"
        r_cl = subprocess.run(
            [py, "-B", str(CLI), str(wav_ch), "--clean-only", "--in-mid", str(raw_mid), "-o", str(out_cl)],
            capture_output=True, text=True, check=False,
        )
        assert r_cl.returncode == 0, f"clean-only failed:\n{r_cl.stdout}\n{r_cl.stderr}"
        p_cl = sorted(set(x[2] for x in _read_midi_notes(out_cl)))
        assert p_cl == [60, 64, 67, 71], f"Expected [60, 64, 67, 71], got {p_cl}"
        print(f"[PASS] --clean-only: removed 2 ghosts -> exact pitches {p_cl}")

        # 3. Pure-DSP `--mode drums` test (3 kicks, 3 snares, 4 closed hi-hats)
        rng = np.random.default_rng(42)
        y_dr = np.zeros((len(t), 2), dtype=np.float64)
        for tk in (0.5, 1.5, 2.5):
            m = (t >= tk) & (t < tk + 0.18)
            lt = t[m] - tk
            ph = 2.0 * math.pi * np.cumsum(55.0 + 95.0 * np.exp(-35.0 * lt)) / SR
            sig = 0.7 * np.sin(ph) * np.exp(-16.0 * lt)
            y_dr[m, 0] += sig
            y_dr[m, 1] += sig
        for ts in (1.0, 2.0, 3.0):
            m = (t >= ts) & (t < ts + 0.16)
            lt = t[m] - ts
            sig = (0.45 * np.sin(2.0 * math.pi * 210.0 * lt) + 0.45 * rng.standard_normal(len(lt))) * np.exp(-22.0 * lt)
            y_dr[m, 0] += sig
            y_dr[m, 1] += sig
        sos_hh = butter(3, [7500.0, 14500.0], btype="bandpass", fs=SR, output="sos")
        for th in (0.75, 1.25, 1.75, 2.25):
            m = (t >= th) & (t < th + 0.08)
            lt = t[m] - th
            sig = 0.45 * sosfiltfilt(sos_hh, rng.standard_normal(len(lt))) * np.exp(-45.0 * lt)
            y_dr[m, 0] += sig
            y_dr[m, 1] += sig
        wav_dr = td / "drums.wav"
        sf.write(str(wav_dr), y_dr, SR)
        out_dr = td / "drums.mid"
        rep_dr = td / "drums.json"
        r_dr = subprocess.run(
            [py, "-B", str(CLI), str(wav_dr), "-o", str(out_dr), "--mode", "drums", "--report", str(rep_dr)],
            capture_output=True, text=True, check=False,
        )
        assert r_dr.returncode == 0, f"drums failed:\n{r_dr.stdout}\n{r_dr.stderr}"
        d_dr = json.loads(rep_dr.read_text(encoding="utf-8"))
        c_dr = d_dr["drum_counts"]
        assert c_dr["kick_36"] == 3, f"kick_36 mismatch: {c_dr}"
        assert (c_dr["snare_38"] + c_dr["clap_39"]) == 3, f"snare mismatch: {c_dr}"
        assert c_dr["hh_closed_42"] == 4, f"hihat mismatch: {c_dr}"
        print(f"[PASS] --mode drums: exact counts {c_dr}")

        # 4. Neural melodic transcription (`B4-DA v3`)
        if not skip_melodic:
            out_mel = td / "cmaj7.mid"
            cmd = [py, "-B", str(CLI), str(wav_ch), "-o", str(out_mel), "--device", device]
            if checkpoint:
                cmd += ["--checkpoint", checkpoint]
            r_mel = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert r_mel.returncode == 0, f"melodic failed:\n{r_mel.stdout}\n{r_mel.stderr}"
            n_mel = _read_midi_notes(out_mel)
            p_mel = sorted(set(x[2] for x in n_mel))
            assert p_mel == [60, 64, 67, 71], f"Expected exact Cmaj7 [60, 64, 67, 71], got {p_mel}"
            print(f"[PASS] melodic ({device}): exact Cmaj7 pitches {p_mel} ({len(n_mel)} notes)")

            # 5. Per-track manifest workflow (`--from-manifest`: cross-bleed `transcribe_drums_pro` +
            #    sub-F1 bass delegation + 2-sibling `other` unsplit-parent reconciliation + DAW multitrack)
            song_dir = td / "song_split_demo"
            wet_dir = song_dir / "stems_wet"
            dry_dir = song_dir / "stems_dry"
            wet_dir.mkdir(parents=True, exist_ok=True)
            dry_dir.mkdir(parents=True, exist_ok=True)

            y_kick = np.zeros((len(t), 2), dtype=np.float64)
            for tk in (0.5, 1.5, 2.5):
                m = (t >= tk) & (t < tk + 0.18)
                lt = t[m] - tk
                ph = 2.0 * math.pi * np.cumsum(55.0 + 95.0 * np.exp(-35.0 * lt)) / SR
                sig = 0.7 * np.sin(ph) * np.exp(-16.0 * lt)
                y_kick[m, 0] += sig
                y_kick[m, 1] += sig
            y_snare = np.zeros((len(t), 2), dtype=np.float64)
            for ts in (1.0, 2.0, 3.0):
                m = (t >= ts) & (t < ts + 0.16)
                lt = t[m] - ts
                sig = (0.45 * np.sin(2.0 * math.pi * 210.0 * lt) + 0.45 * rng.standard_normal(len(lt))) * np.exp(-22.0 * lt)
                y_snare[m, 0] += sig
                y_snare[m, 1] += sig
            y_bass = _synth_note(t, 440.0 * (2.0 ** ((48 - 69) / 12.0)), 0.4, 1.4, pan=0.0, amp=0.35)
            y_lead = _synth_note(t, 440.0 * (2.0 ** ((76 - 69) / 12.0)), 2.2, 1.2, pan=0.4, amp=0.30)

            for fname, arr in (
                ("01_kick.wav", y_kick),
                ("02_snare.wav", y_snare),
                ("03_bass.wav", y_bass),
                ("04_other_keys_pad.wav", y_ch),
                ("05_other_lead_synth.wav", y_lead),
            ):
                sf.write(str(wet_dir / fname), arr, SR)
                sf.write(str(dry_dir / fname), arr, SR)

            manifest = {
                "track_name": "synthetic_demo",
                "sample_rate": SR,
                "duration_s": 4.0,
                "conservation_snr_db": 40.0,
                "stage2_cluster_backend": "r71_h1_v8_6b",
                "n_stems": 5,
                "stems": [
                    {"cname": "01_kick", "category": "drum", "drum_piece": "kick", "slug": "kick", "role": "Drum Piece (kick)", "parent": "drums", "wet_file": "01_kick.wav", "dry_file": "01_kick.wav"},
                    {"cname": "02_snare", "category": "drum", "drum_piece": "snare", "slug": "snare", "role": "Drum Piece (snare)", "parent": "drums", "wet_file": "02_snare.wav", "dry_file": "02_snare.wav"},
                    {"cname": "03_bass", "category": "melodic", "slug": "bass", "role": "Bass", "parent": "bass", "wet_file": "03_bass.wav", "dry_file": "03_bass.wav"},
                    {"cname": "04_other_keys_pad", "category": "melodic", "slug": "other_keys_pad", "role": "Keys Pad", "parent": "other", "wet_file": "04_other_keys_pad.wav", "dry_file": "04_other_keys_pad.wav"},
                    {"cname": "05_other_lead_synth", "category": "melodic", "slug": "other_lead_synth", "role": "Lead Synth", "parent": "other", "wet_file": "05_other_lead_synth.wav", "dry_file": "05_other_lead_synth.wav"},
                ],
            }
            man_p = song_dir / "stage2_3_manifest.json"
            man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            cmd_m = [py, "-B", str(CLI), "--from-manifest", str(man_p), "-o", str(song_dir), "--device", device]
            if checkpoint:
                cmd_m += ["--checkpoint", checkpoint]
            r_man = subprocess.run(cmd_m, capture_output=True, text=True, check=False)
            assert r_man.returncode == 0, f"from-manifest failed:\n{r_man.stdout}\n{r_man.stderr}"
            rep_s = json.loads((song_dir / "song_report.json").read_text(encoding="utf-8"))
            assert rep_s["n_stems_transcribed"] == 5, rep_s
            assert (song_dir / "00_drums_combined.mid").is_file()
            assert (song_dir / "00_all_tracks.mid").is_file()
            dr_comb = _read_midi_notes(song_dir / "00_drums_combined.mid")
            assert len([n for n in dr_comb if n[2] == 36]) == 3, dr_comb
            assert len([n for n in dr_comb if n[2] in (37, 38, 39)]) == 3, dr_comb
            all_tr = mido.MidiFile(str(song_dir / "00_all_tracks.mid"))
            # meta track + drums + bass + keys_pad + lead_synth = 5 tracks
            assert len(all_tr.tracks) == 5, f"Expected 5 tracks in 00_all_tracks.mid, got {len(all_tr.tracks)}"
            print(
                f"[PASS] --from-manifest ({device}): 5/5 per-track stems (drums_pro + sepfree-parent + bass + 2 other) -> "
                f"00_drums_combined.mid ({len(dr_comb)} hits) + 00_all_tracks.mid ({len(all_tr.tracks)-1} instrument tracks)"
            )

    print("ALL TRANSCRIBE SMOKE TESTS PASSED!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--skip-melodic", action="store_true")
    a = ap.parse_args()
    run_smoke_tests(checkpoint=a.checkpoint, device=a.device, skip_melodic=a.skip_melodic)
