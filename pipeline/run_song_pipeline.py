#!/usr/bin/env python3
"""Universal Zero-Config End-to-End Song Pipeline (Stages 0 -> 4 + Optional Ardour Pro + Downstream Render).

Drop ANY song audio file (`.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`) into one command and automatically produce
a complete, verified `handoff_<song>_v6/` package ready for `agent-sound-search/render_handoff.py` and Ardour:

  Stage 0 : Audio ingest (44.1 kHz PCM WAV) + BS-Roformer-SW 6-stem separation + conservation SNR check
  Stage 1 : Adaptive non-hardcoded DrumSep + residual + clustering + Karaoke RoFormer vocal split & drying
  Stage 2 : Zero-config energy-conserving harmonic discovery/splitting (or optional Tier-2 `--split-plan` JSON)
  Stage 3 : Mono/Stereo-aware UVR drying + exact `wet == dry + fx_only` assembly + conservation SNR check
  Stage 4a: Auto BPM/Key detection + dynamic adaptive drums + mono/poly MIDI + V6.2 hygiene + 2.5s Wiener FX IRs
  Stage 4b: Self-contained verified handoff packager (`handoff_<song>_v6/manifest.json` + DAW-ready MIDIs)
  [Opt]   : `--with-ardour` -> ready-to-play 48 kHz Ardour 9.8.0 Pro VST3 session with auto-loaded dropdown presets
  [Opt]   : `--with-render` -> invokes `../agent-sound-search/render_handoff.py` (VST synthesis + mix + master + 9-cat QA)

Examples:
  # Pure zero-config (full Stages 0 -> 4 handoff package):
  .\\.venv\\Scripts\\python.exe run_song_pipeline.py input\\my_song.mp3

  # Full end-to-end including Ardour Pro session + commercial VST mix/master:
  .\\.venv\\Scripts\\python.exe run_song_pipeline.py input\\my_song.mp3 --with-ardour --with-render

  # Resume from Stage 2 (reusing existing Stage 0 & Stage 1 stems):
  .\\.venv\\Scripts\\python.exe run_song_pipeline.py input\\my_song.mp3 --from-stage 2
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from pipeline_utils import INPUT_DIR, OUTPUT_DIR, ROOT, ensure_ffmpeg_on_path, get_hardware_summary


def slugify_track_name(src: Path) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", src.stem).strip("_").lower()
    return s or "song"


def fmt_time(sec: float) -> str:
    m = int(sec // 60)
    return f"{m}m {sec - m * 60:05.2f}s" if m > 0 else f"{sec:.2f}s"


def ingest_audio_wav(src_path: Path, track_name: str) -> Path:
    ff = ensure_ffmpeg_on_path()
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    dst_wav = INPUT_DIR / f"{track_name}.wav"
    if src_path.resolve() == dst_wav.resolve():
        # Verify sample rate & bit depth even when dropped straight into input/ (e.g. 48kHz Ardour exports!)
        try:
            import soundfile as _sf
            _inf = _sf.info(str(dst_wav))
            if _inf.samplerate == 44100 and _inf.channels == 2 and _inf.subtype == "PCM_16":
                return dst_wav
        except Exception:
            return dst_wav
        tmp_wav = INPUT_DIR / f"._tmp_resample_{track_name}.wav"
        print(f"=== [STAGE 0a] Resampling {dst_wav.name} -> 44.1 kHz 16-bit stereo WAV ===", flush=True)
        subprocess.run(
            [ff, "-y", "-i", str(dst_wav), "-ar", "44100", "-ac", "2", "-sample_fmt", "s16", str(tmp_wav), "-loglevel", "warning"],
            check=True,
        )
        tmp_wav.replace(dst_wav)
        return dst_wav
    print(f"=== [STAGE 0a] Ingesting {src_path.name} -> {dst_wav.name} (44.1 kHz 16-bit stereo WAV) ===", flush=True)
    subprocess.run(
        [ff, "-y", "-i", str(src_path), "-ar", "44100", "-ac", "2", "-sample_fmt", "s16", str(dst_wav), "-loglevel", "warning"],
        check=True,
    )
    return dst_wav


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    ap = argparse.ArgumentParser(description="Universal Zero-Config Song-to-Handoff Pipeline (Stages 0 -> 4).")
    ap.add_argument("audio", type=Path, help="Input song audio file (.mp3, .wav, .flac, .m4a) OR existing track slug")
    ap.add_argument("--name", type=str, default=None, help="Optional track slug override (default: sanitized filename stem)")
    ap.add_argument("--from-stage", type=int, choices=[0, 1, 2, 4], default=0, help="Resume pipeline from Stage 0, 1, 2 (incl. 3), or 4")
    ap.add_argument("--stop-after-stage", type=int, choices=[0, 1, 2, 3, 4], default=4, help="Stop after Stage 0, 1, 2/3 (Stage 2 split + full Stage 3 drying), or 4")
    ap.add_argument("--split-plan", type=Path, default=None, help="Optional Tier-2 declarative JSON split plan for Stage 2")
    ap.add_argument("--no-auto-split", action="store_true", help="Disable automatic sub-splitting of guitar/other in Stage 2")
    ap.add_argument(
        "--stage2-cluster-backend",
        choices=["legacy_clap", "r71_h1_v8", "r71_h1_v8_6b"],
        default="r71_h1_v8_6b",
        help="Stage-2 clustering backend: r71_h1_v8_6b (default, Stage 6B pitch-register-invariant 64-D dry timbre), frozen r71_h1_v8, or legacy_clap",
    )
    ap.add_argument("--bpm", type=float, default=None, help="Optional manual BPM override for Stage 4")
    ap.add_argument("--key", type=str, default=None, help="Optional manual key override (e.g. 'Bb minor') for Stage 4")
    ap.add_argument("--handoff-dir", type=Path, default=None, help="Override output handoff folder (default: handoff_<name>_v6)")
    ap.add_argument("--with-ardour", action="store_true", help="Also build ready-to-play Ardour 9.8.0 Pro VST3 session")
    ap.add_argument("--ardour-session-dir", type=Path, default=None, help="Override Ardour session directory")
    ap.add_argument("--with-render", action="store_true", help="Also run ../agent-sound-search/render_handoff.py on the handoff")
    ap.add_argument("--target-lufs", type=float, default=-10.5, help="Target LUFS if --with-render is enabled")
    args = ap.parse_args()

    # Allow passing either an audio path or an existing slug in input/<slug>.wav
    if args.audio.exists():
        audio_path = args.audio.resolve()
        track_name = args.name or slugify_track_name(audio_path)
    else:
        track_name = args.name or args.audio.name
        cand = INPUT_DIR / f"{track_name}.wav"
        if not cand.exists():
            raise FileNotFoundError(f"Audio file not found: {args.audio} (and {cand} does not exist)")
        audio_path = cand.resolve()

    hw = get_hardware_summary()
    print("=" * 76)
    print(f"UNIVERSAL ZERO-CONFIG SONG PIPELINE | track='{track_name}' | {hw['gpu_name']} ({hw['device']})")
    print(f"  Stages: {args.from_stage} -> {args.stop_after_stage} | Split mode: {'Tier-2 JSON' if args.split_plan else ('No sub-split' if args.no_auto_split else 'Zero-Config Auto')}")
    print("=" * 76)

    timings: dict[str, float] = {}
    t_total = time.time()

    # ---------------- STAGE 0 ----------------
    if args.from_stage <= 0:
        t0 = time.time()
        wav_path = ingest_audio_wav(audio_path, track_name)
        from run_separation import separate_track

        print(f"\n=== [STAGE 0b] 6-Stem BS-Roformer-SW Separation ({wav_path.name}) ===")
        # Stage 3 always runs full stereo/mono UVR drying + Over-Dry Guard on every active stem;
        # skip the redundant Stage 0b dereverb pass when running through Stage 2/3 (0.00 dB loss, -62s!).
        separate_track(track_name, do_dereverb=(args.stop_after_stage < 2))
        timings["Stage 0 (Ingest + 6-Stem RoFormer)"] = time.time() - t0
        if args.stop_after_stage <= 0:
            print(f"\nStopped after Stage 0 ({fmt_time(time.time() - t_total)}).")
            return

    # ---------------- STAGE 1 ----------------
    if args.from_stage <= 1:
        t0 = time.time()
        from adaptive_stage1_drums_vocals import run_adaptive_stage1

        print(f"\n=== [STAGE 1] Adaptive Drums + Residual + Karaoke Vocal Split & Drying ===")
        run_adaptive_stage1(track_name)
        timings["Stage 1 (Adaptive Drums + Vocal Split/Dry)"] = time.time() - t0
        if args.stop_after_stage <= 1:
            print(f"\nStopped after Stage 1 ({fmt_time(time.time() - t_total)}).")
            return

    # ---------------- STAGE 2 + 3 ----------------
    if args.from_stage <= 2:
        t0 = time.time()
        from pipeline_stage2_3 import run_stage2_3

        run_stage2_3(
            track_name,
            split_plan_path=args.split_plan,
            disable_auto_split=args.no_auto_split,
            stage2_cluster_backend=args.stage2_cluster_backend,
        )
        timings["Stage 2+3 (Zero-Config Harmonic Split + Drying)"] = time.time() - t0
        if args.stop_after_stage <= 3:
            print(f"\nStopped after Stage 2+3 ({fmt_time(time.time() - t_total)}).")
            return

    # ---------------- STAGE 4a + 4b + 4d ----------------
    t0 = time.time()
    from pipeline_stage4_midi_fx import run_stage4_midi_fx

    rep_path = run_stage4_midi_fx(track_name, bpm_override=args.bpm, key_override=args.key)
    timings["Stage 4a (Auto BPM/Key + MIDI + Hygiene + FX IRs)"] = time.time() - t0

    t0 = time.time()
    from pipeline_stage4_handoff import build_handoff_package

    handoff_dir = build_handoff_package(track_name, out_dir=args.handoff_dir)
    timings["Stage 4b (Verified Handoff Package)"] = time.time() - t0

    v6_rep = json.loads(rep_path.read_text(encoding="utf-8"))
    detected_bpm = float(v6_rep["bpm"])

    # ---------------- OPTIONAL: ARDOUR PRO SESSION ----------------
    ardour_sess_dir = None
    if args.with_ardour:
        t0 = time.time()
        ardour_sess_dir = args.ardour_session_dir or (ROOT / f"ardour_{track_name}_pro")
        print(f"\n=== [DAW] Building ready-to-play Ardour 9.8.0 Pro VST3 session at {ardour_sess_dir} ===")
        # Build only instrumental MIDI tracks (exclude vocal guides from Ardour VST synth tracks)
        inst_tracks_tmp = OUTPUT_DIR / track_name / "v6_deep_midi" / "_ardour_inst_tracks"
        if inst_tracks_tmp.exists():
            import shutil
            shutil.rmtree(inst_tracks_tmp)
        inst_tracks_tmp.mkdir(parents=True, exist_ok=True)
        for tr in v6_rep["tracks"]:
            if tr["category"] != "vocal" and tr.get("midi_file"):
                src_m = handoff_dir / "midi" / "tracks" / tr["midi_file"]
                if src_m.exists():
                    import shutil
                    shutil.copy2(src_m, inst_tracks_tmp / tr["midi_file"])

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "build_ardour_session_cli.py"),
                "--mode", "pro",
                "--tracks-dir", str(inst_tracks_tmp),
                "--session-dir", str(ardour_sess_dir),
                "--bpm", str(detected_bpm),
            ],
            check=True,
        )
        timings["Optional (Ardour Pro VST3 Session)"] = time.time() - t0

    # ---------------- OPTIONAL: DOWNSTREAM AGENT-SOUND-SEARCH RENDER ----------------
    if args.with_render:
        t0 = time.time()
        ass_root = ROOT.parent / "agent-sound-search"
        ass_py = ass_root / ".venv" / "Scripts" / "python.exe"
        py_exe = str(ass_py) if ass_py.exists() else sys.executable
        render_script = ass_root / "render_handoff.py"
        if not render_script.exists():
            raise FileNotFoundError(f"Downstream render_handoff.py not found at {render_script}")
        print(f"\n=== [DOWNSTREAM] Running {render_script.name} on {handoff_dir} ===")
        subprocess.run(
            [py_exe, str(render_script), "--handoff", str(handoff_dir), "--target-lufs", str(args.target_lufs)],
            check=True,
        )
        timings["Optional (Downstream VST Render + Mix + Master + QA)"] = time.time() - t0

    # ---------------- FINAL SCORECARD ----------------
    print("\n" + "=" * 76)
    print(f"PIPELINE SCORECARD — '{track_name}' | BPM={detected_bpm:.2f} | Key={v6_rep['key']}")
    print("=" * 76)
    for lbl, dt in timings.items():
        print(f"  {lbl:58s}: {fmt_time(dt):>10s}")
    print("-" * 76)
    print(f"  {'TOTAL ELAPSED':58s}: {fmt_time(time.time() - t_total):>10s}")
    print(f"  Handoff Package : {handoff_dir}")
    if ardour_sess_dir:
        print(f"  Ardour Pro DAW  : {ardour_sess_dir}")
    print("=" * 76)


if __name__ == "__main__":
    main()
