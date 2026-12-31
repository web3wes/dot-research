"""Convert any multi-track MIDI file (or handoff package) into a DAW-ready Type-1 MIDI file.

Works identically on Windows (Ardour + VST3: Trilian, Keyscape, Kontakt/Electri6ity, Surge XT)
and macOS (Logic Pro + AU/VST3):
  - Normalizes all tracks to MIDI Channel 1 so Part-1 / single-channel plugins trigger immediately.
  - Strips GM `program_change` messages so DAWs never load missing/silent Sound Library patches
    or hijack loaded VST3/AU presets.
  - Adds a `+12 st` companion bass track (`<Bass>_TRILIAN_Plus12st`) for Trilian's bass-clef mapping.
  - Smooths raw neural pitch-bend micro-jitter while preserving ±2 st expressive bends.

Usage:
  python make_daw_ready_midi.py path/to/song_full_v6_instrumental.mid
  python make_daw_ready_midi.py handoff_venom_symphony_v6/
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pipeline_utils import write_daw_ready_midi


def convert_target(target: Path, out: Path | None, de_echo: bool, no_trilian: bool) -> None:
    if target.is_dir():
        midi_dir = target / "midi" if (target / "midi").is_dir() else target
        files = [
            f for f in sorted(midi_dir.glob("*_full_v6_*.mid"))
            if not f.stem.endswith("_daw_ready")
        ]
        if not files:
            raise FileNotFoundError(f"No *_full_v6_*.mid files found in {midi_dir}")
        for mf in files:
            dst = mf.with_name(f"{mf.stem}_daw_ready.mid")
            info = write_daw_ready_midi(
                mf,
                dst,
                include_trilian_bass_track=not no_trilian,
                de_echo_chord_tracks=de_echo,
            )
            print(f"[OK] {dst} ({info['bpm']} BPM, {len(info['tracks'])} tracks all on Ch 1)")
            for t in info["tracks"]:
                tr_note = f" (+{t['transpose_st']}st)" if t["transpose_st"] else ""
                print(f"     - {t['name']:36s} | {t['notes']:4d} notes | Ch {t['channel']}{tr_note}")
    else:
        dst = out or target.with_name(f"{target.stem}_daw_ready.mid")
        info = write_daw_ready_midi(
            target,
            dst,
            include_trilian_bass_track=not no_trilian,
            de_echo_chord_tracks=de_echo,
        )
        print(f"[OK] {dst} ({info['bpm']} BPM, {len(info['tracks'])} tracks all on Ch 1)")
        for t in info["tracks"]:
            tr_note = f" (+{t['transpose_st']}st)" if t["transpose_st"] else ""
            print(f"     - {t['name']:36s} | {t['notes']:4d} notes | Ch {t['channel']}{tr_note}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", type=Path, help="Input .mid file or handoff directory")
    ap.add_argument("-o", "--out", type=Path, default=None, help="Output .mid path (for single file)")
    ap.add_argument("--de-echo", action="store_true", help="Prune short delay-echo blips on polyphonic chord tracks")
    ap.add_argument("--no-trilian-track", action="store_true", help="Skip adding the +12 st Trilian bass track")
    args = ap.parse_args()
    convert_target(args.target, args.out, de_echo=args.de_echo, no_trilian=args.no_trilian_track)


if __name__ == "__main__":
    main()
