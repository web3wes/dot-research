#!/usr/bin/env python3
"""Universal Stage 4d: Self-Contained Agent Handoff Packager (`handoff_<track>_v6/`).

Dynamically builds a verified, self-contained handoff package from:
  - `output/<track>/deep_split/stage2_3_manifest.json`
  - `output/<track>/v6_deep_midi/v6_midi_and_fx_report.json`

Emits the exact `manifest.json` + directory contract consumed by:
  - `agent-sound-search/render_handoff.py` (universal VST synthesis, anti-soupiness mix, auto-master & 9-cat QA)
  - `soul-midi-pipeline/build_ardour_session_cli.py --mode pro` (ready-to-play Ardour 9.8.0 Pro VST3 session)
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import pretty_midi

from pipeline_utils import INPUT_DIR, OUTPUT_DIR, ROOT, copy_file_fast


def copy_real(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing required asset: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    copy_file_fast(src, dst)


def generate_instrument_brief(tr_meta: Dict[str, Any], fx_info: Optional[Dict[str, Any]]) -> tuple[str, str]:
    role = tr_meta["role"]
    cat = tr_meta["category"]
    tid = tr_meta["id"].lower()
    if cat == "drum":
        arts = tr_meta.get("metrics", {}).get("articulations", {})
        art_desc = ", ".join(f"GM {v['gm_note']} {k.split('_', 1)[-1]} ({v['hits']})" for k, v in arts.items())
        brief = f"Adaptive song-native drum kit ({art_desc}). Real extracted kit samples included in drum_oneshots/."
        fx_rec = "Keep kick, hi-hats, and cymbals tight & dry; apply subtle studio plate/room on snare & toms only if measured wet."
        return brief, fx_rec

    if cat == "vocal":
        brief = f"{role}. Preserve original separated audio stem at unity gain (MIDI track is reference guide only)."
        fx_rec = "Keep original wet vocal stem at unity gain; dry + fx_only stems + Wiener IR provided if remixing."
        return brief, fx_rec

    brief = f"{role}."
    if "bass" in tid:
        brief += " Monophonic bass (use +12 st DAW-ready companion track for Trilian bass-clef mapping)."
        fx_rec = "Mono <110 Hz, warm opto/tube compression, zero reverb, sidechain duck lightly under kick."
    elif fx_info and fx_info.get("has_wet_fx"):
        rt60 = fx_info.get("rt60_s", 0.0)
        wet_pct = fx_info.get("wet_mix_est_pct", 0.0)
        pd_ms = fx_info.get("predelay_ms", 0.0)
        fx_rec = (
            f"Measured wet FX (~{wet_pct:.0f}% wet, RT60 ~{rt60:.2f}s, pre-delay ~{pd_ms:.0f}ms; "
            f"cap reverb RT60 <= 2.2s and HPF return >= 220 Hz to prevent low-mid soupiness)."
        )
    else:
        fx_rec = "Measured clean/dry in source mix — keep dry or add minimal room glue."
    return brief, fx_rec


def write_agent_handoff_md(out_md: Path, manifest: Dict[str, Any]) -> None:
    lines = [
        f"# Agent Handoff Package — `{manifest['track_name']}` ({manifest['package_version']})",
        "",
        "Self-contained multi-track stems, verified MIDI (+ DAW-ready Ch1 / `+12 st` Trilian bass), "
        "exact Dry→Wet Wiener IRs, song-native drum one-shots, and audio verification previews.",
        "",
        "## Track Summary",
        f"- **Tempo:** `{manifest['bpm']} BPM` (`beat_ms = {manifest['beat_ms']}`)",
        f"- **Detected Key:** `{manifest['key']}`",
        f"- **Duration:** `{manifest['duration_s']}s` @ `{manifest['sample_rate']} Hz`",
        f"- **Channel Profile:** {manifest['original_mix_channel_profile']}",
        f"- **Stem Sum-Conservation SNR:** `{manifest['stem_conservation_snr_db']} dB` "
        f"(with drum residual: `{manifest['stem_conservation_snr_with_drums_residual_db']} dB`)",
        f"- **Stage 2 Split Mode:** `{manifest['split_mode']}`",
        "",
        "## Track Catalog",
        "| ID | Role | MIDI | Notes | Chroma | Onset F1 | Lag (ms) | Leaks | Wet Stem(s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for tr in manifest["tracks"]:
        m = tr.get("midi_metrics") or {}
        notes = m.get("total_notes", m.get("notes", 0))
        ch = f"{m['chroma_sim']:.3f}" if "chroma_sim" in m else "—"
        f1 = f"{m['onset_f1']:.3f}" if "onset_f1" in m else "—"
        lag = f"{m['lag_ms']:+.1f}" if "lag_ms" in m else "—"
        lk = str(m.get("silent_leaks", "—"))
        wets = ", ".join(f"`{w}`" for w in tr.get("wet_stems", []))
        lines.append(f"| `{tr['id']}` | {tr['role']} | `{tr.get('midi') or 'audio-only'}` | {notes} | {ch} | {f1} | {lag} | {lk} | {wets} |")

    lines.extend([
        "",
        "## Downstream Quick Start (`agent-sound-search`)",
        "```powershell",
        f".\\.venv\\Scripts\\python.exe render_handoff.py --handoff <path-to-this-folder> --target-lufs -10.5",
        "```",
        "",
        "## DAW Quick Start (Ardour Pro VST3)",
        "```powershell",
        f".\\.venv\\Scripts\\python.exe build_ardour_session_cli.py --mode pro --tracks-dir <this-folder>\\midi\\tracks --bpm {manifest['bpm']}",
        "```",
    ])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_handoff_package(track_name: str, out_dir: Optional[Path] = None) -> Path:
    base = OUTPUT_DIR / track_name
    deep_dir = base / "deep_split"
    v6_dir = base / "v6_deep_midi"
    s23 = json.loads((deep_dir / "stage2_3_manifest.json").read_text(encoding="utf-8"))
    v6 = json.loads((v6_dir / "v6_midi_and_fx_report.json").read_text(encoding="utf-8"))

    from track_selection import reported_midis
    current_midis = reported_midis(v6_dir / "tracks", v6["tracks"])
    pkg = Path(out_dir).resolve() if out_dir is not None else (ROOT / f"handoff_{track_name}_v6")
    if pkg.exists():
        import os, stat, time

        def _rm_ro(func, path, _exc):
            try:
                os.chmod(path, stat.S_IWRITE)
                func(path)
            except OSError:
                pass

        for attempt in range(4):
            try:
                shutil.rmtree(pkg, onerror=_rm_ro)
                break
            except OSError:
                if attempt == 3:
                    for f in pkg.rglob("*"):
                        if f.is_file():
                            try:
                                f.unlink()
                            except OSError:
                                pass
                else:
                    time.sleep(0.5)
    for sub in (
        "reference",
        "midi/tracks",
        "stems_dry",
        "stems_wet",
        "stems_fx_only",
        "fx_irs",
        "drum_oneshots",
        "verification_previews",
    ):
        (pkg / sub).mkdir(parents=True, exist_ok=True)

    # 1. Reference mixes (+ unsplit drums.wav for Stage 5 Arm 3 bleed-aware drum transcription)
    copy_real(INPUT_DIR / f"{track_name}.wav", pkg / "reference" / "original_mix.wav")
    copy_real(deep_dir / s23["wet_mix_file"], pkg / "reference" / s23["wet_mix_file"])
    copy_real(deep_dir / s23["dry_mix_file"], pkg / "reference" / s23["dry_mix_file"])
    copy_real(v6_dir / "rendered_v6_instrumental_dry.wav", pkg / "reference" / "rendered_v6_instrumental_dry.wav")
    _unsplit_drums_src = OUTPUT_DIR / track_name / "stems" / "drums.wav"
    _has_unsplit_drums = _unsplit_drums_src.is_file()
    if _has_unsplit_drums:
        copy_real(_unsplit_drums_src, pkg / "reference" / "drums_unsplit.wav")

    # 2. Combined + DAW-ready + Per-track MIDIs
    for m_key in ("instrumental_midi", "instrumental_daw_ready_midi", "with_vocal_guide_midi", "with_vocal_guide_daw_ready_midi"):
        fname = v6[m_key]
        copy_real(v6_dir / fname, pkg / "midi" / fname)
    for mf in current_midis:
        copy_real(mf, pkg / "midi" / "tracks" / mf.name)

    # 3. Wet, Dry, FX-only stems
    for wf in sorted((deep_dir / "full_wet_stems").glob("*.wav")):
        copy_real(wf, pkg / "stems_wet" / wf.name)
    for df in sorted((deep_dir / "full_dry_stems").glob("*.wav")):
        copy_real(df, pkg / "stems_dry" / df.name)
    for ff in sorted((deep_dir / "full_fx_only_stems").glob("*.wav")):
        copy_real(ff, pkg / "stems_fx_only" / ff.name)

    # 4. Wiener IRs, drum one-shots, previews, DAW FX guide
    for irf in sorted((v6_dir / "fx_irs").glob("*.wav")):
        copy_real(irf, pkg / "fx_irs" / irf.name)
    for ds in sorted((v6_dir / "drum_oneshots").glob("*.wav")):
        copy_real(ds, pkg / "drum_oneshots" / ds.name)
    for pr in sorted((v6_dir / "previews").glob("*.mp3")):
        copy_real(pr, pkg / "verification_previews" / pr.name)
    copy_real(v6_dir / "DAW_FX_GUIDE.md", pkg / "DAW_FX_GUIDE.md")
    purity_src = deep_dir / "instrument_purity_audit.json"
    if purity_src.exists():
        copy_real(purity_src, pkg / "instrument_purity_audit.json")

    # 5. Build canonical manifest.json matching render_handoff.py
    stem_by_cname = {r["cname"]: r for r in s23["stems"]}
    fx_bp = v6.get("fx_blueprint", {})
    tracks_manifest: List[Dict[str, Any]] = []

    for tr in v6["tracks"]:
        cnames = tr["stem_cnames"]
        dry_list, wet_list, fx_list, ir_list = [], [], [], []
        fx_key = None
        for cn in cnames:
            sr_rec = stem_by_cname[cn]
            dry_list.append(f"stems_dry/{sr_rec['dry_file']}")
            wet_list.append(f"stems_wet/{sr_rec['wet_file']}")
            if sr_rec.get("fx_only_file") and (pkg / "stems_fx_only" / sr_rec["fx_only_file"]).exists():
                fx_list.append(f"stems_fx_only/{sr_rec['fx_only_file']}")
            ir_name = fx_bp.get(cn, {}).get("ir_file")
            if ir_name and (pkg / "fx_irs" / ir_name).exists():
                ir_list.append(f"fx_irs/{ir_name}")
            if fx_key is None or (tr["category"] == "drum" and "snare" in cn):
                fx_key = cn

        fx_meas = fx_bp.get(fx_key) if fx_key else None
        brief, fx_rec = generate_instrument_brief(tr, fx_meas)
        midi_rel = f"midi/tracks/{tr['midi_file']}" if tr.get("midi_file") else None
        if midi_rel is not None:
            _mp_chk = pkg / midi_rel
            _n_notes_m = int((tr.get("metrics") or {}).get("notes", -1))
            if _n_notes_m == 0 or (not _mp_chk.exists()) or _mp_chk.stat().st_size == 0:
                print(
                    f"  [Handoff-ZeroNote-Passthrough] {tr['id']}: 0 transcribed notes -> "
                    f"downgrading midi to None (preserving wet/dry audio stems cleanly)",
                    flush=True,
                )
                midi_rel = None
            else:
                try:
                    _pm_chk = pretty_midi.PrettyMIDI(str(_mp_chk))
                    if not _pm_chk.instruments or sum(len(inst.notes) for inst in _pm_chk.instruments) == 0:
                        print(
                            f"  [Handoff-ZeroNote-Passthrough] {tr['id']}: empty PrettyMIDI -> "
                            f"downgrading midi to None (preserving wet/dry audio stems cleanly)",
                            flush=True,
                        )
                        midi_rel = None
                except Exception:
                    pass

        tracks_manifest.append({
            "id": tr["id"],
            "category": tr["category"],
            "role": tr["role"],
            "midi": midi_rel,
            "dry_stems": dry_list,
            "wet_stems": wet_list,
            "fx_only": fx_list,
            "irs": ir_list,
            "fx_key": fx_key,
            "instrument_brief": brief,
            "fx_recipe": fx_rec,
            "midi_metrics": tr["metrics"],
            "fx_measured": fx_meas,
        })

    mono_desc = (
        f"Mono (L == R, correlation {s23['original_mix_lr_corr']}); downstream agent may optionally widen stereo panning & reverb cleanly."
        if s23.get("original_mix_pure_mono")
        else f"True Stereo (L/R correlation {s23['original_mix_lr_corr']}, Side/Mid {s23['original_mix_side_vs_mid_db']} dB)."
    )

    manifest = {
        "package_version": "v6.2-universal-auto",
        "track_name": track_name,
        "split_mode": s23.get("split_mode", "zero_config_auto"),
        "stage2_cluster_backend": s23.get("stage2_cluster_backend", "legacy_clap"),
        "stage2_max_abs_split_residual": s23.get("stage2_max_abs_split_residual"),
        "stage2_split_residual_pass_1e6": s23.get("stage2_split_residual_pass_1e6"),
        "bpm": v6["bpm"],
        "beat_ms": v6["beat_ms"],
        "key": v6["key"],
        "key_confidence": v6.get("key_confidence", 0.0),
        "duration_s": v6["duration_s"],
        "sample_rate": v6["sample_rate"],
        "original_mix_channel_profile": mono_desc,
        "stem_conservation_snr_db": s23["conservation_snr_db"],
        "stem_conservation_snr_with_drums_residual_db": s23["conservation_snr_with_drums_residual_db"],
        "instrument_purity_audit": s23.get("instrument_purity_audit"),
        "reference_files": {
            "original_mix": "reference/original_mix.wav",
            "full_wet_mix": f"reference/{s23['wet_mix_file']}",
            "full_dry_mix": f"reference/{s23['dry_mix_file']}",
            "rendered_v6_instrumental_dry": "reference/rendered_v6_instrumental_dry.wav",
            **({"drums_unsplit": "reference/drums_unsplit.wav"} if _has_unsplit_drums else {}),
        },
        "combined_midi": {
            "instrumental": f"midi/{v6['instrumental_midi']}",
            "instrumental_daw_ready": f"midi/{v6['instrumental_daw_ready_midi']}",
            "with_vocal_guides": f"midi/{v6['with_vocal_guide_midi']}",
            "with_vocal_guides_daw_ready": f"midi/{v6['with_vocal_guide_daw_ready_midi']}",
        },
        "tracks": tracks_manifest,
    }

    manifest_path = pkg / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_agent_handoff_md(pkg / "AGENT_HANDOFF.md", manifest)

    # 6. Strict self-integrity audit (zero broken references allowed!)
    checked = 0
    for rel in list(manifest["reference_files"].values()) + list(manifest["combined_midi"].values()):
        p = pkg / rel
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"Handoff integrity failure: missing or empty {rel}")
        checked += 1
    for tr in manifest["tracks"]:
        for key in ("dry_stems", "wet_stems", "fx_only", "irs"):
            for rel in tr[key]:
                p = pkg / rel
                if not p.exists() or p.stat().st_size == 0:
                    raise RuntimeError(f"Handoff integrity failure: missing {rel} on {tr['id']}")
                checked += 1
        if tr.get("midi"):
            mp = pkg / tr["midi"]
            if not mp.exists() or mp.stat().st_size == 0:
                raise RuntimeError(f"Handoff integrity failure: missing MIDI {tr['midi']}")
            pm = pretty_midi.PrettyMIDI(str(mp))
            if not pm.instruments:
                raise RuntimeError(f"Handoff integrity failure: empty MIDI {tr['midi']}")
            checked += 1

    print(
        f"=== HANDOFF PACKAGE VERIFIED: {pkg} ({len(tracks_manifest)} tracks, {checked} assets verified, "
        f"conservation SNR={manifest['stem_conservation_snr_db']:.2f} dB) ===",
        flush=True,
    )
    return pkg


def main() -> None:
    ap = argparse.ArgumentParser(description="Build universal verified handoff package for any processed track.")
    ap.add_argument("track_name", help="Track slug under output/<track_name>/")
    ap.add_argument("--out-dir", type=Path, default=None, help="Override output handoff directory")
    args = ap.parse_args()
    build_handoff_package(args.track_name, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
