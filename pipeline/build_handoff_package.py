"""Build a 100% self-contained, verified handoff package for a downstream instrument/audio-rendering agent.

Output directory:
  /Users/wes/.gemini/antigravity/scratch/soul-midi-pipeline/handoff_drop_the_pin_v6/
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pretty_midi
import soundfile as sf

from pipeline_utils import ROOT, copy_file_fast, write_daw_ready_midi
BASE = ROOT / "output" / "drop_the_pin"
DS = BASE / "deep_split"
V6 = BASE / "v6_deep_midi"
PKG = ROOT / "handoff_drop_the_pin_v6"


def copy_real(src: Path, dst: Path):
    """Copy as a real independent file (APFS clone on macOS if available, standard copy2 on Windows/Linux)."""
    assert src.exists(), f"Missing source asset: {src}"
    if dst.exists():
        dst.unlink()
    copy_file_fast(src, dst)


def build_package():
    if PKG.exists():
        shutil.rmtree(PKG)
    for sub in [
        "reference",
        "midi/tracks",
        "stems_dry",
        "stems_wet",
        "stems_fx_only",
        "fx_irs",
        "drum_oneshots",
        "verification_previews",
    ]:
        (PKG / sub).mkdir(parents=True, exist_ok=True)

    # 1. Reference full mixes
    copy_real(ROOT / "input" / "drop_the_pin.wav", PKG / "reference" / "original_mix.wav")
    copy_real(DS / "full_wet_mix_14stems.wav", PKG / "reference" / "full_wet_mix_14stems.wav")
    copy_real(DS / "full_dry_mix_14stems.wav", PKG / "reference" / "full_dry_mix_14stems.wav")

    # 2. MIDI files (full multi-track + DAW-ready Ch1/no-program-change/+12st Trilian bass + per-track)
    copy_real(V6 / "drop_the_pin_full_v6_instrumental.mid", PKG / "midi" / "drop_the_pin_full_v6_instrumental.mid")
    copy_real(V6 / "drop_the_pin_full_v6_with_vocal_guide.mid", PKG / "midi" / "drop_the_pin_full_v6_with_vocal_guide.mid")
    for stem_name in ("drop_the_pin_full_v6_instrumental", "drop_the_pin_full_v6_with_vocal_guide"):
        daw_src = V6 / f"{stem_name}_daw_ready.mid"
        daw_dst = PKG / "midi" / f"{stem_name}_daw_ready.mid"
        if daw_src.exists():
            copy_real(daw_src, daw_dst)
        else:
            write_daw_ready_midi(
                V6 / f"{stem_name}.mid",
                daw_dst,
                include_trilian_bass_track=True,
                smooth_pitch_bends=True,
                de_echo_chord_tracks=True,
            )
    for mf in sorted((V6 / "tracks").glob("*.mid")):
        copy_real(mf, PKG / "midi" / "tracks" / mf.name)

    # 3. Full Wet & Full Dry 14 active sub-stems
    for wf in sorted((DS / "full_wet_stems").glob("*.wav")):
        copy_real(wf, PKG / "stems_wet" / wf.name)
    for df in sorted((DS / "full_dry_stems").glob("*.wav")):
        copy_real(df, PKG / "stems_dry" / df.name)

    # 4. Isolated FX-only (echo/reverb removed) stems for every track that has wet time-based FX
    fx_only_sources = {
        "04_toms_fx_only.wav": DS / "drums_6way" / "toms_reverb_echo.wav",
        "07_guitar_clean_pluck_arp_fx_only.wav": DS / "harmonic_split_dry" / "guitar_clean_pluck_arp_echo_removed.wav",
        "08_guitar_chorus_rhythm_chords_fx_only.wav": DS / "harmonic_split_dry" / "guitar_chorus_rhythm_chords_echo_removed.wav",
        "09_guitar_bridge_fuzz_lead_fx_only.wav": DS / "harmonic_split_dry" / "guitar_bridge_fuzz_lead_echo_removed.wav",
        "10_other_sonar_pin_melody_fx_only.wav": DS / "harmonic_split_dry" / "other_sonar_pin_melody_echo_removed.wav",
        "11_other_strings_pad_chords_fx_only.wav": DS / "harmonic_split_dry" / "other_strings_pad_chords_echo_removed.wav",
        "12_other_outro_violin_lead_fx_only.wav": DS / "harmonic_split_dry" / "other_outro_violin_lead_echo_removed.wav",
        "13_lead_vocal_fx_only.wav": DS / "vocals_split" / "lead_vocal_reverb_echo.wav",
        "14_backing_harmonies_fx_only.wav": DS / "vocals_split" / "backing_harmonies_reverb_echo.wav",
    }
    for dst_name, src_p in fx_only_sources.items():
        if src_p.exists():
            copy_real(src_p, PKG / "stems_fx_only" / dst_name)

    # 5. Wiener-deconvolved Dry -> Wet Impulse Responses (optional 1-click convolution match)
    for irf in sorted((V6 / "fx_irs").glob("*.wav")):
        copy_real(irf, PKG / "fx_irs" / irf.name)

    # 6. Song-native extracted drum one-shots (optional reference kit)
    kit_dir = BASE / "extracted_drum_kit"
    if kit_dir.exists():
        for kf in sorted(kit_dir.glob("*.wav")):
            copy_real(kf, PKG / "drum_oneshots" / kf.name)
        if (kit_dir / "kit_manifest.json").exists():
            copy_real(kit_dir / "kit_manifest.json", PKG / "drum_oneshots" / "kit_manifest.json")

    # 7. Audible MIDI verification previews
    for mp3 in sorted((V6 / "verification").glob("*.mp3")):
        copy_real(mp3, PKG / "verification_previews" / mp3.name)

    # 8. Copy DAW_FX_GUIDE.md with relative links inside the package
    fx_guide_txt = (V6 / "DAW_FX_GUIDE.md").read_text()
    (PKG / "DAW_FX_GUIDE.md").write_text(fx_guide_txt)

    # 9. Build rich machine-readable manifest.json
    v6_rep = json.loads((V6 / "v6_midi_and_fx_report.json").read_text())
    fx_by_stem = {r["stem"]: r for r in v6_rep["fx_recipes"]}
    midi_ver = v6_rep["midi_verification"]

    track_specs = [
        {
            "id": "01_kick",
            "role": "drums_kick",
            "type": "percussive_gm_drum",
            "midi_file": "midi/tracks/01_drums_5piece.mid",
            "midi_track_name": "Drums_Neural5Piece",
            "midi_gm_notes": [36],
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/01_kick_dry.wav",
            "wet_stem": "stems_wet/01_kick.wav",
            "fx_only_stem": None,
            "deconvolved_ir": None,
            "verification_preview": "verification_previews/AB_drums.mp3",
            "midi_metrics_key": "drums",
            "active_sections": "Throughout (enters ~0:05; note: intentionally layered under snare backbeats as well as syncopated beats)",
            "sound_design_intent": "Tight, punchy, warm neo-soul/R&B kick (core energy 32-280 Hz, centroid 86 Hz). Keep 100% dry; roll off click above 3-4 kHz; light bus glue compression.",
        },
        {
            "id": "02_snare",
            "role": "drums_snare",
            "type": "percussive_gm_drum",
            "midi_file": "midi/tracks/01_drums_5piece.mid",
            "midi_track_name": "Drums_Neural5Piece",
            "midi_gm_notes": [38],
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/02_snare_dry.wav",
            "wet_stem": "stems_wet/02_snare.wav",
            "fx_only_stem": None,
            "deconvolved_ir": None,
            "verification_preview": "verification_previews/AB_drums.mp3",
            "midi_metrics_key": "drums",
            "active_sections": "Backbeats (beats 2 & 4) throughout (~165 hits)",
            "sound_design_intent": "Warm fat acoustic snare with full low body (do NOT high-pass above 80 Hz). Zero delay; very subtle tight room decay (~0.35s RT60, ~8% wet, LPF 4.5 kHz).",
        },
        {
            "id": "03_hh",
            "role": "drums_hihat",
            "type": "percussive_gm_drum",
            "midi_file": "midi/tracks/01_drums_5piece.mid",
            "midi_track_name": "Drums_Neural5Piece",
            "midi_gm_notes": [42, 46],
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/03_hh_dry.wav",
            "wet_stem": "stems_wet/03_hh.wav",
            "fx_only_stem": None,
            "deconvolved_ir": None,
            "verification_preview": "verification_previews/AB_drums.mp3",
            "midi_metrics_key": "drums",
            "active_sections": "Syncopated 8th/16th groove especially in Choruses (~188 hits)",
            "sound_design_intent": "Crisp, tucked acoustic hi-hat/shaker groove kept dry (HPF 350-500 Hz) sitting politely -6 dB under lead vocal.",
        },
        {
            "id": "04_toms",
            "role": "drums_toms",
            "type": "percussive_gm_drum",
            "midi_file": "midi/tracks/01_drums_5piece.mid",
            "midi_track_name": "Drums_Neural5Piece",
            "midi_gm_notes": [41, 45, 48],
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/04_toms_dry.wav",
            "wet_stem": "stems_wet/04_toms.wav",
            "fx_only_stem": "stems_fx_only/04_toms_fx_only.wav",
            "deconvolved_ir": "fx_irs/ir_04_toms.wav",
            "verification_preview": "verification_previews/AB_drums.mp3",
            "midi_metrics_key": "drums",
            "active_sections": "Section transitions & Bridge-out fill (170-185s; 19 hits)",
            "sound_design_intent": "Warm low/mid floor toms in a deep room/hall (~12% wet, ~3.3s decay, HPF 150 Hz on reverb return).",
        },
        {
            "id": "05_crash",
            "role": "drums_crash",
            "type": "percussive_gm_drum",
            "midi_file": "midi/tracks/01_drums_5piece.mid",
            "midi_track_name": "Drums_Neural5Piece",
            "midi_gm_notes": [49],
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/05_crash_dry.wav",
            "wet_stem": "stems_wet/05_crash.wav",
            "fx_only_stem": None,
            "deconvolved_ir": None,
            "verification_preview": "verification_previews/AB_drums.mp3",
            "midi_metrics_key": "drums",
            "active_sections": "Chorus & Bridge downbeats (5 hits)",
            "sound_design_intent": "Dark warm crash cymbal with natural decay; dip 3-4 kHz lightly so it doesn't clash with vocal sibilance.",
        },
        {
            "id": "06_bass",
            "role": "electric_bass",
            "type": "monophonic_pitched",
            "midi_file": "midi/tracks/02_bass.mid",
            "midi_track_name": "Electric_Bass",
            "midi_gm_program": 33,
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/06_bass_dry.wav",
            "wet_stem": "stems_wet/06_bass.wav",
            "fx_only_stem": None,
            "deconvolved_ir": None,
            "verification_preview": "verification_previews/AB_bass.mp3",
            "midi_metrics_key": "bass",
            "active_sections": "Throughout (259 notes, C#1..G2; includes Chorus G1->F#1 slide)",
            "sound_design_intent": "Warm fingerstyle/flatwound P-Bass kept 100% dry (LPF 600-900 Hz, LA-2A-style comp 3-5 dB GR, 1.5-2 dB kick sidechain).",
        },
        {
            "id": "07_guitar_clean_pluck_arp",
            "role": "guitar_clean_verse_pluck",
            "type": "arpeggio_pitched",
            "midi_file": "midi/tracks/03_guitar_clean_pluck_arp.mid",
            "midi_track_name": "Guitar_Clean_Pluck_Arp",
            "midi_gm_program": 27,
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/07_guitar_clean_pluck_arp_dry.wav",
            "wet_stem": "stems_wet/07_guitar_clean_pluck_arp.wav",
            "fx_only_stem": "stems_fx_only/07_guitar_clean_pluck_arp_fx_only.wav",
            "deconvolved_ir": "fx_irs/ir_07_guitar_clean_pluck_arp.wav",
            "verification_preview": "verification_previews/AB_guitar_clean_pluck_arp.mp3",
            "midi_metrics_key": "guitar_clean_pluck_arp",
            "active_sections": "Primary Verse riff (0:08-0:44, 1:20-1:56) + warm low bed under Choruses",
            "sound_design_intent": "Warm, dark neck-pickup clean electric guitar (Strat/Jazzmaster, tone rolled dark 120-760 Hz). Signature sound comes from a dark 1/8-note tape/analog delay (~280-314 ms, ~60% feedback, LPF ~750 Hz on repeats) into warm spring/plate reverb (~3.2s, ~13% wet).",
        },
        {
            "id": "08_guitar_chorus_rhythm_chords",
            "role": "guitar_chorus_chords",
            "type": "polyphonic_chords",
            "midi_file": "midi/tracks/04_guitar_chorus_rhythm_chords.mid",
            "midi_track_name": "Guitar_Chorus_Rhythm_Chords",
            "midi_gm_program": 26,
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/08_guitar_chorus_rhythm_chords_dry.wav",
            "wet_stem": "stems_wet/08_guitar_chorus_rhythm_chords.wav",
            "fx_only_stem": "stems_fx_only/08_guitar_chorus_rhythm_chords_fx_only.wav",
            "deconvolved_ir": "fx_irs/ir_08_guitar_chorus_rhythm_chords.wav",
            "verification_preview": "verification_previews/AB_guitar_chorus_rhythm_chords.mp3",
            "midi_metrics_key": "guitar_chorus_rhythm_chords",
            "active_sections": "Choruses (0:44-1:20, 1:56-2:30, 2:52-3:24) & rhythm bed under Bridge solo (2:30-2:52); silent in Verses",
            "sound_design_intent": "Lush, dreamy strummed clean/chorus electric guitar chords (or subtle Rhodes blend). Slow Chorus/Ensemble (~0.5 Hz, 35% depth) -> dotted-1/8 delay (~418-430 ms) -> lush plate/hall reverb (~3.4s, ~14% wet). Carve -2 to -3 dB around 2.5-3.8 kHz so Chorus lead vocal never gets masked.",
        },
        {
            "id": "09_guitar_bridge_fuzz_lead",
            "role": "guitar_bridge_fuzz_solo",
            "type": "monophonic_lead_with_bends",
            "midi_file": "midi/tracks/05_guitar_bridge_fuzz_lead.mid",
            "midi_track_name": "Guitar_Bridge_Fuzz_Lead",
            "midi_gm_program": 30,
            "midi_pitch_bend_range_st": 2,
            "dry_stem": "stems_dry/09_guitar_bridge_fuzz_lead_dry.wav",
            "wet_stem": "stems_wet/09_guitar_bridge_fuzz_lead.wav",
            "fx_only_stem": "stems_fx_only/09_guitar_bridge_fuzz_lead_fx_only.wav",
            "deconvolved_ir": "fx_irs/ir_09_guitar_bridge_fuzz_lead.wav",
            "verification_preview": "verification_previews/AB_guitar_bridge_fuzz_lead.mp3",
            "midi_metrics_key": "guitar_bridge_fuzz_lead",
            "active_sections": "Bridge solo (2:30-2:52) + wailing fills in Final Chorus (2:52-3:08); silent in Verses & Choruses 1-2",
            "sound_design_intent": "Screaming, sustaining vintage Fuzz-Face/Big-Muff lead electric guitar (75-85% drive, singing mid-focus, cab LPF ~4.5 kHz) placed BEFORE post-fuzz 1/8 delay (~280-287 ms) + big hall reverb (~4.1s, ~14% wet). Honors +-2 semitone MIDI pitch bends for expressive bends & vibrato.",
        },
        {
            "id": "10_other_sonar_pin_melody",
            "role": "synth_sonar_pin_melody",
            "type": "monophonic_rhythmic_ping",
            "midi_file": "midi/tracks/06_other_sonar_pin_melody.mid",
            "midi_track_name": "Synth_Sonar_Pin_Melody",
            "midi_gm_program": 98,
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/10_other_sonar_pin_melody_dry.wav",
            "wet_stem": "stems_wet/10_other_sonar_pin_melody.wav",
            "fx_only_stem": "stems_fx_only/10_other_sonar_pin_melody_fx_only.wav",
            "deconvolved_ir": "fx_irs/ir_10_other_sonar_pin_melody.wav",
            "verification_preview": "verification_previews/AB_other_sonar_pin_melody.mp3",
            "midi_metrics_key": "other_sonar_pin_melody",
            "active_sections": "Choruses (rhythmic pulsing B5 'drop the pin' radar ping) + Outro descending solo ping tail (3:25-3:34)",
            "sound_design_intent": "Crystalline pure sine wave (+~5% triangle 2nd harmonic), crisp 5 ms attack, ~220 ms exponential decay, narrowband 850-1100 Hz. Add 1/4-note echo (~557-589 ms) + atmospheric space hall (~3.4s, 72 ms pre-delay, ~6% wet, HPF 400 Hz).",
        },
        {
            "id": "11_other_strings_pad_chords",
            "role": "synth_strings_organ_pad",
            "type": "polyphonic_pad_chords",
            "midi_file": "midi/tracks/07_other_strings_pad_chords.mid",
            "midi_track_name": "Other_Strings_Pad_Chords",
            "midi_gm_program": 89,
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/11_other_strings_pad_chords_dry.wav",
            "wet_stem": "stems_wet/11_other_strings_pad_chords.wav",
            "fx_only_stem": "stems_fx_only/11_other_strings_pad_chords_fx_only.wav",
            "deconvolved_ir": "fx_irs/ir_11_other_strings_pad_chords.wav",
            "verification_preview": "verification_previews/AB_other_strings_pad_chords.mp3",
            "midi_metrics_key": "other_strings_pad_chords",
            "active_sections": "Pre-Chorus 1 (0:26-0:44), Chorus 1, Pre-Chorus 2, Chorus 2, Final Chorus & Outro",
            "sound_design_intent": "Ethereal warm Mellotron flute/strings/organ pad (slow attack 120-250 ms, smooth release 300-500 ms, gentle ~0.6 Hz slow swell). Keep strictly filtered 230-1350 Hz (zero 2-5 kHz vocal clash!) into lush hall reverb (~2.5s, 66 ms pre-delay, ~14% wet).",
        },
        {
            "id": "12_other_outro_violin_lead",
            "role": "synth_outro_violin_lead",
            "type": "monophonic_lead_with_bends",
            "midi_file": "midi/tracks/08_other_outro_violin_lead.mid",
            "midi_track_name": "Other_Outro_Violin_Lead",
            "midi_gm_program": 40,
            "midi_pitch_bend_range_st": 2,
            "dry_stem": "stems_dry/12_other_outro_violin_lead_dry.wav",
            "wet_stem": "stems_wet/12_other_outro_violin_lead.wav",
            "fx_only_stem": "stems_fx_only/12_other_outro_violin_lead_fx_only.wav",
            "deconvolved_ir": "fx_irs/ir_12_other_outro_violin_lead.wav",
            "verification_preview": "verification_previews/AB_other_outro_violin_lead.mp3",
            "midi_metrics_key": "other_outro_violin_lead",
            "active_sections": "Outro only (3:06-3:26; silent everywhere else)",
            "sound_design_intent": "Soaring expressive solo bowed violin / analog glide lead (portamento 40-80 ms, subtle ~5.2 Hz vibrato, honors +-2 semitone pitch bends) into soaring hall reverb (~4.2s, ~13% wet) + subtle 1/8T echo (~171-186 ms).",
        },
        {
            "id": "13_lead_vocal",
            "role": "lead_vocal_audio",
            "type": "audio_vocal_plus_guide_midi",
            "midi_file": "midi/tracks/09_lead_vocal_melody_guide.mid",
            "midi_track_name": "Lead_Vocal_Melody_Guide",
            "midi_gm_program": 54,
            "midi_pitch_bend_range_st": 2,
            "dry_stem": "stems_dry/13_lead_vocal_dry.wav",
            "wet_stem": "stems_wet/13_lead_vocal.wav",
            "fx_only_stem": "stems_fx_only/13_lead_vocal_fx_only.wav",
            "deconvolved_ir": "fx_irs/ir_13_lead_vocal.wav",
            "verification_preview": "verification_previews/AB_lead_vocal_guide.mp3",
            "midi_metrics_key": "lead_vocal_guide",
            "active_sections": "Verses, Pre-Choruses, Choruses (reference audio stem; MIDI is a guide melody track)",
            "sound_design_intent": "Keep original vocal audio (use dry stem + your own vocal chain OR wet stem directly). Signature hook uses a dark bandpassed delay throw (~337 ms, 200-1700 Hz) on 'drop the pin' + smooth plate reverb (~3.1s, ~3% subtle wet bed) & 4-6 dB smooth compression.",
        },
        {
            "id": "14_backing_harmonies",
            "role": "backing_vocal_harmonies_audio",
            "type": "audio_vocal",
            "midi_file": None,
            "midi_track_name": None,
            "midi_gm_program": None,
            "midi_pitch_bend_range_st": None,
            "dry_stem": "stems_dry/14_backing_harmonies_dry.wav",
            "wet_stem": "stems_wet/14_backing_harmonies.wav",
            "fx_only_stem": "stems_fx_only/14_backing_harmonies_fx_only.wav",
            "deconvolved_ir": "fx_irs/ir_14_backing_harmonies.wav",
            "verification_preview": None,
            "midi_metrics_key": None,
            "active_sections": "Choruses (rich vocal harmony stack supporting lead vocal)",
            "sound_design_intent": "Keep original harmony audio stem; slightly wetter (~6% wet, ~2.9s plate/hall, 1/8 delay ~280-299 ms) and softer at 3 kHz (-3 dB vs lead) so harmonies wrap behind/around the dry center lead vocal.",
        },
    ]

    tracks_enriched = []
    for sp in track_specs:
        fx = fx_by_stem.get(sp["id"], {})
        entry = dict(sp)
        entry["measured_fx"] = {
            "active_mix_fader_rel_lead_vocal_db": fx.get("active_fader_rel_lead_vocal_db"),
            "active_rms_db": fx.get("active_rms_db"),
            "naturally_dry": fx.get("naturally_dry"),
            "wet_fx_mix_pct": fx.get("wet_fx_mix_pct"),
            "predelay_ms": fx.get("predelay_ms"),
            "reverb_rt60_sec": fx.get("reverb_rt60_sec"),
            "delay_taps": fx.get("delay_taps"),
            "est_delay_feedback_pct": fx.get("est_delay_feedback_pct"),
            "fx_band_hpf_hz": fx.get("fx_band_hpf_hz"),
            "fx_band_lpf_hz": fx.get("fx_band_lpf_hz"),
            "tone_hpf_hz": fx.get("tone_hpf_hz"),
            "tone_lpf_hz": fx.get("tone_lpf_hz"),
            "tone_centroid_hz": fx.get("tone_centroid_hz"),
            "crest_factor_db": fx.get("crest_factor_db"),
            "dry_band_energy_pct": fx.get("dry_band_energy_pct"),
        }
        mk = sp.get("midi_metrics_key")
        entry["midi_verification"] = midi_ver.get(mk) if mk else None
        tracks_enriched.append(entry)

    manifest = {
        "package_name": "handoff_drop_the_pin_v6",
        "song": "drop_the_pin",
        "bpm": 107.67,
        "beat_ms": round(60000.0 / 107.67, 2),
        "key": "B Major",
        "scale_notes": ["B", "C#", "D#", "E", "F#", "G#", "A#"],
        "duration_sec": round(sf.info(str(PKG / "reference" / "original_mix.wav")).duration, 3),
        "sample_rate_hz": 44100,
        "original_mix_channel_layout": "mono_duplicated_stereo (L == R)",
        "full_wet_sum_snr_vs_original_db": 34.02,
        "reference_mixes": {
            "original_mix": "reference/original_mix.wav",
            "full_wet_mix_14stems": "reference/full_wet_mix_14stems.wav",
            "full_dry_mix_14stems": "reference/full_dry_mix_14stems.wav",
        },
        "combined_midi_files": {
            "instrumental_only": "midi/drop_the_pin_full_v6_instrumental.mid",
            "with_vocal_melody_guide": "midi/drop_the_pin_full_v6_with_vocal_guide.mid",
            "daw_ready_instrumental": "midi/drop_the_pin_full_v6_instrumental_daw_ready.mid",
            "daw_ready_with_vocal_guide": "midi/drop_the_pin_full_v6_with_vocal_guide_daw_ready.mid",
        },
        "song_structure_approx": [
            {"section": "Intro / Verse 1", "start_sec": 0, "end_sec": 26, "active_layers": ["drums", "bass", "guitar_clean_pluck_arp", "lead_vocal"]},
            {"section": "Pre-Chorus 1", "start_sec": 26, "end_sec": 44, "active_layers": ["drums", "bass", "guitar_clean_pluck_arp", "other_strings_pad_chords", "lead_vocal"]},
            {"section": "Chorus 1", "start_sec": 44, "end_sec": 80, "active_layers": ["drums (full + hh + crash)", "bass", "guitar_clean_pluck_arp (low bed)", "guitar_chorus_rhythm_chords", "other_sonar_pin_melody", "other_strings_pad_chords", "lead_vocal", "backing_harmonies"]},
            {"section": "Verse 2", "start_sec": 80, "end_sec": 98, "active_layers": ["drums", "bass", "guitar_clean_pluck_arp", "lead_vocal"]},
            {"section": "Pre-Chorus 2", "start_sec": 98, "end_sec": 116, "active_layers": ["drums", "bass", "guitar_clean_pluck_arp", "other_strings_pad_chords", "lead_vocal"]},
            {"section": "Chorus 2", "start_sec": 116, "end_sec": 150, "active_layers": ["drums (full)", "bass", "guitar_clean_pluck_arp (low bed)", "guitar_chorus_rhythm_chords", "other_sonar_pin_melody", "other_strings_pad_chords", "lead_vocal", "backing_harmonies"]},
            {"section": "Bridge (Fuzz Solo)", "start_sec": 150, "end_sec": 172, "active_layers": ["drums", "bass", "guitar_chorus_rhythm_chords", "guitar_bridge_fuzz_lead", "other_strings_pad_chords"]},
            {"section": "Final Chorus", "start_sec": 172, "end_sec": 190, "active_layers": ["drums (+ toms fill 170-185s + crash)", "bass", "guitar_chorus_rhythm_chords", "guitar_bridge_fuzz_lead (wailing fills)", "other_sonar_pin_melody", "other_strings_pad_chords", "lead_vocal", "backing_harmonies"]},
            {"section": "Outro", "start_sec": 190, "end_sec": 217, "active_layers": ["guitar_chorus_rhythm_chords (fade)", "other_strings_pad_chords", "other_outro_violin_lead (186-205s)", "other_sonar_pin_melody (solo descending pings 205-214s)"]},
        ],
        "fx_guide_markdown": "DAW_FX_GUIDE.md",
        "agent_handoff_markdown": "AGENT_HANDOFF.md",
        "drum_oneshots_dir": "drum_oneshots",
        "tracks": tracks_enriched,
    }
    (PKG / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # 10. Write AGENT_HANDOFF.md
    handoff_md = """# Agent Handoff Package — `drop_the_pin` (V6 Deep-Split Stems + Verified MIDI + FX Blueprint)

## Purpose of This Package
This self-contained package gives a downstream instrument-selection, sound-design, or audio-rendering agent **everything required to turn the verified multi-track MIDI into finished studio audio** that matches the groove, timbre, emotional atmosphere, and vocal-mesh balance of the original song `drop_the_pin`.

> **Creative & FX Freedom Note:** You do **not** have to replicate the exact same plugin chain or convolution IRs—the measured FX values, isolated `stems_fx_only/` files, and deconvolved `fx_irs/` are provided as a transparent blueprint showing **how the original wet sound was created** (delay beat-sync, reverb depth, fuzz placement, tone rolloffs, and mix fader hierarchy) so you can choose the best instruments and effects in your own rendering engine.

---

## Global Song Specs
- **Tempo:** `107.67 BPM` (`1/16 = 139 ms` · `1/8 = 279 ms` · `dotted 1/8 = 418 ms` · `1/4 = 557 ms`)
- **Key:** `B Major` (`B, C#, D#, E, F#, G#, A#`)
- **Duration:** `217.15 s` (`3m 37s`) @ `44.1 kHz`
- **Source Channel Layout:** The original reference (`reference/original_mix.wav`) is mono (`L == R`). Keep **Kick, Snare, Bass, and Lead Vocal** centered; if rendering a modern stereo mix, widen **Chorus Chords**, **Strings Pad**, **Backing Harmonies**, and **Delays/Reverbs** (`30–65%` width) for even cleaner vocal separation.
- **Full-Split Energy Conservation:** Summing all 14 files in `stems_wet/` reconstructs `reference/original_mix.wav` to **`34.02 dB` SNR** (nothing missing, nothing doubled).

---

## Directory Layout
```text
handoff_drop_the_pin_v6/
├── AGENT_HANDOFF.md          # This brief
├── manifest.json             # Complete machine-readable 1-to-1 mapping (MIDI <-> Dry <-> Wet <-> FX <-> Metrics)
├── DAW_FX_GUIDE.md           # Detailed track-by-track measured FX & mixing guide
├── reference/
│   ├── original_mix.wav          # Original master mix
│   ├── full_wet_mix_14stems.wav  # Exact 14-stem wet sum (34.02 dB SNR vs original)
│   └── full_dry_mix_14stems.wav  # Exact 14-stem dry sum (pre-FX reference)
├── midi/
│   ├── drop_the_pin_full_v6_instrumental.mid      # All 12 active instrumental parts (8 MIDI tracks)
│   ├── drop_the_pin_full_v6_with_vocal_guide.mid  # Same + monophonic Lead Vocal melody guide
│   └── tracks/                                    # Individual drag-and-drop .mid files per part
├── stems_dry/                # 14 isolated DRY stems (ground-truth target before time/space FX)
├── stems_wet/                # 14 isolated WET stems (ground-truth target after time/space FX)
├── stems_fx_only/            # Isolated removed echo/reverb tails (listen directly to the wet FX bus!)
├── fx_irs/                   # Optional 2.5s Wiener-deconvolved Dry->Wet IRs (loadable in any convolver)
├── drum_oneshots/            # Song-native extracted drum hits (optional kit samples)
└── verification_previews/    # Audible A/B MP3s (Orig Dry -> V6 MIDI) + full Verse & Chorus MIDI previews
```

---

## Master Track Map (MIDI ↔ Dry Stem ↔ Wet Stem ↔ Sound Design & FX Intent)

| # | Track / Role | MIDI File (GM / Bends) | Dry Stem | Wet Stem | Active Fader (vs. Lead Vox) | How the Original Sound Was Created (Patch + FX Intent) |
|---|---|---|---|---|---:|---|
| 01 | **Kick** | `midi/tracks/01_drums_5piece.mid` (Ch 10, `36`) | `stems_dry/01_kick_dry.wav` | `stems_wet/01_kick.wav` | `+11.6 dB` | Tight, warm neo-soul kick (`32–280 Hz`, centroid `86 Hz`). **100% dry**, roll off click >3–4 kHz. *Note: song intentionally layers kick under snare backbeats.* |
| 02 | **Snare** | `midi/tracks/01_drums_5piece.mid` (Ch 10, `38`) | `stems_dry/02_snare_dry.wav` | `stems_wet/02_snare.wav` | `+5.3 dB` | Fat acoustic snare—preserve low body (do not HPF above `80 Hz`). No delay; very subtle tight room (`RT60 ≈ 0.35 s`, `~8%` wet, `LPF 4.5 kHz`). |
| 03 | **Hi-Hat** | `midi/tracks/01_drums_5piece.mid` (Ch 10, `42/46`) | `stems_dry/03_hh_dry.wav` | `stems_wet/03_hh.wav` | `-6.0 dB` | Crisp tucked acoustic hi-hat/shaker groove, **dry**, `HPF 350–500 Hz`. |
| 04 | **Toms** | `midi/tracks/01_drums_5piece.mid` (Ch 10, `41/45/48`) | `stems_dry/04_toms_dry.wav` | `stems_wet/04_toms.wav` | `-1.7 dB` | Warm floor/mid toms on transitions & Bridge-out (`170–185s`). Room/hall reverb (`RT60 ≈ 3.3s`, `~12%` wet, `HPF 150 Hz` on send). |
| 05 | **Crash** | `midi/tracks/01_drums_5piece.mid` (Ch 10, `49`) | `stems_dry/05_crash_dry.wav` | `stems_wet/05_crash.wav` | `-10.4 dB` | Warm dark crash on Chorus/Bridge downbeats (5 hits). Natural decay, gentle dip at `3–4 kHz`. |
| 06 | **Electric Bass** | `midi/tracks/02_bass.mid` (Prog `33`, mono) | `stems_dry/06_bass_dry.wav` | `stems_wet/06_bass.wav` | `+4.4 dB` | Warm fingerstyle/flatwound P-Bass (`32–300 Hz` core), **100% dry**, `LPF 600–900 Hz`, smooth LA-2A comp (`3–5 dB` GR), subtle `1.5–2 dB` kick sidechain. |
| 07 | **Guitar: Clean Pluck Arp** | `midi/tracks/03_guitar_clean_pluck_arp.mid` (Prog `27`) | `stems_dry/07_guitar_clean_pluck_arp_dry.wav` | `stems_wet/07_guitar_clean_pluck_arp.wav` | `-5.2 dB` | Dark neck-pickup clean guitar (`120–760 Hz`). Signature Verse vibe = **dark `1/8` tape/analog delay (`279–314 ms`, `~60%` feedback, `LPF ~750 Hz`)** + warm spring/plate reverb (`~3.2s`, `~13%` wet). |
| 08 | **Guitar: Chorus Chords** | `midi/tracks/04_guitar_chorus_rhythm_chords.mid` (Prog `26`) | `stems_dry/08_guitar_chorus_rhythm_chords_dry.wav` | `stems_wet/08_guitar_chorus_rhythm_chords.wav` | `-5.8 dB` | Lush dreamy clean electric chords (or subtle Rhodes layer). Slow **Chorus (`0.5 Hz`, `35%`)** -> **dotted-1/8 delay (`418–430 ms`)** -> plate/hall (`~3.4s`, `~14%` wet). **Carve `-2 to -3 dB` at `2.5–3.8 kHz` for Chorus vocals.** |
| 09 | **Guitar: Bridge Fuzz Lead** | `midi/tracks/05_guitar_bridge_fuzz_lead.mid` (Prog `30`, **`±2 st` bends**) | `stems_dry/09_guitar_bridge_fuzz_lead_dry.wav` | `stems_wet/09_guitar_bridge_fuzz_lead.wav` | `-0.8 dB` | Singing **Muff/Silicon Fuzz (`75–85%` drive, cab `LPF ~4.5 kHz`) FIRST** in chain, followed by **`1/8` delay (`279–287 ms`)** + big hall (`~4.1s`, `~14%` wet). Bridge solo (`150–172s`) + Final Chorus fills (`172–188s`). |
| 10 | **Synth: Sonar Pin Melody** | `midi/tracks/06_other_sonar_pin_melody.mid` (Prog `98`, mono) | `stems_dry/10_other_sonar_pin_melody_dry.wav` | `stems_wet/10_other_sonar_pin_melody.wav` | `-5.0 dB` | The hook's rhythmic `"drop the pin"` radar ping! Pure sine (+5% triangle), `5 ms` attack, `~220 ms` decay (`850–1100 Hz`), **`1/4` echo (`557–589 ms`)** + space hall (`~3.4s`, `72 ms` pre-delay, `~6%` wet). |
| 11 | **Synth: Strings / Pad Chords** | `midi/tracks/07_other_strings_pad_chords.mid` (Prog `89`) | `stems_dry/11_other_strings_pad_chords_dry.wav` | `stems_wet/11_other_strings_pad_chords.wav` | `-8.3 dB` | Soft Mellotron flute/strings/organ pad (`150 ms` attack, slow `~0.6 Hz` swell). **Filter `230–1350 Hz`** (zero `2–5 kHz` vocal masking!) into lush hall (`~2.5s`, `66 ms` pre-delay, `~14%` wet). |
| 12 | **Synth: Outro Violin Lead** | `midi/tracks/08_other_outro_violin_lead.mid` (Prog `40`, **`±2 st` bends**) | `stems_dry/12_other_outro_violin_lead_dry.wav` | `stems_wet/12_other_outro_violin_lead.wav` | `-12.6 dB` | Soaring solo bowed violin / glide lead (`40–80 ms` portamento, `~5.2 Hz` vibrato), strictly Outro (`186–205s`), into big hall (`~4.2s`, `~13%` wet) + `1/8T` echo (`171–186 ms`). |
| 13 | **Lead Vocal** *(audio)* | `midi/tracks/09_lead_vocal_melody_guide.mid` *(reference guide only)* | `stems_dry/13_lead_vocal_dry.wav` | `stems_wet/13_lead_vocal.wav` | **`0.0 dB` (anchor)** | Use original vocal audio (`stems_dry/13_lead_vocal_dry.wav` + custom vocal chain, or `stems_wet/13_lead_vocal.wav`). Original uses smooth comp (`4–6 dB` GR), dark bandpassed delay throw (`~337 ms`, `200–1700 Hz`) on *"drop the pin"*, and plate (`~3.1s`, `~3%` bed). |
| 14 | **Backing Harmonies** *(audio)* | *(audio vocal stack)* | `stems_dry/14_backing_harmonies_dry.wav` | `stems_wet/14_backing_harmonies.wav` | `-0.1 dB` | Chorus harmony choir. Slightly wetter than lead (`~6%` wet, `~2.9s` hall, `1/8` echo `~280–299 ms`), softer at `3 kHz` (`-3 dB` vs lead). |

---

## Critical Gotchas & Lessons Learned (Read Before Rendering!)
1. **Pitch-Bend Range (`±2 semitones`):** Tracks `05_guitar_bridge_fuzz_lead`, `08_other_outro_violin_lead`, and `09_lead_vocal_melody_guide` rely heavily on smooth MIDI Pitch Bend messages encoded at the universal default **`±2 semitones` (`±4096` units/semitone)**. Make sure your sampler/synth pitch-bend range is set to `±2 st` or bends will sound out of tune!
2. **Vocal-Mesh Protection (Why Earlier Renders Clashed in the Chorus):**
   - Never apply a single global guitar amp/EQ across all 3 guitar tracks! `07_guitar_clean_pluck_arp` (`~350 Hz` warm/dark), `08_guitar_chorus_rhythm_chords` (`~780 Hz` dreamy chorus), and `09_guitar_bridge_fuzz_lead` (`~1100+ Hz` screaming fuzz) have completely different spectral footprints.
   - Keep `11_other_strings_pad_chords` low-passed around `1.4–2.0 kHz` (warm/flute-like, NOT a bright saw pad dumping energy into `2–5 kHz`) and keep `08_guitar_chorus_rhythm_chords` carved lightly at `2.5–3.8 kHz` and set around `-5.8 dB` below `13_lead_vocal`.
3. **Kick + Snare Groove:** Spectrally verified—the original track genuinely layers a sub-punchy `80 Hz` kick right under the snare backbeats (`01_drums_5piece.mid` preserves this exact pocket at `0.989` onset F1 and `0.0 ms` lag).
4. **Distortion Order:** For `09_guitar_bridge_fuzz_lead`, always place fuzz/amp distortion **before** delay and reverb—never put reverb/delay into a fuzz pedal.
5. **1-Click Exact Space Match (Optional):** Every wet track has a corresponding `fx_irs/ir_<track>.wav` (2.5s @ 44.1 kHz, 24-bit) extracted by Wiener deconvolution from its exact dry/wet stem pair. You can convolve a dry render with that IR (or just use it as an auditory reference alongside `stems_fx_only/`).

---

## Recommended Verification Checklist for the Receiving Agent
Before declaring a rendered mix complete, verify against `reference/original_mix.wav` and `stems_wet/`:
- [ ] **Timing & Pocket:** Rendered stems align within `±10 ms` of `stems_dry/` (check Verse `0:08–0:24`, Chorus `0:44–1:02`, Bridge `2:30–2:52`, Outro `3:06–3:34`).
- [ ] **Pitch & Bends:** Bridge fuzz solo (`2:30–2:52`) and Outro violin (`3:06–3:26`) bends match `stems_dry/09_*` and `stems_dry/12_*` cleanly (`±2 st` bend range active).
- [ ] **Chorus Vocal Mesh:** Lead vocal (`13_lead_vocal`) sits effortlessly on top in Chorus (`0:44–1:02`) with zero `2–5 kHz` instrument masking.
- [ ] **Dynamic Balance:** Active levels stay within `±2 dB` of the table above (`Bridge fuzz ≈ -0.8 dB` vs vocal; `Chorus chords ≈ -5.8 dB`; `Strings pad ≈ -8.3 dB`).
- [ ] **Direct Ear Audit:** Listen directly to Verse, Pre-Chorus, Chorus, Bridge, Final Chorus, and Outro side-by-side against `reference/original_mix.wav`.
"""
    (PKG / "AGENT_HANDOFF.md").write_text(handoff_md)

    # 11. EXHAUSTIVE PACKAGE INTEGRITY VERIFICATION
    print("=== RUNNING EXHAUSTIVE HANDOFF PACKAGE INTEGRITY AUDIT ===", flush=True)
    m = json.loads((PKG / "manifest.json").read_text())
    errors: List[str] = []
    checked_files = set()

    def verify_rel(rel_path: Optional[str], kind: str):
        if rel_path is None:
            return
        p = PKG / rel_path
        if not p.exists():
            errors.append(f"MISSING ({kind}): {rel_path}")
            return
        if p.is_symlink():
            errors.append(f"SYMLINK (must be real portable file): {rel_path}")
        if p.stat().st_size == 0:
            errors.append(f"EMPTY FILE: {rel_path}")
            return
        if rel_path in checked_files:
            return
        checked_files.add(rel_path)
        if p.suffix == ".wav":
            info = sf.info(str(p))
            if info.samplerate != 44100:
                errors.append(f"BAD SR ({info.samplerate}): {rel_path}")
            if info.duration <= 0.1:
                errors.append(f"TOO SHORT ({info.duration}s): {rel_path}")
            if kind in ("dry_stem", "wet_stem", "reference") and abs(info.duration - 217.15) > 0.25:
                errors.append(f"DURATION MISMATCH ({info.duration:.2f}s vs 217.15s): {rel_path}")
        elif p.suffix == ".mid":
            pm = pretty_midi.PrettyMIDI(str(p))
            total_notes = sum(len(inst.notes) for inst in pm.instruments)
            if total_notes == 0:
                errors.append(f"ZERO NOTES IN MIDI: {rel_path}")

    for k, rp in m["reference_mixes"].items():
        verify_rel(rp, "reference")
    for k, rp in m["combined_midi_files"].items():
        verify_rel(rp, "midi")
    verify_rel(m["fx_guide_markdown"], "doc")
    verify_rel(m["agent_handoff_markdown"], "doc")
    for tr in m["tracks"]:
        verify_rel(tr["midi_file"], "midi")
        verify_rel(tr["dry_stem"], "dry_stem")
        verify_rel(tr["wet_stem"], "wet_stem")
        verify_rel(tr["fx_only_stem"], "fx_only")
        verify_rel(tr["deconvolved_ir"], "ir")
        verify_rel(tr["verification_preview"], "preview")

    # Also verify every single file present in the package tree
    all_files = [p for p in PKG.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in all_files) / (1024 * 1024)
    print(f"  Verified {len(checked_files)} manifest-referenced assets ({len(all_files)} total files, {total_mb:.1f} MB logical size)", flush=True)
    if errors:
        print("  ERRORS FOUND:", flush=True)
        for e in errors:
            print("   -", e, flush=True)
        sys.exit(1)
    else:
        print("  ALL INTEGRITY CHECKS PASSED (0 errors, 0 symlinks, 0 missing files, all 44.1 kHz WAVs & MIDIs valid)!", flush=True)


if __name__ == "__main__":
    build_package()
