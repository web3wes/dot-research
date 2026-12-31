#!/usr/bin/env python3
"""Read-only 5-song CPU audit of Fix A (`extract_common_mode_pitch_bends`) coherence & staccato gating."""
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
import audio_midi_pro as amp


def _find_mid(hoff: Path, stem: str) -> Path | None:
    man_p = hoff / "manifest.json"
    if man_p.is_file():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        for e in man.get("stems") or []:
            if str(e.get("name", "")) == stem and e.get("midi_track"):
                p = hoff / str(e["midi_track"])
                if p.is_file():
                    return p
    suf = stem.split("_", 1)[1] if "_" in stem else stem
    cands = sorted((hoff / "midi" / "tracks").glob(f"*_{suf}.mid"))
    return cands[0] if cands else None


def main() -> None:
    cases = [
        ("GIRL_10_warm_pad", SMP_ROOT / "handoff_the_internet_girl_macro4", "10_other_warm_pad", 0.0),
        ("GIRL_09_lead_hook", SMP_ROOT / "handoff_the_internet_girl_macro4", "09_other_lead_hook", 0.0),
        ("GIRL_11_chorus_poly", SMP_ROOT / "handoff_the_internet_girl_macro4", "11_other_chorus_polysynth", 0.0),
        ("GIRL_12_outro_a", SMP_ROOT / "handoff_the_internet_girl_macro4", "12_other_synth_outro_a", 0.0),
        ("GIRL_13_outro_b", SMP_ROOT / "handoff_the_internet_girl_macro4", "13_other_synth_outro_b", 0.0),
        ("ORD_TORO_06_piano", SMP_ROOT / "handoff_ordinary_toro_v6", "06_piano_acoustic_keys", 0.0),
        ("ORD_TORO_08_pad", SMP_ROOT / "handoff_ordinary_toro_v6", "08_other_synth_pad", 0.0),
        ("NOT_FAIR_06_guitar", SMP_ROOT / "handoff_not_fair_real_v6", "06_guitar_clean_electric", +41.6),
        ("NOT_FAIR_07_rhodes", SMP_ROOT / "handoff_not_fair_real_v6", "07_piano_rhodes_ep", +41.6),
        ("NOT_FAIR_08_pad", SMP_ROOT / "handoff_not_fair_real_v6", "08_other_synth_pad", +41.6),
        ("DANGELO_06_rhodes", SMP_ROOT / "handoff_d_angelo_lady_v6", "06_piano_rhodes_ep", 0.0),
        ("DANGELO_07_pluck", SMP_ROOT / "handoff_d_angelo_lady_v6", "07_other_synth_pluck_riff", 0.0),
        ("DANGELO_08_gtr_stac", SMP_ROOT / "handoff_d_angelo_lady_v6", "08_guitar_staccato_pluck", 0.0),
        ("DANGELO_09_gtr_chd", SMP_ROOT / "handoff_d_angelo_lady_v6", "09_guitar_sustained_chords", 0.0),
        ("STILL_07_guitar", SMP_ROOT / "handoff_toro_y_moi_still_sound_v6", "07_guitar_clean_electric", 0.0),
        ("STILL_08_rhodes", SMP_ROOT / "handoff_toro_y_moi_still_sound_v6", "08_piano_rhodes_ep", 0.0),
    ]
    print("=== FIX A 5-SONG AUDIT (current min_lag1_corr=0.45) ===", flush=True)
    for label, hoff, stem, tun_ct in cases:
        wav_p = hoff / "stems_wet" / f"{stem}.wav"
        mid_p = _find_mid(hoff, stem)
        if (not wav_p.is_file()) or (mid_p is None):
            continue
        x, sr = sf.read(str(wav_p), dtype="float32")
        if x.ndim == 1:
            x = np.column_stack([x, x])
        parsed = amp.parse_midi_notes(mid_p)
        ns = parsed[0] if isinstance(parsed, tuple) else parsed
        a4 = 440.0 * (2.0 ** (tun_ct / 1200.0))
        durs = [float(n["end"]) - float(n["start"]) for n in ns]
        med_d = float(np.median(durs)) if durs else 0.0  # REDUCTION_OK: axis=diagnostic_note_dur_print | risk=none_telemetry | preserved=raw_notes_unchanged
        pbs, st = amp.extract_common_mode_pitch_bends(ns, x, sr=int(sr), a4_ref_hz=a4)
        print(
            f"  {label:22s}: eng={str(st['engaged']):5s} n_pb={st.get('n_bends',0):4d} span={st.get('span_p90_p10_ct',0):5.1f}ct "
            f"r1={st.get('r_lag1',0):.3f} mad={st.get('med_poly_mad_ct',0):4.1f}ct poly={st.get('n_poly_consensus',0):4d} "
            f"mono={st.get('n_mono_consensus',0):4d} medDur={med_d:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
