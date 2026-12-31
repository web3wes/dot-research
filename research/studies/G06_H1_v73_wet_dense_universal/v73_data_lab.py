#!/usr/bin/env python3
"""Bug-Fixed `H1 v7.3` Wet-Dense Real-Corpus & DAW-Physics Data Lab (Zero `G06 dev` Reads).

Fixes all 4 primary-code bugs isolated in the Entry 119 post-mortem of `v7.2`:
1. Silent role-string fallthrough (`v7_data_lab.py:L418/421/502` passed `"slow_pad"` & `"comp"`,
   silently falling into monophonic `"lead"`): now calls true `"ultra_slow_pad"`, `"swell_pad"`,
   and `"chords"` with `dense_poly=True` + `bass_ref_notes` across ALL electronic & real-hybrid mixes.
2. Pre-existing sustained-note deletion (`v7_real_corpus_loader.py:L175` dropped `on_s < start_s`
   notes, labeling loudly ringing real audio as `y_fr = 0`): keeps `is_preexisting=True` spans so
   `y_fr[0:f_off, k] = 1.0` & `y_off` are properly supervised while onset boundary is masked.
3. `MAESTRO` sustain pedal (`CC 64 >= 64`) ignored + hard `w_fr_neg = 4.0` on ringing real acoustic
   decays: extends `MAESTRO` sounding offsets via `CC 64` (capped at same-pitch re-strike / `+4.5 s`)
   and tags `"is_real_acoustic": True, "corpus": ...` for gentle real-stem offset/tail weighting.
4. Mild bus FX + missing pure-fundamental octave-null drill (`oct_ctrl_3_fp_ev = 1`): wraps real
   human stems and synths inside heavy DAW reverb (`RT60` up to `2.4 s`, `wet_db` up to `-3.5 dB`),
   stereo chorus modulation, buried `ultra_slow_pad`, brass stabs, and explicit `oct_ctrl_null` drills.

Also builds the `D-E119-G1` unseen offline suites (`WetDense7Plus_01_12`, `BloomNull_01_04`,
`OctNull_01_06`) and non-averaging within-train-domain `VS73_01..50` checkpoint selection suite.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V7_DIR = _THIS_DIR.parent / "G06_H1_v7_real_stems_universal"
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
for _d in (str(_THIS_DIR), str(_V7_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np

import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_data_lab as v7d
import v7_real_corpus_loader as v7r
from stereo_frontend_v31 import MIDI_HI, MIDI_LO, SR_DEFAULT


def parse_maestro_midi_with_pedal(mid_p: Path, max_pedal_ext_s: float = 1.8) -> List[Dict[str, Any]]:
    """Parse `MAESTRO` MIDI with standard `CC 64 >= 64` sustain-pedal extension (capped at 1.8 s / re-strike)."""
    import pretty_midi

    pm_obj = pretty_midi.PrettyMIDI(str(mid_p))
    raw_notes: List[Tuple[float, float, int]] = []
    pedal_events: List[Tuple[float, int]] = []
    for inst in pm_obj.instruments:
        if inst.is_drum:
            continue
        for cc in inst.control_changes:
            if int(cc.number) == 64:
                pedal_events.append((float(cc.time), int(cc.value)))
        for n in inst.notes:
            p = int(n.pitch)
            on_s = float(n.start)
            off_s = float(n.end)
            if (off_s - on_s) >= 0.035 and MIDI_LO <= p <= MIDI_HI:
                raw_notes.append((on_s, off_s, p))

    pedal_events.sort(key=lambda x: x[0])
    # Build pedal-down intervals `[p_on, p_off]`
    pedal_spans: List[Tuple[float, float]] = []
    p_down_t: Optional[float] = None
    for t_cc, val in pedal_events:
        if val >= 64 and p_down_t is None:
            p_down_t = t_cc
        elif val < 64 and p_down_t is not None:
            if t_cc > p_down_t:
                pedal_spans.append((p_down_t, t_cc))
            p_down_t = None

    # Sort notes by pitch to cap pedal extension right before same-pitch re-attack
    by_pitch: Dict[int, List[Tuple[float, float]]] = {}
    for on_s, off_s, p in raw_notes:
        by_pitch.setdefault(p, []).append((on_s, off_s))

    notes: List[Dict[str, Any]] = []
    for p, segs in by_pitch.items():
        segs.sort(key=lambda x: x[0])
        for idx, (on_s, off_s) in enumerate(segs):
            ext_off = off_s
            if pedal_spans:
                for ps0, ps1 in pedal_spans:
                    if ps0 <= off_s <= ps1:
                        ext_off = max(ext_off, min(ps1, off_s + max_pedal_ext_s))
                        break
            if idx + 1 < len(segs):
                next_on = segs[idx + 1][0]
                ext_off = min(ext_off, max(off_s, next_on - 0.015))
            if (ext_off - on_s) >= 0.035:
                notes.append({
                    "pitch_midi": p,
                    "onset_s": on_s,
                    "offset_s": ext_off,
                    "track_id": 1,
                    "is_slow_swell": False,
                    "is_real_acoustic": True,
                    "corpus": "maestro",
                })
    notes.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return notes


def slice_notes_window_v73(
    notes: Sequence[Dict[str, Any]],
    start_s: float,
    dur_s: float,
    track_id_override: Optional[int] = None,
    corpus: str = "",
) -> List[Dict[str, Any]]:
    """Slice `[start_s, start_s + dur_s]` PRESERVING pre-existing sustained notes (`is_preexisting=True`)."""
    end_s = start_s + dur_s
    out: List[Dict[str, Any]] = []
    for ev in notes:
        on_s = float(ev["onset_s"])
        off_s = float(ev["offset_s"])
        if off_s <= start_s + 0.045 or on_s >= end_s - 0.04:
            continue
        is_pre = bool(on_s < start_s - 0.005)
        no = 0.0 if is_pre else max(0.0, on_s - start_s)
        nf = min(dur_s - 0.01, off_s - start_s)
        if (nf - no) < 0.040:
            continue
        out.append({
            "pitch_midi": int(ev["pitch_midi"]),
            "onset_s": round(no, 4),
            "offset_s": round(nf, 4),
            "track_id": int(track_id_override if track_id_override is not None else ev.get("track_id", 1)),
            "is_slow_swell": bool(ev.get("is_slow_swell", False)),
            "is_preexisting": is_pre,
            "is_real_acoustic": True,
            "corpus": str(corpus or ev.get("corpus", "")),
        })
    out.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return out


class RealCorpusCatalogV73(v7r.RealCorpusCatalog):
    """Bug-fixed real-corpus loader (`MAESTRO CC 64` pedal extension + `is_preexisting` framing)."""

    def get_notes(self, rec: Dict[str, Any]) -> List[Dict[str, Any]]:
        ap = str(rec["ann_path"])
        if ap in self._notes_cache:
            return self._notes_cache[ap]
        at = rec["ann_type"]
        if at == "midi" and rec.get("corpus") == "maestro":
            ns = parse_maestro_midi_with_pedal(Path(ap))
        else:
            ns = super().get_notes(rec)
            cp = str(rec.get("corpus", ""))
            for e in ns:
                e["is_real_acoustic"] = True
                e["corpus"] = cp
                # Align GuitarSet JAMS hexaphonic stabilization lag (-10 ms to measured acoustic pluck; D-E119-2c)
                if cp == "guitarset" and rec.get("split", "train") == "train":
                    new_on = max(0.0, float(e["onset_s"]) - 0.010)
                    if float(e["offset_s"]) - new_on >= 0.040:
                        e["onset_s"] = round(new_on, 4)
        self._notes_cache[ap] = ns
        return ns

    def sample_stem_clip(
        self,
        rec: Dict[str, Any],
        rng: np.random.Generator,
        dur_s: float = 6.0,
        sr: int = SR_DEFAULT,
        track_id: int = 1,
    ) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]]]]:
        all_notes = self.get_notes(rec)
        if len(all_notes) < 2 or rec["dur_s"] <= dur_s + 0.2:
            return None
        max_st = max(0.0, rec["dur_s"] - dur_s - 0.1)
        cp = str(rec.get("corpus", ""))
        for _ in range(8):
            st = float(rng.uniform(0.0, max_st))
            gt = slice_notes_window_v73(all_notes, st, dur_s, track_id_override=track_id, corpus=cp)
            n_fresh = sum(1 for e in gt if not e.get("is_preexisting", False))
            if n_fresh < 2:
                continue
            wav = v7r.read_audio_slice_mono_or_stereo(Path(rec["wav_path"]), st, dur_s, target_sr=sr)
            rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
            if rms < 2e-4:
                continue
            wav = wav / max(rms, 1e-6) * 0.12
            return wav, gt
        return None

    def sample_ensemble_clip(
        self,
        ens: Dict[str, Any],
        rng: np.random.Generator,
        dur_s: float = 6.0,
        sr: int = SR_DEFAULT,
    ) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]]:
        if ens["corpus"] != "urmp_ensemble":
            return super().sample_ensemble_clip(ens, rng, dur_s=dur_s, sr=sr)
        stems = list(ens["stems"])
        max_st = max(0.0, float(ens["dur_s"]) - dur_s - 0.2)
        if max_st <= 0.0:
            return None
        if len(stems) > 4:
            pick_idx = sorted(rng.choice(len(stems), size=4, replace=False).tolist())
            stems = [stems[i] for i in pick_idx]
        pans = np.linspace(-0.75, 0.75, len(stems)) + rng.uniform(-0.10, 0.10, size=len(stems))
        pans = np.clip(pans, -0.88, 0.88)
        rng.shuffle(pans)
        n_out = int(round(dur_s * sr))
        for _ in range(8):
            st = float(rng.uniform(0.0, max_st))
            mix = np.zeros((n_out, 2), dtype=np.float64)
            gt_all: List[Dict[str, Any]] = []
            active_trks = 0
            for tid_i, (srec, pan) in enumerate(zip(stems, pans), start=1):
                ns = slice_notes_window_v73(self.get_notes(srec), st, dur_s, track_id_override=tid_i, corpus="urmp")
                n_fresh = sum(1 for e in ns if not e.get("is_preexisting", False))
                if n_fresh < 1 and len(ns) < 1:
                    continue
                w = v7r.read_audio_slice_mono_or_stereo(Path(srec["wav_path"]), st, dur_s, target_sr=sr)
                rms = float(np.sqrt(np.mean(w * w) + 1e-12))
                if rms < 2e-4:
                    continue
                mono = 0.5 * (w[:, 0] + w[:, 1])
                mono = mono / max(rms, 1e-6) * float(rng.uniform(0.08, 0.14))
                ang = (float(pan) + 1.0) * (math.pi * 0.25)
                mix[:, 0] += mono * math.cos(ang)
                mix[:, 1] += mono * math.sin(ang)
                for e in ns:
                    e["pan"] = round(float(pan), 3)
                    gt_all.append(e)
                if n_fresh >= 1:
                    active_trks += 1
            n_tot_fresh = sum(1 for e in gt_all if not e.get("is_preexisting", False))
            if active_trks >= 2 and n_tot_fresh >= 4:
                gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
                return mix.astype(np.float32), gt_all, {"corpus": "urmp_ensemble", "item_id": ens["item_id"], "n_tracks": active_trks}
        return None


def _apply_stereo_chorus_v73(wav: np.ndarray, sr: int, rng: np.random.Generator, wet: float = 0.30) -> np.ndarray:
    """Smooth opposite-phase stereo LFO chorus (`6..18 ms`, `0.25..1.4 Hz`) matching commercial synth pads."""
    n = wav.shape[0]
    t = np.arange(n, dtype=np.float32) / float(sr)
    rate = float(rng.uniform(0.25, 1.40))
    depth_s = float(rng.uniform(0.0025, 0.0065))
    base_s = float(rng.uniform(0.008, 0.015))
    ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
    idx = np.arange(n, dtype=np.float32)
    out = wav.astype(np.float32).copy()
    for ch, sgn in ((0, 1.0), (1, -1.0)):
        d_samp = (base_s + sgn * depth_s * np.sin(2.0 * math.pi * rate * t + ph0)) * float(sr)
        src = np.clip(idx - d_samp, 0.0, float(n - 1))
        i0 = np.floor(src).astype(np.int32)
        i1 = np.minimum(i0 + 1, n - 1)
        frac = src - i0
        delayed = wav[i0, ch] * (1.0 - frac) + wav[i1, ch] * frac
        out[:, ch] = (1.0 - wet) * wav[:, ch] + wet * delayed
    return out


def _apply_daw_wet_bus_v73(
    mix: np.ndarray,
    bpm: float,
    sr: int,
    rng: np.random.Generator,
    heavy_wet: bool = False,
    allow_fx: bool = True,
) -> np.ndarray:
    """Full DAW production bus FX: stereo chorus + deep hall/plate diffuse reverb + tempo delay."""
    out = mix.astype(np.float32)
    if allow_fx and (heavy_wet or float(rng.random()) < 0.35):
        out = _apply_stereo_chorus_v73(out, sr, rng, wet=float(rng.uniform(0.22, 0.42)))
    if allow_fx and (heavy_wet or float(rng.random()) < 0.72):
        rt60 = float(rng.uniform(1.45, 2.35) if heavy_wet else rng.uniform(0.45, 1.90))
        wet_db = float(rng.uniform(-7.5, -3.5) if heavy_wet else rng.uniform(-14.0, -4.5))
        out = v5d.apply_diffuse_reverb_v5(out, rt60_s=rt60, wet_db=wet_db, sr=sr, rng=rng)
    if allow_fx and float(rng.random()) < 0.25:
        beat_s = 60.0 / float(bpm)
        d_s = beat_s * float(rng.choice([0.5, 0.75]))
        out = v6d._apply_tempo_delay(out, delay_s=d_s, feedback=0.35, wet_mix=float(rng.uniform(0.12, 0.26)), sr=sr, ping_pong=True)
    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    if rms > 1e-6:
        out = out * (float(rng.uniform(0.08, 0.20)) / rms)
    pk = float(np.max(np.abs(out))) + 1e-7
    if pk > 0.92:
        out = out * (0.92 / pk)
    return out.astype(np.float32)


def _generate_wet_dense_electronic_v73_mix(
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
    heavy_wet: bool = True,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """True polyphonic (`7+`-voice) wet-dense electronic mix using REAL `ultra_slow_pad`, `chords`, `brass`, `bass`."""
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(74.0, 134.0))
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    global_cents = float(rng.uniform(-28.0, 28.0))
    n_trks = int(rng.choice([3, 4], p=[0.35, 0.65]))
    tight_pan = float(rng.random()) < 0.35
    pans = (np.linspace(-0.24, 0.24, n_trks) + rng.uniform(-0.05, 0.05, size=n_trks)) if tight_pan else (np.linspace(-0.78, 0.78, n_trks) + rng.uniform(-0.08, 0.08, size=n_trks))
    pans = np.clip(pans, -0.88, 0.88)
    rng.shuffle(pans)

    roles = ["bass", "ultra_slow_pad", "chords", "lead"][:n_trks]
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    bass_notes: List[Dict[str, Any]] = []

    for ti, role in enumerate(roles):
        tid = ti + 1
        pan = float(pans[ti])
        if role == "bass":
            prof = str(rng.choice(["v7_sub_club_bass", "tr6_analog_res_lp_bass", "tr6_sub_octave_fat_bass"]))
            ns = v6d._generate_v6_track_notes("bass", root_pc, scale, dur_s, bpm, rng, dense_poly=True)
            bass_notes = ns
        elif role == "ultra_slow_pad":
            prof = str(rng.choice(["v7_supersaw_wide_pad", "v7_formant_choir_pad", "v7_shimmer_oct_pad", "tr6_ultra_slow_pad_lfo"]))
            ns = v6d._generate_v6_track_notes("ultra_slow_pad", root_pc, scale, dur_s, bpm, rng, dense_poly=True)
        elif role == "chords":
            prof = str(rng.choice(["tr6_brass_detuned_stab", "v7_fm_epiano_tine", "v7_drawbar_rotary_organ", "tr6_pwm_chorus_keys"]))
            ns = v6d._generate_v6_track_notes("chords", root_pc, scale, dur_s, bpm, rng, dense_poly=True, bass_ref_notes=bass_notes)
        else:
            prof = str(rng.choice(["v7_fm_high_bell", "v7_acid_res_sweep_lead", "tr6_overdrive_lead_synth", "tr6_acid_pluck_bp"]))
            ns = v6d._generate_v6_track_notes("lead", root_pc, scale, dur_s, bpm, rng, dense_poly=True)
        for e in ns:
            e["track_id"] = tid
            e["pan"] = pan
        if not ns:
            continue
        stem, gt_t = v7d._render_synth_stem(prof, ns, dur_s, sr, rng, global_cents=global_cents)
        gdb = float(rng.uniform(-11.0, -4.5) if role == "ultra_slow_pad" else rng.uniform(-3.5, 2.0))
        mix += v7d._pan_mix_stem(stem, pan, gdb)
        gt_all.extend(gt_t)

    mix = _apply_daw_wet_bus_v73(mix, bpm, sr, rng, heavy_wet=heavy_wet, allow_fx=True)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "wet_dense_electronic_v73", "n_tracks": n_trks, "rest_windows_s": []}


def _generate_hybrid_real_wet_daw_mix(
    bank: Any,
    real_cat: RealCorpusCatalogV73,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]]:
    """Wrap 1-2 REAL human stems (with `CC 64` & `is_preexisting` fixed) inside true wet/dense `3-4`-track DAW mixes."""
    if not real_cat.train_stems:
        return None
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(76.0, 128.0))
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    n_real = int(rng.choice([1, 2], p=[0.45, 0.55]))
    n_syn = int(rng.choice([2, 3], p=[0.55, 0.45]))
    n_trks = min(4, n_real + n_syn)
    pans = np.linspace(-0.78, 0.78, n_trks) + rng.uniform(-0.08, 0.08, size=n_trks)
    pans = np.clip(pans, -0.88, 0.88)
    rng.shuffle(pans)

    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    used_families = set()
    tid = 0

    for _ in range(n_real):
        rec = real_cat.train_stems[int(rng.integers(0, len(real_cat.train_stems)))]
        for _try in range(4):
            if rec["family"] not in used_families:
                break
            rec = real_cat.train_stems[int(rng.integers(0, len(real_cat.train_stems)))]
        res = real_cat.sample_stem_clip(rec, rng, dur_s=dur_s, sr=sr, track_id=tid + 1)
        if res is None:
            continue
        w_s, gt_s = res
        pan = float(pans[tid])
        tid += 1
        used_families.add(rec["family"])
        mix += v7d._pan_mix_stem(w_s.astype(np.float32), pan, float(rng.uniform(-4.5, 2.0)))
        for e in gt_s:
            e["pan"] = round(pan, 3)
            gt_all.append(e)

    if tid == 0:
        return None

    syn_roles = ["ultra_slow_pad", "chords", "bass"][: max(1, n_trks - tid)]
    for role in syn_roles:
        t_now = tid + 1
        pan = float(pans[tid])
        tid += 1
        if role == "ultra_slow_pad":
            prof = str(rng.choice(["v7_supersaw_wide_pad", "v7_formant_choir_pad", "v7_shimmer_oct_pad", "tr6_ultra_slow_pad_lfo"]))
        elif role == "chords":
            prof = str(rng.choice(["tr6_brass_detuned_stab", "v7_fm_epiano_tine", "v7_drawbar_rotary_organ", "tr6_pwm_chorus_keys"]))
        else:
            prof = str(rng.choice(["v7_sub_club_bass", "tr6_sub_octave_fat_bass"]))
        ns = v6d._generate_v6_track_notes(role, root_pc, scale, dur_s, bpm, rng, dense_poly=True)
        for e in ns:
            e["track_id"] = t_now
            e["pan"] = pan
        if not ns:
            continue
        stem, gt_t = v7d._render_synth_stem(prof, ns, dur_s, sr, rng)
        gdb = float(rng.uniform(-10.5, -4.0) if role == "ultra_slow_pad" else rng.uniform(-4.5, 1.5))
        mix += v7d._pan_mix_stem(stem, pan, gdb)
        gt_all.extend(gt_t)

    if sum(1 for e in gt_all if not e.get("is_preexisting", False)) < 4:
        return None
    allow_fx = bool(rng.random() < 0.60)
    heavy = bool(allow_fx and rng.random() < 0.50)
    mix = _apply_daw_wet_bus_v73(mix, bpm, sr, rng, heavy_wet=heavy, allow_fx=allow_fx)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "hybrid_real_wet_daw", "n_tracks": tid, "rest_windows_s": []}


def _get_pure_fundamental_sf2_progs(bank: Any, sr: int = SR_DEFAULT, max_h2_db: float = 10.0) -> List[int]:
    """Filter SF2 programs by measured fundamental purity (excludes 16' sub-octave organs & missing-f0 bells)."""
    cache_key = f"_v73b_pure_fund_progs_{int(round(max_h2_db))}"
    cached = getattr(bank, cache_key, None)
    if cached is not None:
        return list(cached)
    good: List[int] = []
    for prog in sorted(bank.all_clean_progs):
        # Always exclude GM Bagpipe (109) drone in single-note octave-null drills
        if int(prog) == 109:
            continue
        ok = True
        for pm in (48, 60):
            rng = np.random.default_rng(123 + pm)
            w, _ = bank.render_track(prog, [(pm, 0.08, 0.85, 96)], dur_s=1.0, sr=sr, track_pan=0.0, gain_db=0.0, rng=rng)
            seg = 0.5 * (w[int(0.18 * sr) : int(0.75 * sr), 0] + w[int(0.18 * sr) : int(0.75 * sr), 1])
            if len(seg) < 64 or float(np.max(np.abs(seg))) < 1e-5:
                ok = False
                break
            sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            fr = np.fft.rfftfreq(len(seg), 1.0 / float(sr))
            f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))

            def _bdb(fc: float) -> float:
                m = (fr >= fc * 0.96) & (fr <= fc * 1.04)
                return float(20.0 * np.log10(float(np.max(sp[m])) + 1e-12)) if np.any(m) else -120.0

            e_f0 = _bdb(f0)
            if (_bdb(f0 * 0.5) - e_f0) > -18.0 or (_bdb(f0 * 2.0) - e_f0) > float(max_h2_db):
                ok = False
                break
        if ok:
            good.append(int(prog))
    if not good:
        good = [int(p) for p in bank.all_clean_progs]
    setattr(bank, cache_key, tuple(good))
    return good


def _get_bright_formant_sf2_progs(bank: Any, sr: int = SR_DEFAULT) -> List[int]:
    """Measured bright-overtone/formant train SF2 programs (`max(h2,h3,h4)-f0 >= +8 dB` on pure-f0 programs)."""
    cached = getattr(bank, "_v73d_bright_formant_progs", None)
    if cached is not None:
        return list(cached)
    pure = _get_pure_fundamental_sf2_progs(bank, sr=sr, max_h2_db=35.0)
    vocal_reed_fam = {7, 22, 45, 47, 52, 53, 54, 59, 70, 105, 106}
    bright: List[int] = []
    for prog in pure:
        if prog in vocal_reed_fam:
            bright.append(int(prog))
            continue
        max_up = -99.0
        for pm in (45, 50, 57):
            rng = np.random.default_rng(777 + pm)
            w, _ = bank.render_track(prog, [(pm, 0.08, 0.85, 96)], dur_s=1.0, sr=sr, track_pan=0.0, gain_db=0.0, rng=rng)
            seg = 0.5 * (w[int(0.18 * sr) : int(0.75 * sr), 0] + w[int(0.18 * sr) : int(0.75 * sr), 1])
            if len(seg) < 64:
                continue
            sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            fr = np.fft.rfftfreq(len(seg), 1.0 / float(sr))
            f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))

            def _bdb(fc: float) -> float:
                mk = (fr >= fc * 0.96) & (fr <= fc * 1.04)
                return float(20.0 * np.log10(float(np.max(sp[mk])) + 1e-12)) if np.any(mk) else -120.0

            ef0 = _bdb(f0)
            for hm in (2, 3, 4):
                max_up = max(max_up, _bdb(f0 * hm) - ef0)
        if max_up >= 8.0:
            bright.append(int(prog))
    if not bright:
        bright = list(pure)
    setattr(bank, "_v73d_bright_formant_progs", tuple(bright))
    return bright


def _synth_formant_bloom_v73d(notes: Sequence[Dict[str, Any]], dur_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Universal physical formant-bloom vocal/choir/reed single-note synth (`h2/h4` `+14..+22 dB > f0`, async bloom)."""
    n = int(round(dur_s * sr))
    out = np.zeros((n, 2), dtype=np.float32)
    dom_h = int(rng.choice([2, 4]))
    f0_drop_db = float(rng.uniform(14.0, 22.0))
    odd_drop_db = float(rng.uniform(6.0, 14.0))
    lag_s = float(rng.uniform(0.015, 0.085))
    det_ct = float(rng.uniform(15.0, 42.0)) * float(rng.choice([-1.0, 1.0]))
    for nt in notes:
        pm = int(nt["pitch_midi"])
        i0 = max(0, int(round(float(nt["onset_s"]) * sr)))
        i1 = min(n, int(round(float(nt["offset_s"]) * sr)))
        if i1 <= i0 + 16:
            continue
        tt = np.arange(i1 - i0, dtype=np.float64) / float(sr)
        att0 = float(rng.uniform(0.025, 0.12))
        rel = float(rng.uniform(0.045, 0.16))
        env_lo = np.minimum(1.0, tt / max(1e-3, att0)) * np.minimum(1.0, (tt[-1] - tt + 1e-4) / max(1e-3, rel))
        tt_hi = np.maximum(0.0, tt - lag_s)
        att_hi = float(rng.uniform(0.035, 0.14))
        env_hi = np.minimum(1.0, tt_hi / max(1e-3, att_hi)) * np.minimum(1.0, (tt[-1] - tt + 1e-4) / max(1e-3, rel))
        f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
        sig_l = np.zeros_like(tt)
        sig_r = np.zeros_like(tt)
        vib = 1.0 + float(rng.uniform(0.002, 0.006)) * np.sin(2.0 * np.pi * float(rng.uniform(4.5, 6.2)) * tt)
        pan_c = float(nt.get("pan", 0.0))
        for v_idx, v_ct in enumerate((-11.0, 0.0, +13.0)):
            fm = 2.0 ** (v_ct / 1200.0)
            pan_v = float(np.clip(0.5 + 0.35 * pan_c + 0.22 * (v_idx - 1), 0.08, 0.92))
            for h in range(1, 13):
                if h == 1:
                    h_db = -f0_drop_db
                elif h == dom_h:
                    h_db = 0.0
                elif h == dom_h * 2:
                    h_db = -float(rng.uniform(4.0, 10.0))
                elif h == dom_h * 3:
                    h_db = -float(rng.uniform(10.0, 18.0))
                elif (h % dom_h) != 0:
                    h_db = -odd_drop_db - 4.0 * abs(np.log2(float(h) / float(dom_h)))
                else:
                    h_db = -12.0
                amp = 10.0 ** (h_db / 20.0)
                is_hi = bool(h >= dom_h)
                h_det = (2.0 ** (det_ct / 1200.0)) if is_hi else 1.0
                freq = f0 * h * fm * h_det
                if freq >= 0.45 * sr:
                    break
                ph = 2.0 * np.pi * np.cumsum(freq * vib) / float(sr) + float(rng.uniform(0.0, 2.0 * np.pi))
                s = amp * np.sin(ph) * (env_hi if is_hi else env_lo)
                sig_l += s * (1.0 - pan_v)
                sig_r += s * pan_v
        out[i0:i1, 0] += sig_l.astype(np.float32)
        out[i0:i1, 1] += sig_r.astype(np.float32)
    pk = float(np.max(np.abs(out))) + 1e-7
    return (out * (0.65 / pk)).astype(np.float32)


def _apply_vocal_formant_tilt_v73c(wav: np.ndarray, f_center_hz: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Realistic acoustic vocal/horn/body formant tilt (attenuates f0 by ~12 dB while peaking 3*f0..5*f0 formant)."""
    from scipy.signal import butter, lfilter

    f_lo = max(180.0, min(0.32 * sr, float(f_center_hz) * 0.72))
    f_hi = max(f_lo + 140.0, min(0.42 * sr, float(f_center_hz) * 1.55))
    b_bp, a_bp = butter(2, [f_lo / (0.5 * sr), f_hi / (0.5 * sr)], btype="bandpass")
    dry_w = float(rng.uniform(0.08, 0.22))
    out = np.empty_like(wav, dtype=np.float32)
    for ch in (0, 1):
        x = wav[:, ch].astype(np.float64)
        out[:, ch] = (dry_w * x + lfilter(b_bp, a_bp, x)).astype(np.float32)
    pk = float(np.max(np.abs(out))) + 1e-7
    return (out * (0.65 / pk)).astype(np.float32)


def _generate_oct_ctrl_null_drill(
    bank: Any,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
    use_sf2_only: bool = False,
    force_synth_only: bool = False,
    synth_profiles: Optional[Sequence[str]] = None,
    max_h2_db: float = 10.0,
    allow_formant_tilt: bool = False,
    force_prog: Optional[int] = None,
    hard_formant_mode: bool = False,
    force_formant_bloom: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Pure-fundamental single/dyad notes with STRICTLY ZERO octave-doubled GT (`oct_ctrl_3_fp_ev -> 0`)."""
    rng = np.random.default_rng(seed)
    n_notes = int(rng.choice([3, 4, 5]))
    t_step = (dur_s - 0.9) / float(max(1, n_notes))
    pan = float(rng.uniform(-0.55, 0.55))
    notes: List[Dict[str, Any]] = []
    # Space notes cleanly with non-octave intervals (5ths / 3rds / 4ths, never +-12!)
    for i in range(n_notes):
        t0 = 0.25 + i * t_step + float(rng.uniform(-0.04, 0.04))
        nd = float(rng.uniform(0.45, min(1.10, t_step * 0.72)))
        pm = int(rng.integers(36, 68))
        notes.append({"pitch_midi": pm, "onset_s": t0, "offset_s": min(dur_s - 0.35, t0 + nd), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.65, 0.95))})
        if float(rng.random()) < 0.40:
            iv = int(rng.choice([4, 5, 7, 9]))
            notes.append({"pitch_midi": pm + iv, "onset_s": t0, "offset_s": min(dur_s - 0.35, t0 + nd), "track_id": 1, "pan": pan, "vel": float(rng.uniform(0.55, 0.85))})

    if force_formant_bloom:
        mix = _synth_formant_bloom_v73d(notes, dur_s, sr, rng)
        gt = [{"pitch_midi": int(nt["pitch_midi"]), "onset_s": float(nt["onset_s"]), "offset_s": float(nt["offset_s"]), "track_id": 1, "pan": pan} for nt in notes]
    elif hard_formant_mode:
        u_hf = float(rng.random())
        if u_hf < 0.42 and bank is not None:
            bprogs = _get_bright_formant_sf2_progs(bank, sr=sr)
            prog = int(bprogs[int(rng.integers(0, len(bprogs)))])
            sf2_notes = [
                (int(nt["pitch_midi"]), float(nt["onset_s"]), float(nt["offset_s"]), int(round(max(24, min(127, float(nt["vel"]) * 118.0)))))
                for nt in notes
            ]
            mix, gt_raw = bank.render_track(prog, sf2_notes, dur_s=dur_s, sr=sr, track_pan=pan, gain_db=0.0, rng=rng)
            gt = [
                {"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"]), "track_id": 1, "pan": float(e.get("pan", pan))}
                for e in gt_raw
            ]
        elif u_hf < 0.72:
            mix = _synth_formant_bloom_v73d(notes, dur_s, sr, rng)
            gt = [{"pitch_midi": int(nt["pitch_midi"]), "onset_s": float(nt["onset_s"]), "offset_s": float(nt["offset_s"]), "track_id": 1, "pan": pan} for nt in notes]
        else:
            use_sf2 = (bank is not None) and (float(rng.random()) < 0.55)
            if use_sf2:
                progs = _get_pure_fundamental_sf2_progs(bank, sr=sr, max_h2_db=max_h2_db)
                prog = int(progs[int(rng.integers(0, len(progs)))])
                sf2_notes = [
                    (int(nt["pitch_midi"]), float(nt["onset_s"]), float(nt["offset_s"]), int(round(max(24, min(127, float(nt["vel"]) * 118.0)))))
                    for nt in notes
                ]
                mix, gt_raw = bank.render_track(prog, sf2_notes, dur_s=dur_s, sr=sr, track_pan=pan, gain_db=0.0, rng=rng)
                gt = [
                    {"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"]), "track_id": 1, "pan": float(e.get("pan", pan))}
                    for e in gt_raw
                ]
            else:
                pool_p = [
                    "tr6_brass_detuned_stab", "v7_fm_epiano_tine", "v7_drawbar_rotary_organ",
                    "v7_acid_res_sweep_lead", "tr6_pwm_chorus_keys", "v7_formant_choir_pad", "tr6_unison_saw_swell",
                ]
                prof = str(pool_p[int(rng.integers(0, len(pool_p)))])
                stem, gt = v7d._render_synth_stem(prof, notes, dur_s, sr, rng)
                mix = v7d._pan_mix_stem(stem, pan, 0.0)
            if allow_formant_tilt and gt and float(rng.random()) < 0.40:
                med_pm = float(np.median([g["pitch_midi"] for g in gt]))
                f0_med = 440.0 * (2.0 ** ((med_pm - 69.0) / 12.0))
                h_mul = float(rng.choice([2.0, 3.0, 4.0]))
                mix = _apply_vocal_formant_tilt_v73c(mix, f0_med * h_mul, sr, rng)
    else:
        use_sf2 = (force_prog is not None) or ((not force_synth_only) and (bank is not None) and (use_sf2_only or float(rng.random()) < 0.55))
        if use_sf2:
            if force_prog is not None:
                prog = int(force_prog)
            else:
                progs = _get_pure_fundamental_sf2_progs(bank, sr=sr, max_h2_db=max_h2_db)
                prog = int(progs[int(rng.integers(0, len(progs)))])
            sf2_notes = [
                (int(nt["pitch_midi"]), float(nt["onset_s"]), float(nt["offset_s"]), int(round(max(24, min(127, float(nt["vel"]) * 118.0)))))
                for nt in notes
            ]
            mix, gt_raw = bank.render_track(prog, sf2_notes, dur_s=dur_s, sr=sr, track_pan=pan, gain_db=0.0, rng=rng)
            gt = [
                {"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"]), "track_id": 1, "pan": float(e.get("pan", pan))}
                for e in gt_raw
            ]
        else:
            pool_p = list(synth_profiles) if synth_profiles is not None else [
                "tr6_brass_detuned_stab", "v7_fm_epiano_tine", "v7_drawbar_rotary_organ",
                "v7_acid_res_sweep_lead", "tr6_pwm_chorus_keys", "v7_formant_choir_pad", "tr6_unison_saw_swell",
            ]
            prof = str(pool_p[int(rng.integers(0, len(pool_p)))])
            stem, gt = v7d._render_synth_stem(prof, notes, dur_s, sr, rng)
            mix = v7d._pan_mix_stem(stem, pan, 0.0)
        # Optional realistic acoustic vocal/body formant tilt peaking near 2*f0..4*f0 (strictly training/VS73, never alters unseen OctNull!)
        if allow_formant_tilt and gt and float(rng.random()) < 0.40:
            med_pm = float(np.median([g["pitch_midi"] for g in gt]))
            f0_med = 440.0 * (2.0 ** ((med_pm - 69.0) / 12.0))
            h_mul = float(rng.choice([2.0, 3.0, 4.0]))
            mix = _apply_vocal_formant_tilt_v73c(mix, f0_med * h_mul, sr, rng)
    mix = _apply_daw_wet_bus_v73(mix, 100.0, sr, rng, heavy_wet=False, allow_fx=(float(rng.random()) < 0.50))
    gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt, {"mode": "oct_ctrl_null", "rest_windows_s": []}


def generate_v73_mix(
    bank: Any,
    real_cat: RealCorpusCatalogV73,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Balanced `H1 v7.3d` wet-dense + crisp-4trk + real-universal + bright-formant oct-null generator."""
    rng = np.random.default_rng(seed)
    u = float(rng.random())
    has_ens = len(real_cat.train_ensembles) > 0
    has_stems = len(real_cat.train_stems) > 0

    # 48.5% full v6 universal physics + GeneralUser-GS (dry & wet balanced!)
    if u < 0.485:
        return v6d.generate_v6_mix(
            bank, v6d.TRAIN_V6_SYNTH_PROFILES, seed=seed + 37, dur_s=dur_s, sr=sr,
            dense_poly=(rng.random() < 0.60), force_slow_pad=(rng.random() < 0.30),
        )

    # 10% crisp v5-style dense 4-track hybrid (`GeneralUser-GS` + `TRAIN_SYNTH`, anchors `Dense4Trk` Off50/M50/ARI!)
    if u < 0.585:
        return v5d.generate_v5_mix(
            bank, v5d.TRAIN_SYNTH_PROFILES, seed=seed + 43, dur_s=dur_s, sr=sr,
            mode="hybrid", n_tracks_override=4, force_rest_tail=False, dense_poly=True,
        )

    # 8% real URMP ensembles (50% dry / 50% DAW wet bus + preexisting-note fix)
    if u < 0.665 and has_ens:
        ens = real_cat.train_ensembles[int(rng.integers(0, len(real_cat.train_ensembles)))]
        res = real_cat.sample_ensemble_clip(ens, rng, dur_s=dur_s, sr=sr)
        if res is not None:
            w, gt, m = res
            use_fx = bool(rng.random() < 0.50)
            w = _apply_daw_wet_bus_v73(w.astype(np.float32), 100.0, sr, rng, heavy_wet=(use_fx and rng.random() < 0.35), allow_fx=use_fx)
            m["rest_windows_s"] = []
            return w, gt, m

    # 10% real human stems (`GuitarSet` pluck-aligned + `URMP` + `MAESTRO CC64 1.8s`) inside 3-4-trk DAW mixes
    if u < 0.765 and has_stems:
        res_h = _generate_hybrid_real_wet_daw_mix(bank, real_cat, seed=seed + 7, dur_s=dur_s, sr=sr)
        if res_h is not None:
            return res_h

    # 12% extreme wet-dense `7+`-voice pure electronic (`ultra_slow_pad` + `chords`/`brass` + heavy reverb/chorus)
    if u < 0.885:
        return _generate_wet_dense_electronic_v73_mix(seed=seed + 13, dur_s=dur_s, sr=sr, heavy_wet=True)

    # 11.5% targeted Entry 117 + Entry 119 drills (`sustain_glue` 2.2%, `oct_high` 2.8%, `oct_ctrl_null` 5.0%, `bloom_null` 1.5%)
    sub_u = float(rng.random())
    if sub_u < 0.19:
        return v7d._generate_sustain_glue_drill(bank, seed=seed + 19, dur_s=dur_s, sr=sr)
    if sub_u < 0.435:
        return v7d._generate_octave_and_high_drill(seed=seed + 23, dur_s=dur_s, sr=sr)
    if sub_u < 0.87:
        return _generate_oct_ctrl_null_drill(bank, seed=seed + 27, dur_s=dur_s, sr=sr, max_h2_db=35.0, allow_formant_tilt=True, hard_formant_mode=True)
    return v7d._generate_bloom_null_drill(seed=seed + 29, dur_s=dur_s, sr=sr)


def build_v73_extra_unseen_suites(val_bank: Any, sr: int = SR_DEFAULT) -> Dict[str, List[Dict[str, Any]]]:
    """Unseen `D-E119-G1` offline stress suites (`WetDense7Plus_01..12`, `BloomNull_01..04`, pure-f0 `OctNull_01..06`)."""
    wet_dense: List[Dict[str, Any]] = []
    for i in range(12):
        mode = "electronic" if (i % 2 == 0) else "hybrid"
        w, gt, m = v6d.generate_v6_mix(
            val_bank, v6d.UNSEEN_VAL_V6_SYNTH_PROFILES, seed=98_100 + i * 17, dur_s=6.0, sr=sr,
            mode=mode, n_tracks_override=(3 if i < 4 else 4), force_rest_tail=False,
            force_rt60_s=float(1.65 + 0.05 * i), force_wet_db=float(-5.8 + 0.18 * i),
            dense_poly=True, force_slow_pad=True, force_univ_phys=True,
        )
        # Add unseen stereo chorus modulation on half of `WetDense7Plus`
        if i % 2 == 1:
            w = _apply_stereo_chorus_v73(w, sr, np.random.default_rng(98_500 + i), wet=0.30)
        wet_dense.append({"clip_id": f"WetDense7Plus_{i+1:02d}", "group": "wet_dense_7p", "wav": w, "gt": gt, "sr": sr, "meta": m})

    bloom_nulls: List[Dict[str, Any]] = []
    for i in range(4):
        w, gt, m = v7d._generate_bloom_null_drill(seed=98_700 + i * 29, dur_s=6.0, sr=sr)
        bloom_nulls.append({"clip_id": f"BloomNull_{i+1:02d}", "group": "bloom_null", "wav": w, "gt": gt, "sr": sr, "meta": m})

    # Strictly unseen pure-fundamental `OctNull_01..06`: 3 pure `TimGM6mb` + 3 unseen `val6` bright synths!
    unseen_oct_synths = [
        "val6_warm_poly_brass", "val6_sync_bright_lead", "val6_fm_glass_ratio2p0_det",
        "val6_resonant_pluck_comb", "val6_analog_sub_sweep",
    ]
    oct_nulls: List[Dict[str, Any]] = []
    for i in range(6):
        w, gt, m = _generate_oct_ctrl_null_drill(
            val_bank, seed=98_900 + i * 31, dur_s=6.0, sr=sr,
            use_sf2_only=(i < 3), force_synth_only=(i >= 3), synth_profiles=unseen_oct_synths,
        )
        oct_nulls.append({"clip_id": f"OctNull_{i+1:02d}", "group": "oct_null", "wav": w, "gt": gt, "sr": sr, "meta": m})

    return {"wet_dense_7p": wet_dense, "bloom_null": bloom_nulls, "oct_null": oct_nulls}


def build_vs73_selection_suite(train_bank: Any, real_cat: RealCorpusCatalogV73, sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """Non-averaging within-train-domain `VS73_01..56` selection suite (`0` `TimGM6mb`, `0` val-real, `0` `G06 dev`)."""
    items: List[Dict[str, Any]] = []
    cid = 1
    for i in range(10):
        w, gt, m = v6d.generate_v6_mix(train_bank, v6d.TRAIN_V6_SYNTH_PROFILES, seed=731_000 + i * 13, dur_s=6.0, sr=sr, dense_poly=(i >= 4), force_slow_pad=(i < 4))
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "v6_univ", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    # 6 within-train-domain crisp dense 4-track hybrids (gives selector direct visibility into Dense4Trk M50/Off50/ARI!)
    for i in range(6):
        w, gt, m = v5d.generate_v5_mix(
            train_bank, v5d.TRAIN_SYNTH_PROFILES, seed=731_500 + i * 17, dur_s=6.0, sr=sr,
            mode="hybrid", n_tracks_override=4, force_rest_tail=False, dense_poly=True,
        )
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "dense_4trk", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(6):
        w, gt, m = _generate_wet_dense_electronic_v73_mix(seed=732_000 + i * 19, dur_s=6.0, sr=sr, heavy_wet=True)
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "wet_dense_7p", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(8):
        rng_i = np.random.default_rng(733_000 + i * 17)
        if i < 4 and real_cat.train_ensembles:
            ens = real_cat.train_ensembles[(i * 11) % len(real_cat.train_ensembles)]
            res = real_cat.sample_ensemble_clip(ens, rng_i, dur_s=6.0, sr=sr)
            if res is not None:
                w, gt, m = res
                items.append({"clip_id": f"VS73_{cid:02d}", "group": "real_train", "wav": w.astype(np.float32), "gt": gt, "sr": sr, "meta": m})
                cid += 1
                continue
        res_h = _generate_hybrid_real_wet_daw_mix(train_bank, real_cat, seed=733_000 + i * 17, dur_s=6.0, sr=sr)
        if res_h is not None:
            w, gt, m = res_h
            items.append({"clip_id": f"VS73_{cid:02d}", "group": "real_train", "wav": w, "gt": gt, "sr": sr, "meta": m})
            cid += 1
    for i in range(4):
        w, gt, m = v7d._generate_sustain_glue_drill(train_bank, seed=734_000 + i * 23, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "sustain_glue", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(4):
        w, gt, m = v7d._generate_octave_and_high_drill(seed=735_000 + i * 29, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "oct_high", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(4):
        w, gt, m = _generate_oct_ctrl_null_drill(train_bank, seed=736_000 + i * 31, dur_s=6.0, sr=sr, use_sf2_only=(i < 2), force_synth_only=(i >= 2), max_h2_db=28.0, allow_formant_tilt=(i % 2 == 1))
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "oct_null", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    # 3 extra within-train-domain bright-harmonic (+12/+24) drills (`GeneralUser-GS` Harmonica 22, Voice Oohs 53, Shamisen 106) + 2 physical formant-bloom drills
    for j_p, f_prog in enumerate((22, 53, 106)):
        w, gt, m = _generate_oct_ctrl_null_drill(train_bank, seed=736_500 + j_p * 37, dur_s=6.0, sr=sr, use_sf2_only=True, force_prog=f_prog, allow_formant_tilt=False)
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "oct_null", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for j_f in range(2):
        w, gt, m = _generate_oct_ctrl_null_drill(train_bank, seed=736_800 + j_f * 41, dur_s=6.0, sr=sr, force_formant_bloom=True)
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "oct_null", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(2):
        w, gt, m = v7d._generate_bloom_null_drill(seed=737_000 + i * 37, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "bloom_null", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(6):
        rng_r = np.random.default_rng(738_000 + i * 41)
        rt60 = float(rng_r.uniform(1.3, 2.3))
        wdb = float([-10.0, -7.0, -5.0, -4.0, -8.0, -6.0][i])
        prof = v5d.TRAIN_SYNTH_PROFILES[i % len(v5d.TRAIN_SYNTH_PROFILES)]
        w, gt, m = v5d.generate_reverb_rest_control_clip(train_bank if i % 2 == 0 else None, None if i % 2 == 0 else prof, seed=738_000 + i * 41, rt60_s=rt60, wet_db=wdb, dur_s=6.0, sr=sr)
        m["rest_windows_s"] = [[1.85, 5.95]]
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "rest_ctrl", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    for i in range(4):
        rng_n = np.random.default_rng(739_000 + i * 43)
        w = v6d._synth_non_note_distractors(6.0, 95.0 + i * 10.0, sr, rng_n, rms_target=0.14)
        items.append({"clip_id": f"VS73_{cid:02d}", "group": "noise_ctrl", "wav": w, "gt": [], "sr": sr, "meta": {"rest_windows_s": [[0.0, 5.95]]}})
        cid += 1
    return items


def count_octave_null_fp(pred_events: Sequence[Dict[str, Any]], gt_events: Sequence[Dict[str, Any]]) -> int:
    """Count predicted notes that sit `+-12` or `+-24` from a concurrent GT note when that pitch is NOT in GT."""
    fp = 0
    for pe in pred_events:
        pp = int(pe["pitch_midi"])
        pon = float(pe["onset_s"])
        poff = float(pe["offset_s"])
        has_exact = any(
            int(g["pitch_midi"]) == pp and float(g["onset_s"]) <= poff + 0.08 and float(g["offset_s"]) >= pon - 0.08
            for g in gt_events
        )
        if has_exact:
            continue
        is_oct_ghost = any(
            abs(int(g["pitch_midi"]) - pp) in (12, 24) and float(g["onset_s"]) <= poff + 0.08 and float(g["offset_s"]) >= pon - 0.08
            for g in gt_events
        )
        if is_oct_ghost:
            fp += 1
    return fp


if __name__ == "__main__":
    rc = RealCorpusCatalogV73(include_musicnet_train=False)
    ms = [s for s in rc.train_stems if s["corpus"] == "maestro"]
    ns_m = rc.get_notes(ms[0]) if ms else []
    avg_dur = float(np.mean([n["offset_s"] - n["onset_s"] for n in ns_m])) if ns_m else 0.0
    w_el, gt_el, _ = _generate_wet_dense_electronic_v73_mix(seed=12345)
    # Check max simultaneous polyphony in wet_dense_electronic_v73
    t_grid = np.linspace(0.0, 6.0, 600)
    max_poly = max(sum(1 for g in gt_el if g["onset_s"] <= t <= g["offset_s"]) for t in t_grid)
    n_slow = sum(1 for g in gt_el if g.get("is_slow_swell", False))
    # Check is_preexisting preservation on real stem slice
    rng = np.random.default_rng(42)
    pre_cnt = 0
    for s in rc.train_stems[:25]:
        res = rc.sample_stem_clip(s, rng, dur_s=6.0)
        if res is not None:
            pre_cnt += sum(1 for e in res[1] if e.get("is_preexisting", False))
    print(f"[v73_data_lab] PASS | real_cat={rc.summary()} | maestro_cc64_avg_dur={avg_dur:.3f}s | wet_elec max_poly={max_poly} n_slow={n_slow} | preexisting_kept_in_25={pre_cnt}")
    assert max_poly >= 5 and n_slow >= 4 and pre_cnt >= 1, "v73_data_lab bug fix verification failed!"
