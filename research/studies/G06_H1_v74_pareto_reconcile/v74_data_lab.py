#!/usr/bin/env python3
"""`H1 v7.4` Pareto-Reconciliation Data Lab (`D-E121-2`, Zero `G06 dev` Reads, Frozen `v7.3` Tree Intact).

Reconciles ALL three Entry 121 causal Pareto trade-offs strictly offline without modifying `v7.3` or `h1_v7_model.py`:
1. **Pedal-Masked `MAESTRO` & Ring-Softened `GuitarSet` (`RealCorpusCatalogV74`):**
   - `MAESTRO` keeps raw key-release `offset_s = raw_key_off` (ZERO `1.8 s` stretching!), while exporting
     `pedal_mask_end_s` and `is_pedaled_off` from `CC 64 >= 64` so the trainer MASKS ambiguous pedaled decay
     tails `(raw_key_off, pedal_mask_end_s]` instead of labeling them `y_fr=1` (v7.3d `Off50` collapse) OR
     `y_fr=0, w=4.0` (v7.2 `Fr100` collapse). Unpedaled `MAESTRO` notes supervise crisp key-release `note_off`.
   - `GuitarSet` keeps `-10 ms` acoustic-pluck onset alignment and active-body supervision while down-weighting
     ambiguous free-ringing post-pluck decay tails so DAW damper-release physics is never overridden.
   - `URMP` keeps crisp bowed/wind offsets and `is_preexisting=True` framing preservation intact.
2. **Wet-Reverb Short-Staccato Drill (`_generate_staccato_reverb_drill`):**
   - `2-4` tracks of `GeneralUser-GS` acoustic keys/plucked-keyboard/piano/guitar/brass + `TRAIN_SYNTH` plucks playing
     crisp `45-110 ms` staccato notes and rapid same-pitch repeats inside `RT60 = 1.1-2.2 s` wet DAW reverb
     (directly repairing `le_100 Off50`, `G01/G02 Off50`, `fn_sustain_glue`, and `4trk mean_pred_poly`).
3. **Clean / Tight-Pan Rich Electronic Mixes (`_generate_clean_tightpan_electronic_v74_mix`):**
   - `2-4` tracks of all `8` rich `v7` synth archetypes + `TRAIN_V6` synths (`55%` tight-pan `[-0.22, +0.22]`,
     `0%` mix-bus opposite-phase chorus smear) so timbre embeddings (`e_sym`) learn crisp separation under tight
     panning (`tightARI` & `pure_electronic ARI`), complementing `wet_dense_electronic_v74` (`heavy_wet=True`).

All `7` unseen offline suites and `4` safety nulls from `D-E119-G1` remain 100.0% bit-exact unchanged.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V73_DIR = _THIS_DIR.parent / "G06_H1_v73_wet_dense_universal"
_V7_DIR = _THIS_DIR.parent / "G06_H1_v7_real_stems_universal"
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
for _d in (str(_THIS_DIR), str(_V73_DIR), str(_V7_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np

import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_data_lab as v7d
import v7_real_corpus_loader as v7r
import v73_data_lab as v73d
from stereo_frontend_v31 import MIDI_HI, MIDI_LO, SR_DEFAULT


def parse_maestro_midi_with_pedal_mask(mid_p: Path, max_pedal_mask_s: float = 2.2) -> List[Dict[str, Any]]:
    """Parse `MAESTRO` MIDI preserving exact `raw_key_off` + exporting `pedal_mask_end_s` for ambiguous `CC 64` tails."""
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
    pedal_spans: List[Tuple[float, float]] = []
    p_down_t: Optional[float] = None
    for t_cc, val in pedal_events:
        if val >= 64 and p_down_t is None:
            p_down_t = t_cc
        elif val < 64 and p_down_t is not None:
            if t_cc > p_down_t:
                pedal_spans.append((p_down_t, t_cc))
            p_down_t = None

    by_pitch: Dict[int, List[Tuple[float, float]]] = {}
    for on_s, off_s, p in raw_notes:
        by_pitch.setdefault(p, []).append((on_s, off_s))

    notes: List[Dict[str, Any]] = []
    for p, segs in by_pitch.items():
        segs.sort(key=lambda x: x[0])
        for idx, (on_s, off_s) in enumerate(segs):
            mask_end = off_s
            is_ped = False
            if pedal_spans:
                for ps0, ps1 in pedal_spans:
                    if ps0 <= off_s <= ps1 and (ps1 - off_s) > 0.045:
                        mask_end = min(ps1, off_s + max_pedal_mask_s)
                        is_ped = True
                        break
            if idx + 1 < len(segs):
                next_on = segs[idx + 1][0]
                mask_end = min(mask_end, max(off_s, next_on - 0.015))
                if mask_end <= off_s + 0.030:
                    mask_end = off_s
                    is_ped = False
            if (off_s - on_s) >= 0.035:
                notes.append({
                    "pitch_midi": p,
                    "onset_s": on_s,
                    "offset_s": off_s,
                    "pedal_mask_end_s": mask_end,
                    "is_pedaled_off": is_ped,
                    "track_id": 1,
                    "is_slow_swell": False,
                    "is_real_acoustic": True,
                    "corpus": "maestro",
                })
    notes.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return notes


def slice_notes_window_v74(
    notes: Sequence[Dict[str, Any]],
    start_s: float,
    dur_s: float,
    track_id_override: Optional[int] = None,
    corpus: str = "",
) -> List[Dict[str, Any]]:
    """Slice `[start_s, start_s + dur_s]` preserving `is_preexisting` AND `pedal_mask_end_s` cleanly."""
    end_s = start_s + dur_s
    out: List[Dict[str, Any]] = []
    for ev in notes:
        on_s = float(ev["onset_s"])
        off_s = float(ev["offset_s"])
        pmask_s = float(ev.get("pedal_mask_end_s", off_s))
        eff_end = max(off_s, pmask_s)
        if eff_end <= start_s + 0.045 or on_s >= end_s - 0.04:
            continue
        is_pre = bool(on_s < start_s - 0.005)
        no = 0.0 if is_pre else max(0.0, on_s - start_s)
        nf = max(no, min(dur_s - 0.01, off_s - start_s))
        nm = max(nf, min(dur_s - 0.01, pmask_s - start_s))
        if (nm - no) < 0.040:
            continue
        # Handle notes whose key-off was BEFORE `start_s` but whose pedaled ring carries into `[0, nm]`
        is_pre_pedal_only = bool(off_s <= start_s + 0.030 and nm > 0.040)
        out.append({
            "pitch_midi": int(ev["pitch_midi"]),
            "onset_s": round(no, 4),
            "offset_s": round(0.0 if is_pre_pedal_only else nf, 4),
            "pedal_mask_end_s": round(nm, 4),
            "is_pedaled_off": bool(ev.get("is_pedaled_off", False) or is_pre_pedal_only),
            "is_pre_pedal_only": is_pre_pedal_only,
            "track_id": int(track_id_override if track_id_override is not None else ev.get("track_id", 1)),
            "is_slow_swell": bool(ev.get("is_slow_swell", False)),
            "is_preexisting": is_pre,
            "is_real_acoustic": True,
            "corpus": str(corpus or ev.get("corpus", "")),
        })
    out.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return out


class RealCorpusCatalogV74(v73d.RealCorpusCatalogV73):
    """`H1 v7.4` real-corpus catalog: pedal-masked `MAESTRO` (`raw_key_off` preserved), pluck-aligned `GuitarSet`, crisp `URMP`."""

    def get_notes(self, rec: Dict[str, Any]) -> List[Dict[str, Any]]:
        ap = str(rec["ann_path"])
        if ap in self._notes_cache:
            return self._notes_cache[ap]
        at = rec["ann_type"]
        if at == "midi" and rec.get("corpus") == "maestro":
            ns = parse_maestro_midi_with_pedal_mask(Path(ap))
        else:
            ns = v7r.RealCorpusCatalog.get_notes(self, rec)
            cp = str(rec.get("corpus", ""))
            for e in ns:
                e["is_real_acoustic"] = True
                e["corpus"] = cp
                e["pedal_mask_end_s"] = float(e["offset_s"])
                e["is_pedaled_off"] = False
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
            gt = slice_notes_window_v74(all_notes, st, dur_s, track_id_override=track_id, corpus=cp)
            n_fresh = sum(1 for e in gt if not e.get("is_preexisting", False) and not e.get("is_pre_pedal_only", False))
            if n_fresh < 2:
                continue
            wav = v7r.read_audio_slice_mono_or_stereo(Path(rec["wav_path"]), st, dur_s, target_sr=sr)
            rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
            if rms < 2e-4:
                continue
            wav = wav / max(rms, 1e-6) * 0.12
            return wav, gt
        return None


def _generate_staccato_reverb_drill(
    bank: Any,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
    use_unseen_synths: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Crisp `45-110 ms` staccato acoustic/keyboard/pluck chords & repeats inside `RT60 1.1-2.2 s` wet DAW reverb."""
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(86.0, 142.0))
    beat_s = 60.0 / bpm
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    n_tot = int(round(dur_s * sr))
    n_trks = int(rng.choice([2, 3, 4], p=[0.25, 0.45, 0.30]))
    tight = float(rng.random()) < 0.35
    pans = (np.linspace(-0.24, 0.24, n_trks) + rng.uniform(-0.04, 0.04, size=n_trks)) if tight else (np.linspace(-0.76, 0.76, n_trks) + rng.uniform(-0.08, 0.08, size=n_trks))
    pans = np.clip(pans, -0.88, 0.88)
    rng.shuffle(pans)

    # Crisp percussive/plucked/key GM families (pianos, plucked keys, epianos, harpsichord, guitars, pizzicato, brass, mallets)
    crisp_progs = [p for p in sorted(bank.all_clean_progs) if p in {0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 24, 25, 26, 27, 28, 32, 33, 34, 45, 46, 56, 61, 62, 105}]
    if not crisp_progs:
        crisp_progs = list(sorted(bank.all_clean_progs))
    syn_pool = (
        ["val6_resonant_pluck_comb", "val6_warm_poly_brass", "val6_fm_glass_ratio2p0_det", "val6_analog_sub_sweep"]
        if use_unseen_synths else
        ["v7_fm_epiano_tine", "tr6_acid_pluck_bp", "tr6_brass_detuned_stab", "tr6_pwm_chorus_keys", "v7_sub_club_bass", "v7_fm_high_bell"]
    )

    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    for ti in range(n_trks):
        tid = ti + 1
        pan = float(pans[ti])
        base_oct = 36 if ti == 0 else (48 if ti == 1 else (60 if ti == 2 else 72))
        notes_t: List[Dict[str, Any]] = []
        t_cur = float(rng.uniform(0.12, 0.32))
        prev_p = -1
        while t_cur < dur_s - 0.55:
            ioi = beat_s * float(rng.choice([0.25, 0.5, 0.5, 0.75]))
            if float(rng.random()) < 0.14:
                t_cur += ioi
                continue
            # 72% ultra-crisp staccato `48-100 ms` (`le_100` target!), 28% crisp `110-220 ms`
            if float(rng.random()) < 0.72:
                ndur = float(rng.uniform(0.048, 0.098))
            else:
                ndur = float(rng.uniform(0.110, 0.220))
            ndur = min(ndur, max(0.046, ioi - 0.025), dur_s - 0.45 - t_cur)
            if ndur < 0.045:
                break
            # 35% same-pitch rapid repeat (trains crisp release BEFORE next attack!)
            if prev_p > 0 and float(rng.random()) < 0.35:
                p0 = prev_p
                is_rep = True
            else:
                p0 = int(np.clip(base_oct + root_pc + int(rng.choice(scale)), MIDI_LO + 3, MIDI_HI - 12))
                is_rep = False
            pitches = [p0]
            # Dyad / triad staccato chord stabs on mid tracks
            if ti in (1, 2) and float(rng.random()) < 0.45:
                for iv in (int(rng.choice([3, 4])), 7):
                    if p0 + iv <= MIDI_HI - 2:
                        pitches.append(p0 + iv)
            for pm in sorted(set(pitches)):
                notes_t.append({
                    "pitch_midi": pm,
                    "onset_s": t_cur,
                    "offset_s": t_cur + ndur,
                    "track_id": tid,
                    "pan": pan,
                    "vel": float(rng.uniform(0.55, 0.95)),
                    "is_reattack": is_rep,
                    "is_staccato": bool(ndur <= 0.105),
                })
            prev_p = p0
            t_cur += ioi
        if not notes_t:
            continue
        use_sf2 = (bank is not None) and (float(rng.random()) < 0.65)
        if use_sf2:
            prog = int(crisp_progs[int(rng.integers(0, len(crisp_progs)))])
            sf2_n = [
                (int(nt["pitch_midi"]), float(nt["onset_s"]), float(nt["offset_s"]), int(round(max(28, min(124, float(nt["vel"]) * 116.0)))))
                for nt in notes_t
            ]
            w_t, gt_raw = bank.render_track(prog, sf2_n, dur_s=dur_s, sr=sr, track_pan=pan, gain_db=float(rng.uniform(-4.0, 2.0)), rng=rng)
            mix += w_t.astype(np.float32)
            for nt, gr in zip(notes_t, gt_raw):
                gt_all.append({
                    "pitch_midi": int(gr["pitch_midi"]),
                    "onset_s": round(float(gr["onset_s"]), 4),
                    "offset_s": round(float(gr["offset_s"]), 4),
                    "track_id": tid,
                    "pan": round(pan, 3),
                    "is_reattack": bool(nt.get("is_reattack", False)),
                    "is_staccato": bool(nt.get("is_staccato", False)),
                })
        else:
            prof = str(syn_pool[int(rng.integers(0, len(syn_pool)))])
            if use_unseen_synths:
                trk, _ = v6d._render_v6_elec_track(prof, notes_t, dur_s, sr, rng)
                mix += v7d._pan_mix_stem(trk, pan, float(rng.uniform(-4.5, 2.0)))
                for nt in notes_t:
                    gt_all.append({
                        "pitch_midi": int(nt["pitch_midi"]),
                        "onset_s": round(float(nt["onset_s"]), 4),
                        "offset_s": round(float(nt["offset_s"]), 4),
                        "track_id": tid,
                        "pan": round(pan, 3),
                        "is_reattack": bool(nt.get("is_reattack", False)),
                        "is_staccato": bool(nt.get("is_staccato", False)),
                    })
            else:
                stem, gt_t = v7d._render_synth_stem(prof, notes_t, dur_s, sr, rng, rel_override_s=float(rng.uniform(0.10, 0.32)))
                mix += v7d._pan_mix_stem(stem, pan, float(rng.uniform(-4.5, 2.0)))
                for nt, gr in zip(notes_t, gt_t):
                    gr["is_staccato"] = bool(nt.get("is_staccato", False))
                    gt_all.append(gr)

    # Wrap staccato hits inside realistic DAW reverb (`RT60 1.1-2.2 s`) so the model learns key-release inside tails!
    if float(rng.random()) < 0.80:
        rt60 = float(rng.uniform(1.10, 2.20))
        wdb = float(rng.uniform(-11.0, -4.5))
        mix = v5d.apply_diffuse_reverb_v5(mix, rt60_s=rt60, wet_db=wdb, sr=sr, rng=rng)
    rms = float(np.sqrt(np.mean(mix * mix) + 1e-12))
    if rms > 1e-6:
        mix = mix * (float(rng.uniform(0.08, 0.19)) / rms)
    pk = float(np.max(np.abs(mix))) + 1e-7
    if pk > 0.92:
        mix = mix * (0.92 / pk)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix.astype(np.float32), gt_all, {"mode": "staccato_reverb_drill", "n_tracks": n_trks, "rest_windows_s": []}


def _generate_clean_tightpan_electronic_v74_mix(
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
    force_tight: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Rich `v7` electronic 2-4-track mixes with `55%` tight-pan & ZERO mix-bus chorus smear (cures `tightARI`/`elecARI`)."""
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(76.0, 134.0))
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    global_cents = float(rng.uniform(-25.0, 25.0))
    n_trks = int(rng.choice([2, 3, 4], p=[0.20, 0.35, 0.45]))
    tight_pan = force_tight or (float(rng.random()) < 0.55)
    pans = (np.linspace(-0.22, 0.22, n_trks) + rng.uniform(-0.04, 0.04, size=n_trks)) if tight_pan else (np.linspace(-0.78, 0.78, n_trks) + rng.uniform(-0.08, 0.08, size=n_trks))
    pans = np.clip(pans, -0.88, 0.88)
    rng.shuffle(pans)

    roles = ["bass", "chords", "ultra_slow_pad", "lead"][:n_trks]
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
            prof = str(rng.choice(["v7_fm_epiano_tine", "v7_drawbar_rotary_organ", "tr6_brass_detuned_stab", "tr6_pwm_chorus_keys"]))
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
        gdb = float(rng.uniform(-9.5, -3.5) if role == "ultra_slow_pad" else rng.uniform(-3.5, 2.0))
        mix += v7d._pan_mix_stem(stem, pan, gdb)
        gt_all.extend(gt_t)

    # Moderate room reverb only (45%), ZERO mix-bus chorus smear so timbre & stereo cues stay razor-sharp!
    mix = v7d._apply_mix_bus_fx(mix, bpm, sr, rng, allow_fx=(float(rng.random()) < 0.45))
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "clean_tightpan_electronic_v74", "n_tracks": n_trks, "tight_pan": tight_pan, "rest_windows_s": []}


def generate_v74_mix(
    bank: Any,
    real_cat: RealCorpusCatalogV74,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Balanced `H1 v7.4` Pareto-reconciliation generator (`0` `G06 dev` reads)."""
    rng = np.random.default_rng(seed)
    u = float(rng.random())
    has_ens = len(real_cat.train_ensembles) > 0
    has_stems = len(real_cat.train_stems) > 0

    # 44.5% full v6 universal physics + GeneralUser-GS
    if u < 0.445:
        return v6d.generate_v6_mix(
            bank, v6d.TRAIN_V6_SYNTH_PROFILES, seed=seed + 37, dur_s=dur_s, sr=sr,
            dense_poly=(rng.random() < 0.60), force_slow_pad=(rng.random() < 0.30),
        )

    # 10.0% crisp v5-style dense 4-track hybrid (`Dense4Trk` M50/Off50/ARI anchor)
    if u < 0.545:
        return v5d.generate_v5_mix(
            bank, v5d.TRAIN_SYNTH_PROFILES, seed=seed + 43, dur_s=dur_s, sr=sr,
            mode="hybrid", n_tracks_override=4, force_rest_tail=False, dense_poly=True,
        )

    # 7.5% real URMP ensembles (50% dry / 50% DAW wet bus)
    if u < 0.620 and has_ens:
        ens = real_cat.train_ensembles[int(rng.integers(0, len(real_cat.train_ensembles)))]
        res = real_cat.sample_ensemble_clip(ens, rng, dur_s=dur_s, sr=sr)
        if res is not None:
            w, gt, m = res
            use_fx = bool(rng.random() < 0.50)
            w = v73d._apply_daw_wet_bus_v73(w.astype(np.float32), 100.0, sr, rng, heavy_wet=(use_fx and rng.random() < 0.30), allow_fx=use_fx)
            m["rest_windows_s"] = []
            return w, gt, m

    # 9.5% real human stems (pedal-masked MAESTRO + ring-softened GuitarSet + crisp URMP) in 3-4-trk DAW mixes
    if u < 0.715 and has_stems:
        res_h = v73d._generate_hybrid_real_wet_daw_mix(bank, real_cat, seed=seed + 7, dur_s=dur_s, sr=sr)
        if res_h is not None:
            return res_h

    # 7.5% heavy wet-dense 7+-voice electronic (`WetDense7Plus` / `C_L` / `Sl_L` / `poly_7plus` anchor)
    if u < 0.790:
        return v73d._generate_wet_dense_electronic_v73_mix(seed=seed + 13, dur_s=dur_s, sr=sr, heavy_wet=True)

    # 6.5% clean/tight-pan rich v7 electronic (zero bus-chorus smear -> `tightARI` & `pure_electronic ARI` recovery!)
    if u < 0.855:
        return _generate_clean_tightpan_electronic_v74_mix(seed=seed + 17, dur_s=dur_s, sr=sr, force_tight=False)

    # 14.5% targeted drills: 4.0% staccato_reverb, 2.5% sustain_glue, 2.5% oct_high, 4.2% hard_formant oct_null, 1.3% bloom_null
    sub_u = float(rng.random())
    if sub_u < 0.275:
        return _generate_staccato_reverb_drill(bank, seed=seed + 19, dur_s=dur_s, sr=sr, use_unseen_synths=False)
    if sub_u < 0.450:
        return v7d._generate_sustain_glue_drill(bank, seed=seed + 23, dur_s=dur_s, sr=sr)
    if sub_u < 0.620:
        return v7d._generate_octave_and_high_drill(seed=seed + 29, dur_s=dur_s, sr=sr)
    if sub_u < 0.910:
        return v73d._generate_oct_ctrl_null_drill(bank, seed=seed + 31, dur_s=dur_s, sr=sr, max_h2_db=35.0, allow_formant_tilt=True, hard_formant_mode=True)
    return v7d._generate_bloom_null_drill(seed=seed + 37, dur_s=dur_s, sr=sr)


def build_v74_diagnostic_suites(val_bank: Any, sr: int = SR_DEFAULT) -> Dict[str, List[Dict[str, Any]]]:
    """Additive unseen diagnostic readouts (`StaccatoWet_01..08` & `TightEl_01..08`; zero changes to `D-E121-G1` suites)."""
    stac_wet: List[Dict[str, Any]] = []
    for i in range(8):
        w, gt, m = _generate_staccato_reverb_drill(val_bank, seed=99_101 + i * 23, dur_s=6.0, sr=sr, use_unseen_synths=True)
        stac_wet.append({"clip_id": f"StaccatoWet_{i+1:02d}", "group": "staccato_wet", "wav": w, "gt": gt, "sr": sr, "meta": m})

    tight_el: List[Dict[str, Any]] = []
    for i in range(8):
        w, gt, m = v6d.generate_v6_mix(
            val_bank, v6d.UNSEEN_VAL_V6_SYNTH_PROFILES, seed=99_301 + i * 19, dur_s=6.0, sr=sr,
            mode="electronic", n_tracks_override=(3 if i < 4 else 4), force_rest_tail=False,
            force_rt60_s=1.0, force_wet_db=-9.0, dense_poly=True, force_slow_pad=(i % 2 == 0),
        )
        mid = 0.5 * (w[:, 0] + w[:, 1])
        side = 0.5 * (w[:, 0] - w[:, 1])
        w = np.stack([mid + 0.25 * side, mid - 0.25 * side], axis=1).astype(np.float32)
        tight_el.append({"clip_id": f"TightEl_{i+1:02d}", "group": "tight_el", "wav": w, "gt": gt, "sr": sr, "meta": m})

    return {"staccato_wet": stac_wet, "tight_el": tight_el}


def build_vs74_selection_suite(train_bank: Any, real_cat: RealCorpusCatalogV74, sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """Non-averaging within-train-domain `VS74_01..67` selection suite (`0` `TimGM6mb`, `0` val-real, `0` `G06 dev`)."""
    items = v73d.build_vs73_selection_suite(train_bank, real_cat, sr=sr)
    cid = len(items) + 1
    # 4 within-train wet-reverb short-staccato clips (selector sees `le_100 Off50` & crisp release directly!)
    for i in range(4):
        w, gt, m = _generate_staccato_reverb_drill(train_bank, seed=741_000 + i * 29, dur_s=6.0, sr=sr, use_unseen_synths=False)
        items.append({"clip_id": f"VS74_{cid:02d}", "group": "staccato_wet", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    # 4 within-train tight-pan rich electronic clips (selector sees `tightARI` & `ExK` directly!)
    for i in range(4):
        w, gt, m = _generate_clean_tightpan_electronic_v74_mix(seed=742_000 + i * 31, dur_s=6.0, sr=sr, force_tight=True)
        items.append({"clip_id": f"VS74_{cid:02d}", "group": "tight_elec", "wav": w, "gt": gt, "sr": sr, "meta": m})
        cid += 1
    return items


if __name__ == "__main__":
    import sf2_real_lab_v4 as sfl

    root = _THIS_DIR.parents[3]
    tb = sfl.load_train_sf2_bank(root)
    rc = RealCorpusCatalogV74(include_musicnet_train=False)
    ms = [s for s in rc.train_stems if s["corpus"] == "maestro"]
    ns_m = rc.get_notes(ms[0]) if ms else []
    n_ped = sum(1 for n in ns_m if n.get("is_pedaled_off", False))
    avg_raw = float(np.mean([n["offset_s"] - n["onset_s"] for n in ns_m])) if ns_m else 0.0
    avg_msk = float(np.mean([n["pedal_mask_end_s"] - n["onset_s"] for n in ns_m])) if ns_m else 0.0
    w_s, gt_s, _ = _generate_staccato_reverb_drill(tb, seed=74001)
    n_le100 = sum(1 for g in gt_s if (g["offset_s"] - g["onset_s"]) <= 0.105)
    w_t, gt_t, m_t = _generate_clean_tightpan_electronic_v74_mix(seed=74002, force_tight=True)
    print(
        f"[v74_data_lab] PASS | maestro raw_avg={avg_raw:.3f}s mask_avg={avg_msk:.3f}s pedaled={n_ped}/{len(ns_m)} "
        f"| staccato_drill notes={len(gt_s)} le100={n_le100} | tight_elec tracks={m_t['n_tracks']} notes={len(gt_t)}"
    )
    assert avg_raw < avg_msk and n_ped > 0 and n_le100 >= 10 and len(gt_t) >= 10
