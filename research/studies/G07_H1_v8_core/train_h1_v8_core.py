#!/usr/bin/env python3
"""Offline GPU Trainer for `Stage 3.2A` (`H1 v8` Core Transcription & Separation Backbone).

Strictly compliant with Director Entry 127 (`D-E127-1..D-E127-7`) & `STAGE3_2A_RUN_CONFIG.json`:
1. Module-top hard training guard (`D-E127-3`): calls
   `offline_guard_v126.install_guard_v126(extra_forbidden_tokens=("timgm6mb", "musicnet", ".vst3", "vst3"))`
   strictly BEFORE any study imports AND inside DataLoader workers.
2. Hard pre-flight receipt assertion (`D-E127-6`): refuses to launch `Rung 1` step 1 unless
   `STAGE3_2A_RUN_CONFIG.json` and `rung0_preflight_receipt.json` (`all_unit_gates_pass == True`) exist.
3. Hard real-corpus disjointness assertion (`D-E127-3`): `RealCorpusCatalogV8(allow_eval_corpora=False)`
   asserts `train_real_ids.isdisjoint(real_human_eval_ids)` & `musicnet_in_train == 0`.
4. Pre/Post `verify_frozen_b4()` immutability assertion + disjoint within-train `GeneralUser-GS`
   `VS8` checkpoint selection (`D-E127-2`, ZERO peeking at `TimGM6mb` or `RealHuman_01_16`).
5. Per-drill loss logging every `50` steps (`[M-S32A-4]`).
6. Supports:
   - `--rung 1`: `H1_v8a_92key_data` (`92` keys `MIDI 17..108`, warm-started `100%` from frozen `B4`, `0` Step 3 heads).
   - `--rung 2` (`D-E127-4`): `H1_v8b_emb_offset` with `freeze_detection_backbone(freeze_anti=True)` guaranteeing
     exact `0.0` note/offset drift, optional `L<->R`-EVEN temporal `sym_conv1/2` (`--no-sym-conv` ablation for `D-S32A-P3`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
if str(_S31_DIR) not in sys.path:
    sys.path.insert(0, str(_S31_DIR))

import offline_guard_v126 as og126

_TRAIN_EXTRA_FORB = ("timgm6mb", "musicnet", ".vst3", "vst3")
og126.install_guard_v126(extra_forbidden_tokens=_TRAIN_EXTRA_FORB)

_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V73_DIR = _STUDIES / "G06_H1_v73_wet_dense_universal"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"
_V2_DIR = _STUDIES / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (_THIS_DIR, _V74_DIR, _V73_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V31_DIR, _V2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
import v6_data_lab as v6d
import v73_data_lab as v73d
import v8_data_lab as v8d
from h1_v8_model import (
    EMB_DECAY_TAU_FRAMES_V8,
    HOP_S,
    MIDI_LO_V8,
    N_KEYS_V8,
    SR_DEFAULT,
    StereoHarmNetV8Core,
    transcribe_v8_waveform,
)
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1


def _build_targets_v8(
    gt_notes: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    n_frames: int,
    hop_s: float = HOP_S,
) -> Dict[str, Any]:
    """`92`-key (`MIDI 17..108`) targets extending `v7.4` with all `7` Stage 3.2A drill supervisions."""
    y_on = np.zeros((n_frames, N_KEYS_V8), dtype=np.float32)
    y_off = np.zeros((n_frames, N_KEYS_V8), dtype=np.float32)
    y_fr = np.zeros((n_frames, N_KEYS_V8), dtype=np.float32)
    w_on_pos = np.full((n_frames, N_KEYS_V8), 22.0, dtype=np.float32)
    w_off_pos = np.full((n_frames, N_KEYS_V8), 22.0, dtype=np.float32)
    w_fr_pos = np.full((n_frames, N_KEYS_V8), 4.0, dtype=np.float32)
    w_on_neg = np.ones((n_frames, N_KEYS_V8), dtype=np.float32)
    w_off_neg = np.ones((n_frames, N_KEYS_V8), dtype=np.float32)
    w_fr_neg = np.ones((n_frames, N_KEYS_V8), dtype=np.float32)
    pedal_mask = np.zeros((n_frames, N_KEYS_V8), dtype=np.bool_)

    mode = str(meta.get("mode", ""))
    rest_windows_s = meta.get("rest_windows_s", [])
    t_grid = np.arange(n_frames, dtype=np.float32) * float(hop_s)
    note_rows: List[Tuple[int, int, int, int, float]] = []
    by_key: Dict[int, List[Tuple[int, int]]] = {}

    is_oct_null = (mode == "oct_ctrl_null")
    is_stac_drill = (mode == "staccato_reverb_drill")
    is_undamped_lpf = (mode == "v8_undamped_lpf")
    is_copan_oct = (mode == "v8_copan_oct_double")
    is_slap_drill = (mode == "v8_slapback_vs_restrike")

    parsed = []
    for ev in gt_notes:
        p_midi = int(ev["pitch_midi"])
        k = p_midi - MIDI_LO_V8
        if not (0 <= k < N_KEYS_V8):
            continue
        on_s = float(ev["onset_s"])
        off_s = float(ev["offset_s"])
        parsed.append((on_s, off_s, p_midi, k, ev))

    for i, (on_s, off_s, p_midi, k, ev) in enumerate(parsed):
        tid = int(ev.get("track_id", 1))
        pan = float(ev.get("pan", 0.0))
        is_pre = bool(ev.get("is_preexisting", False))
        is_pre_ped = bool(ev.get("is_pre_pedal_only", False))
        is_real = bool(ev.get("is_real_acoustic", False))
        corpus = str(ev.get("corpus", ""))
        is_ped_off = bool(ev.get("is_pedaled_off", False))
        pmask_s = float(ev.get("pedal_mask_end_s", off_s))
        is_slow = bool(ev.get("is_slow_swell", False))
        is_reattack = bool(ev.get("is_reattack", False))
        is_oct = bool(ev.get("is_octave_pair", False))
        is_stac = bool(ev.get("is_staccato", False) or (not is_pre and (off_s - on_s) <= 0.105))
        is_qb = bool(ev.get("is_quiet_bass", False))
        is_sub_a0 = bool(p_midi < 21 or ev.get("is_sub_a0", False))
        is_b5 = bool(ev.get("is_bass_plus_fifth", False))

        f_on = max(0, min(n_frames - 1, int(round(on_s / hop_s))))
        f_off = max(f_on + 1, min(n_frames, int(round(off_s / hop_s)))) if not is_pre_ped else 0
        f_pmask = max(f_off, min(n_frames, int(round(pmask_s / hop_s))))

        if is_pre_ped:
            if f_pmask > 0:
                pedal_mask[0:f_pmask, k] = True
            continue

        for j, (on2, off2, pm2, _, ev2) in enumerate(parsed):
            if i == j or ev2.get("is_pre_pedal_only", False):
                continue
            if (not is_pre) and pm2 == p_midi and 0.04 <= (on_s - on2) <= 0.85 and off2 >= on_s - 0.12:
                is_reattack = True
            if abs(pm2 - p_midi) == 12 and on2 <= on_s + 0.08 and off2 >= on_s + 0.04:
                is_oct = True

        y_fr[f_on:f_off, k] = 1.0

        is_gset = bool(is_real and corpus == "guitarset")
        is_maestro = bool(is_real and corpus == "maestro")

        if is_gset:
            f_body = min(f_off, f_on + 22)
            if f_off > f_body:
                w_fr_pos[f_body:f_off, k] = np.minimum(w_fr_pos[f_body:f_off, k], 1.2)
            tri_off = np.maximum(0.0, 1.0 - np.abs(t_grid - off_s) / 0.035)
            y_off[:, k] = np.maximum(y_off[:, k], tri_off)
            w_off_pos[max(0, f_off - 4) : min(n_frames, f_off + 5), k] = np.minimum(
                w_off_pos[max(0, f_off - 4) : min(n_frames, f_off + 5), k], 4.0
            )
        elif is_maestro and is_ped_off:
            if f_pmask > f_off:
                pedal_mask[f_off:f_pmask, k] = True
            w_off_neg[max(0, f_off - 3) : min(n_frames, f_pmask + 2), k] = 0.0
        else:
            tri_off = np.maximum(0.0, 1.0 - np.abs(t_grid - off_s) / 0.032)
            y_off[:, k] = np.maximum(y_off[:, k], tri_off)
            if is_undamped_lpf:
                off_boost = 30.0
            elif is_stac_drill or (is_stac and not is_real):
                off_boost = 26.0
            elif is_real:
                off_boost = 20.0
            else:
                off_boost = 22.0
            w_off_pos[max(0, f_off - 4) : min(n_frames, f_off + 5), k] = np.maximum(
                w_off_pos[max(0, f_off - 4) : min(n_frames, f_off + 5), k], off_boost
            )

        if is_pre:
            w_on_neg[0 : min(n_frames, 5), k] = 0.0
        else:
            on_w = 0.042 if is_slow else 0.025
            tri_on = np.maximum(0.0, 1.0 - np.abs(t_grid - on_s) / on_w)
            y_on[:, k] = np.maximum(y_on[:, k], tri_on)

            on_boost = 22.0
            fr_boost = 4.5 if str(meta.get("drill_group", "")) == "v74_core" else 4.0
            if is_slow:
                on_boost = max(on_boost, 30.0)
                fr_boost = max(fr_boost, 5.4)
            if is_reattack or (is_slap_drill and not meta.get("is_echo", True)):
                on_boost = max(on_boost, 32.0)
                fr_boost = max(fr_boost, 4.8)
            if is_oct or is_copan_oct:
                on_boost = max(on_boost, 30.0)
                fr_boost = max(fr_boost, 5.2)
            if is_qb or is_sub_a0:
                on_boost = max(on_boost, 38.0)
                fr_boost = max(fr_boost, 9.0)
            if is_b5:
                on_boost = max(on_boost, 32.0)
                fr_boost = max(fr_boost, 5.2)
            if p_midi < 52 or p_midi >= 84:
                on_boost = max(on_boost, 27.0)
                fr_boost = max(fr_boost, 4.8)
            if not is_gset and fr_boost > 4.0:
                w_fr_pos[f_on:f_off, k] = np.maximum(w_fr_pos[f_on:f_off, k], fr_boost)
                fr_boost = max(fr_boost, 4.6)
            if on_boost > 22.0:
                w_on_pos[max(0, f_on - 4) : min(n_frames, f_on + 5), k] = np.maximum(
                    w_on_pos[max(0, f_on - 4) : min(n_frames, f_on + 5), k], on_boost
                )
                if not is_gset:
                    w_fr_pos[f_on:f_off, k] = np.maximum(w_fr_pos[f_on:f_off, k], fr_boost)

        # Interior sustain retrigger guard (stronger on undamped-LPF hold_under_release & vibrato!)
        f_int0 = min(n_frames, f_on + 5)
        f_int1 = max(f_int0, f_off - 4)
        if f_int1 > f_int0:
            w_off_neg[f_int0:f_int1, k] = np.maximum(w_off_neg[f_int0:f_int1, k], 3.4 if is_undamped_lpf else 2.5)
            w_on_neg[f_int0:f_int1, k] = np.maximum(w_on_neg[f_int0:f_int1, k], 4.2 if is_undamped_lpf else 3.8)

        # Post-offset crisp damper tail guard (including smooth LPF release tails!)
        f_tail_start = f_pmask if (is_maestro and is_ped_off) else f_off
        f_t0 = min(n_frames, f_tail_start + 2)
        f_t1 = min(n_frames, f_tail_start + (60 if is_gset else 120))
        if f_t1 > f_t0:
            if is_undamped_lpf:
                w_tail_fr = 6.2
            elif is_stac_drill or (is_stac and not is_real):
                w_tail_fr = 5.2
            elif is_gset:
                w_tail_fr = 2.0
            elif is_real:
                w_tail_fr = 3.6 if (is_maestro and is_ped_off) else 4.0
            else:
                w_tail_fr = 4.2
            w_fr_neg[f_t0:f_t1, k] = np.maximum(w_fr_neg[f_t0:f_t1, k], w_tail_fr)

        f_on_t0 = min(n_frames, f_tail_start + 5)
        f_on_t1 = min(n_frames, f_tail_start + 90)
        if f_on_t1 > f_on_t0:
            w_off_neg[f_on_t0:f_on_t1, k] = np.maximum(w_off_neg[f_on_t0:f_on_t1, k], 1.5 if is_gset else 2.5)
            w_on_neg[f_on_t0:f_on_t1, k] = np.maximum(w_on_neg[f_on_t0:f_on_t1, k], 2.2 if is_gset else 3.0)

        note_rows.append((f_on, f_off, k, tid, pan))
        by_key.setdefault(k, []).append((f_on, f_off))

    for k, segs in by_key.items():
        segs.sort()
        for idx_s in range(len(segs) - 1):
            gap0 = segs[idx_s][1]
            gap1 = segs[idx_s + 1][0]
            if 1 <= (gap1 - gap0) <= 18:
                w_fr_neg[gap0:gap1, k] = np.maximum(w_fr_neg[gap0:gap1, k], 6.5 if (is_stac_drill or is_undamped_lpf) else 6.0)

    # Harmonic ghost suppression (protecting true octave-doubled drills where `y_on/y_fr > 0` gets reset below)
    upper_ghosts = (+12, +19, +24, +28, +31)
    u_on_w = 10.0 if is_oct_null else 4.0
    u_fr_w = 7.5 if is_oct_null else 3.0
    sub_on_w = 5.5 if is_oct_null else 2.8
    sub_fr_w = 4.2 if is_oct_null else 2.2
    for f_on, f_off, k, _, _ in note_rows:
        t0 = max(0, f_on - 2)
        t1 = min(n_frames, f_off + 4)
        for off_k in upper_ghosts:
            gk = k + off_k
            if 0 <= gk < N_KEYS_V8:
                w_on_neg[t0:t1, gk] = np.maximum(w_on_neg[t0:t1, gk], u_on_w)
                w_fr_neg[t0:t1, gk] = np.maximum(w_fr_neg[t0:t1, gk], u_fr_w)
        sub_k = k - 12
        if 0 <= sub_k < N_KEYS_V8:
            w_on_neg[t0:t1, sub_k] = np.maximum(w_on_neg[t0:t1, sub_k], sub_on_w)
            w_fr_neg[t0:t1, sub_k] = np.maximum(w_fr_neg[t0:t1, sub_k], sub_fr_w)
        for off_v in (-1, +1):
            vk = k + off_v
            if 0 <= vk < N_KEYS_V8:
                w_on_neg[t0:t1, vk] = np.maximum(w_on_neg[t0:t1, vk], 3.0)
                w_fr_neg[t0:t1, vk] = np.maximum(w_fr_neg[t0:t1, vk], 2.5)

    # Stage 3.2A explicit negative supervision for slapback echoes (`M5`), percussive hits (`M7_10`), & fifth IMD ghosts (`R0_05`)
    for ep, et_s in meta.get("neg_echo_events", []):
        ek = int(ep) - MIDI_LO_V8
        if 0 <= ek < N_KEYS_V8:
            fe = max(0, min(n_frames - 1, int(round(float(et_s) / hop_s))))
            f0 = max(0, fe - 4)
            f1 = min(n_frames, fe + 16)
            w_on_neg[f0:f1, ek] = np.maximum(w_on_neg[f0:f1, ek], 6.5)
            w_fr_neg[f0:f1, ek] = np.maximum(w_fr_neg[f0:f1, ek], 5.0)

    for pt_s in meta.get("perc_times", []):
        fp = max(0, min(n_frames - 1, int(round(float(pt_s) / hop_s))))
        f0 = max(0, fp - 3)
        f1 = min(n_frames, fp + 10)
        w_on_neg[f0:f1, :] = np.maximum(w_on_neg[f0:f1, :], 5.5)
        w_fr_neg[f0:f1, :] = np.maximum(w_fr_neg[f0:f1, :], 4.0)
        # Extra sub-A0 percussive immunity (`MIDI 17..24`, keys `0..7`)
        w_on_neg[f0:f1, :8] = np.maximum(w_on_neg[f0:f1, :8], 8.5)
        w_fr_neg[f0:f1, :8] = np.maximum(w_fr_neg[f0:f1, :8], 6.0)

    for gp, gon_s, goff_s in meta.get("imd_ghosts", []):
        gk = int(gp) - MIDI_LO_V8
        if 0 <= gk < N_KEYS_V8:
            f0 = max(0, min(n_frames - 1, int(round(float(gon_s) / hop_s)) - 2))
            f1 = max(f0 + 1, min(n_frames, int(round(float(goff_s) / hop_s)) + 4))
            w_on_neg[f0:f1, gk] = np.maximum(w_on_neg[f0:f1, gk], 8.0)
            w_fr_neg[f0:f1, gk] = np.maximum(w_fr_neg[f0:f1, gk], 6.0)

    for r0, r1 in rest_windows_s:
        f0 = max(0, min(n_frames, int(math.floor(float(r0) / hop_s))))
        f1 = max(f0, min(n_frames, int(math.ceil(float(r1) / hop_s))))
        if f1 > f0:
            w_fr_neg[f0:f1, :] = np.maximum(w_fr_neg[f0:f1, :], 5.2)
            w_on_neg[f0:f1, :] = np.maximum(w_on_neg[f0:f1, :], 5.2)

    mask_only_neg = pedal_mask & (y_fr < 0.5)
    w_fr_neg = np.where(mask_only_neg, 0.0, w_fr_neg)
    w_off_neg = np.where(mask_only_neg, 0.0, w_off_neg)

    w_on_neg = np.where(y_on > 0.05, 1.0, w_on_neg)
    w_off_neg = np.where(y_off > 0.05, 1.0, w_off_neg)
    w_fr_neg = np.where(y_fr > 0.5, 1.0, w_fr_neg)

    max_n = 180
    n_keep = min(len(note_rows), max_n)
    note_mat = np.zeros((max_n, 4), dtype=np.int32)
    note_pan = np.zeros((max_n,), dtype=np.float32)
    for idx in range(n_keep):
        fn, ff, ki, tid, pan = note_rows[idx]
        note_mat[idx] = (fn, ff, ki, tid)
        note_pan[idx] = pan

    return {
        "y_on": y_on, "y_off": y_off, "y_fr": y_fr,
        "w_on_pos": w_on_pos, "w_off_pos": w_off_pos, "w_fr_pos": w_fr_pos,
        "w_on_neg": w_on_neg, "w_off_neg": w_off_neg, "w_fr_neg": w_fr_neg,
        "note_mat": note_mat, "note_pan": note_pan, "n_notes": np.int32(n_keep),
    }


DRILL_GROUP_IDS = [
    "v74_core",
    "noise_ctrl",
    "rest_ctrl",
    "v8_undamped_lpf",
    "v8_quiet_sub_bass",
    "v8_copan_oct_double",
    "v8_slapback_vs_restrike",
    "v8_perc_bleed_null",
    "v8_fifth_imd_vs_bass",
    "v8_varispeed_5to6trk",
    "r2_single_2hand",
    "r2_linked_or_rolled",
    "r2_copan_distinct",
    "r2_copan_amfm",
    "r2_anchor_wide2",
    "r2_anchor_v74",
    "r2_anchor_5to6",
]
DRILL_GROUP_TO_IDX = {g: i for i, g in enumerate(DRILL_GROUP_IDS)}


class Stage32ADataset(IterableDataset):
    """Streaming train-only dataset (`GeneralUser-GS` + train `GuitarSet/URMP/MAESTRO` + train synths)."""

    def __init__(self, rung: int, base_seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT, r2_adj: bool = False) -> None:
        super().__init__()
        self.rung = int(rung)
        self.base_seed = int(base_seed)
        self.dur_s = float(dur_s)
        self.sr = int(sr)
        self.r2_adj = bool(r2_adj)
        self.n_frames = int(round(dur_s / HOP_S)) + 1

    def __iter__(self):
        og126.install_guard_v126(extra_forbidden_tokens=_TRAIN_EXTRA_FORB)
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        bank = sfl.load_train_sf2_bank(_ROOT_DIR)
        real_cat = v8d.RealCorpusCatalogV8(allow_eval_corpora=False)
        idx = wid
        while True:
            seed = self.base_seed + idx * 43 + 29
            idx += nw
            if self.rung == 1:
                if (idx % 24) == 0:
                    rng_n = np.random.default_rng(seed)
                    wav = v6d._synth_non_note_distractors(self.dur_s, float(rng_n.uniform(80.0, 138.0)), self.sr, rng_n, rms_target=0.14)
                    gt: List[Dict[str, Any]] = []
                    meta: Dict[str, Any] = {"mode": "noise_ctrl", "drill_group": "noise_ctrl", "rest_windows_s": [[0.0, round(self.dur_s - 0.05, 3)]]}
                elif (idx % 12) == 0:
                    rng_r = np.random.default_rng(seed)
                    rt60 = float(rng_r.uniform(1.1, 2.4))
                    wdb = float(rng_r.choice([-12.0, -8.0, -5.0, -3.5]))
                    if (idx % 36) == 0:
                        wav, gt, meta = v5d.generate_reverb_rest_control_clip(bank, None, seed=seed, rt60_s=rt60, wet_db=wdb, dur_s=self.dur_s, sr=self.sr)
                    else:
                        prof = v5d.TRAIN_SYNTH_PROFILES[int(rng_r.integers(0, len(v5d.TRAIN_SYNTH_PROFILES)))]
                        wav, gt, meta = v5d.generate_reverb_rest_control_clip(None, prof, seed=seed, rt60_s=rt60, wet_db=wdb, dur_s=self.dur_s, sr=self.sr)
                    meta["mode"] = "rest_ctrl"
                    meta["drill_group"] = "rest_ctrl"
                    meta["rest_windows_s"] = [[1.85, round(self.dur_s - 0.05, 3)]]
                else:
                    wav, gt, meta = v8d.generate_v8_rung1_mix(bank, real_cat, seed=seed, dur_s=self.dur_s, sr=self.sr)
            else:
                wav, gt, meta = v8d.generate_v8_rung2_mix(bank, real_cat, seed=seed, dur_s=self.dur_s, sr=self.sr, adj_mode=self.r2_adj)

            targs = _build_targets_v8(gt, meta, self.n_frames, hop_s=HOP_S)
            dg_idx = int(DRILL_GROUP_TO_IDX.get(str(meta.get("drill_group", "v74_core")), 0))
            yield (
                wav, targs["y_on"], targs["y_off"], targs["y_fr"],
                targs["w_on_pos"], targs["w_off_pos"], targs["w_fr_pos"],
                targs["w_on_neg"], targs["w_off_neg"], targs["w_fr_neg"],
                targs["note_mat"], targs["note_pan"], targs["n_notes"],
                np.int32(dg_idx),
            )


def _compute_loss_rung1(
    out: Dict[str, torch.Tensor],
    y_on: torch.Tensor, y_off: torch.Tensor, y_fr: torch.Tensor,
    w_on_pos: torch.Tensor, w_off_pos: torch.Tensor, w_fr_pos: torch.Tensor,
    w_on_neg: torch.Tensor, w_off_neg: torch.Tensor, w_fr_neg: torch.Tensor,
    note_mat: torch.Tensor, n_notes: torch.Tensor,
    dg_idx: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, List[float]]]:
    T = min(int(out["onset_logit"].shape[1]), int(y_on.shape[1]))
    yo = y_on[:, :T]; yof = y_off[:, :T]; yf = y_fr[:, :T]
    wop = w_on_pos[:, :T]; wofp = w_off_pos[:, :T]; wfp = w_fr_pos[:, :T]
    won = w_on_neg[:, :T]; wof = w_off_neg[:, :T]; wfr = w_fr_neg[:, :T]

    def _det_per_sample(on_l: torch.Tensor, off_l: torch.Tensor, fr_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lo = (F.binary_cross_entropy_with_logits(on_l, yo, reduction="none") * torch.where(yo > 0.05, wop, won)).mean(dim=(1, 2))
        lof = (F.binary_cross_entropy_with_logits(off_l, yof, reduction="none") * torch.where(yof > 0.05, wofp, wof)).mean(dim=(1, 2))
        lf = (F.binary_cross_entropy_with_logits(fr_l, yf, reduction="none") * torch.where(yf > 0.5, wfp, wfr)).mean(dim=(1, 2))
        return lo, lof, lf

    l_on_b, l_off_b, l_fr_b = _det_per_sample(out["onset_logit"][:, :T], out["offset_logit"][:, :T], out["frame_logit"][:, :T])
    l_on1_b, l_off1_b, l_fr1_b = _det_per_sample(out["p1_onset_logit"][:, :T], out["p1_offset_logit"][:, :T], out["p1_frame_logit"][:, :T])

    l_on = l_on_b.mean()
    l_off = l_off_b.mean()
    l_fr = l_fr_b.mean()
    l_p1 = (2.0 * l_on1_b + 1.85 * l_off1_b + 1.0 * l_fr1_b).mean()

    emb = out["track_emb"][:, :T]
    p_fr_det = torch.sigmoid(out["frame_logit"][:, :T]).detach().clamp(min=0.05)
    tau_f = float(EMB_DECAY_TAU_FRAMES_V8)
    emb_losses: List[torch.Tensor] = []
    for b in range(emb.shape[0]):
        nn_b = int(n_notes[b].item())
        if nn_b < 2:
            continue
        nm = note_mat[b, :nn_b]
        tids = nm[:, 3]
        vecs, valid_tids = [], []
        for i in range(nn_b):
            f0 = max(0, min(T - 1, int(nm[i, 0].item())))
            f1 = max(f0 + 1, min(T, int(nm[i, 1].item())))
            ki = int(nm[i, 2].item())
            dt = torch.arange(f1 - f0, device=emb.device, dtype=emb.dtype)
            w_e = (p_fr_det[b, f0:f1, ki].to(emb.dtype) * torch.exp(-dt / tau_f)).unsqueeze(-1)
            v = (emb[b, f0:f1, ki, :] * w_e).sum(dim=0)
            vecs.append(F.normalize(v, p=2.0, dim=0, eps=1e-6))
            valid_tids.append(tids[i])
        if len(vecs) < 2:
            continue
        V = torch.stack(vecs, dim=0)
        tid_v = torch.stack(valid_tids, dim=0)
        sim = torch.matmul(V, V.t())
        same = (tid_v[:, None] == tid_v[None, :])
        eye = torch.eye(len(vecs), dtype=torch.bool, device=V.device)
        pos_m = same & (~eye)
        neg_m = ~same
        if pos_m.any() and neg_m.any():
            lb = F.relu(0.88 - sim[pos_m]).pow(2).mean() + F.relu(sim[neg_m] + 0.16).pow(2).mean()
            emb_losses.append(lb)
        elif pos_m.any():
            lb = 0.30 * F.relu(0.90 - sim[pos_m]).pow(2).mean()
            emb_losses.append(lb)

    l_emb = torch.stack(emb_losses).mean() if emb_losses else torch.zeros((), device=emb.device, dtype=emb.dtype)
    l_rec = F.smooth_l1_loss(out["s_hat_p1"][:, :T], out["log_s0_med"][:, :T], beta=0.05)
    tot = 2.0 * l_on + 1.85 * l_off + 1.0 * l_fr + 2.60 * l_emb + 0.40 * l_p1 + 0.15 * l_rec

    per_drill: Dict[str, List[float]] = {}
    det_b = (2.0 * l_on_b + 1.85 * l_off_b + 1.0 * l_fr_b).detach().cpu().tolist()
    for b, dv in enumerate(det_b):
        gname = DRILL_GROUP_IDS[int(dg_idx[b].item())]
        per_drill.setdefault(gname, []).append(float(dv))

    return tot, {
        "tot": float(tot.item()),
        "on": float(l_on.item()),
        "off": float(l_off.item()),
        "fr": float(l_fr.item()),
        "emb": float(l_emb.item()),
        "p1": float(l_p1.item()),
        "rec": float(l_rec.item()),
    }, per_drill


def _compute_loss_rung2(
    out: Dict[str, torch.Tensor],
    note_mat: torch.Tensor,
    n_notes: torch.Tensor,
    dg_idx: torch.Tensor,
    n_emb_sym: int = 16,
    r2_adj: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, List[float]]]:
    """Frozen-detection `Rung 2` (`D-E127-4`) contrastive loss on `track_emb` + `e_sym` subspace."""
    emb = out["track_emb"]
    T = int(emb.shape[1])
    p_fr_det = torch.sigmoid(out["frame_logit"][:, :T]).detach().clamp(min=0.05)
    tau_f = float(EMB_DECAY_TAU_FRAMES_V8)

    losses_b: List[torch.Tensor] = []
    pos_vals: List[float] = []
    neg_vals: List[float] = []
    rsa_vals: List[float] = []
    per_drill: Dict[str, List[float]] = {}

    for b in range(emb.shape[0]):
        nn_b = int(n_notes[b].item())
        if nn_b < 2:
            continue
        gname = DRILL_GROUP_IDS[int(dg_idx[b].item())]
        nm = note_mat[b, :nn_b]
        tids = nm[:, 3]
        vecs_full, vecs_sym, valid_tids = [], [], []
        for i in range(nn_b):
            f0 = max(0, min(T - 1, int(nm[i, 0].item())))
            f1 = max(f0 + 1, min(T, int(nm[i, 1].item())))
            ki = int(nm[i, 2].item())
            dt = torch.arange(f1 - f0, device=emb.device, dtype=emb.dtype)
            w_e = (p_fr_det[b, f0:f1, ki].to(emb.dtype) * torch.exp(-dt / tau_f)).unsqueeze(-1)
            v_raw = (emb[b, f0:f1, ki, :] * w_e).sum(dim=0)
            vecs_full.append(F.normalize(v_raw, p=2.0, dim=0, eps=1e-6))
            vecs_sym.append(F.normalize(v_raw[:n_emb_sym], p=2.0, dim=0, eps=1e-6))
            valid_tids.append(tids[i])
        if len(vecs_full) < 2:
            continue
        Vf = torch.stack(vecs_full, dim=0)
        Vs = torch.stack(vecs_sym, dim=0)
        tid_v = torch.stack(valid_tids, dim=0)
        sim_f = torch.matmul(Vf, Vf.t())
        sim_s = torch.matmul(Vs, Vs.t())
        same = (tid_v[:, None] == tid_v[None, :])
        eye = torch.eye(len(vecs_full), dtype=torch.bool, device=Vf.device)
        pos_m = same & (~eye)
        neg_m = ~same

        if pos_m.any() and neg_m.any():
            # Multi-track clip (`copan_distinct`, `copan_amfm`, `anchor_wide2`, `anchor_v74`, `anchor_5to6`)
            is_copan = gname in ("r2_copan_distinct", "r2_copan_amfm")
            is_wide2 = (gname == "r2_anchor_wide2")
            lp_f = F.relu(0.88 - sim_f[pos_m]).pow(2).mean()
            neg_mgn_f = 0.24 if is_copan else (0.22 if (r2_adj and is_wide2) else 0.16)
            ln_f = F.relu(sim_f[neg_m] + neg_mgn_f).pow(2).mean()
            lp_s = F.relu(0.90 - sim_s[pos_m]).pow(2).mean()
            ln_s = F.relu(sim_s[neg_m] + (0.30 if is_copan else 0.15)).pow(2).mean()
            w_scale = 1.6 if is_copan else (1.4 if (r2_adj and is_wide2) else 1.0)
            # On wide same-family pairs, let e_anti drive separation without pushing e_sym unnecessarily
            sym_w = 0.20 if (r2_adj and is_wide2) else 0.55
            lb = w_scale * (lp_f + ln_f + sym_w * (lp_s + ln_s))
            pos_vals.append(float(sim_f[pos_m].mean().item()))
            neg_vals.append(float(sim_f[neg_m].mean().item()))
        elif pos_m.any():
            # Single-track 2-hand (`M9_05`) & linked-stack (`M3_05`) / rolled-chord (`M9_06`) positive cohesion!
            lp_f = F.relu((0.89 if r2_adj else 0.91) - sim_f[pos_m]).pow(2).mean()
            lp_s = F.relu(0.93 - sim_s[pos_m]).pow(2).mean()
            lb = (1.25 if r2_adj else 1.35) * (lp_f + 0.65 * lp_s)
            pos_vals.append(float(sim_f[pos_m].mean().item()))
        else:
            continue

        # Bounded Rung 2-adj: prevent ||u_sym|| / ||u_anti|| norm inflation from swamping frozen e_anti!
        if r2_adj:
            act_m = p_fr_det[b] > 0.35
            if act_m.any():
                e_act = emb[b][act_m]
                n_s = torch.linalg.vector_norm(e_act[:, :n_emb_sym], dim=-1)
                n_a = torch.linalg.vector_norm(e_act[:, n_emb_sym:], dim=-1)
                r_sa = n_s / (n_a + 1e-4)
                rsa_vals.append(float(r_sa.mean().detach().item()))
                is_wide_anc = gname in ("r2_anchor_wide2", "r2_anchor_v74", "r2_anchor_5to6")
                if is_wide_anc:
                    lb = lb + 0.22 * F.relu(r_sa - 0.84).pow(2).mean()
                else:
                    lb = lb + 0.12 * F.relu(r_sa - 1.15).pow(2).mean()

        losses_b.append(lb)
        per_drill.setdefault(gname, []).append(float(lb.detach().item()))

    tot = torch.stack(losses_b).mean() if losses_b else (emb.sum() * 0.0)
    out_stats = {
        "tot": float(tot.item()),
        "pos_cos": round(float(np.mean(pos_vals)), 4) if pos_vals else 0.0,
        "neg_cos": round(float(np.mean(neg_vals)), 4) if neg_vals else 0.0,
    }
    if rsa_vals:
        out_stats["r_sa"] = round(float(np.mean(rsa_vals)), 3)
    return tot, out_stats, per_drill


def evaluate_vs8_selector(
    model: StereoHarmNetV8Core,
    vs8_items: Sequence[Dict[str, Any]],
    device: torch.device,
    rung: int,
    r2_adj: bool = False,
) -> Dict[str, Any]:
    """Disjoint within-train (`GeneralUser-GS` ONLY!) checkpoint selector (`D-E127-2`, ZERO eval peeking)."""
    model.eval()
    by_grp_m50: Dict[str, List[float]] = {}
    by_grp_off: Dict[str, List[float]] = {}
    by_grp_ari: Dict[str, List[float]] = {}
    by_grp_exk: Dict[str, List[int]] = {}
    null_fp = 0

    for it in vs8_items:
        wav, gt_raw, sr = it["wav"], it["gt"], int(it["sr"])
        ev = transcribe_v8_waveform(model, wav, device=device, sr=sr, max_k=6)
        grp = str(it["group"])
        if not gt_raw:
            null_fp += len(ev)
            continue
        gt_fresh = [g for g in gt_raw if not g.get("is_preexisting", False) and not g.get("is_pre_pedal_only", False)]
        if not gt_fresh:
            continue
        f50, _, p50 = _greedy_match_f1(gt_fresh, ev, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt_fresh, ev, 0.050, True)
        by_grp_m50.setdefault(grp, []).append(f50)
        by_grp_off.setdefault(grp, []).append(foff)
        k_gt = len({int(g["track_id"]) for g in gt_fresh})
        k_hat = len({int(e["track_id"]) for e in ev}) if ev else 0
        by_grp_exk.setdefault(grp, []).append(1 if k_hat == k_gt else 0)
        if k_gt >= 2:
            a = _ari_from_pairs(gt_fresh, ev, p50)
            if a is not None:
                by_grp_ari.setdefault(grp, []).append(float(a))

    g_m50 = {g: round(float(np.mean(v)), 4) for g, v in by_grp_m50.items()}
    g_off = {g: round(float(np.mean(v)), 4) for g, v in by_grp_off.items()}
    g_ari = {g: round(float(np.mean(v)), 4) for g, v in by_grp_ari.items()}
    g_exk = {g: round(float(np.mean(v)), 4) for g, v in by_grp_exk.items()}

    if rung == 1:
        core_m = g_m50.get("v74_core", 0.0)
        core_o = g_off.get("v74_core", 0.0)
        drill_ms = [v for k, v in g_m50.items() if k not in ("v74_core",) and not k.startswith("r2_")]
        drill_os = [v for k, v in g_off.items() if k not in ("v74_core",) and not k.startswith("r2_")]
        ari_all = [v for v in g_ari.values()]
        score = (
            0.35 * core_m
            + 0.15 * core_o
            + 0.25 * (float(np.mean(drill_ms)) if drill_ms else 0.0)
            + 0.15 * (float(np.mean(drill_os)) if drill_os else 0.0)
            + 0.10 * (float(np.mean(ari_all)) if ari_all else 0.0)
            - 0.04 * float(null_fp)
        )
    else:
        # Rung 2: pure clustering quality on within-train R2 single/linked/copan/amfm + multi-track anchors!
        r2_exks = [v for k, v in g_exk.items() if k.startswith("r2_")]
        r2_aris = [v for k, v in g_ari.items() if k.startswith("r2_")]
        if r2_adj:
            anc_keys = ("v74_core", "fifth_imd", "varispeed_5to6", "quiet_sub", "undamped_lpf")
            anc_aris = [g_ari[k] for k in anc_keys if k in g_ari]
            anc_exks = [g_exk[k] for k in anc_keys if k in g_exk]
            score = (
                0.30 * (float(np.mean(r2_exks)) if r2_exks else 0.0)
                + 0.25 * (float(np.mean(r2_aris)) if r2_aris else 0.0)
                + 0.25 * (float(np.mean(anc_aris)) if anc_aris else 0.0)
                + 0.20 * (float(np.mean(anc_exks)) if anc_exks else 0.0)
            )
        else:
            core_ari = g_ari.get("v74_core", 0.0)
            core_exk = g_exk.get("v74_core", 0.0)
            score = (
                0.35 * (float(np.mean(r2_exks)) if r2_exks else 0.0)
                + 0.35 * (float(np.mean(r2_aris)) if r2_aris else 0.0)
                + 0.20 * core_ari
                + 0.10 * core_exk
            )

    return {
        "score": round(float(score), 5),
        "null_fp": int(null_fp),
        "g_m50": g_m50,
        "g_off": g_off,
        "g_ari": g_ari,
        "g_exk": g_exk,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", type=int, choices=(1, 2), required=True)
    ap.add_argument("--no-sym-conv", action="store_true", help="Rung 2 ablation: disable L<->R-EVEN sym_conv1/2 (`D-S32A-P3`).")
    ap.add_argument("--r2-adj", action="store_true", help="Bounded Rung 2-adj: balanced wide-pan anchors + e_sym/e_anti ratio guard.")
    ap.add_argument("--steps", type=int, default=0, help="Override config step count (0 = use STAGE3_2A_RUN_CONFIG.json).")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--lr-peak", type=float, default=0.0)
    ap.add_argument("--lr-min", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-in", type=str, default="")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    t0 = time.perf_counter()
    pre_shas = og126.verify_frozen_b4()

    # Enforce `D-E127-2` & `D-E127-6` pre-flight locks strictly before step 1!
    cfg_p = _THIS_DIR / "STAGE3_2A_RUN_CONFIG.json"
    r0_rec_p = _THIS_DIR / "rung0_preflight_receipt.json"
    assert cfg_p.exists(), f"D-E127-2 VIOLATION: missing {cfg_p}"
    assert r0_rec_p.exists(), f"D-E127-6 VIOLATION: missing {r0_rec_p} (must run Rung 0 pre-flight BEFORE Rung 1!)"
    cfg = json.loads(cfg_p.read_text("utf-8"))
    r0_rec = json.loads(r0_rec_p.read_text("utf-8"))
    assert r0_rec["v8_model_unit_tests"]["all_unit_gates_pass"], "D-E127-6 VIOLATION: V8 unit tests did not pass!"
    assert r0_rec["real_corpus_disjointness"]["train_disjoint_from_real_human_eval"], "D-E127-3 VIOLATION: corpus not disjoint!"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Stage 3.2A training requires CUDA GPU!"

    if args.rung == 1:
        rcfg = cfg["rung1_h1_v8a_92key_data"]
        opt_c = rcfg["optimization"]
        steps = int(args.steps) if args.steps > 0 else int(opt_c["steps"])
        eval_every = int(args.eval_every) if args.eval_every > 0 else int(rcfg["checkpoint_selection"]["eval_every_steps"])
        bs = int(opt_c["batch_size"])
        ga = int(opt_c["grad_accum"])
        dur_s = float(opt_c["dur_s"])
        lr_peak = float(args.lr_peak) if args.lr_peak > 0 else float(opt_c["lr_peak"])
        lr_min = float(args.lr_min) if args.lr_min > 0 else float(opt_c["lr_min"])
        warmup = int(args.warmup) if args.warmup > 0 else int(opt_c["warmup_steps"])
        wd = float(opt_c["weight_decay"])
        clip_n = float(opt_c["grad_clip_norm"])
        seed_base = int(args.seed) if args.seed > 0 else int(opt_c["seed"])
        use_sym_conv = False
        tag = args.tag or "h1_v8a_d256"
        best_p = _THIS_DIR / f"{tag}_best.pt"
        last_p = _THIS_DIR / f"{tag}_last.pt"
        log_p = _THIS_DIR / f"train_{tag}_log.json"

        model = StereoHarmNetV8Core(d_model=256, n_heads=8, use_sym_conv=False).to(dev)
        b4_ckpt = Path(args.ckpt_in) if args.ckpt_in else (_V74_DIR / "h1_v74_d256_best.pt")
        ck_in = torch.load(str(b4_ckpt), map_location=dev, weights_only=False)
        if int(ck_in["model_state"]["pitch_pos"].shape[2]) == N_KEYS_V8:
            ws_info = model.load_from_rung1(ck_in["model_state"])
        else:
            ws_info = model.load_from_frozen_b4(ck_in["model_state"])
        print(f"[RUNG 1] Warm-started from {b4_ckpt.name}: {ws_info}", flush=True)
    else:
        r2_key = "d_s32a_p3_no_symconv_ablation" if args.no_sym_conv else "primary_frozen_detection_arm"
        rcfg = cfg["rung2_h1_v8b_emb_offset"][r2_key]
        steps = int(args.steps) if args.steps > 0 else int(rcfg["steps"])
        eval_every = int(args.eval_every) if args.eval_every > 0 else int(rcfg.get("eval_every_steps", 200))
        bs = int(rcfg.get("batch_size", 2))
        ga = int(rcfg.get("grad_accum", 4))
        dur_s = float(rcfg.get("dur_s", 6.0))
        lr_peak = float(args.lr_peak) if args.lr_peak > 0 else float(rcfg["lr_peak"])
        lr_min = float(args.lr_min) if args.lr_min > 0 else float(rcfg["lr_min"])
        warmup = int(args.warmup) if args.warmup > 0 else int(rcfg["warmup_steps"])
        wd = float(rcfg.get("weight_decay", 1e-4))
        clip_n = float(rcfg.get("grad_clip_norm", 1.5))
        seed_base = int(args.seed) if args.seed > 0 else int(rcfg["seed"])
        use_sym_conv = not bool(args.no_sym_conv)
        tag = args.tag or ("h1_v8b_nosymconv" if args.no_sym_conv else "h1_v8b_d256")
        best_p = _THIS_DIR / f"{tag}_best.pt"
        last_p = _THIS_DIR / f"{tag}_last.pt"
        log_p = _THIS_DIR / f"train_{tag}_log.json"

        src_ckpt = Path(args.ckpt_in) if args.ckpt_in else (_THIS_DIR / "h1_v8a_d256_best.pt")
        assert src_ckpt.exists(), f"Rung 2 requires Rung 1 checkpoint: {src_ckpt}"
        ck1 = torch.load(str(src_ckpt), map_location=dev, weights_only=False)
        model = StereoHarmNetV8Core(d_model=256, n_heads=8, use_sym_conv=use_sym_conv).to(dev)
        missing, unexpected = model.load_state_dict(ck1["model_state"], strict=False)
        assert not unexpected, f"Unexpected keys loading Rung 1 -> Rung 2: {unexpected}"
        if not use_sym_conv:
            assert not missing, f"Missing keys loading Rung 1 -> Rung 2 (no_sym_conv): {missing}"
        model.freeze_detection_backbone(freeze_anti=True)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in model.parameters())
        print(
            f"[RUNG 2] Warm-started from {src_ckpt.name} | use_sym_conv={use_sym_conv} | "
            f"detection_frozen=True | trainable={n_train:,}/{n_tot:,}",
            flush=True,
        )

    # Verify real corpus disjointness & build disjoint within-train `VS8` selector (`GeneralUser-GS` ONLY!)
    train_bank = sfl.load_train_sf2_bank(_ROOT_DIR)
    rc_train = v8d.RealCorpusCatalogV8(allow_eval_corpora=False)
    disj_rec = rc_train.disjointness_receipt()
    assert disj_rec["train_disjoint_from_real_human_eval"] and disj_rec["musicnet_in_train"] == 0
    vs8_items = v8d.build_vs8_selection_suite(train_bank, rc_train, sr=SR_DEFAULT)
    print(f"[VS8] Built {len(vs8_items)} disjoint GeneralUser-GS selection clips | {json.dumps(disj_rec)}", flush=True)

    # Initial step-0 VS8 baseline
    vs8_0 = evaluate_vs8_selector(model, vs8_items, dev, rung=args.rung, r2_adj=bool(args.r2_adj))
    print(f"[STEP    0] VS8 score={vs8_0['score']:.5f} null_fp={vs8_0['null_fp']} g_m50={vs8_0['g_m50']} g_ari={vs8_0['g_ari']}", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr_peak, weight_decay=wd, betas=(0.9, 0.999))

    def _lr_for_step(st: int) -> float:
        if st <= warmup:
            return lr_peak * (float(st) / float(max(1, warmup)))
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    ds = Stage32ADataset(rung=args.rung, base_seed=seed_base, dur_s=dur_s, sr=SR_DEFAULT, r2_adj=bool(args.r2_adj))
    dl = DataLoader(ds, batch_size=bs, num_workers=int(args.num_workers), pin_memory=True)
    it_dl = iter(dl)

    best_score = -1e9
    best_step = 0
    log_rows: List[Dict[str, Any]] = []
    vs8_history: List[Dict[str, Any]] = [{"step": 0, **vs8_0}]
    drill_acc: Dict[str, List[float]] = {}
    loss_acc: Dict[str, List[float]] = {}

    def _save_ckpt(path: Path, st: int, vs8_s: float) -> None:
        payload = {
            "schema": f"h1_v8_core_rung{args.rung}_v1.0",
            "rung": int(args.rung),
            "tag": tag,
            "step": int(st),
            "vs8_score": float(vs8_s),
            "d_model": 256,
            "n_heads": 8,
            "n_emb_sym": 16,
            "n_emb_anti": 12,
            "use_sym_conv": bool(use_sym_conv),
            "detection_frozen": bool(model.detection_frozen),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        torch.save(payload, str(path))

    model.train()
    if args.rung == 2:
        # Keep frozen backbone modules in eval mode (exact deterministic zero drift!)
        model.freeze_detection_backbone(freeze_anti=True)

    for st in range(1, steps + 1):
        lr_cur = _lr_for_step(st)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)

        for _ in range(ga):
            batch = next(it_dl)
            wav_b = batch[0].to(dev, non_blocking=True)
            note_mat_b = batch[10].to(dev, non_blocking=True)
            n_notes_b = batch[12].to(dev, non_blocking=True)
            dg_b = batch[13].to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(wav_b)
                if args.rung == 1:
                    y_on_b = batch[1].to(dev, non_blocking=True)
                    y_off_b = batch[2].to(dev, non_blocking=True)
                    y_fr_b = batch[3].to(dev, non_blocking=True)
                    wop_b = batch[4].to(dev, non_blocking=True)
                    wofp_b = batch[5].to(dev, non_blocking=True)
                    wfp_b = batch[6].to(dev, non_blocking=True)
                    won_b = batch[7].to(dev, non_blocking=True)
                    wof_b = batch[8].to(dev, non_blocking=True)
                    wfr_b = batch[9].to(dev, non_blocking=True)
                    loss, stats, pd = _compute_loss_rung1(
                        out, y_on_b, y_off_b, y_fr_b,
                        wop_b, wofp_b, wfp_b, won_b, wof_b, wfr_b,
                        note_mat_b, n_notes_b, dg_b,
                    )
                else:
                    loss, stats, pd = _compute_loss_rung2(out, note_mat_b, n_notes_b, dg_b, n_emb_sym=model.n_emb_sym, r2_adj=bool(args.r2_adj))
                (loss / float(ga)).backward()

            for k, v in stats.items():
                loss_acc.setdefault(k, []).append(v)
            for gk, gv in pd.items():
                drill_acc.setdefault(gk, []).extend(gv)

        torch.nn.utils.clip_grad_norm_(trainable_params, clip_n)
        opt.step()

        if st % 50 == 0 or st == steps:
            l_mean = {k: round(float(np.mean(v)), 4) for k, v in loss_acc.items()}
            d_mean = {k: round(float(np.mean(v)), 4) for k, v in sorted(drill_acc.items())}
            el = round(time.perf_counter() - t0, 1)
            print(f"[STEP {st:4d}/{steps}] lr={lr_cur:.2e} t={el:6.1f}s loss={l_mean} drills={d_mean}", flush=True)
            log_rows.append({"step": st, "lr": lr_cur, "wall_s": el, "loss": l_mean, "per_drill": d_mean})
            loss_acc.clear()
            drill_acc.clear()

        if st % eval_every == 0 or st == steps:
            vs8_cur = evaluate_vs8_selector(model, vs8_items, dev, rung=args.rung, r2_adj=bool(args.r2_adj))
            vs8_history.append({"step": st, **vs8_cur})
            is_best = vs8_cur["score"] > best_score
            if is_best:
                best_score = vs8_cur["score"]
                best_step = st
                _save_ckpt(best_p, st, best_score)
            print(
                f"  >>> [VS8 step={st:4d}] score={vs8_cur['score']:.5f} (best={best_score:.5f} step={best_step}) "
                f"null_fp={vs8_cur['null_fp']} g_m50={vs8_cur['g_m50']} g_ari={vs8_cur['g_ari']} g_exk={vs8_cur['g_exk']}",
                flush=True,
            )
            model.train()
            if args.rung == 2:
                model.freeze_detection_backbone(freeze_anti=True)

    _save_ckpt(last_p, steps, vs8_history[-1]["score"])
    post_shas = og126.verify_frozen_b4()
    assert pre_shas == post_shas

    summary = {
        "schema": f"train_stage3_2a_rung{args.rung}_log_v1.0",
        "tag": tag,
        "rung": int(args.rung),
        "use_sym_conv": bool(use_sym_conv),
        "detection_frozen": bool(model.detection_frozen),
        "steps": int(steps),
        "best_step": int(best_step),
        "best_vs8_score": float(best_score),
        "best_ckpt_sha256": hashlib.sha256(best_p.read_bytes()).hexdigest() if best_p.exists() else None,
        "last_ckpt_sha256": hashlib.sha256(last_p.read_bytes()).hexdigest(),
        "real_corpus_disjointness": disj_rec,
        "frozen_b4_pre_eq_post": True,
        "wall_s": round(time.perf_counter() - t0, 2),
        "log_rows": log_rows,
        "vs8_history": vs8_history,
    }
    log_p.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    print(f"[DONE] {tag} best={best_step} ({best_score:.5f}) wall={summary['wall_s']}s log={log_p.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
