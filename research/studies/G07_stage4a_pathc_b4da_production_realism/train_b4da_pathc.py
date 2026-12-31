#!/usr/bin/env python3
"""Offline GPU Domain-Adaptation Trainer for `Stage 4A` (`B4-DA`, Path C Production Realism).

Strictly compliant with Director Entry 137 (`D-E137-1..D-E137-7`, `D-S4A-P1..P3`):
1. Module-top unmodified `offline_guard_v126(allow_subprocess=False)` blocking `TimGM6mb`, `MusicNet`,
   `VST3`, `ordinary_toro`, `not_fair_real`, `handoff_`, and all retired blinds/custody dirs (main + workers).
2. Warm-starts byte-frozen `StereoHarmNetV7Universal(d=256, h=8)` (`h1_v7_model.py 41ab21a3...`) from
   byte-frozen `h1_v74_d256_best.pt` (`eb40b75e...`) into strictly NEW versioned checkpoints
   (`b4_da_pathc_v1_best.pt` / `b4_da_pathc_v1_last.pt`) — leaving ALL `24/24` frozen pins untouched!
3. Trains on balanced Path C separator-agnostic physical production realism (`32%` clean replay, `58%`
   4-regime ProdReal [`dark_lpf_keys` + `C2-B2` `H2>H1`, `1/4` & `1/8` `sidechain_pumped_pad`,
   `150-800 ms` `breathy_low_snr_swell`, `K=2..5` `multi_inst_resonant_bleed` + `+-50 ct` varispeed],
   `6%` protected voicing counterexamples, `4%` precision/safety nulls) with:
   - Focal / asymmetric onset-frame calibration (anchored at `B4` `0.55/0.38` operating point)
   - Explicit `+-12 / +-19 st` harmonic-octave contrastive regularization (suppressing ghosts while
     protecting true doubled octaves)
   - Sidechain interior anti-retrigger supervision (preventing false duck-recovery re-onsets).
4. Checkpoint selection uses strictly within-train `VS4A` (`GeneralUser-GS` ONLY; ZERO `TimGM6mb`,
   ZERO commercial stems!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
STUDIES_DIR = THIS_DIR.parent
DOT_ROOT = THIS_DIR.parents[3]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import stage4a_pins_and_guard as s4g

GUARD_INFO = s4g.install_stage4a_guard(mode="train")

_S31_DIR = STUDIES_DIR / "G07_stage3_1_infra"
_V8_DIR = STUDIES_DIR / "G07_H1_v8_core"
_V74_DIR = STUDIES_DIR / "G06_H1_v74_pareto_reconcile"
_V73_DIR = STUDIES_DIR / "G06_H1_v73_wet_dense_universal"
_V7_DIR = STUDIES_DIR / "G06_H1_v7_real_stems_universal"
_V6_DIR = STUDIES_DIR / "G06_H1_v6_universal_leap"
_V5_DIR = STUDIES_DIR / "G06_H1_v5_offline_leap"
_V4_DIR = STUDIES_DIR / "G06_H1_v4_real_sf2"
_V31_DIR = STUDIES_DIR / "G06_H1_v31_clean_bridge"
_V2_DIR = STUDIES_DIR / "G06_H1_joint_scene"
for _d in (_S31_DIR, _V8_DIR, _V74_DIR, _V73_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V31_DIR, _V2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

import sf2_real_lab_v4 as sfl
import stage4a_pathc_data_lab as s4d
import v8_data_lab as v8d
from h1_v74_decoder import EMB_DECAY_TAU_FRAMES_V74, transcribe_waveform_v74
from h1_v7_model import StereoHarmNetV7Universal, _shift_pitch_tensor
from stereo_frontend_v31 import HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT
from train_h1_v31 import _frame_f1_100ms, _greedy_match_f1

B4_CKPT_PATH = _V74_DIR / "h1_v74_d256_best.pt"

DRILL_GROUP_LIST: Tuple[str, ...] = (
    "v74_clean_replay",
    "dark_lpf_keys",
    "sidechain_pumped_pad",
    "breathy_low_snr_swell",
    "multi_inst_resonant_bleed",
    "protected_voicings",
    "precision_null",
)
DRILL_GROUP_TO_ID: Dict[str, int] = {g: i for i, g in enumerate(DRILL_GROUP_LIST)}


def _build_targets_stage4a(
    gt_notes: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    n_frames: int,
    hop_s: float = HOP_S,
    precision_arm: bool = False,
) -> Dict[str, np.ndarray]:
    """Build `Stage 4A` (`88`-key `MIDI 21..108`) supervision targets with Path C anti-retrigger & voicing guards."""
    y_on = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_off = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_fr = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    w_on_pos = np.full((n_frames, N_KEYS), 22.0, dtype=np.float32)
    w_off_pos = np.full((n_frames, N_KEYS), 22.0, dtype=np.float32)
    w_fr_pos = np.full((n_frames, N_KEYS), 4.0, dtype=np.float32)
    w_on_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_off_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_fr_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)
    pedal_mask = np.zeros((n_frames, N_KEYS), dtype=np.bool_)

    mode = str(meta.get("mode", ""))
    rest_windows_s = meta.get("rest_windows_s", [])
    duck_times_s = meta.get("sidechain_duck_times", [])
    t_grid = np.arange(n_frames, dtype=np.float32) * float(hop_s)

    is_oct_null = (mode == "oct_ctrl_null")
    is_stac_drill = (mode == "staccato_reverb_drill")
    is_jazz_m2 = (mode == "prot_jazz_minor2nd")
    is_prot_oct = (mode == "prot_doubled_octaves")
    is_prot_grace = (mode == "prot_grace_notes")

    parsed = []
    for ev in gt_notes:
        p_midi = int(ev["pitch_midi"])
        k = p_midi - MIDI_LO
        if not (0 <= k < N_KEYS):
            continue
        parsed.append((float(ev["onset_s"]), float(ev["offset_s"]), p_midi, k, ev))

    note_rows: List[Tuple[int, int, int, int, float]] = []
    by_key: Dict[int, List[Tuple[int, int]]] = {}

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
        is_dark = bool(ev.get("is_dark_lpf", False) or mode == "dark_lpf_keys")
        is_c2b2 = bool(ev.get("is_c2b2_root", False) or (is_dark and 36 <= p_midi <= 47))
        is_sc = bool(ev.get("is_sidechain_pad", False) or mode == "sidechain_pumped_pad")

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
        elif is_ped_off:
            if f_pmask > f_off:
                pedal_mask[f_off:f_pmask, k] = True
            w_off_neg[max(0, f_off - 3) : min(n_frames, f_pmask + 2), k] = 0.0
        else:
            tri_off = np.maximum(0.0, 1.0 - np.abs(t_grid - off_s) / 0.032)
            y_off[:, k] = np.maximum(y_off[:, k], tri_off)
            off_boost = 28.0 if is_prot_grace else (26.0 if (is_stac_drill or (is_stac and not is_real)) else (20.0 if is_real else 22.0))
            w_off_pos[max(0, f_off - 4) : min(n_frames, f_off + 5), k] = np.maximum(
                w_off_pos[max(0, f_off - 4) : min(n_frames, f_off + 5), k], off_boost
            )

        if is_pre:
            w_on_neg[0 : min(n_frames, 5), k] = 0.0
        else:
            on_w = 0.045 if is_slow else (0.032 if is_dark else 0.025)
            tri_on = np.maximum(0.0, 1.0 - np.abs(t_grid - on_s) / on_w)
            y_on[:, k] = np.maximum(y_on[:, k], tri_on)

            on_boost = 22.0
            fr_boost = 4.0
            if precision_arm:
                if is_slow:
                    on_boost = max(on_boost, 30.0); fr_boost = max(fr_boost, 5.2)
                if is_dark:
                    on_boost = max(on_boost, 28.0); fr_boost = max(fr_boost, 5.0)
                if is_c2b2:
                    on_boost = max(on_boost, 29.0); fr_boost = max(fr_boost, 5.2)
                if is_sc:
                    on_boost = max(on_boost, 28.0); fr_boost = max(fr_boost, 5.2)
                if is_reattack:
                    on_boost = max(on_boost, 27.0); fr_boost = max(fr_boost, 4.5)
                if is_oct or is_prot_oct:
                    on_boost = max(on_boost, 28.0); fr_boost = max(fr_boost, 5.0)
                if is_prot_grace:
                    on_boost = max(on_boost, 27.0); fr_boost = max(fr_boost, 4.6)
                if p_midi < 52 or p_midi >= 78:
                    on_boost = max(on_boost, 27.0); fr_boost = max(fr_boost, 4.8)
            else:
                if is_slow:
                    on_boost = max(on_boost, 36.0); fr_boost = max(fr_boost, 6.0)
                if is_dark:
                    on_boost = max(on_boost, 38.0); fr_boost = max(fr_boost, 5.8)
                if is_c2b2:
                    on_boost = max(on_boost, 38.0); fr_boost = max(fr_boost, 6.0)
                if is_sc:
                    on_boost = max(on_boost, 38.0); fr_boost = max(fr_boost, 6.2)
                if is_reattack:
                    on_boost = max(on_boost, 32.0); fr_boost = max(fr_boost, 4.8)
                if is_oct or is_prot_oct:
                    on_boost = max(on_boost, 32.0); fr_boost = max(fr_boost, 5.4)
                if is_prot_grace:
                    on_boost = max(on_boost, 30.0); fr_boost = max(fr_boost, 5.0)
                if p_midi < 52 or p_midi >= 84:
                    on_boost = max(on_boost, 27.0); fr_boost = max(fr_boost, 4.6)

            if on_boost > 22.0:
                w_on_pos[max(0, f_on - 4) : min(n_frames, f_on + 5), k] = np.maximum(
                    w_on_pos[max(0, f_on - 4) : min(n_frames, f_on + 5), k], on_boost
                )
            if not is_gset and fr_boost > 4.0:
                w_fr_pos[f_on:f_off, k] = np.maximum(w_fr_pos[f_on:f_off, k], fr_boost)

        # Interior sustain anti-retrigger guard
        f_int0 = min(n_frames, f_on + 5)
        f_int1 = max(f_int0, f_off - 4)
        if f_int1 > f_int0:
            w_off_neg[f_int0:f_int1, k] = np.maximum(w_off_neg[f_int0:f_int1, k], 3.8 if is_sc else 2.5)
            w_on_neg[f_int0:f_int1, k] = np.maximum(w_on_neg[f_int0:f_int1, k], 5.0 if is_sc else 3.8)

        # Post-offset crisp tail guard
        f_tail_start = f_pmask if is_ped_off else f_off
        f_t0 = min(n_frames, f_tail_start + 2)
        f_t1 = min(n_frames, f_tail_start + (60 if is_gset else 120))
        if f_t1 > f_t0:
            w_tail_fr = 5.2 if (is_stac_drill or (is_stac and not is_real)) else (2.0 if is_gset else (3.6 if (is_maestro and is_ped_off) else 4.2))
            w_fr_neg[f_t0:f_t1, k] = np.maximum(w_fr_neg[f_t0:f_t1, k], w_tail_fr)

        f_on_t0 = min(n_frames, f_tail_start + 5)
        f_on_t1 = min(n_frames, f_tail_start + 90)
        if f_on_t1 > f_on_t0:
            w_off_neg[f_on_t0:f_on_t1, k] = np.maximum(w_off_neg[f_on_t0:f_on_t1, k], 1.5 if is_gset else 2.5)
            w_on_neg[f_on_t0:f_on_t1, k] = np.maximum(w_on_neg[f_on_t0:f_on_t1, k], 2.2 if is_gset else 3.0)

        note_rows.append((f_on, f_off, k, tid, pan))
        by_key.setdefault(k, []).append((f_on, f_off))

    # Explicit sidechain ducking anti-retrigger supervision (strictly on held interior beats >= 80 ms AFTER any true onset!)
    for dt_s in duck_times_s:
        fd = max(0, min(n_frames - 1, int(round(float(dt_s) / hop_s))))
        f0 = max(0, fd - 1)
        f1 = min(n_frames, fd + 16)
        if f1 > f0:
            # Never suppress a real beat-1 chord-change onset! Check +-8 frames around duck for any true onset on that key.
            near_true_on = np.zeros_like(y_on[f0:f1], dtype=np.bool_)
            for k_c in range(N_KEYS):
                if float(np.max(y_on[max(0, fd - 8) : min(n_frames, fd + 12), k_c])) > 0.05:
                    near_true_on[:, k_c] = True
            active_int = (y_fr[f0:f1] > 0.5) & (~near_true_on) & (y_off[f0:f1] <= 0.05)
            sc_neg_on = 7.5 if precision_arm else 6.0
            w_on_neg[f0:f1] = np.where(active_int, np.maximum(w_on_neg[f0:f1], sc_neg_on), w_on_neg[f0:f1])
            w_off_neg[f0:f1] = np.where(active_int, np.maximum(w_off_neg[f0:f1], 5.5), w_off_neg[f0:f1])
            w_fr_pos[f0:f1] = np.where(active_int, np.maximum(w_fr_pos[f0:f1], 6.4 if precision_arm else 6.8), w_fr_pos[f0:f1])
            # Also suppress low-pitch kick-bleed FPs right on the duck beat (where no real bass note starts)!
            w_on_neg[f0 : min(n_frames, fd + 6), :18] = np.where(
                y_on[f0 : min(n_frames, fd + 6), :18] <= 0.05,
                np.maximum(w_on_neg[f0 : min(n_frames, fd + 6), :18], 5.5),
                w_on_neg[f0 : min(n_frames, fd + 6), :18],
            )

    for k, segs in by_key.items():
        segs.sort()
        for idx_s in range(len(segs) - 1):
            gap0 = segs[idx_s][1]
            gap1 = segs[idx_s + 1][0]
            if 1 <= (gap1 - gap0) <= 18:
                w_fr_neg[gap0:gap1, k] = np.maximum(w_fr_neg[gap0:gap1, k], 6.2)

    # Harmonic ghost negative weights (protects true octave pairs because y_on/y_fr masks reset below!)
    upper_ghosts = (+12, +19, +24, +28, +31)
    u_on_w = 11.0 if is_oct_null else (6.2 if precision_arm else 5.2)
    u_fr_w = 8.5 if is_oct_null else (4.6 if precision_arm else 4.0)
    sub_on_w = 5.5 if is_oct_null else (3.8 if precision_arm else 3.4)
    sub_fr_w = 4.2 if is_oct_null else (3.0 if precision_arm else 2.6)
    adj_on_w = 1.6 if is_jazz_m2 else (3.6 if precision_arm else 3.0)
    adj_fr_w = 1.4 if is_jazz_m2 else (3.0 if precision_arm else 2.5)
    for f_on, f_off, k, _, _ in note_rows:
        t0 = max(0, f_on - 2)
        t1 = min(n_frames, f_off + 4)
        for off_k in upper_ghosts:
            gk = k + off_k
            if 0 <= gk < N_KEYS:
                w_on_neg[t0:t1, gk] = np.maximum(w_on_neg[t0:t1, gk], u_on_w)
                w_fr_neg[t0:t1, gk] = np.maximum(w_fr_neg[t0:t1, gk], u_fr_w)
        sub_k = k - 12
        if 0 <= sub_k < N_KEYS:
            w_on_neg[t0:t1, sub_k] = np.maximum(w_on_neg[t0:t1, sub_k], sub_on_w)
            w_fr_neg[t0:t1, sub_k] = np.maximum(w_fr_neg[t0:t1, sub_k], sub_fr_w)
        for off_v in (-1, +1):
            vk = k + off_v
            if 0 <= vk < N_KEYS:
                w_on_neg[t0:t1, vk] = np.maximum(w_on_neg[t0:t1, vk], adj_on_w)
                w_fr_neg[t0:t1, vk] = np.maximum(w_fr_neg[t0:t1, vk], adj_fr_w)

    for r0, r1 in rest_windows_s:
        f0 = max(0, min(n_frames, int(math.floor(float(r0) / hop_s))))
        f1 = max(f0, min(n_frames, int(math.ceil(float(r1) / hop_s))))
        if f1 > f0:
            w_fr_neg[f0:f1, :] = np.maximum(w_fr_neg[f0:f1, :], 5.5)
            w_on_neg[f0:f1, :] = np.maximum(w_on_neg[f0:f1, :], 5.5)

    mask_only_neg = pedal_mask & (y_fr < 0.5)
    w_fr_neg = np.where(mask_only_neg, 0.0, w_fr_neg)
    w_off_neg = np.where(mask_only_neg, 0.0, w_off_neg)

    w_on_neg = np.where(y_on > 0.05, 1.0, w_on_neg)
    w_off_neg = np.where(y_off > 0.05, 1.0, w_off_neg)
    w_fr_neg = np.where(y_fr > 0.5, 1.0, w_fr_neg)

    max_n = 180
    n_keep = min(len(note_rows), max_n)
    note_mat = np.zeros((max_n, 4), dtype=np.int32)
    for idx in range(n_keep):
        fn, ff, ki, tid, _ = note_rows[idx]
        note_mat[idx] = (fn, ff, ki, tid)

    dg_name = str(meta.get("drill_group", "v74_clean_replay"))
    dg_id = int(DRILL_GROUP_TO_ID.get(dg_name, 0))
    return {
        "y_on": y_on, "y_off": y_off, "y_fr": y_fr,
        "w_on_pos": w_on_pos, "w_off_pos": w_off_pos, "w_fr_pos": w_fr_pos,
        "w_on_neg": w_on_neg, "w_off_neg": w_off_neg, "w_fr_neg": w_fr_neg,
        "note_mat": note_mat, "n_notes": np.int32(n_keep), "dg_id": np.int32(dg_id),
    }


class Stage4APathCDataset(IterableDataset):
    """Streaming zero-leakage Path C training dataset (`GeneralUser-GS` + train real corpora + train synths)."""

    def __init__(self, base_seed: int = 41_400_000, dur_s: float = 6.0, sr: int = SR_DEFAULT, precision_arm: bool = False) -> None:
        super().__init__()
        self.base_seed = int(base_seed)
        self.dur_s = float(dur_s)
        self.sr = int(sr)
        self.n_frames = int(round(dur_s / HOP_S)) + 1
        self.precision_arm = bool(precision_arm)

    def __iter__(self):
        s4g.install_stage4a_guard(mode="train")
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        train_bank = sfl.load_train_sf2_bank(DOT_ROOT)
        real_cat = v8d.RealCorpusCatalogV8(allow_eval_corpora=False)
        idx = wid
        while True:
            seed = self.base_seed + idx * 43 + 19
            idx += nw
            wav, gt, meta = s4d.generate_stage4a_train_clip(train_bank, real_cat, seed=seed, dur_s=self.dur_s, sr=self.sr)
            targs = _build_targets_stage4a(gt, meta, self.n_frames, hop_s=HOP_S, precision_arm=self.precision_arm)
            yield (
                wav, targs["y_on"], targs["y_off"], targs["y_fr"],
                targs["w_on_pos"], targs["w_off_pos"], targs["w_fr_pos"],
                targs["w_on_neg"], targs["w_off_neg"], targs["w_fr_neg"],
                targs["note_mat"], targs["n_notes"], targs["dg_id"],
            )


def _compute_loss_stage4a(
    out: Dict[str, torch.Tensor],
    y_on: torch.Tensor, y_off: torch.Tensor, y_fr: torch.Tensor,
    w_on_pos: torch.Tensor, w_off_pos: torch.Tensor, w_fr_pos: torch.Tensor,
    w_on_neg: torch.Tensor, w_off_neg: torch.Tensor, w_fr_neg: torch.Tensor,
    note_mat: torch.Tensor, n_notes: torch.Tensor, dg_id: torch.Tensor,
    loss_cfg: Dict[str, Any],
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, List[float]]]:
    """Focal/asymmetric onset-frame calibration + explicit `+-12/+-19` harmonic-octave contrastive loss + emb anchor."""
    T = min(int(out["onset_logit"].shape[1]), int(y_on.shape[1]))
    yo = y_on[:, :T]; yof = y_off[:, :T]; yf = y_fr[:, :T]
    wop = w_on_pos[:, :T]; wofp = w_off_pos[:, :T]; wfp = w_fr_pos[:, :T]
    won = w_on_neg[:, :T]; wof = w_off_neg[:, :T]; wfr = w_fr_neg[:, :T]

    g_on_p = float(loss_cfg["focal_onset_gamma_pos"])
    f_on_p = float(loss_cfg["focal_onset_floor_pos"])
    g_on_n = float(loss_cfg["focal_onset_gamma_neg"])
    f_on_n = float(loss_cfg["focal_onset_floor_neg"])
    g_fr_p = float(loss_cfg["focal_frame_gamma_pos"])
    f_fr_p = float(loss_cfg["focal_frame_floor_pos"])
    g_fr_n = float(loss_cfg["focal_frame_gamma_neg"])
    f_fr_n = float(loss_cfg["focal_frame_floor_neg"])

    def _focal_det_losses(on_l: torch.Tensor, off_l: torch.Tensor, fr_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p_on_d = torch.sigmoid(on_l).detach()
        p_fr_d = torch.sigmoid(fr_l).detach()
        mod_on = torch.where(
            yo > 0.05,
            wop * (f_on_p + (1.0 - f_on_p) * torch.clamp(1.0 - p_on_d, min=0.0).pow(g_on_p)),
            won * (f_on_n + (1.0 - f_on_n) * torch.clamp(p_on_d, min=0.0).pow(g_on_n)),
        )
        mod_fr = torch.where(
            yf > 0.5,
            wfp * (f_fr_p + (1.0 - f_fr_p) * torch.clamp(1.0 - p_fr_d, min=0.0).pow(g_fr_p)),
            wfr * (f_fr_n + (1.0 - f_fr_n) * torch.clamp(p_fr_d, min=0.0).pow(g_fr_n)),
        )
        m_on = F.binary_cross_entropy_with_logits(on_l, yo, reduction="none") * mod_on
        m_off = F.binary_cross_entropy_with_logits(off_l, yof, reduction="none") * torch.where(yof > 0.05, wofp, wof)
        m_fr = F.binary_cross_entropy_with_logits(fr_l, yf, reduction="none") * mod_fr
        per_sample = 2.0 * m_on.mean(dim=(1, 2)) + 1.85 * m_off.mean(dim=(1, 2)) + 1.0 * m_fr.mean(dim=(1, 2))
        return m_on.mean(), m_off.mean(), m_fr.mean(), per_sample

    on_l2 = out["onset_logit"][:, :T]
    off_l2 = out["offset_logit"][:, :T]
    fr_l2 = out["frame_logit"][:, :T]
    l_on, l_off, l_fr, ps_det = _focal_det_losses(on_l2, off_l2, fr_l2)
    l_on1, l_off1, l_fr1, _ = _focal_det_losses(
        out["p1_onset_logit"][:, :T], out["p1_offset_logit"][:, :T], out["p1_frame_logit"][:, :T]
    )

    # Explicit `+-12 / +-19 / +24` harmonic-octave contrastive regularization (protects true doubled octaves!)
    p_on2 = torch.sigmoid(on_l2)
    p_fr2 = torch.sigmoid(fr_l2)
    m_on_g = float(loss_cfg["octave_ghost_on_margin"])
    m_fr_g = float(loss_cfg["octave_ghost_fr_margin"])
    oct_pen_terms: List[torch.Tensor] = []
    for d_st in (12, 19, 24, -12):
        # `_shift_pitch_tensor(yf, -d_st)[..., k]` reads `yf[..., k - d_st]` -> active when `k` is at `+d_st` of a GT note!
        src_yf = _shift_pitch_tensor(yf, -d_st)
        src_pfr = _shift_pitch_tensor(p_fr2.detach(), -d_st)
        ghost_m = (src_yf > 0.5) & (yf < 0.5) & (yo < 0.05)
        if ghost_m.any():
            pg = (
                F.relu(p_on2 - m_on_g).pow(2)
                + 0.75 * F.relu(p_fr2 - m_fr_g).pow(2)
                + 0.35 * F.relu(0.35 - (src_pfr - p_fr2)).pow(2)
            )
            oct_pen_terms.append((pg * ghost_m.to(pg.dtype)).sum() / (ghost_m.to(pg.dtype).sum() + 1.0))
        if d_st == 12:
            # Explicit true doubled-octave protection!
            dbl_m = (src_yf > 0.5) & (yf > 0.5)
            if dbl_m.any():
                pdbl = float(loss_cfg["octave_true_double_protect_weight"]) * F.relu(0.70 - p_fr2).pow(2)
                oct_pen_terms.append((pdbl * dbl_m.to(pdbl.dtype)).sum() / (dbl_m.to(pdbl.dtype).sum() + 1.0))
    l_oct = torch.stack(oct_pen_terms).mean() if oct_pen_terms else torch.zeros((), device=on_l2.device, dtype=on_l2.dtype)

    # Exact v74 direct-sound exponential track-embedding anchor
    emb = out["track_emb"][:, :T]
    p_fr_det = p_fr2.detach().clamp(min=0.05)
    tau_f = float(EMB_DECAY_TAU_FRAMES_V74)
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
            emb_losses.append(F.relu(0.88 - sim[pos_m]).pow(2).mean() + F.relu(sim[neg_m] + 0.16).pow(2).mean())
        elif pos_m.any():
            # Restore v74 gentle single-track cohesion (`0.35 * pos_m`) so k=1 stems never over-split!
            emb_losses.append(0.35 * F.relu(0.88 - sim[pos_m]).pow(2).mean())
    l_emb = torch.stack(emb_losses).mean() if emb_losses else torch.zeros((), device=emb.device, dtype=emb.dtype)

    l_p1 = 2.0 * l_on1 + 1.85 * l_off1 + 1.0 * l_fr1
    l_rec = F.smooth_l1_loss(out["s_hat_p1"][:, :T], out["log_s0_med"][:, :T], beta=0.05)
    tot = (
        2.0 * l_on
        + 1.85 * l_off
        + 1.0 * l_fr
        + float(loss_cfg["octave_contrast_weight"]) * l_oct
        + float(loss_cfg["emb_weight"]) * l_emb
        + float(loss_cfg["p1_weight"]) * l_p1
        + float(loss_cfg["rec_weight"]) * l_rec
    )

    per_drill: Dict[str, List[float]] = {}
    for b in range(ps_det.shape[0]):
        gi = int(dg_id[b].item())
        gname = DRILL_GROUP_LIST[gi] if 0 <= gi < len(DRILL_GROUP_LIST) else "other"
        per_drill.setdefault(gname, []).append(float(ps_det[b].item()))

    return tot, {
        "tot": float(tot.item()), "on": float(l_on.item()), "off": float(l_off.item()),
        "fr": float(l_fr.item()), "oct": float(l_oct.item()), "emb": float(l_emb.item()),
        "p1": float(l_p1.item()), "rec": float(l_rec.item()),
    }, per_drill


def evaluate_vs4a_selector(
    model: StereoHarmNetV7Universal,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Within-train `VS4A` selector (`GeneralUser-GS` ONLY; tracks Clean + 4-regime ProdReal + Prot + Null/Oct/SC FPs)."""
    model.eval()
    by_m50: Dict[str, List[float]] = {}
    by_off: Dict[str, List[float]] = {}
    by_fr: Dict[str, List[float]] = {}
    null_fp = 0
    sc_retrig_fp = 0
    oct_null_fp = 0

    for it in items:
        grp = str(it["group"])
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev = transcribe_waveform_v74(model, wav, device=device, sr=sr, use_merge=True, use_v6_slow_body=True)
        meta = it.get("meta") or {}

        if grp in ("ctrl_reverb_rest", "ctrl_noise_perc"):
            for e in ev:
                for r0, r1 in meta.get("rest_windows_s", []):
                    if float(r0) <= float(e["onset_s"]) <= float(r1):
                        null_fp += 1
                        break
            continue
        if grp == "ctrl_sidechain_retrig":
            if gt:
                min_on = min(float(g["onset_s"]) for g in gt)
                max_off = max(float(g["offset_s"]) for g in gt)
                sc_retrig_fp += sum(1 for e in ev if (min_on + 0.12) <= float(e["onset_s"]) <= (max_off - 0.05))
            continue

        f50, _, pairs = _greedy_match_f1(gt, ev, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev, dur_s)
        by_m50.setdefault(grp, []).append(f50)
        by_off.setdefault(grp, []).append(foff)
        by_fr.setdefault(grp, []).append(ffr)

        if grp == "ctrl_oct_null":
            matched_p = {pi for _, pi in pairs}
            for pi, pe in enumerate(ev):
                if pi in matched_p:
                    continue
                for ge in gt:
                    if (int(pe["pitch_midi"]) - int(ge["pitch_midi"])) in (12, 19, 24) and abs(float(pe["onset_s"]) - float(ge["onset_s"])) <= 0.12:
                        oct_null_fp += 1
                        break

    g_m50 = {g: round(float(np.mean(v)), 4) for g, v in by_m50.items()}
    g_off = {g: round(float(np.mean(v)), 4) for g, v in by_off.items()}
    g_fr = {g: round(float(np.mean(v)), 4) for g, v in by_fr.items()}

    prod_grps = ("dark_lpf_keys", "sidechain_pumped_pad", "breathy_low_snr_swell", "multi_inst_resonant_bleed")
    prod_m50 = float(np.mean([g_m50.get(g, 0.0) for g in prod_grps]))
    prod_off = float(np.mean([g_off.get(g, 0.0) for g in prod_grps]))
    prod_fr = float(np.mean([g_fr.get(g, 0.0) for g in prod_grps]))
    clean_m50 = float(g_m50.get("clean_anchor", 0.0))
    prot_m50 = float(g_m50.get("protected_voicings", 0.0))

    score = (
        0.28 * clean_m50
        + 0.44 * prod_m50
        + 0.14 * prot_m50
        + 0.08 * prod_off
        + 0.06 * prod_fr
        - 0.030 * float(null_fp)
        - 0.015 * float(sc_retrig_fp)
        - 0.010 * float(oct_null_fp)
    )
    return {
        "score": round(float(score), 5),
        "clean_m50": round(clean_m50, 4),
        "prodreal_m50": round(prod_m50, 4),
        "prot_m50": round(prot_m50, 4),
        "null_fp": int(null_fp),
        "sc_retrig_fp": int(sc_retrig_fp),
        "oct_null_fp": int(oct_null_fp),
        "g_m50": g_m50,
        "g_off": g_off,
        "g_fr": g_fr,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--lr-peak", type=float, default=0.0)
    ap.add_argument("--lr-min", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--tag", type=str, default="b4_da_pathc_v1")
    ap.add_argument("--precision-arm", action="store_true")
    ap.add_argument("--oct-contrast-weight", type=float, default=-1.0)
    ap.add_argument("--b4-l2-anchor", type=float, default=0.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg_p = THIS_DIR / "STAGE4A_RUN_CONFIG.json"
    disj_p = THIS_DIR / "train_val_disjoint_receipt.json"
    assert cfg_p.is_file(), f"Missing {cfg_p}"
    assert disj_p.is_file(), f"Missing {disj_p}"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    tcfg = cfg["training"]
    lcfg = dict(tcfg["loss_terms"])
    if float(args.oct_contrast_weight) >= 0.0:
        lcfg["octave_contrast_weight"] = float(args.oct_contrast_weight)

    # Hard pre-step-1 custody, pin, disk, and symmetry checks (`D-E137-4`, `D-E137-5`)
    pins_pre = s4g.verify_all_24_frozen_pins()
    c_free_pre = s4g.check_c_drive_free_gb(12.0)
    n_pyc_pre = s4g.count_pycache_under_studies()
    assert n_pyc_pre == 0, f"Found {n_pyc_pre} __pycache__ dirs under studies/ before training!"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Stage 4A training requires CUDA GPU!"

    steps = int(args.steps) if args.steps > 0 else int(tcfg["steps"])
    eval_every = int(args.eval_every) if args.eval_every > 0 else int(tcfg["eval_every_steps"])
    bs = int(tcfg["batch_size"])
    ga = int(tcfg["grad_accum"])
    dur_s = float(tcfg["dur_s"])
    lr_peak = float(args.lr_peak) if args.lr_peak > 0 else float(tcfg["lr_peak"])
    lr_min = float(args.lr_min) if args.lr_min > 0 else float(tcfg["lr_min"])
    warmup = int(args.warmup) if args.warmup > 0 else int(tcfg["warmup_steps"])
    wd = float(tcfg["weight_decay"])
    clip_n = float(tcfg["grad_clip_norm"])
    seed_base = int(args.seed) if args.seed > 0 else int(tcfg["seed"])

    torch.manual_seed(seed_base)
    np.random.seed(seed_base % (2 ** 31))

    # Load byte-frozen B4 weights into freshly constructed StereoHarmNetV7Universal(d=256, h=8)
    model = StereoHarmNetV7Universal(d_model=256, n_heads=8, n_emb_sym=16, n_emb_anti=12).to(dev)
    ck_b4 = torch.load(str(B4_CKPT_PATH), map_location=dev, weights_only=False)
    state_b4 = ck_b4["model_state"] if isinstance(ck_b4, dict) and "model_state" in ck_b4 else ck_b4
    model.load_state_dict(state_b4, strict=True)
    sym_pre = s4g.verify_model_symmetries(model, dev)
    assert sym_pre["all_invariants_exact_zero"], f"Pre-train B4 symmetry fail: {sym_pre}"

    # Build within-train `VS4A` selector (GeneralUser-GS ONLY; ZERO TimGM6mb!)
    train_bank = sfl.load_train_sf2_bank(DOT_ROOT)
    rc_train = v8d.RealCorpusCatalogV8(allow_eval_corpora=False)
    disj_real = rc_train.disjointness_receipt()
    assert disj_real["train_disjoint_from_real_human_eval"] and disj_real["musicnet_in_train"] == 0

    # Write pre-step-1 guard receipt strictly BEFORE gradient step 1!
    pre_receipt = {
        "schema": "stage4a_guard_receipt_pre_step1_v1.0",
        "authority": "Director Entry 137 (D-E137-4, D-E137-5)",
        "guard_info": GUARD_INFO,
        "frozen_pins_verified": int(pins_pre["n_verified"]),
        "b4_warm_start_sha256": pins_pre["pins"]["b4_h1_v74_d256_best.pt"],
        "real_corpus_disjointness": disj_real,
        "c_drive_free_gb": float(c_free_pre),
        "pycache_count": int(n_pyc_pre),
        "symmetries_pre": sym_pre,
        "train_config": {"steps": steps, "bs": bs, "ga": ga, "lr_peak": lr_peak, "lr_min": lr_min, "warmup": warmup, "seed": seed_base},
    }
    (THIS_DIR / "guard_receipt_pre_step1.json").write_bytes((json.dumps(pre_receipt, indent=2) + "\n").encode("utf-8"))
    print(f"[PRE-STEP-1] Receipt locked | pins=24/24 | C_free={c_free_pre}GB | real_disjoint={disj_real['n_train_real_ids']} ids", flush=True)

    vs4a_items = s4d.build_within_train_vs4a_selector(train_bank, rc_train, sr=SR_DEFAULT)
    print(f"[VS4A] Built {len(vs4a_items)} within-train GeneralUser-GS selection clips", flush=True)

    vs_0 = evaluate_vs4a_selector(model, vs4a_items, dev)
    print(f"[STEP    0] VS4A score={vs_0['score']:.5f} clean={vs_0['clean_m50']:.4f} prod={vs_0['prodreal_m50']:.4f} prot={vs_0['prot_m50']:.4f} null={vs_0['null_fp']} sc_retrig={vs_0['sc_retrig_fp']} oct_null={vs_0['oct_null_fp']} g_m50={vs_0['g_m50']}", flush=True)

    best_p = THIS_DIR / f"{args.tag}_best.pt"
    last_p = THIS_DIR / f"{args.tag}_last.pt"
    log_p = THIS_DIR / f"train_{args.tag}_log.json"

    opt = torch.optim.AdamW(model.parameters(), lr=lr_peak, weight_decay=wd, betas=(0.9, 0.999))

    def _lr_for_step(st: int) -> float:
        if st <= warmup:
            return lr_peak * (float(st) / float(max(1, warmup)))
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    ds = Stage4APathCDataset(base_seed=seed_base, dur_s=dur_s, sr=SR_DEFAULT, precision_arm=bool(args.precision_arm))
    dl = DataLoader(ds, batch_size=bs, num_workers=int(args.num_workers), pin_memory=True)
    it_dl = iter(dl)

    b4_anchor_lam = float(args.b4_l2_anchor)
    b4_ref_params: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    if b4_anchor_lam > 0.0:
        for _pn, _p in model.named_parameters():
            if _p.requires_grad and _p.is_floating_point():
                b4_ref_params.append((_p, _p.detach().clone()))

    def _save_ckpt(path: Path, st: int, vs_score: float) -> None:
        payload = {
            "schema": "stage4a_b4da_pathc_ckpt_v1.0",
            "tag": args.tag,
            "step": int(st),
            "vs4a_score": float(vs_score),
            "warm_start_b4_sha256": pins_pre["pins"]["b4_h1_v74_d256_best.pt"],
            "d_model": 256,
            "n_heads": 8,
            "n_emb_sym": 16,
            "n_emb_anti": 12,
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        torch.save(payload, str(path))

    best_score = vs_0["score"]
    best_step = 0
    _save_ckpt(best_p, 0, best_score)

    log_rows: List[Dict[str, Any]] = []
    vs_history: List[Dict[str, Any]] = [{"step": 0, **vs_0}]
    loss_acc: Dict[str, List[float]] = {}
    drill_acc: Dict[str, List[float]] = {}
    nf_steps = 0

    model.train()
    for st in range(1, steps + 1):
        lr_cur = _lr_for_step(st)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)

        step_nf = False
        for _ in range(ga):
            batch = next(it_dl)
            wav_b = batch[0].to(dev, non_blocking=True)
            y_on_b = batch[1].to(dev, non_blocking=True)
            y_off_b = batch[2].to(dev, non_blocking=True)
            y_fr_b = batch[3].to(dev, non_blocking=True)
            wop_b = batch[4].to(dev, non_blocking=True)
            wofp_b = batch[5].to(dev, non_blocking=True)
            wfp_b = batch[6].to(dev, non_blocking=True)
            won_b = batch[7].to(dev, non_blocking=True)
            wof_b = batch[8].to(dev, non_blocking=True)
            wfr_b = batch[9].to(dev, non_blocking=True)
            note_mat_b = batch[10].to(dev, non_blocking=True)
            n_notes_b = batch[11].to(dev, non_blocking=True)
            dg_b = batch[12].to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(wav_b)
                loss, stats, pd = _compute_loss_stage4a(
                    out, y_on_b, y_off_b, y_fr_b,
                    wop_b, wofp_b, wfp_b, won_b, wof_b, wfr_b,
                    note_mat_b, n_notes_b, dg_b, lcfg,
                )
            if not torch.isfinite(loss):
                step_nf = True
                nf_steps += 1
                break
            (loss / float(ga)).backward()
            for k, v in stats.items():
                loss_acc.setdefault(k, []).append(v)
            for gk, gv in pd.items():
                drill_acc.setdefault(gk, []).extend(gv)

        if step_nf:
            opt.zero_grad(set_to_none=True)
            print(f"[WARN STEP {st}] Non-finite loss skipped!", flush=True)
            continue

        if b4_anchor_lam > 0.0 and b4_ref_params:
            with torch.no_grad():
                for _p, _p0 in b4_ref_params:
                    if _p.grad is not None:
                        _p.grad.add_(_p.detach() - _p0, alpha=2.0 * b4_anchor_lam)

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_n)
        opt.step()

        if st % 50 == 0 or st == steps:
            l_mean = {k: round(float(np.mean(v)), 4) for k, v in loss_acc.items()}
            d_mean = {k: round(float(np.mean(v)), 4) for k, v in sorted(drill_acc.items())}
            el = round(time.perf_counter() - t0, 1)
            print(f"[STEP {st:4d}/{steps}] lr={lr_cur:.2e} t={el:6.1f}s loss={l_mean} drills={d_mean}", flush=True)
            log_rows.append({"step": st, "lr": round(lr_cur, 8), "wall_s": el, "loss": l_mean, "per_drill": d_mean})
            loss_acc.clear()
            drill_acc.clear()

        if st % eval_every == 0 or st == steps:
            vs_cur = evaluate_vs4a_selector(model, vs4a_items, dev)
            vs_history.append({"step": st, **vs_cur})
            if vs_cur["score"] > best_score:
                best_score = vs_cur["score"]
                best_step = st
                _save_ckpt(best_p, st, best_score)
            print(
                f"  >>> [VS4A step={st:4d}] score={vs_cur['score']:.5f} (best={best_score:.5f} step={best_step}) "
                f"clean={vs_cur['clean_m50']:.4f} prod={vs_cur['prodreal_m50']:.4f} prot={vs_cur['prot_m50']:.4f} "
                f"null={vs_cur['null_fp']} sc_retrig={vs_cur['sc_retrig_fp']} oct_null={vs_cur['oct_null_fp']} g_m50={vs_cur['g_m50']}",
                flush=True,
            )
            model.train()

    _save_ckpt(last_p, steps, vs_history[-1]["score"])
    sym_post = s4g.verify_model_symmetries(model, dev)
    assert sym_post["all_invariants_exact_zero"], f"Post-train symmetry fail: {sym_post}"
    pins_post = s4g.verify_all_24_frozen_pins()
    assert pins_pre == pins_post, "24/24 frozen pins mutated during training!"

    summary = {
        "schema": "train_stage4a_b4da_log_v1.0",
        "authority": "Director Entry 137 (D-E137-2..D-E137-5)",
        "tag": args.tag,
        "steps": int(steps),
        "best_step": int(best_step),
        "best_vs4a_score": float(best_score),
        "best_ckpt": best_p.name,
        "best_ckpt_sha256": s4g.sha256_file(best_p),
        "last_ckpt": last_p.name,
        "last_ckpt_sha256": s4g.sha256_file(last_p),
        "warm_start_b4_sha256": pins_pre["pins"]["b4_h1_v74_d256_best.pt"],
        "frozen_pins_count": int(pins_post["n_verified"]),
        "frozen_pins_pre_eq_post": True,
        "real_corpus_disjointness": disj_real,
        "symmetries_post": sym_post,
        "nonfinite_steps": int(nf_steps),
        "wall_s": round(time.perf_counter() - t0, 2),
        "log_rows": log_rows,
        "vs4a_history": vs_history,
    }
    assert s4g.count_nonfinite(summary) == 0, "Non-finite value in training log!"
    log_p.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    print(f"[DONE] {args.tag} best_step={best_step} ({best_score:.5f}) best_sha={summary['best_ckpt_sha256'][:12]} wall={summary['wall_s']}s NF={nf_steps}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
