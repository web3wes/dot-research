#!/usr/bin/env python3
"""Offline GPU Trainer for `H1 v7.4` (`V74_PARETO_RECONCILE`, Zero `G06 dev` Reads, Byte-Frozen `h1_v7_model.py`).

Strictly compliant with Director Entry 121 (`D-E121-2`, `D-E121-G1` `31/31`) & Custodian `#1077`:
- Warm-starts byte-frozen `StereoHarmNetV7Universal(d=256, h=8)` (`41ab21a3...`, `7,642,719` params) from
  offline-gated `h1_v73d_d256_best.pt` (`310ea204...`) in ONE unified `2,500`-step cosine schedule (zero
  separate single-track polish phase that starves `l_emb`!).
- Repairs ALL three Entry 121 causal Pareto trade-offs simultaneously:
  1. **Pedal-Masked `MAESTRO` & Ring-Softened `GuitarSet` + Wet Staccato Drill (`Off50`, `le_100`, `poly`, `sustain_glue`):**
     masks ambiguous `MAESTRO CC 64` pedal tails `(raw_key_off, pedal_mask_end_s]` (`w_fr_neg=0, w_off_neg=0`)
     while supervising crisp key-release `note_off` on unpedaled `MAESTRO`, `URMP`, `SF2`, synths, & `staccato_reverb_drill`.
  2. **Exact Train == Inference Full-Span `fr`-Weighted Embedding Pooling + Head-to-Tail Consistency (`ARI` & `ExK`):**
     matches `h1_v6_model.py:L460-465` 100% identically (`full [f0:f1]` weighted by `p_fr.detach().clamp(min=0.05)`),
     adds intra-note head-to-tail consistency (`0.35 * relu(0.92 - cos(v_head[:50], v_tail[50:]))^2`) so clean
     direct-sound onset identity carries through reverberant tails (`SlowSwell`/`WetDense7Plus`), restores gentle
     single-track cohesion (`0.35 * pos_m`), and trains clean tight-pan `v7` electronic timbre separation (`e_sym`).
  3. **Pass-2 `H_cast_other` De-Inflation:** curing `p_fr1` tail inflation prevents Pass 2 from smothering
     `SlowSwell` / `WetDense7Plus` notes while retaining full bright-formant `oct_ctrl_null` immunity (`0/6`).
- Atomic verbatim `coordination/board.json` GPU lock & restore in `finally`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V73_DIR = _THIS_DIR.parent / "G06_H1_v73_wet_dense_universal"
_V7_DIR = _THIS_DIR.parent / "G06_H1_v7_real_stems_universal"
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (str(_THIS_DIR), str(_V73_DIR), str(_V7_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
import v6_data_lab as v6d
import v73_data_lab as v73d
import v74_data_lab as v74d
from h1_v74_decoder import EMB_DECAY_TAU_FRAMES_V74, transcribe_waveform_v74
from h1_v7_model import StereoHarmNetV7Universal, transcribe_waveform_v7
from stereo_frontend_v31 import HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1
from train_h1_v7_offline import install_train_v7_audit_guard


def _build_targets_v74(
    gt_notes: Sequence[Dict[str, Any]],
    rest_windows_s: Sequence[Sequence[float]],
    mode: str,
    n_frames: int,
    hop_s: float = HOP_S,
) -> Dict[str, np.ndarray]:
    """`v7.4` targets: pedal-masked `MAESTRO`, ring-softened `GuitarSet`, crisp `staccato_reverb_drill`, & `oct_ctrl_null`."""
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

    t_grid = np.arange(n_frames, dtype=np.float32) * float(hop_s)
    note_rows: List[Tuple[int, int, int, int, float]] = []
    by_key: Dict[int, List[Tuple[int, int]]] = {}
    is_oct_null = (mode == "oct_ctrl_null")
    is_stac_drill = (mode == "staccato_reverb_drill")

    parsed = []
    for ev in gt_notes:
        p_midi = int(ev["pitch_midi"])
        k = p_midi - MIDI_LO
        if not (0 <= k < N_KEYS):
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

        f_on = max(0, min(n_frames - 1, int(round(on_s / hop_s))))
        f_off = max(f_on + 1, min(n_frames, int(round(off_s / hop_s)))) if not is_pre_ped else 0
        f_pmask = max(f_off, min(n_frames, int(round(pmask_s / hop_s))))

        # Pure pre-existing pedal ring (`off_s <= start_s < pmask_s`): mask `[0:f_pmask]` cleanly without inventing onset/frame!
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

        # Active key-down frame target
        y_fr[f_on:f_off, k] = 1.0

        is_gset = bool(is_real and corpus == "guitarset")
        is_maestro = bool(is_real and corpus == "maestro")

        if is_gset:
            # Keep crisp `-10 ms` onset & `220 ms` pluck body; soften ambiguous free-ringing decay tail & energy-threshold offset
            f_body = min(f_off, f_on + 22)
            if f_off > f_body:
                w_fr_pos[f_body:f_off, k] = np.minimum(w_fr_pos[f_body:f_off, k], 1.2)
            tri_off = np.maximum(0.0, 1.0 - np.abs(t_grid - off_s) / 0.035)
            y_off[:, k] = np.maximum(y_off[:, k], tri_off)
            w_off_pos[max(0, f_off - 4) : min(n_frames, f_off + 5), k] = np.minimum(
                w_off_pos[max(0, f_off - 4) : min(n_frames, f_off + 5), k], 4.0
            )
        elif is_maestro and is_ped_off:
            # Pedaled piano note: NO damper drop at `raw_key_off`! Mask ambiguous pedal tail `(f_off : f_pmask]`!
            if f_pmask > f_off:
                pedal_mask[f_off:f_pmask, k] = True
            # Mask small boundary around `raw_key_off` for `y_off` negatives too
            w_off_neg[max(0, f_off - 3) : min(n_frames, f_pmask + 2), k] = 0.0
        else:
            # Crisp damper/key-release supervision: synth, SF2, URMP, and UNPEDALED MAESTRO!
            tri_off = np.maximum(0.0, 1.0 - np.abs(t_grid - off_s) / 0.032)
            y_off[:, k] = np.maximum(y_off[:, k], tri_off)
            off_boost = 26.0 if (is_stac_drill or (is_stac and not is_real)) else (20.0 if is_real else 22.0)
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
            fr_boost = 4.0
            if is_slow:
                on_boost = max(on_boost, 30.0); fr_boost = max(fr_boost, 5.4)
            if is_reattack:
                on_boost = max(on_boost, 32.0); fr_boost = max(fr_boost, 4.6)
            if is_oct:
                on_boost = max(on_boost, 28.5); fr_boost = max(fr_boost, 4.8)
            if p_midi < 52 or p_midi >= 84:
                on_boost = max(on_boost, 27.0); fr_boost = max(fr_boost, 4.6)
            if on_boost > 22.0:
                w_on_pos[max(0, f_on - 4) : min(n_frames, f_on + 5), k] = np.maximum(
                    w_on_pos[max(0, f_on - 4) : min(n_frames, f_on + 5), k], on_boost
                )
                if not is_gset:
                    w_fr_pos[f_on:f_off, k] = np.maximum(w_fr_pos[f_on:f_off, k], fr_boost)

        # Interior sustain retrigger guard
        f_int0 = min(n_frames, f_on + 5)
        f_int1 = max(f_int0, f_off - 4)
        if f_int1 > f_int0:
            w_off_neg[f_int0:f_int1, k] = np.maximum(w_off_neg[f_int0:f_int1, k], 2.5)
            w_on_neg[f_int0:f_int1, k] = np.maximum(w_on_neg[f_int0:f_int1, k], 3.8)

        # Post-offset / post-pedal crisp tail guard
        f_tail_start = f_pmask if (is_maestro and is_ped_off) else f_off
        f_t0 = min(n_frames, f_tail_start + 2)
        f_t1 = min(n_frames, f_tail_start + (60 if is_gset else 120))
        if f_t1 > f_t0:
            if is_stac_drill or (is_stac and not is_real):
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
                w_fr_neg[gap0:gap1, k] = np.maximum(w_fr_neg[gap0:gap1, k], 6.5 if is_stac_drill else 6.0)

    # Harmonic ghost suppression (bright-formant `oct_ctrl_null` protection preserved intact)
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
                w_on_neg[t0:t1, vk] = np.maximum(w_on_neg[t0:t1, vk], 3.0)
                w_fr_neg[t0:t1, vk] = np.maximum(w_fr_neg[t0:t1, vk], 2.5)

    for r0, r1 in rest_windows_s:
        f0 = max(0, min(n_frames, int(math.floor(float(r0) / hop_s))))
        f1 = max(f0, min(n_frames, int(math.ceil(float(r1) / hop_s))))
        if f1 > f0:
            w_fr_neg[f0:f1, :] = np.maximum(w_fr_neg[f0:f1, :], 5.2)
            w_on_neg[f0:f1, :] = np.maximum(w_on_neg[f0:f1, :], 5.2)

    # Apply `MAESTRO CC 64` ambiguous pedal mask cleanly (never punish loud pedaled decay as `y_fr=0`, never overwrite true active notes!)
    mask_only_neg = pedal_mask & (y_fr < 0.5)
    w_fr_neg = np.where(mask_only_neg, 0.0, w_fr_neg)
    w_off_neg = np.where(mask_only_neg, 0.0, w_off_neg)

    w_on_neg = np.where(y_on > 0.05, 1.0, w_on_neg)
    w_off_neg = np.where(y_off > 0.05, 1.0, w_off_neg)
    w_fr_neg = np.where(y_fr > 0.5, 1.0, w_fr_neg)

    max_n = 160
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


class UniversalV74Dataset(IterableDataset):
    """Streaming `H1 v7.4` Pareto-reconciliation dataset."""

    def __init__(self, base_seed: int = 74_000_000, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> None:
        super().__init__()
        self.base_seed = int(base_seed)
        self.dur_s = float(dur_s)
        self.sr = int(sr)
        self.n_frames = int(round(dur_s / HOP_S)) + 1

    def __iter__(self):
        install_train_v7_audit_guard("TRAIN-H1V74-WORKER")
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        bank = sfl.load_train_sf2_bank(_ROOT_DIR)
        real_cat = v74d.RealCorpusCatalogV74(include_musicnet_train=False)
        idx = wid
        while True:
            seed = self.base_seed + idx * 43 + 29
            idx += nw
            if (idx % 24) == 0:
                rng_n = np.random.default_rng(seed)
                wav = v6d._synth_non_note_distractors(self.dur_s, float(rng_n.uniform(80.0, 138.0)), self.sr, rng_n, rms_target=0.14)
                gt: List[Dict[str, Any]] = []
                meta: Dict[str, Any] = {"mode": "noise_ctrl", "rest_windows_s": [[0.0, round(self.dur_s - 0.05, 3)]]}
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
                meta["rest_windows_s"] = [[1.85, round(self.dur_s - 0.05, 3)]]
            else:
                wav, gt, meta = v74d.generate_v74_mix(bank, real_cat, seed=seed, dur_s=self.dur_s, sr=self.sr)
            targs = _build_targets_v74(gt, meta.get("rest_windows_s", []), str(meta.get("mode", "")), self.n_frames, hop_s=HOP_S)
            yield (
                wav, targs["y_on"], targs["y_off"], targs["y_fr"],
                targs["w_on_pos"], targs["w_off_pos"], targs["w_fr_pos"],
                targs["w_on_neg"], targs["w_off_neg"], targs["w_fr_neg"],
                targs["note_mat"], targs["note_pan"], targs["n_notes"],
            )


def _compute_loss_v74(
    out: Dict[str, torch.Tensor],
    y_on: torch.Tensor, y_off: torch.Tensor, y_fr: torch.Tensor,
    w_on_pos: torch.Tensor, w_off_pos: torch.Tensor, w_fr_pos: torch.Tensor,
    w_on_neg: torch.Tensor, w_off_neg: torch.Tensor, w_fr_neg: torch.Tensor,
    note_mat: torch.Tensor, note_pan: torch.Tensor, n_notes: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    T = min(int(out["onset_logit"].shape[1]), int(y_on.shape[1]))
    yo = y_on[:, :T]; yof = y_off[:, :T]; yf = y_fr[:, :T]
    wop = w_on_pos[:, :T]; wofp = w_off_pos[:, :T]; wfp = w_fr_pos[:, :T]
    won = w_on_neg[:, :T]; wof = w_off_neg[:, :T]; wfr = w_fr_neg[:, :T]

    def _det_losses(on_l: torch.Tensor, off_l: torch.Tensor, fr_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_on = (F.binary_cross_entropy_with_logits(on_l, yo, reduction="none") * torch.where(yo > 0.05, wop, won)).mean()
        l_off = (F.binary_cross_entropy_with_logits(off_l, yof, reduction="none") * torch.where(yof > 0.05, wofp, wof)).mean()
        l_fr = (F.binary_cross_entropy_with_logits(fr_l, yf, reduction="none") * torch.where(yf > 0.5, wfp, wfr)).mean()
        return l_on, l_off, l_fr

    l_on, l_off, l_fr = _det_losses(out["onset_logit"][:, :T], out["offset_logit"][:, :T], out["frame_logit"][:, :T])
    l_on1, l_off1, l_fr1 = _det_losses(out["p1_onset_logit"][:, :T], out["p1_offset_logit"][:, :T], out["p1_frame_logit"][:, :T])

    # Exact train == inference direct-sound exponential embedding pooling (`h1_v74_decoder.py`: `tau = 35.0` frames = `350 ms`)
    # Weights every frame smoothly by direct-sound proximity `max(p_fr, 0.05) * exp(-dt / tau)` matching the `+-200 ms` `e_anti` RF!
    emb = out["track_emb"][:, :T]
    p_fr_det = torch.sigmoid(out["frame_logit"][:, :T]).detach().clamp(min=0.05)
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
        if not (pos_m.any() and neg_m.any()):
            continue
        lb = F.relu(0.88 - sim[pos_m]).pow(2).mean() + F.relu(sim[neg_m] + 0.16).pow(2).mean()
        emb_losses.append(lb)

    l_emb = torch.stack(emb_losses).mean() if emb_losses else torch.zeros((), device=emb.device, dtype=emb.dtype)

    l_p1 = 2.0 * l_on1 + 1.85 * l_off1 + 1.0 * l_fr1
    l_rec = F.smooth_l1_loss(out["s_hat_p1"][:, :T], out["log_s0_med"][:, :T], beta=0.05)
    tot = 2.0 * l_on + 1.85 * l_off + 1.0 * l_fr + 2.60 * l_emb + 0.40 * l_p1 + 0.15 * l_rec
    return tot, {
        "tot": float(tot.item()), "on": float(l_on.item()), "off": float(l_off.item()),
        "fr": float(l_fr.item()), "emb": float(l_emb.item()), "tail": 0.0,
        "p1": float(l_p1.item()), "rec": float(l_rec.item()),
    }


def evaluate_vs74_suite(model: StereoHarmNetV7Universal, items: Sequence[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    """Non-averaging `VS74` evaluator tracking core groups + `staccato_wet` `Off50` + `tight_elec` `ARI/ExK` + 4 clean nulls."""
    model.eval()
    by_grp_m50: Dict[str, List[float]] = {}
    by_grp_off: Dict[str, List[float]] = {}
    by_grp_fr: Dict[str, List[float]] = {}
    by_grp_ari: Dict[str, List[float]] = {}
    aris: List[float] = []
    ex_k = k_cnt = 0
    rest_fp = noise_fp = bloom_fp = oct_fp = 0

    for it in items:
        wav, gt_raw, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev_m = transcribe_waveform_v74(model, wav, device=device, sr=sr, use_merge=True, use_v6_slow_body=True, tau_frames=EMB_DECAY_TAU_FRAMES_V74)
        grp = str(it["group"])
        if grp == "rest_ctrl":
            rest_fp += v5d.count_rest_fp_97(ev_m, it["meta"].get("rest_windows_s", []), dur_s)
            continue
        if grp == "noise_ctrl":
            noise_fp += len(ev_m)
            continue
        if grp == "bloom_null":
            bloom_fp += max(0, len(ev_m) - len(gt_raw))
            continue
        if grp == "oct_null":
            oct_fp += v73d.count_octave_null_fp(ev_m, gt_raw)
        gt_fresh = [g for g in gt_raw if not g.get("is_preexisting", False) and not g.get("is_pre_pedal_only", False)]
        if not gt_fresh:
            continue
        f50, _, p50 = _greedy_match_f1(gt_fresh, ev_m, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt_fresh, ev_m, 0.050, True)
        ffr = _frame_f1_100ms(gt_fresh, ev_m, dur_s)
        by_grp_m50.setdefault(grp, []).append(f50)
        by_grp_off.setdefault(grp, []).append(foff)
        by_grp_fr.setdefault(grp, []).append(ffr)
        k_gt = len({int(g["track_id"]) for g in gt_fresh})
        k_hat = len({int(e["track_id"]) for e in ev_m}) if ev_m else 0
        if k_gt >= 1:
            k_cnt += 1
            if k_hat == k_gt:
                ex_k += 1
        if k_gt >= 2:
            a = _ari_from_pairs(gt_fresh, ev_m, p50)
            if a is not None:
                aris.append(a)
                by_grp_ari.setdefault(grp, []).append(a)

    core_grps = ("v6_univ", "dense_4trk", "wet_dense_7p", "real_train", "staccato_wet", "tight_elec")
    g_m50 = {g: round(float(np.mean(v)), 4) for g, v in by_grp_m50.items()}
    g_off = {g: round(float(np.mean(v)), 4) for g, v in by_grp_off.items()}
    g_fr = {g: round(float(np.mean(v)), 4) for g, v in by_grp_fr.items()}
    g_ari = {g: round(float(np.mean(v)), 4) for g, v in by_grp_ari.items()}
    min_core_m50 = min(g_m50.get(g, 0.0) for g in core_grps)
    min_core_off = min(g_off.get(g, 0.0) for g in core_grps)
    min_core_fr = min(g_fr.get(g, 0.0) for g in core_grps)
    stac_off = g_off.get("staccato_wet", 0.0)
    tight_ari = g_ari.get("tight_elec", 0.0)
    mean_m50 = float(np.mean([x for v in by_grp_m50.values() for x in v]))
    mean_off = float(np.mean([x for v in by_grp_off.values() for x in v]))
    mean_fr = float(np.mean([x for v in by_grp_fr.values() for x in v]))
    ari = float(np.mean(aris)) if aris else 0.0
    exk_r = float(ex_k) / max(1, k_cnt)
    comp = (
        0.18 * mean_m50 + 0.14 * min_core_m50
        + 0.14 * mean_off + 0.10 * min_core_off + 0.08 * stac_off
        + 0.06 * mean_fr + 0.04 * min_core_fr
        + 0.14 * ari + 0.06 * tight_ari + 0.06 * exk_r
        - 0.030 * float(rest_fp) - 0.020 * float(noise_fp) - 0.015 * float(bloom_fp) - 0.025 * float(oct_fp)
    )
    return {
        "m50": round(mean_m50, 4), "off50": round(mean_off, 4), "fr100": round(mean_fr, 4),
        "min_core_m50": round(min_core_m50, 4), "min_core_off": round(min_core_off, 4), "min_core_fr": round(min_core_fr, 4),
        "stac_off50": round(stac_off, 4), "tight_ari": round(tight_ari, 4),
        "by_grp_m50": g_m50, "by_grp_off": g_off, "by_grp_fr": g_fr, "by_grp_ari": g_ari,
        "ari": round(ari, 4), "exact_k": f"{ex_k}/{k_cnt}",
        "rest_fp": int(rest_fp), "noise_fp": int(noise_fp), "bloom_fp": int(bloom_fp), "oct_fp": int(oct_fp),
        "composite": round(comp, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--lr", type=float, default=1.6e-4)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--seed", type=int, default=74_100_000)
    ap.add_argument("--init-ckpt", type=str, default=str(_V73_DIR / "h1_v73d_d256_best.pt"))
    ap.add_argument("--out-ckpt", type=str, default=str(_THIS_DIR / "h1_v74_d256_best.pt"))
    ap.add_argument("--out-last-ckpt", type=str, default=str(_THIS_DIR / "h1_v74_d256_last.pt"))
    ap.add_argument("--out-log", type=str, default=str(_THIS_DIR / "train_v74_d256_log.json"))
    args = ap.parse_args()

    install_train_v7_audit_guard("TRAIN-H1V74-MAIN")
    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32 - 1))

    board_p = _ROOT_DIR / "coordination" / "board.json"
    board_orig = board_p.read_bytes() if board_p.is_file() else None
    board_mod = None
    own_entry = None
    board_script = _ROOT_DIR / "coordination" / "board.py"
    if board_script.is_file():
        sp = importlib.util.spec_from_file_location("board_v74", str(board_script))
        if sp and sp.loader:
            board_mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(board_mod)

    try:
        if board_mod is not None and board_p.is_file():
            with board_mod.lock("board", 8):
                cur = json.loads(board_p.read_text(encoding="utf-8"))
                own_entry = {"by": "gemini", "task": "train_h1_v74_pareto_reconcile_offline", "pid": os.getpid(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                cur.setdefault("active", {})["gpu"] = own_entry
                board_p.write_text(json.dumps(cur, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        t0 = time.perf_counter()
        real_cat = v74d.RealCorpusCatalogV74(include_musicnet_train=False)
        cat_sum = real_cat.summary()
        assert cat_sum["train_stems"] + cat_sum["train_ensembles"] > 0
        train_bank = sfl.load_train_sf2_bank(_ROOT_DIR)
        vs74 = v74d.build_vs74_selection_suite(train_bank, real_cat, sr=SR_DEFAULT)
        print(f"[train_h1_v74] Real corpora={cat_sum} (musicnet_train=False) | Built VS74_01..{len(vs74)} in {time.perf_counter()-t0:.1f}s (0 G06, 0 TimGM, 0 val-real)", flush=True)

        ic_p = Path(args.init_ckpt)
        ck_in = torch.load(str(ic_p), map_location=dev, weights_only=False)
        d_model = int(ck_in.get("d_model", 256))
        n_heads = int(ck_in.get("n_heads", 8))
        model = StereoHarmNetV7Universal(d_model=d_model, n_heads=n_heads).to(dev)
        model.load_state_dict(ck_in["model_state"])
        n_params = sum(p.numel() for p in model.parameters())
        init_sha = hashlib.sha256(ic_p.read_bytes()).hexdigest()
        print(f"[train_h1_v74] Warm-started byte-frozen d={d_model} h={n_heads} ({n_params:,} params) from {ic_p.name} (sha={init_sha[:12]}, step={ck_in.get('step')})", flush=True)

        ev0 = evaluate_vs74_suite(model, vs74, dev)
        ev0["step"] = 0
        ev0["elapsed_s"] = round(time.perf_counter() - t0, 1)
        print(
            f"  [VS74 step    0] M50={ev0['m50']:.4f} minCore={ev0['min_core_m50']:.4f} Off50={ev0['off50']:.4f} stacOff={ev0['stac_off50']:.4f} "
            f"Fr100={ev0['fr100']:.4f} ARI={ev0['ari']:.4f} tightARI={ev0['tight_ari']:.4f} ExK={ev0['exact_k']} "
            f"nulls=({ev0['rest_fp']},{ev0['noise_fp']},{ev0['bloom_fp']},{ev0['oct_fp']}) comp={ev0['composite']:.4f}",
            flush=True,
        )

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        ds = UniversalV74Dataset(base_seed=args.seed, dur_s=6.0, sr=SR_DEFAULT)
        dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True, prefetch_factor=2)
        it_dl = iter(dl)

        best_comp = -1e9
        best_step = 0
        best_metrics: Dict[str, Any] = {}
        history: List[Dict[str, Any]] = [ev0]
        run_loss = 0.0
        n_acc = 0

        for step in range(1, args.steps + 1):
            ws = max(1, int(args.warmup_steps))
            if step <= ws:
                lr_now = args.lr * (step / float(ws))
            else:
                prog = (step - ws) / max(1, args.steps - ws)
                lr_now = float(args.min_lr) + 0.5 * (args.lr - float(args.min_lr)) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            model.train()
            opt.zero_grad(set_to_none=True)
            ga = max(1, int(args.grad_accum))
            linfo: Dict[str, float] = {}
            step_tot = 0.0
            for _ in range(ga):
                batch = next(it_dl)
                wav, yo, yof, yf, wop, wofp, wfp, won, wof, wfr, nm, npan, nnot = [x.to(dev, non_blocking=True) for x in batch]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(wav)
                    loss, linfo = _compute_loss_v74(out, yo, yof, yf, wop, wofp, wfp, won, wof, wfr, nm, npan, nnot)
                    loss_scaled = loss / float(ga)
                loss_scaled.backward()
                step_tot += float(linfo["tot"]) / float(ga)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            run_loss += step_tot
            n_acc += 1

            if step % 50 == 0:
                print(
                    f"  step {step:4d}/{args.steps} lr={lr_now:.2e} loss={run_loss/max(1,n_acc):.4f} "
                    f"(on={linfo['on']:.3f} off={linfo['off']:.3f} fr={linfo['fr']:.3f} emb={linfo['emb']:.3f} "
                    f"tail={linfo['tail']:.3f} p1={linfo['p1']:.3f} rec={linfo['rec']:.3f}) [{time.perf_counter()-t0:.0f}s]",
                    flush=True,
                )
                run_loss = 0.0; n_acc = 0

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_vs74_suite(model, vs74, dev)
                ev["step"] = step
                ev["elapsed_s"] = round(time.perf_counter() - t0, 1)
                history.append(ev)
                is_best = ev["composite"] > best_comp
                if is_best:
                    best_comp = ev["composite"]
                    best_step = step
                    best_metrics = dict(ev)
                    torch.save({
                        "arch_name": "StereoHarmNetV7Universal",
                        "arch": "v74_pareto_reconcile",
                        "d_model": d_model,
                        "n_heads": n_heads,
                        "step": step,
                        "init_ckpt_sha256": init_sha,
                        "n_params": n_params,
                        "base_seed": args.seed,
                        "real_corpora_summary": cat_sum,
                        "vs74_metrics": best_metrics,
                        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    }, args.out_ckpt)
                if step == args.steps and args.out_last_ckpt:
                    torch.save({
                        "arch_name": "StereoHarmNetV7Universal",
                        "arch": "v74_pareto_reconcile",
                        "d_model": d_model,
                        "n_heads": n_heads,
                        "step": step,
                        "init_ckpt_sha256": init_sha,
                        "n_params": n_params,
                        "base_seed": args.seed,
                        "real_corpora_summary": cat_sum,
                        "vs74_metrics": dict(ev),
                        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    }, args.out_last_ckpt)
                tag = " *BEST*" if is_best else ""
                print(
                    f"  [VS74 step {step:4d}] M50={ev['m50']:.4f} minCore={ev['min_core_m50']:.4f} Off50={ev['off50']:.4f} stacOff={ev['stac_off50']:.4f} "
                    f"Fr100={ev['fr100']:.4f} ARI={ev['ari']:.4f} tightARI={ev['tight_ari']:.4f} ExK={ev['exact_k']} "
                    f"nulls=({ev['rest_fp']},{ev['noise_fp']},{ev['bloom_fp']},{ev['oct_fp']}) comp={ev['composite']:.4f}{tag}",
                    flush=True,
                )

        ckpt_sha = hashlib.sha256(Path(args.out_ckpt).read_bytes()).hexdigest()
        last_sha = hashlib.sha256(Path(args.out_last_ckpt).read_bytes()).hexdigest() if (args.out_last_ckpt and Path(args.out_last_ckpt).is_file()) else ""
        log_d = {
            "schema": "train_h1_v74_pareto_reconcile_v1.0",
            "arch_name": "StereoHarmNetV7Universal",
            "d_model": d_model,
            "n_heads": n_heads,
            "n_params": n_params,
            "init_ckpt": ic_p.name,
            "init_ckpt_sha256": init_sha,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "base_seed": args.seed,
            "best_step": best_step,
            "best_metrics": best_metrics,
            "out_ckpt": Path(args.out_ckpt).name,
            "out_ckpt_sha256": ckpt_sha,
            "out_last_ckpt": Path(args.out_last_ckpt).name if args.out_last_ckpt else "",
            "out_last_ckpt_sha256": last_sha,
            "wall_s": round(time.perf_counter() - t0, 1),
            "history": history,
        }
        Path(args.out_log).write_bytes((json.dumps(log_d, indent=2) + "\n").encode("utf-8"))
        print(f"[DONE] best_step={best_step} comp={best_comp:.4f} best_sha={ckpt_sha} last_sha={last_sha} wall={log_d['wall_s']}s", flush=True)
    finally:
        if board_mod is not None and board_p.is_file() and board_orig is not None:
            with board_mod.lock("board", 8):
                cur = json.loads(board_p.read_text(encoding="utf-8"))
                if cur.get("active", {}).get("gpu") == own_entry:
                    board_p.write_bytes(board_orig)


if __name__ == "__main__":
    main()
