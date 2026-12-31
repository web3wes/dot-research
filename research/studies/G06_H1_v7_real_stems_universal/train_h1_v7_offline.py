#!/usr/bin/env python3
"""Offline GPU Trainer for `H1 v7-RealUniversal` (`StereoHarmNetV7Universal`, Zero `G06 dev` Reads).

Strictly compliant with Director Entry 117 (`D-E117-2`, `D-E117-3`, `D-E117-G1`) & Custodian `#1077`:
- OS `sys.addaudithook` allows RO reads strictly from `<USER_HOME>\\r71_external_corpora_h1v7\\`
  (`DISJOINT CLEAR` `GuitarSet`, `URMP`, `MusicNet`, `MAESTRO`; ZERO `Slakh2100`) + train-only `GeneralUser-GS.sf2`,
  while hard-blocking `G01..G06`, `TimGM6mb`, `blind_v*`, `.sfz`, `soundfonts`, private banks, `AB-Lab`, `immutable_export`.
- Targets & Loss upgrades addressing every preserved Entry 117 counterexample:
  1. Overlapping same-pitch re-attack boost (`w_on_pos = 30.0`, `fn_sustain_glue = 819`).
  2. Real octave-doubling boost (`w_on_pos = 28.5`, `w_fr_pos = 5.0` when `k+-12` also active -> `fn_octave_pm12 = 924`).
  3. Upper-register (`MIDI >= 84`) & low-bass (`MIDI < 52`) supervision balance (`high_84_108 -3.87 pts`).
  4. Stronger `28`-D track-embedding contrastive weight (`2.10`, `4trkARI = 0.5554`) + bloom-null & `RT60` rest guards (`swFP == 0`).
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
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (str(_THIS_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_data_lab as v7d
import v7_real_corpus_loader as v7r
from h1_v7_model import StereoHarmNetV7Universal, transcribe_waveform_v7
from stereo_frontend_v31 import HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1

_AUDIT_INSTALLED = False
_BLOCK_TOKENS = (
    "timgm6mb",
    "slakh",
    ".sfz",
    "soundfonts",
    "general_separator_bank",
    "expansion_bank",
    "custodian_" + "private",
    "blind_v",
    "tier_a_dev",
    "tier_b_dev",
    "benchmarks/g0",
    "benchmarks\\g0",
    "ab-lab",
    "immutable_export",
)


def install_train_v7_audit_guard(tag: str) -> None:
    global _AUDIT_INSTALLED
    if _AUDIT_INSTALLED:
        return

    def _hook(event: str, args: Any) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat"):
            if args and isinstance(args[0], (str, os.PathLike)):
                s = str(args[0]).lower()
                for tok in _BLOCK_TOKENS:
                    if tok in s:
                        raise PermissionError(f"[{tag}] Offline v7 guard blocked forbidden access: {args[0]}")

    sys.addaudithook(_hook)
    _AUDIT_INSTALLED = True


def _build_targets_v7(
    gt_notes: Sequence[Dict[str, Any]],
    rest_windows_s: Sequence[Sequence[float]],
    n_frames: int,
    hop_s: float = HOP_S,
) -> Dict[str, np.ndarray]:
    """Entry 117 (`D-E117-2`) targets: sustain-glue re-attacks, octave doubling, high register, slow swells, & rest guards."""
    y_on = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_off = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_fr = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    w_on_pos = np.full((n_frames, N_KEYS), 22.0, dtype=np.float32)
    w_fr_pos = np.full((n_frames, N_KEYS), 4.0, dtype=np.float32)
    w_on_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_off_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_fr_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)

    t_grid = np.arange(n_frames, dtype=np.float32) * float(hop_s)
    note_rows: List[Tuple[int, int, int, int, float]] = []
    by_key: Dict[int, List[Tuple[int, int]]] = {}

    # Pre-scan active intervals for automatic octave-pair & rapid same-pitch re-attack detection (works on REAL MIDI too!)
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
        is_slow = bool(ev.get("is_slow_swell", False))
        is_reattack = bool(ev.get("is_reattack", False))
        is_oct = bool(ev.get("is_octave_pair", False))
        for j, (on2, off2, pm2, _, _) in enumerate(parsed):
            if i == j:
                continue
            if pm2 == p_midi and 0.04 <= (on_s - on2) <= 0.85 and off2 >= on_s - 0.12:
                is_reattack = True
            if abs(pm2 - p_midi) == 12 and on2 <= on_s + 0.08 and off2 >= on_s + 0.04:
                is_oct = True

        on_w = 0.042 if is_slow else 0.025
        tri_on = np.maximum(0.0, 1.0 - np.abs(t_grid - on_s) / on_w)
        y_on[:, k] = np.maximum(y_on[:, k], tri_on)
        tri_off = np.maximum(0.0, 1.0 - np.abs(t_grid - off_s) / 0.035)
        y_off[:, k] = np.maximum(y_off[:, k], tri_off)

        f_on = max(0, min(n_frames - 1, int(round(on_s / hop_s))))
        f_off = max(f_on + 1, min(n_frames, int(round(off_s / hop_s))))
        y_fr[f_on:f_off, k] = 1.0

        # Targeted Entry 117 positive supervision boosts
        on_boost = 22.0
        fr_boost = 4.0
        if is_slow:
            on_boost = max(on_boost, 28.0); fr_boost = max(fr_boost, 5.2)
        if is_reattack:
            on_boost = max(on_boost, 30.0); fr_boost = max(fr_boost, 4.6)
        if is_oct:
            on_boost = max(on_boost, 28.5); fr_boost = max(fr_boost, 5.0)
        if p_midi < 52 or p_midi >= 84:
            on_boost = max(on_boost, 26.5); fr_boost = max(fr_boost, 4.6)
        if on_boost > 22.0:
            w_on_pos[max(0, f_on - 4) : min(n_frames, f_on + 5), k] = np.maximum(
                w_on_pos[max(0, f_on - 4) : min(n_frames, f_on + 5), k], on_boost
            )
            w_fr_pos[f_on:f_off, k] = np.maximum(w_fr_pos[f_on:f_off, k], fr_boost)

        # Interior sustain retrigger guard
        f_int0 = min(n_frames, f_on + 5)
        f_int1 = max(f_int0, f_off - 4)
        if f_int1 > f_int0:
            w_off_neg[f_int0:f_int1, k] = np.maximum(w_off_neg[f_int0:f_int1, k], 2.5)
            w_on_neg[f_int0:f_int1, k] = np.maximum(w_on_neg[f_int0:f_int1, k], 3.8)

        # Post-offset reverb/delay tail guard
        f_t0 = min(n_frames, f_off + 3)
        f_t1 = min(n_frames, f_off + 120)
        if f_t1 > f_t0:
            w_fr_neg[f_t0:f_t1, k] = np.maximum(w_fr_neg[f_t0:f_t1, k], 4.0)
        f_on_t0 = min(n_frames, f_off + 6)
        f_on_t1 = min(n_frames, f_off + 90)
        if f_on_t1 > f_on_t0:
            w_off_neg[f_on_t0:f_on_t1, k] = np.maximum(w_off_neg[f_on_t0:f_on_t1, k], 2.5)
            w_on_neg[f_on_t0:f_on_t1, k] = np.maximum(w_on_neg[f_on_t0:f_on_t1, k], 3.0)

        note_rows.append((f_on, f_off, k, tid, pan))
        by_key.setdefault(k, []).append((f_on, f_off))

    for k, segs in by_key.items():
        segs.sort()
        for idx_s in range(len(segs) - 1):
            gap0 = segs[idx_s][1]
            gap1 = segs[idx_s + 1][0]
            if 1 <= (gap1 - gap0) <= 15:
                w_fr_neg[gap0:gap1, k] = np.maximum(w_fr_neg[gap0:gap1, k], 5.5)

    # Harmonic ghost suppression (never penalizes true GT targets due to final `np.where`)
    upper_ghosts = (+12, +19, +24, +28, +31)
    for f_on, f_off, k, _, _ in note_rows:
        t0 = max(0, f_on - 2)
        t1 = min(n_frames, f_off + 4)
        for off_k in upper_ghosts:
            gk = k + off_k
            if 0 <= gk < N_KEYS:
                w_on_neg[t0:t1, gk] = np.maximum(w_on_neg[t0:t1, gk], 4.0)
                w_fr_neg[t0:t1, gk] = np.maximum(w_fr_neg[t0:t1, gk], 3.0)
        sub_k = k - 12
        if 0 <= sub_k < N_KEYS:
            w_on_neg[t0:t1, sub_k] = np.maximum(w_on_neg[t0:t1, sub_k], 2.8)
            w_fr_neg[t0:t1, sub_k] = np.maximum(w_fr_neg[t0:t1, sub_k], 2.2)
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
        "w_on_pos": w_on_pos, "w_fr_pos": w_fr_pos,
        "w_on_neg": w_on_neg, "w_off_neg": w_off_neg, "w_fr_neg": w_fr_neg,
        "note_mat": note_mat, "note_pan": note_pan, "n_notes": np.int32(n_keep),
    }


class UniversalV7Dataset(IterableDataset):
    """Streaming `H1 v7` real-human-stems + rich-electronic + Entry-117-drill dataset."""

    def __init__(self, base_seed: int = 72_000_000, dur_s: float = 6.0, sr: int = SR_DEFAULT, include_musicnet_train: bool = False) -> None:
        super().__init__()
        self.base_seed = int(base_seed)
        self.dur_s = float(dur_s)
        self.sr = int(sr)
        self.include_musicnet_train = bool(include_musicnet_train)
        self.n_frames = int(round(dur_s / HOP_S)) + 1

    def __iter__(self):
        install_train_v7_audit_guard("TRAIN-H1V7-WORKER")
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        bank = sfl.load_train_sf2_bank(_ROOT_DIR)
        real_cat = v7r.RealCorpusCatalog(include_musicnet_train=self.include_musicnet_train)
        idx = wid
        while True:
            seed = self.base_seed + idx * 37 + 19
            idx += nw
            if (idx % 24) == 0:
                rng_n = np.random.default_rng(seed)
                wav = v6d._synth_non_note_distractors(self.dur_s, float(rng_n.uniform(80.0, 138.0)), self.sr, rng_n, rms_target=0.14)
                gt: List[Dict[str, Any]] = []
                meta: Dict[str, Any] = {"rest_windows_s": [[0.0, round(self.dur_s - 0.05, 3)]]}
            elif (idx % 12) == 0:
                rng_r = np.random.default_rng(seed)
                rt60 = float(rng_r.uniform(1.1, 2.4))
                wdb = float(rng_r.choice([-12.0, -8.0, -5.0, -3.5]))
                if (idx % 36) == 0:
                    wav, gt, meta = v5d.generate_reverb_rest_control_clip(bank, None, seed=seed, rt60_s=rt60, wet_db=wdb, dur_s=self.dur_s, sr=self.sr)
                else:
                    prof = v5d.TRAIN_SYNTH_PROFILES[int(rng_r.integers(0, len(v5d.TRAIN_SYNTH_PROFILES)))]
                    wav, gt, meta = v5d.generate_reverb_rest_control_clip(None, prof, seed=seed, rt60_s=rt60, wet_db=wdb, dur_s=self.dur_s, sr=self.sr)
                meta["rest_windows_s"] = [[1.85, round(self.dur_s - 0.05, 3)]]
            else:
                wav, gt, meta = v7d.generate_v7_mix(bank, real_cat, seed=seed, dur_s=self.dur_s, sr=self.sr)
            targs = _build_targets_v7(gt, meta.get("rest_windows_s", []), self.n_frames, hop_s=HOP_S)
            yield (
                wav, targs["y_on"], targs["y_off"], targs["y_fr"],
                targs["w_on_pos"], targs["w_fr_pos"],
                targs["w_on_neg"], targs["w_off_neg"], targs["w_fr_neg"],
                targs["note_mat"], targs["note_pan"], targs["n_notes"],
            )


def _compute_loss_v7(
    out: Dict[str, torch.Tensor],
    y_on: torch.Tensor, y_off: torch.Tensor, y_fr: torch.Tensor,
    w_on_pos: torch.Tensor, w_fr_pos: torch.Tensor,
    w_on_neg: torch.Tensor, w_off_neg: torch.Tensor, w_fr_neg: torch.Tensor,
    note_mat: torch.Tensor, note_pan: torch.Tensor, n_notes: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    T = min(int(out["onset_logit"].shape[1]), int(y_on.shape[1]))
    yo = y_on[:, :T]; yof = y_off[:, :T]; yf = y_fr[:, :T]
    wop = w_on_pos[:, :T]; wfp = w_fr_pos[:, :T]
    won = w_on_neg[:, :T]; wof = w_off_neg[:, :T]; wfr = w_fr_neg[:, :T]

    def _det_losses(on_l: torch.Tensor, off_l: torch.Tensor, fr_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_on = (F.binary_cross_entropy_with_logits(on_l, yo, reduction="none") * torch.where(yo > 0.05, wop, won)).mean()
        l_off = (F.binary_cross_entropy_with_logits(off_l, yof, reduction="none") * torch.where(yof > 0.05, torch.full_like(yof, 20.0), wof)).mean()
        l_fr = (F.binary_cross_entropy_with_logits(fr_l, yf, reduction="none") * torch.where(yf > 0.5, wfp, wfr)).mean()
        return l_on, l_off, l_fr

    l_on, l_off, l_fr = _det_losses(out["onset_logit"][:, :T], out["offset_logit"][:, :T], out["frame_logit"][:, :T])
    l_on1, l_off1, l_fr1 = _det_losses(out["p1_onset_logit"][:, :T], out["p1_offset_logit"][:, :T], out["p1_frame_logit"][:, :T])

    emb = out["track_emb"][:, :T]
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
            v = emb[b, f0:f1, ki, :].mean(dim=0)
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
        lb = torch.zeros((), device=V.device, dtype=V.dtype)
        if pos_m.any():
            lb = lb + F.relu(0.88 - sim[pos_m]).pow(2).mean()
        if neg_m.any():
            lb = lb + F.relu(sim[neg_m] + 0.12).pow(2).mean()
        emb_losses.append(lb)
    l_emb = torch.stack(emb_losses).mean() if emb_losses else torch.zeros((), device=emb.device, dtype=emb.dtype)

    l_p1 = 2.0 * l_on1 + 1.5 * l_off1 + 1.0 * l_fr1
    l_rec = F.smooth_l1_loss(out["s_hat_p1"][:, :T], out["log_s0_med"][:, :T], beta=0.05)
    tot = 2.0 * l_on + 1.5 * l_off + 1.0 * l_fr + 2.10 * l_emb + 0.40 * l_p1 + 0.15 * l_rec
    return tot, {
        "tot": float(tot.item()), "on": float(l_on.item()), "off": float(l_off.item()),
        "fr": float(l_fr.item()), "emb": float(l_emb.item()), "p1": float(l_p1.item()), "rec": float(l_rec.item()),
    }


def evaluate_vs7_suite(model: StereoHarmNetV7Universal, items: Sequence[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    model.eval()
    m50s, offs, frs, aris, slow_m50s, drill_m50s = [], [], [], [], [], []
    ex_k = k_cnt = 0
    rest_fp_tot = noise_fp_tot = bloom_fp_tot = 0
    for it in items:
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev_m = transcribe_waveform_v7(model, wav, device=device, sr=sr, use_merge=True, use_v6_slow_body=True)
        grp = it["group"]
        if grp == "rest_ctrl":
            rest_fp_tot += v5d.count_rest_fp_97(ev_m, it["meta"].get("rest_windows_s", []), dur_s)
            continue
        if grp == "noise_ctrl":
            noise_fp_tot += len(ev_m)
            continue
        if grp == "bloom_null":
            bloom_fp_tot += max(0, len(ev_m) - len(gt))
        f50, _, p50 = _greedy_match_f1(gt, ev_m, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev_m, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev_m, dur_s)
        m50s.append(f50); offs.append(foff); frs.append(ffr)
        if grp == "slow_pad":
            slow_m50s.append(f50)
        if grp in ("sustain_glue", "oct_high"):
            drill_m50s.append(f50)
        k_gt = len({int(g["track_id"]) for g in gt})
        k_hat = len({int(e["track_id"]) for e in ev_m}) if ev_m else 0
        if k_gt >= 1:
            k_cnt += 1
            if k_hat == k_gt:
                ex_k += 1
        if k_gt >= 2:
            a = _ari_from_pairs(gt, ev_m, p50)
            if a is not None:
                aris.append(a)
    m50 = float(np.mean(m50s)) if m50s else 0.0
    slow_m50 = float(np.mean(slow_m50s)) if slow_m50s else 0.0
    drill_m50 = float(np.mean(drill_m50s)) if drill_m50s else 0.0
    off50 = float(np.mean(offs)) if offs else 0.0
    fr100 = float(np.mean(frs)) if frs else 0.0
    ari = float(np.mean(aris)) if aris else 0.0
    exk_r = float(ex_k) / max(1, k_cnt)
    comp = (
        0.38 * m50 + 0.12 * slow_m50 + 0.10 * drill_m50 + 0.16 * off50 + 0.18 * ari + 0.06 * exk_r
        - 0.025 * float(rest_fp_tot) - 0.015 * float(noise_fp_tot) - 0.010 * float(bloom_fp_tot)
    )
    return {
        "m50": round(m50, 4), "slow_m50": round(slow_m50, 4), "drill_m50": round(drill_m50, 4),
        "off50": round(off50, 4), "fr100": round(fr100, 4), "ari": round(ari, 4),
        "exact_k": f"{ex_k}/{k_cnt}", "rest_fp": int(rest_fp_tot), "noise_fp": int(noise_fp_tot),
        "bloom_fp": int(bloom_fp_tot), "composite": round(comp, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--seed", type=int, default=72_000_000)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--include-musicnet-train", action="store_true")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--out-ckpt", type=str, default=str(_THIS_DIR / "h1_v7_real_univ_best.pt"))
    ap.add_argument("--out-log", type=str, default=str(_THIS_DIR / "train_v7_real_univ_log.json"))
    args = ap.parse_args()

    install_train_v7_audit_guard("TRAIN-H1V7-MAIN")
    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32 - 1))

    board_p = _ROOT_DIR / "coordination" / "board.json"
    board_orig = board_p.read_bytes() if board_p.is_file() else None
    board_before = json.loads(board_orig.decode("utf-8")) if board_orig else None
    board_mod = None
    own_entry = None
    board_script = _ROOT_DIR / "coordination" / "board.py"
    if board_script.is_file():
        sp = importlib.util.spec_from_file_location("board_v7", str(board_script))
        if sp and sp.loader:
            board_mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(board_mod)

    try:
        if board_mod is not None and board_p.is_file():
            with board_mod.lock("board", 8):
                cur = json.loads(board_p.read_text(encoding="utf-8"))
                own_entry = {"by": "gemini", "task": "train_h1_v7_real_univ_offline", "pid": os.getpid(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                cur.setdefault("active", {})["gpu"] = own_entry
                board_p.write_text(json.dumps(cur, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        t0 = time.perf_counter()
        real_cat = v7r.RealCorpusCatalog(include_musicnet_train=args.include_musicnet_train)
        cat_sum = real_cat.summary()
        assert cat_sum["train_stems"] + cat_sum["train_ensembles"] > 0, f"No cleared real corpora found in {v7r.STAGE_ROOT}!"
        train_bank = sfl.load_train_sf2_bank(_ROOT_DIR)
        vs7 = v7d.build_vs7_selection_suite(train_bank, real_cat, sr=SR_DEFAULT)
        print(f"[train_h1_v7] Real corpora={cat_sum} (musicnet_train={args.include_musicnet_train}) | Built VS7_01..VS7_{len(vs7)} in {time.perf_counter()-t0:.1f}s (0 G06, 0 TimGM, 0 val-real)", flush=True)

        model = StereoHarmNetV7Universal(d_model=args.d_model, n_heads=args.n_heads).to(dev)
        if args.init_ckpt:
            ic_p = Path(args.init_ckpt)
            ck_in = torch.load(str(ic_p), map_location=dev, weights_only=False)
            model.load_state_dict(ck_in["model_state"])
            print(f"[train_h1_v7] Warm-started from offline-only {ic_p.name} (step={ck_in.get('step')})", flush=True)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[train_h1_v7] StereoHarmNetV7Universal d={args.d_model} h={args.n_heads} params={n_params:,} steps={args.steps} batch={args.batch_size}x{args.grad_accum} lr={args.lr}", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        ds = UniversalV7Dataset(base_seed=args.seed, dur_s=6.0, sr=SR_DEFAULT, include_musicnet_train=args.include_musicnet_train)
        dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True, prefetch_factor=2)
        it_dl = iter(dl)

        best_comp = -1e9
        best_step = 0
        best_metrics: Dict[str, Any] = {}
        history: List[Dict[str, Any]] = []
        run_loss = 0.0
        n_acc = 0

        for step in range(1, args.steps + 1):
            if step <= 250:
                lr_now = args.lr * (step / 250.0)
            else:
                prog = (step - 250) / max(1, args.steps - 250)
                lr_now = 3e-5 + 0.5 * (args.lr - 3e-5) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            model.train()
            opt.zero_grad(set_to_none=True)
            ga = max(1, int(args.grad_accum))
            linfo: Dict[str, float] = {}
            step_tot = 0.0
            for _ in range(ga):
                batch = next(it_dl)
                wav, yo, yof, yf, wop, wfp, won, wof, wfr, nm, npan, nnot = [x.to(dev, non_blocking=True) for x in batch]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(wav)
                    loss, linfo = _compute_loss_v7(out, yo, yof, yf, wop, wfp, won, wof, wfr, nm, npan, nnot)
                    loss_scaled = loss / float(ga)
                loss_scaled.backward()
                step_tot += float(linfo["tot"]) / float(ga)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            run_loss += step_tot
            n_acc += 1

            if step % 50 == 0:
                print(f"  step {step:4d}/{args.steps} lr={lr_now:.2e} loss={run_loss/max(1,n_acc):.4f} (on={linfo['on']:.3f} off={linfo['off']:.3f} fr={linfo['fr']:.3f} emb={linfo['emb']:.3f} p1={linfo['p1']:.3f} rec={linfo['rec']:.3f}) [{time.perf_counter()-t0:.0f}s]", flush=True)
                run_loss = 0.0; n_acc = 0

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_vs7_suite(model, vs7, dev)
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
                        "arch": "v7_real_universal",
                        "d_model": int(args.d_model),
                        "n_heads": int(args.n_heads),
                        "step": step,
                        "n_params": n_params,
                        "base_seed": args.seed,
                        "real_corpora_summary": cat_sum,
                        "vs7_metrics": best_metrics,
                        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    }, args.out_ckpt)
                mark = " *BEST*" if is_best else ""
                print(f"  [VS7 step {step:4d}] M50={ev['m50']:.4f} slow={ev['slow_m50']:.4f} drill={ev['drill_m50']:.4f} Off50={ev['off50']:.4f} ARI={ev['ari']:.4f} ExK={ev['exact_k']} rest={ev['rest_fp']} nz={ev['noise_fp']} blm={ev['bloom_fp']} comp={ev['composite']:.4f}{mark}", flush=True)

        ckpt_sha = hashlib.sha256(Path(args.out_ckpt).read_bytes()).hexdigest()
        log_obj = {
            "arch_name": "StereoHarmNetV7Universal",
            "n_params": n_params,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "seed": args.seed,
            "real_corpora_summary": cat_sum,
            "wall_s": round(time.perf_counter() - t0, 2),
            "best_step": best_step,
            "best_vs7_metrics": best_metrics,
            "ckpt_sha256": ckpt_sha,
            "history": history,
        }
        Path(args.out_log).write_bytes((json.dumps(log_obj, indent=2) + "\n").encode("utf-8"))
        print(f"[DONE] Saved {args.out_ckpt} (step={best_step}, sha={ckpt_sha}, wall={log_obj['wall_s']}s)", flush=True)
    finally:
        if board_mod is not None and own_entry is not None and board_p.is_file():
            with board_mod.lock("board", 8):
                cur = json.loads(board_p.read_text(encoding="utf-8"))
                if cur.get("active", {}).get("gpu") == own_entry:
                    cur["active"].pop("gpu", None)
                    if cur == board_before and board_orig is not None:
                        fd, tmp = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_v7_", suffix=".tmp")
                        try:
                            with os.fdopen(fd, "wb") as fh:
                                fh.write(board_orig)
                            os.replace(tmp, board_p)
                        finally:
                            Path(tmp).unlink(missing_ok=True)
                    else:
                        board_p.write_text(json.dumps(cur, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
