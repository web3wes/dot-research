#!/usr/bin/env python3
"""Zero-Leak RTX 5070 Ti Trainer for `H1-StereoHarmNet v3` (`E105-R1..R6`).

Strictly pure-math training (`0` real audio, `0` VSTs, `0` banks, `0` benchmark reads, `0` blind files).
Evaluates ONLY `Selection Suite S01..S24` (seeds `19001..19024`) for checkpoint selection;
`Held-Out Synthetic Test Suite H01..H24` (`E105-R4`, seeds `99001..99024`) is NEVER imported or touched!
Acquires and restores `coordination/board.json` `gpu` lock atomically.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from stereo_frontend_v3 import HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT
from synth_lab_v3 import build_selection_suite_v3, generate_random_mix_v3
from h1_v3_model import StereoHarmNetV3, transcribe_waveform_v3

# Hard-negative harmonic ghost offsets (semitones) targeted by `E105-R6` (`-12, +12, +19, +24`)
HARM_GHOST_SHIFTS: Tuple[int, ...] = (-12, 12, 19, 24)


def _build_targets_v3(
    gt_notes: Sequence[Dict[str, Any]],
    n_frames: int,
    hop_s: float = HOP_S,
) -> Dict[str, np.ndarray]:
    """Build key-down onset, offset, frame, hard-negative harmonic weight, re-attack/slow weight, and track IDs."""
    y_on = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_off = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_fr = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    w_on = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_fr = np.ones((n_frames, N_KEYS), dtype=np.float32)
    # Track IDs at active frames (`0` = inactive, `1..5` = track id)
    y_tid = np.zeros((n_frames, N_KEYS), dtype=np.int16)
    # Store compact note list for note-level margin contrastive loss: `(f_on, f_off, ki, tid, pan_q)`
    note_rows: List[Tuple[int, int, int, int, float]] = []

    # Track previous active time per pitch to detect same-pitch re-articulations (`fn_sustain_glue` killer!)
    last_off_by_k: Dict[int, float] = {}
    sorted_gt = sorted(gt_notes, key=lambda g: (float(g["onset_s"]), int(g["pitch_midi"])))

    for g in sorted_gt:
        ki = int(g["pitch_midi"]) - MIDI_LO
        if not (0 <= ki < N_KEYS):
            continue
        t_on = float(g["onset_s"])
        t_off = float(g["offset_s"])
        atk_s = float(g.get("atk_s", 0.01))
        tid = int(g.get("track_id", 1))
        pan = float(g.get("pan", 0.0))

        f_on = max(0, min(n_frames - 1, int(round(t_on / hop_s))))
        f_off = max(f_on + 1, min(n_frames - 1, int(round(t_off / hop_s))))

        # Soft Gaussian target around exact MIDI key-down frame (`t_on`, `0 ms` lag!)
        y_on[f_on, ki] = 1.0
        if f_on - 1 >= 0:
            y_on[f_on - 1, ki] = max(y_on[f_on - 1, ki], 0.35)
        if f_on + 1 < n_frames:
            y_on[f_on + 1, ki] = max(y_on[f_on + 1, ki], 0.35)

        y_off[f_off, ki] = 1.0
        if f_off - 1 >= 0:
            y_off[f_off - 1, ki] = max(y_off[f_off - 1, ki], 0.35)
        if f_off + 1 < n_frames:
            y_off[f_off + 1, ki] = max(y_off[f_off + 1, ki], 0.35)

        y_fr[f_on : f_off + 1, ki] = 1.0
        y_tid[f_on : f_off + 1, ki] = tid

        # Boost onset weight for re-articulations (`<= 1.0 s` after prior note of same pitch) & slow attacks!
        boost = 1.0
        if ki in last_off_by_k and (t_on - last_off_by_k[ki]) <= 1.0:
            boost *= 2.0
        if atk_s >= 0.050:
            boost *= 1.8
        if boost > 1.0:
            w_on[max(0, f_on - 1) : min(n_frames, f_on + 2), ki] = np.maximum(
                w_on[max(0, f_on - 1) : min(n_frames, f_on + 2), ki], boost
            )
        last_off_by_k[ki] = max(last_off_by_k.get(ki, -9.0), t_off)
        note_rows.append((f_on, f_off, ki, tid, pan))

    # Hard-negative `2.5x` onset / `2.0x` frame penalty on non-active harmonic/sub-harmonic neighbors (`-12, +12, +19, +24`)
    active_mask = y_fr > 0.5
    if np.any(active_mask):
        for sh in HARM_GHOST_SHIFTS:
            if sh > 0:
                ghost = np.zeros_like(active_mask)
                ghost[:, sh:] = active_mask[:, :-sh]
            else:
                ghost = np.zeros_like(active_mask)
                ghost[:, :sh] = active_mask[:, -sh:]
            neg_ghost_fr = ghost & (~active_mask)
            neg_ghost_on = ghost & (y_on < 0.1)
            w_fr[neg_ghost_fr] = np.maximum(w_fr[neg_ghost_fr], 2.0)
            w_on[neg_ghost_on] = np.maximum(w_on[neg_ghost_on], 2.5)

    # Pad note table to fixed max `128` rows per clip for clean DataLoader collation
    max_n = 128
    n_keep = min(len(note_rows), max_n)
    note_mat = np.zeros((max_n, 4), dtype=np.int32)
    note_pan = np.zeros((max_n,), dtype=np.float32)
    for idx in range(n_keep):
        fn, ff, ki, tid, pan = note_rows[idx]
        note_mat[idx] = (fn, ff, ki, tid)
        note_pan[idx] = pan

    return {
        "y_on": y_on,
        "y_off": y_off,
        "y_fr": y_fr,
        "w_on": w_on,
        "w_fr": w_fr,
        "note_mat": note_mat,
        "note_pan": note_pan,
        "n_notes": np.int32(n_keep),
    }


class ProceduralMixDatasetV3(IterableDataset):
    """Infinite stream of strictly disjoint zero-leak `6.0 s` procedural mixes (`seed >= 8_000_000`)."""

    def __init__(self, base_seed: int = 8_000_000, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> None:
        super().__init__()
        self.base_seed = int(base_seed)
        self.dur_s = float(dur_s)
        self.sr = int(sr)
        self.n_frames = int(round(dur_s / HOP_S)) + 1

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        idx = wid
        while True:
            seed = self.base_seed + idx * 17 + 3
            idx += nw
            wav, gt, _ = generate_random_mix_v3(seed=seed, dur_s=self.dur_s, sr=self.sr)
            targs = _build_targets_v3(gt, self.n_frames, hop_s=HOP_S)
            yield (
                wav,
                targs["y_on"],
                targs["y_off"],
                targs["y_fr"],
                targs["w_on"],
                targs["w_fr"],
                targs["note_mat"],
                targs["note_pan"],
                targs["n_notes"],
            )


def _compute_loss_v3(
    out: Dict[str, torch.Tensor],
    y_on: torch.Tensor,
    y_off: torch.Tensor,
    y_fr: torch.Tensor,
    w_on: torch.Tensor,
    w_fr: torch.Tensor,
    note_mat: torch.Tensor,
    note_pan: torch.Tensor,
    n_notes: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    T = min(int(out["onset_logit"].shape[1]), int(y_on.shape[1]))
    on_l = out["onset_logit"][:, :T]
    off_l = out["offset_logit"][:, :T]
    fr_l = out["frame_logit"][:, :T]
    emb = out["track_emb"][:, :T]

    y_on = y_on[:, :T]
    y_off = y_off[:, :T]
    y_fr = y_fr[:, :T]
    w_on = w_on[:, :T]
    w_fr = w_fr[:, :T]

    # Weighted BCE with positive-class balancing + hard-negative harmonic ghost / re-attack / slow-attack weights
    pw_on = torch.where(y_on >= 0.5, torch.full_like(y_on, 12.0), torch.ones_like(y_on))
    l_on = (F.binary_cross_entropy_with_logits(on_l, y_on, reduction="none") * pw_on * w_on).mean()

    pw_off = torch.where(y_off >= 0.5, torch.full_like(y_off, 10.0), torch.ones_like(y_off))
    l_off = (F.binary_cross_entropy_with_logits(off_l, y_off, reduction="none") * pw_off).mean()

    pw_fr = torch.where(y_fr >= 0.5, torch.full_like(y_fr, 3.0), torch.ones_like(y_fr))
    l_fr = (F.binary_cross_entropy_with_logits(fr_l, y_fr, reduction="none") * pw_fr * w_fr).mean()

    # Compact Margin Contrastive Note-Level Track Embedding Loss (pulls intra -> >=0.90, pushes inter -> <=0.15!)
    B = int(emb.shape[0])
    emb_losses: List[torch.Tensor] = []
    for b in range(B):
        nn_b = int(n_notes[b].item())
        if nn_b < 2:
            continue
        nm = note_mat[b, :nn_b]  # (N, 4): f_on, f_off, ki, tid
        pans = note_pan[b, :nn_b]
        n_vecs: List[torch.Tensor] = []
        tids_b: List[int] = []
        pans_b: List[float] = []
        for i in range(nn_b):
            f0 = max(0, min(T - 1, int(nm[i, 0].item())))
            f1 = max(f0 + 1, min(T, int(nm[i, 1].item()) + 1))
            ki = int(nm[i, 2].item())
            v = emb[b, f0:f1, ki, :].mean(dim=0)
            v = F.normalize(v, p=2.0, dim=0, eps=1e-6)
            n_vecs.append(v)
            tids_b.append(int(nm[i, 3].item()))
            pans_b.append(float(pans[i].item()))
        E = torch.stack(n_vecs, dim=0)  # (N, D_emb)
        sim = torch.matmul(E, E.t())    # (N, N) in [-1, +1]
        tid_t = torch.tensor(tids_b, device=emb.device, dtype=torch.long)
        pan_t = torch.tensor(pans_b, device=emb.device, dtype=torch.float32)
        same = (tid_t.unsqueeze(1) == tid_t.unsqueeze(0))
        eye = torch.eye(nn_b, device=emb.device, dtype=torch.bool)
        pos_m = same & (~eye)
        neg_m = (~same)
        loss_b = torch.tensor(0.0, device=emb.device)
        if bool(pos_m.any()):
            loss_b = loss_b + F.relu(0.90 - sim[pos_m]).pow(2).mean()
        if bool(neg_m.any()):
            # 2.0x hard-negative emphasis on tight-pan inter-track pairs (`|d_pan| < 0.15`)!
            dp = torch.abs(pan_t.unsqueeze(1) - pan_t.unsqueeze(0))
            w_neg = torch.where(dp < 0.15, torch.full_like(dp, 2.0), torch.ones_like(dp))
            loss_b = loss_b + (F.relu(sim[neg_m] - 0.15).pow(2) * w_neg[neg_m]).mean()
        emb_losses.append(loss_b)

    l_emb = torch.stack(emb_losses).mean() if emb_losses else torch.tensor(0.0, device=emb.device)
    tot = 1.6 * l_on + 0.8 * l_off + 1.0 * l_fr + 0.65 * l_emb
    return tot, {
        "tot": float(tot.item()),
        "on": float(l_on.item()),
        "off": float(l_off.item()),
        "fr": float(l_fr.item()),
        "emb": float(l_emb.item()),
    }


def _greedy_match_f1(
    gt: Sequence[Dict[str, Any]],
    pred: Sequence[Dict[str, Any]],
    tol_s: float = 0.050,
    check_off: bool = False,
) -> Tuple[float, int, List[Tuple[int, int]]]:
    if not gt and not pred:
        return 1.0, 0, []
    if not gt or not pred:
        return 0.0, 0, []
    cand: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt):
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        goff = float(g["offset_s"])
        gdur = max(0.04, goff - gon)
        off_tol = max(0.050, 0.20 * gdur)
        for pi, p in enumerate(pred):
            if int(p["pitch_midi"]) != gp:
                continue
            dt = abs(float(p["onset_s"]) - gon)
            if dt > tol_s:
                continue
            if check_off and abs(float(p["offset_s"]) - goff) > off_tol:
                continue
            cand.append((dt, gi, pi))
    cand.sort(key=lambda x: x[0])
    ug, up = set(), set()
    pairs: List[Tuple[int, int]] = []
    for _, gi, pi in cand:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
            pairs.append((gi, pi))
    tp = len(pairs)
    f1 = (2.0 * tp) / float(len(gt) + len(pred))
    return f1, tp, pairs


def _frame_f1_100ms(gt: Sequence[Dict[str, Any]], pred: Sequence[Dict[str, Any]], dur_s: float) -> float:
    n_f = max(1, int(math.ceil(dur_s / 0.10)))
    g_m = np.zeros((n_f, N_KEYS), dtype=bool)
    p_m = np.zeros((n_f, N_KEYS), dtype=bool)
    for arr, lst in ((g_m, gt), (p_m, pred)):
        for n in lst:
            ki = int(n["pitch_midi"]) - MIDI_LO
            if 0 <= ki < N_KEYS:
                i0 = max(0, int(math.floor(float(n["onset_s"]) / 0.10)))
                i1 = min(n_f, max(i0 + 1, int(math.ceil(float(n["offset_s"]) / 0.10))))
                arr[i0:i1, ki] = True
    tp = int(np.sum(g_m & p_m))
    tot = int(np.sum(g_m) + np.sum(p_m))
    return (2.0 * tp / tot) if tot > 0 else 1.0


def _ari_from_pairs(gt: Sequence[Dict[str, Any]], pred: Sequence[Dict[str, Any]], pairs: Sequence[Tuple[int, int]]) -> Optional[float]:
    if len(pairs) < 2:
        return None
    gt_lbls = [int(gt[gi]["track_id"]) for gi, _ in pairs]
    pr_lbls = [int(pred[pi]["track_id"]) for _, pi in pairs]
    if len(set(gt_lbls)) <= 1 and len(set(pr_lbls)) <= 1:
        return 1.0
    # Exact Adjusted Rand Index
    g_map = {v: i for i, v in enumerate(sorted(set(gt_lbls)))}
    p_map = {v: i for i, v in enumerate(sorted(set(pr_lbls)))}
    cont = np.zeros((len(g_map), len(p_map)), dtype=np.float64)
    for g, p in zip(gt_lbls, pr_lbls):
        cont[g_map[g], p_map[p]] += 1.0
    comb2 = lambda x: x * (x - 1.0) / 2.0
    sum_c = float(np.sum(comb2(cont)))
    sum_a = float(np.sum(comb2(np.sum(cont, axis=1))))
    sum_b = float(np.sum(comb2(np.sum(cont, axis=0))))
    n_tot = float(len(pairs))
    exp_idx = (sum_a * sum_b) / max(comb2(n_tot), 1.0)
    max_idx = 0.5 * (sum_a + sum_b)
    if abs(max_idx - exp_idx) < 1e-12:
        return 1.0 if abs(sum_c - exp_idx) < 1e-12 else 0.0
    return float((sum_c - exp_idx) / (max_idx - exp_idx))


def _check_r1_invariants(evs: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
    ov = sh = np_d = 0
    by_p: Dict[int, List[Dict[str, Any]]] = {}
    for e in evs:
        dur = round(float(e["offset_s"]) - float(e["onset_s"]), 4)
        if dur <= 0.0:
            np_d += 1
        elif dur < 0.040 - 1e-9:
            sh += 1
        by_p.setdefault(int(e["pitch_midi"]), []).append(e)
    for lst in by_p.values():
        lst.sort(key=lambda x: float(x["onset_s"]))
        for a, b in zip(lst, lst[1:]):
            if float(a["offset_s"]) > float(b["onset_s"]) + 1e-9:
                ov += 1
    return ov, sh, np_d


@torch.no_grad()
def evaluate_suite_v3(
    model: StereoHarmNetV3,
    suite: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate a 24-clip synthetic suite (`Selection` or `Held-Out`) reporting `R1` & `R2` contrasts."""
    model.eval()
    m50s, offs, frs = [], [], []
    ari_m_list, ari_r_list = [], []
    exk_m = exk_r = n_k_eval = 0
    sum_k_m = sum_k_r = sum_k_gt = 0
    lags_ms: List[float] = []
    tot_ov = tot_sh = tot_np = 0
    per_clip: Dict[str, Any] = {}

    for c in suite:
        cid = c["clip_id"]
        wav = c["wav"]
        gt = c["gt"]
        sr = int(c["sr"])
        k_gt = int(c["k_gt"])
        dur_s = float(wav.shape[0]) / float(sr)

        ev_m, ev_r = transcribe_waveform_v3(model, wav, device=device, sr=sr, return_both_clust=True)
        ov, sh, npd = _check_r1_invariants(ev_m)
        tot_ov += ov
        tot_sh += sh
        tot_np += npd

        f50, tp50, pairs50 = _greedy_match_f1(gt, ev_m, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev_m, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev_m, dur_s)
        m50s.append(f50)
        offs.append(foff)
        frs.append(ffr)
        for gi, pi in pairs50:
            lags_ms.append((float(ev_m[pi]["onset_s"]) - float(gt[gi]["onset_s"])) * 1000.0)

        km = len({int(e["track_id"]) for e in ev_m})
        kr = len({int(e["track_id"]) for e in ev_r})
        if k_gt >= 1:
            n_k_eval += 1
            sum_k_m += km
            sum_k_r += kr
            sum_k_gt += k_gt
            if km == k_gt:
                exk_m += 1
            if kr == k_gt:
                exk_r += 1
        if k_gt >= 2:
            am = _ari_from_pairs(gt, ev_m, pairs50)
            ar = _ari_from_pairs(gt, ev_r, pairs50)
            if am is not None:
                ari_m_list.append(am)
            if ar is not None:
                ari_r_list.append(ar)
        per_clip[cid] = {"m50": round(f50, 4), "off50": round(foff, 4), "fr100": round(ffr, 4), "k_m": km, "k_r": kr, "k_gt": k_gt}

    m50_mean = float(np.mean(m50s))
    off_mean = float(np.mean(offs))
    fr_mean = float(np.mean(frs))
    ari_m = float(np.mean(ari_m_list)) if ari_m_list else 0.0
    ari_r = float(np.mean(ari_r_list)) if ari_r_list else 0.0
    exk_m_rate = float(exk_m) / max(n_k_eval, 1)
    exk_r_rate = float(exk_r) / max(n_k_eval, 1)
    comp = 0.45 * m50_mean + 0.20 * off_mean + 0.15 * fr_mean + 0.12 * ari_m + 0.08 * exk_m_rate
    return {
        "m50": round(m50_mean, 4),
        "off50": round(off_mean, 4),
        "fr100": round(fr_mean, 4),
        "ari_merged": round(ari_m, 4),
        "ari_raw": round(ari_r, 4),
        "exact_k_merged": f"{exk_m}/{n_k_eval}",
        "exact_k_raw": f"{exk_r}/{n_k_eval}",
        "oversplit_merged": round(sum_k_m / max(sum_k_gt, 1), 3),
        "oversplit_raw": round(sum_k_r / max(sum_k_gt, 1), 3),
        "med_abs_lag_ms": round(float(np.median(np.abs(lags_ms))), 2) if lags_ms else 0.0,
        "med_signed_lag_ms": round(float(np.median(lags_ms)), 2) if lags_ms else 0.0,
        "r1_ov_sh_np": [tot_ov, tot_sh, tot_np],
        "composite": round(comp, 4),
        "per_clip": per_clip,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--base-seed", type=int, default=8_000_000)
    ap.add_argument("--out-ckpt", type=str, default=str(Path(_THIS_DIR) / "h1_v3_best.pt"))
    ap.add_argument("--log-file", type=str, default=str(Path(_THIS_DIR) / "train_h1_v3_log.jsonl"))
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected RTX 5070 Ti CUDA GPU for v3 training!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Atomic `coordination/board.json` GPU lock reservation (restores verbatim in finally!)
    root = Path(_THIS_DIR).parents[3]
    board_p = root / "coordination" / "board.json"
    board_orig: Optional[bytes] = None
    board_before: Optional[Dict[str, Any]] = None
    board_own: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()

    try:
        if board_p.is_file():
            sp = importlib.util.spec_from_file_location("coord_board_v3", str(root / "coordination" / "board.py"))
            assert sp is not None and sp.loader is not None
            bmod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(bmod)
            with bmod.transaction() as bd:
                if "gpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json gpu slot occupied: {bd['active']['gpu']}")
                board_orig = board_p.read_bytes()
                board_before = copy.deepcopy(bd)
                board_stack.enter_context(bmod.lock("gpu"))
                board_own = {"agent": "gemini", "task": "train_h1_v3", "pid": os.getpid()}
                bd["active"]["gpu"] = dict(board_own)

        print(f"[train_h1_v3] Building Selection Suite S01..S24 (H01..H24 strictly untouched!)...", flush=True)
        sel_suite = build_selection_suite_v3()
        print(f"[train_h1_v3] S01..S24 ready ({len(sel_suite)} clips, {sum(len(c['gt']) for c in sel_suite)} notes)", flush=True)

        model = StereoHarmNetV3().to(device)
        n_par = sum(p.numel() for p in model.parameters())
        print(f"[train_h1_v3] StereoHarmNetV3 params={n_par:,} ({n_par/1e6:.2f}M), steps={args.steps}, eff_batch={args.batch_size * args.grad_accum} x 6.0s", flush=True)

        start_step = 0
        best_comp = -1.0
        if args.resume and Path(args.resume).is_file():
            ck = torch.load(args.resume, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state"])
            start_step = int(ck.get("step", 0))
            best_comp = float(ck.get("best_comp", -1.0))
            print(f"[train_h1_v3] Resumed from {args.resume} at step {start_step} (best_comp={best_comp:.4f})", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        warmup = 150
        def lr_fn(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, args.steps - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        for _ in range(start_step):
            sched.step()

        ds = ProceduralMixDatasetV3(base_seed=args.base_seed + start_step * 97, dur_s=6.0, sr=SR_DEFAULT)
        loader = DataLoader(
            ds, batch_size=args.batch_size, num_workers=args.workers,
            pin_memory=True, prefetch_factor=2 if args.workers > 0 else None,
            persistent_workers=(args.workers > 0),
        )
        it_dl = iter(loader)

        t_start = time.perf_counter()
        log_p = Path(args.log_file)
        out_p = Path(args.out_ckpt)
        last_p = out_p.with_name(out_p.stem + "_last.pt")

        running = {"tot": 0.0, "on": 0.0, "off": 0.0, "fr": 0.0, "emb": 0.0}
        n_acc = 0

        for step in range(start_step + 1, args.steps + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            step_m = {"tot": 0.0, "on": 0.0, "off": 0.0, "fr": 0.0, "emb": 0.0}
            for _ in range(args.grad_accum):
                wav_b, yon_b, yoff_b, yfr_b, won_b, wfr_b, nmat_b, npan_b, nn_b = next(it_dl)
                wav_b = wav_b.to(device, non_blocking=True)
                yon_b = yon_b.to(device, non_blocking=True)
                yoff_b = yoff_b.to(device, non_blocking=True)
                yfr_b = yfr_b.to(device, non_blocking=True)
                won_b = won_b.to(device, non_blocking=True)
                wfr_b = wfr_b.to(device, non_blocking=True)
                nmat_b = nmat_b.to(device, non_blocking=True)
                npan_b = npan_b.to(device, non_blocking=True)
                nn_b = nn_b.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    xs, xa, _ = model.frontend.extract(wav_b)
                    out = model.forward_features(xs, xa)
                    loss, m_d = _compute_loss_v3(out, yon_b, yoff_b, yfr_b, won_b, wfr_b, nmat_b, npan_b, nn_b)
                    loss_sc = loss / float(args.grad_accum)
                loss_sc.backward()
                for k in step_m:
                    step_m[k] += m_d[k] / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            for k in running:
                running[k] += step_m[k]
            n_acc += 1

            if step % 50 == 0 or step in (1, 5):
                el = time.perf_counter() - t_start
                s_per = el / max(1, step - start_step)
                eta_m = (args.steps - step) * s_per / 60.0
                avg = {k: round(running[k] / max(n_acc, 1), 4) for k in running}
                vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                print(
                    f"[step {step:4d}/{args.steps}] lr={sched.get_last_lr()[0]:.2e} "
                    f"tot={avg['tot']:.4f} (on={avg['on']:.4f} off={avg['off']:.4f} fr={avg['fr']:.4f} emb={avg['emb']:.4f}) "
                    f"| vram={vram_gb:.2f}GB {s_per:.2f}s/st ETA={eta_m:.1f}m",
                    flush=True,
                )
                running = {k: 0.0 for k in running}
                n_acc = 0

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_suite_v3(model, sel_suite, device=device)
                assert ev["r1_ov_sh_np"] == [0, 0, 0], f"E105-R1 violation during eval: {ev['r1_ov_sh_np']}"
                is_best = ev["composite"] > best_comp
                if is_best:
                    best_comp = ev["composite"]
                    torch.save({
                        "model_state": model.state_dict(),
                        "step": step,
                        "best_comp": best_comp,
                        "sel_eval": ev,
                        "arch": {"d_model": model.d_model, "n_heads": model.n_heads, "n_emb_sym": model.n_emb_sym, "n_emb_anti": model.n_emb_anti},
                    }, out_p)
                torch.save({
                    "model_state": model.state_dict(),
                    "step": step,
                    "best_comp": best_comp,
                    "sel_eval": ev,
                    "arch": {"d_model": model.d_model, "n_heads": model.n_heads, "n_emb_sym": model.n_emb_sym, "n_emb_anti": model.n_emb_anti},
                }, last_p)

                rec = {
                    "step": step,
                    "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                    "is_best": is_best,
                    **{k: v for k, v in ev.items() if k != "per_clip"},
                }
                with log_p.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(
                    f"  >>> S01..S24 EVAL @ step {step}: M50={ev['m50']:.4f} Off50={ev['off50']:.4f} Fr100={ev['fr100']:.4f} "
                    f"| ARI mrg={ev['ari_merged']:.4f} (raw={ev['ari_raw']:.4f}) ExK mrg={ev['exact_k_merged']} (raw={ev['exact_k_raw']}) "
                    f"| lag={ev['med_signed_lag_ms']:+.1f}ms (abs={ev['med_abs_lag_ms']:.1f}ms) R1={ev['r1_ov_sh_np']} "
                    f"| comp={ev['composite']:.4f} {'[NEW BEST!]' if is_best else ''}",
                    flush=True,
                )

        print(f"[train_h1_v3] DONE in {(time.perf_counter() - t_start)/60.0:.2f} min! best_comp={best_comp:.4f} saved -> {out_p}", flush=True)
    finally:
        if bmod is not None and board_orig is not None:
            try:
                with bmod.transaction() as bd:
                    if bd.get("active", {}).get("gpu") == board_own:
                        bd["active"].pop("gpu", None)
                if bd == board_before:
                    board_p.write_bytes(board_orig)
            finally:
                board_stack.close()


if __name__ == "__main__":
    main()
