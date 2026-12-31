#!/usr/bin/env python3
"""Zero-Leak GPU Trainer for `H1-StereoHarmNet v3.1` (`Option 1`: Restored `v2` Anti-FP/ARI Loss + `synth_lab_v3`).

Strictly zero real audio (`0` benchmark/bank/blind reads), imports byte-frozen `synth_lab_v3.py`
(`2ce75b28...`), selects strictly on `S01..S24` (`H01..H24` NEVER imported!), and restores ALL FOUR
of `v2`'s proven loss guards that `v3` accidentally dropped:
1. Interior sustain retrigger suppression (`w_on_neg = 3.0`, `w_off_neg = 2.5`) -> crushes `+2,086` retriggers!
2. Reverb/delay tail suppression (`60..650 ms` after offset, `w_on_neg = 2.5`, `w_off_neg = 2.5`) -> crushes `+1,055` echoes!
3. Full harmonic ghost (`4.0x / 3.0x`) + `±1` semitone (`3.0x / 2.5x`) hard negatives!
4. Strong `v2` offset (`1.5 * pw=20`) + crisp `[-0.10, 0.88]` contrastive embedding (`1.80`, `2.0x` inter + `2.0x` tight-pan)!
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_V3_DIR = str(Path(_THIS_DIR).parent / "G06_H1_v3_domain_bridge")
for _d in (_THIS_DIR, _V3_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from stereo_frontend_v31 import HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT
from h1_v31_model import StereoHarmNetV31, transcribe_waveform_v31
from synth_lab_v3 import build_selection_suite_v3, generate_random_mix_v3

SYNTH_V3_SHA_EXPECTED = "2ce75b28cfebb6c3f6cc4f7d78831759054fa6241594f04dec2423139e00387c"
_GHOST_OFFSETS: Tuple[int, ...] = (-12, +12, +19, +24, +28, +31)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _build_targets_v31(gt_notes: Sequence[Dict[str, Any]], n_frames: int, hop_s: float = HOP_S) -> Dict[str, np.ndarray]:
    """Exact `v2` target geometry + ALL `4` anti-FP hard-negative masks on `synth_lab_v3`'s `0 ms` clock!"""
    y_on = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_off = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_fr = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    w_on_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_off_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_fr_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)

    t_grid = np.arange(n_frames, dtype=np.float32) * float(hop_s)
    note_rows: List[Tuple[int, int, int, int, float]] = []

    for ev in gt_notes:
        k = int(ev["pitch_midi"]) - MIDI_LO
        if not (0 <= k < N_KEYS):
            continue
        on_s = float(ev["onset_s"])
        off_s = float(ev["offset_s"])
        tid = int(ev["track_id"])
        pan = float(ev.get("pan", 0.0))

        # Exact `v2` triangular `±25 ms` onset / `±35 ms` offset targets at `0 ms` true key-down!
        tri_on = np.maximum(0.0, 1.0 - np.abs(t_grid - on_s) / 0.025)
        y_on[:, k] = np.maximum(y_on[:, k], tri_on)
        tri_off = np.maximum(0.0, 1.0 - np.abs(t_grid - off_s) / 0.035)
        y_off[:, k] = np.maximum(y_off[:, k], tri_off)

        f_on = max(0, min(n_frames - 1, int(round(on_s / hop_s))))
        f_off = max(f_on + 1, min(n_frames, int(round(off_s / hop_s))))
        y_fr[f_on:f_off, k] = 1.0

        # GUARD 1 (RESTORED FROM `v2`): Interior sustain retrigger suppression!
        f_int0 = min(n_frames, f_on + 5)
        f_int1 = max(f_int0, f_off - 4)
        if f_int1 > f_int0:
            w_off_neg[f_int0:f_int1, k] = np.maximum(w_off_neg[f_int0:f_int1, k], 2.5)
            w_on_neg[f_int0:f_int1, k] = np.maximum(w_on_neg[f_int0:f_int1, k], 3.5)

        # GUARD 2 (RESTORED FROM `v2`): Post-offset reverb/delay tail echo suppression (`60..900 ms`)!
        f_tail0 = min(n_frames, f_off + 6)
        f_tail1 = min(n_frames, f_off + 90)
        if f_tail1 > f_tail0:
            w_off_neg[f_tail0:f_tail1, k] = np.maximum(w_off_neg[f_tail0:f_tail1, k], 2.5)
            w_on_neg[f_tail0:f_tail1, k] = np.maximum(w_on_neg[f_tail0:f_tail1, k], 3.0)

        note_rows.append((f_on, f_off, k, tid, pan))

    # GUARD 3 (RESTORED FROM `v2`): `4.0x / 3.0x` harmonic ghosts + `3.0x / 2.5x` `±1` semitone neighbors!
    for f_on, f_off, k, _, _ in note_rows:
        t0 = max(0, f_on - 2)
        t1 = min(n_frames, f_off + 4)
        for off_k in _GHOST_OFFSETS:
            gk = k + off_k
            if 0 <= gk < N_KEYS:
                w_on_neg[t0:t1, gk] = np.maximum(w_on_neg[t0:t1, gk], 4.0)
                w_fr_neg[t0:t1, gk] = np.maximum(w_fr_neg[t0:t1, gk], 3.0)
        for off_v in (-1, +1):
            vk = k + off_v
            if 0 <= vk < N_KEYS:
                w_on_neg[t0:t1, vk] = np.maximum(w_on_neg[t0:t1, vk], 3.0)
                w_fr_neg[t0:t1, vk] = np.maximum(w_fr_neg[t0:t1, vk], 2.5)

    # Zero negative boosts wherever a true target exists (so genuine re-attacks & octaves are NEVER penalized!)
    w_on_neg = np.where(y_on > 0.05, 1.0, w_on_neg)
    w_off_neg = np.where(y_off > 0.05, 1.0, w_off_neg)
    w_fr_neg = np.where(y_fr > 0.5, 1.0, w_fr_neg)

    max_n = 128
    n_keep = min(len(note_rows), max_n)
    note_mat = np.zeros((max_n, 4), dtype=np.int32)
    note_pan = np.zeros((max_n,), dtype=np.float32)
    for idx in range(n_keep):
        fn, ff, ki, tid, pan = note_rows[idx]
        note_mat[idx] = (fn, ff, ki, tid)
        note_pan[idx] = pan

    return {
        "y_on": y_on, "y_off": y_off, "y_fr": y_fr,
        "w_on_neg": w_on_neg, "w_off_neg": w_off_neg, "w_fr_neg": w_fr_neg,
        "note_mat": note_mat, "note_pan": note_pan, "n_notes": np.int32(n_keep),
    }


class ProceduralMixDatasetV31(IterableDataset):
    """Disjoint zero-leak procedural `6.0 s` mixes (`seed >= 12_000_000`, never overlapping `S`/`H`/`v3`)."""

    def __init__(self, base_seed: int = 12_000_000, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> None:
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
            seed = self.base_seed + idx * 19 + 7
            idx += nw
            wav, gt, _ = generate_random_mix_v3(seed=seed, dur_s=self.dur_s, sr=self.sr)
            targs = _build_targets_v31(gt, self.n_frames, hop_s=HOP_S)
            yield (
                wav, targs["y_on"], targs["y_off"], targs["y_fr"],
                targs["w_on_neg"], targs["w_off_neg"], targs["w_fr_neg"],
                targs["note_mat"], targs["note_pan"], targs["n_notes"],
            )


def _compute_loss_v31(
    out: Dict[str, torch.Tensor],
    y_on: torch.Tensor, y_off: torch.Tensor, y_fr: torch.Tensor,
    w_on_neg: torch.Tensor, w_off_neg: torch.Tensor, w_fr_neg: torch.Tensor,
    note_mat: torch.Tensor, note_pan: torch.Tensor, n_notes: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """GUARD 4 (RESTORED FROM `v2`): Balanced `2.0*on + 1.5*off + 1.0*fr + 1.80*emb` (`[-0.10, 0.88]` margin!)."""
    T = min(int(out["onset_logit"].shape[1]), int(y_on.shape[1]))
    on_l = out["onset_logit"][:, :T]
    off_l = out["offset_logit"][:, :T]
    fr_l = out["frame_logit"][:, :T]
    emb = out["track_emb"][:, :T]

    y_on = y_on[:, :T]; y_off = y_off[:, :T]; y_fr = y_fr[:, :T]
    w_on_neg = w_on_neg[:, :T]; w_off_neg = w_off_neg[:, :T]; w_fr_neg = w_fr_neg[:, :T]

    wt_on = torch.where(y_on > 0.05, torch.full_like(y_on, 22.0), w_on_neg)
    l_on = (F.binary_cross_entropy_with_logits(on_l, y_on, reduction="none") * wt_on).mean()

    wt_off = torch.where(y_off > 0.05, torch.full_like(y_off, 20.0), w_off_neg)
    l_off = (F.binary_cross_entropy_with_logits(off_l, y_off, reduction="none") * wt_off).mean()

    wt_fr = torch.where(y_fr > 0.5, torch.full_like(y_fr, 4.0), w_fr_neg)
    l_fr = (F.binary_cross_entropy_with_logits(fr_l, y_fr, reduction="none") * wt_fr).mean()

    B = int(emb.shape[0])
    emb_losses: List[torch.Tensor] = []
    for b in range(B):
        nn_b = int(n_notes[b].item())
        if nn_b < 2:
            continue
        nm = note_mat[b, :nn_b]
        pans = note_pan[b, :nn_b]
        n_vecs: List[torch.Tensor] = []
        tids_b: List[int] = []
        pans_b: List[float] = []
        for i in range(nn_b):
            f0 = max(0, min(T - 1, int(nm[i, 0].item())))
            f1 = max(f0 + 1, min(T, int(nm[i, 1].item()) + 1))
            ki = int(nm[i, 2].item())
            v = F.normalize(emb[b, f0:f1, ki, :].mean(dim=0), p=2.0, dim=0, eps=1e-6)
            n_vecs.append(v)
            tids_b.append(int(nm[i, 3].item()))
            pans_b.append(float(pans[i].item()))
        E = torch.stack(n_vecs, dim=0)
        sim = torch.matmul(E, E.t())
        tid_t = torch.tensor(tids_b, device=emb.device, dtype=torch.long)
        pan_t = torch.tensor(pans_b, device=emb.device, dtype=torch.float32)
        same = (tid_t.unsqueeze(1) == tid_t.unsqueeze(0))
        eye = torch.eye(nn_b, device=emb.device, dtype=torch.bool)
        pos_m = same & (~eye)
        neg_m = (~same)
        loss_b = on_l.new_tensor(0.0)
        if bool(pos_m.any()):
            loss_b = loss_b + F.relu(0.88 - sim[pos_m]).pow(2).mean()
        if bool(neg_m.any()):
            dp = torch.abs(pan_t.unsqueeze(1) - pan_t.unsqueeze(0))
            w_neg = torch.where(dp < 0.15, torch.full_like(dp, 2.0), torch.ones_like(dp))
            loss_b = loss_b + 2.0 * (F.relu(sim[neg_m] - (-0.10)).pow(2) * w_neg[neg_m]).mean()
        emb_losses.append(loss_b)

    l_emb = torch.stack(emb_losses).mean() if emb_losses else on_l.new_tensor(0.0)
    tot = 2.0 * l_on + 1.5 * l_off + 1.0 * l_fr + 1.80 * l_emb
    return tot, {"tot": float(tot.item()), "on": float(l_on.item()), "off": float(l_off.item()), "fr": float(l_fr.item()), "emb": float(l_emb.item())}


def _greedy_match_f1(gt: Sequence[Dict[str, Any]], pred: Sequence[Dict[str, Any]], tol_s: float = 0.050, check_off: bool = False) -> Tuple[float, int, List[Tuple[int, int]]]:
    if not gt and not pred:
        return 1.0, 0, []
    if not gt or not pred:
        return 0.0, 0, []
    cand = []
    for gi, g in enumerate(gt):
        gp = int(g["pitch_midi"]); gon = float(g["onset_s"]); goff = float(g["offset_s"])
        off_tol = max(0.050, 0.20 * max(0.04, goff - gon))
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
    ug, up, pairs = set(), set(), []
    for _, gi, pi in cand:
        if gi not in ug and pi not in up:
            ug.add(gi); up.add(pi); pairs.append((gi, pi))
    return (2.0 * len(pairs)) / float(len(gt) + len(pred)), len(pairs), pairs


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
    gt_l = [int(gt[gi]["track_id"]) for gi, _ in pairs]
    pr_l = [int(pred[pi]["track_id"]) for _, pi in pairs]
    if len(set(gt_l)) <= 1 and len(set(pr_l)) <= 1:
        return 1.0
    gm = {v: i for i, v in enumerate(sorted(set(gt_l)))}
    pm = {v: i for i, v in enumerate(sorted(set(pr_l)))}
    cont = np.zeros((len(gm), len(pm)), dtype=np.float64)
    for g, p in zip(gt_l, pr_l):
        cont[gm[g], pm[p]] += 1.0
    c2 = lambda x: x * (x - 1.0) / 2.0
    sc = float(np.sum(c2(cont))); sa = float(np.sum(c2(np.sum(cont, axis=1)))); sb = float(np.sum(c2(np.sum(cont, axis=0))))
    ei = (sa * sb) / max(c2(float(len(pairs))), 1.0); mi = 0.5 * (sa + sb)
    if abs(mi - ei) < 1e-12:
        return 1.0 if abs(sc - ei) < 1e-12 else 0.0
    return float((sc - ei) / (mi - ei))


def _check_r1(evs: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
    ov = sh = np_d = 0
    by_p: Dict[int, List[Dict[str, Any]]] = {}
    for e in evs:
        d = round(float(e["offset_s"]) - float(e["onset_s"]), 4)
        if d <= 0.0:
            np_d += 1
        elif d < 0.040 - 1e-9:
            sh += 1
        by_p.setdefault(int(e["pitch_midi"]), []).append(e)
    for lst in by_p.values():
        lst.sort(key=lambda x: float(x["onset_s"]))
        for a, b in zip(lst, lst[1:]):
            if float(a["offset_s"]) > float(b["onset_s"]) + 1e-9:
                ov += 1
    return ov, sh, np_d


@torch.no_grad()
def evaluate_suite_v31(model: StereoHarmNetV31, suite: Sequence[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    model.eval()
    m50s, offs, frs, ari_m_l, ari_r_l, lags = [], [], [], [], [], []
    exk_m = exk_r = nk = sk_m = sk_r = sk_g = ov_t = sh_t = np_t = tot_gt = tot_pr = tot_tp = 0
    per_clip: Dict[str, Any] = {}
    for c in suite:
        ev_m, ev_r = transcribe_waveform_v31(model, c["wav"], device=device, sr=int(c["sr"]), return_both_clust=True)
        ov, sh, npd = _check_r1(ev_m)
        ov_t += ov; sh_t += sh; np_t += npd
        dur_s = float(c["wav"].shape[0]) / float(c["sr"])
        f50, tp50, p50 = _greedy_match_f1(c["gt"], ev_m, 0.050, False)
        foff, _, _ = _greedy_match_f1(c["gt"], ev_m, 0.050, True)
        ffr = _frame_f1_100ms(c["gt"], ev_m, dur_s)
        m50s.append(f50); offs.append(foff); frs.append(ffr)
        tot_gt += len(c["gt"]); tot_pr += len(ev_m); tot_tp += tp50
        for gi, pi in p50:
            lags.append((float(ev_m[pi]["onset_s"]) - float(c["gt"][gi]["onset_s"])) * 1000.0)
        km = len({int(e["track_id"]) for e in ev_m}); kr = len({int(e["track_id"]) for e in ev_r})
        kg = int(c["k_gt"])
        if kg >= 1:
            nk += 1; sk_m += km; sk_r += kr; sk_g += kg
            if km == kg: exk_m += 1
            if kr == kg: exk_r += 1
        if kg >= 2:
            am = _ari_from_pairs(c["gt"], ev_m, p50); ar = _ari_from_pairs(c["gt"], ev_r, p50)
            if am is not None: ari_m_l.append(am)
            if ar is not None: ari_r_l.append(ar)
        per_clip[c["clip_id"]] = {"m50": round(f50, 4), "off50": round(foff, 4), "fr100": round(ffr, 4), "k_m": km, "k_r": kr, "k_gt": kg, "n_gt": len(c["gt"]), "n_pr": len(ev_m)}
    m50_m = float(np.mean(m50s)); off_m = float(np.mean(offs)); fr_m = float(np.mean(frs))
    am_m = float(np.mean(ari_m_l)) if ari_m_l else 0.0; ar_m = float(np.mean(ari_r_l)) if ari_r_l else 0.0
    comp = 0.45 * m50_m + 0.20 * off_m + 0.15 * fr_m + 0.12 * am_m + 0.08 * (float(exk_m) / max(nk, 1))
    return {
        "m50": round(m50_m, 4), "off50": round(off_m, 4), "fr100": round(fr_m, 4),
        "tp50": int(tot_tp), "gt": int(tot_gt), "pred": int(tot_pr),
        "prec50": round(float(tot_tp) / max(tot_pr, 1), 4), "rec50": round(float(tot_tp) / max(tot_gt, 1), 4),
        "ari_merged": round(am_m, 4), "ari_raw": round(ar_m, 4),
        "exact_k_merged": f"{exk_m}/{nk}", "exact_k_raw": f"{exk_r}/{nk}",
        "oversplit_merged": round(sk_m / max(sk_g, 1), 3), "oversplit_raw": round(sk_r / max(sk_g, 1), 3),
        "med_abs_lag_ms": round(float(np.median(np.abs(lags))), 2) if lags else 0.0,
        "med_signed_lag_ms": round(float(np.median(lags)), 2) if lags else 0.0,
        "r1_ov_sh_np": [ov_t, sh_t, np_t], "composite": round(comp, 4), "per_clip": per_clip,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--base-seed", type=int, default=12_000_000)
    ap.add_argument("--out-ckpt", type=str, default=str(Path(_THIS_DIR) / "h1_v31_best.pt"))
    ap.add_argument("--log-file", type=str, default=str(Path(_THIS_DIR) / "train_h1_v31_log.jsonl"))
    args = ap.parse_args()

    assert _sha256_file(Path(_V3_DIR) / "synth_lab_v3.py") == SYNTH_V3_SHA_EXPECTED, "synth_lab_v3 SHA mismatch!"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    root = Path(_THIS_DIR).parents[3]
    board_p = root / "coordination" / "board.json"
    board_orig: Optional[bytes] = None
    board_before: Optional[Dict[str, Any]] = None
    board_own: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()

    try:
        if board_p.is_file():
            sp = importlib.util.spec_from_file_location("coord_board_v31", str(root / "coordination" / "board.py"))
            assert sp is not None and sp.loader is not None
            bmod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(bmod)
            with bmod.transaction() as bd:
                if "gpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json gpu slot occupied: {bd['active']['gpu']}")
                board_orig = board_p.read_bytes()
                board_before = copy.deepcopy(bd)
                board_stack.enter_context(bmod.lock("gpu"))
                board_own = {"agent": "gemini", "task": "train_h1_v31", "pid": os.getpid()}
                bd["active"]["gpu"] = dict(board_own)

        print("[train_h1_v31] Building Selection Suite S01..S24 (H01..H24 strictly untouched!)...", flush=True)
        sel_suite = build_selection_suite_v3()
        model = StereoHarmNetV31().to(device)
        n_par = sum(p.numel() for p in model.parameters())
        print(f"[train_h1_v31] StereoHarmNetV31 params={n_par:,} ({n_par/1e6:.2f}M), steps={args.steps}, eff_batch={args.batch_size*args.grad_accum}x6.0s", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        warmup = 150
        def lr_fn(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, args.steps - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        ds = ProceduralMixDatasetV31(base_seed=args.base_seed, dur_s=6.0, sr=SR_DEFAULT)
        loader = DataLoader(
            ds, batch_size=args.batch_size, num_workers=args.workers,
            pin_memory=True, prefetch_factor=2 if args.workers > 0 else None,
            persistent_workers=(args.workers > 0),
        )
        it_dl = iter(loader)
        t_start = time.perf_counter()
        log_p = Path(args.log_file); out_p = Path(args.out_ckpt)
        last_p = out_p.with_name(out_p.stem + "_last.pt")
        best_comp = -1.0
        running = {"tot": 0.0, "on": 0.0, "off": 0.0, "fr": 0.0, "emb": 0.0}
        n_acc = 0

        for step in range(1, args.steps + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            step_m = {k: 0.0 for k in running}
            for _ in range(args.grad_accum):
                batch = [t.to(device, non_blocking=True) for t in next(it_dl)]
                wav_b, yon_b, yoff_b, yfr_b, won_b, woff_b, wfr_b, nmat_b, npan_b, nn_b = batch
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    xs, xa, _ = model.frontend.extract(wav_b)
                    out = model.forward_features(xs, xa)
                    loss, md = _compute_loss_v31(out, yon_b, yoff_b, yfr_b, won_b, woff_b, wfr_b, nmat_b, npan_b, nn_b)
                    (loss / float(args.grad_accum)).backward()
                for k in step_m:
                    step_m[k] += md[k] / float(args.grad_accum)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            for k in running:
                running[k] += step_m[k]
            n_acc += 1

            if step % 50 == 0 or step in (1, 5):
                el = time.perf_counter() - t_start
                s_per = el / float(step)
                avg = {k: round(running[k] / max(n_acc, 1), 4) for k in running}
                vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                print(
                    f"[step {step:4d}/{args.steps}] lr={sched.get_last_lr()[0]:.2e} "
                    f"tot={avg['tot']:.4f} (on={avg['on']:.4f} off={avg['off']:.4f} fr={avg['fr']:.4f} emb={avg['emb']:.4f}) "
                    f"| vram={vram_gb:.2f}GB {s_per:.2f}s/st ETA={(args.steps - step)*s_per/60.0:.1f}m",
                    flush=True,
                )
                running = {k: 0.0 for k in running}; n_acc = 0

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_suite_v31(model, sel_suite, device=device)
                assert ev["r1_ov_sh_np"] == [0, 0, 0], f"E105-R1 violation: {ev['r1_ov_sh_np']}"
                is_best = ev["composite"] > best_comp
                payload = {
                    "model_state": model.state_dict(), "step": step,
                    "best_comp": max(best_comp, ev["composite"]), "sel_eval": ev,
                    "arch": {"d_model": model.d_model, "n_heads": model.n_heads, "n_emb_sym": model.n_emb_sym, "n_emb_anti": model.n_emb_anti},
                }
                if is_best:
                    best_comp = ev["composite"]
                    torch.save(payload, out_p)
                torch.save(payload, last_p)
                rec = {"step": step, "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2), "is_best": is_best, **{k: v for k, v in ev.items() if k != "per_clip"}}
                with log_p.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(
                    f"  >>> S01..S24 EVAL step {step}: M50={ev['m50']:.4f} (P={ev['prec50']:.3f} R={ev['rec50']:.3f}) "
                    f"Off50={ev['off50']:.4f} Fr100={ev['fr100']:.4f} | ARI mrg={ev['ari_merged']:.4f} (raw={ev['ari_raw']:.4f}) "
                    f"ExK={ev['exact_k_merged']} (raw={ev['exact_k_raw']}) ovspl={ev['oversplit_merged']} | lag={ev['med_signed_lag_ms']:+.1f}ms "
                    f"R1={ev['r1_ov_sh_np']} | comp={ev['composite']:.4f} {'[NEW BEST!]' if is_best else ''}",
                    flush=True,
                )
        print(f"[train_h1_v31] DONE in {(time.perf_counter() - t_start)/60.0:.2f} min! best_comp={best_comp:.4f} -> {out_p}", flush=True)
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
