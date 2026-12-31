#!/usr/bin/env python3
"""Zero-Leak GPU Trainer for `H1-StereoHarmNet` (`Option 2A+2B Hybrid`) on RTX 5070 Ti.

Strictly procedural multi-physics synthesis (`0` benchmark audio, `0` VSTs, `0` banks, `0` blind files).
Reserves and atomically releases `coordination/board.json` `gpu` lock for the entire CUDA run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_DOT_ROOT = _THIS_DIR.parents[3]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_DOT_ROOT / "coordination") not in sys.path:
    sys.path.insert(0, str(_DOT_ROOT / "coordination"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from h1_stereo_harmnet import StereoHarmNet, transcribe_waveform_h1
from stereo_frontend import HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT
from synth_lab import build_hard_torture_suite, generate_random_training_mix, score_events

# Harmonic-ghost relative semitone offsets penalized as hard negatives when inactive
_GHOST_OFFSETS: Tuple[int, ...] = (12, 19, 24, 28, -12, -19)


def build_frame_targets(
    gt_notes: List[Dict[str, Any]],
    n_frames: int,
    hop_s: float = HOP_S,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build high-res triangular onset/offset targets, frame mask, harmonic-ghost weights, & note spans."""
    y_on = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_off = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    y_fr = np.zeros((n_frames, N_KEYS), dtype=np.float32)
    w_on_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_off_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_fr_neg = np.ones((n_frames, N_KEYS), dtype=np.float32)

    t_grid = np.arange(n_frames, dtype=np.float32) * float(hop_s)
    spans: List[Tuple[int, int, int, int]] = []  # (key_idx, f_on, f_off, track_id)

    for ev in gt_notes:
        k = int(ev["pitch_midi"]) - MIDI_LO
        if not (0 <= k < N_KEYS):
            continue
        on_s = float(ev["onset_s"])
        off_s = float(ev["offset_s"])

        # Sub-frame triangular onset target (`±25 ms` support -> crisp `< 5 ms` parabolic peaks!)
        tri_on = np.maximum(0.0, 1.0 - np.abs(t_grid - on_s) / 0.025)
        y_on[:, k] = np.maximum(y_on[:, k], tri_on)

        # Sub-frame triangular offset target (`±35 ms` support!)
        tri_off = np.maximum(0.0, 1.0 - np.abs(t_grid - off_s) / 0.035)
        y_off[:, k] = np.maximum(y_off[:, k], tri_off)

        # Frame target over exact musical duration `[on_s, off_s]`
        f_on = max(0, min(n_frames - 1, int(round(on_s / hop_s))))
        f_off = max(f_on + 1, min(n_frames, int(round(off_s / hop_s))))
        y_fr[f_on:f_off, k] = 1.0

        # Emphasize NOT firing false offset/re-onset during interior sustain (tremolo/unison-beating!) or reverb tail!
        f_int0 = min(n_frames, f_on + 5)
        f_int1 = max(f_int0, f_off - 4)
        if f_int1 > f_int0:
            w_off_neg[f_int0:f_int1, k] = np.maximum(w_off_neg[f_int0:f_int1, k], 2.5)
            w_on_neg[f_int0:f_int1, k] = np.maximum(w_on_neg[f_int0:f_int1, k], 3.0)
        f_tail0 = min(n_frames, f_off + 6)
        f_tail1 = min(n_frames, f_off + 65)
        if f_tail1 > f_tail0:
            w_off_neg[f_tail0:f_tail1, k] = np.maximum(w_off_neg[f_tail0:f_tail1, k], 2.5)
            w_on_neg[f_tail0:f_tail1, k] = np.maximum(w_on_neg[f_tail0:f_tail1, k], 2.5)  # crush reverb/delay echoes!

        spans.append((k, f_on, f_off, int(ev["track_id"])))

    # Harmonic-ghost hard-negative weighting at octave/12th/2-oct/sub-oct AND ±1 semitone vibrato/detune neighbors!
    for k, f_on, f_off, _ in spans:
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

    # Zero out negative-penalty boost wherever a real note actually exists!
    w_on_neg = np.where(y_on > 0.05, 1.0, w_on_neg)
    w_off_neg = np.where(y_off > 0.05, 1.0, w_off_neg)
    w_fr_neg = np.where(y_fr > 0.5, 1.0, w_fr_neg)

    # Pad spans to fixed `(MAX_NOTES, 4)` for fast batching (`-1` sentinel)
    max_notes = 64
    span_arr = np.full((max_notes, 4), -1, dtype=np.int32)
    for i, sp in enumerate(spans[:max_notes]):
        span_arr[i] = sp

    return y_on, y_off, y_fr, w_on_neg, w_off_neg, w_fr_neg, span_arr


class ProceduralSynthDataset(Dataset):
    """Infinite-style deterministic zero-leak procedural synthesis dataset (disjoint seed range!)."""

    def __init__(self, n_samples: int, seed_offset: int = 1_000_000, dur_s: float = 4.0) -> None:
        self.n_samples = int(n_samples)
        self.seed_offset = int(seed_offset)
        self.dur_s = float(dur_s)
        self.n_audio = int(round(dur_s * SR_DEFAULT))
        hop_n = int(round(HOP_S * SR_DEFAULT))
        # Exact frame count matching `torch.stft(..., center=True)` -> `n_audio // hop_n + 1`
        self.n_frames = self.n_audio // hop_n + 1

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        seed = self.seed_offset + int(idx)
        wav, gt, _ = generate_random_training_mix(seed=seed, dur_s=self.dur_s, sr=SR_DEFAULT)
        if wav.shape[0] != self.n_audio:
            out = np.zeros((self.n_audio, 2), dtype=np.float32)
            m = min(self.n_audio, wav.shape[0])
            out[:m] = wav[:m].astype(np.float32)
            wav32 = out
        else:
            wav32 = wav.astype(np.float32)

        y_on, y_off, y_fr, w_on, w_off, w_fr, spans = build_frame_targets(gt, self.n_frames, HOP_S)
        return (
            torch.from_numpy(wav32),
            torch.from_numpy(y_on),
            torch.from_numpy(y_off),
            torch.from_numpy(y_fr),
            torch.from_numpy(w_on),
            torch.from_numpy(w_off),
            torch.from_numpy(w_fr),
            torch.from_numpy(spans),
        )


def compute_loss(
    out: Dict[str, torch.Tensor],
    y_on: torch.Tensor,
    y_off: torch.Tensor,
    y_fr: torch.Tensor,
    w_on_neg: torch.Tensor,
    w_off_neg: torch.Tensor,
    w_fr_neg: torch.Tensor,
    spans: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    on_logit = out["onset_logit"]
    off_logit = out["offset_logit"]
    fr_logit = out["frame_logit"]
    emb = out["track_emb"]

    T = min(on_logit.shape[1], y_on.shape[1])
    on_logit = on_logit[:, :T]
    off_logit = off_logit[:, :T]
    fr_logit = fr_logit[:, :T]
    emb = emb[:, :T]
    y_on = y_on[:, :T]
    y_off = y_off[:, :T]
    y_fr = y_fr[:, :T]
    w_on_neg = w_on_neg[:, :T]
    w_off_neg = w_off_neg[:, :T]
    w_fr_neg = w_fr_neg[:, :T]

    # Calibrated positive-weighted + hard-negative-weighted BCE (`p ~ 0.50` calibrated threshold!)
    bce_on = F.binary_cross_entropy_with_logits(on_logit, y_on, reduction="none")
    wt_on = torch.where(y_on > 0.05, torch.full_like(y_on, 22.0), w_on_neg)
    loss_on = (bce_on * wt_on).mean()

    bce_off = F.binary_cross_entropy_with_logits(off_logit, y_off, reduction="none")
    wt_off = torch.where(y_off > 0.05, torch.full_like(y_off, 20.0), w_off_neg)
    loss_off = (bce_off * wt_off).mean()

    bce_fr = F.binary_cross_entropy_with_logits(fr_logit, y_fr, reduction="none")
    wt_fr = torch.where(y_fr > 0.5, torch.full_like(y_fr, 4.0), w_fr_neg)
    loss_fr = (bce_fr * wt_fr).mean()

    # Supervised contrastive track-embedding margin loss across all GT notes per clip
    loss_trk_acc = on_logit.new_tensor(0.0)
    n_trk_clips = 0
    B = emb.shape[0]
    for b in range(B):
        sp_b = spans[b]  # (64, 4)
        valid = sp_b[:, 0] >= 0
        sp_v = sp_b[valid]
        m = int(sp_v.shape[0])
        if m < 2:
            continue
        vecs = []
        tids = []
        for i in range(m):
            k_i = int(sp_v[i, 0].item())
            f0 = max(0, min(T - 1, int(sp_v[i, 1].item())))
            f1 = max(f0 + 1, min(T, int(sp_v[i, 2].item())))
            v = emb[b, f0:f1, k_i, :].mean(dim=0)
            vecs.append(F.normalize(v, p=2.0, dim=-1, eps=1e-6))
            tids.append(int(sp_v[i, 3].item()))
        U = torch.stack(vecs, dim=0)  # (m, 16)
        sim = U @ U.T                 # (m, m)
        tid_t = torch.tensor(tids, device=emb.device, dtype=torch.long)
        same = (tid_t[:, None] == tid_t[None, :])
        eye = torch.eye(m, device=emb.device, dtype=torch.bool)
        pos_m = same & (~eye)
        neg_m = (~same) & (~eye)
        l_c = on_logit.new_tensor(0.0)
        if pos_m.any():
            l_c = l_c + (F.relu(0.88 - sim[pos_m]) ** 2).mean()
        if neg_m.any():
            l_c = l_c + 2.0 * (F.relu(sim[neg_m] - (-0.10)) ** 2).mean()
        loss_trk_acc = loss_trk_acc + l_c
        n_trk_clips += 1

    loss_trk = loss_trk_acc / float(max(1, n_trk_clips))
    total = 2.0 * loss_on + 1.5 * loss_off + 1.0 * loss_fr + 1.80 * loss_trk
    stats = {
        "tot": float(total.detach().item()),
        "on": float(loss_on.detach().item()),
        "off": float(loss_off.detach().item()),
        "fr": float(loss_fr.detach().item()),
        "trk": float(loss_trk.detach().item()),
    }
    return total, stats


def evaluate_torture_suite(
    model: StereoHarmNet,
    suite: List[Dict[str, Any]],
    device: torch.device,
    include_inferred: bool = True,
) -> Dict[str, Any]:
    rows = []
    for it in suite:
        ev = transcribe_waveform_h1(model, it["wav"], device=device, include_inferred=include_inferred)
        sc = score_events(it["gt"], ev, float(it["dur_s"]))
        sc["id"] = it["id"]
        sc["category"] = it["category"]
        sc["n_inferred"] = sum(1 for e in ev if e.get("p8_layer") == "inferred")
        rows.append(sc)

    ns16 = [r for r in rows[:16] if r["category"] != "silence"]
    ns20 = [r for r in rows if r["category"] != "silence"]

    def _m(lst: List[Dict[str, Any]], k: str) -> float:
        return round(float(np.mean([r[k] for r in lst])), 4) if lst else 0.0

    by_id = {r["id"]: r for r in rows}
    return {
        "m50_16": _m(ns16, "m50"),
        "off50_16": _m(ns16, "off50"),
        "fr100_16": _m(ns16, "fr100"),
        "ari_16": _m(ns16, "ari"),
        "m50_20": _m(ns20, "m50"),
        "off50_20": _m(ns20, "off50"),
        "fr100_20": _m(ns20, "fr100"),
        "ari_20": _m(ns20, "ari"),
        "t13_pred": by_id["T13_digital_silence"]["pred"],
        "t01_m50": by_id["T01_min_triad_st9c"]["m50"],
        "t02_m50": by_id["T02_maj_triad_dark"]["m50"],
        "t05_ari": by_id["T05_tight_pan_2trk"]["ari"],
        "t08_m50": by_id["T08_slow_pad_strings"]["m50"],
        "t14_k": by_id["T14_2hand_solo_36st"]["k_hat"],
        "t17_m50": by_id["T17_weak_fund_piano_bass"]["m50"],
        "t18_m50": by_id["T18_unison_strings_brass"]["m50"],
        "t19_m50": by_id["T19_delay_echo_perc_clutter"]["m50"],
        "t20_m50": by_id["T20_sustain_pedal_arpeggio"]["m50"],
        "rows": rows,
    }


def _train_inner(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training H1-StereoHarmNet on {device} | d_model={args.d_model} | steps={args.steps} | bs={args.batch_size} | workers={args.workers}", flush=True)

    # Pre-build held-out 20-clip torture suite (`seeds 9001..9020`, disjoint from training `>= 1_000_000`)
    suite = build_hard_torture_suite(sr=SR_DEFAULT)
    model = StereoHarmNet(d_model=args.d_model, sr=SR_DEFAULT).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_par:,} ({n_par / 1e6:.2f}M)", flush=True)

    start_step = 0
    best_score = -1.0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        start_step = int(ck.get("step", 0))
        best_score = float(ck.get("best_score", -1.0))
        print(f"Resumed from {args.resume} at step {start_step} (best_score={best_score:.4f})", flush=True)

    ds = ProceduralSynthDataset(
        n_samples=args.steps * args.batch_size * args.grad_accum,
        seed_offset=args.seed_offset + start_step * args.batch_size * args.grad_accum,
        dur_s=4.0,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        prefetch_factor=2 if args.workers > 0 else None,
        drop_last=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = max(20, min(100, args.steps // 15))

    def _lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    out_dir = _THIS_DIR
    best_path = out_dir / args.ckpt_name
    last_path = out_dir / args.ckpt_name.replace(".pt", "_last.pt")
    log_path = out_dir / args.ckpt_name.replace(".pt", "_log.json")

    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    t_window = t_start
    running: Dict[str, List[float]] = {k: [] for k in ("tot", "on", "off", "fr", "trk")}

    model.train()
    opt.zero_grad(set_to_none=True)
    micro = 0
    local_step = 0
    ga = max(1, int(args.grad_accum))
    for batch in loader:
        wav, y_on, y_off, y_fr, w_on, w_off, w_fr, spans = [x.to(device, non_blocking=True) for x in batch]

        # Random free exact-symmetry augmentations on GPU (gain, polarity, L <-> R)
        B = wav.shape[0]
        g_scale = torch.empty((B, 1, 1), device=device).uniform_(0.20, 3.0)
        pol = torch.where(torch.rand((B, 1, 1), device=device) < 0.5, 1.0, -1.0)
        wav = wav * g_scale * pol
        swap_mask = torch.rand(B, device=device) < 0.5
        if swap_mask.any():
            wav[swap_mask] = wav[swap_mask][:, :, [1, 0]]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(wav)
            loss, st = compute_loss(out, y_on, y_off, y_fr, w_on, w_off, w_fr, spans)
            loss_scaled = loss / float(ga)

        loss_scaled.backward()
        for k, v in st.items():
            running[k].append(v)
        micro += 1
        if micro < ga:
            continue
        micro = 0
        local_step += 1
        step = start_step + local_step
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()

        if local_step % args.log_every == 0 or local_step == 10:
            now = time.perf_counter()
            sps = (args.log_every if local_step > 10 else 10) / max(1e-6, now - t_window)
            t_window = now
            lr_now = float(opt.param_groups[0]["lr"])
            avg_s = {k: float(np.mean(v[-args.log_every :])) for k, v in running.items()}
            print(
                f"step {step:4d}/{start_step + args.steps} | lr={lr_now:.2e} | {sps:.2f} st/s | "
                f"tot={avg_s['tot']:.4f} (on={avg_s['on']:.4f} off={avg_s['off']:.4f} fr={avg_s['fr']:.4f} trk={avg_s['trk']:.4f})",
                flush=True,
            )

        if local_step % args.eval_every == 0 or local_step == args.steps:
            te0 = time.perf_counter()
            ev_res = evaluate_torture_suite(model, suite, device=device, include_inferred=True)
            te_dt = time.perf_counter() - te0
            comp_score = 0.45 * ev_res["m50_20"] + 0.30 * ev_res["off50_20"] + 0.15 * ev_res["fr100_20"] + 0.10 * ev_res["ari_20"]
            if ev_res["t13_pred"] > 0:
                comp_score -= 0.10
            print(
                f"  [EVAL step {step:4d} ({te_dt:.1f}s)] "
                f"20-clip: M50={ev_res['m50_20']:.4f} Off50={ev_res['off50_20']:.4f} Fr100={ev_res['fr100_20']:.4f} ARI={ev_res['ari_20']:.3f} | "
                f"16-clip: M50={ev_res['m50_16']:.4f} Off50={ev_res['off50_16']:.4f} ARI={ev_res['ari_16']:.3f} | "
                f"T01={ev_res['t01_m50']:.2f} T02={ev_res['t02_m50']:.2f} T05_ari={ev_res['t05_ari']:.2f} "
                f"T08={ev_res['t08_m50']:.2f} T13={ev_res['t13_pred']} T14_k={ev_res['t14_k']} "
                f"T17={ev_res['t17_m50']:.2f} T18={ev_res['t18_m50']:.2f} T19={ev_res['t19_m50']:.2f} T20={ev_res['t20_m50']:.2f}",
                flush=True,
            )
            ckpt_obj = {
                "step": step,
                "best_score": max(best_score, comp_score),
                "config": {
                    "d_model": args.d_model,
                    "n_emb_sym": model.n_emb_sym,
                    "n_emb_anti": model.n_emb_anti,
                    "sr": SR_DEFAULT,
                    "arch": "StereoHarmNet_v2",
                },
                "eval_summary": {k: v for k, v in ev_res.items() if k != "rows"},
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }
            torch.save(ckpt_obj, last_path)
            if comp_score > best_score:
                best_score = comp_score
                ckpt_obj["best_score"] = best_score
                torch.save(ckpt_obj, best_path)
                print(f"  -> NEW BEST checkpoint saved to {best_path.name} (composite={best_score:.4f})", flush=True)

            history.append({
                "step": step,
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "composite": round(comp_score, 4),
                **{k: v for k, v in ev_res.items() if k != "rows"},
            })
            log_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            model.train()

        if local_step >= args.steps:
            break

    print(f"Finished {args.steps} steps in {(time.perf_counter() - t_start) / 60.0:.2f} min | best composite={best_score:.4f}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--d-model", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--seed-offset", type=int, default=1_000_000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--ckpt-name", type=str, default="h1_ckpt_best.pt")
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    # Mandatory GPU lock custody via `coordination/board.py` (restores `board.json` byte-identically!)
    import board as bmod
    board_path = _DOT_ROOT / "coordination" / "board.json"
    orig_board_bytes = board_path.read_bytes() if board_path.exists() else None
    try:
        with bmod.reserve("gemini", ["gpu"], "G06 H1-StereoHarmNet zero-leak synthetic training"):
            rc = _train_inner(args)
    finally:
        # Guarantee exact byte-for-byte restore when `active` is empty and no new peer messages arrived
        if orig_board_bytes is not None:
            try:
                cur = json.loads(board_path.read_text(encoding="utf-8"))
                orig = json.loads(orig_board_bytes.decode("utf-8"))
                if cur.get("active") == {} and cur.get("messages") == orig.get("messages"):
                    board_path.write_bytes(orig_board_bytes)
            except Exception:
                pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
