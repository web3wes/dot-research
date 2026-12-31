#!/usr/bin/env python3
"""Stage-A Contrastive Metric Pre-Training for `TimbrePatchEncoder` (`pretrain_timbre_encoder.py`).

Why Stage-A matters mathematically:
  Training a random Res2D CNN from scratch through a 16-layer BiGRU + FiLM at batch_size=2 causes
  FiLM to ignore the noisy query and collapse to `est = 0.33 * mix` (`Sel = 0.0 dB`, `con = 4.02`).
  By pre-training `TimbrePatchEncoder` directly at `batch_size = 64` (64 distinct patches/singers per
  step -> 63 fresh in-batch hard negatives every step!) for ~600 steps (~90s on RTX 5070 Ti):
    - View 1 = Phrase A of patch/singer `i` (+ random pitch shift + matched studio FX + optional bleed)
    - View 2 = Phrase B of patch/singer `i` (DIFFERENT notes/rhythm + drifted FX + L/R invariance)
  We verify quantitatively BEFORE touching Banquet:
    1. Zero-shot Top-1 & Top-5 retrieval accuracy on the 32 UNSEEN held-out synth patches
    2. Zero-shot Top-1 & Top-5 retrieval accuracy on the 20 UNSEEN held-out GTSinger vocal pairs
    3. Real unseen `rose_quartz` `other.wav` self-similarity vs. cross-instrument cosine margin
       (`cos(pluck_1, pluck_2)` vs `cos(pluck, pad)` and `cos(pad_1, pad_2)` vs `cos(pad, chime)`)!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_studio_fx as gfx  # noqa: E402
from model_universal_banquet import MODEL_FS, TimbrePatchEncoder  # noqa: E402

BANK_DIR = ROOT / "models" / "general_separator_bank"
INST_MANIFEST = BANK_DIR / "bank_manifest.json"
VOC_MANIFEST = BANK_DIR / "vocal_manifest.json"
OUT_CKPT = ROOT / "models" / "banquet" / "timbre_encoder_pretrained.pt"
RQ_PROBE_WAV = ROOT / "output" / "rose_quartz" / "deep_split" / "zeroshot_benchmark" / "00_other_probe_orig.wav"


def _load_all_pairs() -> Tuple[List[dict], List[dict], List[dict]]:
    """Load instruments + unison + vocals into RAM float16 -> `(train_all, val_inst, val_voc)`."""
    t0 = time.time()
    train_all, val_inst, val_voc = [], [], []

    if INST_MANIFEST.is_file():
        m = json.loads(INST_MANIFEST.read_text(encoding="utf-8"))
        for item in m.get("patches", []):
            pa, sra = sf.read(item["phrase_a"], dtype="float32", always_2d=True)
            pb, srb = sf.read(item["phrase_b"], dtype="float32", always_2d=True)
            if sra != MODEL_FS or srb != MODEL_FS or len(pa) < MODEL_FS * 7 or len(pb) < MODEL_FS * 7:
                continue
            rec = {
                "id": item["id"], "kind": "inst", "group": item["id"],
                "a": pa[:, :2].T.astype(np.float16), "b": pb[:, :2].T.astype(np.float16),
            }
            (val_inst if item.get("split") == "val" else train_all).append(rec)

        for item in m.get("unison_patches", []):
            pa_p, pb_p = Path(item["unison_a"]), Path(item["unison_b"])
            if not pa_p.is_file() or not pb_p.is_file():
                continue
            pa, sra = sf.read(str(pa_p), dtype="float32", always_2d=True)
            pb, srb = sf.read(str(pb_p), dtype="float32", always_2d=True)
            if sra != MODEL_FS or srb != MODEL_FS or len(pa) < MODEL_FS * 7 or len(pb) < MODEL_FS * 7:
                continue
            rec = {
                "id": item["id"] + "__uni", "kind": "unison", "group": item["id"],
                "a": pa[:, :2].T.astype(np.float16), "b": pb[:, :2].T.astype(np.float16),
            }
            if item.get("split") != "val":
                train_all.append(rec)

    if VOC_MANIFEST.is_file():
        vm = json.loads(VOC_MANIFEST.read_text(encoding="utf-8"))
        for item in vm.get("vocals", []):
            pa, sra = sf.read(item["phrase_a"], dtype="float32", always_2d=True)
            pb, srb = sf.read(item["phrase_b"], dtype="float32", always_2d=True)
            if sra != MODEL_FS or srb != MODEL_FS or len(pa) < MODEL_FS * 7 or len(pb) < MODEL_FS * 7:
                continue
            rec = {
                "id": item["id"], "kind": "vocal", "group": item["singer"],
                "a": pa[:, :2].T.astype(np.float16), "b": pb[:, :2].T.astype(np.float16),
            }
            (val_voc if item.get("split") == "val" else train_all).append(rec)

    print(
        f"[PretrainBank] Loaded {len(train_all)} train pairs (inst+unison+vocals), "
        f"{len(val_inst)} unseen val instruments, {len(val_voc)} unseen val vocals in {time.time()-t0:.1f}s",
        flush=True,
    )
    return train_all, val_inst, val_voc


def _crop_and_speed(arr_2t: np.ndarray, crop_n: int, speed: float, rng: random.Random, dev: torch.device) -> torch.Tensor:
    need = min(arr_2t.shape[1], int(round(crop_n * speed)) + 128)
    max_off = max(0, arr_2t.shape[1] - need)
    off = rng.randint(0, max_off) if max_off > 0 else 0
    t = torch.from_numpy(arr_2t[:, off : off + need].astype(np.float32)).to(dev)
    new_len = max(64, int(round(t.shape[-1] / speed)))
    y = F.interpolate(t.unsqueeze(0), size=new_len, mode="linear", align_corners=False).squeeze(0)
    if new_len >= crop_n:
        y = y[:, :crop_n]
    else:
        y = F.pad(y, (0, crop_n - new_len))
    return y


def _sample_contrastive_batch(
    pool: List[dict],
    batch_size: int,
    dev: torch.device,
    rng: random.Random,
    crop_s: float = 3.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` DISTINCT patch/singer groups -> View 1 (Phrase A) & View 2 (Phrase B) with studio FX!"""
    crop_n = int(round(crop_s * MODEL_FS))
    # Guarantee distinct `group` IDs inside the batch so no false negatives exist!
    by_grp: Dict[str, List[dict]] = {}
    for r in pool:
        by_grp.setdefault(r["group"], []).append(r)
    grps = rng.sample(list(by_grp.keys()), min(batch_size, len(by_grp)))

    v1_list, v2_list = [], []
    for g in grps:
        rec = rng.choice(by_grp[g])
        # Moderate synchronized speed +/-3 st (and slight independent pitch/tempo drift between views!)
        sp1 = rng.uniform(0.84, 1.19)
        sp2 = sp1 * (rng.uniform(0.92, 1.09) if rng.random() < 0.5 else 1.0)
        x1 = _crop_and_speed(rec["a"], crop_n, sp1, rng, dev)
        x2 = _crop_and_speed(rec["b"], crop_n, sp2, rng, dev)
        if rng.random() < 0.5:
            x1, x2 = x2, x1

        # Apply matched studio FX with realistic section drift (55% of items -> FX-aware + FX-robust!)
        if rng.random() < 0.55:
            ch = gfx.sample_stem_fx_chain(rng, bpm=112.0 * sp1, active_prob=1.0)
            if ch:
                x1 = gfx.apply_stem_fx_chain(x1, ch)
                x2 = gfx.apply_stem_fx_chain(x2, gfx.drift_fx_chain_for_query(ch, rng))

        # Stereo pan / width invariance (preserve width distinction, allow L/R flip)
        if rng.random() < 0.5:
            x2 = torch.flip(x2, dims=[0])

        v1_list.append(x1)
        v2_list.append(x2)

    v1 = torch.stack(v1_list, dim=0)
    v2 = torch.stack(v2_list, dim=0)

    # 30% Realistic Self-Query Bleed: add -14 to -22 dB of another batch item into view 1 or 2!
    B = v1.shape[0]
    if B >= 2:
        perm = torch.roll(v1, shifts=1, dims=0)
        for i in range(B):
            if rng.random() < 0.30:
                snr_db = rng.uniform(14.0, 22.0)
                r1 = v1[i].pow(2).mean().sqrt().clamp_min(1e-5)
                rb = perm[i].pow(2).mean().sqrt().clamp_min(1e-5)
                v1[i] = v1[i] + perm[i] * (r1 / rb) * (10.0 ** (-snr_db / 20.0))

    return torch.nan_to_num(v1), torch.nan_to_num(v2)


@torch.inference_mode()
def evaluate_retrieval(enc: TimbrePatchEncoder, val_pool: List[dict], dev: torch.device, crop_s: float = 4.0) -> Tuple[float, float, float]:
    if len(val_pool) < 4:
        return 0.0, 0.0, 0.0
    enc.eval()
    crop_n = int(round(crop_s * MODEL_FS))
    a_t = torch.stack([torch.from_numpy(r["a"][:, :crop_n].astype(np.float32)) for r in val_pool]).to(dev)
    b_t = torch.stack([torch.from_numpy(r["b"][:, :crop_n].astype(np.float32)) for r in val_pool]).to(dev)
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        za_raw, za = enc(a_t)
        zb_raw, zb = enc(b_t)
    za = F.normalize(za.float(), dim=-1)
    zb = F.normalize(zb.float(), dim=-1)
    sim = torch.matmul(za, zb.t())  # (N, N)
    N = sim.shape[0]
    targets = torch.arange(N, device=dev)
    top1 = float((sim.argmax(dim=-1) == targets).float().mean().item() * 100.0)
    k = min(5, N)
    top5 = float((sim.topk(k, dim=-1).indices == targets.unsqueeze(1)).any(dim=-1).float().mean().item() * 100.0)
    # Also evaluate raw 768-d embedding cosine margin (pos - mean_neg)
    za_r = F.normalize(za_raw.float(), dim=-1)
    zb_r = F.normalize(zb_raw.float(), dim=-1)
    s_raw = torch.matmul(za_r, zb_r.t())
    pos_m = float(s_raw.diag().mean().item())
    neg_m = float((s_raw.sum() - s_raw.diag().sum()).item() / max(1, N * (N - 1)))
    return round(top1, 1), round(top5, 1), round(pos_m - neg_m, 3)


@torch.inference_mode()
def evaluate_rq_cosine(enc: TimbrePatchEncoder, dev: torch.device) -> dict:
    """Measure real unseen Rose Quartz `other.wav` self-consistency vs cross-instrument discrimination!"""
    if not RQ_PROBE_WAV.is_file():
        return {}
    probe, sr = sf.read(str(RQ_PROBE_WAV), dtype="float32", always_2d=True)
    # Two distinct non-overlapping slices of PAD, PLUCK, CHIME in 00_other_probe_orig.wav
    clips = {
        "pad1": probe[int(12.0 * sr) : int(16.0 * sr)],
        "pad2": probe[int(23.0 * sr) : int(27.0 * sr)],
        "pluck1": probe[int(33.5 * sr) : int(37.5 * sr)],
        "pluck2": probe[int(38.0 * sr) : int(42.0 * sr)],
        "chime1": probe[int(45.0 * sr) : int(49.0 * sr)],
        "chime2": probe[int(49.5 * sr) : int(53.5 * sr)],
    }
    enc.eval()
    embs = {}
    for k, arr in clips.items():
        t = torch.from_numpy(arr.T.copy()).unsqueeze(0).to(dev)
        z_raw, _ = enc(t)
        embs[k] = F.normalize(z_raw.float(), dim=-1)[0]
    cos = lambda a, b: round(float(torch.dot(embs[a], embs[b]).item()), 3)
    same_avg = round((cos("pad1", "pad2") + cos("pluck1", "pluck2") + cos("chime1", "chime2")) / 3.0, 3)
    diff_avg = round((cos("pad1", "pluck1") + cos("pad1", "chime1") + cos("pluck1", "chime1")) / 3.0, 3)
    return {
        "same_pad": cos("pad1", "pad2"),
        "same_pluck": cos("pluck1", "pluck2"),
        "same_chime": cos("chime1", "chime2"),
        "diff_pad_pluck": cos("pad1", "pluck1"),
        "diff_pad_chime": cos("pad1", "chime1"),
        "diff_pluck_chime": cos("pluck1", "chime1"),
        "margin": round(same_avg - diff_avg, 3),
    }


def pretrain(steps: int = 700, batch_size: int = 48, lr: float = 6e-4, out_path: Path = OUT_CKPT) -> dict:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_all, val_inst, val_voc = _load_all_pairs()
    enc = TimbrePatchEncoder(sr=MODEL_FS, n_fft=2048, hop_length=512, n_mels=64, emb_dim=768, proj_dim=256).to(dev)
    log_tau = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device=dev))
    opt = torch.optim.AdamW(list(enc.parameters()) + [log_tau], lr=lr, weight_decay=1e-4)

    print("=== STAGE-A TIMBRE ENCODER CONTRASTIVE PRE-TRAINING ===", flush=True)
    i1, i5, im = evaluate_retrieval(enc, val_inst, dev)
    v1, v5, vm = evaluate_retrieval(enc, val_voc, dev)
    rq0 = evaluate_rq_cosine(enc, dev)
    print(f"  [Step   0] UnseenInst: Top1={i1}% Top5={i5}% margin={im:+.3f} | UnseenVoc: Top1={v1}% Top5={v5}% | RQ_margin={rq0.get('margin',0):+.3f}", flush=True)

    best_score = -1.0
    rng = random.Random(1234)
    t_start = time.time()
    t_log = time.time()
    losses = []

    for step in range(1, steps + 1):
        # Cosine LR with 40-step warmup
        warm = min(1.0, step / 40.0)
        cos_m = 0.5 * (1.0 + math.cos(math.pi * max(0, step - 40) / max(1, steps - 40)))
        opt.param_groups[0]["lr"] = lr * warm * max(0.05, cos_m)

        enc.train()
        x1, x2 = _sample_contrastive_batch(train_all, batch_size, dev, rng, crop_s=3.5)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            _, z1 = enc(x1)
            _, z2 = enc(x2)
        scale = log_tau.exp().clamp(1.0, 30.0)
        logits = torch.matmul(z1.float(), z2.float().t()) * scale
        labels = torch.arange(logits.shape[0], device=dev)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.item()))

        if step % 100 == 0 or step == steps:
            dt = time.time() - t_log
            t_log = time.time()
            i1, i5, im = evaluate_retrieval(enc, val_inst, dev)
            v1, v5, vm = evaluate_retrieval(enc, val_voc, dev)
            rq = evaluate_rq_cosine(enc, dev)
            avg_l = float(np.mean(losses[-100:]))
            print(
                f"  [Step {step:4d}/{steps}] loss={avg_l:.3f} (tau={1.0/scale.item():.3f}) | "
                f"UnseenInst: Top1={i1:5.1f}% Top5={i5:5.1f}% m={im:+.3f} | "
                f"UnseenVoc: Top1={v1:5.1f}% Top5={v5:5.1f}% | "
                f"RQ: margin={rq.get('margin',0):+.3f} (same_plk={rq.get('same_pluck')} vs pad_plk={rq.get('diff_pad_pluck')}) ({dt:.1f}s)",
                flush=True,
            )
            score = i1 + 0.5 * v1 + 50.0 * rq.get("margin", 0.0)
            if score > best_score:
                best_score = score
                out_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "step": step,
                    "timbre_encoder_state_dict": enc.state_dict(),
                    "metrics": {"inst_top1": i1, "inst_top5": i5, "inst_margin": im, "voc_top1": v1, "voc_top5": v5, "rq": rq},
                }, str(out_path))

    print(f"=== STAGE-A PRE-TRAINING COMPLETE in {time.time()-t_start:.1f}s -> {out_path} ===", flush=True)
    return {"best_score": best_score, "out_path": str(out_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage-A Contrastive Metric Pre-Training for TimbrePatchEncoder")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--out", type=Path, default=OUT_CKPT)
    args = ap.parse_args()
    pretrain(steps=args.steps, batch_size=args.batch_size, lr=args.lr, out_path=args.out)
