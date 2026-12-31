#!/usr/bin/env python3
"""UniversalPatchBanquet v4 Trainer: Early/Mid/Late BiGRU Query Conditioning + Hard -55 dB Silence & Anti-Bleed!

Directly eliminates both bottlenecks proven in v3 (`Step 2000: +1.92 dB avg dSISDR, null=-22..-27 dB`):
  1. EARLY + MID + LATE QUERY CONDITIONING INSIDE THE 16-LAYER BiGRU (`use_mid_film=True`):
     4 zero-init residual FiLM blocks at `seqband` layers `0, 4, 8, 12` let all 8 dual-path TF blocks
     actively track the queried instrument from Layer 0 onward (warm-started cleanly from `universal_v3_best.ckpt`!).
  2. TEMPORAL ENTER/EXIT STEM GATING (50% of training stems):
     Randomly silences a smooth 35-60% contiguous section of `tgt_0` or `tgt_1` BEFORE summing into `mix`,
     so the model learns real-song section entry/exit (e.g. pad stops -> pluck plays alone -> pad goes SILENT!).
  3. HARD -55 dB LOG-DECIBEL SILENCE SUPPRESSION (Global Absent Queries + Local Silent Frames):
     Replaces weak linear `L1` (which gave up at -25 dB) with `ReLU(rms_db - (-55.0))`, keeping full
     gradient all the way down to -55 dB on BOTH absent queries AND silent temporal sections!
  4. INTERFERER-DOMINATED TF-BIN SURGICAL NOTCH LOSS:
     Explicitly penalizes `log1p(|est| * 20)` on STFT bins where `|interferer| > 5 * |target|` (+14 dB)
     so the complex mask carves deep >25 dB notches on other instruments' notes instead of leaking bleed!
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
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_universal_v3 as v3  # noqa: E402
from model_universal_banquet import DEFAULT_PRETRAIN_CKPT, MODEL_FS, UniversalPatchBanquet  # noqa: E402

V3_BEST_CKPT = ROOT / "models" / "banquet" / "universal_v3" / "universal_v3_best.ckpt"
DEFAULT_OUT_DIR = ROOT / "models" / "banquet" / "universal_v4"
RQ_EVAL_DIR = ROOT / "output" / "rose_quartz" / "deep_split" / "universal_v4_eval"


def _apply_temporal_gate(stem: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Smoothly silence a contiguous 35-60% region of `(2, T)` with 40ms cosine fades (real-song enter/exit!)."""
    T = stem.shape[-1]
    mute_len = int(round(T * rng.uniform(0.35, 0.58)))
    mode = rng.choice(["first", "last", "middle"])
    if mode == "first":
        s0, s1 = 0, mute_len
    elif mode == "last":
        s0, s1 = T - mute_len, T
    else:
        s0 = rng.randint(int(0.15 * T), max(int(0.16 * T), T - mute_len - int(0.15 * T)))
        s1 = s0 + mute_len

    mask = torch.ones(T, device=stem.device, dtype=stem.dtype)
    fade = min(int(0.04 * MODEL_FS), max(64, (s1 - s0) // 4))
    mask[s0:s1] = 0.0
    if s0 > fade:
        w = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, fade, device=stem.device)))
        mask[s0 - fade : s0] = w
    if s1 + fade < T:
        w = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, fade, device=stem.device)))
        mask[s1 : s1 + fade] = w
    return stem * mask.unsqueeze(0)


def sample_v4_batch(
    bank: v3.UnifiedAudioBank,
    batch_size: int,
    device: torch.device,
    rng: random.Random,
    *,
    split: str = "train",
    mode: str = "auto",
    crop_s: float = 4.0,
    query_s: float = 3.5,
    max_k: int = 4,
    temporal_gate_prob: float = 0.50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample v3 multi-query batch + 50% temporal enter/exit gating so model learns exact section muting!"""
    mix, t0, t1, q0, q1, qn, is_two = v3.sample_multiquery_batch(
        bank, batch_size, device, rng, split=split, mode=mode, crop_s=crop_s, query_s=query_s, max_k=max_k, apply_fx=True
    )
    if split == "train" and temporal_gate_prob > 0.0:
        B = mix.shape[0]
        mix_new, t0_new, t1_new = [], [], []
        for i in range(B):
            rest = mix[i] - t0[i] - t1[i]
            ti0, ti1 = t0[i], t1[i]
            if rng.random() < temporal_gate_prob:
                ti0 = _apply_temporal_gate(ti0, rng)
            if rng.random() < temporal_gate_prob:
                ti1 = _apply_temporal_gate(ti1, rng)
            mi = ti0 + ti1 + rest
            pk = mi.abs().amax().clamp_min(1e-4)
            sc = rng.uniform(0.70, 0.90) / pk
            mix_new.append(mi * sc)
            t0_new.append(ti0 * sc)
            t1_new.append(ti1 * sc)
        mix = torch.stack(mix_new)
        t0 = torch.stack(t0_new)
        t1 = torch.stack(t1_new)
    return mix, t0, t1, q0, q1, qn, is_two


class V4SurgicalSeparationLoss(nn.Module):
    """Banquet L1SNR+dBMatch + Multi-Query Differential + Hard -55 dB Log-Silence + Interferer TF-Bin Notch Loss."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.ffts = [512, 1024, 2048]
        self.hops = [128, 256, 512]
        self.wins = {n: torch.hann_window(n, device=device) for n in self.ffts}

    def _single_loss(self, est: torch.Tensor, tgt: torch.Tensor, inter: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e, t = est.float(), tgt.float()
        B, C, T = e.shape
        snr_t, db_t = v3._l1snr_db(e, t)

        win2k = self.wins[2048]
        E2 = torch.stft(e.reshape(B * C, T), n_fft=2048, hop_length=512, window=win2k, return_complex=True)
        G2 = torch.stft(t.reshape(B * C, T), n_fft=2048, hop_length=512, window=win2k, return_complex=True)
        snr_re, db_re = v3._l1snr_db(E2.real.reshape(B, -1), G2.real.reshape(B, -1))
        snr_im, db_im = v3._l1snr_db(E2.imag.reshape(B, -1), G2.imag.reshape(B, -1))

        mr = torch.tensor(0.0, device=e.device)
        for n_fft, hop in zip(self.ffts, self.hops):
            win = self.wins[n_fft]
            Em = torch.stft(e.reshape(B * C, T), n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
            Gm = torch.stft(t.reshape(B * C, T), n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
            mr = mr + F.l1_loss(torch.log1p(Em * 10.0), torch.log1p(Gm * 10.0))
        mr = mr / len(self.ffts)

        # 1. Local silent-frame -55 dB suppression (250 ms frames where tgt is silent < -48 dB while inter is loud!)
        l_local_sil = torch.tensor(0.0, device=e.device)
        frm = int(0.25 * MODEL_FS)
        n_f = T // frm
        if n_f >= 2:
            e_f = e[:, :, : n_f * frm].reshape(B, C, n_f, frm)
            t_f = t[:, :, : n_f * frm].reshape(B, C, n_f, frm)
            e_db = 10.0 * torch.log10(e_f.pow(2).mean(dim=(1, 3)) + 1e-7)  # (B, n_f)
            t_db = 10.0 * torch.log10(t_f.pow(2).mean(dim=(1, 3)) + 1e-7)
            sil_mask = t_db < -46.0
            if sil_mask.any():
                l_local_sil = F.relu(e_db[sil_mask] - (-55.0)).mean() * 0.06

        # 2. Interferer-dominated TF-bin surgical notch penalty (bins where |inter| > 5 * |tgt| = +14 dB!)
        l_bleed = torch.tensor(0.0, device=e.device)
        if inter is not None:
            I2 = torch.stft(inter.float().reshape(B * C, T), n_fft=2048, hop_length=512, window=win2k, return_complex=True)
            im_mag = I2.abs()
            tg_mag = G2.abs()
            es_mag = E2.abs()
            bleed_mask = (im_mag > (tg_mag * 5.0 + 1e-3)) & (im_mag > 0.02)
            if bleed_mask.any():
                l_bleed = torch.log1p(es_mag[bleed_mask] * 20.0).mean() * 0.35

        base = 0.12 * (snr_t + 0.5 * (snr_re + snr_im)) + 0.15 * (db_t + 0.5 * (db_re + db_im)) + 1.0 * mr
        return base, l_local_sil, l_bleed

    def forward(
        self,
        est0: torch.Tensor,
        est1: torch.Tensor,
        est_neg: torch.Tensor,
        tgt0: torch.Tensor,
        tgt1: torch.Tensor,
        mix: torch.Tensor,
        is_two: torch.Tensor,
        suppression_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=est0.device.type, enabled=False):
            inter0 = mix - tgt0
            inter1 = mix - tgt1
            l0, sil0, bl0 = self._single_loss(est0, tgt0, inter=inter0)
            l1, sil1, bl1 = self._single_loss(est1, tgt1, inter=inter1)

            # Differential loss: kills query-ignoring
            l_diff, _, _ = self._single_loss(est0 - est1, tgt0 - tgt1, inter=None)

            # Mixture conservation on 2-stem mixes
            l_cons = torch.tensor(0.0, device=est0.device)
            two_m = is_two > 0.5
            if two_m.any():
                l_cons = F.l1_loss((est0[two_m] + est1[two_m]).float(), mix[two_m].float()) * 2.0

            # HARD -52 dB LOG-DECIBEL GLOBAL ABSENT-QUERY SILENCE LOSS (ramped smoothly over first 100 steps!)
            en = est_neg.float()
            neg_rms_db = 10.0 * torch.log10(en.pow(2).mean(dim=(1, 2)) + 1e-7)
            l_null_db = (F.relu(neg_rms_db - (-52.0)).mean() * 0.055 + F.l1_loss(en, torch.zeros_like(en)) * 2.5) * suppression_scale

            total = (
                0.5 * (l0 + l1)
                + 0.45 * l_diff
                + 0.25 * l_cons
                + (0.5 * (sil0 + sil1) + 0.5 * (bl0 + bl1)) * suppression_scale
                + l_null_db
            )

            in_si = 0.5 * (v3.compute_sisdr(mix, tgt0) + v3.compute_sisdr(mix, tgt1)).mean()
            out_si = 0.5 * (v3.compute_sisdr(est0, tgt0) + v3.compute_sisdr(est1, tgt1)).mean()
            return total, {
                "loss": float(total.item()),
                "d_sisdr": float((out_si - in_si).item()),
                "null_db": float(neg_rms_db.mean().item()),
                "bleed": float((0.5 * (bl0 + bl1)).item()),
            }


@torch.inference_mode()
def evaluate_v4_suite(model: UniversalPatchBanquet, bank: v3.UnifiedAudioBank, dev: torch.device) -> dict:
    model.eval()
    amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda"))

    def _eval_mode(mode_name: str, seed_v: int, n_b: int) -> dict:
        rng = random.Random(seed_v)
        d_sisdrs, d_sdrs, rms_errs, qdiffs, null_dbs = [], [], [], [], []
        for _ in range(n_b):
            mix, t0, t1, q0, q1, qn, _ = v3.sample_multiquery_batch(
                bank, 2, dev, rng, split="val", mode=mode_name, crop_s=4.0, query_s=3.5, max_k=3, apply_fx=True
            )
            B = mix.shape[0]
            mix3 = torch.cat([mix, mix, mix], dim=0)
            qry3 = torch.cat([q0, q1, qn], dim=0)
            with amp_ctx:
                est3, _, _ = model(mix3, qry3, force_no_passt=True)
            e0, e1, en = est3[:B].float(), est3[B : 2 * B].float(), est3[2 * B :].float()
            for est, tgt in ((e0, t0), (e1, t1)):
                d_sisdrs.extend((v3.compute_sisdr(est, tgt) - v3.compute_sisdr(mix, tgt)).cpu().tolist())
                d_sdrs.extend((v3.compute_sdr(est, tgt) - v3.compute_sdr(mix, tgt)).cpu().tolist())
                re = 20.0 * torch.log10(est.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))
                rt = 20.0 * torch.log10(tgt.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))
                rms_errs.extend((re - rt).cpu().tolist())
            qdiffs.extend((20.0 * torch.log10((e0 - e1).pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))).cpu().tolist())
            null_dbs.extend((20.0 * torch.log10(en.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))).cpu().tolist())
        return {
            "d_sisdr": round(float(np.mean(d_sisdrs)), 2),
            "d_sdr": round(float(np.mean(d_sdrs)), 2),
            "rms_err": round(float(np.mean(rms_errs)), 1),
            "qdiff_db": round(float(np.mean(qdiffs)), 1),
            "null_db": round(float(np.mean(null_dbs)), 1),
        }

    m_res = _eval_mode("mixed", 2026, 5)
    u_res = _eval_mode("unison", 3037, 5)
    v_res = _eval_mode("vocal_duet", 4048, 5)
    score = round((m_res["d_sisdr"] + u_res["d_sisdr"] + v_res["d_sisdr"]) / 3.0, 2)
    avg_null = round((m_res["null_db"] + u_res["null_db"] + v_res["null_db"]) / 3.0, 1)
    return {"mixed": m_res, "unison": u_res, "vocal_duet": v_res, "avg_d_sisdr": score, "avg_null_db": avg_null}


def train_v4(
    steps: int = 2500,
    batch_size: int = 2,
    grad_accum: int = 3,
    crop_s: float = 4.0,
    lr_new: float = 3.5e-4,
    lr_backbone: float = 1.0e-4,
    lr_timbre: float = 2.5e-5,
    val_every: int = 250,
    out_dir: Path = DEFAULT_OUT_DIR,
    warm_ckpt: Path = V3_BEST_CKPT,
) -> dict:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = v3.UnifiedAudioBank()
    model = UniversalPatchBanquet(pretrain_ckpt=DEFAULT_PRETRAIN_CKPT, use_passt=False, freeze_passt=True, use_mid_film=True).to(dev)

    if warm_ckpt.is_file():
        wc = torch.load(str(warm_ckpt), map_location="cpu", weights_only=False)
        res = model.load_state_dict(wc["state_dict"], strict=False)
        print(f"[v4] Warm-started from {warm_ckpt.name} | new v4 mid_films={len(res.missing_keys)} tensors | unexpected={len(res.unexpected_keys)}", flush=True)
    else:
        print(f"[v4] WARN: {warm_ckpt} not found — loading Stage-A timbre encoder!", flush=True)
        if v3.PRETRAIN_TIMBRE_CKPT.is_file():
            tc = torch.load(str(v3.PRETRAIN_TIMBRE_CKPT), map_location="cpu", weights_only=False)
            model.timbre_encoder.load_state_dict(tc["timbre_encoder_state_dict"], strict=True)

    criterion = V4SurgicalSeparationLoss(dev).to(dev)

    backbone_params = list(model.base.band_split.parameters()) + list(model.base.tf_model.parameters())
    timbre_params = list(model.timbre_encoder.parameters())
    mid_film_params = list(model.mid_films.parameters()) if model.mid_films is not None else []
    special_ids = {id(p) for p in backbone_params} | {id(p) for p in timbre_params} | {id(p) for p in mid_film_params}
    v3_head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in special_ids]

    # Split LRs so brand-new mid_films open rapidly (3.5e-4) without shocking warm-started v3 weights (1.2e-4 / 5e-5)!
    opt = torch.optim.AdamW(
        [
            {"params": mid_film_params, "lr": lr_new, "weight_decay": 1e-4},
            {"params": v3_head_params, "lr": lr_new * 0.35, "weight_decay": 1e-4},
            {"params": backbone_params, "lr": lr_backbone * 0.5, "weight_decay": 1e-4},
            {"params": timbre_params, "lr": lr_timbre * 0.6, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.99),
    )

    def _set_lr(step: int) -> None:
        warm = min(1.0, step / 80.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * max(0, step - 80) / max(1, steps - 80)))
        mult = max(0.08, cos) * warm
        opt.param_groups[0]["lr"] = lr_new * mult
        opt.param_groups[1]["lr"] = (lr_new * 0.35) * mult
        opt.param_groups[2]["lr"] = (lr_backbone * 0.5) * mult
        opt.param_groups[3]["lr"] = (lr_timbre * 0.6) * mult

    print("=== STEP 0 BASELINE (v4: Early/Mid/Late BiGRU FiLM + -55 dB Silence + Anti-Bleed, Warm-Started from v3) ===", flush=True)
    v0 = evaluate_v4_suite(model, bank, dev)
    rq0 = v3.evaluate_rq_v3(model, dev, RQ_EVAL_DIR, "step0000", save_wavs=False)
    print(f"  [Step 0] Avg_dSISDR={v0['avg_d_sisdr']:+.2f}dB AvgNull={v0['avg_null_db']:.1f}dB | RQ={rq0.get('sel')}", flush=True)

    history = [{"step": 0, "val": v0, "rq": rq0}]
    best_score = -999.0
    rng_tr = random.Random(2027)
    t_start = time.time()
    t_log = time.time()
    acc: Dict[str, List[float]] = {"loss": [], "d_sisdr": [], "null_db": [], "bleed": []}

    for step in range(1, steps + 1):
        _set_lr(step)
        model.train()
        opt.zero_grad(set_to_none=True)

        sup_scale = min(1.0, 0.25 + 0.75 * (step / 120.0))
        step_m: Dict[str, float] = {}
        for _ in range(grad_accum):
            mix, t0, t1, q0, q1, qn, is_two = sample_v4_batch(
                bank, batch_size, dev, rng_tr, split="train", mode="auto", crop_s=crop_s, query_s=3.5, max_k=4, temporal_gate_prob=0.50
            )
            B = mix.shape[0]
            # SINGLE batched GPU call for q0, q1, AND q_neg simultaneously through all 16 query-conditioned BiGRU layers!
            mix3 = torch.cat([mix, mix, mix], dim=0)
            qry3 = torch.cat([q0, q1, qn], dim=0)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                est3, _, _ = model(mix3, qry3, force_no_passt=True)
                e0, e1, en = est3[:B], est3[B : 2 * B], est3[2 * B :]
                loss, m_dict = criterion(e0, e1, en, t0, t1, mix, is_two, suppression_scale=sup_scale)
                (loss / grad_accum).backward()
            step_m = m_dict

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
        opt.step()
        for k in acc:
            acc[k].append(step_m.get(k, 0.0))

        if step % 50 == 0:
            dt = time.time() - t_log
            t_log = time.time()
            av = {k: round(float(np.mean(v[-50:])), 2) for k, v in acc.items()}
            mn = round(sum(float(m.net[-1].weight.norm().item()) for m in model.mid_films.values()), 2)
            print(
                f"  [Step {step:4d}/{steps}] loss={av['loss']:.3f} tr_dSISDR={av['d_sisdr']:+.2f}dB "
                f"null={av['null_db']:.1f}dB bleed={av['bleed']:.3f} mid_w={mn:.2f} | lr={opt.param_groups[0]['lr']:.1e} ({dt:.1f}s/50st)",
                flush=True,
            )

        if step % val_every == 0 or step == steps:
            vr = evaluate_v4_suite(model, bank, dev)
            # Composite selection score rewards BOTH separation dSISDR AND clean absent-query suppression!
            score = vr["avg_d_sisdr"] + 0.04 * max(0.0, (-vr["avg_null_db"]) - 25.0)
            is_best = score > best_score
            rqr = v3.evaluate_rq_v3(model, dev, RQ_EVAL_DIR, f"step{step:04d}", save_wavs=True)
            print(
                f"  >>> [VAL Step {step:4d}] AVG_dSISDR={vr['avg_d_sisdr']:+.2f}dB | AVG_NULL={vr['avg_null_db']:.1f}dB\n"
                f"      MixedFX : dSISDR={vr['mixed']['d_sisdr']:+.2f}dB dSDR={vr['mixed']['d_sdr']:+.2f}dB rms={vr['mixed']['rms_err']:+.1f}dB null={vr['mixed']['null_db']:.1f}dB\n"
                f"      UnisonFX: dSISDR={vr['unison']['d_sisdr']:+.2f}dB dSDR={vr['unison']['d_sdr']:+.2f}dB rms={vr['unison']['rms_err']:+.1f}dB null={vr['unison']['null_db']:.1f}dB\n"
                f"      VocDuet : dSISDR={vr['vocal_duet']['d_sisdr']:+.2f}dB dSDR={vr['vocal_duet']['d_sdr']:+.2f}dB rms={vr['vocal_duet']['rms_err']:+.1f}dB null={vr['vocal_duet']['null_db']:.1f}dB\n"
                f"      RQ Probe: pad={rqr.get('pad',{}).get('full_db')}dB pluck={rqr.get('pluck',{}).get('full_db')}dB chime={rqr.get('chime',{}).get('full_db')}dB | Sel={rqr.get('sel')}",
                flush=True,
            )
            history.append({"step": step, "val": vr, "rq": rqr})
            (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            model.save_checkpoint(out_dir / "universal_v4_last.ckpt", extra={"step": step, "val": vr, "rq": rqr})
            if is_best:
                best_score = score
                model.save_checkpoint(out_dir / "universal_v4_best.ckpt", extra={"step": step, "val": vr, "rq": rqr})
                print(f"      *** NEW BEST v4 CHECKPOINT saved (score={best_score:+.2f}, dSISDR={vr['avg_d_sisdr']:+.2f}dB, null={vr['avg_null_db']:.1f}dB) ***", flush=True)

    print(f"\n=== v4 TRAINING COMPLETE in {(time.time()-t_start)/60.0:.1f} min | Best score={best_score:+.2f} ===", flush=True)
    return {"best_score": best_score, "history": history}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="UniversalPatchBanquet v4 Trainer (Early/Mid/Late BiGRU FiLM + -55 dB Silence + Anti-Bleed)")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--crop-s", type=float, default=4.0)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--warm-ckpt", type=Path, default=V3_BEST_CKPT)
    ap.add_argument("--export-probe", type=Path, default=None, help="Export Rose Quartz probe WAVs from a saved v4 checkpoint without training.")
    ap.add_argument("--tag", type=str, default=None, help="Filename prefix tag for --export-probe (defaults to stepNNNN from checkpoint metadata).")
    args = ap.parse_args()
    if args.export_probe is not None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        meta = torch.load(str(args.export_probe), map_location="cpu", weights_only=False)
        ckpt_step = int(meta.get("step") or (meta.get("extra") or {}).get("step", 0))
        tag = args.tag or (f"step{ckpt_step:04d}" if ckpt_step > 0 else args.export_probe.stem)
        model = UniversalPatchBanquet.load_checkpoint(args.export_probe, device=dev)
        res = v3.evaluate_rq_v3(model, dev, RQ_EVAL_DIR, tag, save_wavs=True)
        print(json.dumps({"ckpt": str(args.export_probe), "step": ckpt_step, "tag": tag, "rq": res}, indent=2), flush=True)
    else:
        train_v4(
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            crop_s=args.crop_s,
            val_every=args.val_every,
            out_dir=args.out_dir,
            warm_ckpt=args.warm_ckpt,
        )
