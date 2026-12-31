#!/usr/bin/env python3
"""GPU Trainer & Zero-Shot Evaluator v2 for UniversalPatchBanquet (RTX 5070 Ti, bf16).

Upgrades v1 with two foundational breakthroughs:
  1. FULL 12-FAMILY PER-STEM & BUS GPU STUDIO FX (`gpu_studio_fx.py`):
     Every individual instrument stem gets its OWN independent studio FX chain before mixing:
     - Overdrive / Asymmetric Tube-Tape Saturation / Bitcrush
     - Time-Varying Resonant Analog LPF / BPF / HPF Sweeps & Lo-Fi Cassette Band-Limiting
     - Stereo Chorus / Ensemble / Flanger, Sweeping Multi-Stage Phaser, Tremolo & Stereo Auto-Pan
     - Analog Pitch Vibrato / Tape Wow & Flutter
     - Tempo-Synced Stereo & Ping-Pong Delay / Slapback Echo (1/16, 1/8, dotted-1/8, 1/4)
     - Asymmetric Per-Stem Reverb (Room / Plate / Hall / Spring / Gated)
     - Rhythmic 4/4 Sidechain Pumping
     The target stem's FX chain is matched onto its query clip with realistic section drift
     (new LFO phase, +/-30% wet/cutoff drift), PLUS linear shared bus reverb + true attack/release
     RMS bus compression + master soft-clipping on the final mix!

  2. 45% HARD EXACT-UNISON SAME-NOTE MIXING CURRICULUM:
     - 25% Cross-Engine Shared-MIDI Exact-Unison Riff/Melody Pool (Surge + Keyscape + SFZ playing
       the EXACT SAME NOTES AT THE EXACT SAME MILLISECOND!)
     - 20% Same-Role Exact-Unison Chords/Stabs/Bass Pool (`pad_chords`, `keys_comp`, `brass_stabs`,
       `bass_groove` playing identical chords/grooves simultaneously!)
     - 55% Polyphonic Multi-Role In-Key Mixes (2-5 overlapping patches + 25% real stereo stems)
     Prevents the model from cheating via note timing or pitch range — forces true timbral,
     harmonic, stereo, and FX-aware separation!

  3. BALANCED TRUE-STEREO CONDITIONING (55% PaSST Modality Dropout + Active Band Gate):
     Validates every `--val-every` steps on THREE independent unseen scoreboards (both `fused`
     and `pure_timbre` modes):
       (A) Unseen Multi-Role FX Mixtures (`delta_SI_SDR`)
       (B) Unseen EXACT-UNISON Same-Note FX Mixtures (`unison_delta_SI_SDR`)
       (C) Real Unseen `rose_quartz` Stage 1 `other.wav` probe -> WAVs saved for ear audit!
"""
from __future__ import annotations

import argparse
import collections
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

ROOT = Path(__file__).resolve().parents[1]  # soul-midi-pipeline
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_studio_fx as gfx  # noqa: E402
from model_universal_banquet import DEFAULT_PRETRAIN_CKPT, MODEL_FS, UniversalPatchBanquet  # noqa: E402

DEFAULT_BANK_MANIFEST = ROOT / "models" / "general_separator_bank" / "bank_manifest.json"
DEFAULT_OUT_DIR = ROOT / "models" / "banquet" / "universal_v2"
RQ_PROBE_WAV = ROOT / "output" / "rose_quartz" / "deep_split" / "zeroshot_benchmark" / "00_other_probe_orig.wav"
RQ_EVAL_DIR = ROOT / "output" / "rose_quartz" / "deep_split" / "universal_v2_eval"
UNISON_ROLES = ("pad_chords", "keys_comp", "brass_stabs", "bass_groove")


# ---------------------------------------------------------------------------
# Fast RAM-Cached True-Stereo Bank (Standard + Cross-Engine Unison + Real Stems)
# ---------------------------------------------------------------------------
class StereoPatchBank:
    def __init__(self, manifest_path: Path):
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.train_patches: List[dict] = []
        self.val_patches: List[dict] = []
        self.train_by_role: Dict[str, List[dict]] = collections.defaultdict(list)
        self.val_by_role: Dict[str, List[dict]] = collections.defaultdict(list)
        self.train_unison: List[dict] = []
        self.val_unison: List[dict] = []
        self.real_stems: List[dict] = []

        t0 = time.time()
        for item in m.get("patches", []):
            pa, sr_a = sf.read(item["phrase_a"], dtype="float32", always_2d=True)
            pb, sr_b = sf.read(item["phrase_b"], dtype="float32", always_2d=True)
            if sr_a != MODEL_FS or sr_b != MODEL_FS or len(pa) < MODEL_FS * 7 or len(pb) < MODEL_FS * 7:
                continue
            rec = {
                "id": item["id"], "name": item["name"], "engine": item["engine"],
                "role": item["role"], "category": item["category"],
                "a": pa[:, :2].T.astype(np.float16),
                "b": pb[:, :2].T.astype(np.float16),
            }
            if item.get("split") == "val":
                self.val_patches.append(rec)
                self.val_by_role[rec["role"]].append(rec)
            else:
                self.train_patches.append(rec)
                self.train_by_role[rec["role"]].append(rec)

        for item in m.get("unison_patches", []):
            pa_p, pb_p = Path(item["unison_a"]), Path(item["unison_b"])
            if not pa_p.is_file() or not pb_p.is_file():
                continue
            pa, sr_a = sf.read(str(pa_p), dtype="float32", always_2d=True)
            pb, sr_b = sf.read(str(pb_p), dtype="float32", always_2d=True)
            if sr_a != MODEL_FS or sr_b != MODEL_FS or len(pa) < MODEL_FS * 7 or len(pb) < MODEL_FS * 7:
                continue
            rec = {
                "id": item["id"], "name": item["name"], "engine": item["engine"],
                "role": item["role"], "category": item["category"],
                "a": pa[:, :2].T.astype(np.float16),
                "b": pb[:, :2].T.astype(np.float16),
            }
            if item.get("split") == "val":
                self.val_unison.append(rec)
            else:
                self.train_unison.append(rec)

        for rs in m.get("real_stereo_stems", []):
            p = Path(rs["path"])
            if not p.is_file():
                continue
            if "rose_quartz" in str(p).lower() and "other" in p.name.lower():
                continue
            y, sr_r = sf.read(str(p), dtype="float32", always_2d=True)
            if sr_r != MODEL_FS or y.shape[1] < 2 or len(y) < MODEL_FS * 20:
                continue
            self.real_stems.append({"id": rs["id"], "role": rs["role"], "audio": y[:, :2].T.astype(np.float16)})

        ram_mb = (
            sum(r["a"].nbytes + r["b"].nbytes for r in self.train_patches + self.val_patches + self.train_unison + self.val_unison)
            + sum(r["audio"].nbytes for r in self.real_stems)
        ) / (1024 * 1024)
        print(
            f"[BankRAM] Standard={len(self.train_patches)}tr/{len(self.val_patches)}vl | "
            f"ExactUnison={len(self.train_unison)}tr/{len(self.val_unison)}vl | "
            f"RealStems={len(self.real_stems)} ({ram_mb:.1f} MB RAM) in {time.time()-t0:.1f}s",
            flush=True,
        )


def _gpu_resample_speed(x: torch.Tensor, speed: float, target_len: int) -> torch.Tensor:
    orig_shape = x.shape[:-2]
    x2 = x.reshape(-1, x.shape[-2], x.shape[-1])
    new_len = max(64, int(round(x2.shape[-1] / speed)))
    y = F.interpolate(x2, size=new_len, mode="linear", align_corners=False)
    if new_len >= target_len:
        y = y[..., :target_len]
    else:
        y = F.pad(y, (0, target_len - new_len))
    return y.reshape(*orig_shape, x.shape[-2], target_len)


def _gpu_spectral_tilt(x: torch.Tensor, tilt_db: float) -> torch.Tensor:
    if abs(tilt_db) < 0.2:
        return x
    T = x.shape[-1]
    X = torch.fft.rfft(x.float(), dim=-1)
    freqs = torch.linspace(1.0, MODEL_FS / 2.0, X.shape[-1], device=x.device)
    gain_db = torch.clamp(torch.log2(freqs / 1000.0) * (tilt_db / 4.0), -6.0, 6.0)
    return torch.fft.irfft(X * torch.pow(10.0, gain_db / 20.0), n=T, dim=-1).to(x.dtype)


def _slice_active_real_stem(audio_2t: np.ndarray, need_n: int, rng: random.Random) -> Optional[np.ndarray]:
    total = audio_2t.shape[1]
    if total <= need_n + 100:
        return None
    for _ in range(12):
        s0 = rng.randint(0, total - need_n)
        seg = audio_2t[:, s0 : s0 + need_n].astype(np.float32)
        if float(np.sqrt(np.mean(seg ** 2)) + 1e-12) > 0.012:
            pk = float(np.max(np.abs(seg)) + 1e-8)
            return seg * (0.708 / pk)
    return None


def sample_dynamic_batch(
    bank: StereoPatchBank,
    batch_size: int,
    device: torch.device,
    rng: random.Random,
    *,
    split: str = "train",
    mode: str = "auto",   # "auto" (45% unison / 55% mixed), "mixed", or "unison"
    crop_s: float = 4.5,
    query_s: float = 4.0,
    null_prob: float = 0.10,
    real_prob: float = 0.25,
    apply_fx: bool = True,
    return_meta: bool = False,
):
    """Generate `(mix, target, query, clean_target_ref, is_active)` with full 12-family GPU studio FX + unison."""
    is_train = split == "train"
    std_pool = bank.train_patches if is_train else bank.val_patches
    role_map = bank.train_by_role if is_train else bank.val_by_role
    uni_pool = bank.train_unison if is_train else bank.val_unison

    crop_n = int(round(crop_s * MODEL_FS))
    query_n = int(round(query_s * MODEL_FS))
    mix_list, tgt_list, qry_list, ref_list, act_list, meta_list = [], [], [], [], [], []

    for _ in range(batch_size):
        is_null = rng.random() < null_prob

        # Decide mixing regime: Exact-Unison Same-Note vs. Multi-Role Polyphonic
        if mode == "unison":
            regime = "cross_unison" if (len(uni_pool) >= 4 and rng.random() < 0.65) else "role_unison"
        elif mode == "mixed":
            regime = "mixed"
        else:
            r_roll = rng.random()
            if r_roll < 0.25 and len(uni_pool) >= 5:
                regime = "cross_unison"
            elif r_roll < 0.45:
                regime = "role_unison"
            else:
                regime = "mixed"

        if regime == "cross_unison":
            # 2-3 completely different engines playing the EXACT SAME SHARED MIDI NOTES AT THE EXACT SAME MILLISECOND!
            K = min(len(uni_pool) - (1 if is_null else 0), rng.choices([2, 3, 4], weights=[0.45, 0.40, 0.15], k=1)[0])
            picked = rng.sample(uni_pool, K + (1 if is_null else 0))
            mix_patches = picked[:K]
            query_patch = picked[-1] if is_null else picked[0]
        elif regime == "role_unison":
            # Same-role unison (e.g. 2-3 pads playing identical Cm9->Abmaj9 chords, or 2-3 basses playing identical line!)
            valid_roles = [r for r in UNISON_ROLES if len(role_map.get(r, [])) >= (4 if is_null else 3)]
            if valid_roles:
                r_sel = rng.choice(valid_roles)
                r_pool = role_map[r_sel]
                K_uni = min(len(r_pool) - (1 if is_null else 0), rng.choices([2, 3], weights=[0.6, 0.4], k=1)[0])
                picked = rng.sample(r_pool, K_uni + (1 if is_null else 0))
                mix_patches = list(picked[:K_uni])
                query_patch = picked[-1] if is_null else picked[0]
                # Optionally add 1 extra background patch from another role (50% of time)
                if is_train and rng.random() < 0.50:
                    used_ids = {p["id"] for p in picked}
                    extras = [p for p in std_pool if p["id"] not in used_ids]
                    if extras:
                        mix_patches.append(rng.choice(extras))
                K = len(mix_patches)
            else:
                regime = "mixed"

        if regime == "mixed":
            k_choices = [2, 3, 4, 5] if is_train else [3, 4]
            k_weights = [0.15, 0.35, 0.35, 0.15] if is_train else [0.5, 0.5]
            K = min(len(std_pool) - 1, rng.choices(k_choices, weights=k_weights, k=1)[0])
            picked = rng.sample(std_pool, K + (1 if is_null else 0))
            mix_patches = picked[:K]
            query_patch = picked[-1] if is_null else picked[0]

        use_a_for_mix = rng.random() < 0.5
        mix_key = "a" if use_a_for_mix else "b"
        qry_key = "b" if use_a_for_mix else "a"

        # Synchronized pitch/tempo speed factor (+/- 4.5 semitones -> keeps ALL K stems locked in key & beat!)
        speed = rng.uniform(0.77, 1.29) if is_train else rng.uniform(0.88, 1.14)
        eff_bpm = 112.0 * speed
        need_raw = min(int(7.9 * MODEL_FS), int(round(crop_n * speed)) + 512)
        max_off = max(0, int(7.95 * MODEL_FS) - need_raw)
        half_beat = int(round(0.267857 * MODEL_FS))
        n_grid = max(1, max_off // half_beat + 1)
        off_mix = min(max_off, rng.randint(0, n_grid - 1) * half_beat)

        # Sample an INDEPENDENT studio FX chain for EVERY stem in the mixture!
        target_fx_chain: List[Tuple[str, dict]] = []
        stem_meta: List[dict] = []
        stem_tensors: List[torch.Tensor] = []
        for idx_s, p_rec in enumerate(mix_patches):
            seg = p_rec[mix_key][:, off_mix : off_mix + need_raw].astype(np.float32)
            t = torch.from_numpy(seg).to(device)
            t = _gpu_resample_speed(t, speed, crop_n)

            # Random per-stem stereo width & pan
            mid = 0.5 * (t[0] + t[1])
            side = 0.5 * (t[0] - t[1]) * (rng.uniform(0.50, 1.50) if is_train else rng.uniform(0.75, 1.25))
            pan = rng.uniform(-0.35, 0.35) if is_train else rng.uniform(-0.20, 0.20)
            t = torch.stack([(mid + side) * (1.0 - max(0.0, pan)), (mid - side) * (1.0 + min(0.0, pan))], dim=0)

            # Apply rich independent 10-family per-stem studio FX!
            fx_chain: List[Tuple[str, dict]] = []
            if apply_fx:
                fx_chain = gfx.sample_stem_fx_chain(rng, bpm=eff_bpm, active_prob=(0.82 if is_train else 0.70))
                if idx_s == 0:
                    target_fx_chain = fx_chain
                if fx_chain:
                    t = gfx.apply_stem_fx_chain(t, fx_chain)

            # Relative level (target audible: -7 to +3 dB; interferers -10 to +3 dB)
            gain_db = rng.uniform(-7.0, 2.5) if idx_s == 0 else rng.uniform(-10.0, 3.0)
            t = t * (10.0 ** (gain_db / 20.0))
            stem_tensors.append(t)
            stem_meta.append({
                "name": p_rec["name"], "engine": p_rec["engine"], "role": p_rec["role"],
                "fx": [fn for fn, _ in fx_chain], "gain_db": round(gain_db, 1),
            })

        # Hybrid Sim-to-Real: replace 1 interferer with real verified stereo stem (only in mixed train mode!)
        if is_train and regime == "mixed" and bank.real_stems and K >= 2 and rng.random() < real_prob:
            rs = rng.choice(bank.real_stems)
            r_seg = _slice_active_real_stem(rs["audio"], crop_n, rng)
            if r_seg is not None:
                g_r = rng.uniform(-10.0, 2.0)
                rt = torch.from_numpy(r_seg).to(device) * (10.0 ** (g_r / 20.0))
                stem_tensors[-1] = rt
                stem_meta[-1] = {"name": rs["id"], "engine": "real_commercial", "role": rs["role"], "fx": ["real_mix"], "gain_db": round(g_r, 1)}

        stems_k = torch.stack(stem_tensors, dim=0)  # (K, 2, T)

        bus_fx_used: List[str] = []
        # Optional linear shared stereo bus reverb (exact sum conservation!)
        if apply_fx and rng.random() < (0.45 if is_train else 0.30):
            stems_k = gfx.fx_shared_bus_reverb(stems_k, rng)
            bus_fx_used.append("shared_bus_reverb")

        # Build query from OPPOSITE musical phrase (`phrase_B` if mix was `phrase_A`)!
        q_speed = speed * (rng.uniform(0.90, 1.12) if (is_train and rng.random() < 0.40) else 1.0)
        q_need = min(int(7.9 * MODEL_FS), int(round(query_n * q_speed)) + 256)
        q_max = max(0, int(7.95 * MODEL_FS) - q_need)
        q_off = rng.randint(0, q_max) if q_max > 0 else 0
        q_seg = query_patch[qry_key][:, q_off : q_off + q_need].astype(np.float32)
        q_t = torch.from_numpy(q_seg).to(device)
        q_t = _gpu_resample_speed(q_t, q_speed, query_n)

        # Apply MATCHED-WITH-SECTION-DRIFT FX to query so query carries the same FX texture as the stem in the mix!
        q_fx_names: List[str] = []
        if apply_fx:
            q_chain = gfx.sample_stem_fx_chain(rng, bpm=eff_bpm, active_prob=0.70) if is_null else gfx.drift_fx_chain_for_query(target_fx_chain, rng)
            q_fx_names = [fn for fn, _ in q_chain]
            if q_chain:
                q_t = gfx.apply_stem_fx_chain(q_t, q_chain)

        if is_train:
            if rng.random() < 0.5:
                q_t = torch.flip(q_t, dims=[0])  # L/R invariance
            # 25% Noisy self-query bleed (-14 to -24 dB of another stem in the mix!)
            if rng.random() < 0.25 and K >= 2:
                bleed = stems_k[rng.randint(1, K - 1), :, :query_n]
                q_rms = q_t.pow(2).mean().sqrt().clamp_min(1e-5)
                b_rms = bleed.pow(2).mean().sqrt().clamp_min(1e-5)
                q_t = q_t + bleed * (q_rms / b_rms) * (10.0 ** (-rng.uniform(14.0, 24.0) / 20.0))
                q_fx_names.append("self_query_bleed")

        mix_t = stems_k.sum(dim=0)
        if is_null:
            tgt_t = torch.zeros_like(mix_t)
            ref_t = q_t
        else:
            tgt_t = stems_k[0]
            ref_t = stems_k[0, :, :query_n]

        # Global spectral tilt + peak normalization + realistic commercial master bus compression & soft saturation
        if is_train and rng.random() < 0.35:
            tilt = rng.uniform(-3.0, 3.0)
            mix_t = _gpu_spectral_tilt(mix_t, tilt)
            if not is_null:
                tgt_t = _gpu_spectral_tilt(tgt_t, tilt)
            bus_fx_used.append(f"tilt_{tilt:+.1f}dB")

        pk = mix_t.abs().amax().clamp_min(1e-4)
        scale = (rng.uniform(0.65, 0.90) if is_train else 0.85) / pk
        mix_t = mix_t * scale
        tgt_t = tgt_t * scale

        if apply_fx and is_train and rng.random() < 0.38:
            mix_t = gfx.fx_bus_compressor(mix_t, rng)
            bus_fx_used.append("bus_compressor")
        if apply_fx and is_train and rng.random() < 0.30:
            drive = rng.uniform(1.08, 1.75)
            mix_t = torch.tanh(mix_t * drive) / math.tanh(drive)
            bus_fx_used.append("bus_soft_clip")

        q_pk = q_t.abs().amax().clamp_min(1e-4)
        q_t = q_t * (0.85 / q_pk)

        mix_list.append(torch.nan_to_num(mix_t, nan=0.0, posinf=0.0, neginf=0.0))
        tgt_list.append(torch.nan_to_num(tgt_t, nan=0.0, posinf=0.0, neginf=0.0))
        qry_list.append(torch.nan_to_num(q_t, nan=0.0, posinf=0.0, neginf=0.0))
        ref_list.append(torch.nan_to_num(ref_t, nan=0.0, posinf=0.0, neginf=0.0))
        act_list.append(0.0 if is_null else 1.0)
        meta_list.append({
            "regime": regime, "is_null": is_null, "bpm": round(eff_bpm, 1),
            "target": {"name": query_patch["name"], "engine": query_patch["engine"], "role": query_patch["role"]},
            "stems_in_mix": stem_meta, "query_fx": q_fx_names, "bus_fx": bus_fx_used,
        })

    out_tuple = (
        torch.stack(mix_list, dim=0),
        torch.stack(tgt_list, dim=0),
        torch.stack(qry_list, dim=0),
        torch.stack(ref_list, dim=0),
        torch.tensor(act_list, device=device, dtype=torch.float32),
    )
    if return_meta:
        return (*out_tuple, meta_list)
    return out_tuple


# ---------------------------------------------------------------------------
# Composite Physics Loss + MoCo FIFO Queue Patch-Identity InfoNCE
# ---------------------------------------------------------------------------
def compute_sisdr(est: torch.Tensor, tgt: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    e = est.float().reshape(est.shape[0], -1)
    t = tgt.float().reshape(tgt.shape[0], -1)
    e = e - e.mean(dim=-1, keepdim=True)
    t = t - t.mean(dim=-1, keepdim=True)
    dot = (e * t).sum(dim=-1, keepdim=True)
    t_en = (t * t).sum(dim=-1, keepdim=True).clamp_min(eps)
    proj = (dot / t_en) * t
    noise = e - proj
    ratio = (proj.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps)
    return 10.0 * torch.log10(ratio.clamp_min(1e-6))


def compute_sdr_scale_sensitive(est: torch.Tensor, tgt: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Scale-SENSITIVE SDR in dB per batch item `(B,)` — catches quiet/zero collapse that SI-SDR hides!"""
    e = est.float().reshape(est.shape[0], -1)
    t = tgt.float().reshape(tgt.shape[0], -1)
    t_en = (t * t).sum(dim=-1) + eps
    err_en = ((t - e) ** 2).sum(dim=-1) + eps
    return 10.0 * torch.log10((t_en / err_en).clamp_min(1e-6))


def _l1snr_and_db_match(y_pred: torch.Tensor, y_true: torch.Tensor, eps_snr: float = 1e-3, eps_db: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Banquet L1SNR + DecibelMatchLoss (from vendor/query-bandit/core/losses/l1snr.py) to prevent GLU zero-collapse!"""
    B = y_pred.shape[0]
    p = y_pred.reshape(B, -1)
    g = y_true.reshape(B, -1)
    l1_err = torch.mean(torch.abs(p - g), dim=-1)
    l1_true = torch.mean(torch.abs(g), dim=-1)
    l1_snr = -20.0 * torch.log10((l1_true + eps_snr) / (l1_err + eps_snr))

    db_true = 10.0 * torch.log10(eps_db + torch.mean(g * g, dim=-1))
    db_pred = 10.0 * torch.log10(eps_db + torch.mean(p * p, dim=-1))
    db_match = torch.abs(db_pred - db_true)
    return l1_snr.mean(), db_match.mean()


class SeparationPhysicsLoss(nn.Module):
    def __init__(self, device: torch.device, queue_size: int = 64, proj_dim: int = 256):
        super().__init__()
        self.ffts = [512, 1024, 2048]
        self.hops = [128, 256, 512]
        self.wins = {n: torch.hann_window(n, device=device) for n in self.ffts}
        self.queue_size = queue_size
        self.register_buffer("queue", F.normalize(torch.randn(queue_size, proj_dim, device=device), dim=-1))
        self.queue_ptr = 0

    def _update_queue(self, keys: torch.Tensor) -> None:
        k = keys.detach()
        for i in range(k.shape[0]):
            self.queue[self.queue_ptr] = k[i]
            self.queue_ptr = (self.queue_ptr + 1) % self.queue_size

    def forward(
        self,
        est: torch.Tensor,
        tgt: torch.Tensor,
        is_active: torch.Tensor,
        z_qry: Optional[torch.Tensor] = None,
        z_ref: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=est.device.type, enabled=False):
            e, t = est.float(), tgt.float()
            B, C, T = e.shape
            act_mask = is_active > 0.5
            null_mask = ~act_mask

            # 1. Exact Banquet L1SNR + DecibelMatchLoss on ACTIVE targets (makes GLU zero-collapse mathematically impossible!)
            loss_l1snr = torch.tensor(0.0, device=e.device)
            loss_db = torch.tensor(0.0, device=e.device)
            loss_spec_snr = torch.tensor(0.0, device=e.device)
            loss_mr = torch.tensor(0.0, device=e.device)
            mean_sdr = 0.0
            mean_rms_err = 0.0

            if act_mask.any():
                ea, ta = e[act_mask], t[act_mask]
                Na = ea.shape[0]
                l1snr_t, db_t = _l1snr_and_db_match(ea, ta, eps_snr=1e-3, eps_db=1e-5)
                loss_l1snr = l1snr_t
                loss_db = db_t

                # Complex 2048 STFT L1SNR + dB match (exact Banquet time+real+imag objective!)
                win2k = self.wins[2048]
                Ea = torch.stft(ea.reshape(Na * C, T), n_fft=2048, hop_length=512, window=win2k, return_complex=True)
                Ga = torch.stft(ta.reshape(Na * C, T), n_fft=2048, hop_length=512, window=win2k, return_complex=True)
                snr_re, db_re = _l1snr_and_db_match(Ea.real.reshape(Na, -1), Ga.real.reshape(Na, -1), eps_snr=1e-3, eps_db=1e-5)
                snr_im, db_im = _l1snr_and_db_match(Ea.imag.reshape(Na, -1), Ga.imag.reshape(Na, -1), eps_snr=1e-3, eps_db=1e-5)
                loss_spec_snr = 0.5 * (snr_re + snr_im)
                loss_db = loss_db + 0.5 * (db_re + db_im)

                # Multi-res log-magnitude convergence for crisp transients & upper harmonics
                for n_fft, hop in zip(self.ffts, self.hops):
                    win = self.wins[n_fft]
                    Em = torch.stft(ea.reshape(Na * C, T), n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
                    Gm = torch.stft(ta.reshape(Na * C, T), n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
                    loss_mr = loss_mr + F.l1_loss(torch.log1p(Em * 10.0), torch.log1p(Gm * 10.0))
                loss_mr = loss_mr / len(self.ffts)

                sdr = compute_sdr_scale_sensitive(ea, ta)
                mean_sdr = float(sdr.mean().item())
                rms_e = 20.0 * torch.log10(ea.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))
                rms_t = 20.0 * torch.log10(ta.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))
                mean_rms_err = float((rms_e - rms_t).mean().item())

            # 2. Absent-target silence loss (only on null items, scaled moderately so it never pulls active items to 0)
            loss_null = torch.tensor(0.0, device=e.device)
            if null_mask.any():
                en = e[null_mask]
                loss_null = F.l1_loss(en, torch.zeros_like(en)) * 10.0

            # 3. Patch-Identity Contrastive Loss (InfoNCE with FIFO negative queue)
            loss_con = torch.tensor(0.0, device=e.device)
            if z_qry is not None and z_ref is not None and act_mask.any():
                zq, zr = z_qry[act_mask].float(), z_ref[act_mask].float()
                tau = 0.08
                pos_sim = (zq * zr).sum(dim=-1, keepdim=True) / tau
                neg_sim = torch.matmul(zq, self.queue.detach().clone().t().float()) / tau
                logits = torch.cat([pos_sim, neg_sim], dim=-1)
                loss_con = F.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long, device=e.device))
                self._update_queue(zr)

            # Banquet-calibrated composite objective:
            # 0.10 * (time L1SNR + spec L1SNR) + 0.15 * DecibelMatch + 1.0 * MR_LogMag + 0.15 * InfoNCE + null
            total = 0.10 * (loss_l1snr + loss_spec_snr) + 0.15 * loss_db + 1.0 * loss_mr + 0.15 * loss_con + loss_null
            return total, {
                "loss": float(total.item()), "db_err": round(mean_rms_err, 2),
                "mr_stft": float(loss_mr.item()), "sdr": round(mean_sdr, 2), "con": float(loss_con.item()),
            }


# ---------------------------------------------------------------------------
# 3 Independent Unseen Scoreboards (Mixed FX, Exact-Unison FX, Rose Quartz Probe)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_unseen_suite(
    model: UniversalPatchBanquet,
    bank: StereoPatchBank,
    device: torch.device,
    force_no_passt: bool = False,
) -> dict:
    model.eval()
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda"))

    def _run_mode(mode_name: str, seed_val: int, n_batches: int) -> Tuple[float, float, float, float]:
        rng = random.Random(seed_val)
        ins, outs, rms_errs = [], [], []
        for _ in range(n_batches):
            mix, tgt, qry, _, _ = sample_dynamic_batch(
                bank, 3, device, rng, split="val", mode=mode_name, crop_s=4.5, query_s=4.0, null_prob=0.0, real_prob=0.0, apply_fx=True
            )
            with amp_ctx:
                est, _, _ = model(mix, qry, force_no_passt=force_no_passt)
            est = est.float()
            # SCALE-SENSITIVE SDR so quiet/zero collapse CANNOT hide behind scale-invariance!
            ins.extend(compute_sdr_scale_sensitive(mix, tgt).cpu().tolist())
            outs.extend(compute_sdr_scale_sensitive(est, tgt).cpu().tolist())
            re = 20.0 * torch.log10(est.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))
            rt = 20.0 * torch.log10(tgt.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))
            rms_errs.extend((re - rt).cpu().tolist())
        im, om = float(np.mean(ins)), float(np.mean(outs))
        return round(im, 2), round(om, 2), round(om - im, 2), round(float(np.mean(rms_errs)), 1)

    m_in, m_out, m_del, m_rms = _run_mode("mixed", 2026, 5)
    u_in, u_out, u_del, u_rms = _run_mode("unison", 3037, 5)

    # Null silence test
    rng_n = random.Random(4048)
    null_dbs = []
    for _ in range(2):
        mix, _, qry, _, _ = sample_dynamic_batch(
            bank, 3, device, rng_n, split="val", mode="mixed", crop_s=4.5, query_s=4.0, null_prob=1.0, real_prob=0.0, apply_fx=True
        )
        with amp_ctx:
            est, _, _ = model(mix, qry, force_no_passt=force_no_passt)
        null_dbs.extend((20.0 * torch.log10(est.float().pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))).cpu().tolist())

    return {
        "mixed_in_db": m_in, "mixed_out_db": m_out, "mixed_delta_db": m_del, "mixed_rms_err_db": m_rms,
        "unison_in_db": u_in, "unison_out_db": u_out, "unison_delta_db": u_del, "unison_rms_err_db": u_rms,
        "null_rms_db": round(float(np.mean(null_dbs)), 1),
        "combined_delta_db": round(0.5 * (m_del + u_del), 2),
    }


def _rms_db_np(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


@torch.inference_mode()
def evaluate_rose_quartz_probe(
    model: UniversalPatchBanquet,
    device: torch.device,
    out_dir: Path,
    tag: str,
    save_wavs: bool = False,
    force_no_passt: bool = False,
) -> dict:
    if not RQ_PROBE_WAV.is_file():
        return {"rq_probe": "missing"}
    probe, sr = sf.read(str(RQ_PROBE_WAV), dtype="float32", always_2d=True)
    if sr != MODEL_FS or probe.shape[1] < 2:
        return {"rq_probe": "bad_sr"}

    q_pad = probe[int(23.0 * sr) : int(27.0 * sr)]
    q_pluck = probe[int(34.0 * sr) : int(38.0 * sr)]
    q_chime = probe[int(46.0 * sr) : int(50.0 * sr)]

    res = model.separate_multi_numpy(
        probe, {"pad": q_pad, "pluck": q_pluck, "chime": q_chime},
        chunk_s=6.0, hop_s=3.0, device=device, use_bf16=True, force_no_passt=force_no_passt,
    )
    sections = {"intro": (0, 10), "dense_pad": (11, 21), "pad_lead": (22, 32), "pluck_riff": (33, 43), "outro_chime": (44, 54)}
    stats = {}
    suffix = "_pure" if force_no_passt else "_fused"
    for name, wav in res.items():
        sec_rms = {sn: round(_rms_db_np(wav[int(a * sr) : int(b * sr)]), 1) for sn, (a, b) in sections.items()}
        stats[name] = {"full_rms_db": round(_rms_db_np(wav), 1), "sections_db": sec_rms}
        if save_wavs:
            out_dir.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_dir / f"{tag}{suffix}_{name}.wav"), wav, sr, subtype="PCM_24")

    stats["selectivity"] = {
        "pluck_over_pad_in_riff_db": round(stats["pluck"]["sections_db"]["pluck_riff"] - stats["pad"]["sections_db"]["pluck_riff"], 1),
        "pad_over_pluck_in_pad_db": round(stats["pad"]["sections_db"]["dense_pad"] - stats["pluck"]["sections_db"]["dense_pad"], 1),
    }
    return stats


def train(
    manifest_path: Path = DEFAULT_BANK_MANIFEST,
    out_dir: Path = DEFAULT_OUT_DIR,
    steps: int = 2000,
    batch_size: int = 2,
    grad_accum: int = 4,
    crop_s: float = 4.5,
    lr_new: float = 3e-4,
    lr_backbone: float = 6e-5,
    unfreeze_step: int = 200,
    val_every: int = 250,
    seed: int = 42,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = StereoPatchBank(manifest_path)
    model = UniversalPatchBanquet(pretrain_ckpt=DEFAULT_PRETRAIN_CKPT, use_passt=True, freeze_passt=True, passt_drop_p=0.55).to(dev)
    criterion = SeparationPhysicsLoss(device=dev).to(dev)

    backbone_params = list(model.base.band_split.parameters()) + list(model.base.tf_model.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]

    for p in backbone_params:
        p.requires_grad = False

    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": lr_new, "weight_decay": 1e-4},
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.99),
    )

    def _set_lr(step: int) -> None:
        warm = min(1.0, step / 60.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * max(0, step - 60) / max(1, steps - 60)))
        mult = max(0.08, cos) * warm
        opt.param_groups[0]["lr"] = lr_new * mult
        if step >= unfreeze_step:
            u_warm = min(1.0, (step - unfreeze_step + 1) / 100.0)
            opt.param_groups[1]["lr"] = lr_backbone * mult * u_warm
        else:
            opt.param_groups[1]["lr"] = 0.0

    print("=== STEP 0 BASELINE (v2: 12-Family FX + Exact-Unison + Pure-Timbre Check) ===", flush=True)
    v0_p = evaluate_unseen_suite(model, bank, dev, force_no_passt=True)
    rq0_p = evaluate_rose_quartz_probe(model, dev, RQ_EVAL_DIR, "step0000", save_wavs=False, force_no_passt=True)
    print(f"  [Step 0 PURE] MixedDelta={v0_p['mixed_delta_db']:+.2f}dB UnisonDelta={v0_p['unison_delta_db']:+.2f}dB | RQ_pad={rq0_p.get('pad',{}).get('full_rms_db')}dB RQ_pluck={rq0_p.get('pluck',{}).get('full_rms_db')}dB", flush=True)

    history = [{"step": 0, "pure": v0_p, "rq_pure": rq0_p}]
    best_score = -999.0
    rng_tr = random.Random(seed + 19)
    t_start = time.time()
    t_log = time.time()
    acc: Dict[str, List[float]] = {"loss": [], "db_err": [], "mr_stft": [], "sdr": [], "con": []}

    for step in range(1, steps + 1):
        if step == unfreeze_step:
            for p in backbone_params:
                p.requires_grad = True
            print(f"  [Step {step}] Unfroze pretrained BandSplit + 8-layer BiGRU (lr={lr_backbone:.1e})", flush=True)

        _set_lr(step)
        model.train()
        opt.zero_grad(set_to_none=True)

        # Turn null-target silence training ON only after Step 250 so GLU never gets pulled to zero during warmup!
        cur_null_p = 0.0 if step <= 250 else 0.08
        step_m: Dict[str, float] = {}
        for _ in range(grad_accum):
            mix, tgt, qry, ref_tgt, is_act = sample_dynamic_batch(
                bank, batch_size, dev, rng_tr, split="train", mode="auto", crop_s=crop_s, query_s=4.0, null_prob=cur_null_p, real_prob=0.25, apply_fx=True
            )
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                est, _, z_qry = model(mix, qry)
                _, z_ref = model.timbre_encoder(ref_tgt)
                loss, m_dict = criterion(est, tgt, is_act, z_qry=z_qry, z_ref=z_ref)
                (loss / grad_accum).backward()
            step_m = m_dict

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
        opt.step()

        for k in acc:
            acc[k].append(step_m.get(k, 0.0))

        if step % 50 == 0:
            dt = time.time() - t_log
            t_log = time.time()
            avgs = {k: round(float(np.mean(v[-50:])), 3) for k, v in acc.items()}
            pm = float(torch.sigmoid(model.passt_mix_logit).item())
            bn = float(model.band_v.weight.norm().item())
            tn = float(model.timbre_to_film[-1].weight.norm().item())
            print(
                f"  [Step {step:4d}/{steps}] loss={avgs['loss']:.3f} sdr={avgs['sdr']:+.2f}dB rms_err={avgs['db_err']:+.1f}dB "
                f"mr={avgs['mr_stft']:.3f} con={avgs['con']:.2f} | passt_w={pm:.2f} band_w={bn:.2f} timb_w={tn:.2f} | "
                f"lr={opt.param_groups[0]['lr']:.1e} ({dt:.1f}s/50st)",
                flush=True,
            )

        if step % val_every == 0 or step == steps:
            v_pure = evaluate_unseen_suite(model, bank, dev, force_no_passt=True)
            v_fused = evaluate_unseen_suite(model, bank, dev, force_no_passt=False)
            score = max(v_pure["combined_delta_db"], v_fused["combined_delta_db"])
            is_best = score > best_score
            save_w = is_best or step == steps
            rq_pure = evaluate_rose_quartz_probe(model, dev, RQ_EVAL_DIR, f"step{step:04d}", save_wavs=save_w, force_no_passt=True)
            rq_fused = evaluate_rose_quartz_probe(model, dev, RQ_EVAL_DIR, f"step{step:04d}", save_wavs=save_w, force_no_passt=False)
            print(
                f"  >>> [VAL Step {step:4d}]\n"
                f"      PURE-TIMBRE: Mixed={v_pure['mixed_delta_db']:+.2f}dB (rms{v_pure['mixed_rms_err_db']:+.1f}dB) | UNISON={v_pure['unison_delta_db']:+.2f}dB (rms{v_pure['unison_rms_err_db']:+.1f}dB) | Null={v_pure['null_rms_db']:.1f}dB\n"
                f"                   RQ pad={rq_pure.get('pad',{}).get('full_rms_db')}dB pluck={rq_pure.get('pluck',{}).get('full_rms_db')}dB chime={rq_pure.get('chime',{}).get('full_rms_db')}dB | Sel={rq_pure.get('selectivity')}\n"
                f"      FUSED+PASST: Mixed={v_fused['mixed_delta_db']:+.2f}dB (rms{v_fused['mixed_rms_err_db']:+.1f}dB) | UNISON={v_fused['unison_delta_db']:+.2f}dB (rms{v_fused['unison_rms_err_db']:+.1f}dB) | Null={v_fused['null_rms_db']:.1f}dB\n"
                f"                   RQ pad={rq_fused.get('pad',{}).get('full_rms_db')}dB pluck={rq_fused.get('pluck',{}).get('full_rms_db')}dB chime={rq_fused.get('chime',{}).get('full_rms_db')}dB | Sel={rq_fused.get('selectivity')}",
                flush=True,
            )
            history.append({"step": step, "pure": v_pure, "fused": v_fused, "rq_pure": rq_pure, "rq_fused": rq_fused})
            (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            model.save_checkpoint(out_dir / "universal_v2_last.ckpt", extra={"step": step, "pure": v_pure, "fused": v_fused})
            if is_best:
                best_score = score
                model.save_checkpoint(out_dir / "universal_v2_best.ckpt", extra={"step": step, "pure": v_pure, "fused": v_fused})
                print(f"      *** NEW BEST v2 CHECKPOINT saved (combined_delta={best_score:+.2f} dB) ***", flush=True)

    print(f"\n=== v2 TRAINING COMPLETE in {(time.time()-t_start)/60.0:.1f} min | Best Combined Unseen delta={best_score:+.2f} dB ===", flush=True)
    return {"best_combined_delta_db": best_score, "history": history}


def export_training_samples(
    manifest_path: Path,
    export_dir: Path,
    n_mixed: int = 4,
    n_unison: int = 4,
    seed: int = 2026,
) -> dict:
    """Export real v2 training (mixture, target, query) WAV triplets + HTML player on CPU (zero GPU contention!)."""
    dev = torch.device("cpu")
    export_dir.mkdir(parents=True, exist_ok=True)
    bank = StereoPatchBank(manifest_path)
    rng = random.Random(seed)

    records = []
    idx_global = 0
    for mode_name, count in (("mixed", n_mixed), ("unison", n_unison)):
        mix_b, tgt_b, qry_b, _, _, metas = sample_dynamic_batch(
            bank, count, dev, rng, split="train", mode=mode_name, crop_s=6.0, query_s=4.0, null_prob=0.0, real_prob=0.35, apply_fx=True, return_meta=True
        )
        for i in range(count):
            idx_global += 1
            tag = f"{idx_global:02d}_{metas[i]['regime']}"
            f_mix = export_dir / f"{tag}__1_MIXTURE.wav"
            f_tgt = export_dir / f"{tag}__2_TARGET_GROUND_TRUTH.wav"
            f_qry = export_dir / f"{tag}__3_QUERY_PHRASE.wav"
            sf.write(str(f_mix), mix_b[i].numpy().T, MODEL_FS, subtype="PCM_24")
            sf.write(str(f_tgt), tgt_b[i].numpy().T, MODEL_FS, subtype="PCM_24")
            sf.write(str(f_qry), qry_b[i].numpy().T, MODEL_FS, subtype="PCM_24")
            records.append({
                "id": tag,
                "files": {"mix": f_mix.name, "target": f_tgt.name, "query": f_qry.name},
                **metas[i],
            })

    (export_dir / "samples_index.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Build a clean self-contained browser audition page right inside the folder!
    cards = []
    for r in records:
        stems_html = "".join(
            f"<li><b>{'[TARGET] ' if j==0 else ''}{s['name']}</b> ({s['engine']} / {s['role']}, {s['gain_db']:+.1f} dB) — FX: <code>{', '.join(s['fx']) or 'dry'}</code></li>"
            for j, s in enumerate(r["stems_in_mix"])
        )
        badge = "EXACT UNISON (SAME NOTES)" if "unison" in r["regime"] else "MULTI-ROLE POLYPHONIC"
        bcol = "#d97706" if "unison" in r["regime"] else "#2563eb"
        cards.append(
            f"<div class='card'><div class='hdr'><span class='title'>{r['id']}</span>"
            f"<span class='badge' style='background:{bcol}'>{badge}</span>"
            f"<span class='meta'>{r['bpm']} BPM | Bus FX: {', '.join(r['bus_fx']) or 'none'}</span></div>"
            f"<ul>{stems_html}</ul>"
            f"<div class='players'>"
            f"<div><label>1. Full Mixture (Model Input)</label><audio controls preload='none' src='{r['files']['mix']}'></audio></div>"
            f"<div><label>2. Target Stem (Ground Truth)</label><audio controls preload='none' src='{r['files']['target']}'></audio></div>"
            f"<div><label>3. Query Clip (Opposite Phrase, FX: {', '.join(r['query_fx']) or 'dry'})</label><audio controls preload='none' src='{r['files']['query']}'></audio></div>"
            f"</div></div>"
        )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>UniversalPatchBanquet v2 Training Audition</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;max-width:1100px;margin:24px auto;padding:0 16px}"
        "h1{color:#f8fafc;margin-bottom:6px}p.sub{color:#94a3b8;margin-top:0}"
        ".card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:16px;margin:16px 0}"
        ".hdr{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:8px}"
        ".title{font-size:1.1rem;font-weight:700;color:#fff}.badge{padding:3px 9px;border-radius:999px;font-size:.75rem;font-weight:700;color:#fff}"
        ".meta{color:#94a3b8;font-size:.85rem}ul{margin:6px 0 12px 18px;padding:0;font-size:.9rem;line-height:1.5}"
        "code{background:#0f172a;padding:2px 6px;border-radius:4px;color:#38bdf8}"
        ".players{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:12px}"
        "label{display:block;font-size:.8rem;color:#cbd5e1;margin-bottom:4px;font-weight:600}audio{width:100%}</style></head>"
        f"<body><h1>UniversalPatchBanquet v2 — Live Training Mixtures Audition</h1>"
        f"<p class='sub'>Exact 44.1 kHz true-stereo Mixture / Target / Query triplets generated by v2's 12-family Studio FX + Exact-Unison curriculum.</p>"
        f"{''.join(cards)}</body></html>"
    )
    (export_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"[ExportSamples] Exported {len(records)} v2 training triplets + index.html -> {export_dir}", flush=True)
    return {"count": len(records), "dir": str(export_dir), "records": records}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train UniversalPatchBanquet v2 (12-Family FX + Exact-Unison)")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_BANK_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--crop-s", type=float, default=4.5)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--unfreeze-step", type=int, default=200)
    ap.add_argument("--export-samples", type=Path, default=None, help="Export audition WAV triplets + index.html on CPU and exit")
    args = ap.parse_args()
    if args.export_samples is not None:
        export_training_samples(args.manifest, args.export_samples)
    else:
        train(
            manifest_path=args.manifest,
            out_dir=args.out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            crop_s=args.crop_s,
            val_every=args.val_every,
            unfreeze_step=args.unfreeze_step,
        )
