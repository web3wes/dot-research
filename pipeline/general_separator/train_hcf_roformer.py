#!/usr/bin/env python3
"""HCF-RoFormer Phase 1 Trainer — Competitive Multi-Slot + Harmonic-Comb CQT + MixIT Real-Music Remixing.

Trains `HCFRoFormer` end-to-end at true-stereo 44.1 kHz combining:
  1. Competitive K-Slot Supervised Separation (Full Partition AND Partial-Query + Open-World `REST`),
  2. Cross-Octave / Filter-Tilt Query Invariance Augmentation (prevents bright-top vs. dark-bottom splits),
  3. 50% Temporal Enter/Exit Gating + Hard -55 dB Log-dB Silence Loss on absent slots & silent frames,
  4. Real Mined Solo-Bar & Real Vocal Duet Supervised Batches from `genre_corpus/corpus_manifest.json`,
  5. Unlabeled `MixIT` Real-Song Remixing (`M = Real_A + Real_B`) with 4-slot blind competitive
     partitioning + Anti-Over-Grouping Single-Timbre Slot Coherence Regularizer!
  6. Direct apples-to-apples unseen validation against `v4` (`MixedFX`, `UnisonFX`, `VocDuet`,
     and Joint 3-Query + REST unseen *Rose Quartz* probe).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

GEN_DIR = Path(__file__).resolve().parent
PIPE_ROOT = GEN_DIR.parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))

import gpu_studio_fx as gfx
import train_universal_v3 as v3
from model_hcf_roformer import HCFRoFormer, PRETRAIN_TIMBRE_CKPT, build_48_subband_edges
from model_universal_banquet import MODEL_FS
from train_universal_v3 import compute_sdr, compute_sisdr

DEFAULT_OUT_DIR = PIPE_ROOT / "models" / "banquet" / "hcf_phase1"
GENRE_MANIFEST = PIPE_ROOT / "models" / "general_separator_bank" / "genre_corpus" / "corpus_manifest.json"
RQ_PROBE_WAV = PIPE_ROOT / "output" / "rose_quartz" / "deep_split" / "zeroshot_benchmark" / "00_other_probe_orig.wav"
HCF_EVAL_DIR = PIPE_ROOT / "output" / "rose_quartz" / "deep_split" / "hcf_phase1_eval"


def _rms_db_np(x: np.ndarray) -> float:
    return float(20.0 * np.log10(math.sqrt(float(np.mean(x * x, dtype=np.float64)) + 1e-12)))


def _apply_register_filter_aug(q_st: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Register- & Filter-Sweep Query Augmentation (forces full-body cross-register identity!).

    Independently tilts or band-limits query `q_st` `(2, T)` (dark LPF 450-1600 Hz OR bright
    HPF 350-1200 Hz OR gentle pitch/speed shift ±18%) so the model learns that dark verse chords
    and bright opened-filter chorus chords from the same synth are ONE indivisible instrument!
    """
    r = rng.random()
    if r >= 0.45:
        return q_st
    T = q_st.shape[-1]
    with torch.amp.autocast(device_type=q_st.device.type, enabled=False):
        x = q_st.float()
        spec = torch.fft.rfft(x, dim=-1)
        freqs = torch.linspace(0.0, MODEL_FS / 2.0, spec.shape[-1], device=x.device)
        if r < 0.22:
            # Dark resonant LPF sweep (teaches dark query <-> bright full-body stem & vice versa!)
            fc = rng.uniform(450.0, 1800.0)
            gain = 1.0 / torch.sqrt(1.0 + (freqs / fc).pow(4.0))
        elif r < 0.36:
            # Bright HPF tilt (teaches bright query <-> warm full-body stem!)
            fc = rng.uniform(350.0, 1300.0)
            gain = (freqs / fc).pow(2.0) / torch.sqrt(1.0 + (freqs / fc).pow(4.0))
            gain = 0.15 + 0.85 * gain
        else:
            # Subtle register shift (±12..25% speed resample + loop/crop back to T)
            ratio = rng.choice([rng.uniform(0.75, 0.88), rng.uniform(1.14, 1.32)])
            n_new = max(1024, int(round(T / ratio)))
            rs = F.interpolate(x.unsqueeze(0), size=n_new, mode="linear", align_corners=False)[0]
            if n_new >= T:
                out = rs[:, :T]
            else:
                reps = (T + n_new - 1) // n_new
                out = rs.repeat(1, reps)[:, :T]
            return out
        y = torch.fft.irfft(spec * gain[None, :], n=T, dim=-1)
        # Re-match RMS to original query
        r_in = x.pow(2).mean().sqrt().clamp_min(1e-5)
        r_out = y.pow(2).mean().sqrt().clamp_min(1e-5)
        return y * (r_in / r_out)


def _pitch_shift_fast_np(seg_st: np.ndarray, semitones: float, sr: int = MODEL_FS) -> np.ndarray:
    """Fast studio-style pitch/formant shift via soxr resample + time wrap/pad (preserves stereo width)."""
    import soxr
    if abs(semitones) < 0.15 or len(seg_st) < 2048:
        return seg_st
    ratio = 2.0 ** (semitones / 12.0)
    # Resample at sr / ratio -> shifts pitch & formant by `semitones` (authentic R&B / Kaytranada vocal harmony/chop!)
    target_sr = max(16000, min(96000, int(round(sr / ratio))))
    shifted = soxr.resample(seg_st.astype(np.float32), sr, target_sr, quality="HQ").astype(np.float32)
    n = len(seg_st)
    if len(shifted) >= n:
        return shifted[:n]
    reps = (n + len(shifted) - 1) // max(1, len(shifted))
    return np.tile(shifted, (reps, 1))[:n]


def _make_vocal_chop_np(seg_st: np.ndarray, semitones: float, rng: random.Random, sr: int = MODEL_FS) -> np.ndarray:
    """Create a rhythmic looped/pitched vocal-as-instrument chop (Kaytranada / Toro y Moi / Smino style)."""
    n = len(seg_st)
    chop_s = rng.choice([0.5, 0.75, 1.0, 1.25])
    chop_n = max(4096, min(n, int(round(chop_s * sr))))
    st = rng.randint(0, max(0, n - chop_n))
    sl = _pitch_shift_fast_np(seg_st[st : st + chop_n], semitones, sr=sr)
    # Smooth 15 ms edge fade to avoid clicks on loop boundaries
    fade = min(int(0.015 * sr), len(sl) // 4)
    if fade > 8:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        sl = sl.copy()
        sl[:fade] *= ramp
        sl[-fade:] *= ramp[::-1]
    reps = (n + len(sl) - 1) // max(1, len(sl))
    return np.tile(sl, (reps, 1))[:n]


def _treat_vocal_part_torch(x: torch.Tensor, style: str, rng: random.Random) -> torch.Tensor:
    """Apply realistic studio vocal-arrangement differentiation (pan, bandpass ad-lib, delay, stereo double)."""
    # x: (2, T) on GPU
    t_len = x.shape[-1]
    dev = x.device
    if style == "lead_center":
        mid = 0.5 * (x[0] + x[1])
        side = 0.5 * (x[0] - x[1]) * rng.uniform(0.25, 0.65)
        return torch.stack([mid + side, mid - side], dim=0)
    if style == "wide_harmony":
        # Classic wide stereo harmony double: 12-26 ms Haas micro-delay + slight warm LPF + wide stereo
        d = int(rng.uniform(0.012, 0.026) * MODEL_FS)
        y = x.clone()
        if rng.random() < 0.5:
            y[1] = torch.roll(x[1], shifts=d, dims=-1)
            y[1, :d] = 0.0
        else:
            y[0] = torch.roll(x[0], shifts=d, dims=-1)
            y[0, :d] = 0.0
        pan = rng.uniform(0.25, 0.75)
        y[0] *= math.cos(pan * math.pi * 0.5) * 1.35
        y[1] *= math.sin(pan * math.pi * 0.5) * 1.35
        return y
    if style == "adlib_bandpass":
        # Telephone / radio R&B ad-lib EQ (350-3400 Hz) + slapback echo + off-center pan
        X = torch.fft.rfft(x.float(), dim=-1)
        freqs = torch.fft.rfftfreq(t_len, d=1.0 / MODEL_FS, device=dev)
        hp = 1.0 / (1.0 + (360.0 / freqs.clamp_min(1.0)).pow(4))
        lp = 1.0 / (1.0 + (freqs / 3400.0).pow(4))
        y = torch.fft.irfft(X * (hp * lp)[None, :], n=t_len, dim=-1)
        slap = int(rng.uniform(0.085, 0.145) * MODEL_FS)
        if slap < t_len:
            echo = torch.zeros_like(y)
            echo[:, slap:] = y[:, :-slap] * rng.uniform(0.22, 0.42)
            y = y + echo
        pan = rng.choice([rng.uniform(0.10, 0.28), rng.uniform(0.72, 0.90)])
        y[0] *= math.cos(pan * math.pi * 0.5) * 1.35
        y[1] *= math.sin(pan * math.pi * 0.5) * 1.35
        return y
    if style == "pan_left":
        pan = rng.uniform(0.08, 0.28)
        y = x.clone()
        y[0] *= math.cos(pan * math.pi * 0.5) * 1.35
        y[1] *= math.sin(pan * math.pi * 0.5) * 1.35
        return y
    if style == "pan_right":
        pan = rng.uniform(0.72, 0.92)
        y = x.clone()
        y[0] *= math.cos(pan * math.pi * 0.5) * 1.35
        y[1] *= math.sin(pan * math.pi * 0.5) * 1.35
        return y
    if style == "ambient_back":
        # Warm soft-LPF background harmony bed + diffuse stereo taps
        X = torch.fft.rfft(x.float(), dim=-1)
        freqs = torch.fft.rfftfreq(t_len, d=1.0 / MODEL_FS, device=dev)
        lp = 1.0 / (1.0 + (freqs / rng.uniform(3200.0, 5200.0)).pow(3))
        y = torch.fft.irfft(X * lp[None, :], n=t_len, dim=-1)
        d1, d2 = int(rng.uniform(0.028, 0.055) * MODEL_FS), int(rng.uniform(0.065, 0.115) * MODEL_FS)
        out_y = y.clone()
        if d1 < t_len:
            out_y[0, d1:] += y[1, :-d1] * 0.30
        if d2 < t_len:
            out_y[1, d2:] += y[0, :-d2] * 0.25
        return out_y
    if style == "chop_vintage":
        # Vintage warm lo-fi filter (200-5200 Hz) + stereo bounce
        X = torch.fft.rfft(x.float(), dim=-1)
        freqs = torch.fft.rfftfreq(t_len, d=1.0 / MODEL_FS, device=dev)
        hp = 1.0 / (1.0 + (200.0 / freqs.clamp_min(1.0)).pow(3))
        lp = 1.0 / (1.0 + (freqs / rng.uniform(3800.0, 6200.0)).pow(3))
        return torch.fft.irfft(X * (hp * lp)[None, :], n=t_len, dim=-1)
    return x


def _pack_variable_slots(
    stems: List[torch.Tensor],
    queries: List[torch.Tensor],
    neg_queries: List[torch.Tensor],
    q_slots_n: int,
    dev: torch.device,
    rng: random.Random,
    is_train: bool,
    force_partial: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ANY arbitrary K_act active sources into Q_slots query slots + 1 Open-World REST slot,
    with BALANCED active-slot vs REST prior (~70% query slots active, ~35-40% REST active)!

    CRITICAL INVARIANT (prevents REST-dump / gate-collapse!):
      - Previously, decoupling `Q_slots` from `K_act` made `REST` active 74% of the time and
        queried slots silent 51% of the time -> the model dumped everything into REST (-9 dB RMS!).
      - Now: `q_slots_n` is chosen to match the batch's `K_act` (~60% complete partition `REST==0`
        with `n_pos = min(k_act, q_slots_n - 1)` or `k_act` when `k_act == q_slots_n`; ~40% open-world
        partial partition where `REST` absorbs 1..2 hidden sources) so queried slots stay ~70% active
        and MUST extract full unity-gain stems across ALL `K_act in {2, 3, 4, 5, 6}`!
    """
    k_act = len(stems)
    zeros = torch.zeros_like(stems[0])
    if is_train:
        use_partial = force_partial if force_partial is not None else (k_act >= 3 and rng.random() < 0.38)
        if use_partial and k_act >= 3:
            # Leave 1..2 active sources in REST, query all remaining active sources that fit (keeping >=1 neg slot!)
            n_rest = 1 if (k_act <= 3 or rng.random() < 0.65) else 2
            n_pos = max(1, min(k_act - n_rest, max(1, q_slots_n - 1)))
        else:
            # Complete partition (REST == 0 when k_act <= q_slots_n): query ALL active sources!
            n_pos = min(k_act, q_slots_n)
            # Keep 1 absent negative slot whenever k_act < q_slots_n
            if k_act <= q_slots_n - 1:
                n_pos = k_act
    else:
        n_pos = min(k_act, 3, q_slots_n)

    q_slots: List[torch.Tensor] = list(queries[:n_pos])
    t_slots: List[torch.Tensor] = list(stems[:n_pos])
    t_rest = sum(stems[n_pos:], zeros) if n_pos < k_act else zeros

    n_neg_need = q_slots_n - n_pos
    for ni in range(n_neg_need):
        q_slots.append(neg_queries[ni % len(neg_queries)])
        t_slots.append(zeros)

    if is_train:
        perm = list(range(q_slots_n))
        rng.shuffle(perm)
        q_slots = [q_slots[p] for p in perm]
        t_slots = [t_slots[p] for p in perm]

    tgts = torch.stack(t_slots + [t_rest], dim=0)   # (Q+1, 2, T)
    qrys = torch.stack(q_slots, dim=0)              # (Q, 2, Tq)
    pm = torch.ones((q_slots_n + 1,), dtype=torch.bool, device=dev)
    return tgts, qrys, pm


def _sample_batch_k_and_q(rng: random.Random, is_train: bool) -> Tuple[int, int, bool]:
    """Sample coupled `(K_act, Q_slots, use_partial)` for a training microbatch across ALL arbitrary N in {2..6}!

    Guarantees:
      - Full arbitrary coverage: K_act in {2, 3, 4, 5, 6}, Q_slots in {3, 4, 5, 6}.
      - ~62% complete partitions (`REST == 0`, 1 absent neg slot when K_act <= 5) + ~38% open-world REST!
      - Query slots stay ~70% active & REST stays ~38% active -> ZERO REST-dump collapse!
    """
    if not is_train:
        return 3, 4, False
    k_act = rng.choices([2, 3, 4, 5, 6], weights=[0.18, 0.32, 0.25, 0.15, 0.10], k=1)[0]
    use_partial = (k_act >= 3) and (rng.random() < 0.38)
    if use_partial:
        # Partial open-world mix: REST holds 1..2 sources, query slots hold remaining + 1 absent neg
        q_slots_n = max(3, min(6, k_act))
    else:
        # Complete mix: query ALL K_act active sources + 1 absent neg slot (when K_act <= 5; at K=6 all 6 active + REST=0!)
        q_slots_n = min(6, k_act + 1)
    return k_act, q_slots_n, use_partial


class GenreCorpusBank:
    """Loads neural-purity-audited real-music stems with low-RAM direct FLAC seeking + dual MixIT
    (`other` & `backing_vocal`) + real commercial multi-synth + natural un-shifted same-singer vocal stacks!

    ZERO-SHORTCUT PURITY RULES:
      - ALL neural-purity-verified real commercial single-synth `other` solo bars (`qa_supervised == True`
        after Stage-1 HCF-RoFormer self-extraction residual + 4-way sub-window timbre consistency + band-envelope
        coherence gates) ENTER supervised training (`self.real_synth_tr/vl`) AND explicit Real-Synth vs Real-Synth mixes!
      - Multi-synth `other.flac` stems (all 48 songs) ALSO train via balanced `MixIT` (`0.40x` regularizer weight)
        for dense studio glue without softening sharp supervised gates.
      - Natural un-shifted same-singer vocal stacks pick genuinely distinct natural register phrases (low vs high
        spectral centroid) from the same singer's `lead_vocal_dry` — ZERO formant-distorting resampling!
      - Resampled pitch-shifting is strictly restricted to authentic `vocal_chop` samples (Kaytranada/Smino style).
    """

    def __init__(self, manifest_path: Path = GENRE_MANIFEST):
        self.songs_tr: List[dict] = []                 # All `other.flac` songs (MixIT)
        self.songs_vl: List[dict] = []
        self.voc_mixit_tr: List[Tuple[str, str]] = []  # All `backing_vocal.flac` (Vocal MixIT)
        self.voc_mixit_vl: List[Tuple[str, str]] = []
        self.real_synth_tr: List[Tuple[str, str]] = [] # Neural-purity-verified REAL commercial single-synth `other` bars!
        self.real_synth_vl: List[Tuple[str, str]] = []
        self.solo_tr: List[Tuple[str, str]] = []       # All QA-passed real instruments (`bass`, `piano`, `guitar`, clean bars + verified real synths!)
        self.solo_vl: List[Tuple[str, str]] = []
        self.voc_tr: List[Tuple[str, str]] = []        # Clean `lead_vocal` & `lead_vocal_dry`
        self.voc_vl: List[Tuple[str, str]] = []
        self.lead_dry_tr: List[Tuple[str, str]] = []   # Clean `lead_vocal_dry` for natural un-shifted same-singer stacks
        self.lead_dry_vl: List[Tuple[str, str]] = []
        self.harm_tr: List[Tuple[str, str, str]] = []  # ONLY phase-invariant `harmony_qa == PASS` lead+backing pairs
        self.harm_vl: List[Tuple[str, str, str]] = []
        self.excluded_slugs: set = set()
        self._short_cache: Dict[str, np.ndarray] = {}
        self._frame_lens: Dict[str, int] = {}

        if not manifest_path.is_file():
            return
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for sl_ex in data.get("excluded_slugs", []):
            self.excluded_slugs.add(str(sl_ex).lower())
        for s in data.get("songs", []):
            sl_low = str(s.get("slug", "")).lower()
            if s.get("excluded") or s.get("split") not in ("train", "val") or sl_low in self.excluded_slugs:
                if sl_low:
                    self.excluded_slugs.add(sl_low)
                continue
            is_val = s.get("split") == "val"
            stems = s.get("stems", {})
            if "other" in stems and Path(stems["other"]["path"]).is_file():
                (self.songs_vl if is_val else self.songs_tr).append(s)
            if "backing_vocal" in stems and Path(stems["backing_vocal"]["path"]).is_file():
                (self.voc_mixit_vl if is_val else self.voc_mixit_tr).append((s["slug"], stems["backing_vocal"]["path"]))

            # ALL neural-purity-verified solo bars — INCLUDING verified single-synth `other` bars!
            for b in s.get("solo_bars", []):
                if not b.get("qa_supervised", False):
                    continue
                if Path(b["path"]).is_file():
                    (self.solo_vl if is_val else self.solo_tr).append((s["slug"], b["path"]))
                    if b.get("stem_kind") == "other":
                        (self.real_synth_vl if is_val else self.real_synth_tr).append((s["slug"], b["path"]))

            # Dedicated Stage-1 single-instrument stems ONLY if they passed active-p90 bleed QA!
            for ik in ("piano", "guitar", "bass"):
                if ik in stems and stems[ik].get("qa_supervised", True) and Path(stems[ik]["path"]).is_file():
                    (self.solo_vl if is_val else self.solo_tr).append((s["slug"], stems[ik]["path"]))

            # Clean lead vocals (lead_vocal + lead_vocal_dry); backing_vocal only if harmony_qa passed!
            for vk in ("lead_vocal", "lead_vocal_dry"):
                if vk in stems and Path(stems[vk]["path"]).is_file():
                    (self.voc_vl if is_val else self.voc_tr).append((s["slug"], stems[vk]["path"]))
            dry_k = "lead_vocal_dry" if ("lead_vocal_dry" in stems and Path(stems["lead_vocal_dry"]["path"]).is_file()) else (
                "lead_vocal" if ("lead_vocal" in stems and Path(stems["lead_vocal"]["path"]).is_file()) else None
            )
            if dry_k is not None:
                (self.lead_dry_vl if is_val else self.lead_dry_tr).append((s["slug"], stems[dry_k]["path"]))

            hqa = s.get("harmony_qa", {})
            if hqa.get("qa_supervised", False) and "lead_vocal" in stems and "backing_vocal" in stems:
                lp, bp = stems["lead_vocal"]["path"], stems["backing_vocal"]["path"]
                if Path(lp).is_file() and Path(bp).is_file():
                    (self.harm_vl if is_val else self.harm_tr).append((s["slug"], lp, bp))

    def has_mixit(self, split: str = "train") -> bool:
        pool = self.songs_tr if split == "train" else self.songs_vl
        return len(pool) >= 2

    def has_real_solos(self, split: str = "train") -> bool:
        solos = self.solo_tr if split == "train" else self.solo_vl
        vocs = self.voc_tr if split == "train" else self.voc_vl
        songs = {sl for sl, _ in (solos + vocs)}
        return len(songs) >= 5

    def has_real_vocals(self, split: str = "train") -> bool:
        pool = self.voc_tr if split == "train" else self.voc_vl
        singers = {sl for sl, _ in pool}
        return len(singers) >= 4

    def _get_frames(self, path: str) -> int:
        n = self._frame_lens.get(path)
        if n is None:
            n = int(sf.info(path).frames)
            self._frame_lens[path] = n
        return n

    def _read_slice(self, path: str, start: int, length: int) -> np.ndarray:
        """Low-RAM direct FLAC seek for long stems; RAM cache for short <=12s solo bars."""
        n = self._get_frames(path)
        if n <= int(12.5 * MODEL_FS):
            arr = self._short_cache.get(path)
            if arr is None:
                arr, _ = sf.read(path, dtype="float32", always_2d=True)
                arr = arr[:, :2].astype(np.float32)
                self._short_cache[path] = arr
            if len(arr) <= length:
                reps = (length + len(arr) - 1) // max(1, len(arr))
                return np.tile(arr, (reps, 1))[:length]
            st = max(0, min(start, len(arr) - length))
            return arr[st : st + length]
        if n <= length:
            arr, _ = sf.read(path, dtype="float32", always_2d=True)
            arr = arr[:, :2].astype(np.float32)
            reps = (length + len(arr) - 1) // max(1, len(arr))
            return np.tile(arr, (reps, 1))[:length]
        st = max(0, min(start, n - length))
        arr, _ = sf.read(path, start=st, stop=st + length, dtype="float32", always_2d=True)
        return arr[:, :2].astype(np.float32)

    def _load_crop(
        self, path: str, crop_n: int, rng: random.Random, avoid_offs: Optional[List[int]] = None, min_rms_db: float = -33.0
    ) -> Tuple[np.ndarray, int]:
        n = self._get_frames(path)
        if n <= crop_n:
            return self._read_slice(path, 0, crop_n), 0
        best_seg, best_off, best_rms = None, 0, -120.0
        for _ in range(12):
            off = rng.randint(0, n - crop_n)
            if avoid_offs and n > crop_n * 2:
                if any(abs(off - ao) < int(crop_n * 0.65) for ao in avoid_offs):
                    continue
            seg = self._read_slice(path, off, crop_n)
            r = _rms_db_np(seg)
            if r > min_rms_db:
                return seg, off
            if r > best_rms:
                best_rms, best_seg, best_off = r, seg, off
        if best_seg is None:
            best_seg = self._read_slice(path, 0, crop_n)
        return best_seg, best_off

    def _load_pair(self, path: str, crop_n: int, query_n: int, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
        n = self._get_frames(path)
        if n >= crop_n + query_n:
            s_np, off_m = self._load_crop(path, crop_n, rng)
            q_np, _ = self._load_crop(path, query_n, rng, avoid_offs=[off_m])
            return s_np, q_np
        arr = self._read_slice(path, 0, n)
        mid_n = max(1024, len(arr) // 2)
        if rng.random() < 0.5:
            s_base, q_base = arr[:mid_n], arr[mid_n:]
        else:
            s_base, q_base = arr[mid_n:], arr[:mid_n]
        s_np = np.tile(s_base, ((crop_n + len(s_base) - 1) // len(s_base), 1))[:crop_n]
        q_np = np.tile(q_base, ((query_n + len(q_base) - 1) // len(q_base), 1))[:query_n]
        return s_np, q_np

    def sample_mixit_batch(self, batch_size: int, crop_n: int, dev: torch.device, rng: random.Random, split: str = "train") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(M = X_A + X_B, X_A, X_B)` of shape `(B, 2, T)` from DISTINCT real commercial songs!
          - 75%: Dense multi-synth `other.flac` (+ optional `piano`/`guitar` bed) from two distinct songs.
          - 25%: Dense real R&B `backing_vocal.flac` stacks (`backing_A + backing_B`) to un-stack choirs/harmonies!
        """
        pool = self.songs_tr if split == "train" else self.songs_vl
        vpool = self.voc_mixit_tr if split == "train" else self.voc_mixit_vl
        xa_l, xb_l = [], []
        for _ in range(batch_size):
            if split == "train" and len(vpool) >= 2 and rng.random() < 0.25:
                (_, pa), (_, pb) = rng.sample(vpool, 2)
                a_np, _ = self._load_crop(pa, crop_n, rng, min_rms_db=-35.0)
                b_np, _ = self._load_crop(pb, crop_n, rng, min_rms_db=-35.0)
                a_t = torch.from_numpy(a_np.T.copy()).to(dev)
                b_t = torch.from_numpy(b_np.T.copy()).to(dev)
            else:
                s1, s2 = rng.sample(pool, 2)
                def _song_bed(s: dict) -> torch.Tensor:
                    st = s["stems"]
                    a, off = self._load_crop(st["other"]["path"], crop_n, rng)
                    bed = torch.from_numpy(a.T.copy()).to(dev)
                    if split == "train" and rng.random() < 0.30:
                        for extra_k in ("piano", "guitar"):
                            if extra_k in st and Path(st[extra_k]["path"]).is_file() and rng.random() < 0.65:
                                if off + crop_n <= self._get_frames(st[extra_k]["path"]):
                                    arr_e = self._read_slice(st[extra_k]["path"], off, crop_n)
                                    bed = bed + torch.from_numpy(arr_e.T.copy()).to(dev)
                    return bed
                a_t = _song_bed(s1)
                b_t = _song_bed(s2)

            ra = a_t.pow(2).mean().sqrt().clamp_min(1e-5)
            rb = b_t.pow(2).mean().sqrt().clamp_min(1e-5)
            ga = 0.10 * (10.0 ** (rng.uniform(-3.0, 3.0) / 20.0))
            gb = 0.10 * (10.0 ** (rng.uniform(-3.0, 3.0) / 20.0))
            xa_l.append(a_t * (ga / ra))
            xb_l.append(b_t * (gb / rb))
        xa = torch.stack(xa_l, dim=0)
        xb = torch.stack(xb_l, dim=0)
        mix = xa + xb
        pk = mix.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        sc = 0.85 / pk
        return mix * sc, xa * sc, xb * sc

    @staticmethod
    def _spec_centroid_hz(seg_st: np.ndarray, sr: int = MODEL_FS) -> float:
        mono = 0.5 * (seg_st[:, 0] + seg_st[:, 1])
        mag = np.abs(np.fft.rfft(mono[::4])) + 1e-9
        freqs = np.fft.rfftfreq(len(mono[::4]), d=4.0 / sr)
        return float(np.sum(freqs * mag) / np.sum(mag))

    def sample_real_solo_batch(
        self, batch_size: int, crop_n: int, query_n: int, dev: torch.device, rng: random.Random, split: str = "train"
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Sample exact-ground-truth neural-purity-audited real commercial mixtures with ARBITRARY K_act in {2..6}
        AND ARBITRARY query slot count Q in {2..6} (+1 Open-World REST slot) across 5 regimes:
          - 30%: REAL COMMERCIAL MULTI-SYNTH MIXES (2-6 distinct neural-verified single-synth `other` bars!)
          - 25%: NATURAL UN-SHIFTED ARBITRARY 2-6 PART VOCAL STACKS (same singer + optional choir voices — ZERO formant shift!)
          - 20%: VERIFIED LOW-BLEED SAME-SONG R&B Lead + Backing Harmonies + 1-4 Real Instruments (`harmony_qa == PASS`)
          - 15%: Clean Stage-1 real single-instrument mixes (2-6 real `bass`/`piano`/`guitar`/`lead_vocal`/`real_synth`)
          - 10%: Authentic Pitched/Looped Vocal-as-Instrument Chop + Real Lead Vocal + 1-4 Real Instruments
        """
        is_train = split == "train"
        solos = self.solo_tr if is_train else self.solo_vl
        synths = self.real_synth_tr if is_train else self.real_synth_vl
        vocs = self.voc_tr if is_train else self.voc_vl
        dry_vocs = self.lead_dry_tr if is_train else self.lead_dry_vl
        harms = self.harm_tr if is_train else self.harm_vl
        combined = solos + vocs
        by_song: Dict[str, List[str]] = {}
        for sl, p in combined:
            by_song.setdefault(sl, []).append(p)
        synth_by_song: Dict[str, List[str]] = {}
        for sl, p in synths:
            synth_by_song.setdefault(sl, []).append(p)
        synth_songs = list(synth_by_song.keys())
        songs = list(by_song.keys())
        if len(songs) < 5:
            return None

        # Coupled arbitrary `(K_act, Q_slots, use_partial)` -> ~70% active query slots & ~38% REST (ZERO REST collapse!)
        k_act_batch, q_slots_n, use_partial_batch = _sample_batch_k_and_q(rng, is_train)
        vocal_styles = ["lead_center", "wide_harmony", "adlib_bandpass", "pan_left", "pan_right", "ambient_back"]

        mix_l, tgt_l, qry_l, pmask_l = [], [], [], []
        for _ in range(batch_size):
            k_act = k_act_batch
            r_draw = rng.random()
            regime = "inst"
            if is_train:
                if r_draw < 0.30 and len(synth_songs) >= 5:
                    regime = "real_synth_mix"
                elif r_draw < 0.55 and dry_vocs:
                    regime = "same_singer_stack"
                elif r_draw < 0.75 and harms:
                    regime = "same_song_harm"
                elif r_draw < 0.85 and dry_vocs and solos:
                    regime = "vocal_chop"
                else:
                    regime = "inst"
            else:
                if r_draw < 0.40 and len(synth_songs) >= 3:
                    regime = "real_synth_mix"
                elif r_draw < 0.70 and dry_vocs:
                    regime = "same_singer_stack"
                else:
                    regime = "inst"

            stems: List[torch.Tensor] = []
            queries: List[torch.Tensor] = []
            neg_qs: List[np.ndarray] = []

            if regime == "real_synth_mix":
                # Mix K_act in {2..6} DISTINCT real commercial verified single-synth bars (+ absent real synths!)
                k_use = min(k_act, len(synth_songs))
                picks_s = rng.sample(synth_songs, k_use)
                for sl in picks_s:
                    s_np, q_np = self._load_pair(rng.choice(synth_by_song[sl]), crop_n, query_n, rng)
                    st = torch.from_numpy(s_np.T.copy()).to(dev)
                    qt = torch.from_numpy(q_np.T.copy()).to(dev)
                    st = st * (0.10 * (10.0 ** (rng.uniform(-5.0, 4.0) / 20.0)) / st.pow(2).mean().sqrt().clamp_min(1e-5))
                    qt = qt * (0.85 / qt.abs().amax().clamp_min(1e-4))
                    if is_train:
                        qt = _apply_register_filter_aug(qt, rng)
                    stems.append(st)
                    queries.append(qt)
                neg_pool = [sl for sl in synth_songs if sl not in picks_s]
                if len(neg_pool) < q_slots_n:
                    neg_pool = neg_pool + [sl for sl in songs if sl not in picks_s and sl not in neg_pool]
                neg_picks = rng.sample(neg_pool, min(len(neg_pool), max(2, q_slots_n)))
                neg_qs = [
                    self._load_pair(rng.choice(synth_by_song.get(sl_n, by_song[sl_n])), crop_n, query_n, rng)[1]
                    for sl_n in neg_picks
                ]

            elif regime == "same_singer_stack":
                v_slug, vp = rng.choice(dry_vocs)
                others = [sl for sl in songs if sl != v_slug]
                n_same = min(k_act, 4) if self._get_frames(vp) >= int(crop_n * 5.0) else min(k_act, 3)
                if len(others) < 2 or self._get_frames(vp) < int(crop_n * (n_same + 1)):
                    regime = "inst"
                else:
                    # ZERO resampling/formant shortcut! Sample 2*n_same natural active phrases from the SAME singer,
                    # sort by natural spectral centroid (chest/low -> mid -> head/falsetto), pair adjacent natural registers!
                    n_cands = max(4, 2 * n_same)
                    cands_p: List[Tuple[float, np.ndarray, int]] = []
                    used_offs: List[int] = []
                    for _ in range(n_cands):
                        seg_p, off_p = self._load_crop(vp, crop_n, rng, avoid_offs=used_offs)
                        used_offs.append(off_p)
                        cands_p.append((self._spec_centroid_hz(seg_p), seg_p, off_p))
                    cands_p.sort(key=lambda x: x[0])
                    part_pairs = [(cands_p[2 * i][1], cands_p[2 * i + 1][1][:query_n]) for i in range(n_same)]
                    used_voc_slugs = {v_slug}
                    # If K_act > n_same (5 or 6-part vocal choir/feature stack!), add real extra singers naturally!
                    extra_vocs = [(sl, p) for sl, p in dry_vocs if sl not in used_voc_slugs]
                    while len(part_pairs) < k_act and extra_vocs:
                        esl, ep = rng.choice(extra_vocs)
                        extra_vocs = [(sl, p) for sl, p in extra_vocs if sl != esl]
                        used_voc_slugs.add(esl)
                        part_pairs.append(self._load_pair(ep, crop_n, query_n, rng))

                    styles_pick = [vocal_styles[0]] + rng.sample(vocal_styles[1:], min(len(vocal_styles) - 1, max(0, len(part_pairs) - 1)))
                    for idx_p, (sp_np, qp_np) in enumerate(part_pairs):
                        sty = styles_pick[idx_p % len(styles_pick)]
                        st = _treat_vocal_part_torch(torch.from_numpy(sp_np.T.copy()).to(dev), sty, rng)
                        qt = _treat_vocal_part_torch(torch.from_numpy(qp_np.T.copy()).to(dev), sty, rng)
                        st = st * (0.10 * (10.0 ** (rng.uniform(-5.0, 3.0) / 20.0)) / st.pow(2).mean().sqrt().clamp_min(1e-5))
                        qt = qt * (0.85 / qt.abs().amax().clamp_min(1e-4))
                        stems.append(st)
                        queries.append(qt)
                    rem_others = [sl for sl in songs if sl not in used_voc_slugs]
                    o_picks = rng.sample(rem_others, min(len(rem_others), max(2, q_slots_n)))
                    neg_qs = [self._load_pair(rng.choice(by_song[sl_n]), crop_n, query_n, rng)[1] for sl_n in o_picks]

            elif regime == "vocal_chop":
                v_slug, vp = rng.choice(dry_vocs)
                others = [sl for sl in songs if sl != v_slug]
                if len(others) < 4:
                    regime = "inst"
                else:
                    c_raw, off_c = self._load_crop(vp, crop_n, rng)
                    cq_raw, _ = self._load_crop(vp, query_n, rng, avoid_offs=[off_c])
                    semi_c = rng.choice([+5.0, +7.0, +12.0, -5.0, -7.0])
                    s_ch = _make_vocal_chop_np(c_raw, semi_c, rng)
                    q_ch = _make_vocal_chop_np(cq_raw, semi_c, rng)
                    chop_t = _treat_vocal_part_torch(torch.from_numpy(s_ch.T.copy()).to(dev), "chop_vintage", rng)
                    chop_q = _treat_vocal_part_torch(torch.from_numpy(q_ch.T.copy()).to(dev), "chop_vintage", rng)
                    used_sl = {v_slug}
                    raw_tq = [(chop_t, chop_q)]
                    other_vocs = [(sl, p) for sl, p in dry_vocs if sl not in used_sl]
                    if other_vocs:
                        lv_sl, lv_p = rng.choice(other_vocs)
                        used_sl.add(lv_sl)
                        s_lv, q_lv = self._load_pair(lv_p, crop_n, query_n, rng)
                        raw_tq.append((torch.from_numpy(s_lv.T.copy()).to(dev), torch.from_numpy(q_lv.T.copy()).to(dev)))
                    # Fill remaining slots up to K_act with clean real instruments/synths!
                    inst_cands = [sl for sl in songs if sl not in used_sl]
                    n_fill = min(max(0, k_act - len(raw_tq)), max(0, len(inst_cands) - 2))
                    for fsl in rng.sample(inst_cands, n_fill):
                        used_sl.add(fsl)
                        s_in, q_in = self._load_pair(rng.choice(by_song[fsl]), crop_n, query_n, rng)
                        raw_tq.append((torch.from_numpy(s_in.T.copy()).to(dev), torch.from_numpy(q_in.T.copy()).to(dev)))
                    for st_i, qt_i in raw_tq:
                        st_i = st_i * (0.10 * (10.0 ** (rng.uniform(-5.0, 4.0) / 20.0)) / st_i.pow(2).mean().sqrt().clamp_min(1e-5))
                        qt_i = qt_i * (0.85 / qt_i.abs().amax().clamp_min(1e-4))
                        stems.append(st_i)
                        queries.append(qt_i)
                    rem_neg = [sl for sl in songs if sl not in used_sl]
                    neg_qs = [self._load_pair(rng.choice(by_song[sl_n]), crop_n, query_n, rng)[1] for sl_n in rng.sample(rem_neg, min(len(rem_neg), max(2, q_slots_n)))]

            elif regime == "same_song_harm":
                h_slug, lp, bp = rng.choice(harms)
                others = [sl for sl in songs if sl != h_slug]
                n_min = min(self._get_frames(lp), self._get_frames(bp))
                if len(others) < 3 or n_min < crop_n + query_n:
                    regime = "inst"
                else:
                    s_b, off_m = self._load_crop(bp, crop_n, rng, min_rms_db=-35.0)
                    off_m = min(off_m, n_min - crop_n)
                    s_l = self._read_slice(lp, off_m, crop_n)
                    s_b = self._read_slice(bp, off_m, crop_n)
                    q_l, _ = self._load_crop(lp, query_n, rng, avoid_offs=[off_m])
                    q_b, _ = self._load_crop(bp, query_n, rng, avoid_offs=[off_m], min_rms_db=-35.0)
                    pairs_h = [(s_l, q_l), (s_b, q_b)]
                    n_extra = min(max(0, k_act - 2), max(0, len(others) - 2))
                    extra_sl = rng.sample(others, n_extra)
                    for esl in extra_sl:
                        pairs_h.append(self._load_pair(rng.choice(by_song[esl]), crop_n, query_n, rng))
                    for s_np, q_np in pairs_h:
                        st = torch.from_numpy(s_np.T.copy()).to(dev)
                        qt = torch.from_numpy(q_np.T.copy()).to(dev)
                        st = st * (0.10 * (10.0 ** (rng.uniform(-5.0, 4.0) / 20.0)) / st.pow(2).mean().sqrt().clamp_min(1e-5))
                        qt = qt * (0.85 / qt.abs().amax().clamp_min(1e-4))
                        if is_train:
                            qt = _apply_register_filter_aug(qt, rng)
                        stems.append(st)
                        queries.append(qt)
                    rem_neg = [sl for sl in others if sl not in extra_sl]
                    neg_qs = [self._load_pair(rng.choice(by_song[sl_n]), crop_n, query_n, rng)[1] for sl_n in rng.sample(rem_neg, min(len(rem_neg), max(2, q_slots_n)))]

            if regime == "inst":
                k_use = min(k_act, max(2, len(songs) - 2))
                picks = rng.sample(songs, k_use)
                for sl in picks:
                    s_np, q_np = self._load_pair(rng.choice(by_song[sl]), crop_n, query_n, rng)
                    st = torch.from_numpy(s_np.T.copy()).to(dev)
                    qt = torch.from_numpy(q_np.T.copy()).to(dev)
                    st = st * (0.10 * (10.0 ** (rng.uniform(-5.0, 4.0) / 20.0)) / st.pow(2).mean().sqrt().clamp_min(1e-5))
                    qt = qt * (0.85 / qt.abs().amax().clamp_min(1e-4))
                    if is_train:
                        qt = _apply_register_filter_aug(qt, rng)
                    stems.append(st)
                    queries.append(qt)
                rem_neg = [sl for sl in songs if sl not in picks]
                neg_qs = [self._load_pair(rng.choice(by_song[sl_n]), crop_n, query_n, rng)[1] for sl_n in rng.sample(rem_neg, min(len(rem_neg), max(2, q_slots_n)))]

            q_neg_t = []
            for qn in neg_qs:
                qt = torch.from_numpy(qn.T.copy()).to(dev)
                qt = qt * (0.85 / qt.abs().amax().clamp_min(1e-4))
                q_neg_t.append(qt)

            # 30% temporal enter/exit or full_off gating on real mixtures too!
            if is_train and len(stems) >= 2 and rng.random() < 0.30:
                env = torch.ones(crop_n, device=dev)
                fade = int(0.06 * MODEL_FS)
                gi = rng.randint(0, len(stems) - 1)
                mg = rng.choice(["first_off", "second_off", "full_off"])
                if mg == "full_off":
                    env.zero_()
                elif mg == "first_off":
                    cut = int(crop_n * rng.uniform(0.35, 0.55))
                    env[:cut] = 0.0
                    env[cut : cut + fade] = torch.linspace(0.0, 1.0, fade, device=dev)
                else:
                    cut = int(crop_n * rng.uniform(0.45, 0.65))
                    env[cut:] = 0.0
                    env[cut - fade : cut] = torch.linspace(1.0, 0.0, fade, device=dev)
                stems[gi] = stems[gi] * env[None, :]

            mix = sum(stems)
            pk = mix.abs().amax().clamp_min(1e-5)
            sc = (rng.uniform(0.60, 0.92) if is_train else 0.85) / pk
            mix = mix * sc
            stems = [s * sc for s in stems]

            tgts, qrys, pm = _pack_variable_slots(
                stems, queries, q_neg_t, q_slots_n, dev, rng, is_train, force_partial=use_partial_batch
            )
            mix_l.append(mix)
            tgt_l.append(tgts)
            qry_l.append(qrys)
            pmask_l.append(pm)

        return torch.stack(mix_l, 0), torch.stack(tgt_l, 0), torch.stack(qry_l, 0), torch.stack(pmask_l, 0)


HARD_NEGATIVE_ROLE_PAIRS = [
    ("pluck_riff", "high_chime"),      # Sharp staccato analog pluck vs. metallic chime/bell pulse!
    ("pad_chords", "keys_comp"),       # Lush sustained analog pad vs. warm Rhodes/EP/piano chords!
    ("pad_chords", "melodic_lead"),    # Analog chorus pad vs. singing synth/flute lead!
    ("pluck_riff", "keys_comp"),       # Funk clav/pluck riff vs. rhythmic EP comping!
    ("bass_groove", "keys_comp"),      # Bass groove vs. low left-hand piano/Rhodes!
]


def sample_hcf_supervised_batch(
    bank: v3.UnifiedAudioBank,
    batch_size: int,
    dev: torch.device,
    rng: random.Random,
    *,
    split: str = "train",
    mode: str = "auto",
    crop_s: float = 4.0,
    query_s: float = 3.5,
    temporal_gate_prob: float = 0.55,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample competitive 5-slot supervised batch: `(mix, targets (B,5,2,T), queries (B,4,2,Tq), pmask (B,5))`.

    Upgraded curriculum:
      - 20% Multi-singer Vocal Duets + optional synth bed
      - 20% Hard-Negative Similar-Articulation Pairs (`pluck vs chime`, `pad vs Rhodes`, hard-panned same-role L/R!)
      - 22% 4-Regime Cross-Engine Exact Unisons (`funk_riff`, `pad_chord`, `pluck_chime`, `bass_oct`)
      - 13% Same-Role Distinct Phrases (`role_unison`)
      - 25% Full Cross-Role Mixtures (`mixed`)
      - Full-chunk `100%` absent-slot gating + random Slot 0..3 permutation on train (zero positional shortcut!)
      - Post-sum nonlinear mix-bus tape glue (`25%`) + shared bus reverb + bus compressor (bit-exact sum!)
    """
    is_train = split == "train"
    inst_pool = bank.tr_inst if is_train else bank.vl_inst
    role_map = bank.tr_by_role if is_train else bank.vl_by_role
    uni_pool = bank.tr_uni if is_train else bank.vl_uni
    uni_by_reg = getattr(bank, "tr_uni_by_regime" if is_train else "vl_uni_by_regime", {})
    voc_pool = bank.tr_voc if is_train else bank.vl_voc

    crop_n = int(round(crop_s * MODEL_FS))
    query_n = int(round(query_s * MODEL_FS))
    valid_uni_regs = [rk for rk, lst in uni_by_reg.items() if len(lst) >= 4]
    # Coupled arbitrary `(K_act, Q_slots, use_partial)` -> ~70% active query slots & ~38% REST!
    k_act_batch, q_slots_n, use_partial_batch = _sample_batch_k_and_q(rng, is_train)

    mix_l, tgt_l, qry_l, pmask_l = [], [], [], []
    for _ in range(batch_size):
        if mode == "auto":
            r = rng.random()
            if r < 0.20 and len(voc_pool) >= 5:
                regime = "vocal_duet"
            elif r < 0.40:
                regime = "hard_pair"
            elif r < 0.62 and (valid_uni_regs or len(uni_pool) >= 5):
                regime = "cross_unison"
            elif r < 0.75:
                regime = "role_unison"
            else:
                regime = "mixed"
        elif mode == "unison":
            regime = "cross_unison" if ((valid_uni_regs or len(uni_pool) >= 5) and rng.random() < 0.75) else "role_unison"
        else:
            regime = mode

        K_act = k_act_batch
        is_voc_flags = [False] * (K_act + 1)
        pan_overrides: List[Optional[float]] = [None] * (K_act + 1)

        if regime == "vocal_duet" and len(voc_pool) >= 5:
            by_s: Dict[str, List[dict]] = {}
            for v in voc_pool:
                by_s.setdefault(v["singer"], []).append(v)
            singers = list(by_s.keys())
            if len(singers) >= 4:
                k_use = min(K_act, len(singers) - 1)
                s_pick = rng.sample(singers, k_use + 1)
                picked = [rng.choice(by_s[s]) for s in s_pick]
                mix_recs, neg_rec = picked[:k_use], picked[-1]
                K_act = len(mix_recs)
                is_voc_flags = [True] * (K_act + 1)
                pan_overrides = [None] * (K_act + 1)
                if is_train and K_act >= 3 and rng.random() < 0.35:
                    mix_recs[-1] = rng.choice(inst_pool)
                    is_voc_flags[K_act - 1] = False
            else:
                regime = "mixed"

        if regime == "hard_pair":
            # 25% of hard_pair: hard-panned opposite-side same-role spatial separation (L=-0.65 vs R=+0.65!)
            if is_train and rng.random() < 0.25:
                valid_r = [rk for rk, lst in role_map.items() if len(lst) >= 4]
                if valid_r:
                    rp = role_map[rng.choice(valid_r)]
                    K_act = min(K_act, len(rp) - 1)
                    picked = rng.sample(rp, K_act + 1)
                    mix_recs, neg_rec = list(picked[:K_act]), picked[-1]
                    is_voc_flags = [False] * (K_act + 1)
                    pan_overrides = [None] * (K_act + 1)
                    pan_overrides[0] = rng.uniform(-0.75, -0.45)
                    pan_overrides[1] = rng.uniform(0.45, 0.75)
                else:
                    regime = "mixed"
            else:
                # Similar-articulation pair (e.g. pluck_riff + high_chime, pad_chords + keys_comp!)
                valid_pairs = [(ra, rb) for ra, rb in HARD_NEGATIVE_ROLE_PAIRS if len(role_map.get(ra, [])) >= 1 and len(role_map.get(rb, [])) >= 1]
                if valid_pairs:
                    ra, rb = rng.choice(valid_pairs)
                    rec_a = rng.choice(role_map[ra])
                    rec_b = rng.choice(role_map[rb])
                    used_ids = {rec_a["id"], rec_b["id"]}
                    mix_recs = [rec_a, rec_b]
                    # Fill remaining active slots + absent negative preferentially from the same confusable roles!
                    conf_pool = [p for p in (role_map.get(ra, []) + role_map.get(rb, []) + inst_pool) if p["id"] not in used_ids]
                    while len(mix_recs) < K_act and conf_pool:
                        cand = rng.choice(conf_pool[: max(1, min(len(conf_pool), 12))])
                        if cand["id"] not in used_ids:
                            mix_recs.append(cand)
                            used_ids.add(cand["id"])
                    # Hard negative query: pick an absent patch from `ra` or `rb` when available!
                    neg_cands = [p for p in (role_map.get(ra, []) + role_map.get(rb, [])) if p["id"] not in used_ids]
                    if not neg_cands:
                        neg_cands = [p for p in inst_pool if p["id"] not in used_ids]
                    neg_rec = rng.choice(neg_cands)
                    K_act = len(mix_recs)
                    is_voc_flags = [False] * (K_act + 1)
                    pan_overrides = [None] * (K_act + 1)
                else:
                    regime = "mixed"

        elif regime == "cross_unison":
            if valid_uni_regs:
                reg_pool = uni_by_reg[rng.choice(valid_uni_regs)]
                K_act = min(K_act, len(reg_pool) - 1)
                picked = rng.sample(reg_pool, K_act + 1)
                mix_recs, neg_rec = picked[:K_act], picked[-1]
                is_voc_flags = [False] * (K_act + 1)
                pan_overrides = [None] * (K_act + 1)
            elif len(uni_pool) >= 5:
                K_act = min(K_act, len(uni_pool) - 1)
                picked = rng.sample(uni_pool, K_act + 1)
                mix_recs, neg_rec = picked[:K_act], picked[-1]
                is_voc_flags = [False] * (K_act + 1)
                pan_overrides = [None] * (K_act + 1)
            else:
                regime = "mixed"
        elif regime == "role_unison":
            all_role_keys = list(v3.UNISON_ROLES) + ["pluck_riff", "high_chime", "melodic_lead"]
            valid_r = [rk for rk in all_role_keys if len(role_map.get(rk, [])) >= 4]
            if valid_r:
                rp = role_map[rng.choice(valid_r)]
                K_act = min(K_act, len(rp) - 1)
                picked = rng.sample(rp, K_act + 1)
                mix_recs, neg_rec = list(picked[:K_act]), picked[-1]
                is_voc_flags = [False] * (K_act + 1)
                pan_overrides = [None] * (K_act + 1)
            else:
                regime = "mixed"

        if regime == "mixed":
            K_act = min(K_act, len(inst_pool) - 1)
            picked = rng.sample(inst_pool, K_act + 1)
            mix_recs, neg_rec = picked[:K_act], picked[-1]
            is_voc_flags = [False] * (K_act + 1)
            pan_overrides = [None] * (K_act + 1)

        use_a = rng.random() < 0.5
        mix_key, qry_key = ("a", "b") if use_a else ("b", "a")
        speed = rng.uniform(0.84, 1.19) if is_train else rng.uniform(0.92, 1.09)
        eff_bpm = 112.0 * speed
        need_raw = min(int(7.9 * MODEL_FS), int(round(crop_n * speed)) + 512)
        half_beat = int(round(0.267857 * MODEL_FS))
        max_off = max(0, int(7.95 * MODEL_FS) - need_raw)
        off_mix = min(max_off, rng.randint(0, max(0, max_off // half_beat)) * half_beat)

        stems, queries = [], []
        for i in range(K_act):
            s_t, q_t = v3._prep_stem_and_query(
                mix_recs[i], mix_key, qry_key, off_mix, need_raw, speed, eff_bpm, crop_n, query_n,
                dev, rng, is_train, is_vocal=is_voc_flags[i], apply_fx=True, pan_override=pan_overrides[i],
            )
            gdb = rng.uniform(-4.0, 4.0) if i < 2 else rng.uniform(-7.0, 3.0)
            s_t = s_t * (10.0 ** (gdb / 20.0))
            if is_train:
                q_t = _apply_register_filter_aug(q_t, rng)
            stems.append(s_t)
            queries.append(q_t)

        _, q_neg = v3._prep_stem_and_query(
            neg_rec, mix_key, qry_key, off_mix, need_raw, speed, eff_bpm, crop_n, query_n,
            dev, rng, is_train, is_vocal=is_voc_flags[-1], apply_fx=True,
        )
        # Sample distinct absent negative queries (up to q_slots_n on train; 1 extra on val for exact scoreboard RNG parity!)
        used_ids_all = {r["id"] for r in mix_recs} | {neg_rec["id"]}
        neg_pool_all = [p for p in (voc_pool if is_voc_flags[-1] else inst_pool) if p["id"] not in used_ids_all]
        if is_train:
            n_extra_neg = max(1, q_slots_n - 1)
            extra_neg_recs = rng.sample(neg_pool_all, min(len(neg_pool_all), n_extra_neg)) if neg_pool_all else [neg_rec]
        else:
            extra_neg_recs = [rng.choice(neg_pool_all) if neg_pool_all else neg_rec]
        q_negs = [q_neg]
        for nr in extra_neg_recs:
            _, qn_i = v3._prep_stem_and_query(
                nr, mix_key, qry_key, off_mix, need_raw, speed, eff_bpm, crop_n, query_n,
                dev, rng, is_train, is_vocal=is_voc_flags[-1], apply_fx=True,
            )
            q_negs.append(qn_i)

        # Temporal enter/exit gating + 22% FULL-CHUNK 100% absent active stem on train!
        # Directly teaches dead silence across entire 4-10s sections (like pluck during chorus pad)!
        if is_train and rng.random() < temporal_gate_prob:
            env = torch.ones(crop_n, device=dev)
            fade = int(0.06 * MODEL_FS)
            mode_g = rng.choices(["first_off", "second_off", "mid_off", "full_off"], weights=[0.26, 0.26, 0.26, 0.22], k=1)[0]
            gi = rng.randint(0, K_act - 1)
            if mode_g == "full_off" and K_act >= 2:
                env.zero_()
            elif mode_g == "first_off":
                cut = int(crop_n * rng.uniform(0.35, 0.55))
                env[:cut] = 0.0
                env[cut : cut + fade] = torch.linspace(0.0, 1.0, fade, device=dev)
            elif mode_g == "second_off":
                cut = int(crop_n * rng.uniform(0.45, 0.65))
                env[cut:] = 0.0
                env[cut - fade : cut] = torch.linspace(1.0, 0.0, fade, device=dev)
            else:
                c0 = int(crop_n * rng.uniform(0.20, 0.35))
                c1 = c0 + int(crop_n * rng.uniform(0.30, 0.45))
                env[c0:c1] = 0.0
                env[c0 - fade : c0] = torch.linspace(1.0, 0.0, fade, device=dev)
                env[c1 : c1 + fade] = torch.linspace(0.0, 1.0, fade, device=dev)
            stems[gi] = stems[gi] * env[None, :]

        stems_k = torch.stack(stems, dim=0)
        if rng.random() < (0.40 if is_train else 0.25):
            stems_k = gfx.fx_shared_bus_reverb(stems_k, rng)
        # Subtle nonlinear analog tape bus glue (25% on train, exact energy-projected sum conservation!)
        if is_train and rng.random() < 0.25:
            stems_k, mix = gfx.fx_bus_nonlinear_glue(stems_k, rng)
        else:
            mix = stems_k.sum(dim=0)
        if rng.random() < (0.35 if is_train else 0.20):
            mix_c = gfx.fx_bus_compressor(mix, rng)
            env_in = F.avg_pool1d(mix.pow(2).mean(dim=0, keepdim=True), kernel_size=257, stride=1, padding=128).sqrt().clamp_min(1e-4)
            env_out = F.avg_pool1d(mix_c.pow(2).mean(dim=0, keepdim=True), kernel_size=257, stride=1, padding=128).sqrt().clamp_min(1e-4)
            gain_c = (env_out / env_in).clamp(0.25, 2.0)  # (1, T)
            stems_k = stems_k * gain_c[None, :, :]
            mix = stems_k.sum(dim=0)

        pk = mix.abs().amax().clamp_min(1e-5)
        sc = (rng.uniform(0.55, 0.92) if is_train else 0.85) / pk
        mix = mix * sc
        stems_k = stems_k * sc

        tgts, qrys, pm = _pack_variable_slots(
            [stems_k[i] for i in range(K_act)], queries, q_negs, q_slots_n, dev, rng, is_train, force_partial=use_partial_batch
        )

        mix_l.append(mix)
        tgt_l.append(tgts)
        qry_l.append(qrys)
        pmask_l.append(pm)

    return torch.stack(mix_l, 0), torch.stack(tgt_l, 0), torch.stack(qry_l, 0), torch.stack(pmask_l, 0)


class HCFSeparationLoss(nn.Module):
    """Unified Competitive Multi-Slot Loss + Hard -55 dB Silence + Exact MixIT Partition Loss."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.win1 = torch.hann_window(1024, device=device)
        self.win2 = torch.hann_window(2048, device=device)
        # Exact 48-subband bin-pooling matrix matching HCFRoFormer's BandSplitEncoder for direct gate BCE!
        edges = build_48_subband_edges(2048, MODEL_FS)
        bp = torch.zeros((len(edges), 1025), dtype=torch.float32, device=device)
        for bi, (f0, f1) in enumerate(edges):
            bp[bi, f0:f1] = 1.0 / max(1, f1 - f0)
        self.register_buffer("band_pool", bp)
        # Precompute vectorized binary partition tables for variable K in {4, 5, 6} blind MixIT slots!
        for k_b in (4, 5, 6):
            masks_a = [[(m >> k) & 1 for k in range(k_b)] for m in range(1, (1 << k_b) - 1)]
            self.register_buffer(f"mixit_parts_{k_b}", torch.tensor(masks_a, dtype=torch.float32, device=device))

    def _l1snr(self, est: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        # Official Banquet-safe L1SNR with +1e-3 floor in BOTH num & den -> finite O(1) gradients everywhere!
        num = (est - tgt).abs().mean(dim=(-2, -1)) + 1e-3
        den = tgt.abs().mean(dim=(-2, -1)) + 1e-3
        return (20.0 * torch.log10(num / den) + 30.0).clamp_min(0.0)

    def _mr_spec(self, est: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        # Multi-res STFT complex + log-mag L1 in float32 (safe eps INSIDE sqrt -> zero complex.abs(0) NaN!)
        shape = est.shape
        e_f = est.float().reshape(-1, shape[-1])
        t_f = tgt.float().reshape(-1, shape[-1])
        loss = torch.zeros((), device=est.device)
        for n_fft, hop, win in ((1024, 256, self.win1), (2048, 512, self.win2)):
            se = torch.stft(e_f, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            st = torch.stft(t_f, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            mag_e = torch.sqrt(se.real.pow(2.0) + se.imag.pow(2.0) + 1e-8)
            mag_t = torch.sqrt(st.real.pow(2.0) + st.imag.pow(2.0) + 1e-8)
            loss = loss + (se.real - st.real).abs().mean() + (se.imag - st.imag).abs().mean()
            loss = loss + 0.5 * (torch.log1p(mag_e * 10.0) - torch.log1p(mag_t * 10.0)).abs().mean()
        return loss * 0.5

    def _silence_db_loss(self, est: torch.Tensor, target_db: float = -54.0) -> torch.Tensor:
        # Eps strictly INSIDE sqrt so d/dx sqrt(x^2 + eps) is finite everywhere including exact 0!
        rms = torch.sqrt(est.float().pow(2).mean(dim=(-2, -1)) + 1e-12)
        db = 20.0 * torch.log10(rms)
        return F.relu(db - target_db)

    def forward_supervised(
        self,
        out: Dict[str, torch.Tensor],
        targets: torch.Tensor,  # (B, 5, 2, T)
        mix: torch.Tensor,      # (B, 2, T)
        pmask: torch.Tensor,    # (B, 5)
        sup_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        est = out["est_wav"].float()  # (B, 5, 2, T)
        raw = out["raw_wav"].float()  # (B, 5, 2, T)
        tgt = targets.float()
        B, K, _, T = est.shape

        # Identify which slots have real audio vs. true silence (rms_tgt > -62 dB so quiet -26 dB chimes stay active!)
        t_rms = torch.sqrt(tgt.pow(2).mean(dim=(-2, -1)) + 1e-12)  # (B, K)
        is_active = t_rms > 8.0e-4  # (B, K)
        is_silent = ~is_active

        # 1. Active-slot full-body reconstruction on BOTH projected `est` AND pre-projection `raw`!
        # Strong `raw` supervision (equal spec + unity-gain RMS!) prevents the `m_c -> 0` coarse-band shortcut
        # and forces ALL 1,025 fine complex stereo frequency bins to carry full active target energy!
        l_act_l1 = (self._l1snr(est, tgt) * is_active.float()).sum() / is_active.float().sum().clamp_min(1.0)
        l_raw_l1 = (self._l1snr(raw, tgt) * is_active.float()).sum() / is_active.float().sum().clamp_min(1.0)
        act_e = est[is_active]
        act_t = tgt[is_active]
        act_r = raw[is_active]
        l_spec = (self._mr_spec(act_e, act_t) + 0.80 * self._mr_spec(act_r, act_t)) if len(act_e) > 0 else torch.zeros((), device=est.device)

        # Unity-gain dB match on BOTH `est` AND `raw` + smooth cosine waveform alignment
        if len(act_e) > 0:
            re = 20.0 * torch.log10(torch.sqrt(act_e.pow(2).mean(dim=(-2, -1)) + 1e-10))
            rr = 20.0 * torch.log10(torch.sqrt(act_r.pow(2).mean(dim=(-2, -1)) + 1e-10))
            rt = 20.0 * torch.log10(torch.sqrt(act_t.pow(2).mean(dim=(-2, -1)) + 1e-10))
            l_rms = (re - rt).abs().mean() + 0.80 * (rr - rt).abs().mean()
            ef = act_e.reshape(len(act_e), -1)
            rf = act_r.reshape(len(act_r), -1)
            tf = act_t.reshape(len(act_t), -1)
            t_norm = torch.sqrt(tf.pow(2).sum(dim=-1) + 1e-8)
            cos_e = (ef * tf).sum(dim=-1) / (torch.sqrt(ef.pow(2).sum(dim=-1) + 1e-8) * t_norm)
            cos_r = (rf * tf).sum(dim=-1) / (torch.sqrt(rf.pow(2).sum(dim=-1) + 1e-8) * t_norm)
            l_sisdr = 6.0 * (1.0 - cos_e).mean() + 3.0 * (1.0 - cos_r).mean()
            with torch.no_grad():
                mix_exp = mix[:, None, :, :].expand(-1, K, -1, -1)[is_active].float()
                d_sisdr_val = (compute_sisdr(act_e, act_t) - compute_sisdr(mix_exp, act_t)).mean()
        else:
            l_rms = torch.zeros((), device=est.device)
            d_sisdr_val = torch.zeros((), device=est.device)
            l_sisdr = torch.zeros((), device=est.device)

        # 1b. Direct Per-(Slot, 48-Band, Time) Ground-Truth Activity Gate Supervision (kills inverted gates!)
        # Forces `gates -> 1.0` strictly where each slot's target owns energy and `gates -> 0.0` on every
        # absent slot / silent frame / out-of-band region so g^4 mixture consistency NEVER routes bleed into silent slots!
        gates = out["gates"].float()  # (B, K, 48, Tf)
        with torch.no_grad():
            t_stft = torch.stft(tgt.reshape(B * K * 2, T), n_fft=2048, hop_length=512, window=self.win2, return_complex=True)
            t_pwr = (t_stft.real.pow(2.0) + t_stft.imag.pow(2.0)).reshape(B, K, 2, 1025, -1).mean(dim=2)
            x_stft = torch.stft(mix.float().reshape(B * 2, T), n_fft=2048, hop_length=512, window=self.win2, return_complex=True)
            x_pwr = (x_stft.real.pow(2.0) + x_stft.imag.pow(2.0)).reshape(B, 1, 2, 1025, -1).mean(dim=2)
            t_band = torch.sqrt(torch.einsum("mf,bkft->bkmt", self.band_pool, t_pwr) + 1e-12)
            x_band = torch.sqrt(torch.einsum("mf,bkft->bkmt", self.band_pool, x_pwr) + 1e-12)
            share = t_band / (x_band + 1e-4)
            # Lowered audibility threshold (0.015 = -36.5 dB rel) so quiet chimes/bells aren't zeroed by 12x gate BCE!
            y_gate = ((share - 0.015) / 0.20).clamp(0.0, 1.0) * (t_band > 5e-5).float() * is_active[:, :, None, None].float()
        tf_m = min(gates.shape[-1], y_gate.shape[-1])
        with torch.amp.autocast(device_type=est.device.type, enabled=False):
            g_c = gates[..., :tf_m].float().clamp(1e-5, 1.0 - 1e-5)
            y_c = y_gate[..., :tf_m].float()
            bce_map = F.binary_cross_entropy(g_c, y_c, reduction="none")
            # Balanced silent-slot emphasis (1.35x) so absent slots crush cleanly without over-suppressing active slots!
            slot_w = torch.where(is_silent[:, :, None, None], 1.35, 1.0)
            l_gate_bce = (bce_map * slot_w).mean()

        # 2. Hard -54 dB silence loss on ALL silent slots (neg queries + unused REST!)
        if is_silent.any():
            sil_e = est[is_silent]
            sil_r = raw[is_silent]
            l_sil = self._silence_db_loss(sil_e, -54.0).mean() + 0.5 * self._silence_db_loss(sil_r, -54.0).mean()
            null_db_val = float(20.0 * torch.log10(torch.sqrt(sil_e.pow(2).mean(dim=(-2, -1)) + 1e-12)).mean().item())
        else:
            l_sil = torch.zeros((), device=est.device)
            null_db_val = -60.0

        # 3. Local 250 ms silent-frame suppression on active stems (safe eps inside sqrt!)
        hop250 = int(0.25 * MODEL_FS)
        nf = T // hop250
        l_loc_sil = torch.zeros((), device=est.device)
        if nf >= 4 and len(act_e) > 0:
            eb = act_e[:, :, : nf * hop250].reshape(-1, 2, nf, hop250)
            tb = act_t[:, :, : nf * hop250].reshape(-1, 2, nf, hop250)
            tr_f = torch.sqrt(tb.pow(2).mean(dim=(1, 3)) + 1e-12)
            er_f = torch.sqrt(eb.pow(2).mean(dim=(1, 3)) + 1e-12)
            loc_mask = tr_f < 1.5e-3
            if loc_mask.any():
                l_loc_sil = F.relu(20.0 * torch.log10(er_f[loc_mask]) - (-50.0)).mean()

        total = (
            1.00 * l_act_l1
            + 0.70 * l_raw_l1
            + 5.00 * l_spec
            + 0.40 * l_rms
            + l_sisdr
            + 12.00 * l_gate_bce
            + (0.20 * sup_scale) * l_sil
            + (0.14 * sup_scale) * l_loc_sil
        )
        return total, {
            "loss": float(total.item()),
            "d_sisdr": float(d_sisdr_val.item()),
            "null_db": round(null_db_val, 1),
            "rms_err": float(l_rms.item()),
        }

    def forward_mixit(
        self,
        out: Dict[str, torch.Tensor],
        xa: torch.Tensor,  # (B, 2, T) real song A
        xb: torch.Tensor,  # (B, 2, T) real song B
        timbre_encoder: nn.Module,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Variable-K (K in {4, 5, 6}) Exact MixIT Loss + Anti-Over-Grouping Coherence Regularizer."""
        est = out["est_wav"].float()  # (B, K, 2, T)
        B, K, _, T = est.shape
        pa = getattr(self, f"mixit_parts_{K}")  # (2^K - 2, K)
        pb = 1.0 - pa
        # Sum slots per partition: (B, P, 2, T)
        sum_a = torch.einsum("pk,bkct->bpct", pa, est)
        sum_b = torch.einsum("pk,bkct->bpct", pb, est)

        # L1SNR per partition: (B, P)
        la = self._l1snr(sum_a, xa[:, None, :, :])
        lb = self._l1snr(sum_b, xb[:, None, :, :])
        # Mild balanced-split preference (discourages stuffing whole songs into 1 slot at any K!)
        cnt_a = pa.sum(dim=1)
        bal_mask = (cnt_a >= 2) & (cnt_a <= K - 2)
        bal_bonus = torch.where(bal_mask, -0.25, 0.0)[None, :]
        part_cost = la + lb + bal_bonus
        best_idx = part_cost.argmin(dim=1)  # (B,)

        b_ar = torch.arange(B, device=est.device)
        best_a = sum_a[b_ar, best_idx]
        best_b = sum_b[b_ar, best_idx]
        l_mixit = (la[b_ar, best_idx] + lb[b_ar, best_idx]).mean() * 0.5
        l_spec = 0.5 * (self._mr_spec(best_a, xa) + self._mr_spec(best_b, xb))

        # Anti-Over-Grouping: encourage each active blind slot to stay timbrally self-consistent across first vs second half!
        half = T // 2
        slot_rms = (est.pow(2).mean(dim=(-2, -1)) + 1e-12).sqrt()  # (B, K) safe eps inside sqrt!
        act_m = slot_rms > 5e-3
        l_coh = torch.zeros((), device=est.device)
        if act_m.any():
            act_s = est[act_m]  # (Na, 2, T)
            with torch.no_grad():
                _, z1 = timbre_encoder(act_s[:, :, :half])
                _, z2 = timbre_encoder(act_s[:, :, half : 2 * half])
                # Target: each slot's own halves should share coherent timbre (high cosine similarity!)
                self_sim = (z1 * z2).sum(dim=-1).mean()
            # Also lightly regularize slot orthogonality via envelope decorrelation across slots in the same mix
            hop100 = int(0.10 * MODEL_FS)
            nf = T // hop100
            if nf >= 8:
                envs = (est[:, :, :, : nf * hop100].reshape(B, K, 2, nf, hop100).pow(2).mean(dim=(2, 4)) + 1e-8).sqrt()  # (B, K, nf)
                envs_n = envs - envs.mean(dim=-1, keepdim=True)
                envs_n = envs_n / (envs_n.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
                corr = torch.bmm(envs_n, envs_n.transpose(1, 2)).abs()  # (B, K, K)
                off_diag = corr * (1.0 - torch.eye(K, device=est.device)[None, :, :])
                # Penalize strong simultaneous envelope cloning (> 0.65 -> sign of register-splitting ONE instrument into 2 slots!)
                l_coh = F.relu(off_diag - 0.65).mean()
        else:
            self_sim = torch.tensor(0.0, device=est.device)

        # Scale MixIT gently (0.40x) so dense commercial multi-synth beds adapt timbre & bus glue
        # WITHOUT blurring our sharp l_gate_bce absent-slot silence gates!
        total = 0.40 * (1.0 * l_mixit + 2.0 * l_spec + 0.5 * l_coh)
        d_sisdr_a = (compute_sisdr(best_a, xa) - compute_sisdr(xa + xb, xa)).mean()
        d_sisdr_b = (compute_sisdr(best_b, xb) - compute_sisdr(xa + xb, xb)).mean()
        return total, {
            "mixit_loss": float(total.item()),
            "mixit_d_sisdr": float(0.5 * (d_sisdr_a + d_sisdr_b).item()),
            "slot_self_cos": float(self_sim.item()),
        }


@torch.inference_mode()
def evaluate_hcf_suite(
    model: HCFRoFormer,
    bank: v3.UnifiedAudioBank,
    dev: torch.device,
    genre_bank: Optional[GenreCorpusBank] = None,
) -> dict:
    """Apples-to-apples unseen validation (MixedFX, UnisonFX, HardPair, VocDuet + optional RealGenreVal)!"""
    model.eval()
    amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda"))

    def _score_batches(batch_iter) -> dict:
        d_sisdrs, d_sdrs, rms_errs, null_dbs, recon_nulls = [], [], [], [], []
        for mix, tgts, qrys, pmask in batch_iter:
            with amp_ctx:
                out = model(mix, queries_st=qrys, add_rest_slot=True, enforce_consistency=True, consistency_mask=pmask)
            est = out["est_wav"].float()  # (B, 5, 2, T)
            for si in range(3):
                e_s, t_s = est[:, si], tgts[:, si]
                d_sisdrs.extend((compute_sisdr(e_s, t_s) - compute_sisdr(mix, t_s)).cpu().tolist())
                d_sdrs.extend((compute_sdr(e_s, t_s) - compute_sdr(mix, t_s)).cpu().tolist())
                re = 20.0 * torch.log10(e_s.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))
                rt = 20.0 * torch.log10(t_s.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))
                rms_errs.extend((re - rt).cpu().tolist())
            en = est[:, 3]
            null_dbs.extend((20.0 * torch.log10(en.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7))).cpu().tolist())
            rec = est[:, 0] + est[:, 1] + est[:, 2] + est[:, 3] + est[:, 4]
            recon_nulls.extend((20.0 * torch.log10((rec - mix).pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-12))).cpu().tolist())
        return {
            "d_sisdr": round(float(np.mean(d_sisdrs)), 2),
            "d_sdr": round(float(np.mean(d_sdrs)), 2),
            "rms_err": round(float(np.mean(rms_errs)), 1),
            "null_db": round(float(np.mean(null_dbs)), 1),
            "recon_null_db": round(float(np.mean(recon_nulls)), 1),
        }

    def _eval_mode(mode_name: str, seed_v: int, n_b: int) -> dict:
        rng = random.Random(seed_v)
        batches = [
            sample_hcf_supervised_batch(bank, 2, dev, rng, split="val", mode=mode_name, crop_s=4.0, query_s=3.5, temporal_gate_prob=0.0)
            for _ in range(n_b)
        ]
        return _score_batches(batches)

    m_res = _eval_mode("mixed", 2026, 5)
    u_res = _eval_mode("unison", 3037, 5)
    h_res = _eval_mode("hard_pair", 5059, 5)
    v_res = _eval_mode("vocal_duet", 4048, 5)
    out_d: Dict[str, Any] = {"mixed": m_res, "unison": u_res, "hard_pair": h_res, "vocal_duet": v_res}
    vals = [m_res, u_res, h_res, v_res]

    if genre_bank is not None and genre_bank.has_real_solos("val"):
        rng_r = random.Random(6061)
        crop_n, query_n = int(round(4.0 * MODEL_FS)), int(round(3.5 * MODEL_FS))
        rb = []
        for _ in range(5):
            b = genre_bank.sample_real_solo_batch(2, crop_n, query_n, dev, rng_r, split="val")
            if b is not None:
                rb.append(b)
        if rb:
            r_res = _score_batches(rb)
            out_d["real_genre"] = r_res
            vals.append(r_res)

    out_d["avg_d_sisdr"] = round(float(np.mean([x["d_sisdr"] for x in vals])), 2)
    out_d["avg_null_db"] = round(float(np.mean([x["null_db"] for x in vals])), 1)
    return out_d


@torch.inference_mode()
def evaluate_rq_hcf(model: HCFRoFormer, dev: torch.device, out_dir: Path, tag: str, save_wavs: bool = True) -> dict:
    """Joint Competitive 3-Query + Open-World `REST` evaluation on unseen real *Rose Quartz* 54s probe!"""
    if not RQ_PROBE_WAV.is_file():
        return {}
    probe, sr = sf.read(str(RQ_PROBE_WAV), dtype="float32", always_2d=True)
    q_pad = probe[int(23.0 * sr) : int(27.0 * sr)]
    q_pluck = probe[int(34.0 * sr) : int(38.0 * sr)]
    # Pure solo outro chime starts cleanly at 49.0s (46-49s still contains the warm backing chord!)
    q_chime = probe[int(49.5 * sr) : int(53.5 * sr)]
    # Pass 1: initial joint separation with clean solo outro chime (49.5-53.5s)
    res_p1 = model.separate_joint_numpy(
        probe,
        {"pad": q_pad, "pluck": q_pluck, "chime": q_chime},
        add_rest_slot=True,
        chunk_s=6.0,
        hop_s=3.0,
        device=dev,
        use_bf16=True,
    )
    # Pass 2: general self-cleaning query refinement (re-query using cleaned Pass-1 stems if active!)
    q_ref = {}
    for qn, (a, b), raw_q in [("pad", (23.0, 27.0), q_pad), ("pluck", (34.0, 38.0), q_pluck), ("chime", (49.5, 53.5), q_chime)]:
        cand = res_p1[qn][int(a * sr) : int(b * sr)]
        q_ref[qn] = cand if _rms_db_np(cand) > -42.0 else raw_q
    res = model.separate_joint_numpy(
        probe,
        q_ref,
        add_rest_slot=True,
        chunk_s=6.0,
        hop_s=3.0,
        device=dev,
        use_bf16=True,
    )
    sections = {
        "intro": (0, 10),
        "dense_pad": (11, 21),
        "pad_lead": (22, 32),
        "pluck_riff": (33, 43),
        "outro_mix": (44, 49),
        "chime_only": (49, 54),
        "outro_chime": (44, 54),
    }
    stats: Dict[str, Any] = {}
    for name, wav in res.items():
        clean_n = "rest" if name == "__rest__" else name
        stats[clean_n] = {
            "full_db": round(_rms_db_np(wav), 1),
            "sec": {sn: round(_rms_db_np(wav[int(a * sr) : int(b * sr)]), 1) for sn, (a, b) in sections.items()},
        }
        if save_wavs:
            out_dir.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_dir / f"{tag}_{clean_n}.wav"), wav, sr, subtype="PCM_16")
    if save_wavs:
        try:
            from hcf_visual_diagnostics import invoke_render_visual
            slot_list = [(("rest" if n == "__rest__" else n), out_dir / f"{tag}_{'rest' if n == '__rest__' else n}.wav") for n in res.keys()]
            invoke_render_visual(
                RQ_PROBE_WAV,
                slot_list,
                out_dir / f"{tag}_visual.png",
                title=f"Blind Rose Quartz (0->54s) — HCF-RoFormer {tag} Full-Span Multi-Slot Visual Diagnostic",
                section_markers=[(0.0, "Intro Pluck"), (11.0, "Dense Pad"), (22.0, "Pad + Lead"), (33.0, "Pluck Riff"), (44.0, "Outro Mix"), (49.0, "Solo Chime")],
            )
        except Exception:
            pass
    recon = sum(res.values())
    stats["recon_null_db"] = round(_rms_db_np(probe - recon), 1)
    def _query_weighted_db(w: np.ndarray, ref_q: np.ndarray) -> float:
        """Song-agnostic spectral bleed: weight `w` by the normalized PSD profile of `ref_q` (zero hardcoded Hz!)."""
        mw = 0.5 * (w[:, 0] + w[:, 1])
        mq = 0.5 * (ref_q[:, 0] + ref_q[:, 1])
        n_fft = 2048
        # Average power spectrum of query `ref_q` normalized to max=1 (auto-locks onto wherever that instrument lives!)
        n_fq = max(1, len(mq) // n_fft)
        q_blk = mq[: n_fq * n_fft].reshape(n_fq, n_fft) * np.hanning(n_fft)
        q_psd = np.mean(np.abs(np.fft.rfft(q_blk, axis=1)) ** 2, axis=0)
        q_w = q_psd / (float(np.max(q_psd)) + 1e-12)
        n_fw = max(1, len(mw) // n_fft)
        w_blk = mw[: n_fw * n_fft].reshape(n_fw, n_fft) * np.hanning(n_fft)
        w_psd = np.mean(np.abs(np.fft.rfft(w_blk, axis=1)) ** 2, axis=0)
        weighted_p = float(np.sum(w_psd * q_w) / (np.sum(q_w) + 1e-12))
        return float(10.0 * np.log10(weighted_p + 1e-12))
    s44, s49 = int(44.0 * sr), int(49.0 * sr)
    stats["sel"] = {
        "pluck_over_pad_riff_db": round(stats["pluck"]["sec"]["pluck_riff"] - stats["pad"]["sec"]["pluck_riff"], 1),
        "pad_over_pluck_pad_db": round(stats["pad"]["sec"]["dense_pad"] - stats["pluck"]["sec"]["dense_pad"], 1),
        "chime_over_pad_outro_db": round(stats["chime"]["sec"]["outro_chime"] - stats["pad"]["sec"]["outro_chime"], 1),
        "pad_over_chime_pad_db": round(stats["pad"]["sec"]["dense_pad"] - stats["chime"]["sec"]["dense_pad"], 1),
        "pluck_over_chime_riff_db": round(stats["pluck"]["sec"]["pluck_riff"] - stats["chime"]["sec"]["pluck_riff"], 1),
        "chime_over_pluck_tail_db": round(stats["chime"]["sec"]["chime_only"] - stats["pluck"]["sec"]["chime_only"], 1),
        "qpsd_chime_vs_pluck_outro_db": round(_query_weighted_db(res["chime"][s44:s49], q_chime) - _query_weighted_db(res["pluck"][s44:s49], q_chime), 1),
    }
    return stats


def train_hcf_phase1(
    *,
    steps: int = 2500,
    batch_size: int = 3,
    grad_accum: int = 2,
    dim: int = 160,
    depth: int = 6,
    heads: int = 4,
    crop_s: float = 4.0,
    val_every: int = 250,
    out_dir: Path = DEFAULT_OUT_DIR,
    eval_dir: Path = HCF_EVAL_DIR,
    resume_ckpt: Optional[Path] = None,
    lr_main: float = 2.5e-4,
    real_solo_prob: float = 0.45,
    mixit_prob: float = 0.45,
    use_reassigned_harmonics: bool = False,
) -> dict:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = v3.UnifiedAudioBank()
    genre_bank = GenreCorpusBank()
    print(
        f"[HCF-Phase1] Neural-Purity-Audited Genre Corpus: other_MixIT={len(genre_bank.songs_tr)}tr/{len(genre_bank.songs_vl)}vl | "
        f"voc_MixIT={len(genre_bank.voc_mixit_tr)}tr/{len(genre_bank.voc_mixit_vl)}vl | "
        f"real_synths={len(genre_bank.real_synth_tr)}tr/{len(genre_bank.real_synth_vl)}vl | "
        f"clean_inst={len(genre_bank.solo_tr)}tr/{len(genre_bank.solo_vl)}vl | "
        f"clean_harmonies={len(genre_bank.harm_tr)}tr/{len(genre_bank.harm_vl)}vl | "
        f"lead_dry_stacks={len(genre_bank.lead_dry_tr)}tr/{len(genre_bank.lead_dry_vl)}vl | MixIT={'ON' if genre_bank.has_mixit() else 'WAIT'}",
        flush=True,
    )

    if resume_ckpt is not None and resume_ckpt.is_file():
        model = HCFRoFormer.load_checkpoint(
            resume_ckpt,
            device=str(dev),
            enable_reassigned_harmonics=(True if use_reassigned_harmonics else None),
        )
        print(
            f"[HCF-Phase1] Resumed from {resume_ckpt} (reassigned_harmonics={model.use_reassigned_harmonics})",
            flush=True,
        )
    else:
        model = HCFRoFormer(
            dim=dim,
            depth=depth,
            heads=heads,
            timbre_ckpt=PRETRAIN_TIMBRE_CKPT,
            use_reassigned_harmonics=use_reassigned_harmonics,
        ).to(dev)
        n_p = sum(p.numel() for p in model.parameters())
        print(
            f"[HCF-Phase1] Fresh HCFRoFormer(dim={dim}, depth={depth}, heads={heads}, "
            f"reassigned={use_reassigned_harmonics}) = {n_p/1e6:.2f}M params",
            flush=True,
        )

    criterion = HCFSeparationLoss(dev).to(dev)
    timbre_ids = {id(p) for p in model.timbre_encoder.parameters()}
    rh_ids = {id(p) for p in model.reassigned_branch.parameters()} if model.reassigned_branch is not None else set()
    main_params = [p for p in model.parameters() if p.requires_grad and id(p) not in timbre_ids and id(p) not in rh_ids]
    timbre_params = [p for p in model.timbre_encoder.parameters() if p.requires_grad]
    rh_params = [p for p in model.reassigned_branch.parameters() if p.requires_grad] if model.reassigned_branch is not None else []

    lr_timbre = lr_main * 0.12
    lr_rh = lr_main * 2.5
    param_groups = [
        {"params": main_params, "lr": lr_main, "weight_decay": 1e-4},
        {"params": timbre_params, "lr": lr_timbre, "weight_decay": 1e-4},
    ]
    if rh_params:
        param_groups.append({"params": rh_params, "lr": lr_rh, "weight_decay": 1e-4})
    opt = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.98),
        eps=1e-7,
    )

    def _set_lr(step: int) -> None:
        if step <= 150:
            s = step / 150.0
        else:
            p = (step - 150) / max(1, steps - 150)
            s = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * p))
        opt.param_groups[0]["lr"] = lr_main * s
        opt.param_groups[1]["lr"] = lr_timbre * s
        if len(opt.param_groups) > 2:
            opt.param_groups[2]["lr"] = lr_rh * s

    rng_tr = random.Random(202604)
    crop_n = int(round(crop_s * MODEL_FS))
    query_n = int(round(3.5 * MODEL_FS))
    best_score = -1e9
    history: List[dict] = []
    acc: Dict[str, List[float]] = {"loss": [], "d_sisdr": [], "null_db": [], "mixit_d_sisdr": []}
    t_start = time.time()
    t_log = time.time()
    log_every = 10 if steps <= 50 else 50

    for step in range(1, steps + 1):
        model.train()
        _set_lr(step)
        opt.zero_grad(set_to_none=True)
        # When resuming from an already-converged checkpoint, keep full 1.0x silence suppression from Step 1!
        sup_scale = 1.0 if (resume_ckpt is not None and resume_ckpt.is_file()) else min(1.0, 0.20 + 0.80 * (step / 250.0))

        for ga in range(grad_accum):
            # Mix Supervised VST/Vocal/RealSolo+Harmony batches + Unlabeled MixIT real-song batches!
            use_mixit = (ga == grad_accum - 1) and genre_bank.has_mixit("train") and (step >= 50) and (rng_tr.random() < mixit_prob)
            use_real_solo = (not use_mixit) and genre_bank.has_real_solos("train") and (rng_tr.random() < real_solo_prob)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                if use_mixit:
                    mix, xa, xb = genre_bank.sample_mixit_batch(batch_size, crop_n, dev, rng_tr, split="train")
                    n_blind = rng_tr.choices([4, 5, 6], weights=[0.45, 0.35, 0.20], k=1)[0]
                    out = model(mix, queries_st=None, add_rest_slot=False, n_blind_slots=n_blind, enforce_consistency=True, use_checkpoint=True)
                    loss, md = criterion.forward_mixit(out, xa, xb, model.timbre_encoder)
                    acc["mixit_d_sisdr"].append(md["mixit_d_sisdr"])
                else:
                    rs_batch = genre_bank.sample_real_solo_batch(batch_size, crop_n, query_n, dev, rng_tr, split="train") if use_real_solo else None
                    if rs_batch is not None:
                        mix, tgts, qrys, pmask = rs_batch
                    else:
                        mix, tgts, qrys, pmask = sample_hcf_supervised_batch(
                            bank, batch_size, dev, rng_tr, split="train", mode="auto", crop_s=crop_s, query_s=3.5
                        )
                    out = model(mix, queries_st=qrys, add_rest_slot=True, enforce_consistency=True, consistency_mask=pmask, use_checkpoint=True)
                    loss, md = criterion.forward_supervised(out, tgts, mix, pmask, sup_scale=sup_scale)
                    acc["loss"].append(md["loss"])
                    acc["d_sisdr"].append(md["d_sisdr"])
                    acc["null_db"].append(md["null_db"])

                if not torch.isfinite(loss):
                    print(f"  [WARN Step {step}] Non-finite loss detected — skipping microbatch!", flush=True)
                    opt.zero_grad(set_to_none=True)
                    break
                (loss / grad_accum).backward()

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if torch.isfinite(gnorm):
            opt.step()
        else:
            print(f"  [WARN Step {step}] Non-finite grad_norm={gnorm} — skipping step!", flush=True)
            opt.zero_grad(set_to_none=True)

        if step % log_every == 0 or step == steps:
            dt = time.time() - t_log
            t_log = time.time()
            av_l = float(np.mean(acc["loss"][-log_every:])) if acc["loss"] else 0.0
            av_s = float(np.mean(acc["d_sisdr"][-log_every:])) if acc["d_sisdr"] else 0.0
            av_n = float(np.mean(acc["null_db"][-log_every:])) if acc["null_db"] else -60.0
            mx_str = f" mixit={np.mean(acc['mixit_d_sisdr'][-20:]):+.2f}dB" if acc["mixit_d_sisdr"] else ""
            print(
                f"  [HCF Step {step:4d}/{steps}] loss={av_l:.3f} tr_dSISDR={av_s:+.2f}dB null={av_n:.1f}dB{mx_str} "
                f"| lr={opt.param_groups[0]['lr']:.1e} ({dt:.1f}s/{log_every}st)",
                flush=True,
            )

        if step % val_every == 0 or step == steps:
            vr = evaluate_hcf_suite(model, bank, dev, genre_bank=genre_bank)
            score = vr["avg_d_sisdr"] + 0.03 * max(0.0, (-vr["avg_null_db"]) - 25.0)
            is_best = score > best_score
            rqr = evaluate_rq_hcf(model, dev, eval_dir, f"step{step:04d}", save_wavs=True)
            rg_line = ""
            if "real_genre" in vr:
                rg = vr["real_genre"]
                rg_line = f"      RealGen : dSISDR={rg['d_sisdr']:+.2f}dB dSDR={rg['d_sdr']:+.2f}dB rms={rg['rms_err']:+.1f}dB null={rg['null_db']:.1f}dB\n"
            print(
                f"  >>> [HCF VAL Step {step:4d}] AVG_dSISDR={vr['avg_d_sisdr']:+.2f}dB | AVG_NULL={vr['avg_null_db']:.1f}dB\n"
                f"      MixedFX : dSISDR={vr['mixed']['d_sisdr']:+.2f}dB dSDR={vr['mixed']['d_sdr']:+.2f}dB rms={vr['mixed']['rms_err']:+.1f}dB null={vr['mixed']['null_db']:.1f}dB recon={vr['mixed']['recon_null_db']:.1f}dB\n"
                f"      UnisonFX: dSISDR={vr['unison']['d_sisdr']:+.2f}dB dSDR={vr['unison']['d_sdr']:+.2f}dB rms={vr['unison']['rms_err']:+.1f}dB null={vr['unison']['null_db']:.1f}dB\n"
                f"      HardPair: dSISDR={vr['hard_pair']['d_sisdr']:+.2f}dB dSDR={vr['hard_pair']['d_sdr']:+.2f}dB rms={vr['hard_pair']['rms_err']:+.1f}dB null={vr['hard_pair']['null_db']:.1f}dB\n"
                f"      VocDuet : dSISDR={vr['vocal_duet']['d_sisdr']:+.2f}dB dSDR={vr['vocal_duet']['d_sdr']:+.2f}dB rms={vr['vocal_duet']['rms_err']:+.1f}dB null={vr['vocal_duet']['null_db']:.1f}dB\n"
                f"{rg_line}"
                f"      RQ Joint: recon={rqr.get('recon_null_db')}dB | Sel={rqr.get('sel')}",
                flush=True,
            )
            history.append({"step": step, "val": vr, "rq": rqr})
            (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            model.save_checkpoint(out_dir / "hcf_phase1_last.ckpt", extra={"step": step, "val": vr, "rq": rqr})
            if is_best:
                best_score = score
                model.save_checkpoint(out_dir / "hcf_phase1_best.ckpt", extra={"step": step, "val": vr, "rq": rqr})
                print(f"      *** NEW BEST HCF-RoFormer CHECKPOINT saved (score={best_score:+.2f}) ***", flush=True)

    print(f"\n=== HCF-RoFormer Phase 1 COMPLETE in {(time.time()-t_start)/60.0:.1f} min | Best score={best_score:+.2f} ===", flush=True)
    return {"best_score": best_score, "history": history}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train HCF-RoFormer Phase 1 (Competitive Multi-Slot + Harmonic-Comb CQT + MixIT)")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--dim", type=int, default=160)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--crop-s", type=float, default=4.0)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--eval-dir", type=Path, default=HCF_EVAL_DIR)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--lr-main", type=float, default=2.5e-4)
    ap.add_argument("--real-solo-prob", type=float, default=0.45)
    ap.add_argument("--mixit-prob", type=float, default=0.45)
    ap.add_argument("--reassigned-harmonics", action="store_true", help="Attach zero-init Differentiable Synchrosqueezed/Reassigned IF+FM+GD Harmonic-Line Branch (Phase 1.5)")
    args = ap.parse_args()
    from windows_wakelock import keep_awake
    with keep_awake("HCF-RoFormer GPU training"):
        train_hcf_phase1(
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            dim=args.dim,
            depth=args.depth,
            heads=args.heads,
            crop_s=args.crop_s,
            val_every=args.val_every,
            out_dir=args.out_dir,
            eval_dir=args.eval_dir,
            resume_ckpt=args.resume,
            lr_main=args.lr_main,
            real_solo_prob=args.real_solo_prob,
            mixit_prob=args.mixit_prob,
            use_reassigned_harmonics=args.reassigned_harmonics,
        )
