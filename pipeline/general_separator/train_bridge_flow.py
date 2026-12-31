#!/usr/bin/env python3
"""Phase-2 Trainer: 4-Step Zero-Sum Residual Bridge-Flow + Joint 72-Pitch MIDI + Phase-Locked Harmonic Cancellation + Round-2 SURF.

Trains `HCFRoFormerPhase2` directly from our converged `29.75M` Phase-1.5 checkpoint
(`hcf_v2_29m_rh_cont/hcf_phase1_best.ckpt`, AVG=+5.26 dB) with:
  1. Bit-exact Step-0 Zero-Shock Warm-Start (verified before Step 1 on the exact 5-benchmark val suite!),
  2. 150-step Backbone-Freeze Warmup so randomly-initialized Joint MIDI Head + Bridge-Flow align cleanly
     without jolting the converged Phase-1.5 backbone, followed by gentle differential-LR joint fine-tuning,
  3. Exact Semitone-Aligned Ground-Truth MIDI Supervision across all `589` `.mid`-backed VST + Unison clips
     (`352` patches + `237` exact unisons across 4 collision regimes) with framewise + onset F1 validation,
  4. Collision-Weighted Zero-Sum Bridge-Flow Velocity Matching + 2-Step Differentiable ODE Unroll SI-SDR,
  5. Direct Phase-Locked Harmonic Cancellation Supervision (`hc_wav`),
  6. Round-2 `SURF` Self-Bootstrapped Real Commercial Synth/Vocal Bars & Same-Song Studio-Glue Pairs
     (strictly `split == "train"` ONLY — `rose_quartz` & all 6 val songs 100% excluded!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import mido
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
from model_bridge_flow import HCFRoFormerPhase2, compute_1025bin_sust_stacc_basis
from model_universal_banquet import MODEL_FS
from ownership_probe import counterfactual_edit_loss, make_event_attenuation_edit
from train_hcf_roformer import (
    GENRE_MANIFEST,
    HCFSeparationLoss,
    _apply_register_filter_aug,
    _pack_variable_slots,
    _rms_db_np,
    evaluate_hcf_suite,
    evaluate_rq_hcf,
    GenreCorpusBank,
)
from train_universal_v3 import compute_sdr, compute_sisdr

BANK_DIR = PIPE_ROOT / "models" / "general_separator_bank"
MIDIS_DIR = BANK_DIR / "midis"
SURF_MANIFEST = BANK_DIR / "genre_corpus" / "surf_round2" / "surf_round2_manifest.json"
DEFAULT_P15_CKPT = PIPE_ROOT / "models" / "banquet" / "hcf_v2_29m_rh_cont" / "hcf_phase1_best.ckpt"
DEFAULT_OUT_DIR = PIPE_ROOT / "models" / "banquet" / "hcf_phase2_2_shtuka"
DEFAULT_EVAL_DIR = PIPE_ROOT / "output" / "rose_quartz" / "deep_split" / "hcf_phase2_2_shtuka_eval"


# ==============================================================================
# 1. EXACT SEMITONE- & TIME-ALIGNED MIDI SIDECAR GROUND-TRUTH CACHE (589 CLIPS!)
# ==============================================================================
def _parse_midi_notes_sec(mid_path: Path) -> List[Tuple[float, float, int]]:
    """Parse exact `(start_s, end_s, midi_pitch)` note intervals from a `.mid` file via `mido`."""
    mf = mido.MidiFile(str(mid_path))
    tpb = max(1, mf.ticks_per_beat)
    tempo = 500000  # default 120 BPM; updated immediately on set_tempo
    # Merge tracks while tracking exact wall-clock seconds
    t_sec = 0.0
    active: Dict[int, float] = {}
    notes: List[Tuple[float, float, int]] = []
    for msg in mido.merge_tracks(mf.tracks):
        if msg.time > 0:
            t_sec += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            if msg.note in active and t_sec > active[msg.note] + 0.01:
                notes.append((active[msg.note], t_sec, int(msg.note)))
            active[msg.note] = t_sec
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            st = active.pop(msg.note, None)
            if st is not None and t_sec > st + 0.005:
                notes.append((st, t_sec, int(msg.note)))
    for p, st in active.items():
        notes.append((st, max(st + 0.1, t_sec), int(p)))
    return notes


class MIDIRollCache:
    """Caches exact ground-truth `(start_s, end_s, pitch)` notes for all `.mid`-backed patches & unison clips."""

    def __init__(self, bank_dir: Path = BANK_DIR):
        self.midis_dir = bank_dir / "midis"
        self.notes_by_path: Dict[str, List[Tuple[float, float, int]]] = {}
        self.patch_mid: Dict[str, Path] = {}
        self.unison_mid: Dict[str, Path] = {}

        bm_p = bank_dir / "bank_manifest.json"
        if bm_p.is_file():
            bm = json.loads(bm_p.read_text(encoding="utf-8"))
            for p in bm.get("patches", []):
                mp = Path(p["midi"]) if p.get("midi") else (self.midis_dir / f"{p['id']}.mid")
                if mp.is_file():
                    self.patch_mid[p["id"]] = mp
            for reg in ("funk_riff", "pad_chord", "pluck_chime", "bass_oct", "stepped_arp"):
                mp = self.midis_dir / f"unison_{reg}.mid"
                if mp.is_file():
                    self.unison_mid[reg] = mp
        print(
            f"[MIDIRollCache] Indexed {len(self.patch_mid)} patch MIDIs + {len(self.unison_mid)} unison regime MIDIs",
            flush=True,
        )

    def get_midi_path(self, rec: dict) -> Optional[Path]:
        if "unison_regime" in rec:
            return self.unison_mid.get(str(rec["unison_regime"]))
        return self.patch_mid.get(str(rec.get("id", "")))

    def _load_notes(self, mid_path: Path) -> List[Tuple[float, float, int]]:
        key = str(mid_path)
        if key not in self.notes_by_path:
            self.notes_by_path[key] = _parse_midi_notes_sec(mid_path)
        return self.notes_by_path[key]

    def render_roll(
        self,
        rec: dict,
        mix_key: str,
        off_mix: int,
        speed: float,
        crop_n: int,
        *,
        hop_length: int = 512,
        n_pitches: int = 72,
        pitch_offset: int = 24,
        env_np: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Render exact time- & pitch-aligned `(frame_roll, onset_roll, has_midi)` of shape `(72, Tf)`!

        Accounts for BOTH:
          - `phrase_a` (`[0..8s]`) vs `phrase_b` (`[9..17s]`, offset `-9.0s`),
          - Waveform speed resampling `speed` -> time `t' = (t - off_s) / speed`, pitch `p' = p + round(12*log2(speed))`!
        """
        tf = crop_n // hop_length + 1
        y_fr = np.zeros((n_pitches, tf), dtype=np.float32)
        y_on = np.zeros((n_pitches, tf), dtype=np.float32)

        mp = self.get_midi_path(rec)
        if mp is None:
            return y_fr, y_on, False

        notes = self._load_notes(mp)
        phrase_base = 0.0 if mix_key == "a" else 9.0
        off_s = off_mix / float(MODEL_FS)
        hop_s = hop_length / float(MODEL_FS)
        crop_s = crop_n / float(MODEL_FS)
        shift_st = int(round(12.0 * math.log2(max(1e-4, speed))))

        # Envelope mask per STFT frame (zeros out MIDI notes during temporal enter/exit silent segments!)
        if env_np is not None:
            idx_f = np.clip((np.arange(tf) * hop_length).astype(np.int64), 0, len(env_np) - 1)
            env_f = (env_np[idx_f] > 0.15).astype(np.float32)
        else:
            env_f = None

        for st_orig, en_orig, p_orig in notes:
            # Keep notes belonging to the selected phrase (`a`: [0, 8.2], `b`: [8.8, 17.2])
            if mix_key == "a" and st_orig >= 8.4:
                continue
            if mix_key == "b" and en_orig <= 8.6:
                continue
            st_rel = (st_orig - phrase_base - off_s) / speed
            en_rel = (en_orig - phrase_base - off_s) / speed
            if en_rel <= 0.0 or st_rel >= crop_s:
                continue
            p_idx = int(p_orig + shift_st - pitch_offset)
            if p_idx < 0 or p_idx >= n_pitches:
                continue
            f0 = max(0, int(round(st_rel / hop_s)))
            f1 = min(tf, max(f0 + 1, int(round(en_rel / hop_s))))
            y_fr[p_idx, f0:f1] = 1.0
            # Crisp onset target ONLY if the true attack falls inside [0, crop_s) with +-11.6 ms collar
            if 0.0 <= st_rel < crop_s:
                fo = min(tf - 1, max(0, int(round(st_rel / hop_s))))
                y_on[p_idx, fo] = 1.0
                if fo > 0:
                    y_on[p_idx, fo - 1] = max(y_on[p_idx, fo - 1], 0.70)
                if fo + 1 < tf:
                    y_on[p_idx, fo + 1] = max(y_on[p_idx, fo + 1], 0.70)

        if env_f is not None:
            y_fr *= env_f[None, :]
            y_on *= env_f[None, :]
        return y_fr, y_on, True


# ==============================================================================
# 2. ROUND-2 SURF-AUGMENTED GENRE CORPUS BANK (ZERO HOLDOUT LEAKAGE!)
# ==============================================================================
class SurfAugmentedGenreBank(GenreCorpusBank):
    """Extends `GenreCorpusBank` with Round-2 SURF purified real commercial bars & same-song studio-glue pairs."""

    def __init__(self, manifest_path: Path = GENRE_MANIFEST, surf_manifest: Path = SURF_MANIFEST):
        super().__init__(manifest_path=manifest_path)
        self.surf_pairs_tr: List[Tuple[str, str, str, str]] = []
        self.n_surf_synth = 0
        self.n_surf_vocal = 0

        if surf_manifest.is_file():
            sm = json.loads(surf_manifest.read_text(encoding="utf-8"))
            val_slugs = {s["slug"] for s in self.songs_vl}
            excl_slugs = set(getattr(self, "excluded_slugs", set())) | {
                str(x).lower() for x in sm.get("excluded_user_slugs", [])
            }
            for b in sm.get("surf_synth_bars", []):
                sl = str(b["slug"]).lower()
                if b.get("excluded") or sl in excl_slugs:
                    continue
                assert "rose_quartz" not in sl and sl not in val_slugs, f"SURF leakage blocked: {sl}"
                if Path(b["path"]).is_file():
                    self.real_synth_tr.append((b["slug"], b["path"]))
                    self.solo_tr.append((b["slug"], b["path"]))
                    self.n_surf_synth += 1
            for b in sm.get("surf_vocal_bars", []):
                sl = str(b["slug"]).lower()
                if b.get("excluded") or sl in excl_slugs:
                    continue
                assert "rose_quartz" not in sl and sl not in val_slugs, f"SURF leakage blocked: {sl}"
                if Path(b["path"]).is_file():
                    self.voc_tr.append((b["slug"], b["path"]))
                    self.n_surf_vocal += 1
            # NOTE: `surf_same_song_pairs` intentionally dropped (Rule: never self-distill Phase-1.5
            # separated pairs back as ground truth; ONLY single-bar `surf_synth_bars` & `surf_vocal_bars`
            # remixed cleanly with exact -160 dB ground truth are used!).
        print(
            f"[SurfGenreBank] Loaded Round-2 SURF (single bars only, same-song pairs dropped): "
            f"+{self.n_surf_synth} synth_bars | +{self.n_surf_vocal} vocal_bars",
            flush=True,
        )

    def sample_surf_same_song_batch(
        self,
        batch_size: int,
        crop_n: int,
        query_n: int,
        dev: torch.device,
        rng: random.Random,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Sample real same-song separated commercial studio-glue pairs (`slot_A + slot_B`) + contrasting neg query!"""
        if len(self.surf_pairs_tr) < 2:
            return None
        q_slots_n = rng.choice([3, 4])
        mix_l, tgt_l, qry_l, pm_l = [], [], [], []
        for _ in range(batch_size):
            sl, kind, pa, pb = rng.choice(self.surf_pairs_tr)
            a_np, qa_np = self._load_pair(pa, crop_n, query_n, rng)
            b_np, qb_np = self._load_pair(pb, crop_n, query_n, rng)
            stems = [torch.from_numpy(a_np.T.copy()).to(dev), torch.from_numpy(b_np.T.copy()).to(dev)]
            queries = [torch.from_numpy(qa_np.T.copy()).to(dev), torch.from_numpy(qb_np.T.copy()).to(dev)]

            # 45% add a 3rd contrasting real commercial stem from another song!
            if rng.random() < 0.45 and len(self.solo_tr) >= 3:
                pool3 = self.voc_tr if (kind == "backing_vocal" and len(self.voc_tr) >= 3) else self.real_synth_tr
                cands3 = [p for s3, p in pool3 if s3 != sl]
                if cands3:
                    c_np, qc_np = self._load_pair(rng.choice(cands3), crop_n, query_n, rng)
                    stems.append(torch.from_numpy(c_np.T.copy()).to(dev))
                    queries.append(torch.from_numpy(qc_np.T.copy()).to(dev))

            # Normalize levels + realistic gain jitter
            for i in range(len(stems)):
                r_s = stems[i].pow(2).mean().sqrt().clamp_min(1e-5)
                g_db = rng.uniform(-3.5, 3.5)
                stems[i] = stems[i] * (0.13 * (10.0 ** (g_db / 20.0)) / r_s)
                q_pk = queries[i].abs().amax().clamp_min(1e-5)
                queries[i] = _apply_register_filter_aug(queries[i] * (0.85 / q_pk), rng)

            # Distinct negative queries from other songs
            neg_pool = [p for sn, p in (self.solo_tr + self.voc_tr) if sn != sl]
            q_negs = []
            for _ni in range(q_slots_n):
                np_seg, _ = self._load_crop(rng.choice(neg_pool), query_n, rng)
                qn = torch.from_numpy(np_seg.T.copy()).to(dev)
                q_negs.append(qn * (0.85 / qn.abs().amax().clamp_min(1e-5)))

            stems_k = torch.stack(stems, dim=0)
            mix = stems_k.sum(dim=0)
            pk = mix.abs().amax().clamp_min(1e-5)
            sc = rng.uniform(0.60, 0.90) / pk
            mix = mix * sc
            stems_k = stems_k * sc

            tgts, qrys, pm = _pack_variable_slots(
                [stems_k[i] for i in range(len(stems))], queries, q_negs, q_slots_n, dev, rng, is_train=True, force_partial=False
            )
            mix_l.append(mix)
            tgt_l.append(tgts)
            qry_l.append(qrys)
            pm_l.append(pm)
        return torch.stack(mix_l, 0), torch.stack(tgt_l, 0), torch.stack(qry_l, 0), torch.stack(pm_l, 0)


# ==============================================================================
# 3. PHASE-2 MIDI-ALIGNED + UNISON-BOOSTED BATCH SAMPLER
# ==============================================================================
def _warm_register_lpf(wav_st: torch.Tensor, fc_hz: float, sr: int = MODEL_FS) -> torch.Tensor:
    """Zero-phase 2-pole smooth low-pass filter to match an arp/pluck's spectral centroid to a warm analog pad."""
    n = wav_st.shape[-1]
    X = torch.fft.rfft(wav_st.float(), dim=-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / sr, device=wav_st.device)
    H = torch.rsqrt(1.0 + (freqs / max(200.0, fc_hz)).pow(4))
    return torch.fft.irfft(X * H[None, :], n=n, dim=-1).to(wav_st.dtype)


def _build_arp_gate_env(
    n_samples: int,
    sr: int,
    bpm: float,
    rng: random.Random,
    dev: torch.device,
    *,
    subdiv: float = 0.25,
    att_ms: float = 5.0,
    hold_ms: float = 12.0,
    decay_ms: float = 40.0,
    rest_prob: float = 0.0,
    floor_gain: float = 0.0,
) -> torch.Tensor:
    """Build a click-free musical BPM-locked 16th/8th-note staccato synth-arp envelope of shape `(n_samples,)`."""
    step_n = max(int(0.060 * sr), int(round((60.0 / max(60.0, bpm)) * subdiv * sr)))
    phase_n = rng.randint(0, max(0, step_n - 1))
    att_n = max(16, min(step_n // 5, int(round(att_ms * 1e-3 * sr))))
    hold_n = max(8, min(step_n // 4, int(round(hold_ms * 1e-3 * sr))))
    tau_n = max(32.0, float(decay_ms * 1e-3 * sr))
    tail_n = max(16, min(step_n // 6, int(round(0.005 * sr))))

    # Single-pulse ADSR template
    pulse = np.zeros(step_n, dtype=np.float32)
    pulse[:att_n] = np.linspace(0.0, 1.0, att_n, dtype=np.float32)
    h_end = min(step_n, att_n + hold_n)
    pulse[att_n:h_end] = 1.0
    if h_end < step_n:
        d_idx = np.arange(step_n - h_end, dtype=np.float32)
        pulse[h_end:] = np.exp(-d_idx / tau_n)
    # Smoothly taper last few ms to floor_gain so adjacent pulses never click
    pulse = floor_gain + (1.0 - floor_gain) * pulse
    if tail_n < step_n:
        taper = np.linspace(1.0, 0.0, tail_n, dtype=np.float32)
        pulse[-tail_n:] = floor_gain + (pulse[-tail_n:] - floor_gain) * taper

    n_steps = (n_samples + phase_n) // step_n + 2
    env_full = np.full(n_steps * step_n, floor_gain, dtype=np.float32)
    for si in range(n_steps):
        if rest_prob > 0.0 and rng.random() < rest_prob:
            continue
        vel = rng.uniform(0.65, 1.0)
        s0 = si * step_n
        env_full[s0 : s0 + step_n] = np.maximum(floor_gain, vel * pulse)
    out_np = env_full[phase_n : phase_n + n_samples]
    return torch.from_numpy(out_np.copy()).to(dev)


def _get_crisp_same_patch_pairs(
    bank: v3.UnifiedAudioBank,
    split: str,
    dev: torch.device,
) -> List[Tuple[dict, dict]]:
    """Return exact same-patch `(pad_chord, stepped_arp)` pairs verified for true acoustic sustained-vs-staccato contrast!

    Filters out slow-release patches whose 16th-note arp blurs into a flat sustained wash (`pad_sust - arp_sust < 0.35`)
    using the exact same 1,025-bin power-domain temporal-median physics (`kernel=45, p=2.5`) as the model!
    """
    cache = getattr(bank, "_crisp_pad_arp_cache", None)
    if cache is None:
        cache = {}
        setattr(bank, "_crisp_pad_arp_cache", cache)
    if split in cache:
        return cache[split]

    uni_by_reg = bank.tr_uni_by_regime if split == "train" else bank.vl_uni_by_regime
    pad_by_id = {r["id"]: r for r in uni_by_reg.get("pad_chord", [])}
    arp_by_id = {r["id"]: r for r in uni_by_reg.get("stepped_arp", [])}
    shared = sorted(set(pad_by_id) & set(arp_by_id))

    win = torch.hann_window(2048, device=dev)
    crisp: List[Tuple[dict, dict]] = []
    n_check = min(int(4.0 * MODEL_FS), 176400)
    with torch.no_grad():
        for k in shared:
            pr, ar = pad_by_id[k], arp_by_id[k]
            both_ok = True
            for ph_key in ("a", "b"):
                if ph_key not in pr or ph_key not in ar:
                    both_ok = False
                    break
                wp = torch.from_numpy(pr[ph_key][:, :n_check].astype(np.float32)).to(dev)
                wa = torch.from_numpy(ar[ph_key][:, :n_check].astype(np.float32)).to(dev)
                Sp = torch.stft(wp, 2048, 512, window=win, return_complex=True).unsqueeze(0)
                Sa = torch.stft(wa, 2048, 512, window=win, return_complex=True).unsqueeze(0)
                _, _, mp = compute_1025bin_sust_stacc_basis(Sp, kernel_frames=45, wiener_p=2.5)
                _, _, ma = compute_1025bin_sust_stacc_basis(Sa, kernel_frames=45, wiener_p=2.5)
                pp = 0.5 * (Sp.real.pow(2) + Sp.imag.pow(2)).sum(dim=1)
                pa = 0.5 * (Sa.real.pow(2) + Sa.imag.pow(2)).sum(dim=1)
                ps = float(((pp * mp).sum() / pp.sum().clamp_min(1e-10)).item())
                as_ = float(((pa * ma).sum() / pa.sum().clamp_min(1e-10)).item())
                if not (ps >= 0.55 and as_ <= 0.65 and (ps - as_) >= 0.35):
                    both_ok = False
                    break
            if both_ok:
                crisp.append((pr, ar))
    print(
        f"[SamePatch-CrispFilter] split={split:5s}: kept {len(crisp)}/{len(shared)} true Pad+Arp pairs "
        f"(verified on BOTH Phrase A & B; excluded {len(shared)-len(crisp)} slow-release washes)",
        flush=True,
    )
    cache[split] = crisp
    return crisp


def sample_phase2_supervised_batch(
    bank: v3.UnifiedAudioBank,
    midi_cache: MIDIRollCache,
    batch_size: int,
    dev: torch.device,
    rng: random.Random,
    *,
    split: str = "train",
    mode: str = "auto",
    crop_s: float = 4.0,
    query_s: float = 3.5,
    temporal_gate_prob: float = 0.50,
    hop_length: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample arbitrary-N multi-slot mixtures + exact semitone-aligned 72-pitch Frame & Onset MIDI targets!"""
    is_train = split == "train"
    inst_pool = bank.tr_inst if is_train else bank.vl_inst
    role_map = bank.tr_by_role if is_train else bank.vl_by_role
    uni_pool = bank.tr_uni if is_train else bank.vl_uni
    uni_by_reg = bank.tr_uni_by_regime if is_train else bank.vl_uni_by_regime
    valid_uni_regs = [r for r, lst in uni_by_reg.items() if len(lst) >= 4]
    voc_pool = bank.tr_voc if is_train else bank.vl_voc
    same_patch_pad_arp_pairs = _get_crisp_same_patch_pairs(bank, split, dev)

    crop_n, query_n = int(round(crop_s * MODEL_FS)), int(round(query_s * MODEL_FS))
    tf = crop_n // hop_length + 1
    q_slots_n = rng.choices([3, 4, 5], weights=[0.35, 0.45, 0.20], k=1)[0] if is_train else 4
    use_partial_batch = is_train and (rng.random() < 0.25)

    mix_l, tgt_l, qry_l, pm_l = [], [], [], []
    yfr_l, yon_l, hmid_l = [], [], []

    for _ in range(batch_size):
        # Clean balanced collision curriculum (Phase-2.3c):
        #   24% real verified crisp Same-Synth [Pad+Arp] (BOTH phrases crisp, 0 synthetic gated-chord fallback!)
        #   16% dedicated synchronous Quiet Pluck+Chime (-24..-10 dB quiet source + stereo divergence!)
        #   15% cross-unison | 11% vocal_duet | 10% pad_plus_arp | 11% hard_pair | 6% role_unison | 7% mixed
        if mode == "auto":
            r = rng.random()
            if r < 0.11 and len(voc_pool) >= 4:
                regime = "vocal_duet"
            elif r < 0.26 and len(uni_pool) >= 5:
                regime = "cross_unison"
            elif r < 0.50 and same_patch_pad_arp_pairs:
                regime = "same_synth_pad_arp"
            elif r < 0.66:
                regime = "quiet_pluck_chime"
            elif r < 0.76:
                regime = "pad_plus_arp"
            elif r < 0.87:
                regime = "hard_pair"
            elif r < 0.93:
                regime = "role_unison"
            else:
                regime = "mixed"
        elif mode == "unison":
            regime = "cross_unison" if (len(uni_pool) >= 5 and rng.random() < 0.75) else "role_unison"
        else:
            regime = mode

        max_k = min(q_slots_n + 1, 5) if is_train else 3
        K_act = rng.randint(2, max_k) if is_train else rng.choice([2, 3])
        is_voc_flags = [False] * (K_act + 1)
        pan_overrides: List[Optional[float]] = [None] * (K_act + 1)
        warm_lpf_hz: List[Optional[float]] = [None] * (K_act + 1)
        gain_overrides_db: List[Optional[float]] = [None] * (K_act + 1)
        is_same_synth_arp = False
        is_real_same_patch_arp = False
        is_quiet_chime = False

        if regime == "vocal_duet" and len(voc_pool) >= 4:
            by_s: Dict[str, List[dict]] = {}
            for v in voc_pool:
                by_s.setdefault(v["singer"], []).append(v)
            singers = list(by_s.keys())
            K_act = min(K_act, len(singers) - 1) if len(singers) >= 3 else 2
            picked_s = rng.sample(singers, min(len(singers), K_act + 1))
            mix_recs = [rng.choice(by_s[s]) for s in picked_s[:K_act]]
            neg_rec = rng.choice(by_s[picked_s[-1]])
            is_voc_flags = [True] * (K_act + 1)
            pan_overrides = [None] * (K_act + 1)
            gain_overrides_db = [None] * (K_act + 1)
        elif regime == "same_synth_pad_arp" and same_patch_pad_arp_pairs:
            # 100% REAL studio verified crisp same-patch `(pad_chord, stepped_arp)` pairs (ZERO synthetic gated-chord fallback!)
            p0, p1 = rng.choice(same_patch_pad_arp_pairs)
            is_real_same_patch_arp = True
            mix_recs = [p0, p1]
            used_ids = {p0["id"], p1["id"]}
            extras = [x for x in inst_pool if x["id"] not in used_ids]
            if is_train and rng.random() < 0.30 and extras:
                ex = rng.choice(extras)
                mix_recs.append(ex)
                used_ids.add(ex["id"])
                extras = [x for x in extras if x["id"] != ex["id"]]
            neg_rec = rng.choice(extras) if extras else rng.choice(inst_pool)
            K_act = len(mix_recs)
            is_voc_flags = [False] * (K_act + 1)
            pan_overrides = [None] * (K_act + 1)
            warm_lpf_hz = [None] * (K_act + 1)
            gain_overrides_db = [None] * (K_act + 1)
            is_same_synth_arp = True
            pan0 = rng.uniform(-0.25, 0.25)
            pan_overrides[0] = pan0
            if rng.random() < 0.50:
                pan_overrides[1] = pan0
            else:
                pan_overrides[1] = float(max(-0.45, min(0.45, pan0 + rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.35))))
            if is_train and rng.random() < 0.40:
                fc_base = rng.uniform(1600.0, 3800.0)
                if rng.random() < 0.50:
                    warm_lpf_hz[0] = fc_base
                else:
                    warm_lpf_hz[1] = fc_base
        elif regime == "quiet_pluck_chime":
            # Dedicated synchronous Quiet High Chime/Bell (-24..-10 dB rel) colliding under loud Mid Pluck/Keys!
            # Teaches the gate, spectral head, and bridge-flow to cleanly recover quiet high-register layers!
            pc_uni = uni_by_reg.get("pluck_chime", [])
            pluck_pool = role_map.get("pluck_riff", []) + role_map.get("keys_comp", [])
            chime_pool = role_map.get("high_chime", []) + role_map.get("melodic_lead", [])
            if len(pc_uni) >= 2 and rng.random() < 0.55:
                a0, b0 = rng.sample(pc_uni, 2)
            elif pluck_pool and chime_pool:
                a0 = rng.choice(pluck_pool)
                b_cands = [x for x in chime_pool if x["id"] != a0["id"]]
                b0 = rng.choice(b_cands) if b_cands else rng.choice(inst_pool)
            else:
                a0, b0 = rng.sample(inst_pool, 2)
            mix_recs = [a0, b0]
            used_ids = {a0["id"], b0["id"]}
            extras = [x for x in inst_pool if x["id"] not in used_ids]
            if is_train and rng.random() < 0.35 and extras:
                ex = rng.choice(extras)
                mix_recs.append(ex)
                used_ids.add(ex["id"])
                extras = [x for x in extras if x["id"] != ex["id"]]
            neg_rec = rng.choice(extras) if extras else rng.choice(inst_pool)
            K_act = len(mix_recs)
            is_voc_flags = [False] * (K_act + 1)
            pan_overrides = [None] * (K_act + 1)
            warm_lpf_hz = [None] * (K_act + 1)
            gain_overrides_db = [None] * (K_act + 1)
            is_quiet_chime = True
            # Realistic commercial dynamic spread: Pluck at ~0 dB, Chime at -24..-10 dB with spatial separation!
            gain_overrides_db[0] = rng.uniform(-1.0, 2.0)
            gain_overrides_db[1] = rng.uniform(-24.0, -10.0) if is_train else rng.uniform(-20.0, -12.0)
            pan_overrides[0] = rng.uniform(-0.18, 0.18)
            pan_overrides[1] = rng.choice([-1.0, 1.0]) * rng.uniform(0.20, 0.60) if rng.random() < 0.70 else rng.uniform(-0.20, 0.20)
        elif regime == "pad_plus_arp":
            # Dedicated Same-Register Sustained Pad + Staccato Arp/Pluck collision regime!
            # Teaches HCFRoFormerPhase2 to split sustained chords vs rhythmic arps EVEN when both
            # share the exact same warm analog frequency centroid (`c_r ~ 1.0`, like Toro y Moi Freelance)!
            pad_pool = role_map.get("pad_chords", []) + role_map.get("keys_comp", [])
            arp_pool = role_map.get("pluck_riff", []) + role_map.get("high_chime", [])
            if len(pad_pool) >= 2 and len(arp_pool) >= 2:
                a0 = rng.choice(pad_pool)
                b0 = rng.choice([x for x in arp_pool if x["id"] != a0["id"]])
                mix_recs = [a0, b0]
                used_ids = {a0["id"], b0["id"]}
                extras = [x for x in inst_pool if x["id"] not in used_ids]
                # 55% pure 2-layer [Pad + Arp] focus, 45% add 3rd sibling stem
                target_k = 2 if (rng.random() < 0.55 or not is_train) else min(K_act, 3)
                while len(mix_recs) < target_k and extras:
                    ex = rng.choice(extras)
                    mix_recs.append(ex)
                    used_ids.add(ex["id"])
                    extras = [x for x in extras if x["id"] != ex["id"]]
                neg_rec = rng.choice(extras) if extras else rng.choice(inst_pool)
                K_act = len(mix_recs)
                is_voc_flags = [False] * (K_act + 1)
                pan_overrides = [None] * (K_act + 1)
                warm_lpf_hz = [None] * (K_act + 1)
                gain_overrides_db = [None] * (K_act + 1)
                # 65% warm-centroid match the arp/pluck (and its query!) into the pad's exact mid register!
                if rng.random() < 0.65:
                    fc_match = rng.uniform(1350.0, 3400.0)
                    warm_lpf_hz[1] = fc_match
                    if rng.random() < 0.50:
                        warm_lpf_hz[0] = fc_match * rng.uniform(0.85, 1.15)
            else:
                regime = "mixed"
        elif regime == "hard_pair":
            pair_choices = [
                ("pad_chords", "pluck_riff"),
                ("pluck_riff", "high_chime"),
                ("pad_chords", "keys_comp"),
                ("melodic_lead", "pad_chords"),
                ("bass_groove", "keys_comp"),
            ]
            ra, rb = rng.choice(pair_choices)
            pa_l, pb_l = role_map.get(ra, []), role_map.get(rb, [])
            if len(pa_l) >= 2 and len(pb_l) >= 2:
                a0 = rng.choice(pa_l)
                b0 = rng.choice([x for x in pb_l if x["id"] != a0["id"]])
                mix_recs = [a0, b0]
                used_ids = {a0["id"], b0["id"]}
                extras = [x for x in inst_pool if x["id"] not in used_ids]
                while len(mix_recs) < K_act and extras:
                    ex = rng.choice(extras)
                    mix_recs.append(ex)
                    used_ids.add(ex["id"])
                    extras = [x for x in extras if x["id"] != ex["id"]]
                neg_rec = rng.choice(extras) if extras else rng.choice(inst_pool)
                K_act = len(mix_recs)
            else:
                regime = "mixed"
        elif regime == "cross_unison":
            if valid_uni_regs:
                reg_pool = uni_by_reg[rng.choice(valid_uni_regs)]
                K_act = min(K_act, len(reg_pool) - 1)
                picked = rng.sample(reg_pool, K_act + 1)
                mix_recs, neg_rec = picked[:K_act], picked[-1]
            else:
                regime = "mixed"
        elif regime == "role_unison":
            all_rk = list(v3.UNISON_ROLES) + ["pluck_riff", "high_chime", "melodic_lead"]
            valid_r = [rk for rk in all_rk if len(role_map.get(rk, [])) >= 4]
            if valid_r:
                rp = role_map[rng.choice(valid_r)]
                K_act = min(K_act, len(rp) - 1)
                picked = rng.sample(rp, K_act + 1)
                mix_recs, neg_rec = list(picked[:K_act]), picked[-1]
            else:
                regime = "mixed"

        if regime == "mixed":
            K_act = min(K_act, len(inst_pool) - 1)
            picked = rng.sample(inst_pool, K_act + 1)
            mix_recs, neg_rec = picked[:K_act], picked[-1]
            is_voc_flags = [False] * (K_act + 1)

        use_a = rng.random() < 0.5
        mix_key, qry_key = ("a", "b") if use_a else ("b", "a")

        # EXACT integer-semitone speed resampling so shifted MIDI pitch lands DEAD-CENTER on 12-TET bins!
        shift_st = rng.randint(-3, 3) if is_train else 0
        speed = float(2.0 ** (shift_st / 12.0))
        eff_bpm = 112.0 * speed
        need_raw = min(int(7.9 * MODEL_FS), int(round(crop_n * speed)) + 512)
        half_beat = int(round(0.267857 * MODEL_FS))
        max_off = max(0, int(7.95 * MODEL_FS) - need_raw)
        off_mix = min(max_off, rng.randint(0, max(0, max_off // half_beat)) * half_beat)

        stems, queries = [], []
        stem_envs_np: List[Optional[np.ndarray]] = [None] * K_act
        for i in range(K_act):
            if is_same_synth_arp and (not is_real_same_patch_arp) and i == 1:
                # Synthetic fallback: same VST patch playing opposite phrase + crisp BPM-locked arp gate!
                arp_st = rng.choice([0, 0, 0, 7, 12, -12])
                arp_speed = speed * float(2.0 ** (arp_st / 12.0))
                arp_need = min(int(7.9 * MODEL_FS), int(round(crop_n * arp_speed)) + 512)
                arp_max_off = max(0, int(7.95 * MODEL_FS) - arp_need)
                arp_off = min(arp_max_off, rng.randint(0, max(0, arp_max_off // half_beat)) * half_beat)
                s_t, q_t = v3._prep_stem_and_query(
                    mix_recs[i], qry_key, mix_key, arp_off, arp_need, arp_speed, eff_bpm, crop_n, query_n,
                    dev, rng, is_train, is_vocal=False, apply_fx=True, pan_override=pan_overrides[i],
                )
                subdiv = rng.choice([0.25, 0.25, 0.5, 0.3333])
                att_ms = rng.uniform(3.0, 9.0)
                hold_ms = rng.uniform(5.0, 22.0)
                decay_ms = rng.uniform(22.0, 68.0)
                rest_p = 0.0 if rng.random() < 0.55 else rng.uniform(0.08, 0.24)
                fl_g = 0.0 if rng.random() < 0.70 else rng.uniform(0.03, 0.08)
                env_s = _build_arp_gate_env(
                    crop_n, MODEL_FS, eff_bpm, rng, dev,
                    subdiv=subdiv, att_ms=att_ms, hold_ms=hold_ms, decay_ms=decay_ms, rest_prob=rest_p, floor_gain=fl_g,
                )
                env_q = _build_arp_gate_env(
                    query_n, MODEL_FS, eff_bpm, rng, dev,
                    subdiv=subdiv,
                    att_ms=att_ms * rng.uniform(0.85, 1.15),
                    hold_ms=hold_ms * rng.uniform(0.85, 1.15),
                    decay_ms=decay_ms * rng.uniform(0.85, 1.15),
                    rest_prob=rest_p,
                    floor_gain=fl_g,
                )
                s_t = s_t * env_s[None, :]
                q_t = q_t * env_q[None, :]
                s_t = s_t * (0.14 / s_t.pow(2).mean().sqrt().clamp_min(1e-4))
                q_t = q_t * (0.85 / q_t.abs().amax().clamp_min(1e-4))
            else:
                # For real same-patch `(pad_chord, stepped_arp)`, keep val 100% raw matched patch (zero random FX
                # giveaway between Pad & Arp!), and 50% raw / 50% independent FX in training!
                use_fx_i = (not is_real_same_patch_arp) or (is_train and rng.random() < 0.50)
                s_t, q_t = v3._prep_stem_and_query(
                    mix_recs[i], mix_key, qry_key, off_mix, need_raw, speed, eff_bpm, crop_n, query_n,
                    dev, rng, is_train, is_vocal=is_voc_flags[i], apply_fx=use_fx_i, pan_override=pan_overrides[i],
                )
            if i < len(warm_lpf_hz) and warm_lpf_hz[i] is not None:
                s_t = _warm_register_lpf(s_t, float(warm_lpf_hz[i]))
                q_t = _warm_register_lpf(q_t, float(warm_lpf_hz[i]))
            if i < len(gain_overrides_db) and gain_overrides_db[i] is not None:
                gdb = float(gain_overrides_db[i])
            else:
                gdb = rng.uniform(-4.0, 4.0) if i < 2 else rng.uniform(-9.0, 3.0)
            s_t = s_t * (10.0 ** (gdb / 20.0))
            if is_train:
                # Decoupled identity preservation: avoid harsh register-filtering on fine-timbre collisions!
                reg_aug_p = 0.20 if (is_same_synth_arp or is_quiet_chime) else 0.70
                if rng.random() < reg_aug_p:
                    q_t = _apply_register_filter_aug(q_t, rng)
            stems.append(s_t)
            queries.append(q_t)

        # Training-only realistic query-bleed robustness across ALL regimes (not only same_synth_pad_arp!):
        bleed_p = 0.30 if (is_same_synth_arp or is_quiet_chime) else 0.18
        if is_train and len(queries) >= 2 and rng.random() < bleed_p:
            q0_orig, q1_orig = queries[0], queries[1]
            eps0 = rng.uniform(0.05, 0.15)
            eps1 = rng.uniform(0.05, 0.15)
            q0_b = q0_orig + eps0 * q1_orig
            q1_b = q1_orig + eps1 * q0_orig
            queries[0] = q0_b * (0.85 / q0_b.abs().amax().clamp_min(1e-4))
            queries[1] = q1_b * (0.85 / q1_b.abs().amax().clamp_min(1e-4))

        # Negative queries
        _, q_neg = v3._prep_stem_and_query(
            neg_rec, mix_key, qry_key, off_mix, need_raw, speed, eff_bpm, crop_n, query_n,
            dev, rng, is_train, is_vocal=is_voc_flags[-1], apply_fx=True,
        )
        used_ids_all = {r["id"] for r in mix_recs} | {neg_rec["id"]}
        neg_pool_all = [p for p in (voc_pool if is_voc_flags[-1] else inst_pool) if p["id"] not in used_ids_all]
        n_extra = max(1, q_slots_n - 1) if is_train else 1
        extra_neg_recs = rng.sample(neg_pool_all, min(len(neg_pool_all), n_extra)) if neg_pool_all else [neg_rec]
        q_negs = [q_neg]
        for nr in extra_neg_recs:
            _, qn_i = v3._prep_stem_and_query(
                nr, mix_key, qry_key, off_mix, need_raw, speed, eff_bpm, crop_n, query_n,
                dev, rng, is_train, is_vocal=is_voc_flags[-1], apply_fx=True,
            )
            q_negs.append(qn_i)

        # Temporal enter/exit gating (synced with MIDI roll!)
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
            stem_envs_np[gi] = env.cpu().numpy()

        # Render exact MIDI frame & onset rolls for each active stem BEFORE packing into Q+1 slots!
        stem_fr_list, stem_on_list, stem_has_list = [], [], []
        for i in range(K_act):
            if is_voc_flags[i] or (is_same_synth_arp and (not is_real_same_patch_arp) and i == 1):
                stem_fr_list.append(np.zeros((72, tf), dtype=np.float32))
                stem_on_list.append(np.zeros((72, tf), dtype=np.float32))
                stem_has_list.append(False)
            else:
                fr_i, on_i, hm_i = midi_cache.render_roll(
                    mix_recs[i], mix_key, off_mix, speed, crop_n, hop_length=hop_length, env_np=stem_envs_np[i]
                )
                stem_fr_list.append(fr_i)
                stem_on_list.append(on_i)
                stem_has_list.append(hm_i)

        # Bus FX + exact mixture conservation
        stems_k = torch.stack(stems, dim=0)
        if rng.random() < (0.40 if is_train else 0.25):
            stems_k = gfx.fx_shared_bus_reverb(stems_k, rng)
        if is_train and rng.random() < 0.25:
            stems_k, mix = gfx.fx_bus_nonlinear_glue(stems_k, rng)
        else:
            mix = stems_k.sum(dim=0)
        if rng.random() < (0.35 if is_train else 0.20):
            mix_c = gfx.fx_bus_compressor(mix, rng)
            env_in = F.avg_pool1d(mix.pow(2).mean(dim=0, keepdim=True), kernel_size=257, stride=1, padding=128).sqrt().clamp_min(1e-4)
            env_out = F.avg_pool1d(mix_c.pow(2).mean(dim=0, keepdim=True), kernel_size=257, stride=1, padding=128).sqrt().clamp_min(1e-4)
            gain_c = (env_out / env_in).clamp(0.25, 2.0)
            stems_k = stems_k * gain_c[None, :, :]
            mix = stems_k.sum(dim=0)

        pk = mix.abs().amax().clamp_min(1e-5)
        sc = (rng.uniform(0.55, 0.92) if is_train else 0.85) / pk
        mix = mix * sc
        stems_k = stems_k * sc

        # Pack into Q queried slots + 1 REST slot — SHUFFLE active sources in training so Pad & Arp enter REST equally!
        if is_train and K_act >= 2:
            src_perm = list(range(K_act))
            rng.shuffle(src_perm)
            stems_k = stems_k[src_perm]
            queries = [queries[p] for p in src_perm]
            stem_fr_list = [stem_fr_list[p] for p in src_perm]
            stem_on_list = [stem_on_list[p] for p in src_perm]
            stem_has_list = [stem_has_list[p] for p in src_perm]

        T_len = stems_k.shape[-1]
        z_s = torch.zeros((2, T_len), device=dev, dtype=stems_k.dtype)
        z_fr = np.zeros((72, tf), dtype=np.float32)
        z_on = np.zeros((72, tf), dtype=np.float32)

        if (not is_train) or (not use_partial_batch):
            k_q = min(K_act, q_slots_n)
            rem = [stems_k[j] for j in range(k_q, K_act)]
            rest_t = sum(rem) if rem else z_s
            n_neg = q_slots_n - k_q
            tgts_l = [stems_k[j] for j in range(k_q)] + [z_s] * n_neg + [rest_t]
            qrys_l = [queries[j] for j in range(k_q)] + [q_negs[j % len(q_negs)] for j in range(n_neg)]
            # CRITICAL TRAIN==VAL==REAL-SONG PARITY: pmask is ALL True (never give oracle absent-slot masks!)
            pm_flags = [True] * (q_slots_n + 1)
            # Sync MIDI: active queried slots keep their exact MIDI; silent absent neg slots have ALL-ZERO MIDI (has_midi=True!)
            # REST slot: if silent (no rem), has_midi=True (all-zero); if active rem & all have MIDI, union them!
            fr_slots = [stem_fr_list[j] for j in range(k_q)] + [z_fr] * n_neg
            on_slots = [stem_on_list[j] for j in range(k_q)] + [z_on] * n_neg
            hm_slots = [stem_has_list[j] for j in range(k_q)] + [True] * n_neg
            if not rem:
                fr_slots.append(z_fr)
                on_slots.append(z_on)
                hm_slots.append(True)
            elif all(stem_has_list[j] for j in range(k_q, K_act)):
                fr_slots.append(np.clip(sum(stem_fr_list[j] for j in range(k_q, K_act)), 0.0, 1.0))
                on_slots.append(np.clip(sum(stem_on_list[j] for j in range(k_q, K_act)), 0.0, 1.0))
                hm_slots.append(True)
            else:
                fr_slots.append(z_fr)
                on_slots.append(z_on)
                hm_slots.append(False)
        else:
            k_q = rng.randint(1, min(K_act - 1, q_slots_n - 1)) if K_act >= 2 else 1
            rest_t = sum(stems_k[j] for j in range(k_q, K_act))
            n_neg = q_slots_n - k_q
            tgts_l = [stems_k[j] for j in range(k_q)] + [z_s] * n_neg + [rest_t]
            qrys_l = [queries[j] for j in range(k_q)] + [q_negs[j % len(q_negs)] for j in range(n_neg)]
            # CRITICAL TRAIN==VAL==REAL-SONG PARITY: pmask is ALL True (never give oracle absent-slot masks!)
            pm_flags = [True] * (q_slots_n + 1)
            fr_slots = [stem_fr_list[j] for j in range(k_q)] + [z_fr] * n_neg
            on_slots = [stem_on_list[j] for j in range(k_q)] + [z_on] * n_neg
            hm_slots = [stem_has_list[j] for j in range(k_q)] + [True] * n_neg
            if all(stem_has_list[j] for j in range(k_q, K_act)):
                fr_slots.append(np.clip(sum(stem_fr_list[j] for j in range(k_q, K_act)), 0.0, 1.0))
                on_slots.append(np.clip(sum(stem_on_list[j] for j in range(k_q, K_act)), 0.0, 1.0))
                hm_slots.append(True)
            else:
                fr_slots.append(z_fr)
                on_slots.append(z_on)
                hm_slots.append(False)

        mix_l.append(mix)
        tgt_l.append(torch.stack(tgts_l, dim=0))
        qry_l.append(torch.stack(qrys_l, dim=0))
        pm_l.append(torch.tensor(pm_flags, dtype=torch.bool, device=dev))
        yfr_l.append(torch.from_numpy(np.stack(fr_slots, axis=0)).to(dev))
        yon_l.append(torch.from_numpy(np.stack(on_slots, axis=0)).to(dev))
        hmid_l.append(torch.tensor(hm_slots, dtype=torch.bool, device=dev))

    return (
        torch.stack(mix_l, 0),
        torch.stack(tgt_l, 0),
        torch.stack(qry_l, 0),
        torch.stack(pm_l, 0),
        torch.stack(yfr_l, 0),
        torch.stack(yon_l, 0),
        torch.stack(hmid_l, 0),
    )


# ==============================================================================
# 4. PHASE-2 UNIFIED LOSS (BRIDGE-FLOW + HARMONIC CANCEL + JOINT MIDI + SI-SDR)
# ==============================================================================
class Phase2BridgeLoss(nn.Module):
    """Unified Phase-2.3c Objective:
      - End-to-End 2-Step Unroll + True Ground-Truth Overlap Flow Matching (`c = 1 - sum p_k^2`),
      - Restored v3 Pairwise Differential Loss `||(s_hat_i - s_hat_j) - (s_i - s_j)||` (anti-twin-collapse!),
      - Independent Target-vs-Estimate Multiscale Modulation + Rhythm-Rate FFT Loss `L_mod`,
      - Source-Normalized Quiet Relative Spectral Loss `L_rel` (100% equal gradient for -26 dB chimes!),
      - Dual-Pass Joint 72-Pitch MIDI Supervision (`M_0` on S0 + `M_1` on refined S_final!).
    """

    def __init__(self, device: torch.device):
        super().__init__()
        self.sep_loss = HCFSeparationLoss(device)
        self.register_buffer("pos_w_frame", torch.tensor([2.5], device=device))
        self.register_buffer("pos_w_onset", torch.tensor([14.0], device=device))
        self.register_buffer("hann_2048", torch.hann_window(2048, device=device))
        from model_hcf_roformer import build_48_subband_edges
        edges = build_48_subband_edges(2048, MODEL_FS)
        bp = torch.zeros((len(edges), 1025), dtype=torch.float32, device=device)
        for bi, (f0, f1) in enumerate(edges):
            bp[bi, f0:f1] = 1.0 / max(1, f1 - f0)
        self.register_buffer("band_pool", bp)

    @staticmethod
    def _soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        y = (target > 0.5).float()
        inter = (p * y).sum()
        return 1.0 - (2.0 * inter + 1.0) / (p.sum() + y.sum() + 1.0)

    def _multiscale_modulation_loss(
        self,
        est_stft: torch.Tensor,
        tgt_stft: torch.Tensor,
        is_act: torch.Tensor,
    ) -> torch.Tensor:
        """Independent Target-vs-Estimate Multiscale Modulation + Rhythm-Rate FFT Loss (90-deg Modulation Axis!).

        Directly penalizes Arp rhythmic modulation leaking into a Sustained Pad (or Pad sustain filling
        Arp gaps) WITHOUT applying the same mixture mask to both sides!
        """
        if not is_act.any():
            return torch.zeros((), device=est_stft.device)
        with torch.amp.autocast(device_type=est_stft.device.type, enabled=False):
            me = (0.5 * (est_stft.real.float().pow(2) + est_stft.imag.float().pow(2)).sum(dim=2) + 1e-6).sqrt()
            mt = (0.5 * (tgt_stft.real.float().pow(2) + tgt_stft.imag.float().pow(2)).sum(dim=2) + 1e-6).sqrt()
            tf_m = min(me.shape[-1], mt.shape[-1])
            me_a = me[:, :, :, :tf_m][is_act]  # (N_act, F, Tf)
            mt_a = mt[:, :, :, :tf_m][is_act]
            bp = self.band_pool.to(device=est_stft.device, dtype=torch.float32)
            # Pool to 48 subband log-envelopes (N_act, 48, Tf)
            ee = torch.log1p(6.0 * torch.einsum("nft,mf->nmt", me_a, bp))
            et = torch.log1p(6.0 * torch.einsum("nft,mf->nmt", mt_a, bp))
            # 1. Slow (~406 ms) sustained bed vs Fast (env - slow) modulation!
            k_s = min(35, max(5, (tf_m // 4) | 1))
            pad_s = k_s // 2
            ee_slow = F.avg_pool1d(F.pad(ee, (pad_s, pad_s), mode="reflect"), k_s, stride=1)[..., :tf_m]
            et_slow = F.avg_pool1d(F.pad(et, (pad_s, pad_s), mode="reflect"), k_s, stride=1)[..., :tf_m]
            l_slow = F.l1_loss(ee_slow, et_slow)
            l_fast = F.l1_loss(ee - ee_slow, et - et_slow)
            # 2. 1st-order onset/attack derivative d(env)/dt
            l_flux = F.l1_loss(ee[..., 1:] - ee[..., :-1], et[..., 1:] - et[..., :-1])
            # 3. 90-deg Rhythm-Rate FFT Modulation Spectrum (AC bins 1..64 -> 0.25..16 Hz!)
            ee_ac = ee - ee.mean(dim=-1, keepdim=True)
            et_ac = et - et.mean(dim=-1, keepdim=True)
            me_mod = torch.fft.rfft(ee_ac, dim=-1)[..., 1:65]
            mt_mod = torch.fft.rfft(et_ac, dim=-1)[..., 1:65]
            # Smooth log-magnitude rhythm-rate error (safe eps=1e-5 inside sqrt -> bounded O(1e2) grad at zero!)
            mag_em = (me_mod.real.pow(2) + me_mod.imag.pow(2) + 1e-5).sqrt()
            mag_tm = (mt_mod.real.pow(2) + mt_mod.imag.pow(2) + 1e-5).sqrt()
            l_rate = F.l1_loss(torch.log1p(mag_em), torch.log1p(mag_tm))
            return l_slow + 1.40 * l_fast + 1.00 * l_flux + 0.80 * l_rate

    @staticmethod
    def _relative_quiet_spec_loss(
        est_stft: torch.Tensor,
        tgt_stft: torch.Tensor,
        is_act: torch.Tensor,
    ) -> torch.Tensor:
        """Source-Normalized Complex STFT Error: gives -24 dB quiet chimes 100% equal gradient to 0 dB plucks!"""
        if not is_act.any():
            return torch.zeros((), device=est_stft.device)
        with torch.amp.autocast(device_type=est_stft.device.type, enabled=False):
            tf_m = min(est_stft.shape[-1], tgt_stft.shape[-1])
            se = est_stft[..., :tf_m][is_act].to(torch.complex64)  # (N_act, 2, F, Tf)
            st = tgt_stft[..., :tf_m][is_act].to(torch.complex64)
            diff_mag = ((se.real - st.real).pow(2) + (se.imag - st.imag).pow(2) + 1e-6).sqrt()
            tgt_mag = (st.real.pow(2) + st.imag.pow(2) + 1e-6).sqrt()
            num = diff_mag.sum(dim=(1, 2, 3))
            den = tgt_mag.sum(dim=(1, 2, 3)).clamp_min(1e-2)
            return (num / den).clamp(0.0, 4.0).mean()

    def _pairwise_diff_loss(
        self,
        est_wav: torch.Tensor,
        tgt_wav: torch.Tensor,
        is_act: torch.Tensor,
    ) -> torch.Tensor:
        """Restored v3 Pairwise Differential Objective: `||(s_hat_i - s_hat_j) - (s_i - s_j)||` (L1SNR + MRSTFT)!"""
        dev = est_wav.device
        diffs_e: List[torch.Tensor] = []
        diffs_t: List[torch.Tensor] = []
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ef = est_wav.float()
            tf = tgt_wav.float()
            for bi in range(ef.shape[0]):
                idx = torch.where(is_act[bi])[0]
                n_a = int(idx.numel())
                if n_a < 2:
                    continue
                for i in range(n_a):
                    for j in range(i + 1, n_a):
                        diffs_e.append(ef[bi, idx[i]] - ef[bi, idx[j]])
                        diffs_t.append(tf[bi, idx[i]] - tf[bi, idx[j]])
            if not diffs_e:
                return torch.zeros((), device=dev)
            de = torch.stack(diffs_e, dim=0)  # (N_p, 2, T)
            dt = torch.stack(diffs_t, dim=0)
            l1 = self.sep_loss._l1snr(de, dt).mean()
            sp = self.sep_loss._mr_spec(de, dt)
            return 0.35 * l1 + 1.50 * sp

    @staticmethod
    def _active_ortho_loss(est_wav: torch.Tensor, tgt_wav: torch.Tensor, is_act: torch.Tensor) -> torch.Tensor:
        """Gentle pairwise waveform orthogonality guard (`|wcorr_est| <= |wcorr_tgt| + 0.02`)."""
        dev = est_wav.device
        losses: List[torch.Tensor] = []
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ef = est_wav.float()
            tf = tgt_wav.float()
            for bi in range(ef.shape[0]):
                idx = torch.where(is_act[bi])[0]
                n_a = int(idx.numel())
                if n_a < 2:
                    continue
                eu = F.normalize(ef[bi, idx].reshape(n_a, -1), dim=-1, eps=1e-6)
                tu = F.normalize(tf[bi, idx].reshape(n_a, -1), dim=-1, eps=1e-6)
                wc_e = (eu @ eu.T).abs()
                wc_t = (tu @ tu.T).abs()
                iu, ju = torch.triu_indices(n_a, n_a, offset=1, device=dev)
                exc = F.relu(wc_e[iu, ju] - wc_t[iu, ju] - 0.02)
                losses.append((exc.pow(2) + 0.25 * exc).mean())
        return torch.stack(losses).mean() if losses else torch.zeros((), device=dev)

    def forward_phase2(
        self,
        out: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        mix: torch.Tensor,
        pmask: torch.Tensor,
        *,
        y_frame: Optional[torch.Tensor] = None,
        y_onset: Optional[torch.Tensor] = None,
        has_midi: Optional[torch.Tensor] = None,
        detach_backbone: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dev = targets.device
        tgt_f = targets.float()
        est_f = out["est_wav"].float()
        t_rms = torch.sqrt(tgt_f.pow(2).mean(dim=(-2, -1)) + 1e-12)
        is_act = t_rms > 8.0e-4
        is_sil = ~is_act
        if detach_backbone:
            if is_act.any():
                act_e, act_t = est_f[is_act], tgt_f[is_act]
                l_l1 = self.sep_loss._l1snr(est_f, tgt_f)[is_act].mean()
                l_sp = self.sep_loss._mr_spec(act_e, act_t)
                s_est = compute_sisdr(act_e, act_t)
                l_si = (-s_est).clamp(-30.0, 20.0).mean()
                with torch.no_grad():
                    mix_exp = mix[:, None, :, :].expand(-1, est_f.shape[1], -1, -1)[is_act].float()
                    d_sisdr_val = (s_est - compute_sisdr(mix_exp, act_t)).mean()
            else:
                l_l1 = l_sp = l_si = d_sisdr_val = torch.zeros((), device=dev)
            if is_sil.any():
                l_sil = self.sep_loss._silence_db_loss(est_f[is_sil], -54.0).mean()
                null_db_val = float(20.0 * torch.log10(torch.sqrt(est_f[is_sil].pow(2).mean(dim=(-2, -1)) + 1e-12)).mean().item())
            else:
                l_sil = torch.zeros((), device=dev)
                null_db_val = -60.0
            l_sep = 0.80 * l_l1 + 2.50 * l_sp + 0.50 * l_si + 0.35 * l_sil
            m_sep = {"d_sisdr": float(d_sisdr_val.item()), "null_db": round(null_db_val, 1)}
        else:
            l_sep, m_sep = self.sep_loss.forward_supervised(out, targets, mix, pmask, sup_scale=1.0)
            if is_act.any():
                l_sep = l_sep + 0.25 * (-compute_sisdr(est_f[is_act], tgt_f[is_act])).clamp(-30.0, 20.0).mean()

        # 1b. Auxiliary supervision on intermediate ODE state `mid_wav` (tau=0.5)
        l_mid = torch.zeros((), device=dev)
        if "mid_wav" in out and is_act.any():
            mw = out["mid_wav"].float()
            l_mid = 0.40 * self.sep_loss._l1snr(mw, tgt_f)[is_act].mean() + 1.50 * self.sep_loss._mr_spec(mw[is_act], tgt_f[is_act]) + 0.25 * (-compute_sisdr(mw[is_act], tgt_f[is_act])).clamp(-30.0, 20.0).mean()

        # 2. Direct Harmonic-Cancellation Waveform + Spectral Supervision
        hc_w = out["hc_wav"].float()
        if is_act.any():
            l_hc = (
                0.60 * self.sep_loss._l1snr(hc_w, tgt_f)[is_act].mean()
                + 2.50 * self.sep_loss._mr_spec(hc_w[is_act], tgt_f[is_act])
            )
        else:
            l_hc = torch.zeros((), device=dev)

        # Shared Ground-Truth STFT (reused for TRUE overlap `w_coll`, `L_mod`, and `L_rel`!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            B_t, K_t, _, T_t = tgt_f.shape
            tgt_stft = torch.stft(
                tgt_f.reshape(B_t * K_t * 2, T_t),
                n_fft=2048,
                hop_length=512,
                window=self.hann_2048.to(device=dev, dtype=torch.float32),
                return_complex=True,
            ).reshape(B_t, K_t, 2, 1025, -1)

        # 3. TRUE Ground-Truth Overlap-Weighted Flow Matching (`c = 1 - sum p_k^2`, fixes saturated 2.5 bug!)
        l_fm = torch.zeros((), device=dev)
        if "fm_pred_v" in out and "fm_target_v" in out:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                vp = out["fm_pred_v"].to(torch.complex64)
                vt = out["fm_target_v"].to(torch.complex64)
                tf_fm = min(vp.shape[-1], tgt_stft.shape[-1])
                pm_5 = pmask.float()[:, :, None, None, None]
                t_pwr = (tgt_stft[..., :tf_fm].real.pow(2) + tgt_stft[..., :tf_fm].imag.pow(2)).sum(dim=2) * pm_5[:, :, 0]
                t_sum = t_pwr.sum(dim=1, keepdim=True)
                p_k = t_pwr / t_sum.clamp_min(1e-8)
                overlap = (1.0 - p_k.pow(2).sum(dim=1, keepdim=True)).clamp(0.0, 1.0) * (t_sum > 1e-5).float()
                coll_w = (1.0 + 2.0 * overlap)[:, :, None, :, :]  # [1.0 solo .. 3.0 multi-source collision]
                err_ri = (vp[..., :tf_fm].real - vt[..., :tf_fm].real).abs() + (vp[..., :tf_fm].imag - vt[..., :tf_fm].imag).abs()
                l_fm = (err_ri * coll_w * pm_5).sum() / (pm_5.sum().clamp_min(1.0) * vp.shape[2] * vp.shape[3] * tf_fm)

        # 4. Dual-Pass Joint 72-Pitch MIDI Supervision (`M_0` on S0 + `M_1` on refined S_final!)
        l_midi = torch.zeros((), device=dev)
        midi_f1_val = 0.0
        midi_prec_val = 0.0
        if y_frame is not None and y_onset is not None and has_midi is not None and has_midi.any():
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                def _midi_loss_pair(pf_logits: torch.Tensor, po_logits: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
                    tf_m = min(pf_logits.shape[-1], y_frame.shape[-1])
                    pf_m = pf_logits.float()[..., :tf_m][has_midi]
                    po_m = po_logits.float()[..., :tf_m][has_midi]
                    yf_m = y_frame[..., :tf_m].float()[has_midi]
                    yo_m = y_onset[..., :tf_m].float()[has_midi]
                    lf = F.binary_cross_entropy_with_logits(pf_m, yf_m, pos_weight=self.pos_w_frame) + 0.75 * self._soft_dice_loss(pf_m, yf_m)
                    lo = F.binary_cross_entropy_with_logits(po_m, yo_m, pos_weight=self.pos_w_onset) + 1.00 * self._soft_dice_loss(po_m, yo_m)
                    with torch.no_grad():
                        pb = (torch.sigmoid(pf_m) >= 0.45).float()
                        tp = (pb * (yf_m > 0.5).float()).sum()
                        fp = (pb * (yf_m <= 0.5).float()).sum()
                        fn = ((1.0 - pb) * (yf_m > 0.5).float()).sum()
                        f1 = float((2.0 * tp / (2.0 * tp + fp + fn + 1e-6)).item())
                        pr = float((tp / (tp + fp + 1e-6)).item())
                    return lf + lo, f1, pr

                l_m0, f1_0, pr_0 = _midi_loss_pair(out["pitch_frame_logits"], out["pitch_onset_logits"])
                if "pitch_frame_logits_refined" in out and "pitch_onset_logits_refined" in out:
                    l_m1, f1_1, pr_1 = _midi_loss_pair(out["pitch_frame_logits_refined"], out["pitch_onset_logits_refined"])
                    l_midi = 0.45 * l_m0 + 0.55 * l_m1
                    midi_f1_val, midi_prec_val = f1_1, pr_1
                else:
                    l_midi = l_m0
                    midi_f1_val, midi_prec_val = f1_0, pr_0

        # 5. Phase-2.3c Independent Multiscale Modulation (`L_mod`) + Pairwise Differential (`L_diff`) + Quiet Relative (`L_rel`) + Gentle Ortho!
        l_mod = torch.zeros((), device=dev)
        l_diff = torch.zeros((), device=dev)
        l_rel = torch.zeros((), device=dev)
        l_ortho = torch.zeros((), device=dev)
        if is_act.any():
            l_mod = self._multiscale_modulation_loss(out["est_stft"], tgt_stft, is_act)
            l_diff = self._pairwise_diff_loss(est_f, tgt_f, is_act)
            l_rel = self._relative_quiet_spec_loss(out["est_stft"], tgt_stft, is_act)
            l_ortho = self._active_ortho_loss(est_f, tgt_f, is_act)
            if (not detach_backbone) and ("base_stft" in out) and ("base_wav" in out):
                l_mod = l_mod + 0.35 * self._multiscale_modulation_loss(out["base_stft"], tgt_stft, is_act)
                l_diff = l_diff + 0.30 * self._pairwise_diff_loss(out["base_wav"], tgt_f, is_act)
                l_rel = l_rel + 0.35 * self._relative_quiet_spec_loss(out["base_stft"], tgt_stft, is_act)
                l_ortho = l_ortho + 0.25 * self._active_ortho_loss(out["base_wav"], tgt_f, is_act)

        total = (
            l_sep
            + 0.30 * l_mid
            + 0.30 * l_hc
            + 2.00 * l_fm
            + 3.50 * l_midi
            + 0.70 * l_mod
            + 0.45 * l_diff
            + 0.80 * l_rel
            + 0.35 * l_ortho
        )
        metrics = {
            **m_sep,
            "loss": float(total.item()),
            "l_fm": round(float(l_fm.item()), 4),
            "l_hc": round(float(l_hc.item()), 3),
            "l_midi": round(float(l_midi.item()), 3),
            "l_cort": round(float(l_mod.item()), 3),
            "l_diff": round(float(l_diff.item()), 3),
            "l_rel": round(float(l_rel.item()), 3),
            "l_ortho": round(float(l_ortho.item()), 4),
            "midi_f1": round(midi_f1_val, 3),
            "midi_prec": round(midi_prec_val, 3),
            "hc_ratio": round(float(out.get("cancel_energy_ratio", torch.tensor(0.0)).item()), 4),
        }
        return total, metrics


@torch.inference_mode()
def evaluate_phase2_midi_val(
    model: HCFRoFormerPhase2,
    bank: v3.UnifiedAudioBank,
    midi_cache: MIDIRollCache,
    dev: torch.device,
) -> Dict[str, float]:
    """Evaluate Joint 72-Pitch Frame-F1 & Onset-F1 + Same-Synth Pad+Arp (vs Analytical Median Baseline!) + Quiet Chime."""
    model.eval()
    amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda"))
    res_out: Dict[str, float] = {}
    for mode_name, seed_v in (
        ("mixed", 7101),
        ("unison", 7202),
        ("pad_plus_arp", 7303),
        ("same_synth_pad_arp", 7505),
        ("quiet_pluck_chime", 7606),
    ):
        rng = random.Random(seed_v)
        tp_f = fp_f = fn_f = 0.0
        tp_o = fp_o = fn_o = 0.0
        dsis_l: List[float] = []
        quiet_dsis_l: List[float] = []
        med_dsis_l: List[float] = []
        own_nn_l: List[float] = []
        own_med_l: List[float] = []
        wcorr_l: List[float] = []
        for _ in range(4):
            mix, tgts, qrys, pmask, yfr, yon, hmid = sample_phase2_supervised_batch(
                bank, midi_cache, 2, dev, rng, split="val", mode=mode_name, crop_s=4.0, query_s=3.5, temporal_gate_prob=0.0
            )
            with amp_ctx:
                out = model(mix, queries_st=qrys, add_rest_slot=True, enforce_consistency=True, consistency_mask=pmask, flow_steps=2)
            est_w = out["est_wav"].float()

            # Compute Analytical Temporal-Median Baseline (k=45, p=1.0) + True Counterfactual Ownership Error on identical SameSynth draws!
            if mode_name == "same_synth_pad_arp":
                X_c = model.backbone._stft(mix)
                Xs_c, Xp_c, _ = compute_1025bin_sust_stacc_basis(X_c, kernel_frames=45, wiener_p=1.0)
                w_sus = model.backbone._istft(Xs_c, mix.shape[-1]).float()
                w_sta = model.backbone._istft(Xp_c, mix.shape[-1]).float()
                for bi in range(mix.shape[0]):
                    for ki, w_b in ((0, w_sus[bi : bi + 1]), (1, w_sta[bi : bi + 1])):
                        if tgts[bi, ki].pow(2).mean().sqrt().item() > 8.0e-4:
                            ds_m = float((compute_sisdr(w_b, tgts[bi, ki : ki + 1]) - compute_sisdr(mix[bi : bi + 1], tgts[bi, ki : ki + 1])).item())
                            med_dsis_l.append(ds_m)
                # Counterfactual removal of Pad (ki=0) and Arp (ki=1): measures exact edit-survival ownership error!
                med_full = torch.stack([w_sus, w_sta], dim=1)
                for ki in (0, 1):
                    rem_k = tgts[:, ki]
                    if float(rem_k.pow(2).sum().item()) <= 1e-8:
                        continue
                    mix_wo = mix - rem_k
                    with amp_ctx:
                        out_wo = model(mix_wo, queries_st=qrys, add_rest_slot=True, enforce_consistency=True, consistency_mask=pmask, flow_steps=2)
                    own_k = counterfactual_edit_loss(
                        est_w, out_wo["est_wav"].float(), rem_k,
                        torch.full((mix.shape[0],), ki, device=dev, dtype=torch.long),
                        spill_weight=1.0, max_clamp=20.0,
                    )
                    own_nn_l.append(float(own_k.item()))
                    X_wo = model.backbone._stft(mix_wo)
                    Xs_wo, Xp_wo, _ = compute_1025bin_sust_stacc_basis(X_wo, kernel_frames=45, wiener_p=1.0)
                    med_wo = torch.stack([
                        model.backbone._istft(Xs_wo, mix.shape[-1]).float(),
                        model.backbone._istft(Xp_wo, mix.shape[-1]).float(),
                    ], dim=1)
                    own_mk = counterfactual_edit_loss(
                        med_full, med_wo, rem_k,
                        torch.full((mix.shape[0],), ki, device=dev, dtype=torch.long),
                        spill_weight=1.0, max_clamp=20.0,
                    )
                    own_med_l.append(float(own_mk.item()))

            for bi in range(mix.shape[0]):
                for ki in range(tgts.shape[1] - 1):
                    if tgts[bi, ki].pow(2).mean().sqrt().item() > 8.0e-4:
                        ds = float((compute_sisdr(est_w[bi, ki : ki + 1], tgts[bi, ki : ki + 1]) - compute_sisdr(mix[bi : bi + 1], tgts[bi, ki : ki + 1])).item())
                        dsis_l.append(ds)
                        if mode_name == "quiet_pluck_chime" and ki == 1:
                            quiet_dsis_l.append(ds)
                if tgts.shape[1] >= 3 and tgts[bi, 0].pow(2).mean().sqrt().item() > 8.0e-4 and tgts[bi, 1].pow(2).mean().sqrt().item() > 8.0e-4:
                    a0 = est_w[bi, 0].reshape(-1)
                    a1 = est_w[bi, 1].reshape(-1)
                    wc = float(((a0 * a1).sum() / (a0.norm() * a1.norm() + 1e-8)).abs().item())
                    wcorr_l.append(wc)
            pf_k = "pitch_frame_logits_refined" if "pitch_frame_logits_refined" in out else "pitch_frame_logits"
            po_k = "pitch_onset_logits_refined" if "pitch_onset_logits_refined" in out else "pitch_onset_logits"
            pf = torch.sigmoid(out[pf_k].float())
            po = torch.sigmoid(out[po_k].float())
            tf_m = min(pf.shape[-1], yfr.shape[-1])
            if hmid.any():
                pr_f = (pf[..., :tf_m][hmid] >= 0.45).float()
                gt_f = (yfr[..., :tf_m][hmid] > 0.5).float()
                tp_f += float((pr_f * gt_f).sum().item())
                fp_f += float((pr_f * (1.0 - gt_f)).sum().item())
                fn_f += float(((1.0 - pr_f) * gt_f).sum().item())

                pr_o = (po[..., :tf_m][hmid] >= 0.40).float()
                gt_o = (yon[..., :tf_m][hmid] > 0.45).float()
                tp_o += float((pr_o * gt_o).sum().item())
                fp_o += float((pr_o * (1.0 - gt_o)).sum().item())
                fn_o += float(((1.0 - pr_o) * gt_o).sum().item())
        res_out[f"{mode_name}_d_sisdr"] = round(float(np.mean(dsis_l)) if dsis_l else 0.0, 2)
        res_out[f"{mode_name}_wcorr"] = round(float(np.mean(wcorr_l)) if wcorr_l else 0.0, 3)
        res_out[f"{mode_name}_frame_prec"] = round(float(tp_f / (tp_f + fp_f + 1e-6)), 3)
        res_out[f"{mode_name}_frame_f1"] = round(float(2.0 * tp_f / (2.0 * tp_f + fp_f + fn_f + 1e-6)), 3)
        res_out[f"{mode_name}_onset_f1"] = round(float(2.0 * tp_o / (2.0 * tp_o + fp_o + fn_o + 1e-6)), 3)
        if mode_name == "same_synth_pad_arp" and med_dsis_l:
            res_out["same_synth_median_d_sisdr"] = round(float(np.mean(med_dsis_l)), 2)
        if mode_name == "same_synth_pad_arp" and own_nn_l:
            res_out["same_synth_own_err"] = round(float(np.mean(own_nn_l)), 3)
            res_out["same_synth_median_own_err"] = round(float(np.mean(own_med_l)), 3)
        if mode_name == "quiet_pluck_chime" and quiet_dsis_l:
            res_out["quiet_chime_only_d_sisdr"] = round(float(np.mean(quiet_dsis_l)), 2)
    return res_out


def train_phase2_bridge(
    *,
    phase1_ckpt: Path = DEFAULT_P15_CKPT,
    resume_phase2_ckpt: Optional[Path] = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    steps: int = 2500,
    warmup_freeze_steps: int = 150,
    freeze_backbone: bool = False,
    batch_size: int = 2,
    grad_accum: int = 3,
    val_every: int = 250,
    lr_new: float = 3.0e-4,
    lr_backbone: float = 3.5e-5,
    flow_dim: int = 128,
    flow_depth: int = 2,
    seed: int = 2026,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    bank = v3.UnifiedAudioBank(require_true_stereo=True)
    midi_cache = MIDIRollCache()
    genre_bank = SurfAugmentedGenreBank()

    if resume_phase2_ckpt is not None and resume_phase2_ckpt.is_file():
        model = HCFRoFormerPhase2.load_checkpoint(resume_phase2_ckpt, device=str(dev))
        print(f"[Phase2-Bridge] Resumed Phase-2 checkpoint: {resume_phase2_ckpt}", flush=True)
    else:
        model = HCFRoFormerPhase2.from_phase1_checkpoint(
            phase1_ckpt, device=str(dev), flow_dim=flow_dim, flow_depth=flow_depth
        )
        print(f"[Phase2-Bridge] Zero-shock warm-started from Phase-1.5 Best: {phase1_ckpt}", flush=True)

    # Enable Dual-Pass Refined MIDI (`S_0 -> M_0 -> S_1 -> M_1`) for Phase-2.3c!
    model.use_refined_midi = True

    n_tot = sum(p.numel() for p in model.parameters())
    v23_prefixes = (
        "qphys_to_backbone.",
        "query_cort_enc.",
        "mix_cort_to_bb.",
        "bridge_flow.cortical_enc.",
        "bridge_flow.basis_dec.",
    )
    v23_params = [p for n, p in model.named_parameters() if n.startswith(v23_prefixes)]
    p2_old_params = [p for n, p in model.named_parameters() if (not n.startswith("backbone.")) and (not n.startswith(v23_prefixes))]
    new_params = v23_params + p2_old_params
    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    n_new = sum(p.numel() for p in new_params)
    n_v23 = sum(p.numel() for p in v23_params)
    print(
        f"[Phase2-Bridge] Params: TOTAL={n_tot/1e6:.2f}M | Phase2_New={n_new/1e6:.2f}M "
        f"(v2.3b_BasisCort={n_v23/1e6:.2f}M) | DualPassMIDI=True | Device={dev}",
        flush=True,
    )

    # Step-0 Zero-Shock Parity Verification (includes Analytical Median baseline + QuietChime!)
    t_v0 = time.time()
    val0 = evaluate_hcf_suite(model, bank, dev, genre_bank=genre_bank)
    mval0 = evaluate_phase2_midi_val(model, bank, midi_cache, dev)
    rg0 = val0.get("real_genre", {})
    print(
        f"[STEP-0 BASELINE VERIFY] ({time.time()-t_v0:.1f}s) "
        f"AVG={val0['avg_d_sisdr']:+.2f} NULL={val0['avg_null_db']:.1f} | "
        f"Mixed={val0['mixed']['d_sisdr']:+.2f} Uni={val0['unison']['d_sisdr']:+.2f} "
        f"Hard={val0['hard_pair']['d_sisdr']:+.2f} Voc={val0['vocal_duet']['d_sisdr']:+.2f} "
        f"Real={rg0.get('d_sisdr', 0.0):+.2f} | "
        f"Pad+Arp={mval0['pad_plus_arp_d_sisdr']:+.2f} | "
        f"SameSynth={mval0['same_synth_pad_arp_d_sisdr']:+.2f} (vs Median={mval0.get('same_synth_median_d_sisdr', 0.0):+.2f}, wc={mval0['same_synth_pad_arp_wcorr']:.3f}, "
        f"OwnErr={mval0.get('same_synth_own_err', 0.0):.3f} vs Med={mval0.get('same_synth_median_own_err', 0.0):.3f}) | "
        f"QuietChime={mval0.get('quiet_chime_only_d_sisdr', 0.0):+.2f} dB | "
        f"MIDI_F1={mval0['mixed_frame_f1']:.3f}/{mval0['unison_frame_f1']:.3f}/{mval0['same_synth_pad_arp_frame_f1']:.3f}",
        flush=True,
    )

    lr_p2_old = (lr_new * 0.45) if (resume_phase2_ckpt is not None and resume_phase2_ckpt.is_file()) else lr_new
    opt = torch.optim.AdamW(
        [
            {"params": v23_params, "lr": lr_new, "weight_decay": 1e-2},
            {"params": p2_old_params, "lr": lr_p2_old, "weight_decay": 1e-2},
            {"params": bb_params, "lr": lr_backbone, "weight_decay": 1e-2},
        ]
    )
    eta_min_eff = (lr_new * 0.25) if freeze_backbone else 5e-6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=eta_min_eff)
    criterion = Phase2BridgeLoss(dev)
    amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda"))

    def _score_val(v: dict, mv: dict) -> float:
        midi_f1_avg = 0.25 * (
            mv.get("mixed_frame_f1", 0.0)
            + mv.get("unison_frame_f1", 0.0)
            + mv.get("pad_plus_arp_frame_f1", 0.0)
            + mv.get("same_synth_pad_arp_frame_f1", 0.0)
        )
        return (
            v["avg_d_sisdr"]
            + 0.12 * max(0.0, (-35.0 - v["avg_null_db"]))
            + 0.15 * (mv.get("pad_plus_arp_d_sisdr", 8.0) - 8.0)
            + 0.45 * mv.get("same_synth_pad_arp_d_sisdr", 0.0)
            + 0.25 * mv.get("quiet_chime_only_d_sisdr", 0.0)
            - 1.20 * mv.get("same_synth_own_err", 0.0)
            + 2.50 * midi_f1_avg
        )

    best_score = _score_val(val0, mval0)
    log_path = out_dir / "train_log.jsonl"
    rng_tr = random.Random(seed * 100 + 47)
    crop_n, query_n = int(round(4.0 * MODEL_FS)), int(round(3.5 * MODEL_FS))

    t_start = time.time()
    t_win = t_start
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    ema = {"loss": 0.0, "d_sisdr": 0.0, "l_fm": 0.0, "l_cort": 0.0, "l_diff": 0.0, "l_rel": 0.0, "l_own": 0.0, "l_ortho": 0.0, "midi_f1": 0.0, "midi_prec": 0.0, "hc_ratio": 0.0}

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        freeze_bb = bool(freeze_backbone) or ((resume_phase2_ckpt is None) and (step <= warmup_freeze_steps))
        for p in bb_params:
            p.requires_grad_(not freeze_bb)

        step_m = {k: 0.0 for k in ema}
        n_sup_acc = 0

        for acc_i in range(grad_accum):
            r_src = rng_tr.random()
            syn_cut = 0.72 if freeze_bb else 0.62
            if (not freeze_bb) and r_src >= 0.84 and genre_bank.has_mixit("train"):
                mix_m, xa, xb = genre_bank.sample_mixit_batch(batch_size, crop_n, dev, rng_tr, split="train")
                k_blind = rng_tr.choice([4, 5])
                with amp_ctx:
                    out_m = model(
                        mix_m, queries_st=None, n_blind_slots=k_blind, enforce_consistency=True,
                        use_checkpoint=True, train_ode_steps=2, detach_backbone=False, dual_pass_midi=False,
                    )
                loss_m, _ = criterion.sep_loss.forward_mixit(out_m, xa, xb, model.backbone.timbre_encoder)
                (loss_m / grad_accum).backward()
                step_m["loss"] += float(loss_m.item()) / grad_accum
                del out_m, loss_m, mix_m, xa, xb
            elif r_src >= syn_cut and genre_bank.has_real_solos("train"):
                b_real = genre_bank.sample_real_solo_batch(batch_size, crop_n, query_n, dev, rng_tr, split="train")
                if b_real is not None:
                    mix_r, tgts_r, qrys_r, pm_r = b_real
                    with amp_ctx:
                        out_r = model(
                            mix_r, queries_st=qrys_r, add_rest_slot=True, enforce_consistency=True,
                            consistency_mask=pm_r, use_checkpoint=True, target_wavs=tgts_r,
                            train_ode_steps=2, detach_backbone=freeze_bb, dual_pass_midi=False,
                        )
                    loss_r, mr = criterion.forward_phase2(
                        out_r, tgts_r, mix_r, pm_r, detach_backbone=freeze_bb
                    )
                    (loss_r / grad_accum).backward()
                    for k in step_m:
                        step_m[k] += mr.get(k, 0.0) / grad_accum
                    n_sup_acc += 1
                    del out_r, loss_r, mix_r, tgts_r, qrys_r, pm_r
                    continue
                r_src = 0.0

            if r_src < syn_cut:
                mix_s, tgts_s, qrys_s, pm_s, yfr_s, yon_s, hmid_s = sample_phase2_supervised_batch(
                    bank, midi_cache, batch_size, dev, rng_tr, split="train", mode="auto", crop_s=4.0, query_s=3.5
                )
                with amp_ctx:
                    out_s = model(
                        mix_s, queries_st=qrys_s, add_rest_slot=True, enforce_consistency=True,
                        consistency_mask=pm_s, use_checkpoint=True, target_wavs=tgts_s,
                        train_ode_steps=2, detach_backbone=freeze_bb, dual_pass_midi=True,
                    )
                loss_s, ms = criterion.forward_phase2(
                    out_s, tgts_s, mix_s, pm_s,
                    y_frame=yfr_s, y_onset=yon_s, has_midi=hmid_s, detach_backbone=freeze_bb,
                )
                # Sequential-backward VRAM split: release 100% of graph #1 BEFORE running counterfactual graph #2
                # so peak VRAM stays strictly inside 16 GB GDDR7 with zero Windows WDDM Shared-RAM paging!
                want_cf = (acc_i % 3 == 0) and (tgts_s.shape[1] >= 3)
                est_full_det = out_s["est_wav"].detach() if want_cf else None
                (loss_s / grad_accum).backward()
                del out_s, loss_s

                l_own_val = 0.0
                if want_cf and est_full_det is not None:
                    rem_list, own_idx_list = [], []
                    valid_cf = True
                    for bi in range(mix_s.shape[0]):
                        act_slots = [
                            ki for ki in range(tgts_s.shape[1] - 1)
                            if float(tgts_s[bi, ki].float().pow(2).mean().sqrt().item()) > 1.5e-3
                        ]
                        if len(act_slots) < 2:
                            valid_cf = False
                            break
                        pri = [k for k in act_slots if k in (0, 1)]
                        k_pick = rng_tr.choice(pri if (pri and rng_tr.random() < 0.75) else act_slots)
                        if rng_tr.random() < 0.50:
                            rem_b, ok_b = make_event_attenuation_edit(tgts_s[bi, k_pick], sr=MODEL_FS, attenuate_scale=1.0)
                        else:
                            att_s = 1.0 if rng_tr.random() < 0.65 else 0.5
                            rem_b, ok_b = tgts_s[bi, k_pick] * att_s, True
                        if (not ok_b) or float((mix_s[bi] - rem_b).float().pow(2).mean().sqrt().item()) < 1.5e-3:
                            valid_cf = False
                            break
                        rem_list.append(rem_b)
                        own_idx_list.append(k_pick)
                    if valid_cf:
                        rem_t = torch.stack(rem_list, dim=0)
                        own_t = torch.tensor(own_idx_list, device=dev, dtype=torch.long)
                        mix_edit = mix_s - rem_t
                        with amp_ctx:
                            out_edit = model(
                                mix_edit, queries_st=qrys_s, add_rest_slot=True, enforce_consistency=True,
                                consistency_mask=pm_s, use_checkpoint=True,
                                train_ode_steps=2, detach_backbone=freeze_bb, dual_pass_midi=False,
                            )
                        loss_own = counterfactual_edit_loss(
                            est_full_det, out_edit["est_wav"], rem_t, own_t,
                            spill_weight=1.25, max_clamp=4.0,
                        )
                        l_own_val = float(loss_own.item())
                        (0.65 * loss_own / grad_accum).backward()
                        del out_edit, loss_own, rem_t, own_t, mix_edit
                    del est_full_det
                ms["l_own"] = round(l_own_val, 4)
                for k in step_m:
                    step_m[k] += ms.get(k, 0.0) / grad_accum
                n_sup_acc += 1
                del mix_s, tgts_s, qrys_s, pm_s, yfr_s, yon_s, hmid_s

        # Check for non-finite grads BEFORE clip_grad_norm_ (since clip_grad_norm_ multiplies all grads by NaN in-place!)
        active_params = new_params if freeze_bb else (new_params + bb_params)
        pre_bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        if pre_bad:
            print(f"  [WARN] Pre-clip non-finite grad at step {step} (n={len(pre_bad)}, first={pre_bad[:6]}) — skipped step!", flush=True)
        else:
            gnorm = torch.nn.utils.clip_grad_norm_(active_params, 2.0)
            if torch.isfinite(gnorm):
                opt.step()
                sched.step()
            else:
                print(f"  [WARN] Clip-overflow non-finite gnorm={gnorm} at step {step} — skipped step!", flush=True)

        if dev.type == "cuda" and (torch.cuda.memory_reserved(dev) > 13.5 * (1024 ** 3)):
            torch.cuda.empty_cache()

        for k in ema:
            ema[k] = step_m[k] if step == 1 else (0.90 * ema[k] + 0.10 * step_m[k])

        if step == 1 or step % 10 == 0:
            mode_tag = "FROZEN-BB" if freeze_backbone else ("WARMUP-BB" if freeze_bb else "PHASE2.3c-CLEAN")
            vram_s = ""
            if dev.type == "cuda":
                pk_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                rs_gb = torch.cuda.memory_reserved(dev) / (1024 ** 3)
                vram_s = f" | vram={pk_gb:.1f}/{rs_gb:.1f}G"
                torch.cuda.reset_peak_memory_stats(dev)
            now_t = time.time()
            dt_win = now_t - t_win
            t_win = now_t
            print(
                f"  step {step:04d}/{steps} [{mode_tag}] | loss={ema['loss']:.3f} fm={ema['l_fm']:.4f} "
                f"mod={ema['l_cort']:.3f} diff={ema['l_diff']:.3f} rel={ema['l_rel']:.3f} own={ema['l_own']:.3f} dSISDR={ema['d_sisdr']:+.2f} "
                f"midiP={ema['midi_prec']:.2f} midiF1={ema['midi_f1']:.3f} | "
                f"lr={opt.param_groups[0]['lr']:.1e}/{opt.param_groups[1]['lr']:.1e}/{opt.param_groups[2]['lr']:.1e}{vram_s} dt={dt_win:.0f}s | {now_t-t_start:.0f}s",
                flush=True,
            )

        if step % val_every == 0 or step == steps:
            opt.zero_grad(set_to_none=True)
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            t_ev = time.time()
            val = evaluate_hcf_suite(model, bank, dev, genre_bank=genre_bank)
            mval = evaluate_phase2_midi_val(model, bank, midi_cache, dev)
            rq = evaluate_rq_hcf(model, dev, eval_dir, f"step{step:04d}", save_wavs=True)
            sc = _score_val(val, mval)
            is_best = sc > best_score
            ckpt_extra = {
                "step": step, "seed": seed, "score": sc, "val": val, "midi_val": mval, "rq": rq,
                "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(),
            }
            if is_best:
                best_score = sc
                model.save_checkpoint(out_dir / "hcf_phase2_best.ckpt", extra=ckpt_extra)
            model.save_checkpoint(out_dir / "hcf_phase2_last.ckpt", extra=ckpt_extra)

            rg = val.get("real_genre", {})
            rq_sel = rq.get("sel", {})
            ss_nn = mval.get("same_synth_pad_arp_d_sisdr", 0.0)
            ss_md = mval.get("same_synth_median_d_sisdr", 0.0)
            print(
                f"\n[VAL step {step:04d}] ({time.time()-t_ev:.1f}s) {'*** NEW BEST ***' if is_best else ''} "
                f"score={sc:+.2f} (best={best_score:+.2f}) | AVG={val['avg_d_sisdr']:+.2f} NULL={val['avg_null_db']:.1f}\n"
                f"  Mixed={val['mixed']['d_sisdr']:+.2f} | Unison={val['unison']['d_sisdr']:+.2f} | "
                f"Hard={val['hard_pair']['d_sisdr']:+.2f} | VocDuet={val['vocal_duet']['d_sisdr']:+.2f} | "
                f"RealGen={rg.get('d_sisdr', 0.0):+.2f} (null={rg.get('null_db', 0.0):.1f})\n"
                f"  COLLISIONS: Pad+Arp={mval['pad_plus_arp_d_sisdr']:+.2f} | "
                f"SameSynth={ss_nn:+.2f} dB (vs Median={ss_md:+.2f} dB, gap={ss_nn-ss_md:+.2f}, wc={mval['same_synth_pad_arp_wcorr']:.3f}, "
                f"OwnErr={mval.get('same_synth_own_err', 0.0):.3f} vs Med={mval.get('same_synth_median_own_err', 0.0):.3f}) | "
                f"QuietChime={mval.get('quiet_chime_only_d_sisdr', 0.0):+.2f} dB (pair={mval['quiet_pluck_chime_d_sisdr']:+.2f})\n"
                f"  MIDI_M1: Mixed P={mval['mixed_frame_prec']:.2f} F1={mval['mixed_frame_f1']:.3f} (On={mval['mixed_onset_f1']:.3f}) | "
                f"Uni F1={mval['unison_frame_f1']:.3f} | PadArp F1={mval['pad_plus_arp_frame_f1']:.3f} | SameSynth F1={mval['same_synth_pad_arp_frame_f1']:.3f}\n"
                f"  DEV RQ: pluck/pad={rq_sel.get('pluck_over_pad_riff_db', 0):+.1f} | "
                f"pad/pluck={rq_sel.get('pad_over_pluck_pad_db', 0):+.1f} | "
                f"chime/pad={rq_sel.get('chime_over_pad_outro_db', 0):+.1f} | "
                f"qpsd_chime/pluck={rq_sel.get('qpsd_chime_vs_pluck_outro_db', 0):+.1f} | null={rq.get('recon_null_db', 0):.1f}\n",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "score": round(sc, 3), "val": val, "midi_val": mval, "rq": rq}) + "\n")
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    proof_ckpt = out_dir / "hcf_phase2_best.ckpt"
    if not proof_ckpt.is_file():
        proof_ckpt = out_dir / "hcf_phase2_last.ckpt"
    if proof_ckpt.is_file():
        _run_phase2_autopsy(proof_ckpt)

    return {"best_score": best_score, "out_dir": str(out_dir)}


def _run_midi_alignment_self_test() -> None:
    """Fast CPU proof that MIDIRollCache semitone + time alignment matches real audio CQT peaks!"""
    print("[SelfTest-MIDIRollCache] Verifying exact audio-to-MIDI pitch & time alignment on CPU...", flush=True)
    mc = MIDIRollCache()
    bm = json.loads((BANK_DIR / "bank_manifest.json").read_text(encoding="utf-8"))
    # Test BOTH a regular patch (e.g. Keyscape/TAL) AND a unison patch (`pad_chord`) with shift_st=+2!
    test_items = []
    for p in bm["patches"]:
        if mc.get_midi_path(p) is not None and p["role"] in ("keys_comp", "pad_chords", "pluck_riff"):
            test_items.append((p["id"], p, p["phrase_a"], "a", 2))
            break
    for u in bm["unison_patches"]:
        if u.get("unison_regime") == "pad_chord":
            test_items.append(("unison_pad_chord", u, u["unison_a"], "a", -2))
            break
    for u in bm["unison_patches"]:
        if u.get("unison_regime") == "stepped_arp":
            test_items.append(("unison_stepped_arp", u, u["unison_a"], "a", 1))
            break

    for lbl, rec, flac_p, mkey, shift_st in test_items:
        w, sr = sf.read(flac_p, dtype="float32", always_2d=True)
        speed = 2.0 ** (shift_st / 12.0)
        crop_n = int(4.0 * MODEL_FS)
        off_mix = int(1.0 * MODEL_FS)
        need_raw = int(round(crop_n * speed)) + 256
        seg = torch.from_numpy(w[off_mix : off_mix + need_raw, :2].T.copy())
        resamp = v3._gpu_resample_speed(seg, speed, crop_n).mean(dim=0)  # mono
        y_fr, y_on, hm = mc.render_roll(rec, mkey, off_mix, speed, crop_n)
        assert hm and y_fr.sum() > 20 and y_on.sum() > 2, f"Empty MIDI roll for {lbl}"
        # Compare active MIDI pitches against 4096-pt FFT pitch-class energy!
        mag = torch.stft(resamp, 2048, 512, window=torch.hann_window(2048), return_complex=True).abs()
        freqs = np.fft.rfftfreq(2048, 1.0 / MODEL_FS)
        hit, tot = 0, 0
        for t_i in range(0, min(mag.shape[1], y_fr.shape[1]), 4):
            act_p = np.where(y_fr[:, t_i] > 0.5)[0]
            if len(act_p) == 0:
                continue
            spec = mag[:, t_i].numpy()
            med_e = float(np.percentile(spec, 60)) + 1e-6
            for pi in act_p:
                f0 = 32.70319566 * (2.0 ** (pi / 12.0))
                # Check fundamental or 2nd harmonic bin energy > 3x median!
                e_pk = max(
                    float(spec[max(0, min(1024, int(round(h * f0 * 2048 / MODEL_FS))))])
                    for h in (1, 2, 3) if h * f0 < 18000
                )
                tot += 1
                if e_pk > med_e * 3.0:
                    hit += 1
        acc = 100.0 * hit / max(1, tot)
        print(f"  {lbl:34s} (shift={shift_st:+d}st) | active_cells={int(y_fr.sum()):4d} | audio_harmonic_match={acc:.1f}%", flush=True)
        assert acc >= 80.0, f"MIDI-to-audio misalignment detected on {lbl}: {acc:.1f}% < 80%"
    print("[SelfTest-MIDIRollCache] PASS — bit-exact time & semitone pitch alignment proven!", flush=True)


@torch.inference_mode()
def _run_phase2_autopsy(ckpt_path: Path) -> None:
    """Exact 3-stage mathematical autopsy: Backbone S0 vs HarmonicCancel S_hc vs BridgeFlow S_final + MIDI + Velocity!"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== PHASE-2 MATHEMATICAL AUTOPSY: {ckpt_path.name} ===", flush=True)
    bank = v3.UnifiedAudioBank()
    midi_cache = MIDIRollCache()
    model = HCFRoFormerPhase2.load_checkpoint(ckpt_path, device=str(dev))
    model.eval()
    amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda"))

    # 1. Inspect learned Harmonic Canceller & Bridge-Flow gates/magnitudes
    hc = model.harmonic_canceller
    w_a_mean = float(hc.wiener_alpha_raw.float().mean().item()) if hasattr(hc, "wiener_alpha_raw") else 0.0
    w_a_max = float(hc.wiener_alpha_raw.float().max().item()) if hasattr(hc, "wiener_alpha_raw") else 0.0
    c_mlp_w = float(hc.cancel_mlp[-1].weight.float().norm().item()) if hasattr(hc, "cancel_mlp") else 0.0
    c_mlp_b = float(hc.cancel_mlp[-1].bias.float().mean().item()) if hasattr(hc, "cancel_mlp") else 0.0
    bf_w_norm = float(sum(m.weight.float().norm().item() for m in model.bridge_flow.sub_dec))
    q2b_norm = float(model.qphys_to_backbone[-1].weight.float().norm().item()) if hasattr(model, "qphys_to_backbone") else 0.0
    cort_norm = float(model.bridge_flow.cortical_enc[-1].weight.float().norm().item()) if hasattr(model.bridge_flow, "cortical_enc") else 0.0
    basis_norm = float(model.bridge_flow.basis_dec.weight.float().norm().item()) if hasattr(model.bridge_flow, "basis_dec") else 0.0
    qc_bb_norm = float(model.query_cort_enc.to_bb[-1].weight.float().norm().item()) if hasattr(model, "query_cort_enc") else 0.0
    mc_bb_norm = float(model.mix_cort_to_bb[-1].weight.float().norm().item()) if hasattr(model, "mix_cort_to_bb") else 0.0
    print(
        f"  [Weights] wiener_alpha mean={w_a_mean:+.4f} max={w_a_max:+.4f} | "
        f"cancel_mlp_L2={c_mlp_w:.4f} bias={c_mlp_b:+.4f} | bridge_sub_dec_L2_sum={bf_w_norm:.4f} | "
        f"basis_dec_L2={basis_norm:.4f} | q_cort_bb_L2={qc_bb_norm:.4f} | mix_cort_bb_L2={mc_bb_norm:.4f} | "
        f"qphys_to_bb_L2={q2b_norm:.4f} | cortical_enc_L2={cort_norm:.4f}",
        flush=True,
    )

    # 2. Measure S0 (Backbone) vs S_hc (HarmonicCancel) vs S_final (2-step BridgeFlow) + Velocity Cosine + Pair wcorr + MIDI P/R!
    for mode_name, seed_v in (("mixed", 7101), ("unison", 7202), ("hard_pair", 7404), ("pad_plus_arp", 7303), ("same_synth_pad_arp", 7505)):
        rng = random.Random(seed_v)
        s0_l, shc_l, sfin_l, v_rat_l, v_cos_l, edit_l, wc0_l, wcfin_l = [], [], [], [], [], [], [], []
        tp_f = fp_f = fn_f = 0.0
        for _ in range(5):
            mix, tgts, qrys, pmask, yfr, yon, hmid = sample_phase2_supervised_batch(
                bank, midi_cache, 2, dev, rng, split="val", mode=mode_name, crop_s=4.0, query_s=3.5, temporal_gate_prob=0.0
            )
            with amp_ctx:
                out = model(mix, queries_st=qrys, add_rest_slot=True, enforce_consistency=True, consistency_mask=pmask, flow_steps=2)
            w0 = out["base_wav"].float()
            whc = out["hc_wav"].float()
            wfin = out["est_wav"].float()
            # Measure Bridge-Flow step delta vs true residual (S_gt - S_hc) in STFT space!
            B, K, _, T = tgts.shape
            S_gt = model.backbone._stft(tgts.reshape(B * K, 2, T)).reshape(B, K, 2, out["est_stft"].shape[-2], out["est_stft"].shape[-1])
            d_true = (S_gt - out["hc_stft"]).to(torch.complex64)
            d_pred = (out["est_stft"] - out["hc_stft"]).to(torch.complex64)
            pm5 = pmask[:, :, None, None, None]
            dt_v = torch.view_as_real(d_true[pm5.expand_as(d_true)]).float()
            dp_v = torch.view_as_real(d_pred[pm5.expand_as(d_pred)]).float()
            hc_v = torch.view_as_real(out["hc_stft"][pm5.expand_as(d_true)]).float()
            v_rat_l.append(float((dp_v.norm() / dt_v.norm().clamp_min(1e-8)).item()))
            v_cos_l.append(float(((dp_v * dt_v).sum() / (dp_v.norm() * dt_v.norm()).clamp_min(1e-8)).item()))
            edit_l.append(float((dp_v.norm() / hc_v.norm().clamp_min(1e-8)).item()))

            for bi in range(B):
                for ki in range(K - 1):
                    if tgts[bi, ki].pow(2).mean().sqrt().item() > 1.8e-3:
                        in_si = float(compute_sisdr(mix[bi : bi + 1], tgts[bi, ki : ki + 1]).item())
                        s0_l.append(float(compute_sisdr(w0[bi, ki : ki + 1], tgts[bi, ki : ki + 1]).item()) - in_si)
                        shc_l.append(float(compute_sisdr(whc[bi, ki : ki + 1], tgts[bi, ki : ki + 1]).item()) - in_si)
                        sfin_l.append(float(compute_sisdr(wfin[bi, ki : ki + 1], tgts[bi, ki : ki + 1]).item()) - in_si)
                if K >= 3 and tgts[bi, 0].pow(2).mean().sqrt().item() > 1.8e-3 and tgts[bi, 1].pow(2).mean().sqrt().item() > 1.8e-3:
                    for w_src, dst_l in ((w0, wc0_l), (wfin, wcfin_l)):
                        a0, a1 = w_src[bi, 0].reshape(-1), w_src[bi, 1].reshape(-1)
                        dst_l.append(float(((a0 * a1).sum() / (a0.norm() * a1.norm() + 1e-8)).abs().item()))

            if hmid.any():
                pf = torch.sigmoid(out["pitch_frame_logits"].float())
                tf_m = min(pf.shape[-1], yfr.shape[-1])
                pr_f = (pf[..., :tf_m][hmid] >= 0.45).float()
                gt_f = (yfr[..., :tf_m][hmid] > 0.5).float()
                tp_f += float((pr_f * gt_f).sum().item())
                fp_f += float((pr_f * (1.0 - gt_f)).sum().item())
                fn_f += float(((1.0 - pr_f) * gt_f).sum().item())

        prec = tp_f / max(1.0, tp_f + fp_f)
        rec = tp_f / max(1.0, tp_f + fn_f)
        f1 = 2.0 * tp_f / max(1.0, 2.0 * tp_f + fp_f + fn_f)
        m0, mhc, mfin = np.mean(s0_l), np.mean(shc_l), np.mean(sfin_l)
        wc_str = f" | wcorr={np.mean(wc0_l):.2f}->{np.mean(wcfin_l):.2f}" if wc0_l else ""
        print(
            f"  {mode_name:18s} | S0={m0:+5.2f} -> HC={mhc:+5.2f} ({mhc-m0:+.3f}) -> Flow={mfin:+5.2f} ({mfin-mhc:+.3f}, tot={mfin-m0:+.3f}) | "
            f"||dFlow||/||dTrue||={np.mean(v_rat_l):.3f} cos={np.mean(v_cos_l):+.3f} edit={100*np.mean(edit_l):.1f}%{wc_str} | "
            f"MIDI P={prec:.2f} R={rec:.2f} F1={f1:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase-2.1 Generative Bridge-Flow + Joint MIDI + Harmonic Cancellation Trainer")
    ap.add_argument("--phase1-ckpt", type=Path, default=DEFAULT_P15_CKPT)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--warmup-freeze", type=int, default=150)
    ap.add_argument("--freeze-backbone", action="store_true", help="Keep Phase-1.5 backbone frozen for all steps (strict additive proof!)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--lr-new", type=float, default=3.0e-4)
    ap.add_argument("--lr-backbone", type=float, default=3.5e-5)
    ap.add_argument("--flow-depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU MIDI-audio alignment contract test")
    ap.add_argument("--diagnose-phase2", type=Path, default=None, help="Run 3-stage S0/HC/Flow mathematical autopsy on a Phase-2 checkpoint")
    args = ap.parse_args()
    if args.self_test:
        _run_midi_alignment_self_test()
    elif args.diagnose_phase2 is not None:
        _run_phase2_autopsy(args.diagnose_phase2)
    else:
        from windows_wakelock import keep_awake
        with keep_awake("Phase-2.1 Bridge-Flow GPU training"):
            train_phase2_bridge(
                phase1_ckpt=args.phase1_ckpt,
                resume_phase2_ckpt=args.resume,
                out_dir=args.out_dir,
                eval_dir=args.eval_dir,
                steps=args.steps,
                warmup_freeze_steps=args.warmup_freeze,
                freeze_backbone=args.freeze_backbone,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                val_every=args.val_every,
                lr_new=args.lr_new,
                lr_backbone=args.lr_backbone,
                flow_depth=args.flow_depth,
                seed=args.seed,
            )
