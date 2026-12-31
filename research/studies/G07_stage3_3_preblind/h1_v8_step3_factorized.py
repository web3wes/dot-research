#!/usr/bin/env python3
"""Zero-Retrain Output-Routed Factorized Inference Wrapper (`H1_V8_STEP3_FACTORIZED`, `D-E130-2`).

Executes ONE shared `100%`-frozen `Stage 3.2A` core (`h1_v8b_adj_best.pt`, `88ed40ae...`)
and routes Step 3 outputs cleanly across two byte-frozen Step 3 head checkpoints with
ZERO weight splicing, ZERO cross-checkpoint latent mixing, ZERO retraining, and ZERO
tuned thresholds:

- Core Transcription (`onset/offset/frame/track_emb`, `92` keys):
    Frozen `Stage 3.2A` `h1_v8b_adj_best.pt` (`88ed40ae...`)
- Head 1 (`e_timbre_dry_64`) + `vel_id_head` (`const_vel96`-safe `100%` precision):
    Frozen `Stage 3.2B v1.0` `h1_v8_step3_full_best.pt` (`8e5db1fb...`)
- Head 2 (`e_fx_insert_16` + `insert_fam_logits`, `insert_drive_norm`, `insert_mod_pred`):
    Frozen `Stage 3.2B-adj` `h1_v8_step3_adj_best.pt` (`f3aa7ac1...`)
- Head 3 (`e_fx_bus_16` + `bus_fam_logits`, `bus_rt60_norm`, `bus_comp_logit`, `bus_wet_logit`):
    Frozen `Stage 3.2B-adj` `h1_v8_step3_adj_best.pt` (`f3aa7ac1...`)
- Head 4 (`vel_rel_preds`, `vel_abs_preds`, `vel_clip_dyn_logits`, `vel_flat_prior_logits_adj`):
    Frozen `Stage 3.2B-adj` `h1_v8_step3_adj_best.pt` (`f3aa7ac1...`), running strictly on
    `adj`'s own internal `e_t.detach()` & `e_bus.detach()` (NEVER `v1.0`'s `e_t`!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES_DIR = _THIS_DIR.parent
_S31_DIR = _STUDIES_DIR / "G07_stage3_1_infra"
_S32A_DIR = _STUDIES_DIR / "G07_H1_v8_core"
_S32B_V10_DIR = _STUDIES_DIR / "G07_H1_v8_step3_heads"
_S32B_ADJ_DIR = _STUDIES_DIR / "G07_H1_v8_step3_adj"
_V74_DIR = _STUDIES_DIR / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES_DIR / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES_DIR / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES_DIR / "G06_H1_v5_offline_leap"

for _d in (_THIS_DIR, _S31_DIR, _S32A_DIR, _S32B_V10_DIR, _S32B_ADJ_DIR, _V74_DIR, _V7_DIR, _V6_DIR, _V5_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import torch
import torch.nn as nn

from h1_v8_model import MIDI_HI_V8, MIDI_LO_V8, N_KEYS_V8, SR_DEFAULT, StereoHarmNetV8Core
from h1_v8_step3_heads import (
    BUS_FX_CLASSES,
    INSERT_FX_CLASSES,
    StereoHarmNetV8Step3,
)
from h1_v8_step3_adj_heads import StereoHarmNetV8Step3Adj

# Exact byte-frozen cryptographic anchor pins (Entry 125 / 128 / 129 / 130)
FROZEN_CORE_CKPT_PATH = _S32A_DIR / "h1_v8b_adj_best.pt"
FROZEN_CORE_CKPT_SHA256 = "88ed40aee04b65706ef34787e5089c0af06f046407d8a852c95b8fcfbfcebdad"

FROZEN_V10_CKPT_PATH = _S32B_V10_DIR / "h1_v8_step3_full_best.pt"
FROZEN_V10_CKPT_SHA256 = "8e5db1fbb7eed4d04390d27dd83a50841fc11d718d8c77a5dfa30a6d78387e51"

FROZEN_ADJ_CKPT_PATH = _S32B_ADJ_DIR / "h1_v8_step3_adj_best.pt"
FROZEN_ADJ_CKPT_SHA256 = "f3aa7ac1348dcc7d0aa2de16e8b1f6ccc7e1f1c16b0a8e1e3d686ee338ce3ac7"

FROZEN_B4_PINS: Dict[str, Tuple[Path, str]] = {
    "h1_v7_model.py": (
        _V7_DIR / "h1_v7_model.py",
        "41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41",
    ),
    "h1_v74_decoder.py": (
        _V74_DIR / "h1_v74_decoder.py",
        "a7dfc73d0fbdfa6356b0c090c105f37d99f2ece0a6c6d7fba142220bfd4c2cfa",
    ),
    "h1_v74_d256_best.pt": (
        _V74_DIR / "h1_v74_d256_best.pt",
        "eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141",
    ),
}

HEAD_ROUTING_MAP: Dict[str, str] = {
    "core_transcription": "frozen_stage3_2a_core::h1_v8b_adj_best.pt",
    "e_timbre_dry": "frozen_stage3_2b_v10::h1_v8_step3_full_best.pt",
    "vel_id_logits": "frozen_stage3_2b_v10::h1_v8_step3_full_best.pt",
    "vel_flat_prior_logits": "frozen_stage3_2b_v10::neg_vel_id_logits",
    "e_fx_insert": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "insert_fam_logits": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "insert_drive_norm": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "insert_mod_pred": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "e_fx_bus": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "bus_fam_logits": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "bus_rt60_norm": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "bus_comp_logit": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "bus_wet_logit": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "vel_rel_preds": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "vel_abs_preds": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "vel_clip_dyn_logits": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
    "vel_flat_prior_logits_adj": "frozen_stage3_2b_adj::h1_v8_step3_adj_best.pt",
}


def sha256_file_exact(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_all_frozen_pins() -> Dict[str, Any]:
    """Verify byte-frozen SHA-256 digests of Core, Step 3 v1.0, Step 3 adj, and B4."""
    checks: Dict[str, Any] = {}
    pin_table = {
        "core_h1_v8b_adj_best.pt": (FROZEN_CORE_CKPT_PATH, FROZEN_CORE_CKPT_SHA256),
        "step3_v10_full_best.pt": (FROZEN_V10_CKPT_PATH, FROZEN_V10_CKPT_SHA256),
        "step3_adj_best.pt": (FROZEN_ADJ_CKPT_PATH, FROZEN_ADJ_CKPT_SHA256),
    }
    for k, (p, exp) in FROZEN_B4_PINS.items():
        pin_table[f"b4_{k}"] = (p, exp)
    for name, (p, exp) in pin_table.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen anchor {name}: {p}")
        actual = sha256_file_exact(p)
        if actual != exp:
            raise AssertionError(f"Frozen anchor SHA mismatch for {name}: expected {exp}, got {actual}")
        checks[name] = {"bytes": int(p.stat().st_size), "sha256": actual, "ok": True}
    return checks


class H1V8Step3Factorized(nn.Module):
    """Output-routed factorized inference over ONE shared frozen `h1_v8b_adj_best.pt` backbone."""

    def __init__(
        self,
        core_ckpt_path: Path = FROZEN_CORE_CKPT_PATH,
        v10_ckpt_path: Path = FROZEN_V10_CKPT_PATH,
        adj_ckpt_path: Path = FROZEN_ADJ_CKPT_PATH,
        verify_sha: bool = True,
    ) -> None:
        super().__init__()
        self.core_ckpt_path = Path(core_ckpt_path)
        self.v10_ckpt_path = Path(v10_ckpt_path)
        self.adj_ckpt_path = Path(adj_ckpt_path)

        self.core_sha256 = sha256_file_exact(self.core_ckpt_path)
        self.v10_sha256 = sha256_file_exact(self.v10_ckpt_path)
        self.adj_sha256 = sha256_file_exact(self.adj_ckpt_path)
        if verify_sha:
            assert self.core_sha256 == FROZEN_CORE_CKPT_SHA256, f"Core SHA mismatch: {self.core_sha256}"
            assert self.v10_sha256 == FROZEN_V10_CKPT_SHA256, f"v1.0 SHA mismatch: {self.v10_sha256}"
            assert self.adj_sha256 == FROZEN_ADJ_CKPT_SHA256, f"adj SHA mismatch: {self.adj_sha256}"

        ckpt_v10 = torch.load(str(self.v10_ckpt_path), map_location="cpu", weights_only=False)
        ckpt_adj = torch.load(str(self.adj_ckpt_path), map_location="cpu", weights_only=False)

        use_hf_v10 = bool(ckpt_v10.get("use_hf_branch", True))
        use_hf_adj = bool(ckpt_adj.get("use_hf_branch", True))
        assert use_hf_v10 and use_hf_adj, "Both frozen Step 3 checkpoints must have use_hf_branch=True"

        self.v10_model = StereoHarmNetV8Step3(self.core_ckpt_path, use_hf_branch=True)
        miss_v10, unexp_v10 = self.v10_model.load_state_dict(ckpt_v10["step3_state"], strict=False)
        s3_miss_v10 = [k for k in miss_v10 if not k.startswith("core.")]
        assert not s3_miss_v10 and not unexp_v10, f"v1.0 load mismatch: miss={s3_miss_v10}, unexp={unexp_v10}"

        self.adj_model = StereoHarmNetV8Step3Adj(self.core_ckpt_path, use_hf_branch=True)
        miss_adj, unexp_adj = self.adj_model.load_state_dict(ckpt_adj["step3_state"], strict=False)
        s3_miss_adj = [k for k in miss_adj if not k.startswith("core.")]
        assert not s3_miss_adj and not unexp_adj, f"adj load mismatch: miss={s3_miss_adj}, unexp={unexp_adj}"

        # Share ONE single frozen core + HF frontend instance in memory (zero core duplication!)
        self.core: StereoHarmNetV8Core = self.v10_model.core
        self.adj_model.core = self.core
        self.adj_model.hf_frontend = self.v10_model.hf_frontend
        self.adj_model.cal_med = self.v10_model.cal_med
        self.adj_model.cal_long = self.v10_model.cal_long

        # Strictly freeze every parameter (`0` trainable parameters!)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "H1V8Step3Factorized":
        # Permanently eval-only zero-retrain inference router
        super().train(False)
        self.core.eval()
        self.v10_model.eval()
        self.adj_model.eval()
        return self

    def count_params(self) -> Dict[str, int]:
        core_n = sum(p.numel() for p in self.core.parameters())
        v10_s3 = sum(p.numel() for n, p in self.v10_model.named_parameters() if not n.startswith("core."))
        adj_s3 = sum(p.numel() for n, p in self.adj_model.named_parameters() if not n.startswith("core."))
        tr_n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "shared_frozen_core_params": int(core_n),
            "v10_step3_head_params": int(v10_s3),
            "adj_step3_head_params": int(adj_s3),
            "total_unique_params": int(core_n + v10_s3 + adj_s3),
            "trainable_params": int(tr_n),
        }

    def extract_frozen_core_frame_bundle(
        self,
        wav: torch.Tensor,
        rms_ref: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Single frozen core + Parseval + HF Stokes pass shared by all heads."""
        with torch.no_grad():
            return self.v10_model.extract_frozen_core_frame_bundle(wav, rms_ref=rms_ref)

    def extract_native_dbfs_harmonics(
        self,
        wav: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Non-self-normalized (`rms_ref=1.0`) native-dBFS Parseval harmonic power + spectral tilt.

        Used ONLY by dry-catalog loudness-curve inversion sidecar (`D-E130-3(b)`).
        Leaves neural inference (`extract_frozen_core_frame_bundle(..., rms_ref=None)`)
        `100%` `c^0`-scale-invariant!
        """
        with torch.no_grad():
            unbatched = wav.ndim == 2
            w_in = wav.unsqueeze(0) if unbatched else wav
            _xs, _xa, s0_all = self.core.frontend.extract(w_in, rms_ref=1.0)
            key_bins = torch.arange(N_KEYS_V8, device=s0_all.device) * 3 + 1
            split_k = 48 - MIDI_LO_V8  # 31
            split_b = split_k * 3
            s0_cal_full = torch.cat([
                s0_all[:, 2, :, :split_b] / self.v10_model.cal_long[:split_b].view(1, 1, -1),
                s0_all[:, 1, :, split_b:] / self.v10_model.cal_med[split_b:].view(1, 1, -1),
            ], dim=-1)  # (B, T, N_LOG_BINS_V8)
            h1 = s0_cal_full[:, :, key_bins]  # (B, T, 92)
            h_sum_2_5 = torch.zeros_like(h1)
            h_sum_1_4 = h1.clone()
            for h_idx, h_off in ((2, 36), (3, 57), (4, 72), (5, 84)):
                hb = torch.clamp(key_bins + h_off, 0, s0_cal_full.shape[-1] - 1)
                valid = ((key_bins + h_off) < s0_cal_full.shape[-1]).to(h1.dtype).view(1, 1, -1)
                hp = s0_cal_full[:, :, hb] * valid
                h_sum_2_5 = h_sum_2_5 + hp
                if h_idx <= 4:
                    h_sum_1_4 = h_sum_1_4 + hp
            s0_h1_dbfs = 10.0 * torch.log10(h1 + 1e-12)
            s0_harm4_dbfs = 10.0 * torch.log10(h_sum_1_4 + 1e-12)
            # Exact `0.0` `c^0`-invariant spectral tilt (`H2..H5 / H1` in dB via RMS-scaled floor!)
            rms_sq = torch.clamp(torch.mean(w_in ** 2, dim=(1, 2)), min=1e-24).view(w_in.shape[0], 1, 1)
            eps_c0 = 1e-12 * rms_sq
            harm_tilt_db = 10.0 * torch.log10((h_sum_2_5 + eps_c0) / (h1 + eps_c0))
            out = {
                "s0_h1_dbfs_key": s0_h1_dbfs,
                "s0_harm4_dbfs_key": s0_harm4_dbfs,
                "harm_tilt_25_over_1_db_key": harm_tilt_db,
            }
            if unbatched:
                return {k: v[0] for k, v in out.items()}
            return out

    def forward_step3_on_tracks(
        self,
        bundle: Dict[str, torch.Tensor],
        tracks_notes: Sequence[Sequence[Dict[str, Any]]],
        ablate_bus_global: bool = False,
        return_diagnostic_refs: bool = False,
    ) -> Dict[str, Any]:
        """Run both frozen Step 3 head graphs atop the single shared frame bundle and route outputs."""
        with torch.no_grad():
            out_v10 = self.v10_model.forward_step3_on_tracks(
                bundle,
                tracks_notes,
                grl_lambda=0.0,
            )
            out_adj = self.adj_model.forward_step3_on_tracks(
                bundle,
                tracks_notes,
                grl_lambda=0.0,
                ablate_bus_global=ablate_bus_global,
            )
            routed: Dict[str, Any] = {
                # Head 1: Frozen v1.0 (`8e5db1fb...`)
                "e_timbre_dry": out_v10["e_timbre_dry"],
                # Head 2: Frozen adj (`f3aa7ac1...`)
                "e_fx_insert": out_adj["e_fx_insert"],
                "insert_fam_logits": out_adj["insert_fam_logits"],
                "insert_drive_norm": out_adj["insert_drive_norm"],
                "insert_mod_pred": out_adj["insert_mod_pred"],
                # Head 3: Frozen adj (`f3aa7ac1...`)
                "e_fx_bus": out_adj["e_fx_bus"],
                "bus_fam_logits": out_adj["bus_fam_logits"],
                "bus_rt60_norm": out_adj["bus_rt60_norm"],
                "bus_comp_logit": out_adj["bus_comp_logit"],
                "bus_wet_logit": out_adj["bus_wet_logit"],
                # Head 4: Frozen adj (`f3aa7ac1...`) velocity + b_reg + clip_dyn
                #         paired with frozen v1.0 (`8e5db1fb...`) const_vel96-safe vel_id_head
                "vel_rel_preds": out_adj["vel_rel_preds"],
                "vel_abs_preds": out_adj["vel_abs_preds"],
                "vel_clip_dyn_logits": out_adj["vel_clip_dyn_logits"],
                "vel_id_logits": out_v10["vel_id_logits"],
                "vel_flat_prior_logits": [-x for x in out_v10["vel_id_logits"]],
                "vel_flat_prior_logits_adj": out_adj["vel_flat_prior_logits"],
            }
            if return_diagnostic_refs:
                routed["v10_ref"] = out_v10
                routed["adj_ref"] = out_adj
            return routed


def _max_list_diff(a_list: Sequence[torch.Tensor], b_list: Sequence[torch.Tensor]) -> float:
    assert len(a_list) == len(b_list), f"Length mismatch: {len(a_list)} vs {len(b_list)}"
    mx = 0.0
    for ta, tb in zip(a_list, b_list):
        d = float(torch.max(torch.abs(ta - tb)).item()) if ta.numel() > 0 else 0.0
        if d > mx:
            mx = d
    return mx


def run_factorized_selftest(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Exhaustive `D-E130-2` / `D-F011-P1` pre-blind wrapper selftest (`0.0` exact parity & symmetries)."""
    t0 = time.perf_counter()
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pins = verify_all_frozen_pins()

    # Load factorized wrapper + fresh independent standalone models (Core, v1.0, adj)
    fac = H1V8Step3Factorized(verify_sha=True).to(dev)
    standalone_core = StereoHarmNetV8Core(d_model=256, n_heads=8, use_sym_conv=True, sr=SR_DEFAULT).to(dev)
    core_ckpt = torch.load(str(FROZEN_CORE_CKPT_PATH), map_location="cpu", weights_only=False)
    core_sd = core_ckpt.get("model_state", core_ckpt.get("model_state_dict", core_ckpt)) if isinstance(core_ckpt, dict) else core_ckpt
    standalone_core.load_state_dict(core_sd, strict=True)
    standalone_core.eval()

    standalone_v10 = StereoHarmNetV8Step3(FROZEN_CORE_CKPT_PATH, use_hf_branch=True).to(dev)
    ckpt_v10 = torch.load(str(FROZEN_V10_CKPT_PATH), map_location="cpu", weights_only=False)
    standalone_v10.load_state_dict(ckpt_v10["step3_state"], strict=False)
    standalone_v10.eval()

    standalone_adj = StereoHarmNetV8Step3Adj(FROZEN_CORE_CKPT_PATH, use_hf_branch=True).to(dev)
    ckpt_adj = torch.load(str(FROZEN_ADJ_CKPT_PATH), map_location="cpu", weights_only=False)
    standalone_adj.load_state_dict(ckpt_adj["step3_state"], strict=False)
    standalone_adj.eval()

    # Synthetic stereo test waveform (K=1 & K=2 tracks, deterministic seed)
    sr = SR_DEFAULT
    n_s = int(round(3.2 * sr))
    t_arr = np.arange(n_s, dtype=np.float32) / float(sr)
    sig_l = np.zeros(n_s, dtype=np.float32)
    sig_r = np.zeros(n_s, dtype=np.float32)
    notes_k1 = [
        {"pitch_midi": 45, "onset_s": 0.15, "offset_s": 0.75},
        {"pitch_midi": 52, "onset_s": 0.85, "offset_s": 1.45},
        {"pitch_midi": 64, "onset_s": 1.55, "offset_s": 2.25},
        {"pitch_midi": 76, "onset_s": 2.35, "offset_s": 2.95},
    ]
    notes_k2_b = [
        {"pitch_midi": 36, "onset_s": 0.25, "offset_s": 1.10},
        {"pitch_midi": 48, "onset_s": 1.25, "offset_s": 2.15},
        {"pitch_midi": 60, "onset_s": 2.20, "offset_s": 2.90},
    ]
    for idx, n in enumerate(notes_k1):
        i0, i1 = int(n["onset_s"] * sr), int(n["offset_s"] * sr)
        f0 = 440.0 * (2.0 ** ((n["pitch_midi"] - 69) / 12.0))
        tt = t_arr[i0:i1] - n["onset_s"]
        env = np.exp(-2.2 * tt) * np.minimum(1.0, tt / 0.01)
        amp = 0.08 + 0.04 * idx
        tone = amp * env * (np.sin(2 * np.pi * f0 * tt) + 0.45 * np.sin(4 * np.pi * f0 * tt) + 0.20 * np.sin(6 * np.pi * f0 * tt))
        sig_l[i0:i1] += 0.85 * tone
        sig_r[i0:i1] += 0.52 * tone
    for idx, n in enumerate(notes_k2_b):
        i0, i1 = int(n["onset_s"] * sr), int(n["offset_s"] * sr)
        f0 = 440.0 * (2.0 ** ((n["pitch_midi"] - 69) / 12.0))
        tt = t_arr[i0:i1] - n["onset_s"]
        env = np.exp(-1.5 * tt) * np.minimum(1.0, tt / 0.015)
        amp = 0.10 + 0.03 * idx
        tone = amp * env * (np.sin(2 * np.pi * f0 * tt) + 0.35 * np.sin(6 * np.pi * f0 * tt))
        sig_l[i0:i1] += 0.40 * tone
        sig_r[i0:i1] += 0.91 * tone

    w = torch.from_numpy(np.stack([sig_l, sig_r], axis=-1)).to(dev)
    w_half = 0.5 * w
    w_dbl = 2.0 * w
    w_swap = torch.stack([w[:, 1], w[:, 0]], dim=-1)
    w_zero = torch.zeros_like(w)

    # 1. Exact `0.0` frozen-core parity vs standalone `h1_v8b_adj_best.pt`
    with torch.no_grad():
        xs_s, xa_s, _ = standalone_core.frontend.extract(w.unsqueeze(0), rms_ref=None)
        core_standalone = standalone_core.forward_features(xs_s, xa_s)
        b_fac = fac.extract_frozen_core_frame_bundle(w, rms_ref=None)
        b_v10 = standalone_v10.extract_frozen_core_frame_bundle(w, rms_ref=None)
        b_adj = standalone_adj.extract_frozen_core_frame_bundle(w, rms_ref=None)

    core_diffs: Dict[str, float] = {}
    for k in ("onset_logit", "offset_logit", "frame_logit", "track_emb"):
        core_diffs[k] = float(torch.max(torch.abs(b_fac[k] - core_standalone[k][0])).item())
    frozen_core_max_diff = max(core_diffs.values())

    bundle_v10_max_diff = max(float(torch.max(torch.abs(b_fac[k] - b_v10[k])).item()) for k in b_fac.keys())
    bundle_adj_max_diff = max(float(torch.max(torch.abs(b_fac[k] - b_adj[k])).item()) for k in b_fac.keys())

    # 2. Exact `0.0` per-head bit-parity vs fresh standalone v1.0 & standalone adj (under identical torch.no_grad())
    parity_checks: Dict[str, Dict[str, float]] = {}
    with torch.no_grad():
        for label, trks, abl in (
            ("k1", [notes_k1], False),
            ("k2", [notes_k1, notes_k2_b], False),
            ("k2_ablate_bus_global", [notes_k1, notes_k2_b], True),
        ):
            o_fac = fac.forward_step3_on_tracks(b_fac, trks, ablate_bus_global=abl, return_diagnostic_refs=True)
            o_v10 = standalone_v10.forward_step3_on_tracks(b_v10, trks, grl_lambda=0.0)
            o_adj = standalone_adj.forward_step3_on_tracks(b_adj, trks, grl_lambda=0.0, ablate_bus_global=abl)
            d_map: Dict[str, float] = {
                "e_timbre_dry_vs_v10": _max_list_diff(o_fac["e_timbre_dry"], o_v10["e_timbre_dry"]),
                "vel_id_logits_vs_v10": _max_list_diff(o_fac["vel_id_logits"], o_v10["vel_id_logits"]),
                "vel_flat_prior_vs_neg_v10": _max_list_diff(o_fac["vel_flat_prior_logits"], [-x for x in o_v10["vel_id_logits"]]),
                "e_fx_insert_vs_adj": _max_list_diff(o_fac["e_fx_insert"], o_adj["e_fx_insert"]),
                "insert_fam_logits_vs_adj": _max_list_diff(o_fac["insert_fam_logits"], o_adj["insert_fam_logits"]),
                "insert_drive_norm_vs_adj": _max_list_diff(o_fac["insert_drive_norm"], o_adj["insert_drive_norm"]),
                "insert_mod_pred_vs_adj": _max_list_diff(o_fac["insert_mod_pred"], o_adj["insert_mod_pred"]),
                "e_fx_bus_vs_adj": _max_list_diff(o_fac["e_fx_bus"], o_adj["e_fx_bus"]),
                "bus_fam_logits_vs_adj": _max_list_diff(o_fac["bus_fam_logits"], o_adj["bus_fam_logits"]),
                "bus_rt60_norm_vs_adj": _max_list_diff(o_fac["bus_rt60_norm"], o_adj["bus_rt60_norm"]),
                "bus_comp_logit_vs_adj": _max_list_diff(o_fac["bus_comp_logit"], o_adj["bus_comp_logit"]),
                "bus_wet_logit_vs_adj": _max_list_diff(o_fac["bus_wet_logit"], o_adj["bus_wet_logit"]),
                "vel_rel_preds_vs_adj": _max_list_diff(o_fac["vel_rel_preds"], o_adj["vel_rel_preds"]),
                "vel_abs_preds_vs_adj": _max_list_diff(o_fac["vel_abs_preds"], o_adj["vel_abs_preds"]),
                "vel_clip_dyn_logits_vs_adj": _max_list_diff(o_fac["vel_clip_dyn_logits"], o_adj["vel_clip_dyn_logits"]),
                "vel_flat_prior_adj_vs_adj": _max_list_diff(o_fac["vel_flat_prior_logits_adj"], o_adj["vel_flat_prior_logits"]),
                "diag_ref_v10_e_timbre": _max_list_diff(o_fac["v10_ref"]["e_timbre_dry"], o_v10["e_timbre_dry"]),
                "diag_ref_adj_e_timbre": _max_list_diff(o_fac["adj_ref"]["e_timbre_dry"], o_adj["e_timbre_dry"]),
            }
            parity_checks[label] = d_map
    max_routed_parity_diff = max(max(v.values()) for v in parity_checks.values())

    # 3. Exact `0.0` `c^0` (0.5x / 2.0x) and `L<->R` symmetry across ALL routed outputs
    b_half = fac.extract_frozen_core_frame_bundle(w_half, rms_ref=None)
    b_dbl = fac.extract_frozen_core_frame_bundle(w_dbl, rms_ref=None)
    b_swap = fac.extract_frozen_core_frame_bundle(w_swap, rms_ref=None)
    routed_keys = [
        "e_timbre_dry", "e_fx_insert", "insert_fam_logits", "insert_drive_norm", "insert_mod_pred",
        "e_fx_bus", "bus_fam_logits", "bus_rt60_norm", "bus_comp_logit", "bus_wet_logit",
        "vel_rel_preds", "vel_abs_preds", "vel_clip_dyn_logits", "vel_id_logits",
        "vel_flat_prior_logits", "vel_flat_prior_logits_adj",
    ]
    sym_checks: Dict[str, Dict[str, float]] = {}
    for label, trks, abl in (
        ("k1", [notes_k1], False),
        ("k2", [notes_k1, notes_k2_b], False),
        ("k2_ablate_bus_global", [notes_k1, notes_k2_b], True),
    ):
        o0 = fac.forward_step3_on_tracks(b_fac, trks, ablate_bus_global=abl)
        oh = fac.forward_step3_on_tracks(b_half, trks, ablate_bus_global=abl)
        od = fac.forward_step3_on_tracks(b_dbl, trks, ablate_bus_global=abl)
        osw = fac.forward_step3_on_tracks(b_swap, trks, ablate_bus_global=abl)
        sym_checks[label] = {
            "c0_05x_max_diff": max(_max_list_diff(o0[k], oh[k]) for k in routed_keys),
            "c0_20x_max_diff": max(_max_list_diff(o0[k], od[k]) for k in routed_keys),
            "lr_swap_max_diff": max(_max_list_diff(o0[k], osw[k]) for k in routed_keys),
        }
    max_sym_diff = max(max(v.values()) for v in sym_checks.values())

    # 4. Native-dBFS `rms_ref=1.0` exact +6.0206 dB scaling & exact `0.0` `c^0` tilt invariance & `L<->R` invariance
    nd0 = fac.extract_native_dbfs_harmonics(w)
    nd2 = fac.extract_native_dbfs_harmonics(w_dbl)
    ndsw = fac.extract_native_dbfs_harmonics(w_swap)
    active_mask = nd0["s0_harm4_dbfs_key"] > -60.0
    dbfs_2x_step = float(torch.median(nd2["s0_harm4_dbfs_key"][active_mask] - nd0["s0_harm4_dbfs_key"][active_mask]).item())
    dbfs_2x_err = abs(dbfs_2x_step - 20.0 * math.log10(2.0))
    tilt_c0_diff = float(torch.max(torch.abs(nd2["harm_tilt_25_over_1_db_key"][active_mask] - nd0["harm_tilt_25_over_1_db_key"][active_mask])).item())
    dbfs_lr_diff = float(torch.max(torch.abs(ndsw["s0_harm4_dbfs_key"] - nd0["s0_harm4_dbfs_key"])).item())

    # 5. K=1 insert L2 norm == 1.0 & digital silence finite check
    o_k1 = fac.forward_step3_on_tracks(b_fac, [notes_k1], ablate_bus_global=False)
    k1_ins_l2_norm = float(torch.linalg.norm(o_k1["e_fx_insert"][0]).item())
    b_zero = fac.extract_frozen_core_frame_bundle(w_zero, rms_ref=None)
    o_zero = fac.forward_step3_on_tracks(b_zero, [notes_k1], ablate_bus_global=False)
    digital_silence_clean = all(
        bool(torch.all(torch.isfinite(t)).item())
        for k in routed_keys
        for t in o_zero[k]
    )

    all_exact_zero = (
        frozen_core_max_diff == 0.0
        and bundle_v10_max_diff == 0.0
        and bundle_adj_max_diff == 0.0
        and max_routed_parity_diff == 0.0
        and max_sym_diff == 0.0
        and abs(k1_ins_l2_norm - 1.0) <= 1e-6
        and digital_silence_clean
        and dbfs_2x_err <= 0.02
        and tilt_c0_diff <= 1e-4
        and dbfs_lr_diff <= 1e-5
    )

    return {
        "schema": "h1_v8_step3_factorized_selftest_v1",
        "device": str(dev),
        "wall_s": round(time.perf_counter() - t0, 3),
        "frozen_pins": pins,
        "head_routing_map": HEAD_ROUTING_MAP,
        "params": fac.count_params(),
        "core_diffs": core_diffs,
        "frozen_core_max_diff": frozen_core_max_diff,
        "bundle_v10_max_diff": bundle_v10_max_diff,
        "bundle_adj_max_diff": bundle_adj_max_diff,
        "routed_parity_checks": parity_checks,
        "max_routed_parity_diff": max_routed_parity_diff,
        "symmetry_checks": sym_checks,
        "max_sym_diff": max_sym_diff,
        "native_dbfs_sidecar_checks": {
            "dbfs_2x_median_step_db": round(dbfs_2x_step, 6),
            "dbfs_2x_err_db": round(dbfs_2x_err, 6),
            "tilt_c0_2x_max_diff_db": round(tilt_c0_diff, 8),
            "dbfs_lr_swap_max_diff_db": round(dbfs_lr_diff, 8),
        },
        "k1_ins_l2_norm": round(k1_ins_l2_norm, 7),
        "digital_silence_clean": digital_silence_clean,
        "all_exact_zero_pass": all_exact_zero,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="H1_V8_STEP3_FACTORIZED zero-retrain wrapper selftest")
    ap.add_argument("--selftest", action="store_true", help="Run exact 0.0 parity & symmetry selftest")
    ap.add_argument("--out", type=str, default=str(_THIS_DIR / "factorized_selftest_receipt.json"))
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    if not args.selftest:
        ap.print_help()
        return 0

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    res = run_factorized_selftest(device=dev)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "all_exact_zero_pass": res["all_exact_zero_pass"],
        "frozen_core_max_diff": res["frozen_core_max_diff"],
        "max_routed_parity_diff": res["max_routed_parity_diff"],
        "max_sym_diff": res["max_sym_diff"],
        "k1_ins_l2_norm": res["k1_ins_l2_norm"],
        "native_dbfs_sidecar_checks": res["native_dbfs_sidecar_checks"],
        "out": str(out_p),
    }, indent=2))
    return 0 if res["all_exact_zero_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
