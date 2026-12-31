#!/usr/bin/env python3
"""`Stage 3.2B-adj` Symmetry-Exact Step 3 Heads (`studies/G07_H1_v8_step3_adj/`).

Strictly compliant with Director Entry 129 (`D-E129-1..D-E129-6`) atop `100%`-frozen
`Stage 3.2A` core anchor (`h1_v8b_adj_best.pt`, `88ed40ae...`, `core_trainable_params == 0`):
1. **Attack-Only (`0..80 ms`) `4-18 kHz` Timbre Routing + Upgraded `9-D` `hf_gate_mlp` (`D-E129-4(a)`):**
   - Removes `60..600 ms` mix-wide `hf_body_mat` from `e_timbre_dry_64` completely (routes `hf_body_mat`
     and `hf_tail_mat` strictly into `e_fx_bus_16`).
   - Upgrades `hf_gate_mlp` with cross-track pan crowding (`pan_crowd_n`), attack HF coherence
     (`hf_ic_atk`), and harmonic-to-residual SNR (`harm_res_snr_n`) — all exact `c^0` & `L<->R`-EVEN!
2. **Mix-Free Track-Contrast `e_fx_insert_16` + Pitch-Localized Harmonic/IMD Cues (`D-E129-4(b)` / `C3`):**
   - Removes ALL mix-wide `4-18 kHz` inputs (`hf_trk`, `hf_atk_s`, `hf_ic_n`, `hf_sm_n`) from `e_fx_insert_16`.
   - Expands strictly pitch-localized `ins_54` cues with odd & even harmonic THD (`h2..h6`),
     order-invariant `max(h2, h3) - h1`, inter-harmonic prominence, chorus sideband thickening (`b0+-1`),
     local crest compression, `16-D` echo/ping-pong taps (`8..42` frames), and localized post-release tails.
   - Applies track-contrast `[ins_loc_m, ins_loc_m - mean_tracks, is_multi_track_flag]` preserving a full
     non-zero `K = 1` solo path (`C3`) while subtracting shared mix-bus coloration on `K >= 2` mixes!
3. **Inter-Track Envelope-Ducking Bus Cues + Explicit Clip-Global Ablation (`D-E129-4(a)`, `D-E129-5` / `C3`):**
   - Adds `2-D` track-local inter-track ducking dip & correlation cues (`bus_58`) plus `128-D` `hf_body + hf_tail`.
   - Supports `ablate_bus_global=True` (zeroing the `11` clip-global scalars) for training dropout & `C3` eval!
4. **Pitch+Timbre Loudness Baseline `b_reg(pitch, e_t)` + Bounded `vel_rel_out` + Dual-Factor Abstention (`D-E129-4(c,d)`):**
   - Subtracts exact `0.0`-symmetric `b_reg(pitch, e_t)` BEFORE centering `s0_h4_db` / `s0_h1_db`.
   - Replaces unbounded `* 40.0` linear output with bounded `48.0 * tanh(x * 0.25)` eliminating `42.43` grad spikes.
   - Splits abstention cleanly into orthogonal `vel_flat_prior_logits` (timbre-only, zero clip-variance input)
     and `vel_clip_dyn_logits` (within-clip dynamic acoustic spread).
5. **Zero Dead Parameters & Per-Head Clip Parameter Groups (`D-E129-2`, `D-E129-4(e)`):**
   - Guards `hf_*` modules strictly behind `if self.use_hf_branch:`; exposes `5` disjoint parameter groups
     (`timbre`, `adv`, `ins`, `bus`, `vel`) covering `100%` of trainable Step 3 weights.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S32B_V10_DIR = _STUDIES / "G07_H1_v8_step3_heads"
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
for _d in (_S32B_V10_DIR, _S32A_DIR, _S31_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h1_v8_model import (
    BINS_PER_SEMITONE,
    EMB_DECAY_TAU_FRAMES_V8,
    HOP_S,
    MIDI_HI_V8,
    MIDI_LO_V8,
    N_HARM,
    N_KEYS_V8,
    N_LOG_BINS_V8,
    SR_DEFAULT,
    StereoHarmNetV8Core,
)
from h1_v8_step3_heads import (
    BUS_FX_CLASSES,
    EXPECTED_STAGE3_2A_CORE_PATH,
    EXPECTED_STAGE3_2A_CORE_SHA_PREFIX,
    INSERT_FX_CLASSES,
    StereoHFStokesFrontend,
    _ResMLPBlock,
    _build_v8_s0_bin_cal_factors,
    grad_reverse,
    sha256_file_step3,
)

# Exact indices of the 11 clip-global scalars inside `bus_58` (for `C3` training dropout & eval ablation!)
BUS_GLOBAL_SCALAR_IDXS: Tuple[int, ...] = (34, 35, 36, 37, 38, 39, 40, 42, 43, 44, 45)


class StereoHarmNetV8Step3Adj(nn.Module):
    """`Stage 3.2B-adj` Symmetry-Exact Step 3 Heads atop `100%`-frozen `h1_v8b_adj_best.pt`."""

    def __init__(
        self,
        core_ckpt_path: Optional[Path] = EXPECTED_STAGE3_2A_CORE_PATH,
        sr: int = SR_DEFAULT,
        use_hf_branch: bool = True,
        d_timbre: int = 64,
        d_fx: int = 16,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.use_hf_branch = bool(use_hf_branch)
        self.d_timbre = int(d_timbre)
        self.d_fx = int(d_fx)

        # 1. Frozen Stage 3.2A Core Anchor (`h1_v8b_adj_best.pt`, `use_sym_conv=True`)
        self.core = StereoHarmNetV8Core(d_model=256, n_heads=8, use_sym_conv=True, sr=self.sr)
        self.core_ckpt_sha256: str = ""
        if core_ckpt_path is not None:
            p = Path(core_ckpt_path)
            self.core_ckpt_sha256 = sha256_file_step3(p)
            ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
            sd = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
            missing, unexpected = self.core.load_state_dict(sd, strict=True)
            assert not missing and not unexpected, f"Core load mismatch: missing={missing}, unexpected={unexpected}"
        for p in self.core.parameters():
            p.requires_grad_(False)
        self.core.eval()

        # Precompute exact `0.0 dB`-step 92-key Parseval power calibration divisors
        cal_s, cal_m, cal_l = _build_v8_s0_bin_cal_factors(self.core.frontend)
        self.register_buffer("cal_short", torch.from_numpy(cal_s))
        self.register_buffer("cal_med", torch.from_numpy(cal_m))
        self.register_buffer("cal_long", torch.from_numpy(cal_l))

        # 2. Exact `c^0` & `L<->R`-EVEN `4-18 kHz` Bark Stokes Frontend + Temporal Encoder (zero dead params!)
        if self.use_hf_branch:
            self.hf_frontend: Optional[StereoHFStokesFrontend] = StereoHFStokesFrontend(sr=self.sr, hop_s=HOP_S)
            self.hf_enc: Optional[nn.Module] = nn.Sequential(
                nn.Conv1d(self.hf_frontend.n_channels_out, 96, kernel_size=5, padding=2),
                nn.GroupNorm(8, 96),
                nn.GELU(),
                nn.Conv1d(96, 64, kernel_size=5, padding=4, dilation=2),
                nn.GroupNorm(8, 64),
                nn.GELU(),
            )
            # Upgraded `9-D` SNR + crowding + pan-proximity + attack-IC + harmonic-SNR gate (`D-E129-4(a)`)
            # Inputs: [hf_tot_log, hf_flux_mean, active_poly, onset_crowd, hf_sm_mean, au1_n, pan_crowd_n, hf_ic_atk, harm_res_snr_n]
            self.hf_gate_mlp: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(9),
                nn.Linear(9, 48),
                nn.GELU(),
                nn.Linear(48, 64),
                nn.Sigmoid(),
            )
        else:
            self.hf_frontend = None
            self.hf_enc = None
            self.hf_gate_mlp = None

        # ---- Shared compact note core feature projection ----
        self.note_core_proj = nn.Sequential(
            nn.LayerNorm(256 * 3 + 28),
            nn.Linear(256 * 3 + 28, 256),
            nn.GELU(),
        )

        # 3. HEAD 1: `e_timbre_dry_64` — ATTACK-ONLY (`0..80 ms`, `64-D`) `4-18 kHz` routing (`D-E129-4(a)`!)
        timbre_in_dim = 256 + (64 if self.use_hf_branch else 0)
        self.timbre_net = nn.Sequential(
            nn.LayerNorm(timbre_in_dim),
            nn.Linear(timbre_in_dim, 256),
            nn.GELU(),
            _ResMLPBlock(256, dropout=0.05),
            _ResMLPBlock(256, dropout=0.05),
            nn.LayerNorm(256),
            nn.Linear(256, self.d_timbre),
        )
        # Stronger un-starved GRL FX adversary from `6.0 * e_timbre_dry_64`
        self.adv_fx_from_timbre = nn.Sequential(
            nn.LayerNorm(self.d_timbre),
            nn.Linear(self.d_timbre, 128),
            nn.GELU(),
            nn.Linear(128, 96),
            nn.GELU(),
        )
        self.adv_insert_cls = nn.Linear(96, len(INSERT_FX_CLASSES))
        self.adv_bus_cls = nn.Linear(96, len(BUS_FX_CLASSES))
        self.adv_rt60_reg = nn.Linear(96, 1)
        self.adv_drive_reg = nn.Linear(96, 1)

        # 4. HEAD 2: `e_fx_insert_16` — 100% MIX-FREE pitch-localized physics (`54-D`) + track-contrast (`C3`!)
        self.ins_phys_proj = nn.Sequential(
            nn.LayerNorm(54),
            nn.Linear(54, 128),
            nn.GELU(),
        )
        self.ins_core_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 64),
            nn.GELU(),
        )
        # Input = [ins_loc (192), ins_loc - mean_tracks (192), is_multi_track_flag (1)] = 385-D (`K=1` survives!)
        ins_in_dim = (128 + 64) * 2 + 1
        self.fx_insert_net = nn.Sequential(
            nn.LayerNorm(ins_in_dim),
            nn.Linear(ins_in_dim, 192),
            nn.GELU(),
            _ResMLPBlock(192, dropout=0.05),
            nn.LayerNorm(192),
            nn.Linear(192, self.d_fx),
        )
        self.fx_insert_cls = nn.Linear(self.d_fx, len(INSERT_FX_CLASSES))
        self.fx_insert_drive = nn.Linear(self.d_fx, 1)  # predicts drive_db / 24.0
        self.fx_insert_mod = nn.Linear(self.d_fx, 1)    # predicts mod depth in [0, 1]

        # 5. HEAD 3: `e_fx_bus_16` — receives `60..600 ms` `hf_body` + `hf_tail` (`128-D`) + ducking cues (`bus_58`)
        self.bus_phys_proj = nn.Sequential(
            nn.LayerNorm(58),
            nn.Linear(58, 128),
            nn.GELU(),
        )
        self.bus_core_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 64),
            nn.GELU(),
        )
        bus_in_dim = 128 + 64 + (128 if self.use_hf_branch else 0)
        self.fx_bus_net = nn.Sequential(
            nn.LayerNorm(bus_in_dim),
            nn.Linear(bus_in_dim, 160),
            nn.GELU(),
            _ResMLPBlock(160, dropout=0.05),
            nn.LayerNorm(160),
            nn.Linear(160, self.d_fx),
        )
        self.fx_bus_cls = nn.Linear(self.d_fx, len(BUS_FX_CLASSES))
        self.fx_bus_rt60 = nn.Linear(self.d_fx, 1)      # predicts RT60_s / 2.5
        self.fx_bus_comp = nn.Linear(self.d_fx, 1)      # logit: bus compression active
        self.fx_bus_wet_flag = nn.Linear(self.d_fx, 1)  # logit: non-dry bus reverb/FX active

        # 6. HEAD 4: Within-Track Velocity with `b_reg(pitch, e_t)` + Bounded Output + Dual-Factor Abstention
        self.vel_h_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 64),
            nn.GELU(),
        )
        # `V_phys_32`: `V_raw (17)` + `V_dyn_c (13)` + `[s0_h4_deb_c*0.05, s0_h1_deb_c*0.05]` (`2`)
        self.vel_phys_proj = nn.Sequential(
            nn.LayerNorm(32),
            nn.Linear(32, 64),
            nn.GELU(),
        )
        # Pitch + Timbre Loudness Baseline `b_reg(pitch, e_t)` (`exact 0.0 c^0 & L<->R-EVEN`!)
        self.vel_reg_base_mlp = nn.Sequential(
            nn.LayerNorm(4 + self.d_timbre),
            nn.Linear(4 + self.d_timbre, 48),
            nn.GELU(),
            nn.Linear(48, 2),
        )
        # Timbre + Bus-conditioned dB -> velocity slope
        self.vel_slope_mlp = nn.Sequential(
            nn.LayerNorm(self.d_timbre + self.d_fx),
            nn.Linear(self.d_timbre + self.d_fx, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        vel_note_in = 64 * 3 + self.d_timbre + self.d_fx  # 272
        self.vel_in_proj = nn.Sequential(
            nn.LayerNorm(vel_note_in),
            nn.Linear(vel_note_in, 128),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.05,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.vel_ctx = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.vel_rel_out = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.vel_abs_out = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Dual-Factor Abstention (`C6`):
        # Factor 1 (`timbre_flat_prior`): reads ONLY `e_t.detach() + env_12` (ZERO clip-level variance input!)
        # Predicts logit for `is_inherently_flat_patch` (`1.0` = organ/harpsichord/flat, `0.0` = responsive piano/etc.)
        self.vel_flat_prior_head = nn.Sequential(
            nn.LayerNorm(self.d_timbre + 12),
            nn.Linear(self.d_timbre + 12, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Factor 2 (`clip_dyn_excitation`): reads ONLY within-clip debiased acoustic dynamic spread (`6-D`, exact c^0 & L<->R!)
        # Predicts logit for `clip_has_dynamic_variation` (`1.0` = dynamic phrase on responsive patch, `0.0` = flat or constant_vel)
        self.vel_clip_dyn_head = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def train(self, mode: bool = True) -> "StereoHarmNetV8Step3Adj":
        super().train(mode)
        # HARD `D-E129-1/4` LOCK: `self.core` ALWAYS stays in eval() mode!
        self.core.eval()
        return self

    def count_params(self) -> Dict[str, int]:
        core_tot = sum(p.numel() for p in self.core.parameters())
        core_tr = sum(p.numel() for p in self.core.parameters() if p.requires_grad)
        s3_tot = sum(p.numel() for p in self.parameters()) - core_tot
        s3_tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert core_tr == 0, f"FATAL: frozen core has {core_tr} trainable params!"
        assert s3_tot == s3_tr, f"FATAL: dead non-trainable step3 params detected: {s3_tot} vs {s3_tr}"
        return {
            "core_frozen_params": int(core_tot),
            "core_trainable_params": int(core_tr),
            "step3_params": int(s3_tot),
            "step3_trainable_params": int(s3_tr),
        }

    def param_groups_for_per_head_clip(self) -> Dict[str, List[nn.Parameter]]:
        """Return `5` strictly disjoint trainable parameter groups for per-head `clip_grad_norm_(2.0)` (`D-E129-2`)."""
        groups: Dict[str, List[nn.Module]] = {
            "timbre": [m for m in (self.hf_enc, self.hf_gate_mlp, self.note_core_proj, self.timbre_net) if m is not None],
            "adv": [self.adv_fx_from_timbre, self.adv_insert_cls, self.adv_bus_cls, self.adv_rt60_reg, self.adv_drive_reg],
            "ins": [self.ins_phys_proj, self.ins_core_proj, self.fx_insert_net, self.fx_insert_cls, self.fx_insert_drive, self.fx_insert_mod],
            "bus": [self.bus_phys_proj, self.bus_core_proj, self.fx_bus_net, self.fx_bus_cls, self.fx_bus_rt60, self.fx_bus_comp, self.fx_bus_wet_flag],
            "vel": [
                self.vel_h_proj, self.vel_phys_proj, self.vel_reg_base_mlp, self.vel_slope_mlp,
                self.vel_in_proj, self.vel_ctx, self.vel_rel_out, self.vel_abs_out,
                self.vel_flat_prior_head, self.vel_clip_dyn_head,
            ],
        }
        out: Dict[str, List[nn.Parameter]] = {}
        seen_ids = set()
        for gname, mods in groups.items():
            plist: List[nn.Parameter] = []
            for m in mods:
                for p in m.parameters():
                    if p.requires_grad:
                        assert id(p) not in seen_ids, f"Duplicate param across groups in {gname}!"
                        seen_ids.add(id(p))
                        plist.append(p)
            out[gname] = plist
        all_tr = {id(p) for p in self.parameters() if p.requires_grad}
        assert seen_ids == all_tr, f"Param group partition incomplete: {len(seen_ids)} vs {len(all_tr)}"
        return out

    def extract_frozen_core_frame_bundle(
        self,
        wav: torch.Tensor,
        rms_ref: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            return self._extract_frozen_core_frame_bundle_impl(wav, rms_ref=rms_ref)

    def _extract_frozen_core_frame_bundle_impl(
        self,
        wav: torch.Tensor,
        rms_ref: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run `100%`-frozen `self.core` with read-only hooks -> exact `0.0` drift vs standalone `h1_v8b_adj_best.pt`."""
        self.core.eval()
        unbatched = wav.ndim == 2
        w_in = wav.unsqueeze(0) if unbatched else wav
        x_sym, x_anti, s0_all = self.core.frontend.extract(w_in, rms_ref=rms_ref)

        caps: Dict[str, torch.Tensor] = {}

        def _mk_hk(key: str):
            def _hk(_mod: Any, _inp: Any, out_t: torch.Tensor) -> None:
                caps[key] = out_t.detach()
            return _hk

        hks = [
            self.core.p1_norm.register_forward_hook(_mk_hk("h1")),
            self.core.out_norm.register_forward_hook(_mk_hk("h2")),
            self.core.emb_norm.register_forward_hook(_mk_hk("h_emb")),
            self.core.p1_head_amp.register_forward_hook(_mk_hk("amp1_raw")),
        ]
        try:
            core_out = self.core.forward_features(x_sym, x_anti)
        finally:
            for hk in hks:
                hk.remove()

        p1_fr = torch.sigmoid(core_out["p1_frame_logit"])
        amp1 = F.softplus(caps["amp1_raw"]) * p1_fr.unsqueeze(-1)  # (B, T, 92, 9)

        # Calibrated `0.0 dB`-step Parseval s0_db per key `(B, T, 92)`
        key_bins = torch.arange(N_KEYS_V8, device=s0_all.device) * BINS_PER_SEMITONE + 1
        s0_key_med = s0_all[:, 1][:, :, key_bins] / self.cal_med[key_bins].view(1, 1, -1)
        s0_key_long = s0_all[:, 2][:, :, key_bins] / self.cal_long[key_bins].view(1, 1, -1)
        split_k = 48 - MIDI_LO_V8
        s0_key = torch.cat([s0_key_long[:, :, :split_k], s0_key_med[:, :, split_k:]], dim=-1)
        s0_db_key = 10.0 * torch.log10(s0_key + 1e-12)

        split_b = split_k * BINS_PER_SEMITONE
        s0_cal_full = torch.cat([
            s0_all[:, 2, :, :split_b] / self.cal_long[:split_b].view(1, 1, -1),
            s0_all[:, 1, :, split_b:] / self.cal_med[split_b:].view(1, 1, -1),
        ], dim=-1)
        s0_h4_sum = s0_key.clone()
        for h_off in (36, 57, 72):
            hb = torch.clamp(key_bins + h_off, 0, N_LOG_BINS_V8 - 1)
            valid = ((key_bins + h_off) < N_LOG_BINS_V8).to(s0_key.dtype).view(1, 1, -1)
            s0_h4_sum = s0_h4_sum + s0_cal_full[:, :, hb] * valid
        s0_harm4_db_key = 10.0 * torch.log10(s0_h4_sum + 1e-12)

        T = int(core_out["onset_logit"].shape[1])
        B = int(w_in.shape[0])
        if self.use_hf_branch and self.hf_frontend is not None:
            hf_dict = self.hf_frontend.extract(w_in, T_target=T)
        else:
            # Determine signal presence cleanly even if HF branch disabled
            peak_w = torch.amax(torch.abs(w_in), dim=(1, 2))
            is_sig_t = (peak_w >= 1e-7).to(w_in.dtype).unsqueeze(-1)
            hf_dict = {
                "hf_feat": torch.zeros((B, T, 112), device=w_in.device, dtype=w_in.dtype),
                "hf_tot_log": torch.zeros((B, T, 1), device=w_in.device, dtype=w_in.dtype),
                "hf_sm_mean": torch.zeros((B, T, 1), device=w_in.device, dtype=w_in.dtype),
                "hf_ic_mean": torch.zeros((B, T, 1), device=w_in.device, dtype=w_in.dtype),
                "hf_flux_mean": torch.zeros((B, T, 1), device=w_in.device, dtype=w_in.dtype),
                "is_sig": is_sig_t,
            }

        bundle: Dict[str, torch.Tensor] = {
            "onset_logit": core_out["onset_logit"],
            "offset_logit": core_out["offset_logit"],
            "frame_logit": core_out["frame_logit"],
            "track_emb": core_out["track_emb"],
            "p1_onset_logit": core_out["p1_onset_logit"],
            "p1_offset_logit": core_out["p1_offset_logit"],
            "p1_frame_logit": core_out["p1_frame_logit"],
            "s0_all": s0_all,
            "x_sym": x_sym,
            "x_anti": x_anti,
            "h1": caps["h1"],
            "h2": caps["h2"],
            "h_emb": caps["h_emb"],
            "amp1": amp1,
            "s0_db_key": s0_db_key,
            "s0_harm4_db_key": s0_harm4_db_key,
            "hf_feat": hf_dict["hf_feat"],
            "hf_tot_log": hf_dict["hf_tot_log"],
            "hf_sm_mean": hf_dict["hf_sm_mean"],
            "hf_ic_mean": hf_dict["hf_ic_mean"],
            "hf_flux_mean": hf_dict["hf_flux_mean"],
            "is_sig": hf_dict["is_sig"],
        }
        if unbatched:
            return {k: v[0] for k, v in bundle.items()}
        return bundle

    def forward_step3_on_tracks(
        self,
        bundle: Dict[str, torch.Tensor],
        tracks_notes: Sequence[Sequence[Dict[str, Any]]],
        grl_lambda: float = 0.0,
        ablate_bus_global: bool = False,
    ) -> Dict[str, Any]:
        """Run all `4` upgraded Step 3 heads on one clip's frozen core bundle (`unbatched`) & grouped tracks."""
        device = bundle["h_emb"].device
        h1 = bundle["h1"]
        h2 = bundle["h2"]
        h_emb = bundle["h_emb"]
        T = int(h_emb.shape[0])
        amp1 = bundle["amp1"]
        s0_db = bundle["s0_db_key"]
        s0_h4_db = bundle["s0_harm4_db_key"]
        s0_med_raw = bundle["s0_all"][1]
        s0_short_raw = bundle["s0_all"][0]

        # Full-clip broadband dynamics (ablated cleanly when `ablate_bus_global=True`!)
        bb_pow_t = torch.mean(s0_med_raw, dim=-1)
        bb_db_t = 10.0 * torch.log10(bb_pow_t + 1e-12)
        bb_q20 = torch.quantile(bb_db_t, 0.20)
        bb_q50 = torch.quantile(bb_db_t, 0.50)
        bb_q95 = torch.quantile(bb_db_t, 0.95)
        bb_q99 = torch.quantile(bb_db_t, 0.99)
        bb_mean_db = 10.0 * torch.log10(torch.mean(bb_pow_t) + 1e-12)
        bb_pocket_95_20 = (bb_q95 - bb_q20) * 0.05
        bb_pocket_95_50 = (bb_q95 - bb_q50) * 0.05
        bb_crest_99_rms = (bb_q99 - bb_mean_db) * 0.05
        bb_std_db = torch.std(bb_db_t, unbiased=False) * 0.05
        bb_diff_db = torch.mean(torch.abs(bb_db_t[1:] - bb_db_t[:-1])) * 0.1 if T > 1 else torch.zeros((), device=device)

        bbs_pow_t = torch.mean(s0_short_raw, dim=-1)
        bbs_db_t = 10.0 * torch.log10(bbs_pow_t + 1e-12)
        bbs_q70 = torch.quantile(bbs_db_t, 0.70)
        bbs_q75 = torch.quantile(bbs_db_t, 0.75)
        bbs_q95 = torch.quantile(bbs_db_t, 0.95)
        bbs_q99 = torch.quantile(bbs_db_t, 0.99)
        bbs_q995 = torch.quantile(bbs_db_t, 0.995)
        bbs_top_995_75 = (bbs_q995 - bbs_q75) * 0.1
        bbs_top_99_70 = (bbs_q99 - bbs_q70) * 0.1
        bbs_top_95_75 = (bbs_q95 - bbs_q75) * 0.1
        bbs_lo_db = 10.0 * torch.log10(torch.mean(s0_short_raw[:, :108], dim=-1) + 1e-12)
        bbs_hi_db = 10.0 * torch.log10(torch.mean(s0_short_raw[:, 144:], dim=-1) + 1e-12)
        d_lo = bbs_lo_db - torch.mean(bbs_lo_db)
        d_hi = bbs_hi_db - torch.mean(bbs_hi_db)
        bbs_pump_corr = torch.sum(d_lo * d_hi) / (torch.sqrt(torch.sum(d_lo * d_lo) * torch.sum(d_hi * d_hi)) + 1e-6)

        x_sym = bundle["x_sym"]
        x_anti = bundle["x_anti"]
        u1_med = x_anti[2]  # exact L<->R ODD -> |u1_m - u1_j| and -(u1_atk * u1_lg) are exact L<->R EVEN!
        p_fr = torch.sigmoid(bundle["frame_logit"])
        p_on = torch.sigmoid(bundle["onset_logit"])
        is_sig = float(bundle["is_sig"].reshape(-1)[0].item())

        if self.use_hf_branch and self.hf_enc is not None and is_sig > 0.5:
            hf_in = bundle["hf_feat"].transpose(0, 1).unsqueeze(0)
            hf_lat = self.hf_enc(hf_in)[0].transpose(0, 1)  # (T, 64)
        else:
            hf_lat = torch.zeros((T, 64), device=device, dtype=h_emb.dtype)

        active_poly_t = torch.clamp(torch.sum(p_fr, dim=-1, keepdim=True) / 8.0, 0.0, 2.0)
        onset_crowd_t = torch.clamp(torch.sum(p_on, dim=-1, keepdim=True) / 4.0, 0.0, 2.0)

        log_s0_short = x_sym[0]
        flux_pos_short = x_sym[2]
        log_s0_med = x_sym[5]
        u2_med = x_sym[6]
        flux_pos_med = x_sym[7]
        flux_neg_med = x_sym[8]
        coh_med = x_sym[9]
        u2_long = x_sym[11]
        coh_long = x_sym[14]
        abs_u1_med = torch.abs(x_anti[2])
        abs_u3_med = torch.abs(x_anti[3])

        hf_tot_log = bundle["hf_tot_log"]
        hf_sm_mean = bundle["hf_sm_mean"]
        hf_ic_mean = bundle["hf_ic_mean"]
        hf_flux_mean = bundle["hf_flux_mean"]

        tail_bg_w = torch.clamp((1.0 - torch.max(p_on, dim=-1)[0]) * (0.2 + 0.8 * (1.0 - torch.max(p_fr, dim=-1)[0])), 0.05, 1.0)
        tail_bg_w = tail_bg_w / (torch.sum(tail_bg_w) + 1e-6)
        global_hf_sm = torch.sum(tail_bg_w.unsqueeze(-1) * hf_sm_mean, dim=0)
        global_hf_ic = torch.sum(tail_bg_w.unsqueeze(-1) * hf_ic_mean, dim=0)
        global_hf_tot = torch.sum(tail_bg_w.unsqueeze(-1) * hf_tot_log, dim=0)

        if is_sig < 0.5 or len(tracks_notes) == 0:
            return {
                "e_timbre_dry": [],
                "e_fx_insert": [],
                "e_fx_bus": [],
                "insert_fam_logits": [],
                "insert_drive_norm": [],
                "insert_mod_pred": [],
                "bus_fam_logits": [],
                "bus_rt60_norm": [],
                "bus_comp_logit": [],
                "bus_wet_logit": [],
                "adv_out": [],
                "vel_rel_preds": [],
                "vel_abs_preds": [],
                "vel_id_logits": [],
                "vel_flat_prior_logits": [],
                "vel_clip_dyn_logits": [],
                "vel_s0_h4_deb_c": [],
            }

        # Precompute per-track valid notes, onset-energy timeline & mean signed pan `u1` for cross-track
        # pan-crowding (`hf_gate_mlp`) AND inter-track envelope-ducking (`bus_58`) — strictly under `torch.no_grad()`!
        M_tracks = len(tracks_notes)
        valid_tracks: List[List[Dict[str, Any]]] = []
        trk_u1_signed: List[torch.Tensor] = []
        trk_onset_env: List[torch.Tensor] = []
        with torch.no_grad():
            for trk_notes in tracks_notes:
                vnotes = [n for n in trk_notes if MIDI_LO_V8 <= int(n["pitch_midi"]) <= MIDI_HI_V8]
                valid_tracks.append(vnotes)
                on_env = torch.zeros(T, device=device, dtype=h_emb.dtype)
                u1_vals: List[torch.Tensor] = []
                for ev in vnotes:
                    ki = int(ev["pitch_midi"]) - MIDI_LO_V8
                    b0 = ki * BINS_PER_SEMITONE + 1
                    t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / HOP_S))))
                    t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / HOP_S))))
                    t_ae = min(T, max(t0 + 2, min(t1, t0 + 6)))
                    u1_vals.append(torch.mean(u1_med[t0:t_ae, b0]))
                    on_env[t0:t_ae] = torch.maximum(on_env[t0:t_ae], torch.clamp(flux_pos_short[t0:t_ae, b0], 0.0, 5.0))
                trk_u1_signed.append(torch.mean(torch.stack(u1_vals)) if u1_vals else torch.zeros((), device=device, dtype=h_emb.dtype))
                trk_onset_env.append(on_env)

        # ---- Pass 1 across tracks: extract per-track timbre, bus, and local insert features ----
        e_timbre_list: List[torch.Tensor] = []
        adv_out_list: List[Dict[str, torch.Tensor]] = []
        e_bus_list: List[torch.Tensor] = []
        bus_cls_list: List[torch.Tensor] = []
        bus_rt60_list: List[torch.Tensor] = []
        bus_comp_list: List[torch.Tensor] = []
        bus_wet_list: List[torch.Tensor] = []
        vel_rel_list: List[torch.Tensor] = []
        vel_abs_list: List[torch.Tensor] = []
        vel_id_list: List[torch.Tensor] = []
        vel_flat_prior_list: List[torch.Tensor] = []
        vel_clip_dyn_list: List[torch.Tensor] = []
        vel_s0_deb_c_list: List[torch.Tensor] = []

        # Store local insert embeddings for Pass 2 cross-track contrast (`C3`!)
        ins_loc_list: List[Optional[torch.Tensor]] = []

        for ti, valid_notes in enumerate(valid_tracks):
            if not valid_notes:
                z64 = torch.zeros(self.d_timbre, device=device)
                z16 = torch.zeros(self.d_fx, device=device)
                e_timbre_list.append(z64)
                adv_out_list.append({})
                ins_loc_list.append(None)
                e_bus_list.append(z16)
                bus_cls_list.append(torch.zeros(len(BUS_FX_CLASSES), device=device))
                bus_rt60_list.append(torch.zeros(1, device=device))
                bus_comp_list.append(torch.zeros(1, device=device))
                bus_wet_list.append(torch.zeros(1, device=device))
                vel_rel_list.append(torch.zeros(0, device=device))
                vel_abs_list.append(torch.zeros(0, device=device))
                vel_id_list.append(torch.zeros(1, device=device))
                vel_flat_prior_list.append(torch.zeros(1, device=device))
                vel_clip_dyn_list.append(torch.zeros(1, device=device))
                vel_s0_deb_c_list.append(torch.zeros(0, device=device))
                continue

            note_core_raw_in: List[torch.Tensor] = []
            note_h2_body: List[torch.Tensor] = []
            note_g_in_atk: List[torch.Tensor] = []
            note_hf_spans: List[Tuple[int, int, int, int, int, int]] = []
            note_ins_cues: List[torch.Tensor] = []
            note_bus_h2: List[torch.Tensor] = []
            note_bus_cues: List[torch.Tensor] = []
            note_weights: List[torch.Tensor] = []
            note_atk_h_raw: List[torch.Tensor] = []
            note_vel_raw: List[torch.Tensor] = []
            note_p_pos: List[torch.Tensor] = []
            note_s0_h4_atk_list: List[torch.Tensor] = []
            note_s0_h1_atk_list: List[torch.Tensor] = []
            note_br24_list: List[torch.Tensor] = []
            note_fl_s_list: List[torch.Tensor] = []
            note_env_cues: List[torch.Tensor] = []

            with torch.no_grad():
                # Other tracks' combined onset envelope for track-local inter-track ducking detection!
                other_on_env = torch.zeros(T, device=device, dtype=h_emb.dtype)
                for tj in range(M_tracks):
                    if tj != ti:
                        other_on_env = other_on_env + trk_onset_env[tj]
                has_other_tracks = (M_tracks >= 2) and (float(torch.max(other_on_env).item()) > 1e-4)

                # Cross-track pan proximity (exact `c^0` & `L<->R`-EVEN because `|(-u1_i)-(-u1_j)| == |u1_i - u1_j|`!)
                pan_crowd_val = torch.zeros((), device=device, dtype=h_emb.dtype)
                if M_tracks >= 2:
                    for tj in range(M_tracks):
                        if tj != ti and valid_tracks[tj]:
                            pan_crowd_val = pan_crowd_val + torch.exp(-torch.abs(trk_u1_signed[ti] - trk_u1_signed[tj]) / 0.25)
                    pan_crowd_val = torch.clamp(pan_crowd_val / float(M_tracks - 1), 0.0, 1.0)

                duck_dip_vals: List[torch.Tensor] = []
                duck_corr_vals: List[torch.Tensor] = []

                for ev in valid_notes:
                    pm = int(ev["pitch_midi"])
                    ki = pm - MIDI_LO_V8
                    b0 = ki * BINS_PER_SEMITONE + 1
                    t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / HOP_S))))
                    t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / HOP_S))))
                    t_atk_end = min(T, max(t0 + 2, min(t1, t0 + 8)))
                    t_body_start = min(t1 - 1, t0 + 6)
                    t_body_end = min(T, max(t_body_start + 1, min(t1, t0 + 60)))

                    dt_arr = torch.arange(t1 - t0, device=device, dtype=h_emb.dtype)
                    w_exp = torch.exp(-dt_arr / EMB_DECAY_TAU_FRAMES_V8) * (0.15 + 0.85 * p_fr[t0:t1, ki])
                    w_exp = w_exp / (torch.sum(w_exp) + 1e-6)

                    h_exp35 = torch.sum(w_exp.unsqueeze(-1) * h_emb[t0:t1, ki], dim=0)
                    h_atk = torch.mean(h_emb[t0:t_atk_end, ki], dim=0)
                    h_body = torch.mean(h_emb[t_body_start:t_body_end, ki], dim=0)
                    h_atk_v = torch.mean(h1[t0:t_atk_end, ki], dim=0)

                    # Harmonic profile & tilt (exact L<->R-EVEN)
                    amp_n = torch.sum(w_exp.unsqueeze(-1) * amp1[t0:t1, ki], dim=0)
                    amp_sum = torch.sum(amp_n) + 1e-6
                    amp_norm = amp_n / amp_sum
                    h1_e = amp_n[1] + 1e-5
                    h24_e = torch.sum(amp_n[2:5]) + 1e-5
                    h58_e = torch.sum(amp_n[5:9]) + 1e-5
                    h_odd = amp_n[1] + amp_n[3] + amp_n[5] + amp_n[7] + 1e-5
                    h_even = amp_n[2] + amp_n[4] + amp_n[6] + amp_n[8] + 1e-5
                    bright_24 = torch.log(h24_e / h1_e) * 0.25
                    bright_58 = torch.log(h58_e / h1_e) * 0.25
                    odd_even_r = torch.log(h_odd / h_even) * 0.25
                    h_idx = torch.arange(N_HARM, device=device, dtype=h_emb.dtype)
                    harm_cent = torch.sum(h_idx * amp_norm) / float(N_HARM)
                    sub_ratio = amp_norm[0]
                    # Harmonic flatness across h1..h5 (waveshapers compress harmonic dynamic range!)
                    h15 = amp_norm[1:6] + 1e-5
                    harm_flat_15 = torch.exp(torch.mean(torch.log(h15))) / (torch.mean(h15) + 1e-5)

                    fl_s = torch.max(flux_pos_short[t0:t_atk_end, b0])
                    fl_m = torch.max(flux_pos_med[t0:t_atk_end, b0])
                    fl_neg = torch.mean(flux_neg_med[t_body_start:t_body_end, b0])
                    coh_atk = torch.mean(coh_med[t0:t_atk_end, b0])
                    coh_body = torch.mean(coh_med[t_body_start:t_body_end, b0])
                    u2_n = torch.mean(u2_med[t0:t_body_end, b0])
                    au1_n = torch.mean(abs_u1_med[t0:t_body_end, b0])
                    au3_n = torch.mean(abs_u3_med[t0:t_body_end, b0])
                    l_seg = log_s0_med[t0:t_body_end, b0]
                    mod_std = torch.std(l_seg, unbiased=False) if l_seg.numel() >= 3 else torch.zeros((), device=device)
                    fl_body_std = torch.std(flux_pos_med[t_body_start:t_body_end, b0], unbiased=False) if (t_body_end - t_body_start) >= 3 else torch.zeros((), device=device)
                    u2_std = torch.std(u2_med[t0:t_body_end, b0], unbiased=False) if (t_body_end - t0) >= 3 else torch.zeros((), device=device)

                    # Track-local inter-track envelope-ducking cues (`D-E129-5`, exact `c^0` & `L<->R`-EVEN!)
                    if has_other_tracks and (t_body_end - t_body_start) >= 6:
                        seg_s = log_s0_med[t_body_start:t_body_end, b0]
                        seg_fn = flux_neg_med[t_body_start:t_body_end, b0]
                        seg_oth = other_on_env[t_body_start:t_body_end]
                        m_hit = seg_oth > 0.15
                        m_quiet = ~m_hit
                        if bool(torch.any(m_hit).item()) and bool(torch.any(m_quiet).item()):
                            duck_dip_vals.append(torch.mean(seg_s[m_quiet]) - torch.mean(seg_s[m_hit]))
                        do = seg_oth - torch.mean(seg_oth)
                        df = seg_fn - torch.mean(seg_fn)
                        den_dc = torch.sqrt(torch.sum(do * do) * torch.sum(df * df))
                        if float(den_dc.item()) > 1e-5:
                            duck_corr_vals.append(torch.sum(do * df) / (den_dc + 1e-6))

                    s0_atk_db = torch.max(s0_db[t0:t_atk_end, ki])
                    s0_body_db = torch.mean(s0_db[t_body_start:t_body_end, ki])
                    s0_h4_atk_db = torch.max(s0_h4_db[t0:t_atk_end, ki])
                    s0_h4_body_db = torch.mean(s0_h4_db[t_body_start:t_body_end, ki])
                    note_s0_h4_atk_list.append(s0_h4_atk_db)
                    note_s0_h1_atk_list.append(s0_atk_db)
                    note_br24_list.append(bright_24)
                    note_fl_s_list.append(fl_s)

                    dur_s = max(0.04, float(ev["offset_s"]) - float(ev["onset_s"]))
                    log_dur = torch.tensor(math.log1p(dur_s), device=device, dtype=h_emb.dtype)
                    p_norm = float(pm - 60) / 36.0
                    p_pos = torch.tensor(
                        [p_norm, p_norm * p_norm, math.sin(math.pi * p_norm), math.cos(math.pi * p_norm)],
                        device=device, dtype=h_emb.dtype,
                    )
                    note_p_pos.append(p_pos)

                    ac_28 = torch.cat([
                        amp_norm,
                        torch.stack([bright_24, bright_58, odd_even_r, harm_cent, sub_ratio]),
                        torch.stack([fl_s, fl_m, fl_neg, coh_body]),
                        torch.stack([u2_n, au1_n, au3_n, mod_std]),
                        p_pos,
                        torch.stack([log_dur, (s0_atk_db - s0_body_db) * 0.05]),
                    ], dim=0)
                    note_core_raw_in.append(torch.cat([h_exp35, h_atk, h_body, ac_28], dim=0))
                    note_h2_body.append(torch.mean(h2[t0:t_body_end, ki], dim=0))
                    note_weights.append(torch.clamp(torch.mean(p_fr[t0:t_atk_end, ki]) + 0.15, 0.15, 1.15))

                    # Local pitch-bin spectral signal & sideband background
                    b_side_lo = max(0, b0 - 3)
                    b_side_hi = min(N_LOG_BINS_V8 - 1, b0 + 3)
                    b_sb1_lo = max(0, b0 - 1)
                    b_sb1_hi = min(N_LOG_BINS_V8 - 1, b0 + 1)
                    side_bg = 0.5 * (torch.mean(log_s0_med[t0:t_body_end, b_side_lo]) + torch.mean(log_s0_med[t0:t_body_end, b_side_hi]))
                    side_bg_atk = 0.5 * (torch.mean(log_s0_med[t0:t_atk_end, b_side_lo]) + torch.mean(log_s0_med[t0:t_atk_end, b_side_hi]))
                    peak_sig = torch.mean(log_s0_med[t0:t_body_end, b0])
                    peak_sig_atk = torch.mean(log_s0_med[t0:t_atk_end, b0])
                    harm_res_snr_n = peak_sig_atk - side_bg_atk
                    chorus_sb1 = 0.5 * (torch.mean(log_s0_med[t0:t_body_end, b_sb1_lo]) + torch.mean(log_s0_med[t0:t_body_end, b_sb1_hi])) - peak_sig

                    tt0 = min(T - 1, t1)
                    tt1 = min(T, tt0 + 45)
                    if self.use_hf_branch:
                        # Upgraded `9-D` attack-only `hf_gate_mlp` input (`D-E129-4(a)`)!
                        g_in_atk = torch.cat([
                            torch.mean(hf_tot_log[t0:t_atk_end], dim=0),
                            torch.mean(hf_flux_mean[t0:t_atk_end], dim=0),
                            torch.mean(active_poly_t[t0:t_atk_end], dim=0),
                            torch.mean(onset_crowd_t[t0:t_atk_end], dim=0),
                            torch.mean(hf_sm_mean[t0:t_atk_end], dim=0),
                            au1_n.unsqueeze(0),
                            pan_crowd_val.unsqueeze(0),
                            torch.mean(hf_ic_mean[t0:t_atk_end], dim=0),
                            harm_res_snr_n.unsqueeze(0),
                        ], dim=0)
                        note_g_in_atk.append(g_in_atk)
                        note_hf_spans.append((t0, t_atk_end, t_body_start, t_body_end, tt0, tt1))
                        hf_atk_s = torch.mean(hf_tot_log[t0:t_atk_end])
                        hf_fl_s = torch.max(hf_flux_mean[t0:t_atk_end])
                        hf_sm_n = torch.mean(hf_sm_mean[t0:t_body_end])
                    else:
                        hf_atk_s = torch.zeros((), device=device, dtype=h_emb.dtype)
                        hf_fl_s = torch.zeros((), device=device, dtype=h_emb.dtype)
                        hf_sm_n = torch.zeros((), device=device, dtype=h_emb.dtype)

                    # ---- 100% MIX-FREE PITCH-LOCALIZED INSERT FX CUES (`ins_54`, ZERO `hf_*` scalars!) ----
                    h2_b = min(N_LOG_BINS_V8 - 1, b0 + 36)
                    h3_b = min(N_LOG_BINS_V8 - 1, b0 + 57)
                    h4_b = min(N_LOG_BINS_V8 - 1, b0 + 72)
                    h5_b = min(N_LOG_BINS_V8 - 1, b0 + 84)
                    h6_b = min(N_LOG_BINS_V8 - 1, b0 + 93)
                    e_h2 = torch.mean(log_s0_med[t0:t_body_end, h2_b])
                    e_h3 = torch.mean(log_s0_med[t0:t_body_end, h3_b])
                    e_h4 = torch.mean(log_s0_med[t0:t_body_end, h4_b])
                    e_h5 = torch.mean(log_s0_med[t0:t_body_end, h5_b])
                    e_h6 = torch.mean(log_s0_med[t0:t_body_end, h6_b])
                    h2_side = 0.5 * (torch.mean(log_s0_med[t0:t_body_end, max(0, h2_b - 3)]) + torch.mean(log_s0_med[t0:t_body_end, min(N_LOG_BINS_V8 - 1, h2_b + 3)]))
                    h3_side = 0.5 * (torch.mean(log_s0_med[t0:t_body_end, max(0, h3_b - 3)]) + torch.mean(log_s0_med[t0:t_body_end, min(N_LOG_BINS_V8 - 1, h3_b + 3)]))
                    h4_side = 0.5 * (torch.mean(log_s0_med[t0:t_body_end, max(0, h4_b - 3)]) + torch.mean(log_s0_med[t0:t_body_end, min(N_LOG_BINS_V8 - 1, h4_b + 3)]))
                    # Odd, even, & order-invariant THD ratios at pitch `b0`
                    thd_tot = 0.25 * (e_h2 + e_h3 + e_h4 + e_h5) - peak_sig
                    thd_max23 = torch.maximum(e_h2, e_h3) - peak_sig
                    thd_odd = 0.5 * (e_h3 + e_h5) - peak_sig
                    thd_even = 0.5 * (e_h2 + e_h4) - peak_sig
                    crest_ins = (s0_atk_db - s0_body_db) * 0.05
                    fast_crest_ins = torch.max(log_s0_short[t0:t_atk_end, b0]) - peak_sig
                    au1_std = torch.std(abs_u1_med[t0:t_body_end, b0], unbiased=False) if (t_body_end - t0) >= 3 else torch.zeros((), device=device)
                    au3_std = torch.std(abs_u3_med[t0:t_body_end, b0], unbiased=False) if (t_body_end - t0) >= 3 else torch.zeros((), device=device)
                    u1_atk_ref = torch.mean(u1_med[t0:t_atk_end, b0])

                    # `16-D` localized echo & ping-pong taps across `(8, 12, 15, 18, 22, 26, 34, 42)` frames!
                    echo_taps: List[torch.Tensor] = []
                    for lg in (8, 12, 15, 18, 22, 26, 34, 42):
                        if t0 + lg + 2 < T:
                            fl_v = torch.max(flux_pos_short[t0 + lg - 2 : min(T, t0 + lg + 3), b0])
                            u1_lg = torch.mean(u1_med[t0 + lg - 1 : min(T, t0 + lg + 3), b0])
                            pp_flip = -(u1_atk_ref * u1_lg)
                            echo_taps.append(fl_v)
                            echo_taps.append(pp_flip)
                        else:
                            echo_taps.append(torch.zeros((), device=device, dtype=h_emb.dtype))
                            echo_taps.append(torch.zeros((), device=device, dtype=h_emb.dtype))

                    # `6-D` localized post-release tail strictly at track's own `b0`
                    loc_tail_taps = [
                        torch.mean(log_s0_med[min(T - 1, tt0 + d0) : min(T, tt0 + d0 + 6), b0]) - peak_sig
                        for d0 in (2, 8, 16, 26)
                    ]
                    loc_tail_u2_d = torch.mean(u2_long[tt0:tt1, b0]) - u2_n
                    loc_tail_coh_d = torch.mean(coh_long[tt0:tt1, b0]) - coh_body

                    ins_54 = torch.cat([
                        torch.stack([
                            bright_24, bright_58, odd_even_r, harm_cent, sub_ratio, harm_flat_15,
                            peak_sig - side_bg, e_h2 - peak_sig, e_h3 - peak_sig, e_h4 - peak_sig,
                            e_h5 - peak_sig, e_h6 - peak_sig, thd_tot, thd_max23, thd_odd, thd_even,
                            e_h2 - h2_side, e_h3 - h3_side, e_h4 - h4_side,
                            crest_ins, fast_crest_ins, chorus_sb1, fl_body_std,
                            u2_n, 1.0 - u2_n, u2_std, au1_n, au1_std, au3_n, au3_std,
                            mod_std, coh_body,
                        ]),  # 32
                        torch.stack(echo_taps),                                      # 16
                        torch.stack(loc_tail_taps + [loc_tail_u2_d, loc_tail_coh_d]),  # 6
                    ], dim=0)
                    note_ins_cues.append(ins_54)

                    # ---- Shared-Bus Post-Release Tail & Dynamics Features (`bus_54` + 2 track-dyn + 2 ducking = `bus_58`) ----
                    tt_early = min(T, tt0 + 15)
                    tt_late = min(T, tt0 + 35)
                    h2_tail = torch.mean(h2[tt0:tt1, ki], dim=0)
                    e_tail_early = torch.mean(log_s0_med[tt0:tt_early, b0])
                    e_tail_late = torch.mean(log_s0_med[tt_early:tt_late, b0]) if tt_late > tt_early else e_tail_early
                    e_tail_side_early = 0.5 * (
                        torch.mean(log_s0_med[tt0:tt_early, b_side_lo]) + torch.mean(log_s0_med[tt0:tt_early, b_side_hi])
                    )
                    e_tail_side_late = 0.5 * (
                        torch.mean(log_s0_med[tt_early:tt_late, b_side_lo]) + torch.mean(log_s0_med[tt_early:tt_late, b_side_hi])
                    ) if tt_late > tt_early else e_tail_side_early
                    coh_tail = torch.mean(coh_long[tt0:tt1, b0])
                    u2_tail = torch.mean(u2_long[tt0:tt1, b0])
                    u2_tail_side = 0.5 * (
                        torch.mean(u2_long[tt0:tt1, b_side_lo]) + torch.mean(u2_long[tt0:tt1, b_side_hi])
                    )
                    bb_atk = torch.mean(log_s0_med[t0:t_atk_end, :])
                    bb_body = torch.mean(log_s0_med[t_body_start:t_body_end, :])
                    bb_tail_e = torch.mean(log_s0_med[tt0:tt_early, :])
                    bb_tail_l = torch.mean(log_s0_med[tt_early:tt_late, :]) if tt_late > tt_early else bb_tail_e
                    bb_u2_tail = torch.mean(u2_long[tt0:tt1, :])
                    bb_coh_tail = torch.mean(coh_long[tt0:tt1, :])
                    bb_au1_tail = torch.mean(abs_u1_med[tt0:tt1, :])
                    bb_au3_tail = torch.mean(abs_u3_med[tt0:tt1, :])
                    crest_local = (s0_atk_db - s0_body_db) * 0.05
                    crest_bb = bb_atk - bb_body
                    tail_ratio = e_tail_early / (peak_sig + 1e-4)
                    tail_side_ratio = e_tail_side_early / (peak_sig + 1e-4)
                    tail_decay = e_tail_early - e_tail_late
                    side_decay = e_tail_side_early - e_tail_side_late
                    hf_tail_sm = torch.mean(hf_sm_mean[tt0:tt1])
                    hf_tail_ic = torch.mean(hf_ic_mean[tt0:tt1])
                    hf_tail_tot = torch.mean(hf_tot_log[tt0:tt1])
                    bus_decay_8 = [
                        0.5 * (
                            torch.mean(log_s0_med[min(T - 1, tt0 + d0) : min(T, tt0 + d0 + 8), :])
                            + 0.5 * (
                                torch.mean(log_s0_med[min(T - 1, tt0 + d0) : min(T, tt0 + d0 + 8), b_side_lo])
                                + torch.mean(log_s0_med[min(T - 1, tt0 + d0) : min(T, tt0 + d0 + 8), b_side_hi])
                            )
                        )
                        for d0 in (4, 12, 20, 30, 42, 54, 68, 82)
                    ]
                    bus_54 = torch.cat([
                        torch.stack([
                            e_tail_early, e_tail_late, tail_decay, e_tail_side_early, e_tail_side_late, side_decay,
                            tail_ratio, tail_side_ratio, e_tail_early - e_tail_side_early,
                            coh_atk, coh_body, coh_tail, coh_body - coh_tail,
                            u2_n, u2_tail, u2_tail_side, u2_n - u2_tail,
                            bb_atk, bb_body, bb_tail_e, bb_tail_l, bb_tail_e - bb_tail_l,
                            bb_u2_tail, bb_coh_tail, bb_au1_tail, bb_au3_tail,
                            crest_local, crest_bb, fl_s, fl_m, fl_neg,
                            hf_tail_sm, hf_tail_ic, hf_tail_tot,
                            global_hf_sm[0], global_hf_ic[0] - global_hf_tot[0],
                            bb_pocket_95_20, bb_pocket_95_50, bb_crest_99_rms, bb_std_db, bb_diff_db,
                            hf_tail_sm - hf_sm_n,
                            bbs_top_995_75, bbs_top_99_70, bbs_top_95_75, bbs_pump_corr,
                        ]),  # 46 (indices 34..40 & 42..45 are the 11 clip-global scalars!)
                        torch.stack(bus_decay_8),  # 8
                    ], dim=0)
                    note_bus_h2.append(h2_tail)
                    note_bus_cues.append(bus_54)

                    note_atk_h_raw.append(h_atk_v)
                    poly_on = torch.mean(active_poly_t[t0:t_atk_end])
                    vel_cues = torch.stack([
                        s0_atk_db * 0.05, s0_body_db * 0.05,
                        s0_h4_atk_db * 0.05, s0_h4_body_db * 0.05,
                        bright_24, bright_58, harm_cent, odd_even_r,
                        fl_s, fl_m, hf_atk_s, hf_fl_s, crest_local,
                        torch.tensor(p_norm, device=device, dtype=h_emb.dtype),
                        torch.tensor(p_norm * p_norm, device=device, dtype=h_emb.dtype),
                        log_dur, poly_on,
                    ])  # (17,)
                    note_vel_raw.append(vel_cues)

                    env_12 = torch.stack([
                        fl_s, fl_m, fl_neg, crest_local,
                        bright_24, bright_58, odd_even_r, harm_cent,
                        coh_atk, coh_body, mod_std, hf_fl_s,
                    ])
                    note_env_cues.append(env_12)

                w_trk = torch.stack(note_weights, dim=0)
                w_trk = w_trk / (torch.sum(w_trk) + 1e-6)
                core_in_mat = torch.stack(note_core_raw_in, dim=0)
                h2_trk = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_h2_body, dim=0), dim=0)
                ins_c_trk = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_ins_cues, dim=0), dim=0)
                bus_c_54 = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_bus_cues, dim=0), dim=0)

                s0_h4_atk_vec = torch.stack(note_s0_h4_atk_list, dim=0)
                s0_h1_atk_vec = torch.stack(note_s0_h1_atk_list, dim=0)
                br24_vec = torch.stack(note_br24_list, dim=0)
                fl_s_vec = torch.stack(note_fl_s_list, dim=0)
                p_pos_mat = torch.stack(note_p_pos, dim=0)  # (N_n, 4)

                s0_std_trk = torch.std(s0_h4_atk_vec, unbiased=False) * 0.05 if s0_h4_atk_vec.numel() >= 2 else torch.zeros((), device=device)
                br_std_trk = torch.std(br24_vec, unbiased=False) if br24_vec.numel() >= 2 else torch.zeros((), device=device)
                comp_ratio_cue = s0_std_trk / (br_std_trk + 0.15)
                duck_dip_trk = torch.mean(torch.stack(duck_dip_vals)) if duck_dip_vals else torch.zeros((), device=device, dtype=h_emb.dtype)
                duck_corr_trk = torch.mean(torch.stack(duck_corr_vals)) if duck_corr_vals else torch.zeros((), device=device, dtype=h_emb.dtype)
                bus_c_58 = torch.cat([bus_c_54, torch.stack([s0_std_trk, comp_ratio_cue, duck_dip_trk, duck_corr_trk])], dim=0)
                if ablate_bus_global:
                    bus_c_58 = bus_c_58.clone()
                    for gi in BUS_GLOBAL_SCALAR_IDXS:
                        bus_c_58[gi] = 0.0

                bus_h2_trk = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_bus_h2, dim=0), dim=0)
                atk_h_mat = torch.stack(note_atk_h_raw, dim=0)
                V_raw = torch.stack(note_vel_raw, dim=0)
                V_dyn_c = V_raw[:, :13] - torch.mean(V_raw[:, :13], dim=0, keepdim=True)
                env_trk = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_env_cues, dim=0), dim=0)
                g_in_mat = torch.stack(note_g_in_atk, dim=0) if self.use_hf_branch else None

            # ---- Learnable Step 3 Heads ----
            C_mat = self.note_core_proj(core_in_mat)
            c_trk = torch.sum(w_trk.unsqueeze(-1) * C_mat, dim=0)

            # HEAD 1: `e_timbre_dry_64` — STRICTLY ATTACK-ONLY (`0..80 ms`, `64-D`) `4-18 kHz` (`D-E129-4(a)`!)
            if self.use_hf_branch and self.hf_gate_mlp is not None:
                assert g_in_mat is not None
                G_hf = self.hf_gate_mlp(g_in_mat)  # (N_n, 64)
                hf_atk_mat = torch.stack([torch.mean(hf_lat[s[0]:s[1]], dim=0) for s in note_hf_spans], dim=0)
                hf_body_mat = torch.stack([torch.mean(hf_lat[s[2]:s[3]], dim=0) for s in note_hf_spans], dim=0)
                hf_tail_mat = torch.stack([torch.mean(hf_lat[s[4]:s[5]], dim=0) for s in note_hf_spans], dim=0)
                hf_atk_trk = torch.sum(w_trk.unsqueeze(-1) * (G_hf * hf_atk_mat), dim=0)  # (64,)
                bus_hf_body = torch.sum(w_trk.unsqueeze(-1) * hf_body_mat, dim=0)         # (64,)
                bus_hf_tail = torch.sum(w_trk.unsqueeze(-1) * hf_tail_mat, dim=0)         # (64,)
                bus_hf_h: Optional[torch.Tensor] = torch.cat([bus_hf_body, bus_hf_tail], dim=0)  # (128,)
                timbre_in = torch.cat([c_trk, hf_atk_trk], dim=0)  # (320,) — ZERO `hf_body`!
            else:
                bus_hf_h = None
                timbre_in = c_trk

            e_t = F.normalize(self.timbre_net(timbre_in), p=2.0, dim=-1, eps=1e-6)
            e_timbre_list.append(e_t)

            # Training-time GRL FX adversary from `6.0 * e_timbre_dry_64`
            if grl_lambda > 0.0:
                adv_h = self.adv_fx_from_timbre(6.0 * grad_reverse(e_t, grl_lambda))
            else:
                adv_h = self.adv_fx_from_timbre(6.0 * e_t.detach())
            adv_out_list.append({
                "insert_logits": self.adv_insert_cls(adv_h),
                "bus_logits": self.adv_bus_cls(adv_h),
                "rt60_norm": self.adv_rt60_reg(adv_h).squeeze(-1),
                "drive_norm": self.adv_drive_reg(adv_h).squeeze(-1),
            })

            # Local insert representation (strictly pitch-localized, ZERO `hf_*` -> Pass 2 contrast below!)
            ins_phys_h = self.ins_phys_proj(ins_c_trk)  # (128,)
            ins_core_h = self.ins_core_proj(h2_trk)     # (64,)
            ins_loc_list.append(torch.cat([ins_phys_h, ins_core_h], dim=0))  # (192,)

            # HEAD 3: `e_fx_bus_16` (receives `hf_body + hf_tail` + ducking cues `bus_58`)
            bus_phys_h = self.bus_phys_proj(bus_c_58)
            bus_core_h = self.bus_core_proj(bus_h2_trk)
            if self.use_hf_branch and bus_hf_h is not None:
                bus_trk_in = torch.cat([bus_phys_h, bus_core_h, bus_hf_h], dim=0)
            else:
                bus_trk_in = torch.cat([bus_phys_h, bus_core_h], dim=0)
            e_bus = F.normalize(self.fx_bus_net(bus_trk_in), p=2.0, dim=-1, eps=1e-6)
            e_bus_list.append(e_bus)
            e_bus_s = 6.0 * e_bus
            bus_cls_list.append(self.fx_bus_cls(e_bus_s))
            bus_rt60_list.append(self.fx_bus_rt60(e_bus_s))
            bus_comp_list.append(self.fx_bus_comp(e_bus_s))
            bus_wet_list.append(self.fx_bus_wet_flag(e_bus_s))

            # HEAD 4: Within-Track Relative Velocity with `b_reg(pitch, e_t)` + Bounded Output + Dual Abstention
            N_n = int(V_raw.shape[0])
            et_hint = e_t.detach().unsqueeze(0).expand(N_n, -1)
            bus_hint = e_bus.detach().unsqueeze(0).expand(N_n, -1)

            # Exact `0.0`-symmetric pitch+timbre loudness baseline `b_reg(pitch, e_t)` (`D-E129-4(c)`)
            b_reg = 12.0 * torch.tanh(self.vel_reg_base_mlp(torch.cat([p_pos_mat, et_hint], dim=-1)))  # (N_n, 2)
            s0_h4_deb = s0_h4_atk_vec - b_reg[:, 0]
            s0_h1_deb = s0_h1_atk_vec - b_reg[:, 1]
            s0_h4_deb_c = s0_h4_deb - torch.mean(s0_h4_deb)
            s0_h1_deb_c = s0_h1_deb - torch.mean(s0_h1_deb)
            vel_s0_deb_c_list.append(s0_h4_deb_c)

            V_phys_32 = torch.cat([
                V_raw,
                V_dyn_c,
                torch.stack([s0_h4_deb_c * 0.05, s0_h1_deb_c * 0.05], dim=-1),
            ], dim=-1)  # (N_n, 32)
            H_atk = self.vel_h_proj(atk_h_mat)
            H_atk_c = H_atk - torch.mean(H_atk, dim=0, keepdim=True)
            vel_phys_h = self.vel_phys_proj(V_phys_32)
            vel_in = torch.cat([H_atk, H_atk_c, vel_phys_h, et_hint, bus_hint], dim=-1)  # (N_n, 272)
            v_tok = self.vel_in_proj(vel_in).unsqueeze(0)
            v_ctx = self.vel_ctx(v_tok)[0]

            slopes = F.softplus(self.vel_slope_mlp(torch.cat([e_t.detach(), e_bus.detach()], dim=0))) * 1.5
            # Bounded rescaled residual (`48.0 * tanh(x * 0.25)` -> eliminates `42.43` gradient explosion!)
            v_res = 48.0 * torch.tanh(self.vel_rel_out(v_ctx).squeeze(-1) * 0.25)
            v_rel_raw = slopes[0] * s0_h4_deb_c + slopes[1] * s0_h1_deb_c + v_res
            v_rel = v_rel_raw - torch.mean(v_rel_raw)
            v_abs = 64.0 + 52.0 * torch.tanh(self.vel_abs_out(v_ctx).squeeze(-1) * 0.25)
            vel_rel_list.append(v_rel)
            vel_abs_list.append(v_abs)

            # Dual-Factor Abstention (`C6`):
            # Factor 1 (`timbre_flat_prior`): timbre-only (`1.0` = inherently flat organ/harpsichord/flat)
            v_flat_logit = self.vel_flat_prior_head(torch.cat([e_t.detach(), env_trk], dim=0))
            vel_flat_prior_list.append(v_flat_logit)
            vel_id_list.append(-v_flat_logit)  # backward-compatible `vel_identifiable_logit` (`+` = responsive)

            # Factor 2 (`clip_dyn_excitation`): within-clip debiased dynamic acoustic spread (`exact c^0 & L<->R-EVEN`!)
            if N_n >= 2:
                q75_d = torch.quantile(s0_h4_deb_c.detach(), 0.75)
                q25_d = torch.quantile(s0_h4_deb_c.detach(), 0.25)
                dyn_6 = torch.stack([
                    torch.std(s0_h4_deb_c.detach(), unbiased=False) * 0.1,
                    (q75_d - q25_d) * 0.1,
                    (torch.max(s0_h4_deb_c.detach()) - torch.min(s0_h4_deb_c.detach())) * 0.05,
                    torch.std(br24_vec, unbiased=False),
                    torch.std(fl_s_vec, unbiased=False),
                    torch.std(v_rel.detach(), unbiased=False) * 0.05,
                ])
            else:
                dyn_6 = torch.zeros(6, device=device, dtype=h_emb.dtype)
            vel_clip_dyn_list.append(self.vel_clip_dyn_head(dyn_6))

        # ---- Pass 2: HEAD 2 `e_fx_insert_16` with Cross-Track Contrast & `K = 1` Survival (`C3`!) ----
        valid_locs = [x for x in ins_loc_list if x is not None]
        n_valid_ins = len(valid_locs)
        if n_valid_ins >= 2:
            ins_mean = torch.mean(torch.stack(valid_locs, dim=0), dim=0)
            is_multi_t = torch.ones(1, device=device, dtype=h_emb.dtype)
        else:
            ins_mean = None
            is_multi_t = torch.zeros(1, device=device, dtype=h_emb.dtype)

        e_ins_list: List[torch.Tensor] = []
        ins_cls_list: List[torch.Tensor] = []
        ins_drv_list: List[torch.Tensor] = []
        ins_mod_list: List[torch.Tensor] = []
        for loc in ins_loc_list:
            if loc is None:
                e_ins_list.append(torch.zeros(self.d_fx, device=device))
                ins_cls_list.append(torch.zeros(len(INSERT_FX_CLASSES), device=device))
                ins_drv_list.append(torch.zeros(1, device=device))
                ins_mod_list.append(torch.zeros(1, device=device))
                continue
            if ins_mean is not None:
                loc_diff = loc - ins_mean
            else:
                loc_diff = torch.zeros_like(loc)
            ins_in = torch.cat([loc, loc_diff, is_multi_t], dim=0)  # (385,)
            e_ins = F.normalize(self.fx_insert_net(ins_in), p=2.0, dim=-1, eps=1e-6)
            e_ins_list.append(e_ins)
            e_ins_s = 6.0 * e_ins
            ins_cls_list.append(self.fx_insert_cls(e_ins_s))
            ins_drv_list.append(self.fx_insert_drive(e_ins_s))
            ins_mod_list.append(torch.sigmoid(self.fx_insert_mod(e_ins_s)))

        return {
            "e_timbre_dry": e_timbre_list,
            "e_fx_insert": e_ins_list,
            "e_fx_bus": e_bus_list,
            "insert_fam_logits": ins_cls_list,
            "insert_drive_norm": ins_drv_list,
            "insert_mod_pred": ins_mod_list,
            "bus_fam_logits": bus_cls_list,
            "bus_rt60_norm": bus_rt60_list,
            "bus_comp_logit": bus_comp_list,
            "bus_wet_logit": bus_wet_list,
            "adv_out": adv_out_list,
            "vel_rel_preds": vel_rel_list,
            "vel_abs_preds": vel_abs_list,
            "vel_id_logits": vel_id_list,
            "vel_flat_prior_logits": vel_flat_prior_list,
            "vel_clip_dyn_logits": vel_clip_dyn_list,
            "vel_s0_h4_deb_c": vel_s0_deb_c_list,
        }


def run_step3_adj_model_selftest(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Verify exact IEEE-754 `0.0` frozen-core, `c^0`, `L<->R` (on BOTH `K=1` & `K=2` + `ablate_bus_global`), & Parseval."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StereoHarmNetV8Step3Adj(EXPECTED_STAGE3_2A_CORE_PATH, use_hf_branch=True).to(dev).eval()
    pcounts = model.count_params()
    pgroups = model.param_groups_for_per_head_clip()
    group_counts = {k: sum(p.numel() for p in v) for k, v in pgroups.items()}
    assert model.core_ckpt_sha256.startswith(EXPECTED_STAGE3_2A_CORE_SHA_PREFIX)

    standalone = StereoHarmNetV8Core(d_model=256, n_heads=8, use_sym_conv=True).to(dev).eval()
    sd = torch.load(str(EXPECTED_STAGE3_2A_CORE_PATH), map_location="cpu", weights_only=False)
    standalone.load_state_dict(sd.get("model_state", sd.get("model_state_dict", sd)), strict=True)

    t = np.arange(int(2.2 * SR_DEFAULT), dtype=np.float32) / float(SR_DEFAULT)
    w_l = 0.25 * np.sin(2.0 * math.pi * 220.0 * t) + 0.12 * np.sin(2.0 * math.pi * 5500.0 * t)
    w_r = 0.15 * np.sin(2.0 * math.pi * 330.0 * t + 0.4) + 0.08 * np.sin(2.0 * math.pi * 8800.0 * t)
    wav = np.stack([w_l, w_r], axis=-1).astype(np.float32)
    wt = torch.from_numpy(wav).to(dev)
    tracks_k2 = [
        [
            {"pitch_midi": 57, "onset_s": 0.10, "offset_s": 0.80},
            {"pitch_midi": 64, "onset_s": 0.90, "offset_s": 1.60},
        ],
        [
            {"pitch_midi": 48, "onset_s": 0.25, "offset_s": 1.05},
            {"pitch_midi": 55, "onset_s": 1.15, "offset_s": 1.90},
        ],
    ]
    tracks_k1 = [tracks_k2[0]]

    with torch.no_grad():
        ref_out = standalone(wt.unsqueeze(0))
        b_ref = model.extract_frozen_core_frame_bundle(wt)
        core_diffs = {
            k: float(torch.max(torch.abs(ref_out[k][0] - b_ref[k])).item())
            for k in ("onset_logit", "offset_logit", "frame_logit", "track_emb")
        }
        assert max(core_diffs.values()) == 0.0, f"Frozen core parity FAILED: {core_diffs}"

        b_half = model.extract_frozen_core_frame_bundle(wt * 0.5)
        b_dbl = model.extract_frozen_core_frame_bundle(wt * 2.0)
        b_swap = model.extract_frozen_core_frame_bundle(torch.flip(wt, dims=[-1]))

        keys = (
            "e_timbre_dry", "e_fx_insert", "e_fx_bus",
            "vel_rel_preds", "vel_abs_preds", "vel_flat_prior_logits", "vel_clip_dyn_logits",
        )

        def _max_diff(trks: Sequence[Sequence[Dict[str, Any]]], abl: bool) -> Dict[str, Dict[str, float]]:
            o0 = model.forward_step3_on_tracks(b_ref, trks, ablate_bus_global=abl)
            oh = model.forward_step3_on_tracks(b_half, trks, ablate_bus_global=abl)
            od = model.forward_step3_on_tracks(b_dbl, trks, ablate_bus_global=abl)
            osw = model.forward_step3_on_tracks(b_swap, trks, ablate_bus_global=abl)
            return {
                "c0_half": {k: max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(o0[k], oh[k])) for k in keys},
                "c0_dbl": {k: max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(o0[k], od[k])) for k in keys},
                "lr_swap": {k: max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(o0[k], osw[k])) for k in keys},
            }

        sym_k1 = _max_diff(tracks_k1, abl=False)
        sym_k2 = _max_diff(tracks_k2, abl=False)
        sym_k2_noglob = _max_diff(tracks_k2, abl=True)

        # Verify K=1 survival (non-zero e_fx_insert norm)
        o_k1 = model.forward_step3_on_tracks(b_ref, tracks_k1)
        k1_ins_norm = float(torch.linalg.norm(o_k1["e_fx_insert"][0]).item())
        assert abs(k1_ins_norm - 1.0) < 1e-4, f"K=1 e_fx_insert collapsed: norm={k1_ins_norm}"

        b_sil = model.extract_frozen_core_frame_bundle(torch.zeros_like(wt))
        out_sil = model.forward_step3_on_tracks(b_sil, tracks_k2)
        sil_empty = (len(out_sil["e_timbre_dry"]) == 0)

        s0_vals: Dict[int, float] = {}
        t_s = np.arange(int(1.2 * SR_DEFAULT), dtype=np.float32) / float(SR_DEFAULT)
        for pm in (21, 32, 33, 47, 48, 60, 84):
            f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
            sn = 0.25 * np.sin(2.0 * math.pi * f0 * t_s).astype(np.float32)
            ws = torch.from_numpy(np.stack([sn, sn], axis=-1)).to(dev)
            bs = model.extract_frozen_core_frame_bundle(ws)
            s0_vals[pm] = float(torch.median(bs["s0_db_key"][40:80, pm - MIDI_LO_V8]).item())

    return {
        "core_sha256": model.core_ckpt_sha256,
        "params": pcounts,
        "per_head_param_counts": group_counts,
        "frozen_core_max_diff": core_diffs,
        "sym_k1": sym_k1,
        "sym_k2": sym_k2,
        "sym_k2_ablate_bus_global": sym_k2_noglob,
        "k1_ins_l2_norm": round(k1_ins_norm, 6),
        "digital_silence_clean": sil_empty,
        "s0_step_32_33_db": round(abs(s0_vals[33] - s0_vals[32]), 5),
        "s0_step_47_48_db": round(abs(s0_vals[48] - s0_vals[47]), 5),
        "s0_max_spread_db": round(max(s0_vals.values()) - min(s0_vals.values()), 5),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_step3_adj_model_selftest(), indent=2))
