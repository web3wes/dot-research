#!/usr/bin/env python3
"""Tier 2 B4 Architecture (`StereoHarmNetV7Tier2`):
Controlled 1-factor architectural upgrades built cleanly atop frozen `StereoHarmNetV7Universal`
(`b4_sepfree_6b`, 0 mutations to `R71-Branch-G/branch/studies/G06_*`, 57/57 pins untouched):

  1. Arm 1 (`use_ewald_nope=True, use_zeeman_loop=False`):
     Per-pitch (`K=88` preserved, zero pitch pooling) temporal `CausalEwaldAudioAttention`
     (near-field rotary + passive Gilbert far-field + near-undamped `NoPE` `raw_gamma0=-9.0`
     tonic/motif heads) spliced as zero-init residuals after Pass-1 and Pass-2 axial blocks.
     Runs on a learned `40 ms` (`stride=4`) strided Conv1d branch coexisting with the unaltered
     full-`10 ms` `AxialPitchTimeBlockV31` trunk so VRAM stays `<< 4.5 GB` and training speed stays fast.
     Preserves exact `0.0` `c^0` gain & `L <-> R` swap symmetries.

  2. Arm 2 (`use_ewald_nope=True, use_zeeman_loop=True`):
     Stacks a Zeeman-anchored Huginn recurrent-depth pitch refinement loop (`ZeemanHuginnAudioLoop`)
     atop Pass-2 across all `K=88` pitches per frame, with an 88-key pitch-attention + GELU
     harmonic-disentangler body anchored strictly to the Pass-1+residual physical premise `S0`
     via `conformal_mobius_step(v_max=0.35)` + randomized detached pre-loops (`r_pre_max=2, r_bptt=2`),
     gated by a zero-init output projection so Epoch 0 is bit-exact with Arm 1 (`max_diff == 0.0`).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

sys.dont_write_bytecode = True

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
_R71 = (
    DOT_ROOT / "research" / "studies"
    if (DOT_ROOT / "research" / "studies").is_dir()
    else DOT_ROOT / "R71-Branch-G" / "branch" / "studies"
)
for _d in (
    ASS_ROOT,
    _R71 / "G06_H1_v7_real_stems_universal",
    _R71 / "G06_H1_v6_universal_leap",
    _R71 / "G06_H1_v5_offline_leap",
    _R71 / "G06_H1_v31_clean_bridge",
):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from h1_v7_model import (
    BINS_PER_SEMITONE,
    N_KEYS,
    SR_DEFAULT,
    StereoHarmNetV7Universal,
    _compute_v7_multiscale_slopes,
    _shift_pitch_tensor,
    gather_harmonic_stack_v31,
)
from tier2_spinor_audio_blocks import (
    CausalEwaldAudioAttention,
    ZeemanHuginnAudioLoop,
)


class PerPitchEwaldNoPEResidual(nn.Module):
    """Per-pitch (`K=88`, zero pitch pooling) bidirectional Ewald + Passive Gilbert + NoPE temporal residual.

    Coexists alongside the unaltered `10 ms` `AxialPitchTimeBlockV31` trunk via a learned
    `stride=4` (`40 ms`) strided Conv1d -> bidirectional Ewald+NoPE -> linear-upsample residual
    whose output projection is zero-initialized (`Epoch 0` bit-exact with pretrained `b4_sepfree_6b`).
    """

    def __init__(
        self,
        d_model: int = 256,
        d_ewald: int = 64,
        n_heads: int = 4,
        near_radius: int = 12,
        n_nope_heads: int = 2,
        stride: int = 4,
    ) -> None:
        super().__init__()
        self.stride = max(1, int(stride))
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_ewald, bias=False)
        self.down_conv = nn.Conv1d(
            d_ewald, d_ewald, kernel_size=self.stride + 1, stride=self.stride,
            padding=self.stride // 2, groups=d_ewald, bias=False,
        )
        self.ewald_fwd = CausalEwaldAudioAttention(
            dim=d_ewald,
            n_heads=n_heads,
            near_radius=near_radius,
            n_nope_heads=n_nope_heads,
            alpha_gilbert=0.08,
        )
        self.ewald_bwd = CausalEwaldAudioAttention(
            dim=d_ewald,
            n_heads=n_heads,
            near_radius=near_radius,
            n_nope_heads=n_nope_heads,
            alpha_gilbert=0.08,
        )
        self.out_proj = nn.Linear(d_ewald, d_model, bias=False)
        # Strict zero-init so Epoch 0 output is bit-identical to pretrained `b4_sepfree_6b`!
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, K, D) — strictly L <-> R EVEN and c^0 gain-invariant!
        B, T, K, D = x.shape
        h = self.in_proj(self.norm(x))                           # (B, T, K, d_ewald)
        hc = h.permute(0, 2, 3, 1).reshape(B * K, -1, T)         # (B*K, d_ewald, T)
        hs = self.down_conv(hc).transpose(1, 2).contiguous()     # (B*K, T_s, d_ewald)
        y_f = self.ewald_fwd(hs, causal=True)
        y_b = torch.flip(self.ewald_bwd(torch.flip(hs, dims=[1]), causal=True), dims=[1])
        y_s = (0.5 * (y_f + y_b)).transpose(1, 2)                # (B*K, d_ewald, T_s)
        y_up = F.interpolate(y_s, size=T, mode="linear", align_corners=False)
        y = y_up.view(B, K, -1, T).permute(0, 3, 1, 2)           # (B, T, K, d_ewald)
        return x + self.out_proj(y)


class _PitchHarmonicLoopBody(nn.Module):
    """88-key pitch self-attention + FFN body invoked inside `ZeemanHuginnAudioLoop`."""

    def __init__(self, dim: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B*T, K=88, dim)
        h = self.norm1(u)
        a, _ = self.attn(h, h, h, need_weights=False)
        u2 = u + a
        return a + self.ffn(self.norm2(u2))


class PitchZeemanHuginnRefiner(nn.Module):
    """Pass-2 Zeeman-anchored Huginn recurrent-depth harmonic disentangler across all `K=88` pitches."""

    def __init__(
        self,
        d_model: int = 256,
        d_loop: int = 128,
        n_heads: int = 4,
        r_pre_max: int = 2,
        r_bptt: int = 2,
        r_eval: int = 4,
    ) -> None:
        super().__init__()
        self.r_eval = int(r_eval)
        self.norm_in = nn.LayerNorm(d_model)
        self.norm_s0 = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_loop, bias=False)
        self.s0_proj = nn.Linear(d_model, d_loop, bias=False)
        body = _PitchHarmonicLoopBody(dim=d_loop, n_heads=n_heads)
        self.loop = ZeemanHuginnAudioLoop(
            body=body,
            dim=d_loop,
            lambda_anc=0.55,
            r_pre_max=int(r_pre_max),
            r_bptt=int(r_bptt),
            v_max=0.35,
        )
        self.out_proj = nn.Linear(d_loop, d_model, bias=False)
        # Strict zero-init so Epoch 0 output is bit-identical to Arm 1!
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x2: torch.Tensor, s0_anchor: torch.Tensor, *, n_steps: Optional[int] = None) -> torch.Tensor:
        # x2, s0_anchor: (B, T, K=88, D=256) — strictly L <-> R EVEN and c^0 gain-invariant!
        B, T, K, D = x2.shape
        u = self.in_proj(self.norm_in(x2)).reshape(B * T, K, -1)
        s0 = self.s0_proj(self.norm_s0(s0_anchor)).reshape(B * T, K, -1)
        # Fused premise `s0 + 0.5 * u` anchored inside spherical cap by ZeemanHuginnAudioLoop
        steps_arg = n_steps if n_steps is not None else (None if self.training else self.r_eval)
        y_unit, _ = self.loop(s0 + 0.5 * u, n_steps=steps_arg)
        y = y_unit.view(B, T, K, -1)
        return x2 + self.out_proj(y)


class StereoHarmNetV7Tier2(StereoHarmNetV7Universal):
    """`H1 v7` + Controlled Tier 2 Modules (`CausalEwald + NoPE` and/or `ZeemanHuginnAudioLoop`)."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_emb_sym: int = 16,
        n_emb_anti: int = 12,
        sr: int = SR_DEFAULT,
        *,
        use_ewald_nope: bool = True,
        use_zeeman_loop: bool = False,
        d_ewald: int = 64,
        ewald_heads: int = 4,
        ewald_near_radius: int = 12,
        ewald_stride: int = 4,
        d_zeeman: int = 128,
        zeeman_heads: int = 4,
        zeeman_r_eval: int = 4,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            n_emb_sym=n_emb_sym,
            n_emb_anti=n_emb_anti,
            sr=sr,
        )
        self.use_ewald_nope = bool(use_ewald_nope)
        self.use_zeeman_loop = bool(use_zeeman_loop)
        self.tier2_cfg: Dict[str, Any] = {
            "use_ewald_nope": self.use_ewald_nope,
            "use_zeeman_loop": self.use_zeeman_loop,
            "d_ewald": int(d_ewald),
            "ewald_heads": int(ewald_heads),
            "ewald_near_radius": int(ewald_near_radius),
            "ewald_stride": int(ewald_stride),
            "d_zeeman": int(d_zeeman),
            "zeeman_heads": int(zeeman_heads),
            "zeeman_r_eval": int(zeeman_r_eval),
        }
        if self.use_ewald_nope:
            self.ewald_p1 = PerPitchEwaldNoPEResidual(
                d_model=d_model,
                d_ewald=d_ewald,
                n_heads=ewald_heads,
                near_radius=ewald_near_radius,
                n_nope_heads=max(1, ewald_heads // 2),
                stride=ewald_stride,
            )
            self.ewald_p2 = PerPitchEwaldNoPEResidual(
                d_model=d_model,
                d_ewald=d_ewald,
                n_heads=ewald_heads,
                near_radius=ewald_near_radius,
                n_nope_heads=max(1, ewald_heads // 2),
                stride=ewald_stride,
            )
        if self.use_zeeman_loop:
            self.zeeman_p2 = PitchZeemanHuginnRefiner(
                d_model=d_model,
                d_loop=d_zeeman,
                n_heads=zeeman_heads,
                r_pre_max=2,
                r_bptt=2,
                r_eval=zeeman_r_eval,
            )

    def tier2_parameter_names(self) -> set[str]:
        return {
            n for n, _ in self.named_parameters()
            if n.startswith(("ewald_p1.", "ewald_p2.", "zeeman_p2."))
        }

    def forward_features(self, x_sym: torch.Tensor, x_anti: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_slopes = _compute_v7_multiscale_slopes(x_sym)
        x_sym_ext = torch.cat([x_sym, x_slopes], dim=1)

        h_sym = gather_harmonic_stack_v31(x_sym_ext)
        h_anti = gather_harmonic_stack_v31(x_anti)

        inp_pos = torch.cat([h_sym, h_anti], dim=1)
        inp_neg = torch.cat([h_sym, -h_anti], dim=1)
        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt:
            z_pos = torch.utils.checkpoint.checkpoint(self.stem, inp_pos, use_reentrant=False)
            z_neg = torch.utils.checkpoint.checkpoint(self.stem, inp_neg, use_reentrant=False)
        else:
            z_pos = self.stem(inp_pos)
            z_neg = self.stem(inp_neg)

        z_sym = 0.5 * (z_pos + z_neg)
        z_anti = 0.5 * (z_pos - z_neg)

        # ---- PASS 1 ----
        x = z_sym.permute(0, 2, 3, 1) + self.pitch_pos
        for blk in self.p1_blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False) if use_ckpt else blk(x)
        if self.use_ewald_nope:
            x = torch.utils.checkpoint.checkpoint(self.ewald_p1, x, use_reentrant=False) if use_ckpt else self.ewald_p1(x)
        h1 = self.p1_norm(x)

        on1_logit = self.p1_head_on(h1).squeeze(-1)
        off1_logit = self.p1_head_off(h1).squeeze(-1)
        fr1_logit = self.p1_head_fr(h1).squeeze(-1)

        p_on1 = torch.sigmoid(on1_logit)
        p_off1 = torch.sigmoid(off1_logit)
        p_fr1 = torch.sigmoid(fr1_logit)
        amp1 = F.softplus(self.p1_head_amp(h1)) * p_fr1.unsqueeze(-1)
        S_hat_p1, H_cast_other = self.harm_synth(amp1)

        log_s0_med = x_sym[:, 5, :, :]
        r_signed = log_s0_med - S_hat_p1
        r_3ch = torch.stack([r_signed, torch.relu(r_signed), torch.relu(-r_signed)], dim=1)
        r_harm = gather_harmonic_stack_v31(r_3ch)
        r_feat = torch.utils.checkpoint.checkpoint(self.res_stem, r_harm, use_reentrant=False) if use_ckpt else self.res_stem(r_harm)
        r_feat_k = r_feat.permute(0, 2, 3, 1)

        za_btkd = z_anti.permute(0, 2, 3, 1)
        za_unit = F.normalize(za_btkd, p=2.0, dim=-1, eps=1e-5)
        za_m12 = _shift_pitch_tensor(za_unit, -12)
        za_m19 = _shift_pitch_tensor(za_unit, -19)
        pan_dis_m12 = (1.0 - torch.sum(za_unit * za_m12, dim=-1)) * _shift_pitch_tensor(p_fr1, -12)
        pan_dis_m19 = (1.0 - torch.sum(za_unit * za_m19, dim=-1)) * _shift_pitch_tensor(p_fr1, -19)
        p_fr1_m12 = _shift_pitch_tensor(p_fr1, -12)
        p_on1_m12 = _shift_pitch_tensor(p_on1, -12)
        p_fr1_p12 = _shift_pitch_tensor(p_fr1, +12)

        key_bins = torch.arange(N_KEYS, device=x_sym.device) * BINS_PER_SEMITONE + 1
        fast_flux_k = x_slopes[:, 0, :, key_bins]

        p1_state = torch.stack([
            p_on1, p_off1, p_fr1, torch.clamp(H_cast_other, 0.0, 4.0),
            p_fr1_m12, p_on1_m12, p_fr1_p12,
            pan_dis_m12, pan_dis_m19, fast_flux_k,
        ], dim=-1)
        x2_anchor = h1 + self.p2_fuse(torch.cat([r_feat_k, p1_state], dim=-1))
        x2 = x2_anchor

        # ---- PASS 2 ----
        for blk in self.p2_blocks:
            x2 = torch.utils.checkpoint.checkpoint(blk, x2, use_reentrant=False) if use_ckpt else blk(x2)
        if self.use_ewald_nope:
            x2 = torch.utils.checkpoint.checkpoint(self.ewald_p2, x2, use_reentrant=False) if use_ckpt else self.ewald_p2(x2)
        if self.use_zeeman_loop:
            if use_ckpt:
                x2 = torch.utils.checkpoint.checkpoint(self.zeeman_p2, x2, x2_anchor, use_reentrant=False)
            else:
                x2 = self.zeeman_p2(x2, x2_anchor)
        h2 = self.out_norm(x2)

        on_logit = on1_logit + self.p2_delta_on(h2).squeeze(-1)
        off_logit = off1_logit + self.p2_delta_off(h2).squeeze(-1)
        fr_logit = fr1_logit + self.p2_delta_fr(h2).squeeze(-1)

        g_emb = torch.sigmoid(self.emb_p2_gate(torch.cat([h1, h2], dim=-1)))
        h_emb = self.emb_norm(h1 + g_emb * (h2 - h1))
        emb = self._build_track_emb(h_emb, z_anti)

        return {
            "onset_logit": on_logit,
            "offset_logit": off_logit,
            "frame_logit": fr_logit,
            "track_emb": emb,
            "p1_onset_logit": on1_logit,
            "p1_offset_logit": off1_logit,
            "p1_frame_logit": fr1_logit,
            "s_hat_p1": S_hat_p1,
            "log_s0_med": log_s0_med,
        }


def load_b4_tier2_from_checkpoint(ckpt_path: Path, device: torch.device) -> StereoHarmNetV7Tier2:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ck.get("tier2_cfg") or {}) if isinstance(ck, dict) else {}
    model = StereoHarmNetV7Tier2(
        d_model=256,
        n_heads=8,
        n_emb_sym=16,
        n_emb_anti=12,
        use_ewald_nope=bool(cfg.get("use_ewald_nope", True)),
        use_zeeman_loop=bool(cfg.get("use_zeeman_loop", False)),
        d_ewald=int(cfg.get("d_ewald", 64)),
        ewald_heads=int(cfg.get("ewald_heads", 4)),
        ewald_near_radius=int(cfg.get("ewald_near_radius", 12)),
        ewald_stride=int(cfg.get("ewald_stride", 4)),
        d_zeeman=int(cfg.get("d_zeeman", 128)),
        zeeman_heads=int(cfg.get("zeeman_heads", 4)),
        zeeman_r_eval=int(cfg.get("zeeman_r_eval", 4)),
    )
    sd = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
    model.load_state_dict(sd, strict=True)
    if torch.device(device).type != "cpu":
        model = model.to(device)
    model.eval()
    return model
