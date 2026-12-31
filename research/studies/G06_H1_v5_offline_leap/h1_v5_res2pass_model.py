#!/usr/bin/env python3
"""`H1-StereoHarmNet v5-Res2Pass`: 2-Pass Differentiable Harmonic-Residual + Multi-Horizon Slow-Swell Observer.

Strict `1`-factor observer architecture upgrade over frozen `StereoHarmNetV31` (`2.38M`, `aebfc4a1...`):
1. Reuses byte-frozen `StereoSCMFrontendV31` (`f6dbcbd9...`, exact `-40 dB`, `336` bins, IEEE-754 `0.0`)
   and byte-frozen `E105-R1/R2` measured-only decoder (`decode_and_cluster_v31`, identical `DECODE_PARAMS`).
2. Adds Multi-Horizon Temporal Slopes (`80 ms` and `240 ms` symmetric positive/negative `log_s0` slopes,
   strictly `c^0` & `L <-> R` bit-exact invariant) + `dilation = 12` (`+-360 ms`) temporal context so slow
   `150-600 ms` synth swells (`Sl_L`) AND `-10 dB / 240 ms` `RT60 = 1.4 s` reverb-tail decays are directly
   observable alongside unaltered `10 ms` flux.
3. Adds Pass-1 -> Differentiable Forward Harmonic Synthesis (`S_hat_p1` on the `336`-bin log-frequency grid)
   -> Exact Unexplained Spectral Residual (`R_p1 = log_s0_med - S_hat_p1`, strictly coexisting alongside the
   unaltered full representation per `EVIDENCE_PRESERVATION.md`) -> Pass-2 Residual-Refinement Axial stack
   to unmask quiet inner voices in `poly >= 5` chords without losing precision or symmetry.
4. Mathematically guarantees bit-exact IEEE-754 `0.0` `c^0` (`2x`) scaling invariance, `0.0` `L <-> R` swap
   equivariance (`notes` & `track_ids` exact), and `digital_silence == 0`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
for _d in (str(_THIS_DIR), str(_V31_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from h1_v31_model import (
    AxialPitchTimeBlockV31,
    transcribe_waveform_v31,
)
from stereo_frontend_v31 import (
    BINS_PER_SEMITONE,
    HARM_BIN_OFFSETS,
    HOP_S,
    N_ANTI_CH,
    N_HARM,
    N_KEYS,
    N_LOG_BINS,
    N_SYM_CH,
    SR_DEFAULT,
    StereoSCMFrontendV31,
    gather_harmonic_stack_v31,
)


def _compute_multi_horizon_slopes(x_sym: torch.Tensor) -> torch.Tensor:
    """Compute exact `c^0` & `L <-> R` invariant `80 ms` & `240 ms` positive/negative `log_s0` slopes.

    `x_sym`: `(B, 15, T, 336)` where channels `0, 5, 10` are `log_s0` at scales `2048, 4096, 8192`.
    Returns `(B, 12, T, 336)`: for each of the `3` scales, `(pos_80ms, neg_80ms, pos_240ms, neg_240ms)`.
    """
    log_s0 = x_sym[:, (0, 5, 10), :, :]  # (B, 3, T, 336)
    T = log_s0.shape[2]
    outs: List[torch.Tensor] = []
    for dt in (8, 24):
        d = torch.zeros_like(log_s0)
        if T > dt:
            d[:, :, dt:, :] = log_s0[:, :, dt:, :] - log_s0[:, :, :-dt, :]
        outs.append(torch.relu(d) * 3.0)
        outs.append(torch.relu(-d) * 3.0)
    return torch.cat(outs, dim=1)  # (B, 12, T, 336)


class DifferentiableHarmonicSynthesizerV5(nn.Module):
    """Scatters Pass-1 active per-key harmonic energies onto the `336`-bin log-frequency grid (`O(K*H)` matrix op)."""

    def __init__(self) -> None:
        super().__init__()
        # Fixed sparse projection matrix `P_full`: (88 * 9, 336) mapping each `(key, harm)` onto a 3-bin lobe
        P_full = np.zeros((N_KEYS * N_HARM, N_LOG_BINS), dtype=np.float32)
        P_fund = np.zeros((N_KEYS, N_LOG_BINS), dtype=np.float32)
        for ki in range(N_KEYS):
            b0 = ki * BINS_PER_SEMITONE + 1  # exact fundamental center bin for key `ki`
            if 0 <= b0 < N_LOG_BINS:
                P_fund[ki, b0] = 1.0
            for hi, off in enumerate(HARM_BIN_OFFSETS):
                bc = b0 + int(off)
                row = ki * N_HARM + hi
                for db, w in ((-1, 0.35), (0, 1.0), (1, 0.35)):
                    bb = bc + db
                    if 0 <= bb < N_LOG_BINS:
                        P_full[row, bb] += w
        self.register_buffer("P_full", torch.from_numpy(P_full))  # (792, 336)
        self.register_buffer("P_fund", torch.from_numpy(P_fund))  # (88, 336)

    def forward(self, amp1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`amp1`: `(B, T, 88, 9)` non-negative active harmonic energy per key.

        Returns:
        - `S_hat`: `(B, T, 336)` predicted total log-spectral energy from Pass-1 active notes.
        - `H_cast_other`: `(B, T, 88)` energy cast onto key `k`'s fundamental bin strictly by OTHER Pass-1 notes.
        """
        B, T, K, H = amp1.shape
        S_hat = torch.matmul(amp1.reshape(B, T, K * H), self.P_full)  # (B, T, 336)
        # Total predicted energy at each key's fundamental bin minus key's own h=1 (index 1) contribution
        S_at_fund = torch.matmul(S_hat, self.P_fund.t())  # (B, T, 88)
        own_fund = amp1[:, :, :, 1]  # HARM_RATIOS[1] == 1.0
        H_cast_other = torch.relu(S_at_fund - own_fund)
        return S_hat, H_cast_other


class StereoHarmNetV5Res2Pass(nn.Module):
    """2-Pass Differentiable Harmonic-Residual + Multi-Horizon Slow-Swell Stereo Transcriber (`~4.4M` params)."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        n_emb_sym: int = 10,
        n_emb_anti: int = 8,
        sr: int = SR_DEFAULT,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_emb_sym = int(n_emb_sym)
        self.n_emb_anti = int(n_emb_anti)
        self.frontend = StereoSCMFrontendV31(sr=sr, hop_s=HOP_S)

        # Unaltered (15 sym + 6 anti) + 12 multi-horizon slow-swell/tail slopes = 33 ch x 9 harms = 297
        in_ch = (N_SYM_CH + 12 + N_ANTI_CH) * N_HARM  # 297
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 96, kernel_size=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 128, kernel_size=(3, 5), stride=(1, 1), padding=(1, 2), bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, d_model, kernel_size=(3, 3), stride=(1, BINS_PER_SEMITONE), padding=(1, 0), bias=False),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        self.pitch_pos = nn.Parameter(torch.randn(1, 1, N_KEYS, d_model) * 0.02)

        # Pass 1 backbone: 4 Axial blocks with wider slow-swell temporal reach (dilation 1, BiGRU, 4, 12)
        self.p1_blocks = nn.ModuleList([
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=1),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=True, dilation=1),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=4),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=12),
        ])
        self.p1_norm = nn.LayerNorm(d_model)
        self.p1_head_on = nn.Linear(d_model, 1)
        self.p1_head_off = nn.Linear(d_model, 1)
        self.p1_head_fr = nn.Linear(d_model, 1)
        self.p1_head_amp = nn.Linear(d_model, N_HARM)
        nn.init.constant_(self.p1_head_on.bias, -4.0)
        nn.init.constant_(self.p1_head_off.bias, -4.0)
        nn.init.constant_(self.p1_head_fr.bias, -2.5)
        nn.init.constant_(self.p1_head_amp.bias, -1.5)

        self.harm_synth = DifferentiableHarmonicSynthesizerV5()

        # Pass-2 residual encoder:
        # 3 residual channels (R_signed, R_pos, R_neg) x 9 harms = 27 ch at 3-bins/semitone -> downsampled to 88 keys
        self.res_stem = nn.Sequential(
            nn.Conv2d(3 * N_HARM, 64, kernel_size=(3, 3), stride=(1, BINS_PER_SEMITONE), padding=(1, 0), bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        # Fuse 64 residual harmonic features + 4 Pass-1 state scalars (p_on1, p_off1, p_fr1, H_cast_other) -> d_model
        self.p2_fuse = nn.Sequential(
            nn.Linear(64 + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.p2_blocks = nn.ModuleList([
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=1),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=True, dilation=1),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=6),
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.p2_delta_on = nn.Linear(d_model, 1)
        self.p2_delta_off = nn.Linear(d_model, 1)
        self.p2_delta_fr = nn.Linear(d_model, 1)
        # Zero-init Pass-2 residual deltas so Pass 2 starts identically from Pass 1 and learns pure refinements!
        nn.init.zeros_(self.p2_delta_on.weight)
        nn.init.zeros_(self.p2_delta_on.bias)
        nn.init.zeros_(self.p2_delta_off.weight)
        nn.init.zeros_(self.p2_delta_off.bias)
        nn.init.zeros_(self.p2_delta_fr.weight)
        nn.init.zeros_(self.p2_delta_fr.bias)

        # Exact `L <-> R` equivariant track-embedding head (identical symmetry construction to `v3.1`!)
        self.anti_conv1 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=4, dilation=1, groups=d_model, bias=False)
        self.anti_gate1 = nn.Linear(d_model, d_model)
        self.anti_conv2 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=16, dilation=4, groups=d_model, bias=False)
        self.anti_gate2 = nn.Linear(d_model, d_model)
        self.anti_mix = nn.Linear(d_model, d_model, bias=False)
        self.head_emb_sym = nn.Linear(d_model, n_emb_sym, bias=False)
        self.head_emb_anti = nn.Linear(d_model, n_emb_anti, bias=False)

    def forward_features(self, x_sym: torch.Tensor, x_anti: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Coexisting multi-horizon slow-swell / reverb-tail slopes computed strictly from symmetric `log_s0`
        x_slopes = _compute_multi_horizon_slopes(x_sym)  # (B, 12, T, 336)
        x_sym_ext = torch.cat([x_sym, x_slopes], dim=1)  # (B, 27, T, 336)

        h_sym = gather_harmonic_stack_v31(x_sym_ext)
        h_anti = gather_harmonic_stack_v31(x_anti)

        inp_pos = torch.cat([h_sym, h_anti], dim=1)
        inp_neg = torch.cat([h_sym, -h_anti], dim=1)
        B = inp_pos.shape[0]
        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt:
            inp_both = torch.cat([inp_pos, inp_neg], dim=0)
            z_both = torch.utils.checkpoint.checkpoint(self.stem, inp_both, use_reentrant=False)
            z_pos, z_neg = z_both[:B], z_both[B:]
        else:
            z_pos = self.stem(inp_pos)
            z_neg = self.stem(inp_neg)

        z_sym = 0.5 * (z_pos + z_neg)
        z_anti = 0.5 * (z_pos - z_neg)

        # ---- PASS 1: Primary Scene Estimate & Differentiable Harmonic Synthesis ----
        x = z_sym.permute(0, 2, 3, 1) + self.pitch_pos  # (B, T, 88, D)
        for blk in self.p1_blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False) if use_ckpt else blk(x)
        h1 = self.p1_norm(x)

        on1_logit = self.p1_head_on(h1).squeeze(-1)
        off1_logit = self.p1_head_off(h1).squeeze(-1)
        fr1_logit = self.p1_head_fr(h1).squeeze(-1)

        p_on1 = torch.sigmoid(on1_logit)
        p_off1 = torch.sigmoid(off1_logit)
        p_fr1 = torch.sigmoid(fr1_logit)
        # Gate synthesized harmonic amplitude by Pass-1 active probability (exact zero on digital silence!)
        amp1 = F.softplus(self.p1_head_amp(h1)) * p_fr1.unsqueeze(-1)  # (B, T, 88, 9)
        S_hat_p1, H_cast_other = self.harm_synth(amp1)  # (B, T, 336), (B, T, 88)

        # Exact unexplained spectral residual against medium-scale `log_s0` (channel 5 of x_sym)
        log_s0_med = x_sym[:, 5, :, :]  # (B, T, 336)
        r_signed = log_s0_med - S_hat_p1
        r_pos = torch.relu(r_signed)
        r_neg = torch.relu(-r_signed)
        r_3ch = torch.stack([r_signed, r_pos, r_neg], dim=1)  # (B, 3, T, 336)
        r_harm = gather_harmonic_stack_v31(r_3ch)  # (B, 27, T, 264)
        if use_ckpt:
            r_feat = torch.utils.checkpoint.checkpoint(self.res_stem, r_harm, use_reentrant=False)
        else:
            r_feat = self.res_stem(r_harm)
        r_feat_k = r_feat.permute(0, 2, 3, 1)  # (B, T, 88, 64)

        p1_state = torch.stack([p_on1, p_off1, p_fr1, torch.clamp(H_cast_other, 0.0, 4.0)], dim=-1)  # (B, T, 88, 4)
        x2 = h1 + self.p2_fuse(torch.cat([r_feat_k, p1_state], dim=-1))

        # ---- PASS 2: Residual-Unmasked Refinement & Track Embeddings ----
        for blk in self.p2_blocks:
            x2 = torch.utils.checkpoint.checkpoint(blk, x2, use_reentrant=False) if use_ckpt else blk(x2)
        h2 = self.out_norm(x2)

        on_logit = on1_logit + self.p2_delta_on(h2).squeeze(-1)
        off_logit = off1_logit + self.p2_delta_off(h2).squeeze(-1)
        fr_logit = fr1_logit + self.p2_delta_fr(h2).squeeze(-1)

        B_, T_, K_, D_ = h2.shape
        za_c = z_anti.permute(0, 3, 1, 2).reshape(B_ * K_, D_, T_)
        g1 = torch.sigmoid(self.anti_gate1(h2)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g1 * self.anti_conv1(za_c)
        g2 = torch.sigmoid(self.anti_gate2(h2)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g2 * self.anti_conv2(za_c)
        za = za_c.view(B_, K_, D_, T_).permute(0, 3, 1, 2)
        za_rms = torch.sqrt(torch.mean(za * za, dim=-1, keepdim=True) + 1e-4)
        za = self.anti_mix(za / za_rms)
        za = za / torch.sqrt(1.0 + 0.25 * za * za)

        e_sym = self.head_emb_sym(h2)
        e_anti = self.head_emb_anti(za)
        emb = F.normalize(torch.cat([e_sym, e_anti], dim=-1), p=2.0, dim=-1, eps=1e-6)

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

    def forward(self, wav: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_sym, x_anti, s0_all = self.frontend.extract(wav)
        out = self.forward_features(x_sym, x_anti)
        out["s0_all"] = s0_all
        return out
