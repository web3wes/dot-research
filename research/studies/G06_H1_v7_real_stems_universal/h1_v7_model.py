#!/usr/bin/env python3
"""`H1-StereoHarmNet v7-RealUniversal`: Multi-Scale Slow-Swell + Stereo-Octave Pan-Disagreement Pass-2 + 28-D Track Embeddings.

Built directly on certified `H1 v6.0` (`D-E117-1`, `0.5814 M50`, `0.6597 ARI`, `31/60 ExK`) to address
ALL Entry 117 (`D-E117-2`) preserved counterexamples (`0` `G06 dev` tuning):
1. **Multi-Scale Bidirectional Slopes (`+-40 ms`, `+-80 ms`, `+-240 ms`, `+480 ms`, `30` ch):**
   - `+-40 ms` sharp transient slope exposes subtle same-pitch re-attacks on top of sustained tails (`fn_sustain_glue = 819`).
   - `+480 ms` forward slow-swell lookahead lets `400-950 ms` pads & bowed strings extrapolate back to true `t_0` (`role:pad_chords`, `fn_timing_late_50_250 = 537`).
   - Exact `c^0` (`2x`) & `L <-> R` symmetry (`0.00e+00`).
2. **Stereo-Octave Pan-Disagreement & Octave-Context Pass-2 Fusion (targets `fn_octave_pm12 = 924` vs `fp_harmonic_ghost = 1,031`):**
   - Computes exact `L <-> R` EVEN cosine disagreement `1 - cos(z_anti[k], z_anti[k-12])` (and `k-19`, `k+12`):
     a harmonic ghost of `k-12` shares `k-12`'s stereo pan/ILD (`disagree ~= 0`), whereas a real octave-doubled
     instrument at a distinct stereo position has `disagree > 0`!
   - Supplies Pass-1 octave context (`p_fr1[k-12]`, `p_on1[k-12]`, `p_fr1[k+12]`) + short-window onset flux
     so Pass 2 removes ghosts WITHOUT erasing real octave doublings (`Pass 1 829 -> Pass 2 924` in `v6`).
3. **28-D `L <-> R` Equivariant Track Embeddings (`16`-D timbre `e_sym` + `12`-D stereo `e_anti`):**
   - Expands capacity for `4`-track mixtures (`4trkARI` counterexample) and lays the cross-song timbre
     representation foundation for Step 3 patch-indexing (`RESEARCH_SNAPSHOT.md`).
4. **Hard Invariants:** IEEE-754 `0.0` `c^0` (`0.5x == 2.0x`), `0.0` `L <-> R` swap equivariance (`ARI == 1.0`),
   `digital_silence == 0`, and `E105-R1 == [0, 0, 0]`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
for _d in (str(_THIS_DIR), str(_V6_DIR), str(_V5_DIR), str(_V31_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from h1_v31_model import (
    AxialPitchTimeBlockV31,
    _enforce_structural_invariants_r1,
    _parabolic_peak_offset,
    cluster_embeddings_v31,
)
from h1_v5_res2pass_model import DifferentiableHarmonicSynthesizerV5
from h1_v6_model import DECODE_PARAMS_V6, compute_body_measured_snr_db, decode_v6_probs
from stereo_frontend_v31 import (
    BINS_PER_SEMITONE,
    HOP_S,
    MIDI_LO,
    N_ANTI_CH,
    N_HARM,
    N_KEYS,
    N_SYM_CH,
    SR_DEFAULT,
    StereoSCMFrontendV31,
    gather_harmonic_stack_v31,
)

DECODE_PARAMS_V7: Dict[str, Any] = dict(DECODE_PARAMS_V6)


def _compute_v7_multiscale_slopes(x_sym: torch.Tensor) -> torch.Tensor:
    """Exact `c^0` & `L <-> R` invariant multi-scale slopes (`+-40`, `+-80`, `+-240`, `+480 ms`).

    `x_sym`: `(B, 15, T, 336)` with `log_s0` at `(0, 5, 10)` (short, med, long).
    Returns `(B, 42, T, 336)`:
      - `dt in (4, 8, 24)`: backward (`pos`, `neg`) + forward (`pos`, `neg`) -> `3 * 12 = 36` ch
      - `dt = 48` (`+480 ms`): forward (`pos`, `neg`) -> `6` ch (slow-swell lookahead without tail bloat)
    """
    log_s0 = x_sym[:, (0, 5, 10), :, :]  # (B, 3, T, 336)
    T = log_s0.shape[2]
    outs: List[torch.Tensor] = []
    for dt in (4, 8, 24):
        db = torch.zeros_like(log_s0)
        if T > dt:
            db[:, :, dt:, :] = log_s0[:, :, dt:, :] - log_s0[:, :, :-dt, :]
        outs.append(torch.relu(db) * 3.0)
        outs.append(torch.relu(-db) * 3.0)
        df = torch.zeros_like(log_s0)
        if T > dt:
            df[:, :, :-dt, :] = log_s0[:, :, dt:, :] - log_s0[:, :, :-dt, :]
        outs.append(torch.relu(df) * 3.0)
        outs.append(torch.relu(-df) * 3.0)
    # `+480 ms` forward-only swell lookahead
    dt_far = 48
    df_far = torch.zeros_like(log_s0)
    if T > dt_far:
        df_far[:, :, :-dt_far, :] = log_s0[:, :, dt_far:, :] - log_s0[:, :, :-dt_far, :]
    outs.append(torch.relu(df_far) * 2.5)
    outs.append(torch.relu(-df_far) * 2.5)
    return torch.cat(outs, dim=1)  # (B, 42, T, 336)


def _shift_pitch_tensor(x: torch.Tensor, semitones: int) -> torch.Tensor:
    """Shift `(B, T, K, ...)` along pitch dim `2`: `out[..., k]` reads `x[..., k + semitones]` (0 outside)."""
    out = torch.zeros_like(x)
    K = x.shape[2]
    if semitones < 0:
        s = -semitones
        if s < K:
            out[:, :, s:] = x[:, :, : K - s]
    elif semitones > 0:
        s = semitones
        if s < K:
            out[:, :, : K - s] = x[:, :, s:]
    else:
        return x
    return out


class StereoHarmNetV7Universal(nn.Module):
    """`H1 v7`: Multi-Scale Slow-Swell + Stereo-Octave Pan-Disagreement Pass-2 + 28-D Equivariant Embeddings."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        n_emb_sym: int = 16,
        n_emb_anti: int = 12,
        sr: int = SR_DEFAULT,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_emb_sym = int(n_emb_sym)
        self.n_emb_anti = int(n_emb_anti)
        self.frontend = StereoSCMFrontendV31(sr=sr, hop_s=HOP_S)

        # Unaltered (15 sym + 6 anti) + 42 multiscale slopes = 63 ch x 9 harms = 567
        in_ch = (N_SYM_CH + 42 + N_ANTI_CH) * N_HARM  # 567
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 112, kernel_size=1, bias=False),
            nn.GroupNorm(8, 112),
            nn.SiLU(),
            nn.Conv2d(112, 144, kernel_size=(3, 5), stride=(1, 1), padding=(1, 2), bias=False),
            nn.GroupNorm(8, 144),
            nn.SiLU(),
            nn.Conv2d(144, d_model, kernel_size=(3, 3), stride=(1, BINS_PER_SEMITONE), padding=(1, 0), bias=False),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        self.pitch_pos = nn.Parameter(torch.randn(1, 1, N_KEYS, d_model) * 0.02)

        # Pass 1 backbone: 4 Axial blocks (`d=1, BiGRU, 4, 12`)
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

        # Pass-2 residual encoder (`3` residual channels x `9` harms -> `64`)
        self.res_stem = nn.Sequential(
            nn.Conv2d(3 * N_HARM, 64, kernel_size=(3, 3), stride=(1, BINS_PER_SEMITONE), padding=(1, 0), bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        # Pass-2 fusion: 64 res_feat + 10 physics-state features:
        # [p_on1, p_off1, p_fr1, H_cast_other,
        #  p_fr1[k-12], p_on1[k-12], p_fr1[k+12],
        #  pan_disagree_oct_m12, pan_disagree_oct_m19, fast_reattack_flux_k]
        self.p2_fuse = nn.Sequential(
            nn.Linear(64 + 10, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.p2_blocks = nn.ModuleList([
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=1),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=True, dilation=1),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=4),
            AxialPitchTimeBlockV31(d_model=d_model, n_heads=n_heads, use_gru=False, dilation=12),
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.p2_delta_on = nn.Linear(d_model, 1)
        self.p2_delta_off = nn.Linear(d_model, 1)
        self.p2_delta_fr = nn.Linear(d_model, 1)
        nn.init.zeros_(self.p2_delta_on.weight); nn.init.zeros_(self.p2_delta_on.bias)
        nn.init.zeros_(self.p2_delta_off.weight); nn.init.zeros_(self.p2_delta_off.bias)
        nn.init.zeros_(self.p2_delta_fr.weight); nn.init.zeros_(self.p2_delta_fr.bias)

        # Fused Clean-Pass-1 + Refined-Pass-2 feature projector for track embeddings
        self.emb_p2_gate = nn.Linear(2 * d_model, d_model)
        nn.init.constant_(self.emb_p2_gate.bias, -1.0)
        self.emb_norm = nn.LayerNorm(d_model)

        # Exact `L <-> R` equivariant 28-D track-embedding head
        self.anti_conv1 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=4, dilation=1, groups=d_model, bias=False)
        self.anti_gate1 = nn.Linear(d_model, d_model)
        self.anti_conv2 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=16, dilation=4, groups=d_model, bias=False)
        self.anti_gate2 = nn.Linear(d_model, d_model)
        self.anti_mix = nn.Linear(d_model, d_model, bias=False)
        self.head_emb_sym = nn.Linear(d_model, n_emb_sym, bias=False)
        self.head_emb_anti = nn.Linear(d_model, n_emb_anti, bias=False)

    def _build_track_emb(self, h_even: torch.Tensor, z_anti: torch.Tensor) -> torch.Tensor:
        B_, T_, K_, D_ = h_even.shape
        za_c = z_anti.permute(0, 3, 1, 2).reshape(B_ * K_, D_, T_)
        g1 = torch.sigmoid(self.anti_gate1(h_even)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g1 * self.anti_conv1(za_c)
        g2 = torch.sigmoid(self.anti_gate2(h_even)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g2 * self.anti_conv2(za_c)
        za = za_c.view(B_, K_, D_, T_).permute(0, 3, 1, 2)
        za_rms = torch.sqrt(torch.mean(za * za, dim=-1, keepdim=True) + 1e-4)
        za = self.anti_mix(za / za_rms)
        za = za / torch.sqrt(1.0 + 0.25 * za * za)
        e_sym = self.head_emb_sym(h_even)
        e_anti = self.head_emb_anti(za)
        return F.normalize(torch.cat([e_sym, e_anti], dim=-1), p=2.0, dim=-1, eps=1e-6)

    def forward_features(self, x_sym: torch.Tensor, x_anti: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_slopes = _compute_v7_multiscale_slopes(x_sym)  # (B, 42, T, 336)
        x_sym_ext = torch.cat([x_sym, x_slopes], dim=1)  # (B, 57, T, 336)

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

        z_sym = 0.5 * (z_pos + z_neg)   # (B, D, T, K) EVEN under L <-> R
        z_anti = 0.5 * (z_pos - z_neg)  # (B, D, T, K) ODD under L <-> R

        # ---- PASS 1 ----
        x = z_sym.permute(0, 2, 3, 1) + self.pitch_pos  # (B, T, K, D)
        for blk in self.p1_blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False) if use_ckpt else blk(x)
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

        # Exact L <-> R EVEN stereo-octave pan disagreement (`(-a)·(-b) == a·b` bit-exact!)
        za_btkd = z_anti.permute(0, 2, 3, 1)  # (B, T, K, D)
        za_unit = F.normalize(za_btkd, p=2.0, dim=-1, eps=1e-5)
        za_m12 = _shift_pitch_tensor(za_unit, -12)
        za_m19 = _shift_pitch_tensor(za_unit, -19)
        pan_dis_m12 = 1.0 - torch.sum(za_unit * za_m12, dim=-1)  # in [0, 2], 0 when ghost shares pan!
        pan_dis_m19 = 1.0 - torch.sum(za_unit * za_m19, dim=-1)
        # Mask out bins below valid lower harmonic indices
        p_fr1_m12 = _shift_pitch_tensor(p_fr1, -12)
        p_on1_m12 = _shift_pitch_tensor(p_on1, -12)
        p_fr1_p12 = _shift_pitch_tensor(p_fr1, +12)
        pan_dis_m12 = pan_dis_m12 * p_fr1_m12
        pan_dis_m19 = pan_dis_m19 * _shift_pitch_tensor(p_fr1, -19)

        # Fast short-window fundamental re-attack flux (`+40 ms` slope at h1 bin center, L <-> R EVEN, c^0!)
        # x_slopes channel 0 is `relu(log_s0_short[t] - log_s0_short[t-4]) * 3.0`, center bin per key = `3*k + 1`
        key_bins = torch.arange(N_KEYS, device=x_sym.device) * BINS_PER_SEMITONE + 1
        fast_flux_k = x_slopes[:, 0, :, key_bins]  # (B, T, K)

        p1_state = torch.stack([
            p_on1, p_off1, p_fr1, torch.clamp(H_cast_other, 0.0, 4.0),
            p_fr1_m12, p_on1_m12, p_fr1_p12,
            pan_dis_m12, pan_dis_m19, fast_flux_k,
        ], dim=-1)
        x2 = h1 + self.p2_fuse(torch.cat([r_feat_k, p1_state], dim=-1))

        # ---- PASS 2 ----
        for blk in self.p2_blocks:
            x2 = torch.utils.checkpoint.checkpoint(blk, x2, use_reentrant=False) if use_ckpt else blk(x2)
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

    def forward(self, wav: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_sym, x_anti, s0_all = self.frontend.extract(wav)
        out = self.forward_features(x_sym, x_anti)
        out["s0_all"] = s0_all
        return out


def transcribe_waveform_v7(
    model: StereoHarmNetV7Universal,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: Optional[int] = None,
    use_merge: bool = True,
    use_v6_slow_body: bool = True,
    return_both_clust: bool = False,
    return_pass1_too: bool = False,
    chunk_s: float = 12.0,
) -> Any:
    """Single-pass inference with `E105-R1..R3` guarantees (supports zero-extra-pass Pass-1 & v3.1-dec ablations)."""
    with torch.no_grad():
        from h1_v6_model import _transcribe_waveform_v6_impl
        return _transcribe_waveform_v6_impl(
            model=model,
            wav_stereo=wav_stereo,
            device=device,
            sr=sr,
            use_merge=use_merge,
            use_v6_slow_body=use_v6_slow_body,
            return_both_clust=return_both_clust,
            return_pass1_too=return_pass1_too,
            chunk_s=chunk_s,
        )


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StereoHarmNetV7Universal().to(dev).eval()
    n_p = sum(p.numel() for p in model.parameters())
    rng = np.random.default_rng(7)
    w = rng.standard_normal((1, 44100 * 3, 2)).astype(np.float32) * 0.1
    wt = torch.from_numpy(w).to(dev)
    with torch.no_grad():
        o1 = model(wt)
        o2 = model(wt * 2.0)
        osw = model(torch.flip(wt, dims=[-1]))
        d_sc = max(float(torch.max(torch.abs(o1[k] - o2[k])).item()) for k in ("onset_logit", "offset_logit", "frame_logit", "track_emb"))
        d_sw = max(float(torch.max(torch.abs(o1[k] - osw[k])).item()) for k in ("onset_logit", "offset_logit", "frame_logit"))
        e_sym_d = float(torch.max(torch.abs(o1["track_emb"][..., : model.n_emb_sym] - osw["track_emb"][..., : model.n_emb_sym])).item())
        e_ant_d = float(torch.max(torch.abs(o1["track_emb"][..., model.n_emb_sym :] + osw["track_emb"][..., model.n_emb_sym :])).item())
    assert d_sc == 0.0 and d_sw == 0.0 and e_sym_d == 0.0 and e_ant_d == 0.0, f"Symmetry fail: {d_sc}, {d_sw}, {e_sym_d}, {e_ant_d}"
    wz = np.zeros((44100, 2), dtype=np.float64)
    ez = transcribe_waveform_v7(model, wz, device=dev, sr=44100)
    assert len(ez) == 0
    print(f"[h1_v7_model] PASS! params={n_p:,} 2x={d_sc:.2e} swap={d_sw:.2e} e_sym={e_sym_d:.2e} e_anti={e_ant_d:.2e} dig_sil=0")
