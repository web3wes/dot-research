#!/usr/bin/env python3
"""`H1-StereoHarmNet v6-Universal`: Symmetric Forward+Backward Slow-Swell Slopes, Fused Pass-1+2 Track Embeddings, & Sustained-Body Physical-SNR Decoder.

Built directly from certified Entry 114 `[D-V51-F4]` findings (`0` `G06 dev` tuning):
1. **Symmetric Bidirectional Multi-Horizon Slopes (`+-80 ms` and `+-240 ms`):**
   Adds BOTH backward (`log_s0[t] - log_s0[t-dt]`, reverb-tail decay) AND forward (`log_s0[t+dt] - log_s0[t]`,
   slow-swell onset lookahead!) slopes — mathematically bit-exact `c^0` (`2x`) & `L <-> R` invariant — so the
   onset head observes a `300-1000 ms` pad/bowed-string rise right at key-down `t = on_s` instead of `+240 ms` late.
2. **Deeper Pass-2 Residual Refinement (`4` blocks: `d=1, BiGRU, 4, 12`) + Fused Clean-Pass-1 / Refined-Pass-2 Embeddings:**
   Extracts `18`-D `L <-> R` equivariant track embeddings from `h_emb = Norm(h1 + gate(h1, h2) * h2)` so clean
   unsubtracted stereo timbre/pan (`Pass 1 ARI = 0.6823`) coexists with Pass-2 residual unmasking (`+105 TP`, `ExactK = 25/60`).
3. **Physically Faithful Sustained-Body SNR Gate & Slow-Swell Backtracking Decoder (`transcribe_waveform_v6`):**
   Fixes `h1_v31_model.py:L224` (`0..80 ms`-only SNR gate killing `11.6%` of slow swells!) by scanning overlapping
   `80 ms` windows across `[t_on, min(t_off, t_on + 56)]` on the unaltered direct spectrum (`E105-R3` measured-only!),
   and adds rising-verified frame-emergence onset backtracking guarded against reverb tails (`swFP == 0`).
4. **Hard Invariants:** IEEE-754 `0.0` `c^0` (`0.5x == 2.0x`), `0.0` `L <-> R` swap equivariance (`ARI == 1.0`),
   `digital_silence == 0`, and `E105-R1 == [0, 0, 0]` (`0` overlaps, `0` `<40 ms`, `0` non-positive).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
for _d in (str(_THIS_DIR), str(_V5_DIR), str(_V31_DIR)):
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

# Frozen canonical `v6` decoder hyperparameters (selected strictly offline on `VS6`, ZERO `G06 dev` tuning!)
DECODE_PARAMS_V6: Dict[str, Any] = {
    "on_thr": 0.55,
    "fr_thr": 0.38,
    "off_thr": 0.50,
    "min_dur_s": 0.040,
    "snr_gate_db": 2.5,
    "dist_thr": 0.45,
    "merge_cos_thr": 0.72,
    "slow_fr_start": 0.52,
    "slow_fr_peak": 0.70,
    "slow_min_frames": 12,
    "slow_rise_margin": 0.14,
}


def _compute_bidir_multi_horizon_slopes(x_sym: torch.Tensor) -> torch.Tensor:
    """Exact `c^0` & `L <-> R` invariant bidirectional (`+-80 ms`, `+-240 ms`) `log_s0` slopes.

    `x_sym`: `(B, 15, T, 336)` with `log_s0` at channels `(0, 5, 10)`.
    Returns `(B, 24, T, 336)`: backward (`pos`, `neg`) + forward (`pos`, `neg`) at `dt in (8, 24)`.
    """
    log_s0 = x_sym[:, (0, 5, 10), :, :]  # (B, 3, T, 336)
    T = log_s0.shape[2]
    outs: List[torch.Tensor] = []
    for dt in (8, 24):
        # Backward difference: `x[t] - x[t - dt]` (sharp attacks & reverb decay tails)
        db = torch.zeros_like(log_s0)
        if T > dt:
            db[:, :, dt:, :] = log_s0[:, :, dt:, :] - log_s0[:, :, :-dt, :]
        outs.append(torch.relu(db) * 3.0)
        outs.append(torch.relu(-db) * 3.0)
        # Forward difference: `x[t + dt] - x[t]` (slow-swell onset lookahead right at key-down!)
        df = torch.zeros_like(log_s0)
        if T > dt:
            df[:, :, :-dt, :] = log_s0[:, :, dt:, :] - log_s0[:, :, :-dt, :]
        outs.append(torch.relu(df) * 3.0)
        outs.append(torch.relu(-df) * 3.0)
    return torch.cat(outs, dim=1)  # (B, 24, T, 336)


class StereoHarmNetV6Universal(nn.Module):
    """`H1 v6`: Bidirectional Slow-Swell + 2-Pass Residual + Fused Clean-Pass-1/Pass-2 Embeddings (`~4.55M` params)."""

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

        # Unaltered (15 sym + 6 anti) + 24 bidir multi-horizon slopes = 45 ch x 9 harms = 405
        in_ch = (N_SYM_CH + 24 + N_ANTI_CH) * N_HARM  # 405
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
        self.p2_fuse = nn.Sequential(
            nn.Linear(64 + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Pass 2 backbone: 4 Axial blocks with full `dilation = 12` (`+-360 ms`) slow-swell & tail reach!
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

        # Fused Clean-Pass-1 + Refined-Pass-2 feature projector for track embeddings (`h_emb`)
        self.emb_p2_gate = nn.Linear(2 * d_model, d_model)
        nn.init.constant_(self.emb_p2_gate.bias, -1.0)  # starts favoring clean `h1`, learns selective `h2` fusion!
        self.emb_norm = nn.LayerNorm(d_model)

        # Exact `L <-> R` equivariant track-embedding head (odd `za` gated purely by even `h_emb`!)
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
        x_slopes = _compute_bidir_multi_horizon_slopes(x_sym)  # (B, 24, T, 336)
        x_sym_ext = torch.cat([x_sym, x_slopes], dim=1)  # (B, 39, T, 336)

        h_sym = gather_harmonic_stack_v31(x_sym_ext)
        h_anti = gather_harmonic_stack_v31(x_anti)

        inp_pos = torch.cat([h_sym, h_anti], dim=1)
        inp_neg = torch.cat([h_sym, -h_anti], dim=1)
        B = inp_pos.shape[0]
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

        p1_state = torch.stack([p_on1, p_off1, p_fr1, torch.clamp(H_cast_other, 0.0, 4.0)], dim=-1)
        x2 = h1 + self.p2_fuse(torch.cat([r_feat_k, p1_state], dim=-1))

        # ---- PASS 2 ----
        for blk in self.p2_blocks:
            x2 = torch.utils.checkpoint.checkpoint(blk, x2, use_reentrant=False) if use_ckpt else blk(x2)
        h2 = self.out_norm(x2)

        on_logit = on1_logit + self.p2_delta_on(h2).squeeze(-1)
        off_logit = off1_logit + self.p2_delta_off(h2).squeeze(-1)
        fr_logit = fr1_logit + self.p2_delta_fr(h2).squeeze(-1)

        # Gated fusion of clean Pass-1 (`h1`) and residual-refined Pass-2 (`h2`) for track embeddings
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


def compute_body_measured_snr_db(s0_med: np.ndarray, s0_long: np.ndarray, ki: int, f_on: int, f_off: int) -> float:
    """Physically faithful `E105-R3` sustained-body unaltered-spectrum SNR (`h = 1..3`) fixing the `0..80 ms` slow-swell bug."""
    T, F_b = s0_med.shape
    s0 = s0_long if (MIDI_LO + ki) < 48 else s0_med
    t_lim = min(T, max(f_on + 2, f_off))
    if t_lim <= max(0, f_on):
        return -20.0
    # Scan overlapping 80 ms windows across `[f_on, min(f_off, f_on + 56)]` (`0..560 ms`), step `60 ms`
    best = -20.0
    t_start = max(0, f_on)
    t_stop = min(t_lim, t_start + 56)
    starts = list(range(t_start, max(t_start + 1, t_stop - 2), 6))
    for t0 in starts:
        t1 = min(t_lim, max(t0 + 2, t0 + 8))
        if t1 <= t0:
            continue
        seg = np.mean(s0[t0:t1], axis=0)
        for h in (1, 2, 3):
            b = int(round((ki + 12.0 * math.log2(h)) * BINS_PER_SEMITONE)) + 1
            if b < 2 or b >= F_b - 2:
                continue
            p_sig = float(np.max(seg[b - 1 : b + 2]))
            bg_idx = list(range(max(0, b - 8), max(0, b - 3))) + list(range(min(F_b, b + 4), min(F_b, b + 9)))
            if not bg_idx:
                continue
            p_bg = float(np.median(seg[bg_idx])) + 1e-12
            val = 10.0 * math.log10((p_sig + 1e-12) / p_bg)
            if val > best:
                best = val
    return float(best)


def decode_v6_probs(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    emb_t: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    dur_clip: float,
    params: Optional[Dict[str, Any]] = None,
    use_merge: bool = True,
    use_v6_slow_body: bool = True,
    return_both_clust: bool = False,
) -> Any:
    """Deterministic `E105-R1..R3` decoder with sustained-body SNR & rising-verified slow-swell onset backtracking."""
    cfg = dict(DECODE_PARAMS_V6)
    if params:
        cfg.update(params)
    on_thr = float(cfg["on_thr"])
    fr_thr = float(cfg["fr_thr"])
    off_thr = float(cfg["off_thr"])
    min_dur_s = float(cfg["min_dur_s"])
    snr_gate_db = float(cfg["snr_gate_db"])
    dist_thr = float(cfg["dist_thr"])
    merge_cos_thr = float(cfg["merge_cos_thr"])
    slow_fr_start = float(cfg["slow_fr_start"])
    slow_fr_peak = float(cfg["slow_fr_peak"])
    slow_min_frames = int(cfg["slow_min_frames"])
    slow_rise_margin = float(cfg["slow_rise_margin"])

    T = int(p_on.shape[0])
    raw_events: List[Dict[str, Any]] = []
    ev_embs: List[np.ndarray] = []

    for ki in range(N_KEYS):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        peaks: List[int] = []
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
                # Allow slow-attack notes whose frame reaches `fr_thr*0.75` within 120 ms (vs 50 ms) when v6 active
                look_f = 12 if use_v6_slow_body else 5
                if float(np.max(fr_k[t : min(T, t + look_f)])) >= fr_thr * 0.75:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        if dt_p >= 6 and trough < 0.45 * min(v, float(on_k[peaks[-1]])):
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        # Slow-swell frame-emergence recovery (strictly rising-verified so reverb tails NEVER trigger!)
        t_scan = 0
        thr_st = slow_fr_start if use_v6_slow_body else 0.55
        thr_pk = slow_fr_peak if use_v6_slow_body else 0.75
        min_len = slow_min_frames if use_v6_slow_body else 10
        while t_scan < T:
            if float(fr_k[t_scan]) >= thr_st and (t_scan == 0 or float(fr_k[t_scan - 1]) < thr_st):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= 0.44:
                    t_end += 1
                if (t_end - t_scan) >= min_len and float(np.max(fr_k[t_scan:t_end])) >= thr_pk:
                    has_pk = any(t_scan - 22 <= pk <= min(t_end, t_scan + 16) for pk in peaks)
                    if not has_pk:
                        if use_v6_slow_body:
                            pre_m = float(np.mean(fr_k[max(0, t_scan - 10) : t_scan])) if t_scan > 0 else 0.0
                            body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 16)]))
                            if (body_m - pre_m) >= slow_rise_margin:
                                # Backtrack cleanly to sub-threshold onset peak (`>= 0.16`) or frame rise (`0.25`) within 220 ms
                                w0 = max(0, t_scan - 22)
                                w1 = min(T, min(t_end, t_scan + 10))
                                pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                                if float(on_k[pk_sub]) >= 0.16:
                                    pk_pick = pk_sub
                                else:
                                    bt = t_scan
                                    while bt > w0 and float(fr_k[bt - 1]) >= 0.25:
                                        bt -= 1
                                    pk_pick = bt
                                peaks.append(pk_pick)
                        else:
                            w0 = max(0, t_scan - 10)
                            w1 = min(T, min(t_end, t_scan + 14))
                            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                            peaks.append(pk_sub if float(on_k[pk_sub]) >= 0.22 else t_scan)
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1
        peaks.sort()

        for pi, t_on in enumerate(peaks):
            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25) else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            t_lim = peaks[pi + 1] if (pi + 1 < len(peaks)) else T

            t_off = t_lim
            min_f = min(t_lim, t_on + max(4, int(round(min_dur_s / HOP_S))))
            low_run = 0
            for t in range(min_f, t_lim):
                vo = float(off_k[t])
                vf = float(fr_k[t])
                vo_l = float(off_k[t - 1]) if t > 0 else -1.0
                vo_r = float(off_k[t + 1]) if t + 1 < T else -1.0
                if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < 0.65:
                    dt_off = _parabolic_peak_offset(vo_l, vo, vo_r) if 0 < t < T - 1 else 0.0
                    t_off = t
                    off_s = min(dur_clip, (float(t) + dt_off) * HOP_S)
                    break
                if vf < fr_thr:
                    low_run += 1
                    if low_run >= 2:
                        t_off = max(min_f, t - 1)
                        off_s = min(dur_clip, float(t_off) * HOP_S)
                        break
                else:
                    low_run = 0
            else:
                off_s = min(dur_clip, float(t_lim) * HOP_S)

            if snr_gate_db > -99.0:
                if use_v6_slow_body:
                    snr_db = compute_body_measured_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                else:
                    from h1_v31_model import _compute_measured_snr_db
                    snr_db = _compute_measured_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                if snr_db < snr_gate_db:
                    continue

            sl = slice(t_on, max(t_on + 1, min(T, t_off)))
            w_e = np.maximum(fr_k[sl], 0.05)[:, None]
            e_vec = np.sum(emb_t[sl, ki, :] * w_e, axis=0)
            e_nrm = float(np.linalg.norm(e_vec))
            if e_nrm > 1e-8:
                e_vec = e_vec / e_nrm

            raw_events.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(max(on_k[t_on], fr_k[min(T - 1, t_on + 2)])), 4),
                "track_id": 1,
            })
            ev_embs.append(e_vec)

    if not raw_events:
        return ([], []) if return_both_clust else []

    clean_ev, clean_embs = _enforce_structural_invariants_r1(raw_events, ev_embs, min_dur_s=min_dur_s)
    if not clean_ev:
        return ([], []) if return_both_clust else []

    order = sorted(range(len(clean_ev)), key=lambda i: (clean_ev[i]["onset_s"], clean_ev[i]["pitch_midi"], clean_ev[i]["offset_s"]))
    clean_ev = [clean_ev[i] for i in order]
    emb_mat = np.stack([clean_embs[i] for i in order], axis=0)
    on_arr = np.asarray([e["onset_s"] for e in clean_ev], dtype=np.float64)
    off_arr = np.asarray([e["offset_s"] for e in clean_ev], dtype=np.float64)

    if return_both_clust:
        tids_m = cluster_embeddings_v31(emb_mat, on_arr, off_arr, max_k=6, dist_thr=dist_thr, use_merge=True, merge_cos_thr=merge_cos_thr)
        tids_r = cluster_embeddings_v31(emb_mat, on_arr, off_arr, max_k=6, dist_thr=dist_thr, use_merge=False, merge_cos_thr=merge_cos_thr)
        ev_m = [dict(e, track_id=int(tid)) for e, tid in zip(clean_ev, tids_m)]
        ev_r = [dict(e, track_id=int(tid)) for e, tid in zip(clean_ev, tids_r)]
        return ev_m, ev_r

    tids = cluster_embeddings_v31(emb_mat, on_arr, off_arr, max_k=6, dist_thr=dist_thr, use_merge=use_merge, merge_cos_thr=merge_cos_thr)
    return [dict(e, track_id=int(tid)) for e, tid in zip(clean_ev, tids)]


def transcribe_waveform_v6(
    model: StereoHarmNetV6Universal,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: Optional[int] = None,
    use_merge: bool = True,
    use_v6_slow_body: bool = True,
    return_both_clust: bool = False,
    return_pass1_too: bool = False,
    chunk_s: float = 12.0,
) -> Any:
    """Single-pass inference supporting both Pass-2 (`MERGED`/`RAW`) and zero-extra-pass Pass-1 ablation."""
    with torch.no_grad():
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


def _transcribe_waveform_v6_impl(
    model: StereoHarmNetV6Universal,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: Optional[int] = None,
    use_merge: bool = True,
    use_v6_slow_body: bool = True,
    return_both_clust: bool = False,
    return_pass1_too: bool = False,
    chunk_s: float = 12.0,
) -> Any:
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
        if return_pass1_too:
            return [], [], []
        return ([], []) if return_both_clust else []

    model.eval()
    sr_use = int(sr) if sr is not None else int(model.sr)
    if sr_use == int(model.sr):
        fe = model.frontend
    else:
        cache = getattr(model, "_sr_fe_cache", None)
        if cache is None:
            cache = {}
            setattr(model, "_sr_fe_cache", cache)
        fe_key = (sr_use, str(device))
        if fe_key not in cache:
            cache[fe_key] = StereoSCMFrontendV31(sr=sr_use, hop_s=HOP_S).to(device).eval()
        fe = cache[fe_key]

    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] * w[:, 0])) + float(np.mean(w[:, 1] * w[:, 1]))))
    if rms <= 1e-10:
        if return_pass1_too:
            return [], [], []
        return ([], []) if return_both_clust else []
    w_norm = (w / rms).astype(np.float32)

    w_t = torch.from_numpy(w_norm).unsqueeze(0).to(device)
    x_sym, x_anti, s0_all = fe.extract(w_t)
    T = int(x_sym.shape[2])

    chunk_f = int(round(chunk_s / HOP_S))
    overlap_f = 150
    if T <= chunk_f:
        out = model.forward_features(x_sym, x_anti)
        p_on = torch.sigmoid(out["onset_logit"][0]).cpu().numpy()
        p_off = torch.sigmoid(out["offset_logit"][0]).cpu().numpy()
        p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()
        emb_t = out["track_emb"][0].cpu().numpy()
        p1_on = torch.sigmoid(out["p1_onset_logit"][0]).cpu().numpy() if return_pass1_too else None
        p1_off = torch.sigmoid(out["p1_offset_logit"][0]).cpu().numpy() if return_pass1_too else None
        p1_fr = torch.sigmoid(out["p1_frame_logit"][0]).cpu().numpy() if return_pass1_too else None
    else:
        p_on = np.zeros((T, N_KEYS), dtype=np.float32)
        p_off = np.zeros((T, N_KEYS), dtype=np.float32)
        p_fr = np.zeros((T, N_KEYS), dtype=np.float32)
        emb_t = np.zeros((T, N_KEYS, model.n_emb_sym + model.n_emb_anti), dtype=np.float32)
        p1_on = np.zeros((T, N_KEYS), dtype=np.float32) if return_pass1_too else None
        p1_off = np.zeros((T, N_KEYS), dtype=np.float32) if return_pass1_too else None
        p1_fr = np.zeros((T, N_KEYS), dtype=np.float32) if return_pass1_too else None
        wt = np.zeros((T, 1), dtype=np.float32)
        step_f = max(120, chunk_f - 2 * overlap_f)
        s_idx = 0
        while s_idx < T:
            e_idx = min(T, s_idx + chunk_f)
            out_c = model.forward_features(x_sym[:, :, s_idx:e_idx, :], x_anti[:, :, s_idx:e_idx, :])
            L_c = e_idx - s_idx
            w_c = np.ones((L_c, 1), dtype=np.float32)
            if s_idx > 0:
                ramp = min(overlap_f, L_c // 2)
                w_c[:ramp, 0] = np.linspace(0.05, 1.0, ramp, dtype=np.float32)
            if e_idx < T:
                ramp = min(overlap_f, L_c // 2)
                w_c[-ramp:, 0] = np.linspace(1.0, 0.05, ramp, dtype=np.float32)
            p_on[s_idx:e_idx] += w_c * torch.sigmoid(out_c["onset_logit"][0]).cpu().numpy()
            p_off[s_idx:e_idx] += w_c * torch.sigmoid(out_c["offset_logit"][0]).cpu().numpy()
            p_fr[s_idx:e_idx] += w_c * torch.sigmoid(out_c["frame_logit"][0]).cpu().numpy()
            emb_t[s_idx:e_idx] += w_c[:, :, None] * out_c["track_emb"][0].cpu().numpy()
            if return_pass1_too and p1_on is not None and p1_off is not None and p1_fr is not None:
                p1_on[s_idx:e_idx] += w_c * torch.sigmoid(out_c["p1_onset_logit"][0]).cpu().numpy()
                p1_off[s_idx:e_idx] += w_c * torch.sigmoid(out_c["p1_offset_logit"][0]).cpu().numpy()
                p1_fr[s_idx:e_idx] += w_c * torch.sigmoid(out_c["p1_frame_logit"][0]).cpu().numpy()
            wt[s_idx:e_idx] += w_c
            if e_idx >= T:
                break
            s_idx += step_f
        p_on /= np.maximum(wt, 1e-6)
        p_off /= np.maximum(wt, 1e-6)
        p_fr /= np.maximum(wt, 1e-6)
        emb_t /= np.maximum(wt[:, :, None], 1e-6)
        emb_t /= np.maximum(np.linalg.norm(emb_t, axis=-1, keepdims=True), 1e-6)
        if return_pass1_too and p1_on is not None and p1_off is not None and p1_fr is not None:
            p1_on /= np.maximum(wt, 1e-6)
            p1_off /= np.maximum(wt, 1e-6)
            p1_fr /= np.maximum(wt, 1e-6)

    s0_med = s0_all[0, 1].cpu().numpy()
    s0_long = s0_all[0, 2].cpu().numpy()
    dur_clip = float(w.shape[0]) / float(sr_use)

    if return_pass1_too:
        ev_m, ev_r = decode_v6_probs(p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_clip, use_merge=True, use_v6_slow_body=use_v6_slow_body, return_both_clust=True)
        ev_p1 = decode_v6_probs(p1_on, p1_off, p1_fr, emb_t, s0_med, s0_long, dur_clip, use_merge=True, use_v6_slow_body=use_v6_slow_body, return_both_clust=False)
        return ev_m, ev_r, ev_p1
    return decode_v6_probs(p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_clip, use_merge=use_merge, use_v6_slow_body=use_v6_slow_body, return_both_clust=return_both_clust)


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StereoHarmNetV6Universal().to(dev).eval()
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
        e_sym_d = float(torch.max(torch.abs(o1["track_emb"][..., :10] - osw["track_emb"][..., :10])).item())
        e_ant_d = float(torch.max(torch.abs(o1["track_emb"][..., 10:] + osw["track_emb"][..., 10:])).item())
    assert d_sc == 0.0 and d_sw == 0.0 and e_sym_d == 0.0 and e_ant_d == 0.0, f"Symmetry fail: {d_sc}, {d_sw}, {e_sym_d}, {e_ant_d}"
    wz = np.zeros((44100, 2), dtype=np.float32)
    assert len(transcribe_waveform_v6(model, wz, device=dev, sr=44100)) == 0
    # Check GPU bf16 training memory on batch 8 x 6.0 s
    if dev.type == "cuda":
        model.train()
        torch.cuda.reset_peak_memory_stats(dev)
        wb = torch.randn(8, 44100 * 6, 2, device=dev) * 0.1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ob = model(wb)
            loss = ob["onset_logit"].mean() + ob["track_emb"].mean() + ob["s_hat_p1"].mean()
        loss.backward()
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
        print(f"[PASS] StereoHarmNetV6Universal: params={n_p:,} 2x={d_sc:.2e} swap={d_sw:.2e}/{e_sym_d:.2e}/{e_ant_d:.2e} dig_sil=0 peak_bf16_vram={peak_gb:.2f} GB")
    else:
        print(f"[PASS] StereoHarmNetV6Universal: params={n_p:,} 2x={d_sc:.2e} swap={d_sw:.2e}/{e_sym_d:.2e}/{e_ant_d:.2e} dig_sil=0")
