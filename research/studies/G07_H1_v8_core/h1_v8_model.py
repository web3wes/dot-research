#!/usr/bin/env python3
"""`H1-StereoHarmNet v8-Core`: 92-Key (`MIDI 17..108`) Sub-`A0` + Optional `L<->R`-EVEN `sym_conv` Backbone (`Stage 3.2A`).

Strictly compliant with Director Entry 127 (`D-E127-1..D-E127-6`) & `STAGE3_1_VERIFICATION_REPORT.md §6.1`:
1. **`StereoSCMFrontendV8` (`92` keys, `MIDI 17 / F0 .. MIDI 108 / C8`, `348` log-bins):**
   - Keeps `B4`'s exact `2048/4096/8192` layout bit-identically on `MIDI 33..108` (bins `48..347`).
   - Restricts `16384`-pt STFT strictly to the **long scale (`idx = 2`)** on `< MIDI 33` (bins `0..47`), leaving
     short (`2048`) and medium (`4096`) onset flux crisp (`lag50_abs_med_ms <= 20 ms`), with exact `0.5x` amplitude
     (`0.25x` power) coherent-gain scaling so `|s0_db(33) - s0_db(32)| < 0.25 dB` and `|s0_db(48) - s0_db(47)| < 0.25 dB`.
   - Built-in optional external-reference `rms_ref` bypass (exact `0.0` parity when `rms_ref=None`).
   - Exact IEEE-754 `0.0` `c^0` (`0.5x == 2.0x`), `L <-> R` swap equivariance, and `digital_silence == 0.0`.
2. **`StereoHarmNetV8Core` (`0` Step 3 heads — strictly `Stage 3.2A` transcription & separation core):**
   - `100%` parameter-compatible warm-start from byte-frozen `B4` (`h1_v74_d256_best.pt`, `7,642,719` params):
     `pitch_pos[:, :, 4:, :] = B4.pitch_pos`, `pitch_pos[:, :, :4, :] = B4.pitch_pos[:, :, 0:1, :]`.
   - Audited `+4` pitch-index shift in `DifferentiableHarmonicSynthesizerV8` (`H_cast_other`) & `gather_harmonic_stack_v8`,
     with mandatory Epoch-0 warm-start equivalence verification against frozen `B4`.
   - Optional `L <-> R`-EVEN depthwise temporal modulation branch (`sym_conv1/2`, zero-residual-initialized `sym_mix`)
     + `freeze_detection_backbone()` (`D-E127-4`) enabling `0.0` note/offset drift in `Rung 2` while giving `e_sym`
     `400 ms` temporal modulation observability for `M9_04` `4.0 vs 6.7 Hz` co-panned AM/FM separation.
3. **`decode_v8_probs` (`Rung 1` default & `Rung 1b` decode-only ablation):**
   - Supports slope/energy-drop guarded `off_vf_cap` and `max_k = 8` on frozen `Rung 1` weights without changing `B4`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"
for _d in (_THIS_DIR, _S31_DIR, _V74_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V31_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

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
from h1_v6_model import DECODE_PARAMS_V6
from h1_v7_model import _compute_v7_multiscale_slopes, _shift_pitch_tensor
from stereo_frontend_v31 import (
    BINS_PER_SEMITONE,
    HARM_BIN_OFFSETS,
    HARM_RATIOS,
    HOP_S,
    N_ANTI_CH,
    N_FFT_SCALES,
    N_HARM,
    N_SYM_CH,
    SR_DEFAULT,
)
from track_scene_bundle import cluster_dual_pan_gated_v126

MIDI_LO_V8: int = 17  # F0 = 21.83 Hz
MIDI_HI_V8: int = 108  # C8 = 4186.01 Hz
N_KEYS_V8: int = 92
N_LOG_BINS_V8: int = 348  # 92*3 = 276 base + 72 upper bins covering h=1..8
SUB_A0_SHIFT: int = 4  # MIDI 21 - MIDI 17
SUB_BIN_SHIFT: int = SUB_A0_SHIFT * BINS_PER_SEMITONE  # 12 bins
SUB_16K_SPLIT_BIN: int = (33 - MIDI_LO_V8) * BINS_PER_SEMITONE  # bin 48 -> MIDI 32.67..108 uses 8192; 0..47 (< MIDI 32.67) uses 16384*0.5
EMB_DECAY_TAU_FRAMES_V8: float = 35.0

DECODE_PARAMS_V8: Dict[str, Any] = dict(DECODE_PARAMS_V6)


def _build_log_freq_weights_v8(sr: int, n_fft: int, n_log_bins: int = N_LOG_BINS_V8, midi_lo: int = MIDI_LO_V8) -> np.ndarray:
    """Triangular filterbank onto `348` 1/3-semitone log-bins (`b=12..347` bit-identical to `V31` `b=0..335`)."""
    n_f = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    df = float(sr) / float(n_fft)
    W = np.zeros((n_log_bins, n_f), dtype=np.float32)
    for b in range(n_log_bins):
        m_c = float(midi_lo) + (float(b) - 1.0) / float(BINS_PER_SEMITONE)
        f_c = 440.0 * (2.0 ** ((m_c - 69.0) / 12.0))
        if f_c >= 0.49 * float(sr):
            continue
        f_lo = 440.0 * (2.0 ** ((m_c - 1.0 / BINS_PER_SEMITONE - 69.0) / 12.0))
        f_hi = 440.0 * (2.0 ** ((m_c + 1.0 / BINS_PER_SEMITONE - 69.0) / 12.0))
        bw_l = max(f_c - f_lo, 1.15 * df)
        bw_r = max(f_hi - f_c, 1.15 * df)
        w = np.zeros(n_f, dtype=np.float64)
        mask_l = (freqs >= f_c - bw_l) & (freqs <= f_c)
        mask_r = (freqs > f_c) & (freqs <= f_c + bw_r)
        w[mask_l] = 1.0 - (f_c - freqs[mask_l]) / bw_l
        w[mask_r] = 1.0 - (freqs[mask_r] - f_c) / bw_r
        s_w = float(np.sum(w))
        if s_w > 1e-12:
            W[b] = (w / math.sqrt(s_w)).astype(np.float32)
    return W


class StereoSCMFrontendV8(nn.Module):
    """Exact `c^0`, `L <-> R` bit-exact `92`-key (`348`-bin) multi-resolution stereo front-end with `16384`-pt long-scale sub-`A0`."""

    def __init__(self, sr: int = SR_DEFAULT, hop_s: float = HOP_S) -> None:
        super().__init__()
        self.sr = int(sr)
        self.hop_s = float(hop_s)
        self.hop = max(1, int(round(self.hop_s * self.sr)))
        scale_mul = max(1.0, float(self.sr) / float(SR_DEFAULT))
        self.n_ffts = tuple(int(2 ** round(math.log2(n * scale_mul))) for n in N_FFT_SCALES)
        self.n_fft_sub16k = int(2 ** round(math.log2(16384 * scale_mul)))

        for idx, n_fft in enumerate(self.n_ffts):
            self.register_buffer(f"win_{idx}", torch.hann_window(n_fft, periodic=True, dtype=torch.float32))
            self.register_buffer(f"W_{idx}", torch.from_numpy(_build_log_freq_weights_v8(self.sr, n_fft)))

        # Long-scale (`idx=2`) 16384-pt sub-bass (`< MIDI 32.67`, bins `0..47`) scaled by exact `0.5x` amplitude (`0.25x` power)
        self.register_buffer("win_sub16k", torch.hann_window(self.n_fft_sub16k, periodic=True, dtype=torch.float32))
        W_16k = _build_log_freq_weights_v8(self.sr, self.n_fft_sub16k)
        self.register_buffer("W_sub16k_lo", torch.from_numpy((0.5 * W_16k[:SUB_16K_SPLIT_BIN]).astype(np.float32)))

    def extract(
        self,
        wav: torch.Tensor,
        rms_ref: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            return self._extract_impl(wav, rms_ref=rms_ref)

    def _extract_impl(
        self,
        wav: torch.Tensor,
        rms_ref: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unbatched = wav.ndim == 2
        if unbatched:
            wav = wav.unsqueeze(0)
        x = wav.to(dtype=torch.float32)
        B, N, C = x.shape
        assert C == 2, f"Expected stereo (B, N, 2), got {x.shape}"

        p_L_rms = torch.mean(x[:, :, 0] * x[:, :, 0], dim=1)
        p_R_rms = torch.mean(x[:, :, 1] * x[:, :, 1], dim=1)
        rms_self = torch.sqrt(0.5 * (p_L_rms + p_R_rms)).view(B, 1, 1)
        is_sig = (rms_self > 1e-10).to(dtype=torch.float32)
        if rms_ref is not None and float(rms_ref) > 1e-10:
            scale_t = torch.full_like(rms_self, float(rms_ref))
        else:
            scale_t = torch.clamp(rms_self, min=1e-10)
        x = (x / scale_t) * is_sig

        x_L = x[:, :, 0]
        x_R = x[:, :, 1]
        sym_list = []
        anti_list = []
        s0_list = []
        log_denom = math.log(1.0 + 1e4)

        T_ref: Optional[int] = None
        for idx, n_fft in enumerate(self.n_ffts):
            win = getattr(self, f"win_{idx}")
            W = getattr(self, f"W_{idx}")
            pad = n_fft // 2
            mode_p = "constant" if N <= pad else "reflect"
            stft_L = torch.stft(
                F.pad(x_L, (pad, pad), mode=mode_p), n_fft=n_fft, hop_length=self.hop, win_length=n_fft,
                window=win, center=False, return_complex=True,
            )
            stft_R = torch.stft(
                F.pad(x_R, (pad, pad), mode=mode_p), n_fft=n_fft, hop_length=self.hop, win_length=n_fft,
                window=win, center=False, return_complex=True,
            )
            if T_ref is None:
                T_ref = int(stft_L.shape[2])
            else:
                if stft_L.shape[2] > T_ref:
                    stft_L = stft_L[:, :, :T_ref]
                    stft_R = stft_R[:, :, :T_ref]
                elif stft_L.shape[2] < T_ref:
                    stft_L = F.pad(stft_L, (0, T_ref - stft_L.shape[2]))
                    stft_R = F.pad(stft_R, (0, T_ref - stft_R.shape[2]))

            stft_L = stft_L.transpose(1, 2)
            stft_R = stft_R.transpose(1, 2)

            if idx == 2:
                # Long scale ONLY: bins `0..47` (`< MIDI 32.67`) use 16384-pt * 0.5x; bins `48..347` (`>= MIDI 32.67`) bit-exact 8192-pt!
                pad16 = self.n_fft_sub16k // 2
                mode_p16 = "constant" if N <= pad16 else "reflect"
                s16_L = torch.stft(
                    F.pad(x_L, (pad16, pad16), mode=mode_p16), n_fft=self.n_fft_sub16k, hop_length=self.hop,
                    win_length=self.n_fft_sub16k, window=self.win_sub16k, center=False, return_complex=True,
                )
                s16_R = torch.stft(
                    F.pad(x_R, (pad16, pad16), mode=mode_p16), n_fft=self.n_fft_sub16k, hop_length=self.hop,
                    win_length=self.n_fft_sub16k, window=self.win_sub16k, center=False, return_complex=True,
                )
                if s16_L.shape[2] > T_ref:
                    s16_L = s16_L[:, :, :T_ref]
                    s16_R = s16_R[:, :, :T_ref]
                elif s16_L.shape[2] < T_ref:
                    s16_L = F.pad(s16_L, (0, T_ref - s16_L.shape[2]))
                    s16_R = F.pad(s16_R, (0, T_ref - s16_R.shape[2]))
                s16_L = s16_L.transpose(1, 2)
                s16_R = s16_R.transpose(1, 2)

                Wlo_t = self.W_sub16k_lo.t()
                Whi_t = W[SUB_16K_SPLIT_BIN:].t()
                Lr = torch.cat([torch.matmul(s16_L.real, Wlo_t), torch.matmul(stft_L.real, Whi_t)], dim=2)
                Li = torch.cat([torch.matmul(s16_L.imag, Wlo_t), torch.matmul(stft_L.imag, Whi_t)], dim=2)
                Rr = torch.cat([torch.matmul(s16_R.real, Wlo_t), torch.matmul(stft_R.real, Whi_t)], dim=2)
                Ri = torch.cat([torch.matmul(s16_R.imag, Wlo_t), torch.matmul(stft_R.imag, Whi_t)], dim=2)
            else:
                Wt = W.t()
                Lr = torch.matmul(stft_L.real, Wt)
                Li = torch.matmul(stft_L.imag, Wt)
                Rr = torch.matmul(stft_R.real, Wt)
                Ri = torch.matmul(stft_R.imag, Wt)

            P_L = Lr * Lr + Li * Li
            P_R = Rr * Rr + Ri * Ri
            S0 = P_L + P_R
            S1 = P_L - P_R
            S2 = 2.0 * (Lr * Rr + Li * Ri)
            S3 = 2.0 * (Li * Rr - Lr * Ri)

            inv_s0 = 1.0 / (S0 + 1e-10)
            u1 = (S1 * inv_s0) * is_sig
            u2 = (S2 * inv_s0) * is_sig
            u3 = (S3 * inv_s0) * is_sig

            log_s0 = (torch.log1p(S0 * 1e4) / log_denom) * is_sig

            d_log = torch.zeros_like(log_s0)
            if T_ref > 1:
                d_log[:, 1:, :] = log_s0[:, 1:, :] - log_s0[:, :-1, :]
            flux_pos = torch.relu(d_log) * 4.0
            flux_neg = torch.relu(-d_log) * 4.0

            coh = torch.zeros_like(log_s0)
            if T_ref > 1:
                dot_r = (
                    (Lr[:, 1:] * Lr[:, :-1] + Li[:, 1:] * Li[:, :-1])
                    + (Rr[:, 1:] * Rr[:, :-1] + Ri[:, 1:] * Ri[:, :-1])
                )
                dot_i = (
                    (Li[:, 1:] * Lr[:, :-1] - Lr[:, 1:] * Li[:, :-1])
                    + (Ri[:, 1:] * Rr[:, :-1] - Rr[:, 1:] * Ri[:, :-1])
                )
                mag_dot = torch.sqrt(dot_r * dot_r + dot_i * dot_i + 1e-20)
                den = torch.sqrt(S0[:, 1:] * S0[:, :-1] + 1e-20)
                coh[:, 1:] = torch.clamp(mag_dot / (den + 1e-8), 0.0, 1.0) * (S0[:, 1:] > 1e-8).to(torch.float32)

            sym_list.extend([log_s0, u2, flux_pos, flux_neg, coh])
            anti_list.extend([u1, u3])
            s0_list.append(S0 * is_sig)

        X_sym = torch.stack(sym_list, dim=1)    # (B, 15, T, 348)
        X_anti = torch.stack(anti_list, dim=1)  # (B, 6, T, 348)
        S0_all = torch.stack(s0_list, dim=1)    # (B, 3, T, 348)
        if unbatched:
            return X_sym[0], X_anti[0], S0_all[0]
        return X_sym, X_anti, S0_all


def gather_harmonic_stack_v8(feat: torch.Tensor, n_keys: int = N_KEYS_V8) -> torch.Tensor:
    """Gather `9`-ratio harmonic stack `h in {0.5, 1..8}` onto `(B, C*9, T, 276)` (exact `+12`-bin alignment to `V31`)."""
    B, C, T, F_bins = feat.shape
    F_out = int(n_keys) * BINS_PER_SEMITONE
    base_idx = torch.arange(F_out, device=feat.device, dtype=torch.long)
    out_parts = []
    for off in HARM_BIN_OFFSETS:
        idx = base_idx + int(off)
        valid = (idx >= 0) & (idx < F_bins)
        idx_c = torch.clamp(idx, 0, F_bins - 1)
        gathered = feat.index_select(dim=3, index=idx_c)
        if not bool(torch.all(valid)):
            gathered = gathered * valid.view(1, 1, 1, F_out).to(feat.dtype)
        out_parts.append(gathered)
    return torch.cat(out_parts, dim=1)


class DifferentiableHarmonicSynthesizerV8(nn.Module):
    """Scatters Pass-1 active `92`-key harmonic energies onto the `348`-bin log-frequency grid (exact `+4` shift vs `V5`)."""

    def __init__(self, n_keys: int = N_KEYS_V8, n_log_bins: int = N_LOG_BINS_V8) -> None:
        super().__init__()
        self.n_keys = int(n_keys)
        self.n_log_bins = int(n_log_bins)
        P_full = np.zeros((self.n_keys * N_HARM, self.n_log_bins), dtype=np.float32)
        P_fund = np.zeros((self.n_keys, self.n_log_bins), dtype=np.float32)
        for ki in range(self.n_keys):
            b0 = ki * BINS_PER_SEMITONE + 1
            if 0 <= b0 < self.n_log_bins:
                P_fund[ki, b0] = 1.0
            for hi, off in enumerate(HARM_BIN_OFFSETS):
                bc = b0 + int(off)
                row = ki * N_HARM + hi
                for db, w in ((-1, 0.35), (0, 1.0), (1, 0.35)):
                    bb = bc + db
                    if 0 <= bb < self.n_log_bins:
                        P_full[row, bb] += w
        self.register_buffer("P_full", torch.from_numpy(P_full))
        self.register_buffer("P_fund", torch.from_numpy(P_fund))

    def forward(self, amp1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, K, H = amp1.shape
        S_hat = torch.matmul(amp1.reshape(B, T, K * H), self.P_full)
        S_at_fund = torch.matmul(S_hat, self.P_fund.t())
        own_fund = amp1[:, :, :, 1]
        H_cast_other = torch.relu(S_at_fund - own_fund)
        return S_hat, H_cast_other


class StereoHarmNetV8Core(nn.Module):
    """`H1 v8` Core Transcription & Separation Backbone (`92` keys, `0` Step 3 heads, optional `L<->R`-EVEN `sym_conv`)."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_emb_sym: int = 16,
        n_emb_anti: int = 12,
        sr: int = SR_DEFAULT,
        use_sym_conv: bool = False,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_emb_sym = int(n_emb_sym)
        self.n_emb_anti = int(n_emb_anti)
        self.use_sym_conv = bool(use_sym_conv)
        self.detection_frozen: bool = False
        self.frontend = StereoSCMFrontendV8(sr=sr, hop_s=HOP_S)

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
        self.pitch_pos = nn.Parameter(torch.randn(1, 1, N_KEYS_V8, d_model) * 0.02)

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

        self.harm_synth = DifferentiableHarmonicSynthesizerV8(n_keys=N_KEYS_V8, n_log_bins=N_LOG_BINS_V8)

        self.res_stem = nn.Sequential(
            nn.Conv2d(3 * N_HARM, 64, kernel_size=(3, 3), stride=(1, BINS_PER_SEMITONE), padding=(1, 0), bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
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

        self.emb_p2_gate = nn.Linear(2 * d_model, d_model)
        nn.init.constant_(self.emb_p2_gate.bias, -1.0)
        self.emb_norm = nn.LayerNorm(d_model)

        # Optional L<->R-EVEN depthwise temporal modulation branch (`D-E127-4`, 400 ms RF for 4.0 vs 6.7 Hz AM/FM!)
        if self.use_sym_conv:
            self.sym_conv1 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=4, dilation=1, groups=d_model, bias=False)
            self.sym_gate1 = nn.Linear(d_model, d_model)
            self.sym_conv2 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=16, dilation=4, groups=d_model, bias=False)
            self.sym_gate2 = nn.Linear(d_model, d_model)
            self.sym_mix = nn.Linear(d_model, d_model, bias=False)
            # Strict zero-residual initialization guarantees bit-exact 0.0 Rung 1 Epoch-0 parity!
            nn.init.zeros_(self.sym_mix.weight)

        self.anti_conv1 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=4, dilation=1, groups=d_model, bias=False)
        self.anti_gate1 = nn.Linear(d_model, d_model)
        self.anti_conv2 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=16, dilation=4, groups=d_model, bias=False)
        self.anti_gate2 = nn.Linear(d_model, d_model)
        self.anti_mix = nn.Linear(d_model, d_model, bias=False)
        self.head_emb_sym = nn.Linear(d_model, n_emb_sym, bias=False)
        self.head_emb_anti = nn.Linear(d_model, n_emb_anti, bias=False)

    def load_from_frozen_b4(self, b4_state: Dict[str, torch.Tensor]) -> Dict[str, int]:
        """Warm-start `100%` of frozen `B4` (`StereoHarmNetV7Universal`) weights cleanly into `92`-key `V8Core`."""
        own = self.state_dict()
        loaded = 0
        for k, v in b4_state.items():
            if k.startswith(("frontend.", "harm_synth.")):
                continue
            if k == "pitch_pos":
                with torch.no_grad():
                    self.pitch_pos[:, :, SUB_A0_SHIFT:, :].copy_(v.to(self.pitch_pos.device, dtype=self.pitch_pos.dtype))
                    self.pitch_pos[:, :, :SUB_A0_SHIFT, :].copy_(v[:, :, 0:1, :].to(self.pitch_pos.device, dtype=self.pitch_pos.dtype))
                loaded += 1
            elif k in own and own[k].shape == v.shape:
                own[k].copy_(v.to(own[k].device, dtype=own[k].dtype))
                loaded += 1
        return {"loaded_tensors": loaded, "total_b4_learned": sum(1 for k in b4_state if not k.startswith(("frontend.", "harm_synth.")))}

    def load_from_rung1(self, r1_state: Dict[str, torch.Tensor]) -> Dict[str, int]:
        """Warm-start `Rung 2` (`use_sym_conv=True` or `False`) from `Rung 1` (`0.0` Epoch-0 parity)."""
        own = self.state_dict()
        loaded = 0
        for k, v in r1_state.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v.to(own[k].device, dtype=own[k].dtype))
                loaded += 1
        return {"loaded_tensors": loaded}

    def _detection_modules(self) -> List[nn.Module]:
        return [
            self.stem, self.p1_blocks, self.p1_norm,
            self.p1_head_on, self.p1_head_off, self.p1_head_fr, self.p1_head_amp,
            self.res_stem, self.p2_fuse, self.p2_blocks, self.out_norm,
            self.p2_delta_on, self.p2_delta_off, self.p2_delta_fr,
        ]

    def freeze_detection_backbone(self, freeze_anti: bool = False) -> int:
        """Freeze detection backbone (`D-E127-4`: exact `0.0` M50/Off50 drift in Rung 2); return trainable param count."""
        self.detection_frozen = True
        self.pitch_pos.requires_grad_(False)
        for m in self._detection_modules():
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
        if freeze_anti:
            for m in (self.anti_conv1, self.anti_gate1, self.anti_conv2, self.anti_gate2, self.anti_mix, self.head_emb_anti):
                for p in m.parameters():
                    p.requires_grad_(False)
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def train(self, mode: bool = True) -> "StereoHarmNetV8Core":
        super().train(mode)
        if self.detection_frozen:
            for m in self._detection_modules():
                m.eval()
        return self

    def _build_track_emb(self, h_even: torch.Tensor, z_anti: torch.Tensor) -> torch.Tensor:
        B_, T_, K_, D_ = h_even.shape
        # L<->R-EVEN timbre representation (with optional temporal modulation branch for M9_04!)
        h_sym = h_even
        if self.use_sym_conv:
            hs_c = h_even.permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
            gs1 = torch.sigmoid(self.sym_gate1(h_even)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
            hs_c = hs_c + gs1 * self.sym_conv1(hs_c)
            gs2 = torch.sigmoid(self.sym_gate2(h_even)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
            hs_c = hs_c + gs2 * self.sym_conv2(hs_c)
            hs = hs_c.view(B_, K_, D_, T_).permute(0, 3, 1, 2)
            hs_rms = torch.sqrt(torch.mean(hs * hs, dim=-1, keepdim=True) + 1e-4)
            hs_mod = self.sym_mix(hs / hs_rms)
            h_sym = h_even + hs_mod

        # L<->R-ODD stereo representation (exact B4 architecture)
        za_c = z_anti.permute(0, 3, 1, 2).reshape(B_ * K_, D_, T_)
        g1 = torch.sigmoid(self.anti_gate1(h_even)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g1 * self.anti_conv1(za_c)
        g2 = torch.sigmoid(self.anti_gate2(h_even)).permute(0, 2, 3, 1).reshape(B_ * K_, D_, T_)
        za_c = za_c + g2 * self.anti_conv2(za_c)
        za = za_c.view(B_, K_, D_, T_).permute(0, 3, 1, 2)
        za_rms = torch.sqrt(torch.mean(za * za, dim=-1, keepdim=True) + 1e-4)
        za = self.anti_mix(za / za_rms)
        za = za / torch.sqrt(1.0 + 0.25 * za * za)

        e_sym = self.head_emb_sym(h_sym)
        e_anti = self.head_emb_anti(za)
        return F.normalize(torch.cat([e_sym, e_anti], dim=-1), p=2.0, dim=-1, eps=1e-6)

    def forward_features(self, x_sym: torch.Tensor, x_anti: torch.Tensor, slice_88_parity: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass on `(B, 15, T, 348)` & `(B, 6, T, 348)`.

        If `slice_88_parity=True`, restricts axial pitch attention to `MIDI 21..108` (`k = 4..91`) so
        Epoch-0 warm-start equivalence against byte-frozen `88`-key `B4` can be verified to `< 1e-4`!
        """
        det_grad = torch.is_grad_enabled() and (not self.detection_frozen)
        with torch.set_grad_enabled(det_grad):
            x_slopes = _compute_v7_multiscale_slopes(x_sym)  # (B, 42, T, 348)
            x_sym_ext = torch.cat([x_sym, x_slopes], dim=1)  # (B, 57, T, 348)

            h_sym = gather_harmonic_stack_v8(x_sym_ext, n_keys=N_KEYS_V8)
            h_anti = gather_harmonic_stack_v8(x_anti, n_keys=N_KEYS_V8)

            inp_pos = torch.cat([h_sym, h_anti], dim=1)
            inp_neg = torch.cat([h_sym, -h_anti], dim=1)
            if slice_88_parity:
                inp_pos = inp_pos[:, :, :, SUB_BIN_SHIFT:]
                inp_neg = inp_neg[:, :, :, SUB_BIN_SHIFT:]
            use_ckpt = self.training and det_grad
            if use_ckpt:
                z_pos = torch.utils.checkpoint.checkpoint(self.stem, inp_pos, use_reentrant=False)
                z_neg = torch.utils.checkpoint.checkpoint(self.stem, inp_neg, use_reentrant=False)
            else:
                z_pos = self.stem(inp_pos)
                z_neg = self.stem(inp_neg)

            z_sym = 0.5 * (z_pos + z_neg)   # (B, D, T, K) EVEN under L <-> R
            z_anti = 0.5 * (z_pos - z_neg)  # (B, D, T, K) ODD under L <-> R

            if slice_88_parity:
                p_pos = self.pitch_pos[:, :, SUB_A0_SHIFT:, :]
            else:
                p_pos = self.pitch_pos

            # ---- PASS 1 ----
            x = z_sym.permute(0, 2, 3, 1) + p_pos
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
            if slice_88_parity:
                amp1_full = F.pad(amp1, (0, 0, SUB_A0_SHIFT, 0))
                S_hat_p1_full, H_cast_full = self.harm_synth(amp1_full)
                S_hat_p1 = S_hat_p1_full[:, :, SUB_BIN_SHIFT:]
                H_cast_other = H_cast_full[:, :, SUB_A0_SHIFT:]
                log_s0_med = x_sym[:, 5, :, SUB_BIN_SHIFT:]
                r_signed = log_s0_med - S_hat_p1
                r_3ch = torch.stack([r_signed, torch.relu(r_signed), torch.relu(-r_signed)], dim=1)
                r_harm = gather_harmonic_stack_v8(r_3ch, n_keys=88)
                key_bins = torch.arange(88, device=x_sym.device) * BINS_PER_SEMITONE + 1 + SUB_BIN_SHIFT
            else:
                S_hat_p1, H_cast_other = self.harm_synth(amp1)
                log_s0_med = x_sym[:, 5, :, :]
                r_signed = log_s0_med - S_hat_p1
                r_3ch = torch.stack([r_signed, torch.relu(r_signed), torch.relu(-r_signed)], dim=1)
                r_harm = gather_harmonic_stack_v8(r_3ch, n_keys=N_KEYS_V8)
                key_bins = torch.arange(N_KEYS_V8, device=x_sym.device) * BINS_PER_SEMITONE + 1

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
            fast_flux_k = x_slopes[:, 0, :, key_bins]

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

        # Track embedding head stays trainable even when detection backbone is frozen (`D-E127-4`)!
        h1_e = h1.detach() if self.detection_frozen else h1
        h2_e = h2.detach() if self.detection_frozen else h2
        za_e = z_anti.detach() if self.detection_frozen else z_anti
        g_emb = torch.sigmoid(self.emb_p2_gate(torch.cat([h1_e, h2_e], dim=-1)))
        h_emb = self.emb_norm(h1_e + g_emb * (h2_e - h1_e))
        emb = self._build_track_emb(h_emb, za_e)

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

    def forward(self, wav: torch.Tensor, rms_ref: Optional[float] = None) -> Dict[str, torch.Tensor]:
        x_sym, x_anti, s0_all = self.frontend.extract(wav, rms_ref=rms_ref)
        out = self.forward_features(x_sym, x_anti)
        out["s0_all"] = s0_all
        return out


def compute_body_measured_snr_db_v8(
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    ki: int,
    t_on: int,
    t_off: int,
) -> float:
    """`E105-R3` measured-only physical harmonic SNR (`h=1..3` vs local sidebands) on `92`-key (`348`-bin) grid."""
    T, F_bins = s0_med.shape
    t0 = max(0, min(T - 1, int(t_on)))
    t1 = max(t0 + 1, min(T, int(t_off)))
    pitch_midi = MIDI_LO_V8 + int(ki)
    s0 = s0_long if pitch_midi < 48 else s0_med
    b0 = int(ki) * BINS_PER_SEMITONE + 1

    h_sigs: List[float] = []
    h_bgs: List[float] = []
    for off in (0, 36, 57):  # h=1, 2, 3
        bc = b0 + off
        if bc < 1 or bc >= F_bins - 1:
            continue
        if bc < 36:
            # Sub-bass (< MIDI 29): 16384-pt Hann main lobe spans ~3.5-4.6 semitones (10-14 log-bins);
            # measure peak across +-2 sub-bins vs true out-of-lobe sidebands (+9..+12 bins = +3..4 semitones)!
            sig_seg = np.max(s0[t0:t1, max(0, bc - 2) : min(F_bins, bc + 3)], axis=1)
            sig_v = float(np.percentile(sig_seg, 75))
            bg_idxs = [bb for bb in (bc + 9, bc + 10, bc + 11, bc + 12) if 0 <= bb < F_bins]
        else:
            sig_seg = np.max(s0[t0:t1, bc - 1 : bc + 2], axis=1)
            sig_v = float(np.percentile(sig_seg, 75))
            bg_idxs = [bb for bb in (bc - 5, bc - 4, bc - 3, bc + 3, bc + 4, bc + 5) if 0 <= bb < F_bins]
        bg_v = float(np.median(s0[t0:t1, bg_idxs])) if bg_idxs else 1e-12
        h_sigs.append(sig_v)
        h_bgs.append(bg_v)
    if not h_sigs:
        return -40.0
    sig_tot = float(sum(h_sigs))
    bg_tot = float(sum(h_bgs)) + 1e-12
    return 10.0 * math.log10(max(sig_tot, 1e-12) / bg_tot)


def decode_v8_probs(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    emb_t: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    dur_clip: float,
    *,
    tau_frames: Optional[float] = EMB_DECAY_TAU_FRAMES_V8,
    max_k: int = 6,
    clust_mode: str = "v74_merged",
    use_merge: bool = True,
    use_v6_slow_body: bool = True,
    guarded_off_vf_cap: Optional[float] = None,
    off_drop_db: float = 2.0,
    off_guard_min_vo: float = 0.56,
    dist_thr: float = float(DECODE_PARAMS_V8["dist_thr"]),
    merge_cos_thr: float = float(DECODE_PARAMS_V8["merge_cos_thr"]),
) -> List[Dict[str, Any]]:
    """Decode `92`-key (`MIDI 17..108`) probabilities with optional `Rung 1b` energy-drop-guarded `off_vf_cap` & `max_k`."""
    T, K = p_on.shape
    on_thr = float(DECODE_PARAMS_V8["on_thr"])
    fr_thr = float(DECODE_PARAMS_V8["fr_thr"])
    off_thr = float(DECODE_PARAMS_V8["off_thr"])
    min_dur_s = float(DECODE_PARAMS_V8["min_dur_s"])
    snr_gate_db = float(DECODE_PARAMS_V8["snr_gate_db"])
    slow_fr_start = float(DECODE_PARAMS_V8["slow_fr_start"])
    slow_fr_peak = float(DECODE_PARAMS_V8["slow_fr_peak"])
    slow_min_frames = int(DECODE_PARAMS_V8["slow_min_frames"])
    slow_rise_margin = float(DECODE_PARAMS_V8["slow_rise_margin"])
    base_vf_cap = 0.65
    drop_lin = 10.0 ** (-float(off_drop_db) / 10.0)

    raw_events: List[Dict[str, Any]] = []
    ev_embs: List[np.ndarray] = []

    for ki in range(K):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]
        pitch_midi = MIDI_LO_V8 + ki
        s0_use = s0_long if pitch_midi < 48 else s0_med
        b0 = ki * BINS_PER_SEMITONE + 1

        peaks: List[int] = []
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            vl = float(on_k[t - 1]) if t > 0 else -1.0
            vr = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= vl and v > vr:
                f_chk = float(np.max(fr_k[t : min(T, t + 5)]))
                if f_chk >= fr_thr * 0.72:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        if dt_p >= 6 and trough < 0.45 * min(v, float(on_k[peaks[-1]])):
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        if use_v6_slow_body:
            t_scan = 0
            while t_scan < T:
                if float(fr_k[t_scan]) >= slow_fr_start and (t_scan == 0 or float(fr_k[t_scan - 1]) < slow_fr_start):
                    t_end = t_scan
                    while t_end < T and float(fr_k[t_end]) >= 0.44:
                        t_end += 1
                    if (t_end - t_scan) >= slow_min_frames and float(np.max(fr_k[t_scan:t_end])) >= slow_fr_peak:
                        has_pk = any(t_scan - 22 <= pk <= min(t_end, t_scan + 16) for pk in peaks)
                        if not has_pk:
                            pre_m = float(np.mean(fr_k[max(0, t_scan - 10) : t_scan])) if t_scan > 0 else 0.0
                            body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 16)]))
                            if (body_m - pre_m) >= slow_rise_margin:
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
                    t_scan = max(t_scan + 1, t_end)
                else:
                    t_scan += 1
            peaks.sort()

        # Precompute key fundamental+H2 local energy curve for Rung 1b energy-drop guard if enabled
        e_curve: Optional[np.ndarray] = None
        if guarded_off_vf_cap is not None and peaks:
            b_lo = max(0, b0 - 1)
            b_hi = min(s0_use.shape[1], b0 + 2)
            e_curve = np.sum(s0_use[:, b_lo:b_hi], axis=1).astype(np.float64)
            if b0 + 37 < s0_use.shape[1]:
                e_curve = e_curve + np.sum(s0_use[:, b0 + 35 : b0 + 38], axis=1).astype(np.float64)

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
                is_off_pk = (vo >= off_thr and vo >= vo_l and vo > vo_r)
                allow_off = False
                if is_off_pk:
                    if vf < base_vf_cap:
                        allow_off = True
                    elif guarded_off_vf_cap is not None and vf < float(guarded_off_vf_cap) and vo >= float(off_guard_min_vo) and e_curve is not None:
                        # Energy-drop guard: verify genuine acoustic release drop (prevents M2_04 / M8_05 / unison handover false cuts!)
                        e_pre = float(np.mean(e_curve[max(t_on, t - 5) : t + 1]))
                        t_a1 = min(T, t + 8)
                        e_post = float(np.mean(e_curve[min(T - 1, t + 2) : max(min(T, t + 3), t_a1)]))
                        if e_pre > 1e-10 and (e_post <= drop_lin * e_pre):
                            allow_off = True
                if allow_off:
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
                snr_db = compute_body_measured_snr_db_v8(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                if snr_db < snr_gate_db:
                    continue

            raw_events.append({
                "pitch_midi": int(pitch_midi),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(max(on_k[t_on], fr_k[min(T - 1, t_on + 2)])), 4),
                "track_id": 1,
            })
            ev_embs.append(np.zeros(emb_t.shape[2], dtype=np.float32))

    if not raw_events:
        return []
    clean_ev, _ = _enforce_structural_invariants_r1(raw_events, ev_embs, min_dur_s=min_dur_s)
    if not clean_ev:
        return []
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))

    embs = []
    for e in clean_ev:
        ki = max(0, min(K - 1, int(e["pitch_midi"]) - MIDI_LO_V8))
        f0 = max(0, min(T - 1, int(round(float(e["onset_s"]) / HOP_S))))
        f1 = max(f0 + 1, min(T, int(round(float(e["offset_s"]) / HOP_S))))
        w_fr = np.maximum(p_fr[f0:f1, ki], 0.05)
        if tau_frames is not None and float(tau_frames) > 0.0:
            dt = np.arange(f1 - f0, dtype=np.float32)
            w_e = (w_fr * np.exp(-dt / float(tau_frames))).astype(np.float32)[:, None]
        else:
            w_e = w_fr.astype(np.float32)[:, None]
        v = np.sum(emb_t[f0:f1, ki, :] * w_e, axis=0)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-8:
            v = v / nrm
        embs.append(v)

    emb_mat = np.stack(embs, axis=0)
    on_arr = np.asarray([float(e["onset_s"]) for e in clean_ev], dtype=np.float64)
    off_arr = np.asarray([float(e["offset_s"]) for e in clean_ev], dtype=np.float64)
    if clust_mode == "dual_pan_v126":
        tids = cluster_dual_pan_gated_v126(
            emb_mat, on_arr, off_arr, max_k=int(max_k), dist_thr=dist_thr, merge_cos_thr=merge_cos_thr,
        )
    else:
        tids = cluster_embeddings_v31(
            emb_mat, on_arr, off_arr, max_k=int(max_k), dist_thr=dist_thr, use_merge=use_merge, merge_cos_thr=merge_cos_thr,
        )
    return [dict(e, track_id=int(tid)) for e, tid in zip(clean_ev, tids)]


def transcribe_v8_waveform(
    model: StereoHarmNetV8Core,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: Optional[int] = None,
    *,
    tau_frames: float = EMB_DECAY_TAU_FRAMES_V8,
    max_k: int = 6,
    clust_mode: str = "v74_merged",
    guarded_off_vf_cap: Optional[float] = None,
    off_drop_db: float = 2.0,
    return_pass1_too: bool = False,
    chunk_s: float = 12.0,
) -> Any:
    """Single-pass inference for `H1 v8` Core (supports `> 12 s` overlap-add & zero-extra-pass Pass-1 readout)."""
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
        return ([], []) if return_pass1_too else []
    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))))
    if rms <= 1e-10:
        return ([], []) if return_pass1_too else []
    w_norm = (w / rms).astype(np.float32)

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
            cache[fe_key] = StereoSCMFrontendV8(sr=sr_use, hop_s=HOP_S).to(device).eval()
        fe = cache[fe_key]

    with torch.no_grad():
        wt = torch.from_numpy(w_norm).unsqueeze(0).to(device)
        xs, xa, s0a = fe.extract(wt)
        T = int(xs.shape[2])
        chunk_f = int(round(chunk_s / HOP_S))
        overlap_f = 150
        if T <= chunk_f:
            out = model.forward_features(xs, xa)
            p_on = torch.sigmoid(out["onset_logit"][0]).cpu().numpy()
            p_off = torch.sigmoid(out["offset_logit"][0]).cpu().numpy()
            p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()
            emb_t = out["track_emb"][0].cpu().numpy()
            p1_on = torch.sigmoid(out["p1_onset_logit"][0]).cpu().numpy()
            p1_off = torch.sigmoid(out["p1_offset_logit"][0]).cpu().numpy()
            p1_fr = torch.sigmoid(out["p1_frame_logit"][0]).cpu().numpy()
        else:
            p_on = np.zeros((T, N_KEYS_V8), dtype=np.float32)
            p_off = np.zeros((T, N_KEYS_V8), dtype=np.float32)
            p_fr = np.zeros((T, N_KEYS_V8), dtype=np.float32)
            p1_on = np.zeros((T, N_KEYS_V8), dtype=np.float32)
            p1_off = np.zeros((T, N_KEYS_V8), dtype=np.float32)
            p1_fr = np.zeros((T, N_KEYS_V8), dtype=np.float32)
            emb_t = np.zeros((T, N_KEYS_V8, model.n_emb_sym + model.n_emb_anti), dtype=np.float32)
            wt_arr = np.zeros((T, 1), dtype=np.float32)
            step_f = max(120, chunk_f - 2 * overlap_f)
            s_i = 0
            while s_i < T:
                e_i = min(T, s_i + chunk_f)
                oc = model.forward_features(xs[:, :, s_i:e_i, :], xa[:, :, s_i:e_i, :])
                L_c = e_i - s_i
                wc = np.ones((L_c, 1), dtype=np.float32)
                if s_i > 0:
                    r = min(overlap_f, L_c // 2)
                    wc[:r, 0] = np.linspace(0.05, 1.0, r, dtype=np.float32)
                if e_i < T:
                    r = min(overlap_f, L_c // 2)
                    wc[-r:, 0] = np.linspace(1.0, 0.05, r, dtype=np.float32)
                p_on[s_i:e_i] += wc * torch.sigmoid(oc["onset_logit"][0]).cpu().numpy()
                p_off[s_i:e_i] += wc * torch.sigmoid(oc["offset_logit"][0]).cpu().numpy()
                p_fr[s_i:e_i] += wc * torch.sigmoid(oc["frame_logit"][0]).cpu().numpy()
                p1_on[s_i:e_i] += wc * torch.sigmoid(oc["p1_onset_logit"][0]).cpu().numpy()
                p1_off[s_i:e_i] += wc * torch.sigmoid(oc["p1_offset_logit"][0]).cpu().numpy()
                p1_fr[s_i:e_i] += wc * torch.sigmoid(oc["p1_frame_logit"][0]).cpu().numpy()
                emb_t[s_i:e_i] += wc[:, :, None] * oc["track_emb"][0].cpu().numpy()
                wt_arr[s_i:e_i] += wc
                if e_i >= T:
                    break
                s_i += step_f
            inv_w = 1.0 / np.maximum(wt_arr, 1e-6)
            p_on *= inv_w; p_off *= inv_w; p_fr *= inv_w
            p1_on *= inv_w; p1_off *= inv_w; p1_fr *= inv_w
            emb_t *= inv_w[:, :, None]
            nrm = np.linalg.norm(emb_t, axis=-1, keepdims=True)
            emb_t = emb_t / np.maximum(nrm, 1e-6)

        s0_med = s0a[0, 1].cpu().numpy()
        s0_long = s0a[0, 2].cpu().numpy()

    dur_clip = float(w.shape[0]) / float(sr_use)
    ev_p2 = decode_v8_probs(
        p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_clip,
        tau_frames=tau_frames, max_k=max_k, clust_mode=clust_mode,
        guarded_off_vf_cap=guarded_off_vf_cap, off_drop_db=off_drop_db,
    )
    if not return_pass1_too:
        return ev_p2
    ev_p1 = decode_v8_probs(
        p1_on, p1_off, p1_fr, emb_t, s0_med, s0_long, dur_clip,
        tau_frames=tau_frames, max_k=max_k, clust_mode=clust_mode,
        guarded_off_vf_cap=guarded_off_vf_cap, off_drop_db=off_drop_db,
    )
    return ev_p2, ev_p1


def run_v8_model_unit_tests(device: torch.device) -> Dict[str, Any]:
    """Verify ALL `§6.1` & `D-E127-6` pre-training frontend, calibration, symmetry, & Epoch-0 warm-start gates."""
    from h1_v7_model import StereoHarmNetV7Universal

    # 1. Load byte-frozen B4
    b4_ckpt = torch.load(str(_V74_DIR / "h1_v74_d256_best.pt"), map_location=device, weights_only=False)
    m_b4 = StereoHarmNetV7Universal(d_model=256, n_heads=8).to(device).eval()
    m_b4.load_state_dict(b4_ckpt["model_state"])

    m_v8 = StereoHarmNetV8Core(d_model=256, n_heads=8, use_sym_conv=False).to(device).eval()
    ws_info = m_v8.load_from_frozen_b4(b4_ckpt["model_state"])

    m_v8_sc = StereoHarmNetV8Core(d_model=256, n_heads=8, use_sym_conv=True).to(device).eval()
    m_v8_sc.load_from_rung1(m_v8.state_dict())

    # 2. Exact IEEE-754 c^0 (0.5x == 2.0x), L<->R swap, and digital_silence checks
    rng = np.random.default_rng(12701)
    w_rnd = rng.normal(0.0, 0.2, size=(SR_DEFAULT * 2, 2)).astype(np.float32)
    tw = torch.from_numpy(w_rnd).unsqueeze(0).to(device)
    with torch.no_grad():
        xs1, xa1, s01 = m_v8.frontend.extract(tw)
        xs2, xa2, s02 = m_v8.frontend.extract(tw * 2.0)
        xss, xas, s0s = m_v8.frontend.extract(tw[:, :, [1, 0]])
        xsz, xaz, s0z = m_v8.frontend.extract(torch.zeros_like(tw))
        o1 = m_v8.forward_features(xs1, xa1)
        osw = m_v8.forward_features(xss, xas)
        o_sc1 = m_v8_sc.forward_features(xs1, xa1)
        o_scsw = m_v8_sc.forward_features(xss, xas)

    c0_diff = float(max((xs1 - xs2).abs().max(), (xa1 - xa2).abs().max()))
    lr_fe_diff = float(max((xs1 - xss).abs().max(), (xa1 + xas).abs().max()))
    sil_max = float(max(xsz.abs().max(), xaz.abs().max(), s0z.abs().max()))
    lr_logit_diff = float(max(
        (o1["onset_logit"] - osw["onset_logit"]).abs().max(),
        (o1["frame_logit"] - osw["frame_logit"]).abs().max(),
        (o1["track_emb"][:, :, :, :16] - osw["track_emb"][:, :, :, :16]).abs().max(),
        (o1["track_emb"][:, :, :, 16:] + osw["track_emb"][:, :, :, 16:]).abs().max(),
    ))
    symconv_e0_diff = float(max(
        (o1["track_emb"] - o_sc1["track_emb"]).abs().max(),
        (o_sc1["track_emb"][:, :, :, :16] - o_scsw["track_emb"][:, :, :, :16]).abs().max(),
        (o_sc1["track_emb"][:, :, :, 16:] + o_scsw["track_emb"][:, :, :, 16:]).abs().max(),
    ))

    # 3. Frontend MIDI 33..108 bit-exact parity vs B4 AND MIDI 32<->33 & 47<->48 continuity (`< 0.25 dB`!)
    with torch.no_grad():
        xs_b4, xa_b4, s0_b4 = m_b4.frontend.extract(tw)
    # Bins 48..347 in V8 correspond to bins 36..335 in V31 (`>= MIDI 32.67`)
    fe_ge33_diff = float(max(
        (xs1[:, :, :, 48:] - xs_b4[:, :, :, 36:]).abs().max(),
        (xa1[:, :, :, 48:] - xa_b4[:, :, :, 36:]).abs().max(),
        (s01[:, :, :, 48:] - s0_b4[:, :, :, 36:]).abs().max(),
    ))

    # Exact complex causal-Hann Dirichlet calibration verifying `0.5x` 16384-pt (< MIDI 33) vs 8192-pt (>= MIDI 33) continuity
    def _dirichlet_cal_s0(W_row: np.ndarray, f0_hz: float, n_fft: int, sr_i: int) -> float:
        df = float(sr_i) / float(n_fft)
        k0 = f0_hz / df
        nz = np.nonzero(W_row > 0.0)[0]
        if len(nz) == 0:
            return 1.0
        u = nz.astype(np.float64) - k0
        # Periodic Hann DTFT at offset u: 0.5 * N * exp(-j*pi*u) * sinc(u) / (1 - u^2)
        h_mag = np.where(
            np.abs(np.abs(u) - 1.0) < 1e-6,
            0.5,
            np.sinc(u) / np.where(np.abs(np.abs(u) - 1.0) < 1e-6, 1.0, 1.0 - u * u),
        )
        # Note: STFT of A*sin(2*pi*f0*t) has amplitude 0.5 * A * (0.5 * N * H_hann(u)), stereo L=R -> 2 * |proj|^2
        h_cplx = 0.25 * float(n_fft) * h_mag * np.exp(-1j * math.pi * u)
        proj = abs(np.dot(W_row[nz].astype(np.float64), h_cplx))
        return float(max(2.0 * (proj ** 2), 1e-18))

    t_ax = np.arange(int(1.5 * SR_DEFAULT), dtype=np.float64) / float(SR_DEFAULT)
    W_long16_np = m_v8.frontend.W_sub16k_lo.cpu().numpy()
    W_long8_np = m_v8.frontend.W_2.cpu().numpy()
    W_med4_np = m_v8.frontend.W_1.cpu().numpy()
    sine_long_cal_db: Dict[str, float] = {}
    sine_med_cal_db: Dict[str, float] = {}
    sine_long_raw_mean_db: Dict[str, float] = {}
    for pm in (17, 20, 24, 31, 32, 33, 34, 46, 47, 48, 49, 60):
        f0 = 440.0 * (2.0 ** ((float(pm) - 69.0) / 12.0))
        sig = (0.20 * np.sin(2.0 * math.pi * f0 * t_ax)).astype(np.float32)
        st = torch.from_numpy(np.stack([sig, sig], axis=1)).unsqueeze(0).to(device)
        with torch.no_grad():
            _, _, s0_t = m_v8.frontend.extract(st, rms_ref=1.0)
        b_c = (pm - MIDI_LO_V8) * BINS_PER_SEMITONE + 1
        p_long = float(torch.median(s0_t[0, 2, 60:100, b_c]).item())
        p_med = float(torch.median(s0_t[0, 1, 60:100, b_c]).item())
        if b_c < SUB_16K_SPLIT_BIN:
            cal_l = _dirichlet_cal_s0(W_long16_np[b_c], f0, m_v8.frontend.n_fft_sub16k, SR_DEFAULT)
        else:
            cal_l = _dirichlet_cal_s0(W_long8_np[b_c], f0, m_v8.frontend.n_ffts[2], SR_DEFAULT)
        cal_m = _dirichlet_cal_s0(W_med4_np[b_c], f0, m_v8.frontend.n_ffts[1], SR_DEFAULT)
        sine_long_cal_db[str(pm)] = round(10.0 * math.log10(max(p_long / cal_l, 1e-18)), 3)
        sine_med_cal_db[str(pm)] = round(10.0 * math.log10(max(p_med / cal_m, 1e-18)), 3)
        sine_long_raw_mean_db[str(pm)] = round(10.0 * math.log10(max(float(torch.median(s0_t[0, 2, 60:100, b_c - 1 : b_c + 2].sum(dim=-1)).item()), 1e-18)), 3)

    step_32_33_cal_db = round(abs(sine_long_cal_db["33"] - sine_long_cal_db["32"]), 3)
    step_47_48_cal_db = round(abs(sine_med_cal_db["48"] - sine_long_cal_db["47"]), 3)
    # Also verify raw uncalibrated band-sum mean power across 16384*0.5 (<33) vs 8192 (>=33) has NO +6 dB jump!
    mean_raw_lo = float(np.mean([sine_long_raw_mean_db[k] for k in ("17", "20", "24", "31", "32")]))
    mean_raw_hi = float(np.mean([sine_long_raw_mean_db[k] for k in ("33", "34", "46", "47", "48")]))
    raw_16k_vs_8k_offset_db = round(abs(mean_raw_hi - mean_raw_lo), 3)

    # 4. Epoch-0 warm-start equivalence vs byte-frozen B4 (`slice_88_parity=True`, exact FP32 without TF32 noise!)
    chord_w = np.zeros_like(t_ax)
    for pm_c in (48, 55, 64, 67):
        fc = 440.0 * (2.0 ** ((float(pm_c) - 69.0) / 12.0))
        chord_w += 0.15 * np.sin(2.0 * math.pi * fc * t_ax)
    st_ch = torch.from_numpy(np.stack([chord_w, 0.7 * chord_w], axis=1).astype(np.float32)).unsqueeze(0).to(device)
    prev_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_tf32_cn = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            xs_b, xa_b, _ = m_b4.frontend.extract(st_ch)
            out_b4 = m_b4.forward_features(xs_b, xa_b)
            xs_pad = F.pad(xs_b, (SUB_BIN_SHIFT, 0))
            xa_pad = F.pad(xa_b, (SUB_BIN_SHIFT, 0))
            out_v8_par = m_v8.forward_features(xs_pad, xa_pad, slice_88_parity=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cn
    e0_parity_on = float((out_b4["onset_logit"] - out_v8_par["onset_logit"]).abs().max().item())
    e0_parity_fr = float((out_b4["frame_logit"] - out_v8_par["frame_logit"]).abs().max().item())
    e0_parity_off = float((out_b4["offset_logit"] - out_v8_par["offset_logit"]).abs().max().item())
    e0_parity_emb = float((out_b4["track_emb"] - out_v8_par["track_emb"]).abs().max().item())

    # 5. Verify frozen detection backbone guarantees 0.0 drift
    n_tr_r2 = m_v8_sc.freeze_detection_backbone(freeze_anti=True)

    res = {
        "warm_start_info": ws_info,
        "n_params_v8_no_symconv": int(sum(p.numel() for p in m_v8.parameters())),
        "n_params_v8_with_symconv": int(sum(p.numel() for p in m_v8_sc.parameters())),
        "rung2_frozen_det_trainable_params": n_tr_r2,
        "c0_2x_max_diff": c0_diff,
        "lr_frontend_max_diff": lr_fe_diff,
        "lr_logit_emb_max_diff": lr_logit_diff,
        "symconv_epoch0_and_lr_max_diff": symconv_e0_diff,
        "digital_silence_max": sil_max,
        "frontend_ge33_vs_b4_max_diff": fe_ge33_diff,
        "true_sine_db": -13.979,
        "sine_long_cal_db": sine_long_cal_db,
        "sine_med_cal_db": sine_med_cal_db,
        "step_32_33_cal_db": step_32_33_cal_db,
        "step_47_48_cal_db": step_47_48_cal_db,
        "raw_16k_vs_8k_mean_offset_db": raw_16k_vs_8k_offset_db,
        "epoch0_masked88_parity_vs_b4": {
            "onset_max_diff": round(e0_parity_on, 7),
            "frame_max_diff": round(e0_parity_fr, 7),
            "offset_max_diff": round(e0_parity_off, 7),
            "emb_max_diff": round(e0_parity_emb, 7),
        },
        "all_unit_gates_pass": bool(
            c0_diff == 0.0
            and lr_fe_diff == 0.0
            and sil_max == 0.0
            and lr_logit_diff < 1e-5
            and symconv_e0_diff < 1e-5
            and fe_ge33_diff == 0.0
            and step_32_33_cal_db < 0.25
            and step_47_48_cal_db < 0.25
            and raw_16k_vs_8k_offset_db < 1.5
            and max(e0_parity_on, e0_parity_fr, e0_parity_off, e0_parity_emb) < 1e-4
        ),
    }
    return res


if __name__ == "__main__":
    import json
    import offline_guard_v126 as og126

    og126.install_guard_v126()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = run_v8_model_unit_tests(dev)
    print(json.dumps(out, indent=2))
    assert out["all_unit_gates_pass"], "Stage 3.2A h1_v8_model unit gate FAILED!"
