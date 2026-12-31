#!/usr/bin/env python3
"""Bit-Exact IEEE-754 `0.0` `v2`-Range (`-40 dB`, `336` bins, `h = 0.5, 1..8`) Stereo SCM Front-End for `H1 v3.1`.

Strict `1`-factor isolation (`Option 1`):
- Preserves `H1 v2`'s exact proven `-40 dB` log-power compression (`log1p(S0 * 1e4)`), `336`-bin
  `3`-scale log-frequency grid, `9`-ratio harmonic stack (`h = 0.5, 1..8`), and NO `+30 dB`
  `-70 dB` / `local_prom` room-tail amplification (eliminating `v3`'s `+1,055` reverb-tail echoes
  and `+951` upper harmonic ghosts).
- Retains `v3`'s exact IEEE-754 `0.00e+00` bit-identical symmetries: commutative global RMS
  (`0.5 * (p_L + p_R)`), identical-shape `(B, N)` separate L/R STFTs, and parenthesized
  `(L_term) + (R_term)` complex phase coherence (`scale 2x == 0.0`, `L <-> R == 0.0`, `sil == 0.0`).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR_DEFAULT = 44100
HOP_S = 0.010
MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88
BINS_PER_SEMITONE = 3
N_LOG_BINS = 336  # 88*3 = 264 base + 72 upper bins covering h=1..8
N_FFT_SCALES: Tuple[int, int, int] = (2048, 4096, 8192)
HARM_RATIOS: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
HARM_BIN_OFFSETS: Tuple[int, ...] = tuple(int(round(12.0 * math.log2(h) * BINS_PER_SEMITONE)) for h in HARM_RATIOS)
N_HARM = len(HARM_RATIOS)  # 9
N_SYM_CH = 15  # 3 scales x (log_s0, u2, flux_pos, flux_neg, coh)
N_ANTI_CH = 6  # 3 scales x (u1, u3)


def _build_log_freq_weights(sr: int, n_fft: int) -> np.ndarray:
    """Triangular filterbank projecting linear STFT bins onto `336` log-spaced 1/3-semitone bins."""
    n_f = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    df = float(sr) / float(n_fft)
    W = np.zeros((N_LOG_BINS, n_f), dtype=np.float32)
    for b in range(N_LOG_BINS):
        m_c = float(MIDI_LO) + (float(b) - 1.0) / float(BINS_PER_SEMITONE)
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


class StereoSCMFrontendV31(nn.Module):
    """Exact `c^0`, `L <-> R` bit-exact `v2`-range (`-40 dB`, `336` bins) multi-resolution stereo front-end."""

    def __init__(self, sr: int = SR_DEFAULT, hop_s: float = HOP_S) -> None:
        super().__init__()
        self.sr = int(sr)
        self.hop_s = float(hop_s)
        self.hop = max(1, int(round(self.hop_s * self.sr)))
        scale_mul = max(1.0, float(self.sr) / float(SR_DEFAULT))
        self.n_ffts = tuple(int(2 ** round(math.log2(n * scale_mul))) for n in N_FFT_SCALES)
        for idx, n_fft in enumerate(self.n_ffts):
            self.register_buffer(f"win_{idx}", torch.hann_window(n_fft, periodic=True, dtype=torch.float32))
            self.register_buffer(f"W_{idx}", torch.from_numpy(_build_log_freq_weights(self.sr, n_fft)))

    @torch.no_grad()
    def extract(self, wav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unbatched = wav.ndim == 2
        if unbatched:
            wav = wav.unsqueeze(0)
        x = wav.to(dtype=torch.float32)
        B, N, C = x.shape
        assert C == 2, f"Expected stereo (B, N, 2), got {x.shape}"

        p_L_rms = torch.mean(x[:, :, 0] * x[:, :, 0], dim=1)
        p_R_rms = torch.mean(x[:, :, 1] * x[:, :, 1], dim=1)
        rms = torch.sqrt(0.5 * (p_L_rms + p_R_rms)).view(B, 1, 1)
        is_sig = (rms > 1e-10).to(dtype=torch.float32)
        x = (x / torch.clamp(rms, min=1e-10)) * is_sig

        x_L = x[:, :, 0]
        x_R = x[:, :, 1]
        sym_list = []
        anti_list = []
        s0_list = []
        log_denom = math.log(1.0 + 1e4)

        T_ref: int | None = None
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

            # Exact `v2` `-40 dB` log-power compression (no `-70 dB` noise-floor boost!)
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

        X_sym = torch.stack(sym_list, dim=1)    # (B, 15, T, 336)
        X_anti = torch.stack(anti_list, dim=1)  # (B, 6, T, 336)
        S0_all = torch.stack(s0_list, dim=1)    # (B, 3, T, 336)
        if unbatched:
            return X_sym[0], X_anti[0], S0_all[0]
        return X_sym, X_anti, S0_all


def gather_harmonic_stack_v31(feat: torch.Tensor) -> torch.Tensor:
    """Gather `9`-ratio harmonic stack `h in {0.5, 1..8}` onto `(B, C*9, T, 264)`."""
    B, C, T, F_bins = feat.shape
    F_out = N_KEYS * BINS_PER_SEMITONE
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


if __name__ == "__main__":
    fe = StereoSCMFrontendV31(sr=44100)
    rng = np.random.default_rng(107)
    w = rng.normal(0.0, 0.2, size=(44100 * 2, 2))
    tw = torch.from_numpy(w)
    xs1, xa1, _ = fe.extract(tw)
    xs2, xa2, _ = fe.extract(tw * 2.0)
    xss, xas, _ = fe.extract(tw[:, [1, 0]])
    xsz, xaz, _ = fe.extract(torch.zeros_like(tw))
    print(f"v31 shapes: {tuple(xs1.shape)} {tuple(xa1.shape)}")
    print(f"2x diff: {float((xs1 - xs2).abs().max())} {float((xa1 - xa2).abs().max())}")
    print(f"swap diff: {float((xs1 - xss).abs().max())} {float((xa1 + xas).abs().max())}")
    print(f"silence max: {float(xsz.abs().max())} {float(xaz.abs().max())}")
