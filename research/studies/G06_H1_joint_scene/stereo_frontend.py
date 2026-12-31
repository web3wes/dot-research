#!/usr/bin/env python3
"""Exact-Symmetry Multi-Resolution Complex Stereo (`2x2` Hermitian SCM) Front-End.

Preserves complete stereo evidence without mono collapse (`EVIDENCE_PRESERVATION.md`):
- Exact `c^0` global gain invariance (`0.5x == 2.0x` to float precision; exact zero on silence).
- Exact `L <-> R` channel equivariance: symmetric channels `(log_S0, u2, flux_pos, flux_neg, coh)`
  are identically invariant; antisymmetric channels `(u1 = ILD_lin, u3 = IPD_sin)` negate exactly.
- `3` simultaneous window scales (`short = 1024 [23 ms]`, `med = 4096 [93 ms]`, `long = 16384 [372 ms]`)
  at unified `10.0 ms` hop (`hop = 441` at `44.1 kHz`), projected onto `336` log-frequency bins
  (`3` bins/semitone from `MIDI 21 [27.5 Hz]` through `MIDI 132.67 [17,390 Hz]`).
- Built-in harmonic-stack gatherer (`h = 0.5, 1, 2, 3, 4, 5, 6, 7, 8`) preserving `3`-bin/st fine
  sub-semitone structure around every key `k in [21..108]`.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

SR_DEFAULT = 44100
HOP_S = 0.010
MIDI_LO = 21
N_KEYS = 88
BINS_PER_SEMITONE = 3
N_OCT_EXTRA = 24  # +24 semitones above MIDI 108 (up to MIDI 132 = ~16.7 kHz) for upper harmonics
N_LOG_BINS = (N_KEYS + N_OCT_EXTRA) * BINS_PER_SEMITONE  # 336 bins (`MIDI 21.00 .. 132.67`)

# Harmonic stack offsets in `3`-bin/semitone steps (`h = 0.5, 1, 2, 3, 4, 5, 6, 7, 8`)
HARM_RATIOS: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
HARM_BIN_OFFSETS: Tuple[int, ...] = tuple(int(round(12.0 * BINS_PER_SEMITONE * math.log2(h))) for h in HARM_RATIOS)


def build_cqt_projection_matrix(
    n_fft: int,
    sr: int = SR_DEFAULT,
    n_bins: int = N_LOG_BINS,
    bins_per_st: int = BINS_PER_SEMITONE,
    midi_lo: int = MIDI_LO,
) -> np.ndarray:
    """Build power-preserving narrowband Gaussian log-frequency projection matrix `(n_bins, n_fft//2+1)`.

    Linear complex projection preserves inter-channel phase `(L, R)` for exact `2x2` Hermitian SCM
    estimation while respecting the finite resolution of each FFT scale (`min_bw >= 0.9 * df`).
    """
    n_freq = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    df = float(sr) / float(n_fft)
    # Center frequencies symmetrically: `bin = 3*k + 1` is exact `MIDI (21+k).00`, flanked by `±33 ct`
    midis = float(midi_lo) + (np.arange(n_bins, dtype=np.float64) - 1.0) / float(bins_per_st)
    f_c = 440.0 * (2.0 ** ((midis - 69.0) / 12.0))
    # Log-frequency Gaussian half-width (~0.55 bin spacing), floored by FFT main-lobe width
    bw_cqt = f_c * (2.0 ** (0.55 / (12.0 * float(bins_per_st))) - 1.0)
    sigma_hz = np.maximum(bw_cqt, 0.75 * df)

    W = np.zeros((n_bins, n_freq), dtype=np.float32)
    f_nyq = 0.495 * float(sr)
    for b in range(n_bins):
        fc = float(f_c[b])
        if fc >= f_nyq:
            continue
        sig = float(sigma_hz[b])
        lo_i = max(1, int(math.floor((fc - 3.2 * sig) / df)))
        hi_i = min(n_freq - 1, int(math.ceil((fc + 3.2 * sig) / df)))
        if hi_i < lo_i:
            continue
        f_sub = freqs[lo_i : hi_i + 1]
        w = np.exp(-0.5 * ((f_sub - fc) / sig) ** 2)
        # L2-normalize kernel weights so white noise has flat power across bins
        nrm = math.sqrt(float(np.sum(w * w)) + 1e-18)
        W[b, lo_i : hi_i + 1] = (w / nrm).astype(np.float32)
    return W


class StereoSCMFrontend(nn.Module):
    """Exact `c^0`-invariant, `L <-> R`-equivariant 3-scale Complex Stereo SCM front-end."""

    def __init__(self, sr: int = SR_DEFAULT, hop_s: float = HOP_S) -> None:
        super().__init__()
        self.sr = int(sr)
        self.hop_s = float(hop_s)
        self.hop = int(round(sr * hop_s))
        self.n_ffts = (1024, 4096, 16384)
        for idx, n_fft in enumerate(self.n_ffts):
            win = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)
            # Energy-normalized Hann window across scales
            win = win / torch.sqrt(torch.sum(win * win))
            W = torch.from_numpy(build_cqt_projection_matrix(n_fft, sr=sr))
            self.register_buffer(f"win_{idx}", win, persistent=False)
            self.register_buffer(f"W_{idx}", W, persistent=False)

    @torch.no_grad()
    def extract(self, wav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract `(X_sym, X_anti, S0_med)` from stereo waveform `wav (B, N, 2)` or `(N, 2)`.

        Returns:
          - `X_sym`: `(B, C_sym=15, T, N_LOG_BINS=336)` — strictly `L <-> R` INVARIANT:
            per scale (3 scales x 5 chans): `[log_S0, u2_cos_ipd, flux_pos, flux_neg, phase_coh]`
          - `X_anti`: `(B, C_anti=6, T, N_LOG_BINS=336)` — strictly `L <-> R` ANTISYMMETRIC:
            per scale (3 scales x 2 chans): `[u1_ild, u3_sin_ipd]`
          - `S0_raw_med`: `(B, 3, T, N_LOG_BINS)` linear power `(short, med, long)` after `c^0` RMS norm.
        """
        unbatched = wav.ndim == 2
        if unbatched:
            wav = wav.unsqueeze(0)
        x = wav.to(dtype=torch.float32)
        B, N, C = x.shape
        assert C == 2, f"Expected stereo (B, N, 2), got {x.shape}"

        # Exact `c^0` global RMS normalization (digital silence -> exact 0!)
        rms = torch.sqrt(torch.mean(x * x, dim=(1, 2), keepdim=True))
        is_sig = (rms > 1e-10).to(dtype=torch.float32)
        x = (x / torch.clamp(rms, min=1e-10)) * is_sig

        # Fold batch & L/R channels -> `(2*B, N)`
        x_flat = x.permute(0, 2, 1).reshape(2 * B, N)
        sym_list = []
        anti_list = []
        s0_list = []

        T_ref: int | None = None
        for idx, n_fft in enumerate(self.n_ffts):
            win = getattr(self, f"win_{idx}")
            W = getattr(self, f"W_{idx}")  # (336, F)
            # Centered STFT so all 3 scales share exact frame timestamps `t = frame * hop_s`!
            # Pad explicitly with reflect/constant zero if signal shorter than n_fft//2
            pad = n_fft // 2
            if N <= pad:
                x_pad = torch.nn.functional.pad(x_flat, (pad, pad), mode="constant", value=0.0)
                Z = torch.stft(
                    x_pad, n_fft=n_fft, hop_length=self.hop, win_length=n_fft,
                    window=win, center=False, return_complex=True,
                )
            else:
                Z = torch.stft(
                    x_flat, n_fft=n_fft, hop_length=self.hop, win_length=n_fft,
                    window=win, center=True, pad_mode="constant", return_complex=True,
                )
            # Z: (2*B, F, T) -> project real & imag cleanly onto 336 log-freq bins -> (2*B, 336, T)
            Zr = torch.matmul(W, Z.real)
            Zi = torch.matmul(W, Z.imag)
            # Reshape to (B, 2, 336, T) -> transpose to (B, 2, T, 336)
            T_cur = int(Zr.shape[-1])
            if T_ref is None:
                T_ref = T_cur
            elif T_cur > T_ref:
                Zr = Zr[..., :T_ref]
                Zi = Zi[..., :T_ref]
            elif T_cur < T_ref:
                Zr = torch.nn.functional.pad(Zr, (0, T_ref - T_cur))
                Zi = torch.nn.functional.pad(Zi, (0, T_ref - T_cur))

            Zr = Zr.view(B, 2, N_LOG_BINS, T_ref).permute(0, 1, 3, 2)
            Zi = Zi.view(B, 2, N_LOG_BINS, T_ref).permute(0, 1, 3, 2)
            Lr, Li = Zr[:, 0], Zi[:, 0]
            Rr, Ri = Zr[:, 1], Zi[:, 1]

            # Exact `2x2` Hermitian Spatial Covariance components
            pL = Lr * Lr + Li * Li
            pR = Rr * Rr + Ri * Ri
            S0 = pL + pR
            S1 = pL - pR
            S2 = 2.0 * (Lr * Rr + Li * Ri)
            S3 = 2.0 * (Li * Rr - Lr * Ri)

            eps = 1e-10
            inv_s0 = 1.0 / (S0 + eps)
            u1 = (S1 * inv_s0) * is_sig  # [-1, +1], antisymmetric
            u2 = (S2 * inv_s0) * is_sig  # [-1, +1], symmetric
            u3 = (S3 * inv_s0) * is_sig  # [-1, +1], antisymmetric

            # Log-power compressed gently over ~80 dB dynamic range (`c^0` normalized)
            log_s0 = torch.log1p(S0 * 1e4) / math.log(1.0 + 1e4)  # ~[0, 1.5]
            log_s0 = log_s0 * is_sig

            # Exact per-band onset & release flux (`[D-S3X-F2]` — per-bin, never band-summed!)
            d_log = torch.zeros_like(log_s0)
            if T_ref > 1:
                d_log[:, 1:, :] = log_s0[:, 1:, :] - log_s0[:, :-1, :]
            flux_pos = torch.relu(d_log) * 4.0
            flux_neg = torch.relu(-d_log) * 4.0

            # Inter-frame phase coherence (`L <-> R` symmetric: `(coh_L + coh_R) / 2` via complex cross-lag)
            coh = torch.zeros_like(log_s0)
            if T_ref > 1:
                # Complex inner product over `(L, R)` stereo vector between `t` and `t-1`
                # `|<z(t), z(t-1)>| / (||z(t)|| ||z(t-1)||)` — exact U(2) & L<->R invariant!
                dot_r = (
                    Lr[:, 1:] * Lr[:, :-1] + Li[:, 1:] * Li[:, :-1]
                    + Rr[:, 1:] * Rr[:, :-1] + Ri[:, 1:] * Ri[:, :-1]
                )
                dot_i = (
                    Li[:, 1:] * Lr[:, :-1] - Lr[:, 1:] * Li[:, :-1]
                    + Ri[:, 1:] * Rr[:, :-1] - Rr[:, 1:] * Ri[:, :-1]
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


def gather_harmonic_stack(feat: torch.Tensor) -> torch.Tensor:
    """Gather harmonic stack `h in {0.5, 1, 2, 3, 4, 5, 6, 7, 8}` onto `(B, C*9, T, 88*3)`.

    Input `feat`: `(B, C, T, N_LOG_BINS=336)`.
    For each harmonic `h`, shifts frequency index by `HARM_BIN_OFFSETS[h]` (`0` outside valid range)
    and slices the primary `88 * 3 = 264` key-aligned fine bins (`MIDI 21.00..108.67`).
    """
    B, C, T, F = feat.shape
    F_out = N_KEYS * BINS_PER_SEMITONE  # 264
    base_idx = torch.arange(F_out, device=feat.device, dtype=torch.long)
    out_parts = []
    for off in HARM_BIN_OFFSETS:
        idx = base_idx + int(off)
        valid = (idx >= 0) & (idx < F)
        idx_c = torch.clamp(idx, 0, F - 1)
        gathered = feat.index_select(dim=3, index=idx_c)
        if not bool(torch.all(valid)):
            gathered = gathered * valid.view(1, 1, 1, F_out).to(feat.dtype)
        out_parts.append(gathered)
    return torch.cat(out_parts, dim=1)  # (B, C * 9, T, 264)


if __name__ == "__main__":
    fe = StereoSCMFrontend()
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.2, size=(44100 * 2, 2))
    t_w = torch.from_numpy(w)
    xs1, xa1, s1 = fe.extract(t_w)
    xs2, xa2, s2 = fe.extract(t_w * 2.0)
    xs_sw, xa_sw, s_sw = fe.extract(t_w[:, [1, 0]])
    xs_z, xa_z, s_z = fe.extract(torch.zeros_like(t_w))
    print("shapes:", tuple(xs1.shape), tuple(xa1.shape), tuple(s1.shape))
    print("scale 2x max diff:", float(torch.max(torch.abs(xs1 - xs2))), float(torch.max(torch.abs(xa1 - xa2))))
    print("L<->R sym diff:", float(torch.max(torch.abs(xs1 - xs_sw))), "anti sum diff:", float(torch.max(torch.abs(xa1 + xa_sw))))
    print("silence max:", float(torch.max(torch.abs(xs_z))), float(torch.max(torch.abs(xa_z))))
    hs = gather_harmonic_stack(xs1.unsqueeze(0))
    print("harmonic stack shape:", tuple(hs.shape))
