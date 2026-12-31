#!/usr/bin/env python3
"""Differentiable Phase-Locked Harmonic Subtraction & Power-Domain Wiener Cancellation (`harmonic_cancellation.py`).

FanSymphony-inspired acoustic cancellation layer built strictly on linear superposition &
analytical instantaneous-frequency (`dphi/dt`) physics:

  1. Analytical `dphi/dt` Tonal Coherence (`S_tonal`):
     Uses the exact derivative window `dh[n] = 0.5 * sin(2*pi*n / N)` to measure continuous
     bin deviation `|k_inst - k|`. Stable sinusoidal harmonics have `|k_inst - k| < 0.65`
     (`S_tonal -> 1`), while broadband noise / sharp transients stay untouched (`S_tonal -> 0`).
  2. Pitch-Guided Competitive Harmonic Power-Domain Wiener Projection:
     Projects each slot's predicted 72-pitch MIDI roll (`C1..B6`) across harmonics `h = 1..8`
     into a smooth spectral comb `H_k(f, t) in [0, 1]`, redistributing non-harmonic bleed bins
     straight to the partition slot whose active harmonic series actually owns that partial.
  3. Phase-Locked Cross-Slot Antisymmetric Harmonic Subtraction:
     When dominant slot `j` leaks a coherent in-phase fraction `gamma_{j->k} > 0` into weaker
     slot `k` inside subband `(b, t)`, transfers `Delta_{j->k} = beta * dom * gamma^+ * S_j`
     OUT of slot `k` and BACK into owner slot `j` — strictly ZERO-SUM (`sum Delta == 0`) so
     bit-exact mixture conservation (`ReconNull < -140 dB`) holds identically at every frame!

ZERO-SHOCK WARM-START INVARIANT:
  All learned Wiener & cancellation gates initialize to exact `0.0`, guaranteeing bit-exact
  `0.000000` Step-0 output delta when attached to a converged Phase-1.5 checkpoint!
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_hcf_roformer import build_48_subband_edges
from model_universal_banquet import MODEL_FS


def build_harmonic_bin_support(
    *,
    n_fft: int = 2048,
    sr: int = MODEL_FS,
    fmin: float = 32.70319566,
    n_pitches: int = 72,
    n_harmonics: int = 8,
    semi_sigma: float = 0.45,
) -> torch.Tensor:
    """Build smooth `(72, n_bins)` Gaussian harmonic-comb support matrix across harmonics `h = 1..8`."""
    n_bins = n_fft // 2 + 1
    bins = torch.arange(n_bins, dtype=torch.float32)  # (F,)
    W = torch.zeros((n_pitches, n_bins), dtype=torch.float32)
    semi_rel = (2.0 ** (semi_sigma / 12.0)) - 1.0
    for p in range(n_pitches):
        f0 = fmin * (2.0 ** (p / 12.0))
        for h in range(1, n_harmonics + 1):
            fh = f0 * h
            if fh >= sr * 0.48:
                break
            kh = fh * n_fft / float(sr)
            sig = max(0.85, kh * semi_rel)
            w_h = 1.0 / (float(h) ** 0.35)
            g = torch.exp(-0.5 * ((bins - kh) / sig) ** 2) * w_h
            W[p] = torch.maximum(W[p], g)
    return W  # (72, F) in [0, 1]


def _smooth_pos_zero_init(x: torch.Tensor, eps: float = 0.04) -> torch.Tensor:
    """Smooth zero-shock half-rectifier: exact 0.0 at x=0, grad=+0.5 at x=0, bounded below at -eps/2."""
    return 0.5 * (torch.sqrt(x * x + eps * eps) + x - eps)


class PhaseLockedHarmonicCanceller(nn.Module):
    """Zero-Sum Differentiable Harmonic Wiener + Phase-Locked Cross-Slot Subtraction Module."""

    def __init__(
        self,
        *,
        dim: int = 224,
        n_fft: int = 2048,
        hop_length: int = 512,
        sr: int = MODEL_FS,
        n_pitches: int = 72,
        n_harmonics: int = 8,
    ):
        super().__init__()
        self.dim = dim
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sr = sr
        self.n_pitches = n_pitches
        self.edges: List[Tuple[int, int]] = build_48_subband_edges(n_fft, sr)
        self.n_bands = len(self.edges)
        n_bins = n_fft // 2 + 1

        # Exact derivative window `dh[n] = 0.5 * sin(2*pi*n / N)` for analytical dphi/dt tonal steadiness
        n = torch.arange(n_fft, dtype=torch.float32)
        dh = 0.5 * torch.sin((2.0 * math.pi * n) / float(n_fft))
        self.register_buffer("win_dh", dh, persistent=False)
        self.register_buffer("W_comb", build_harmonic_bin_support(
            n_fft=n_fft, sr=sr, n_pitches=n_pitches, n_harmonics=n_harmonics
        ), persistent=False)  # (72, F)

        # Bin-to-subband binary indicator (48, F) for fast exact subband projection & expand
        bmask = torch.zeros((self.n_bands, n_bins), dtype=torch.float32)
        for bi, (f0, f1) in enumerate(self.edges):
            bmask[bi, f0:f1] = 1.0
        self.register_buffer("band_mask", bmask, persistent=False)
        self.register_buffer("band_counts", bmask.sum(dim=-1).clamp_min(1.0), persistent=False)

        # Stage A: Learned per-subband Harmonic Wiener blend (strict zero-init -> exact identity at Step 0!)
        self.wiener_alpha_raw = nn.Parameter(torch.zeros(self.n_bands, dtype=torch.float32))
        self.wiener_floor_logit = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))  # sigmoid ~ 0.18

        # Stage B: Learned slot-aware Phase-Locked Cross-Slot Cancellation Gate (strict zero-init!)
        # Takes pairwise slot interaction + subband harmonic support contrast + tonal steadiness -> gate in [0, 0.5]
        self.slot_proj = nn.Linear(dim, 32)
        self.cancel_mlp = nn.Sequential(
            nn.Linear(32 + 5, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        # Strict zero-init on final projection -> delta == 0.000000 at Step 0!
        nn.init.zeros_(self.cancel_mlp[-1].weight)
        nn.init.zeros_(self.cancel_mlp[-1].bias)
        self.cancel_band_scale = nn.Parameter(torch.ones(self.n_bands, dtype=torch.float32))

    def compute_tonal_steadiness(self, mix_st: torch.Tensor, stft_c: torch.Tensor) -> torch.Tensor:
        """Compute analytical `dphi/dt` sinusoidal steadiness mask `(B, F, Tf)` in `[0, 1]`."""
        B, C, T = mix_st.shape
        with torch.amp.autocast(device_type=mix_st.device.type, enabled=False):
            win_dh = self.win_dh.to(device=mix_st.device, dtype=torch.float32)
            # Mid signal for clean harmonic tracking
            mid = 0.5 * (mix_st[:, 0] + mix_st[:, 1]).float()  # (B, T)
            S_h = 0.5 * (stft_c[:, 0] + stft_c[:, 1]).to(torch.complex64)  # (B, F, Tf)
            S_dh = torch.stft(
                mid, n_fft=self.n_fft, hop_length=self.hop_length, window=win_dh, return_complex=True
            )
            raw_mag2 = S_h.real * S_h.real + S_h.imag * S_h.imag
            mag2 = raw_mag2.clamp_min(1e-10)
            # Im(S_dh / S_h) = (Im(S_dh)*Re(S_h) - Re(S_dh)*Im(S_h)) / |S_h|^2
            dk = -(S_dh.imag * S_h.real - S_dh.real * S_h.imag) / mag2
            # Coherent tonal partials have small |dk| (< 0.65 bins); mask silent bins to 0.0!
            e_valid = (raw_mag2 / (raw_mag2 + 1e-8)).clamp(0.0, 1.0)
            tonal = torch.exp(-0.5 * (dk.clamp(-4.0, 4.0) / 0.65) ** 2) * e_valid
            return tonal  # (B, F, Tf)

    def pitch_roll_to_harmonic_support(
        self,
        pitch_probs: torch.Tensor,
        has_rest_last: bool = False,
        rest_fill: float = 0.0,
    ) -> torch.Tensor:
        """Map `(B, K, 72, Tf)` pitch activity probabilities -> `(B, K, F, Tf)` harmonic comb support in `[0, 1]`.

        Applies calibrated confidence gating (`p > 0.50`, sharpened `^1.5`) so uncertain background
        probabilities never drive false harmonic cancellation!
        """
        with torch.amp.autocast(device_type=pitch_probs.device.type, enabled=False):
            W = self.W_comb.to(device=pitch_probs.device, dtype=torch.float32)  # (72, F)
            # High-confidence gate (p > 0.50, sharpened ^1.5) so uncertain early MIDI never leaks!
            p_clean = F.relu((pitch_probs.float() - 0.50) / 0.50).pow(1.5)
            raw = torch.einsum("bkpt,pf->bkft", p_clean, W)
            H = 1.0 - torch.exp(-3.0 * raw.clamp_min(0.0))
            if has_rest_last and H.shape[1] >= 2:
                # Never assign REST unverified harmonic superiority (1.0) over queried slots!
                H = H.clone()
                H[:, -1] = float(rest_fill)
            return H

    def forward(
        self,
        est_stft: torch.Tensor,
        mix_st: torch.Tensor,
        mix_stft: torch.Tensor,
        slots: torch.Tensor,
        pitch_probs: torch.Tensor,
        *,
        consistency_mask: Optional[torch.Tensor] = None,
        has_rest_last: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Apply zero-sum pitch-guided Wiener + phase-locked cross-slot harmonic subtraction.

        Args:
            est_stft: `(B, K, 2, F, Tf)` complex64 initial estimates (sum over partition == mix_stft)
            mix_st: `(B, 2, T)` stereo mixture waveform
            mix_stft: `(B, 2, F, Tf)` complex64 mixture STFT
            slots: `(B, K, D)` refined slot embeddings
            pitch_probs: `(B, K, 72, Tf)` predicted note-activity probabilities in `[0, 1]`
            consistency_mask: optional `(B, K)` bool mask (True = active partition slots)
            has_rest_last: True if slot `K-1` is the open-world `REST` complement slot
        Returns:
            dict with `est_stft` `(B, K, 2, F, Tf)` complex64, `harmonic_support` `(B, K, F, Tf)`,
            `tonal_mask` `(B, F, Tf)`, and `cancel_energy_ratio` scalar diagnostic.
        """
        B, K, C, F_bins, Tf = est_stft.shape
        dev = est_stft.device

        if consistency_mask is None:
            pmask = torch.ones((B, K), dtype=torch.bool, device=dev)
        else:
            pmask = consistency_mask.to(device=dev, dtype=torch.bool)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            S0 = est_stft.to(torch.complex64)
            tonal = self.compute_tonal_steadiness(mix_st, mix_stft)  # (B, F, Tf)
            H = self.pitch_roll_to_harmonic_support(pitch_probs, has_rest_last=has_rest_last)  # (B, K, F, Tf)

            # Fast zero-shock path check? Never skip graph — keep exact differentiable ops!
            pm_f = pmask.float()  # (B, K)
            pm_5 = pm_f[:, :, None, None, None]  # (B, K, 1, 1, 1)
            pm_4 = pm_f[:, :, None, None]        # (B, K, 1, 1)

            # ---------------- STAGE 1: Phase-Locked Cross-Slot Antisymmetric Harmonic Subtraction ----------------
            # Run FIRST on untouched true complex-phase estimates `S0` (before any real-valued Wiener masking
            # could align out-of-phase shared harmonics!). Uses memory-efficient per-subband inner products
            # (zero 5D `(B, K, K, 1025, Tf)` allocation!) and strictly zero-sum conservation (`sum == X`)!
            bmask = self.band_mask.to(device=dev, dtype=torch.float32)  # (48, F)
            S0_re = S0.real
            S0_im = S0.imag
            E0_ft = S0_re.pow(2).sum(dim=2) + S0_im.pow(2).sum(dim=2)  # (B, K, F, Tf)
            E0_bt = torch.einsum("bkft,nf->bknt", E0_ft, bmask)        # (B, K, 48, Tf)
            H_bt = torch.einsum("bkft,nf->bknt", H, bmask) / self.band_counts[None, None, :, None]
            tonal_bt = torch.einsum("bft,nf->bnt", tonal, bmask) / self.band_counts[None, :, None]  # (B, 48, Tf)

            # Fast memory-efficient per-subband real inner product <S0_k, S0_j> -> (B, K, K, 48, Tf)
            dot_bands = []
            for f0, f1 in self.edges:
                sr_b = S0_re[:, :, :, f0:f1, :]  # (B, K, 2, bw, Tf)
                si_b = S0_im[:, :, :, f0:f1, :]
                db = torch.einsum("bkcft,bjcft->bkjt", sr_b, sr_b) + torch.einsum("bkcft,bjcft->bkjt", si_b, si_b)
                dot_bands.append(db)
            dot_bt = torch.stack(dot_bands, dim=3)  # (B, K, K, 48, Tf)

            Ej_bt = E0_bt[:, None, :, :, :].clamp_min(1e-8)  # (B, 1, K_j, 48, Tf)
            Ek_bt = E0_bt[:, :, None, :, :]                  # (B, K_k, 1, 48, Tf)
            gamma_pos = (dot_bt / Ej_bt).clamp(0.0, 0.45)    # (B, K_k, K_j, 48, Tf)
            dom_jk = torch.sigmoid(6.0 * (Ej_bt - Ek_bt) / (Ej_bt + Ek_bt + 1e-8))

            sp = self.slot_proj(slots.float())  # (B, K, 32)
            pair_diff = (sp[:, :, None, :] - sp[:, None, :, :]).abs()  # (B, K_k, K_j, 32)
            pair_diff_exp = pair_diff[:, :, :, None, None, :].expand(B, K, K, self.n_bands, Tf, 32)
            H_j = H_bt[:, None, :, :, :]
            H_k = H_bt[:, :, None, :, :]
            log_er = ((Ej_bt + 1e-8).log() - (Ek_bt + 1e-8).log()).clamp(-6.0, 6.0) / 6.0
            phys = torch.stack([
                gamma_pos,
                dom_jk,
                H_j - H_k,
                tonal_bt[:, None, None, :, :].expand(B, K, K, self.n_bands, Tf),
                log_er,
            ], dim=-1)
            gate_in = torch.cat([pair_diff_exp, phys], dim=-1)
            # Smooth zero-shock half-rectifier (eps=0.01 -> exact 0.0 at Step 0, +0.5 grad, bounded >= -0.005)
            # Explicitly gated by tonal steadiness `tonal_bt` AND harmonic ownership advantage `(H_j > H_k)`
            # so Stage 1 NEVER steals broadband transients or equal-support unisons!
            raw_beta = self.cancel_mlp(gate_in).squeeze(-1)  # (B, K, K, 48, Tf)
            bscale = self.cancel_band_scale[None, None, None, :, None].clamp(0.0, 1.5)
            beta_jk = torch.tanh(_smooth_pos_zero_init(raw_beta, eps=0.01)) * bscale
            tonal_5 = tonal_bt[:, None, None, :, :]
            # Strictly positive MIDI harmonic ownership advantage only (zero +0.10 flat bleed when H_j == H_k!)
            harm_adv = F.relu(H_j - H_k).clamp(0.0, 1.0)

            eye = torch.eye(K, dtype=torch.bool, device=dev)[None, :, :]
            valid_pair = (pmask[:, :, None] & pmask[:, None, :] & (~eye))[:, :, :, None, None].float()

            coeff_bt = beta_jk * dom_jk * gamma_pos * tonal_5 * harm_adv * valid_pair
            out_sum_j = coeff_bt.abs().sum(dim=1, keepdim=True).clamp_min(1.0)
            coeff_bt = coeff_bt / out_sum_j  # (B, K_k, K_j, 48, Tf)

            # Apply antisymmetric zero-sum complex update per subband (zero 5D F-tensor allocation!)
            s1_re_parts = []
            s1_im_parts = []
            for bi, (f0, f1) in enumerate(self.edges):
                cb = coeff_bt[:, :, :, bi, :]  # (B, K_k, K_j, Tf)
                sr_b = S0_re[:, :, :, f0:f1, :]  # (B, K, 2, bw, Tf)
                si_b = S0_im[:, :, :, f0:f1, :]
                re_out_b = torch.einsum("bkjt,bjcft->bkcft", cb, sr_b)
                im_out_b = torch.einsum("bkjt,bjcft->bkcft", cb, si_b)
                in_w_b = cb.sum(dim=1)[:, :, None, None, :]  # (B, K, 1, 1, Tf)
                s1_re_parts.append(sr_b + (in_w_b * sr_b - re_out_b))
                s1_im_parts.append(si_b + (in_w_b * si_b - im_out_b))

            S1 = torch.where(
                pmask[:, :, None, None, None],
                torch.complex(torch.cat(s1_re_parts, dim=3), torch.cat(s1_im_parts, dim=3)),
                S0,
            )

            # ---------------- STAGE 2: Exclusive-Harmonic Competitive Power-Domain Wiener ----------------
            # Redistributes ONLY bins with clear harmonic-comb ownership contrast (leaves shared-harmonic
            # bins' complex phase differences completely intact for Bridge-Flow!).
            X_part = (S1 * pm_5).sum(dim=1, keepdim=True)  # == X_part identically!
            E1 = 0.5 * (
                S1[:, :, 0].real ** 2 + S1[:, :, 0].imag ** 2
                + S1[:, :, 1].real ** 2 + S1[:, :, 1].imag ** 2
            )  # (B, K, F, Tf)
            eps_h = 0.05 + 0.45 * torch.sigmoid(self.wiener_floor_logit)
            if has_rest_last and K >= 2:
                H_wiener = H.clone()
                H_wiener[:, -1] = 0.5
            else:
                H_wiener = H
            E_harm = (E1 * (eps_h + (1.0 - eps_h) * H_wiener) + 1e-12) * pm_4
            W_wiener = E_harm / (E_harm.sum(dim=1, keepdim=True).clamp_min(1e-12))
            S_wiener = W_wiener[:, :, None, :, :] * X_part

            # Compute harmonic exclusivity mask across active non-REST slots: high when 1 slot owns bin, low on collisions
            n_excl = K - 1 if (has_rest_last and K >= 2) else K
            H_act = H[:, :n_excl] * pm_4[:, :n_excl]
            if n_excl >= 2:
                h_top2 = torch.topk(H_act, k=2, dim=1).values  # (B, 2, F, Tf)
                excl = (h_top2[:, 0] - h_top2[:, 1]).clamp(0.0, 1.0)
            else:
                excl = torch.ones((B, F_bins, Tf), device=dev, dtype=torch.float32)

            # Smooth zero-shock half-rectifier: exact 0.0 at Step 0 with non-zero grad, never goes deeply negative!
            alpha_band = 0.85 * torch.tanh(_smooth_pos_zero_init(self.wiener_alpha_raw))
            alpha_f = torch.matmul(alpha_band, bmask)
            blend = (alpha_f[None, :, None] * tonal * excl)[:, None, None, :, :]
            S2_part = (1.0 - blend) * S1 + blend * S_wiener
            S_final = torch.where(pmask[:, :, None, None, None], S2_part, S0)

            delta_e = ((S_final - S0).abs().pow(2).mean() / (S0.abs().pow(2).mean().clamp_min(1e-10)))
            return {
                "est_stft": S_final,
                "harmonic_support": H,
                "tonal_mask": tonal,
                "cancel_energy_ratio": delta_e,
            }


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SelfTest-HarmonicCanceller] Running physics & contract tests on {dev}...", flush=True)
    hc = PhaseLockedHarmonicCanceller(dim=224).to(dev)

    B, K, T = 2, 4, int(2.0 * MODEL_FS)
    t_ax = torch.arange(T, device=dev, dtype=torch.float32) / float(MODEL_FS)
    # Build synthetic 2-instrument harmonic signals: A = 220 Hz saw (A3), B = 330 Hz sine (E4), C = 440 Hz, D = silent neg
    sA = (0.3 * torch.sin(2 * math.pi * 220 * t_ax) + 0.15 * torch.sin(2 * math.pi * 440 * t_ax) + 0.1 * torch.sin(2 * math.pi * 660 * t_ax))
    sB = (0.3 * torch.sin(2 * math.pi * 330 * t_ax) + 0.15 * torch.sin(2 * math.pi * 660 * t_ax + 1.2))
    sA_st = torch.stack([sA, sA], dim=0).unsqueeze(0).expand(B, -1, -1)
    sB_st = torch.stack([sB, sB], dim=0).unsqueeze(0).expand(B, -1, -1)
    # Inject 25% in-phase bleed of A into B (and subtract from A so sum == A + B exactly!)
    leakA = 0.75 * sA_st
    leakB = sB_st + 0.25 * sA_st
    mix = sA_st + sB_st
    win = torch.hann_window(2048, device=dev)

    def _stft(x):
        flat = torch.stft(x.reshape(-1, T), 2048, 512, window=win, return_complex=True)
        return flat.reshape(*x.shape[:-1], flat.shape[-2], flat.shape[-1])

    X_c = _stft(mix)
    S_leak = torch.stack([_stft(leakA), _stft(leakB), torch.zeros_like(X_c), torch.zeros_like(X_c)], dim=1)
    Tf = X_c.shape[-1]
    slots = torch.randn(B, K, 224, device=dev)
    p_probs = torch.zeros(B, K, 72, Tf, device=dev)
    p_probs[:, 0, 33, :] = 0.95  # A3 (MIDI 57 -> 57 - 24 = 33)
    p_probs[:, 1, 40, :] = 0.95  # E4 (MIDI 64 -> 64 - 24 = 40)
    pmask = torch.tensor([[True, True, False, True]] * B, device=dev)

    # 1. Verify bit-exact Step-0 Zero-Shock identity!
    out0 = hc(S_leak, mix, X_c, slots, p_probs, consistency_mask=pmask, has_rest_last=True)
    diff0 = float((out0["est_stft"] - S_leak).abs().max().item())
    assert diff0 == 0.0, f"Step-0 zero-shock violated: max_diff={diff0}"

    # 2. Activate Wiener + Cancellation weights and verify:
    #    (a) Exact mixture conservation (< -130 dB)
    #    (b) Measurable bleed cancellation (MSE vs clean ground truth drops!)
    #    (c) Finite non-zero gradients across all learned parameters!
    with torch.no_grad():
        hc.wiener_alpha_raw.fill_(0.8)
        hc.cancel_mlp[-1].bias.fill_(1.0)
    S_clean = torch.stack([_stft(sA_st), _stft(sB_st), torch.zeros_like(X_c), torch.zeros_like(X_c)], dim=1)
    out1 = hc(S_leak, mix, X_c, slots, p_probs, consistency_mask=pmask, has_rest_last=True)
    est1 = out1["est_stft"]
    recon = est1[:, 0] + est1[:, 1] + est1[:, 3]
    err_rms = (recon - X_c).abs().pow(2).mean().sqrt().clamp_min(1e-12)
    ref_rms = X_c.abs().pow(2).mean().sqrt().clamp_min(1e-12)
    null_db = float(20.0 * torch.log10(err_rms / ref_rms).item())
    mse_before = float((S_leak[:, :2] - S_clean[:, :2]).abs().pow(2).mean().item())
    mse_after = float((est1[:, :2] - S_clean[:, :2]).abs().pow(2).mean().item())
    gain_db = 10.0 * math.log10((mse_before + 1e-12) / (mse_after + 1e-12))

    # Verify gradients
    loss = (est1[:, :2] - S_clean[:, :2]).abs().mean()
    loss.backward()
    g_w = float(hc.wiener_alpha_raw.grad.abs().mean().item())
    g_c = float(hc.cancel_mlp[-1].bias.grad.abs().item())
    assert null_db < -130.0, f"Mixture conservation broken: {null_db:.1f} dB"
    assert gain_db > 2.0, f"Expected real bleed cancellation (>2 dB), got {gain_db:+.2f} dB"
    assert g_w > 0.0 and g_c > 0.0, f"Dead grads: g_w={g_w}, g_c={g_c}"
    print(
        f"[SelfTest-HarmonicCanceller] PASS! Step0_diff={diff0:.6f} | ReconNull={null_db:.1f} dB | "
        f"BleedCancellationGain={gain_db:+.2f} dB | g_wiener={g_w:.5f} | g_cancel={g_c:.5f}",
        flush=True,
    )
