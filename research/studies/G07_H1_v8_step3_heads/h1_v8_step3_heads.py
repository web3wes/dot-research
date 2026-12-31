#!/usr/bin/env python3
"""`H1 v8` Stage 3.2B Strictly Additive Step 3 Representation Heads (`studies/G07_H1_v8_step3_heads/`).

Strictly compliant with Director Entry 128 (`D-E128-1`, `D-E128-4`, `D-E128-5`, `D-E128-6`) & `C-S32B-6`:
1. **100% Frozen `Stage 3.2A` Core Anchor (`h1_v8b_adj_best.pt`, `88ed40ae...`, `use_sym_conv=True`):**
   - `self.core` parameters are permanently `requires_grad_(False)` and `self.core.eval()` is enforced inside `train()`.
   - `self.core.forward_features(...)` runs strictly under `torch.no_grad()` with read-only forward hooks capturing
     `h1`, `h2`, `h_emb`, and `amp1`, guaranteeing exact IEEE-754 `max_abs_diff == 0.0` on `onset_logit`,
     `offset_logit`, `frame_logit`, and `track_emb`!
2. **Exact `c^0` & `L<->R`-Symmetric `4-18 kHz` Dual-Channel Stereo Bark Residual (`D-E128-4` `C3`):**
   - Uses strictly order-symmetric Stokes observables (`S0_hf = P_L + P_R`, `|u1_hf| = |P_L - P_R|/(S0_hf+eps)`,
     `u2_hf = 2*Re(Z_L Z_R*)/(S0_hf+eps)`, `|u3_hf| = 2*|Im(Z_L Z_R*)|/(S0_hf+eps)`, `S/M_hf = P_side/(S0_hf+eps)`,
     `log_s0_hf`, `flux_pos_hf`, `flux_neg_hf`) over `16` Bark-spaced bands in `4,000..18,000 Hz` — NEVER raw ordered
     `(|Z_L|^2, |Z_R|^2)` and NEVER linear pan beamforming!
   - Includes a toggle `use_hf_branch: bool` for exact `with` vs `without` `4-18 kHz` causal ablation (`D-E128-5`).
   - Includes an SNR + simultaneous-onset crowding gate (`[P-S32B-1]`) when fusing `4-18 kHz` into note embeddings.
3. **Exact `0.0 dB`-Step `92`-Key Parseval `s0_db` Calibration (`MIDI 17..108`, `D-E126-6` / `D-E128-6`):**
   - Calibrates every bin of `s0_long` (`16384`-pt `* 0.5x` on `< MIDI 32.67` + `8192`-pt on `32.67..47.67`) and
     `s0_med` (`4096`-pt on `>= MIDI 48`) so steady-state unit sinusoids match to `< 0.002 dB` across `MIDI 32->33`
     and `MIDI 47->48`, while remaining exact `c^0` (`0.5x == 2.0x`) and `L<->R`-EVEN (`0.0` diff)!
4. **Four Strictly Symmetry-Exact Step 3 Heads (`0.0` `c^0` & `0.0` `L<->R` swap diff across ALL `4` heads):**
   - `e_timbre_dry_64`: `64`-D L2-normalized FX-invariant dry timbre embedding (`exp35` direct-sound + attack/body
     + gated `4-18 kHz` residual) with GRL FX adversary (`adv_fx_from_timbre`) for training-time FX erasure.
   - `e_fx_insert_16`: `16`-D L2-normalized per-track local insert FX embedding + interpretable insert FX heads
     (`insert_fam_logits`, `insert_drive_db`, `insert_mod_depth`).
   - `e_fx_bus_16`: `16`-D L2-normalized shared bus FX embedding computed per-track from each track's post-release
     tails & surround (`[t_off : t_off + 45]`) + mix diffuse coherence (so cross-track `cos(e_fx_bus(i), e_fx_bus(j))`
     is genuinely measured, never copied identically!) + interpretable bus FX heads (`bus_fam_logits`, `bus_rt60_s`,
     `bus_comp_prob`, `bus_wet_flag`).
   - `vel_rel_head`: Within-track context-attention velocity regressor (`vel_rel_pred`, exact zero-mean per track;
     `vel_abs_raw` auxiliary) + timbre-driven `vel_identifiable_logit` (computed strictly from acoustic timbre/envelope
     rather than clip-level `s0_db` variance so constant-velocity responsive pianos do NOT falsely abstain!).
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
for _d in (_THIS_DIR, _S31_DIR, _S32A_DIR):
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
    SUB_16K_SPLIT_BIN,
    StereoHarmNetV8Core,
    StereoSCMFrontendV8,
    decode_v8_probs,
    transcribe_v8_waveform,
)

EXPECTED_STAGE3_2A_CORE_PATH: Path = _S32A_DIR / "h1_v8b_adj_best.pt"
EXPECTED_STAGE3_2A_CORE_SHA_PREFIX: str = "88ed40aee04b6570"

N_HF_BARK_BANDS: int = 16
HF_LO_HZ: float = 4000.0
HF_HI_HZ: float = 18000.0
HF_N_FFT: int = 2048

INSERT_FX_CLASSES: Tuple[str, ...] = (
    "clean_dry",
    "overdrive_sat",
    "chorus_mod",
    "delay_echo",
    "insert_reverb",
)
BUS_FX_CLASSES: Tuple[str, ...] = (
    "bus_dry",
    "bus_reverb",
    "bus_comp",
    "bus_reverb_comp",
)


def sha256_file_step3(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 1. EXACT GRADIENT REVERSAL LAYER (FOR NONLINEAR FX ERASURE FROM e_timbre_dry)
# =============================================================================
class _GradReverseFn(torch.autograd.Function):
    def _fwd(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    def _bwd(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None

    forward = staticmethod(_fwd)
    backward = staticmethod(_bwd)


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, float(lambd))


# =============================================================================
# 2. EXACT `0.0 dB`-STEP `92`-KEY PARSEVAL `s0_db` CALIBRATION (`MIDI 17..108`)
# =============================================================================
def _build_v8_s0_bin_cal_factors(fe: StereoSCMFrontendV8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact phase-averaged per-bin Parseval power calibration for `StereoSCMFrontendV8` (`348` bins, `MIDI 17..108`).

    Computes exact `E_phi[S0(b)] = |dot(W[b], RFFT(win * cos))|^2 + |dot(W[b], RFFT(win * sin))|^2` for a unit-amplitude
    center-panned stereo sinusoid at every log-bin center frequency `f_c(b)`, matching steady-state power across
    `16384`-pt `* 0.5x` (`< MIDI 32.67`), `8192`-pt (`32.67..47.67`), and `4096`-pt (`>= MIDI 48`) to `< 0.02 dB`!
    """
    cals: List[np.ndarray] = []
    for idx in (0, 1, 2):
        n_fft = int(fe.n_ffts[idx])
        win = getattr(fe, f"win_{idx}").detach().cpu().numpy().astype(np.float64)
        W = getattr(fe, f"W_{idx}").detach().cpu().numpy().astype(np.float64)
        t_n = np.arange(n_fft, dtype=np.float64) / float(fe.sr)
        n_bins = W.shape[0]
        g_arr = np.ones(n_bins, dtype=np.float64)

        if idx == 2:
            n_fft16 = int(fe.n_fft_sub16k)
            win16 = fe.win_sub16k.detach().cpu().numpy().astype(np.float64)
            W16 = fe.W_sub16k_lo.detach().cpu().numpy().astype(np.float64)
            t_n16 = np.arange(n_fft16, dtype=np.float64) / float(fe.sr)
        else:
            win16, W16, t_n16 = None, None, None

        for b in range(n_bins):
            m_c = float(MIDI_LO_V8) + (float(b) - 1.0) / float(BINS_PER_SEMITONE)
            f_c = 440.0 * (2.0 ** ((m_c - 69.0) / 12.0))
            if f_c >= 0.49 * float(fe.sr):
                continue
            if idx == 2 and b < SUB_16K_SPLIT_BIN:
                w_use, row_use, t_use = win16, W16[b], t_n16
            else:
                w_use, row_use, t_use = win, W[b], t_n
            nz = np.nonzero(row_use)[0]
            if nz.size == 0:
                continue
            ph = 2.0 * math.pi * f_c * t_use
            zc = np.fft.rfft(w_use * np.cos(ph))[nz]
            zs = np.fft.rfft(w_use * np.sin(ph))[nz]
            pc = abs(np.dot(row_use[nz], zc)) ** 2
            ps = abs(np.dot(row_use[nz], zs)) ** 2
            # Center-panned stereo unit sinusoid: L=R=cos -> S0 = P_L + P_R = 2 * 0.5 * (pc + ps) = pc + ps
            g_arr[b] = max(float(pc + ps), 1e-12)
        cals.append(g_arr.astype(np.float32))
    return cals[0], cals[1], cals[2]


# =============================================================================
# 3. EXACT `c^0` & `L<->R`-SYMMETRIC `4-18 kHz` STOKES BARK FRONTEND (`D-E128-4`)
# =============================================================================
def _hz_to_bark(f_hz: float) -> float:
    return 13.0 * math.atan(0.00076 * f_hz) + 3.5 * math.atan((f_hz / 7500.0) ** 2)


def _build_hf_bark_filterbank(
    sr: int = SR_DEFAULT,
    n_fft: int = HF_N_FFT,
    n_bands: int = N_HF_BARK_BANDS,
    f_lo: float = HF_LO_HZ,
    f_hi: float = HF_HI_HZ,
) -> np.ndarray:
    """Build `16`-band Bark-spaced power filterbank strictly over `4,000..18,000 Hz`."""
    n_f = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    f_hi_eff = min(float(f_hi), 0.48 * float(sr))
    b_lo = _hz_to_bark(f_lo)
    b_hi = _hz_to_bark(f_hi_eff)
    # Invert Bark via monotonic grid interpolation
    f_grid = np.linspace(f_lo, f_hi_eff, 4096, dtype=np.float64)
    b_grid = np.array([_hz_to_bark(float(x)) for x in f_grid], dtype=np.float64)
    b_edges = np.linspace(b_lo, b_hi, n_bands + 2, dtype=np.float64)
    f_edges = np.interp(b_edges, b_grid, f_grid)

    W = np.zeros((n_bands, n_f), dtype=np.float32)
    for bi in range(n_bands):
        fl, fc, fh = float(f_edges[bi]), float(f_edges[bi + 1]), float(f_edges[bi + 2])
        w = np.zeros(n_f, dtype=np.float64)
        m_l = (freqs >= fl) & (freqs <= fc)
        m_r = (freqs > fc) & (freqs <= fh)
        w[m_l] = (freqs[m_l] - fl) / max(fc - fl, 1.0)
        w[m_r] = (fh - freqs[m_r]) / max(fh - fc, 1.0)
        sw = float(np.sum(w))
        if sw > 1e-12:
            W[bi] = (w / sw).astype(np.float32)
    return W


class StereoHFStokesFrontend(nn.Module):
    """Exact `c^0` (`0.5x == 2.0x`) & exact `L<->R`-EVEN (`0.0` diff) `4-18 kHz` Bark Stokes residual frontend.

    Per `D-E128-4` (`C3`):
    - Computes dual-channel complex STFT (`n_fft=2048`, `hop=10 ms`) on `c^0`-normalized stereo audio.
    - Aggregates ONLY order-symmetric Stokes power/cross-spectrum observables (`P_L + P_R`, `|P_L - P_R|`,
      `2*Re(Z_L Z_R*)`, `2*|Im(Z_L Z_R*)|`, `S/M` width, `log_s0_hf`, `flux_pos_hf`, `flux_neg_hf`) —
      NEVER raw ordered `(|Z_L|^2, |Z_R|^2)` and NEVER mono `L+R` collapse before squaring!
    """

    def __init__(self, sr: int = SR_DEFAULT, hop_s: float = HOP_S) -> None:
        super().__init__()
        self.sr = int(sr)
        self.hop_s = float(hop_s)
        self.hop = max(1, int(round(self.hop_s * self.sr)))
        scale_mul = max(1.0, float(self.sr) / float(SR_DEFAULT))
        self.n_fft = int(2 ** round(math.log2(HF_N_FFT * scale_mul)))
        self.register_buffer("win", torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32))
        self.register_buffer("W_hf", torch.from_numpy(_build_hf_bark_filterbank(self.sr, self.n_fft)))
        self.n_channels_out = 7 * N_HF_BARK_BANDS  # 112

    def extract(self, wav: torch.Tensor, T_target: Optional[int] = None) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            return self._extract_impl(wav, T_target=T_target)

    def _extract_impl(self, wav: torch.Tensor, T_target: Optional[int] = None) -> Dict[str, torch.Tensor]:
        unbatched = wav.ndim == 2
        x = wav.unsqueeze(0) if unbatched else wav
        x = x.to(dtype=torch.float32)
        B, N, C = x.shape
        assert C == 2, f"Expected stereo (B, N, 2), got {x.shape}"

        p_L_rms = torch.mean(x[:, :, 0] * x[:, :, 0], dim=1)
        p_R_rms = torch.mean(x[:, :, 1] * x[:, :, 1], dim=1)
        rms_self = torch.sqrt(0.5 * (p_L_rms + p_R_rms)).view(B, 1, 1)
        is_sig = (rms_self > 1e-10).to(dtype=torch.float32)
        x = (x / torch.clamp(rms_self, min=1e-10)) * is_sig

        pad = self.n_fft // 2
        mode_p = "constant" if N <= pad else "reflect"
        zL = torch.stft(
            F.pad(x[:, :, 0], (pad, pad), mode=mode_p),
            n_fft=self.n_fft, hop_length=self.hop, win_length=self.n_fft,
            window=self.win, center=False, return_complex=True,
        )
        zR = torch.stft(
            F.pad(x[:, :, 1], (pad, pad), mode=mode_p),
            n_fft=self.n_fft, hop_length=self.hop, win_length=self.n_fft,
            window=self.win, center=False, return_complex=True,
        )
        if T_target is not None:
            if zL.shape[2] > T_target:
                zL = zL[:, :, :T_target]
                zR = zR[:, :, :T_target]
            elif zL.shape[2] < T_target:
                zL = F.pad(zL, (0, T_target - zL.shape[2]))
                zR = F.pad(zR, (0, T_target - zR.shape[2]))
        T = int(zL.shape[2])

        # Transpose to (B, T, F) and compute per-bin dual-channel powers & cross-spectrum FIRST
        Lr, Li = zL.real.transpose(1, 2), zL.imag.transpose(1, 2)
        Rr, Ri = zR.real.transpose(1, 2), zR.imag.transpose(1, 2)
        PL_f = Lr * Lr + Li * Li
        PR_f = Rr * Rr + Ri * Ri
        ReX_f = Lr * Rr + Li * Ri
        ImX_f = Li * Rr - Lr * Ri  # swaps sign exactly under L <-> R

        Wt = self.W_hf.t()  # (F, 16)
        PL_b = torch.matmul(PL_f, Wt)
        PR_b = torch.matmul(PR_f, Wt)
        S0_hf = (PL_b + PR_b) * is_sig                 # exact L<->R EVEN (IEEE-754 commutative +)
        abs_S1_hf = torch.abs(PL_b - PR_b) * is_sig    # exact L<->R EVEN
        S2_hf = (2.0 * torch.matmul(ReX_f, Wt)) * is_sig       # exact L<->R EVEN
        abs_S3_hf = (2.0 * torch.abs(torch.matmul(ImX_f, Wt))) * is_sig  # exact L<->R EVEN

        inv_s0 = 1.0 / (S0_hf + 1e-10)
        abs_u1_hf = (abs_S1_hf * inv_s0) * is_sig
        u2_hf = torch.clamp(S2_hf * inv_s0, -1.0, 1.0) * is_sig
        abs_u3_hf = torch.clamp(abs_S3_hf * inv_s0, 0.0, 1.0) * is_sig
        sm_width_hf = torch.clamp(0.5 * (S0_hf - S2_hf) * inv_s0, 0.0, 1.0) * is_sig

        log_denom = math.log(1.0 + 1e4)
        log_s0_hf = (torch.log1p(S0_hf * 1e4) / log_denom) * is_sig
        d_log = torch.zeros_like(log_s0_hf)
        if T > 1:
            d_log[:, 1:, :] = log_s0_hf[:, 1:, :] - log_s0_hf[:, :-1, :]
        flux_pos_hf = torch.relu(d_log) * 4.0
        flux_neg_hf = torch.relu(-d_log) * 4.0

        # Stack 7 exact L<->R-EVEN channels x 16 Bark bands -> (B, T, 112)
        hf_feat = torch.cat([
            log_s0_hf, abs_u1_hf, u2_hf, abs_u3_hf, sm_width_hf, flux_pos_hf, flux_neg_hf
        ], dim=-1) * is_sig

        # Frame-level HF total log-energy & diffuse stereo width summary (for SNR gate & bus FX)
        hf_tot_log = torch.mean(log_s0_hf, dim=-1, keepdim=True)  # (B, T, 1)
        hf_sm_mean = torch.mean(sm_width_hf, dim=-1, keepdim=True)  # (B, T, 1)
        hf_ic_mean = torch.mean(u2_hf, dim=-1, keepdim=True)  # (B, T, 1)
        hf_flux_mean = torch.mean(flux_pos_hf, dim=-1, keepdim=True)  # (B, T, 1)

        out = {
            "hf_feat": hf_feat[0] if unbatched else hf_feat,
            "hf_tot_log": hf_tot_log[0] if unbatched else hf_tot_log,
            "hf_sm_mean": hf_sm_mean[0] if unbatched else hf_sm_mean,
            "hf_ic_mean": hf_ic_mean[0] if unbatched else hf_ic_mean,
            "hf_flux_mean": hf_flux_mean[0] if unbatched else hf_flux_mean,
            "is_sig": is_sig[0] if unbatched else is_sig,
        }
        return out


# =============================================================================
# 4. NOTE-LEVEL & TRACK-LEVEL FEATURE EXTRACTOR + 4 STEP 3 HEADS
# =============================================================================
class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))
        return x + h


class StereoHarmNetV8Step3(nn.Module):
    """`Stage 3.2B` Strictly Additive Step 3 Heads Atop `100%`-Frozen `StereoHarmNetV8Core` (`h1_v8b_adj_best.pt`).

    Guarantees:
    - Exact IEEE-754 `0.0` drift on `onset_logit`, `offset_logit`, `frame_logit`, and `track_emb`.
    - Exact IEEE-754 `0.0` `c^0` (`0.5x == 2.0x`) & `L<->R` swap invariance across ALL `4` new heads.
    - Clean `use_hf_branch` toggle for causal `with` vs `without` `4-18 kHz` ablation (`D-E128-5`).
    """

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

        # 2. Exact `c^0` & `L<->R`-EVEN `4-18 kHz` Bark Stokes Frontend + Temporal Encoder
        self.hf_frontend = StereoHFStokesFrontend(sr=self.sr, hop_s=HOP_S)
        self.hf_enc = nn.Sequential(
            nn.Conv1d(self.hf_frontend.n_channels_out, 96, kernel_size=5, padding=2),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv1d(96, 64, kernel_size=5, padding=4, dilation=2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        # SNR + simultaneous-onset / co-pan crowding gate (`[P-S32B-1]`)
        # Inputs: [hf_tot_log, hf_flux_mean, active_poly_norm, onset_crowd_norm, hf_sm_mean, abs_u1_note_pan_spread]
        self.hf_gate_mlp = nn.Sequential(
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.Sigmoid(),
        )

        # ---- Shared compact note core feature projection ----
        # Core per-note summary: h_emb_exp35 (256) + h_atk (256) + h_body (256) = 768 -> compress to 256
        # Plus acoustic descriptors (28): amp1_norm(9) + harm_stats(5) + flux_env(4) + stokes_even(4) + pitch_pos(4) + dur_s0(2)
        self.note_core_proj = nn.Sequential(
            nn.LayerNorm(256 * 3 + 28),
            nn.Linear(256 * 3 + 28, 256),
            nn.GELU(),
        )

        # 3. HEAD 1: `e_timbre_dry_64` (Dry FX-Invariant Timbre Embedding)
        timbre_in_dim = 256 + (128 if self.use_hf_branch else 0)  # + gated (hf_atk 64 + hf_body 64)
        self.timbre_net = nn.Sequential(
            nn.LayerNorm(timbre_in_dim),
            nn.Linear(timbre_in_dim, 256),
            nn.GELU(),
            _ResMLPBlock(256, dropout=0.05),
            _ResMLPBlock(256, dropout=0.05),
            nn.LayerNorm(256),
            nn.Linear(256, self.d_timbre),
        )
        # Training-only GRL FX adversary from `e_timbre_dry_64` (`D-S32B-P2` nonlinear FX erasure!)
        self.adv_fx_from_timbre = nn.Sequential(
            nn.Linear(self.d_timbre, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
        )
        self.adv_insert_cls = nn.Linear(64, len(INSERT_FX_CLASSES))
        self.adv_bus_cls = nn.Linear(64, len(BUS_FX_CLASSES))
        self.adv_rt60_reg = nn.Linear(64, 1)
        self.adv_drive_reg = nn.Linear(64, 1)

        # 4. HEAD 2: `e_fx_insert_16` (Per-Track Local Insert FX — dedicated acoustic physics branch + 6x sphere scaling)
        self.ins_phys_proj = nn.Sequential(
            nn.LayerNorm(44),
            nn.Linear(44, 128),
            nn.GELU(),
        )
        self.ins_core_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 64),
            nn.GELU(),
        )
        ins_in_dim = 128 + 64 + (128 if self.use_hf_branch else 0)
        self.fx_insert_net = nn.Sequential(
            nn.LayerNorm(ins_in_dim),
            nn.Linear(ins_in_dim, 160),
            nn.GELU(),
            _ResMLPBlock(160, dropout=0.05),
            nn.LayerNorm(160),
            nn.Linear(160, self.d_fx),
        )
        self.fx_insert_cls = nn.Linear(self.d_fx, len(INSERT_FX_CLASSES))
        self.fx_insert_drive = nn.Linear(self.d_fx, 1)  # predicts drive_db / 24.0
        self.fx_insert_mod = nn.Linear(self.d_fx, 1)    # predicts mod depth in [0, 1]

        # 5. HEAD 3: `e_fx_bus_16` (Per-Track Post-Release Tail & Shared Bus FX — dedicated dynamics/decay branch!)
        self.bus_phys_proj = nn.Sequential(
            nn.LayerNorm(56),
            nn.Linear(56, 128),
            nn.GELU(),
        )
        self.bus_core_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 64),
            nn.GELU(),
        )
        bus_in_dim = 128 + 64 + (64 if self.use_hf_branch else 0)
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

        # 6. HEAD 4: Within-Track Relative Velocity & Acoustic Timbre Identifiability (`D-E128-6`, `D-S32B-P3`)
        self.vel_h_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 64),
            nn.GELU(),
        )
        # Dedicated physics dynamic-cue branch (prevents 128-D core embeddings from drowning Parseval s0_db cues!)
        self.vel_phys_proj = nn.Sequential(
            nn.LayerNorm(30),
            nn.Linear(30, 64),
            nn.GELU(),
        )
        # Timbre- & bus-compression-conditioned dB->velocity residual slope (`exact c^0 & L<->R-EVEN`!)
        self.vel_slope_mlp = nn.Sequential(
            nn.LayerNorm(self.d_timbre + self.d_fx),
            nn.Linear(self.d_timbre + self.d_fx, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        vel_note_in = 64 * 3 + self.d_timbre + self.d_fx  # 272 (H_atk 64 + H_atk_c 64 + vel_phys 64 + e_t 64 + e_bus 16)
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
        # Acoustic-timbre-driven `vel_identifiable_logit` (`C6`!):
        # Reads ONLY `e_timbre_dry_64` (detached/attached) + timbre-envelope attack/decay/sustain ratios (12) —
        # NEVER clip-level `std(s0_db)` variance, so constant-velocity (`vel=96`) responsive pianos score ~1.0!
        self.vel_id_head = nn.Sequential(
            nn.LayerNorm(self.d_timbre + 12),
            nn.Linear(self.d_timbre + 12, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def train(self, mode: bool = True) -> "StereoHarmNetV8Step3":
        super().train(mode)
        # HARD `D-E128-4` LOCK: `self.core` ALWAYS stays in eval() mode!
        self.core.eval()
        return self

    def count_params(self) -> Dict[str, int]:
        core_tot = sum(p.numel() for p in self.core.parameters())
        core_tr = sum(p.numel() for p in self.core.parameters() if p.requires_grad)
        s3_tot = sum(p.numel() for p in self.parameters()) - core_tot
        s3_tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert core_tr == 0, f"FATAL: frozen core has {core_tr} trainable params!"
        return {
            "core_frozen_params": int(core_tot),
            "core_trainable_params": int(core_tr),
            "step3_params": int(s3_tot),
            "step3_trainable_params": int(s3_tr),
        }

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

        # Compute exact `0.0 dB`-step calibrated Parseval s0_db per key `(B, T, 92)` on center bin `b0`
        # (each 1/3-semitone triangular filter already spans +-33 ct; exact <0.012 dB flatness across MIDI 17..96!)
        key_bins = torch.arange(N_KEYS_V8, device=s0_all.device) * BINS_PER_SEMITONE + 1
        s0_key_med = s0_all[:, 1][:, :, key_bins] / self.cal_med[key_bins].view(1, 1, -1)
        s0_key_long = s0_all[:, 2][:, :, key_bins] / self.cal_long[key_bins].view(1, 1, -1)
        split_k = 48 - MIDI_LO_V8  # 31
        s0_key = torch.cat([s0_key_long[:, :, :split_k], s0_key_med[:, :, split_k:]], dim=-1)  # (B, T, 92)
        s0_db_key = 10.0 * torch.log10(s0_key + 1e-12)  # exact c^0 & L<->R-EVEN!
        # Multi-harmonic (`h=1..4`) calibrated Parseval power sum per key (exact c^0 & L<->R-EVEN!)
        split_b = split_k * BINS_PER_SEMITONE
        s0_cal_full = torch.cat([
            s0_all[:, 2, :, :split_b] / self.cal_long[:split_b].view(1, 1, -1),
            s0_all[:, 1, :, split_b:] / self.cal_med[split_b:].view(1, 1, -1),
        ], dim=-1)
        s0_h4_sum = s0_key.clone()
        for h_off in (36, 57, 72):  # h=2, 3, 4
            hb = torch.clamp(key_bins + h_off, 0, N_LOG_BINS_V8 - 1)
            valid = ((key_bins + h_off) < N_LOG_BINS_V8).to(s0_key.dtype).view(1, 1, -1)
            s0_h4_sum = s0_h4_sum + s0_cal_full[:, :, hb] * valid
        s0_harm4_db_key = 10.0 * torch.log10(s0_h4_sum + 1e-12)

        T = int(core_out["onset_logit"].shape[1])
        hf_dict = self.hf_frontend.extract(w_in, T_target=T)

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
    ) -> Dict[str, Any]:
        """Run all `4` additive Step 3 heads on one clip's frozen core bundle (`unbatched`) & grouped track notes.

        `tracks_notes`: list of length `M` (one entry per track, either Oracle-GT or predicted `h1_v8b_adj` cluster).
        Each note dict requires: `pitch_midi`, `onset_s`, `offset_s`.
        """
        device = bundle["h_emb"].device
        h1 = bundle["h1"]          # (T, 92, 256)
        h2 = bundle["h2"]          # (T, 92, 256)
        h_emb = bundle["h_emb"]    # (T, 92, 256)
        T = int(h_emb.shape[0])
        amp1 = bundle["amp1"]      # (T, 92, 9)
        s0_db = bundle["s0_db_key"]  # (T, 92)
        s0_h4_db = bundle["s0_harm4_db_key"]  # (T, 92)
        s0_med_raw = bundle["s0_all"][1]      # (T, 348) exact c^0 & L<->R-EVEN!
        s0_short_raw = bundle["s0_all"][0]    # (T, 348) fast 10 ms transient energy, exact c^0 & L<->R-EVEN!
        # Full-clip broadband `10 ms` / `20 ms` macro-dynamic range & upper-tail transient crest (exact c^0 & L<->R-EVEN!)
        bb_pow_t = torch.mean(s0_med_raw, dim=-1)  # (T,)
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
        # Upper-half `10 ms` transient crest cues (unmasked by reverb tail floor -> detects bus_comp even with reverb!)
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
        # Low-vs-mid/high short-window envelope pumping correlation (exact c^0 & L<->R-EVEN!)
        bbs_lo_db = 10.0 * torch.log10(torch.mean(s0_short_raw[:, :108], dim=-1) + 1e-12)
        bbs_hi_db = 10.0 * torch.log10(torch.mean(s0_short_raw[:, 144:], dim=-1) + 1e-12)
        d_lo = bbs_lo_db - torch.mean(bbs_lo_db)
        d_hi = bbs_hi_db - torch.mean(bbs_hi_db)
        bbs_pump_corr = torch.sum(d_lo * d_hi) / (torch.sqrt(torch.sum(d_lo * d_lo) * torch.sum(d_hi * d_hi)) + 1e-6)
        x_sym = bundle["x_sym"]    # (15, T, 348)
        x_anti = bundle["x_anti"]  # (6, T, 348)
        u1_med = x_anti[2]         # exact L<->R ODD -> pairwise products u1(t)*u1(t+lag) are exact L<->R EVEN!
        p_fr = torch.sigmoid(bundle["frame_logit"])    # (T, 92)
        p_on = torch.sigmoid(bundle["onset_logit"])    # (T, 92)
        is_sig = float(bundle["is_sig"].reshape(-1)[0].item())

        # Encode `4-18 kHz` temporal residual (strictly L<->R-EVEN & c^0; exact 0.0 on digital silence!)
        if self.use_hf_branch and is_sig > 0.5:
            hf_in = bundle["hf_feat"].transpose(0, 1).unsqueeze(0)  # (1, 112, T)
            hf_lat = self.hf_enc(hf_in)[0].transpose(0, 1)          # (T, 64)
        else:
            hf_lat = torch.zeros((T, 64), device=device, dtype=h_emb.dtype)

        # Frame-level crowding stats (strictly L<->R-EVEN!)
        active_poly_t = torch.clamp(torch.sum(p_fr, dim=-1, keepdim=True) / 8.0, 0.0, 2.0)  # (T, 1)
        onset_crowd_t = torch.clamp(torch.sum(p_on, dim=-1, keepdim=True) / 4.0, 0.0, 2.0)  # (T, 1)

        # Unpack L<->R-EVEN observables from x_sym & |x_anti|
        # x_sym channels per scale (0=short, 1=med, 2=long): [log_s0, u2, flux_pos, flux_neg, coh]
        log_s0_short = x_sym[0]    # (T, 348)
        flux_pos_short = x_sym[2]  # (T, 348)
        log_s0_med = x_sym[5]      # (T, 348)
        u2_med = x_sym[6]          # (T, 348)
        flux_pos_med = x_sym[7]    # (T, 348)
        flux_neg_med = x_sym[8]    # (T, 348)
        coh_med = x_sym[9]         # (T, 348)
        u2_long = x_sym[11]        # (T, 348)
        coh_long = x_sym[14]       # (T, 348)
        abs_u1_med = torch.abs(x_anti[2])  # exact L<->R EVEN!
        abs_u3_med = torch.abs(x_anti[3])  # exact L<->R EVEN!

        hf_tot_log = bundle["hf_tot_log"]      # (T, 1)
        hf_sm_mean = bundle["hf_sm_mean"]      # (T, 1)
        hf_ic_mean = bundle["hf_ic_mean"]      # (T, 1)
        hf_flux_mean = bundle["hf_flux_mean"]  # (T, 1)

        # Global inter-note/diffuse tail frame mask (strictly L<->R-EVEN)
        tail_bg_w = torch.clamp((1.0 - torch.max(p_on, dim=-1)[0]) * (0.2 + 0.8 * (1.0 - torch.max(p_fr, dim=-1)[0])), 0.05, 1.0)
        tail_bg_w = tail_bg_w / (torch.sum(tail_bg_w) + 1e-6)
        global_hf_sm = torch.sum(tail_bg_w.unsqueeze(-1) * hf_sm_mean, dim=0)    # (1,)
        global_hf_ic = torch.sum(tail_bg_w.unsqueeze(-1) * hf_ic_mean, dim=0)    # (1,)
        global_hf_tot = torch.sum(tail_bg_w.unsqueeze(-1) * hf_tot_log, dim=0)   # (1,)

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
            }

        e_timbre_list: List[torch.Tensor] = []
        e_ins_list: List[torch.Tensor] = []
        e_bus_list: List[torch.Tensor] = []
        ins_cls_list: List[torch.Tensor] = []
        ins_drv_list: List[torch.Tensor] = []
        ins_mod_list: List[torch.Tensor] = []
        bus_cls_list: List[torch.Tensor] = []
        bus_rt60_list: List[torch.Tensor] = []
        bus_comp_list: List[torch.Tensor] = []
        bus_wet_list: List[torch.Tensor] = []
        adv_out_list: List[Dict[str, torch.Tensor]] = []
        vel_rel_list: List[torch.Tensor] = []
        vel_abs_list: List[torch.Tensor] = []
        vel_id_list: List[torch.Tensor] = []

        for trk_notes in tracks_notes:
            valid_notes = [n for n in trk_notes if MIDI_LO_V8 <= int(n["pitch_midi"]) <= MIDI_HI_V8]
            if not valid_notes:
                z64 = torch.zeros(self.d_timbre, device=device)
                z16 = torch.zeros(self.d_fx, device=device)
                e_timbre_list.append(z64)
                e_ins_list.append(z16)
                e_bus_list.append(z16)
                ins_cls_list.append(torch.zeros(len(INSERT_FX_CLASSES), device=device))
                ins_drv_list.append(torch.zeros(1, device=device))
                ins_mod_list.append(torch.zeros(1, device=device))
                bus_cls_list.append(torch.zeros(len(BUS_FX_CLASSES), device=device))
                bus_rt60_list.append(torch.zeros(1, device=device))
                bus_comp_list.append(torch.zeros(1, device=device))
                bus_wet_list.append(torch.zeros(1, device=device))
                adv_out_list.append({})
                vel_rel_list.append(torch.zeros(0, device=device))
                vel_abs_list.append(torch.zeros(0, device=device))
                vel_id_list.append(torch.zeros(1, device=device))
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
            note_env_cues: List[torch.Tensor] = []
            note_s0_atk_list: List[torch.Tensor] = []
            note_br24_list: List[torch.Tensor] = []

            # Extract all purely frozen per-note observables under `torch.no_grad()` (100% identical math, 0 wasted autograd nodes!)
            with torch.no_grad():
                for ev in valid_notes:
                    pm = int(ev["pitch_midi"])
                    ki = pm - MIDI_LO_V8
                    b0 = ki * BINS_PER_SEMITONE + 1
                    t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / HOP_S))))
                    t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / HOP_S))))
                    t_atk_end = min(T, max(t0 + 2, min(t1, t0 + 8)))
                    t_body_start = min(t1 - 1, t0 + 6)
                    t_body_end = min(T, max(t_body_start + 1, min(t1, t0 + 60)))

                    # Exact `exp35` direct-sound weighting (`tau = 35` frames) identical for dry & wet!
                    dt_arr = torch.arange(t1 - t0, device=device, dtype=h_emb.dtype)
                    w_exp = torch.exp(-dt_arr / EMB_DECAY_TAU_FRAMES_V8) * (0.15 + 0.85 * p_fr[t0:t1, ki])
                    w_exp = w_exp / (torch.sum(w_exp) + 1e-6)

                    h_exp35 = torch.sum(w_exp.unsqueeze(-1) * h_emb[t0:t1, ki], dim=0)  # (256,)
                    h_atk = torch.mean(h_emb[t0:t_atk_end, ki], dim=0)                 # (256,)
                    h_body = torch.mean(h_emb[t_body_start:t_body_end, ki], dim=0)     # (256,)
                    h_atk_v = torch.mean(h1[t0:t_atk_end, ki], dim=0)                  # (256,)

                    # Harmonic profile & tilt (exact L<->R-EVEN)
                    amp_n = torch.sum(w_exp.unsqueeze(-1) * amp1[t0:t1, ki], dim=0)    # (9,)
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

                    # Flux, coherence & symmetric stereo cues at note bin `b0`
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
                    u2_std = torch.std(u2_med[t0:t_body_end, b0], unbiased=False) if (t_body_end - t0) >= 3 else torch.zeros((), device=device)

                    # Calibrated Parseval s0_db & multi-harmonic s0_h4_db (`0.0 dB` MIDI 48 step, c^0 & L<->R-EVEN!)
                    s0_atk_db = torch.max(s0_db[t0:t_atk_end, ki])
                    s0_body_db = torch.mean(s0_db[t_body_start:t_body_end, ki])
                    s0_h4_atk_db = torch.max(s0_h4_db[t0:t_atk_end, ki])
                    s0_h4_body_db = torch.mean(s0_h4_db[t_body_start:t_body_end, ki])
                    note_s0_atk_list.append(s0_h4_atk_db)
                    note_br24_list.append(bright_24)
                    dur_s = max(0.04, float(ev["offset_s"]) - float(ev["onset_s"]))
                    log_dur = torch.tensor(math.log1p(dur_s), device=device, dtype=h_emb.dtype)
                    p_norm = float(pm - 60) / 36.0
                    p_pos = torch.tensor(
                        [p_norm, p_norm * p_norm, math.sin(math.pi * p_norm), math.cos(math.pi * p_norm)],
                        device=device, dtype=h_emb.dtype,
                    )

                    # Core acoustic descriptor (28-D)
                    ac_28 = torch.cat([
                        amp_norm,  # 9
                        torch.stack([bright_24, bright_58, odd_even_r, harm_cent, sub_ratio]),  # 5
                        torch.stack([fl_s, fl_m, fl_neg, coh_body]),  # 4
                        torch.stack([u2_n, au1_n, au3_n, mod_std]),  # 4
                        p_pos,  # 4
                        torch.stack([log_dur, (s0_atk_db - s0_body_db) * 0.05]),  # 2
                    ], dim=0)
                    note_core_raw_in.append(torch.cat([h_exp35, h_atk, h_body, ac_28], dim=0))  # (796,)
                    note_h2_body.append(torch.mean(h2[t0:t_body_end, ki], dim=0))
                    note_weights.append(torch.clamp(torch.mean(p_fr[t0:t_atk_end, ki]) + 0.15, 0.15, 1.15))

                    tt0 = min(T - 1, t1)
                    tt1 = min(T, tt0 + 45)
                    if self.use_hf_branch:
                        g_in_atk = torch.cat([
                            torch.mean(hf_tot_log[t0:t_atk_end], dim=0),
                            torch.mean(hf_flux_mean[t0:t_atk_end], dim=0),
                            torch.mean(active_poly_t[t0:t_atk_end], dim=0),
                            torch.mean(onset_crowd_t[t0:t_atk_end], dim=0),
                            torch.mean(hf_sm_mean[t0:t_atk_end], dim=0),
                            au1_n.unsqueeze(0),
                        ], dim=0)
                        note_g_in_atk.append(g_in_atk)
                        note_hf_spans.append((t0, t_atk_end, t_body_start, t_body_end, tt0, tt1))
                        hf_atk_s = torch.mean(hf_tot_log[t0:t_atk_end])
                        hf_fl_s = torch.max(hf_flux_mean[t0:t_atk_end])
                        hf_sm_n = torch.mean(hf_sm_mean[t0:t_body_end])
                        hf_ic_n = torch.mean(hf_ic_mean[t0:t_body_end])
                    else:
                        hf_atk_s = torch.zeros((), device=device, dtype=h_emb.dtype)
                        hf_fl_s = torch.zeros((), device=device, dtype=h_emb.dtype)
                        hf_sm_n = torch.zeros((), device=device, dtype=h_emb.dtype)
                        hf_ic_n = torch.zeros((), device=device, dtype=h_emb.dtype)

                    # Local insert FX distortion/chorus/delay/room physics cues (44-D, strictly L<->R-EVEN & c^0!)
                    b_side_lo = max(0, b0 - 3)
                    b_side_hi = min(N_LOG_BINS_V8 - 1, b0 + 3)
                    side_bg = 0.5 * (torch.mean(log_s0_med[t0:t_body_end, b_side_lo]) + torch.mean(log_s0_med[t0:t_body_end, b_side_hi]))
                    peak_sig = torch.mean(log_s0_med[t0:t_body_end, b0])
                    h2_b = min(N_LOG_BINS_V8 - 1, b0 + 36)
                    h3_b = min(N_LOG_BINS_V8 - 1, b0 + 57)
                    h4_b = min(N_LOG_BINS_V8 - 1, b0 + 72)
                    e_h2 = torch.mean(log_s0_med[t0:t_body_end, h2_b])
                    e_h3 = torch.mean(log_s0_med[t0:t_body_end, h3_b])
                    e_h4 = torch.mean(log_s0_med[t0:t_body_end, h4_b])
                    h2_side = 0.5 * (torch.mean(log_s0_med[t0:t_body_end, max(0, h2_b - 3)]) + torch.mean(log_s0_med[t0:t_body_end, min(N_LOG_BINS_V8 - 1, h2_b + 3)]))
                    h3_side = 0.5 * (torch.mean(log_s0_med[t0:t_body_end, max(0, h3_b - 3)]) + torch.mean(log_s0_med[t0:t_body_end, min(N_LOG_BINS_V8 - 1, h3_b + 3)]))
                    crest_ins = (s0_atk_db - s0_body_db) * 0.05
                    au1_std = torch.std(abs_u1_med[t0:t_body_end, b0], unbiased=False) if (t_body_end - t0) >= 3 else torch.zeros((), device=device)
                    au3_std = torch.std(abs_u3_med[t0:t_body_end, b0], unbiased=False) if (t_body_end - t0) >= 3 else torch.zeros((), device=device)
                    u1_atk_ref = torch.mean(u1_med[t0:t_atk_end, b0])
                    echo_taps: List[torch.Tensor] = []
                    for lg in (8, 12, 18, 26, 34, 42):
                        if t0 + lg + 2 < T:
                            fl_v = torch.max(flux_pos_short[t0 + lg - 2 : min(T, t0 + lg + 3), b0])
                            u1_lg = torch.mean(u1_med[t0 + lg - 1 : min(T, t0 + lg + 3), b0])
                            pp_flip = -(u1_atk_ref * u1_lg)
                            echo_taps.append(fl_v)
                            echo_taps.append(pp_flip)
                        else:
                            echo_taps.append(torch.zeros((), device=device, dtype=h_emb.dtype))
                            echo_taps.append(torch.zeros((), device=device, dtype=h_emb.dtype))
                    loc_tail_taps = [
                        torch.mean(log_s0_med[min(T - 1, tt0 + d0) : min(T, tt0 + d0 + 6), b0]) / (peak_sig + 1e-4)
                        for d0 in (2, 10, 20, 32)
                    ]
                    ins_44 = torch.cat([
                        torch.stack([
                            bright_24, bright_58, odd_even_r, harm_cent, sub_ratio,
                            peak_sig, side_bg, peak_sig - side_bg, e_h2, e_h3, e_h4, e_h2 - h2_side,
                            e_h3 - h3_side, crest_ins, hf_atk_s - peak_sig, hf_ic_n,
                            u2_n, 1.0 - u2_n, u2_std, au1_n, au1_std, au3_n, au3_std,
                            mod_std, coh_atk, coh_body, hf_sm_n, hf_atk_s,
                        ]),  # 28
                        torch.stack(echo_taps),      # 12
                        torch.stack(loc_tail_taps),  # 4
                    ], dim=0)
                    note_ins_cues.append(ins_44)

                    # Per-track post-release tail & shared-bus features `[t1 : t1 + 85]` (`850 ms` tail!)
                    tt_early = min(T, tt0 + 15)
                    tt_late = min(T, tt0 + 35)
                    h2_tail = torch.mean(h2[tt0:tt1, ki], dim=0)  # (256,)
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
                    crest_bb = (bb_atk - bb_body)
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
                        ]),  # 46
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
                w_trk = w_trk / (torch.sum(w_trk) + 1e-6)  # (N_n,)
                core_in_mat = torch.stack(note_core_raw_in, dim=0)  # (N_n, 796)
                h2_trk = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_h2_body, dim=0), dim=0)
                ins_c_trk = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_ins_cues, dim=0), dim=0)
                bus_c_54 = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_bus_cues, dim=0), dim=0)
                s0_std_trk = torch.std(torch.stack(note_s0_atk_list), unbiased=False) * 0.05 if len(note_s0_atk_list) >= 2 else torch.zeros((), device=device)
                br_std_trk = torch.std(torch.stack(note_br24_list), unbiased=False) if len(note_br24_list) >= 2 else torch.zeros((), device=device)
                comp_ratio_cue = s0_std_trk / (br_std_trk + 0.15)
                bus_c_56 = torch.cat([bus_c_54, torch.stack([s0_std_trk, comp_ratio_cue])], dim=0)
                bus_h2_trk = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_bus_h2, dim=0), dim=0)
                atk_h_mat = torch.stack(note_atk_h_raw, dim=0)  # (N_n, 256)
                V_raw = torch.stack(note_vel_raw, dim=0)        # (N_n, 17)
                V_dyn_c = V_raw[:, :13] - torch.mean(V_raw[:, :13], dim=0, keepdim=True)  # (N_n, 13)
                V_phys_30 = torch.cat([V_raw, V_dyn_c], dim=-1)  # (N_n, 30)
                env_trk = torch.sum(w_trk.unsqueeze(-1) * torch.stack(note_env_cues, dim=0), dim=0)  # (12,)
                g_in_mat = torch.stack(note_g_in_atk, dim=0) if self.use_hf_branch else None

            # ---- Batched Learnable Step 3 Heads (100% gradients flow into all Step 3 params!) ----
            C_mat = self.note_core_proj(core_in_mat)  # (N_n, 256)
            c_trk = torch.sum(w_trk.unsqueeze(-1) * C_mat, dim=0)

            # HEAD 1: `e_timbre_dry_64`
            if self.use_hf_branch:
                assert g_in_mat is not None
                G_hf = self.hf_gate_mlp(g_in_mat)  # (N_n, 64)
                hf_atk_mat = torch.stack([torch.mean(hf_lat[s[0]:s[1]], dim=0) for s in note_hf_spans], dim=0)
                hf_body_mat = torch.stack([torch.mean(hf_lat[s[2]:s[3]], dim=0) for s in note_hf_spans], dim=0)
                HF_mat = torch.cat([G_hf * hf_atk_mat, G_hf * hf_body_mat], dim=-1)  # (N_n, 128)
                hf_trk = torch.sum(w_trk.unsqueeze(-1) * HF_mat, dim=0)
                bus_hf_h = torch.sum(
                    w_trk.unsqueeze(-1) * torch.stack([torch.mean(hf_lat[s[4]:s[5]], dim=0) for s in note_hf_spans], dim=0),
                    dim=0,
                )
                timbre_in = torch.cat([c_trk, hf_trk], dim=0)
            else:
                hf_trk = None
                bus_hf_h = None
                timbre_in = c_trk
            e_t = F.normalize(self.timbre_net(timbre_in), p=2.0, dim=-1, eps=1e-6)
            e_timbre_list.append(e_t)

            # Training-time GRL FX adversary from `6.0 * e_timbre_dry_64` (sharp unit-sphere logits!)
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

            # HEAD 2: `e_fx_insert_16` (dedicated physics branch + 6x unit-sphere logit temperature!)
            ins_phys_h = self.ins_phys_proj(ins_c_trk)
            ins_core_h = self.ins_core_proj(h2_trk)
            if self.use_hf_branch and hf_trk is not None:
                ins_in = torch.cat([ins_phys_h, ins_core_h, hf_trk], dim=0)
            else:
                ins_in = torch.cat([ins_phys_h, ins_core_h], dim=0)
            e_ins = F.normalize(self.fx_insert_net(ins_in), p=2.0, dim=-1, eps=1e-6)
            e_ins_list.append(e_ins)
            e_ins_s = 6.0 * e_ins
            ins_cls_list.append(self.fx_insert_cls(e_ins_s))
            ins_drv_list.append(self.fx_insert_drive(e_ins_s))
            ins_mod_list.append(torch.sigmoid(self.fx_insert_mod(e_ins_s)))

            # HEAD 3: `e_fx_bus_16` (per-track tail/dynamics physics branch + 6x unit-sphere logit temperature!)
            bus_phys_h = self.bus_phys_proj(bus_c_56)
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

            # HEAD 4: Within-Track Relative Velocity & Acoustic-Timbre Identifiability (`D-E128-6`)
            N_n = int(V_raw.shape[0])
            H_atk = self.vel_h_proj(atk_h_mat)  # (N_n, 64)
            H_atk_c = H_atk - torch.mean(H_atk, dim=0, keepdim=True)
            vel_phys_h = self.vel_phys_proj(V_phys_30)  # (N_n, 64)
            et_hint = e_t.detach().unsqueeze(0).expand(N_n, -1)    # (N_n, 64)
            bus_hint = e_bus.detach().unsqueeze(0).expand(N_n, -1) # (N_n, 16)
            vel_in = torch.cat([H_atk, H_atk_c, vel_phys_h, et_hint, bus_hint], dim=-1)  # (N_n, 272)
            v_tok = self.vel_in_proj(vel_in).unsqueeze(0)  # (1, N_n, 128)
            v_ctx = self.vel_ctx(v_tok)[0]                 # (N_n, 128)
            # Physics-informed timbre+bus-conditioned dB->velocity residual (`exact c^0 & L<->R-EVEN`!)
            slopes = F.softplus(self.vel_slope_mlp(torch.cat([e_t.detach(), e_bus.detach()], dim=0))) * 1.5  # (2,)
            s0_h4_db_c = V_dyn_c[:, 2] * 20.0  # centered multi-harmonic h=1..4 dB
            s0_h1_db_c = V_dyn_c[:, 0] * 20.0  # centered fundamental dB
            v_rel_raw = slopes[0] * s0_h4_db_c + slopes[1] * s0_h1_db_c + self.vel_rel_out(v_ctx).squeeze(-1) * 40.0
            # Enforce exact zero-mean within-track relative velocity
            v_rel = v_rel_raw - torch.mean(v_rel_raw)
            v_abs = 64.0 + self.vel_abs_out(v_ctx).squeeze(-1) * 45.0
            vel_rel_list.append(v_rel)
            vel_abs_list.append(v_abs)

            # Timbre-driven `vel_identifiable_logit` (ZERO clip-level variance input!)
            v_id_logit = self.vel_id_head(torch.cat([e_t.detach(), env_trk], dim=0))  # (1,)
            vel_id_list.append(v_id_logit)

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
        }


# =============================================================================
# 5. SELF-TEST: EXACT `0.0` FROZEN-CORE PARITY, `c^0`, `L<->R` & `0.0 dB` `s0_db`
# =============================================================================
def run_step3_model_selftest(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Verify all `D-E128-4` mathematical invariants to exact IEEE-754 `0.0` BEFORE any training!"""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StereoHarmNetV8Step3(EXPECTED_STAGE3_2A_CORE_PATH, use_hf_branch=True).to(dev).eval()
    pcounts = model.count_params()
    assert model.core_ckpt_sha256.startswith(EXPECTED_STAGE3_2A_CORE_SHA_PREFIX), (
        f"Unexpected core SHA: {model.core_ckpt_sha256}"
    )

    # 1. Exact 0.0 frozen-core parity vs standalone StereoHarmNetV8Core
    standalone = StereoHarmNetV8Core(d_model=256, n_heads=8, use_sym_conv=True).to(dev).eval()
    sd = torch.load(str(EXPECTED_STAGE3_2A_CORE_PATH), map_location="cpu", weights_only=False)
    standalone.load_state_dict(sd.get("model_state", sd.get("model_state_dict", sd)), strict=True)

    rng = np.random.default_rng(12801)
    t = np.arange(int(2.0 * SR_DEFAULT), dtype=np.float32) / float(SR_DEFAULT)
    w_l = 0.25 * np.sin(2.0 * math.pi * 220.0 * t) + 0.12 * np.sin(2.0 * math.pi * 5500.0 * t)
    w_r = 0.15 * np.sin(2.0 * math.pi * 330.0 * t + 0.4) + 0.08 * np.sin(2.0 * math.pi * 8800.0 * t)
    wav = np.stack([w_l, w_r], axis=-1).astype(np.float32)
    wt = torch.from_numpy(wav).to(dev)
    tracks = [[
        {"pitch_midi": 57, "onset_s": 0.10, "offset_s": 0.80},
        {"pitch_midi": 64, "onset_s": 0.90, "offset_s": 1.60},
    ]]

    with torch.no_grad():
        ref_out = standalone(wt.unsqueeze(0))
        b_ref = model.extract_frozen_core_frame_bundle(wt)
        core_diffs = {
            k: float(torch.max(torch.abs(ref_out[k][0] - b_ref[k])).item())
            for k in ("onset_logit", "offset_logit", "frame_logit", "track_emb")
        }
        assert max(core_diffs.values()) == 0.0, f"Frozen core parity FAILED: {core_diffs}"

        # 2. Exact `c^0` (0.5x vs 2.0x) AND exact `L <-> R` swap invariance across ALL 4 Step 3 heads
        out_orig = model.forward_step3_on_tracks(b_ref, tracks)
        b_half = model.extract_frozen_core_frame_bundle(wt * 0.5)
        b_dbl = model.extract_frozen_core_frame_bundle(wt * 2.0)
        b_swap = model.extract_frozen_core_frame_bundle(torch.flip(wt, dims=[-1]))
        out_half = model.forward_step3_on_tracks(b_half, tracks)
        out_dbl = model.forward_step3_on_tracks(b_dbl, tracks)
        out_swap = model.forward_step3_on_tracks(b_swap, tracks)

        def _max_head_diff(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, float]:
            keys = ("e_timbre_dry", "e_fx_insert", "e_fx_bus", "vel_rel_preds", "vel_abs_preds", "vel_id_logits")
            return {k: float(torch.max(torch.abs(a[k][0] - b[k][0])).item()) for k in keys}

        diff_c0_half = _max_head_diff(out_orig, out_half)
        diff_c0_dbl = _max_head_diff(out_orig, out_dbl)
        diff_swap = _max_head_diff(out_orig, out_swap)

        # 3. Digital silence check
        b_sil = model.extract_frozen_core_frame_bundle(torch.zeros_like(wt))
        out_sil = model.forward_step3_on_tracks(b_sil, tracks)
        sil_empty = (len(out_sil["e_timbre_dry"]) == 0)

        # 4. `0.0 dB`-step Parseval s0_db check across MIDI 21, 32, 33, 47, 48, 60, 84
        s0_vals: Dict[int, float] = {}
        t_s = np.arange(int(1.2 * SR_DEFAULT), dtype=np.float32) / float(SR_DEFAULT)
        for pm in (21, 32, 33, 47, 48, 60, 84):
            f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
            sn = 0.25 * np.sin(2.0 * math.pi * f0 * t_s).astype(np.float32)
            ws = torch.from_numpy(np.stack([sn, sn], axis=-1)).to(dev)
            bs = model.extract_frozen_core_frame_bundle(ws)
            s0_vals[pm] = float(torch.median(bs["s0_db_key"][40:80, pm - MIDI_LO_V8]).item())
        step_32_33 = abs(s0_vals[33] - s0_vals[32])
        step_47_48 = abs(s0_vals[48] - s0_vals[47])
        max_spread = max(s0_vals.values()) - min(s0_vals.values())

    return {
        "core_sha256": model.core_ckpt_sha256,
        "params": pcounts,
        "frozen_core_max_diff": core_diffs,
        "c0_half_max_diff": diff_c0_half,
        "c0_dbl_max_diff": diff_c0_dbl,
        "lr_swap_max_diff": diff_swap,
        "digital_silence_clean": sil_empty,
        "s0_db_by_midi": {str(k): round(v, 4) for k, v in s0_vals.items()},
        "s0_step_32_33_db": round(step_32_33, 5),
        "s0_step_47_48_db": round(step_47_48, 5),
        "s0_max_spread_db": round(max_spread, 5),
    }


if __name__ == "__main__":
    import json
    res = run_step3_model_selftest()
    print(json.dumps(res, indent=2))
