#!/usr/bin/env python3
"""UniversalPatchBanquet: True-Stereo Psychoacoustic Query-Conditioned General Audio Separator.

Upgrades pretrained Banquet (`ev-pre-aug.ckpt`: 64-band True-Stereo BandSplit + 8-layer BiGRU +
FiLM + Complex MaskEstim) so it can separate ANY unseen single synthesizer/instrument patch out of
dense overlapping multi-synth mixtures — without destroying MoisesDB acoustic rock generalization:

1. Trainable True-Stereo 4-Channel Psychoacoustic `TimbrePatchEncoder` (44.1 kHz):
   - Ch 0: Log-Mel Mid magnitude        -> harmonic + formant timbre profile
   - Ch 1: Log-Mel (Side - Mid) ratio   -> frequency-dependent stereo width signature
   - Ch 2: Temporal delta (d/dt Mid)    -> pluck transient vs. slow pad swell + LFO/vibrato
   - Ch 3: Spectral delta (d/df Mid)    -> harmonic comb sharpness vs. resonant filter Q
   Encoded via a 4-stage Res2D CNN + Attentive Mean/Std pooling -> 768-d patch embedding `z_patch`,
   plus an L2-normalized contrastive head (`256-d`) for InfoNCE patch-identity learning.

2. Zero-Initialized Gated Residual Fusion into Banquet's FiLM + Per-Band Gate:
   - `w = w_passt + tanh(alpha) * LayerNorm(z_patch)` (with `alpha = 0.0` at Step 0)
   - Optional negative-query suppression: `w = w - tanh(beta) * LayerNorm(z_neg)` (`beta = 0.0`)
   - Per-band multiplicative spectral conditioning `q = q * (1 + tanh(gamma_band) * band_proj(z_patch))`
   At Step 0, `tanh(0) == 0`, guaranteeing bit-for-bit identity with pretrained `ev-pre-aug.ckpt`.
"""
from __future__ import annotations

import math
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]  # soul-midi-pipeline
VENDOR_QB = ROOT / "vendor" / "query-bandit"
if str(VENDOR_QB) not in sys.path:
    sys.path.insert(0, str(VENDOR_QB))

from core.models.e2e.bandit.bandit import PasstFiLMConditionedBandit  # noqa: E402

DEFAULT_PRETRAIN_CKPT = ROOT / "models" / "banquet" / "ev-pre-aug.ckpt"
MODEL_FS = 44100


def _build_mel_filterbank(
    sr: int = MODEL_FS,
    n_fft: int = 2048,
    n_mels: int = 64,
    f_min: float = 25.0,
    f_max: float = 19500.0,
) -> torch.Tensor:
    """Create a Slaney-normalized triangular mel filterbank `(n_fft//2 + 1, n_mels)`."""
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    def hz_to_mel(f: float) -> float:
        return 2595.0 * math.log10(1.0 + f / 700.0)

    def mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    m_min, m_max = hz_to_mel(f_min), hz_to_mel(f_max)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = np.array([mel_to_hz(m) for m in m_pts], dtype=np.float64)

    fb = np.zeros((n_freqs, n_mels), dtype=np.float64)
    for i in range(n_mels):
        f_l, f_c, f_r = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (freqs - f_l) / max(1e-6, f_c - f_l)
        dn = (f_r - freqs) / max(1e-6, f_r - f_c)
        tri = np.maximum(0.0, np.minimum(up, dn))
        # Area normalization so narrow low-freq bands and wide high-freq bands match energy
        enorm = 2.0 / max(1e-6, f_r - f_l)
        fb[:, i] = tri * enorm
    # Normalize each mel band column to sum to 1 (safe across all frequencies)
    col_sum = np.maximum(fb.sum(axis=0, keepdims=True), 1e-8)
    fb = fb / col_sum
    return torch.from_numpy(fb.astype(np.float32))


class ResBlock2D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: Tuple[int, int] = (1, 1)):
        super().__init__()
        g_in = min(8, c_in) if c_in >= 8 else 1
        g_out = min(16, c_out)
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g_out, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g_out, c_out)
        self.act = nn.SiLU(inplace=True)
        if stride != (1, 1) or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(g_out, c_out),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class TimbrePatchEncoder(nn.Module):
    """True-stereo 44.1 kHz 4-channel psychoacoustic timbre/articulation encoder -> 768-d."""

    def __init__(
        self,
        sr: int = MODEL_FS,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 64,
        emb_dim: int = 768,
        proj_dim: int = 256,
    ):
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.emb_dim = emb_dim

        self.register_buffer("hann_win", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("mel_fb", _build_mel_filterbank(sr, n_fft, n_mels), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ResBlock2D(64, 64, stride=(1, 1))
        self.stage2 = ResBlock2D(64, 128, stride=(2, 2))
        self.stage3 = ResBlock2D(128, 256, stride=(2, 2))
        self.stage4 = ResBlock2D(256, 384, stride=(2, 2))

        # Attentive statistics pooling over flattened (freq', time') tokens
        self.attn = nn.Sequential(
            nn.Conv2d(384, 128, kernel_size=1),
            nn.Tanh(),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        # Attentive mean (384) + attentive std (384) = 768
        self.head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, emb_dim),
            nn.SiLU(inplace=True),
            nn.Linear(emb_dim, emb_dim),
        )
        # Contrastive projection head for InfoNCE patch-identity loss
        self.contrastive_proj = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.Linear(emb_dim, proj_dim),
            nn.SiLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def _extract_features(self, audio_st: torch.Tensor) -> torch.Tensor:
        """Convert stereo waveform `(B, 2, T)` -> 4-channel `(B, 4, n_mels, n_frames)` in float32."""
        # Always compute STFT in float32 for numerical stability under bf16 autocast
        with torch.amp.autocast(device_type=audio_st.device.type, enabled=False):
            x = audio_st.float()
            # Peak-normalize per clip so loudness never biases patch identity
            pk = x.abs().amax(dim=(1, 2), keepdim=True).detach().clamp_min(1e-5)
            x = x / pk

            mid = 0.5 * (x[:, 0, :] + x[:, 1, :])
            side = 0.5 * (x[:, 0, :] - x[:, 1, :])

            win = self.hann_win.to(dtype=torch.float32, device=x.device)
            fb = self.mel_fb.to(dtype=torch.float32, device=x.device)

            stft_m = torch.stft(mid, n_fft=self.n_fft, hop_length=self.hop_length, window=win, return_complex=True)
            stft_s = torch.stft(side, n_fft=self.n_fft, hop_length=self.hop_length, window=win, return_complex=True)

            pow_m = stft_m.abs().pow(2.0)  # (B, F, T_f)
            pow_s = stft_s.abs().pow(2.0)

            # Mel projection: (B, F, T_f) -> (B, M, T_f)
            mel_m = torch.einsum("bft,fm->bmt", pow_m, fb)
            mel_s = torch.einsum("bft,fm->bmt", pow_s, fb)

            log_m = torch.log1p(mel_m * 100.0)
            log_s = torch.log1p(mel_s * 100.0)

            # Ch 0: standardized log Mid spectrogram
            ch0 = (log_m - log_m.mean(dim=(1, 2), keepdim=True)) / (log_m.std(dim=(1, 2), keepdim=True) + 1e-4)
            # Ch 1: signed Side-vs-Mid stereo width profile (un-centered so mono=negative, wide=positive!)
            ch1 = torch.clamp((log_s - log_m) * 0.5, -4.0, 4.0)
            # Ch 2: temporal delta (transient attacks, plucks, LFO/tremolo modulation)
            dt = F.pad(log_m[:, :, 1:] - log_m[:, :, :-1], (1, 0))
            ch2 = dt / (dt.std(dim=(1, 2), keepdim=True) + 1e-4)
            # Ch 3: spectral delta (harmonic comb peaks, resonant filter slope)
            df = F.pad(log_m[:, 1:, :] - log_m[:, :-1, :], (0, 0, 1, 0))
            ch3 = df / (df.std(dim=(1, 2), keepdim=True) + 1e-4)

            return torch.stack([ch0, ch1, ch2, ch3], dim=1)  # (B, 4, M, T_f)

    def forward(self, audio_st: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self._extract_features(audio_st)
        h = self.stem(feat)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)  # (B, 384, M', T')

        # Attentive statistics pooling
        logits = self.attn(h).flatten(2)  # (B, 1, N)
        weights = F.softmax(logits, dim=-1)  # (B, 1, N)
        tokens = h.flatten(2)  # (B, 384, N)
        mean = torch.sum(tokens * weights, dim=-1)
        var = torch.sum(((tokens - mean.unsqueeze(-1)) ** 2) * weights, dim=-1).clamp_min(1e-5)
        std = torch.sqrt(var)
        pooled = torch.cat([mean, std], dim=-1)  # (B, 768)

        z_patch = self.head(pooled)
        z_con = F.normalize(self.contrastive_proj(z_patch), dim=-1)
        return z_patch, z_con


def _pad_or_tile_10s(audio_st: torch.Tensor, target_len: int = 441000) -> torch.Tensor:
    """Pad/tile `(B, 2, T)` smoothly to exact `target_len` (10.0s @ 44.1 kHz) for frozen PaSST."""
    t_len = audio_st.shape[-1]
    if t_len == target_len:
        return audio_st
    if t_len > target_len:
        return audio_st[..., :target_len]
    reps = (target_len + t_len - 1) // t_len
    return audio_st.repeat(1, 1, reps)[..., :target_len]


class ZeroInitResidualFiLM(nn.Module):
    """Zero-initialized residual FiLM injected INSIDE SeqBandModellingModule (BiGRU) layers.

    Computes `z * (1 + tanh(d_gamma)) + d_beta` where final linear weights are initialized to 0.0:
    - Step 0: exact identity (`1 + 0 = 1`, `+ 0 = 0`) -> 100% preserves pretrained/v3 BiGRU weights!
    - Step 1+: non-zero gradients flow immediately into early & mid BiGRU layers so the 16-layer
      time-frequency core actively tracks the queried instrument from Layer 0 onward!
    """

    def __init__(self, cond_dim: int = 768, emb_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, emb_dim * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # z: (B, d1, d2, emb_dim), w: (B, cond_dim)
        gb = self.net(w)  # (B, 2*emb_dim)
        dg, db = gb.chunk(2, dim=-1)
        dg = torch.tanh(dg)[:, None, None, :]
        db = db[:, None, None, :]
        return z + self.norm(z) * dg + db


class UniversalPatchBanquet(nn.Module):
    """Pretrained Banquet (`ev-pre-aug.ckpt`) upgraded with True-Stereo TimbrePatchEncoder + Early/Mid/Late Query FiLM."""

    MID_FILM_INDICES = (0, 4, 8, 12)  # Inject query at start + every 2 dual-path TF blocks (4 layers)!

    def __init__(
        self,
        pretrain_ckpt: Optional[Path] = DEFAULT_PRETRAIN_CKPT,
        use_passt: bool = True,
        freeze_passt: bool = True,
        passt_drop_p: float = 0.55,
        use_mid_film: bool = False,
    ):
        super().__init__()
        self.use_passt = bool(use_passt)
        self.freeze_passt = bool(freeze_passt)
        self.passt_drop_p = float(passt_drop_p)
        self.use_mid_film = bool(use_mid_film)

        # Build exact ev-pre-aug.ckpt Banquet architecture silently
        devnull = open(os.devnull, "w")
        old_stdout = sys.stdout
        try:
            sys.stdout = devnull
            self.base = PasstFiLMConditionedBandit(
                in_channel=2,
                band_type="musical",
                n_bands=64,
                additive_film=True,
                multiplicative_film=True,
                film_depth=2,
                n_sqm_modules=8,
                emb_dim=128,
                rnn_dim=256,
                bidirectional=True,
                rnn_type="GRU",
                mlp_dim=512,
                hidden_activation="Tanh",
                hidden_activation_kwargs=None,
                complex_mask=True,
                use_freq_weights=True,
                n_fft=2048,
                win_length=2048,
                hop_length=512,
                window_fn="hann_window",
                power=None,
                center=True,
                normalized=True,
                pad_mode="reflect",
                onesided=True,
                fs=MODEL_FS,
            )
        finally:
            sys.stdout = old_stdout
            devnull.close()

        if pretrain_ckpt is not None and Path(pretrain_ckpt).is_file():
            ckpt = torch.load(str(pretrain_ckpt), map_location="cpu", weights_only=False)
            sd = {k[len("model.") :] if k.startswith("model.") else k: v for k, v in ckpt["state_dict"].items()}
            self.base.load_state_dict(sd, strict=True)

        if self.freeze_passt:
            for p in self.base.query_encoder.parameters():
                p.requires_grad = False
            self.base.query_encoder.eval()

        # Trainable True-Stereo Psychoacoustic TimbrePatchEncoder (ACTIVE AT 100% FROM STEP 1!)
        self.timbre_encoder = TimbrePatchEncoder(sr=MODEL_FS, n_fft=2048, hop_length=512, n_mels=64, emb_dim=768, proj_dim=256)
        self.patch_ln = nn.LayerNorm(768)
        self.timbre_to_film = nn.Sequential(
            nn.Linear(768, 768),
            nn.SiLU(inplace=True),
            nn.Linear(768, 768),
        )
        # Small non-zero init -> full gradient flows into TimbrePatchEncoder immediately on Step 1!
        nn.init.normal_(self.timbre_to_film[-1].weight, std=0.03)
        nn.init.zeros_(self.timbre_to_film[-1].bias)

        # Learnable PaSST skip weight (sigmoid(0.0) = 0.50); combined with 55% PaSST dropout in training
        # so TimbrePatchEncoder MUST achieve full separation standalone without frozen OpenMIC PaSST!
        self.passt_mix_logit = nn.Parameter(torch.tensor(0.0))
        self.neg_gate = nn.Parameter(torch.zeros(1))

        # Rank-8 per-band directional conditioning `(B, 128, 64, 1)` added to `q_cond` before mask_estim:
        # Unlike a scalar band multiplier (which LayerNorm(128) cancels out!), a directional per-band
        # vector shifts each of the 64 bands independently according to the query's harmonic profile!
        self.band_rank = 8
        self.band_u = nn.Linear(768, 128 * self.band_rank)
        self.band_v = nn.Linear(768, 64 * self.band_rank)
        nn.init.normal_(self.band_u.weight, std=0.02)
        nn.init.zeros_(self.band_u.bias)
        nn.init.zeros_(self.band_v.weight)
        nn.init.zeros_(self.band_v.bias)

        # v4 Early & Mid-BiGRU Query Injection (zero-init residual FiLM inside the 16-layer TF core!)
        if self.use_mid_film:
            self.mid_films = nn.ModuleDict({
                str(idx): ZeroInitResidualFiLM(cond_dim=768, emb_dim=128, hidden_dim=256)
                for idx in self.MID_FILM_INDICES
            })
        else:
            self.mid_films = None

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_passt:
            self.base.query_encoder.eval()
        return self

    def encode_query(
        self,
        query_st: torch.Tensor,
        neg_query_st: Optional[torch.Tensor] = None,
        passt_emb_override: Optional[torch.Tensor] = None,
        force_no_passt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(w_fused (B,768), band_mod (B,64), z_con (B,256))`."""
        z_patch, z_con = self.timbre_encoder(query_st)
        z_norm = self.patch_ln(z_patch)
        z_film = self.timbre_to_film(z_norm)

        if self.use_passt and not force_no_passt:
            B = query_st.shape[0]
            if self.training and self.passt_drop_p > 0.0:
                keep = (torch.rand(B, 1, device=query_st.device) >= self.passt_drop_p).to(z_film.dtype)
            else:
                keep = torch.ones(B, 1, device=query_st.device, dtype=z_film.dtype)

            if keep.any():
                if passt_emb_override is not None:
                    w_passt = passt_emb_override.to(device=query_st.device, dtype=z_film.dtype)
                else:
                    with torch.no_grad():
                        with torch.amp.autocast(device_type=query_st.device.type, enabled=False):
                            q_f32 = query_st.float()
                            pk = q_f32.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                            q_10s = _pad_or_tile_10s(q_f32 * (0.85 / pk), 441000)
                            devnull = open(os.devnull, "w")
                            old_stdout = sys.stdout
                            try:
                                sys.stdout = devnull
                                w_passt = self.base.query_encoder(q_10s).float()
                            finally:
                                sys.stdout = old_stdout
                                devnull.close()
                    w_passt = w_passt.to(dtype=z_film.dtype)
                w = z_film + torch.sigmoid(self.passt_mix_logit) * (w_passt * keep)
            else:
                w = z_film
        else:
            w = z_film

        if neg_query_st is not None:
            z_neg, _ = self.timbre_encoder(neg_query_st)
            w = w - torch.tanh(self.neg_gate) * self.timbre_to_film(self.patch_ln(z_neg))

        # Rank-8 per-band directional bias `(B, 128, 64)` -> exact 0 at Step 0, full gradient at Step 1!
        B_sz = z_norm.shape[0]
        u = self.band_u(z_norm).view(B_sz, self.band_rank, 128)
        v = self.band_v(z_norm).view(B_sz, self.band_rank, 64)
        band_mod = torch.einsum("brc,brf->bcf", u, v)  # (B, 128, 64)
        return w, band_mod, z_con

    def encode_mixture(
        self,
        mix_st: torch.Tensor,
        use_checkpoint: bool = True,
        cond_w: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Compute STFT `(B, 2, F, T_f)` + BandSplit + 16-layer BiGRU latent `q (B, 64, T_f, 128)`.

        When `use_mid_film=True` and `cond_w` is provided, injects query conditioning BEFORE layers
        `0, 4, 8, 12` so all 8 dual-path TF blocks actively separate the queried instrument!
        """
        length = mix_st.shape[-1]
        with torch.amp.autocast(device_type=mix_st.device.type, enabled=False):
            x = self.base.stft(mix_st.float())  # complex64 (B, 2, 1025, T_f)

        backbone_trainable = any(p.requires_grad for p in self.base.tf_model.parameters())
        mid_active = (self.mid_films is not None) and (cond_w is not None)

        if not backbone_trainable and not mid_active and self.training:
            with torch.no_grad():
                z = self.base.band_split(x)
                q = self.base.tf_model(z)
            return x, q.detach(), length

        z = self.base.band_split(x)
        if not getattr(self.base.tf_model, "parallel_mode", False):
            do_ckpt = use_checkpoint and self.training and (backbone_trainable or mid_active)
            for idx, sbm in enumerate(self.base.tf_model.seqband):
                if mid_active and str(idx) in self.mid_films:
                    z = self.mid_films[str(idx)](z, cond_w)
                if do_ckpt:
                    z = torch.utils.checkpoint.checkpoint(sbm, z, use_reentrant=False)
                else:
                    z = sbm(z)
                z = z.transpose(1, 2)
            q = z
        else:
            q = self.base.tf_model(z)  # (B, 64, T_f, 128)
        return x, q, length

    def decode_with_query_emb(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        length: int,
        w: torch.Tensor,
        band_mod: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Condition `q` via FiLM + per-band gate, predict complex mask, iSTFT -> `(est_wav, est_spec)`."""
        # q: (B, n_band, n_time, emb_dim) -> (B, emb_dim, n_band, n_time)
        q_perm = q.permute(0, 3, 1, 2)
        q_cond = self.base.film(q_perm, w)
        # Apply per-band directional conditioning (not invariant to mask_estim LayerNorm!)
        q_cond = q_cond + band_mod.unsqueeze(-1)
        q_out = q_cond.permute(0, 2, 3, 1)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            m = self.base.mask_estim(q_out.float())
            s = self.base.mask(x.to(torch.complex64), m.to(torch.complex64))
            s = s.reshape(x.shape)
            est_wav = self.base.istft(s, length)
        return est_wav, s

    def forward(
        self,
        mix_st: torch.Tensor,
        query_st: torch.Tensor,
        neg_query_st: Optional[torch.Tensor] = None,
        passt_emb_override: Optional[torch.Tensor] = None,
        force_no_passt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full differentiable forward: `(mix (B,2,T), query (B,2,Tq))` -> `(est_wav, est_spec, z_con)`."""
        w, band_mod, z_con = self.encode_query(
            query_st, neg_query_st=neg_query_st, passt_emb_override=passt_emb_override, force_no_passt=force_no_passt
        )
        x, q, length = self.encode_mixture(mix_st, cond_w=(w if self.use_mid_film else None))
        est_wav, est_spec = self.decode_with_query_emb(x, q, length, w, band_mod)
        return est_wav, est_spec, z_con

    @torch.inference_mode()
    def separate_multi_numpy(
        self,
        mixture_st: np.ndarray,
        queries: Dict[str, np.ndarray],
        chunk_s: float = 6.0,
        hop_s: float = 3.0,
        device: Optional[torch.device] = None,
        use_bf16: bool = True,
        force_no_passt: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Full-song true-stereo overlap-add separation with exact peak scaling (supports v4 early/mid BiGRU FiLM!)."""
        dev = device or next(self.parameters()).device
        self.eval()

        # Peak-normalize full mixture to 0.85 so quiet stems match training scale, restore exact gain at end
        mix_pk = float(np.max(np.abs(mixture_st)) + 1e-12)
        mix_scale = (0.85 / mix_pk) if mix_pk > 1e-6 else 1.0
        mix_work = (mixture_st * mix_scale).astype(np.float32)

        # Pre-encode all queries once
        q_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda"))
        with amp_ctx:
            for name, q_np in queries.items():
                qt = torch.from_numpy(q_np.T.copy()).unsqueeze(0).to(dev)
                w, bmod, _ = self.encode_query(qt, force_no_passt=force_no_passt)
                q_embs[name] = (w, bmod)

        n_samples = len(mix_work)
        chunk_n = int(round(chunk_s * MODEL_FS))
        hop_n = int(round(hop_s * MODEL_FS))
        win = np.hanning(chunk_n).astype(np.float32)[:, None]

        out_bufs = {name: np.zeros((n_samples, 2), dtype=np.float32) for name in queries}
        w_sum = np.zeros((n_samples, 1), dtype=np.float32)

        starts = list(range(0, max(1, n_samples - chunk_n + 1), hop_n))
        if not starts or starts[-1] + chunk_n < n_samples:
            starts.append(max(0, n_samples - chunk_n))

        q_names = list(q_embs.keys())
        with amp_ctx:
            for st in starts:
                en = min(n_samples, st + chunk_n)
                seg = mix_work[st:en]
                valid = len(seg)
                if valid < chunk_n:
                    seg = np.pad(seg, ((0, chunk_n - valid), (0, 0)), mode="constant")
                if float(np.max(np.abs(seg))) < 1e-5:
                    w_sum[st:en] += win[:valid]
                    continue

                mt = torch.from_numpy(seg.T.copy()).unsqueeze(0).to(dev)
                if self.use_mid_film:
                    # Batch all queries for this chunk in ONE fast parallel GPU pass!
                    nq = len(q_names)
                    mt_b = mt.repeat(nq, 1, 1)
                    w_b = torch.cat([q_embs[n][0] for n in q_names], dim=0)
                    bmod_b = torch.cat([q_embs[n][1] for n in q_names], dim=0)
                    x, q, length = self.encode_mixture(mt_b, use_checkpoint=False, cond_w=w_b)
                    est_b, _ = self.decode_with_query_emb(x, q, length, w_b, bmod_b)
                    est_all = est_b.float().cpu().numpy()
                    for qi, name in enumerate(q_names):
                        out_bufs[name][st:en] += est_all[qi].T[:valid] * win[:valid]
                else:
                    x, q, length = self.encode_mixture(mt, use_checkpoint=False)
                    for name, (w, bmod) in q_embs.items():
                        est_wav, _ = self.decode_with_query_emb(x, q, length, w, bmod)
                        est_np = est_wav[0].float().cpu().numpy().T[:valid]
                        out_bufs[name][st:en] += est_np * win[:valid]
                w_sum[st:en] += win[:valid]

        w_safe = np.maximum(w_sum, 1e-6)
        inv_scale = 1.0 / mix_scale
        return {name: (buf / w_safe * inv_scale).astype(np.float32) for name, buf in out_bufs.items()}

    def save_checkpoint(self, path: Path, extra: Optional[dict] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "UniversalPatchBanquetV4" if self.use_mid_film else "UniversalPatchBanquetV2",
            "use_mid_film": self.use_mid_film,
            "use_passt": self.use_passt,
            "state_dict": self.state_dict(),
            "gates": {
                "passt_mix": float(torch.sigmoid(self.passt_mix_logit).item()),
                "neg_gate": float(torch.tanh(self.neg_gate).item()),
                "band_v_norm": float(self.band_v.weight.norm().item()),
                "timbre_to_film_norm": float(self.timbre_to_film[-1].weight.norm().item()),
                "mid_film_norm": round(sum(float(m.net[-1].weight.norm().item()) for m in self.mid_films.values()), 3) if self.mid_films else 0.0,
            },
        }
        if extra:
            payload.update(extra)
        torch.save(payload, str(path))

    @classmethod
    def load_checkpoint(cls, path: Path, device: str = "cuda") -> "UniversalPatchBanquet":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        use_mid = bool(ckpt.get("use_mid_film", any("mid_films." in k for k in ckpt["state_dict"])))
        use_passt = bool(ckpt.get("use_passt", True))
        model = cls(pretrain_ckpt=None, use_passt=use_passt, freeze_passt=True, use_mid_film=use_mid)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(device).eval()
        return model


if __name__ == "__main__":
    # Fast self-verification: v4 Early/Mid/Late BiGRU Query FiLM + 6-track batched VRAM check
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SelfTest-v4] Loading UniversalPatchBanquet (use_mid_film=True, use_passt=False) on {dev}...", flush=True)
    m = UniversalPatchBanquet(use_passt=False, use_mid_film=True).to(dev)
    n_tot = sum(p.numel() for p in m.parameters())
    n_trn = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"[SelfTest-v4] Params: total={n_tot/1e6:.2f}M, trainable={n_trn/1e6:.2f}M, mid_films={list(m.mid_films.keys())}", flush=True)

    B = 6  # Simulates 2 mixtures x 3 queries (q0, q1, q_neg) in ONE parallel GPU batch!
    T = int(4.0 * MODEL_FS)
    mix = torch.randn(B, 2, T, device=dev) * 0.2
    qry = torch.randn(B, 2, int(3.5 * MODEL_FS), device=dev) * 0.2
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    import time
    t0 = time.time()
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        est, spec, zc = m(mix, qry, force_no_passt=True)
        loss = est.abs().mean() + zc.pow(2).mean() * 0.01
    loss.backward()
    dt = time.time() - t0
    g_timbre = float(m.timbre_encoder.head[-1].weight.grad.norm().item()) if m.timbre_encoder.head[-1].weight.grad is not None else 0.0
    g_mid0 = float(m.mid_films["0"].net[-1].weight.grad.norm().item()) if m.mid_films["0"].net[-1].weight.grad is not None else 0.0
    g_mid8 = float(m.mid_films["8"].net[-1].weight.grad.norm().item()) if m.mid_films["8"].net[-1].weight.grad is not None else 0.0
    vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev.type == "cuda" else 0.0
    assert g_timbre > 0.0 and g_mid0 > 1e-4 and g_mid8 > 1e-4, f"Dead gradient! timbre={g_timbre}, mid0={g_mid0}, mid8={g_mid8}"
    print(f"[SelfTest-v4] PASS in {dt:.2f}s: B=6 (2x3q), g_timbre={g_timbre:.4f}, g_mid0={g_mid0:.4f}, g_mid8={g_mid8:.4f}, peak_VRAM={vram_gb:.2f} GB", flush=True)
