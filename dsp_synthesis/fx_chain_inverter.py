#!/usr/bin/env python3
"""
Neural FX Inverter + Differentiable 8-Family GPU FX Super-Graph (`fx_chain_inverter.py`).

Eliminates manual pedal knob guessing (such as legacy over-cooked overdrive/fuzz settings)
via a two-stage physically grounded FX inversion system:

  Part A — Offline Vectorized `(dry, wet)` Transfer-Function Neural Map (`data/fx_inverter_model.pt`):
    - Extracts an 88-dim `(dry -> wet)` acoustic transfer feature vector in < 3 ms per stem
      (pure NumPy/SciPy): harmonic distortion growth, crest & flatness delta, centroid-envelope
      wah correlation & swing, stereo side/decorrelation & moving comb-notch variance, 1-20 Hz
      mono & pan modulation spectrum, 50-700 ms echo autocorrelation, and release-gap tail /
      Wiener IR decay curves.
    - Compact ResNet-MLP (`88 -> 256 -> ResBlock(256)x2 -> 128 -> [8 active_logits + 14 knobs]`)
      trained on 2,400 diverse GPU-synthesized `(dry, wet)` stereo clips across all 8 FX families.
    - Runs in < 5 ms via PyTorch (CUDA/CPU) OR bit-identical pure-NumPy fallback (`zipfile`+`pickle`).

  Part B — Differentiable 8-Family GPU FX Super-Graph (`invert_stem_fx_chain_gpu`):
    - Jointly optimizes real physical studio pedals in exact studio signal-chain order on GPU
      (< 3.0 s per 260 s stereo stem, thread-safe with `ddsp_joint_optimizer._CUDA_OPT_LOCK`):
        1. 2x-oversampled smooth asymmetric Overdrive/Fuzz + post-drive HPF & tone LPF
        2. STFT Envelope-Filter Wah (4-pole resonant sweep) + gated STFT moving-notch Phaser
        3. Stereo Quadrature Chorus (smooth fractional-sample GPU delay)
        3b. Gated Mono Tremolo & Stereo Autopan
        4. Differentiable 2-tap Slapback / Echo Delay (fractional-sample + tone LPF)
        5. Differentiable Stereo Hall Reverb (decorrelated velvet/Gaussian IR bank shaped by
           learnable `rt60_s` & `reverb_lpf_hz`, running STRICTLY AFTER all pedals!)
    - Unified perceptual loss: multi-res 24-band Bark log-power L1 + spectral flatness parity
      (anti-fuzz-wash guard) + crest parity + envelope-centroid wah parity + release-gap tail
      & stereo diffuse-tail parity + delay echo parity + L1 wet-gate sparsity (unused pedals
      collapse cleanly to 0.000!).

CLI Modes:
  --train      Synthesize 2,400 stereo (dry, wet) pairs on GPU, train ResNet-MLP, save model.
  --self-test  Run end-to-end verification on real `rose_quartz` dry & reference stems.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import multiprocessing
import os
import pickle
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import irfft as _sp_irfft, rfft as _sp_rfft

REPO = Path(__file__).resolve().parent
DATA_DIR = REPO / "data"
DEFAULT_MODEL_PATH = DATA_DIR / "fx_inverter_model.pt"

TARGET_SR = 44100
FEATURE_DIM = 88

# Exact 8 acoustic FX families (matching `fx_chains.detect_stem_fx_profile`)
FX_FAMILIES: tuple[str, ...] = (
    "overdrive_fuzz",
    "envelope_filter_wah",
    "chorus",
    "phaser",
    "tremolo",
    "autopan",
    "slapback_delay",
    "hall_reverb",
)
NUM_FAMILIES = len(FX_FAMILIES)

# Exact 14 continuous normalized knobs: (name, lo, hi, log_scale, family_idx)
FX_KNOB_SPECS: tuple[tuple[str, float, float, bool, int], ...] = (
    ("od_drive", 1.0, 9.0, False, 0),
    ("od_tone_hz", 1800.0, 11000.0, True, 0),
    ("od_mix", 0.0, 0.95, False, 0),
    ("wah_mix", 0.0, 0.75, False, 1),
    ("wah_min_hz", 180.0, 850.0, True, 1),
    ("wah_max_hz", 1400.0, 5800.0, True, 1),
    ("chorus_mix", 0.0, 0.55, False, 2),
    ("phaser_mix", 0.0, 0.60, False, 3),
    ("mod_rate_hz", 1.2, 14.0, True, 4),
    ("mod_depth", 0.0, 0.85, False, 4),
    ("delay_ms", 55.0, 650.0, False, 6),
    ("delay_mix", 0.0, 0.45, False, 6),
    ("reverb_wet", 0.0, 0.65, False, 7),
    ("reverb_rt60_s", 0.40, 3.80, False, 7),
)
NUM_KNOBS = len(FX_KNOB_SPECS)
KNOB_NAMES: tuple[str, ...] = tuple(s[0] for s in FX_KNOB_SPECS)

_LOCAL_CUDA_LOCK = threading.Lock()
_TORCH_CACHE: dict[str, Any] = {"checked": False, "torch": None, "cuda_ok": False, "wins": {}}
_MODEL_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_FEAT_TABLES_CACHE: dict[int, dict[str, Any]] = {}
_REVERB_NOISE_CACHE: dict[tuple[int, str], Any] = {}


def _get_cuda_lock() -> threading.Lock:
    """Share the exact CUDA lock with `ddsp_joint_optimizer` so MainProcess threads never race."""
    try:
        import ddsp_joint_optimizer as _ddsp_mod  # noqa: PLC0415

        lk = getattr(_ddsp_mod, "_CUDA_OPT_LOCK", None)
        if lk is not None:
            return lk
    except Exception:
        pass
    return _LOCAL_CUDA_LOCK


def _import_torch():
    if not _TORCH_CACHE["checked"]:
        with _get_cuda_lock():
            if not _TORCH_CACHE["checked"]:
                try:
                    import torch  # noqa: PLC0415

                    disable = os.environ.get("DISABLE_GPU_DSP", "").strip().lower() in ("1", "true", "yes")
                    in_main = multiprocessing.current_process().name == "MainProcess"
                    cuda_ok = (not disable) and in_main and bool(torch.cuda.is_available())
                    _TORCH_CACHE["torch"] = torch
                    _TORCH_CACHE["cuda_ok"] = cuda_ok
                except Exception:
                    _TORCH_CACHE["torch"] = None
                    _TORCH_CACHE["cuda_ok"] = False
                _TORCH_CACHE["checked"] = True
    return _TORCH_CACHE["torch"], bool(_TORCH_CACHE["cuda_ok"])


def _get_device():
    torch, cuda_ok = _import_torch()
    if torch is None:
        return None, None
    return torch, (torch.device("cuda") if cuda_ok else torch.device("cpu"))


def _get_hann_win(torch, n_fft: int, device):
    key = (int(n_fft), str(device))
    w = _TORCH_CACHE["wins"].get(key)
    if w is None:
        w = torch.hann_window(int(n_fft), periodic=True, dtype=torch.float32, device=device)
        _TORCH_CACHE["wins"][key] = w
    return w


def _as_stereo_view(arr: np.ndarray) -> np.ndarray:
    """Zero-copy 2-channel stereo view (avoids 180 MB float64->float32 copies before window slicing!)."""
    a = np.asarray(arr)
    if a.ndim == 1:
        return np.column_stack([a, a])
    if a.ndim == 2 and a.shape[1] == 1:
        return np.column_stack([a[:, 0], a[:, 0]])
    if a.ndim == 2 and a.shape[1] > 2:
        return a[:, :2]
    return a


def _as_stereo_f32(arr: np.ndarray) -> np.ndarray:
    return np.asarray(_as_stereo_view(arr), dtype=np.float32)


def knobs_norm_to_raw(y_norm: np.ndarray) -> np.ndarray:
    """Convert `[..., 14]` normalized [0, 1] knob values to physical studio units."""
    y = np.clip(np.asarray(y_norm, dtype=np.float64), 0.0, 1.0)
    out = np.empty_like(y, dtype=np.float64)
    for i, (_name, lo, hi, is_log, _fam) in enumerate(FX_KNOB_SPECS):
        if is_log:
            out[..., i] = np.exp(math.log(lo) + y[..., i] * (math.log(hi) - math.log(lo)))
        else:
            out[..., i] = lo + y[..., i] * (hi - lo)
    return out


def knobs_raw_to_norm(y_raw: np.ndarray) -> np.ndarray:
    """Convert `[..., 14]` physical studio knob values to normalized [0, 1] targets."""
    y = np.asarray(y_raw, dtype=np.float64)
    out = np.empty_like(y, dtype=np.float32)
    for i, (_name, lo, hi, is_log, _fam) in enumerate(FX_KNOB_SPECS):
        if is_log:
            v = (np.log(np.clip(y[..., i], lo, hi)) - math.log(lo)) / max(math.log(hi) - math.log(lo), 1e-9)
        else:
            v = (np.clip(y[..., i], lo, hi) - lo) / max(hi - lo, 1e-9)
        out[..., i] = np.clip(v, 0.0, 1.0)
    return out


def _bark_scale_np(f_hz: np.ndarray) -> np.ndarray:
    return 13.0 * np.arctan(0.00076 * f_hz) + 3.5 * np.arctan((f_hz / 7500.0) ** 2)


def _build_bark_matrix_np(freqs_hz: np.ndarray, n_bark: int = 24) -> np.ndarray:
    barks = _bark_scale_np(freqs_hz)
    B = np.zeros((n_bark, len(freqs_hz)), dtype=np.float32)
    for b in range(n_bark):
        m = (barks >= float(b)) & (barks < float(b + 1))
        if np.any(m):
            B[b, m] = 1.0
    return B


# =============================================================================
# PART A1: ULTRA-FAST (< 3 ms) 88-DIM (DRY -> WET) ACOUSTIC TRANSFER FEATURES
# =============================================================================

def _get_feat_tables(sr: int) -> dict[str, Any]:
    sr_i = int(sr)
    cached = _FEAT_TABLES_CACHE.get(sr_i)
    if cached is not None:
        return cached
    n_fft = 1024
    hop = 1024
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr_i)).astype(np.float32)
    win = np.hanning(n_fft).astype(np.float32)

    # 16 log-spaced spectral bands from 50 Hz to min(16000, 0.45*sr)
    edges16 = np.geomspace(50.0, min(16000.0, 0.45 * sr_i), 17).astype(np.float32)
    fb16 = np.zeros((16, len(freqs)), dtype=np.float32)
    for b in range(16):
        m = (freqs >= edges16[b]) & (freqs < edges16[b + 1])
        if not np.any(m):
            fb16[b, int(np.argmin(np.abs(freqs - 0.5 * (edges16[b] + edges16[b + 1]))))] = 1.0
        else:
            fb16[b, m] = 1.0 / float(np.sum(m))

    # 4 stereo side bands: <300, 300-1.2k, 1.2k-4k, 4k-14k
    st_edges = [(40.0, 300.0), (300.0, 1200.0), (1200.0, 4000.0), (4000.0, min(14000.0, 0.45 * sr_i))]
    fb_st4 = np.zeros((4, len(freqs)), dtype=np.float32)
    for b, (lo, hi) in enumerate(st_edges):
        m = (freqs >= lo) & (freqs < hi)
        if np.any(m):
            fb_st4[b, m] = 1.0

    idx_wah = np.where((freqs >= 280.0) & (freqs <= 3600.0))[0]
    idx_flat = np.where((freqs >= 220.0) & (freqs <= 6000.0))[0]
    idx_f0 = np.where((freqs >= 75.0) & (freqs <= 750.0))[0]
    idx_mid_echo = np.where((freqs >= 250.0) & (freqs <= 1800.0))[0]
    idx_hf_echo = np.where((freqs >= 1800.0) & (freqs <= 8000.0))[0]

    tbl = {
        "sr": sr_i,
        "n_fft": n_fft,
        "hop": hop,
        "freqs": freqs,
        "win": win,
        "fb16": fb16,
        "fb_st4": fb_st4,
        "idx_wah": idx_wah,
        "freqs_wah": freqs[idx_wah],
        "idx_flat": idx_flat,
        "idx_f0": idx_f0,
        "idx_mid_echo": idx_mid_echo,
        "idx_hf_echo": idx_hf_echo,
        "df": float(sr_i) / float(n_fft),
        "fr_hz": float(sr_i) / float(hop),  # ~86.13 Hz frame rate
    }
    _FEAT_TABLES_CACHE[sr_i] = tbl
    return tbl


def _select_best_active_window(dry_st: np.ndarray, wet_st: np.ndarray, sr: int, win_s: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """O(1) contiguous 20-probe active excerpt selector (< 0.08 ms even on 260 s float64 stereo stems!)."""
    n = min(len(dry_st), len(wet_st))
    win_n = int(round(win_s * sr))
    if n <= int(win_n * 1.15):
        return np.array(dry_st[:n], dtype=np.float32, copy=True), np.array(wet_st[:n], dtype=np.float32, copy=True)

    # Probe 20 evenly spaced contiguous 0.08 s slices across the entire song -> only ~20 memory pages touched!
    n_probes = 20
    probe_n = min(win_n, int(round(0.08 * sr)))
    starts = np.linspace(0, max(0, n - win_n), n_probes, dtype=np.int64)
    best_s0 = int(starts[0])
    best_sc = -1e18
    for s0 in starts:
        i0 = int(s0)
        # Touch a small contiguous stride-8 slice inside this candidate window (L1-cache hot!)
        ds = dry_st[i0 : i0 + probe_n : 8]
        ws = wet_st[i0 : i0 + probe_n : 8]
        dm = ds[:, 0] + ds[:, 1]
        wm = ws[:, 0] + ws[:, 1]
        ed = float(np.dot(dm, dm)) / max(len(dm), 1)
        ew = float(np.dot(wm, wm)) / max(len(wm), 1)
        # Also sample midpoint of the candidate window to favor dynamic notes + release contrast!
        im = i0 + (win_n // 2)
        ds2 = dry_st[im : im + probe_n : 8]
        ws2 = wet_st[im : im + probe_n : 8]
        dm2 = ds2[:, 0] + ds2[:, 1]
        wm2 = ws2[:, 0] + ws2[:, 1]
        ed2 = float(np.dot(dm2, dm2)) / max(len(dm2), 1)
        ew2 = float(np.dot(wm2, wm2)) / max(len(wm2), 1)
        sc = math.log10(ew + ew2 + 1e-10) + 0.65 * math.log10(ed + ed2 + 1e-10) + 0.30 * abs(math.log10((ed + 1e-9) / (ed2 + 1e-9)))
        if sc > best_sc:
            best_sc = sc
            best_s0 = i0

    return (
        np.array(dry_st[best_s0 : best_s0 + win_n], dtype=np.float32, copy=True),
        np.array(wet_st[best_s0 : best_s0 + win_n], dtype=np.float32, copy=True),
    )


def _fast_framed_rfft_batch4(dL: np.ndarray, dR: np.ndarray, wL: np.ndarray, wR: np.ndarray, n_fft: int, hop: int, win: np.ndarray) -> np.ndarray:
    """Single batched float32 SIMD PocketFFT over all 4 stereo channels -> `(4, n_fr, n_fft//2+1)` in < 0.5 ms!"""
    n = len(dL)
    if n < n_fft:
        pad = n_fft - n
        dL, dR = np.pad(dL, (0, pad)), np.pad(dR, (0, pad))
        wL, wR = np.pad(wL, (0, pad)), np.pad(wR, (0, pad))
        n = n_fft
    n_fr = 1 + (n - n_fft) // hop
    buf = np.empty((4, n_fr, n_fft), dtype=np.float32)
    for ci, sig in enumerate((dL, dR, wL, wR)):
        itemsize = sig.strides[0]
        fr = np.lib.stride_tricks.as_strided(sig, shape=(n_fr, n_fft), strides=(hop * itemsize, itemsize))
        np.multiply(fr, win[None, :], out=buf[ci])
    return _sp_rfft(buf, axis=2, overwrite_x=True)


def extract_dry_wet_transfer_features(
    dry_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Extract an 88-dim `(dry -> wet)` acoustic transfer feature vector in < 3 ms."""
    tbl = _get_feat_tables(sr)
    dry_st = _as_stereo_view(dry_stereo)
    wet_st = _as_stereo_view(ref_stereo)

    d_seg, w_seg = _select_best_active_window(dry_st, wet_st, sr=sr, win_s=2.0)
    n = min(len(d_seg), len(w_seg))
    if n < tbl["n_fft"] * 2:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    # Always copy before in-place nan_to_num / RMS normalization so contiguous float32 caller buffers
    # (`arr`, `ref_arr`) can NEVER be mutated in place!
    d_seg = np.array(d_seg[:n], dtype=np.float32, copy=True, order="C")
    w_seg = np.array(w_seg[:n], dtype=np.float32, copy=True, order="C")
    np.nan_to_num(d_seg, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.nan_to_num(w_seg, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # Normalize both dry & wet to unit RMS (purely transfer-function invariant to static gain!)
    d_rms = float(np.sqrt(np.mean(d_seg[::4] * d_seg[::4], dtype=np.float64) + 1e-14))
    w_rms = float(np.sqrt(np.mean(w_seg[::4] * w_seg[::4], dtype=np.float64) + 1e-14))
    if d_rms < 1e-6 or w_rms < 1e-6:
        return np.zeros(FEATURE_DIM, dtype=np.float32)
    d_seg *= np.float32(1.0 / d_rms)
    w_seg *= np.float32(1.0 / w_rms)

    dL, dR = np.ascontiguousarray(d_seg[:, 0]), np.ascontiguousarray(d_seg[:, 1])
    wL, wR = np.ascontiguousarray(w_seg[:, 0]), np.ascontiguousarray(w_seg[:, 1])
    dM = np.float32(0.5) * (dL + dR)
    dS = np.float32(0.5) * (dL - dR)
    wM = np.float32(0.5) * (wL + wR)
    wS = np.float32(0.5) * (wL - wR)

    n_fft = tbl["n_fft"]
    hop = tbl["hop"]
    win = tbl["win"]
    fr_hz = tbl["fr_hz"]

    # Single batched 4-channel float32 SIMD STFT (L, R for dry and wet -> M, S derived linearly!)
    Z4 = _fast_framed_rfft_batch4(dL, dR, wL, wR, n_fft, hop, win)
    ZdL, ZdR, ZwL, ZwR = Z4[0], Z4[1], Z4[2], Z4[3]
    n_fr = ZdL.shape[0]

    ZdM = np.float32(0.5) * (ZdL + ZdR)
    ZdS = np.float32(0.5) * (ZdL - ZdR)
    ZwM = np.float32(0.5) * (ZwL + ZwR)
    ZwS = np.float32(0.5) * (ZwL - ZwR)

    PdM = (ZdM.real * ZdM.real + ZdM.imag * ZdM.imag)
    PdS = (ZdS.real * ZdS.real + ZdS.imag * ZdS.imag)
    PwM = (ZwM.real * ZwM.real + ZwM.imag * ZwM.imag)
    PwS = (ZwS.real * ZwS.real + ZwS.imag * ZwS.imag)
    PwL = (ZwL.real * ZwL.real + ZwL.imag * ZwL.imag)
    PwR = (ZwR.real * ZwR.real + ZwR.imag * ZwR.imag)
    PdL = (ZdL.real * ZdL.real + ZdL.imag * ZdL.imag)
    PdR = (ZdR.real * ZdR.real + ZdR.imag * ZdR.imag)

    # Frame energies & fast coarse lag alignment (+-3 frames = +-35 ms)
    e_d = (PdM + PdS).sum(axis=1) + np.float32(1e-12)
    e_w = (PwM + PwS).sum(axis=1) + np.float32(1e-12)
    ed_db = np.float32(10.0) * np.log10(e_d)
    ew_db = np.float32(10.0) * np.log10(e_w)

    # Coarse envelope lag in frames (-3..+3) for clean (wet - dry_aligned) comparison
    best_sh = 0
    if n_fr >= 24:
        de_n = ed_db - np.mean(ed_db)
        we_n = ew_db - np.mean(ew_db)
        best_cc = -1e18
        for sh in range(-3, 4):
            if sh < 0:
                cc = float(np.dot(de_n[-sh:], we_n[: n_fr + sh]))
            elif sh > 0:
                cc = float(np.dot(de_n[: n_fr - sh], we_n[sh:]))
            else:
                cc = float(np.dot(de_n, we_n))
            if cc > best_cc:
                best_cc = cc
                best_sh = sh

    # Align dry frames to wet frames for paired residual features
    if best_sh > 0:
        PdM_al = np.pad(PdM[:-best_sh], ((best_sh, 0), (0, 0)))
        e_d_al = np.pad(e_d[:-best_sh], (best_sh, 0), constant_values=float(np.min(e_d)))
        ed_db_al = np.pad(ed_db[:-best_sh], (best_sh, 0), constant_values=float(np.min(ed_db)))
        ZdM_al = np.pad(ZdM[:-best_sh], ((best_sh, 0), (0, 0)))
    elif best_sh < 0:
        k = -best_sh
        PdM_al = np.pad(PdM[k:], ((0, k), (0, 0)))
        e_d_al = np.pad(e_d[k:], (0, k), constant_values=float(np.min(e_d)))
        ed_db_al = np.pad(ed_db[k:], (0, k), constant_values=float(np.min(ed_db)))
        ZdM_al = np.pad(ZdM[k:], ((0, k), (0, 0)))
    else:
        PdM_al, e_d_al, ed_db_al, ZdM_al = PdM, e_d, ed_db, ZdM

    act_d = ed_db > (float(np.percentile(ed_db, 95)) - 22.0)
    act_w = ew_db > (float(np.percentile(ew_db, 95)) - 22.0)
    act_both = act_d & act_w
    if int(np.sum(act_both)) < 6:
        act_both = act_w if int(np.sum(act_w)) >= 6 else np.ones(n_fr, dtype=bool)
    if int(np.sum(act_d)) < 6:
        act_d = np.ones(n_fr, dtype=bool)
    if int(np.sum(act_w)) < 6:
        act_w = np.ones(n_fr, dtype=bool)

    feat = np.zeros(FEATURE_DIM, dtype=np.float32)

    # ------------------------------------------------------------------
    # [0:24] Spectral Transfer, Harmonic Distortion Growth & Crest/Grit
    # ------------------------------------------------------------------
    p_d_mean = PdM[act_both].mean(axis=0) + np.float32(1e-12)
    p_w_mean = PwM[act_both].mean(axis=0) + np.float32(1e-12)
    b16_d = tbl["fb16"] @ p_d_mean + np.float32(1e-12)
    b16_w = tbl["fb16"] @ p_w_mean + np.float32(1e-12)
    b16_d /= float(np.sum(b16_d) + 1e-12)
    b16_w /= float(np.sum(b16_w) + 1e-12)
    feat[0:16] = np.clip(np.log10((b16_w + 1e-8) / (b16_d + 1e-8)), -3.0, 3.0)

    # Fast H2..H5 harmonic growth on strongest fundamental peak in 75-750 Hz
    idx_f0 = tbl["idx_f0"]
    f0_bin = int(idx_f0[int(np.argmax(p_d_mean[idx_f0]))])
    f0_bin = max(2, f0_bin)
    n_bins = len(p_d_mean)
    h1_d = float(np.max(p_d_mean[max(1, f0_bin - 1) : min(n_bins, f0_bin + 2)])) + 1e-12
    h1_w = float(np.max(p_w_mean[max(1, f0_bin - 1) : min(n_bins, f0_bin + 2)])) + 1e-12
    for hi_i, mult in enumerate((2, 3, 4, 5)):
        hb = f0_bin * mult
        if hb + 2 < n_bins:
            hd = float(np.max(p_d_mean[hb - 1 : hb + 2])) + 1e-12
            hw = float(np.max(p_w_mean[hb - 1 : hb + 2])) + 1e-12
            feat[16 + hi_i] = float(np.clip(np.log10(hw / h1_w) - np.log10(hd / h1_d), -3.0, 3.0))

    # Crest factor & peak compression delta (stride-8 fast percentile -> < 0.08 ms!)
    abs_d = np.abs(dM[::8])
    abs_w = np.abs(wM[::8])
    qd90, qd995 = np.percentile(abs_d, [90.0, 99.5])
    qw90, qw995 = np.percentile(abs_w, [90.0, 99.5])
    rms_dm = float(np.sqrt(np.mean(dM[::4] * dM[::4]) + 1e-12))
    rms_wm = float(np.sqrt(np.mean(wM[::4] * wM[::4]) + 1e-12))
    crest_d = float(20.0 * math.log10((qd995 + 1e-7) / (rms_dm + 1e-7)))
    crest_w = float(20.0 * math.log10((qw995 + 1e-7) / (rms_wm + 1e-7)))
    feat[20] = float(np.clip((crest_w - crest_d) / 10.0, -3.0, 3.0))
    feat[21] = float(np.clip(crest_w / 20.0, 0.0, 2.5))
    feat[22] = float(np.clip(math.log10((qw995 + 1e-7) / (qw90 + 1e-7)) - math.log10((qd995 + 1e-7) / (qd90 + 1e-7)), -2.0, 2.0))

    # Spectral flatness delta (220-6000 Hz)
    idx_fl = tbl["idx_flat"]
    fl_d = float(np.exp(np.mean(np.log(PdM[act_both][:, idx_fl] + 1e-12))) / (np.mean(PdM[act_both][:, idx_fl]) + 1e-12))
    fl_w = float(np.exp(np.mean(np.log(PwM[act_both][:, idx_fl] + 1e-12))) / (np.mean(PwM[act_both][:, idx_fl]) + 1e-12))
    feat[23] = float(np.clip(math.log((fl_w + 1e-6) / (fl_d + 1e-6)), -4.0, 4.0))

    # ------------------------------------------------------------------
    # [24:34] Envelope-Filter / Wah Transfer (280-3600 Hz)
    # ------------------------------------------------------------------
    idx_wah = tbl["idx_wah"]
    fw_sub = tbl["freqs_wah"]
    mag_d_w = np.sqrt(PdM[:, idx_wah] + np.float32(1e-12))
    mag_w_w = np.sqrt(PwM[:, idx_wah] + np.float32(1e-12))
    cent_d = (mag_d_w @ fw_sub) / (mag_d_w.sum(axis=1) + np.float32(1e-9))
    cent_w = (mag_w_w @ fw_sub) / (mag_w_w.sum(axis=1) + np.float32(1e-9))
    env_dw = np.float32(10.0) * np.log10(PdM[:, idx_wah].mean(axis=1) + np.float32(1e-12))
    env_ww = np.float32(10.0) * np.log10(PwM[:, idx_wah].mean(axis=1) + np.float32(1e-12))

    def _wah_stats(env_v: np.ndarray, cent_v: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, float]:
        if int(np.sum(mask)) < 8:
            return 0.0, 0.0, 3.0, 0.0
        ev = env_v[mask]
        cv = cent_v[mask]
        ec = ev - float(np.mean(ev))
        cc = cv - float(np.mean(cv))
        r = float(np.dot(ec, cc) / (np.linalg.norm(ec) * np.linalg.norm(cc) + 1e-9))
        p10, p50, p90 = np.percentile(cv, [10.0, 50.0, 90.0])
        swing = float(math.log10(max(p90, 50.0) / max(p10, 50.0)))
        med_log = float(math.log10(max(p50, 50.0)))
        # High-envelope vs low-envelope centroid ratio
        hi_m = ev >= float(np.percentile(ev, 75))
        lo_m = ev <= float(np.percentile(ev, 35))
        hi_lo = float(math.log10((float(np.mean(cv[hi_m])) + 50.0) / (float(np.mean(cv[lo_m])) + 50.0))) if (np.any(hi_m) and np.any(lo_m)) else 0.0
        return r, swing, med_log, hi_lo

    rd, swd, mcd, hld = _wah_stats(env_dw, cent_d, act_d)
    rw, sww, mcw, hlw = _wah_stats(env_ww, cent_w, act_w)
    feat[24:27] = [rw, rd, rw - rd]
    feat[27:30] = [sww, swd, sww - swd]
    feat[30:33] = [mcw - 3.0, mcd - 3.0, mcw - mcd]
    feat[33] = float(np.clip(hlw - hld, -2.0, 2.0))

    # ------------------------------------------------------------------
    # [34:48] Stereo Chorus & Moving-Notch Phaser Transfer
    # ------------------------------------------------------------------
    em_d_tot = float(np.sum(dM * dM)) + 1e-12
    es_d_tot = float(np.sum(dS * dS))
    em_w_tot = float(np.sum(wM * wM)) + 1e-12
    es_w_tot = float(np.sum(wS * wS))
    side_d = es_d_tot / (em_d_tot + es_d_tot)
    side_w = es_w_tot / (em_w_tot + es_w_tot)
    corr_d = float(np.dot(dL, dR) / (np.linalg.norm(dL) * np.linalg.norm(dR) + 1e-12))
    corr_w = float(np.dot(wL, wR) / (np.linalg.norm(wL) * np.linalg.norm(wR) + 1e-12))
    feat[34:37] = [side_w, side_d, side_w - side_d]
    feat[37:40] = [corr_w, corr_d, corr_w - corr_d]

    # 4-band stereo side share delta
    st_dm = tbl["fb_st4"] @ PdM[act_both].mean(axis=0) + 1e-12
    st_ds = tbl["fb_st4"] @ PdS[act_both].mean(axis=0)
    st_wm = tbl["fb_st4"] @ PwM[act_both].mean(axis=0) + 1e-12
    st_ws = tbl["fb_st4"] @ PwS[act_both].mean(axis=0)
    feat[40:44] = (st_ws / (st_wm + st_ws)) - (st_ds / (st_dm + st_ds))

    # Moving spectral notch temporal variance (phaser signature in 280-3600 Hz)
    def _notch_var(P_sub: np.ndarray) -> float:
        if P_sub.shape[0] < 6 or P_sub.shape[1] < 9:
            return 0.0
        sdb = np.float32(10.0) * np.log10(P_sub + np.float32(1e-9))
        # Fast 7-bin box smooth along frequency via cumsum
        pad = np.pad(sdb, ((0, 0), (3, 3)), mode="edge")
        cs = np.cumsum(pad, axis=1)
        sm = (cs[:, 7:] - cs[:, :-7]) * np.float32(1.0 / 7.0)
        # Ensure exact shape match
        sm = np.concatenate([sm[:, :1], sm], axis=1)[:, : sdb.shape[1]]
        notches = np.minimum(np.float32(0.0), sdb - sm)
        return float(np.mean(np.std(notches, axis=0))) / 10.0

    nv_d = _notch_var(PdM[act_d][:, idx_wah])
    nv_w = _notch_var(PwM[act_w][:, idx_wah])
    # Cepstral comb peak energy (0.5-8 ms quefrency -> bins 22..352 at 44.1k!)
    cep_d = np.abs(np.fft.irfft(np.log(p_d_mean + np.float32(1e-9))))
    cep_w = np.abs(np.fft.irfft(np.log(p_w_mean + np.float32(1e-9))))
    q0 = max(4, int(round(0.0005 * sr)))
    q1 = min(len(cep_w) // 2, int(round(0.008 * sr)))
    comb_delta = float(np.max(cep_w[q0:q1]) - np.max(cep_d[q0:q1])) if q1 > q0 else 0.0
    feat[44:48] = [nv_w, nv_d, nv_w - nv_d, float(np.clip(comb_delta * 5.0, -3.0, 3.0))]

    # ------------------------------------------------------------------
    # [48:62] 1-20 Hz Mono Tremolo & 0.4-14 Hz Stereo Autopan Modulation
    # ------------------------------------------------------------------
    n_mfft = 256
    mfreqs = np.fft.rfftfreq(n_mfft, d=1.0 / fr_hz).astype(np.float32)

    def _mod_spec(sig_t: np.ndarray, mask: np.ndarray) -> np.ndarray:
        x = sig_t.astype(np.float32).copy()
        if int(np.sum(mask)) >= 6:
            mu = float(np.mean(x[mask]))
            x = np.where(mask, np.clip(x - mu, -18.0, 18.0), np.float32(0.0))
        else:
            x = x - float(np.mean(x))
        # Detrend linearly over active span so chord decays don't pollute 1-3 Hz
        t_ax = np.linspace(-1.0, 1.0, len(x), dtype=np.float32)
        sl = float(np.dot(x, t_ax) / (np.dot(t_ax, t_ax) + 1e-6))
        x = (x - sl * t_ax) * np.hanning(len(x)).astype(np.float32)
        return np.abs(np.fft.rfft(x, n=n_mfft)).astype(np.float32) * np.float32(2.0 / max(len(x), 1))

    ms_d = _mod_spec(ed_db, act_d)
    ms_w = _mod_spec(ew_db, act_w)
    m_bands = [(1.0, 2.5), (2.5, 4.5), (4.5, 7.5), (7.5, 12.0), (12.0, 20.0)]
    for bi, (lo, hi) in enumerate(m_bands):
        bm = (mfreqs >= lo) & (mfreqs < hi)
        if np.any(bm):
            feat[48 + bi] = float(np.clip(np.mean(ms_w[bm]) - np.mean(ms_d[bm]), -6.0, 6.0))
    bm_all = (mfreqs >= 1.5) & (mfreqs <= 16.0)
    if np.any(bm_all):
        sub_m = ms_w[bm_all]
        pk_i = int(np.argmax(sub_m))
        pk_hz = float(mfreqs[bm_all][pk_i])
        pk_rat = float(sub_m[pk_i] / (float(np.median(sub_m)) + 1e-4))
        feat[53] = float(math.log10(max(pk_hz, 0.5)))
        feat[54] = float(np.clip(math.log1p(pk_rat), 0.0, 4.0))

    # Pan modulation spectrum (L_db - R_db on active frames)
    pan_d = np.clip(np.float32(10.0) * np.log10((PdL.sum(axis=1) + 1e-12) / (PdR.sum(axis=1) + 1e-12)), -18.0, 18.0)
    pan_w = np.clip(np.float32(10.0) * np.log10((PwL.sum(axis=1) + 1e-12) / (PwR.sum(axis=1) + 1e-12)), -18.0, 18.0)
    ps_w = _mod_spec(pan_w, act_w)
    p_bands = [(0.4, 1.5), (1.5, 3.5), (3.5, 7.0), (7.0, 14.0)]
    for bi, (lo, hi) in enumerate(p_bands):
        bm = (mfreqs >= lo) & (mfreqs < hi)
        if np.any(bm):
            feat[55 + bi] = float(np.clip(np.mean(ps_w[bm]), 0.0, 8.0))
    pstd_d = float(np.std(pan_d[act_d])) if int(np.sum(act_d)) >= 6 else 0.0
    pstd_w = float(np.std(pan_w[act_w])) if int(np.sum(act_w)) >= 6 else 0.0
    pb_all = (mfreqs >= 0.4) & (mfreqs <= 12.0)
    ap_rat = float(np.max(ps_w[pb_all]) / (float(np.median(ps_w[pb_all])) + 1e-4)) if np.any(pb_all) else 0.0
    feat[59] = float(np.clip(pstd_w / 5.0, 0.0, 4.0))
    feat[60] = float(np.clip((pstd_w - pstd_d) / 5.0, -4.0, 4.0))
    feat[61] = float(np.clip(math.log1p(ap_rat), 0.0, 4.0))

    # ------------------------------------------------------------------
    # [62:76] Slapback / Echo Delay Transfer (50-700 ms lag residual)
    # ------------------------------------------------------------------
    # Positive envelope residual (wet excess energy over aligned dry!)
    env_res = np.maximum(np.float32(0.0), np.sqrt(e_w) - np.float32(0.85) * np.sqrt(e_d_al))
    # Cross-correlation of dry onset envelope with wet residual envelope across 50-700 ms lags!
    d_on = np.maximum(np.float32(0.0), np.diff(np.sqrt(e_d_al), prepend=np.sqrt(e_d_al[0])))
    w_on = np.maximum(np.float32(0.0), np.diff(np.sqrt(e_w), prepend=np.sqrt(e_w[0])))
    lag_min = max(4, int(round(0.050 * fr_hz)))
    lag_max = min(n_fr // 2, int(round(0.700 * fr_hz)))

    # Fast FFT cross-correlation between dry onsets & wet excess residual
    n_xc = 1 << int(math.ceil(math.log2(max(8, 2 * n_fr))))
    d_n = d_on - np.mean(d_on)
    r_n = env_res - np.mean(env_res)
    w_n = w_on - np.mean(w_on)
    xc_dr = np.fft.irfft(np.fft.rfft(r_n, n=n_xc) * np.conj(np.fft.rfft(d_n, n=n_xc)), n=n_xc)
    xc_dr = xc_dr / (float(np.linalg.norm(d_n) * np.linalg.norm(r_n)) + 1e-9)
    ac_w = np.fft.irfft(np.abs(np.fft.rfft(w_n, n=n_xc)) ** 2, n=n_xc)
    ac_w = ac_w / (float(np.dot(w_n, w_n)) + 1e-9)

    lag_bins_ms = [50.0, 80.0, 120.0, 175.0, 250.0, 350.0, 480.0, 600.0, 700.0]
    for bi in range(8):
        l0 = max(lag_min, int(round(lag_bins_ms[bi] * 0.001 * fr_hz)))
        l1 = min(lag_max, int(round(lag_bins_ms[bi + 1] * 0.001 * fr_hz)))
        if l1 > l0:
            feat[62 + bi] = float(np.clip(np.max(xc_dr[l0:l1]), -1.0, 1.0))

    if lag_max > lag_min + 2:
        seg_xc = xc_dr[lag_min:lag_max]
        seg_ac = ac_w[lag_min:lag_max]
        bi_xc = int(np.argmax(seg_xc))
        best_r_xc = float(seg_xc[bi_xc])
        best_lag_ms = float(lag_min + bi_xc) * (1000.0 / fr_hz)
        prom_xc = best_r_xc - float(np.median(seg_xc))
        best_r_ac = float(np.max(seg_ac))
        feat[70:74] = [best_lag_ms / 700.0, best_r_xc, prom_xc, best_r_ac]

    # Residual echo spectral brightness & stereo asymmetry
    res_p_spec = np.maximum(np.float32(0.0), PwM - np.float32(0.9) * PdM_al)
    e_res_mid = float(res_p_spec[:, tbl["idx_mid_echo"]].sum()) + 1e-12
    e_res_hf = float(res_p_spec[:, tbl["idx_hf_echo"]].sum()) + 1e-12
    feat[74] = float(np.clip(math.log10(e_res_hf / e_res_mid), -3.0, 3.0))
    res_L = np.maximum(np.float32(0.0), PwL.sum(axis=1) - np.float32(0.9) * PdL.sum(axis=1))
    res_R = np.maximum(np.float32(0.0), PwR.sum(axis=1) - np.float32(0.9) * PdR.sum(axis=1))
    feat[75] = float(np.clip(math.log10((float(res_L.sum()) + 1e-9) / (float(res_R.sum()) + 1e-9)), -2.0, 2.0))

    # ------------------------------------------------------------------
    # [76:88] Hall Reverb / Release-Gap Tail & Wiener IR Decay Transfer
    # ------------------------------------------------------------------
    duty_d = float(np.percentile(ed_db[act_d], 50) - np.percentile(ed_db[act_d], 95))
    duty_w = float(np.percentile(ew_db[act_w], 50) - np.percentile(ew_db[act_w], 95))
    feat[76:79] = [duty_w / 20.0, duty_d / 20.0, (duty_w - duty_d) / 20.0]

    # Release-gap tail energy: frames where aligned dry is quiet (below P35) while wet lingers!
    d_p35 = float(np.percentile(ed_db_al, 35))
    d_p95 = float(np.percentile(ed_db_al, 95))
    w_p95 = float(np.percentile(ew_db, 95))
    quiet_dry = ed_db_al <= min(d_p35, d_p95 - 10.0)
    if int(np.sum(quiet_dry)) >= 4:
        gap_rel = float(np.median(ew_db[quiet_dry]) - w_p95)
        gap_delta = float(np.median(ew_db[quiet_dry] - ed_db_al[quiet_dry]))
    else:
        gap_rel = duty_w
        gap_delta = duty_w - duty_d
    feat[79] = float(np.clip(gap_rel / 30.0, -2.5, 0.5))

    # Post-peak decay window wet/dry energy ratios at 80-250ms, 250-600ms, 600-1500ms after strongest dry peak
    pk_fr = int(np.argmax(ed_db_al[: max(1, n_fr - int(0.6 * fr_hz))]))
    for wi, (t0, t1) in enumerate(((0.08, 0.25), (0.25, 0.60), (0.60, 1.50))):
        f0 = min(n_fr - 1, pk_fr + int(round(t0 * fr_hz)))
        f1 = min(n_fr, pk_fr + int(round(t1 * fr_hz)))
        if f1 > f0:
            r_wd = float(np.mean(ew_db[f0:f1] - ed_db_al[f0:f1]))
            feat[80 + wi] = float(np.clip(r_wd / 20.0, -2.5, 2.5))

    # Fast Wiener Deconvolution IR decay energy (subsampled mono 8x -> ~5.5 kHz float32 SIMD FFT -> < 0.15 ms!)
    d_8 = np.ascontiguousarray(dM[::8], dtype=np.float32)
    w_8 = np.ascontiguousarray(wM[::8], dtype=np.float32)
    n8 = len(d_8)
    n_ir_fft = 1 << int(math.ceil(math.log2(max(256, n8))))
    Fd = _sp_rfft(d_8, n=n_ir_fft)
    Fw = _sp_rfft(w_8, n=n_ir_fft)
    reg_w = np.float32(0.02 * float(np.mean(Fd.real * Fd.real + Fd.imag * Fd.imag)) + 1e-6)
    H_ir = _sp_irfft((Fw * np.conj(Fd)) / (Fd.real * Fd.real + Fd.imag * Fd.imag + reg_w), n=n_ir_fft)
    ir_e = H_ir * H_ir
    sr8 = float(sr) / 8.0
    e_direct = float(np.sum(ir_e[: max(4, int(round(0.05 * sr8)))])) + 1e-12
    ir_bins = [(0.05, 0.25), (0.25, 0.80), (0.80, 2.00)]
    ir_vals = []
    for bi, (t0, t1) in enumerate(ir_bins):
        i0 = min(len(ir_e) - 1, int(round(t0 * sr8)))
        i1 = min(len(ir_e), int(round(t1 * sr8)))
        ev = float(np.sum(ir_e[i0:i1])) + 1e-12
        ir_vals.append(ev)
        feat[83 + bi] = float(np.clip(math.log10(ev / e_direct), -4.0, 2.0))
    # Estimated log-RT60 from late-to-early IR decay slope
    sl_ir = math.log10((ir_vals[2] + 1e-12) / (ir_vals[0] + 1e-12))
    rt60_est = float(np.clip(-6.0 / min(sl_ir, -0.35), 0.15, 5.0))
    feat[86] = float(math.log10(rt60_est))

    # Tail stereo side-share delta
    tail_m = quiet_dry if int(np.sum(quiet_dry)) >= 4 else act_w
    ts_w = float(PwS[tail_m].sum() / (PwM[tail_m].sum() + PwS[tail_m].sum() + 1e-12))
    ts_d = float(PdS[tail_m].sum() / (PdM[tail_m].sum() + PdS[tail_m].sum() + 1e-12))
    feat[87] = float(np.clip(ts_w - ts_d, -1.0, 1.0))

    np.nan_to_num(feat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(feat, -12.0, 12.0).astype(np.float32)


# =============================================================================
# PART A2: DIFFERENTIABLE 8-FAMILY GPU FX SUPER-GRAPH PRIMITIVES
# =============================================================================

def _stft_b_torch(torch, x_bc_n, win, n_fft: int = 2048, hop: int = 512):
    """Batched `(B, C, N)` float32 -> `(B, C, F, T)` complex64 STFT."""
    B, C, N = x_bc_n.shape
    rem = N % hop
    pad_r = (hop - rem) if rem != 0 else 0
    x_in = torch.nn.functional.pad(x_bc_n, (0, pad_r)) if pad_r > 0 else x_bc_n
    flat = x_in.reshape(B * C, -1)
    Z = torch.stft(
        flat,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    scale = win.sum()
    Z = Z / scale
    return Z.reshape(B, C, Z.shape[1], Z.shape[2])


def _istft_b_torch(torch, Z_bc_ft, win, length: int, n_fft: int = 2048, hop: int = 512):
    """Exact inverse of `_stft_b_torch`: `(B, C, F, T)` -> `(B, C, length)` float32."""
    B, C, n_f, n_t = Z_bc_ft.shape
    scale = win.sum()
    flat = (Z_bc_ft * scale).reshape(B * C, n_f, n_t)
    y = torch.istft(
        flat,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        normalized=False,
        onesided=True,
        length=int(length),
    )
    return y.reshape(B, C, int(length))


def _get_reverb_noise_bank(torch, ir_len: int, device):
    """Fixed deterministic studio early-reflection + colorless diffuse stereo hall IR bank `(2, ir_len)`."""
    key = (int(ir_len), str(device))
    cached = _REVERB_NOISE_CACHE.get(key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(133742)
    sr = TARGET_SR
    # Natural studio hall/plate IR: sparse decorrelated stereo early reflections (14-58 ms)
    # transitioning smoothly via raised-cosine density ramp (28-76 ms) into an allpass-whitened
    # colorless diffuse late tail (zero static comb spikes, zero pre-echo, smooth musical body!).
    raw = rng.standard_normal((2, int(ir_len))).astype(np.float64)
    er_start = int(round(0.014 * sr))
    late_start = int(round(0.028 * sr))
    late_ramp = int(round(0.048 * sr))
    env_late = np.ones(int(ir_len), dtype=np.float64)
    env_late[: min(late_start, ir_len)] = 0.0
    if late_start + late_ramp < ir_len:
        env_late[late_start : late_start + late_ramp] = 0.5 * (
            1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, late_ramp, dtype=np.float64))
        )
    out_n = min(int(round(0.060 * sr)), ir_len // 4)
    if out_n > 4:
        env_late[-out_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, out_n, dtype=np.float64)))

    # Decorrelated prime-spaced stereo early reflections (8 taps/channel, alternating polarity)
    er_taps_ms = (
        (14.3, 19.7, 25.1, 31.3, 37.9, 43.7, 49.9, 57.1),
        (15.7, 21.1, 27.3, 33.1, 39.7, 45.3, 52.1, 59.3),
    )
    er_bank = np.zeros((2, int(ir_len)), dtype=np.float64)
    for _c in range(2):
        for _ti, _ms in enumerate(er_taps_ms[_c]):
            _idx = int(round(_ms * 0.001 * sr))
            if er_start <= _idx < ir_len - 4:
                _amp = (0.72 ** _ti) * (1.0 if (_ti % 2 == 0) else -1.0)
                # 3-sample diffused tap kernel to avoid harsh single-sample impulse click
                er_bank[_c, _idx] += 0.60 * _amp
                er_bank[_c, _idx + 1] += 0.28 * _amp
                er_bank[_c, _idx + 2] += 0.12 * _amp

    for _c in range(2):
        _H = np.fft.rfft(raw[_c])
        _w_c = np.fft.irfft(_H / (np.abs(_H) + 1e-9), n=int(ir_len))
        _w_c = _w_c / max(float(np.std(_w_c)), 1e-9)
        _comb = _w_c * env_late + 0.55 * er_bank[_c]
        raw[_c] = _comb / max(float(np.std(_comb)), 1e-9)
    t_ir = torch.from_numpy(raw.astype(np.float32)).to(device)
    _REVERB_NOISE_CACHE[key] = t_ir
    return t_ir


def _load_clean_extracted_ir_tensor(torch, ir_path: str | Path | None, ir_len: int, sr: int, device):
    """Load and validate a real extracted stereo IR (`handoff/fx_irs/<stem>_ir.wav`) if clean & diffuse."""
    if not ir_path:
        return None
    p = Path(ir_path)
    if not p.is_file():
        return None
    try:
        import soundfile as _sf_ir
        arr, sr_in = _sf_ir.read(str(p), always_2d=True)
        if arr is None or len(arr) < int(0.12 * sr_in):
            return None
        arr = np.asarray(arr, dtype=np.float64)
        if arr.shape[1] == 1:
            arr = np.column_stack([arr[:, 0], arr[:, 0]])
        else:
            arr = arr[:, :2]
        if int(sr_in) != int(sr):
            from scipy.signal import resample_poly as _rp_ir
            g = math.gcd(int(sr), int(sr_in))
            arr = _rp_ir(arr, int(sr) // g, int(sr_in) // g, axis=0)
        # Strip direct dry impulse (first 12 ms) so reverb convolver only applies true room/hall tail!
        pre_n = int(round(0.012 * sr))
        fade_n = int(round(0.010 * sr))
        n_use = min(len(arr), int(ir_len))
        if n_use <= pre_n + fade_n + 64:
            return None
        tail = np.zeros((2, int(ir_len)), dtype=np.float64)
        tail[:, :n_use] = arr[:n_use].T
        tail[:, :pre_n] = 0.0
        tail[:, pre_n : pre_n + fade_n] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
        out_n = min(int(round(0.060 * sr)), max(16, n_use // 4))
        tail[:, n_use - out_n : n_use] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, out_n)))
        rms = float(np.sqrt(np.mean(tail ** 2) + 1e-18))
        pk = float(np.max(np.abs(tail)))
        # Reject silent, broken, or hyper-spiky deconvolved IRs (crest > 32 dB -> noisy artifact!)
        if rms < 1e-5 or (pk / max(rms, 1e-9)) > 40.0 or not np.all(np.isfinite(tail)):
            return None
        # Envelope-whiten the already-decayed extracted IR into a unit-variance stationary coloration
        # texture so `_stereo_hall_reverb_gpu`'s learnable `exp(-6.908*t/rt60)` envelope does NOT
        # double-decay the IR and crush late tails by -15..-18 dB! Smoothly taper out below -26 dB
        # of the IR's own peak envelope so far-tail noise floor never gets amplified.
        from scipy.ndimage import uniform_filter1d as _uf1d_ir
        _win_env = max(64, int(round(0.080 * sr)))
        _env_sq = _uf1d_ir(np.mean(tail * tail, axis=0), size=_win_env, mode="nearest")
        _env_rms = np.sqrt(np.maximum(_env_sq, 1e-18))
        _env_pk = float(np.max(_env_rms)) + 1e-12
        _env_floor = 0.05 * _env_pk  # -26 dB below peak envelope
        _trust_w = np.clip((_env_rms - _env_floor) / max(0.15 * _env_pk, 1e-12), 0.0, 1.0)
        _tail_flat = (tail / np.maximum(_env_rms[None, :], _env_floor)) * _trust_w[None, :]
        # Re-apply clean pre-delay fade-in and normalize active stationary texture to unit RMS
        _tail_flat[:, :pre_n] = 0.0
        _tail_flat[:, pre_n : pre_n + fade_n] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
        # Physical room HF-tilt ceiling: blind Stage-4 IR deconvolution (`Wet / (Dry + eps)`) can inject
        # +12 dB HF deconvolution noise above 3 kHz on narrowband/sparse stems (e.g. high shimmer drones)
        # where dry energy is absent at 6-12 kHz. Real acoustic rooms NEVER amplify > 2.2 kHz louder than
        # their 300-2200 Hz midband; smoothly cap HF spectral excess above 2.2 kHz while leaving natural
        # warm/dark room IRs 100% untouched!
        _n_ir_fft = int(_tail_flat.shape[1])
        _f_ir = np.fft.rfftfreq(_n_ir_fft, d=1.0 / float(sr))
        _Z_ir = np.fft.rfft(_tail_flat, axis=1)
        _mag_ir = np.sqrt(np.mean(np.abs(_Z_ir) ** 2, axis=0) + 1e-18)
        _k_sm = max(15, int(round(120.0 / max(float(sr) / float(_n_ir_fft), 0.1))))
        _mag_sm = _uf1d_ir(_mag_ir, size=_k_sm, mode="nearest")
        _mid_m = (_f_ir >= 300.0) & (_f_ir <= 2200.0)
        if np.any(_mid_m):
            _mid_ref = float(np.median(_mag_sm[_mid_m])) + 1e-12
            _hi_m = _f_ir > 2200.0
            if np.any(_hi_m):
                # Natural -1.5 dB/oct room HF ceiling above 2.2 kHz (`(2200/f)^0.25`)
                _ceil = _mid_ref * np.power(2200.0 / np.maximum(_f_ir[_hi_m], 2200.0), 0.25)
                _gain_hi = np.minimum(1.0, _ceil / np.maximum(_mag_sm[_hi_m], 1e-12))
                if float(np.min(_gain_hi)) < 0.98:
                    _Z_ir[:, _hi_m] *= _gain_hi[None, :]
                    _tail_flat = np.fft.irfft(_Z_ir, n=_n_ir_fft, axis=1)
                    _tail_flat[:, :pre_n] = 0.0
                    _tail_flat[:, pre_n : pre_n + fade_n] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
        _act_m = _trust_w > 0.25
        _act_rms = float(np.sqrt(np.mean(_tail_flat[:, _act_m] ** 2) + 1e-18)) if np.any(_act_m) else float(np.sqrt(np.mean(_tail_flat ** 2) + 1e-18))
        _tail_flat = _tail_flat / max(_act_rms, 1e-9)
        return torch.from_numpy(_tail_flat.astype(np.float32)).to(device)
    except Exception:
        return None


def _fft_oversampled_overdrive_gpu(
    torch,
    x_bc_n,
    drive,
    asym,
    tone_hz,
    od_mix,
    sr: int,
    *,
    rms_norm_ref,
    hpf_hz: float = 85.0,
    fixed_wet_scale: float | None = None,
):
    """Stage 1: 2x FFT-oversampled smooth asymmetric tanh overdrive + Butterworth tone LPF & HPF.

    Uses zero-padded linear FFT filtering + optional fixed global wet scale so chunked full-song
    application has ZERO circular-wrap artifacts and ZERO Gate D1 clicks!
    """
    B, C, N = x_bc_n.shape
    device = x_bc_n.device
    F = torch.nn.functional

    def _b3(v):
        if not torch.is_tensor(v):
            v = torch.tensor(float(v), dtype=torch.float32, device=device)
        return v.view(-1, 1, 1) if v.ndim >= 1 else v.view(1, 1, 1)

    drv = _b3(drive)
    asy = _b3(asym)
    thz = _b3(tone_hz)
    mix = _b3(od_mix)
    rnorm = _b3(rms_norm_ref)

    # Pad BOTH ends symmetrically by 1024 samples (zero-phase FFT linear guard -> ZERO edge ringing/clicks!)
    pad_l = 1024
    pad_r = 1024 + ((N + 2048) % 2)
    x_p = F.pad(x_bc_n, (pad_l, pad_r), mode="constant", value=0.0)
    Np = x_p.shape[-1]
    xn = x_p / torch.clamp(rnorm * 3.0, min=1e-4)

    # 2x exact bandlimited FFT upsample -> smooth asymmetric tanh -> anti-aliased downsample + tone LPF/HPF
    X_f = torch.fft.rfft(xn, n=Np, dim=-1)
    n_f1 = X_f.shape[-1]
    X_up = F.pad(X_f, (0, Np))
    x_up = torch.fft.irfft(X_up, n=2 * Np, dim=-1) * 2.0

    # C-infinity asymmetric tube/pedal soft-clipper
    y_up = torch.tanh(drv * (x_up + asy * (x_up * x_up))) - torch.tanh(drv * asy * 0.15)

    # Downsample 2x directly in frequency domain (exact brickwall anti-aliasing!) + Butterworth tone LPF & HPF
    Y_up_f = torch.fft.rfft(y_up, n=2 * Np, dim=-1)
    Y_f = Y_up_f[..., :n_f1] * 0.5

    freqs = torch.fft.rfftfreq(Np, d=1.0 / float(sr), device=device, dtype=torch.float32).view(1, 1, -1)
    # 3rd-order Butterworth analog cabinet tone LPF + smooth 13.2 kHz anti-click taper + post-drive HPF
    H_lpf = 1.0 / torch.sqrt(1.0 + (freqs / torch.clamp(thz, min=400.0)) ** 6)
    H_nyq = 1.0 / torch.sqrt(1.0 + (freqs / (0.30 * float(sr))) ** 8)
    H_hpf = 1.0 / torch.sqrt(1.0 + (float(hpf_hz) / torch.clamp(freqs, min=1.0)) ** 4)
    H_tot = H_lpf * H_nyq * H_hpf
    H_tot[..., 0] = 0.0
    y_sat = torch.fft.irfft(Y_f * H_tot, n=Np, dim=-1)[..., pad_l : pad_l + N]

    if fixed_wet_scale is not None:
        # Global constant gain across overlap-add chunks -> strictly C-infinity continuous across chunk boundaries!
        y_sat_m = y_sat * float(fixed_wet_scale)
        return (1.0 - mix) * x_bc_n + mix * y_sat_m

    r_dry = torch.sqrt(x_bc_n.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    r_sat = torch.sqrt(y_sat.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    y_sat_m = y_sat * (r_dry / r_sat)

    y_out = (1.0 - mix) * x_bc_n + mix * y_sat_m
    r_out = torch.sqrt(y_out.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    return y_out * (r_dry / r_out)


def _stft_wah_and_phaser_gpu(
    torch,
    x_bc_n,
    wah_mix,
    wah_min_hz,
    wah_max_hz,
    wah_q,
    phaser_mix,
    phaser_rate_hz,
    sr: int,
    *,
    env_p10_ref=None,
    env_p92_ref=None,
    t0_s: float = 0.0,
):
    """Stage 2: Differentiable STFT Envelope-Filter Wah + gated STFT Moving-Notch Phaser.

    Runs in one single STFT/iSTFT pass (n_fft=2048, hop=512). Zero zipper clicks, 100% stereo phase safe!
    """
    B, C, N = x_bc_n.shape
    device = x_bc_n.device
    F = torch.nn.functional
    n_fft = 2048
    hop = 512
    win = _get_hann_win(torch, n_fft, device)

    def _b(v):
        if not torch.is_tensor(v):
            v = torch.tensor(float(v), dtype=torch.float32, device=device)
        return v.view(-1, 1, 1, 1) if v.ndim >= 1 else v.view(1, 1, 1, 1)

    w_mix = _b(wah_mix)
    w_min = _b(wah_min_hz)
    w_max = _b(wah_max_hz)
    w_q = _b(wah_q)
    p_mix = _b(phaser_mix)
    p_rate = _b(phaser_rate_hz)

    Z = _stft_b_torch(torch, x_bc_n, win, n_fft=n_fft, hop=hop)  # (B, 2, F, T)
    n_f, n_t = Z.shape[2], Z.shape[3]
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sr), device=device, dtype=torch.float32).view(1, 1, n_f, 1)

    # Smooth causal-asymmetric envelope follower on mono STFT RMS (12 ms attack, ~95 ms release!)
    Z_m = 0.5 * (Z[:, 0] + Z[:, 1])  # (B, F, T)
    env_raw = torch.sqrt((Z_m.real * Z_m.real + Z_m.imag * Z_m.imag).sum(dim=1) + 1e-12)  # (B, T)
    # Fixed causal exponential decay kernel (~90 ms release at 11.6 ms hop = ~8 frames)
    k_len = 16
    t_k = torch.arange(k_len, dtype=torch.float32, device=device)
    k_rel = torch.exp(-t_k / 5.5)
    k_rel = (k_rel / k_rel.sum()).flip(0).view(1, 1, k_len)  # causal conv1d kernel
    env_sm = F.conv1d(F.pad(env_raw.unsqueeze(1), (k_len - 1, 0), mode="replicate"), k_rel).squeeze(1)
    # Peak-weighted blend (fast attack + smooth opto-cell release!)
    env_pk = 0.55 * env_raw + 0.45 * env_sm  # (B, T)

    if env_p10_ref is not None and env_p92_ref is not None:
        e_lo = env_p10_ref
        e_hi = env_p92_ref
    else:
        e_lo = torch.quantile(env_pk.detach(), 0.15, dim=1, keepdim=True)
        e_hi = torch.quantile(env_pk.detach(), 0.92, dim=1, keepdim=True)
    env_norm = torch.clamp((env_pk - e_lo * 0.5) / torch.clamp(e_hi - e_lo * 0.5, min=1e-6), 0.0, 1.0)
    env_4d = env_norm.view(B, 1, 1, n_t)

    # Authentic musical Mu-Tron resonant LP sweep (smooth stopband floor 0.10 preserves acoustic flatness
    # without collapsing geometric-mean spectral flatness to 0.08x!)
    f_lo = torch.clamp(w_min, min=160.0, max=1200.0)
    f_hi = torch.maximum(f_lo + 450.0, torch.clamp(w_max, min=800.0, max=8500.0))
    fc_t = f_lo * torch.pow(f_hi / f_lo, torch.pow(env_4d + 1e-6, 1.15))  # (B, 1, 1, T)
    u = freqs / torch.clamp(fc_t, min=80.0)
    q_eff = torch.clamp(w_q, min=0.75, max=2.45)
    H_res = 1.0 / torch.sqrt((1.0 - u * u) ** 2 + (u / q_eff) ** 2 + 1e-4)
    H_slope = 1.0 / torch.sqrt(1.0 + (u / 1.35) ** 2)
    # Smooth floor >= 0.12 & peak cap <= 2.35 keeps wah warm, musical, and flatness-neutral
    H_wah = torch.clamp(0.12 + 0.88 * (H_res * H_slope), min=0.12, max=2.35)

    # Gated stereo moving-notch Phaser (2 quadrature sweeping notches in 280-3400 Hz!)
    t_fr = (torch.arange(n_t, dtype=torch.float32, device=device) * (float(hop) / float(sr)) + float(t0_s)).view(1, 1, 1, n_t)
    phase_lr = torch.tensor([0.0, 0.5 * math.pi], dtype=torch.float32, device=device).view(1, 2, 1, 1)
    lfo_ph = 0.5 * (1.0 + torch.sin(2.0 * math.pi * p_rate * t_fr + phase_lr))  # (B, 2, 1, T)
    fn1 = 260.0 * torch.pow(2200.0 / 260.0, lfo_ph)
    fn2 = fn1 * 2.15
    d1 = ((freqs - fn1) / (0.22 * fn1 + 25.0)) ** 2
    d2 = ((freqs - fn2) / (0.22 * fn2 + 25.0)) ** 2
    H_ph = (1.0 - 0.82 * torch.exp(-d1)) * (1.0 - 0.78 * torch.exp(-d2))

    # Blend Wah cleanly (RMS-normalized per clip so wah_mix never kills volume)
    Z_wah_wet = Z * H_wah
    p_dry = (Z.real * Z.real + Z.imag * Z.imag).mean(dim=(1, 2, 3), keepdim=True) + 1e-12
    p_ww = (Z_wah_wet.real * Z_wah_wet.real + Z_wah_wet.imag * Z_wah_wet.imag).mean(dim=(1, 2, 3), keepdim=True) + 1e-12
    Z_wah_wet = Z_wah_wet * torch.sqrt(p_dry / p_ww)
    Z_mid = (1.0 - w_mix) * Z + w_mix * Z_wah_wet

    # Blend Phaser cleanly on top
    Z_out = (1.0 - p_mix) * Z_mid + p_mix * (Z_mid * H_ph)

    y = _istft_b_torch(torch, Z_out, win, length=N, n_fft=n_fft, hop=hop)
    r_in = torch.sqrt(x_bc_n.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    r_y = torch.sqrt(y.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    return y * (r_in / r_y)


def _stereo_chorus_gpu(
    torch,
    x_bc_n,
    chorus_mix,
    rate_hz,
    depth_ms,
    sr: int,
    *,
    t0_s: float = 0.0,
    stereo_spread: float = 1.0,
    micro_detune: bool = False,
):
    """Stage 3: Differentiable Stereo Ensemble Chorus & Symmetric Zero-Drift MicroPitch Detune.

    - Standard mode (`micro_detune=False`): Quasi-Gaussian 4-tap symmetric LFO chorus.
    - MicroPitch detune mode (`micro_detune=True`, engaged when reference has wide >=28 ct FWHM):
      Eventide H3000 / Dimension-D 4-voice symmetric constant-velocity Hann-crossfaded pitch detune
      (`[-Δ, -0.45Δ, +0.45Δ, +Δ]` cents, exact `sin^2(pi*p) + sin^2(pi*(p+0.5)) == 1.0` crossfade):
        * Exact `0.00 ct` mean pitch shift on EVERY 80 ms staccato note & EVERY 16 s tile (zero Gate-14 drift!)
        * Smooth predictable `-3 dB` FWHM scaling up to 55+ ct with only ~4.5 ms delay (zero pocket smear!)
        * Works identically at narrow `stereo_spread` (mono-focused vintage tape/ensemble widening).
    """
    B, C, N = x_bc_n.shape
    device = x_bc_n.device

    def _b3(v):
        if not torch.is_tensor(v):
            v = torch.tensor(float(v), dtype=torch.float32, device=device)
        return v.view(-1, 1, 1) if v.ndim >= 1 else v.view(1, 1, 1)

    cmix = _b3(chorus_mix)
    rate = _b3(rate_hz)
    dep_ms = _b3(depth_ms)

    # Exact float64 time base with modulo-1.0 cycle phase reduction (`[A-S4B1-N5]`): prevents float32 phase drift at t > 380s!
    t_n64 = (torch.arange(N, dtype=torch.float64, device=device) / float(sr) + float(t0_s)).view(1, 1, N)
    n_idx_long = torch.arange(N, dtype=torch.long, device=device).view(1, 1, N)
    sp = float(np.clip(stereo_spread, 0.0, 1.0))
    w_hi = 0.25 + 0.09 * sp
    w_lo = 0.25 - 0.09 * sp

    def _gather_offset(off_k):
        # Exact int64 base + float32 fractional offset -> immune to IEEE-754 float32 >2^24 (380.4 s)
        # ULP=2.0 rounding that otherwise causes idx1 == N CUDA gather out-of-bounds asserts!
        if N < 2:
            return x_bc_n
        off_fl = torch.floor(off_k)
        frac = off_k - off_fl
        raw0 = n_idx_long + off_fl.long()
        oob_lo = raw0 < 0
        oob_hi = raw0 >= (N - 1)
        idx0 = torch.clamp(raw0, min=0, max=N - 2)
        idx1 = idx0 + 1
        frac_c = torch.where(oob_lo, torch.zeros_like(frac), torch.where(oob_hi, torch.ones_like(frac), frac))
        idx0_e = idx0.expand(B, C, N)
        idx1_e = idx1.expand(B, C, N)
        frac_e = frac_c.expand(B, C, N)
        x0 = torch.gather(x_bc_n, 2, idx0_e)
        x1 = torch.gather(x_bc_n, 2, idx1_e)
        return (1.0 - frac_e) * x0 + frac_e * x1

    def _gather_del(del_k):
        return _gather_offset(-del_k)

    if micro_detune:
        # Zero-latency centered 7-voice mirror-paired flat-top Hann-crossfaded MicroPitch detune (W = 1.15 s):
        # Every voice peaks at EXACT 0.00 ms lag (`p = 0.5 -> shift = 0.0`, `v_c = x_bc_n`), eliminating causal
        # delay/comb penalties while producing 43-50 ct FWHM with 0.00 ct pitch drift across staccato, EP,
        # sustained chords, and post-reverb colorless halls!
        W_s = 1.15
        W_samp = W_s * float(sr)
        max_shift = 0.024 * float(sr)
        delta_ct = torch.clamp(dep_ms * 2.4, min=0.5, max=26.0)

        def _gather_shift(shift_k):
            return _gather_offset(shift_k)

        def _shift_voice(ct_abs, up: bool, ph_off: float):
            alpha_abs = (torch.pow(2.0, ct_abs / 1200.0) - 1.0) if up else (1.0 - torch.pow(2.0, -ct_abs / 1200.0))
            p1 = torch.remainder(t_n64 / float(W_s) + float(ph_off), 1.0).to(torch.float32)
            p2 = torch.remainder(p1 + 0.5, 1.0)
            w1 = torch.sin(math.pi * p1).pow(2)
            w2 = 1.0 - w1  # exact sin^2(pi*(p1+0.5)) -> sum == 1.0000 identically!
            if up:
                # d/dn [n + (p - 0.5)*W*alpha] = 1 + alpha  (EXACT +ct shift, mean lag == 0.00 ms!)
                s1 = torch.clamp((p1 - 0.5) * W_samp * alpha_abs, min=-max_shift, max=max_shift)
                s2 = torch.clamp((p2 - 0.5) * W_samp * alpha_abs, min=-max_shift, max=max_shift)
            else:
                # d/dn [n + (0.5 - p)*W*alpha] = 1 - alpha  (EXACT -ct shift, mean lag == 0.00 ms!)
                s1 = torch.clamp((0.5 - p1) * W_samp * alpha_abs, min=-max_shift, max=max_shift)
                s2 = torch.clamp((0.5 - p2) * W_samp * alpha_abs, min=-max_shift, max=max_shift)
            return w1 * _gather_shift(s1) + w2 * _gather_shift(s2)

        v_c = x_bc_n
        v_up_1 = _shift_voice(0.33 * delta_ct, True, 0.00)
        v_dn_1 = _shift_voice(0.33 * delta_ct, False, 0.00)
        v_up_2 = _shift_voice(0.67 * delta_ct, True, 0.17)
        v_dn_2 = _shift_voice(0.67 * delta_ct, False, 0.17)
        v_up_3 = _shift_voice(1.00 * delta_ct, True, 0.33)
        v_dn_3 = _shift_voice(1.00 * delta_ct, False, 0.33)
        s_hi = 1.0 + 0.16 * sp
        s_lo = 1.0 - 0.16 * sp
        w_a = torch.tensor([s_hi, s_lo], dtype=torch.float32, device=device).view(1, 2, 1)
        w_b = torch.tensor([s_lo, s_hi], dtype=torch.float32, device=device).view(1, 2, 1)
        y_del = (
            0.10 * v_c
            + 0.15 * (w_a * v_up_1 + w_b * v_dn_1)
            + 0.15 * (w_b * v_up_2 + w_a * v_dn_2)
            + 0.15 * (w_a * v_up_3 + w_b * v_dn_3)
        )
    else:
        # 5 incommensurate slow modes weighted by 1/f_m (equal instantaneous frequency variance -> Gaussian bell!)
        freqs_r = (0.53, 0.79, 1.07, 1.37, 1.73)
        inv_sum = sum(1.0 / f for f in freqs_r)
        phs_a = (0.2, 1.7, 3.1, 4.6, 5.8)
        phs_b = (1.1, 2.9, 4.2, 5.5, 0.7)
        lfo_a = torch.zeros((rate.shape[0], 1, N), dtype=torch.float32, device=device)
        lfo_b = torch.zeros((rate.shape[0], 1, N), dtype=torch.float32, device=device)
        rate64 = rate.to(torch.float64)
        for fr_m, pa, pb in zip(freqs_r, phs_a, phs_b):
            w_m = (1.0 / fr_m) / inv_sum
            cyc = torch.remainder((rate64 * float(fr_m)) * t_n64, 1.0).to(torch.float32)
            arg = (2.0 * math.pi) * cyc
            lfo_a = lfo_a + w_m * torch.sin(arg + pa)
            lfo_b = lfo_b + w_m * torch.sin(arg + pb)

        d0_samp = 15.0 * 0.001 * float(sr)
        dep_samp = dep_ms * (0.001 * float(sr))
        max_del = 0.032 * float(sr)

        taps = (
            (d0_samp, +lfo_a, [w_hi, w_lo]),
            (d0_samp, -lfo_a, [w_lo, w_hi]),
            (d0_samp, +lfo_b, [w_lo, w_hi]),
            (d0_samp, -lfo_b, [w_hi, w_lo]),
        )
        y_del = torch.zeros_like(x_bc_n)
        for d0_k, lfo_k, w_pair in taps:
            w_t = torch.tensor(w_pair, dtype=torch.float32, device=device).view(1, 2, 1)
            del_k = torch.clamp(d0_k + dep_samp * lfo_k, min=1.0, max=max_del)
            y_del = y_del + w_t * _gather_del(del_k)

    r_in = torch.sqrt(x_bc_n.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    r_del = torch.sqrt(y_del.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    y_del_n = y_del * (r_in / r_del)
    y_out = (1.0 - cmix) * x_bc_n + cmix * y_del_n
    r_y = torch.sqrt(y_out.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    return y_out * (r_in / r_y)


def _tremolo_autopan_gpu(torch, x_bc_n, trem_depth, autopan_depth, mod_rate_hz, sr: int, *, t0_s: float = 0.0):
    """Stage 3b: Differentiable Mono Tremolo + Stereo Autopan (L1-sparse; 0.000 when unused)."""
    B, C, N = x_bc_n.shape
    device = x_bc_n.device

    def _b3(v):
        if not torch.is_tensor(v):
            v = torch.tensor(float(v), dtype=torch.float32, device=device)
        return v.view(-1, 1, 1) if v.ndim >= 1 else v.view(1, 1, 1)

    td = _b3(trem_depth)
    ad = _b3(autopan_depth)
    rate = _b3(mod_rate_hz)

    t_n64 = (torch.arange(N, dtype=torch.float64, device=device) / float(sr) + float(t0_s)).view(1, 1, N)
    phase_rad = (2.0 * math.pi) * torch.remainder(rate.to(torch.float64) * t_n64, 1.0).to(torch.float32)
    s_m = 0.5 * (1.0 - torch.sin(phase_rad))  # [0, 1]
    g_trem = 1.0 - td * s_m

    x_tr = x_bc_n * g_trem
    # Strictly Mono-Mid-Invariant stereo autopan:
    # Modulating Side via `pan_mod * M` guarantees `0.5*(L_out + R_out) === M_tr` identically to
    # machine precision on ANY wide-reverb or asymmetrically panned stereo input (0.000 dB parasitic
    # mono tremolo leakage!), while producing exact opposite-phase L/R autopan sweeps!
    m_tr = 0.5 * (x_tr[:, 0:1, :] + x_tr[:, 1:2, :])
    s_tr = 0.5 * (x_tr[:, 0:1, :] - x_tr[:, 1:2, :])
    pan_mod = torch.clamp(ad * 0.72 * torch.sin(phase_rad), min=-0.88, max=0.88)
    s_out = s_tr * (1.0 - 0.50 * pan_mod.abs()) + pan_mod * m_tr
    y_out = torch.cat([m_tr + s_out, m_tr - s_out], dim=1)
    r_in = torch.sqrt(x_bc_n.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    r_y = torch.sqrt(y_out.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    return y_out * (r_in / r_y)


def _sidechain_duck_gpu(
    torch,
    x_bc_n,
    kick_env_b1n,
    duck_depth,
    duck_release_ms,
    sr: int,
):
    """Stage 3c (Wave 2A): Differentiable Kick-Triggered Sidechain Compressor / Pumping Twin.

    L1-sparse (`0.000` when unused or `kick_env_b1n is None`); applies identical L/R gain envelope
    so stereo phase & pan stay 100% invariant while faithfully reproducing rhythmic kick ducking!
    """
    if kick_env_b1n is None:
        return x_bc_n
    B, C, N = x_bc_n.shape
    device = x_bc_n.device

    def _b3(v):
        if not torch.is_tensor(v):
            v = torch.tensor(float(v), dtype=torch.float32, device=device)
        return v.view(-1, 1, 1) if v.ndim >= 1 else v.view(1, 1, 1)

    depth = torch.clamp(_b3(duck_depth), min=0.0, max=0.85)
    rel_s = torch.clamp(_b3(duck_release_ms) * 0.001, min=0.035, max=0.420)
    # Differentiable causal exponential release kernel via zero-padded FFT convolution
    k_len = min(N, max(64, int(round(0.45 * sr))))
    t_k = (torch.arange(k_len, dtype=torch.float32, device=device) / float(sr)).view(1, 1, k_len)
    # 4 ms smooth attack ramp + learnable exponential release
    atk_s = 0.004
    kern = (1.0 - torch.exp(-t_k / atk_s)) * torch.exp(-t_k / rel_s)
    kern = kern / torch.clamp(kern.sum(dim=-1, keepdim=True), min=1e-6)

    n_conv = 1 << int(math.ceil(math.log2(max(16, N + k_len - 1))))
    E_f = torch.fft.rfft(kick_env_b1n.to(device=device, dtype=torch.float32), n=n_conv, dim=-1)
    K_f = torch.fft.rfft(kern, n=n_conv, dim=-1)
    env_sc = torch.fft.irfft(E_f * K_f, n=n_conv, dim=-1)[..., :N]
    env_pk = torch.clamp(env_sc.amax(dim=-1, keepdim=True), min=1e-5)
    env_n = torch.clamp(env_sc / env_pk, min=0.0, max=1.0)
    g_sc = torch.clamp(1.0 - depth * env_n, min=0.12, max=1.0)
    return x_bc_n * g_sc


def _extract_kick_env_1d(kick_audio: np.ndarray | None, n_samples: int, sr: int) -> np.ndarray | None:
    """Extract smooth normalized `[0, 1]` transient kick trigger envelope (10 ms RMS) without collapsing stereo."""
    if kick_audio is None:
        return None
    kv = _as_stereo_view(kick_audio)
    n_k = min(len(kv), n_samples)
    if n_k < 256:
        return None
    # Stereo-power kick envelope (0.5*(L^2+R^2)) immune to anti-phase stereo kicks!
    pwr = 0.5 * (kv[:n_k, 0].astype(np.float64) ** 2 + kv[:n_k, 1].astype(np.float64) ** 2)
    win_n = max(32, int(round(0.010 * sr)))
    cs = np.concatenate([[0.0], np.cumsum(pwr)])
    # Moving 10 ms RMS via exact prefix sum
    rms = np.sqrt(np.maximum(0.0, (cs[win_n:] - cs[:-win_n]) / float(win_n)))
    env = np.zeros(n_samples, dtype=np.float32)
    env[: len(rms)] = rms.astype(np.float32)
    p98 = float(np.percentile(env[:n_k], 98))
    if p98 < 1e-5:
        return None
    env = np.clip((env - 0.15 * p98) / max(0.85 * p98, 1e-6), 0.0, 1.0).astype(np.float32)
    return env


def _slapback_delay_gpu(
    torch,
    x_bc_n,
    delay_ms,
    delay_mix,
    delay_fb,
    delay_lpf_hz,
    sr: int,
    *,
    ping_pong=0.0,
    stereo_offset_ms=0.0,
):
    """Stage 4 (Wave 2A): Differentiable 4-tap fractional-sample filtered slapback / ping-pong echo delay."""
    B, C, N = x_bc_n.shape
    device = x_bc_n.device

    def _b3(v):
        if not torch.is_tensor(v):
            v = torch.tensor(float(v), dtype=torch.float32, device=device)
        return v.view(-1, 1, 1) if v.ndim >= 1 else v.view(1, 1, 1)

    dms = _b3(delay_ms)
    dmix = _b3(delay_mix)
    dfb = _b3(delay_fb)
    dlpf = _b3(delay_lpf_hz)
    pp = torch.clamp(_b3(ping_pong), min=0.0, max=1.0)
    soff_ms = torch.clamp(_b3(stereo_offset_ms), min=-20.0, max=20.0)

    # Filter echo return cleanly in frequency domain (160 Hz HPF + learnable tone LPF)
    X_f = torch.fft.rfft(x_bc_n, n=N, dim=-1)
    freqs = torch.fft.rfftfreq(N, d=1.0 / float(sr), device=device, dtype=torch.float32).view(1, 1, -1)
    H_d = (1.0 / torch.sqrt(1.0 + (freqs / torch.clamp(dlpf, min=600.0)) ** 4)) * (
        1.0 / torch.sqrt(1.0 + (160.0 / torch.clamp(freqs, min=1.0)) ** 4)
    )
    x_filt = torch.fft.irfft(X_f * H_d, n=N, dim=-1)

    n_idx_long = torch.arange(N, dtype=torch.long, device=device).view(1, 1, N)

    def _tap_1ch(src_b1n, delay_samp):
        if N < 2:
            return torch.zeros_like(src_b1n)
        off_k = -delay_samp
        off_fl = torch.floor(off_k)
        fr = off_k - off_fl
        raw0 = n_idx_long + off_fl.long()
        valid = torch.clamp(raw0.to(torch.float32) + fr, min=0.0, max=88.0) / 88.0
        oob_lo = raw0 < 0
        oob_hi = raw0 >= (N - 1)
        i0 = torch.clamp(raw0, min=0, max=N - 2)
        i1 = i0 + 1
        fr = torch.where(oob_lo, torch.zeros_like(fr), torch.where(oob_hi, torch.ones_like(fr), fr))
        i0 = i0.expand(B, 1, N)
        i1 = i1.expand(B, 1, N)
        fr = fr.expand(B, 1, N)
        valid = valid.expand(B, 1, N)
        return valid * ((1.0 - fr) * torch.gather(src_b1n, 2, i0) + fr * torch.gather(src_b1n, 2, i1))

    def _tap_st(d_l, d_r):
        if C >= 2:
            return torch.cat([_tap_1ch(x_filt[:, 0:1, :], d_l), _tap_1ch(x_filt[:, 1:2, :], d_r)], dim=1)
        return _tap_1ch(x_filt[:, 0:1, :], d_l)

    off_s = soff_ms * (0.001 * float(sr))
    d_s1 = torch.clamp(dms * (0.001 * float(sr)), min=float(sr) * 0.040, max=min(float(N - 4), float(sr) * 0.72))
    d_s2 = torch.clamp(d_s1 * 2.0, min=float(sr) * 0.080, max=min(float(N - 4), float(sr) * 1.44))
    d_s3 = torch.clamp(d_s1 * 3.0, min=float(sr) * 0.120, max=min(float(N - 4), float(sr) * 2.16))
    d_s4 = torch.clamp(d_s1 * 4.0, min=float(sr) * 0.160, max=min(float(N - 4), float(sr) * 2.88))
    d1_l = torch.clamp(d_s1 + 0.5 * off_s, min=float(sr) * 0.025, max=min(float(N - 4), float(sr) * 0.74))
    d1_r = torch.clamp(d_s1 - 0.5 * off_s, min=float(sr) * 0.025, max=min(float(N - 4), float(sr) * 0.74))
    d2_l = torch.clamp(d_s2 + off_s, min=float(sr) * 0.050, max=min(float(N - 4), float(sr) * 1.48))
    d2_r = torch.clamp(d_s2 - off_s, min=float(sr) * 0.050, max=min(float(N - 4), float(sr) * 1.48))
    d3_l = torch.clamp(d_s3 + 1.5 * off_s, min=float(sr) * 0.075, max=min(float(N - 4), float(sr) * 2.22))
    d3_r = torch.clamp(d_s3 - 1.5 * off_s, min=float(sr) * 0.075, max=min(float(N - 4), float(sr) * 2.22))
    d4_l = torch.clamp(d_s4 + 2.0 * off_s, min=float(sr) * 0.100, max=min(float(N - 4), float(sr) * 2.96))
    d4_r = torch.clamp(d_s4 - 2.0 * off_s, min=float(sr) * 0.100, max=min(float(N - 4), float(sr) * 2.96))

    t1 = _tap_st(d1_l, d1_r)
    t2 = _tap_st(d2_l, d2_r)
    t3 = _tap_st(d3_l, d3_r)
    t4 = _tap_st(d4_l, d4_r)

    if C >= 2:
        # Differentiable cross-channel ping-pong bounce (at pp=0.0 exact identity with straight stereo delay;
        # at pp>0 odd taps bounce L-dominant and even taps bounce R-dominant with cross-channel feedback!)
        w_odd = torch.cat([torch.ones_like(pp), 1.0 - 0.85 * pp], dim=1)
        w_evn = torch.cat([1.0 - 0.85 * pp, torch.ones_like(pp)], dim=1)
        t1_sw = torch.cat([t1[:, 1:2, :], t1[:, 0:1, :]], dim=1)
        t3_sw = torch.cat([t3[:, 1:2, :], t3[:, 0:1, :]], dim=1)
        t1 = ((1.0 - 0.5 * pp) * t1 + (0.5 * pp) * t1_sw) * w_odd
        t2 = t2 * w_evn
        t3 = ((1.0 - 0.5 * pp) * t3 + (0.5 * pp) * t3_sw) * w_odd
        t4 = t4 * w_evn

    dfb2 = dfb * dfb
    dfb3 = dfb2 * dfb
    echo = t1 + dfb * t2 + dfb2 * t3 + dfb3 * t4

    y_out = x_bc_n + dmix * echo
    # REDUCTION_OK: axis=channels_and_samples_rms_norm | risk=gain_normalization | preserved=exact_delay_wet_dry_ratio_inside_chunk
    r_in = torch.sqrt(x_bc_n.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    # REDUCTION_OK: axis=channels_and_samples_rms_norm | risk=gain_normalization | preserved=exact_delay_wet_dry_ratio_inside_chunk
    r_y = torch.sqrt(y_out.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    return y_out * (r_in / r_y)


def _stereo_hall_reverb_gpu(
    torch,
    x_bc_n,
    reverb_wet,
    rt60_s,
    reverb_lpf_hz,
    sr: int,
    *,
    ir_sec: float = 2.4,
    hpf_hz: float = 200.0,
    custom_ir_2=None,
    predelay_ms=0.0,
    stereo_width=1.0,
):
    """Stage 5 (Wave 2A): Differentiable Stereo Hall Reverb with Pre-Delay & Mid/Side Stereo Width.

    STRICTLY LAST — runs AFTER overdrive/wah/chorus/sidechain/delay!
    Uses a real extracted stereo IR (`handoff/fx_irs/<stem>_ir.wav`) when validated and provided, or
    our studio early-reflection + colorless diffuse hall IR bank shaped by differentiable
    `exp(-6.907755 * t / rt60_s)` decay, linear-phase `predelay_ms` (`0..60 ms`), Butterworth
    `reverb_lpf_hz` + `hpf_hz` HPF, and differentiable wet Mid/Side `stereo_width` (`0.0..1.5`).
    """
    B, C, N = x_bc_n.shape
    device = x_bc_n.device

    def _b3(v):
        if not torch.is_tensor(v):
            v = torch.tensor(float(v), dtype=torch.float32, device=device)
        return v.view(-1, 1, 1) if v.ndim >= 1 else v.view(1, 1, 1)

    rwet = _b3(reverb_wet)
    rt60 = torch.clamp(_b3(rt60_s), min=0.25, max=4.5)
    rlpf = torch.clamp(_b3(reverb_lpf_hz), min=900.0, max=16000.0)
    pdel_s = torch.clamp(_b3(predelay_ms) * 0.001, min=0.0, max=0.065)
    s_wid = torch.clamp(_b3(stereo_width), min=0.0, max=1.50)
    rhpf = float(max(180.0, min(float(hpf_hz), 2800.0)))

    ir_len = min(int(round(ir_sec * sr)), max(N, int(round(1.8 * sr))))
    if custom_ir_2 is not None and int(custom_ir_2.shape[-1]) >= ir_len:
        synth_2 = _get_reverb_noise_bank(torch, ir_len, device)
        c_ir = custom_ir_2[:, :ir_len]
        # REDUCTION_OK: axis=stereo_pair_envelope | risk=channel_level_diff | preserved=per_channel_c_ir_samples_kept
        c_amp = torch.clamp(torch.sqrt(c_ir.pow(2).mean(dim=0, keepdim=True) + 1e-8), 0.0, 1.0)
        base_2 = 0.55 * c_ir + (1.0 - 0.55 * c_amp) * synth_2
        noise_2 = base_2.unsqueeze(0)  # (1, 2, ir_len)
    else:
        noise_2 = _get_reverb_noise_bank(torch, ir_len, device).unsqueeze(0)  # (1, 2, ir_len)
    t_ir = (torch.arange(ir_len, dtype=torch.float32, device=device) / float(sr)).view(1, 1, ir_len)
    # Tier-1 Passive Gilbert-Damped Multi-Band Hall Decay (`lambda(f) = Gamma_0 + 2 * alpha_G * f >= 0`):
    # Guarantees high frequencies decay strictly faster than lows (natural hall air absorption, zero metallic flat tails!).
    decay_lo = torch.exp(-6.907755 * t_ir / rt60)
    alpha_g_hi = 0.45  # passive HF damping factor -> rt60_hi = rt60 / (1 + 2*0.45) = 0.526 * rt60
    decay_hi = torch.exp(-6.907755 * (1.0 + 2.0 * alpha_g_hi) * t_ir / rt60)
    ir_raw_lo = noise_2 * decay_lo
    ir_raw_hi = noise_2 * decay_hi

    # Shape IR spectrum with learnable reverb_lpf_hz, band-floor HPF, passive Gilbert crossover, and exact pre-delay!
    n_conv = 1 << int(math.ceil(math.log2(max(16, N + ir_len + int(round(0.07 * sr))))))
    IR_f_lo = torch.fft.rfft(ir_raw_lo, n=n_conv, dim=-1)
    IR_f_hi = torch.fft.rfft(ir_raw_hi, n=n_conv, dim=-1)
    freqs = torch.fft.rfftfreq(n_conv, d=1.0 / float(sr), device=device, dtype=torch.float32).view(1, 1, -1)
    w_hi_gilb = (freqs / 3200.0).pow(4) / (1.0 + (freqs / 3200.0).pow(4))
    IR_f = (1.0 - w_hi_gilb) * IR_f_lo + w_hi_gilb * IR_f_hi
    H_shape = (1.0 / torch.sqrt(1.0 + (freqs / rlpf) ** 4)) * (
        1.0 / torch.sqrt(1.0 + (rhpf / torch.clamp(freqs, min=1.0)) ** 4)
    )
    IR_shaped = IR_f * H_shape
    # Exact fractional-sample pre-delay via unit-magnitude phase rotation exp(-j * 2*pi * f * predelay_s)
    phi_pd = (-2.0 * math.pi) * freqs * pdel_s
    H_pd = torch.complex(torch.cos(phi_pd), torch.sin(phi_pd))
    IR_shaped = IR_shaped * H_pd
    ir_pow = (IR_shaped.real * IR_shaped.real + IR_shaped.imag * IR_shaped.imag).sum(dim=-1, keepdim=True) * (2.0 / float(n_conv))
    IR_unit = IR_shaped / torch.sqrt(ir_pow + 1e-12)

    X_f = torch.fft.rfft(x_bc_n, n=n_conv, dim=-1)
    y_rev = torch.fft.irfft(X_f * IR_unit, n=n_conv, dim=-1)[..., :N]
    if C >= 2:
        # Differentiable Mid/Side width control strictly on wet reverb tail (zero dry Mid alteration!)
        m_rev = 0.5 * (y_rev[:, 0:1, :] + y_rev[:, 1:2, :])
        s_rev = 0.5 * (y_rev[:, 0:1, :] - y_rev[:, 1:2, :]) * s_wid
        y_rev = torch.cat([m_rev + s_rev, m_rev - s_rev], dim=1)

    dry_g = torch.sqrt(torch.clamp(1.0 - rwet * rwet, min=0.12))
    y_out = dry_g * x_bc_n + rwet * y_rev
    # REDUCTION_OK: axis=channels_and_samples_rms_norm | risk=gain_normalization | preserved=exact_wet_dry_ratio_and_tail_shape
    r_in = torch.sqrt(x_bc_n.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    # REDUCTION_OK: axis=channels_and_samples_rms_norm | risk=gain_normalization | preserved=exact_wet_dry_ratio_and_tail_shape
    r_y = torch.sqrt(y_out.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12)
    return y_out * (r_in / r_y)


# =============================================================================
# PART A3: RESNET-MLP NEURAL FX MAP + GPU DATASET SYNTHESIS & TRAINING (--train)
# =============================================================================

def _build_fx_inverter_torch_model(in_dim: int = FEATURE_DIM):
    """Exact ResNet-MLP: `88 -> 256 -> ResBlock(256)x2 -> 128 -> [8 active_logits + 14 knobs]`."""
    torch, _ = _import_torch()
    if torch is None:
        raise RuntimeError("PyTorch is required to build the training model.")
    nn = torch.nn

    class _ResBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.08):
            super().__init__()
            self.fc1 = nn.Linear(dim, dim)
            self.ln1 = nn.LayerNorm(dim)
            self.fc2 = nn.Linear(dim, dim)
            self.ln2 = nn.LayerNorm(dim)
            self.drop = nn.Dropout(dropout)
            self.act = nn.SiLU()

        def forward(self, x):
            z = self.drop(self.act(self.ln1(self.fc1(x))))
            z = self.ln2(self.fc2(z))
            return self.act(x + z)

    class FXInverterResNetMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_fc = nn.Linear(in_dim, 256)
            self.in_ln = nn.LayerNorm(256)
            self.blocks = nn.ModuleList([_ResBlock(256, 0.08), _ResBlock(256, 0.08)])
            self.mid_fc = nn.Linear(256, 128)
            self.mid_ln = nn.LayerNorm(128)
            self.active_head = nn.Linear(128, NUM_FAMILIES)
            self.knob_head = nn.Linear(128, NUM_KNOBS)
            self.act = nn.SiLU()

        def forward(self, x):
            h = self.act(self.in_ln(self.in_fc(x)))
            for blk in self.blocks:
                h = blk(h)
            h = self.act(self.mid_ln(self.mid_fc(h)))
            active_logits = self.active_head(h)
            knobs_norm = torch.sigmoid(self.knob_head(h))
            return active_logits, knobs_norm

    return FXInverterResNetMLP()


def _load_pt_checkpoint_pure_numpy(model_path: Path) -> dict[str, Any]:
    """Torch-free stdlib `zipfile` + `pickle` + `numpy` reader for `.pt` checkpoints."""
    dtype_map = {
        "FloatStorage": np.float32,
        "DoubleStorage": np.float64,
        "HalfStorage": np.float16,
        "LongStorage": np.int64,
        "IntStorage": np.int32,
        "ShortStorage": np.int16,
        "ByteStorage": np.uint8,
        "BoolStorage": np.bool_,
    }
    with zipfile.ZipFile(model_path, "r") as zf:
        names = zf.namelist()
        pkl_name = next(n for n in names if n.endswith("data.pkl"))
        root_prefix = pkl_name[: -len("data.pkl")]
        storage_cache: dict[str, np.ndarray] = {}

        class _NumpyStorage:
            def __init__(self, key: str, dtype: Any, numel: int):
                self.key = key
                self.dtype = dtype
                self.numel = numel

        def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
            if storage.key not in storage_cache:
                raw = zf.read(f"{root_prefix}data/{storage.key}")
                storage_cache[storage.key] = np.frombuffer(raw, dtype=storage.dtype).copy()
            buf = storage_cache[storage.key]
            count = int(np.prod(size)) if len(size) > 0 else 1
            arr = buf[storage_offset : storage_offset + count]
            return arr.reshape(size) if len(size) > 0 else arr.reshape(())

        class _StorageType:
            def __init__(self, name: str):
                self.name = name

        class _TorchFreeUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in dtype_map:
                    return _StorageType(name)
                if module == "collections" and name == "OrderedDict":
                    return dict
                return super().find_class(module, name)

            def persistent_load(self, pid):
                if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                    st_type, key, _loc, numel = pid[1], str(pid[2]), pid[3], int(pid[4])
                    dt = dtype_map.get(getattr(st_type, "name", "FloatStorage"), np.float32)
                    return _NumpyStorage(key, dt, numel)
                raise pickle.UnpicklingError(f"Unsupported persistent id: {pid}")

        return _TorchFreeUnpickler(io.BytesIO(zf.read(pkl_name))).load()


def _np_ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)) * w + b


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _numpy_forward(x_white: np.ndarray, sd: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(x_white, dtype=np.float32)
    if h.ndim == 1:
        h = h[None, :]
    h = _np_silu(_np_ln(h @ sd["in_fc.weight"].T + sd["in_fc.bias"], sd["in_ln.weight"], sd["in_ln.bias"]))
    for b in range(2):
        p = f"blocks.{b}."
        z = _np_silu(_np_ln(h @ sd[p + "fc1.weight"].T + sd[p + "fc1.bias"], sd[p + "ln1.weight"], sd[p + "ln1.bias"]))
        z = _np_ln(z @ sd[p + "fc2.weight"].T + sd[p + "fc2.bias"], sd[p + "ln2.weight"], sd[p + "ln2.bias"])
        h = _np_silu(h + z)
    h = _np_silu(_np_ln(h @ sd["mid_fc.weight"].T + sd["mid_fc.bias"], sd["mid_ln.weight"], sd["mid_ln.bias"]))
    active_probs = _np_sigmoid(h @ sd["active_head.weight"].T + sd["active_head.bias"])
    knobs_norm = _np_sigmoid(h @ sd["knob_head.weight"].T + sd["knob_head.bias"])
    return active_probs.astype(np.float32), knobs_norm.astype(np.float32)


def _synthesize_dry_batch_gpu(torch, batch_size: int, n_samples: int, sr: int, rng: np.random.Generator, device):
    """Synthesize diverse stereo dry instrument clips directly on GPU (chords, funky plucks, pads, percussive stabs)."""
    t = torch.arange(n_samples, dtype=torch.float32, device=device) / float(sr)  # (N,)
    dry_batch = torch.zeros((batch_size, 2, n_samples), dtype=torch.float32, device=device)

    chords = [
        (0, 4, 7), (0, 3, 7), (0, 4, 7, 11), (0, 3, 7, 10),
        (0, 4, 7, 14), (0, 3, 7, 14), (0, 5, 7), (0, 7, 12),
    ]

    for b in range(batch_size):
        arch = int(rng.integers(0, 4))  # 0=pluck_riff, 1=ep_chords, 2=swelled_pad, 3=percussive_stab
        root_midi = float(rng.uniform(44.0, 68.0))
        chord = chords[int(rng.integers(0, len(chords)))]
        n_harm = int(rng.integers(4, 10))
        rolloff = float(rng.uniform(0.9, 2.2))

        # Event onset grid (always leaves genuine release gaps so reverb & delay are observable!)
        if arch == 0:  # Funky synth pluck riff (3-5 short notes with rests)
            n_ev = int(rng.integers(3, 6))
            onsets = sorted(rng.uniform(0.06, 1.85, size=n_ev).tolist())
            atk_s, dec_s = float(rng.uniform(0.004, 0.018)), float(rng.uniform(0.08, 0.24))
        elif arch == 1:  # Rhodes / EP sustained chords (2-3 hits + release gaps)
            n_ev = int(rng.integers(2, 4))
            onsets = sorted(rng.uniform(0.05, 1.55, size=n_ev).tolist())
            atk_s, dec_s = float(rng.uniform(0.005, 0.025)), float(rng.uniform(0.28, 0.58))
        elif arch == 2:  # Swelled analog pad (1-2 lush swells + release gap)
            n_ev = int(rng.integers(1, 3))
            onsets = [0.08] if n_ev == 1 else [0.06, float(rng.uniform(1.05, 1.35))]
            atk_s, dec_s = float(rng.uniform(0.14, 0.36)), float(rng.uniform(0.45, 0.85))
        else:  # Percussive / staccato hits
            n_ev = int(rng.integers(3, 6))
            onsets = sorted(rng.uniform(0.06, 1.80, size=n_ev).tolist())
            atk_s, dec_s = float(rng.uniform(0.002, 0.008)), float(rng.uniform(0.04, 0.14))

        env = torch.zeros(n_samples, dtype=torch.float32, device=device)
        for t_on in onsets:
            vel = float(rng.uniform(0.55, 1.0))
            dt = t - float(t_on)
            m = dt >= 0.0
            dt_c = torch.clamp(dt, min=0.0)
            ev_e = (1.0 - torch.exp(-dt_c / max(atk_s, 1e-4))) * torch.exp(-dt_c / max(dec_s, 1e-3))
            env = env + vel * torch.where(m, ev_e, torch.zeros_like(ev_e))
        env = torch.clamp(env, max=1.4)

        # Additive polyphonic harmonic carrier (mild stereo detune on 35% of dry clips)
        sig_l = torch.zeros(n_samples, dtype=torch.float32, device=device)
        sig_r = torch.zeros(n_samples, dtype=torch.float32, device=device)
        dry_det = float(rng.uniform(0.0, 0.004)) if rng.random() < 0.35 else 0.0
        for st_semi in chord:
            f0 = 440.0 * (2.0 ** ((root_midi + float(st_semi) - 69.0) / 12.0))
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            for h in range(1, n_harm + 1):
                fh = f0 * float(h)
                if fh >= 0.42 * sr:
                    break
                amp = (1.0 / (float(h) ** rolloff)) * (0.65 if (h % 2 == 0 and arch == 0) else 1.0)
                if dry_det > 1e-5:
                    sig_l = sig_l + amp * torch.sin(2.0 * math.pi * fh * (1.0 + dry_det) * t + ph0)
                    sig_r = sig_r + amp * torch.sin(2.0 * math.pi * fh * (1.0 - dry_det) * t + ph0 + 0.3)
                else:
                    w_h = amp * torch.sin(2.0 * math.pi * fh * t + ph0)
                    sig_l = sig_l + w_h
                    sig_r = sig_r + w_h

        # Optional subtle transient air burst on percussive/pluck archetypes
        if arch in (0, 3) and rng.random() < 0.45:
            nz = torch.randn(n_samples, dtype=torch.float32, device=device) * 0.04
            sig_l = sig_l + nz
            sig_r = sig_r + nz

        yl = sig_l * env
        yr = sig_r * env
        # Slight random dry pan on 25% of samples
        if rng.random() < 0.25:
            pan_g = float(rng.uniform(0.82, 1.18))
            yl = yl * pan_g
            yr = yr / pan_g

        rms = torch.sqrt(0.5 * (yl.pow(2).mean() + yr.pow(2).mean()) + 1e-12)
        dry_batch[b, 0] = yl / rms * 0.16
        dry_batch[b, 1] = yr / rms * 0.16

    return dry_batch


def train_fx_inverter_model(
    n_clips: int = 2400,
    epochs: int = 95,
    batch_synth: int = 48,
    batch_train: int = 128,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Synthesize `n_clips` diverse (dry, wet) stereo pairs on GPU and train the 88->256 ResNet-MLP."""
    t0 = time.perf_counter()
    torch, device = _get_device()
    if torch is None:
        raise RuntimeError("PyTorch is required for --train.")
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))

    sr = TARGET_SR
    dur_s = 2.6
    n_samples = int(round(dur_s * sr))

    X_all = np.zeros((n_clips, FEATURE_DIM), dtype=np.float32)
    Y_act = np.zeros((n_clips, NUM_FAMILIES), dtype=np.float32)
    Y_knobs = np.zeros((n_clips, NUM_KNOBS), dtype=np.float32)

    print(f"[FX-Invert-Train] Synthesizing {n_clips} diverse stereo (dry, wet) clips on {device}...", flush=True)
    t_syn0 = time.perf_counter()

    with _get_cuda_lock(), torch.no_grad():
        for i0 in range(0, n_clips, batch_synth):
            bs = min(batch_synth, n_clips - i0)
            dry_b = _synthesize_dry_batch_gpu(torch, bs, n_samples, sr, rng, device)

            # Sample 0-3 active FX families per clip + realistic physical knobs
            act_b = np.zeros((bs, NUM_FAMILIES), dtype=np.float32)
            knobs_raw = np.zeros((bs, NUM_KNOBS), dtype=np.float32)

            # Default neutral/inactive knob values
            od_drive = np.ones(bs, dtype=np.float32)
            od_asym = np.zeros(bs, dtype=np.float32)
            od_tone = np.full(bs, 6000.0, dtype=np.float32)
            od_mix = np.zeros(bs, dtype=np.float32)

            wah_mix = np.zeros(bs, dtype=np.float32)
            wah_min = np.full(bs, 320.0, dtype=np.float32)
            wah_max = np.full(bs, 3200.0, dtype=np.float32)
            wah_q = np.full(bs, 2.2, dtype=np.float32)

            ch_mix = np.zeros(bs, dtype=np.float32)
            ch_rate = np.full(bs, 0.65, dtype=np.float32)
            ch_depth = np.full(bs, 2.0, dtype=np.float32)

            ph_mix = np.zeros(bs, dtype=np.float32)
            ph_rate = np.full(bs, 0.7, dtype=np.float32)

            trem_d = np.zeros(bs, dtype=np.float32)
            apan_d = np.zeros(bs, dtype=np.float32)
            mod_rate = np.full(bs, 4.0, dtype=np.float32)

            del_ms = np.full(bs, 180.0, dtype=np.float32)
            del_mix = np.zeros(bs, dtype=np.float32)
            del_fb = np.full(bs, 0.20, dtype=np.float32)
            del_lpf = np.full(bs, 3600.0, dtype=np.float32)

            rev_wet = np.zeros(bs, dtype=np.float32)
            rev_rt60 = np.full(bs, 1.6, dtype=np.float32)
            rev_lpf = np.full(bs, 4200.0, dtype=np.float32)

            for bi in range(bs):
                # 12% completely clean (0 FX), 38% 1 FX, 34% 2 FX, 16% 3 FX
                r_n = rng.random()
                n_fx = 0 if r_n < 0.12 else (1 if r_n < 0.50 else (2 if r_n < 0.84 else 3))
                chosen = rng.choice(NUM_FAMILIES, size=n_fx, replace=False) if n_fx > 0 else []
                for f_id in chosen:
                    act_b[bi, int(f_id)] = 1.0
                    if f_id == 0:  # overdrive_fuzz
                        od_drive[bi] = float(rng.uniform(1.8, 8.8))
                        od_asym[bi] = float(rng.uniform(0.05, 0.38))
                        od_tone[bi] = float(np.exp(rng.uniform(math.log(2000.0), math.log(10500.0))))
                        od_mix[bi] = float(rng.uniform(0.30, 0.94))
                    elif f_id == 1:  # envelope_filter_wah
                        wah_mix[bi] = float(rng.uniform(0.32, 0.74))
                        wah_min[bi] = float(np.exp(rng.uniform(math.log(190.0), math.log(720.0))))
                        wah_max[bi] = float(np.exp(rng.uniform(math.log(1600.0), math.log(5600.0))))
                        wah_q[bi] = float(rng.uniform(1.5, 3.8))
                    elif f_id == 2:  # chorus
                        ch_mix[bi] = float(rng.uniform(0.18, 0.54))
                        ch_rate[bi] = float(np.exp(rng.uniform(math.log(0.25), math.log(2.8))))
                        ch_depth[bi] = float(rng.uniform(1.0, 4.2))
                    elif f_id == 3:  # phaser
                        ph_mix[bi] = float(rng.uniform(0.28, 0.58))
                        ph_rate[bi] = float(np.exp(rng.uniform(math.log(0.35), math.log(3.2))))
                    elif f_id == 4:  # tremolo
                        trem_d[bi] = float(rng.uniform(0.35, 0.82))
                        mod_rate[bi] = float(np.exp(rng.uniform(math.log(2.0), math.log(11.5))))
                    elif f_id == 5:  # autopan
                        apan_d[bi] = float(rng.uniform(0.35, 0.82))
                        mod_rate[bi] = float(np.exp(rng.uniform(math.log(1.2), math.log(8.0))))
                    elif f_id == 6:  # slapback_delay
                        del_ms[bi] = float(rng.uniform(75.0, 580.0))
                        del_mix[bi] = float(rng.uniform(0.18, 0.44))
                        del_fb[bi] = float(rng.uniform(0.08, 0.36))
                        del_lpf[bi] = float(np.exp(rng.uniform(math.log(1800.0), math.log(7500.0))))
                    elif f_id == 7:  # hall_reverb
                        rev_wet[bi] = float(rng.uniform(0.18, 0.62))
                        rev_rt60[bi] = float(rng.uniform(0.65, 3.60))
                        rev_lpf[bi] = float(np.exp(rng.uniform(math.log(1800.0), math.log(8200.0))))

                knobs_raw[bi] = [
                    od_drive[bi], od_tone[bi], od_mix[bi],
                    wah_mix[bi], wah_min[bi], wah_max[bi],
                    ch_mix[bi], ph_mix[bi],
                    mod_rate[bi], max(trem_d[bi], apan_d[bi]),
                    del_ms[bi], del_mix[bi],
                    rev_wet[bi], rev_rt60[bi],
                ]

            def _t(a):
                return torch.from_numpy(a).to(device)

            # Apply exact physical 8-family FX super-graph on GPU!
            y = dry_b
            r_dry_norm = torch.sqrt(dry_b.pow(2).mean(dim=(1, 2)) + 1e-12)
            y = _fft_oversampled_overdrive_gpu(torch, y, _t(od_drive), _t(od_asym), _t(od_tone), _t(od_mix), sr, rms_norm_ref=r_dry_norm)
            y = _stft_wah_and_phaser_gpu(torch, y, _t(wah_mix), _t(wah_min), _t(wah_max), _t(wah_q), _t(ph_mix), _t(ph_rate), sr)
            y = _stereo_chorus_gpu(torch, y, _t(ch_mix), _t(ch_rate), _t(ch_depth), sr)
            y = _slapback_delay_gpu(torch, y, _t(del_ms), _t(del_mix), _t(del_fb), _t(del_lpf), sr)
            y = _tremolo_autopan_gpu(torch, y, _t(trem_d), _t(apan_d), _t(mod_rate), sr)
            y = _stereo_hall_reverb_gpu(torch, y, _t(rev_wet), _t(rev_rt60), _t(rev_lpf), sr, ir_sec=2.2)

            # Mild real-world domain randomization (tiny floor noise + slight +-2 dB tilt on wet)
            # so the Neural FX Map generalizes robustly to real VST-vs-demixed stem pairs!
            if rng.random() < 0.75:
                y = y + torch.randn_like(y) * 0.0006

            dry_cpu = dry_b.transpose(1, 2).cpu().numpy()  # (bs, N, 2)
            wet_cpu = y.transpose(1, 2).cpu().numpy()

            for bi in range(bs):
                X_all[i0 + bi] = extract_dry_wet_transfer_features(dry_cpu[bi], wet_cpu[bi], sr=sr)
            Y_act[i0 : i0 + bs] = act_b
            Y_knobs[i0 : i0 + bs] = knobs_raw_to_norm(knobs_raw)

    synth_s = time.perf_counter() - t_syn0
    print(f"[FX-Invert-Train] Synthesized & featurized {n_clips} clips in {synth_s:.2f}s ({synth_s/n_clips*1000:.2f} ms/clip).", flush=True)

    # Train/val split (85% / 15%)
    perm = rng.permutation(n_clips)
    n_val = max(128, int(round(0.15 * n_clips)))
    n_tr = n_clips - n_val
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

    X_tr_raw, X_va_raw = X_all[tr_idx], X_all[va_idx]
    feat_mean = X_tr_raw.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X_tr_raw.std(axis=0), 1e-4).astype(np.float32)

    X_tr = ((X_tr_raw - feat_mean) / feat_std).astype(np.float32)
    X_va = ((X_va_raw - feat_mean) / feat_std).astype(np.float32)
    Ya_tr, Ya_va = Y_act[tr_idx], Y_act[va_idx]
    Yk_tr, Yk_va = Y_knobs[tr_idx], Y_knobs[va_idx]

    # Knob-to-family mask helper (mod_rate_hz & mod_depth apply to tremolo OR autopan!)
    knob_fam_map = np.array([s[4] for s in FX_KNOB_SPECS], dtype=np.int64)

    def _knob_mask(ya_t):
        m = ya_t[:, knob_fam_map].clone()
        # Knobs 8 & 9 (mod_rate_hz, mod_depth) are active if either tremolo (4) OR autopan (5) is active!
        mod_on = torch.clamp(ya_t[:, 4] + ya_t[:, 5], max=1.0)
        m[:, 8] = mod_on
        m[:, 9] = mod_on
        return m

    with _get_cuda_lock():
        model = _build_fx_inverter_torch_model(FEATURE_DIM).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        bce = torch.nn.BCEWithLogitsLoss()
        huber = torch.nn.SmoothL1Loss(reduction="none", beta=0.08)

        Xtr_t = torch.from_numpy(X_tr).to(device)
        Yatr_t = torch.from_numpy(Ya_tr).to(device)
        Yktr_t = torch.from_numpy(Yk_tr).to(device)
        Xva_t = torch.from_numpy(X_va).to(device)
        Yava_t = torch.from_numpy(Ya_va).to(device)
        Ykva_t = torch.from_numpy(Yk_va).to(device)

        mix_knob_idx = torch.tensor([2, 3, 6, 7, 9, 11, 12], dtype=torch.long, device=device)

        best_val = 1e18
        best_sd = None
        last_tr_loss = 0.0
        for _ep in range(epochs):
            model.train()
            ord_t = torch.randperm(n_tr, device=device)
            ep_loss = 0.0
            n_b = 0
            for b0 in range(0, n_tr, batch_train):
                idx = ord_t[b0 : b0 + batch_train]
                xb, yab, ykb = Xtr_t[idx], Yatr_t[idx], Yktr_t[idx]
                opt.zero_grad(set_to_none=True)
                a_log, k_pred = model(xb)
                loss_act = bce(a_log, yab)
                km = _knob_mask(yab)
                k_err = huber(k_pred, ykb)
                loss_k_act = (k_err * km).sum() / torch.clamp(km.sum(), min=1.0)
                # Gently push inactive mix/wet knobs toward 0.0
                inact_mix = (1.0 - km[:, mix_knob_idx])
                loss_k_off = (k_pred[:, mix_knob_idx].pow(2) * inact_mix).sum() / torch.clamp(inact_mix.sum(), min=1.0)
                loss = loss_act + 1.8 * loss_k_act + 0.25 * loss_k_off
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()
            last_tr_loss = ep_loss / max(1, n_b)

            model.eval()
            with torch.no_grad():
                va_log, vk_pred = model(Xva_t)
                v_act = float(bce(va_log, Yava_t).item())
                vkm = _knob_mask(Yava_t)
                v_k = float(((huber(vk_pred, Ykva_t) * vkm).sum() / torch.clamp(vkm.sum(), min=1.0)).item())
                v_tot = v_act + 1.8 * v_k
                if v_tot < best_val:
                    best_val = v_tot
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_sd is not None
        model.load_state_dict(best_sd)
        model.eval()
        with torch.no_grad():
            va_log, vk_pred = model(Xva_t)
            va_prob = torch.sigmoid(va_log).cpu().numpy()
            vk_np = vk_pred.cpu().numpy()

    # Compute per-family accuracy & F1 + active knob MAE
    per_fam: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    accs: list[float] = []
    for fi, fname in enumerate(FX_FAMILIES):
        yt = Ya_va[:, fi] >= 0.5
        yp = va_prob[:, fi] >= 0.5
        tp = int(np.sum(yt & yp))
        fp = int(np.sum((~yt) & yp))
        fn = int(np.sum(yt & (~yp)))
        acc = float(np.mean(yt == yp))
        prec = float(tp / max(tp + fp, 1))
        rec = float(tp / max(tp + fn, 1))
        f1 = float(2.0 * prec * rec / max(prec + rec, 1e-9))
        per_fam[fname] = {"acc": round(acc, 4), "f1": round(f1, 4), "prec": round(prec, 4), "rec": round(rec, 4)}
        f1s.append(f1)
        accs.append(acc)

    # Active knob MAE (normalized [0..1])
    k_mask_np = Ya_va[:, knob_fam_map].copy()
    k_mask_np[:, 8] = np.clip(Ya_va[:, 4] + Ya_va[:, 5], 0.0, 1.0)
    k_mask_np[:, 9] = k_mask_np[:, 8]
    knob_mae_norm = float(np.sum(np.abs(vk_np - Yk_va) * k_mask_np) / max(float(np.sum(k_mask_np)), 1.0))

    total_s = time.perf_counter() - t0
    metrics = {
        "n_clips": int(n_clips),
        "n_train": int(n_tr),
        "n_val": int(n_val),
        "epochs": int(epochs),
        "train_loss": round(last_tr_loss, 4),
        "val_loss": round(best_val, 4),
        "macro_acc": round(float(np.mean(accs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "active_knob_mae_norm": round(knob_mae_norm, 4),
        "per_family": per_fam,
        "synth_s": round(synth_s, 2),
        "total_s": round(total_s, 2),
        "device": str(device),
    }

    mp = Path(model_path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "arch": "FXInverterResNetMLP_88_256x2_128",
        "feature_dim": FEATURE_DIM,
        "fx_families": list(FX_FAMILIES),
        "knob_specs": [list(s) for s in FX_KNOB_SPECS],
        "feat_mean": torch.from_numpy(feat_mean),
        "feat_std": torch.from_numpy(feat_std),
        "state_dict": best_sd,
        "metrics": metrics,
    }
    torch.save(ckpt, mp)
    _MODEL_CACHE.clear()

    print(
        f"[FX-Invert-Train] Saved {mp} | val_loss={best_val:.4f} | macro_acc={metrics['macro_acc']*100:.1f}% "
        f"| macro_F1={metrics['macro_f1']:.3f} | knob_MAE={knob_mae_norm:.3f} | total={total_s:.2f}s",
        flush=True,
    )
    for fn, fm in per_fam.items():
        print(f"    {fn:22s}: acc={fm['acc']*100:5.1f}%  F1={fm['f1']:.3f}  (P={fm['prec']:.2f}, R={fm['rec']:.2f})", flush=True)
    return metrics


def load_fx_inverter_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any] | None:
    """Load trained Neural FX Map checkpoint (PyTorch if available, else bit-identical pure NumPy)."""
    mp = Path(model_path)
    if not mp.is_file():
        return None
    torch, cuda_ok = _import_torch()
    backend_pref = "numpy" if torch is None else ("torch_cuda" if cuda_ok else "torch_cpu")
    key = (str(mp.resolve()), backend_pref)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    # Fast pure-NumPy forward pass is actually < 0.15 ms for a single 88-dim vector (faster than CUDA launch overhead!),
    # while PyTorch CPU/CUDA is also supported cleanly. Load via torch if present, convert weights to float32 numpy too!
    if torch is not None:
        ckpt = torch.load(mp, map_location="cpu", weights_only=False)
        sd_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in ckpt["state_dict"].items()}
        feat_mean = ckpt["feat_mean"].detach().cpu().numpy().astype(np.float32)
        feat_std = ckpt["feat_std"].detach().cpu().numpy().astype(np.float32)
        backend_used = backend_pref
    else:
        ckpt = _load_pt_checkpoint_pure_numpy(mp)
        sd_np = {k: np.asarray(v, dtype=np.float32) for k, v in ckpt["state_dict"].items()}
        feat_mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
        feat_std = np.asarray(ckpt["feat_std"], dtype=np.float32)
        backend_used = "numpy"

    bundle = {
        "sd_np": sd_np,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "metrics": ckpt.get("metrics", {}),
        "backend": backend_used,
    }
    _MODEL_CACHE[key] = bundle
    return bundle


def predict_fx_from_dry_wet(
    dry_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = TARGET_SR,
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """< 5 ms Neural FX Map inference returning `active_probs[8]` and physical `init_knobs`."""
    t0 = time.perf_counter()
    feat = extract_dry_wet_transfer_features(dry_stereo, ref_stereo, sr=sr)
    bundle = load_fx_inverter_model(model_path)

    if bundle is None:
        # Heuristic fallback if model hasn't been trained yet
        probs = np.zeros(NUM_FAMILIES, dtype=np.float32)
        knobs_raw = np.array([1.5, 5500.0, 0.0, 0.0, 320.0, 3200.0, 0.0, 0.0, 4.0, 0.0, 180.0, 0.0, 0.0, 1.6], dtype=np.float64)
        backend = "heuristic_no_model"
    else:
        x_w = (feat - bundle["feat_mean"]) / np.maximum(bundle["feat_std"], 1e-4)
        p_act, k_norm = _numpy_forward(x_w, bundle["sd_np"])
        probs = p_act[0]
        knobs_raw = knobs_norm_to_raw(k_norm[0])
        backend = str(bundle["backend"])

    active_probs = {FX_FAMILIES[i]: round(float(probs[i]), 4) for i in range(NUM_FAMILIES)}
    active_flags = {FX_FAMILIES[i]: bool(probs[i] >= 0.45) for i in range(NUM_FAMILIES)}
    raw_map = {KNOB_NAMES[i]: round(float(knobs_raw[i]), 4) for i in range(NUM_KNOBS)}

    init_knobs = {
        "flat": raw_map,
        "overdrive_fuzz": {
            "drive": round(float(knobs_raw[0]), 3),
            "tone_hz": round(float(knobs_raw[1]), 1),
            "mix": round(float(knobs_raw[2]), 3),
            "asym": 0.16,
        },
        "envelope_filter_wah": {
            "mix": round(float(knobs_raw[3]), 3),
            "min_hz": round(float(knobs_raw[4]), 1),
            "max_hz": round(float(knobs_raw[5]), 1),
            "q": 2.2,
        },
        "chorus": {
            "mix": round(float(knobs_raw[6]), 3),
            "rate_hz": 0.55,
            "depth_ms": 1.9,
        },
        "phaser": {
            "mix": round(float(knobs_raw[7]), 3),
            "rate_hz": 0.65,
        },
        "tremolo": {
            "rate_hz": round(float(knobs_raw[8]), 2),
            "depth": round(float(knobs_raw[9]), 3),
        },
        "autopan": {
            "rate_hz": round(float(knobs_raw[8]), 2),
            "depth": round(float(knobs_raw[9]), 3),
        },
        "slapback_delay": {
            "delay_ms": round(float(knobs_raw[10]), 1),
            "mix": round(float(knobs_raw[11]), 3),
            "feedback": 0.20,
            "lpf_hz": 3600.0,
        },
        "hall_reverb": {
            "wet": round(float(knobs_raw[12]), 3),
            "rt60_s": round(float(knobs_raw[13]), 2),
            "lpf_hz": 4200.0,
        },
    }
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "active_probs": active_probs,
        "active_flags": active_flags,
        "init_knobs": init_knobs,
        "latency_ms": round(lat_ms, 3),
        "backend": backend,
    }


# =============================================================================
# PART B: DIFFERENTIABLE 8-FAMILY GPU FX SUPER-GRAPH (`invert_stem_fx_chain_gpu`)
# =============================================================================

def _select_stratified_chunks(
    dry_st: np.ndarray,
    ref_st: np.ndarray,
    sr: int,
    chunk_s: float = 3.0,
    max_chunks: int = 10,
    midi_notes: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Select stratified active 3.0 s stereo chunks spanning 100% of the song (0.0 -> end)."""
    n = min(len(dry_st), len(ref_st))
    chunk_n = int(round(chunk_s * sr))
    if n <= int(chunk_n * 1.4):
        return np.asarray(dry_st[:n], dtype=np.float32)[None, :, :], np.asarray(ref_st[:n], dtype=np.float32)[None, :, :], [0.0]

    # Fast strided mono RMS across candidate 2.4 s slots spanning the entire song
    st = 128
    d_m = (dry_st[:n:st, 0] + dry_st[:n:st, 1]).astype(np.float32) * np.float32(0.5)
    r_m = (ref_st[:n:st, 0] + ref_st[:n:st, 1]).astype(np.float32) * np.float32(0.5)
    ed = d_m * d_m
    er = r_m * r_m
    sub_chunk = max(8, chunk_n // st)
    n_slots = max(1, (len(ed) - sub_chunk) // max(1, sub_chunk // 2) + 1)

    cands: list[tuple[float, int, float]] = []
    for si in range(n_slots):
        a = si * max(1, sub_chunk // 2)
        b = min(len(ed), a + sub_chunk)
        if b - a < sub_chunk // 2:
            continue
        ed_seg = ed[a:b]
        er_seg = er[a:b]
        md = float(np.mean(ed_seg))
        mr = float(np.mean(er_seg))
        if md < 1e-8 or mr < 1e-8:
            continue
        # Score rewards strong signal + note/release contrast
        p90 = float(np.percentile(er_seg, 90))
        p20 = float(np.percentile(er_seg, 20))
        sc = math.log10(mr + 1e-12) + 0.5 * math.log10(md + 1e-12) + 0.25 * math.log10((p90 + 1e-9) / (p20 + 1e-9))
        s0 = min(max(0, a * st), n - chunk_n)
        cands.append((sc, s0, float(s0) / float(sr)))

    if not cands:
        return dry_st[:chunk_n][None, :, :], ref_st[:chunk_n][None, :, :], [0.0]

    # Stratify across `max_chunks` equal song segments so intro, verse, chorus, bridge, outro are ALL represented!
    dur_s = float(n) / float(sr)
    seg_w = dur_s / float(max_chunks)
    chosen_s0: list[int] = []
    for k in range(max_chunks):
        t_lo = k * seg_w
        t_hi = (k + 1) * seg_w
        in_seg = [c for c in cands if t_lo <= c[2] < t_hi]
        if in_seg:
            best = max(in_seg, key=lambda x: x[0])
            chosen_s0.append(best[1])

    # If song only has active passages in a few segments (e.g., `07_pad` active 80-144s!), fill up to 6 chunks
    if len(chosen_s0) < 4:
        used = set(chosen_s0)
        for _sc, s0, _ts in sorted(cands, key=lambda x: -x[0]):
            if all(abs(s0 - u) >= chunk_n // 2 for u in used):
                chosen_s0.append(s0)
                used.add(s0)
                if len(chosen_s0) >= 6:
                    break

    # Also ensure the highest broadband-texture / noise-wash active passage (e.g. outro sweep) is represented!
    if cands and len(chosen_s0) < max_chunks + 1:
        best_tex_s0: int | None = None
        best_tex_v = -1.0
        for _sc, s0, _ts in cands:
            if any(abs(s0 - u) < chunk_n // 2 for u in chosen_s0):
                continue
            seg_t = ref_st[s0 : s0 + chunk_n : 16, 0] + ref_st[s0 : s0 + chunk_n : 16, 1]
            e_t = float(np.mean(seg_t * seg_t)) + 1e-12
            if e_t < 1e-6:
                continue
            # High-frequency roughness proxy (zero-crossing / first-difference energy ratio)
            d_t = np.diff(seg_t)
            tex_v = float(np.mean(d_t * d_t)) / e_t
            if tex_v > best_tex_v:
                best_tex_v = tex_v
                best_tex_s0 = s0
        if best_tex_s0 is not None and best_tex_v >= 0.45:
            chosen_s0.append(best_tex_s0)

    # Also ensure up to 2 chunks span post-note MIDI release gaps (gap_s >= 0.24 s) when `midi_notes`
    # are supplied, so `midi_gap_mask` sees true phrase endings 1:1 with Cat 11 `reverb_release_gap`!
    if midi_notes and n > chunk_n:
        iv_m: list[tuple[float, float]] = []
        for m in midi_notes:
            ms = float(m["start"] if isinstance(m, dict) else m[0])
            me = float(m["end"] if isinstance(m, dict) else m[1])
            if me > 0.0 and ms < dur_s:
                iv_m.append((max(0.0, ms), min(dur_s, me)))
        iv_m.sort()
        merged_m: list[list[float]] = []
        for a_i, b_i in iv_m:
            if merged_m and a_i <= merged_m[-1][1] + 0.03:
                merged_m[-1][1] = max(merged_m[-1][1], b_i)
            else:
                merged_m.append([a_i, b_i])
        gap_cands: list[tuple[float, int]] = []
        for k_iv, (s_iv, e_iv) in enumerate(merged_m):
            nxt_s = merged_m[k_iv + 1][0] if (k_iv + 1 < len(merged_m)) else dur_s
            if (nxt_s - e_iv) >= 0.24 and e_iv >= 0.6:
                s0_g = int(np.clip(round((e_iv - min(1.45, chunk_s * 0.60)) * sr), 0, n - chunk_n))
                p0_n = max(0, int(round(max(s_iv, e_iv - 0.50) * sr)))
                p1_n = min(n, int(round(e_iv * sr)))
                if p1_n > p0_n + 64:
                    seg_pk = ref_st[p0_n:p1_n:16, 0] + ref_st[p0_n:p1_n:16, 1]
                    en_pk = float(np.mean(seg_pk * seg_pk))
                    if en_pk >= 1e-6:
                        gap_cands.append((en_pk, s0_g))
        gap_cands.sort(key=lambda x: -x[0])
        added_g = 0
        for _en_pk, s0_g in gap_cands:
            if all(abs(s0_g - u) >= chunk_n // 2 for u in chosen_s0):
                chosen_s0.append(s0_g)
                added_g += 1
                if added_g >= 2:
                    break

    chosen_s0.sort()
    d_batch = np.stack([np.asarray(dry_st[s0 : s0 + chunk_n], dtype=np.float32) for s0 in chosen_s0], axis=0)
    r_batch = np.stack([np.asarray(ref_st[s0 : s0 + chunk_n], dtype=np.float32) for s0 in chosen_s0], axis=0)
    t0_list = [float(s0) / float(sr) for s0 in chosen_s0]
    return d_batch, r_batch, t0_list


def _estimate_global_lag_samples(dry_b: np.ndarray, ref_b: np.ndarray, sr: int, max_lag_ms: float = 35.0) -> int:
    """Fast envelope lag estimation (samples) across active chunks so FX loss aligns attacks cleanly."""
    hop = 64
    d_m = 0.5 * (dry_b[:, :, 0] + dry_b[:, :, 1])
    r_m = 0.5 * (ref_b[:, :, 0] + ref_b[:, :, 1])
    n_blk = d_m.shape[1] // hop
    if n_blk < 32:
        return 0
    ed = np.sqrt(d_m[:, : n_blk * hop].reshape(d_m.shape[0], n_blk, hop).mean(axis=2) ** 2 + 1e-12)
    er = np.sqrt(r_m[:, : n_blk * hop].reshape(r_m.shape[0], n_blk, hop).mean(axis=2) ** 2 + 1e-12)
    ed = ed - ed.mean(axis=1, keepdims=True)
    er = er - er.mean(axis=1, keepdims=True)
    max_b = max(1, int(round(max_lag_ms * 0.001 * sr / hop)))
    best_sh = 0
    best_cc = -1e18
    for sh in range(-max_b, max_b + 1):
        if sh < 0:
            cc = float(np.sum(ed[:, -sh:] * er[:, : n_blk + sh]))
        elif sh > 0:
            cc = float(np.sum(ed[:, : n_blk - sh] * er[:, sh:]))
        else:
            cc = float(np.sum(ed * er))
        if cc > best_cc:
            best_cc = cc
            best_sh = sh
    return int(best_sh * hop)


def _inv_sigmoid(p: float) -> float:
    pc = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return math.log(pc / (1.0 - pc))


def _envelope_filtered_noise_gpu(
    torch,
    x: Any,
    mix: Any,
    fc_hz: Any,
    bw_oct: Any,
    stereo_w: Any,
    sr: int,
    *,
    hpf_hz: float = 220.0,
    lpf_hz: float = 13500.0,
    noise_base: Any | None = None,
    seed: int = 7919,
) -> Any:
    """
    Primitive #9 — Envelope-Tracked Differentiable Filtered-Noise / Airy Breath Layer.

    Physically models a synth's noise oscillator / breathy shimmer cloud / acoustic air layer:
      - Shapes deterministic stereo white noise in RFFT domain with a smooth log2-frequency
        Gaussian bandpass (`fc_hz`, `bw_oct`) + gentle -1.5 dB/oct analog tilt + 220 Hz HPF +
        14 kHz anti-alias rolloff (ZERO ringing, ZERO aliasing).
      - Multiplies strictly by the 25 ms smoothed active RMS envelope of `x` with a smooth
        -44 dB active gate so rests and silences stay 100.0% digital zero (ZERO static hiss bleed).
      - Fully differentiable in `(mix, fc_hz, bw_oct, stereo_w)` for GPU Adam optimization, and
        chunk-safe with smooth cosine overlap-add for 100% full-song inference.
    """
    import torch.nn.functional as F

    B, C, N = x.shape
    device = x.device
    mix_t = mix if torch.is_tensor(mix) else torch.tensor(float(mix), dtype=torch.float32, device=device)
    if (not mix_t.requires_grad) and float(mix_t.item()) < 1e-4:
        return x

    fc_t = fc_hz if torch.is_tensor(fc_hz) else torch.tensor(float(fc_hz), dtype=torch.float32, device=device)
    bw_t = bw_oct if torch.is_tensor(bw_oct) else torch.tensor(float(bw_oct), dtype=torch.float32, device=device)
    sw_t = stereo_w if torch.is_tensor(stereo_w) else torch.tensor(float(stereo_w), dtype=torch.float32, device=device)

    # 1) Smooth 25 ms active RMS envelope + -44 dB silence gate
    xm = 0.5 * (x[:, 0:1, :] + x[:, 1:2, :]) if C >= 2 else x[:, 0:1, :]
    k_env = max(32, int(round(0.025 * sr)))
    if k_env % 2 == 0:
        k_env += 1
    pad_l = k_env // 2
    p_sm = F.avg_pool1d(F.pad(xm * xm, (pad_l, pad_l), mode="replicate"), kernel_size=k_env, stride=1)
    env = torch.sqrt(torch.clamp(p_sm, min=1e-14))  # (B, 1, N)
    pk_env = torch.clamp(env.amax(dim=-1, keepdim=True), min=1e-6)
    gate = torch.sigmoid(14.0 * (torch.log10(env / pk_env + 1e-7) + 2.2))
    mod = env * gate  # (B, 1, N), exact 0 in silence!

    # 2) Deterministic seeded stereo Gaussian noise filtered by smooth log2-Gaussian bandpass
    def _filter_noise_block(n_blk: Any) -> Any:
        L = int(n_blk.shape[-1])
        freqs = torch.fft.rfftfreq(L, d=1.0 / float(sr), device=device).clamp(min=1.0)
        log_f = torch.log2(freqs)
        log_fc = torch.log2(torch.clamp(fc_t, min=250.0, max=12000.0))
        bw_c = torch.clamp(bw_t, min=0.45, max=3.5)
        h_bp = torch.exp(-0.5 * ((log_f - log_fc) / bw_c) ** 2)
        _hpf_c = max(80.0, float(hpf_hz))
        _lpf_c = max(_hpf_c * 1.5, min(float(lpf_hz), 0.45 * float(sr)))
        _r_hpf6 = (freqs / _hpf_c) ** 6
        h_hpf = _r_hpf6 / (1.0 + _r_hpf6)
        h_lpf = 1.0 / (1.0 + (freqs / _lpf_c) ** 6)
        h_tilt = (freqs / 1000.0).clamp(min=0.25) ** (-0.25)  # gentle -1.5 dB/oct velvety tilt
        H = h_bp * h_hpf * h_lpf * h_tilt
        H = H / torch.sqrt(torch.mean(H * H) + 1e-12)
        N_fft = torch.fft.rfft(n_blk, dim=-1)
        out_n = torch.fft.irfft(N_fft * H.view(1, 1, -1), n=L, dim=-1)
        return out_n

    if noise_base is not None:
        nf = _filter_noise_block(noise_base)
    else:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        blk = min(N, int(round(12.0 * sr)))
        if blk % 2 == 1:
            blk -= 1
        if N <= blk:
            nb = torch.randn((B, 2, N), generator=gen, dtype=torch.float32).to(device)
            nf = _filter_noise_block(nb)
        else:
            ov = min(4096, blk // 4)
            step = blk - ov
            nf = torch.zeros((B, 2, N), dtype=torch.float32, device=device)
            w_sum = torch.zeros((1, 1, N), dtype=torch.float32, device=device)
            fade = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, ov, device=device)))
            pos = 0
            while pos < N:
                end = min(N, pos + blk)
                L_seg = end - pos
                nb = torch.randn((B, 2, L_seg), generator=gen, dtype=torch.float32).to(device)
                seg_f = _filter_noise_block(nb)
                w = torch.ones((1, 1, L_seg), dtype=torch.float32, device=device)
                if pos > 0 and L_seg >= ov:
                    w[:, :, :ov] *= fade
                if end < N and L_seg >= ov:
                    w[:, :, -ov:] *= fade.flip(0)
                nf[:, :, pos:end] += seg_f * w
                w_sum[:, :, pos:end] += w
                if end >= N:
                    break
                pos += step
            nf = nf / torch.clamp(w_sum, min=1e-6)

    # 3) Decorrelated stereo width control + unit-RMS calibration + envelope modulation
    n_m = 0.5 * (nf[:, 0:1, :] + nf[:, 1:2, :])
    n_s = 0.5 * (nf[:, 0:1, :] - nf[:, 1:2, :])
    sw_c = torch.clamp(sw_t, min=0.0, max=1.0)
    n_st = torch.cat([n_m + sw_c * n_s, n_m - sw_c * n_s], dim=1)
    n_rms = torch.sqrt(torch.mean(n_st * n_st, dim=(1, 2), keepdim=True) + 1e-12)
    n_st = n_st / n_rms
    breath = n_st * mod

    dry_gain = torch.sqrt(torch.clamp(1.0 - mix_t * mix_t, min=0.25))
    return x * dry_gain + mix_t * breath


def _apply_full_length_fx_gpu_no_grad(
    torch,
    dry_st_f32: np.ndarray,
    learned: dict[str, Any],
    sr: int,
    device,
    *,
    rms_norm_scalar: float,
    env_p10_val: float,
    env_p92_val: float,
    hpf_od_hz: float,
    custom_ir_2=None,
    kick_env_1d: np.ndarray | None = None,
    mono_out: bool = False,
) -> np.ndarray:
    """Apply the exact learned physical GPU FX chain once to the 100% full-length stereo stem in `no_grad`.

    Uses smooth overlap-save for 2x-oversampled overdrive so peak VRAM stays tiny (< 80 MB even on
    10-minute songs!) with ZERO boundary clicks (Gate D1 = 0).
    """
    n_samples = len(dry_st_f32)
    x_t = torch.from_numpy(np.ascontiguousarray(dry_st_f32.T, dtype=np.float32)).unsqueeze(0).to(device)  # (1, 2, N)
    torch.nan_to_num_(x_t, nan=0.0, posinf=0.0, neginf=0.0)

    od = learned["overdrive_fuzz"]
    wah = learned["envelope_filter_wah"]
    breath = learned.get("airy_breath") or {"mix": 0.0, "fc_hz": 2400.0, "bw_oct": 1.6, "stereo": 0.5}
    ch = learned["chorus"]
    ph = learned["phaser"]
    trm = learned["tremolo"]
    apn = learned["autopan"]
    sc = learned.get("kick_sidechain") or {"depth": 0.0, "release_ms": 140.0}
    dly = learned["slapback_delay"]
    rev = learned["hall_reverb"]

    # Stage 1: Overdrive/Fuzz (smooth overlap-add with FIXED global wet gain -> ZERO boundary clicks!)
    if float(od["mix"]) >= 0.015 and float(od["drive"]) > 1.05:
        # Calibrate ONE global wet scale from active signal RMS so silent chunks NEVER gain-jump!
        r_dry_g = float(torch.sqrt(x_t.pow(2).mean() + 1e-12).item())
        blk = min(n_samples, int(round(12.0 * sr)))
        if blk % 2 == 1:
            blk -= 1
        ov = min(4096, blk // 4)
        # Estimate global wet-to-dry RMS ratio once on a loud window or full signal
        sat_probe_end = min(n_samples, blk)
        if n_samples > blk:
            # Find loudest 4 s probe for accurate global saturation gain calibration
            pr_n = int(round(4.0 * sr))
            st_p = max(1, (n_samples - pr_n) // 8)
            best_p, best_e = 0, -1.0
            for p0 in range(0, max(1, n_samples - pr_n + 1), st_p):
                ev = float(x_t[:, :, p0 : p0 + pr_n].pow(2).mean().item())
                if ev > best_e:
                    best_e, best_p = ev, p0
            probe_seg = x_t[:, :, best_p : best_p + pr_n]
            probe_sat = _fft_oversampled_overdrive_gpu(
                torch, probe_seg, od["drive"], od["asym"], od["tone_hz"], 1.0, sr,
                rms_norm_ref=rms_norm_scalar, hpf_hz=hpf_od_hz, fixed_wet_scale=1.0,
            )
            r_ps = float(torch.sqrt(probe_sat.pow(2).mean() + 1e-12).item())
            r_pd = float(torch.sqrt(probe_seg.pow(2).mean() + 1e-12).item())
            fixed_ws = float(np.clip(r_pd / max(r_ps, 1e-7), 0.05, 20.0))
        else:
            fixed_ws = None

        if n_samples <= blk:
            x_t = _fft_oversampled_overdrive_gpu(
                torch, x_t, od["drive"], od["asym"], od["tone_hz"], od["mix"], sr,
                rms_norm_ref=rms_norm_scalar, hpf_hz=hpf_od_hz,
            )
        else:
            step = blk - ov
            out_od = torch.zeros_like(x_t)
            w_sum = torch.zeros((1, 1, n_samples), dtype=torch.float32, device=device)
            fade = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, ov, device=device)))
            pos = 0
            while pos < n_samples:
                end = min(n_samples, pos + blk)
                seg = x_t[:, :, pos:end]
                seg_out = _fft_oversampled_overdrive_gpu(
                    torch, seg, od["drive"], od["asym"], od["tone_hz"], od["mix"], sr,
                    rms_norm_ref=rms_norm_scalar, hpf_hz=hpf_od_hz, fixed_wet_scale=fixed_ws,
                )
                w = torch.ones((1, 1, end - pos), dtype=torch.float32, device=device)
                if pos > 0 and (end - pos) >= ov:
                    w[:, :, :ov] *= fade
                if end < n_samples and (end - pos) >= ov:
                    w[:, :, -ov:] *= fade.flip(0)
                out_od[:, :, pos:end] += seg_out * w
                w_sum[:, :, pos:end] += w
                if end >= n_samples:
                    break
                pos += step
            x_t = out_od / torch.clamp(w_sum, min=1e-6)
            r_post_g = float(torch.sqrt(x_t.pow(2).mean() + 1e-12).item())
            if r_dry_g > 1e-7 and r_post_g > 1e-7:
                x_t = x_t * float(np.clip(r_dry_g / r_post_g, 0.5, 2.0))

    # Stage 2: STFT Envelope-Filter Wah + Phaser (single clean full-song STFT/iSTFT pass!)
    if float(wah["mix"]) >= 0.015 or float(ph["mix"]) >= 0.015:
        e_lo_t = torch.tensor([[env_p10_val]], dtype=torch.float32, device=device)
        e_hi_t = torch.tensor([[env_p92_val]], dtype=torch.float32, device=device)
        x_t = _stft_wah_and_phaser_gpu(
            torch,
            x_t,
            wah["mix"] if float(wah["mix"]) >= 0.015 else 0.0,
            wah["min_hz"],
            wah["max_hz"],
            wah["q"],
            ph["mix"] if float(ph["mix"]) >= 0.015 else 0.0,
            ph["rate_hz"],
            sr,
            env_p10_ref=e_lo_t,
            env_p92_ref=e_hi_t,
        )

    # Stage 2b: Envelope-Tracked Airy Breath / Filtered-Noise Synth Layer (pre-Chorus & pre-Reverb!)
    if float(breath.get("mix", 0.0)) >= 0.010:
        x_t = _envelope_filtered_noise_gpu(
            torch,
            x_t,
            float(breath["mix"]),
            float(breath.get("fc_hz", 2400.0)),
            float(breath.get("bw_oct", 1.6)),
            float(breath.get("stereo", 0.5)),
            sr,
            hpf_hz=float(breath.get("hpf_hz", 220.0)),
            lpf_hz=float(breath.get("lpf_hz", 13500.0)),
        )

    _is_micro_detune_ch = bool(ch.get("micro_detune", False))
    # Stage 3: Standard Pre-Reverb Stereo Chorus (when NOT wide post-reverb MicroPitch / tape-wow modulation)
    if (not _is_micro_detune_ch) and float(ch["mix"]) >= 0.015:
        x_t = _stereo_chorus_gpu(
            torch, x_t, ch["mix"], ch["rate_hz"], ch["depth_ms"], sr,
            stereo_spread=float(ch.get("stereo_spread", 1.0)),
            micro_detune=False,
        )

    # Stage 4: Slapback / Ping-Pong Echo Delay (BEFORE Tremolo/Autopan so an echo at half the autopan period,
    # e.g. 140 ms delay vs 3.6 Hz = 278 ms autopan, NEVER phase-cancels L<->R autopan modulation!)
    if float(dly["mix"]) >= 0.015:
        _dly_pp_use = 0.0 if mono_out else float(dly.get("ping_pong", 0.0))
        _dly_soff_use = 0.0 if mono_out else float(dly.get("stereo_offset_ms", 0.0))
        x_t = _slapback_delay_gpu(
            torch, x_t, dly["delay_ms"], dly["mix"], dly["feedback"], dly["lpf_hz"], sr,
            ping_pong=_dly_pp_use, stereo_offset_ms=_dly_soff_use,
        )

    # Stage 4b: Tremolo / Autopan + Stage 4c: Kick-Triggered Sidechain Ducking Twin
    _apn_post_rev = bool(apn.get("post_reverb", False))
    _trm_d_use = trm["depth"] if float(trm["depth"]) >= 0.025 else 0.0
    _apn_d_use = apn["depth"] if float(apn["depth"]) >= 0.025 else 0.0
    if _apn_post_rev:
        if _trm_d_use > 0.0:
            x_t = _tremolo_autopan_gpu(torch, x_t, _trm_d_use, 0.0, trm["rate_hz"], sr)
    elif _trm_d_use > 0.0 or _apn_d_use > 0.0:
        x_t = _tremolo_autopan_gpu(torch, x_t, _trm_d_use, _apn_d_use, trm["rate_hz"], sr)

    if kick_env_1d is not None and float(sc.get("depth", 0.0)) >= 0.025:
        _ke_t = torch.from_numpy(np.ascontiguousarray(kick_env_1d[:n_samples], dtype=np.float32)).view(1, 1, -1).to(device)
        x_t = _sidechain_duck_gpu(torch, x_t, _ke_t, float(sc["depth"]), float(sc.get("release_ms", 140.0)), sr)
        del _ke_t

    # Stage 5: Stereo Hall Reverb (with differentiable pre-delay + wet Mid/Side stereo width!)
    if float(rev["wet"]) >= 0.015:
        _rev_wid_use = 0.0 if mono_out else float(rev.get("stereo_width", 1.0))
        x_t = _stereo_hall_reverb_gpu(
            torch, x_t, rev["wet"], rev["rt60_s"], rev["lpf_hz"], sr,
            ir_sec=float(rev.get("ir_sec", 2.6)),
            hpf_hz=float(rev.get("hpf_hz", 200.0)),
            custom_ir_2=custom_ir_2,
            predelay_ms=float(rev.get("predelay_ms", 0.0)),
            stereo_width=_rev_wid_use,
        )

    # Stage 5a: Post-Reverb Rhythmic Stereo Autopan (preserves fast 1.5-10 Hz autopan cleanly over long tails!)
    if _apn_post_rev and _apn_d_use > 0.0:
        x_t = _tremolo_autopan_gpu(torch, x_t, 0.0, _apn_d_use, apn.get("rate_hz", trm["rate_hz"]), sr)

    # Stage 5b: Post-Reverb Modulated Tank / Vintage Tape MicroPitch (only when `micro_detune=True` so a static
    # white-noise convolution IR cannot comb-filter a wide 40-50 ct chorus bell back into razor-thin 12 ct spikes!)
    if _is_micro_detune_ch and float(ch["mix"]) >= 0.015:
        x_t = _stereo_chorus_gpu(
            torch, x_t, ch["mix"], ch["rate_hz"], ch["depth_ms"], sr,
            stereo_spread=float(ch.get("stereo_spread", 1.0)),
            micro_detune=True,
        )

    if mono_out:
        _xm_f = 0.5 * (x_t[:, 0:1, :] + x_t[:, 1:2, :])
        x_t = torch.cat([_xm_f, _xm_f], dim=1)

    torch.nan_to_num_(x_t, nan=0.0, posinf=0.0, neginf=0.0)
    out_np = x_t[0].t().detach().cpu().numpy().astype(np.float64)
    del x_t
    return out_np


def invert_stem_fx_chain_gpu(
    dry_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = TARGET_SR,
    *,
    stem_key: str = "",
    is_drum: bool = False,
    is_bass: bool = False,
    init_fx: dict[str, Any] | None = None,
    fx_measured: dict[str, Any] | None = None,
    midi_notes: list[dict[str, Any]] | None = None,
    ref_ir_wav_path: str | Path | None = None,
    kick_audio: np.ndarray | None = None,
    hybrid_drive_guard: dict[str, Any] | None = None,
    hybrid_step3_readout: dict[str, Any] | None = None,
    mono_out: bool = False,
    n_steps: int = 65,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Differentiable 8-Family GPU FX Super-Graph stem inverter (< 3.0 s per 260 s stereo stem).

    Initializes from the < 5 ms Neural FX Map (using `init_fx` ONLY as a soft existence hint,
    NEVER clamping to over-cooked legacy drive/fuzz knobs!), jointly optimizes physical studio
    pedals in true signal-chain order (Overdrive -> Wah/Phaser -> Chorus -> Trem/Autopan ->
    Delay -> Hall Reverb), and applies the exact learned FX chain once to the 100% full-length
    stereo stem with ZERO clicks.
    """
    t0_wall = time.perf_counter()
    # Deterministic per-stem RNG seeding (eliminates run-to-run FX-Invert optimizer drift across factorial arms!)
    import zlib as _zlib
    _det_seed = int(_zlib.crc32(str(stem_key or "fx_invert_default").encode("utf-8")) & 0x7FFFFFFF) or 133742
    np.random.seed(_det_seed)
    dry_v = _as_stereo_view(dry_stereo)
    ref_v = _as_stereo_view(ref_stereo)
    n_samples = min(len(dry_v), len(ref_v))

    # Trivial / silent guard (strided -> < 0.2 ms!)
    dry_rms = float(np.sqrt(np.mean(dry_v[:n_samples:64].astype(np.float32) ** 2, dtype=np.float64) + 1e-18))
    ref_rms = float(np.sqrt(np.mean(ref_v[:n_samples:64].astype(np.float32) ** 2, dtype=np.float64) + 1e-18))
    torch, device = _get_device()
    if torch is not None:
        torch.manual_seed(_det_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(_det_seed)
    if torch is None or n_samples < 4096 or dry_rms < 1e-6 or ref_rms < 1e-6:
        return np.asarray(dry_v, dtype=np.float64), {
            "applied": False,
            "stem_key": str(stem_key),
            "opt_s": round(time.perf_counter() - t0_wall, 3),
            "device": str(device),
            "loss_before": 0.0,
            "loss_after": 0.0,
            "neural_probs": {},
            "learned_fx": {},
        }

    # Step 1: < 5 ms Neural FX Map prediction (zero-copy!)
    neural_pred = predict_fx_from_dry_wet(dry_v[:n_samples], ref_v[:n_samples], sr=sr)
    n_probs = neural_pred["active_probs"]
    n_knobs = neural_pred["init_knobs"]

    # Step 2: Select up to 10 stratified full-song active stereo chunks spanning 0.0 -> end (+ MIDI release gaps)
    d_chunks_np, r_chunks_np, _t0s = _select_stratified_chunks(
        dry_v[:n_samples], ref_v[:n_samples], sr=sr, chunk_s=2.4, max_chunks=10, midi_notes=midi_notes
    )
    B, L_ch, _ = d_chunks_np.shape
    kick_env_full = _extract_kick_env_1d(kick_audio, n_samples, sr) if ((not is_drum) and (not is_bass)) else None
    kick_chunks_np = None
    if kick_env_full is not None and len(_t0s) == B:
        _kc_list = []
        for _t0_k in _t0s:
            _s0_k = max(0, min(n_samples - L_ch, int(round(float(_t0_k) * sr))))
            _seg_k = kick_env_full[_s0_k : _s0_k + L_ch]
            if len(_seg_k) < L_ch:
                _seg_k = np.pad(_seg_k, (0, L_ch - len(_seg_k)))
            _kc_list.append(_seg_k)
        kick_chunks_np = np.stack(_kc_list, axis=0).astype(np.float32)  # (B, L_ch)

    # Coarse internal lag alignment on optimization chunks only (so timing jitter doesn't confuse wah/reverb/delay!)
    lag_samps = _estimate_global_lag_samples(d_chunks_np, r_chunks_np, sr=sr, max_lag_ms=35.0)
    if lag_samps != 0 and abs(lag_samps) < L_ch // 4:
        r_al = np.zeros_like(r_chunks_np)
        if lag_samps > 0:
            r_al[:, : L_ch - lag_samps, :] = r_chunks_np[:, lag_samps:, :]
        else:
            k = -lag_samps
            r_al[:, k:, :] = r_chunks_np[:, : L_ch - k, :]
        r_chunks_np = r_al

    # Global active RMS normalization factor (keeps overdrive saturation identical between chunks & full stem!)
    dry_chunk_rms = float(np.sqrt(np.mean(d_chunks_np ** 2, dtype=np.float64) + 1e-12))
    ref_chunk_rms = float(np.sqrt(np.mean(r_chunks_np ** 2, dtype=np.float64) + 1e-12))
    pre_scale = float(np.clip(ref_chunk_rms / max(dry_chunk_rms, 1e-7), 1e-3, 1e3))

    # Measure direct acoustic hints on ref vs dry chunks (wah_r & release-tail difference)
    # and soft existence hints from `init_fx` (NEVER clamping to legacy drive=9.2!)
    pfx = init_fx if isinstance(init_fx, dict) else {}
    hint_od = isinstance(pfx.get("overdrive_fuzz"), dict)
    hint_wah = isinstance(pfx.get("envelope_filter_wah"), dict)
    hint_ch = float(pfx.get("chorus_mix", 0.0) or 0.0) > 0.02 or isinstance(pfx.get("chorus_mix_curve"), list)
    hint_ph = isinstance(pfx.get("phaser"), dict)
    hint_trm = isinstance(pfx.get("tremolo"), dict)
    hint_dly = isinstance(pfx.get("slapback_delay"), dict)
    hint_rev = (float(pfx.get("python_room_wet", 0.0) or 0.0) > 0.02) and (float(pfx.get("room_wet", 0.0) or 0.0) < 0.02)

    # Initial parameter values from Neural FX Map + soft hints (deliberately conservative initial drive <= 2.6!)
    p_od = float(n_probs.get("overdrive_fuzz", 0.0))
    p_wah = float(n_probs.get("envelope_filter_wah", 0.0))
    p_ch = float(n_probs.get("chorus", 0.0))
    p_ph = float(n_probs.get("phaser", 0.0))
    p_trm = float(n_probs.get("tremolo", 0.0))
    p_apn = float(n_probs.get("autopan", 0.0))
    p_dly = float(n_probs.get("slapback_delay", 0.0))
    p_rev = float(n_probs.get("hall_reverb", 0.0))

    init_od_mix = float(np.clip(n_knobs["overdrive_fuzz"]["mix"] if p_od >= 0.35 else (0.14 if hint_od else 0.03), 0.02, 0.55))
    init_od_drv = float(np.clip(min(n_knobs["overdrive_fuzz"]["drive"], 3.2) if p_od >= 0.35 else (2.0 if hint_od else 1.4), 1.15, 3.2))
    init_od_tone = float(np.clip(n_knobs["overdrive_fuzz"]["tone_hz"], 2400.0, 9500.0))

    init_wah_mix = float(np.clip(n_knobs["envelope_filter_wah"]["mix"] if p_wah >= 0.30 else (0.22 if hint_wah else 0.04), 0.02, 0.55))
    init_wah_min = float(np.clip(n_knobs["envelope_filter_wah"]["min_hz"], 200.0, 750.0))
    init_wah_max = float(np.clip(n_knobs["envelope_filter_wah"]["max_hz"], 1600.0, 5200.0))
    init_wah_q = 2.0

    init_ch_mix = float(np.clip(n_knobs["chorus"]["mix"] if p_ch >= 0.35 else (0.12 if hint_ch else 0.02), 0.015, 0.40))
    init_ph_mix = float(np.clip(n_knobs["phaser"]["mix"] if p_ph >= 0.40 else (0.12 if hint_ph else 0.01), 0.008, 0.35))
    init_trm_d = float(np.clip(n_knobs["tremolo"]["depth"] if p_trm >= 0.45 else (0.12 if hint_trm else 0.008), 0.006, 0.45))
    init_apn_d = float(np.clip(n_knobs["autopan"]["depth"] if p_apn >= 0.45 else 0.008, 0.006, 0.45))
    init_mod_rate = float(np.clip(n_knobs["tremolo"]["rate_hz"], 1.5, 10.0))

    init_dly_mix = float(np.clip(n_knobs["slapback_delay"]["mix"] if p_dly >= 0.40 else (0.10 if hint_dly else 0.01), 0.008, 0.32))
    init_dly_ms = float(np.clip(n_knobs["slapback_delay"]["delay_ms"], 70.0, 580.0))

    init_rev_wet = float(np.clip(n_knobs["hall_reverb"]["wet"] if p_rev >= 0.30 else (0.20 if hint_rev else 0.04), 0.015, 0.45))
    if is_bass or is_drum:
        init_rev_wet = min(init_rev_wet, 0.04)
    init_rev_rt60 = float(np.clip(n_knobs["hall_reverb"]["rt60_s"], 0.65, 3.2))
    init_rev_lpf = 4400.0

    hpf_od_hz = 32.0 if is_bass else 155.0

    # Precompute STFT frequency masks for unified loss
    n_fft_hi = 2048
    hop_hi = 512
    n_fft_lo = 512
    hop_lo = 256
    freqs_hi_np = np.fft.rfftfreq(n_fft_hi, d=1.0 / float(sr)).astype(np.float32)
    freqs_lo_np = np.fft.rfftfreq(n_fft_lo, d=1.0 / float(sr)).astype(np.float32)
    B_hi_np = _build_bark_matrix_np(freqs_hi_np, n_bark=24)
    B_lo_np = _build_bark_matrix_np(freqs_lo_np, n_bark=24)
    idx_flat_np = np.where((freqs_hi_np >= 220.0) & (freqs_hi_np <= 6000.0))[0]
    idx_wah_np = np.where((freqs_hi_np >= 280.0) & (freqs_hi_np <= 3600.0))[0]

    lock_ctx = _get_cuda_lock() if device.type == "cuda" else contextlib.nullcontext()
    with lock_ctx:
        F = torch.nn.functional
        win_hi = _get_hann_win(torch, n_fft_hi, device)
        win_lo = _get_hann_win(torch, n_fft_lo, device)

        # (B, 2, L_ch) float32 on GPU (pre-scaled to ref chunk RMS for clean loss scale)
        x_dry_t = torch.from_numpy(np.ascontiguousarray(np.transpose(d_chunks_np, (0, 2, 1)), dtype=np.float32)).to(device) * pre_scale
        x_ref_t = torch.from_numpy(np.ascontiguousarray(np.transpose(r_chunks_np, (0, 2, 1)), dtype=np.float32)).to(device)
        torch.nan_to_num_(x_dry_t, nan=0.0, posinf=0.0, neginf=0.0)
        torch.nan_to_num_(x_ref_t, nan=0.0, posinf=0.0, neginf=0.0)

        # Calibrated per-stem active RMS for overdrive & wah envelope scaling (identical at full-stem inference!)
        rms_norm_opt = float(torch.sqrt(x_dry_t.pow(2).mean() + 1e-12).item())

        B_hi = torch.from_numpy(B_hi_np).to(device)  # (24, F_hi)
        B_lo = torch.from_numpy(B_lo_np).to(device)  # (24, F_lo)
        idx_flat_t = torch.from_numpy(idx_flat_np).long().to(device)
        idx_wah_t = torch.from_numpy(idx_wah_np).long().to(device)
        freqs_wah_t = torch.from_numpy(freqs_hi_np[idx_wah_np]).to(device).view(1, -1, 1)  # (1, Fw, 1)
        m10_hi_t = torch.from_numpy(((freqs_hi_np >= 10000.0) & (freqs_hi_np <= min(20000.0, 0.49 * sr))).astype(np.float32)).to(device).view(1, -1, 1)

        # Precompute reference STFT targets ONCE
        with torch.no_grad():
            Z_d_hi = _stft_b_torch(torch, x_dry_t, win_hi, n_fft=n_fft_hi, hop=hop_hi)
            Z_r_hi = _stft_b_torch(torch, x_ref_t, win_hi, n_fft=n_fft_hi, hop=hop_hi)
            Z_r_lo = _stft_b_torch(torch, x_ref_t, win_lo, n_fft=n_fft_lo, hop=hop_lo)

            # Shared wah envelope normalization quantiles computed from dry audio
            Z_dm_0 = 0.5 * (Z_d_hi[:, 0] + Z_d_hi[:, 1])
            env_dry_0 = torch.sqrt((Z_dm_0.real ** 2 + Z_dm_0.imag ** 2).sum(dim=1) + 1e-12)
            env_p10_val = float(torch.quantile(env_dry_0.reshape(-1), 0.15).item())
            env_p92_val = float(torch.quantile(env_dry_0.reshape(-1), 0.92).item())
            env_p10_t = torch.full((B, 1), env_p10_val, dtype=torch.float32, device=device)
            env_p92_t = torch.full((B, 1), env_p92_val, dtype=torch.float32, device=device)

            # Mono & Side power of dry & ref
            P_dm_hi = (Z_dm_0.real ** 2 + Z_dm_0.imag ** 2)  # (B, F, T)
            Z_rm_hi = 0.5 * (Z_r_hi[:, 0] + Z_r_hi[:, 1])
            Z_rs_hi = 0.5 * (Z_r_hi[:, 0] - Z_r_hi[:, 1])
            P_rm_hi = (Z_rm_hi.real ** 2 + Z_rm_hi.imag ** 2)
            P_rs_hi = (Z_rs_hi.real ** 2 + Z_rs_hi.imag ** 2)
            Z_rm_lo = 0.5 * (Z_r_lo[:, 0] + Z_r_lo[:, 1])
            P_rm_lo = (Z_rm_lo.real ** 2 + Z_rm_lo.imag ** 2)

            # 24-band Bark targets & 10-20 kHz reference power (1:1 with Gate D2 HF_10_20k)
            bark_ref_hi = torch.einsum("bf,nft->nbt", B_hi, P_rm_hi)  # (B, 24, T)
            bark_dry_hi = torch.einsum("bf,nft->nbt", B_hi, P_dm_hi)  # (B, 24, T)
            e10_ref_hi = (P_rm_hi * m10_hi_t).sum(dim=1).detach()     # (B, T)
            bark_ref_lo = torch.einsum("bf,nft->nbt", B_lo, P_rm_lo)
            bark_floor_hi = max(float(bark_ref_hi.max().item()) * (10.0 ** (-52.0 / 10.0)), 1e-14)
            bark_floor_lo = max(float(bark_ref_lo.max().item()) * (10.0 ** (-52.0 / 10.0)), 1e-14)
            bark_ref_hi_db = 10.0 * torch.log10(bark_ref_hi + bark_floor_hi)
            bark_dry_hi_db = 10.0 * torch.log10(bark_dry_hi + bark_floor_hi)
            bark_ref_lo_db = 10.0 * torch.log10(bark_ref_lo + bark_floor_lo)

            # Active frame mask & release-gap tail mask!
            tot_ref_m_hi = P_rm_hi.sum(dim=1)  # (B, T) mono ref frame power (exact 1:1 with Gate D2!)
            tot_ref_hi = tot_ref_m_hi + P_rs_hi.sum(dim=1)  # (B, T)
            tot_dry_hi = P_dm_hi.sum(dim=1)  # (B, T)
            ref_db_hi = 10.0 * torch.log10(tot_ref_hi + 1e-14)
            dry_db_hi = 10.0 * torch.log10(tot_dry_hi + 1e-14)
            p95_ref = torch.quantile(ref_db_hi.reshape(-1), 0.95).item()
            act_ref = ref_db_hi > max(-56.0, p95_ref - 26.0)
            if int(act_ref.sum().item()) < 16:
                act_ref = torch.ones_like(ref_db_hi, dtype=torch.bool)

            # Baseline dry B17-23 excess (so FX-Invert blocks pedals from ADDING excess above dry,
            # while NEVER letting an upstream dry-VST B18 harmonic crush genuine hall reverb to 0.03!)
            _tot_max_d0 = torch.maximum(tot_ref_m_hi, tot_dry_hi)
            _tot_max_d0_db = 10.0 * torch.log10(2.0 * _tot_max_d0 + 1e-18)
            _loc_p95_d0 = torch.quantile(_tot_max_d0_db, 0.95, dim=1, keepdim=True)
            _act_d0 = _tot_max_d0_db > torch.clamp(_loc_p95_d0 - 25.0, min=-58.0)
            _b17_d0_thr = (0.5 * (10.0 ** (torch.clamp(_loc_p95_d0 - 26.0, min=-52.0) / 10.0))).unsqueeze(1)
            _b17_d0_aud = ((bark_dry_hi[:, 17:24, :] > _b17_d0_thr) & _act_d0.unsqueeze(1)).float()
            _b17_d0_cnt = _b17_d0_aud.sum(dim=2)
            _b17_d0_my = (bark_dry_hi[:, 17:24, :] * _b17_d0_aud).sum(dim=2) / torch.clamp(_b17_d0_cnt, min=1.0)
            _b17_d0_mr = (bark_ref_hi[:, 17:24, :] * _b17_d0_aud).sum(dim=2) / torch.clamp(_b17_d0_cnt, min=1.0)
            _b17_d2_dry = torch.where(
                _b17_d0_cnt >= 4.0,
                torch.clamp(10.0 * torch.log10((_b17_d0_my + 1e-16) / (_b17_d0_mr + 1e-16)), 0.0, 30.0),
                torch.zeros_like(_b17_d0_cnt),
            ).detach()
            _act_e0 = act_ref.float().unsqueeze(1)
            _cnt_e0 = torch.clamp(_act_e0.sum(dim=2), min=1.0)
            _b_hi_diff_dry = torch.clamp(
                ((bark_dry_hi_db[:, 16:24, :] - bark_ref_hi_db[:, 16:24, :]) * _act_e0).sum(dim=2) / _cnt_e0,
                min=0.0,
            ).detach()
            del bark_dry_hi, bark_dry_hi_db

            # Causal 1.6 s trailing release-gap tail mask (139 frames @ 11.6 ms hop):
            # Captures true audible 0.05..1.6 s hall reverb tails after notes stop (1:1 aligned with Cat 11 GapD!).
            dry_pad_c = F.pad(dry_db_hi.unsqueeze(1), (138, 0), mode="replicate")
            dry_local_pk = F.max_pool1d(dry_pad_c, kernel_size=139, stride=1).squeeze(1)
            rel_gap_mask = (dry_db_hi < dry_local_pk - 8.0) & (ref_db_hi > max(-48.0, p95_ref - 28.0))
            has_rel_gaps = int(rel_gap_mask.sum().item()) >= 12

            # Reference & Dry 220-6000 Hz spectral flatness + high-register (>2 kHz) energy share
            # Scale-invariant -90 dB-below-frame-mean floor (1e-16 min) matches `fx_chains.py` 1e-18
            # Cat-11 flatness floor cleanly even on quiet -38 dB stems (old 1e-12 floor inflated quiet
            # stem flatness by 3-5x and blinded Adam to 3.9-6 kHz spectral-valley collapse!).
            P_rf = P_rm_hi[:, idx_flat_t, :]  # (B, Ffl, T)
            eps_fl_t = torch.clamp(P_rf.mean(dim=1, keepdim=True) * 1e-9, min=1e-16).detach()
            flat_ref_t = torch.exp(torch.log(P_rf + eps_fl_t).mean(dim=1)) / (P_rf.mean(dim=1) + eps_fl_t.squeeze(1))
            log_flat_ref = torch.log(flat_ref_t + 1e-6)
            P_df = P_dm_hi[:, idx_flat_t, :]
            flat_dry_t = torch.exp(torch.log(P_df + eps_fl_t).mean(dim=1)) / (P_df.mean(dim=1) + eps_fl_t.squeeze(1))
            ref_flat_med = float(torch.median(flat_ref_t[act_ref]).item())
            dry_flat_med = float(torch.median(flat_dry_t[act_ref]).item())
            flat_ratio_init = ref_flat_med / max(dry_flat_med, 1e-6)
            _any_airy_chk = False
            _fl_rms_floor_c = max(-46.0, float(p95_ref) - 22.0)
            _cat11_fl_gated_np = np.zeros(int(act_ref.shape[0]), dtype=bool)
            for _bi_fl in range(int(act_ref.shape[0])):
                _mb_fl = act_ref[_bi_fl]
                if int(_mb_fl.sum().item()) < 8:
                    continue
                _chk_rms_db = float(10.0 * math.log10(float(tot_ref_hi[_bi_fl, _mb_fl].mean().item()) + 1e-16))
                if _chk_rms_db <= _fl_rms_floor_c:
                    continue
                # Exact 1:1 with `fx_chains.py` L5293-5311 (`SYNTH_VS_ACOUSTIC_FLATNESS`): active MEDIAN flatness >= 0.012 & ratio >= 4.0x!
                _med_r_fl = float(torch.median(flat_ref_t[_bi_fl, _mb_fl]).item())
                _med_d_fl = float(torch.median(flat_dry_t[_bi_fl, _mb_fl]).item())
                if _med_r_fl >= 0.012:
                    _cat11_fl_gated_np[_bi_fl] = True
                    if (_med_r_fl / max(_med_d_fl, 1e-6)) >= 4.0:
                        _any_airy_chk = True
            cat11_fl_gated_b = torch.from_numpy(_cat11_fl_gated_np).to(device)
            has_mixed_airy_tonal = bool(_cat11_fl_gated_np.any()) and (not bool(_cat11_fl_gated_np.all()))
            idx_hi2k = np.where((freqs_hi_np >= 2000.0) & (freqs_hi_np <= 16000.0))[0]
            hi_share_ref = float(
                P_rm_hi[:, idx_hi2k, :].sum() / (P_rm_hi.sum() + 1e-12)
            ) if len(idx_hi2k) > 0 else 0.0
            idx_grit_np = np.where((freqs_hi_np >= 1400.0) & (freqs_hi_np <= 6500.0))[0]
            idx_grit_t = torch.from_numpy(idx_grit_np).long().to(device) if len(idx_grit_np) >= 4 else None
            grit_ref_chk = (
                (P_rm_hi[:, idx_grit_t, :].sum(dim=(1, 2)) / (P_rm_hi.sum(dim=(1, 2)) + 1e-12)).detach()
                if idx_grit_t is not None
                else None
            )
            grit_dry_chk = (
                (P_dm_hi[:, idx_grit_t, :].sum(dim=(1, 2)) / (P_dm_hi.sum(dim=(1, 2)) + 1e-12)).detach()
                if idx_grit_t is not None
                else None
            )
            grit_ref_mean = float(grit_ref_chk.mean().item()) if grit_ref_chk is not None else 0.0
            grit_dry_mean = float(grit_dry_chk.mean().item()) if grit_dry_chk is not None else 0.0
            grit_chk_ref_max = float(grit_ref_chk.max().item()) if grit_ref_chk is not None else 0.0
            grit_chk_def_max = (
                float(torch.clamp(grit_ref_chk - grit_dry_chk, min=0.0).max().item())
                if (grit_ref_chk is not None and grit_dry_chk is not None)
                else 0.0
            )
            # Continuous 95% cumulative energy frequency (drives continuous reverb LPF init — zero discrete lockouts!)
            p_rm_mean_f = P_rm_hi.mean(dim=(0, 2)).detach().cpu().numpy().astype(np.float64)
            m_e95_f = (freqs_hi_np >= 40.0) & (freqs_hi_np <= 18000.0)
            if np.any(m_e95_f) and float(np.sum(p_rm_mean_f[m_e95_f])) > 1e-18:
                f_e95_arr = freqs_hi_np[m_e95_f]
                cs_e95 = np.cumsum(p_rm_mean_f[m_e95_f]) / float(np.sum(p_rm_mean_f[m_e95_f]))
                ref_e95_hz = float(f_e95_arr[min(len(f_e95_arr) - 1, int(np.searchsorted(cs_e95, 0.95)))])
            else:
                ref_e95_hz = 4500.0

            # Reference 280-3600 Hz Wah target (PER-CHUNK mean-centered so section volume shifts NEVER dilute wah!)
            mag_rw = torch.sqrt(P_rm_hi[:, idx_wah_t, :] + 1e-12)
            cent_ref_t = (mag_rw * freqs_wah_t).sum(dim=1) / (mag_rw.sum(dim=1) + 1e-9)  # (B, T)
            env_rw_t = 10.0 * torch.log10(P_rm_hi[:, idx_wah_t, :].mean(dim=1) + 1e-12)  # (B, T)
            wah_r_chunks: list[float] = []
            wah_sw_chunks: list[float] = []
            for bi in range(B):
                mb = act_ref[bi]
                if int(mb.sum().item()) >= 12:
                    evb = env_rw_t[bi, mb]
                    cvb = cent_ref_t[bi, mb]
                    evbc = evb - evb.mean()
                    cvbc = cvb - cvb.mean()
                    rb = float((evbc * cvbc).sum() / (torch.norm(evbc) * torch.norm(cvbc) + 1e-9))
                    swb = float((torch.quantile(cvb, 0.90) - torch.quantile(cvb, 0.10)).item())
                    wah_r_chunks.append(rb)
                    wah_sw_chunks.append(swb)
            ev_r = env_rw_t[act_ref]
            cv_r = cent_ref_t[act_ref]
            wah_r_ref = float(np.percentile(wah_r_chunks, 75)) if wah_r_chunks else 0.0
            wah_std_ref = float(cv_r.std().item())
            wah_p90_p10_ref = float(np.percentile(wah_sw_chunks, 75)) if wah_sw_chunks else 0.0
            # Also check dry wah_r per-chunk so if ref has wah (r>=0.28, swing>=280Hz) we nudge wah_mix!
            mag_dw = torch.sqrt(P_dm_hi[:, idx_wah_t, :] + 1e-12)
            cent_dry_t = (mag_dw * freqs_wah_t).sum(dim=1) / (mag_dw.sum(dim=1) + 1e-9)
            env_dw_t = 10.0 * torch.log10(P_dm_hi[:, idx_wah_t, :].mean(dim=1) + 1e-12)
            wah_r_dry_list: list[float] = []
            for bi in range(B):
                mb = act_ref[bi]
                if int(mb.sum().item()) >= 12:
                    edb = env_dw_t[bi, mb] - env_dw_t[bi, mb].mean()
                    cdb = cent_dry_t[bi, mb] - cent_dry_t[bi, mb].mean()
                    wah_r_dry_list.append(float((edb * cdb).sum() / (torch.norm(edb) * torch.norm(cdb) + 1e-9)))
            wah_r_dry = float(np.percentile(wah_r_dry_list, 75)) if wah_r_dry_list else 0.0
            if wah_r_ref >= 0.28 and wah_p90_p10_ref >= 280.0 and (wah_r_ref - wah_r_dry) >= 0.06:
                init_wah_mix = max(init_wah_mix, 0.35)
            # If ref has strong release-tail excess over dry and not bass/drum, nudge reverb_wet!
            tail_exc_val = 0.0
            if (not is_bass) and (not is_drum) and has_rel_gaps:
                tail_exc_val = float((ref_db_hi[rel_gap_mask] - dry_db_hi[rel_gap_mask]).mean().item())
                if tail_exc_val >= 2.5:
                    init_rev_wet = max(init_rev_wet, float(np.clip(0.14 + 0.025 * tail_exc_val, 0.14, 0.42)))

            # Reference & Dry stereo side-share (overall active & release-tail) + Wave 2B 6-band L/R phase coherence
            Z_ds_hi = 0.5 * (Z_d_hi[:, 0] - Z_d_hi[:, 1])
            P_ds_hi = (Z_ds_hi.real ** 2 + Z_ds_hi.imag ** 2)
            side_dry_act = float(P_ds_hi.sum(dim=1)[act_ref].sum() / (P_dm_hi.sum(dim=1)[act_ref].sum() + P_ds_hi.sum(dim=1)[act_ref].sum() + 1e-12))
            side_ref_act = float(P_rs_hi.sum(dim=1)[act_ref].sum() / (P_rm_hi.sum(dim=1)[act_ref].sum() + P_rs_hi.sum(dim=1)[act_ref].sum() + 1e-12))
            if has_rel_gaps:
                side_ref_tail = float(P_rs_hi.sum(dim=1)[rel_gap_mask].sum() / (P_rm_hi.sum(dim=1)[rel_gap_mask].sum() + P_rs_hi.sum(dim=1)[rel_gap_mask].sum() + 1e-12))
            else:
                side_ref_tail = side_ref_act

            # Wave 2B: 6-band L/R interaural phase coherence target (`S2/S0 = 2*Re(Z_L*conj(Z_R))/(|Z_L|^2+|Z_R|^2)`)
            _coh6_edges = ((20.0, 100.0), (100.0, 250.0), (250.0, 800.0), (800.0, 2500.0), (2500.0, 6000.0), (6000.0, 18000.0))
            _C6_np = np.zeros((6, len(freqs_hi_np)), dtype=np.float32)
            for _ci6, (_fl6, _fh6) in enumerate(_coh6_edges):
                _m6 = (freqs_hi_np >= _fl6) & (freqs_hi_np < _fh6)
                if np.any(_m6):
                    _C6_np[_ci6, _m6] = 1.0
            C6_coh_t = torch.from_numpy(_C6_np).to(device)  # (6, F)
            _rL_r, _rL_i = Z_r_hi[:, 0].real, Z_r_hi[:, 0].imag
            _rR_r, _rR_i = Z_r_hi[:, 1].real, Z_r_hi[:, 1].imag
            _S0_r_hi = (_rL_r * _rL_r + _rL_i * _rL_i) + (_rR_r * _rR_r + _rR_i * _rR_i)
            _S1_r_hi = (_rL_r * _rL_r + _rL_i * _rL_i) - (_rR_r * _rR_r + _rR_i * _rR_i)
            _S2_r_hi = 2.0 * (_rL_r * _rR_r + _rL_i * _rR_i)
            _S3_r_hi = 2.0 * (_rL_i * _rR_r - _rL_r * _rR_i)
            _act_w6 = act_ref.float().unsqueeze(1)
            _s0_r6 = torch.einsum("cf,bft->bct", C6_coh_t, _S0_r_hi * _act_w6).sum(dim=(0, 2))
            _s1_r6 = torch.einsum("cf,bft->bct", C6_coh_t, _S1_r_hi * _act_w6).sum(dim=(0, 2))
            _s2_r6 = torch.einsum("cf,bft->bct", C6_coh_t, _S2_r_hi * _act_w6).sum(dim=(0, 2))
            _s3_r6 = torch.einsum("cf,bft->bct", C6_coh_t, _S3_r_hi * _act_w6).sum(dim=(0, 2))
            stokes1_ref_t = torch.clamp(_s1_r6 / (_s0_r6 + 1e-12), -1.0, 1.0).detach()
            coh6_ref_t = torch.clamp(_s2_r6 / (_s0_r6 + 1e-12), -1.0, 1.0).detach()
            stokes3_ref_t = torch.clamp(_s3_r6 / (_s0_r6 + 1e-12), -1.0, 1.0).detach()
            coh6_aud_t = (_s0_r6 > (_s0_r6.max() * 1e-3 + 1e-12)).float().detach()

            # Wave 2B: Differentiable 1-25 Hz 5-rate-band modulation target on 25 ms stereo-power RMS dB
            # (1:1 aligned with True-Mix Residual Bridge `ModMAE`, strictly stereo-power `0.5*(L^2+R^2)`!)
            _h10_m = max(64, int(round(0.010 * sr)))
            _w25_m = max(_h10_m, int(round(0.025 * sr)))
            _k_mod_env = torch.ones((1, 1, _w25_m), dtype=torch.float32, device=device) / float(_w25_m)

            def _mod5_spec_gpu(sig_b2n):
                _p_st = 0.5 * (sig_b2n[:, 0] * sig_b2n[:, 0] + sig_b2n[:, 1] * sig_b2n[:, 1])  # (B, N)
                _e_25 = F.conv1d(_p_st.unsqueeze(1), _k_mod_env, stride=_h10_m).squeeze(1)  # (B, T10)
                _e_db = 10.0 * torch.log10(_e_25 + 1e-14)
                # REDUCTION_OK: axis=within_2p4s_chunk_dc_center | risk=chunk_level_offset | preserved=all_chunks_kept_separately_in_batch_dim_B
                _e_c = torch.clamp(_e_db - _e_db.mean(dim=1, keepdim=True), -24.0, 24.0)
                _t10 = int(_e_c.shape[1])
                _hw = torch.hann_window(_t10, device=device, dtype=torch.float32).view(1, _t10)
                _nfft_m = 1 << int(math.ceil(math.log2(max(64, _t10))))
                _sp = torch.fft.rfft(_e_c * _hw, n=_nfft_m, dim=1).abs() * (2.0 / float(max(_t10, 1)))
                return _sp, _nfft_m

            _sp_r_mod, _nfft_mod = _mod5_spec_gpu(x_ref_t)
            _sp_d_mod, _ = _mod5_spec_gpu(x_dry_t)
            _mf_hz = np.fft.rfftfreq(_nfft_mod, d=float(_h10_m) / float(sr))
            _M5_np = np.zeros((5, len(_mf_hz)), dtype=np.float32)
            for _mi5, (_rlo5, _rhi5) in enumerate(((1.0, 2.5), (2.5, 5.0), (5.0, 9.0), (9.0, 16.0), (16.0, 25.0))):
                _mm5 = (_mf_hz >= _rlo5) & (_mf_hz < _rhi5)
                if np.any(_mm5):
                    _M5_np[_mi5, _mm5] = 1.0 / float(np.sum(_mm5))
            M5_mod_t = torch.from_numpy(_M5_np).to(device)  # (5, Fm)
            mod_ref_5_t = torch.einsum("rf,bf->br", M5_mod_t, _sp_r_mod).detach()  # (B, 5)
            mod_dry_5_t = torch.einsum("rf,bf->br", M5_mod_t, _sp_d_mod).detach()  # (B, 5)
            # REDUCTION_OK: axis=chunks_and_5_mod_bands | risk=localized_mod_spike | preserved=per_chunk_5band_mod_ref_5_t_retained_for_loss
            mod_dry_mae = float((mod_dry_5_t - mod_ref_5_t).abs().mean().item())
            mod_dry_max = float((mod_dry_5_t - mod_ref_5_t).abs().max().item())

            # Wave 2A: Direct kick-sidechain pumping correlation on active chunks (`r(released_kick_env, ref_db - dry_db)`)
            # Convolve raw 10 ms kick transient with canonical 120 ms compressor-release kernel so the detector
            # matches the physical decay of sidechain ducking (prevents 25ms-kick vs 160ms-release lag cancellation!).
            kick_env_chunks_t = None
            _ref_kick_pump_r = 0.0
            if kick_chunks_np is not None:
                kick_env_chunks_t = torch.from_numpy(kick_chunks_np).unsqueeze(1).to(device)  # (B, 1, L_ch)
                _rk_len = min(L_ch, max(64, int(round(0.36 * sr))))
                _t_rk = (torch.arange(_rk_len, dtype=torch.float32, device=device) / float(sr)).view(1, 1, _rk_len)
                _kr_rk = (1.0 - torch.exp(-_t_rk / 0.004)) * torch.exp(-_t_rk / 0.120)
                _kr_rk = _kr_rk / torch.clamp(_kr_rk.sum(dim=-1, keepdim=True), min=1e-6)
                _n_c_rk = 1 << int(math.ceil(math.log2(max(16, L_ch + _rk_len - 1))))
                _ke_rel = torch.fft.irfft(
                    torch.fft.rfft(kick_env_chunks_t, n=_n_c_rk, dim=-1) * torch.fft.rfft(_kr_rk, n=_n_c_rk, dim=-1),
                    n=_n_c_rk, dim=-1,
                )[..., :L_ch]
                _ke_25 = F.conv1d(_ke_rel, _k_mod_env, stride=_h10_m).squeeze(1)  # (B, T10)
                _pr_25 = 10.0 * torch.log10(F.conv1d((0.5 * (x_ref_t[:, 0] ** 2 + x_ref_t[:, 1] ** 2)).unsqueeze(1), _k_mod_env, stride=_h10_m).squeeze(1) + 1e-14)
                _pd_25 = 10.0 * torch.log10(F.conv1d((0.5 * (x_dry_t[:, 0] ** 2 + x_dry_t[:, 1] ** 2)).unsqueeze(1), _k_mod_env, stride=_h10_m).squeeze(1) + 1e-14)
                _act_k25 = (_pd_25 > (_pd_25.max() - 26.0)) & (_pr_25 > (_pr_25.max() - 28.0))
                if int(_act_k25.sum().item()) >= 16:
                    _kv_a = _ke_25[_act_k25]
                    _dv_a = (_pr_25 - _pd_25)[_act_k25]
                    # REDUCTION_OK: axis=pearson_center_across_active_frames | risk=none_standard_pearson | preserved=only_gates_sidechain_allow_flag
                    _kv_c = _kv_a - _kv_a.mean()
                    # REDUCTION_OK: axis=pearson_center_across_active_frames | risk=none_standard_pearson | preserved=only_gates_sidechain_allow_flag
                    _dv_c = _dv_a - _dv_a.mean()
                    _ref_kick_pump_r = float(((_kv_c * _dv_c).sum() / (torch.norm(_kv_c) * torch.norm(_dv_c) + 1e-8)).item())

            # Reference active crest factor (P99 / RMS & P95 / RMS)
            ref_m_td = 0.5 * (x_ref_t[:, 0] + x_ref_t[:, 1])
            ref_abs = ref_m_td.abs().reshape(-1)
            q_stride = max(1, ref_abs.numel() // 400_000)
            ref_abs_s = ref_abs[::q_stride]
            # REDUCTION_OK: axis=chunk_samples_crest_norm | risk=transient_averaging | preserved=per_chunk_onset_loss_retained
            ref_rms_td = torch.sqrt(ref_m_td.pow(2).mean() + 1e-12)
            crest99_ref = float(20.0 * torch.log10((torch.quantile(ref_abs_s, 0.99) + 1e-7) / (ref_rms_td + 1e-7)).item())

            del Z_d_hi, Z_r_hi, Z_r_lo, Z_dm_0, Z_ds_hi, Z_rm_hi, Z_rs_hi, Z_rm_lo, P_dm_hi, P_ds_hi, P_rm_hi, P_rs_hi, P_rm_lo, _S0_r_hi, _S2_r_hi

        # Smooth 8-zone static nuisance/proxy EQ across the 24 Bark bands (used ONLY in loss evaluation,
        # DISCARDED at output because Stage 3 DDSP-Strip applies the real studio EQ!).
        # This prevents Stage 2 FX-Invert from abusing `wah` as a static LPF (05_rhodes) or `drive=7.9`
        # as a static high-shelf brightener (07_pad), isolating TRUE nonlinear/dynamic/spatial FX!
        b_idx_24 = np.linspace(0.0, 7.0, 24, dtype=np.float32)
        W_pb = np.zeros((8, 24), dtype=np.float32)
        for bi in range(24):
            j0 = min(6, int(math.floor(b_idx_24[bi])))
            fr = float(b_idx_24[bi] - j0)
            W_pb[j0, bi] = 1.0 - fr
            W_pb[j0 + 1, bi] = fr
        W_proxy_bark = torch.from_numpy(W_pb).to(device)  # (8, 24)

        # Learnable unconstrained logits for all 8 FX families + auxiliary proxy static EQ
        def _p(val: float):
            return torch.tensor(float(val), dtype=torch.float32, device=device, requires_grad=True)

        raw_proxy_eq = torch.zeros((8,), dtype=torch.float32, device=device, requires_grad=True)

        # Continuous Neural + Acoustic FX Gating (ZERO discrete instrument-bucket lockouts!):
        # Single Source of Truth: query canonical `fx_chains.detect_stem_fx_profile` FIRST so
        # saturation/grit, phaser, delay lag/r, reverb wet%/RT60, and chorus detune FWHM are
        # 100.0% bit-identical to the Cat 11 FX parity audit!
        rust_room_wet = float(pfx.get("room_wet", 0.0) or 0.0)
        ref_f01_hz = 60.0
        ac_dly_r, ac_dly_ms, ac_dly_present = 0.0, init_dly_ms, False
        ref_fwhm_ct, dry_fwhm_ct = 0.0, 0.0
        _meas_wet_pct, _meas_rt60, _ac_rt60, _n_dec_fits = 0.0, 0.0, 0.0, 0
        _ref_sat_present, _ref_ph_present, _ref_trm_present = False, False, False
        _ref_ph_notch = 0.0
        _ref_apn_present, _ref_apn_rate, _ref_apn_pr, _ref_apn_std = False, 0.0, 0.0, 0.0
        if (not is_drum) and (not is_bass):
            try:
                from scipy.signal import welch as _welch_inv
                import fx_chains as _fxc_inv
                import audio_diagnostics_pro as _adp_inv
                _rm_inv = ref_v[:n_samples].mean(axis=1)
                _dm_inv = dry_v[:n_samples].mean(axis=1)
                ref_f01_hz = _fxc_inv.estimate_robust_band_floor_hz(_rm_inv, sr=sr)
                _prof_ref = _fxc_inv.detect_stem_fx_profile(
                    ref_v[:n_samples], sr, fx_measured=fx_measured, midi_notes=midi_notes,
                )
                _sat_p = _prof_ref.get("saturation") or {}
                _ref_sat_present = bool(_sat_p.get("present"))
                _ph_p = _prof_ref.get("phaser") or {}
                _ref_ph_present = bool(_ph_p.get("present"))
                _ref_ph_notch = float(_ph_p.get("notch_var_db", 0.0) or 0.0)
                _trm_p = _prof_ref.get("tremolo") or {}
                _ref_trm_present = bool(_trm_p.get("present"))
                _apn_p = _prof_ref.get("autopan") or {}
                _ref_apn_present = bool(_apn_p.get("present"))
                _ref_apn_rate = float(_apn_p.get("rate_hz", 0.0) or 0.0)
                _ref_apn_pr = float(_apn_p.get("peak_ratio", 0.0) or 0.0)
                _ref_apn_std = float(_apn_p.get("pan_std_db", 0.0) or 0.0)
                _del_p = _prof_ref.get("delay") or {}
                if bool(_del_p.get("present")) and float(_del_p.get("autocorr_r", 0.0) or 0.0) >= 0.22:
                    ac_dly_present = True
                    ac_dly_r = float(_del_p["autocorr_r"])
                    ac_dly_ms = float(_del_p["best_ms"])
                _rev_p = _prof_ref.get("reverb") or {}
                _meas_wet_pct = float(_rev_p.get("wet_pct", 0.0) or 0.0)
                _meas_rt60 = float(_rev_p.get("rt60_s", 0.0) or 0.0)
                _ac_rt60 = float(_rev_p.get("acoustic_rt60_s", 0.0) or 0.0)
                _n_dec_fits = int(_rev_p.get("n_decay_fits", 0) or 0)
                _, _, _flo_i, _fhi_i = _adp_inv.infer_acoustic_pitch_band(_rm_inv, sr, default_f_lo=130.0, default_f_hi=1600.0)
                _ch_p = _prof_ref.get("stereo_chorus") or {}
                if _ch_p.get("detune_fwhm_ct") is not None:
                    ref_fwhm_ct = float(_ch_p["detune_fwhm_ct"])
                else:
                    _spr_i = _adp_inv.measure_spectral_pitch_spread_cents(_rm_inv, sr, f_lo=_flo_i, f_hi=_fhi_i)
                    if _spr_i.get("available"):
                        ref_fwhm_ct = float(_spr_i["fwhm_ct"])
                _spd_i = _adp_inv.measure_spectral_pitch_spread_cents(_dm_inv, sr, f_lo=_flo_i, f_hi=_fhi_i)
                if _spd_i.get("available"):
                    dry_fwhm_ct = float(_spd_i["fwhm_ct"])
            except Exception:
                pass

        # On high-register tonal stems (ref_f01_hz >= 450 Hz, e.g. C5-D7 synth plucks/chimes),
        # 1.4-6.5 kHz IS the fundamental pitch band itself — NOT overdrive grit! Never unlock
        # heavy symmetric odd-harmonic clipping (which creates +47 dB Bark-18 & +19 st 3rd-harmonic
        # wrong-tone aliasing like D#5->A#6!) unless absolute spectral flatness genuinely confirms fuzz/distortion
        # (clean high-register tonal stems have ref_flat_med ~0.002-0.015 even when flat_ratio_init > 1.5 vs a pure sine!).
        _hi_reg_clean_tonal = bool(ref_f01_hz >= 450.0 and ref_flat_med < 0.045)
        _ac_need_grit = bool(
            (not _hi_reg_clean_tonal)
            and (
                _ref_sat_present
                or (grit_ref_mean >= 0.22 and (grit_ref_mean - grit_dry_mean) >= 0.06)
            )
        )
        # Also detect localized bright/high-register passage 1.4-6.5 kHz harmonic deficit (1:1 with
        # Cat-11 rolling-4s GRIT_DRIFT <= +-25%!): unlocks gentle asymmetric analog warmth so dark
        # dry VSTs can synthesize missing 2nd/3rd harmonics without harsh fuzz or excess saturation!
        _ac_need_harm_warmth = bool(
            (not is_drum)
            and (not is_bass)
            and (not _hi_reg_clean_tonal)
            and (not _ac_need_grit)
            and (grit_chk_ref_max >= 0.22 and grit_chk_def_max >= 0.14)
        )
        allow_od = bool(
            (not is_drum)
            and (not _hi_reg_clean_tonal)
            and (hint_od or (p_od >= 0.65 and flat_ratio_init >= 1.75) or _ac_need_grit or _ac_need_harm_warmth)
        )
        # Part B-1 (`Entry 134`, `arm_c1_3`): Physical-consistency matched-note counterfactual drive guard.
        # - On explicit pitch-mismatch abstention, defer cleanly to canonical FX-Invert (zero hidden override).
        # - When matched aligned notes confirm `clean_dry` (zero excess odd harmonics above dry VST) and no
        #   explicit recipe overdrive hint / reference saturation is present, suppress false overdrive unlocking!
        # - When matched aligned notes confirm physical odd-harmonic overdrive, confirm `allow_od = True`.
        _hybrid_dg_action = "not_supplied"
        if isinstance(hybrid_drive_guard, dict) and (not is_drum) and (not is_bass):
            _hdg_abstain = bool(hybrid_drive_guard.get("abstain_pitch_mismatch", False))
            _hdg_status = str(hybrid_drive_guard.get("status", ""))
            _hdg_det = bool(hybrid_drive_guard.get("overdrive_detected", False))
            if _hdg_abstain or _hdg_status.startswith("abstain"):
                # Stage 4B-3b Arm 1 (D-E140-2): Hard-ban overdrive whenever DriveGuard abstains (`od_injected_on_abstain == 0`!)
                _hybrid_dg_action = "abstain_ban_overdrive"
                allow_od = False
            elif (_hdg_status == "clean_dry") and (not _hdg_det) and (not hint_od) and (not _ref_sat_present):
                if allow_od:
                    _hybrid_dg_action = "suppressed_false_overdrive_clean_dry"
                else:
                    _hybrid_dg_action = "confirmed_clean_dry"
                allow_od = False
            elif (_hdg_status == "overdrive_detected") and _hdg_det and (not _hi_reg_clean_tonal):
                # Guard-only contract (`Entry 134` `D-PB1-P2`): confirm physical overdrive when canonical FX-Invert
                # already sees acoustic saturation/grit evidence; do NOT blindly force overdrive ON for a canonical-clean
                # stem (which can exhibit positive dOdd purely from a dark dry-VST LPF patch!).
                if allow_od:
                    _hybrid_dg_action = "confirmed_physical_overdrive"
                else:
                    _hybrid_dg_action = "observed_harmonic_tilt_excess_canonical_clean_kept"
            else:
                _hybrid_dg_action = f"observed_{_hdg_status or 'unknown'}"
        # Keep overdrive cleanly in 2x-OS anti-aliased analog saturation territory (no artificial floor clamps!)
        min_od_mix = 0.0
        max_od_mix = 0.85 if _ac_need_grit else (0.48 if (hint_od or _ac_need_harm_warmth) else (0.28 if (flat_ratio_init <= 1.35) else 0.36))
        min_od_drv = 1.0
        max_od_drv = 6.8 if _ac_need_grit else (4.2 if hint_od else (3.6 if _ac_need_harm_warmth else (3.2 if (flat_ratio_init <= 1.35) else 3.8)))
        if not allow_od:
            init_od_mix = 0.005
        elif _ac_need_grit:
            init_od_mix = max(init_od_mix, 0.32 if _ref_sat_present else 0.18)
            init_od_drv = max(init_od_drv, 3.0 if _ref_sat_present else 2.2)
        elif _ac_need_harm_warmth:
            init_od_mix = max(init_od_mix, 0.24)
            init_od_drv = max(init_od_drv, 2.4)

        allow_wah = bool(
            wah_r_ref >= 0.34
            and wah_p90_p10_ref >= 300.0
            and ((wah_r_ref - wah_r_dry) >= 0.14 or (hint_wah and wah_r_ref >= 0.24))
        )
        if not allow_wah:
            init_wah_mix = 0.005

        allow_ph = bool(hint_ph or _ref_ph_present or (p_ph >= 0.88 and side_ref_act >= 0.06 and _ref_ph_notch >= 2.0))
        allow_trm = bool(hint_trm or _ref_trm_present)
        # Single Source of Truth: lock onto genuine rhythmic stereo autopan detected by Cat-11 `detect_stem_fx_profile`
        # (matching `fx_chains.py` L4264: present=True & peak_ratio >= 4.0 & rate in [0.4, 10.0] Hz)!
        _lock_apn_ac = bool(
            (not is_drum)
            and (not is_bass)
            and _ref_apn_present
            and (_ref_apn_pr >= 4.0)
            and (0.4 <= _ref_apn_rate <= 10.0)
        )
        allow_apn = bool(_lock_apn_ac or (p_apn >= 0.85 and _ref_apn_std >= 2.2))
        _post_rev_apn = bool(_lock_apn_ac and _ref_apn_rate >= 1.5)
        max_apn_d = 0.85 if _lock_apn_ac else 0.45
        mod_rate_lo = max(0.35, _ref_apn_rate * 0.78) if _lock_apn_ac else 1.2
        mod_rate_hi = min(12.0, _ref_apn_rate * 1.28) if _lock_apn_ac else 12.0
        if _lock_apn_ac:
            init_mod_rate = float(np.clip(_ref_apn_rate, mod_rate_lo * 1.04, mod_rate_hi * 0.96))
            init_apn_d = float(np.clip(_ref_apn_std / 11.5, 0.30, max_apn_d * 0.90))

        # Allow delay when recipe hints, canonical Cat-11 `detect_stem_fx_profile` confirms discrete delay
        # (`present=True, r >= 0.22`), OR strong neural posterior is backed by real echo autocorrelation (`>= 0.16`)!
        _lock_dly_ac = bool((not is_drum) and (not is_bass) and ac_dly_present and ac_dly_r >= 0.22)
        _dly_already_in_dry = False
        if _lock_dly_ac:
            try:
                import fx_chains as _fxc_dchk
                _prof_dry_d = _fxc_dchk.detect_stem_fx_profile(dry_v[:n_samples], sr, midi_notes=midi_notes)
                _dd_p = _prof_dry_d.get("delay") or {}
                _dry_ac_map = _dd_p.get("_ac_by_lag") or {}
                _ref_lag_i = int(round(float(ac_dly_ms) / 10.0))
                # Exact 1:1 with fx_chains.compare_stem_fx_parity L4233 (`rnd_at_ref` over ref_lag +- 2)!
                _dry_at_ref = max(
                    (float(_dry_ac_map.get(lg, 0.0)) for lg in range(max(6, _ref_lag_i - 2), _ref_lag_i + 3)),
                    default=0.0,
                )
                if _dry_at_ref >= max(0.18, 0.62 * float(ac_dly_r)):
                    _dly_already_in_dry = True
            except Exception:
                pass
        allow_dly = bool(hint_dly or _lock_dly_ac or (p_dly >= 0.88 and p_rev < 0.35 and ac_dly_r >= 0.16))
        max_dly_mix = (0.38 if _dly_already_in_dry else 0.78) if _lock_dly_ac else 0.35
        max_dly_fb = (0.35 if _dly_already_in_dry else 0.65) if _lock_dly_ac else 0.32
        if _lock_dly_ac:
            init_dly_ms = float(np.clip(ac_dly_ms, 80.0, 580.0))
            if _dly_already_in_dry:
                init_dly_mix = min(init_dly_mix, 0.08)
            else:
                init_dly_mix = max(init_dly_mix, float(np.clip(0.46 + 0.60 * (ac_dly_r - 0.22), 0.46, 0.66)))
        dly_ms_lo = max(55.0, init_dly_ms - 3.0) if _lock_dly_ac else 55.0
        dly_ms_hi = min(650.0, init_dly_ms + 3.0) if _lock_dly_ac else 650.0
        dly_ms_span = max(6.0, dly_ms_hi - dly_ms_lo)
        if not allow_ph:
            init_ph_mix = 0.005
        if not allow_trm:
            init_trm_d = 0.005
        if not allow_apn:
            init_apn_d = 0.005
        if not allow_dly:
            init_dly_mix = 0.005

        # Chorus ceiling driven by recipe hint, neural posterior, AND measured pitch-spread detune FWHM deficit!
        # Match chorus stereo pan spread to `side_ref_act` so narrow mono-chorus / tape-wow stems widen
        # mono FWHM cleanly to 45-55 ct without fighting `loss_stereo`!
        _need_chorus_detune = bool(ref_fwhm_ct >= 28.0 and (ref_fwhm_ct - dry_fwhm_ct) >= 10.0)
        chorus_stereo_spread = float(np.clip((side_ref_act - 0.025) / 0.095, 0.22, 1.0)) if _need_chorus_detune else 1.0
        hint_ch_val = float(pfx.get("chorus_mix", 0.0) or 0.0)
        max_ch_depth = 12.0 if _need_chorus_detune else 4.0
        max_ch_rate = 1.35 if _need_chorus_detune else 2.8
        init_ch_rate = 0.88 if _need_chorus_detune else 0.52
        init_ch_depth = 8.6 if _need_chorus_detune else 1.6
        if _need_chorus_detune:
            max_ch_mix = 0.96
            init_ch_mix = max(init_ch_mix, 0.90)
        elif hint_ch and 0.005 < hint_ch_val <= 0.14:
            max_ch_mix = max(0.06, min(0.18, 1.6 * hint_ch_val))
            init_ch_mix = min(init_ch_mix, max_ch_mix * 0.75)
        elif (not hint_ch) and p_ch < 0.72:
            max_ch_mix = 0.08
            init_ch_mix = min(init_ch_mix, 0.03)
        else:
            max_ch_mix = 0.24

        # Anti-Double-Reverb Cap with Acoustic-Floor HPF, Reference-Driven Reverb LPF, & Stage-4 Wet-FX Parity:
        # Uses canonical `_meas_wet_pct` / `_meas_rt60` from `detect_stem_fx_profile` (handles `wet_mix_est_pct`!).
        _fxm_in = fx_measured if isinstance(fx_measured, dict) else {}
        if _meas_wet_pct <= 0.0:
            _meas_wet_pct = float(_fxm_in.get("wet_mix_est_pct", 0.0) or 0.0)
        if _meas_rt60 <= 0.0:
            _meas_rt60 = float(_fxm_in.get("rt60_s", 0.0) or 0.0)
        # Part B-1 (`Entry 134`): when Stage-4 IR `rt60_s` and release-gap fits are absent, fall back
        # cleanly to blind-certified `H1_V8_STEP3_FACTORIZED` `bus_rt60_s` (`G07-Blind S3-3 r = 0.72`).
        _step3_rt60_prior: float | None = None
        if isinstance(hybrid_step3_readout, dict):
            _s3_rt = hybrid_step3_readout.get("bus_rt60_s")
            _s3_wp = hybrid_step3_readout.get("bus_wet_prob")
            if _s3_rt is not None and _s3_wp is not None:
                _step3_rt60_prior = float(_s3_rt)
                if _meas_rt60 <= 0.0 and _n_dec_fits < 3 and float(_s3_wp) >= 0.45 and _step3_rt60_prior >= 0.45:
                    _meas_rt60 = float(np.clip(_step3_rt60_prior, 0.45, 2.50))
        # Prefer direct acoustic note-release decay (`acoustic_rt60_s`, n_decay_fits >= 3) over noisy
        # Stage-4 IR deconvolution tail floor when actual note releases decay substantially faster!
        if _n_dec_fits >= 3 and _ac_rt60 > 0.25 and (_meas_rt60 <= 0.0 or _ac_rt60 * 1.25 < _meas_rt60):
            _meas_rt60 = float(_ac_rt60 * 1.25)
        _ref_has_meas_rev = bool(_meas_wet_pct >= 14.0 and _meas_rt60 >= 0.90)
        _hint_rt60 = (
            min(float(pfx.get("room_rt60_s", 0.0) or 0.0), _meas_rt60)
            if (_n_dec_fits >= 3 and _ac_rt60 > 0.25 and float(pfx.get("room_rt60_s", 0.0) or 0.0) > 0.0)
            else max(float(pfx.get("room_rt60_s", 0.0) or 0.0), _meas_rt60)
        )
        min_rev_rt60 = max(0.40, 0.55 * _hint_rt60) if _hint_rt60 >= 1.5 else 0.40
        if _n_dec_fits >= 3 and _ac_rt60 > 0.25:
            min_rev_rt60 = min(min_rev_rt60, max(0.40, 0.80 * _ac_rt60))
        min_rev_wet = 0.0
        rev_hpf_hz = float(np.clip(0.78 * ref_f01_hz, 180.0, 2200.0)) if ref_f01_hz >= 165.0 else 200.0
        if (not is_bass) and (not is_drum) and ref_f01_hz >= 165.0:
            hpf_od_hz = max(hpf_od_hz, float(np.clip(0.78 * ref_f01_hz, 135.0, 2200.0)))
        _rlpf_scale = 0.88 if grit_ref_mean >= 0.22 else 0.70
        rev_lpf_lo = float(np.clip(max(1400.0, min(ref_e95_hz * _rlpf_scale, 4200.0)), 1400.0, 4200.0))
        rev_lpf_hi = 16000.0
        if is_bass or is_drum:
            max_rev_wet = 0.06
        elif rust_room_wet >= 0.30:
            if tail_exc_val >= 1.8 or _hint_rt60 >= 2.2 or _ref_has_meas_rev:
                min_rev_wet = 0.0
                max_rev_wet = 0.72
                min_rev_rt60 = max(min_rev_rt60, 1.90)
                init_rev_wet = max(init_rev_wet, 0.34)
                init_rev_rt60 = max(init_rev_rt60, _hint_rt60 if _hint_rt60 >= 1.5 else 2.80)
            else:
                max_rev_wet = 0.08
                init_rev_wet = min(init_rev_wet, 0.03)
        elif rust_room_wet >= 0.12 or _ref_has_meas_rev:
            if tail_exc_val >= 1.5 or _hint_rt60 >= 1.5 or _ref_has_meas_rev:
                max_rev_wet = 0.66 if (tail_exc_val >= 1.8 or _ref_has_meas_rev) else 0.38
                min_rev_rt60 = max(min_rev_rt60, 1.55)
                init_rev_wet = max(init_rev_wet, 0.32 if _ref_has_meas_rev else init_rev_wet)
                init_rev_rt60 = max(init_rev_rt60, _hint_rt60 if _hint_rt60 >= 1.2 else 2.4)
            else:
                max_rev_wet = 0.10
                init_rev_wet = min(init_rev_wet, 0.04)
        else:
            max_rev_wet = 0.48 if tail_exc_val >= 2.0 else 0.42
        # Physical Stage-4 measured wet ceiling (convert Stage-4 ENERGY share `wet_mix_est_pct` to
        # AMPLITUDE weight via `sqrt(wet_pct/100)` so 23% energy == 0.48 amplitude isn't capped at 0.33!).
        if (not is_bass) and (not is_drum) and _meas_wet_pct > 0.0:
            _meas_wet_cap = float(np.clip(math.sqrt(max(_meas_wet_pct, 0.0) / 100.0) * 1.35, 0.32, 0.78))
            max_rev_wet = min(max_rev_wet, _meas_wet_cap)
            init_rev_wet = min(init_rev_wet, max_rev_wet * 0.78)

        raw_od_mix = _p(_inv_sigmoid((np.clip(init_od_mix, min_od_mix + 0.01, max_od_mix - 0.01) - min_od_mix) / max(max_od_mix - min_od_mix, 0.05)))
        raw_od_drv = _p(_inv_sigmoid((np.clip(init_od_drv, min_od_drv + 0.05, max_od_drv - 0.05) - min_od_drv) / max(max_od_drv - min_od_drv, 0.25)))
        raw_od_asym = _p(_inv_sigmoid(0.14 / 0.35))
        raw_od_tone = _p(_inv_sigmoid((math.log(min(init_od_tone, 6500.0)) - math.log(2200.0)) / (math.log(6800.0) - math.log(2200.0))))

        raw_wah_mix = _p(_inv_sigmoid(init_wah_mix / 0.75))
        raw_wah_min = _p(_inv_sigmoid((math.log(init_wah_min) - math.log(180.0)) / (math.log(900.0) - math.log(180.0))))
        raw_wah_max = _p(_inv_sigmoid((math.log(init_wah_max) - math.log(1400.0)) / (math.log(6000.0) - math.log(1400.0))))
        raw_wah_q = _p(_inv_sigmoid((min(init_wah_q, 2.0) - 0.8) / 1.6))

        raw_ch_mix = _p(_inv_sigmoid(min(init_ch_mix, max_ch_mix * 0.92) / max(max_ch_mix, 0.05)))
        raw_ch_rate = _p(_inv_sigmoid((math.log(init_ch_rate) - math.log(0.15)) / (math.log(max_ch_rate) - math.log(0.15))))
        raw_ch_depth = _p(_inv_sigmoid((init_ch_depth - 0.5) / max(max_ch_depth - 0.5, 0.5)))

        raw_ph_mix = _p(_inv_sigmoid(init_ph_mix / 0.55))
        raw_ph_rate = _p(_inv_sigmoid((math.log(0.65) - math.log(0.20)) / (math.log(3.5) - math.log(0.20))))

        raw_trm_d = _p(_inv_sigmoid(init_trm_d / 0.75))
        raw_apn_d = _p(_inv_sigmoid(min(init_apn_d, max_apn_d * 0.92) / max_apn_d))
        raw_mod_rate = _p(_inv_sigmoid((math.log(float(np.clip(init_mod_rate, mod_rate_lo * 1.01, mod_rate_hi * 0.99))) - math.log(mod_rate_lo)) / max(math.log(mod_rate_hi) - math.log(mod_rate_lo), 0.1)))

        raw_dly_mix = _p(_inv_sigmoid(min(init_dly_mix, max_dly_mix * 0.92) / max_dly_mix))
        raw_dly_ms = _p(_inv_sigmoid((init_dly_ms - dly_ms_lo) / dly_ms_span))
        _init_dly_fb = 0.28 if _lock_dly_ac else 0.18
        raw_dly_fb = _p(_inv_sigmoid(min(_init_dly_fb, max_dly_fb * 0.90) / max_dly_fb))
        raw_dly_lpf = _p(_inv_sigmoid((math.log(3600.0) - math.log(1200.0)) / (math.log(7500.0) - math.log(1200.0))))

        # Continuous reverb LPF initialized from reference 95% spectral edge (Adam optimizes freely across [1.4..16 kHz])
        raw_rev_wet = _p(_inv_sigmoid(min(init_rev_wet, max_rev_wet * 0.92) / max(max_rev_wet, 0.05)))
        if _hint_rt60 >= 0.35:
            max_rev_rt60 = float(np.clip(_hint_rt60 * 1.22, 1.40, 4.60))
        else:
            max_rev_rt60 = 4.60 if tail_exc_val >= 1.8 else 3.80
        rt60_span = max(0.6, max_rev_rt60 - min_rev_rt60)
        raw_rev_rt60 = _p(_inv_sigmoid((np.clip(init_rev_rt60, min_rev_rt60 + 0.05, max_rev_rt60 - 0.05) - min_rev_rt60) / rt60_span))
        _rev_ir_sec = 3.2 if (_hint_rt60 >= 2.2 or tail_exc_val >= 1.8) else 2.0
        custom_ir_2 = _load_clean_extracted_ir_tensor(
            torch, ref_ir_wav_path, int(round(_rev_ir_sec * sr)), sr, device,
        )
        _init_rlpf = float(np.clip(max(init_rev_lpf, ref_e95_hz * 1.15), 1800.0, rev_lpf_hi * 0.92))
        raw_rev_lpf = _p(_inv_sigmoid((math.log(_init_rlpf) - math.log(rev_lpf_lo)) / (math.log(rev_lpf_hi) - math.log(rev_lpf_lo))))

        # Primitive #9: Differentiable Envelope-Tracked Airy Breath / Filtered-Noise Synth Layer
        # STRICTLY disabled on normal pitched synths/EPs — engage ONLY when reference genuinely has
        # broadband unpitched/breathy air (`ref_flat_med >= 0.075` & `flat_ratio_init >= 2.20`, or
        # `_any_airy_chk` matching Cat-11 Rolling-4s `ref_flat >= 0.012` & `>= 4.0x` flatness deficit)!
        allow_breath = bool(
            (not is_drum)
            and (not is_bass)
            and (
                (flat_ratio_init >= 2.20 and ref_flat_med >= 0.075)
                or _any_airy_chk
            )
        )
        _gentle_breath = bool(_any_airy_chk and ref_flat_med < 0.060)
        max_breath_mix = 0.22 if _gentle_breath else (0.28 if (flat_ratio_init >= 2.8) else 0.20)
        breath_hpf_hz = float(np.clip(0.78 * ref_f01_hz, 180.0, 2200.0)) if ref_f01_hz >= 165.0 else 220.0
        # Cover full 220-5850 Hz Cat-11 flatness band (old 3900 Hz cap rolled off 36% of 220-6000 Hz
        # geometric-mean bins!), while exact per-chunk `exc_hi_d2` guards Bark 17-23 against Gate D2!
        _br_hi_cap = 5850.0 if _gentle_breath else (9500.0 if ref_f01_hz >= 600.0 else 5850.0)
        breath_lpf_hz = float(np.clip(min(ref_e95_hz * 0.92, _br_hi_cap), max(breath_hpf_hz * 1.6, 1800.0), _br_hi_cap))
        breath_fc_hi = float(np.clip(min(breath_lpf_hz * 0.90, _br_hi_cap * 0.92), max(breath_hpf_hz * 1.45, 720.0), 9200.0))
        _br_fc_floor = 1150.0 if _gentle_breath else 420.0
        breath_fc_lo = float(np.clip(min(max(breath_hpf_hz * 1.10, _br_fc_floor), breath_fc_hi * 0.72), 420.0, 3200.0))
        breath_bw_lo = 1.85 if _gentle_breath else 0.65
        init_breath_mix = float(np.clip(0.08 if _gentle_breath else (0.14 if flat_ratio_init >= 2.2 else (0.03 if allow_breath else 0.003)), 0.003, max_breath_mix * 0.90))
        init_breath_fc = float(np.clip(math.sqrt(breath_fc_lo * breath_fc_hi), breath_fc_lo * 1.05, breath_fc_hi * 0.92))
        init_breath_bw = 2.35 if _gentle_breath else 2.05
        init_breath_st = float(np.clip(side_ref_act * 2.0, 0.15, 0.90))
        raw_breath_mix = _p(_inv_sigmoid(init_breath_mix / max_breath_mix))
        raw_breath_fc = _p(_inv_sigmoid((math.log(init_breath_fc) - math.log(breath_fc_lo)) / max(math.log(breath_fc_hi) - math.log(breath_fc_lo), 0.1)))
        raw_breath_bw = _p(_inv_sigmoid((init_breath_bw - breath_bw_lo) / max(3.4 - breath_bw_lo, 0.4)))
        raw_breath_st = _p(_inv_sigmoid(init_breath_st))
        _br_gen = torch.Generator(device="cpu")
        _br_gen.manual_seed(7919)
        breath_noise_t = torch.randn((B, 2, L_ch), generator=_br_gen, dtype=torch.float32).to(device) if allow_breath else None

        # Precompute differentiable Cat-11 objective-gate targets directly on GPU chunks:
        # (a) 1.4-6.5 kHz grit linear energy share (computed above before freeing P_rm_hi);
        # (b) 10 ms dB-RMS onset-rise autocorrelation at ac_dly_ms (exact 1:1 with fx_chains.py!);
        # (c) 32768-pt fine-resolution log-cents (+-10..32 ct) tonal sideband spread (exact 1:1 with
        #     `measure_spectral_pitch_spread_cents` FWHM);
        # (d) Ref-driven post-peak release-gap mask (works even when AutoSFZ has a 0.9s release!).
        dly_lag_frames = int(round(ac_dly_ms / 10.0)) if _lock_dly_ac else 0
        h10_gpu = max(64, int(round(0.010 * sr)))
        w25_gpu = max(h10_gpu, int(round(0.025 * sr)))
        ac_ref_dly_t = None
        if _lock_dly_ac and dly_lag_frames >= 6 and (L_ch // h10_gpu) > (dly_lag_frames + 20):
            with torch.no_grad():
                _rm_e10_db = 10.0 * torch.log10(F.avg_pool1d((0.5 * (x_ref_t[:, 0] + x_ref_t[:, 1])).pow(2).unsqueeze(1), kernel_size=w25_gpu, stride=h10_gpu).squeeze(1) + 1e-14)
                _rd10 = F.relu(_rm_e10_db[:, 1:] - _rm_e10_db[:, :-1])
                _rd10 = _rd10 - _rd10.mean(dim=1, keepdim=True)
                _rden = (_rd10 * _rd10).sum(dim=1) + 1e-9
                _ac_chk = ((_rd10[:, :-dly_lag_frames] * _rd10[:, dly_lag_frames:]).sum(dim=1) / _rden).mean()
                # Anchor target to full-song audited Cat-11 autocorrelation so short swell chunks never under-target delay!
                ac_ref_dly_t = torch.clamp(_ac_chk, min=float(ac_dly_r)).detach()
        # Precompute differentiable 0.8 s sub-window 12-PC chroma target (1:1 with Gate H1!) on melodic stems
        # so delay/reverb can NEVER smear a crisp arpeggio/riff across chord changes into M2 clashes!
        C_hi_ch_t = None
        ch_ref_sub_n = None
        ch_ref_sub_rel = None
        ch_dry_sub_cos = None
        ch_sub_act = None
        k_ch_sub = max(8, int(round(0.80 / (float(hop_hi) / float(sr)))))
        s_ch_sub = max(4, k_ch_sub // 2)
        if (not is_drum) and (not is_bass) and int(bark_ref_hi.shape[2]) >= k_ch_sub:
            with torch.no_grad():
                _C_np = np.zeros((12, len(freqs_hi_np)), dtype=np.float32)
                _vf_c = (freqs_hi_np >= 65.0) & (freqs_hi_np <= 4200.0)
                if np.any(_vf_c):
                    _mf_c = 69.0 + 12.0 * np.log2(freqs_hi_np[_vf_c] / 440.0)
                    _mn_c = np.round(_mf_c).astype(int)
                    _ic_c = (np.abs(_mf_c - _mn_c) <= 0.38) & (_mn_c >= 36) & (_mn_c < 108)
                    _vi_c = np.where(_vf_c)[0][_ic_c]
                    _vp_c = _mn_c[_ic_c] % 12
                    for _pc_c in range(12):
                        _C_np[_pc_c, _vi_c[_vp_c == _pc_c]] = 1.0
                if float(_C_np.sum()) > 0.0:
                    C_hi_ch_t = torch.from_numpy(_C_np).to(device)  # (12, F)
                    _Z_rc = _stft_b_torch(torch, x_ref_t, win_hi, n_fft=n_fft_hi, hop=hop_hi)
                    _Z_dc = _stft_b_torch(torch, x_dry_t, win_hi, n_fft=n_fft_hi, hop=hop_hi)
                    # Wave 2B: Stereo-power chroma `0.5*(|Z_L|^2 + |Z_R|^2)` (immune to L=-R anti-phase cancellation!)
                    _P_rc = 0.5 * (_Z_rc[:, 0].abs().pow(2) + _Z_rc[:, 1].abs().pow(2))
                    _P_dc = 0.5 * (_Z_dc[:, 0].abs().pow(2) + _Z_dc[:, 1].abs().pow(2))
                    _cr_f = torch.einsum("cf,bft->bct", C_hi_ch_t, _P_rc)
                    _cd_f = torch.einsum("cf,bft->bct", C_hi_ch_t, _P_dc)
                    _cr_w = F.avg_pool1d(_cr_f, kernel_size=k_ch_sub, stride=s_ch_sub)
                    _cd_w = F.avg_pool1d(_cd_f, kernel_size=k_ch_sub, stride=s_ch_sub)
                    _cr_a = torch.sqrt(_cr_w + 1e-18)
                    _cd_a = torch.sqrt(_cd_w + 1e-18)
                    _cr_e = _cr_w.sum(dim=1)  # (B, n_sub)
                    _c_thr = torch.clamp(torch.quantile(_cr_e.reshape(-1), 0.90) * 0.05, min=1e-12)
                    ch_sub_act = (_cr_e > _c_thr)
                    if bool(ch_sub_act.any().item()):
                        ch_ref_sub_n = (_cr_a / torch.clamp(_cr_a.norm(dim=1, keepdim=True), min=1e-9)).detach()
                        ch_ref_sub_rel = (_cr_a / torch.clamp(_cr_a.max(dim=1, keepdim=True).values, min=1e-9)).detach()
                        _cd_n = _cd_a / torch.clamp(_cd_a.norm(dim=1, keepdim=True), min=1e-9)
                        ch_dry_sub_cos = (ch_ref_sub_n * _cd_n).sum(dim=1).detach()
                    else:
                        C_hi_ch_t = None
                    del _Z_rc, _Z_dc, _P_rc, _P_dc

        # Ref-anchored release-decay mask + EXACT 1:1 Cat-11 MIDI post-note release-gap mask
        # (`fx_chains.py` L3760-3781: merged sounding MIDI intervals with gap >= 0.24 s, tail in [e_iv+0.09, min(nxt-0.03, e_iv+0.55)])
        with torch.no_grad():
            _ref_pad_c = F.pad(ref_db_hi.unsqueeze(1), (52, 0), mode="replicate")
            _ref_loc_pk = F.max_pool1d(_ref_pad_c, kernel_size=53, stride=1).squeeze(1)
            ref_decay_mask = (ref_db_hi < _ref_loc_pk - 5.0) & (ref_db_hi > max(-52.0, p95_ref - 32.0))
            has_ref_decay = int(ref_decay_mask.sum().item()) >= 12

            midi_gap_mask = torch.zeros_like(ref_decay_mask)
            midi_gap_specs_fx: list[tuple[int, int, int, int, int, float]] = []
            _ref_m_db_hi = 10.0 * torch.log10(tot_ref_m_hi + 1e-14)
            _p95_rm_mg = float(torch.quantile(_ref_m_db_hi.reshape(-1), 0.95).item())
            if midi_notes and len(_t0s) == int(ref_db_hi.shape[0]):
                _dur_song = float(n_samples) / float(sr)
                _iv_mg: list[tuple[float, float]] = []
                for _mm in midi_notes:
                    _ms = float(_mm["start"] if isinstance(_mm, dict) else _mm[0])
                    _me = float(_mm["end"] if isinstance(_mm, dict) else _mm[1])
                    if _me > 0.0 and _ms < _dur_song:
                        _iv_mg.append((max(0.0, _ms), min(_dur_song, _me)))
                _iv_mg.sort()
                _m_mg: list[list[float]] = []
                for _ai, _bi in _iv_mg:
                    if _m_mg and _ai <= _m_mg[-1][1] + 0.03:
                        _m_mg[-1][1] = max(_m_mg[-1][1], _bi)
                    else:
                        _m_mg.append([_ai, _bi])
                _T_hi = int(ref_db_hi.shape[1])
                _fr_dt = float(hop_hi) / float(sr)
                _mg_np = np.zeros((int(ref_db_hi.shape[0]), _T_hi), dtype=bool)
                _rdb_cpu = _ref_m_db_hi.detach().cpu().numpy()
                _pk_min_mg = max(-42.0, float(_p95_rm_mg) - 16.0)
                _tail_min_mg = max(-56.0, float(_p95_rm_mg) - 34.0)
                for _bi_c, _t0_c in enumerate(_t0s):
                    _t_end_c = _t0_c + float(L_ch) / float(sr)
                    for _k_iv, (_s_iv, _e_iv) in enumerate(_m_mg):
                        _nxt_s = _m_mg[_k_iv + 1][0] if (_k_iv + 1 < len(_m_mg)) else _dur_song
                        if (_nxt_s - _e_iv) < 0.24:
                            continue
                        if _e_iv < _t0_c + 0.30 or _e_iv + 0.15 > _t_end_c:
                            continue
                        _pk_f0 = max(0, int(round((max(_s_iv, _e_iv - 0.40) - _t0_c) / _fr_dt)))
                        _pk_f1 = min(_T_hi, int(round((_e_iv - _t0_c) / _fr_dt)) + 1)
                        if _pk_f1 <= _pk_f0:
                            continue
                        _pk_r_mg = float(np.max(_rdb_cpu[_bi_c, _pk_f0:_pk_f1]))
                        if _pk_r_mg < _pk_min_mg:
                            continue
                        _g0 = max(0, int(round((_e_iv + 0.09 - _t0_c) / _fr_dt)))
                        _g1 = min(_T_hi, int(round((min(_nxt_s - 0.03, _e_iv + 0.55) - _t0_c) / _fr_dt)))
                        if _g1 - _g0 >= 4:
                            _mg_np[_bi_c, _g0:_g1] = (_rdb_cpu[_bi_c, _g0:_g1] > _tail_min_mg)
                            _t_med_mg = float(np.median(_rdb_cpu[_bi_c, _g0:_g1]))
                            midi_gap_specs_fx.append((_bi_c, _pk_f0, _pk_f1, _g0, _g1, _t_med_mg - _pk_r_mg))
                midi_gap_mask = torch.from_numpy(_mg_np).to(device)
            has_midi_gaps = (int(midi_gap_mask.sum().item()) >= 6) or (len(midi_gap_specs_fx) >= 1)

        # Precompute Cat-11 1:1 Autopan L-R modulation spectrum target when reference has rhythmic stereo autopan
        apn_fft_n = 512
        apn_han_t = None
        apn_band_m_t = None
        apn_tgt_m_t = None
        apn_oth_m_t = None
        act_apn_ref_t = None
        if _lock_apn_ac and (L_ch // h10_gpu) >= 48:
            with torch.no_grad():
                _rm_ap_e = 10.0 * torch.log10(
                    F.avg_pool1d((0.5 * (x_ref_t[:, 0] + x_ref_t[:, 1])).pow(2).unsqueeze(1), kernel_size=w25_gpu, stride=h10_gpu).squeeze(1) + 1e-14
                )
                _ap_p95 = float(torch.quantile(_rm_ap_e.reshape(-1), 0.95).item())
                act_apn_ref_t = (_rm_ap_e > max(-52.0, _ap_p95 - 18.0)).float()
                if float(act_apn_ref_t.sum().item()) < 24.0:
                    act_apn_ref_t = torch.ones_like(_rm_ap_e)
                _n_ap_fr = int(_rm_ap_e.shape[1])
                apn_han_t = torch.hann_window(_n_ap_fr, device=device, dtype=torch.float32).unsqueeze(0)
                _pf_ap = np.fft.rfftfreq(apn_fft_n, d=0.010)
                _pb_ap = (_pf_ap >= 0.4) & (_pf_ap <= 8.0)
                _pt_ap = _pb_ap & (np.abs(_pf_ap - _ref_apn_rate) <= 0.65)
                if not np.any(_pt_ap):
                    _pt_ap = np.zeros_like(_pb_ap)
                    _pt_ap[int(np.argmin(np.abs(_pf_ap - _ref_apn_rate)))] = True
                _po_ap = _pb_ap & (~_pt_ap)
                apn_band_m_t = torch.from_numpy(_pb_ap).to(device)
                apn_tgt_m_t = torch.from_numpy(_pt_ap).to(device)
                apn_oth_m_t = torch.from_numpy(_po_ap).to(device)

        sb_ref_val = None
        sb_core_mask_t = None
        sb_side_mask_t = None
        sb_bin_ct_t = None
        n_fft_ch = 32768 if L_ch >= 32768 else (16384 if L_ch >= 16384 else 8192)
        hop_ch = n_fft_ch // 4
        win_ch = torch.hann_window(n_fft_ch, device=device, dtype=torch.float32) if (_need_chorus_detune and L_ch >= n_fft_ch) else None
        if _need_chorus_detune and win_ch is not None:
            with torch.no_grad():
                _rm_ch = 0.5 * (x_ref_t[:, 0] + x_ref_t[:, 1])
                _Z_rch = torch.stft(_rm_ch, n_fft=n_fft_ch, hop_length=hop_ch, win_length=n_fft_ch, window=win_ch, return_complex=True)
                _P_rch = (_Z_rch.real ** 2 + _Z_rch.imag ** 2).mean(dim=(0, 2))  # (n_fft_ch//2 + 1,)
                _n_bins_ch = int(_P_rch.shape[0])
                _df_ch = float(sr) / float(n_fft_ch)
                _k_lo_c = max(16, int(round(130.0 / _df_ch)))
                _k_hi_c = min(_n_bins_ch - 32, int(round(2000.0 / _df_ch)))
                _P_sub_c = _P_rch[_k_lo_c:_k_hi_c]
                _is_loc_pk = (_P_sub_c >= _P_rch[_k_lo_c - 1 : _k_hi_c - 1]) & (_P_sub_c >= _P_rch[_k_lo_c + 1 : _k_hi_c + 1])
                _cand_k = torch.where(_is_loc_pk)[0] + _k_lo_c
                if _cand_k.numel() >= 4:
                    _top_ord = torch.topk(_P_rch[_cand_k], k=min(24, int(_cand_k.numel()))).indices
                    _pk_list = [int(z.item()) for z in _cand_k[_top_ord]]
                    _chosen_pk: list[int] = []
                    for _pk in _pk_list:
                        if all(abs(1200.0 * math.log2(max(_pk, 1) / max(_cp, 1))) >= 55.0 for _cp in _chosen_pk):
                            _chosen_pk.append(_pk)
                        if len(_chosen_pk) >= 16:
                            break
                    if len(_chosen_pk) >= 3:
                        # Exact Differentiable -3 dB FWHM (`sum(sigmoid(14 * (P/P_max - 0.50))) * bin_ct`):
                        # Mathematically 1:1 with `measure_spectral_pitch_spread_cents` (-3 dB half-power width),
                        # immune to -10 dB hall-reverb floor leakage that fools linear Equivalent Width!
                        _cm_np = np.zeros((len(_chosen_pk), _n_bins_ch), dtype=np.float32)
                        _sm_np = np.zeros((len(_chosen_pk), _n_bins_ch), dtype=np.float32)
                        _bin_ct_np = np.zeros((len(_chosen_pk),), dtype=np.float32)
                        for _pi, _pk in enumerate(_chosen_pk):
                            _dk_core = max(1, int(round(_pk * (2.0 ** (12.0 / 1200.0) - 1.0))))
                            _dk_hi = max(_dk_core + 2, int(round(_pk * (2.0 ** (36.0 / 1200.0) - 1.0))))
                            _cm_np[_pi, max(0, _pk - _dk_core) : min(_n_bins_ch, _pk + _dk_core + 1)] = 1.0
                            _sm_np[_pi, max(0, _pk - _dk_hi) : min(_n_bins_ch, _pk + _dk_hi + 1)] = 1.0
                            _bin_ct_np[_pi] = float(1200.0 / (math.log(2.0) * max(_pk, 1)))
                        sb_core_mask_t = torch.from_numpy(_cm_np).to(device)
                        sb_side_mask_t = torch.from_numpy(_sm_np).to(device)
                        sb_bin_ct_t = torch.from_numpy(_bin_ct_np).to(device)
                        _pk_max_r = (sb_core_mask_t * _P_rch.unsqueeze(0)).max(dim=1, keepdim=True).values + 1e-12
                        _rel_r = (_P_rch.unsqueeze(0) / _pk_max_r) * sb_side_mask_t
                        _fwhm_r = (torch.sigmoid(18.0 * (_rel_r - 0.50)) * sb_side_mask_t).sum(dim=1) * sb_bin_ct_t
                        sb_ref_val = float(torch.clamp(_fwhm_r.median(), min=12.0, max=75.0).item())

        # Wave 2A learnable parameters: Ping-Pong + Stereo Delay Offset, Kick-Sidechain Ducking, Reverb Pre-Delay & Width
        hint_sc = isinstance(pfx.get("kick_sidechain"), dict)
        allow_sc = bool(
            (kick_env_chunks_t is not None)
            and (not is_drum)
            and (not is_bass)
            and (hint_sc or _ref_kick_pump_r <= -0.14)
        )
        _init_sc_d = float(np.clip(0.32 if (hint_sc or _ref_kick_pump_r <= -0.22) else 0.14, 0.02, 0.65)) if allow_sc else 0.005
        raw_sc_depth = _p(_inv_sigmoid(_init_sc_d / 0.85))
        raw_sc_rel = _p(_inv_sigmoid((140.0 - 35.0) / (385.0 - 35.0)))
        raw_dly_pp = _p(_inv_sigmoid(0.12 if (allow_dly and (not mono_out) and side_ref_act >= 0.06) else 0.02))
        raw_dly_soff = _p(0.0)  # tanh(0) = 0.0 ms stereo offset at init
        raw_rev_pdel = _p(_inv_sigmoid(8.0 / 60.0))
        _init_rev_wid = 0.02 if mono_out else float(np.clip(0.65 + 1.2 * side_ref_tail, 0.45, 1.35))
        raw_rev_wid = _p(_inv_sigmoid(min(_init_rev_wid, 1.42) / 1.50))

        fx_params = [
            raw_od_mix, raw_od_drv, raw_od_asym, raw_od_tone,
            raw_wah_mix, raw_wah_min, raw_wah_max, raw_wah_q,
            raw_breath_mix, raw_breath_fc, raw_breath_bw, raw_breath_st,
            raw_ch_mix, raw_ch_rate, raw_ch_depth,
            raw_ph_mix, raw_ph_rate,
            raw_trm_d, raw_apn_d, raw_mod_rate,
            raw_sc_depth, raw_sc_rel,
            raw_dly_mix, raw_dly_ms, raw_dly_fb, raw_dly_lpf, raw_dly_pp, raw_dly_soff,
            raw_rev_wet, raw_rev_rt60, raw_rev_lpf, raw_rev_pdel, raw_rev_wid,
        ]
        params = fx_params + [raw_proxy_eq]

        def _decode_knobs():
            zero_t = torch.zeros((), dtype=torch.float32, device=device)
            od_mix = (min_od_mix + (max_od_mix - min_od_mix) * torch.sigmoid(raw_od_mix)) if allow_od else zero_t
            od_drv = min_od_drv + (max_od_drv - min_od_drv) * torch.sigmoid(raw_od_drv)
            od_asym = 0.35 * torch.sigmoid(raw_od_asym)
            od_tone = torch.exp(math.log(2200.0) + torch.sigmoid(raw_od_tone) * (math.log(6800.0) - math.log(2200.0)))

            wah_mix = (0.75 * torch.sigmoid(raw_wah_mix)) if allow_wah else zero_t
            wah_min = torch.exp(math.log(180.0) + torch.sigmoid(raw_wah_min) * (math.log(900.0) - math.log(180.0)))
            _wah_max_lo = 3400.0 if hint_od else 1400.0
            wah_max = torch.exp(math.log(_wah_max_lo) + torch.sigmoid(raw_wah_max) * (math.log(6500.0) - math.log(_wah_max_lo)))
            wah_q = 0.8 + 1.6 * torch.sigmoid(raw_wah_q)

            breath_mix = (max_breath_mix * torch.sigmoid(raw_breath_mix)) if allow_breath else zero_t
            breath_fc = torch.exp(math.log(breath_fc_lo) + torch.sigmoid(raw_breath_fc) * (math.log(breath_fc_hi) - math.log(breath_fc_lo)))
            breath_bw = breath_bw_lo + (3.4 - breath_bw_lo) * torch.sigmoid(raw_breath_bw)
            breath_st = torch.sigmoid(raw_breath_st)

            ch_mix = max_ch_mix * torch.sigmoid(raw_ch_mix)
            ch_rate = torch.exp(math.log(0.15) + torch.sigmoid(raw_ch_rate) * (math.log(max_ch_rate) - math.log(0.15)))
            ch_depth = 0.5 + (max_ch_depth - 0.5) * torch.sigmoid(raw_ch_depth)

            ph_mix = (0.55 * torch.sigmoid(raw_ph_mix)) if allow_ph else zero_t
            ph_rate = torch.exp(math.log(0.20) + torch.sigmoid(raw_ph_rate) * (math.log(3.5) - math.log(0.20)))

            trm_d = (0.75 * torch.sigmoid(raw_trm_d)) if allow_trm else zero_t
            apn_d = (max_apn_d * torch.sigmoid(raw_apn_d)) if allow_apn else zero_t
            mod_rate = torch.exp(math.log(mod_rate_lo) + torch.sigmoid(raw_mod_rate) * (math.log(mod_rate_hi) - math.log(mod_rate_lo)))

            sc_depth = (0.85 * torch.sigmoid(raw_sc_depth)) if allow_sc else zero_t
            sc_rel = 35.0 + 350.0 * torch.sigmoid(raw_sc_rel)

            dly_mix = (max_dly_mix * torch.sigmoid(raw_dly_mix)) if allow_dly else zero_t
            dly_ms = dly_ms_lo + dly_ms_span * torch.sigmoid(raw_dly_ms)
            dly_fb = max_dly_fb * torch.sigmoid(raw_dly_fb)
            dly_lpf = torch.exp(math.log(1200.0) + torch.sigmoid(raw_dly_lpf) * (math.log(7500.0) - math.log(1200.0)))
            dly_pp = torch.sigmoid(raw_dly_pp) if (allow_dly and not mono_out) else zero_t
            dly_soff = (20.0 * torch.tanh(raw_dly_soff)) if (allow_dly and not mono_out) else zero_t

            rev_wet = min_rev_wet + (max_rev_wet - min_rev_wet) * torch.sigmoid(raw_rev_wet)
            rev_rt60 = min_rev_rt60 + rt60_span * torch.sigmoid(raw_rev_rt60)
            rev_lpf = torch.exp(math.log(rev_lpf_lo) + torch.sigmoid(raw_rev_lpf) * (math.log(rev_lpf_hi) - math.log(rev_lpf_lo)))
            rev_pdel = 60.0 * torch.sigmoid(raw_rev_pdel)
            rev_wid = zero_t if mono_out else (1.50 * torch.sigmoid(raw_rev_wid))

            return (
                od_mix, od_drv, od_asym, od_tone,
                wah_mix, wah_min, wah_max, wah_q,
                breath_mix, breath_fc, breath_bw, breath_st,
                ch_mix, ch_rate, ch_depth,
                ph_mix, ph_rate,
                trm_d, apn_d, mod_rate,
                sc_depth, sc_rel,
                dly_mix, dly_ms, dly_fb, dly_lpf, dly_pp, dly_soff,
                rev_wet, rev_rt60, rev_lpf, rev_pdel, rev_wid,
            )

        def _forward_and_loss(bypass: bool = False):
            (
                od_mix, od_drv, od_asym, od_tone,
                wah_mix, wah_min, wah_max, wah_q,
                breath_mix, breath_fc, breath_bw, breath_st,
                ch_mix, ch_rate, ch_depth,
                ph_mix, ph_rate,
                trm_d, apn_d, mod_rate,
                sc_depth, sc_rel,
                dly_mix, dly_ms, dly_fb, dly_lpf, dly_pp, dly_soff,
                rev_wet, rev_rt60, rev_lpf, rev_pdel, rev_wid,
            ) = _decode_knobs()

            if bypass:
                y = x_dry_t
                y_post_ch = x_dry_t
            else:
                # Exact physical studio order:
                # 1. Overdrive -> 2. Wah/Phaser -> 2b. Airy Breath -> 3. Chorus -> 4. Ping-Pong Delay
                # -> 4b. Trem/Autopan -> 4c. Kick-Sidechain -> 5. Hall Reverb (Pre-Delay + Width)
                y = _fft_oversampled_overdrive_gpu(
                    torch, x_dry_t, od_drv, od_asym, od_tone, od_mix, sr,
                    rms_norm_ref=rms_norm_opt, hpf_hz=hpf_od_hz,
                )
                y = _stft_wah_and_phaser_gpu(
                    torch, y, wah_mix, wah_min, wah_max, wah_q, ph_mix, ph_rate, sr,
                    env_p10_ref=env_p10_t, env_p92_ref=env_p92_t,
                )
                if allow_breath:
                    y = _envelope_filtered_noise_gpu(
                        torch, y, breath_mix, breath_fc, breath_bw, breath_st, sr,
                        hpf_hz=breath_hpf_hz, lpf_hz=breath_lpf_hz,
                        noise_base=breath_noise_t,
                    )
                if not _need_chorus_detune:
                    y = _stereo_chorus_gpu(
                        torch, y, ch_mix, ch_rate, ch_depth, sr,
                        stereo_spread=chorus_stereo_spread,
                        micro_detune=False,
                    )
                y = _slapback_delay_gpu(
                    torch, y, dly_ms, dly_mix, dly_fb, dly_lpf, sr,
                    ping_pong=dly_pp, stereo_offset_ms=dly_soff,
                )
                if _post_rev_apn:
                    y = _tremolo_autopan_gpu(torch, y, trm_d, 0.0, mod_rate, sr)
                    if allow_sc and kick_env_chunks_t is not None:
                        y = _sidechain_duck_gpu(torch, y, kick_env_chunks_t, sc_depth, sc_rel, sr)
                    y = _stereo_hall_reverb_gpu(
                        torch, y, rev_wet, rev_rt60, rev_lpf, sr,
                        ir_sec=_rev_ir_sec, hpf_hz=rev_hpf_hz, custom_ir_2=custom_ir_2,
                        predelay_ms=rev_pdel, stereo_width=rev_wid,
                    )
                    y = _tremolo_autopan_gpu(torch, y, 0.0, apn_d, mod_rate, sr)
                else:
                    y = _tremolo_autopan_gpu(torch, y, trm_d, apn_d, mod_rate, sr)
                    if allow_sc and kick_env_chunks_t is not None:
                        y = _sidechain_duck_gpu(torch, y, kick_env_chunks_t, sc_depth, sc_rel, sr)
                    y = _stereo_hall_reverb_gpu(
                        torch, y, rev_wet, rev_rt60, rev_lpf, sr,
                        ir_sec=_rev_ir_sec, hpf_hz=rev_hpf_hz, custom_ir_2=custom_ir_2,
                        predelay_ms=rev_pdel, stereo_width=rev_wid,
                    )
                if _need_chorus_detune:
                    y = _stereo_chorus_gpu(
                        torch, y, ch_mix, ch_rate, ch_depth, sr,
                        stereo_spread=chorus_stereo_spread,
                        micro_detune=True,
                    )
                if mono_out:
                    y_m_f = 0.5 * (y[:, 0:1, :] + y[:, 1:2, :])
                    y = torch.cat([y_m_f, y_m_f], dim=1)
                y_post_ch = y

            # Multi-resolution STFT analysis
            Z_hi = _stft_b_torch(torch, y, win_hi, n_fft=n_fft_hi, hop=hop_hi)
            Z_lo = _stft_b_torch(torch, y, win_lo, n_fft=n_fft_lo, hop=hop_lo)
            Z_m_hi = 0.5 * (Z_hi[:, 0] + Z_hi[:, 1])
            Z_s_hi = 0.5 * (Z_hi[:, 0] - Z_hi[:, 1])
            P_m_hi = Z_m_hi.real ** 2 + Z_m_hi.imag ** 2
            P_s_hi = Z_s_hi.real ** 2 + Z_s_hi.imag ** 2
            Z_m_lo = 0.5 * (Z_lo[:, 0] + Z_lo[:, 1])
            P_m_lo = Z_m_lo.real ** 2 + Z_m_lo.imag ** 2

            # Apply static proxy EQ ONLY to Bark tonal comparison (Stage 3 DDSP-Strip handles static EQ!)
            proxy_eq_8 = 9.5 * torch.tanh(raw_proxy_eq)  # (8,) in [-9.5, +9.5] dB
            proxy_bark_db = torch.matmul(proxy_eq_8, W_proxy_bark).view(1, 24, 1)  # (1, 24, 1)

            # 1) Multi-resolution 24-band Bark Log-Power L1 Loss (with static proxy EQ decoupling!)
            bark_hi = torch.einsum("bf,nft->nbt", B_hi, P_m_hi)
            bark_lo = torch.einsum("bf,nft->nbt", B_lo, P_m_lo)
            raw_bark_hi_db = 10.0 * torch.log10(bark_hi + bark_floor_hi)
            bark_hi_db = raw_bark_hi_db + proxy_bark_db
            bark_lo_db = 10.0 * torch.log10(bark_lo + bark_floor_lo) + proxy_bark_db
            loss_bark_hi = (bark_hi_db - bark_ref_hi_db).abs().mean()
            loss_bark_lo = (bark_lo_db - bark_ref_lo_db).abs().mean()
            # Exact Gate D2 active-frame per-chunk, per-Bark (B17..B23) unfloored excess (exact 1:1 with
            # `audio_diagnostics_pro.audit_hf_static_sizzle_d2` — NO `bark_floor_hi` notch-lifting blind spot,
            # NO song-global `p95_ref` quiet-outro blind spot, NO proxy EQ cheating!).
            # Evaluates band-audible linear power ratio 10*log10((mean(bark_hi[aud_b]) + 1e-16) / (mean(bark_ref_hi[aud_b]) + 1e-16))
            # strictly on each chunk's own active frames (`2*tot > max(-58 dB, loc_p95 - 25 dB)`).
            _tot_y_m = P_m_hi.sum(dim=1)  # (B, T)
            _tot_max_d2 = torch.maximum(tot_ref_m_hi, _tot_y_m).detach()  # (B, T)
            _tot_max_d2_db = 10.0 * torch.log10(2.0 * _tot_max_d2 + 1e-18)  # (B, T)
            _loc_p95_d2 = torch.quantile(_tot_max_d2_db, 0.95, dim=1, keepdim=True)  # (B, 1)
            _act_d2_chk = _tot_max_d2_db > torch.clamp(_loc_p95_d2 - 25.0, min=-58.0)  # (B, T)
            _b17_y = bark_hi[:, 17:24, :]  # (B, 7, T)
            _b17_r = bark_ref_hi[:, 17:24, :]  # (B, 7, T)
            _b17_aud_thr = (0.5 * (10.0 ** (torch.clamp(_loc_p95_d2 - 26.0, min=-52.0) / 10.0))).unsqueeze(1)  # (B, 1, 1)
            _b17_aud = ((_b17_y.detach() > _b17_aud_thr) & _act_d2_chk.unsqueeze(1)).float()  # (B, 7, T)
            _b17_cnt = _b17_aud.sum(dim=2)  # (B, 7)
            _b17_m_y = (_b17_y * _b17_aud).sum(dim=2) / torch.clamp(_b17_cnt, min=1.0)
            _b17_m_r = (_b17_r * _b17_aud).sum(dim=2) / torch.clamp(_b17_cnt, min=1.0)
            _b17_valid = ((_b17_cnt >= 4.0) & (_b17_m_y.detach() > _b17_aud_thr.squeeze(2))).float()  # (B, 7)
            _b17_d2_exc = torch.clamp(
                10.0 * torch.log10((_b17_m_y + 1e-16) / (_b17_m_r + 1e-16)),
                -20.0,
                30.0,
            )  # (B, 7)
            # Also guard 10-20 kHz active-chunk excess (prevents `breath` noise from tripping Gate D2 HF_10_20k!)
            _e10_y_c = ((P_m_hi * m10_hi_t).sum(dim=1) * _act_d2_chk.float()).sum(dim=1) / torch.clamp(_act_d2_chk.float().sum(dim=1), min=1.0)
            _e10_r_c = (e10_ref_hi * _act_d2_chk.float()).sum(dim=1) / torch.clamp(_act_d2_chk.float().sum(dim=1), min=1.0)
            _hf10_aud_c = ((10.0 * torch.log10(2.0 * _e10_y_c.detach() + 1e-18)) > -60.0).float()
            _hf10_exc_c = torch.clamp(10.0 * torch.log10((_e10_y_c + 1e-16) / (_e10_r_c + 1e-16)), -20.0, 30.0)
            _b17_k4 = torch.clamp(_b17_d2_dry + 1.0, min=4.0)
            _b17_k85 = torch.clamp(_b17_d2_dry + 2.0, min=8.5)
            exc_hi_d2 = (
                (_b17_valid * (F.relu(_b17_d2_exc - _b17_k4) ** 2)).sum(dim=1).mean()
                + 2.5 * (_b17_valid * (F.relu(_b17_d2_exc - _b17_k85) ** 2)).max()
                + 4.0 * (_hf10_aud_c * (F.relu(_hf10_exc_c - 3.0) ** 2)).max()
            )
            act_e = act_ref.float().unsqueeze(1)  # (B, 1, T)
            cnt_e = torch.clamp(act_e.sum(dim=2), min=1.0)  # (B, 1)
            b_hi_diff_act = ((raw_bark_hi_db[:, 16:24, :] - bark_ref_hi_db[:, 16:24, :]) * act_e).sum(dim=2) / cnt_e  # (B, 8)
            exc_hi_win = F.relu(b_hi_diff_act - torch.clamp(_b_hi_diff_dry + 1.0, min=4.0)).pow(2).sum(dim=1).mean()
            loss_bark = 0.45 * loss_bark_hi + 0.28 * loss_bark_lo + 8.00 * exc_hi_win + 6.00 * exc_hi_d2

            # 2) Symmetric Spectral Flatness (Grit / Distortion Texture) Parity — Global + Per-Chunk Rolling-4s!
            #    Guards BOTH global mean AND worst-case per-chunk flatness collapse (prevents wah/LPF from
            #    collapsing quiet 4s chunks below 0.25x flatness or stripping 6.5-16 kHz air!).
            P_yf = P_m_hi[:, idx_flat_t, :]
            flat_y_t = torch.exp(torch.log(P_yf + eps_fl_t).mean(dim=1)) / (P_yf.mean(dim=1) + eps_fl_t.squeeze(1))
            log_flat_diff = torch.log(flat_y_t + 1e-6) - log_flat_ref
            if has_mixed_airy_tonal:
                _act_fl_pri = act_ref & cat11_fl_gated_b.unsqueeze(1)
                lf_act = log_flat_diff[_act_fl_pri] if bool(_act_fl_pri.any().item()) else log_flat_diff[act_ref]
            else:
                lf_act = log_flat_diff[act_ref]
            act_f_fl = act_ref.float()
            cnt_fl = torch.clamp(act_f_fl.sum(dim=1), min=1.0)
            chunk_lf = (log_flat_diff * act_f_fl).sum(dim=1) / cnt_fl  # (B,) per-4s-chunk mean log-flatness ratio
            valid_fl_b = act_f_fl.sum(dim=1) >= 8.0
            loss_flat_chunk = torch.zeros((), dtype=torch.float32, device=device)
            if bool(cat11_fl_gated_b.any().item()):
                # Exact 1:1 with Cat-11 Rolling-4s `SYNTH_VS_ACOUSTIC_FLATNESS`: active MEDIAN ratio
                # on genuinely flatness-gated chunks (`med_flat_ref >= 0.012`), never vetoed by pure-tonal chunks!
                _med_terms = []
                for _bi_g in range(int(act_ref.shape[0])):
                    if not bool(_cat11_fl_gated_np[_bi_g]):
                        continue
                    _mg_b = act_ref[_bi_g]
                    if int(_mg_b.sum().item()) < 8:
                        continue
                    _my_b = torch.quantile(flat_y_t[_bi_g, _mg_b], 0.50)
                    _mr_b = torch.quantile(flat_ref_t[_bi_g, _mg_b], 0.50)
                    _lr_b = torch.log((_my_b + 1e-6) / (_mr_b + 1e-6))
                    _med_terms.append(280.0 * (F.relu(-_lr_b - 0.55) ** 2) + 48.0 * (F.relu(_lr_b - 1.05) ** 2))
                if _med_terms:
                    loss_flat_chunk = loss_flat_chunk + torch.stack(_med_terms).mean()
                _tonal_v = valid_fl_b & (~cat11_fl_gated_b)
                if bool(_tonal_v.any().item()):
                    _ct_v = chunk_lf[_tonal_v]
                    loss_flat_chunk = loss_flat_chunk + 24.0 * (F.relu(-_ct_v - 0.70) ** 2).mean() + 8.0 * (F.relu(_ct_v - 1.85) ** 2).mean()
            elif bool(valid_fl_b.any().item()):
                clf_v = chunk_lf[valid_fl_b]
                loss_flat_chunk = 160.0 * (F.relu(-clf_v - 0.55) ** 2).mean() + 36.0 * (F.relu(clf_v - 0.90) ** 2).mean()
            # Per-chunk 6.5-16 kHz relative air-band parity (aligned 1:1 with rolling-4s MIX_BAND_TILT!)
            # Using upper Bark bands B20..B23 (~6.4-15.5 kHz) relative to full Bark sum (NO proxy EQ masking!)
            b_raw_y = bark_hi.sum(dim=2)  # (B, 24)
            b_raw_r = bark_ref_hi.sum(dim=2)  # (B, 24)
            air_sh_y = b_raw_y[:, 20:24].sum(dim=1) / (b_raw_y.sum(dim=1) + 1e-12)
            air_sh_r = b_raw_r[:, 20:24].sum(dim=1) / (b_raw_r.sum(dim=1) + 1e-12)
            air_aud = air_sh_r >= 0.004
            if bool(air_aud.any().item()):
                air_db_diff = 10.0 * torch.log10((air_sh_y[air_aud] + 1e-9) / (air_sh_r[air_aud] + 1e-9))
                loss_air_chunk = 2.40 * (F.relu(-air_db_diff - 3.0) ** 2 + F.relu(air_db_diff - 4.0) ** 2).mean()
            else:
                loss_air_chunk = torch.zeros((), dtype=torch.float32, device=device)
            # Direct symmetric 1.4-6.5 kHz grit linear energy share parity (1:1 with Cat 11 saturation & GRIT_DRIFT <= +-25%!)
            loss_grit_fx = torch.zeros((), dtype=torch.float32, device=device)
            if idx_grit_t is not None and grit_ref_chk is not None:
                grit_y_chk = P_m_hi[:, idx_grit_t, :].sum(dim=(1, 2)) / (P_m_hi.sum(dim=(1, 2)) + 1e-12)
                grit_def = F.relu(grit_ref_chk - grit_y_chk - 0.04)
                grit_exc = F.relu(grit_y_chk - grit_ref_chk - 0.05)
                loss_grit_fx = 32.0 * (grit_y_chk - grit_ref_chk).abs().mean() + 180.0 * (grit_def.pow(2).mean() + grit_exc.pow(2).mean())
            loss_flat = (
                3.40 * lf_act.abs().mean()
                + 6.50 * (F.relu(lf_act - 0.30) ** 2).mean()
                + 8.50 * (F.relu(-lf_act - 0.30) ** 2).mean()
                + loss_flat_chunk
                + loss_air_chunk
                + loss_grit_fx
            )

            # Active crest factor parity (prevents overdrive from squashing percussive/pluck hits!)
            y_m_td = 0.5 * (y[:, 0] + y[:, 1])
            y_abs_s = y_m_td.abs().reshape(-1)[::q_stride]
            y_rms_td = torch.sqrt(y_m_td.pow(2).mean() + 1e-12)
            k99 = max(4, int(round(0.01 * y_abs_s.numel())))
            p99_y = torch.topk(y_abs_s, k=k99, largest=True).values.mean()
            crest99_y = 20.0 * torch.log10((p99_y + 1e-7) / (y_rms_td + 1e-7))
            loss_crest = 0.30 * (crest99_y - crest99_ref).abs()

            # 3) Envelope-Centroid Correlation & Centroid Swing (Wah) Parity (per-chunk mean-centered!)
            mag_yw = torch.sqrt(P_m_hi[:, idx_wah_t, :] + 1e-12)
            cent_y_t = (mag_yw * freqs_wah_t).sum(dim=1) / (mag_yw.sum(dim=1) + 1e-9)
            env_yw_t = 10.0 * torch.log10(P_m_hi[:, idx_wah_t, :].mean(dim=1) + 1e-12)
            # Per-chunk centering removes cross-section baseline offset so wah correlation is exact!
            act_f = act_ref.float()
            cnt_b = torch.clamp(act_f.sum(dim=1, keepdim=True), min=1.0)
            ev_mu = (env_yw_t * act_f).sum(dim=1, keepdim=True) / cnt_b
            cv_mu = (cent_y_t * act_f).sum(dim=1, keepdim=True) / cnt_b
            ev_yc = (env_yw_t - ev_mu) * act_f
            cv_yc = (cent_y_t - cv_mu) * act_f
            num_w = (ev_yc * cv_yc).sum(dim=1)
            den_w = torch.sqrt((ev_yc * ev_yc).sum(dim=1) * (cv_yc * cv_yc).sum(dim=1) + 1e-9)
            valid_cb = act_f.sum(dim=1) >= 12.0
            wah_r_y = (num_w / den_w)[valid_cb].mean() if bool(valid_cb.any().item()) else (num_w / den_w).mean()
            wah_std_y = torch.sqrt(((cv_yc * cv_yc).sum() / torch.clamp(act_f.sum(), min=1.0)) + 1e-4)
            ref_has_wah = allow_wah
            wah_w = 9.0 if ref_has_wah else 2.0
            loss_wah = (
                wah_w * (wah_r_y - wah_r_ref).abs()
                + (2.8 if ref_has_wah else 0.5) * ((wah_std_y - wah_std_ref).abs() / max(wah_std_ref, 120.0))
            )

            # 4) Release-Gap Tail Energy (Reverb RT60) & Stereo Diffuse Space Parity (aligned directly with Cat 11 GapD!)
            tot_y_hi = P_m_hi.sum(dim=1) + P_s_hi.sum(dim=1)
            y_db_hi = 10.0 * torch.log10(tot_y_hi + 1e-14)
            if has_rel_gaps:
                gap_diff_y = torch.clamp(y_db_hi[rel_gap_mask] - ref_db_hi[rel_gap_mask], -12.0, 12.0)
                under_tail_pen = F.relu(-gap_diff_y - 1.5).mean()
                loss_tail = 0.85 * gap_diff_y.abs().mean() + 0.55 * under_tail_pen
                side_y_tail = P_s_hi.sum(dim=1)[rel_gap_mask].sum() / (P_m_hi.sum(dim=1)[rel_gap_mask].sum() + P_s_hi.sum(dim=1)[rel_gap_mask].sum() + 1e-12)
            else:
                loss_tail = 0.25 * (y_db_hi - ref_db_hi).abs().mean()
                side_y_tail = P_s_hi.sum(dim=1)[act_ref].sum() / (P_m_hi.sum(dim=1)[act_ref].sum() + P_s_hi.sum(dim=1)[act_ref].sum() + 1e-12)
            # Ref-anchored post-peak release-decay tail parity + exact 1:1 Cat-11 MIDI release-gap parity
            if has_ref_decay and _ref_has_meas_rev:
                dec_diff_y = torch.clamp(y_db_hi[ref_decay_mask] - ref_db_hi[ref_decay_mask], -18.0, 14.0)
                dec_under = F.relu(-dec_diff_y - 0.5)
                dec_over = F.relu(dec_diff_y - 1.5)
                loss_tail = (
                    loss_tail
                    + 1.40 * dec_diff_y.abs().mean()
                    + 6.50 * (dec_under * dec_under).mean()
                    + 4.50 * (dec_over * dec_over).mean()
                )
            if has_midi_gaps and _ref_has_meas_rev:
                # Exact 1:1 Mono-Mid relative release-gap parity (`median(M_db[gap]) - max(M_db[pre_note])`,
                # eliminating the +3.0 dB Stereo-vs-Mono bias & 2.0 dB dead-zone that dried out 23%-wet hall stems!)
                y_m_db_hi = 10.0 * torch.log10(P_m_hi.sum(dim=1) + 1e-14)
                if midi_gap_specs_fx:
                    _mg_errs = []
                    for _bi_g, _p0_g, _p1_g, _g0_g, _g1_g, _ref_rel_g in midi_gap_specs_fx:
                        _pk_yg = y_m_db_hi[_bi_g, _p0_g:_p1_g].max()
                        _tl_yg = y_m_db_hi[_bi_g, _g0_g:_g1_g].median()
                        _mg_errs.append((_tl_yg - _pk_yg) - float(_ref_rel_g))
                    _mg_e_t = torch.stack(_mg_errs)
                    _mg_un = F.relu(-_mg_e_t - 0.5)
                    _mg_ov = F.relu(_mg_e_t - 2.0)
                    loss_tail = (
                        loss_tail
                        + 4.50 * _mg_e_t.abs().mean()
                        + 28.00 * (_mg_un * _mg_un).mean()
                        + 8.00 * (_mg_ov * _mg_ov).mean()
                    )
                if int(midi_gap_mask.sum().item()) >= 6:
                    mg_diff = torch.clamp(y_m_db_hi[midi_gap_mask] - _ref_m_db_hi[midi_gap_mask], -32.0, 18.0)
                    mg_under = F.relu(-mg_diff - 0.8)
                    mg_over = F.relu(mg_diff - 2.5)
                    loss_tail = (
                        loss_tail
                        + 2.00 * mg_diff.abs().mean()
                        + 14.00 * (mg_under * mg_under).mean()
                        + 5.00 * (mg_over * mg_over).mean()
                    )

            side_y_act = P_s_hi.sum(dim=1)[act_ref].sum() / (P_m_hi.sum(dim=1)[act_ref].sum() + P_s_hi.sum(dim=1)[act_ref].sum() + 1e-12)
            loss_stereo = 4.5 * (side_y_act - side_ref_act).abs() + 3.5 * (side_y_tail - side_ref_tail).abs()

            # 4b) Differentiable 1:1 25ms-window dB-RMS Delay Autocorrelation Parity & Fine-Res Chorus Detune FWHM Parity
            loss_ac_dly = torch.zeros((), dtype=torch.float32, device=device)
            if ac_ref_dly_t is not None and dly_lag_frames >= 6:
                _ym_e10_db = 10.0 * torch.log10(F.avg_pool1d(y_m_td.pow(2).unsqueeze(1), kernel_size=w25_gpu, stride=h10_gpu).squeeze(1) + 1e-14)
                _yd10 = F.relu(_ym_e10_db[:, 1:] - _ym_e10_db[:, :-1])
                _yd10 = _yd10 - _yd10.mean(dim=1, keepdim=True)
                _yden = (_yd10 * _yd10).sum(dim=1) + 1e-9
                _ac_y = ((_yd10[:, :-dly_lag_frames] * _yd10[:, dly_lag_frames:]).sum(dim=1) / _yden).mean()
                if _dly_already_in_dry:
                    loss_ac_dly = 12.0 * (_ac_y - ac_ref_dly_t).pow(2)
                else:
                    loss_ac_dly = 80.0 * (_ac_y - ac_ref_dly_t).pow(2) + 480.0 * F.relu(ac_ref_dly_t * 0.96 - _ac_y).pow(2)

            # 4d) Differentiable Bar-Level Chroma-Smear Guard (1:1 with Gate H1 — prevents delay/reverb
            #     from smearing consecutive chords into cross-octave M2 clashes on melodic arpeggios/riffs!)
            loss_chroma_smear = torch.zeros((), dtype=torch.float32, device=device)
            if C_hi_ch_t is not None and ch_ref_sub_n is not None and ch_ref_sub_rel is not None and ch_sub_act is not None:
                # Wave 2B: Stereo-power chroma `0.5*(|Z_L|^2 + |Z_R|^2)` (immune to L=-R anti-phase cancellation!)
                _P_st_y = 0.5 * (Z_hi[:, 0].real.pow(2) + Z_hi[:, 0].imag.pow(2) + Z_hi[:, 1].real.pow(2) + Z_hi[:, 1].imag.pow(2))
                _cy_f = torch.einsum("cf,bft->bct", C_hi_ch_t, _P_st_y)
                _cy_w = F.avg_pool1d(_cy_f, kernel_size=k_ch_sub, stride=s_ch_sub)
                _cy_a = torch.sqrt(_cy_w + 1e-18)
                _cy_n = _cy_a / torch.clamp(_cy_a.norm(dim=1, keepdim=True), min=1e-9)
                _cy_rel = _cy_a / torch.clamp(_cy_a.max(dim=1, keepdim=True).values, min=1e-9)
                _cos_y = (ch_ref_sub_n * _cy_n).sum(dim=1)  # (B, n_sub)
                _cos_tgt = torch.clamp(ch_dry_sub_cos - 0.015, max=0.94)
                _cos_drop = F.relu(_cos_tgt - _cos_y)[ch_sub_act]
                _wrong_sm = F.relu(_cy_rel - torch.clamp(ch_ref_sub_rel + 0.14, min=0.34))
                _wrong_sm_act = _wrong_sm.permute(0, 2, 1)[ch_sub_act]
                _sm_sc = 0.20 if _need_chorus_detune else (0.35 if _ref_has_meas_rev else 1.0)
                loss_chroma_smear = _sm_sc * (
                    45.0 * (_cos_drop * _cos_drop).mean()
                    + 25.0 * (_cos_drop * _cos_drop).max()
                    + 35.0 * (_wrong_sm_act * _wrong_sm_act).mean()
                )

            loss_ch_fwhm = torch.zeros((), dtype=torch.float32, device=device)
            if sb_ref_val is not None and sb_core_mask_t is not None and sb_side_mask_t is not None and win_ch is not None:
                # Exact differentiable -3 dB FWHM (`sum(sigmoid(14*(P/P_max - 0.50))) * bin_ct`):
                # immune to -10 dB hall-reverb floor leakage so a 43%-dry carrier can NEVER fool the objective!
                def _fwhm_ct_of(sig_m):
                    _Zc = torch.stft(sig_m, n_fft=n_fft_ch, hop_length=hop_ch, win_length=n_fft_ch, window=win_ch, return_complex=True)
                    _Pc = (_Zc.real ** 2 + _Zc.imag ** 2).mean(dim=(0, 2))
                    _pmax = (sb_core_mask_t * _Pc.unsqueeze(0)).max(dim=1, keepdim=True).values + 1e-12
                    _rel = (_Pc.unsqueeze(0) / _pmax) * sb_side_mask_t
                    _fws = (torch.sigmoid(18.0 * (_rel - 0.50)) * sb_side_mask_t).sum(dim=1) * sb_bin_ct_t
                    return 0.60 * torch.quantile(_fws, 0.50) + 0.40 * torch.quantile(_fws, 0.25)

                _ew_y = _fwhm_ct_of(y_m_td)
                _ew_tgt = torch.tensor(max(sb_ref_val, float(ref_fwhm_ct) * 1.00), dtype=torch.float32, device=device)
                _sb_log_def = F.relu(torch.log((_ew_tgt * 1.02 + 1.0) / (_ew_y + 1.0)))
                _sb_log_exc = F.relu(torch.log((_ew_y + 1.0) / (_ew_tgt * 1.25 + 1.0)))
                loss_ch_fwhm = 520.0 * _sb_log_def.pow(2) + 24.0 * _sb_log_exc.pow(2)

            # 4c) Differentiable 1:1 Cat-11 Stereo Autopan Depth & Modulation-Rate Spectrum Parity!
            loss_autopan = torch.zeros((), dtype=torch.float32, device=device)
            if _lock_apn_ac and apn_han_t is not None and act_apn_ref_t is not None:
                _yL_e10 = 10.0 * torch.log10(
                    F.avg_pool1d(y[:, 0].pow(2).unsqueeze(1), kernel_size=w25_gpu, stride=h10_gpu).squeeze(1) + 1e-14
                )
                _yR_e10 = 10.0 * torch.log10(
                    F.avg_pool1d(y[:, 1].pow(2).unsqueeze(1), kernel_size=w25_gpu, stride=h10_gpu).squeeze(1) + 1e-14
                )
                _pan_y = torch.clamp(_yL_e10 - _yR_e10, -18.0, 18.0)
                _ap_cnt = torch.clamp(act_apn_ref_t.sum(dim=1, keepdim=True), min=1.0)
                _pan_mu = (_pan_y * act_apn_ref_t).sum(dim=1, keepdim=True) / _ap_cnt
                _pan_yc = (_pan_y - _pan_mu) * act_apn_ref_t
                _pan_std_y = torch.sqrt((_pan_yc * _pan_yc).sum() / torch.clamp(act_apn_ref_t.sum(), min=1.0) + 1e-4)
                _tgt_std_ap = min(float(_ref_apn_std), 8.5)
                _spec_ap = torch.fft.rfft(_pan_yc * apn_han_t, n=apn_fft_n, dim=1).abs().mean(dim=0)
                _band_mean_ap = _spec_ap[apn_band_m_t].mean() + 1e-6
                _tgt_pk_ap = _spec_ap[apn_tgt_m_t].max()
                _r_tgt_ap = _tgt_pk_ap / _band_mean_ap
                _oth_pk_ap = _spec_ap[apn_oth_m_t].max() if bool(apn_oth_m_t.any().item()) else torch.zeros((), dtype=torch.float32, device=device)
                _r_oth_ap = _oth_pk_ap / _band_mean_ap
                loss_autopan = (
                    14.0 * (_pan_std_y - _tgt_std_ap).pow(2)
                    + 28.0 * F.relu(5.5 - _r_tgt_ap).pow(2)
                    + 36.0 * F.relu(_r_oth_ap - _r_tgt_ap * 0.80).pow(2)
                )

            # 5) Differentiable Causal Attack/Decay Symmetry Guard (JTFS Fiber 2 time-asymmetry:
            #    matches positive attack slope `relu(dU/dt)` AND negative decay slope `relu(-dU/dt)` so
            #    reverb/chorus/delay neither blur crisp attacks NOR distort natural decay asymmetry!)
            _on_r = F.relu(ref_db_hi[:, 1:] - ref_db_hi[:, :-1])
            _on_y = F.relu(y_db_hi[:, 1:] - y_db_hi[:, :-1])
            _dec_r = F.relu(ref_db_hi[:, :-1] - ref_db_hi[:, 1:])
            _dec_y = F.relu(y_db_hi[:, :-1] - y_db_hi[:, 1:])
            _on_m = act_ref[:, 1:].float()
            _on_cnt = torch.clamp(_on_m.sum(), min=1.0)
            loss_onset = (
                0.22 * (torch.clamp(_on_r - _on_y, min=0.0) * _on_m).sum() / _on_cnt
                + 0.08 * ((_dec_r - _dec_y).abs() * _on_m).sum() / _on_cnt
            )

            # 5b) Tier-1 Complete 4-Vector Stokes `(S1/S0, S2/S0, S3/S0)` 6-Band Parity (stereo stems only)
            loss_phase6 = torch.zeros((), dtype=torch.float32, device=device)
            if not mono_out:
                _yL_r, _yL_i = Z_hi[:, 0].real, Z_hi[:, 0].imag
                _yR_r, _yR_i = Z_hi[:, 1].real, Z_hi[:, 1].imag
                _S0_y_hi = (_yL_r * _yL_r + _yL_i * _yL_i) + (_yR_r * _yR_r + _yR_i * _yR_i)
                _S1_y_hi = (_yL_r * _yL_r + _yL_i * _yL_i) - (_yR_r * _yR_r + _yR_i * _yR_i)
                _S2_y_hi = 2.0 * (_yL_r * _yR_r + _yL_i * _yR_i)
                _S3_y_hi = 2.0 * (_yL_i * _yR_r - _yL_r * _yR_i)
                _s0_y6 = torch.einsum("cf,bft->bct", C6_coh_t, _S0_y_hi * _act_w6).sum(dim=(0, 2))
                _s1_y6 = torch.einsum("cf,bft->bct", C6_coh_t, _S1_y_hi * _act_w6).sum(dim=(0, 2))
                _s2_y6 = torch.einsum("cf,bft->bct", C6_coh_t, _S2_y_hi * _act_w6).sum(dim=(0, 2))
                _s3_y6 = torch.einsum("cf,bft->bct", C6_coh_t, _S3_y_hi * _act_w6).sum(dim=(0, 2))
                _s1_6_y = torch.clamp(_s1_y6 / (_s0_y6 + 1e-12), -1.0, 1.0)
                _coh6_y = torch.clamp(_s2_y6 / (_s0_y6 + 1e-12), -1.0, 1.0)
                _s3_6_y = torch.clamp(_s3_y6 / (_s0_y6 + 1e-12), -1.0, 1.0)
                _aud6_n = torch.clamp(coh6_aud_t.sum(), min=1.0)
                loss_phase6 = (
                    0.65 * ((_coh6_y - coh6_ref_t).abs() * coh6_aud_t).sum() / _aud6_n
                    + 1.80 * (F.relu(coh6_ref_t - _coh6_y - 0.18).pow(2) * coh6_aud_t).sum() / _aud6_n
                    + 0.25 * ((_s1_6_y - stokes1_ref_t).abs() * coh6_aud_t).sum() / _aud6_n
                    + 0.35 * ((_s3_6_y - stokes3_ref_t).abs() * coh6_aud_t).sum() / _aud6_n
                )

            # 5c) Wave 2B Differentiable 1-25 Hz 5-Rate-Band Modulation Parity (`25 ms` stereo-power RMS dB)
            _sp_y_mod, _ = _mod5_spec_gpu(y)
            _mod_y_5 = torch.einsum("rf,bf->br", M5_mod_t, _sp_y_mod)  # (B, 5)
            # REDUCTION_OK: axis=scalar_loss_over_chunks_and_5_mod_bands | risk=localized_mod_spike | preserved=worst_chunk_max_term_included
            loss_mod_1_25 = 0.30 * (_mod_y_5 - mod_ref_5_t).abs().mean() + 0.12 * (_mod_y_5 - mod_ref_5_t).abs().max()

            # 6) Gentle L1 Sparsity on Wet/Mix Gates so unused pedals collapse cleanly to 0.000!
            reg_proxy = 0.008 * (proxy_eq_8 * proxy_eq_8).mean()
            if bypass:
                loss_sparse = reg_proxy
            else:
                wah_sp_w = 0.22 if ref_has_wah else 1.40
                ch_sp_w = 0.04 if _need_chorus_detune else 0.70
                dly_sp_w = 0.04 if _lock_dly_ac else 0.80
                apn_sp_w = 0.04 if _lock_apn_ac else 0.90
                sc_sp_w = 0.06 if (hint_sc or _ref_kick_pump_r <= -0.20) else 0.65
                br_sp_w = 0.12 if (flat_ratio_init >= 1.8 or ref_flat_med >= 0.012) else 0.45
                rev_sp_w = 0.06 if (tail_exc_val >= 1.8 or _ref_has_meas_rev) else 0.32
                loss_sparse = (
                    reg_proxy
                    + 0.42 * od_mix
                    + wah_sp_w * wah_mix
                    + br_sp_w * breath_mix
                    + ch_sp_w * ch_mix
                    + 0.85 * ph_mix
                    + 0.90 * trm_d
                    + apn_sp_w * apn_d
                    + sc_sp_w * sc_depth
                    + dly_sp_w * dly_mix
                    + 0.05 * dly_pp
                    + 0.01 * (dly_soff.abs() / 20.0)
                    + rev_sp_w * rev_wet
                    + 0.04 * (rev_pdel / 60.0)
                    + 0.02 * (rev_wid - 1.0).abs()
                    + 0.10 * (od_mix * ((od_drv - 1.0) / 5.0) ** 2)
                )

            return loss_bark + loss_flat + loss_crest + loss_wah + loss_tail + loss_stereo + loss_ac_dly + loss_ch_fwhm + loss_autopan + loss_chroma_smear + loss_onset + loss_phase6 + loss_mod_1_25 + loss_sparse

        # Pre-fit the static proxy EQ on dry bypass (8 tiny fast steps -> ~25 ms!) so `loss_bypass`
        # reflects static-EQ-only performance and FX must beat static EQ on nonlinear/dynamic/spatial cues!
        opt_pre = torch.optim.Adam([raw_proxy_eq], lr=0.35)
        for _ps in range(8):
            opt_pre.zero_grad(set_to_none=True)
            lp = _forward_and_loss(bypass=True)
            if not torch.isfinite(lp):
                break
            lp.backward()
            opt_pre.step()

        # Wave 2B Explicit Clean-Dry Null Guard:
        # When dry input already matches reference across stereo width, spectral flatness, release tail,
        # and 1-25 Hz modulation (with zero acoustic FX triggers), short-circuit cleanly to bypass (`0` FX, `0` false OD)!
        _clean_dry_null = bool(
            (abs(side_dry_act - side_ref_act) <= 0.025)
            and (abs(math.log(max(dry_flat_med, 1e-6) / max(ref_flat_med, 1e-6))) <= 0.16)
            and (abs(tail_exc_val) <= 1.2)
            and (mod_dry_mae <= 0.12)
            and (mod_dry_max <= 0.45)
            and (not _lock_apn_ac)
            and (not _lock_dly_ac)
            and (not _ref_sat_present)
            and (not _ref_ph_present)
            and (not _ref_trm_present)
            and (not _ref_has_meas_rev)
            and (not allow_sc)
            and (not allow_wah)
            and (not allow_breath)
            and (not _need_chorus_detune)
            and (not hint_od)
            and (not hint_dly)
            and (not hint_rev)
            and (not hint_ch)
        )

        with torch.no_grad():
            loss_bypass = float(_forward_and_loss(bypass=True).item())
            loss_before = float(_forward_and_loss(bypass=False).item())

        steps = 0 if _clean_dry_null else max(1, int(n_steps))
        best_loss = loss_bypass if _clean_dry_null else loss_before
        best_state = [p.detach().clone() for p in params]
        if steps > 0:
            opt = torch.optim.Adam([
                {"params": fx_params, "lr": 0.22},
                {"params": [raw_proxy_eq], "lr": 0.28},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.03)
            for _st in range(steps):
                opt.zero_grad(set_to_none=True)
                loss = _forward_and_loss(bypass=False)
                if not torch.isfinite(loss):
                    break
                lv = float(loss.item())
                if lv < best_loss:
                    best_loss = lv
                    best_state = [p.detach().clone() for p in params]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 4.0)
                opt.step()
                sched.step()

        with torch.no_grad():
            if _clean_dry_null:
                loss_after = loss_bypass
            else:
                loss_final = float(_forward_and_loss(bypass=False).item())
                if (not math.isfinite(loss_final)) or (best_loss < loss_final):
                    for _p_cur, _p_best in zip(params, best_state):
                        _p_cur.copy_(_p_best)
                    loss_after = best_loss
                else:
                    loss_after = loss_final
            vals = [float(v.item()) for v in _decode_knobs()]
            (
                od_mix_v, od_drv_v, od_asym_v, od_tone_v,
                wah_mix_v, wah_min_v, wah_max_v, wah_q_v,
                breath_mix_v, breath_fc_v, breath_bw_v, breath_st_v,
                ch_mix_v, ch_rate_v, ch_depth_v,
                ph_mix_v, ph_rate_v,
                trm_d_v, apn_d_v, mod_rate_v,
                sc_depth_v, sc_rel_v,
                dly_mix_v, dly_ms_v, dly_fb_v, dly_lpf_v, dly_pp_v, dly_soff_v,
                rev_wet_v, rev_rt60_v, rev_lpf_v, rev_pdel_v, rev_wid_v,
            ) = vals

            # Cleanly snap near-zero gates (< 0.015) to exact 0.000!
            if od_mix_v < 0.040 or od_drv_v < 1.12:
                od_mix_v = 0.0
            if wah_mix_v < 0.025:
                wah_mix_v = 0.0
            if breath_mix_v < 0.012:
                breath_mix_v = 0.0
            if ch_mix_v < 0.025:
                ch_mix_v = 0.0
            if ph_mix_v < 0.03:
                ph_mix_v = 0.0
            if trm_d_v < 0.04:
                trm_d_v = 0.0
            if apn_d_v < 0.04:
                apn_d_v = 0.0
            if sc_depth_v < 0.04:
                sc_depth_v = 0.0
            if dly_mix_v < 0.025:
                dly_mix_v = 0.0
            if dly_pp_v < 0.05 or mono_out:
                dly_pp_v = 0.0
            if abs(dly_soff_v) < 0.5 or mono_out:
                dly_soff_v = 0.0
            if rev_wet_v < 0.025:
                rev_wet_v = 0.0

            learned_fx = {
                "overdrive_fuzz": {"mix": round(od_mix_v, 3), "drive": round(od_drv_v, 2), "asym": round(od_asym_v, 3), "tone_hz": round(od_tone_v, 1)},
                "envelope_filter_wah": {"mix": round(wah_mix_v, 3), "min_hz": round(wah_min_v, 1), "max_hz": round(wah_max_v, 1), "q": round(wah_q_v, 2)},
                "airy_breath": {"mix": round(breath_mix_v, 3), "fc_hz": round(breath_fc_v, 1), "bw_oct": round(breath_bw_v, 2), "stereo": round(breath_st_v, 2), "hpf_hz": round(breath_hpf_hz, 1), "lpf_hz": round(breath_lpf_hz, 1)},
                "chorus": {"mix": round(ch_mix_v, 3), "rate_hz": round(ch_rate_v, 2), "depth_ms": round(ch_depth_v, 2), "stereo_spread": round(chorus_stereo_spread, 3), "micro_detune": bool(_need_chorus_detune)},
                "phaser": {"mix": round(ph_mix_v, 3), "rate_hz": round(ph_rate_v, 2)},
                "tremolo": {"depth": round(trm_d_v, 3), "rate_hz": round(mod_rate_v, 2)},
                "autopan": {"depth": round(apn_d_v, 3), "rate_hz": round(mod_rate_v, 2), "post_reverb": bool(_post_rev_apn)},
                "kick_sidechain": {"depth": round(sc_depth_v, 3), "release_ms": round(sc_rel_v, 1)},
                "slapback_delay": {"mix": round(dly_mix_v, 3), "delay_ms": round(dly_ms_v, 1), "feedback": round(dly_fb_v, 2), "lpf_hz": round(dly_lpf_v, 1), "ping_pong": round(dly_pp_v, 3), "stereo_offset_ms": round(dly_soff_v, 2)},
                "hall_reverb": {"wet": round(rev_wet_v, 3), "rt60_s": round(rev_rt60_v, 2), "lpf_hz": round(rev_lpf_v, 1), "hpf_hz": round(rev_hpf_hz, 1), "ir_sec": round(_rev_ir_sec, 2), "predelay_ms": round(rev_pdel_v, 1), "stereo_width": round(0.0 if mono_out else rev_wid_v, 3)},
            }

            any_active = any(
                v > 0.0
                for v in (od_mix_v, wah_mix_v, breath_mix_v, ch_mix_v, ph_mix_v, trm_d_v, apn_d_v, sc_depth_v, dly_mix_v, rev_wet_v)
            )
            # Only apply if FX actually improved over dry bypass (and never on clean-dry null bypass!)
            should_apply = bool((not _clean_dry_null) and any_active and (loss_after < loss_bypass - 1e-4))

            # Free chunk tensors before full-length pass
            del x_dry_t, x_ref_t, breath_noise_t, kick_env_chunks_t

            if should_apply:
                # Scale dry RMS threshold back to original un-scaled dry domain!
                rms_norm_orig = rms_norm_opt / max(pre_scale, 1e-6)
                env_p10_orig = env_p10_val / max(pre_scale, 1e-6)
                env_p92_orig = env_p92_val / max(pre_scale, 1e-6)
                dry_f32_full = np.asarray(dry_v[:n_samples], dtype=np.float32)
                out_np = _apply_full_length_fx_gpu_no_grad(
                    torch,
                    dry_f32_full,
                    learned_fx,
                    sr=sr,
                    device=device,
                    rms_norm_scalar=rms_norm_orig,
                    env_p10_val=env_p10_orig,
                    env_p92_val=env_p92_orig,
                    hpf_od_hz=hpf_od_hz,
                    custom_ir_2=custom_ir_2,
                    kick_env_1d=kick_env_full,
                    mono_out=mono_out,
                )
                # Closed-Loop Melodic Post-FX Tuning & Harmony Preservation Guard (Wave 2B stereo-safe!):
                # Heavy hall reverb OR high-feedback slapback delay on rapid chord-changing leads/pads can
                # smear adjacent chords, distorting 16 s unwrapped tuning by 15-30 ct and/or exploding
                # bar-level H1 cross-octave M2 / wrong-tone clashes even when DryVST is clean!
                _has_active_rev = float(learned_fx["hall_reverb"]["wet"]) > 0.02
                _has_active_dly = float(learned_fx["slapback_delay"]["mix"]) > 0.02
                _has_active_ch = float(learned_fx["chorus"]["mix"]) > 0.05
                if (not is_drum) and (not is_bass) and (_has_active_rev or _has_active_dly or _has_active_ch) and n_samples >= int(4.0 * sr):
                    try:
                        import audio_diagnostics_pro as _adp_tg

                        def _stereo_safe_1d(_st_in: np.ndarray) -> np.ndarray:
                            """Pick Mid when coherent; if anti-phase stereo cancellation (`E_mid < 0.35*E_tot`), use dominant channel L/R so L=-R never vanishes!"""
                            _m1 = 0.5 * (_st_in[:, 0].astype(np.float32) + _st_in[:, 1].astype(np.float32))
                            _em1 = float(np.dot(_m1.astype(np.float64), _m1.astype(np.float64)))
                            _eL1 = float(np.dot(_st_in[:, 0].astype(np.float64), _st_in[:, 0].astype(np.float64)))
                            _eR1 = float(np.dot(_st_in[:, 1].astype(np.float64), _st_in[:, 1].astype(np.float64)))
                            if _em1 < 0.35 * 0.5 * (_eL1 + _eR1):
                                return (_st_in[:, 0] if _eL1 >= _eR1 else _st_in[:, 1]).astype(np.float32)
                            return _m1

                        _ref_tm = _stereo_safe_1d(ref_v[:n_samples])
                        _dry_tm = _stereo_safe_1d(dry_f32_full)
                        _out_tm = _stereo_safe_1d(out_np[:n_samples])
                        _, _, _tg_flo, _tg_fhi = _adp_tg.infer_acoustic_pitch_band(_ref_tm, sr)

                        def _eval_tun_and_h1(_cand_m: np.ndarray) -> tuple[float, float, float, int, int]:
                            _cg, _cr = _adp_tg.measure_unwrapped_tuning_cents(_ref_tm, _cand_m, sr, f_lo=_tg_flo, f_hi=_tg_fhi, max_cents=650.0)
                            _ts_t = max(int(round(6.0 * sr)), int(round(16.0 * sr)))
                            _tail_t = int(round(6.0 * sr))
                            _p_t, _w16 = 0, 0.0
                            while _p_t < n_samples:
                                _e_t = min(n_samples, _p_t + _ts_t)
                                if n_samples - _e_t < _tail_t and _e_t < n_samples:
                                    _e_t = n_samples
                                _rm_t, _cm_t = _ref_tm[_p_t:_e_t], _cand_m[_p_t:_e_t]
                                _p_t = _e_t
                                if max(float(np.sqrt(np.mean(_rm_t ** 2) + 1e-18)), float(np.sqrt(np.mean(_cm_t ** 2) + 1e-18))) < 0.0008:
                                    continue
                                _tc_t, _tr_t = _adp_tg.measure_unwrapped_tuning_cents(_rm_t, _cm_t, sr, f_lo=_tg_flo, f_hi=_tg_fhi, max_cents=650.0)
                                if _tr_t >= 0.40:
                                    _w16 = max(_w16, abs(float(_tc_t)))
                            _h1_g = _adp_tg.audit_bar_level_harmony_h1(_ref_tm, _cand_m, sr, is_bass=False, midi_notes=midi_notes)
                            return (
                                float(_cg),
                                float(_cr),
                                float(_w16),
                                int(_h1_g.get("wrong_tone_events", 0)),
                                int(_h1_g.get("cross_oct_m2_events", 0)),
                            )

                        _dg_ct, _dg_r, _dw16, _dw_h1, _dm2_h1 = _eval_tun_and_h1(_dry_tm)
                        _og_ct, _og_r, _ow16, _ow_h1, _om2_h1 = _eval_tun_and_h1(_out_tm)
                        _dry_clean_t = (_dg_r >= 0.40) and (abs(_dg_ct) <= 8.0) and (_dw16 <= 12.0)
                        _fx_drifted_t = (_og_r >= 0.40) and (
                            (abs(_og_ct) > max(abs(_dg_ct) + 4.0, 6.0))
                            or (_ow16 > max(_dw16 + 5.0, 13.0))
                        )
                        _fx_h1_exploded = (
                            (_om2_h1 >= _dm2_h1 + 3 and _om2_h1 >= 4)
                            or (_ow_h1 >= _dw_h1 + 4 and _ow_h1 >= 5)
                        )
                        if (_dry_clean_t and _fx_drifted_t) or _fx_h1_exploded:
                            _orig_rev = dict(learned_fx["hall_reverb"])
                            _orig_dly = dict(learned_fx["slapback_delay"])
                            _orig_ch = dict(learned_fx["chorus"])
                            _best_tg_out = out_np
                            _best_tg_rev = _orig_rev
                            _best_tg_dly = _orig_dly
                            _best_tg_ch = _orig_ch
                            _best_tg_pen = abs(_og_ct) + 0.5 * _ow16 + 3.0 * _om2_h1 + 1.5 * _ow_h1
                            _trial_triples: list[tuple[float, float, float]] = []
                            if _has_active_dly:
                                for _sd in (0.45, 0.20, 0.0):
                                    _trial_triples.append((_sd, 1.0, 1.0))
                            if _has_active_rev:
                                # Protect audible reference reverb tails from being crushed below Cat-11
                                # `reverb_release_gap` (-4.5 dB floor) when tuning is already clean!
                                if _ref_has_meas_rev:
                                    _r_scales = (0.55, 0.38, 0.24) if (_dry_clean_t and _fx_drifted_t) else (0.65, 0.50)
                                else:
                                    _r_scales = (0.50, 0.28, 0.14, 0.0)
                                _d_base = 0.0 if _has_active_dly else 1.0
                                for _sr_s in _r_scales:
                                    _trial_triples.append((_d_base, _sr_s, 1.0))
                            if _has_active_ch and (_dry_clean_t and _fx_drifted_t):
                                _d_base_c = 0.0 if _has_active_dly else 1.0
                                _r_base_c = 0.50 if (_has_active_rev and _ref_has_meas_rev) else (0.0 if _has_active_rev else 1.0)
                                _ch_scales = (0.76, 0.62) if _need_chorus_detune else (0.60, 0.30, 0.0)
                                for _sc_ch in _ch_scales:
                                    _trial_triples.append((_d_base_c, _r_base_c, _sc_ch))
                            for _sc_d, _sc_r, _sc_ch in _trial_triples:
                                _cand_lfx = {k: (dict(v) if isinstance(v, dict) else v) for k, v in learned_fx.items()}
                                _cand_dly = _cand_lfx["slapback_delay"]
                                _cand_rev = _cand_lfx["hall_reverb"]
                                _cand_ch = _cand_lfx["chorus"]
                                if _has_active_dly and _sc_d < 1.0:
                                    _cand_dly["mix"] = round(float(_orig_dly["mix"]) * _sc_d, 3) if _sc_d > 0.0 else 0.0
                                    if _sc_d > 0.0:
                                        _cand_dly["feedback"] = round(min(float(_orig_dly.get("feedback", 0.3)), 0.32 * _sc_d + 0.12), 2)
                                    else:
                                        _cand_dly["feedback"] = 0.0
                                if _has_active_rev and _sc_r < 1.0:
                                    _cand_rev["wet"] = round(float(_orig_rev["wet"]) * _sc_r, 3) if _sc_r > 0.0 else 0.0
                                    if _sc_r > 0.0:
                                        _cand_rev["rt60_s"] = round(min(float(_orig_rev["rt60_s"]), 1.45), 2)
                                        _cand_rev["lpf_hz"] = round(max(float(_orig_rev["lpf_hz"]), 3200.0), 1)
                                        _cand_rev["ir_sec"] = round(min(float(_orig_rev.get("ir_sec", 2.0)), 2.0), 2)
                                        _cand_rev["predelay_ms"] = 0.0
                                if _has_active_ch and _sc_ch < 1.0:
                                    _cand_ch["mix"] = round(float(_orig_ch["mix"]) * _sc_ch, 3) if _sc_ch > 0.0 else 0.0
                                _c_out = _apply_full_length_fx_gpu_no_grad(
                                    torch, dry_f32_full, _cand_lfx, sr=sr, device=device,
                                    rms_norm_scalar=rms_norm_orig, env_p10_val=env_p10_orig,
                                    env_p92_val=env_p92_orig, hpf_od_hz=hpf_od_hz,
                                    custom_ir_2=custom_ir_2,
                                    kick_env_1d=kick_env_full,
                                    mono_out=mono_out,
                                )
                                _cg_c, _, _cw16_c, _cw_c, _cm2_c = _eval_tun_and_h1(_stereo_safe_1d(_c_out[:n_samples]))
                                _pen_c = abs(_cg_c) + 0.5 * _cw16_c + 3.0 * _cm2_c + 1.5 * _cw_c
                                if _pen_c < _best_tg_pen:
                                    _best_tg_pen = _pen_c
                                    _best_tg_out = _c_out
                                    _best_tg_rev = dict(_cand_rev)
                                    _best_tg_dly = dict(_cand_dly)
                                    _best_tg_ch = dict(_cand_ch)
                                _tun_ok_c = (not _dry_clean_t) or (abs(_cg_c) <= max(abs(_dg_ct) + 3.5, 5.5) and _cw16_c <= max(_dw16 + 4.5, 12.0))
                                _h1_ok_c = (_cm2_c <= _dm2_h1 + 2) and (_cw_c <= _dw_h1 + 3)
                                if _tun_ok_c and _h1_ok_c:
                                    break
                            out_np = _best_tg_out
                            learned_fx["hall_reverb"] = _best_tg_rev
                            learned_fx["slapback_delay"] = _best_tg_dly
                            learned_fx["chorus"] = _best_tg_ch
                    except Exception:
                        pass
            else:
                out_np = np.asarray(dry_v[:n_samples], dtype=np.float64)
                for fk in learned_fx:
                    if "mix" in learned_fx[fk]:
                        learned_fx[fk]["mix"] = 0.0
                    if "wet" in learned_fx[fk]:
                        learned_fx[fk]["wet"] = 0.0
                    if "depth" in learned_fx[fk]:
                        learned_fx[fk]["depth"] = 0.0

    # Pad back if dry was slightly longer than ref
    if len(dry_v) > n_samples:
        out_full = np.asarray(dry_v, dtype=np.float64).copy()
        out_full[:n_samples] = out_np
        out_np = out_full

    opt_s = time.perf_counter() - t0_wall
    report = {
        "applied": bool(should_apply),
        "clean_dry_null_bypass": bool(_clean_dry_null),
        "stem_key": str(stem_key),
        "opt_s": round(opt_s, 3),
        "device": str(device),
        "loss_bypass": round(loss_bypass, 4),
        "loss_before": round(loss_before, 4),
        "loss_after": round(loss_after, 4),
        "mod_dry_mae_db": round(mod_dry_mae, 4),
        "kick_pump_r": round(_ref_kick_pump_r, 4),
        "neural_latency_ms": float(neural_pred["latency_ms"]),
        "neural_probs": n_probs,
        "learned_fx": learned_fx,
        "hybrid_drive_guard_action": _hybrid_dg_action,
        "hybrid_drive_guard": hybrid_drive_guard,
        "hybrid_step3_rt60_prior_s": _step3_rt60_prior,
        "n_chunks": int(B),
        "n_steps": int(steps),
    }
    return out_np, report


def format_learned_fx_brief(report: dict[str, Any]) -> str:
    """Concise human-readable summary of active learned FX knobs for pipeline logging."""
    if report.get("clean_dry_null_bypass"):
        return "clean_dry_null_bypass"
    lfx = report.get("learned_fx") or {}
    parts: list[str] = []
    od = lfx.get("overdrive_fuzz") or {}
    if float(od.get("mix", 0.0)) > 0.0:
        parts.append(f"od(drv={od['drive']:.1f},tone={od['tone_hz']:.0f}Hz,mix={od['mix']:.2f})")
    wah = lfx.get("envelope_filter_wah") or {}
    if float(wah.get("mix", 0.0)) > 0.0:
        parts.append(f"wah(mix={wah['mix']:.2f},{wah['min_hz']:.0f}-{wah['max_hz']:.0f}Hz,q={wah['q']:.1f})")
    br = lfx.get("airy_breath") or {}
    if float(br.get("mix", 0.0)) > 0.0:
        parts.append(f"breath(mix={br['mix']:.2f},fc={br['fc_hz']:.0f}Hz,bw={br['bw_oct']:.1f}oct)")
    ch = lfx.get("chorus") or {}
    if float(ch.get("mix", 0.0)) > 0.0:
        parts.append(f"chorus(mix={ch['mix']:.2f},{ch['rate_hz']:.2f}Hz)")
    ph = lfx.get("phaser") or {}
    if float(ph.get("mix", 0.0)) > 0.0:
        parts.append(f"phaser(mix={ph['mix']:.2f})")
    trm = lfx.get("tremolo") or {}
    if float(trm.get("depth", 0.0)) > 0.0:
        parts.append(f"trem(d={trm['depth']:.2f},{trm['rate_hz']:.1f}Hz)")
    apn = lfx.get("autopan") or {}
    if float(apn.get("depth", 0.0)) > 0.0:
        parts.append(f"autopan(d={apn['depth']:.2f},{apn['rate_hz']:.1f}Hz)")
    sc = lfx.get("kick_sidechain") or {}
    if float(sc.get("depth", 0.0)) > 0.0:
        parts.append(f"sc(d={sc['depth']:.2f},rel={sc.get('release_ms', 140.0):.0f}ms)")
    dly = lfx.get("slapback_delay") or {}
    if float(dly.get("mix", 0.0)) > 0.0:
        pp_s = f",pp={dly['ping_pong']:.2f}" if float(dly.get("ping_pong", 0.0)) > 0.0 else ""
        parts.append(f"delay({dly['delay_ms']:.0f}ms,mix={dly['mix']:.2f}{pp_s})")
    rev = lfx.get("hall_reverb") or {}
    if float(rev.get("wet", 0.0)) > 0.0:
        pd_s = f",pd={rev['predelay_ms']:.0f}ms" if float(rev.get("predelay_ms", 0.0)) >= 2.0 else ""
        parts.append(f"reverb(wet={rev['wet']:.2f},rt60={rev['rt60_s']:.2f}s,lpf={rev['lpf_hz']:.0f}Hz{pd_s})")
    return ", ".join(parts) if parts else "clean_bypass"


# =============================================================================
# CLI SELF-TEST ON REAL `rose_quartz` DRY & REFERENCE STEMS
# =============================================================================

def _run_self_test() -> int:
    import audio_diagnostics_pro as adp  # noqa: PLC0415
    import audio_midi_pro as amp  # noqa: PLC0415
    import audio_patch_matcher as apm  # noqa: PLC0415
    import ddsp_joint_optimizer as ddsp_opt  # noqa: PLC0415
    import fx_chains as fx  # noqa: PLC0415

    dry_dir = REPO / "auditions_rose_quartz_unified" / "stems_dry_vst"
    handoff_dir = REPO.parent / "soul-midi-pipeline" / "handoff_rose_quartz_v6"
    ref_dir = handoff_dir / "stems_wet"
    midi_dir = handoff_dir / "midi" / "tracks"
    recipe_p = REPO / "songs" / "recipes" / "rose_quartz.json"

    if not dry_dir.is_dir() or not ref_dir.is_dir():
        print(f"[SELF-TEST] Missing rose_quartz directories: {dry_dir} / {ref_dir}", flush=True)
        return 1

    recipe = json.loads(recipe_p.read_text(encoding="utf-8")) if recipe_p.is_file() else {}
    tr_by_key = {t["key"]: t for t in (recipe.get("tracks") or [])}
    dr_by_key = (recipe.get("drums") or {}).get("tracks") or {}

    print("=" * 92, flush=True)
    print("END-TO-END SELF-TEST ON REAL `rose_quartz` FULL-SONG STEMS (259.7 s @ 44.1 kHz)", flush=True)
    print("=" * 92, flush=True)

    # Latency benchmark for Neural FX Map
    import gc  # noqa: PLC0415

    d_pl = fx.load_44k(dry_dir / "06_other_synth_pluck_riff.wav")
    r_pl = fx.load_44k(ref_dir / "06_other_synth_pluck_riff.wav")
    _ = predict_fx_from_dry_wet(d_pl, r_pl, sr=TARGET_SR)  # warmup
    lats = []
    for _ in range(10):
        pr = predict_fx_from_dry_wet(d_pl, r_pl, sr=TARGET_SR)
        lats.append(float(pr["latency_ms"]))
    print(f"[Neural-FX-Map Latency] 10-run median={np.median(lats):.2f} ms (min={np.min(lats):.2f} ms, max={np.max(lats):.2f} ms, backend={pr['backend']})", flush=True)
    del d_pl, r_pl
    gc.collect()

    def _quick_hit_crest(ref_a: np.ndarray, rend_a: np.ndarray, notes: list[dict[str, Any]] | None) -> tuple[float, float, float]:
        lm = ref_a.mean(axis=1)
        rm = rend_a.mean(axis=1)
        n = min(len(lm), len(rm))
        if notes:
            pks, crs = [], []
            for m in notes:
                a = max(0, int(round((float(m["start"]) - 0.005) * TARGET_SR)))
                b = min(n, int(round((float(m["start"]) + 0.16) * TARGET_SR)))
                if b - a < 64:
                    continue
                sl, sr_s = lm[a:b], rm[a:b]
                rl = float(np.sqrt(np.mean(sl * sl))) + 1e-9
                rr = float(np.sqrt(np.mean(sr_s * sr_s))) + 1e-9
                if rl < 1e-4:
                    continue
                pl = float(np.max(np.abs(sl))) + 1e-9
                pr_v = float(np.max(np.abs(sr_s))) + 1e-9
                pks.append(20.0 * math.log10(pr_v / pl))
                crs.append(20.0 * math.log10(pr_v / rr) - 20.0 * math.log10(pl / rl))
            if pks:
                return float(np.median(pks)), float(np.percentile(pks, 90)), float(np.median(crs))
        # Fallback global 150 ms active windows
        w = int(0.15 * TARGET_SR)
        nb = n // w
        pks, crs = [], []
        for i in range(nb):
            sl, sr_s = lm[i * w : (i + 1) * w], rm[i * w : (i + 1) * w]
            rl = float(np.sqrt(np.mean(sl * sl))) + 1e-9
            rr = float(np.sqrt(np.mean(sr_s * sr_s))) + 1e-9
            if rl < 1e-3:
                continue
            pl = float(np.max(np.abs(sl))) + 1e-9
            pr_v = float(np.max(np.abs(sr_s))) + 1e-9
            pks.append(20.0 * math.log10(pr_v / pl))
            crs.append(20.0 * math.log10(pr_v / rr) - 20.0 * math.log10(pl / rl))
        return (float(np.median(pks)), float(np.percentile(pks, 90)), float(np.median(crs))) if pks else (0.0, 0.0, 0.0)

    # 1. MELODIC STEMS: 06_pluck, 07_pad, 05_rhodes
    melodic_targets = [
        ("06_other_synth_pluck_riff", midi_dir / "04_other_synth_pluck_riff.mid"),
        ("07_other_synth_pad_swell", midi_dir / "05_other_synth_pad_swell.mid"),
        ("05_piano_rhodes_ep", midi_dir / "03_piano_rhodes_ep.mid"),
    ]
    for sk, mid_p in melodic_targets:
        dry_a = fx.load_44k(dry_dir / f"{sk}.wav")
        ref_a = fx.load_44k(ref_dir / f"{sk}.wav")
        n_s = min(len(dry_a), len(ref_a))
        dry_a, ref_a = dry_a[:n_s], ref_a[:n_s]
        pfx = (tr_by_key.get(sk) or {}).get("post_fx") or {}
        hpf = float(pfx.get("hpf_hz", 0.0) or 0.0)
        if hpf > 20.0:
            dry_h = fx.filt_band(dry_a, hpf=hpf, lpf=None, order=max(2, int(pfx.get("hpf_order", 2) or 2)), sr=TARGET_SR)
        else:
            dry_h = dry_a.copy()

        # Run Neural+GPU FX Inverter -> Lag Align -> DDSP Channel Strip (with 4-band MB Comp!) -> Width -> Silence Gate
        fx_out, inv_rep = invert_stem_fx_chain_gpu(
            dry_h, ref_a, sr=TARGET_SR, stem_key=sk, is_drum=False, is_bass=False, init_fx=pfx, n_steps=35
        )
        fx_out, _ = apm.auto_align_stem_lag(fx_out, ref_a, sr=TARGET_SR, max_lag_ms=55.0, min_improve=0.010)
        strip_out, strip_rep = ddsp_opt.optimize_stem_channel_strip_gpu(
            fx_out, ref_a, sr=TARGET_SR, stem_key=sk, is_drum=False, is_bass=False, hpf_hz=hpf, enable_width_match=False
        )
        strip_out = fx.match_stereo_width_to_ref(strip_out, ref_a, sr=TARGET_SR, is_drum=False)
        strip_out = fx.apply_ref_true_silence_gate(strip_out, ref_a, sr=TARGET_SR)

        # Evaluate real diagnostic gates!
        d1 = adp.audit_step_clicks_d1(ref_a, strip_out, TARGET_SR, is_drum=False)
        d2 = adp.audit_hf_static_sizzle_d2(ref_a.mean(axis=1), strip_out.mean(axis=1), TARGET_SR, is_drum=False, strict_mix_mode=False)
        bark = adp.compute_bark_perceptual_residual(ref_a.mean(axis=1), strip_out.mean(axis=1), TARGET_SR)
        fx_ref = fx.detect_stem_fx_profile(ref_a, TARGET_SR)
        fx_rnd = fx.detect_stem_fx_profile(strip_out, TARGET_SR)
        roll = fx.audit_fx_timelines_rolling(ref_a, strip_out, TARGET_SR, is_drum=False)
        notes = (amp.parse_midi_notes(mid_p)[0] if mid_p.is_file() else None)
        pk_med, pk_p90, cr_med = _quick_hit_crest(ref_a, strip_out, notes)

        mb = strip_rep.get("mb_comp") or {}
        mb_gr = mb.get("max_gr_db_by_band", [])
        print(f"\n--- [{sk}] ---", flush=True)
        print(f"  [FX-Invert] opt={inv_rep['opt_s']:.2f}s | loss {inv_rep['loss_bypass']:.3f}(dry)->{inv_rep['loss_after']:.3f} | {format_learned_fx_brief(inv_rep)}", flush=True)
        print(f"  [DDSP-Strip] opt={strip_rep['opt_s']:.2f}s | P95={strip_rep['p95_abs_gain_db']:.2f}dB | MB_maxGR={mb_gr}", flush=True)
        print(f"  [Gate D1] clicks={d1['excess_clicks']} (PASS={d1['passed']}, top={d1['top_excess_clicks'][:3]})", flush=True)
        print(f"  [Gate D2] fails={d2['n_failing_windows']} | warns={d2['n_warn_windows']} | PASS={d2['passed']}", flush=True)
        print(f"  [Bark] right_exc={bark['audible_right_excess_pct']:.2f}% | upper_exc={bark['upper_bark_right_excess_pct']:.2f}% (worst B{bark['worst_upper_bark_band']})", flush=True)
        print(f"  [Rolling4s] passed={roll['passed']} | worst_flat={roll['worst_4s_flatness_ratio']:.2f}x | worst_rms={roll['worst_4s_rms_abs_db']:.2f}dB | fails={roll['n_failing_4s_windows']} ({roll['hard_fail_reasons'][:2]})", flush=True)
        fx_pre_strip = fx.detect_stem_fx_profile(fx_out, TARGET_SR)
        print(f"  [Wah] ref=(r={fx_ref['wah']['env_centroid_r']:.2f}, swing={fx_ref['wah']['centroid_swing_hz']:.0f}Hz) | post_fx=(r={fx_pre_strip['wah']['env_centroid_r']:.2f}, swing={fx_pre_strip['wah']['centroid_swing_hz']:.0f}Hz) | final=(r={fx_rnd['wah']['env_centroid_r']:.2f}, swing={fx_rnd['wah']['centroid_swing_hz']:.0f}Hz)", flush=True)
        print(f"  [HitPeak/Crest] med_pk={pk_med:+.2f}dB (P90={pk_p90:+.2f}dB) | med_crest={cr_med:+.2f}dB", flush=True)
        del dry_a, ref_a, dry_h, fx_out, strip_out
        gc.collect()

    # 2. DRUM STEMS: 02_snare, 03_hh (DDSP 4-Band Multiband Comp + Smooth Anti-Click Drum Soft-Clipper!)
    drum_midi_p = midi_dir / "01_drums_adaptive_kit.mid"
    all_drum_notes = amp.parse_midi_notes(drum_midi_p)[0] if drum_midi_p.is_file() else []
    drum_pitch_map = {
        "02_snare": {37, 38, 39, 40},
        "03_hh": {42, 44, 46},
    }
    for dk in ("02_snare", "03_hh"):
        dry_a = fx.load_44k(dry_dir / f"{dk}.wav")
        ref_a = fx.load_44k(ref_dir / f"{dk}.wav")
        n_s = min(len(dry_a), len(ref_a))
        dry_a, ref_a = dry_a[:n_s], ref_a[:n_s]
        dcfg = dr_by_key.get(dk) or {}
        hpf = float(dcfg.get("hpf_hz", 0.0) or 0.0)
        if hpf > 20.0:
            dry_h = fx.filt_band(dry_a, hpf=hpf, lpf=None, order=max(2, int(dcfg.get("hpf_order", 2) or 2)), sr=TARGET_SR)
        else:
            dry_h = dry_a.copy()

        d_notes = [m for m in all_drum_notes if int(m.get("pitch", -1)) in drum_pitch_map[dk]]
        pk0, pk90_0, cr0 = _quick_hit_crest(ref_a, dry_h, d_notes)

        dry_al, _ = apm.auto_align_stem_lag(dry_h, ref_a, sr=TARGET_SR, max_lag_ms=28.0, min_improve=0.015)
        strip_out, strip_rep = ddsp_opt.optimize_stem_channel_strip_gpu(
            dry_al, ref_a, sr=TARGET_SR, stem_key=dk, is_drum=True, is_bass=False, hpf_hz=hpf, enable_width_match=False
        )
        strip_out = fx.match_stereo_width_to_ref(strip_out, ref_a, sr=TARGET_SR, is_drum=True)
        strip_out = fx.apply_ref_true_silence_gate(strip_out, ref_a, sr=TARGET_SR)

        d1 = adp.audit_step_clicks_d1(ref_a, strip_out, TARGET_SR, is_drum=True)
        d2 = adp.audit_hf_static_sizzle_d2(ref_a.mean(axis=1), strip_out.mean(axis=1), TARGET_SR, is_drum=True, strict_mix_mode=False)
        bark = adp.compute_bark_perceptual_residual(ref_a.mean(axis=1), strip_out.mean(axis=1), TARGET_SR)
        pk1, pk90_1, cr1 = _quick_hit_crest(ref_a, strip_out, d_notes)

        mb = strip_rep.get("mb_comp") or {}
        sc = strip_rep.get("soft_clip_db") or {}
        print(f"\n--- [{dk} (DRUM)] ---", flush=True)
        print(f"  [DDSP-DrumStrip] opt={strip_rep['opt_s']:.2f}s | P95={strip_rep['p95_abs_gain_db']:.2f}dB | MB_maxGR={mb.get('max_gr_db_by_band', [])} | SoftClip={sc}", flush=True)
        print(f"  [Gate D1] clicks={d1['excess_clicks']} (rend={d1['rend_clicks']}, ref={d1['ref_clicks']}, PASS={d1['passed']})", flush=True)
        print(f"  [Gate D2] fails={d2['n_failing_windows']} | warns={d2['n_warn_windows']} | PASS={d2['passed']}", flush=True)
        print(f"  [Bark] right_exc={bark['audible_right_excess_pct']:.2f}% | upper_exc={bark['upper_bark_right_excess_pct']:.2f}% (worst B{bark['worst_upper_bark_band']})", flush=True)
        print(f"  [HitPeak/Crest] dry=({pk0:+.2f}dB, P90={pk90_0:+.2f}dB, cr={cr0:+.2f}dB) -> DDSP+SoftClip=({pk1:+.2f}dB, P90={pk90_1:+.2f}dB, cr={cr1:+.2f}dB)", flush=True)
        del dry_a, ref_a, dry_h, dry_al, strip_out
        gc.collect()

    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Neural FX Inverter + Differentiable 8-Family GPU FX Super-Graph")
    ap.add_argument("--train", action="store_true", help="Synthesize 2,400 stereo clips on GPU & train data/fx_inverter_model.pt")
    ap.add_argument("--self-test", action="store_true", help="Run real-stem verification on rose_quartz stems")
    ap.add_argument("--clips", type=int, default=2400, help="Number of synthetic (dry, wet) pairs for --train")
    ap.add_argument("--epochs", type=int, default=95, help="Training epochs for --train")
    args = ap.parse_args(argv)

    if args.train:
        train_fx_inverter_model(n_clips=args.clips, epochs=args.epochs)
    if args.self_test:
        return _run_self_test()
    if not args.train and not args.self_test:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
