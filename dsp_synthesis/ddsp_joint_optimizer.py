#!/usr/bin/env python3
"""
GPU Differentiable DSP (DDSP) Joint Optimizer (`ddsp_joint_optimizer.py`) for `agent-sound-search`.

Implements Pillars 1 & 2 of the architectural reset:
  1. `optimize_stem_channel_strip_gpu(...)`:
     Replaces the competing 12-module post-FX band-aid cascade with ONE unified differentiable
     studio channel strip jointly optimized with Adam on PyTorch CUDA (~1.5-3.5 s per 260 s stem,
     clean CPU fallback):
       - Smooth section-varying 2nd-order zero-ringing LPF `lpf_hz(s)` + clean HPF (`hpf_hz > 20`)
       - Smooth 16-band log-spaced studio section EQ `eq_db(s, b)` strictly bounded to `+-max_eq_db`
       - Smooth macro phrase fader `gain_db(t)` (`~250 ms` grid, `>= 180 ms` Gaussian smooth, `+-max_gain_db`)
       - Smooth section M/S stereo width (`0.0..2.2`) & L/R pan balance (`+-4.5 dB`)
     Trained under a single unified 5-term perceptual loss (24-band Zwicker Bark L1+L2, asymmetric
     upper-Bark B17-B23 + 10-20 kHz softplus excess guard, 250 ms + 4 s active RMS arc + global parity,
     stereo side-share & L/R balance, and work-budget/smoothness regularization).

  2. `optimize_full_mix_to_orig_gpu(...)`:
     Jointly optimizes static mix faders (`+-max_fader_db`), gentle 8-band static console EQ
     (`+-max_eq_db`), and smooth 16 s section fader rides (`+-max_section_ride_db`) across ALL
     mutable stems simultaneously against the TRUE lossless `orig_mix` while holding `anchor_keys`
     (e.g. vocals, frozen stems) 100% untouched. Reconstructs only mutable stems via exact
     Hann-window `torch.istft` so `sum(updated_stems) == premaster` is 100% bit-exact.

Concurrency & Safety:
  - Uses a module-level `_CUDA_OPT_LOCK` (`threading.Lock`) around all CUDA execution so
    MainProcess `ThreadPoolExecutor` workers share one warm CUDA context with zero VRAM races.
  - Falls back cleanly to PyTorch CPU in spawned subprocesses or non-CUDA environments.
"""
from __future__ import annotations

import contextlib
import math
import multiprocessing
import os
import threading
import time
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

_CUDA_OPT_LOCK = threading.Lock()
_TORCH_CACHE: dict[str, Any] = {"checked": False, "torch": None, "cuda_ok": False, "wins": {}}

_N_FFT = 2048
_HOP = 512


def _import_torch():
    if not _TORCH_CACHE["checked"]:
        with _CUDA_OPT_LOCK:
            if not _TORCH_CACHE["checked"]:
                import torch  # noqa: PLC0415

                disable = os.environ.get("DISABLE_GPU_DSP", "").strip().lower() in ("1", "true", "yes")
                in_main = multiprocessing.current_process().name == "MainProcess"
                cuda_ok = (not disable) and in_main and bool(torch.cuda.is_available())
                _TORCH_CACHE["torch"] = torch
                _TORCH_CACHE["cuda_ok"] = cuda_ok
                _TORCH_CACHE["checked"] = True
    return _TORCH_CACHE["torch"], bool(_TORCH_CACHE["cuda_ok"])


def _get_device():
    torch, cuda_ok = _import_torch()
    return torch, (torch.device("cuda") if cuda_ok else torch.device("cpu"))


def _get_hann_window(torch, n_fft: int, device) -> Any:
    key = (int(n_fft), str(device))
    w = _TORCH_CACHE["wins"].get(key)
    if w is None:
        w = torch.hann_window(int(n_fft), periodic=True, dtype=torch.float32, device=device)
        _TORCH_CACHE["wins"][key] = w
    return w


def _as_stereo_view(arr: np.ndarray) -> np.ndarray:
    """Return a zero-copy 2-channel stereo view/array without expensive full-array CPU nan_to_num copies."""
    a = np.asarray(arr)
    if a.ndim == 1:
        return np.column_stack([a, a])
    if a.ndim == 2 and a.shape[1] == 1:
        return np.column_stack([a[:, 0], a[:, 0]])
    if a.ndim == 2 and a.shape[1] > 2:
        return a[:, :2]
    return a


def _as_stereo_f64(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(_as_stereo_view(arr), dtype=np.float64)
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0, copy=False)


def _to_mono_f32(arr: np.ndarray, n: int) -> np.ndarray:
    """Fast float32 mono-sum extraction (`0.5 * (L + R)`) of length `n`."""
    a = np.asarray(arr)
    if a.ndim == 1:
        m = np.asarray(a[:n], dtype=np.float32)
    elif a.shape[1] == 1:
        m = np.asarray(a[:n, 0], dtype=np.float32)
    else:
        m = (a[:n, 0].astype(np.float32, copy=False) + a[:n, 1].astype(np.float32, copy=False)) * np.float32(0.5)
    if len(m) < n:
        out = np.zeros(n, dtype=np.float32)
        out[: len(m)] = m
        return out
    return m


def _apply_clean_hpf(arr: np.ndarray, hpf_hz: float, sr: int) -> np.ndarray:
    if hpf_hz <= 20.0 or len(arr) < 64:
        return arr
    wn = min(float(hpf_hz), float(sr) * 0.44) / (0.5 * float(sr))
    sos = butter(2, wn, btype="high", output="sos")
    out = np.empty_like(arr, dtype=np.float64)
    for ch in range(2):
        out[:, ch] = sosfiltfilt(sos, arr[:, ch])
    return out


def _bark_scale_np(f_hz: np.ndarray) -> np.ndarray:
    """Exact Traunmuller / Zwicker critical-band Bark scale matching `audio_diagnostics_pro.py`."""
    return 13.0 * np.arctan(0.00076 * f_hz) + 3.5 * np.arctan((f_hz / 7500.0) ** 2)


def _build_bark_matrix_np(freqs_hz: np.ndarray, n_bark: int = 24) -> np.ndarray:
    barks = _bark_scale_np(freqs_hz)
    B = np.zeros((n_bark, len(freqs_hz)), dtype=np.float32)
    for b in range(n_bark):
        m = (barks >= float(b)) & (barks < float(b + 1))
        if np.any(m):
            B[b, m] = 1.0
    return B


def _build_log_freq_basis_np(freqs_hz: np.ndarray, band_hz: np.ndarray) -> np.ndarray:
    """Build smooth convex `(n_f, n_bands)` interpolation matrix in log-frequency.

    Each row is non-negative and sums to 1.0 so any bounded per-band EQ in `[-M, +M]`
    interpolates strictly inside `[-M, +M]` with zero Gibbs overshoot.
    """
    n_f = len(freqs_hz)
    n_b = len(band_hz)
    f_safe = np.maximum(freqs_hz, 1.0)
    log_f = np.log(f_safe)
    log_b = np.log(np.asarray(band_hz, dtype=np.float64))
    W = np.zeros((n_f, n_b), dtype=np.float64)
    for i, lf in enumerate(log_f):
        if lf <= log_b[0]:
            W[i, 0] = 1.0
        elif lf >= log_b[-1]:
            W[i, -1] = 1.0
        else:
            j = int(np.searchsorted(log_b, lf)) - 1
            j = max(0, min(n_b - 2, j))
            t = (lf - log_b[j]) / max(log_b[j + 1] - log_b[j], 1e-12)
            # Cosine easing (smoothstep) gives C1-continuous derivative at every EQ band knot
            # while remaining strictly convex in [0, 1] with row sum == 1.0.
            t_sm = 0.5 * (1.0 - math.cos(math.pi * t))
            W[i, j] = 1.0 - t_sm
            W[i, j + 1] = t_sm
    # Light 3-bin smoothing pass ONLY above 300 Hz (where df=21.5Hz < 1.2 st); below 300 Hz,
    # 3-bin linear averaging spans +-5.8 semitones and blurs 43 Hz sub boosts onto 82 Hz E2 cuts!
    if n_f >= 5:
        i_sm0 = max(1, int(np.searchsorted(freqs_hz, 300.0)))
        if i_sm0 < n_f - 1:
            W_sm = W.copy()
            W_sm[i_sm0:-1] = 0.25 * W[i_sm0 - 1 : -2] + 0.50 * W[i_sm0:-1] + 0.25 * W[i_sm0 + 1 :]
            W_sm /= np.maximum(W_sm.sum(axis=1, keepdims=True), 1e-12)
            W = W_sm
    return W.astype(np.float32)


def _build_chroma_matrix_np(freqs_hz: np.ndarray, f_lo: float = 65.0, f_hi: float = 2400.0) -> np.ndarray:
    """Build `(12, n_f)` smooth triangular pitch-class chroma projection matrix for Gate-H1 alignment."""
    n_f = len(freqs_hz)
    C = np.zeros((12, n_f), dtype=np.float32)
    for i, f in enumerate(freqs_hz):
        if f < f_lo or f > f_hi:
            continue
        midi_f = 69.0 + 12.0 * math.log2(float(f) / 440.0)
        pc_f = midi_f % 12.0
        p0 = int(math.floor(pc_f)) % 12
        p1 = (p0 + 1) % 12
        frac = float(pc_f - math.floor(pc_f))
        C[p0, i] += np.float32(1.0 - frac)
        C[p1, i] += np.float32(frac)
    return C


def _build_cqt60_matrix_np(
    freqs_hz: np.ndarray,
    a4_ref_hz: float = 440.0,
    p_min: int = 36,
    p_max: int = 95,
) -> np.ndarray:
    """Build `(60, n_f)` non-folded octave-aware `C2-B6` (`MIDI 36..95`) projection matrix.

    Preserves octave distinctions flattened by 12-bin chroma so `DDSP-Strip` aligns
    Gate 7 (`octave_aware_precision`) and Gate 12 (`missed`/`wrong` pitch bins) directly
    inside the existing `<= 11.4 dB` work budget.
    """
    n_p = int(p_max - p_min + 1)
    n_f = len(freqs_hz)
    Q = np.zeros((n_p, n_f), dtype=np.float32)
    df = float(freqs_hz[1] - freqs_hz[0]) if n_f > 1 else 21.533
    a4 = float(a4_ref_hz) if float(a4_ref_hz) > 300.0 else 440.0
    for idx, p in enumerate(range(p_min, p_max + 1)):
        f0 = a4 * (2.0 ** ((float(p) - 69.0) / 12.0))
        bw = max(df * 0.72, f0 * (2.0 ** (0.5 / 12.0) - 2.0 ** (-0.5 / 12.0)) * 0.60)
        w = np.exp(-0.5 * ((freqs_hz.astype(np.float64) - f0) / max(bw, 1e-6)) ** 2)
        w[freqs_hz < 20.0] = 0.0
        s = float(np.sum(w))
        if s > 1e-12:
            Q[idx] = (w / s).astype(np.float32)
        else:
            Q[idx, int(np.argmin(np.abs(freqs_hz - f0)))] = 1.0
    return Q


def _build_time_interp_matrix_np(n_knots: int, n_t: int) -> np.ndarray:
    """Build convex `(n_knots, n_t)` linear/cosine-eased section interpolation matrix.

    Columns sum to 1.0 and entries are non-negative, guaranteeing smooth crossfades across
    sections with zero clicks and strict bound preservation.
    """
    if n_knots <= 1:
        return np.ones((1, n_t), dtype=np.float32)
    W = np.zeros((n_knots, n_t), dtype=np.float64)
    pos = np.linspace(0.0, float(n_knots - 1), n_t)
    idx0 = np.floor(pos).astype(np.int64)
    idx0 = np.clip(idx0, 0, n_knots - 2)
    frac = np.clip(pos - idx0, 0.0, 1.0)
    # Smoothstep cosine easing for zero slope discontinuity at section boundaries
    w1 = 0.5 * (1.0 - np.cos(np.pi * frac))
    w0 = 1.0 - w1
    cols = np.arange(n_t)
    W[idx0, cols] = w0
    W[idx0 + 1, cols] = w1
    return W.astype(np.float32)


def _stft_torch(torch, x_ch_n, win, n_fft: int = _N_FFT, hop: int = _HOP):
    """Exact SciPy-parity complex64 STFT on torch device. Input shape: `(C, N)` float32."""
    n_samp = int(x_ch_n.shape[-1])
    rem = n_samp % hop
    pad_r = (hop - rem) if rem != 0 else 0
    if pad_r > 0:
        x_in = torch.nn.functional.pad(x_ch_n, (0, pad_r), mode="constant", value=0.0)
    else:
        x_in = x_ch_n
    scale = win.sum()
    Z = torch.stft(
        x_in,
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
    return Z / scale


def _istft_torch(torch, Z_ch_f_t, win, length: int, n_fft: int = _N_FFT, hop: int = _HOP):
    """Exact inverse of `_stft_torch` returning `(C, length)` float32."""
    scale = win.sum()
    return torch.istft(
        Z_ch_f_t * scale,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        normalized=False,
        onesided=True,
        length=int(length),
    )


def _make_gaussian_kernel_1d(torch, sigma_frames: float, device):
    radius = max(1, int(math.ceil(3.0 * float(sigma_frames))))
    t = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (t / max(float(sigma_frames), 1e-4)) ** 2)
    k = k / k.sum()
    return k.view(1, 1, -1), radius


def _smooth_1d_torch(torch, x_1d, kernel_1_1_k, radius: int):
    F = torch.nn.functional
    inp = x_1d.view(1, 1, -1)
    inp = F.pad(inp, (radius, radius), mode="replicate")
    return F.conv1d(inp, kernel_1_1_k).view(-1)


def _build_mb4_crossover_matrix_np(freqs_hz: np.ndarray) -> np.ndarray:
    """Build smooth C1 power-complementary 4-band studio crossover matrix `(4, n_f)`.

    Bands:
      0: Low       (< 200 Hz)
      1: Low-Mid   (200 Hz - 1000 Hz)
      2: High-Mid  (1000 Hz - 4500 Hz)
      3: High      (4500 Hz - 16000+ Hz)
    Columns sum identically to 1.0 across all frequencies (Linkwitz-Riley magnitude parity).
    """
    f = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 1.0)
    # 4th-order Butterworth squared transition probabilities around 200, 1000, 4500 Hz
    def _lp_sq(fc: float) -> np.ndarray:
        r = (f / fc) ** 4
        return 1.0 / (1.0 + r)

    lp1 = _lp_sq(200.0)
    lp2 = _lp_sq(1000.0)
    lp3 = _lp_sq(4500.0)

    m0 = lp1
    m1 = np.maximum(0.0, lp2 - lp1)
    m2 = np.maximum(0.0, lp3 - lp2)
    m3 = np.maximum(0.0, 1.0 - lp3)
    M = np.stack([m0, m1, m2, m3], axis=0)
    M /= np.maximum(M.sum(axis=0, keepdims=True), 1e-12)
    return M.astype(np.float32)


def _build_causal_exp_bank_torch(torch, release_ms_list: tuple[float, ...], hop_s: float, device):
    """Build `(K, 1, L)` causal exponential smoothing kernels for differentiable compressor release."""
    max_ms = max(release_ms_list)
    k_len = max(5, min(64, int(math.ceil((3.5 * max_ms * 0.001) / max(hop_s, 1e-4))) + 1))
    t_fr = torch.arange(k_len, dtype=torch.float32, device=device)  # 0 .. k_len-1
    rows = []
    for rel_ms in release_ms_list:
        tau_fr = max(1.0, (float(rel_ms) * 0.001) / max(hop_s, 1e-4))
        w = torch.exp(-t_fr / tau_fr)
        w = (w / w.sum()).flip(0)  # causal conv1d puts t=0 at the rightmost tap!
        rows.append(w)
    return torch.stack(rows, dim=0).unsqueeze(1), k_len  # (K, 1, k_len)


def _soft_clip_c2_2x_gpu(
    torch,
    x_bc_n,
    ceil_lin,
    knee_db,
    makeup_lin,
    sr: int,
    *,
    antialias_lpf_hz: float = 18000.0,
):
    """Differentiable C-infinity (C2-smooth) 2x FFT-oversampled drum soft-clipper.

    Zero clicks (Gate D1 = 0), zero aliasing foldback, strictly unity gain below knee!
    Input `x_bc_n`: `(B, C, N)` float32.
    """
    F = torch.nn.functional
    B, C, N = x_bc_n.shape
    device = x_bc_n.device
    pad_n = (2 - (N % 2)) % 2
    x_p = F.pad(x_bc_n, (0, pad_n)) if pad_n > 0 else x_bc_n
    Np = x_p.shape[-1]

    # Exact bandlimited 2x FFT upsample
    X_f = torch.fft.rfft(x_p, n=Np, dim=-1)
    n_f1 = X_f.shape[-1]
    x_up = torch.fft.irfft(F.pad(X_f, (0, Np)), n=2 * Np, dim=-1) * 2.0

    # C-infinity soft-knee saturation: unity below A, smooth tanh asymptote to T = ceil_lin
    T = torch.clamp(ceil_lin, min=1e-4)
    knee_frac = torch.pow(10.0, -torch.clamp(knee_db, min=1.0, max=8.0) * 0.05)  # in (0.40, 0.89)
    A = T * knee_frac
    H = torch.clamp(T - A, min=1e-5)
    soft_s = torch.clamp(0.28 * H, min=1e-5)

    a = x_up.abs()
    exc = F.softplus((a - A) / soft_s) * soft_s
    a_out = a - exc + H * torch.tanh(exc / H)
    # Smooth zero-crossing-safe scaling (a_out / a -> 1 smoothly as a -> 0!)
    y_up = x_up * (a_out / (a + 1e-9))

    # Exact brickwall anti-aliased 2x downsample + smooth anti-alias tone rolloff
    Y_up_f = torch.fft.rfft(y_up, n=2 * Np, dim=-1)
    Y_f = Y_up_f[..., :n_f1] * 0.5
    freqs = torch.fft.rfftfreq(Np, d=1.0 / float(sr), device=device, dtype=torch.float32).view(1, 1, -1)
    fc_aa = float(np.clip(antialias_lpf_hz, 4000.0, 0.43 * float(sr)))
    H_aa = 1.0 / torch.sqrt(1.0 + (freqs / fc_aa) ** 6)
    y_out = torch.fft.irfft(Y_f * H_aa, n=Np, dim=-1)[..., :N]
    return y_out * makeup_lin


def _apply_soft_clip_full_length_no_grad(
    torch,
    y2_t,
    ceil_lin: float,
    knee_db: float,
    makeup_lin: float,
    sr: int,
    *,
    antialias_lpf_hz: float = 18000.0,
):
    """Overlap-add full-length application of `_soft_clip_c2_2x_gpu` to `(2, N)` stereo tensor (zero clicks!)."""
    n_samples = int(y2_t.shape[-1])
    device = y2_t.device
    c_t = torch.tensor(float(ceil_lin), dtype=torch.float32, device=device)
    k_t = torch.tensor(float(knee_db), dtype=torch.float32, device=device)
    m_t = torch.tensor(float(makeup_lin), dtype=torch.float32, device=device)

    blk = min(n_samples, int(round(12.0 * sr)))
    if blk % 2 == 1:
        blk -= 1
    ov = min(4096, blk // 4)
    if n_samples <= blk:
        return _soft_clip_c2_2x_gpu(torch, y2_t.unsqueeze(0), c_t, k_t, m_t, sr, antialias_lpf_hz=antialias_lpf_hz)[0]

    step = blk - ov
    out_acc = torch.zeros_like(y2_t)
    w_sum = torch.zeros((1, n_samples), dtype=torch.float32, device=device)
    fade = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, ov, device=device)))
    pos = 0
    while pos < n_samples:
        end = min(n_samples, pos + blk)
        seg = y2_t[:, pos:end].unsqueeze(0)
        seg_out = _soft_clip_c2_2x_gpu(torch, seg, c_t, k_t, m_t, sr, antialias_lpf_hz=antialias_lpf_hz)[0]
        w = torch.ones((1, end - pos), dtype=torch.float32, device=device)
        if pos > 0 and (end - pos) >= ov:
            w[:, :ov] *= fade
        if end < n_samples and (end - pos) >= ov:
            w[:, -ov:] *= fade.flip(0)
        out_acc[:, pos:end] += seg_out * w
        w_sum[:, pos:end] += w
        if end >= n_samples:
            break
        pos += step
    return out_acc / torch.clamp(w_sum, min=1e-6)


def _measure_ref_e95_e99_hz(ref_mono: np.ndarray, sr: int) -> tuple[float, float]:
    from scipy.signal import welch

    if len(ref_mono) < 2048 or float(np.sqrt(np.mean(ref_mono ** 2))) < 1e-7:
        return 8000.0, 14000.0
    f, P = welch(ref_mono, fs=sr, nperseg=min(8192, len(ref_mono)), noverlap=min(4096, len(ref_mono) // 2))
    band = (f >= 40.0) & (f <= min(18000.0, 0.48 * sr))
    fb, Pb = f[band], P[band]
    tot = float(np.sum(Pb))
    if tot <= 1e-20:
        return 8000.0, 14000.0
    cs = np.cumsum(Pb)
    e95 = float(fb[min(len(fb) - 1, int(np.searchsorted(cs, 0.95 * tot)))])
    e99 = float(fb[min(len(fb) - 1, int(np.searchsorted(cs, 0.99 * tot)))])
    return e95, e99


def optimize_stem_channel_strip_gpu(
    dry_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = 44100,
    *,
    stem_key: str = "",
    is_drum: bool = False,
    is_bass: bool = False,
    hpf_hz: float = 0.0,
    max_eq_db: float = 10.5,
    max_gain_db: float = 8.5,
    section_s: float = 8.0,
    n_steps: int = 50,
    enable_width_match: bool = True,
    mono_out: bool = False,
    midi_notes: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optimize a single unified differentiable studio channel strip jointly on GPU (or CPU fallback).

    Parameters jointly learned with Adam:
      a) Smooth section-varying 2nd-order zero-ringing LPF `lpf_hz(s)` + fixed clean HPF if `hpf_hz > 20`
      b) Smooth 24-band Bark-spaced studio section EQ `eq_db(s, b)` strictly bounded in `[-max_eq_db, +max_eq_db]`
      c) Smooth musical phrase dynamics `gain_db(t)` (`~50 ms` grid, `28 ms` Gaussian smooth >= 15 ms floor, `[-max_gain_db, +max_gain_db]`)
      d) Smooth section stereo M/S width (`0.0..2.2`) & L/R pan balance (`+-4.5 dB`) when enabled
    """
    t0_wall = time.perf_counter()
    dry_v = _as_stereo_view(dry_stereo)
    ref_v = _as_stereo_view(ref_stereo)
    n_samples = int(len(dry_v))

    # Align the lower 10 knots of the 24-band studio EQ to exact ISO 1/3-octave centers
    # (31.5..250 Hz, 1:1 with `L_low_mat` and `mix_audit.py`) on drums & bass so adjacent
    # fundamental/body bands (e.g. 100 Hz vs 125 Hz) never collide on a single straddling knot!
    eq_band_hz = (
        np.concatenate([
            np.array([31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0], dtype=np.float64),
            np.geomspace(315.0, 15500.0, 14),
        ])
        if (is_drum or is_bass)
        else np.geomspace(40.0, 15500.0, 24)
    )
    # 4096-pt STFT (10.77 Hz/bin, same 512-sample 11.6 ms hop!) on drums & bass cleanly separates
    # sub fundamentals (e.g. 43 Hz F1) from upper-kick body resonances (82 Hz E2 / 123 Hz B2) without
    # the +-43 Hz Hann-mainlobe overlap of 2048-pt STFT!
    n_fft_st = 4096 if (is_drum or is_bass) else _N_FFT
    torch, device = _get_device()
    # Stage 6A Arm 2 ([M-S5-N3], [P-S5-N4]): deterministic seeding for repeatable GPU/CPU Adam trajectories
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)
    # Musical macro phrase fader smoothing (>= 75 ms melodic, >= 110 ms drums) prevents
    # 28 ms rail-slamming between hits/chords that shifts peaks by +95 ms or breaks drum vel tiers!
    smooth_ms = 110.0 if is_drum else 75.0

    # Apply fixed clean HPF before optimization (accurate even down to 25-35 Hz)
    if hpf_hz > 20.0:
        dry_work = _apply_clean_hpf(np.asarray(dry_v, dtype=np.float64), float(hpf_hz), int(sr))
    else:
        dry_work = np.asarray(dry_v, dtype=np.float32)

    ref_s = ref_v[:n_samples]
    dry_rms = float(np.sqrt(np.mean(dry_work.astype(np.float32, copy=False) ** 2, dtype=np.float64) + 1e-18))
    ref_rms = float(np.sqrt(np.mean(ref_s.astype(np.float32, copy=False) ** 2, dtype=np.float64) + 1e-18))
    if n_samples < n_fft_st * 2 or dry_rms < 1e-7 or ref_rms < 1e-7:
        out_trivial = np.asarray(dry_work, dtype=np.float64).copy()
        np.nan_to_num(out_trivial, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        if mono_out:
            m = 0.5 * (out_trivial[:, 0] + out_trivial[:, 1])
            out_trivial = np.column_stack([m, m])
        return out_trivial, {
            "module": "ddsp_joint_channel_strip",
            "stem_key": str(stem_key),
            "smooth_ms": smooth_ms,
            "max_cut_db_cfg": float(max_eq_db),
            "max_boost_db_cfg": float(max_eq_db),
            "p95_abs_gain_db": 0.0,
            "max_abs_gain_db": 0.0,
            "mean_abs_gain_db": 0.0,
            "pct_cells_over_12db": 0.0,
            "loss_before": 0.0,
            "loss_after": 0.0,
            "opt_s": round(time.perf_counter() - t0_wall, 3),
            "device": str(device),
            "section_lpf_hz": [18000.0 if not is_bass else 1200.0],
            "eq_band_hz": [round(float(x), 1) for x in eq_band_hz],
            "eq_mean_db": [0.0] * len(eq_band_hz),
            "fader_p95_abs_db": 0.0,
            "fader_max_abs_db": 0.0,
            "global_trim_db": 0.0,
            "mb_comp": {"enabled": False},
            "soft_clip_db": {"enabled": False},
            "mono_out": bool(mono_out),
        }

    # Pack float32 `(4, n_samples)` once and sanitize/pre-scale directly on GPU at ~900 GB/s!
    x4_np = np.zeros((4, n_samples), dtype=np.float32)
    x4_np[0] = dry_work[:, 0].astype(np.float32, copy=False)
    x4_np[1] = dry_work[:, 1].astype(np.float32, copy=False)
    n_ref_copy = min(n_samples, len(ref_s))
    x4_np[2, :n_ref_copy] = ref_s[:n_ref_copy, 0].astype(np.float32, copy=False)
    x4_np[3, :n_ref_copy] = ref_s[:n_ref_copy, 1].astype(np.float32, copy=False)

    dur_s = float(n_samples) / float(sr)
    n_sec = max(1, int(math.ceil(dur_s / max(float(section_s), 2.0))))
    n_knots = n_sec + 1 if n_sec > 1 else 1

    # LPF range per instrument class:
    # - Bass: warm 220..1200 Hz (auto-opens on bright picked/slap bass)
    # - Drums: allow dark breakdown rolloff down to 1800 Hz (fixes 02_snare BARK18 & 03_hh B17-B23!)
    #   AND cap hi_lpf to ref_e99 * 1.25 so warm kicks NEVER open to 14 kHz (fixes 01_kick flat=4.4x!)
    # - Melodic: 1200..18000 Hz smooth section LPF
    ref_mono_probe = 0.5 * (x4_np[2] + x4_np[3])
    ref_e95, ref_e99 = _measure_ref_e95_e99_hz(ref_mono_probe, sr)
    a4_ref_hz_q60 = 440.0
    if (not is_drum) and (not is_bass):
        try:
            import audio_diagnostics_pro as _adp_q60  # noqa: PLC0415
            _a4_est, _ = _adp_q60.resolve_ref_a4_hz(ref_mono_probe, sr, is_bass=False)
            if 380.0 <= float(_a4_est) <= 500.0:
                a4_ref_hz_q60 = float(_a4_est)
        except Exception:
            a4_ref_hz_q60 = 440.0
    del ref_mono_probe
    if is_bass:
        lo_lpf = 220.0
        hi_lpf = 1200.0 if ref_e95 <= 1150.0 else float(np.clip(ref_e99 * 1.15, 1200.0, 5000.0))
    elif is_drum:
        # Reference-adaptive drum LPF floor: warm sub-kicks (ref_e99 ~ 270 Hz) and dark muffled snare
        # breakdown passages can cleanly roll off 1.5-6 kHz wire/beater noise (Gate 16 flatness <= 2.8x!),
        # while bright chorus/outro snare/hat sections stay wide open via the 5-band Rolling-4s barrier!
        lo_lpf = float(np.clip(ref_e99 * 1.35, 260.0, 720.0))
        hi_lpf = float(np.clip(max(ref_e99 * 1.25, 2800.0), 2800.0, 18000.0))
    else:
        # Smooth continuous lower bound capped at 4.2 kHz so dark passages of bright stems
        # (e.g. shimmering intros/outros that later sweep open) can cleanly roll off >= 5 kHz HF spikes
        # without ever crushing 1.4-4.2 kHz grit/presence body!
        lo_lpf = float(np.clip(min(ref_e95 * 0.90, 4200.0), 1200.0, 4200.0))
        hi_lpf = 18000.0
    log_lo_lpf = math.log(lo_lpf)
    log_hi_lpf = math.log(hi_lpf)

    # Precompute frequency grids and projection matrices on CPU (tiny, < 1 ms)
    freqs_np = np.fft.rfftfreq(n_fft_st, d=1.0 / float(sr)).astype(np.float32)
    B_mat_np = _build_bark_matrix_np(freqs_np, n_bark=24)
    W_freq_np = _build_log_freq_basis_np(freqs_np, eq_band_hz)
    M_mb_np = _build_mb4_crossover_matrix_np(freqs_np)
    mask_10_20_np = ((freqs_np >= 10000.0) & (freqs_np <= min(20000.0, 0.49 * sr))).astype(np.float32)
    mask_12_20_np = ((freqs_np >= 12000.0) & (freqs_np <= min(20000.0, 0.49 * sr))).astype(np.float32)

    do_stereo = bool(enable_width_match and (not mono_out))
    lock_ctx = _CUDA_OPT_LOCK if device.type == "cuda" else contextlib.nullcontext()

    with lock_ctx:
        F = torch.nn.functional
        win = _get_hann_window(torch, n_fft_st, device)

        x4_t = torch.from_numpy(x4_np).to(device, non_blocking=False)
        del x4_np
        torch.nan_to_num_(x4_t, nan=0.0, posinf=0.0, neginf=0.0)

        # Static active-RMS pre-scale on GPU so dry VST output offset doesn't saturate +-max_gain_db fader
        hop_rms = max(256, int(round(0.050 * sr)))
        n_blk = n_samples // hop_rms
        if n_blk >= 4:
            e_d_blk = 0.5 * (x4_t[0, : n_blk * hop_rms].pow(2) + x4_t[1, : n_blk * hop_rms].pow(2)).view(n_blk, hop_rms).mean(dim=1)
            e_r_blk = 0.5 * (x4_t[2, : n_blk * hop_rms].pow(2) + x4_t[3, : n_blk * hop_rms].pow(2)).view(n_blk, hop_rms).mean(dim=1)
            r_db_b = 10.0 * torch.log10(e_r_blk + 1e-18)
            _q95_b = float(torch.quantile(r_db_b, 0.95).item())
            # Sparse stems (e.g. 05_ride / 03_toms active < 5% of song) have Q95 inside silence: use Q995 anchor!
            _q_anchor_b = float(torch.quantile(r_db_b, 0.995).item()) if _q95_b < -55.0 else _q95_b
            act_b = r_db_b > max(-56.0, _q_anchor_b - (22.0 if _q95_b < -55.0 else 26.0))
            if int(act_b.sum().item()) >= 2:
                # REDUCTION_OK: axis=active_block_rms_pre_scale | risk=quiet_tail_bias | preserved=sparse_q995_anchor_and_fader_refines_per_frame
                r_act = float(torch.sqrt(e_r_blk[act_b].mean() + 1e-18).item())
                # REDUCTION_OK: axis=active_block_rms_pre_scale | risk=quiet_tail_bias | preserved=sparse_q995_anchor_and_fader_refines_per_frame
                d_act = float(torch.sqrt(e_d_blk[act_b].mean() + 1e-18).item())
                pre_scale = float(np.clip(r_act / max(d_act, 1e-8), 1e-3, 1e3))
            else:
                pre_scale = float(np.clip(ref_rms / max(dry_rms, 1e-8), 1e-3, 1e3))
        else:
            pre_scale = float(np.clip(ref_rms / max(dry_rms, 1e-8), 1e-3, 1e3))
        x4_t[:2].mul_(pre_scale)

        # Keep time-domain reference stereo tensor when `is_drum=True` for Stage A2 Transient Designer & Stage B Soft-Clipper.
        # On strongly high-passed hi-hats/cymbals (hpf_hz >= 900 Hz, e.g. Contract 73 1200 Hz / Lady 2000 Hz), apply
        # the exact same 0.85 * hpf_hz in-band HPF so below-HPF separator bleed never inflates transient/peak targets!
        if is_drum:
            if float(hpf_hz) >= 900.0:
                _ref_td_np = _apply_clean_hpf(np.asarray(ref_v, dtype=np.float64), 0.85 * float(hpf_hz), int(sr))
                ref_td_2 = torch.from_numpy(_ref_td_np.T.astype(np.float32, copy=True)).to(device)
            else:
                ref_td_2 = x4_t[2:4].detach().clone()
        else:
            ref_td_2 = None

        Z4 = _stft_torch(torch, x4_t, win, n_fft=n_fft_st, hop=_HOP)
        del x4_t

        Z_dL, Z_dR = Z4[0], Z4[1]
        Z_rL, Z_rR = Z4[2], Z4[3]
        n_f, n_t = int(Z_dL.shape[0]), int(Z_dL.shape[1])

        # Exact stereo power decomposition for zero-approximation real-valued autograd:
        #   Z_M = 0.5*(Z_L + Z_R), Z_S = 0.5*(Z_L - Z_R), Re(Z_M * conj(Z_S)) = 0.25*(|Z_L|^2 - |Z_R|^2)
        Z_dM = 0.5 * (Z_dL + Z_dR)
        Z_dS = 0.5 * (Z_dL - Z_dR)
        P_dM = (Z_dM.real * Z_dM.real + Z_dM.imag * Z_dM.imag).detach()
        P_dS = (Z_dS.real * Z_dS.real + Z_dS.imag * Z_dS.imag).detach()
        P_dL0 = (Z_dL.real * Z_dL.real + Z_dL.imag * Z_dL.imag).detach()
        P_dR0 = (Z_dR.real * Z_dR.real + Z_dR.imag * Z_dR.imag).detach()
        P_dX = (0.25 * (P_dL0 - P_dR0)).detach()
        del Z_dM, Z_dS, P_dL0, P_dR0

        Z_rM = 0.5 * (Z_rL + Z_rR)
        Z_rS = 0.5 * (Z_rL - Z_rR)
        P_rM = (Z_rM.real * Z_rM.real + Z_rM.imag * Z_rM.imag).detach()
        P_rS = (Z_rS.real * Z_rS.real + Z_rS.imag * Z_rS.imag).detach()
        P_rL = (Z_rL.real * Z_rL.real + Z_rL.imag * Z_rL.imag).detach()
        P_rR = (Z_rR.real * Z_rR.real + Z_rR.imag * Z_rR.imag).detach()
        del Z_rL, Z_rR, Z_rM, Z_rS, Z4

        # Reference power summaries (all constant leaf tensors)
        # Exact M-conservation identity: when `not do_stereo and not mono_out`, Stage 4 (`match_stereo_width_to_ref`)
        # holds Mono-Mid `M` strictly invariant and sets `S/M = S_ref/M_ref`, AND Cat-11 `RMS_DELTA` &
        # `reverb_release_gap` audit Mono-Mid `M` (`0.5*(L+R)`). Matching `E_M` to `E_M_ref` guarantees 0.00 dB
        # error in BOTH Mono-Mid AND post-WidthMatch total stereo RMS (even inside wide stereo reverb tails)!
        P_ref_mono = P_rM
        tot_ref_mono_f = P_ref_mono.sum(dim=0)  # (n_t,) exact mono Mid power (1:1 with Gate D2 & Cat 11!)
        P_ref_st = 0.5 * (P_rL + P_rR)
        tot_ref_st_f = P_ref_st.sum(dim=0)  # (n_t,)
        # Stage 6A Arm 2: On high-passed drums (04_hh / 05_ride with hpf_hz >= 400 Hz), measure RMS anchor strictly
        # in-band (>= 0.85 * hpf_hz) so below-HPF separator bleed in Ref never inflates high-passed cymbals +10 dB!
        m_rms_band_t = (
            torch.from_numpy((freqs_np >= 0.85 * float(hpf_hz)).astype(np.float32)).to(device).view(n_f, 1)
            if (is_drum and float(hpf_hz) >= 400.0)
            else None
        )
        _tot_ref_mono_rms = (P_ref_mono * m_rms_band_t).sum(dim=0) if m_rms_band_t is not None else tot_ref_mono_f
        _tot_ref_st_rms = (P_ref_st * m_rms_band_t).sum(dim=0) if m_rms_band_t is not None else tot_ref_st_f
        _tot_dry_mono_rms = (P_dM * m_rms_band_t).sum(dim=0) if m_rms_band_t is not None else P_dM.sum(dim=0)
        _tot_dry_st_rms = ((P_dM + P_dS) * m_rms_band_t).sum(dim=0) if m_rms_band_t is not None else (P_dM + P_dS).sum(dim=0)
        _match_mid_rms = bool((not do_stereo) and (not mono_out))
        if _match_mid_rms:
            tot_ref_f = torch.where(_tot_ref_mono_rms >= 0.10 * _tot_ref_st_rms, _tot_ref_mono_rms, _tot_ref_st_rms)
            tot_dry_f = _tot_dry_mono_rms
        elif mono_out:
            # Exact 1:1 parity with `elif mono_out:` in the optimization loop (optimizes `eM_t = P_hM.sum(dim=0)`
            # only, never pre-scaling against dropped Side energy `P_dS`!)
            tot_ref_f = _tot_ref_mono_rms
            tot_dry_f = _tot_dry_mono_rms
        else:
            tot_ref_f = _tot_ref_st_rms
            tot_dry_f = _tot_dry_st_rms  # (n_t,)
        ref_f_db = 10.0 * torch.log10(2.0 * tot_ref_f + 1e-18)
        dry_f_db = 10.0 * torch.log10(2.0 * tot_dry_f + 1e-18)
        valid_ref_db = ref_f_db[ref_f_db > -72.0]
        if valid_ref_db.numel() >= 8:
            p95_ref_db = float(torch.quantile(valid_ref_db, 0.95).item())
        else:
            p95_ref_db = float(ref_f_db.max().item())
        act_thr_db = max(-56.0, p95_ref_db - 28.0)
        act_ref = ref_f_db > act_thr_db
        act_either = (ref_f_db > act_thr_db) | (dry_f_db > max(-52.0, p95_ref_db - 24.0))
        if int(act_ref.sum().item()) < 8:
            act_ref = torch.ones(n_t, dtype=torch.bool, device=device)
        if int(act_either.sum().item()) < 8:
            act_either = torch.ones(n_t, dtype=torch.bool, device=device)

        # Move projection matrices to device
        freqs_t = torch.from_numpy(freqs_np).to(device).view(n_f, 1)  # (n_f, 1)
        B_mat = torch.from_numpy(B_mat_np).to(device)  # (24, n_f)
        # Fine 10-band 1/3-octave low-end resolution (31.5..250 Hz) for drums & bass so DDSP-Strip
        # cleanly resolves sub fundamental (e.g. 43 Hz F1) vs body resonance (82 Hz E2 / 123 Hz B2)
        # instead of lumping all of 20-100 Hz into a single Bark-0 bin!
        L_low_mat = None
        if is_drum or is_bass:
            _low_c = np.array([31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0], dtype=np.float32)
            _L_np = np.zeros((len(_low_c), n_f), dtype=np.float32)
            for _li, _fc in enumerate(_low_c):
                _flo_l = _fc / (2.0 ** (1.0 / 6.0))
                _fhi_l = _fc * (2.0 ** (1.0 / 6.0))
                _ml = (freqs_np >= _flo_l) & (freqs_np < _fhi_l)
                if not np.any(_ml):
                    _ml[int(np.argmin(np.abs(freqs_np - _fc)))] = True
                _L_np[_li, _ml] = 1.0
            L_low_mat = torch.from_numpy(_L_np).to(device)  # (10, n_f)
        W_freq = torch.from_numpy(W_freq_np).to(device)  # (n_f, 24)
        M_mb = torch.from_numpy(M_mb_np).to(device)  # (4, n_f)
        W_time = torch.from_numpy(_build_time_interp_matrix_np(n_knots, n_t)).to(device)  # (n_knots, n_t)
        m10_20 = torch.from_numpy(mask_10_20_np).to(device).view(n_f, 1)
        m12_20 = torch.from_numpy(mask_12_20_np).to(device).view(n_f, 1)

        # Differentiable 1.0 s Bar-Level Chroma Target for melodic stems (optimizes Gate H1 chord balance
        # cleanly through the 24-band studio EQ so upper chord tones like G4 never get buried by low roots!)
        C_mat = None
        chroma_ref_1s = None
        chroma_act_1s = None
        k_1s = max(4, int(round(1.0 / (float(_HOP) / float(sr)))))
        s_1s = max(2, k_1s // 2)
        if (not is_drum) and (not is_bass):
            C_mat = torch.from_numpy(_build_chroma_matrix_np(freqs_np)).to(device)  # (12, n_f)
            with torch.no_grad():
                ch_r_fr = C_mat @ P_ref_mono  # (12, n_t)
                ch_r_1s = F.avg_pool1d(ch_r_fr.unsqueeze(0), kernel_size=k_1s, stride=s_1s).squeeze(0)  # (12, n_w1)
                ch_r_e = ch_r_1s.sum(dim=0)
                ch_thr = max(float(torch.quantile(ch_r_e, 0.90).item()) * 0.04, 1e-12)
                chroma_act_1s = ch_r_e > ch_thr
                if int(chroma_act_1s.sum().item()) >= 2:
                    chroma_ref_1s = ch_r_1s / torch.clamp(ch_r_1s.norm(dim=0, keepdim=True), min=1e-9)
                else:
                    C_mat = None

        # Stage 4B-2 Arm 3: Differentiable Non-Folded 60-Semitone (`C2-B6`, MIDI 36..95) CQT Parity
        # (1:1 alignment with Gate 7 `octave_aware_precision` & Gate 12 `missed`/`wrong` pitch bins!
        # Prevents DDSP-Strip from crushing 4th-octave chord fundamentals to boost 5th/6th-octave partials!)
        Q60_mat = None
        q60_ref_pk = None
        q60_ref_db = None
        q60_on_ref = None
        q60_act_ref = None
        q60_n_on_ref = 1.0
        q60_n_act_ref = 1.0
        if (not is_drum) and (not is_bass):
            Q60_mat = torch.from_numpy(_build_cqt60_matrix_np(freqs_np, a4_ref_hz=a4_ref_hz_q60)).to(device)  # (60, n_f)
            with torch.no_grad():
                # Stage 4B-3b Arm 1 ([A-S4B2-N4]): exact stereo power `0.5*(P_L+P_R)` on true-stereo stems
                # (prevents opposite-phase stereo notes from vanishing in mono `P_rM` while keeping `mono_out` exact!)
                _p_ref_q60 = P_ref_mono if mono_out else P_ref_st
                _qr = Q60_mat @ _p_ref_q60  # (60, n_t)
                _qpk = torch.clamp(_qr.max(), min=1e-16)
                _qr_db = torch.clamp(10.0 * torch.log10(_qr / _qpk + 1e-12), min=-65.0, max=0.0)
                _fmax_r = _qr_db.max(dim=0, keepdim=True).values
                _on_r = (_qr_db >= torch.clamp(_fmax_r - 18.0, min=-46.0)) & (_fmax_r > -44.0)
                _act_r = _qr_db > -28.0
                if int(_on_r.sum().item()) >= 16 and int(_act_r.sum().item()) >= 16:
                    q60_ref_pk = _qpk.detach()
                    q60_ref_db = _qr_db.detach()
                    q60_on_ref = _on_r.detach()
                    q60_act_ref = _act_r.detach()
                    q60_n_on_ref = float(max(1, int(_on_r.sum().item())))
                    q60_n_act_ref = float(max(1, int(_act_r.sum().item())))
                else:
                    Q60_mat = None

        # Reference Wah (280-3600 Hz envelope-centroid correlation) & Flatness (220-6000 Hz) targets on melodic stems
        # so the 4-band studio compressor & LPF/EQ preserve genuine wah sweeps AND never collapse flatness < 0.25x!
        wah_idx_np = np.where((freqs_np >= 280.0) & (freqs_np <= 3600.0))[0]
        wah_idx_t = torch.from_numpy(wah_idx_np).long().to(device)
        freqs_wah_t = torch.from_numpy(freqs_np[wah_idx_np]).to(device).view(-1, 1)
        flat_idx_np = np.where((freqs_np >= 220.0) & (freqs_np <= 6000.0))[0]
        flat_idx_t = torch.from_numpy(flat_idx_np).long().to(device)
        preserve_wah = False
        wah_r_ref_val = 0.0
        log_flat_ref_t = None
        if (not is_bass) and len(wah_idx_np) >= 8:
            with torch.no_grad():
                if not is_drum:
                    mag_rw_0 = torch.sqrt(P_ref_mono[wah_idx_t] + 1e-12)
                    cent_r_0 = (mag_rw_0 * freqs_wah_t).sum(dim=0) / (mag_rw_0.sum(dim=0) + 1e-9)
                    env_r_0 = 10.0 * torch.log10(P_ref_mono[wah_idx_t].mean(dim=0) + 1e-12)
                    ev_r0 = env_r_0[act_ref] - env_r_0[act_ref].mean()
                    cv_r0 = cent_r_0[act_ref] - cent_r_0[act_ref].mean()
                    wah_r_ref_val = float((ev_r0 * cv_r0).sum() / (torch.norm(ev_r0) * torch.norm(cv_r0) + 1e-9))
                    wah_sw_r0 = float((torch.quantile(cent_r_0[act_ref], 0.90) - torch.quantile(cent_r_0[act_ref], 0.10)).item())
                    if wah_r_ref_val >= 0.24 and wah_sw_r0 >= 280.0:
                        preserve_wah = True
                P_rf_m = P_ref_mono[flat_idx_t]
                fl_r_t = torch.exp(torch.log(P_rf_m + 1e-18).mean(dim=0)) / (P_rf_m.mean(dim=0) + 1e-18)
                log_flat_ref_t = torch.log(fl_r_t + 1e-7).detach()
                # Precompute per-frame 220-6000 Hz energy on drums so we can build LOCAL per-4s-window
                # Gate-16 hit masks (1:1 with Gate 16's per-tile P99*0.03 threshold — catches quiet intros/outros!).
                e_fl_ref_fr = P_rf_m.mean(dim=0).detach() if is_drum else None
                e_fl_dry_fr = P_dM[flat_idx_t].mean(dim=0).detach() if is_drum else None

        # Reference 24-band Bark power & audible floor (+ fine 4 s 1/3-oct low-end target on drums & bass!)
        bark_ref = B_mat @ P_ref_mono  # (24, n_t)
        pk_bark_ref = float(bark_ref.max().item())
        abs_bark_floor = max(pk_bark_ref * (10.0 ** (-55.0 / 10.0)), 1e-14)
        low13_ref_4s = None
        low13_ref_4s_db = None
        low13_floor = abs_bark_floor
        if L_low_mat is not None:
            low13_ref = L_low_mat @ P_ref_mono  # (10, n_t)
            low13_floor = max(float(low13_ref.max().item()) * (10.0 ** (-48.0 / 10.0)), 1e-14)
        frame_bark_floor = torch.clamp(0.5 * tot_ref_f * (10.0 ** (-35.0 / 10.0)), min=abs_bark_floor).unsqueeze(0)
        bark_ref_db = 10.0 * torch.log10(bark_ref + abs_bark_floor)
        # Weight audible Bark cells at 1.0, very quiet cells at 0.08 so silence floor isn't boosted
        w_bark_ref = torch.where(bark_ref > frame_bark_floor, 1.0, 0.08)

        # Pooling kernel sizes for 250 ms phrase RMS and 4.0 s (2.0 s hop) window analysis
        hop_s = float(_HOP) / float(sr)
        k_250 = max(2, int(round(0.250 / hop_s)))
        k_4s = min(n_t, max(8, int(round(4.0 / hop_s))))
        s_4s = max(4, int(round(2.0 / hop_s)))

        # Precompute 250 ms & 4 s reference targets
        E_ref_250 = F.avg_pool1d(tot_ref_f.view(1, 1, -1), kernel_size=k_250, stride=k_250).view(-1)
        E_dry_250_0 = F.avg_pool1d(tot_dry_f.view(1, 1, -1), kernel_size=k_250, stride=k_250).view(-1)
        thr_250 = float(torch.quantile(E_ref_250, 0.95).item()) * (10.0 ** (-28.0 / 10.0))
        thr_250 = max(thr_250, 10.0 ** (-56.0 / 10.0) * 0.5)
        act_250 = (E_ref_250 > thr_250) | (E_dry_250_0 > thr_250 * 2.0)
        if int(act_250.sum().item()) < 2:
            act_250 = torch.ones_like(E_ref_250, dtype=torch.bool)
        ref_250_db = 10.0 * torch.log10(E_ref_250 + 1e-14)

        def _unfold_4s_full(x_in):
            if x_in.dim() == 1:
                u = x_in.unfold(0, k_4s, s_4s)
                if n_t > k_4s and ((n_t - k_4s) % s_4s != 0):
                    u = torch.cat([u, x_in[-k_4s:].unsqueeze(0)], dim=0)
                return u  # (n_w, k_4s)
            u = x_in.unfold(1, k_4s, s_4s)
            if n_t > k_4s and ((n_t - k_4s) % s_4s != 0):
                u = torch.cat([u, x_in[:, -k_4s:].unsqueeze(1)], dim=1)
            return u  # (C, n_w, k_4s)

        E_ref_4s = F.avg_pool1d(tot_ref_f.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
        # Strictly evaluate 4 s RMS parity where reference is genuinely audible (> -56 dB), matching
        # Cat 11 Rolling-4s (exact `2.0 * E` dBFS scale, min=-68 dB floor, AND trailing partial 4s window!)
        act_4s = E_ref_4s > 0.5 * (10.0 ** (-56.0 / 10.0))
        if int(act_4s.sum().item()) < 1:
            act_4s = torch.ones_like(E_ref_4s, dtype=torch.bool)
        E_ref_4s_full = _unfold_4s_full(tot_ref_f).mean(dim=-1) if n_t >= k_4s else E_ref_4s
        _ref_act_cnt_full = _unfold_4s_full(ref_f_db > -58.0).float().sum(dim=-1) if n_t >= k_4s else torch.full_like(E_ref_4s_full, 16.0)
        _min_act_4s_fr = 2.0 if is_drum else 8.0
        act_4s_full = (E_ref_4s_full > 0.5 * (10.0 ** (-56.0 / 10.0))) & (_ref_act_cnt_full >= _min_act_4s_fr)
        if int(act_4s_full.sum().item()) < 1:
            act_4s_full = torch.ones_like(E_ref_4s_full, dtype=torch.bool)
        ref_4s_db_full = torch.clamp(10.0 * torch.log10(2.0 * E_ref_4s_full + 1e-16), min=-68.0)

        # Precompute 1D binary active-frame mask per 4 s window & exact Gate-D2 active-frame B17-B23 targets
        # (ZERO song-peak abs_bark_floor masking & ZERO silent-frame dilution -> exact 1:1 with Gate D2!)
        act_either_f = act_either.float()
        act_4s_cnt = torch.clamp(
            F.avg_pool1d(act_either_f.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1),
            min=1e-4,
        )
        b17_ref_4s_act = (
            F.avg_pool1d((bark_ref[17:24] * act_either_f.unsqueeze(0)).unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0)
            / act_4s_cnt.unsqueeze(0)
        )
        E_ref_4s_act = F.avg_pool1d((tot_ref_f * act_either_f).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1) / act_4s_cnt

        # Precompute exact 1:1 Cat-11 post-note MIDI release-gap targets (`fx_chains.py` L3760-3781:
        # `tail_med - pk_note` across merged sounding MIDI intervals with gap >= 0.24 s) so DDSP-Strip's
        # 75 ms fader / MB-Comp NEVER dries out FX-Invert's calibrated reverb release tails (e.g. 09_lead)!
        midi_gap_specs: list[tuple[int, int, int, int, float]] = []
        if (not is_drum) and (not is_bass) and midi_notes:
            with torch.no_grad():
                _iv_d: list[tuple[float, float]] = []
                for _mm in midi_notes:
                    _ms = float(_mm["start"] if isinstance(_mm, dict) else _mm[0])
                    _me = float(_mm["end"] if isinstance(_mm, dict) else _mm[1])
                    if _me > 0.0 and _ms < dur_s:
                        _iv_d.append((max(0.0, _ms), min(dur_s, _me)))
                _iv_d.sort()
                _m_d: list[list[float]] = []
                for _ai, _bi in _iv_d:
                    if _m_d and _ai <= _m_d[-1][1] + 0.03:
                        _m_d[-1][1] = max(_m_d[-1][1], _bi)
                    else:
                        _m_d.append([_ai, _bi])
                _rf_db_cpu = ref_f_db.detach().cpu().numpy()
                _pk_min_d = max(-42.0, float(p95_ref_db) - 16.0)
                for _ki, (_si, _ei) in enumerate(_m_d):
                    _nx = _m_d[_ki + 1][0] if (_ki + 1 < len(_m_d)) else dur_s
                    if (_nx - _ei) < 0.24:
                        continue
                    _f_on0 = max(0, int(round(_si / hop_s)))
                    _f_off = min(n_t - 1, int(round(_ei / hop_s)))
                    if _f_off <= _f_on0 + 1:
                        continue
                    _pk0 = max(_f_on0, _f_off - int(round(0.40 / hop_s)))
                    _pk1 = min(n_t, _f_off + 1)
                    _pk_r = float(np.max(_rf_db_cpu[_pk0:_pk1]))
                    if _pk_r < _pk_min_d:
                        continue
                    _g0 = min(n_t - 1, int(round((_ei + 0.09) / hop_s)))
                    _g1 = min(n_t, int(round(min(_nx - 0.03, _ei + 0.55) / hop_s)))
                    if _g1 - _g0 >= 5:
                        _t_med = float(np.median(_rf_db_cpu[_g0:_g1]))
                        midi_gap_specs.append((_pk0, _pk1, _g0, _g1, _t_med - _pk_r))

        # Precompute exact 1:1 16s-tile Gate-16 drum flatness masks at 2048-pt bin spacing (merging pairs of
        # 4096-pt bins -> exact 21.5 Hz/bin parity with `render_handoff.py` Step-3B Gate 16!)
        drum_g16_tiles: list[tuple[Any, float]] = []
        drum_fl_pair_idx: Any = None
        if is_drum and len(flat_idx_np) >= 8:
            with torch.no_grad():
                if n_fft_st == 4096:
                    _f2k_np = np.fft.rfftfreq(2048, d=1.0 / float(sr)).astype(np.float32)
                    _fb2k = np.where((_f2k_np >= 220.0) & (_f2k_np <= 6000.0))[0]
                    _fb2k = _fb2k[(2 * _fb2k + 1) < n_f]
                    drum_fl_pair_idx = torch.from_numpy(_fb2k).long().to(device)
                    _P_rf2 = P_ref_mono[2 * drum_fl_pair_idx] + P_ref_mono[2 * drum_fl_pair_idx + 1]
                    _P_df2 = P_dM[2 * drum_fl_pair_idx] + P_dM[2 * drum_fl_pair_idx + 1]
                else:
                    _P_rf2 = P_ref_mono[flat_idx_t]
                    _P_df2 = P_dM[flat_idx_t]
                _fl_r2 = torch.exp(torch.log(_P_rf2 + 1e-18).mean(dim=0)) / (_P_rf2.mean(dim=0) + 1e-18)
                _eL2 = _P_rf2.mean(dim=0)
                _eD2 = _P_df2.mean(dim=0)
                _ts_f = max(int(round(6.0 / hop_s)), int(round(16.0 / hop_s)))
                _tl_f = int(round(6.0 / hop_s))
                _p_f = 0
                while _p_f < n_t:
                    _f0_t = _p_f
                    _f1_t = min(n_t, _p_f + _ts_f)
                    if n_t - _f1_t < _tl_f and _f1_t < n_t:
                        _f1_t = n_t
                    _p_f = _f1_t
                    _rms_tl = float(10.0 * math.log10(max(2.0 * float(tot_ref_mono_f[_f0_t:_f1_t].mean().item()), 1e-18)))
                    if _rms_tl <= -48.0:
                        continue
                    _eLt = _eL2[_f0_t:_f1_t]
                    _eDt = _eD2[_f0_t:_f1_t]
                    _aLt = _eLt > torch.maximum(torch.quantile(_eLt, 0.90) * 0.05, torch.quantile(_eLt, 0.99) * 0.03)
                    _aDt = _eDt > torch.maximum(torch.quantile(_eDt, 0.90) * 0.05, torch.quantile(_eDt, 0.99) * 0.03)
                    _aBt = (_aLt & _aDt) if int((_aLt & _aDt).sum().item()) >= 6 else _aLt
                    if int(_aBt.sum().item()) >= 4:
                        _idx_g16 = torch.nonzero(_aBt, as_tuple=False).view(-1) + _f0_t
                        _flL_med = float(torch.median(_fl_r2[_idx_g16]).item())
                        # Include down to 0.0008 (4096-pt Hann flatness is ~15-30% lower than 2048-pt on
                        # warm sub-kicks like 01_kick [240-260s] where 2048-pt flat_L = 0.0028!)
                        if _flL_med >= 0.0008:
                            drum_g16_tiles.append((_idx_g16, math.log(_flL_med + 1e-7)))

        # Precompute smooth differentiable active tail-duty target (P50 - P95 active RMS dB, exact 1:1 with
        # Cat 11 `reverb_tail`!) so DDSP-Strip never expands peaks over between-note reverb tails!
        act_td = ref_f_db > max(-52.0, p95_ref_db - 24.0)
        n_act_td = int(act_td.sum().item())
        ref_tail_duty_db: float | None = None
        if (not is_drum) and (not is_bass) and n_act_td >= 24:
            _td_s = torch.sort(ref_f_db[act_td]).values
            _i50a, _i50b = int(0.47 * n_act_td), max(int(0.47 * n_act_td) + 1, int(0.53 * n_act_td))
            _i95a, _i95b = int(0.93 * n_act_td), max(int(0.93 * n_act_td) + 1, int(0.97 * n_act_td))
            ref_tail_duty_db = float((_td_s[_i50a:_i50b].mean() - _td_s[_i95a:_i95b].mean()).item())

        bark_ref_4s = F.avg_pool1d(bark_ref.unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0)  # (24, n_w4)
        bark_ref_4s_db = 10.0 * torch.log10(bark_ref_4s + abs_bark_floor)
        if L_low_mat is not None:
            low13_ref_4s = F.avg_pool1d(low13_ref.unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0)  # (10, n_w4)
            low13_ref_4s_db = 10.0 * torch.log10(low13_ref_4s + low13_floor)
            del low13_ref
        w_bark_4s = torch.where(
            bark_ref_4s > torch.clamp(0.5 * E_ref_4s.unsqueeze(0) * (10.0 ** (-34.0 / 10.0)), min=abs_bark_floor),
            1.0,
            0.08,
        )

        # Reference 10-20 kHz, 12-20 kHz, and 4-18 kHz HF spectral flatness (exact 2048-pt bin parity with Gate D2!)
        eL10_f = (P_ref_mono * m10_20).sum(dim=0)
        eL12_f = (P_ref_mono * m12_20).sum(dim=0)
        hf418_pair_idx = None
        if n_fft_st == 4096:
            _f2k_hf = np.fft.rfftfreq(2048, d=1.0 / float(sr)).astype(np.float32)
            _hf2k = np.where((_f2k_hf >= 4000.0) & (_f2k_hf <= min(18000.0, 0.49 * sr)))[0]
            _hf2k = _hf2k[(2 * _hf2k + 1) < n_f]
            if len(_hf2k) >= 8:
                hf418_pair_idx = torch.from_numpy(_hf2k).long().to(device)
        hf418_idx_np = np.where((freqs_np >= 4000.0) & (freqs_np <= min(18000.0, 0.49 * sr)))[0]
        hf418_idx_t = torch.from_numpy(hf418_idx_np).long().to(device) if len(hf418_idx_np) >= 8 else None
        act_ref_4s_cnt = torch.clamp(
            F.avg_pool1d(act_ref.float().view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1),
            min=1e-4,
        )
        fl_hf_r_f = None
        if hf418_pair_idx is not None:
            P_hf_r = P_ref_mono[2 * hf418_pair_idx] + P_ref_mono[2 * hf418_pair_idx + 1] + 1e-18
            fl_hf_r_f = (torch.exp(torch.log(P_hf_r).mean(dim=0)) / (P_hf_r.mean(dim=0) + 1e-18)).detach()
        elif hf418_idx_t is not None:
            P_hf_r = P_ref_mono[hf418_idx_t] + 1e-18
            fl_hf_r_f = (torch.exp(torch.log(P_hf_r).mean(dim=0)) / (P_hf_r.mean(dim=0) + 1e-18)).detach()

        # Objective-Gate Alignment targets (exact physical matches for Cat 11 GRIT_DRIFT,
        # Cat 9 Presence+Air 1.8-12 kHz, and ALL 5 audible bands of Premaster audit_mix_rolling_4s
        # — 60-250 / 250-800 / 800-2.5k / 2.5-6.5k / 6.5-16k — 1:1 with gate math, ZERO denominator-crushing ratios!):
        m_grit_t = torch.from_numpy(((freqs_np >= 1400.0) & (freqs_np <= 6500.0)).astype(np.float32)).to(device).view(n_f, 1)
        m_pres_t = torch.from_numpy(((freqs_np >= 1800.0) & (freqs_np <= 12000.0)).astype(np.float32)).to(device).view(n_f, 1)
        m_up412_t = torch.from_numpy(((freqs_np >= 4000.0) & (freqs_np <= 12000.0)).astype(np.float32)).to(device).view(n_f, 1)
        _r4_band_defs = (
            (60.0, 250.0, 0.04),
            (250.0, 800.0, 0.02),
            (800.0, 2500.0, 0.008),
            (2500.0, 6500.0, 0.0025),
            (6500.0, 16000.0, 0.0030 if ref_e95 >= 2500.0 else 0.020),
        )
        R4_mat_np = np.zeros((len(_r4_band_defs), n_f), dtype=np.float32)
        R4_min_sh_np = np.zeros((len(_r4_band_defs), 1), dtype=np.float32)
        for _bi, (_blo, _bhi, _bmsh) in enumerate(_r4_band_defs):
            R4_mat_np[_bi, (freqs_np >= _blo) & (freqs_np < _bhi)] = 1.0
            R4_min_sh_np[_bi, 0] = float(_bmsh)
        R4_mat_t = torch.from_numpy(R4_mat_np).to(device)  # (5, n_f)
        R4_min_sh_t = torch.from_numpy(R4_min_sh_np).to(device)  # (5, 1)
        E_ref_mono_4s = F.avg_pool1d(P_ref_mono.sum(dim=0).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
        grit_ref_fr = (P_ref_mono * m_grit_t).sum(dim=0) / (P_ref_mono.sum(dim=0) + 1e-14)
        grit_ref_4s = F.avg_pool1d((P_ref_mono * m_grit_t).sum(dim=0).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1) / (E_ref_mono_4s + 1e-14)
        R4_ref_4s = F.avg_pool1d((R4_mat_t @ P_ref_mono).unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0) / (E_ref_mono_4s.unsqueeze(0) + 1e-14)  # (5, n_w4)
        R4_act_4s = (R4_ref_4s >= R4_min_sh_t) & act_4s.unsqueeze(0)
        pres_ref_glob = float((P_ref_mono * m_pres_t)[:, act_ref].sum().item() / max(float(P_ref_mono[:, act_ref].sum().item()), 1e-14))
        up412_ref_glob = float((P_ref_mono * m_up412_t)[:, act_ref].sum().item() / max(float(P_ref_mono[:, act_ref].sum().item()), 1e-14))

        # Reference stereo side-share & L/R balance per 4 s window
        if do_stereo:
            EM_ref_4s = F.avg_pool1d(P_rM.sum(dim=0).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
            ES_ref_4s = F.avg_pool1d(P_rS.sum(dim=0).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
            EL_ref_4s = F.avg_pool1d(P_rL.sum(dim=0).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
            ER_ref_4s = F.avg_pool1d(P_rR.sum(dim=0).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
            side_sh_ref_4s = ES_ref_4s / (EM_ref_4s + ES_ref_4s + 1e-14)
            lr_db_ref_4s = torch.clamp(10.0 * torch.log10((EL_ref_4s + 1e-14) / (ER_ref_4s + 1e-14)), -10.0, 10.0)
            dry_has_side = float(P_dS.sum().item() / (P_dM.sum().item() + P_dS.sum().item() + 1e-18)) > 1e-5
        else:
            side_sh_ref_4s = None
            lr_db_ref_4s = None
            dry_has_side = False

        del P_rM, P_rS, P_rL, P_rR, P_ref_st, P_ref_mono

        # Smooth Gaussian kernel for musical dynamics fader (50 ms grid, sigma = 28 ms -> >= 15 ms floor!)
        n_fader = max(2, int(round(dur_s / 0.050)) + 1)
        sigma_fader_fr = (smooth_ms * 0.001) / hop_s
        gauss_k, gauss_rad = _make_gaussian_kernel_1d(torch, sigma_fader_fr, device)

        # Differentiable 4-band signal-driven studio multiband compressor kernel bank (25..150 ms causal release!)
        mb_rel_bank_ms = (25.0, 50.0, 90.0, 150.0)
        mb_rel_bank_t = torch.tensor(mb_rel_bank_ms, dtype=torch.float32, device=device)
        mb_k_bank, mb_k_len = _build_causal_exp_bank_torch(torch, mb_rel_bank_ms, hop_s, device)  # (4, 1, mb_k_len)
        # Level calibration purely from the rendered stem's own active P95 (ZERO ref_stereo dependency!)
        # Allow up to +52 dB calibration offset so quiet -42 dB hi-hat stems actually engage 4-band MB comp!
        valid_dry_db = dry_f_db[dry_f_db > -78.0]
        p95_dry_db = float(torch.quantile(valid_dry_db, 0.95).item()) if valid_dry_db.numel() >= 8 else -18.0
        mb_cal_offset_db = float(np.clip(-14.0 - p95_dry_db, -6.0, 52.0))
        P_dry_st_tot = (P_dM + P_dS).detach()  # (n_f, n_t)

        # Data-driven per-band threshold initialization PURELY from dry stem's own active band P65
        # so EVERY active band (including 03_hh Band 3 & 02_snare Band 2/3!) starts inside the knee with live gradients!
        with torch.no_grad():
            E_mb0 = torch.matmul(M_mb, P_dry_st_tot)  # (4, n_t)
            E_mb0_pad = F.pad(E_mb0.unsqueeze(1), (mb_k_len - 1, 0), mode="replicate")
            E_mb0_sm = F.conv1d(E_mb0_pad, mb_k_bank)[:, 0, :]  # fast 25 ms initial preview
            L_mb0_db = 10.0 * torch.log10(2.0 * torch.clamp(E_mb0_sm, min=1e-18)) + mb_cal_offset_db
            init_mb_th_logits = []
            act_dry_only = dry_f_db > max(-58.0, p95_dry_db - 26.0)
            if int(act_dry_only.sum().item()) < 8:
                act_dry_only = torch.ones(n_t, dtype=torch.bool, device=device)
            q_init_mb = 0.52 if is_drum else 0.65
            for bi in range(4):
                lb = L_mb0_db[bi, act_dry_only]
                q65 = float(torch.quantile(lb, q_init_mb).item()) if lb.numel() >= 8 else -18.0
                th0 = float(np.clip(q65, -40.0, -8.0))
                p_th = float(np.clip((th0 + 42.0) / 36.0, 0.04, 0.96))
                init_mb_th_logits.append(math.log(p_th / (1.0 - p_th)))

        # Learnable differentiable parameters
        # Start LPF moderately open (sigmoid(0.85) ~= 0.70 -> strong gradient both up & down!),
        # EQ flat (0 dB), 4-band MB compressor initialized cleanly at active P65 knee (ratio ~ 2.2), fader flat
        raw_lpf = torch.full((n_knots,), 0.85, dtype=torch.float32, device=device, requires_grad=True)
        raw_eq = torch.zeros((n_knots, len(eq_band_hz)), dtype=torch.float32, device=device, requires_grad=True)
        raw_mb_thresh = torch.tensor(init_mb_th_logits, dtype=torch.float32, device=device, requires_grad=True)
        raw_mb_ratio = torch.full((4,), -1.15, dtype=torch.float32, device=device, requires_grad=True)
        raw_mb_makeup = torch.zeros((4,), dtype=torch.float32, device=device, requires_grad=True)
        init_rel_bias = torch.tensor(
            [[0.9, 0.2, -0.3, -0.6]] * 4 if is_drum else [[0.0, 0.3, 0.2, 0.0]] * 4,
            dtype=torch.float32,
            device=device,
        )
        raw_mb_rel = init_rel_bias.clone().detach().requires_grad_(True)
        raw_gain = torch.zeros((n_fader,), dtype=torch.float32, device=device, requires_grad=True)
        raw_trim = torch.zeros((), dtype=torch.float32, device=device, requires_grad=True)
        param_groups: list[dict[str, Any]] = [
            {"params": [raw_lpf], "lr": 0.25},
            {"params": [raw_eq, raw_gain, raw_trim], "lr": 0.16},
            {"params": [raw_mb_thresh, raw_mb_ratio, raw_mb_makeup, raw_mb_rel], "lr": 0.22},
        ]
        params = [raw_lpf, raw_eq, raw_mb_thresh, raw_mb_ratio, raw_mb_makeup, raw_mb_rel, raw_gain, raw_trim]

        if do_stereo:
            # 2.2 * sigmoid(-0.1823) ~= 1.000
            init_w = math.log(1.0 / (2.2 - 1.0))
            raw_width = torch.full((n_knots,), init_w, dtype=torch.float32, device=device, requires_grad=True)
            raw_pan = torch.zeros((n_knots,), dtype=torch.float32, device=device, requires_grad=True)
            param_groups.append({"params": [raw_width, raw_pan], "lr": 0.14})
            params.extend([raw_width, raw_pan])
        else:
            raw_width = None
            raw_pan = None

        max_eq_f = float(max_eq_db)
        _is_hihat_s = any(t in str(stem_key).lower() for t in ("_hh", "hihat", "cymbal", "ride", "shaker"))
        _allow_deep_drum_cut = bool(
            is_drum and (_is_hihat_s or any(t in str(stem_key).lower() for t in ("snare", "clap", "rim", "stick")))
        )
        max_gain_f = min(float(max_gain_db), 6.0 if _is_hihat_s else (4.5 if is_drum else 6.8))
        # Per-band MB GR ceilings: protect kick sub (<200 Hz) & melodic pluck/Rhodes attacks; keep full 8 dB dynamic
        # control on body drums (`01_kick`, `02_snare`, `03_toms`), while capping dynamic GR on cymbals/hi-hats (`_is_hihat_s`)
        # at `[1.5, 2.0, 2.5, 2.5]` so linear `mb_makeup` (`[-4, +4] dB`) + 24-band EQ removes static Bark excess
        # without crushing loud `vel_91_110` / `vel_111_127` cymbal accents by `-5 dB`!
        mb_max_gr_t = torch.tensor(
            ([1.5, 2.0, 2.5, 2.5] if _is_hihat_s else [3.0, 6.0, 8.0, 8.0]) if is_drum else [3.5, 4.0, 4.0, 4.5],
            dtype=torch.float32,
            device=device,
        ).view(4, 1)
        # Precompute exact 24x24 Zwicker Schroeder spreading matrix (1:1 with audio_diagnostics_pro.py L1183-1188!)
        _b_idx = np.arange(24, dtype=np.float64)
        _b_dz = _b_idx[:, None] - _b_idx[None, :]
        _b_spread_np = (10.0 ** (np.where(_b_dz >= 0.0, -10.0 * _b_dz, 25.0 * _b_dz) / 10.0)) * (10.0 ** (-8.0 / 10.0))
        S_bark_t = torch.from_numpy(_b_spread_np.astype(np.float32)).to(device)
        bark_ref_mask_thr = torch.matmul(S_bark_t, bark_ref)  # (24, n_t) exact Zwicker spreading floor from Ref!
        # Frames where BOTH ref and dry are active > -58 dB (exact 1:1 with fx_chains.py L5222!)
        act_both = (ref_f_db > -58.0) & (dry_f_db > -58.0)
        if int(act_both.sum().item()) < 8:
            act_both = act_ref

        # Precompute exact per-frame active-median & active-mean 4 s grit targets (1:1 with fx_chains.py L5076 & L5261:
        # `np.median(tl_d["grit_pct_t"][ma_both]) - np.median(tl_r["grit_pct_t"][ma_both])`!).
        # Using +2.0 sentinel (> max ratio 1.0) on inactive frames guarantees ZERO NaN gradients in autograd!
        act_both_u = None
        grit_med_idx_4s = None
        grit_med_ref_4s = None
        grit_mean_ref_4s = None
        grit_act_4s = None
        act_both_f = act_both.float()
        act_both_4s_cnt = F.avg_pool1d(act_both_f.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
        if (not is_drum) and (not is_bass) and n_t >= k_4s:
            act_both_u = act_both.unfold(0, k_4s, s_4s)  # (n_w4, k_4s)
            n_ab_4s = act_both_u.sum(dim=1)  # (n_w4,)
            grit_act_4s = act_4s & (n_ab_4s >= 4)
            if bool(grit_act_4s.any().item()):
                grit_med_idx_4s = torch.clamp((n_ab_4s - 1) // 2, min=0, max=k_4s - 1)
                _gr_u = grit_ref_fr.unfold(0, k_4s, s_4s)
                _gr_s = torch.sort(torch.where(act_both_u, _gr_u, torch.full_like(_gr_u, 2.0)), dim=1).values
                grit_med_ref_4s = _gr_s.gather(1, grit_med_idx_4s.unsqueeze(1)).squeeze(1).detach()
                grit_mean_ref_4s = (
                    F.avg_pool1d((grit_ref_fr * act_both_f).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                    / torch.clamp(act_both_4s_cnt, min=1e-4)
                ).detach()

        def _compute_curves():
            # a) Smooth section-varying LPF cutoff
            log_fc_k = log_lo_lpf + torch.sigmoid(raw_lpf) * (log_hi_lpf - log_lo_lpf)  # (n_knots,)
            log_fc_t = torch.matmul(log_fc_k.unsqueeze(0), W_time)  # (1, n_t)
            fc_t = torch.exp(log_fc_t)
            # 2nd-order Butterworth squared magnitude: 1 / (1 + (f/fc)^4) -> zero ringing!
            ratio_sq = (freqs_t / fc_t) ** 2
            H_lpf_sq = 1.0 / (1.0 + ratio_sq * ratio_sq)  # (n_f, n_t)

            # b) Smooth 24-band studio section EQ:
            #    - Melodic & body drums (`01_kick`, `03_toms`): strictly bounded in `[-max_eq_db, +max_eq_db]`
            #    - Cymbals & snares (`_is_hihat_s` or `"snare"`): keep POSITIVE boosts strictly capped `<= +max_eq_db`,
            #      while allowing DAW-portable SUBTRACTIVE cuts down to `-15.0 dB` to notch narrow kit bell/ring
            #      (`500-900 Hz` hi-hat ring or `300-500 Hz` snare boxiness -> Gate 5 Bark Excess) under P95 <= 11.3 dB!
            if _allow_deep_drum_cut:
                _eq_cut_f = max(max_eq_f, 15.0)
                eq_db_k = torch.where(
                    raw_eq >= 0.0,
                    max_eq_f * torch.tanh(raw_eq),
                    -_eq_cut_f * torch.tanh(-raw_eq),
                )
            else:
                eq_db_k = max_eq_f * torch.tanh(raw_eq)  # (n_knots, 24)
            if (is_drum and ref_e95 < 6000.0) or ((not is_drum) and ref_e95 < 4500.0):
                _hf_eq_cap = 2.6 if is_drum else 3.0
                eq_hi = eq_db_k[:, 20:]
                eq_hi_c = torch.where(eq_hi > 0.0, _hf_eq_cap * torch.tanh(eq_hi / _hf_eq_cap), eq_hi)
                eq_db_k = torch.cat([eq_db_k[:, :20], eq_hi_c], dim=1)
            eq_f_k = torch.matmul(W_freq, eq_db_k.t())  # (n_f, n_knots)
            eq_db_ft = torch.matmul(eq_f_k, W_time)  # (n_f, n_t)
            H_eq_sq = torch.pow(10.0, eq_db_ft * 0.1)

            # c) Differentiable 4-band signal-driven studio multiband compressor (Low <200, LM 200-1k, HM 1k-4.5k, Hi 4.5k-16k)
            #    Reacts PURELY to the rendered stem's own post-(LPF+EQ) 4-band energy (ZERO spying on ref_stereo!).
            #    Strictly bounded <= 8.0 dB max GR per band, release in [25, 150] ms -> 100% DAW-portable!
            P_pre_mb = (H_lpf_sq * H_eq_sq) * P_dry_st_tot  # (n_f, n_t)
            E_mb_raw = torch.matmul(M_mb, P_pre_mb)  # (4, n_t)
            E_mb_pad = F.pad(E_mb_raw.unsqueeze(1), (mb_k_len - 1, 0), mode="replicate")  # (4, 1, n_t + k - 1)
            E_mb_bank = F.conv1d(E_mb_pad, mb_k_bank)  # (4, 4, n_t)
            rel_w = torch.softmax(raw_mb_rel, dim=1)  # (4, 4)
            E_mb_sm = (E_mb_bank * rel_w.unsqueeze(2)).sum(dim=1)  # (4, n_t)
            L_mb_db = 10.0 * torch.log10(2.0 * torch.clamp(E_mb_sm, min=1e-18)) + mb_cal_offset_db  # (4, n_t)

            mb_thresh = -42.0 + 36.0 * torch.sigmoid(raw_mb_thresh)  # (4,) in [-42, -6] dB
            mb_ratio = 1.0 + 5.0 * torch.sigmoid(raw_mb_ratio)  # (4,) in [1.0, 6.0]
            # Drums keep full symmetric linear band trim `[-4.0, +4.0] dB` (neutral `0.0 dB` init -> zero vel-tier squash
            # while eliminating static Bark excess on hi-hats/rides and preserving `03_toms` HF clarity!); melodic stems
            # stay bounded in `[-2.0, +3.0] dB` so global makeup never cuts bright outros.
            if is_drum:
                mb_makeup = 4.0 * torch.tanh(raw_mb_makeup)  # (4,) in [-4.0, +4.0] dB
            else:
                mb_makeup = 0.5 + 2.5 * torch.tanh(raw_mb_makeup)  # (4,) in [-2.0, +3.0] dB
            # Smooth C-infinity soft-knee (4.0 dB knee) feed-forward gain reduction, bounded per-band!
            over_mb = L_mb_db - mb_thresh.unsqueeze(1)
            exc_mb = F.softplus(over_mb * 0.5) * 2.0
            gr_raw = -exc_mb * (1.0 - 1.0 / mb_ratio.unsqueeze(1))
            mb_gr_db = -mb_max_gr_t * torch.tanh((-gr_raw) / mb_max_gr_t)  # (4, n_t)
            mb_tot_4_t = mb_gr_db + mb_makeup.unsqueeze(1)  # (4, n_t)
            mb_gain_db_ft = torch.matmul(M_mb.t(), mb_tot_4_t)  # (n_f, n_t)
            # Smooth Anti-Goodhart spectral work-budget cap:
            # Positive boosts strictly <= 11.4 dB (never boost noise!), while drums allow narrow subtractive cuts to -15.5 dB
            # paired with the exact P95 <= 11.4 dB work-budget barrier below (0 ANTI_GOODHART_FX_BUDGET violations!).
            spec_cap_db = min(11.4, max(max_eq_f, 10.5) + 0.9)
            _spec_raw_ft = eq_db_ft + mb_gain_db_ft
            if _allow_deep_drum_cut:
                _spec_neg_cap = max(spec_cap_db, 15.5)
                spec_tot_db_ft = torch.where(
                    _spec_raw_ft >= 0.0,
                    spec_cap_db * torch.tanh(_spec_raw_ft / spec_cap_db),
                    -_spec_neg_cap * torch.tanh((-_spec_raw_ft) / _spec_neg_cap),
                )
            else:
                spec_tot_db_ft = spec_cap_db * torch.tanh(_spec_raw_ft / spec_cap_db)
            H_eq_mb_sq = torch.pow(10.0, spec_tot_db_ft * 0.1)

            # d) Smooth zero-mean macro phrase fader (110 ms drums / 75 ms melodic -> NEVER fights global trim_db
            #    or slams +-8.5 dB rails between hits/chords!)
            gain_k = max_gain_f * torch.tanh(raw_gain)  # (n_fader,)
            gain_t_raw = F.interpolate(gain_k.view(1, 1, -1), size=n_t, mode="linear", align_corners=True).view(-1)
            gain_t_sm = _smooth_1d_torch(torch, gain_t_raw, gauss_k, gauss_rad)  # (n_t,)
            gain_t = gain_t_sm - gain_t_sm[act_ref].mean()
            trim_db = 4.5 * torch.tanh(raw_trim)
            G_fader_sq = torch.pow(10.0, (gain_t + trim_db) * 0.1)  # (n_t,)

            H_tot_sq = H_lpf_sq * H_eq_mb_sq * G_fader_sq.unsqueeze(0)  # (n_f, n_t)

            # e) Stereo width & pan
            if do_stereo and raw_width is not None and raw_pan is not None:
                w_k = 2.2 * torch.sigmoid(raw_width)
                p_k = 4.5 * torch.tanh(raw_pan)
                w_t = torch.matmul(w_k.unsqueeze(0), W_time).view(-1)  # (n_t,)
                p_t = torch.matmul(p_k.unsqueeze(0), W_time).view(-1)  # (n_t,)
            else:
                w_k = None
                p_k = None
                w_t = None
                p_t = None
            mb_state = (mb_thresh, mb_ratio, mb_makeup, rel_w, mb_gr_db, mb_gain_db_ft, spec_tot_db_ft)
            return log_fc_k, eq_db_k, eq_db_ft, mb_state, gain_t, trim_db, H_lpf_sq, H_tot_sq, w_k, p_k, w_t, p_t

        def _compute_loss():
            log_fc_k, eq_db_k, eq_db_ft, mb_state, gain_t, _trim_db, _H_lpf_sq, H_tot_sq, w_k, p_k, w_t, p_t = _compute_curves()
            _mb_thresh, _mb_ratio, mb_makeup, _rel_w, mb_gr_db, mb_gain_db_ft, spec_tot_db_ft = mb_state

            # Exact 1D frequency-sum energy vectors (zero extra (n_f, n_t) stereo tensors -> 3x less VRAM & 2x faster!)
            P_hM = H_tot_sq * P_dM
            eM_t = P_hM.sum(dim=0)
            eM_rms_t = (P_hM * m_rms_band_t).sum(dim=0) if m_rms_band_t is not None else eM_t

            if do_stereo and w_t is not None and p_t is not None:
                eS_t = (H_tot_sq * P_dS).sum(dim=0)
                eX_t = (H_tot_sq * P_dX).sum(dim=0)
                gL = torch.pow(10.0, p_t * 0.025)  # 10^(+pan_db / 40)
                gR = torch.pow(10.0, -p_t * 0.025)
                a_c = 0.5 * (gL + gR)
                b_c = 0.5 * (gL - gR)
                w2_1d = w_t * w_t
                a2_1d = a_c * a_c
                b2_1d = b_c * b_c
                ab2w_1d = 2.0 * a_c * b_c * w_t

                EM_out_t = torch.clamp(a2_1d * eM_t + b2_1d * w2_1d * eS_t + ab2w_1d * eX_t, min=0.0)
                ES_out_t = torch.clamp(b2_1d * eM_t + a2_1d * w2_1d * eS_t + ab2w_1d * eX_t, min=0.0)
                EL_out_t = (gL * gL) * torch.clamp(eM_t + w2_1d * eS_t + 2.0 * w_t * eX_t, min=0.0)
                ER_out_t = (gR * gR) * torch.clamp(eM_t + w2_1d * eS_t - 2.0 * w_t * eX_t, min=0.0)
                if m_rms_band_t is not None:
                    _eS_r = (H_tot_sq * P_dS * m_rms_band_t).sum(dim=0)
                    _eX_r = (H_tot_sq * P_dX * m_rms_band_t).sum(dim=0)
                    _eL_r = (gL * gL) * torch.clamp(eM_rms_t + w2_1d * _eS_r + 2.0 * w_t * _eX_r, min=0.0)
                    _eR_r = (gR * gR) * torch.clamp(eM_rms_t + w2_1d * _eS_r - 2.0 * w_t * _eX_r, min=0.0)
                    tot_rend_f = 0.5 * (_eL_r + _eR_r)
                else:
                    tot_rend_f = 0.5 * (EL_out_t + ER_out_t)

                # Exact mono-sum Bark & HF spectra via cheap (24, n_t) linear combination
                bark_hM = B_mat @ P_hM
                bark_hS = B_mat @ (H_tot_sq * P_dS)
                bark_hX = B_mat @ (H_tot_sq * P_dX)
                bark_rend = torch.clamp(
                    a2_1d.unsqueeze(0) * bark_hM + (b2_1d * w2_1d).unsqueeze(0) * bark_hS + ab2w_1d.unsqueeze(0) * bark_hX,
                    min=0.0,
                )
                e10_t = torch.clamp(
                    a2_1d * (P_hM * m10_20).sum(dim=0)
                    + (b2_1d * w2_1d) * (H_tot_sq * P_dS * m10_20).sum(dim=0)
                    + ab2w_1d * (H_tot_sq * P_dX * m10_20).sum(dim=0),
                    min=0.0,
                )
                e12_t = torch.clamp(
                    a2_1d * (P_hM * m12_20).sum(dim=0)
                    + (b2_1d * w2_1d) * (H_tot_sq * P_dS * m12_20).sum(dim=0)
                    + ab2w_1d * (H_tot_sq * P_dX * m12_20).sum(dim=0),
                    min=0.0,
                )
                E_rend_mono_t = EM_out_t
            elif mono_out:
                EM_out_t = eM_t
                ES_out_t = None
                EL_out_t = None
                ER_out_t = None
                tot_rend_f = eM_rms_t
                bark_rend = B_mat @ P_hM
                e10_t = (P_hM * m10_20).sum(dim=0)
                e12_t = (P_hM * m12_20).sum(dim=0)
                E_rend_mono_t = eM_t
            else:
                EM_out_t = eM_t
                ES_out_t = None
                EL_out_t = None
                ER_out_t = None
                if m_rms_band_t is not None:
                    tot_rend_f = eM_rms_t if _match_mid_rms else (eM_rms_t + (H_tot_sq * P_dS * m_rms_band_t).sum(dim=0))
                else:
                    tot_rend_f = eM_t if _match_mid_rms else (eM_t + (H_tot_sq * P_dS).sum(dim=0))
                bark_rend = B_mat @ P_hM
                e10_t = (P_hM * m10_20).sum(dim=0)
                e12_t = (P_hM * m12_20).sum(dim=0)
                E_rend_mono_t = eM_t

            # 1) 24-Band Zwicker Bark Log-Power L1+L2 Loss (framewise + 4 s window pooled)
            bark_rend_db = 10.0 * torch.log10(bark_rend + abs_bark_floor)
            diff_b = (bark_rend_db - bark_ref_db)[:, act_ref]
            w_b = w_bark_ref[:, act_ref]
            w_b_norm = w_b.sum() + 1e-6
            loss_bark_fr = (w_b * (diff_b.abs() + 0.08 * diff_b * diff_b)).sum() / w_b_norm

            bark_rend_4s = F.avg_pool1d(bark_rend.unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0)
            bark_rend_4s_db = 10.0 * torch.log10(bark_rend_4s + abs_bark_floor)
            diff_b4 = (bark_rend_4s_db - bark_ref_4s_db)[:, act_4s]
            w_b4 = w_bark_4s[:, act_4s]
            loss_bark_4s = (w_b4 * (diff_b4.abs() + 0.12 * diff_b4 * diff_b4)).sum() / (w_b4.sum() + 1e-6)
            # 1b) All-24-Band Bark Perceptual Right-Excess Asymmetric Guard (1:1 with Gate 5 <= 7.0% on drums!)
            aud_all_thr = torch.clamp(0.5 * torch.maximum(tot_ref_f, tot_rend_f) * (10.0 ** (-30.0 / 10.0)), min=abs_bark_floor)
            m_bark_exc = ((bark_rend > aud_all_thr.unsqueeze(0)) & act_either.unsqueeze(0)).float()
            _sq_bark_exc = m_bark_exc * (F.softplus(((bark_rend_db - bark_ref_db) - 3.2) * 1.05) ** 2)
            pen_bark_exc_all = _sq_bark_exc.sum() / torch.clamp(m_bark_exc.sum(), min=1.0)
            if _allow_deep_drum_cut:
                # Exact 1:1 Zwicker 24-band Schroeder perceptual masking excess (audio_diagnostics_pro.py L1183-1197!):
                # Applied strictly to cymbals & snares with an exact 5.8 dB dead-zone (Gate 5 fires strictly at > 6.0 dB!)
                # so clean `03_toms` / `01_kick` body drums keep zero downward velocity-tier bias while snare/cymbal
                # Gate 5 Bark Excess (`Still Sound / 02_snare 16 -> 0`, `04_hh`, `05_ride`) is suppressed directly!
                _pk_b_dr = torch.clamp(torch.maximum(bark_ref.max(), bark_rend.detach().max()), min=1e-18)
                _abs_thr_58 = _pk_b_dr * (10.0 ** (-58.0 / 10.0))
                _eff_thr_zw = torch.maximum(bark_ref, torch.maximum(bark_ref_mask_thr, _abs_thr_58))
                _b0_zw = 2 if (L_low_mat is not None) else 0
                _zw_exc_db = 10.0 * torch.log10((bark_rend[_b0_zw:] + 1e-18) / (_eff_thr_zw[_b0_zw:] + 1e-18))
                _m_zw_58 = (bark_rend[_b0_zw:].detach() > _abs_thr_58).float()
                _zw_margin_db = 4.6 if _is_hihat_s else 5.8
                _sq_zw_exc = _m_zw_58 * (F.relu(_zw_exc_db - _zw_margin_db) ** 2)
                # REDUCTION_OK: axis=all_bark_time_pixels_exact_gate5 | risk=spatial_dilution | preserved=paired_with_worst_4s_window_max_below
                _pen_zw_global = _sq_zw_exc.mean()
                # REDUCTION_OK: axis=within_4s_window_zwicker_bark_excess | risk=sub_4s_spike | preserved=non_negative_squared_excess_kept_per_band_and_4s_window_max
                _w4_b24 = F.avg_pool1d(_sq_zw_exc.unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0)
                _w4_b24_maxb = _w4_b24.max(dim=0).values
                _k_b24 = max(1, min(6, int(_w4_b24_maxb.numel() // 4) + 1))
                # REDUCTION_OK: axis=top_worst_4s_bark24_windows | risk=global_dilution | preserved=worst_band_and_top_violating_windows_explicitly_penalized
                _pen_bark_exc_w4 = 0.45 * _w4_b24_maxb.mean() + 0.55 * torch.topk(_w4_b24_maxb, k=_k_b24).values.mean()
                _zw_w_g = 1.35 if _is_hihat_s else 0.85
                _zw_w_4 = 0.95 if _is_hihat_s else 0.60
                loss_bark = (
                    0.55 * loss_bark_fr
                    + 0.65 * loss_bark_4s
                    + 0.35 * pen_bark_exc_all
                    + _zw_w_g * _pen_zw_global
                    + _zw_w_4 * _pen_bark_exc_w4
                )
            else:
                loss_bark = 0.55 * loss_bark_fr + 0.65 * loss_bark_4s + 0.35 * pen_bark_exc_all
            if L_low_mat is not None and low13_ref_4s is not None and low13_ref_4s_db is not None:
                # 4 s energy-pooled 1/3-oct low-end parity (31.5..250 Hz, 1:1 with Gate 13 section_sub_and_mud):
                # pooling over 4 s prevents -35 dB drum-ring decay tails from over-cutting 160-350 Hz hit attacks!
                low13_rend_4s = F.avg_pool1d((L_low_mat @ P_hM).unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0)
                low13_rend_4s_db = 10.0 * torch.log10(low13_rend_4s + low13_floor)
                diff_l13 = (low13_rend_4s_db - low13_ref_4s_db)[:, act_4s]
                l13_aud_thr = torch.clamp(0.5 * E_ref_4s[act_4s] * (10.0 ** (-30.0 / 10.0)), min=low13_floor).unsqueeze(0)
                wl13_exc = torch.where(torch.maximum(low13_rend_4s[:, act_4s], low13_ref_4s[:, act_4s]) > l13_aud_thr, 1.0, 0.12)
                l13_l1 = (wl13_exc * (diff_l13.abs() + 0.10 * diff_l13 * diff_l13)).sum() / (wl13_exc.sum() + 1e-6)
                l13_exc = (wl13_exc * (F.relu(diff_l13 - 2.2) ** 2)).sum() / (wl13_exc.sum() + 1e-6)
                loss_bark = loss_bark + 0.85 * l13_l1 + 0.75 * l13_exc

            # 2) Asymmetric Upper-Bark (B17-B23 >= 3.7 kHz + B10-B16 guard) & 10-20 kHz Softplus Excess Penalty
            # Uses BOTH framewise active penalty AND non-diluted per-4s-window worst-window excess so a single
            # dark 4 s breakdown is never diluted by 250 s of bright chorus!
            aud_hi_thr = torch.clamp(0.5 * torch.maximum(tot_ref_f, tot_rend_f) * (10.0 ** (-32.0 / 10.0)), min=abs_bark_floor)
            m_b17_all = ((bark_rend[17:24] > aud_hi_thr.unsqueeze(0)) & act_either.unsqueeze(0)).float()
            exc_b17_all = bark_rend_db[17:24] - bark_ref_db[17:24]
            b17_knee = 2.0 if is_drum else 2.8
            sq_b17 = m_b17_all * (F.softplus((exc_b17_all - b17_knee) * 1.25) ** 2)
            pen_b17_fr = sq_b17.sum() / torch.clamp(m_b17_all.sum(), min=1.0)
            # Non-diluted 4 s window pooling over B17-B23 (mean + top-20% worst windows!)
            w4_b17 = F.avg_pool1d(sq_b17.unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0) / act_4s_cnt.unsqueeze(0)
            w4_b17_maxb = w4_b17.max(dim=0).values  # worst Bark band per 4 s window
            k_top = max(1, int(w4_b17_maxb.numel() // 6))
            pen_b17_w4 = 0.5 * w4_b17_maxb.mean() + 0.5 * torch.topk(w4_b17_maxb, k=k_top).values.mean()
            # Direct Gate-D2 4s-window active-frame excess guard (100.0% 1:1 with audio_diagnostics_pro Gate D2:
            # 1) Uses MONO Mid power (`tot_ref_mono_f`, `E_rend_mono_t`) — never inflated by stereo Side energy!
            # 2) Uses exact per-4s-window `loc_p95 = quantile(max(rmsL_mono, rmsR_mono), 0.95)` & `>= -56 dB` gate!
            # 3) Includes trailing partial 4s window `[-k_4s:]` so quiet outros like [254-258s] are NEVER dropped!
            # 4) Pools strictly over each Bark band's OWN audible frames `b17_aud_w` with 1e-16 floor!)
            def _unfold_4s_full_d2(x_in):
                if x_in.dim() == 1:
                    u = x_in.unfold(0, k_4s, s_4s)
                    if n_t > k_4s and ((n_t - k_4s) % s_4s != 0):
                        u = torch.cat([u, x_in[-k_4s:].unsqueeze(0)], dim=0)
                    return u  # (n_w, k_4s)
                u = x_in.unfold(1, k_4s, s_4s)
                if n_t > k_4s and ((n_t - k_4s) % s_4s != 0):
                    u = torch.cat([u, x_in[:, -k_4s:].unsqueeze(1)], dim=1)
                return u  # (C, n_w, k_4s)

            tot_max_d2_mono = torch.maximum(tot_ref_mono_f, E_rend_mono_t).detach()
            tot_max_d2_db = 10.0 * torch.log10(2.0 * tot_max_d2_mono + 1e-18)
            tot_db_w = _unfold_4s_full_d2(tot_max_d2_db)  # (n_w, k_4s)
            loc_p95_db_w = torch.quantile(tot_db_w, 0.95, dim=-1)  # (n_w,)
            # Exact 1:1 Gate D2 active-frame + temporal resolution parity:
            # Gate D2 uses hop=256 (5.8 ms) with `>= 4` frames (= 23.2 ms); at hop_opt=1024 (23.2 ms),
            # `>= 1.0` frame equals 23.2 ms so a single 25 ms outro snare hit (e.g. [256-260s]) is NEVER missed!
            act_d2_w = tot_db_w > torch.clamp(loc_p95_db_w.unsqueeze(-1) - 26.0, min=-59.0)  # (n_w, k_4s)
            b17_d2_thr_db_w = torch.clamp(loc_p95_db_w - 30.0, min=(-58.5 if is_drum else -56.5))  # (n_w,)
            b17_d2_thr_w = 0.5 * (10.0 ** (b17_d2_thr_db_w / 10.0))  # (n_w,)
            b17_r_w = _unfold_4s_full_d2(bark_rend[17:24])  # (7, n_w, k_4s)
            b17_l_w = _unfold_4s_full_d2(bark_ref[17:24])   # (7, n_w, k_4s)
            b17_aud_w = ((b17_r_w.detach() > b17_d2_thr_w.view(1, -1, 1)) & act_d2_w.unsqueeze(0)).float()
            b17_cnt_w = b17_aud_w.sum(dim=-1)  # (7, n_w)
            b17_r_4s_act = (b17_r_w * b17_aud_w).sum(dim=-1) / torch.clamp(b17_cnt_w, min=1.0)
            b17_l_4s_act = (b17_l_w * b17_aud_w).sum(dim=-1) / torch.clamp(b17_cnt_w, min=1.0)
            b17_r_4s_db = 10.0 * torch.log10(2.0 * b17_r_4s_act + 1e-18)
            _sig_aud_b17 = torch.sigmoid((b17_r_4s_db - b17_d2_thr_db_w.unsqueeze(0)) / 1.5)
            m_b17_4s = (
                _sig_aud_b17
                * ((b17_cnt_w >= 2.0) & (loc_p95_db_w.unsqueeze(0) >= -58.0)).float()
            )
            exc_b17_4s = torch.clamp(
                10.0 * torch.log10((b17_r_4s_act + 1e-16) / (b17_l_4s_act + 1e-16)),
                -20.0,
                30.0,
            )
            def _eval_d2_tail_slice(_ts_f: int):
                """Exact unpadded Gate-D2 B17-23 evaluation on a trailing partial outro slice [_ts_f : n_t]
                (1:1 with Step-3B trailing tile window e.g. [256.0-259.73s], zero dilution from prior loud hits!)."""
                if _ts_f < 0 or (n_t - _ts_f) < 6:
                    return None
                _td = tot_max_d2_db[_ts_f:n_t]  # (L,)
                _lp95 = torch.quantile(_td, 0.95)
                if float(_lp95.item()) < -58.0:
                    return None
                _am = _td > torch.clamp(_lp95 - 26.0, min=-59.0)  # (L,)
                _thr_db = torch.clamp(_lp95 - 30.0, min=(-58.5 if is_drum else -56.5))
                _thr_p = 0.5 * (10.0 ** (_thr_db / 10.0))
                _br = bark_rend[17:24, _ts_f:n_t]  # (7, L)
                _bl = bark_ref[17:24, _ts_f:n_t]   # (7, L)
                _aud = ((_br.detach() > _thr_p) & _am.unsqueeze(0)).float()
                _cnt = _aud.sum(dim=-1)  # (7,)
                _ra = (_br * _aud).sum(dim=-1) / torch.clamp(_cnt, min=1.0)
                _la = (_bl * _aud).sum(dim=-1) / torch.clamp(_cnt, min=1.0)
                _rdb = 10.0 * torch.log10(2.0 * _ra + 1e-18)
                _m = torch.sigmoid((_rdb - _thr_db) / 1.5) * (_cnt >= 2.0).float()
                _ex = torch.clamp(10.0 * torch.log10((_ra + 1e-16) / (_la + 1e-16)), -20.0, 30.0)
                return _m, _ex

            # Include exact aligned trailing outro windows (e.g. [floor(dur/2)*2 - 2 .. dur] = [256.0-259.73s]
            # AND [floor(dur/2)*2 .. dur]) so outro fade-out hits are never masked by earlier loud hits!
            _extra_m_list: list[Any] = [m_b17_4s]
            _extra_e_list: list[Any] = [exc_b17_4s]
            for _tail_t0_s in (
                max(0.0, math.floor(dur_s / 2.0) * 2.0 - 2.0),
                max(0.0, math.floor(dur_s / 2.0) * 2.0),
            ):
                if dur_s - _tail_t0_s >= 0.8:
                    _res_tl = _eval_d2_tail_slice(int(round(_tail_t0_s / hop_s)))
                    if _res_tl is not None:
                        _extra_m_list.append(_res_tl[0].unsqueeze(1))
                        _extra_e_list.append(_res_tl[1].unsqueeze(1))
            if len(_extra_m_list) > 1:
                m_b17_4s = torch.cat(_extra_m_list, dim=1)
                exc_b17_4s = torch.cat(_extra_e_list, dim=1)

            sq_b17_4s = m_b17_4s * (F.softplus((exc_b17_4s - (1.8 if is_drum else 2.6)) * 1.35) ** 2)
            w_b17_4s_maxb = sq_b17_4s.max(dim=0).values
            k_top4 = max(1, min(4, int(w_b17_4s_maxb.numel())))
            pen_b17_4s_direct = (
                0.40 * (sq_b17_4s.sum() / torch.clamp(m_b17_4s.sum(), min=1.0))
                + 0.60 * torch.topk(w_b17_4s_maxb, k=k_top4).values.mean()
            )
            # Non-diluted ALL-violating-windows B17-23 barrier (1:1 with Gate D2 hard cap <= +12.5 dB on ANY 4s window!):
            # Uses BOTH `.sum()` AND `.max()` so multiple failing windows (e.g. [244-248s], [246-250s], [254-258s])
            # receive simultaneous gradient on every step — zero single-element `.max()` starvation or oscillation!
            _b17_v6 = m_b17_4s * (F.relu(exc_b17_4s - 6.0) ** 2)
            _b17_v9 = m_b17_4s * (F.relu(exc_b17_4s - 8.5) ** 2)
            _b17_v11 = m_b17_4s * (F.relu(exc_b17_4s - 10.5) ** 2)
            pen_b17_worst = (
                0.5 * _b17_v6.max() + 0.25 * _b17_v6.sum()
                + 2.5 * _b17_v9.max() + 1.2 * _b17_v9.sum()
                + 6.0 * _b17_v11.max() + 3.0 * _b17_v11.sum()
            )

            exc_b10 = (bark_rend_db[10:17] - bark_ref_db[10:17])[:, act_either]
            m_b10_aud = (bark_rend[10:17, act_either] > aud_hi_thr[act_either].unsqueeze(0)).float()
            pen_b10 = (m_b10_aud * (F.softplus((exc_b10 - 4.0) * 0.9) ** 2)).sum() / torch.clamp(m_b10_aud.sum(), min=1.0)

            # Exact 1:1 Gate-D2 active-frame 4 s pooling (ZERO silent-gap dilution on sparse hi-hat/pluck sections!)
            E_rend_mono_4s = F.avg_pool1d(E_rend_mono_t.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
            act_d2_f = act_d2_w.float()  # (n_w, k_4s)
            act_d2_cnt = torch.clamp(act_d2_f.sum(dim=-1), min=1.0)  # (n_w,)
            w_d2_valid = (loc_p95_db_w >= -58.0) & (act_d2_f.sum(dim=-1) >= 2.0)

            eR10_4s = (_unfold_4s_full_d2(e10_t) * act_d2_f).sum(dim=-1) / act_d2_cnt
            eR12_4s = (_unfold_4s_full_d2(e12_t) * act_d2_f).sum(dim=-1) / act_d2_cnt
            eL10_4s_act = (_unfold_4s_full_d2(eL10_f) * act_d2_f).sum(dim=-1) / act_d2_cnt
            eL12_4s_act = (_unfold_4s_full_d2(eL12_f) * act_d2_f).sum(dim=-1) / act_d2_cnt
            E_rend_4s_act = (_unfold_4s_full_d2(E_rend_mono_t) * act_d2_f).sum(dim=-1) / act_d2_cnt
            E_ref_4s_act_m = (_unfold_4s_full_d2(tot_ref_mono_f) * act_d2_f).sum(dim=-1) / act_d2_cnt
            shR10_4s = eR10_4s / (E_rend_4s_act + 1e-14)
            shL10_4s = eL10_4s_act / (E_ref_4s_act_m + 1e-14)
            hf10_aud = w_d2_valid & (10.0 * torch.log10(2.0 * eR10_4s + 1e-18) > -60.0) & (shR10_4s >= 0.015)
            exc_10_20 = 10.0 * torch.log10((eR10_4s + 1e-16) / (eL10_4s_act + 1e-16))
            exc_12_20 = 10.0 * torch.log10((eR12_4s + 1e-16) / (eL12_4s_act + 1e-16))
            if bool(hf10_aud.any().item()):
                _hf10_knee = 0.3 if is_drum else 0.8
                p10_v = F.softplus((exc_10_20[hf10_aud] - _hf10_knee) * 1.4) ** 2
                p12_v = F.softplus((exc_12_20[hf10_aud] - (0.6 if is_drum else 1.2)) * 1.2) ** 2
                pen_hf10 = 0.5 * p10_v.mean() + 0.5 * p10_v.max()
                pen_hf12 = 0.5 * p12_v.mean() + 0.5 * p12_v.max()
                # Exact 1:1 Gate-D2 `HF_SHARE_SIZZLE` barrier (`shR_10 - shL_10 <= +0.20`):
                sh_exc = F.relu((shR10_4s[hf10_aud] - shL10_4s[hf10_aud]) - 0.12) ** 2
                sh_hard = F.relu((shR10_4s[hf10_aud] - shL10_4s[hf10_aud]) - 0.17) ** 2
                pen_hf_share = (
                    450.0 * sh_exc.mean() + 650.0 * sh_exc.max()
                    + 1800.0 * sh_hard.sum() + 2400.0 * sh_hard.max()
                )
            else:
                pen_hf10 = torch.zeros((), dtype=torch.float32, device=device)
                pen_hf12 = torch.zeros((), dtype=torch.float32, device=device)
                pen_hf_share = torch.zeros((), dtype=torch.float32, device=device)

            pen_hf_flat = torch.zeros((), dtype=torch.float32, device=device)
            if fl_hf_r_f is not None and bool(hf10_aud.any().item()):
                if hf418_pair_idx is not None:
                    P_hf_o = P_hM[2 * hf418_pair_idx] + P_hM[2 * hf418_pair_idx + 1] + 1e-18
                else:
                    P_hf_o = P_hM[hf418_idx_t] + 1e-18
                fl_hf_o_f = torch.exp(torch.log(P_hf_o).mean(dim=0)) / (P_hf_o.mean(dim=0) + 1e-18)
                fl_hf_o_4s = (_unfold_4s_full_d2(fl_hf_o_f) * act_d2_f).sum(dim=-1) / act_d2_cnt
                fl_hf_ref_4s = (_unfold_4s_full_d2(fl_hf_r_f) * act_d2_f).sum(dim=-1) / act_d2_cnt
                fl_valid = hf10_aud & (fl_hf_ref_4s >= 0.05)
                if bool(fl_valid.any().item()):
                    # Non-diluted 4s window 4-18 kHz flatness ratio barrier (1:1 with Gate D2 `HF_FLAT <= 1.95x`):
                    fl_log_exc = torch.log((fl_hf_o_4s[fl_valid] + 1e-5) / (fl_hf_ref_4s[fl_valid] + 1e-5))
                    pf_v = F.relu(fl_log_exc - 0.25) ** 2  # engages smoothly above 1.28x ratio
                    pf_hard = F.relu(fl_log_exc - 0.45) ** 2  # hard barrier above 1.57x (Gate D2 fails > 1.95x!)
                    pen_hf_flat = (
                        35.0 * pf_v.mean() + 70.0 * pf_v.max()
                        + 220.0 * pf_hard.sum() + 450.0 * pf_hard.max()
                    )

            w_d2 = 1.65 if is_drum else 1.25
            loss_upper = (
                w_d2 * (0.40 * pen_b17_fr + 0.50 * pen_b17_w4 + 0.55 * pen_b17_4s_direct)
                + 12.0 * pen_b17_worst
                + 0.20 * pen_b10
                + (1.10 if is_drum else 0.55) * pen_hf10
                + (0.55 if is_drum else 0.35) * pen_hf12
                + pen_hf_share
                + pen_hf_flat
            )

            # 3) Coherent Active-Overlap Envelope + Section & Phrase RMS Arc Loss + Strict Global RMS Lock
            #    Evaluated strictly over `act_both` (never silence/bleed gaps!) so fader never slams +-8.5 dB rails!
            d_fr_env = torch.clamp(
                (10.0 * torch.log10(tot_rend_f + 1e-14) - 10.0 * torch.log10(tot_ref_f + 1e-14))[act_both],
                -10.0,
                10.0,
            )
            loss_env_fast = d_fr_env.abs().mean() + 0.05 * (d_fr_env * d_fr_env).mean()

            E_rend_250 = F.avg_pool1d(tot_rend_f.view(1, 1, -1), kernel_size=k_250, stride=k_250).view(-1)
            d_250 = torch.clamp((10.0 * torch.log10(E_rend_250 + 1e-14) - ref_250_db)[act_250], -12.0, 12.0)
            loss_rms_250 = d_250.abs().mean() + 0.12 * (d_250 * d_250).mean()

            E_rend_4s_full = _unfold_4s_full(tot_rend_f).mean(dim=-1) if n_t >= k_4s else F.avg_pool1d(tot_rend_f.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
            rend_4s_db_full = torch.clamp(10.0 * torch.log10(2.0 * E_rend_4s_full + 1e-16), min=-68.0)
            d_4s = torch.clamp((rend_4s_db_full - ref_4s_db_full)[act_4s_full], -14.0, 14.0)
            # Non-diluted worst-window section RMS hinge (1:1 aligned with Cat 9 & Cat 11 Rolling-4s RMS
            # AND prevents macro envelope tilt that triggers spurious sidechain anti-correlation!)
            _rms_exc4 = F.relu(d_4s.abs() - 1.2) ** 2
            _rms_hard4 = F.relu(d_4s.abs() - 3.8) ** 2
            _k_r4 = max(1, min(4, int(_rms_exc4.numel())))
            # REDUCTION_OK: axis=rms_4s_hard_barrier_sum | risk=single_window_max_starvation | preserved=all_violating_4s_windows_receive_gradient
            loss_rms_4s = (
                d_4s.abs().mean()
                + 0.45 * (d_4s * d_4s).mean()
                + 4.00 * _rms_exc4.mean()
                + 2.40 * torch.topk(_rms_exc4, k=_k_r4).values.mean()
                + 18.0 * _rms_hard4.max()
                + 10.0 * _rms_hard4.sum()
            )

            d_glob = 10.0 * torch.log10((tot_rend_f[act_ref].mean() + 1e-14) / (tot_ref_f[act_ref].mean() + 1e-14))
            d_glob_all = 10.0 * torch.log10((tot_rend_f.mean() + 1e-14) / (tot_ref_f.mean() + 1e-14))
            w_env_f = 0.22 if is_drum else 0.35
            loss_rms = w_env_f * loss_env_fast + 0.55 * loss_rms_250 + 1.15 * loss_rms_4s + 2.40 * (d_glob * d_glob) + 1.80 * (d_glob_all * d_glob_all)

            # 4) Stereo Side-Share & L/R Balance Loss
            if do_stereo and ES_out_t is not None and EL_out_t is not None and ER_out_t is not None:
                EM_r4 = F.avg_pool1d(EM_out_t.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                ES_r4 = F.avg_pool1d(ES_out_t.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                EL_r4 = F.avg_pool1d(EL_out_t.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                ER_r4 = F.avg_pool1d(ER_out_t.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                side_sh_r4 = ES_r4 / (EM_r4 + ES_r4 + 1e-14)
                lr_db_r4 = 10.0 * torch.log10((EL_r4 + 1e-14) / (ER_r4 + 1e-14))
                side_diff = (side_sh_r4 - side_sh_ref_4s)[act_4s]
                lr_diff = (lr_db_r4 - lr_db_ref_4s)[act_4s]
                over_wide = F.relu(side_sh_r4[act_4s] - torch.clamp(side_sh_ref_4s[act_4s] + 0.04, max=0.48))
                loss_stereo = (
                    (side_diff * side_diff).mean() * 45.0
                    + (over_wide * over_wide).mean() * 80.0
                    + 0.35 * (lr_diff.abs().mean() + 0.15 * (lr_diff * lr_diff).mean())
                )
            else:
                loss_stereo = torch.zeros((), dtype=torch.float32, device=device)

            # 5) Work-Budget & Temporal/Spectral Smoothness Regularizer
            reg_eq_band = ((eq_db_k[:, 1:] - eq_db_k[:, :-1]) ** 2).mean()
            reg_eq_l2 = (eq_db_k * eq_db_k).mean()
            if n_knots > 1:
                reg_eq_sec = ((eq_db_k[1:, :] - eq_db_k[:-1, :]) ** 2).mean()
                reg_lpf_sec = ((log_fc_k[1:] - log_fc_k[:-1]) ** 2).mean()
            else:
                reg_eq_sec = torch.zeros((), dtype=torch.float32, device=device)
                reg_lpf_sec = torch.zeros((), dtype=torch.float32, device=device)
            reg_fader = (0.10 if is_drum else 0.06) * (gain_t * gain_t).mean() + 3.0 * ((gain_t[1:] - gain_t[:-1]) ** 2).mean()
            reg_st = torch.zeros((), dtype=torch.float32, device=device)
            if do_stereo and w_k is not None and p_k is not None:
                if n_knots > 1:
                    reg_st = reg_st + 0.12 * ((w_k[1:] - w_k[:-1]) ** 2).mean() + 0.04 * ((p_k[1:] - p_k[:-1]) ** 2).mean()
                if not dry_has_side:
                    reg_st = reg_st + 0.25 * ((w_k - 1.0) ** 2).mean()
                else:
                    reg_st = reg_st + 0.02 * ((w_k - 1.0) ** 2).mean()
                reg_st = reg_st + 0.015 * (p_k * p_k).mean()

            mb_gr_w = 0.002 if is_drum else 0.030
            reg_mb = (
                0.018 * (mb_makeup * mb_makeup).mean()
                + mb_gr_w * (mb_gr_db[:, act_ref] * mb_gr_db[:, act_ref]).mean()
            )
            # Wah-Preservation, 1s Bar-Level Chroma Balance (Gate H1!), & 220-6k Flatness Guard on melodic stems:
            loss_mel_guard = torch.zeros((), dtype=torch.float32, device=device)
            if C_mat is not None and chroma_ref_1s is not None and chroma_act_1s is not None:
                ch_y_fr = C_mat @ P_hM  # (12, n_t)
                ch_y_1s = F.avg_pool1d(ch_y_fr.unsqueeze(0), kernel_size=k_1s, stride=s_1s).squeeze(0)
                ch_y_n = ch_y_1s / torch.clamp(ch_y_1s.norm(dim=0, keepdim=True), min=1e-9)
                cos_1s = (ch_y_n[:, chroma_act_1s] * chroma_ref_1s[:, chroma_act_1s]).sum(dim=0)
                ch_err = 1.0 - cos_1s
                k_ch = max(1, min(12, int(ch_err.numel() // 8) + 1))
                loss_mel_guard = (
                    loss_mel_guard
                    + 2.4 * ch_err.mean()
                    + 2.0 * torch.topk(ch_err, k=k_ch).values.mean()
                )
            if (
                Q60_mat is not None
                and q60_ref_pk is not None
                and q60_ref_db is not None
                and q60_on_ref is not None
                and q60_act_ref is not None
            ):
                # Stage 4B-3b Arm 1 ([A-S4B2-N4]): exact stereo power `0.5*(P_L + P_R)` parity!
                if mono_out:
                    _qy = Q60_mat @ P_hM  # (60, n_t)
                elif do_stereo and w_t is not None and p_t is not None:
                    _g_lr_avg = 0.5 * (gL * gL + gR * gR)
                    _g_lr_dif = (gL * gL - gR * gR) * w_t
                    _qy = torch.clamp(
                        _g_lr_avg.unsqueeze(0) * (
                            (Q60_mat @ P_hM) + w2_1d.unsqueeze(0) * (Q60_mat @ (H_tot_sq * P_dS))
                        ) + _g_lr_dif.unsqueeze(0) * (Q60_mat @ (H_tot_sq * P_dX)),
                        min=0.0,
                    )
                else:
                    _qy = Q60_mat @ (P_hM + (H_tot_sq * P_dS))  # exact 0.5*(P_L + P_R) = P_M + P_S!
                _qpk_use = torch.maximum(q60_ref_pk, _qy.max().detach())
                _qy_db = torch.clamp(10.0 * torch.log10(_qy / (_qpk_use + 1e-18) + 1e-12), min=-65.0, max=0.0)
                _qdiff = _qy_db - q60_ref_db
                _fmax_y = _qy_db.max(dim=0, keepdim=True).values
                _on_y_w = torch.sigmoid((_qy_db - torch.clamp(_fmax_y - 18.0, min=-46.0)) * 0.5) * (_fmax_y > -44.0).float()
                _act_y_w = torch.sigmoid((_qy_db + 28.0) * 0.5)
                _fp_q = _on_y_w * (~q60_on_ref).float() * (F.relu(_qdiff - 5.5) ** 2)
                _fn_q = q60_on_ref.float() * (F.relu(-_qdiff - 5.5) ** 2)
                _g12_miss = q60_act_ref.float() * (F.relu(-_qdiff - 6.0) ** 2)
                _g12_wrong = _act_y_w * (F.relu(_qdiff - 6.0) ** 2)
                _q_act_u = q60_on_ref | q60_act_ref
                _q_l1 = _qdiff[_q_act_u].abs().mean()
                _q_fr_pen = (_fp_q + _fn_q + _g12_miss + _g12_wrong).mean(dim=0)
                _q_4s = F.avg_pool1d(_q_fr_pen.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                _k_q4 = max(1, min(6, int(_q_4s.numel())))
                loss_mel_guard = (
                    loss_mel_guard
                    + 1.80 * _q_l1
                    + 1.10 * (_fp_q.sum() / q60_n_on_ref)
                    + 1.10 * (_fn_q.sum() / q60_n_on_ref)
                    + 1.25 * (_g12_miss.sum() / q60_n_act_ref)
                    + 1.25 * (_g12_wrong.sum() / q60_n_act_ref)
                    + 7.50 * torch.topk(_q_4s, k=_k_q4).values.mean()
                )
            if preserve_wah:
                P_wah_out = P_hM[wah_idx_t]
                mag_yw_o = torch.sqrt(P_wah_out + 1e-12)
                cent_y_o = (mag_yw_o * freqs_wah_t).sum(dim=0) / (mag_yw_o.sum(dim=0) + 1e-9)
                env_y_o = 10.0 * torch.log10(P_wah_out.mean(dim=0) + 1e-12)
                ev_yo = env_y_o[act_ref] - env_y_o[act_ref].mean()
                cv_yo = cent_y_o[act_ref] - cent_y_o[act_ref].mean()
                wah_r_out = (ev_yo * cv_yo).sum() / (torch.norm(ev_yo) * torch.norm(cv_yo) + 1e-9)
                loss_mel_guard = loss_mel_guard + 8.0 * (F.relu(wah_r_ref_val - wah_r_out) ** 2) + 1.5 * (wah_r_out - wah_r_ref_val).abs()
            if log_flat_ref_t is not None:
                P_fl_o = P_hM[flat_idx_t]
                fl_o_t = torch.exp(torch.log(P_fl_o + 1e-18).mean(dim=0)) / (P_fl_o.mean(dim=0) + 1e-18)
                lf_fr = torch.log(fl_o_t + 1e-7) - log_flat_ref_t
                if is_drum and e_fl_ref_fr is not None and e_fl_dry_fr is not None and n_t >= k_4s:
                    # Exact 1:1 per-4s-window LOCAL Gate-16 hit mask (including trailing partial window [-k_4s:]!)
                    # so quiet intro/outro drum tiles (01_kick [240-260s], 02_snare [80-112s]) NEVER get masked out!
                    _er_fw = _unfold_4s_full_d2(e_fl_ref_fr)  # (n_w, k_4s)
                    _ed_fw = _unfold_4s_full_d2(e_fl_dry_fr)  # (n_w, k_4s)
                    _lf_fw = _unfold_4s_full_d2(lf_fr)        # (n_w, k_4s)
                    _tr_fw = torch.maximum(torch.quantile(_er_fw, 0.90, dim=-1, keepdim=True) * 0.05, torch.quantile(_er_fw, 0.99, dim=-1, keepdim=True) * 0.03)
                    _td_fw = torch.maximum(torch.quantile(_ed_fw, 0.90, dim=-1, keepdim=True) * 0.05, torch.quantile(_ed_fw, 0.99, dim=-1, keepdim=True) * 0.03)
                    _m_fw = ((_er_fw > _tr_fw) & (_ed_fw > _td_fw)).float()
                    _cnt_fw = _m_fw.sum(dim=-1)
                    _aud_fw = (_unfold_4s_full_d2(tot_ref_mono_f).mean(dim=-1) > 0.5 * (10.0 ** (-50.0 / 10.0))) & (_cnt_fw >= 3.0)
                    _lf_4s_all = (_lf_fw * _m_fw).sum(dim=-1) / torch.clamp(_cnt_fw, min=1.0)
                    lf_4s_act = _lf_4s_all[_aud_fw] if bool(_aud_fw.any().item()) else _lf_4s_all
                else:
                    _fl_m_f = act_ref.float()
                    lf_all = lf_fr * _fl_m_f
                    _fl_cnt_4s = F.avg_pool1d(_fl_m_f.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                    lf_4s = F.avg_pool1d(lf_all.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1) / torch.clamp(
                        _fl_cnt_4s, min=1e-3
                    )
                    _act_fl_4s = act_4s & (_fl_cnt_4s > 1e-3)
                    lf_4s_act = lf_4s[_act_fl_4s] if bool(_act_fl_4s.any().item()) else lf_4s[act_4s]
                # Non-diluted 4s window flatness guard (blocks < 0.25x tonal collapse AND > 2.8x drum / 3.0x melodic fuzz wash!)
                low_fl_4s = F.relu(-lf_4s_act - 0.45) ** 2
                # Exact 1:1 with fx_chains.py L5310: only enforce hard < 0.25x collapse barrier on active
                # melodic 4s windows where reference ITSELF has real broadband texture (`fl_r >= 0.012` &
                # `rms > max(-46 dB, p95 - 22 dB)`), with knee at 1.18 (0.31x -> never fights GRIT on pure tonal bars!).
                if not is_drum:
                    _fl_r_4s_v = F.avg_pool1d((torch.exp(log_flat_ref_t) * act_ref.float()).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1) / torch.clamp(act_ref_4s_cnt, min=1e-3)
                    _fl_aud_thr_lin = 0.5 * (10.0 ** (max(-46.0, float(p95_ref_db) - 22.0) / 10.0))
                    _fl_cat11_m = (_fl_r_4s_v >= 0.012) & (E_ref_4s > _fl_aud_thr_lin) & _act_fl_4s
                    if bool(_fl_cat11_m.any().item()):
                        _lfg_v = F.relu(-lf_4s[_fl_cat11_m] - 1.18) ** 2
                        loss_low_fl_gate = 180.0 * _lfg_v.sum() + 300.0 * _lfg_v.max()
                    else:
                        loss_low_fl_gate = torch.zeros((), dtype=torch.float32, device=device)
                else:
                    loss_low_fl_gate = torch.zeros((), dtype=torch.float32, device=device)
                _hi_fl_knee = 0.45 if is_drum else 0.80
                hi_fl_4s = F.relu(lf_4s_act - _hi_fl_knee) ** 2
                k_fl = max(1, min(6, int(lf_4s_act.numel())))
                _w_hfl_m = 26.0 if is_drum else 3.5
                _w_hfl_k = 52.0 if is_drum else 4.5
                _w_hfl_max = 36.0 if is_drum else 0.0
                loss_mel_guard = (
                    loss_mel_guard
                    + 20.0 * low_fl_4s.mean()
                    + 38.0 * torch.topk(low_fl_4s, k=k_fl).values.mean()
                    + loss_low_fl_gate
                    + _w_hfl_m * hi_fl_4s.mean()
                    + _w_hfl_k * torch.topk(hi_fl_4s, k=k_fl).values.mean()
                    + _w_hfl_max * hi_fl_4s.max()
                )
                # Exact 1:1 16s-tile Gate-16 differentiable median flatness ratio at 2048-pt bin spacing on drums!
                # Catches outlier tiles (01_kick [240-260s], 02_snare [80-112s]) with ZERO 4s-vs-16s or mean-vs-median blind spot!
                if is_drum and drum_g16_tiles:
                    if drum_fl_pair_idx is not None:
                        _P_fo2 = P_hM[2 * drum_fl_pair_idx] + P_hM[2 * drum_fl_pair_idx + 1]
                    else:
                        _P_fo2 = P_fl_o
                    _fl_o2 = torch.exp(torch.log(_P_fo2 + 1e-18).mean(dim=0)) / (_P_fo2.mean(dim=0) + 1e-18)
                    _g16_exs = []
                    for _idx_g16, _log_r_med in drum_g16_tiles:
                        # Smooth central-interquartile mean (Q40..Q75 of sorted hit frames) sends clean,
                        # chatter-free gradient to 35% of hit frames simultaneously instead of 1 single median frame!
                        _fl_s = torch.sort(_fl_o2[_idx_g16]).values
                        _ns_g = int(_fl_s.numel())
                        _ia_g = max(0, int(0.40 * _ns_g))
                        _ib_g = max(_ia_g + 1, min(_ns_g, int(0.75 * _ns_g) + 1))
                        _o_iqm = _fl_s[_ia_g:_ib_g].mean()
                        _lr_t = torch.log(_o_iqm + 1e-7) - _log_r_med
                        # Exact 1.00x target (0.0 knee) for excess flatness (never crushes below 1.0x!)
                        # eliminates the 4096-vs-2048 temporal window gap so 2048-pt Gate 16 passes cleanly!
                        _g16_exs.append(F.relu(_lr_t) ** 2)
                    _g16_vec = torch.stack(_g16_exs)
                    loss_mel_guard = loss_mel_guard + 55.0 * _g16_vec.mean() + 110.0 * _g16_vec.sum() + 180.0 * _g16_vec.max()

            # Objective-Gate Alignment on melodic stems (bounded linear smooth penalties — NEVER uncapped quadratic blowups!):
            # 1) Rolling-4s 1.4-6.5 kHz grit-share parity (Cat 11 GRIT_DRIFT <= +-25%)
            # 2) Global 1.8-12 kHz presence+air parity (Cat 9 >= 0.45x when ref >= 12%)
            # 3) Unified 5-Band Rolling-4s Spectral Share Parity (60-250 / 250-800 / 800-2.5k / 2.5-6.5k / 6.5-16k):
            #    exact 1:1 with audit_mix_rolling_4s — locks BOTH MIX_BAND_TILT AND MIX_PRESENCE_VEIL cleanly
            #    without crushing 800-2.5 kHz denominators!
            if (not is_drum) and (not is_bass):
                # Exact 1:1 with fx_chains.py L5076 & L5261: per-frame 1.4-6.5 kHz grit ratio evaluated
                # strictly over active `act_both` frames, matching BOTH 4 s active-frame median AND mean!
                if act_both_u is not None and grit_med_idx_4s is not None and grit_med_ref_4s is not None and grit_mean_ref_4s is not None and grit_act_4s is not None and bool(grit_act_4s.any().item()):
                    grit_r_fr = (P_hM * m_grit_t).sum(dim=0) / (P_hM.sum(dim=0) + 1e-14)
                    _gm_u = grit_r_fr.unfold(0, k_4s, s_4s)
                    _gm_s = torch.sort(torch.where(act_both_u, _gm_u, torch.full_like(_gm_u, 2.0)), dim=1).values
                    # Smooth 5-point central median average avoids single-frame subgradient chatter in Adam!
                    _mi_0 = grit_med_idx_4s
                    _mi_lo1 = torch.clamp(_mi_0 - 1, min=0)
                    _mi_lo2 = torch.clamp(_mi_0 - 2, min=0)
                    _mi_hi1 = torch.minimum(_mi_0 + 1, torch.clamp(2 * _mi_0, max=k_4s - 1))
                    _mi_hi2 = torch.minimum(_mi_0 + 2, torch.clamp(2 * _mi_0, max=k_4s - 1))
                    grit_med_r_4s = 0.2 * (
                        _gm_s.gather(1, _mi_lo2.unsqueeze(1)).squeeze(1)
                        + _gm_s.gather(1, _mi_lo1.unsqueeze(1)).squeeze(1)
                        + _gm_s.gather(1, _mi_0.unsqueeze(1)).squeeze(1)
                        + _gm_s.gather(1, _mi_hi1.unsqueeze(1)).squeeze(1)
                        + _gm_s.gather(1, _mi_hi2.unsqueeze(1)).squeeze(1)
                    )
                    grit_mean_r_4s = (
                        F.avg_pool1d((grit_r_fr * act_both_f).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                        / torch.clamp(act_both_4s_cnt, min=1e-4)
                    )
                    grit_med_diff = (grit_med_r_4s - grit_med_ref_4s)[grit_act_4s].abs()
                    grit_mean_diff = (grit_mean_r_4s - grit_mean_ref_4s)[grit_act_4s].abs()
                    grit_diff = 0.65 * grit_med_diff + 0.35 * grit_mean_diff
                    _g_bar = torch.maximum(grit_med_diff, grit_mean_diff)
                else:
                    grit_r_4s = F.avg_pool1d((P_hM * m_grit_t).sum(dim=0).view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1) / (E_rend_mono_4s + 1e-14)
                    grit_diff = (grit_r_4s - grit_ref_4s)[act_4s].abs()
                    _g_bar = grit_diff
                sp_grit = F.softplus((_g_bar - 0.08) * 8.0)
                sq_grit = F.relu(_g_bar - 0.08) ** 2
                sq_grit_hard = F.relu(_g_bar - 0.12) ** 2
                sq_grit_gate = F.relu(_g_bar - 0.20) ** 2  # balanced Cat-11 cliff guard (<= 25%!) — exact 0.0 when <= 20%!
                k_gr = max(1, min(6, int(sp_grit.numel())))
                _n_gr_hard = torch.clamp((_g_bar > 0.12).float().sum(), min=1.0)
                # Smooth simultaneous multi-window barrier (zero single-window `.max()` Adam oscillation!)
                loss_mel_guard = (
                    loss_mel_guard
                    + 6.5 * grit_diff.mean()
                    + 7.0 * torch.topk(sp_grit, k=k_gr).values.mean()
                    + 120.0 * sq_grit.mean()
                    + 220.0 * torch.topk(sq_grit, k=k_gr).values.mean()
                    + 420.0 * (sq_grit_hard.sum() / _n_gr_hard)
                    + 140.0 * sq_grit_hard.sum()
                    + 800.0 * sq_grit_gate.sum()
                    + 1200.0 * sq_grit_gate.max()
                )

                # Differentiable Reverb Tail-Duty (P50 - P95 active RMS dB) parity guard (exact 1:1 with
                # Cat 11 `reverb_tail` so 75 ms fader / LPF never dries out FX-Invert's calibrated reverb tail!)
                if ref_tail_duty_db is not None and n_act_td >= 24:
                    _rend_f_db_td = 10.0 * torch.log10(2.0 * tot_rend_f[act_td] + 1e-18)
                    _rtd_s = torch.sort(_rend_f_db_td).values
                    _i50a_r, _i50b_r = int(0.47 * n_act_td), max(int(0.47 * n_act_td) + 1, int(0.53 * n_act_td))
                    _i95a_r, _i95b_r = int(0.93 * n_act_td), max(int(0.93 * n_act_td) + 1, int(0.97 * n_act_td))
                    _rend_td_db = _rtd_s[_i50a_r:_i50b_r].mean() - _rtd_s[_i95a_r:_i95b_r].mean()
                    _td_err = (_rend_td_db - ref_tail_duty_db).abs()
                    loss_mel_guard = loss_mel_guard + 0.65 * _td_err + 2.80 * (F.relu(_td_err - 1.2) ** 2)

                # Exact 1:1 Cat-11 MIDI post-note release-gap tail preservation (`tail_med - pk_note`)
                # so 75 ms fader / MB-Comp NEVER dries out FX-Invert's calibrated reverb release tails!
                if len(midi_gap_specs) >= 2:
                    _rend_f_db_mg = 10.0 * torch.log10(2.0 * tot_rend_f + 1e-18)
                    _mg_deltas = []
                    for _pk0, _pk1, _g0, _g1, _ref_rel_g in midi_gap_specs:
                        _pk_y = _rend_f_db_mg[_pk0:_pk1].max()
                        _tl_y = torch.median(_rend_f_db_mg[_g0:_g1])
                        _mg_deltas.append(torch.clamp((_tl_y - _pk_y) - _ref_rel_g, -24.0, 18.0))
                    _mg_vec = torch.stack(_mg_deltas)
                    _mg_med = torch.median(_mg_vec)
                    loss_mel_guard = (
                        loss_mel_guard
                        + 1.80 * _mg_med.abs()
                        + 24.00 * (F.relu(-_mg_med - 1.5) ** 2)
                        + 8.00 * (F.relu(_mg_med - 2.5) ** 2)
                        + 4.50 * (F.relu(-_mg_vec - 2.5) ** 2).mean()
                    )

                if pres_ref_glob >= 0.10:
                    pres_r_glob = (P_hM * m_pres_t)[:, act_ref].sum() / (P_hM[:, act_ref].sum() + 1e-14)
                    pres_def_db = torch.clamp(F.relu(10.0 * torch.log10((pres_ref_glob + 1e-6) / (pres_r_glob + 1e-6)) - 1.2), max=10.0)
                    loss_mel_guard = loss_mel_guard + 1.6 * pres_def_db

            # Explicit Cat 9 Upper-Band (4-12 kHz) Collapse Barrier for ALL non-bass stems
            # (melodic + drums such as 02_snare / 04_hh / 05_ride! Stage 5 Arm 3: eliminates 02_snare CAT9_HF_AIR_COLLAPSE!)
            if (not is_bass) and up412_ref_glob >= 0.045:
                up412_r_glob = (P_hM * m_up412_t)[:, act_ref].sum() / (P_hM[:, act_ref].sum() + 1e-14)
                up412_def_db = torch.clamp(F.relu(10.0 * torch.log10((up412_ref_glob + 1e-6) / (up412_r_glob + 1e-6)) - 2.0), max=14.0)
                # Hard Cat 9 Upper-Band floor barrier (0.22x == -6.58 dB -> knee at -4.2 dB deficit matches pen_b17_worst scale!)
                up412_hard_def = F.relu(10.0 * torch.log10((up412_ref_glob + 1e-6) / (up412_r_glob + 1e-6)) - 4.2)
                loss_mel_guard = (
                    loss_mel_guard
                    + 4.5 * (up412_def_db * up412_def_db) * 0.25
                    + 2.2 * up412_def_db
                    + 18.0 * (up412_hard_def * up412_hard_def)
                )

            # Apply unified 5-Band Rolling-4s Spectral Share Parity (incl. 6.5-16 kHz air!) to ALL non-bass stems
            # (melodic + snare/hi-hat drums) with balanced quadratic barrier matching `loss_upper` so DDSP-Strip
            # carves narrow HF excess surgically via 24-band EQ instead of over-LPFing 2.5-16 kHz by -10 dB!
            if (not is_bass) and bool(R4_act_4s.any().item()):
                R4_rend_4s = F.avg_pool1d((R4_mat_t @ P_hM).unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0) / (E_rend_mono_4s.unsqueeze(0) + 1e-14)
                R4_db_d = torch.clamp(
                    10.0 * torch.log10((R4_rend_4s + 1e-7) / (R4_ref_4s + 1e-7)),
                    -12.0,
                    12.0,
                )
                r4_abs_v = R4_db_d[R4_act_4s].abs()
                sp_r4 = F.softplus((r4_abs_v - 2.0) * 1.0)
                sq_r4_3 = F.relu(r4_abs_v - 3.0) ** 2
                sq_r4_5 = F.relu(r4_abs_v - 5.0) ** 2
                k_r4 = max(1, min(8, int(sp_r4.numel())))
                loss_mel_guard = (
                    loss_mel_guard
                    + 0.45 * r4_abs_v.mean()
                    + 1.10 * torch.topk(sp_r4, k=k_r4).values.mean()
                    + 1.80 * sq_r4_3.mean()
                    + 6.50 * torch.topk(sq_r4_3, k=k_r4).values.mean()
                    + 8.00 * torch.topk(sq_r4_5, k=k_r4).values.mean()
                )
                # Extra balancing under-energy term on 6.5-16 kHz (offsets loss_upper's one-sided excess guards!)
                air65_act = R4_act_4s[4]
                if bool(air65_act.any().item()):
                    air65_under = F.softplus((-R4_db_d[4, air65_act] - 1.5) * 1.0)
                    air65_deep = F.relu(-R4_db_d[4, air65_act] - 3.0) ** 2
                    k_a65 = max(1, min(4, int(air65_under.numel())))
                    loss_mel_guard = (
                        loss_mel_guard
                        + 3.0 * torch.topk(air65_under, k=k_a65).values.mean()
                        + 4.5 * torch.topk(air65_deep, k=k_a65).values.mean()
                    )

            # Keep combined EQ + 4-band compressor strictly inside the Anti-Goodhart work budget (P95 |gain| <= 12.0 dB!)
            comb_spec_abs = spec_tot_db_ft[:, act_ref].abs()
            _cs_flat = comb_spec_abs.reshape(-1)
            _cs_step = max(1, int(_cs_flat.numel()) // 2_000_000)
            # REDUCTION_OK: axis=active_tf_gain_cells_p95 | risk=tail_notch_count | preserved=1_to_1_with_ANTI_GOODHART_FX_BUDGET_P95_12dB_gate
            _p95_spec_db = torch.quantile(_cs_flat[::_cs_step], 0.95)
            reg_budget = (
                0.35 * (F.relu(comb_spec_abs - 9.8) ** 2).mean()
                + 24.0 * (F.relu(_p95_spec_db - 10.6) ** 2)
                + 120.0 * (F.relu(_p95_spec_db - 11.3) ** 2)
            )

            eq_band_w = 0.018 if is_drum else 0.032
            loss_reg = (
                eq_band_w * reg_eq_band
                + 0.026 * reg_eq_sec
                + 0.014 * reg_eq_l2
                + 0.045 * reg_lpf_sec
                + reg_fader
                + reg_st
                + reg_mb
                + reg_budget
            )
            return loss_bark + loss_upper + loss_rms + loss_stereo + loss_mel_guard + loss_reg

        # Measure initial un-optimized loss
        with torch.no_grad():
            loss_before = float(_compute_loss().item())

        steps = max(1, int(n_steps))
        opt = torch.optim.Adam(param_groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.02)

        best_loss = loss_before
        best_state = [p.detach().clone() for p in params]
        for _step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = _compute_loss()
            if not torch.isfinite(loss):
                break
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_state = [p.detach().clone() for p in params]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()

        # Re-evaluate clean final loss (restoring best checkpoint if final step overshot a discrete mask edge!)
        td_report: dict[str, Any] = {"enabled": False}
        soft_clip_report: dict[str, Any] = {"enabled": False}
        with torch.no_grad():
            loss_final = float(_compute_loss().item())
            if (not math.isfinite(loss_final)) or (best_loss < loss_final):
                for _p_cur, _p_best in zip(params, best_state):
                    _p_cur.copy_(_p_best)
                loss_after = best_loss
            else:
                loss_after = loss_final
            log_fc_k, eq_db_k, eq_db_ft, mb_state, gain_t, trim_db, H_lpf_sq, _H_tot_sq, w_k, p_k, w_t, p_t = _compute_curves()
            mb_thresh, mb_ratio, mb_makeup, rel_w, mb_gr_db, mb_gain_db_ft, spec_tot_db_ft = mb_state

            # Spectral transfer (LPF * EQ * 4-band Multiband Comp + smooth Nyquist anti-click guard)
            # applied identically to L and R STFTs -> 100% stereo phase preserved & ZERO Gate D1 clicks!
            H_spec = torch.sqrt(torch.clamp(H_lpf_sq, min=0.0)) * torch.pow(10.0, spec_tot_db_ft * 0.05)  # (n_f, n_t)
            if not is_drum:
                fc_nyq = float(np.clip(max(ref_e99 * 1.05, 8500.0), 8500.0, 14500.0))
                H_spec = H_spec / torch.sqrt(1.0 + (freqs_t / fc_nyq) ** 6)
            Z_out = torch.stack([Z_dL * H_spec, Z_dR * H_spec], dim=0)  # (2, n_f, n_t)
            y2 = _istft_torch(torch, Z_out, win, length=n_samples, n_fft=n_fft_st, hop=_HOP)  # (2, n_samples)

            # Sample-level smooth macro phrase fader + global trim (C1 smooth, ZERO clicks!)
            gain_lin_t = torch.pow(10.0, (gain_t + trim_db) * 0.05)  # (n_t,)
            gain_samp = F.interpolate(gain_lin_t.view(1, 1, -1), size=n_samples, mode="linear", align_corners=True).view(1, -1)
            y2 = y2 * gain_samp

            # Sample-level smooth M/S stereo width & L/R pan balance (C1 smooth, ZERO clicks!)
            if do_stereo and w_t is not None and p_t is not None:
                w_samp = F.interpolate(w_t.view(1, 1, -1), size=n_samples, mode="linear", align_corners=True).view(-1)
                p_samp = F.interpolate(p_t.view(1, 1, -1), size=n_samples, mode="linear", align_corners=True).view(-1)
                gL_s = torch.pow(10.0, p_samp * 0.025)
                gR_s = torch.pow(10.0, -p_samp * 0.025)
                ym = 0.5 * (y2[0] + y2[1])
                ys = 0.5 * (y2[0] - y2[1])
                y_L = gL_s * (ym + w_samp * ys)
                y_R = gR_s * (ym - w_samp * ys)
                y2 = torch.stack([y_L, y_R], dim=0)

            torch.nan_to_num_(y2, nan=0.0, posinf=0.0, neginf=0.0)

        # Stage A2 (Drums only): Signal-Driven Studio Transient & Sustain Designer (SPL Transient Designer physics).
        # Purely signal-driven 3-knob global envelope shaper (attack_db, sustain_db, makeup_db) using causal 5/35/220 ms
        # sidechain envelopes applied identically to L & R (100% phase/S3 preserving, level-independent across velocity tiers!).
        # Tightens excess VST cymbal/tom decay tails (>55 ms) and restores dull drum attack punch without per-time masks.
        if is_drum and ref_td_2 is not None and n_samples >= max(_N_FFT * 2, int(0.5 * sr)):
            _td_hop = max(16, int(round(0.001 * sr)))  # 1 ms envelope grid
            _td_n = n_samples // _td_hop
            _td_hit_n = max(1024, int(round(0.260 * sr)))  # 260 ms hit window (15 ms pre + 50 ms atk + 195 ms tail)
            if _td_hit_n % 2 == 1:
                _td_hit_n += 1
            _td_pre_n = int(round(0.015 * sr))
            with torch.no_grad():
                _ym_td = 0.5 * (y2[0, : _td_n * _td_hop] + y2[1, : _td_n * _td_hop]).view(_td_n, _td_hop)
                _rm_td = 0.5 * (ref_td_2[0, : _td_n * _td_hop] + ref_td_2[1, : _td_n * _td_hop]).view(_td_n, _td_hop)
                # REDUCTION_OK: axis=1ms_samples | risk=within_1ms_micro_phase_hidden | preserved=raw_stereo_y2_and_per_hit_peak_waveforms
                _ey_1ms = torch.sqrt(_ym_td.pow(2).mean(dim=1) + 1e-12)
                # REDUCTION_OK: axis=1ms_samples | risk=within_1ms_micro_phase_hidden | preserved=raw_stereo_ref_td_2_and_per_hit_waveforms
                _er_1ms = torch.sqrt(_rm_td.pow(2).mean(dim=1) + 1e-12)
                _p95_td_y = float(torch.quantile(_ey_1ms, 0.95).item())
                _p95_td_r = float(torch.quantile(_er_1ms, 0.95).item())

            if _p95_td_y > 1e-6 and _p95_td_r > 1e-6 and _td_n >= 256:
                with torch.no_grad():
                    def _causal_ema_1d(sig_1d: Any, tau_ms: float, k_len: int) -> Any:
                        _a = math.exp(-1.0 / max(tau_ms, 0.5))
                        _k = torch.pow(torch.tensor(_a, dtype=torch.float32, device=device), torch.arange(k_len, dtype=torch.float32, device=device))
                        _k = _k / torch.clamp(_k.sum(), min=1e-12)
                        _w = torch.flip(_k, dims=[0]).view(1, 1, k_len)
                        return F.conv1d(F.pad(sig_1d.view(1, 1, -1), (k_len - 1, 0)), _w).view(-1)

                    _e_fast = _causal_ema_1d(_ey_1ms, 1.0, 6)
                    _e_med = _causal_ema_1d(_ey_1ms, 28.0, 140)
                    _e_slow = _causal_ema_1d(_ey_1ms, 200.0, 560)
                    _eps_td = max(1e-6, 0.005 * _p95_td_y)
                    _atk_sig = torch.clamp((_e_fast - _e_med) / (_e_fast + _eps_td), 0.0, 1.0)
                    _sus_sig = torch.clamp(1.0 - 2.5 * _atk_sig, 0.0, 1.0) * torch.clamp(
                        (_e_slow - 0.55 * _e_fast) / (_e_slow + _eps_td) * 1.45, 0.0, 1.0
                    )
                    # Symmetric 3-tap zero-lag +-1 ms gain smoother (zero clicks, <1.5 ms span, peaks right on 0.5-2 ms attack!)
                    _w_sm_td = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32, device=device).view(1, 1, 3)

                    # Full-song 10 ms active envelope frames (direct proxy for Gate 5 tail excess + open-hat valley floor)
                    _n10_td = _td_n // 10
                    _ey_1ms_c = _ey_1ms[: _n10_td * 10]
                    _er_1ms_c = _er_1ms[: _n10_td * 10]
                    # REDUCTION_OK: axis=10ms_frame_env | risk=sub_10ms_spike_smoothed | preserved=1ms_env_and_sample_level_hit_peaks
                    _ey_10_0 = torch.sqrt(_ey_1ms_c.pow(2).view(_n10_td, 10).mean(dim=1) + 1e-12)
                    # REDUCTION_OK: axis=10ms_frame_env | risk=sub_10ms_spike_smoothed | preserved=1ms_env_and_sample_level_hit_peaks
                    _er_10 = torch.sqrt(_er_1ms_c.pow(2).view(_n10_td, 10).mean(dim=1) + 1e-12)
                    _pk_r10 = float(_er_10.max().item())
                    _pk_y10 = float(_ey_10_0.max().item())
                    _fl_10 = max(1e-5, max(_pk_r10, _pk_y10) * 1e-3)  # -60 dB rel peak
                    _act_r10 = _er_10 > max(1e-5, _pk_r10 * 0.050)    # Active Ref sustain > -26 dB rel peak (true open-hat valleys, not -38 dB bleed!)
                    _act_u10 = (_er_10 > max(1e-5, _pk_r10 * 0.015)) | (_ey_10_0 > max(1e-5, _pk_y10 * 0.015))
                    # Sustain/tail-dominated 10 ms frames (where VST is decaying, not attacking)
                    # REDUCTION_OK: axis=10ms_frame_gate | risk=transition_edge_smoothed | preserved=1ms_sus_sig_for_shaping
                    _sus_10 = _sus_sig[: _n10_td * 10].view(_n10_td, 10).mean(dim=1)
                    _tail_m10 = (_sus_10 > 0.30) & (_ey_10_0 > max(1e-5, _pk_y10 * 0.010))
                    # REDUCTION_OK: axis=active_song_rms_anchor | risk=per_hit_shape_averaged | preserved=per_hit_peak_crest_and_tail_losses_below
                    _r_rms_all_td = torch.sqrt(_er_10[_act_u10].pow(2).mean() + 1e-12) if int(_act_u10.sum().item()) >= 5 else torch.tensor(1e-4, device=device)

                    # Hit-centered 260 ms windows across the full song for exact sample-level peak, crest, body RMS & tail ratio
                    _blk5_td = max(64, int(round(0.005 * sr)))
                    _n5_td = n_samples // _blk5_td
                    _rm5_td = 0.5 * (ref_td_2[0, : _n5_td * _blk5_td] + ref_td_2[1, : _n5_td * _blk5_td]).view(_n5_td, _blk5_td)
                    _ym5_td = 0.5 * (y2[0, : _n5_td * _blk5_td] + y2[1, : _n5_td * _blk5_td]).view(_n5_td, _blk5_td)
                    # REDUCTION_OK: axis=5ms_onset_block | risk=within_5ms_phase_ignored | preserved=full_rate_hit_waveforms
                    _r5_td = torch.sqrt(_rm5_td.pow(2).mean(dim=1) + 1e-12)
                    # REDUCTION_OK: axis=5ms_onset_block | risk=within_5ms_phase_ignored | preserved=full_rate_hit_waveforms
                    _y5_td = torch.sqrt(_ym5_td.pow(2).mean(dim=1) + 1e-12)
                    _p95_r5_td = float(torch.quantile(_r5_td, 0.95).item())
                    _p95_y5_td = float(torch.quantile(_y5_td, 0.95).item())
                    _r5_loc_td = F.max_pool1d(_r5_td.view(1, 1, -1), kernel_size=15, stride=1, padding=7).view(-1)
                    _is_pk_td = (
                        (_r5_td >= _r5_loc_td * 0.999)
                        & (_r5_td > max(1e-4, 0.20 * _p95_r5_td))
                        & (_y5_td > max(1e-4, 0.15 * _p95_y5_td))
                    )
                    _pk_blks_td = torch.nonzero(_is_pk_td, as_tuple=False).view(-1).cpu().numpy().tolist()
                    _td_starts: list[int] = []
                    _td_min_gap = int(round(0.110 * sr))
                    for _pb in _pk_blks_td:
                        _s0 = max(0, _pb * _blk5_td - _td_pre_n)
                        if _s0 + _td_hit_n <= n_samples and (not _td_starts or (_s0 - _td_starts[-1]) >= _td_min_gap):
                            _td_starts.append(_s0)
                    if len(_td_starts) > 160:
                        _td_idxs = np.linspace(0, len(_td_starts) - 1, 160).astype(np.int64)
                        _td_starts = [_td_starts[int(_i)] for _i in _td_idxs]

                if len(_td_starts) >= 3 and int(_act_u10.sum().item()) >= 12:
                    with torch.no_grad():
                        _td_ym_h = torch.stack([0.5 * (y2[0, _s0 : _s0 + _td_hit_n] + y2[1, _s0 : _s0 + _td_hit_n]) for _s0 in _td_starts], dim=0)
                        _td_rm_h = torch.stack([0.5 * (ref_td_2[0, _s0 : _s0 + _td_hit_n] + ref_td_2[1, _s0 : _s0 + _td_hit_n]) for _s0 in _td_starts], dim=0)
                        _td_ms_len = max(16, int(round(_td_hit_n / float(_td_hop))))
                        _td_s_ms = [min(max(0, int(_s0 // _td_hop)), max(0, _td_n - _td_ms_len)) for _s0 in _td_starts]
                        _td_idx_ms = torch.tensor(_td_s_ms, dtype=torch.long, device=device).unsqueeze(1) + torch.arange(_td_ms_len, dtype=torch.long, device=device).unsqueeze(0)
                        _td_idx_ms = torch.clamp(_td_idx_ms, 0, _td_n - 1)  # (Bh, td_ms_len)

                        _body_n_td = min(_td_hit_n, int(round(0.140 * sr)))
                        _pk_r_td = _td_rm_h[:, :_body_n_td].abs().max(dim=1).values + 1e-7
                        # REDUCTION_OK: axis=hit_140ms_body | risk=within_hit_contour_summarized | preserved=per_hit_vector_and_tail_10ms_frames
                        _rms_r_td = torch.sqrt(_td_rm_h[:, :_body_n_td].pow(2).mean(dim=1) + 1e-12)
                        _cr_r_td = 20.0 * torch.log10(_pk_r_td / _rms_r_td)

                        _pk_y0_td = _td_ym_h[:, :_body_n_td].abs().max(dim=1).values + 1e-7
                        # REDUCTION_OK: axis=hit_140ms_body | risk=within_hit_contour_summarized | preserved=per_hit_vector_and_tail_10ms_frames
                        _rms_y0_td = torch.sqrt(_td_ym_h[:, :_body_n_td].pow(2).mean(dim=1) + 1e-12)
                        _dpk0_td = 20.0 * torch.log10(_pk_y0_td / _pk_r_td)
                        _dcr0_td = 20.0 * torch.log10(_pk_y0_td / _rms_y0_td) - _cr_r_td
                        # REDUCTION_OK: axis=hits_median_diagnostic | risk=rare_outlier_hit_masked | preserved=full_per_hit_dpk0_vector_in_loss
                        _med_dpk0_td = float(torch.median(_dpk0_td).item())
                        # REDUCTION_OK: axis=hits_median_diagnostic | risk=rare_outlier_hit_masked | preserved=full_per_hit_dcr0_vector_in_loss
                        _med_dcr0_td = float(torch.median(_dcr0_td).item())

                        _d10_0 = 20.0 * torch.log10((_ey_10_0 + _fl_10) / (_er_10 + _fl_10))
                        # REDUCTION_OK: axis=tail_10ms_frames | risk=single_tail_burst_diluted | preserved=per_frame_d10_vector_in_opt_loss
                        _tail_exc0_pct = float(((_d10_0[_tail_m10] > 4.0).float().mean().item() * 100.0)) if int(_tail_m10.sum().item()) >= 5 else 0.0
                        # REDUCTION_OK: axis=active_ref_10ms_frames | risk=localized_dropout_averaged | preserved=per_frame_valley_guard_in_loss
                        _val_drp0_td = float((_d10_0[_act_r10] < -6.0).float().mean().item()) if int(_act_r10.sum().item()) >= 5 else 0.0
                        # REDUCTION_OK: axis=active_10ms_frames | risk=envelope_outliers_averaged | preserved=per_hit_and_tail_metrics_tracked_separately
                        _env_l1_0 = float(_d10_0[_act_u10].abs().mean().item())

                    # Only engage Stage A2 on genuine dull-attack deficits (<-1.8 dB) or genuine excess VST decay tails (>18%).
                    # Positive peak overshoots are handled by Stage B Soft-Clipper; clean body drums (01_kick / 03_toms) stay untouched!
                    if _med_dpk0_td < -1.80 or _med_dcr0_td < -1.80 or _tail_exc0_pct > 18.0:
                        # Initialize near neutral 0.0 dB: atk in [-1.5, +8.0] dB, sus strictly subtractive [-22.0, 0.0] dB!
                        _raw_td_atk = torch.tensor(-1.674, dtype=torch.float32, device=device, requires_grad=True)
                        _raw_td_sus = torch.tensor(-3.50, dtype=torch.float32, device=device, requires_grad=True)
                        _raw_td_mk = torch.tensor(0.0, dtype=torch.float32, device=device, requires_grad=True)
                        _td_params = [_raw_td_atk, _raw_td_sus, _raw_td_mk]
                        _td_opt = torch.optim.Adam(_td_params, lr=0.22)

                        def _td_gain_1ms(atk_v: Any, sus_v: Any, mk_v: Any) -> Any:
                            _g_db = atk_v * _atk_sig + sus_v * _sus_sig + mk_v
                            _g_sm = F.conv1d(F.pad(_g_db.view(1, 1, -1), (1, 1), mode="replicate"), _w_sm_td).view(-1)
                            return torch.pow(10.0, torch.clamp(_g_sm, -26.0, 12.0) * 0.05)

                        _td_best_loss = 1e9
                        _td_best_vals = (0.0, 0.0, 0.0)
                        for _td_st in range(52):
                            _td_opt.zero_grad(set_to_none=True)
                            _atk_db = -1.5 + 9.5 * torch.sigmoid(_raw_td_atk)    # [-1.5, +8.0] dB (never crushes clean hits!)
                            _sus_db = -22.0 * torch.sigmoid(_raw_td_sus)         # [-22.0, 0.0] dB (strictly subtractive — ZERO tail inflation!)
                            _mk_db = 3.0 * torch.tanh(_raw_td_mk)                # [-3.0, +3.0] dB
                            _g1 = _td_gain_1ms(_atk_db, _sus_db, _mk_db)

                            # Full-song 10 ms shaped envelope + exact active-song RMS parity anchor
                            _ey_1ms_s = _ey_1ms_c * _g1[: _n10_td * 10]
                            # REDUCTION_OK: axis=10ms_frame_env | risk=sub_10ms_spike_smoothed | preserved=sample_level_hit_peak_loss_below
                            _ey_10_s = torch.sqrt(_ey_1ms_s.pow(2).view(_n10_td, 10).mean(dim=1) + 1e-12)
                            _d10_s = 20.0 * torch.log10((_ey_10_s + _fl_10) / (_er_10 + _fl_10))
                            # REDUCTION_OK: axis=active_song_rms_parity | risk=per_hit_shape_averaged | preserved=per_hit_peak_crest_tail_terms_separate
                            _y_rms_all_s = torch.sqrt(_ey_10_s[_act_u10].pow(2).mean() + 1e-12)
                            _drms_all_s = 20.0 * torch.log10((_y_rms_all_s + 1e-7) / (_r_rms_all_td + 1e-7))

                            # Sample-level hit peaks, crest & 140 ms body RMS (exact Gate 4/8/9 physics!)
                            _g_h_ms = _g1[_td_idx_ms]  # (Bh, td_ms_len)
                            _g_h_samp = F.interpolate(_g_h_ms.unsqueeze(1), size=_td_hit_n, mode="linear", align_corners=True).squeeze(1)
                            _yh_s = _td_ym_h * _g_h_samp
                            _pk_ys = _yh_s[:, :_body_n_td].abs().max(dim=1).values + 1e-7
                            # REDUCTION_OK: axis=hit_140ms_body | risk=within_hit_contour_summarized | preserved=per_hit_vector_and_10ms_tail_loss
                            _rms_ys = torch.sqrt(_yh_s[:, :_body_n_td].pow(2).mean(dim=1) + 1e-12)
                            _dpk_s = 20.0 * torch.log10(_pk_ys / _pk_r_td)
                            _drms_s = 20.0 * torch.log10(_rms_ys / _rms_r_td)
                            _dcr_s = 20.0 * torch.log10(_pk_ys / _rms_ys) - _cr_r_td

                            # REDUCTION_OK: axis=tail_10ms_frames | risk=single_tail_burst_diluted | preserved=quadratic_relu_overweights_worst_tails
                            _l_tail = (F.relu(_d10_s[_tail_m10] - 2.0) ** 2).mean() if int(_tail_m10.sum().item()) >= 5 else torch.tensor(0.0, device=device)
                            # REDUCTION_OK: axis=active_10ms_frames | risk=envelope_outliers_averaged | preserved=tail_and_valley_losses_separate
                            _l_env = _d10_s[_act_u10].abs().mean()
                            # REDUCTION_OK: axis=active_ref_10ms_frames | risk=localized_dropout_averaged | preserved=quadratic_relu_guards_open_hat_valleys
                            _l_val = (F.relu(-3.0 - _d10_s[_act_r10]) ** 2).mean() if int(_act_r10.sum().item()) >= 5 else torch.tensor(0.0, device=device)
                            # REDUCTION_OK: axis=hits_batch | risk=outlier_hit_diluted | preserved=per_hit_peak_crest_body_terms_tracked_separately
                            _l_hits = 1.25 * _dpk_s.abs().mean() + 0.90 * (F.relu(_dpk_s - 2.2) ** 2).mean() + 1.15 * _dcr_s.abs().mean() + 1.20 * _drms_s.abs().mean()
                            _td_loss = (
                                1.85 * _l_tail
                                + 0.85 * _l_env
                                + 1.50 * _l_val
                                + 3.20 * (_drms_all_s ** 2)
                                + _l_hits
                                + 0.008 * (_atk_db ** 2 + 0.20 * (_sus_db ** 2) + _mk_db ** 2)
                            )
                            if not torch.isfinite(_td_loss):
                                break
                            _lv_td = float(_td_loss.item())
                            if _lv_td < _td_best_loss:
                                _td_best_loss = _lv_td
                                _td_best_vals = (float(_atk_db.item()), float(_sus_db.item()), float(_mk_db.item()))
                            _td_loss.backward()
                            torch.nn.utils.clip_grad_norm_(_td_params, 4.0)
                            _td_opt.step()

                        with torch.no_grad():
                            _atk_f, _sus_f, _mk_f = _td_best_vals
                            _g1_f = _td_gain_1ms(
                                torch.tensor(_atk_f, device=device),
                                torch.tensor(_sus_f, device=device),
                                torch.tensor(_mk_f, device=device),
                            )
                            _ey_10_f = torch.sqrt(
                                # REDUCTION_OK: axis=10ms_frame_env | risk=sub_10ms_spike_smoothed | preserved=sample_level_hit_peak_check_below
                                (_ey_1ms_c * _g1_f[: _n10_td * 10]).pow(2).view(_n10_td, 10).mean(dim=1) + 1e-12
                            )
                            # Exact post-TD active-song RMS parity trim (prevents +2.7 dB RMS_bias drift like nfr_04_hh!)
                            # REDUCTION_OK: axis=active_song_rms_parity | risk=per_hit_shape_averaged | preserved=gain_is_scalar_so_crest_and_tail_ratio_unchanged
                            _y_rms_all_f = float(torch.sqrt(_ey_10_f[_act_u10].pow(2).mean() + 1e-12).item())
                            _post_td_rms_d = 20.0 * math.log10(max(_y_rms_all_f, 1e-7) / max(float(_r_rms_all_td.item()), 1e-7))
                            if abs(_post_td_rms_d) > 0.35:
                                _td_trim = float(np.clip(-_post_td_rms_d, -3.5, 2.0))
                                _mk_f += _td_trim
                                _g1_f = _g1_f * float(10.0 ** (_td_trim * 0.05))
                                _ey_10_f = _ey_10_f * float(10.0 ** (_td_trim * 0.05))
                            _d10_f = 20.0 * torch.log10((_ey_10_f + _fl_10) / (_er_10 + _fl_10))
                            # REDUCTION_OK: axis=tail_10ms_frames | risk=single_tail_burst_diluted | preserved=before_vs_after_paired_tail_comparison
                            _tail_exc1_pct = float(((_d10_f[_tail_m10] > 4.0).float().mean().item() * 100.0)) if int(_tail_m10.sum().item()) >= 5 else 0.0
                            # REDUCTION_OK: axis=active_ref_10ms_frames | risk=localized_dropout_averaged | preserved=hard_valley_drop_guard_against_open_hat_choke
                            _val_drp1_td = float((_d10_f[_act_r10] < -6.0).float().mean().item()) if int(_act_r10.sum().item()) >= 5 else 0.0
                            # REDUCTION_OK: axis=active_10ms_frames | risk=envelope_outliers_averaged | preserved=paired_before_after_acceptance_check
                            _env_l1_1 = float(_d10_f[_act_u10].abs().mean().item())

                            _g_h_samp_f = F.interpolate(_g1_f[_td_idx_ms].unsqueeze(1), size=_td_hit_n, mode="linear", align_corners=True).squeeze(1)
                            _yh_f = _td_ym_h * _g_h_samp_f
                            _pk_yf_td = _yh_f[:, :_body_n_td].abs().max(dim=1).values + 1e-7
                            # REDUCTION_OK: axis=hit_140ms_body | risk=within_hit_contour_summarized | preserved=per_hit_peak_and_crest_vectors
                            _rms_yf_td = torch.sqrt(_yh_f[:, :_body_n_td].pow(2).mean(dim=1) + 1e-12)
                            # REDUCTION_OK: axis=hits_median_diagnostic | risk=rare_outlier_hit_masked | preserved=tail_and_valley_gates_checked_jointly
                            _med_dpk1_td = float(torch.median(20.0 * torch.log10(_pk_yf_td / _pk_r_td)).item())
                            # REDUCTION_OK: axis=hits_median_diagnostic | risk=rare_outlier_hit_masked | preserved=tail_and_valley_gates_checked_jointly
                            _med_dcr1_td = float(torch.median(20.0 * torch.log10(_pk_yf_td / _rms_yf_td) - _cr_r_td).item())

                            _td_sc0 = abs(_med_dpk0_td) + abs(_med_dcr0_td) + 0.14 * _tail_exc0_pct + 0.70 * _env_l1_0
                            _td_sc1 = abs(_med_dpk1_td) + abs(_med_dcr1_td) + 0.14 * _tail_exc1_pct + 0.70 * _env_l1_1
                            # Strictly require measurable net improvement, ZERO tail inflation, & bounded active-Ref sustain-valley integrity!
                            _val_tol_td = 0.060 if (_td_sc0 - _td_sc1) >= 4.0 else 0.030
                            if (
                                (_td_sc1 < _td_sc0 - 0.35)
                                and (_tail_exc1_pct <= _tail_exc0_pct + 1.0)
                                and (_val_drp1_td <= _val_drp0_td + _val_tol_td)
                            ):
                                _g_full_td = F.interpolate(_g1_f.view(1, 1, -1), size=n_samples, mode="linear", align_corners=True).view(1, -1)
                                y2 = y2 * _g_full_td
                                td_report = {
                                    "enabled": True,
                                    "attack_db": round(_atk_f, 2),
                                    "sustain_db": round(_sus_f, 2),
                                    "makeup_db": round(_mk_f, 2),
                                    "hit_pk_before_db": round(_med_dpk0_td, 2),
                                    "hit_pk_after_db": round(_med_dpk1_td, 2),
                                    "hit_crest_before_db": round(_med_dcr0_td, 2),
                                    "hit_crest_after_db": round(_med_dcr1_td, 2),
                                    "tail_exc_before_pct": round(_tail_exc0_pct, 1),
                                    "tail_exc_after_pct": round(_tail_exc1_pct, 1),
                                    "valley_drop_before": round(_val_drp0_td, 4),
                                    "valley_drop_after": round(_val_drp1_td, 4),
                                }
                            else:
                                td_report = {
                                    "enabled": False,
                                    "skip_reason": f"sc={_td_sc0:.2f}->{_td_sc1:.2f},val={_val_drp0_td:.3f}->{_val_drp1_td:.3f},atk={_atk_f:+.1f},sus={_sus_f:+.1f}",
                                    "hit_pk_before_db": round(_med_dpk0_td, 2),
                                    "hit_crest_before_db": round(_med_dcr0_td, 2),
                                    "tail_exc_before_pct": round(_tail_exc0_pct, 1),
                                }

        # Stage B (Drums only): Differentiable Smooth C2 Anti-Click 2x-Oversampled Drum Soft-Clipper!
        # Detects actual hit-centered drum transients across the full song and solves `ceiling_db` & `knee_db`
        # to eliminate +4.5 dB drum transient peak overshoot (02_snare / 03_hh) with ZERO step-clicks!
        if is_drum and ref_td_2 is not None and n_samples >= _N_FFT * 2:
            hit_n = max(1024, int(round(0.150 * sr)))
            if hit_n % 2 == 1:
                hit_n += 1
            pre_n = int(round(0.020 * sr))
            with torch.no_grad():
                # Fast 5 ms peak-onset detector on reference mono drum bus -> hit-centered 150 ms windows!
                blk5 = max(64, int(round(0.005 * sr)))
                n5 = n_samples // blk5
                rm_full = 0.5 * (ref_td_2[0, : n5 * blk5] + ref_td_2[1, : n5 * blk5]).view(n5, blk5)
                ym_full = 0.5 * (y2[0, : n5 * blk5] + y2[1, : n5 * blk5]).view(n5, blk5)
                r5_rms = torch.sqrt(rm_full.pow(2).mean(dim=1) + 1e-12)
                y5_rms = torch.sqrt(ym_full.pow(2).mean(dim=1) + 1e-12)
                p95_r5 = float(torch.quantile(r5_rms, 0.95).item())
                p95_y5 = float(torch.quantile(y5_rms, 0.95).item())
                r5_loc = F.max_pool1d(r5_rms.view(1, 1, -1), kernel_size=15, stride=1, padding=7).view(-1)
                is_pk5 = (
                    (r5_rms >= r5_loc * 0.999)
                    & (r5_rms > max(1e-4, 0.25 * p95_r5))
                    & (y5_rms > max(1e-4, 0.20 * p95_y5))
                )
                pk_blks = torch.nonzero(is_pk5, as_tuple=False).view(-1).cpu().numpy().tolist()
                # Filter minimum 90 ms spacing & valid bounds
                hit_starts: list[int] = []
                min_gap_s = int(round(0.090 * sr))
                for pb in pk_blks:
                    s0 = max(0, pb * blk5 - pre_n)
                    if s0 + hit_n <= n_samples and (not hit_starts or (s0 - hit_starts[-1]) >= min_gap_s):
                        hit_starts.append(s0)

                # Stratify up to 140 real drum hits spanning the entire song
                if len(hit_starts) > 140:
                    idxs = np.linspace(0, len(hit_starts) - 1, 140).astype(np.int64)
                    hit_starts = [hit_starts[int(i)] for i in idxs]

            if len(hit_starts) >= 3:
                with torch.no_grad():
                    y_hits = torch.stack([y2[:, s0 : s0 + hit_n] for s0 in hit_starts], dim=0).contiguous()  # (Bh, 2, hit_n)
                    r_hits = torch.stack([ref_td_2[:, s0 : s0 + hit_n] for s0 in hit_starts], dim=0).contiguous()
                    ym0 = 0.5 * (y_hits[:, 0] + y_hits[:, 1])
                    rm0 = 0.5 * (r_hits[:, 0] + r_hits[:, 1])
                    pk_y0 = ym0.abs().max(dim=1).values + 1e-7
                    pk_r0 = rm0.abs().max(dim=1).values + 1e-7
                    rms_y0 = torch.sqrt(ym0.pow(2).mean(dim=1) + 1e-12)
                    rms_r0 = torch.sqrt(rm0.pow(2).mean(dim=1) + 1e-12)
                    dpk0 = 20.0 * torch.log10(pk_y0 / pk_r0)
                    dcr0 = 20.0 * torch.log10(pk_y0 / rms_y0) - 20.0 * torch.log10(pk_r0 / rms_r0)
                    med_dpk0 = float(torch.median(dpk0).item())
                    p90_dpk0 = float(torch.quantile(dpk0, 0.90).item())
                    med_dcr0 = float(torch.median(dcr0).item())

                    # Global active P99.5 / RMS and P98 / RMS targets on reference hits
                    r_flat_abs = rm0.abs().reshape(-1)
                    q_st_r = max(1, r_flat_abs.numel() // 400_000)
                    r_flat_s = r_flat_abs[::q_st_r]
                    r_act_rms_all = torch.sqrt(rm0.pow(2).mean() + 1e-12)
                    c995_ref = float(20.0 * torch.log10((torch.quantile(r_flat_s, 0.995) + 1e-7) / (r_act_rms_all + 1e-7)).item())
                    c98_ref = float(20.0 * torch.log10((torch.quantile(r_flat_s, 0.980) + 1e-7) / (r_act_rms_all + 1e-7)).item())

                    # Anchor ceiling_db in [-18.0, 0.0] dB to P95 of hit peaks (NOT single-sample song max!)
                    # AND initialize directly near median(pk_r0) so gradients are immediately alive on Step 0!
                    peak_scale_y = float(torch.quantile(pk_y0, 0.95).item())
                    med_pk_r = float(torch.median(pk_r0).item())
                    y_act_rms_all = float(torch.sqrt(ym0.pow(2).mean() + 1e-12).item())

                if peak_scale_y > 1e-5 and (
                    med_dpk0 > 1.40 or (p90_dpk0 > 3.20 and med_dpk0 > -0.20)
                ):
                    aa_lpf_hz = float(np.clip(max(ref_e95 * 1.45, 2400.0), 2400.0, 14800.0))
                    # Start ceiling directly at 1.15 * median reference hit peak -> top 50% of rendered hits enter knee immediately!
                    init_ceil_db = float(np.clip(20.0 * math.log10(max(med_pk_r * 1.15, 1e-6) / max(peak_scale_y, 1e-6)), -15.5, -1.5))
                    init_c_p = float(np.clip((init_ceil_db + 18.0) / 18.0, 0.05, 0.95))
                    raw_ceil = torch.tensor(math.log(init_c_p / (1.0 - init_c_p)), dtype=torch.float32, device=device, requires_grad=True)
                    raw_knee = torch.tensor(0.0, dtype=torch.float32, device=device, requires_grad=True)  # ~3.75 dB
                    raw_mk = torch.tensor(-0.5, dtype=torch.float32, device=device, requires_grad=True)
                    sc_params = [raw_ceil, raw_knee, raw_mk]
                    sc_opt = torch.optim.Adam(sc_params, lr=0.25)
                    k995 = max(4, int(round(0.005 * r_flat_s.numel())))
                    k980 = max(8, int(round(0.020 * r_flat_s.numel())))
                    # Precompute 8-band 1/3-oct low-mid reference hit spectrum (55..320 Hz) so soft-clipping
                    # a sub-kick never injects uncompensated 2nd/3rd harmonic distortion (e.g. 82 Hz E2 / 123 Hz B2)!
                    _sc_f = np.fft.rfftfreq(hit_n, d=1.0 / float(sr)).astype(np.float32)
                    _sc_fc = np.array([63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0], dtype=np.float32)
                    _sc_M_np = np.zeros((len(_sc_fc), len(_sc_f)), dtype=np.float32)
                    for _si, _sfc in enumerate(_sc_fc):
                        _sm = (_sc_f >= _sfc / (2.0 ** (1.0 / 6.0))) & (_sc_f < _sfc * (2.0 ** (1.0 / 6.0)))
                        if not np.any(_sm):
                            _sm[int(np.argmin(np.abs(_sc_f - _sfc)))] = True
                        _sc_M_np[_si, _sm] = 1.0
                    _sc_M_t = torch.from_numpy(_sc_M_np).to(device)
                    _sc_win_t = torch.hann_window(hit_n, device=device, dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        _Zr_sc = torch.fft.rfft(rm0 * _sc_win_t, dim=1)
                        _Pr_sc = (_Zr_sc.real ** 2 + _Zr_sc.imag ** 2).mean(dim=0)
                        _Er_sc = _sc_M_t @ _Pr_sc
                        _sc_fl = max(float(_Er_sc.max().item()) * 1e-4, 1e-14)
                        _Lr_sc_db = 10.0 * torch.log10(_Er_sc + _sc_fl)

                    for _sc_st in range(36):
                        sc_opt.zero_grad(set_to_none=True)
                        ceil_db = -18.0 + 18.0 * torch.sigmoid(raw_ceil)  # strictly in [-18, 0] dB
                        knee_db = 1.5 + 4.5 * torch.sigmoid(raw_knee)     # strictly in [1.5, 6.0] dB
                        mk_db = 7.5 * torch.sigmoid(raw_mk)               # full [0, +7.5] dB RMS makeup (matches -18 dB ceiling!)
                        ceil_lin = peak_scale_y * torch.pow(10.0, ceil_db * 0.05)
                        mk_lin = torch.pow(10.0, mk_db * 0.05)

                        yc = _soft_clip_c2_2x_gpu(torch, y_hits, ceil_lin, knee_db, mk_lin, sr, antialias_lpf_hz=aa_lpf_hz)
                        ycm = 0.5 * (yc[:, 0] + yc[:, 1])
                        pk_yc = ycm.abs().max(dim=1).values + 1e-7
                        rms_yc = torch.sqrt(ycm.pow(2).mean(dim=1) + 1e-12)

                        dpk = 20.0 * torch.log10(pk_yc / pk_r0)
                        drms = 20.0 * torch.log10(rms_yc / rms_r0)
                        dcr = 20.0 * torch.log10(pk_yc / rms_yc) - 20.0 * torch.log10(pk_r0 / rms_r0)

                        # Differentiable global active P99.5/RMS, P98/RMS, global active RMS, & 63-315 Hz harmonic guard
                        yc_abs_s = ycm.abs().reshape(-1)[::q_st_r]
                        yc_rms_all = torch.sqrt(ycm.pow(2).mean() + 1e-12)
                        drms_all = 20.0 * torch.log10((yc_rms_all + 1e-7) / (r_act_rms_all + 1e-7))
                        p995_y = torch.topk(yc_abs_s, k=k995, largest=True).values.min()
                        p980_y = torch.topk(yc_abs_s, k=k980, largest=True).values.min()
                        c995_y = 20.0 * torch.log10((p995_y + 1e-7) / (yc_rms_all + 1e-7))
                        c980_y = 20.0 * torch.log10((p980_y + 1e-7) / (yc_rms_all + 1e-7))
                        _Zy_sc = torch.fft.rfft(ycm * _sc_win_t, dim=1)
                        _Py_sc = (_Zy_sc.real ** 2 + _Zy_sc.imag ** 2).mean(dim=0)
                        _Ly_sc_db = 10.0 * torch.log10((_sc_M_t @ _Py_sc) + _sc_fl)
                        _sc_harm_exc = (F.relu((_Ly_sc_db - _Lr_sc_db).abs() - 1.5) ** 2).mean()

                        # Asymmetric P90 peak shave + HARD guard against under-shooting median hit peak / active RMS!
                        k_p90 = max(2, int(round(0.15 * dpk.numel())))
                        top_dpk = torch.topk(dpk, k=k_p90, largest=True).values
                        sc_loss = (
                            1.55 * dpk.abs().mean()
                            + 1.10 * (F.relu(dpk - 0.6) ** 2).mean()
                            + 0.70 * (F.relu(top_dpk - 1.2) ** 2).mean()
                            + 6.00 * (F.relu(-0.35 - torch.median(dpk)) ** 2)
                            + 3.00 * (F.relu(-0.25 - drms.mean()) ** 2)
                            + 2.80 * (drms_all * drms_all)
                            + 1.40 * _sc_harm_exc
                            + 1.15 * dcr.abs().mean()
                            + 1.05 * drms.abs().mean()
                            + 0.45 * (c995_y - c995_ref).abs()
                            + 0.45 * (c980_y - c98_ref).abs()
                            + 0.01 * ((ceil_db / 18.0) ** 2)
                        )
                        if not torch.isfinite(sc_loss):
                            break
                        sc_loss.backward()
                        torch.nn.utils.clip_grad_norm_(sc_params, 4.0)
                        sc_opt.step()

                    with torch.no_grad():
                        ceil_db_f = float((-18.0 + 18.0 * torch.sigmoid(raw_ceil)).item())
                        knee_db_f = float((1.5 + 4.5 * torch.sigmoid(raw_knee)).item())
                        mk_db_f = float((7.5 * torch.sigmoid(raw_mk)).item())
                        ceil_lin_f = peak_scale_y * (10.0 ** (ceil_db_f * 0.05))
                        mk_lin_f = 10.0 ** (mk_db_f * 0.05)

                        yc_f = _soft_clip_c2_2x_gpu(
                            torch,
                            y_hits,
                            torch.tensor(ceil_lin_f, device=device),
                            torch.tensor(knee_db_f, device=device),
                            torch.tensor(mk_lin_f, device=device),
                            sr,
                            antialias_lpf_hz=aa_lpf_hz,
                        )
                        ycm_f = 0.5 * (yc_f[:, 0] + yc_f[:, 1])
                        pk_yf = ycm_f.abs().max(dim=1).values + 1e-7
                        rms_yf = torch.sqrt(ycm_f.pow(2).mean(dim=1) + 1e-12)
                        dpk_f = 20.0 * torch.log10(pk_yf / pk_r0)
                        dcr_f = 20.0 * torch.log10(pk_yf / rms_yf) - 20.0 * torch.log10(pk_r0 / rms_r0)
                        med_dpk1 = float(torch.median(dpk_f).item())
                        p90_dpk1 = float(torch.quantile(dpk_f, 0.90).item())
                        med_dcr1 = float(torch.median(dcr_f).item())

                        score_before = abs(med_dpk0) + 0.5 * max(0.0, p90_dpk0) + abs(med_dcr0)
                        score_after = abs(med_dpk1) + 0.5 * max(0.0, p90_dpk1) + abs(med_dcr1)
                        if (score_after < score_before - 0.15) and (med_dpk1 >= -0.95 or med_dpk0 >= 1.50):
                            y2 = _apply_soft_clip_full_length_no_grad(
                                torch, y2, ceil_lin_f, knee_db_f, mk_lin_f, sr, antialias_lpf_hz=aa_lpf_hz
                            )
                            # Exact post-clip active hit RMS parity check (prevents > +-1.5 dB Cat-9 drift!)
                            _yc_post_rms = float(torch.sqrt(ycm_f.pow(2).mean() + 1e-12).item())
                            _post_rms_d = 20.0 * math.log10(max(_yc_post_rms, 1e-7) / max(float(r_act_rms_all.item()), 1e-7))
                            if abs(_post_rms_d) > 0.45:
                                _res_trim = float(np.clip(-_post_rms_d, -2.0, 2.0))
                                y2 = y2 * float(10.0 ** (_res_trim * 0.05))
                                mk_db_f += _res_trim
                            # Static minimum-phase post-clip 40-315 Hz 1/3-octave tonal restoration
                            # (<= +-3.5 dB, 100% static studio EQ): prevents nonlinear drum soft-clipping
                            # from injecting uncompensated 3rd-harmonic low-mid mud (e.g. 200 Hz) or
                            # hollowing out body punch (e.g. 125 Hz) after the channel-strip EQ!
                            try:
                                from scipy.signal import oaconvolve as _sc_oac, welch as _sc_welch
                                _y2_np = y2.detach().cpu().numpy().astype(np.float64)
                                _r2_np = ref_td_2.detach().cpu().numpy().astype(np.float64)
                                _ym_w = 0.5 * (_y2_np[0] + _y2_np[1])
                                _rm_w = 0.5 * (_r2_np[0] + _r2_np[1])
                                _nper_sc = min(16384, max(2048, len(_ym_w)))
                                _fw_sc, _py_sc = _sc_welch(_ym_w, fs=sr, nperseg=_nper_sc)
                                _, _pr_sc = _sc_welch(_rm_w, fs=sr, nperseg=_nper_sc)
                                _fc_sc = np.array([31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 500.0, 1000.0, 4000.0, 12500.0], dtype=np.float64)
                                _g_sc = np.zeros_like(_fc_sc)
                                _df_sc = float(_fw_sc[1] - _fw_sc[0]) if len(_fw_sc) > 1 else 1.0
                                for _bi, _f0 in enumerate(_fc_sc):
                                    if 40.0 <= _f0 <= 315.0:
                                        _lo_b = _f0 / (2.0 ** (1.0 / 6.0))
                                        _hi_b = _f0 * (2.0 ** (1.0 / 6.0))
                                        _mb = (_fw_sc >= _lo_b) & (_fw_sc <= _hi_b)
                                        if np.any(_mb):
                                            _er = float(np.sum(_pr_sc[_mb]) * _df_sc)
                                            _ey = float(np.sum(_py_sc[_mb]) * _df_sc)
                                            if _er > 1e-12 or _ey > 1e-12:
                                                _db_d = 10.0 * math.log10((_er + 1e-18) / (_ey + 1e-18))
                                                if abs(_db_d) > 0.8:
                                                    _g_sc[_bi] = float(np.clip(_db_d * 0.85, -3.5, 3.5))
                                if float(np.max(np.abs(_g_sc))) >= 0.4:
                                    _nfft_f = 8192
                                    _ntaps_f = 2049
                                    _ff_g = np.fft.rfftfreq(_nfft_f, 1.0 / float(sr))
                                    _eq_g = np.interp(np.log2(np.maximum(_ff_g, 1.0)), np.log2(_fc_sc), _g_sc, left=0.0, right=0.0)
                                    _eq_g[0] = 0.0
                                    _lm_g = np.log(np.maximum(10.0 ** (_eq_g / 20.0), 1e-6))
                                    _cep_g = np.fft.irfft(_lm_g, n=_nfft_f)
                                    _wc_g = np.zeros(_nfft_f, dtype=np.float64)
                                    _wc_g[0] = 1.0
                                    _wc_g[1 : _nfft_f // 2] = 2.0
                                    _wc_g[_nfft_f // 2] = 1.0
                                    _h_g = np.fft.irfft(np.exp(np.fft.rfft(_cep_g * _wc_g)), n=_nfft_f)[:_ntaps_f]
                                    _tl_g = _ntaps_f // 4
                                    _tp_g = np.ones(_ntaps_f, dtype=np.float64)
                                    _tp_g[-_tl_g:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, _tl_g)))
                                    _fir_g = _h_g * _tp_g
                                    _ns_g = _y2_np.shape[1]
                                    _y2_eq = np.stack([
                                        _sc_oac(_y2_np[0], _fir_g, mode="full")[:_ns_g],
                                        _sc_oac(_y2_np[1], _fir_g, mode="full")[:_ns_g],
                                    ], axis=0).astype(np.float32)
                                    y2 = torch.from_numpy(_y2_eq).to(device=y2.device, dtype=y2.dtype)
                            except Exception:
                                pass
                            ceil_rel_rms_db = float(20.0 * math.log10(max(ceil_lin_f, 1e-7) / max(y_act_rms_all, 1e-7)))
                            soft_clip_report = {
                                "enabled": True,
                                "ceiling_rel_peak_db": round(ceil_db_f, 2),
                                "ceiling_rel_rms_db": round(ceil_rel_rms_db, 2),
                                "knee_db": round(knee_db_f, 2),
                                "makeup_db": round(mk_db_f, 2),
                                "antialias_lpf_hz": round(aa_lpf_hz, 1),
                                "hit_pk_before_db": round(med_dpk0, 2),
                                "hit_pk_after_db": round(med_dpk1, 2),
                                "hit_p90_before_db": round(p90_dpk0, 2),
                                "hit_p90_after_db": round(p90_dpk1, 2),
                                "hit_crest_before_db": round(med_dcr0, 2),
                                "hit_crest_after_db": round(med_dcr1, 2),
                            }
                    del y_hits, r_hits

            if ref_td_2 is not None:
                del ref_td_2

        with torch.no_grad():
            torch.nan_to_num_(y2, nan=0.0, posinf=0.0, neginf=0.0)
            if mono_out:
                ym_f = 0.5 * (y2[0] + y2[1])
                y2 = torch.stack([ym_f, ym_f], dim=0)
            out_np = y2.t().detach().cpu().numpy().astype(np.float64)

            # Collect work-budget & summary statistics over active frames (stride keeps numel <= 2M for torch.quantile!)
            eq_abs_act = spec_tot_db_ft[:, act_ref].abs().detach()
            q_stride = max(1, int(eq_abs_act.numel() // 2_000_000) + 1)
            eq_abs_q = eq_abs_act[:, ::q_stride].reshape(-1)
            p95_eq_db = float(torch.quantile(eq_abs_q, 0.95).item())
            max_eq_obs = float(eq_abs_act.max().item())
            mean_eq_obs = float(eq_abs_act.mean().item())
            pct_over_12 = float((eq_abs_act > 12.0).float().mean().item() * 100.0)

            fader_abs_act = gain_t[act_ref].abs().detach()
            fader_p95 = float(torch.quantile(fader_abs_act, 0.95).item())
            fader_max = float(fader_abs_act.max().item())
            trim_val = float(trim_db.item())

            lpf_knots_hz = torch.exp(log_fc_k).detach().cpu().numpy().tolist()
            eq_mean_db = eq_db_k.mean(dim=0).detach().cpu().numpy().tolist()
            sec_width = w_k.detach().cpu().numpy().tolist() if (w_k is not None) else [1.0] * n_knots
            sec_pan = p_k.detach().cpu().numpy().tolist() if (p_k is not None) else [0.0] * n_knots

            # 4-band studio multiband compressor telemetry (100% DAW-portable parameters!)
            mb_thresh_l = mb_thresh.detach().cpu().numpy().tolist()
            mb_ratio_l = mb_ratio.detach().cpu().numpy().tolist()
            mb_makeup_l = mb_makeup.detach().cpu().numpy().tolist()
            mb_rel_ms_l = (rel_w @ mb_rel_bank_t).detach().cpu().numpy().tolist()
            mb_gr_act = mb_gr_db[:, act_ref].detach()
            mb_max_gr_l = (-mb_gr_act.min(dim=1).values).cpu().numpy().tolist()
            mb_p95_gr_l = [float(torch.quantile((-mb_gr_act[bi]), 0.95).item()) for bi in range(4)]
            mb_comp_report: dict[str, Any] = {
                "enabled": True,
                "bands": ["Low(<200Hz)", "LowMid(200-1kHz)", "HighMid(1k-4.5kHz)", "High(4.5k-16kHz)"],
                "threshold_db": [round(float(x), 2) for x in mb_thresh_l],
                "ratio": [round(float(x), 2) for x in mb_ratio_l],
                "makeup_db": [round(float(x), 2) for x in mb_makeup_l],
                "release_ms": [round(float(x), 1) for x in mb_rel_ms_l],
                "max_gr_db_by_band": [round(float(x), 2) for x in mb_max_gr_l],
                "p95_gr_db_by_band": [round(float(x), 2) for x in mb_p95_gr_l],
            }

        # Explicit cleanup of GPU tensors
        del Z_dL, Z_dR, P_dM, P_dS, P_dX, P_dry_st_tot, Z_out, y2, H_spec

    opt_s = time.perf_counter() - t0_wall
    report: dict[str, Any] = {
        "module": "ddsp_joint_channel_strip",
        "stem_key": str(stem_key),
        "smooth_ms": float(smooth_ms),
        "max_cut_db_cfg": float(max_eq_db),
        "max_boost_db_cfg": float(max_eq_db),
        "p95_abs_gain_db": round(p95_eq_db, 2),
        "max_abs_gain_db": round(max_eq_obs, 2),
        "mean_abs_gain_db": round(mean_eq_obs, 2),
        "pct_cells_over_12db": round(pct_over_12, 3),
        "loss_before": round(loss_before, 4),
        "loss_after": round(loss_after, 4),
        "opt_s": round(opt_s, 3),
        "device": str(device),
        "section_lpf_hz": [round(float(x), 1) for x in lpf_knots_hz],
        "eq_band_hz": [round(float(x), 1) for x in eq_band_hz],
        "eq_mean_db": [round(float(x), 2) for x in eq_mean_db],
        "fader_p95_abs_db": round(fader_p95, 2),
        "fader_max_abs_db": round(fader_max, 2),
        "global_trim_db": round(trim_val, 2),
        "section_width": [round(float(x), 3) for x in sec_width],
        "section_pan_db": [round(float(x), 2) for x in sec_pan],
        "mb_comp": mb_comp_report,
        "transient_designer": td_report,
        "soft_clip_db": soft_clip_report,
        "n_steps": int(steps),
        "mono_out": bool(mono_out),
    }
    return out_np, report


def optimize_full_mix_to_orig_gpu(
    stems_rendered: dict[str, np.ndarray],
    orig_mix: np.ndarray,
    *,
    anchor_keys: set[str] | list[str] = (),
    stems_ref: dict[str, np.ndarray] | None = None,
    vocal_key: str | None = None,
    sr: int = 44100,
    max_fader_db: float = 2.0,
    max_eq_db: float = 3.0,
    max_section_ride_db: float = 1.5,
    section_s: float = 16.0,
    n_steps: int = 45,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Jointly optimize per-stem mix faders, gentle 8-band static console EQ, and 16 s fader rides
    across ALL mutable stems simultaneously against the TRUE lossless `orig_mix`.

    Anchor stems (`anchor_keys`) remain 100% bit-identical. Only mutable stems are reconstructed via
    clean `torch.istft` so `sum(updated_stems) == premaster` is 100% bit-exact.
    """
    t0_wall = time.perf_counter()
    torch, device = _get_device()
    anchor_set = set(anchor_keys or ())
    orig_v = _as_stereo_view(orig_mix)

    all_keys = list(stems_rendered.keys())
    if not all_keys or len(orig_v) < _N_FFT * 2:
        return dict(stems_rendered), {
            "applied": False,
            "reason": "empty_stems_or_short_audio",
            "device": str(device),
            "opt_s": round(time.perf_counter() - t0_wall, 3),
            "loss_before": 0.0,
            "loss_after": 0.0,
            "faders_db": {},
            "max_abs_eq_db": 0.0,
            "worst_4s_band_before_db": 0.0,
            "worst_4s_band_after_db": 0.0,
        }

    stems_views: dict[str, np.ndarray] = {k: _as_stereo_view(stems_rendered[k]) for k in all_keys}
    n_common = min(len(orig_v), *(len(v) for v in stems_views.values()))
    if n_common < _N_FFT * 2:
        return dict(stems_rendered), {
            "applied": False,
            "reason": "too_short",
            "device": str(device),
            "opt_s": round(time.perf_counter() - t0_wall, 3),
            "loss_before": 0.0,
            "loss_after": 0.0,
            "faders_db": {},
            "max_abs_eq_db": 0.0,
            "worst_4s_band_before_db": 0.0,
            "worst_4s_band_after_db": 0.0,
        }

    # Fast single-pass float32 mono extraction (zero redundant 180 MB float64 CPU copies!)
    mono_by_key: dict[str, np.ndarray] = {}
    mutable_keys: list[str] = []
    effective_anchors: list[str] = []
    init_sum_mono = np.zeros(n_common, dtype=np.float32)
    anchor_sum_mono = np.zeros(n_common, dtype=np.float32)

    for k in all_keys:
        mk_f32 = _to_mono_f32(stems_views[k], n_common)
        mono_by_key[k] = mk_f32
        init_sum_mono += mk_f32
        # Quick stride-16 RMS check (~16x faster than full float64 mean)
        rms_k = float(np.sqrt(np.mean(mk_f32[::16] ** 2, dtype=np.float64) + 1e-18))
        if (k in anchor_set) or rms_k < 1e-7:
            effective_anchors.append(k)
            anchor_sum_mono += mk_f32
        else:
            mutable_keys.append(k)

    if not mutable_keys:
        return dict(stems_rendered), {
            "applied": False,
            "reason": "no_mutable_stems",
            "device": str(device),
            "opt_s": round(time.perf_counter() - t0_wall, 3),
            "loss_before": 0.0,
            "loss_after": 0.0,
            "faders_db": {},
            "max_abs_eq_db": 0.0,
            "worst_4s_band_before_db": 0.0,
            "worst_4s_band_after_db": 0.0,
        }

    # Match orig_mix overall RMS to initial premaster sum (exact parity with `audit_mix_rolling_4s`
    # AND protects anchored vocal-to-bed level from chasing commercial mastering loudness!)
    orig_mono = _to_mono_f32(orig_v, n_common)
    rms_init = float(np.sqrt(np.mean(init_sum_mono[::4] ** 2, dtype=np.float64) + 1e-18))
    rms_orig = float(np.sqrt(np.mean(orig_mono[::4] ** 2, dtype=np.float64) + 1e-18))
    scale_orig_f32 = np.float32(rms_init / max(rms_orig, 1e-9))
    orig_mono_eq = orig_mono * scale_orig_f32

    # Stage 4B-2 Arm 3: True-Stereo Side-Energy & 5-Band Width Parity (strictly gated on true-stereo
    # songs with `orig_side_pct >= 0.25%` so mono controls keep exact `0.000%` Side bit-for-bit!)
    orig_side_np = (0.5 * (orig_v[:n_common, 0].astype(np.float32) - orig_v[:n_common, 1].astype(np.float32)))
    _e_orig_m = float(np.mean(orig_mono[::4].astype(np.float64) ** 2))
    _e_orig_s = float(np.mean(orig_side_np[::4].astype(np.float64) ** 2))
    orig_side_pct = 100.0 * _e_orig_s / max(_e_orig_m + _e_orig_s, 1e-18)
    stereo_side_opt_active = bool(orig_side_pct >= 0.25)
    orig_side_eq: np.ndarray | None = None
    anchor_sum_side: np.ndarray | None = None
    mut_sides_np: np.ndarray | None = None
    stem_has_side_np = np.zeros(len(mutable_keys), dtype=np.float32)
    stem_w_lo_np = np.ones(len(mutable_keys), dtype=np.float32)
    stem_w_hi_np = np.ones(len(mutable_keys), dtype=np.float32)
    if stereo_side_opt_active:
        orig_side_eq = orig_side_np * scale_orig_f32
        anchor_sum_side = np.zeros(n_common, dtype=np.float32)
        for ak in effective_anchors:
            anchor_sum_side += 0.5 * (stems_views[ak][:n_common, 0].astype(np.float32) - stems_views[ak][:n_common, 1].astype(np.float32))
        mut_sides_np = np.zeros((len(mutable_keys), n_common), dtype=np.float32)
        for m_i, mk in enumerate(mutable_keys):
            sk_s = 0.5 * (stems_views[mk][:n_common, 0].astype(np.float32) - stems_views[mk][:n_common, 1].astype(np.float32))
            mut_sides_np[m_i] = sk_s
            _emk = float(np.mean(mono_by_key[mk][::16].astype(np.float64) ** 2))
            _esk = float(np.mean(sk_s[::16].astype(np.float64) ** 2))
            _rend_sp = 100.0 * _esk / max(_emk + _esk, 1e-18)
            if _rend_sp >= 0.5:
                stem_has_side_np[m_i] = 1.0
                # Stage 4B-3b Arm 1 (D-E140-2): per-stem `WIDTH_DRIFT` bounds anchored to `stems_ref[mk]`
                # so Stage 5 MixOpt NEVER over-widens already-matched drums (`04_hh` 31.3% -> 42.2%!) while
                # still allowing genuinely under-wide stereo pads/keys to widen cleanly toward their reference!
                _is_perc_w = any(tok in mk.lower() for tok in ("snare", "_hh", "hihat", "kick", "tom", "crash", "ride", "perc", "drum"))
                if isinstance(stems_ref, dict) and mk in stems_ref and stems_ref[mk] is not None:
                    _rv_st = _as_stereo_view(stems_ref[mk])[:n_common]
                    _rm_w = 0.5 * (_rv_st[::16, 0].astype(np.float64) + _rv_st[::16, 1].astype(np.float64))
                    _rs_w = 0.5 * (_rv_st[::16, 0].astype(np.float64) - _rv_st[::16, 1].astype(np.float64))
                    _erm_w = float(np.mean(_rm_w * _rm_w))
                    _ers_w = float(np.mean(_rs_w * _rs_w))
                    _ref_sp = min(49.2, 100.0 * _ers_w / max(_erm_w + _ers_w, 1e-18))
                    _r_ref = _ref_sp / max(100.0 - _ref_sp, 1e-3)
                    _r_cur = _rend_sp / max(100.0 - _rend_sp, 1e-3)
                    _w_ideal = math.sqrt(max(_r_ref / max(_r_cur, 1e-6), 0.16))
                    if _is_perc_w:
                        _wlo = float(np.clip(min(0.92, _w_ideal * 0.88), 0.72, 1.0))
                        # Wide already-matched drums (`>= 36%` Side, e.g. 02_snare / 05_ride) stay tightly bounded
                        # (`<= 1.04`) so Stage 5 MixOpt never pushes them into `+18% WIDTH_DRIFT` or `Side > 49.2%`!
                        _whi_cap = 1.04 if _rend_sp >= 36.0 else 1.18
                        _whi = float(np.clip(max(1.03 if _rend_sp >= 36.0 else 1.06, _w_ideal * 1.04), 1.0, _whi_cap))
                    else:
                        _wlo = float(np.clip(min(0.90, _w_ideal * 0.84), 0.72, 1.0))
                        _whi = float(np.clip(max(1.10, _w_ideal * 1.16), 1.0, 1.48))
                else:
                    _wlo = 0.88 if _is_perc_w else 0.78
                    _whi = 1.08 if _is_perc_w else 1.32
                stem_w_lo_np[m_i] = _wlo
                stem_w_hi_np[m_i] = _whi
        if float(np.sum(stem_has_side_np)) < 0.5:
            stereo_side_opt_active = False
            orig_side_eq = None
            anchor_sum_side = None
            mut_sides_np = None
    del orig_side_np

    dur_s = float(n_common) / float(sr)
    n_sec = max(1, int(math.ceil(dur_s / max(float(section_s), 2.0))))
    n_knots = n_sec + 1 if n_sec > 1 else 1
    M = len(mutable_keys)

    eq_band_hz = np.geomspace(40.0, 15000.0, 8)
    freqs_np = np.fft.rfftfreq(_N_FFT, d=1.0 / float(sr)).astype(np.float32)
    B_mat_np = _build_bark_matrix_np(freqs_np, n_bark=24)
    W_freq_8_np = _build_log_freq_basis_np(freqs_np, eq_band_hz)
    _side5_edges = ((20.0, 100.0), (100.0, 300.0), (300.0, 2000.0), (2000.0, 6000.0), (6000.0, 18000.0))
    Side5_mat_np = np.zeros((5, len(freqs_np)), dtype=np.float32)
    for _si5, (_blo5, _bhi5) in enumerate(_side5_edges):
        Side5_mat_np[_si5, (freqs_np >= _blo5) & (freqs_np < _bhi5)] = 1.0

    # 6-band rolling-4s mix bands (exact prompt spec) + audit_mix_rolling_4s sub-bands & presence/harshness
    mix_bands_6 = [
        ("20-80Hz", 20.0, 80.0, 0.04),
        ("80-250Hz", 80.0, 250.0, 0.04),
        ("250-800Hz", 250.0, 800.0, 0.02),
        ("800-2.5kHz", 800.0, 2500.0, 0.008),
        ("2.5-6.5kHz", 2500.0, 6500.0, 0.0025),
        ("6.5-16kHz", 6500.0, 16000.0, 0.0040),
    ]
    # Also track 30-60 Hz and 60-250 Hz (matching `fx_chains.audit_mix_rolling_4s` exactly!)
    mix_bands_all = mix_bands_6 + [
        ("30-60Hz", 30.0, 60.0, 0.04),
        ("60-250Hz", 60.0, 250.0, 0.04),
    ]
    Band_mat_np = np.zeros((len(mix_bands_all), len(freqs_np)), dtype=np.float32)
    Band_min_sh_np = np.zeros(len(mix_bands_all), dtype=np.float32)
    for bi, (_bn, blo, bhi, msh) in enumerate(mix_bands_all):
        Band_mat_np[bi, (freqs_np >= blo) & (freqs_np < bhi)] = 1.0
        Band_min_sh_np[bi] = float(msh)

    m_25_65_np = ((freqs_np >= 2500.0) & (freqs_np <= 6500.0)).astype(np.float32)
    m_05_20_np = ((freqs_np >= 500.0) & (freqs_np <= 2000.0)).astype(np.float32)
    m_vtb_1_4k_np = ((freqs_np >= 1000.0) & (freqs_np <= 4000.0)).astype(np.float32)

    # Optional Vocal-to-Bed reference target (1-4 kHz over active vocal frames) — fast float32 extraction
    has_vtb = bool(
        vocal_key
        and (vocal_key in stems_views)
        and isinstance(stems_ref, dict)
        and (vocal_key in stems_ref)
        and any(k != vocal_key for k in stems_ref)
    )
    ref_v_mono_np = None
    ref_bed_mono_np = None
    rend_v_mono_np = None
    if has_vtb and stems_ref is not None and vocal_key is not None:
        rv_v = _as_stereo_view(stems_ref[vocal_key])
        n_rv = min(n_common, len(rv_v), *(len(stems_ref[k]) for k in stems_ref if k != vocal_key))
        if n_rv >= _N_FFT * 2:
            ref_v_mono_np = _to_mono_f32(rv_v, n_common)
            rb_acc = np.zeros(n_common, dtype=np.float32)
            for k, arr_r in stems_ref.items():
                if k == vocal_key:
                    continue
                rb_acc += _to_mono_f32(_as_stereo_view(arr_r), n_common)
            ref_bed_mono_np = rb_acc
            rend_v_mono_np = mono_by_key[vocal_key]
        else:
            has_vtb = False

    lock_ctx = _CUDA_OPT_LOCK if device.type == "cuda" else contextlib.nullcontext()
    updated_stems: dict[str, np.ndarray] = {}
    for k in effective_anchors:
        updated_stems[k] = stems_rendered[k]

    with lock_ctx:
        F = torch.nn.functional
        win = _get_hann_window(torch, _N_FFT, device)
        hop_opt = 1024

        # Single batched GPU STFT for orig_mix, anchor_sum, and all M mutable stems ONCE!
        batch_mono = np.empty((M + 2, n_common), dtype=np.float32)
        batch_mono[0] = orig_mono_eq
        batch_mono[1] = anchor_sum_mono
        for m_idx, mk in enumerate(mutable_keys):
            batch_mono[2 + m_idx] = mono_by_key[mk]
        del mono_by_key, init_sum_mono, anchor_sum_mono, orig_mono, orig_mono_eq

        batch_t = torch.from_numpy(batch_mono).to(device)
        del batch_mono
        torch.nan_to_num_(batch_t, nan=0.0, posinf=0.0, neginf=0.0)
        Z_all = _stft_torch(torch, batch_t, win, n_fft=_N_FFT, hop=hop_opt).detach()
        del batch_t
        n_f, n_t = int(Z_all.shape[1]), int(Z_all.shape[2])

        P_orig = (Z_all[0].real * Z_all[0].real + Z_all[0].imag * Z_all[0].imag).detach()
        Z_anc_r = Z_all[1].real.contiguous()
        Z_anc_i = Z_all[1].imag.contiguous()
        Z_mut_r = Z_all[2:].real.contiguous()
        Z_mut_i = Z_all[2:].imag.contiguous()
        del Z_all

        # Optional Vocal-to-Bed GPU targets
        vtb_ref_db_val: float | None = None
        vtb_before_db_val: float | None = None
        vtb_after_db_val: float | None = None
        Z_voc_r = None
        Z_voc_i = None
        vmask_t = None
        voc_14k_e = None
        vtb_ref_4s = None
        vmask_4s = None
        voc_14k_4s = None
        m_vtb_t = torch.from_numpy(m_vtb_1_4k_np).to(device).view(n_f, 1)

        hop_s = float(hop_opt) / float(sr)
        k_4s = min(n_t, max(8, int(round(4.0 / hop_s))))
        s_4s = max(4, int(round(2.0 / hop_s)))

        if has_vtb and ref_v_mono_np is not None and ref_bed_mono_np is not None and rend_v_mono_np is not None:
            v3 = np.stack(
                [
                    ref_v_mono_np.astype(np.float32),
                    ref_bed_mono_np.astype(np.float32),
                    rend_v_mono_np.astype(np.float32),
                ],
                axis=0,
            )
            Zv3 = _stft_torch(torch, torch.from_numpy(v3).to(device), win, n_fft=_N_FFT, hop=hop_opt)
            P_rv = (Zv3[0].real ** 2 + Zv3[0].imag ** 2).detach()
            P_rb = (Zv3[1].real ** 2 + Zv3[1].imag ** 2).detach()
            Z_voc_r = Zv3[2].real.detach().contiguous()
            Z_voc_i = Zv3[2].imag.detach().contiguous()
            P_voc = (Z_voc_r ** 2 + Z_voc_i ** 2).detach()
            del Zv3

            rv_tot = P_rv.sum(dim=0)
            rv_db = 10.0 * torch.log10(2.0 * rv_tot + 1e-18)
            valid_v = rv_db[rv_db > -72.0]
            if valid_v.numel() >= 16:
                v_thr_db = max(-52.0, float(torch.quantile(valid_v, 0.95).item()) - 18.0)
                vmask_t = rv_db > v_thr_db
                if int(vmask_t.sum().item()) >= 16:
                    rv_14 = (P_rv * m_vtb_t).sum(dim=0)
                    rb_14 = (P_rb * m_vtb_t).sum(dim=0)
                    voc_14 = (P_voc * m_vtb_t).sum(dim=0)
                    vtb_ref_db_val = float(
                        10.0 * torch.log10((rv_14[vmask_t].mean() + 1e-16) / (rb_14[vmask_t].mean() + 1e-16)).item()
                    )
                    voc_14k_e = voc_14[vmask_t].mean()

                    # Rolling 4 s active vocal windows
                    rv14_4s = F.avg_pool1d(rv_14.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                    rb14_4s = F.avg_pool1d(rb_14.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                    voc_14k_4s = F.avg_pool1d(voc_14.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                    vmask_4s = (10.0 * torch.log10(2.0 * rv14_4s + 1e-18) > v_thr_db - 4.0) & (rb14_4s > 1e-14)
                    vtb_ref_4s = 10.0 * torch.log10((rv14_4s + 1e-16) / (rb14_4s + 1e-16))
                else:
                    has_vtb = False
            else:
                has_vtb = False
            del P_rv, P_rb, P_voc

        # Constant projection matrices & 4 s targets on GPU
        B_mat = torch.from_numpy(B_mat_np).to(device)  # (24, n_f)
        W_freq_8 = torch.from_numpy(W_freq_8_np).to(device)  # (n_f, 8)
        W_time = torch.from_numpy(_build_time_interp_matrix_np(n_knots, n_t)).to(device)  # (n_knots, n_t)
        Band_mat = torch.from_numpy(Band_mat_np).to(device)  # (8, n_f)
        Band_min_sh = torch.from_numpy(Band_min_sh_np).to(device).view(-1, 1)  # (8, 1)
        m_25_65 = torch.from_numpy(m_25_65_np).to(device).view(n_f, 1)
        m_05_20 = torch.from_numpy(m_05_20_np).to(device).view(n_f, 1)

        # Gentle Per-Stem Spectral Drift Anchor (`stems_ref`): prevents Stage 5 MixOpt from
        # over-boosting a snare/hi-hat's HF to cover another stem!
        sref_m_indices: list[int] = []
        sref_hf_weights: list[float] = []
        sref_mono_list: list[np.ndarray] = []
        if isinstance(stems_ref, dict):
            for m_i, mk in enumerate(mutable_keys):
                if mk in stems_ref and stems_ref[mk] is not None:
                    sref_m_indices.append(m_i)
                    sref_mono_list.append(_to_mono_f32(_as_stereo_view(stems_ref[mk]), n_common))
                    _is_perc = any(tok in mk.lower() for tok in ("snare", "_hh", "hihat", "kick", "tom", "crash", "ride", "perc", "drum"))
                    sref_hf_weights.append(2.6 if _is_perc else 1.2)
        has_stem_anchor = len(sref_m_indices) > 0
        if has_stem_anchor:
            sref_t = torch.from_numpy(np.stack(sref_mono_list, axis=0)).to(device)
            torch.nan_to_num_(sref_t, nan=0.0, posinf=0.0, neginf=0.0)
            Z_sref = _stft_torch(torch, sref_t, win, n_fft=_N_FFT, hop=hop_opt).detach()
            del sref_t, sref_mono_list
            P_sref_mean = (Z_sref.real ** 2 + Z_sref.imag ** 2).mean(dim=2)  # (M_ref, n_f)
            P_sref_tot_t = P_sref_mean.sum(dim=1).detach()  # (M_ref,) total per-stem wet-ref power
            del Z_sref
            sref_idx_t = torch.tensor(sref_m_indices, dtype=torch.long, device=device)
            sref_hf_w_t = torch.tensor(sref_hf_weights, dtype=torch.float32, device=device).unsqueeze(1)  # (M_ref, 1)
            P_mut_mean0 = (Z_mut_r[sref_idx_t] ** 2 + Z_mut_i[sref_idx_t] ** 2).mean(dim=2).detach()  # (M_ref, n_f)
            bark_sref_m = torch.matmul(P_sref_mean, B_mat.t())  # (M_ref, 24)
            sref_floor = torch.clamp(bark_sref_m.max(dim=1, keepdim=True).values * (10.0 ** (-48.0 / 10.0)), min=1e-14)
            bark_sref_db = 10.0 * torch.log10(bark_sref_m + sref_floor)
            bark_mut0_db = 10.0 * torch.log10(torch.matmul(P_mut_mean0, B_mat.t()) + sref_floor)
            sref_aud_w = (bark_sref_m > (bark_sref_m.max(dim=1, keepdim=True).values * (10.0 ** (-34.0 / 10.0)))).float()
            base_drift_abs = (bark_mut0_db - bark_sref_db).abs().detach()
            del P_sref_mean
        else:
            sref_idx_t = None
            sref_hf_w_t = None
            P_mut_mean0 = None
            P_sref_tot_t = None
            sref_floor = None
            bark_sref_db = None
            sref_aud_w = None
            base_drift_abs = None

        # Helper for 100.0% full-song 4 s pooling (includes trailing partial tail window to match `audit_mix_rolling_4s`!)
        def _pool_4s_2d(x_ft):
            p_main = F.avg_pool1d(x_ft.unsqueeze(0), kernel_size=k_4s, stride=s_4s).squeeze(0)
            last_start = (p_main.shape[-1] - 1) * s_4s
            if last_start + k_4s < n_t:
                tail_s = min(n_t - 1, p_main.shape[-1] * s_4s)
                if n_t - tail_s >= max(4, k_4s // 4):
                    p_tail = x_ft[:, tail_s:].mean(dim=1, keepdim=True)
                    return torch.cat([p_main, p_tail], dim=1)
            return p_main

        # Pool P_orig over 4 s windows (stride 2 s, 100% coverage) + 1.0 s bar-level chroma target (Premaster Gate H1!)
        P_orig_4s = _pool_4s_2d(P_orig)  # (n_f, n_w4)
        E_orig_4s = P_orig_4s.sum(dim=0)  # (n_w4,)
        E_orig_tot = P_orig.sum()
        act_4s = (10.0 * torch.log10(2.0 * E_orig_4s + 1e-18)) > -48.0
        if int(act_4s.sum().item()) < 1:
            act_4s = torch.ones_like(E_orig_4s, dtype=torch.bool)
        k_1s_m = max(4, int(round(1.0 / hop_s)))
        s_1s_m = max(2, k_1s_m // 2)
        # Match Premaster Gate H1 full musical harmonic span (`24..96`, 32..2200 Hz) 1:1!
        C_mat_mix = torch.from_numpy(_build_chroma_matrix_np(freqs_np, f_lo=32.0, f_hi=2200.0)).to(device)  # (12, n_f)
        ch_orig_1s = F.avg_pool1d((C_mat_mix @ P_orig).unsqueeze(0), kernel_size=k_1s_m, stride=s_1s_m).squeeze(0)
        ch_orig_amp = torch.sqrt(ch_orig_1s + 1e-18)
        ch_orig_e = ch_orig_1s.sum(dim=0)
        # Match Gate H1 active floor (`stem_p95 - 20 dB` => 0.01*P95, using 0.008*P95 margin) so quiet intro/outro
        # bars are NEVER excluded from Stage 5 bar-level chroma optimization!
        ch_orig_act = ch_orig_e > max(float(torch.quantile(ch_orig_e, 0.95).item()) * 0.008, 1e-12)
        ch_orig_n = ch_orig_amp / torch.clamp(ch_orig_amp.norm(dim=0, keepdim=True), min=1e-9)
        ch_orig_rel = ch_orig_amp / torch.clamp(ch_orig_amp.max(dim=0, keepdim=True).values, min=1e-9)

        # Stage 4B-2 Arm 3 + Stage 4B-3b Arm 1 (D-E140-2): Band-Limited (`>= 120 Hz`) True-Stereo Side STFT Targets
        # + Differentiable Stokes `S1/S0` (Fullband & `< 250 Hz` L/R Balance), `< 100 Hz` Sub-Side Lock, & `100 ms` Pan-Corr!
        Z_anc_Sr = None
        Z_anc_Si = None
        Z_mut_Sr = None
        Z_mut_Si = None
        W_time_s = None
        Side5_mat = None
        orig_side5_sh = None
        orig_side_tot_sh = None
        bark_orig_S_db = None
        bark_orig_S_w4_aud = None
        bark_S_floor = 1e-14
        _w4_s = 4
        _s4_s = 2
        n_t_align = 0
        stem_has_side_t = None
        stem_w_lo_t = None
        stem_w_hi_t = None
        w_init_logit_t = None
        w_band_mask_t = None
        lo250_mask_t = None
        lr_orig_db_t = None
        lr_orig_lo250_db_t = None
        pan_orig_100_t = None
        pan_act_100_t = None
        if stereo_side_opt_active and orig_side_eq is not None and anchor_sum_side is not None and mut_sides_np is not None:
            hop_s_opt = 2048
            batch_side = np.empty((M + 2, n_common), dtype=np.float32)
            batch_side[0] = orig_side_eq
            batch_side[1] = anchor_sum_side
            batch_side[2:] = mut_sides_np
            orig_side_eq = None
            anchor_sum_side = None
            mut_sides_np = None
            batch_side_t = torch.from_numpy(batch_side).to(device)
            del batch_side
            torch.nan_to_num_(batch_side_t, nan=0.0, posinf=0.0, neginf=0.0)
            Z_S_all = _stft_torch(torch, batch_side_t, win, n_fft=_N_FFT, hop=hop_s_opt).detach()
            del batch_side_t
            n_ts = int(Z_S_all.shape[2])
            Z_orig_Sr = Z_S_all[0].real.contiguous()
            Z_orig_Si = Z_S_all[0].imag.contiguous()
            P_orig_S = (Z_orig_Sr * Z_orig_Sr + Z_orig_Si * Z_orig_Si).detach()
            Z_anc_Sr = Z_S_all[1].real.contiguous()
            Z_anc_Si = Z_S_all[1].imag.contiguous()
            Z_mut_Sr = Z_S_all[2:].real.contiguous()
            Z_mut_Si = Z_S_all[2:].imag.contiguous()
            del Z_S_all
            # Also compute exact aligned `Z_orig_M` at hop=2048 for Stokes `S1 = 2*Re(Z_M * conj(Z_S))`
            n_t_align = min(int(P_orig[:, ::2].shape[1]), n_ts)
            P_orig_M_al = P_orig[:, ::2][:, :n_t_align]
            P_orig_S_al = P_orig_S[:, :n_t_align]
            # Exact reference L/R balance & 100ms pan curve from untouched `orig_v` at hop=2048
            _orig_m_2048 = _stft_torch(
                torch,
                torch.from_numpy((0.5 * (orig_v[:n_common, 0] + orig_v[:n_common, 1]) * scale_orig_f32).astype(np.float32)).unsqueeze(0).to(device),
                win,
                n_fft=_N_FFT,
                hop=hop_s_opt,
            )[0].detach()
            _zm_o_r = _orig_m_2048.real[:, :n_t_align]
            _zm_o_i = _orig_m_2048.imag[:, :n_t_align]
            _zs_o_r = Z_orig_Sr[:, :n_t_align]
            _zs_o_i = Z_orig_Si[:, :n_t_align]
            _S1_o_ft = 2.0 * (_zm_o_r * _zs_o_r + _zm_o_i * _zs_o_i)  # 0.5*(|L|^2 - |R|^2)
            _S0_o_ft = (_zm_o_r * _zm_o_r + _zm_o_i * _zm_o_i) + (_zs_o_r * _zs_o_r + _zs_o_i * _zs_o_i)  # 0.5*(|L|^2 + |R|^2)
            lo250_mask_np = ((freqs_np >= 20.0) & (freqs_np < 250.0)).astype(np.float32)
            lo250_mask_t = torch.from_numpy(lo250_mask_np).to(device).view(n_f, 1)
            # Smooth band-limited width mask (`0.0` <= 100 Hz, cosine ramp 100..140 Hz, `1.0` >= 140 Hz)
            _w_bm_np = np.zeros_like(freqs_np, dtype=np.float32)
            _w_bm_np[freqs_np >= 140.0] = 1.0
            _rmp_m = (freqs_np > 100.0) & (freqs_np < 140.0)
            _w_bm_np[_rmp_m] = (0.5 - 0.5 * np.cos(np.pi * (freqs_np[_rmp_m] - 100.0) / 40.0)).astype(np.float32)
            w_band_mask_t = torch.from_numpy(_w_bm_np).to(device).view(n_f, 1)

            _eL_o = torch.clamp(_S0_o_ft + _S1_o_ft, min=0.0).sum()
            _eR_o = torch.clamp(_S0_o_ft - _S1_o_ft, min=0.0).sum()
            lr_orig_db_t = (10.0 * torch.log10((_eL_o + 1e-16) / (_eR_o + 1e-16))).detach()
            _eL_o_lo = (torch.clamp(_S0_o_ft + _S1_o_ft, min=0.0) * lo250_mask_t).sum()
            _eR_o_lo = (torch.clamp(_S0_o_ft - _S1_o_ft, min=0.0) * lo250_mask_t).sum()
            lr_orig_lo250_db_t = (10.0 * torch.log10((_eL_o_lo + 1e-16) / (_eR_o_lo + 1e-16))).detach()
            # 100 ms (~2 frames @ hop=2048 = 92.9 ms) panning trajectory
            _S1_o_100 = F.avg_pool1d(_S1_o_ft.sum(dim=0).view(1, 1, -1), kernel_size=2, stride=2).view(-1)
            _S0_o_100 = F.avg_pool1d(_S0_o_ft.sum(dim=0).view(1, 1, -1), kernel_size=2, stride=2).view(-1)
            pan_orig_100_t = (_S1_o_100 / (_S0_o_100 + 1e-14)).detach()
            pan_act_100_t = (_S0_o_100 > torch.clamp(torch.quantile(_S0_o_100, 0.90) * 0.02, min=1e-14)).detach()
            del _orig_m_2048, _zm_o_r, _zm_o_i, _zs_o_r, _zs_o_i, Z_orig_Sr, Z_orig_Si, _S1_o_ft, _S0_o_ft

            Side5_mat = torch.from_numpy(Side5_mat_np).to(device)
            W_time_s = torch.from_numpy(_build_time_interp_matrix_np(n_knots, n_ts)).to(device)
            stem_has_side_t = torch.from_numpy(stem_has_side_np).to(device)
            stem_w_lo_t = torch.from_numpy(stem_w_lo_np).to(device)
            stem_w_hi_t = torch.from_numpy(stem_w_hi_np).to(device)
            # Exact logit offset so `width_m === 1.0` at `raw_width = 0`!
            _p0_w = np.clip((1.0 - stem_w_lo_np) / np.maximum(stem_w_hi_np - stem_w_lo_np, 1e-5), 0.02, 0.98)
            w_init_logit_t = torch.from_numpy(np.log(_p0_w / (1.0 - _p0_w)).astype(np.float32)).to(device)
            orig_side5_sh = (
                (Side5_mat @ P_orig_S_al).sum(dim=1)
                / ((Side5_mat @ (P_orig_M_al + P_orig_S_al)).sum(dim=1) + 1e-16)
            ).detach()
            orig_side_tot_sh = (P_orig_S_al.sum() / (P_orig_M_al.sum() + P_orig_S_al.sum() + 1e-16)).detach()
            # Audit Item #11 (Stage 4B-3b Arm 2): 4 s windowed Side Bark24 (replaces song-global time-mean so
            # quiet mono verses and wide stereo choruses can NEVER average each other out!)
            _w4_s = max(2, int(round(4.0 / max(2.0 * hop_s, 1e-4))))
            _s4_s = max(1, _w4_s // 2)
            _P_os_4s = (
                # REDUCTION_OK: axis=within_4s_window_power | risk=sub_4s_burst | preserved=per_4s_window_side_bark_trajectory_across_full_song
                F.avg_pool1d(P_orig_S_al.unsqueeze(0), kernel_size=min(_w4_s, n_t_align), stride=min(_s4_s, max(1, n_t_align // 2))).squeeze(0)
                if n_t_align >= 4 else P_orig_S_al
            )
            _bark_os_4s = B_mat @ _P_os_4s  # (24, n_w4s)
            bark_S_floor = max(float(_bark_os_4s.max().item()) * 1e-5, 1e-14)
            bark_orig_S_db = (10.0 * torch.log10(_bark_os_4s + bark_S_floor)).detach()
            bark_orig_S_w4_aud = (_bark_os_4s > bark_S_floor * 10.0).float().detach()
            del P_orig_S, P_orig_M_al, P_orig_S_al, _P_os_4s, _bark_os_4s
        del P_orig

        bark_orig_4s = B_mat @ P_orig_4s  # (24, n_w4)
        bark_floor = max(float(bark_orig_4s.max().item()) * (10.0 ** (-52.0 / 10.0)), 1e-14)
        bark_orig_4s_db = 10.0 * torch.log10(bark_orig_4s + bark_floor)
        w_bark_4s = torch.where(
            bark_orig_4s > torch.clamp(0.5 * E_orig_4s.unsqueeze(0) * (10.0 ** (-34.0 / 10.0)), min=bark_floor),
            1.0,
            0.08,
        )

        band_orig_4s = Band_mat @ P_orig_4s  # (8, n_w4)
        sh_orig_4s = band_orig_4s / (E_orig_4s.unsqueeze(0) + 1e-16)  # (8, n_w4)

        p25_orig_4s = (P_orig_4s * m_25_65).sum(dim=0)
        p05_orig_4s = (P_orig_4s * m_05_20).sum(dim=0)
        harsh_aud_4s = act_4s & ((p25_orig_4s / (E_orig_4s + 1e-16)) >= 0.0012) & ((p05_orig_4s / (E_orig_4s + 1e-16)) >= 0.004)
        harsh_orig_4s = 10.0 * torch.log10((p25_orig_4s + 1e-18) / (p05_orig_4s + 1e-18))
        del P_orig_4s

        # Stage 6A Arm 2 ([M-S5-N3]): deterministic seeding for repeatable Stage-5 MixOpt convergence
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)

        # Learnable per-stem parameters
        raw_fader = torch.zeros((M,), dtype=torch.float32, device=device, requires_grad=True)
        raw_eq = torch.zeros((M, 8), dtype=torch.float32, device=device, requires_grad=True)
        raw_ride = torch.zeros((M, n_knots), dtype=torch.float32, device=device, requires_grad=True)
        raw_width = torch.zeros((M,), dtype=torch.float32, device=device, requires_grad=True)
        params = [raw_fader, raw_eq, raw_ride] + ([raw_width] if stereo_side_opt_active else [])

        max_fad_f = float(max_fader_db)
        max_eq_f = float(max_eq_db)
        max_ride_f = float(max_section_ride_db)
        # Stage 6A Arm 2 ([A-S5-N3]): Asymmetric drum-bus EQ bounds in Stage-5 MixOpt!
        # Positive boost stays strictly capped at `+0.38x` across all 8 bands (never tilts snare/hats into
        # Gate-16/D2/Bark-Excess FAIL!), while presence/air bands 4..7 (`1.18, 2.75, 6.42, 15.0 kHz`) gain
        # `-0.85x` attenuation headroom so stacked drums cleanly clear Vocal-to-Bed & CancelPair excess!
        _is_perc_m = [
            any(tok in mk.lower() for tok in ("snare", "_hh", "hihat", "kick", "tom", "crash", "ride", "perc", "drum"))
            for mk in mutable_keys
        ]
        _eq_pos_np = np.ones((M, 8), dtype=np.float32)
        _eq_neg_np = np.ones((M, 8), dtype=np.float32)
        for _mi_p, _ip_flag in enumerate(_is_perc_m):
            if _ip_flag:
                _eq_pos_np[_mi_p, :] = 0.38
                _eq_neg_np[_mi_p, :4] = 0.38
                _eq_neg_np[_mi_p, 4:] = 0.85
        eq_pos_max_m = torch.from_numpy(_eq_pos_np).to(device) * max_eq_f  # (M, 8)
        eq_neg_max_m = torch.from_numpy(_eq_neg_np).to(device) * max_eq_f  # (M, 8)
        _perc_ride_scales = [0.45 if _ip_flag else 1.0 for _ip_flag in _is_perc_m]
        ride_max_m = torch.tensor(_perc_ride_scales, dtype=torch.float32, device=device).unsqueeze(1) * max_ride_f  # (M, 1)

        def _forward_mix():
            fader_db = max_fad_f * torch.tanh(raw_fader)  # (M,)
            _th_eq = torch.tanh(raw_eq)
            eq_db = torch.where(_th_eq >= 0.0, eq_pos_max_m * _th_eq, eq_neg_max_m * _th_eq)  # (M, 8)
            ride_db = ride_max_m * torch.tanh(raw_ride)  # (M, n_knots)

            # Rank-1 separable transfer per stem: A_m(f) * B_m(t)
            eq_f = torch.matmul(eq_db, W_freq_8.t())  # (M, n_f)
            A_mf = torch.pow(10.0, (fader_db.unsqueeze(1) + eq_f) * 0.05)  # (M, n_f)
            ride_t = torch.matmul(ride_db, W_time)  # (M, n_t)
            B_mt = torch.pow(10.0, ride_t * 0.05)  # (M, n_t)

            # Exact coherent complex STFT sum (constant leaf tensors Z_mut_r/i -> zero extra copy in autograd!)
            zm_r = Z_anc_r
            zm_i = Z_anc_i
            for m_i in range(M):
                gm = A_mf[m_i].unsqueeze(1) * B_mt[m_i].unsqueeze(0)  # (n_f, n_t)
                zm_r = zm_r + gm * Z_mut_r[m_i]
                zm_i = zm_i + gm * Z_mut_i[m_i]
            P_mix = zm_r * zm_r + zm_i * zm_i  # (n_f, n_t)
            return fader_db, eq_db, ride_db, A_mf, B_mt, zm_r, zm_i, P_mix

        def _eval_loss_and_metrics():
            fader_db, eq_db, ride_db, _A_mf, _B_mt, zm_r, zm_i, P_mix = _forward_mix()

            P_mix_4s = _pool_4s_2d(P_mix)  # (n_f, n_w4)
            E_mix_4s = P_mix_4s.sum(dim=0)
            E_mix_tot = P_mix.sum()

            # Overall RMS ratio normalization (exact parity with `audit_mix_rolling_4s`)
            rms_scale_p = E_orig_tot / (E_mix_tot + 1e-16)
            P_mix_4s_eq = P_mix_4s * rms_scale_p
            E_mix_4s_eq = E_mix_4s * rms_scale_p

            # 1) Full-mix 24-band Bark Log-Power L1 loss + Asymmetric Left-Missing (Under-Energy) Guard
            #    so Stage 5 never starves 50 Hz sub (48-96s) or 250-2.7kHz midrange (0-32s)!
            bark_mix_4s = B_mat @ P_mix_4s_eq
            bark_mix_4s_db = 10.0 * torch.log10(bark_mix_4s + bark_floor)
            diff_bark = (bark_mix_4s_db - bark_orig_4s_db)[:, act_4s]
            w_b = w_bark_4s[:, act_4s]
            w_mid_u = w_b.clone()
            w_mid_u[2:15, :] = w_mid_u[2:15, :] * 1.55
            u_cells = w_mid_u * (F.softplus((-diff_bark - 1.4) * 1.15) ** 2)
            # Non-diluted worst-window midrange deficit guard (matches 16 s MIDRANGE_MISSING audit!)
            u_win_mid = u_cells[2:15, :].mean(dim=0)
            k_um = max(1, min(8, int(u_win_mid.numel())))
            pen_under = u_cells.sum() / (w_mid_u.sum() + 1e-6) + 0.75 * torch.topk(u_win_mid, k=k_um).values.mean()
            # Non-diluted 4 s upper-Bark (B17..B23) Gate-D2 excess guard so Stage 5 MixOpt never creates HF spikes!
            hi_exc_cells = w_b[17:24, :] * (F.relu(diff_bark[17:24, :] - 4.5) ** 2)
            hi_exc_win = hi_exc_cells.max(dim=0).values
            k_hm = max(1, min(6, int(hi_exc_win.numel())))
            pen_hi_d2 = 0.45 * hi_exc_cells.mean() + 0.85 * torch.topk(hi_exc_win, k=k_hm).values.mean()
            loss_bark = (w_b * diff_bark.abs()).sum() / (w_b.sum() + 1e-6) + 0.95 * pen_under + 0.65 * pen_hi_d2

            # 2) 6-Band Rolling-4s Mix Tilt Penalty (plus 30-60/60-250 & harshness parity!)
            band_mix_4s = Band_mat @ P_mix_4s
            sh_mix_4s = band_mix_4s / (E_mix_4s.unsqueeze(0) + 1e-16)
            band_act = (torch.maximum(sh_mix_4s, sh_orig_4s) >= Band_min_sh) & act_4s.unsqueeze(0)
            band_delta_db = 10.0 * torch.log10((sh_mix_4s + 1e-9) / (sh_orig_4s + 1e-9))
            if bool(band_act.any().item()):
                bd_v = band_delta_db[band_act].abs()
                sp_b = F.softplus((bd_v - 2.0) * 1.4) ** 2
                k_top_b = max(1, min(6, int(sp_b.numel() // 20) + 1))
                loss_band = bd_v.mean() + 2.0 * sp_b.mean() + 0.15 * torch.topk(sp_b, k=k_top_b).values.mean()
            else:
                loss_band = torch.zeros((), dtype=torch.float32, device=device)

            # Presence/harshness (2.5-6.5k / 500-2k) parity on audible 4 s windows (prevents presence veil!)
            if bool(harsh_aud_4s.any().item()):
                p25_m = (P_mix_4s * m_25_65).sum(dim=0)
                p05_m = (P_mix_4s * m_05_20).sum(dim=0)
                harsh_m = 10.0 * torch.log10((p25_m + 1e-18) / (p05_m + 1e-18))
                hd = (harsh_m - harsh_orig_4s)[harsh_aud_4s].abs()
                sp_h = F.softplus((hd - 2.0) * 1.35) ** 2
                k_top_h = max(1, min(6, int(sp_h.numel() // 15) + 1))
                loss_harsh = 0.65 * hd.mean() + 1.45 * sp_h.mean() + 0.35 * torch.topk(sp_h, k=k_top_h).values.mean()
            else:
                loss_harsh = torch.zeros((), dtype=torch.float32, device=device)

            # 3) Rolling-4s Full-Mix RMS Arc Loss (target |rms_d| <= 1.5 dB) + overall RMS stability
            d_rms_4s = (10.0 * torch.log10((E_mix_4s_eq + 1e-14) / (E_orig_4s + 1e-14)))[act_4s]
            d_rms_abs = d_rms_4s.abs()
            loss_rms_4s = d_rms_abs.mean() + 2.0 * (F.softplus((d_rms_abs - 1.2) * 1.5) ** 2).mean()
            d_tot_db = 10.0 * torch.log10((E_mix_tot + 1e-16) / (E_orig_tot + 1e-16))
            loss_rms_glob = 0.35 * (d_tot_db * d_tot_db)

            # 4) Vocal-to-Bed 1-4 kHz Balance Loss
            vtb_cur_val = None
            if has_vtb and Z_voc_r is not None and Z_voc_i is not None and vmask_t is not None and voc_14k_e is not None and vtb_ref_db_val is not None:
                zb_r = zm_r - Z_voc_r
                zb_i = zm_i - Z_voc_i
                P_bed = zb_r * zb_r + zb_i * zb_i
                bed_14 = (P_bed * m_vtb_t).sum(dim=0)
                bed_14_e = bed_14[vmask_t].mean()
                vtb_cur = 10.0 * torch.log10((voc_14k_e + 1e-16) / (bed_14_e + 1e-16))
                vtb_cur_val = float(vtb_cur.detach().item())
                loss_vtb = 1.6 * ((vtb_cur - vtb_ref_db_val) ** 2)
                if vmask_4s is not None and bool(vmask_4s.any().item()) and voc_14k_4s is not None and vtb_ref_4s is not None:
                    bed_14_4s = F.avg_pool1d(bed_14.view(1, 1, -1), kernel_size=k_4s, stride=s_4s).view(-1)
                    vtb_4s_cur = 10.0 * torch.log10((voc_14k_4s + 1e-16) / (bed_14_4s + 1e-16))
                    vtb_4s_d = (vtb_4s_cur - vtb_ref_4s)[vmask_4s].abs()
                    loss_vtb = loss_vtb + 0.55 * vtb_4s_d.mean() + 0.90 * (F.softplus((vtb_4s_d - 1.5) * 1.2) ** 2).mean()
            else:
                loss_vtb = torch.zeros((), dtype=torch.float32, device=device)

            # 5) Gentle Per-Stem Spectral Drift Anchor (`stems_ref`) — prevents Stage 5 MixOpt
            #    from over-boosting a snare/hi-hat's HF to cover another stem!
            if (
                has_stem_anchor
                and sref_idx_t is not None
                and sref_hf_w_t is not None
                and P_mut_mean0 is not None
                and sref_floor is not None
                and bark_sref_db is not None
                and sref_aud_w is not None
                and base_drift_abs is not None
            ):
                A_sub_sq = _A_mf[sref_idx_t] ** 2  # (M_ref, n_f)
                # Include mean ride power factor per stem
                B_mean_sq = (_B_mt[sref_idx_t] ** 2).mean(dim=1, keepdim=True)  # (M_ref, 1)
                P_sub_after = P_mut_mean0 * A_sub_sq * B_mean_sq
                bark_sub_db = 10.0 * torch.log10(torch.matmul(P_sub_after, B_mat.t()) + sref_floor)
                diff_sub = bark_sub_db - bark_sref_db  # (M_ref, 24)
                # Penalize pushing any stem further from its own reference stem + strict asymmetric HF boost guard
                # + non-diluted Cat 9 Per-Stem Mix-Level Parity barrier (.sum() + .max(), NEVER diluted by 1/M_ref!)
                worsen_drift = F.relu(diff_sub.abs() - base_drift_abs - 0.35)
                hf_over = F.softplus((diff_sub[:, 15:24] - 1.2) * 1.25) ** 2
                eq_hf_pos = F.relu(eq_db[sref_idx_t, 5:]) ** 2  # bands 5..7 (~2.5k..15k Hz)
                stem_rms_db = 10.0 * torch.log10((P_sub_after.sum(dim=1) + 1e-16) / (P_sref_tot_t + 1e-16))
                stem_rms_bar = F.relu(stem_rms_db.abs() - 1.45) ** 2
                loss_stem_anchor = (
                    0.32 * (sref_aud_w * worsen_drift).mean()
                    + 1.60 * (sref_hf_w_t * sref_aud_w[:, 15:24] * hf_over).mean()
                    + 6.00 * (sref_hf_w_t * eq_hf_pos).mean()
                    + 4.50 * stem_rms_bar.sum()
                    + 18.00 * stem_rms_bar.max()
                )
            else:
                loss_stem_anchor = torch.zeros((), dtype=torch.float32, device=device)

            # 5b) Differentiable 1.0 s Bar-Level Chroma Parity (1:1 with Premaster Gate H1!)
            if bool(ch_orig_act.any().item()):
                ch_m_1s = F.avg_pool1d((C_mat_mix @ P_mix).unsqueeze(0), kernel_size=k_1s_m, stride=s_1s_m).squeeze(0)
                ch_m_amp = torch.sqrt(ch_m_1s + 1e-18)
                ch_m_n = ch_m_amp / torch.clamp(ch_m_amp.norm(dim=0, keepdim=True), min=1e-9)
                ch_m_rel = ch_m_amp / torch.clamp(ch_m_amp.max(dim=0, keepdim=True).values, min=1e-9)
                cos_m1 = (ch_m_n[:, ch_orig_act] * ch_orig_n[:, ch_orig_act]).sum(dim=0)
                ch_m_err = 1.0 - cos_m1
                k_cm = max(1, min(10, int(ch_m_err.numel() // 12) + 1))
                wrong_m = F.relu(ch_m_rel[:, ch_orig_act] - torch.clamp(ch_orig_rel[:, ch_orig_act] + 0.14, min=0.34)) ** 2
                # Symmetric missing-tone guard (exact 1:1 with Gate H1 MISSING_TONE: ref_rel >= 0.50 & rend_rel < 0.22!)
                miss_m = (
                    (ch_orig_rel[:, ch_orig_act] >= 0.45).float()
                    * (F.relu(0.32 - ch_m_rel[:, ch_orig_act]) ** 2)
                )
                # Balanced bar-level Gate-H1 cosine barrier (never warps EQ/rides into Breaking Rolling-4s or D2!)
                cos_def = F.relu(0.84 - cos_m1)
                loss_h1_mix = (
                    2.2 * ch_m_err.mean()
                    + 3.0 * torch.topk(ch_m_err, k=k_cm).values.mean()
                    + 4.0 * wrong_m.mean()
                    + 8.0 * miss_m.mean()
                    + 5.0 * (cos_def * cos_def).max()
                    + 6.0 * (cos_def * cos_def).mean()
                )
            else:
                loss_h1_mix = torch.zeros((), dtype=torch.float32, device=device)

            # 6) Gentle L2 & Smoothness Regularization (keeps stems musical and anchored near 0 dB)
            reg_fader = (fader_db * fader_db).mean()
            reg_eq = (eq_db * eq_db).mean() + 0.65 * ((eq_db[:, 1:] - eq_db[:, :-1]) ** 2).mean()
            if n_knots > 1:
                reg_ride = (ride_db * ride_db).mean() + 1.2 * ((ride_db[:, 1:] - ride_db[:, :-1]) ** 2).mean()
            else:
                reg_ride = (ride_db * ride_db).mean()
            loss_reg = 0.55 * reg_fader + 0.22 * reg_eq + 0.40 * reg_ride

            # 6b) Stage 4B-2 Arm 3 + Stage 4B-3b Arm 1: Band-Limited (`>= 120 Hz`) True-Stereo Side-Energy,
            #     Per-Stem `WIDTH_DRIFT` Bounds, Stokes `S1/S0` (Fullband & `< 250 Hz` L/R Balance), `< 100 Hz` Sub-Side Lock,
            #     and `100 ms` Panning Correlation (ONLY when `orig_side_pct >= 0.25%`!)
            loss_stereo_side = torch.zeros((), dtype=torch.float32, device=device)
            if (
                stereo_side_opt_active
                and Z_anc_Sr is not None
                and Z_anc_Si is not None
                and Z_mut_Sr is not None
                and Z_mut_Si is not None
                and W_time_s is not None
                and Side5_mat is not None
                and orig_side5_sh is not None
                and orig_side_tot_sh is not None
                and bark_orig_S_db is not None
                and stem_has_side_t is not None
                and stem_w_lo_t is not None
                and stem_w_hi_t is not None
                and w_init_logit_t is not None
                and w_band_mask_t is not None
                and n_t_align >= 2
            ):
                width_m = torch.where(
                    stem_has_side_t > 0.5,
                    stem_w_lo_t + (stem_w_hi_t - stem_w_lo_t) * torch.sigmoid(raw_width + w_init_logit_t),
                    torch.ones_like(raw_width),
                )
                B_mt_s = torch.pow(10.0, torch.matmul(ride_db, W_time_s) * 0.05)  # (M, n_ts)
                zs_r = Z_anc_Sr
                zs_i = Z_anc_Si
                for m_i in range(M):
                    # Band-limited `>= 120 Hz` width scaling (`w_eff(f) == 1.0` for `f <= 100 Hz` -> zero `< 100 Hz` sub-Side bloat!)
                    w_eff_f = 1.0 + (width_m[m_i] - 1.0) * w_band_mask_t  # (n_f, 1)
                    gs = w_eff_f * _A_mf[m_i].unsqueeze(1) * B_mt_s[m_i].unsqueeze(0)
                    zs_r = zs_r + gs * Z_mut_Sr[m_i]
                    zs_i = zs_i + gs * Z_mut_Si[m_i]
                zs_r_al = zs_r[:, :n_t_align]
                zs_i_al = zs_i[:, :n_t_align]
                zm_r_al = zm_r[:, ::2][:, :n_t_align]
                zm_i_al = zm_i[:, ::2][:, :n_t_align]
                P_mix_S = zs_r_al * zs_r_al + zs_i_al * zs_i_al
                P_mix_M_al = P_mix[:, ::2][:, :n_t_align]
                mix_side5_sh = (Side5_mat @ P_mix_S).sum(dim=1) / ((Side5_mat @ (P_mix_M_al + P_mix_S)).sum(dim=1) + 1e-16)
                mix_side_tot_sh = P_mix_S.sum() / (P_mix_M_al.sum() + P_mix_S.sum() + 1e-16)
                _P_ms_4s = (
                    # REDUCTION_OK: axis=within_4s_window_power | risk=sub_4s_burst | preserved=per_4s_window_side_bark_trajectory_across_full_song
                    F.avg_pool1d((P_mix_S * rms_scale_p).unsqueeze(0), kernel_size=min(_w4_s, n_t_align), stride=min(_s4_s, max(1, n_t_align // 2))).squeeze(0)
                    if n_t_align >= 4 else (P_mix_S * rms_scale_p)
                )
                bark_mix_S_db = 10.0 * torch.log10((B_mat @ _P_ms_4s) + bark_S_floor)
                _sb_diff_4s = (bark_mix_S_db - bark_orig_S_db).abs()
                _sb_w4_n = torch.clamp(bark_orig_S_w4_aud.sum(), min=1.0)
                loss_bark_S_4s = (_sb_diff_4s * bark_orig_S_w4_aud).sum() / _sb_w4_n + 0.15 * (_sb_diff_4s * bark_orig_S_w4_aud).max()
                # Explicit `< 100 Hz` sub-Side cap (Band 0 of `Side5_mat`)
                pen_sub_side = 120.0 * (F.relu(mix_side5_sh[0] - (orig_side5_sh[0] + 0.012)) ** 2)
                # Differentiable Stokes `S1 = 2*Re(Z_M * conj(Z_S))` L/R balance (fullband + `< 250 Hz`) & `100 ms` pan-corr
                pen_stokes_s1 = torch.zeros((), dtype=torch.float32, device=device)
                if (
                    lo250_mask_t is not None
                    and lr_orig_db_t is not None
                    and lr_orig_lo250_db_t is not None
                    and pan_orig_100_t is not None
                    and pan_act_100_t is not None
                ):
                    _S1_m_ft = 2.0 * (zm_r_al * zs_r_al + zm_i_al * zs_i_al)
                    _S0_m_ft = P_mix_M_al + P_mix_S
                    _eL_m = torch.clamp(_S0_m_ft + _S1_m_ft, min=0.0).sum()
                    _eR_m = torch.clamp(_S0_m_ft - _S1_m_ft, min=0.0).sum()
                    lr_mix_db = 10.0 * torch.log10((_eL_m + 1e-16) / (_eR_m + 1e-16))
                    _eL_m_lo = (torch.clamp(_S0_m_ft + _S1_m_ft, min=0.0) * lo250_mask_t).sum()
                    _eR_m_lo = (torch.clamp(_S0_m_ft - _S1_m_ft, min=0.0) * lo250_mask_t).sum()
                    lr_mix_lo250_db = 10.0 * torch.log10((_eL_m_lo + 1e-16) / (_eR_m_lo + 1e-16))
                    d_lr_tot = (lr_mix_db - lr_orig_db_t).abs()
                    d_lr_lo = (lr_mix_lo250_db - lr_orig_lo250_db_t).abs()
                    pen_stokes_s1 = (
                        1.8 * d_lr_tot + 4.0 * (F.relu(d_lr_tot - 0.35) ** 2)
                        + 1.6 * d_lr_lo + 4.0 * (F.relu(d_lr_lo - 0.65) ** 2)
                    )
                    if int(pan_act_100_t.sum().item()) >= 4:
                        _S1_m_100 = F.avg_pool1d(_S1_m_ft.sum(dim=0).view(1, 1, -1), kernel_size=2, stride=2).view(-1)
                        _S0_m_100 = F.avg_pool1d(_S0_m_ft.sum(dim=0).view(1, 1, -1), kernel_size=2, stride=2).view(-1)
                        pan_m_100 = _S1_m_100 / (_S0_m_100 + 1e-14)
                        pm_a = pan_m_100[pan_act_100_t]
                        po_a = pan_orig_100_t[pan_act_100_t]
                        pm_c = pm_a - pm_a.mean()
                        po_c = po_a - po_a.mean()
                        pan_r = (pm_c * po_c).sum() / (torch.norm(pm_c) * torch.norm(po_c) + 1e-8)
                        pen_stokes_s1 = pen_stokes_s1 + 6.0 * (F.relu(0.75 - pan_r) ** 2) + 2.5 * (pm_a - po_a).abs().mean()
                loss_stereo_side = (
                    18.0 * (mix_side_tot_sh - orig_side_tot_sh).abs()
                    # REDUCTION_OK: axis=5_stereo_width_bands | risk=single_band_offset | preserved=pen_sub_side_and_bandwise_side5_logged
                    + 24.0 * (mix_side5_sh - orig_side5_sh).abs().mean()
                    + 0.55 * loss_bark_S_4s
                    # REDUCTION_OK: axis=regularization_over_M_stems | risk=none_L2_prior | preserved=per_stem_width_m_logged
                    + 0.40 * ((width_m - 1.0) ** 2).mean()
                    + pen_sub_side
                    + pen_stokes_s1
                )

            total_loss = (
                1.0 * loss_bark
                + 1.35 * loss_band
                + loss_harsh
                + 1.15 * loss_rms_4s
                + loss_rms_glob
                + loss_vtb
                + loss_h1_mix
                + loss_stem_anchor
                + loss_stereo_side
                + loss_reg
            )

            # Exact worst-case 4 s 6-band tilt & RMS arc readout
            with torch.no_grad():
                ba6 = band_act[:6]
                worst_b6 = float(band_delta_db[:6][ba6].abs().max().item()) if bool(ba6.any().item()) else 0.0
                worst_r4 = float(d_rms_abs.max().item()) if d_rms_abs.numel() > 0 else 0.0
            return total_loss, worst_b6, worst_r4, vtb_cur_val

        with torch.no_grad():
            l0, worst_band_before, worst_rms_before, vtb_before_db_val = _eval_loss_and_metrics()
            loss_before = float(l0.item())

        steps = max(1, int(n_steps))
        opt = torch.optim.Adam(params, lr=0.12)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.02)

        for _step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss, _wb, _wr, _vv = _eval_loss_and_metrics()
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()

        with torch.no_grad():
            lf, worst_band_after, worst_rms_after, vtb_after_db_val = _eval_loss_and_metrics()
            loss_after = float(lf.item())
            fader_db_f = (max_fad_f * torch.tanh(raw_fader)).detach()
            _th_eq_f = torch.tanh(raw_eq)
            eq_db_f = torch.where(_th_eq_f >= 0.0, eq_pos_max_m * _th_eq_f, eq_neg_max_m * _th_eq_f).detach()
            ride_db_f = (ride_max_m * torch.tanh(raw_ride)).detach()
            if (
                stereo_side_opt_active
                and stem_has_side_t is not None
                and stem_w_lo_t is not None
                and stem_w_hi_t is not None
                and w_init_logit_t is not None
            ):
                width_m_f = torch.where(
                    stem_has_side_t > 0.5,
                    stem_w_lo_t + (stem_w_hi_t - stem_w_lo_t) * torch.sigmoid(raw_width + w_init_logit_t),
                    torch.ones_like(raw_width),
                ).detach()
            else:
                width_m_f = torch.ones((M,), dtype=torch.float32, device=device)

            eq_f_all = torch.matmul(eq_db_f, W_freq_8.t())  # (M, n_f)
            A_mf_all = torch.pow(10.0, (fader_db_f.unsqueeze(1) + eq_f_all) * 0.05)  # (M, n_f)
            ride_t_all = torch.matmul(ride_db_f, W_time)  # (M, n_t)
            B_mt_all = torch.pow(10.0, ride_t_all * 0.05)  # (M, n_t)

            faders_dict = {mutable_keys[i]: round(float(fader_db_f[i].item()), 2) for i in range(M)}
            widths_dict = {mutable_keys[i]: round(float(width_m_f[i].item()), 3) for i in range(M)}
            eq_by_stem_dict = {
                mutable_keys[i]: [round(float(x), 2) for x in eq_db_f[i].cpu().numpy().tolist()]
                for i in range(M)
            }
            max_abs_eq_obs = float(eq_db_f.abs().max().item())
            max_abs_ride_obs = float(ride_db_f.abs().max().item())

        # Free optimization STFTs before streaming stereo reconstruction one stem at a time
        del Z_mut_r, Z_mut_i, Z_anc_r, Z_anc_i
        if Z_voc_r is not None:
            del Z_voc_r, Z_voc_i
        if Z_mut_Sr is not None:
            del Z_mut_Sr, Z_mut_Si, Z_anc_Sr, Z_anc_Si

        # Reconstruct ONLY mutable stems via clean stereo torch.istft (exact length, zero clicks!)
        with torch.no_grad():
            for m_idx, mk in enumerate(mutable_keys):
                orig_arr = stems_views[mk]
                stem_len = int(len(orig_arr))
                x2 = np.ascontiguousarray(orig_arr.T, dtype=np.float32)  # (2, stem_len)
                x2_t = torch.from_numpy(x2).to(device)
                torch.nan_to_num_(x2_t, nan=0.0, posinf=0.0, neginf=0.0)
                Z2 = _stft_torch(torch, x2_t, win, n_fft=_N_FFT, hop=_HOP)  # (2, n_f, n_t_stem)
                del x2_t
                # Apply static fader + gentle 8-band console EQ identically to L and R
                Z2 = Z2 * A_mf_all[m_idx].view(1, n_f, 1)
                # Apply band-limited (`>= 120 Hz`) stereo width scaling strictly in STFT Side domain (`< 100 Hz` untouched!)
                w_m_val = float(width_m_f[m_idx].item())
                if stereo_side_opt_active and w_band_mask_t is not None and abs(w_m_val - 1.0) > 1e-4:
                    _z_m = 0.5 * (Z2[0] + Z2[1])
                    _z_s = 0.5 * (Z2[0] - Z2[1]) * (1.0 + (w_m_val - 1.0) * w_band_mask_t)
                    Z2 = torch.stack([_z_m + _z_s, _z_m - _z_s], dim=0)
                y2 = _istft_torch(torch, Z2, win, length=stem_len, n_fft=_N_FFT, hop=_HOP)  # (2, stem_len)
                del Z2
                # Apply smooth 16 s section fader ride in time domain (C1 smooth, ZERO clicks!)
                b_samp = F.interpolate(
                    B_mt_all[m_idx].view(1, 1, -1), size=stem_len, mode="linear", align_corners=True
                ).view(1, -1)
                y2 = y2 * b_samp
                torch.nan_to_num_(y2, nan=0.0, posinf=0.0, neginf=0.0)
                out_m = y2.t().detach().cpu().numpy().astype(np.float64)
                del y2, b_samp
                updated_stems[mk] = out_m

        del A_mf_all, B_mt_all

    # Preserve exact original key order
    ordered_out = {k: updated_stems[k] for k in all_keys}
    opt_s = time.perf_counter() - t0_wall
    report: dict[str, Any] = {
        "applied": True,
        "device": str(device),
        "opt_s": round(opt_s, 3),
        "loss_before": round(loss_before, 4),
        "loss_after": round(loss_after, 4),
        "faders_db": faders_dict,
        "widths_by_stem": widths_dict,
        "stereo_side_opt_active": bool(stereo_side_opt_active),
        "orig_side_pct": round(orig_side_pct, 3),
        "max_abs_eq_db": round(max_abs_eq_obs, 2),
        "max_abs_ride_db": round(max_abs_ride_obs, 2),
        "worst_4s_band_before_db": round(worst_band_before, 2),
        "worst_4s_band_after_db": round(worst_band_after, 2),
        "worst_4s_rms_before_db": round(worst_rms_before, 2),
        "worst_4s_rms_after_db": round(worst_rms_after, 2),
        "mutable_keys": mutable_keys,
        "anchor_keys": effective_anchors,
        "eq_band_hz": [round(float(x), 1) for x in eq_band_hz],
        "eq_db_by_stem": eq_by_stem_dict,
        "vtb_ref_db": round(vtb_ref_db_val, 2) if vtb_ref_db_val is not None else None,
        "vtb_before_db": round(vtb_before_db_val, 2) if vtb_before_db_val is not None else None,
        "vtb_after_db": round(vtb_after_db_val, 2) if vtb_after_db_val is not None else None,
        "stem_drift_anchor_active": bool(has_stem_anchor),
        "n_anchored_ref_stems": int(len(sref_m_indices)),
    }
    return ordered_out, report
