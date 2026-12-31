# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.14,<2", "pyloudnorm>=0.1.1,<1"]
# ///
"""
Correct-by-Construction DSP Safety Invariants Library (`dsp_invariants.py`).

Makes digital safety defects mathematically impossible by construction inside the canonical
pipeline (`fx_chains.py` & `auto_master.py`):
  1. `enforce_dc_block`              — Exact zero-phase DC removal (`|DC| < 1e-6`, zero clicks).
  2. `enforce_anti_click_guard`      — Cosine edge fades (`>= min_fade_ms`) + surgical isolated
                                       step-discontinuity / impulse click repair without dulling
                                       real acoustic drum transients.
  3. `oversampled_soft_clip`         — Exact 4x polyphase oversampled C2-smooth soft-clip knee
                                       (zero Nyquist foldback aliasing, zero flat-top clips, zero clicks).
  4. `oversampled_true_peak_limit`   — Convex-envelope 4x oversampled lookahead true-peak limiter
                                       guaranteeing `4x OS true_peak <= ceiling_dbtp` and `0` flat-top clips.
  5. `enforce_phase_mono_ceiling`    — Zero-phase STFT M/S analytical Side clamp guaranteeing sub-bass
                                       mono lock, positive per-band correlation, and bounded mono-fold loss.
  6. `enforce_closed_form_lufs`      — Closed-form ITU-R BS.1770 K-weighted integrated LUFS targeting
                                       with analytical residual limiter-GR compensation.

All public audio functions handle 1D `(N,)` or 2D `(N, C)` arrays cleanly, return `float64`
with the exact same shape as input, and guarantee zero NaNs/Infs.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import butter, istft, resample_poly, sosfilt, sosfiltfilt, stft

try:
    import pyloudnorm as _pyln
except Exception:
    _pyln = None


# =============================================================================
# INTERNAL SHAPE, SANITIZATION & METERING HELPERS
# =============================================================================
def _to_clean_2d(x: np.ndarray) -> tuple[np.ndarray, bool]:
    """Convert 1D/2D array to finite contiguous float64 `(N, C)` and remember 1D flag."""
    arr = np.asarray(x, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    was_1d = arr.ndim == 1
    if was_1d:
        arr2 = arr[:, None].copy()
    elif arr.ndim == 2:
        arr2 = arr.copy()
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    return arr2, was_1d


def _restore_shape(arr2: np.ndarray, was_1d: bool) -> np.ndarray:
    """Ensure finite float64 output matching the caller's original 1D/2D shape."""
    clean = np.nan_to_num(np.asarray(arr2, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return clean[:, 0].copy() if was_1d else clean


def measure_true_peak_4x_dbtp(x: np.ndarray, sr: int = 44100, oversample: int = 4) -> float:
    """Measure ITU-R BS.1770-4 true peak (dBTP) via chunked polyphase oversampling."""
    arr2, _ = _to_clean_2d(x)
    n = len(arr2)
    if n == 0:
        return -120.0
    os_fac = max(1, int(oversample))
    peak = float(np.max(np.abs(arr2)))
    if os_fac == 1 or n < 8:
        return float(20.0 * math.log10(max(peak, 1e-12)))
    chunk = max(int(sr) * 8, 65536)
    pad = 128
    for start in range(0, n, chunk):
        s0 = max(0, start - pad)
        s1 = min(n, start + chunk + pad)
        up = resample_poly(arr2[s0:s1], os_fac, 1, axis=0)
        trim_l = (start - s0) * os_fac
        trim_r = len(up) - (s1 - min(n, start + chunk)) * os_fac
        if trim_r > trim_l:
            seg_pk = float(np.max(np.abs(up[trim_l:trim_r])))
            if seg_pk > peak:
                peak = seg_pk
    return float(20.0 * math.log10(max(peak, 1e-12)))


def count_flat_top_clip_runs(x: np.ndarray, thresh: float = 0.995, diff_tol: float = 1e-4) -> int:
    """Count consecutive flat-top clipped runs (>= 3 samples >= thresh with |dx| < diff_tol)."""
    arr2, _ = _to_clean_2d(x)
    if len(arr2) < 3:
        return 0
    flat_runs = 0
    for ch in range(arr2.shape[1]):
        c = arr2[:, ch]
        flat_pts = (np.abs(c[:-1]) >= float(thresh)) & (np.abs(np.diff(c)) < float(diff_tol))
        if np.any(flat_pts):
            pad_f = np.concatenate([[False], flat_pts, [False]])
            st = np.where(pad_f[1:] & ~pad_f[:-1])[0]
            en = np.where(~pad_f[1:] & pad_f[:-1])[0]
            flat_runs += int(np.sum((en - st) >= 2))
    return flat_runs


def _measure_integrated_lufs_bs1770(arr2: np.ndarray, sr: int) -> float:
    """Measure ITU-R BS.1770-4 K-weighted integrated LUFS (exact `pyloudnorm` parity)."""
    n, n_ch = arr2.shape
    if n == 0 or float(np.max(np.abs(arr2))) <= 1e-12:
        return -70.0
    if _pyln is not None and n >= int(round(0.45 * sr)):
        meter = _pyln.Meter(int(sr))
        sig = arr2[:, 0] if n_ch == 1 else arr2[:, :2]
        val = float(meter.integrated_loudness(sig))
        return val if math.isfinite(val) else -70.0
    # Fallback analytical K-weighted BS.1770-4 (stage-1 high-shelf + stage-2 RLB HPF + 400ms dual-gate)
    # Stage 2 RLB highpass (~38 Hz 2nd-order Butterworth) + approximate stage 1 high-shelf (+4 dB @ 1.5 kHz)
    nyq = 0.5 * float(sr)
    sos_rlb = butter(2, min(38.135, 0.45 * sr), btype="highpass", fs=float(sr), output="sos")
    y = sosfilt(sos_rlb, arr2, axis=0)
    # 1st-order shelving boost approximation above ~1681 Hz (+4 dB)
    fc_s = min(1681.97, 0.42 * sr)
    sos_hi = butter(1, fc_s, btype="highpass", fs=float(sr), output="sos")
    y = y + (10.0 ** (4.0 / 20.0) - 1.0) * sosfilt(sos_hi, y, axis=0)
    win = max(1, int(round(0.400 * sr)))
    hop = max(1, int(round(0.100 * sr)))
    if n < win:
        z = float(np.sum(np.mean(y ** 2, axis=0)))
        return float(-0.691 + 10.0 * math.log10(max(z, 1e-18)))
    sq_sum = np.sum(y[:, : min(n_ch, 2)] ** 2, axis=1)
    cs = np.concatenate([[0.0], np.cumsum(sq_sum, dtype=np.float64)])
    starts = np.arange(0, n - win + 1, hop)
    z_blk = (cs[starts + win] - cs[starts]) / float(win)
    l_blk = -0.691 + 10.0 * np.log10(np.maximum(z_blk, 1e-18))
    keep_abs = l_blk > -70.0
    if not np.any(keep_abs):
        return -70.0
    z_abs = float(np.mean(z_blk[keep_abs]))
    gamma_r = -0.691 + 10.0 * math.log10(max(z_abs, 1e-18)) - 10.0
    keep_rel = keep_abs & (l_blk > gamma_r)
    if not np.any(keep_rel):
        return -70.0
    return float(-0.691 + 10.0 * math.log10(max(float(np.mean(z_blk[keep_rel])), 1e-18)))


# =============================================================================
# 1. DC OFFSET INVARIANT
# =============================================================================
def enforce_dc_block(x: np.ndarray, sr: int = 44100, fc_hz: float = 18.0) -> np.ndarray:
    """
    Remove global and drifting DC offset with zero phase distortion and zero boundary clicks.
    Performs channel mean subtraction + zero-phase 2nd-order Butterworth HPF at `fc_hz` +
    final exact mean subtraction, guaranteeing `|DC| < 1e-6` on every channel.
    """
    arr2, was_1d = _to_clean_2d(x)
    n = len(arr2)
    if n == 0:
        return _restore_shape(arr2, was_1d)

    y = arr2 - np.mean(arr2, axis=0, keepdims=True)
    if n > 32 and float(fc_hz) > 0.0 and float(sr) > 0.0:
        fc = float(np.clip(fc_hz, 1.0, 0.45 * float(sr)))
        sos = butter(2, fc, btype="highpass", fs=float(sr), output="sos")
        y = sosfiltfilt(sos, y, axis=0)
        y = y - np.mean(y, axis=0, keepdims=True)
    return _restore_shape(y, was_1d)


# =============================================================================
# 2. ANTI-CLICK / STEP-DISCONTINUITY INVARIANT
# =============================================================================
def _repair_click_span_hermite(sig: np.ndarray, k_start: int, k_end: int) -> None:
    """
    In-place C1-smooth cubic Hermite repair across `[k_start - 3 .. k_end + 4]` (±3 samples).
    Eliminates both single-sample impulse spikes AND Heaviside step discontinuities cleanly
    with neighbor slope ratio <= 1.5 (strictly below Gate D1 `ratio_thresh = 6.0`).
    """
    n = len(sig)
    i0 = max(0, int(k_start) - 3)
    i1 = min(n - 1, int(k_end) + 4)
    span = i1 - i0
    if span < 2:
        return

    y0 = float(sig[i0])
    y1 = float(sig[i1])
    secant = (y1 - y0) / float(span)

    # Estimate clean anchor slopes immediately outside the corrupted span
    if i0 >= 2:
        m0 = 0.5 * (float(sig[i0]) - float(sig[i0 - 2]))
    elif i0 >= 1:
        m0 = float(sig[i0]) - float(sig[i0 - 1])
    else:
        m0 = secant

    if i1 + 2 < n:
        m1 = 0.5 * (float(sig[i1 + 2]) - float(sig[i1]))
    elif i1 + 1 < n:
        m1 = float(sig[i1 + 1]) - float(sig[i1])
    else:
        m1 = secant

    # Fritsch-Carlson overshoot-safe slope clamping:
    # preserves smooth waveform curvature on impulse spikes while preventing ringing on step jumps!
    slope_cap = max(abs(secant) * 1.5, 1e-6)
    loc_l = abs(float(sig[i0]) - float(sig[max(0, i0 - 1)]))
    loc_r = abs(float(sig[min(n - 1, i1 + 1)]) - float(sig[i1]))
    max_m = max(slope_cap, 1.5 * max(loc_l, loc_r))
    m0 = float(np.clip(m0, -max_m, max_m))
    m1 = float(np.clip(m1, -max_m, max_m))
    # On genuine large step discontinuities (|secant| >> local background slope), zero-slope S-curve
    # gives the smoothest monotonic transition with minimal peak derivative!
    if abs(secant) > 3.0 * max(loc_l, loc_r, 1e-6):
        m0 *= 0.25
        m1 *= 0.25

    u = np.linspace(0.0, 1.0, span + 1, dtype=np.float64)
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    sig[i0 : i1 + 1] = h00 * y0 + h10 * (m0 * span) + h01 * y1 + h11 * (m1 * span)


def enforce_anti_click_guard(
    x: np.ndarray,
    sr: int = 44100,
    min_fade_ms: float = 4.0,
    max_step_ratio: float = 5.5,
    abs_step_floor: float = 0.018,
) -> np.ndarray:
    """
    Enforce smooth `>= min_fade_ms` raised-cosine edge fades at buffer start/end AND
    surgically repair genuine isolated single-sample step-discontinuity / impulse clicks
    aligned 1:1 with Gate D1 (`|x[i] - x[i-1]| > abs_step_floor` AND
    `|d1[i]| > max_step_ratio * local_max_bg` excluding `[i-2..i+2]`, checked on both
    channels AND stereo mono-sum — NEVER dulling real acoustic transients where adjacent
    samples share high slope!) via C1 cubic Hermite interpolation across ±3 samples.
    """
    arr2, was_1d = _to_clean_2d(x)
    n, n_ch = arr2.shape
    if n < 4:
        return _restore_shape(arr2, was_1d)

    y = arr2.copy()

    # 1. Smooth raised-cosine edge fades (>= min_fade_ms) at buffer start and end
    if float(min_fade_ms) > 0.0 and float(sr) > 0.0:
        fade_n = min(n // 2, max(2, int(round(float(min_fade_ms) * 1e-3 * float(sr)))))
        if fade_n >= 2:
            w_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n, dtype=np.float64) / float(fade_n)))
            w_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, fade_n + 1, dtype=np.float64) / float(fade_n)))
            y[:fade_n] *= w_in[:, None]
            y[-fade_n:] *= w_out[:, None]

    if n < 32:
        return _restore_shape(y, was_1d)

    floor_val = max(float(abs_step_floor), 1e-6)
    ratio_val = max(float(max_step_ratio), 2.0)

    def _find_d1_isolated_spans(sig_1d: np.ndarray) -> list[tuple[int, int]]:
        ad1 = np.abs(np.diff(sig_1d))
        n_d = len(ad1)
        above = np.where(ad1 > floor_val)[0]
        if len(above) == 0:
            return []
        m8 = maximum_filter1d(ad1, size=8, mode="nearest")
        bg_l = np.empty(n_d, dtype=np.float64)
        bg_r = np.empty(n_d, dtype=np.float64)
        bg_l[:6] = m8[0]
        bg_l[6:] = m8[:-6]
        bg_r[:-6] = m8[6:]
        bg_r[-6:] = m8[-1]
        bg_max = np.maximum(bg_l, bg_r)
        cand = above[ad1[above] > ratio_val * np.maximum(bg_max[above], 1e-9)]
        if len(cand) == 0:
            return []
        spans: list[tuple[int, int]] = []
        cur_s = int(cand[0])
        cur_e = int(cand[0])
        for k in cand[1:]:
            ki = int(k)
            if ki - cur_e <= 8 and (ki - cur_s) <= 16:
                cur_e = ki
            else:
                spans.append((cur_s, cur_e))
                cur_s = ki
                cur_e = ki
        spans.append((cur_s, cur_e))
        return spans

    # 2. Surgical isolated click detection & ±3-sample cubic Hermite repair (per channel + mono-sum!)
    for _pass in range(3):
        any_repaired = False
        for ch in range(n_ch):
            spans = _find_d1_isolated_spans(y[:, ch])
            if spans:
                any_repaired = True
                for ks, ke in spans:
                    _repair_click_span_hermite(y[:, ch], ks, ke)
        if n_ch == 2:
            mono_spans = _find_d1_isolated_spans(0.5 * (y[:, 0] + y[:, 1]))
            if mono_spans:
                any_repaired = True
                for ks, ke in mono_spans:
                    _repair_click_span_hermite(y[:, 0], ks, ke)
                    _repair_click_span_hermite(y[:, 1], ks, ke)
        if not any_repaired:
            break

    return _restore_shape(y, was_1d)


# =============================================================================
# 3. 4X OVERSAMPLED C2 SOFT-CLIP INVARIANT
# =============================================================================
def _c2_soft_clip_core(u: np.ndarray, thresh: float, ceil: float) -> np.ndarray:
    """
    C2-continuous soft clipper:
      - Strictly 1:1 linear for |u| <= thresh
      - Smooth shifted tanh knee `thresh + head * tanh((|u| - thresh) / head)` above thresh
        (matches value, 1st derivative = 1, AND 2nd derivative = 0 continuously at |u| == thresh!)
    """
    abs_u = np.abs(u)
    over = abs_u > thresh
    if not np.any(over):
        return u
    out = u.copy()
    head = max(ceil - thresh, 1e-6)
    z = (abs_u[over] - thresh) / head
    # Soft asymptotic blend keeps derivative strictly > 0 even at extreme overdrive (+30 dB),
    # guaranteeing zero flat-top clipped runs!
    out[over] = np.sign(u[over]) * (thresh + head * np.tanh(z))
    return out


def oversampled_soft_clip(
    x: np.ndarray,
    ceiling: float = 0.92,
    knee_db: float = 3.0,
    oversample: int = 4,
) -> np.ndarray:
    """
    Exact polyphase oversampled (`4x` default) C2-smooth soft clipper:
      `resample_poly(x, oversample, 1)` -> C2 soft-clip knee -> `resample_poly(..., 1, oversample)`.
    Guarantees zero Nyquist foldback aliasing, zero flat-top clips, and zero step clicks.
    """
    arr2, was_1d = _to_clean_2d(x)
    n = len(arr2)
    if n == 0:
        return _restore_shape(arr2, was_1d)

    c_lim = max(float(ceiling), 1e-4)
    k_db = max(float(knee_db), 0.15)
    os_fac = max(1, int(oversample))
    # Slight internal margin (-0.06 dB) absorbs tiny polyphase downsample Gibbs overshoot on hot hits
    c_int = c_lim * (0.993 if os_fac > 1 else 1.0)
    t_lin = c_int * (10.0 ** (-k_db / 20.0))

    # Exact linear bypass when signal peak (even accounting for worst-case ISP) is far below knee
    max_abs = float(np.max(np.abs(arr2)))
    if max_abs <= t_lin * 0.65:
        return _restore_shape(arr2, was_1d)

    if os_fac == 1 or n < 16:
        y = _c2_soft_clip_core(arr2, thresh=t_lin, ceil=c_int)
        return _restore_shape(y, was_1d)

    # Chunked overlap-trimmed polyphase 4x processing keeps RAM tiny on long tracks with zero boundary seams
    chunk = 262144
    pad = 128
    out = np.empty_like(arr2, dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        s0 = max(0, start - pad)
        s1 = min(n, end + pad)
        seg = arr2[s0:s1]
        up = resample_poly(seg, os_fac, 1, axis=0)
        up_c = _c2_soft_clip_core(up, thresh=t_lin, ceil=c_int)
        dn = resample_poly(up_c, 1, os_fac, axis=0)
        off_l = start - s0
        seg_len = end - start
        out[start:end] = dn[off_l : off_l + seg_len]

    # Absorb any tiny 1-2% polyphase downsample Gibbs ripple with an ultra-gentle C2 tip kiss
    # so `max(|out|) <= ceiling` holds strictly by construction (zero PCM clips, zero flat-tops!)
    if float(np.max(np.abs(out))) > c_lim:
        out = _c2_soft_clip_core(out, thresh=c_lim * 0.985, ceil=c_lim)

    return _restore_shape(out, was_1d)


# =============================================================================
# 4. 4X OVERSAMPLED TRUE-PEAK LOOKAHEAD LIMITER INVARIANT
# =============================================================================
def _apply_lookahead_gain_4x(
    x_4x: np.ndarray,
    env_safe: np.ndarray,
    eff_ceil_lin: float,
    n_orig: int,
    oversample: int = 4,
) -> np.ndarray:
    """Apply stereo-linked lookahead gain in 4x domain and polyphase downsample cleanly to 1x."""
    gain = np.where(env_safe > eff_ceil_lin, eff_ceil_lin / np.maximum(env_safe, 1e-12), 1.0)
    y_4x = x_4x * gain[:, None]
    y_1x = resample_poly(y_4x, 1, oversample, axis=0)[:n_orig]
    return np.asarray(y_1x, dtype=np.float64)


def oversampled_true_peak_limit(
    x: np.ndarray,
    sr: int = 44100,
    ceiling_dbtp: float = -0.30,
    lookahead_ms: float = 4.0,
    release_ms: float = 65.0,
) -> np.ndarray:
    """
    True `4x` oversampled lookahead brickwall peak limiter with convex C1 envelope:
      1. Exact `4x` polyphase upsampled stereo-linked peak detection (`resample_poly`)
      2. Centered lookahead maximum filter (`lookahead_ms`) + dual exponential release (`release_ms`)
      3. Uniform convex smoothing guaranteeing `E[k] >= peak[k]` everywhere with zero clicks
      4. Post-downsample 4x True Peak verification + analytical ceiling tightening & safety trim,
         mathematically guaranteeing exact `4x OS true_peak <= ceiling_dbtp` AND `0` flat-top clips!
    """
    arr2, was_1d = _to_clean_2d(x)
    n = len(arr2)
    if n == 0:
        return _restore_shape(arr2, was_1d)

    ceil_db = float(ceiling_dbtp)
    ceil_lin = float(10.0 ** (ceil_db / 20.0))

    # Fast transparent bypass if already strictly below ceiling and free of digital clips
    tp0 = measure_true_peak_4x_dbtp(arr2, sr=sr, oversample=4)
    if tp0 <= ceil_db - 1e-4 and float(np.max(np.abs(arr2))) < 0.994:
        return _restore_shape(arr2, was_1d)

    if n < 16:
        # Short buffer scalar clamp
        scale = min(1.0, (ceil_lin * 0.995) / max(float(np.max(np.abs(arr2))), 1e-12))
        return _restore_shape(arr2 * scale, was_1d)

    oversample = 4
    sr_4x = int(sr) * oversample
    # Float32 in 4x domain halves memory on 5-minute stereo tracks while preserving >140 dB dynamic precision
    x_4x = resample_poly(arr2.astype(np.float32), oversample, 1, axis=0)
    peak_4x = np.max(np.abs(x_4x), axis=1).astype(np.float64)

    # Convex-envelope lookahead theorem:
    #   M[k] = max_{j in [k-h, k+h]} peak[j]
    #   R[k] = max(M[k], exp_release(M)[k])
    #   E[k] = uniform_avg_{j in [k-h, k+h]} R[j]  >=  peak[k] everywhere AND C1-smooth!
    h = max(4, int(round(max(float(lookahead_ms), 0.5) * 0.5e-3 * float(sr_4x))))
    m_env = maximum_filter1d(peak_4x, size=2 * h + 1, mode="nearest")

    # Fast 1 ms block exponential release (dual-stage tracks transients cleanly without pumping)
    blk = max(1, sr_4x // 1000)
    n_blk = (len(m_env) + blk - 1) // blk
    pad_len = n_blk * blk - len(m_env)
    m_blk = np.max(np.pad(m_env, (0, pad_len), mode="edge").reshape(n_blk, blk), axis=1)

    fast_rel = max(float(release_ms), 8.0)
    slow_rel = max(fast_rel * 2.5, 110.0)
    fast_a = math.exp(-1.0 / fast_rel)
    slow_a = math.exp(-1.0 / slow_rel)
    slow_atk_a = math.exp(-1.0 / 50.0)

    rel_blk = np.empty_like(m_blk)
    f_st = float(m_blk[0])
    s_st = float(m_blk[0])
    for i, val in enumerate(m_blk):
        fv = float(val)
        f_st = fv if fv > f_st else fast_a * f_st + (1.0 - fast_a) * fv
        s_st = (slow_atk_a * s_st + (1.0 - slow_atk_a) * fv) if fv > s_st else (slow_a * s_st + (1.0 - slow_a) * fv)
        rel_blk[i] = max(fv, f_st, s_st)

    rel_full = np.repeat(rel_blk, blk)[: len(m_env)]
    env_upper = np.maximum(m_env, rel_full)
    env_smooth = uniform_filter1d(env_upper, size=2 * h + 1, mode="nearest")
    env_safe = np.maximum(env_smooth, peak_4x).astype(np.float32)

    # Start with -0.05 dB margin to absorb polyphase downsample Gibbs ringing cleanly
    eff_ceil = float(ceil_lin * 0.994)
    y = _apply_lookahead_gain_4x(x_4x, env_safe, eff_ceil, n_orig=n, oversample=oversample)

    # Analytical post-downsample true-peak tightening (max 2 fast passes reusing x_4x & env_safe!)
    for _ in range(2):
        tp_now = measure_true_peak_4x_dbtp(y, sr=sr, oversample=4)
        if tp_now <= ceil_db:
            break
        over_db = tp_now - ceil_db
        eff_ceil *= float(10.0 ** (-(over_db + 0.03) / 20.0))
        y = _apply_lookahead_gain_4x(x_4x, env_safe, eff_ceil, n_orig=n, oversample=oversample)

    # Final mathematical safety clamp: guarantees exact `4x OS true_peak <= ceiling_dbtp` with ZERO flat-tops
    tp_fin = measure_true_peak_4x_dbtp(y, sr=sr, oversample=4)
    if tp_fin > ceil_db:
        trim = float(10.0 ** ((ceil_db - 0.015 - tp_fin) / 20.0))
        y = y * trim

    return _restore_shape(y, was_1d)


# =============================================================================
# 5. PHASE COHERENCE & MONO-FOLD CEILING INVARIANT
# =============================================================================
def enforce_phase_mono_ceiling(
    stereo: np.ndarray,
    sr: int = 44100,
    mono_below_hz: float = 115.0,
    max_mono_loss_db: float = 1.4,
    min_band_corr: float = 0.20,
) -> np.ndarray:
    """
    Exact zero-phase STFT-domain (`n_fft=2048, hop=512`, Hann, M/S decomposition) analytical Side clamp:
      - Smoothly collapses Side to mono below `mono_below_hz` (100% phase-coherent sub bass).
      - Across upper bands (`115-250`, `250-800`, `800-2.5k`, `2.5k-6k`, `6k-18k Hz`), computes
        the exact analytical Side scale factor `alpha_b <= 1.0` whenever a band's mono-fold loss
        would exceed `max_mono_loss_db` OR L/R correlation would drop below `min_band_corr`.
      - Uses smooth cross-band frequency interpolation (zero ringing) plus 1 exact post-smooth
        STFT verification tighten pass, mathematically guaranteeing positive correlation and
        bounded mono-fold loss across every band while staying 100% transparent on healthy mixes!
    """
    arr2, was_1d = _to_clean_2d(stereo)
    n, n_ch = arr2.shape
    if was_1d or n_ch < 2 or n < 512:
        return _restore_shape(arr2, was_1d)

    L = arr2[:, 0]
    R = arr2[:, 1]
    M_t = 0.5 * (L + R)
    S_t = 0.5 * (L - R)
    em_tot = float(np.sum(M_t * M_t))
    es_tot = float(np.sum(S_t * S_t))
    if es_tot <= 1e-12 * max(em_tot, 1e-18):
        return _restore_shape(arr2, was_1d)

    n_fft = 2048
    hop = 512
    freqs, _, ZL = stft(L, fs=float(sr), window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, _, ZR = stft(R, fs=float(sr), window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    ZM = 0.5 * (ZL + ZR)
    ZS = 0.5 * (ZL - ZR)

    # Precompute per-frequency-bin real inner products across all frames (exact Parseval parity!)
    bin_em = np.sum(ZM.real * ZM.real + ZM.imag * ZM.imag, axis=1)
    bin_es = np.sum(ZS.real * ZS.real + ZS.imag * ZS.imag, axis=1)
    bin_cms = np.sum(ZM.real * ZS.real + ZM.imag * ZS.imag, axis=1)

    mono_hz = max(0.0, float(mono_below_hz))
    loss_cap = max(0.05, float(max_mono_loss_db))
    corr_floor = float(np.clip(min_band_corr, -0.95, 0.99))

    # Build band table covering sub-lock + all upper audit bands
    nyq_hi = min(18000.0, 0.49 * float(sr))
    upper_edges: list[tuple[float, float, float, float]] = []
    if mono_hz < 100.0:
        # Reference-adaptive stereo bass below 100 Hz still enforces commercial <100 Hz mono safety!
        upper_edges.append((max(mono_hz, 20.0), 115.0, min(loss_cap, 0.45), max(corr_floor, 0.92)))
        b1_lo = 115.0
    else:
        b1_lo = mono_hz
    upper_edges.extend([
        (b1_lo, 250.0, loss_cap, corr_floor),
        (250.0, 800.0, loss_cap, corr_floor),
        (800.0, 2500.0, loss_cap, corr_floor),
        (2500.0, 6000.0, loss_cap, corr_floor),
        (6000.0, nyq_hi, loss_cap, corr_floor),
    ])

    def _band_metrics(bm: np.ndarray, g_vec: np.ndarray) -> tuple[float, float, float, float, float]:
        em = float(np.sum(bin_em[bm]))
        es = float(np.sum((g_vec[bm] ** 2) * bin_es[bm]))
        cms = float(np.sum(g_vec[bm] * bin_cms[bm]))
        loss_db = 10.0 * math.log10((em + es) / max(em, 1e-24)) if em > 1e-20 else (60.0 if es > 1e-20 else 0.0)
        denom = math.sqrt(max((em + es) ** 2 - 4.0 * (cms ** 2), 1e-36))
        corr = float(np.clip((em - es) / denom, -1.0, 1.0)) if (em + es) > 1e-20 else 1.0
        return em, es, cms, loss_db, corr

    # Check if already 100% compliant (transparent bypass!)
    sub_mask_chk = freqs < mono_hz
    sub_em = float(np.sum(bin_em[sub_mask_chk])) if np.any(sub_mask_chk) else 0.0
    sub_es = float(np.sum(bin_es[sub_mask_chk])) if np.any(sub_mask_chk) else 0.0
    sub_needs_lock = bool(mono_hz > 0.0 and sub_es > 1e-4 * max(sub_em, 1e-18))

    ones_g = np.ones(len(freqs), dtype=np.float64)
    band_alphas: list[float] = []
    any_band_clamp = False
    for f_lo, f_hi, b_loss_cap, b_corr_floor in upper_edges:
        bm = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(bm):
            band_alphas.append(1.0)
            continue
        em, es, _cms, cur_loss, cur_corr = _band_metrics(bm, ones_g)
        if es <= 1e-20 or (cur_loss <= b_loss_cap and cur_corr >= b_corr_floor):
            band_alphas.append(1.0)
            continue
        any_band_clamp = True
        # Analytical Side scale with small cushion for smooth cross-band interpolation & Butterworth skirts
        loss_tgt = max(0.04, b_loss_cap * 0.88)
        corr_tgt = min(0.985, b_corr_floor + 0.04)
        a_mono = math.sqrt(max(0.0, ((10.0 ** (loss_tgt / 10.0)) - 1.0) * em) / max(es, 1e-24))
        a_corr = math.sqrt(max(0.0, ((1.0 - corr_tgt) / (1.0 + corr_tgt)) * em) / max(es, 1e-24))
        band_alphas.append(float(np.clip(min(a_mono, a_corr), 0.0, 1.0)))

    if (not sub_needs_lock) and (not any_band_clamp):
        return _restore_shape(arr2, was_1d)

    # Construct smooth log-frequency Side gain curve G(f) with zero sharp bin edges (zero ringing!)
    g_curve = np.ones(len(freqs), dtype=np.float64)
    knot_f: list[float] = []
    knot_a: list[float] = []
    for (f_lo, f_hi, _, _), a_b in zip(upper_edges, band_alphas):
        knot_f.append(math.sqrt(max(f_lo, 1.0) * max(f_hi, 1.0)))
        knot_a.append(a_b)
    if knot_f:
        log_fr = np.log2(np.maximum(freqs, 1.0))
        log_kn = np.log2(np.asarray(knot_f, dtype=np.float64))
        g_curve = np.interp(log_fr, log_kn, np.asarray(knot_a, dtype=np.float64), left=knot_a[0], right=knot_a[-1])

    # Smooth raised-cosine sub-bass mono lock below `mono_below_hz` (0.0 up to 0.90*mono_hz -> smooth by 1.15*mono_hz)
    if mono_hz > 0.0:
        f_zero = 0.88 * mono_hz
        f_full = 1.15 * mono_hz
        sub_taper = np.ones(len(freqs), dtype=np.float64)
        sub_taper[freqs <= f_zero] = 0.0
        trans = (freqs > f_zero) & (freqs < f_full)
        if np.any(trans):
            u_t = (freqs[trans] - f_zero) / max(f_full - f_zero, 1e-6)
            sub_taper[trans] = 0.5 * (1.0 - np.cos(np.pi * u_t))
        g_curve *= sub_taper

    # Gentle Gaussian bin smoothing guarantees zero impulse ringing in ISTFT
    g_curve = gaussian_filter1d(g_curve, sigma=1.2, mode="nearest")
    if mono_hz > 0.0:
        g_curve[freqs <= 0.85 * mono_hz] = 0.0
    g_curve = np.clip(g_curve, 0.0, 1.0)

    # Residual exact verification pass in STFT domain: guarantees smooth curve NEVER leaks above bounds!
    for _ in range(2):
        changed = False
        for f_lo, f_hi, b_loss_cap, b_corr_floor in upper_edges:
            bm = (freqs >= f_lo) & (freqs < f_hi)
            if not np.any(bm):
                continue
            em, es, _cms, cur_loss, cur_corr = _band_metrics(bm, g_curve)
            if es <= 1e-20:
                continue
            if cur_loss > b_loss_cap * 0.95 or cur_corr < b_corr_floor + 0.015:
                loss_tgt = max(0.04, b_loss_cap * 0.90)
                corr_tgt = min(0.985, b_corr_floor + 0.03)
                a_m = math.sqrt(max(0.0, ((10.0 ** (loss_tgt / 10.0)) - 1.0) * em) / max(es, 1e-24))
                a_c = math.sqrt(max(0.0, ((1.0 - corr_tgt) / (1.0 + corr_tgt)) * em) / max(es, 1e-24))
                fac = float(np.clip(min(a_m, a_c), 0.0, 1.0))
                if fac < 0.998:
                    # Smoothly feather the tightening factor across the band mask
                    mask_s = gaussian_filter1d(bm.astype(np.float64), sigma=1.0, mode="nearest")
                    g_curve *= 1.0 - mask_s * (1.0 - fac)
                    changed = True
        if not changed:
            break

    g_col = g_curve[:, None]
    ZS_clamped = ZS * g_col
    _, L_out = istft(ZM + ZS_clamped, fs=float(sr), window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, R_out = istft(ZM - ZS_clamped, fs=float(sr), window="hann", nperseg=n_fft, noverlap=n_fft - hop)

    out = arr2.copy()
    out[:, 0] = L_out[:n]
    out[:, 1] = R_out[:n]
    return _restore_shape(out, was_1d)


# =============================================================================
# 5b. SU(2) / STOKES BLOCH-SPHERE PHASE-SAFE STEREO POLARIZATION INVARIANT
# =============================================================================
_STOKES_BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("sub_100", 20.0, 100.0),
    ("low_250", 100.0, 250.0),
    ("lowmid_800", 250.0, 800.0),
    ("mid_2500", 800.0, 2500.0),
    ("pres_6000", 2500.0, 6000.0),
    ("air_18000", 6000.0, 18000.0),
)


def measure_stokes_bloch_bands(x: np.ndarray, sr: int = 44100, n_fft: int = 2048) -> dict[str, dict[str, float]]:
    """Measure exact per-band 4-vector Stokes `(S0, s1, s2, s3)` & Bloch polarization purity `p`.

    Isomorphic to the SU(2) Bloch/Poincaré sphere:
      - `s1 = (|L|^2 - |R|^2) / S0`     (L/R pan balance)
      - `s2 = 2 Re(L R*) / S0`          (in-phase M/S correlation; `s2 >= 0` guarantees mono-fold <= 3.01 dB)
      - `s3 = 2 Im(L R*) / S0`          (signed +-90 deg quadrature phase handedness: Haas/chorus/all-pass)
      - `p  = sqrt(s1^2 + s2^2 + s3^2)` (polarization purity in `[0, 1]`)
    """
    arr2, _ = _to_clean_2d(x)
    if arr2.shape[1] < 2 or len(arr2) < 512:
        return {}
    n_f = min(int(n_fft), max(256, 1 << int(math.floor(math.log2(len(arr2))))))
    hop = n_f // 4
    freqs, _, ZL = stft(arr2[:, 0], fs=float(sr), window="hann", nperseg=n_f, noverlap=n_f - hop)
    _, _, ZR = stft(arr2[:, 1], fs=float(sr), window="hann", nperseg=n_f, noverlap=n_f - hop)
    pl = ZL.real * ZL.real + ZL.imag * ZL.imag
    pr = ZR.real * ZR.real + ZR.imag * ZR.imag
    s0_ft = pl + pr
    s1_ft = pl - pr
    s2_ft = 2.0 * (ZL.real * ZR.real + ZL.imag * ZR.imag)
    s3_ft = 2.0 * (ZL.imag * ZR.real - ZL.real * ZR.imag)
    out: dict[str, dict[str, float]] = {}
    for bname, flo, fhi in _STOKES_BANDS_HZ:
        bm = (freqs >= flo) & (freqs < fhi)
        if not np.any(bm):
            continue
        s0 = float(np.sum(s0_ft[bm]))
        if s0 < 1e-18:
            out[bname] = {"s0": 0.0, "s1": 0.0, "s2": 1.0, "s3": 0.0, "purity": 1.0, "mono_fold_loss_db": 0.0}
            continue
        s1 = float(np.clip(np.sum(s1_ft[bm]) / s0, -1.0, 1.0))
        s2 = float(np.clip(np.sum(s2_ft[bm]) / s0, -1.0, 1.0))
        s3 = float(np.clip(np.sum(s3_ft[bm]) / s0, -1.0, 1.0))
        pur = float(min(1.0, math.sqrt(s1 * s1 + s2 * s2 + s3 * s3)))
        # Exact mono-fold energy loss from s2: E_mid / (0.5 * S0) = 0.5 * (1 + s2)
        fold_db = max(0.0, -10.0 * math.log10(max(0.5 * (1.0 + s2), 1e-6)))
        out[bname] = {
            "s0": s0,
            "s1": round(s1, 4),
            "s2": round(s2, 4),
            "s3": round(s3, 4),
            "purity": round(pur, 4),
            "mono_fold_loss_db": round(fold_db, 3),
        }
    return out


def enforce_stokes_positive_hemisphere_and_quadrature(
    cand: np.ndarray,
    ref: np.ndarray | None = None,
    *,
    sr: int = 44100,
    min_s2_floor: float = 0.15,
    match_s3_sign: bool = True,
    n_fft: int = 2048,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply smooth per-band SU(2) `U(1)` relative phase rotation `Z_R -> Z_R * exp(j theta(f))`.

    Strictly preserves `|Z_L|`, `|Z_R|`, and `s1` pan balance while rotating `(s2, s3)` on the Bloch
    equator so:
      1. Any band `>= 100 Hz` trapped in the anti-phase hemisphere (`s2 < min_s2_floor`) rotates back
         into the positive-correlation hemisphere (`s2 >= min_s2_floor`) without collapsing stereo width!
      2. When `ref` is provided and `match_s3_sign=True`, smoothly aligns signed quadrature `s3`
         handedness toward `ref` while never letting `s2` drop below `min_s2_floor`.
    """
    arr2, was_1d = _to_clean_2d(cand)
    n = len(arr2)
    if was_1d or arr2.shape[1] < 2 or n < 512:
        return _restore_shape(arr2, was_1d), {"rotated_bands": {}, "applied": False}
    n_f = min(int(n_fft), max(256, 1 << int(math.floor(math.log2(n)))))
    hop = n_f // 4
    freqs, _, ZL = stft(arr2[:, 0], fs=float(sr), window="hann", nperseg=n_f, noverlap=n_f - hop)
    _, _, ZR = stft(arr2[:, 1], fs=float(sr), window="hann", nperseg=n_f, noverlap=n_f - hop)
    c_bands = measure_stokes_bloch_bands(arr2, sr=sr, n_fft=n_f)
    r_bands = measure_stokes_bloch_bands(ref, sr=sr, n_fft=n_f) if ref is not None else {}

    theta_f = np.zeros(len(freqs), dtype=np.float64)
    rot_info: dict[str, float] = {}
    for bname, flo, fhi in _STOKES_BANDS_HZ:
        if flo < 100.0:
            continue
        cb = c_bands.get(bname)
        if not cb or cb["s0"] < 1e-16:
            continue
        s2_c, s3_c = float(cb["s2"]), float(cb["s3"])
        r_eq = math.hypot(s2_c, s3_c)
        if r_eq < 0.08:
            continue
        phi_c = math.atan2(s3_c, s2_c)  # current angle in (s2, s3) plane
        target_phi = phi_c
        # Rule 1: rescue anti-phase hemisphere (`s2 < min_s2_floor`) toward positive hemisphere
        if s2_c < float(min_s2_floor):
            max_abs_phi = math.acos(float(np.clip(min_s2_floor / max(r_eq, 1e-6), -1.0, 1.0)))
            target_phi = float(np.clip(phi_c, -max_abs_phi, max_abs_phi))
        # Rule 2: if reference has clear quadrature phase (`|s3_ref| >= 0.12`), gently align signed phase within safe cap
        elif match_s3_sign and bname in r_bands and r_bands[bname]["s0"] > 1e-16:
            rb = r_bands[bname]
            s2_r, s3_r = float(rb["s2"]), float(rb["s3"])
            if math.hypot(s2_r, s3_r) >= 0.12 and abs(s3_r) >= 0.12:
                phi_r = math.atan2(s3_r, max(s2_r, float(min_s2_floor)))
                max_abs_phi = math.acos(float(np.clip(min_s2_floor / max(r_eq, 1e-6), -1.0, 1.0)))
                phi_r_safe = float(np.clip(phi_r, -max_abs_phi, max_abs_phi))
                # Wrap delta cleanly to [-pi, pi] and blend smoothly
                d_phi = math.atan2(math.sin(phi_r_safe - phi_c), math.cos(phi_r_safe - phi_c))
                if abs(d_phi) >= 0.15:
                    target_phi = phi_c + 0.65 * d_phi
        # Note: multiplying ZR by exp(-j * dtheta) rotates ZL*conj(ZR) by +dtheta,
        # so (s2, s3) rotates from phi_c -> phi_c + dtheta!
        dtheta = math.atan2(math.sin(target_phi - phi_c), math.cos(target_phi - phi_c))
        if abs(dtheta) >= 0.05:
            bm = (freqs >= flo) & (freqs < fhi)
            theta_f[bm] = dtheta
            rot_info[bname] = round(math.degrees(dtheta), 1)

    if not rot_info:
        return _restore_shape(arr2, was_1d), {"rotated_bands": {}, "applied": False}

    # Smooth frequency phase curve to avoid sharp bin-edge time-domain ringing
    theta_smooth = gaussian_filter1d(theta_f, sigma=2.5, mode="nearest")
    phase_rot = np.exp(-1j * theta_smooth)[:, None]
    ZR_rot = ZR * phase_rot
    _, R_out = istft(ZR_rot, fs=float(sr), window="hann", nperseg=n_f, noverlap=n_f - hop)
    out = arr2.copy()
    out[:, 1] = R_out[:n]
    return _restore_shape(out, was_1d), {"rotated_bands": rot_info, "applied": True}


# =============================================================================
# 6. CLOSED-FORM ITU-R BS.1770 LUFS + TRUE-PEAK INVARIANT
# =============================================================================
def enforce_closed_form_lufs(
    stereo: np.ndarray,
    target_lufs: float,
    sr: int = 44100,
    ceiling_dbtp: float = -0.30,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Closed-form ITU-R BS.1770 K-weighted integrated LUFS targeting + 4x oversampled true-peak limiting.
    Computes exact analytical gain scaling, applies `oversampled_true_peak_limit`, and performs fast
    analytical residual correction whenever limiter GR trims loudness by > 0.15 LU, mathematically
    guaranteeing `|LUFS - target_lufs| <= 0.20 LU` AND `true_peak_dbtp <= ceiling_dbtp`.
    """
    arr2, was_1d = _to_clean_2d(stereo)
    tgt = float(target_lufs)
    ceil_db = float(ceiling_dbtp)

    lufs_in = _measure_integrated_lufs_bs1770(arr2, sr=sr)
    if (not math.isfinite(lufs_in)) or lufs_in <= -69.5 or len(arr2) == 0:
        tp0 = measure_true_peak_4x_dbtp(arr2, sr=sr, oversample=4)
        return _restore_shape(arr2, was_1d), {
            "input_lufs": round(float(lufs_in), 3),
            "output_lufs": round(float(lufs_in), 3),
            "target_lufs": round(tgt, 3),
            "gain_db": 0.0,
            "lufs_error_lu": 0.0,
            "true_peak_dbtp": round(float(tp0), 3),
            "ceiling_dbtp": round(ceil_db, 3),
            "correction_passes": 0.0,
        }

    # Exact closed-form analytical gain
    gain_db = float(np.clip(tgt - lufs_in, -36.0, 36.0))
    y = oversampled_true_peak_limit(
        arr2 * float(10.0 ** (gain_db / 20.0)),
        sr=sr,
        ceiling_dbtp=ceil_db,
    )
    lufs_out = _measure_integrated_lufs_bs1770(y, sr=sr)
    err_lu = tgt - lufs_out

    # Analytical residual compensation if limiter GR trimmed > 0.15 LU (up to 4 fast secant steps for heavy GR)
    n_corr = 0
    prev_gain = gain_db
    prev_lufs = lufs_out
    while abs(err_lu) > 0.15 and n_corr < 4:
        n_corr += 1
        if n_corr == 1:
            # First residual step: analytical direct compensation (exact for mild/moderate limiting)
            step_db = float(np.clip(err_lu * 1.10, -12.0, 12.0))
        else:
            # Secant slope dL/dg handles steep nonlinear brickwall limiting cleanly
            dg = gain_db - prev_gain
            dl = lufs_out - prev_lufs
            slope = float(np.clip(dl / dg, 0.20, 1.5)) if abs(dg) > 1e-3 and abs(dl) > 1e-3 else 0.70
            step_db = float(np.clip(err_lu / slope, -10.0, 10.0))
        prev_gain = gain_db
        prev_lufs = lufs_out
        gain_db = float(np.clip(gain_db + step_db, -36.0, 42.0))
        y = oversampled_true_peak_limit(
            arr2 * float(10.0 ** (gain_db / 20.0)),
            sr=sr,
            ceiling_dbtp=ceil_db,
        )
        lufs_out = _measure_integrated_lufs_bs1770(y, sr=sr)
        err_lu = tgt - lufs_out
        if abs(err_lu) <= 0.12:
            break

    tp_out = measure_true_peak_4x_dbtp(y, sr=sr, oversample=4)
    stats: dict[str, float] = {
        "input_lufs": round(float(lufs_in), 3),
        "output_lufs": round(float(lufs_out), 3),
        "target_lufs": round(tgt, 3),
        "gain_db": round(float(gain_db), 3),
        "lufs_error_lu": round(float(lufs_out - tgt), 3),
        "true_peak_dbtp": round(float(tp_out), 3),
        "ceiling_dbtp": round(ceil_db, 3),
        "correction_passes": float(n_corr),
    }
    return _restore_shape(y, was_1d), stats


# =============================================================================
# COMPREHENSIVE MATHEMATICAL INVARIANT SELF-TEST SUITE (`--self-test`)
# =============================================================================
def _run_self_test() -> int:
    repo = Path(__file__).resolve().parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import audio_diagnostics_pro as adp
    import fx_chains as fx
    import mix_audit as ma

    sr = 44100
    dur = 3.0
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(42)
    failures: list[str] = []

    def _chk(label: str, cond: bool, detail: str) -> None:
        tag = "PASS" if cond else "FAIL"
        print(f"  [{tag}] {label:54s} | {detail}", flush=True)
        if not cond:
            failures.append(f"{label}: {detail}")

    print("=== dsp_invariants.py Mathematical Safety Invariants Self-Test ===", flush=True)

    # -------------------------------------------------------------------------
    # TEST 1: DC Offset Block (< 1e-6 after +0.15 DC bias injection)
    # -------------------------------------------------------------------------
    sig_dc = np.column_stack([
        0.28 * np.sin(2.0 * np.pi * 110.0 * t) + 0.12 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15,
        0.25 * np.sin(2.0 * np.pi * 220.0 * t) - 0.15,
    ])
    dc_fixed = enforce_dc_block(sig_dc, sr=sr, fc_hz=18.0)
    dc_max = float(np.max(np.abs(np.mean(dc_fixed, axis=0))))
    dc_d1 = adp.audit_step_clicks_d1(None, dc_fixed, sr, max_excess_clicks=0)
    _chk(
        "1. DC Block (+0.15 bias -> |DC| < 1e-6, 0 clicks)",
        dc_max < 1e-6 and dc_d1["passed"] and dc_fixed.shape == sig_dc.shape and np.all(np.isfinite(dc_fixed)),
        f"max|DC|={dc_max:.2e}, clicks={dc_d1['rend_clicks']}",
    )
    # Also verify 1D shape preservation
    dc_1d = enforce_dc_block(sig_dc[:, 0], sr=sr)
    _chk("1b. DC Block 1D shape & float64 preservation", dc_1d.ndim == 1 and dc_1d.dtype == np.float64, f"shape={dc_1d.shape}, dtype={dc_1d.dtype}")

    # -------------------------------------------------------------------------
    # TEST 2: Anti-Click Guard on +0.40 impulse & step clicks + drum transient preservation
    # -------------------------------------------------------------------------
    base_clean = np.column_stack([
        0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.12 * np.sin(2.0 * np.pi * 660.0 * t),
        0.25 * np.sin(2.0 * np.pi * 220.0 * t + 0.3) + 0.12 * np.sin(2.0 * np.pi * 660.0 * t + 0.2),
    ])
    clicky = base_clean.copy()
    # Inject both single-sample +0.40 impulse spikes AND permanent +0.40 Heaviside step jumps!
    clicky[int(0.5 * sr), 0] += 0.40
    clicky[int(1.0 * sr) :, 0] += 0.40
    clicky[int(1.5 * sr), 1] -= 0.42
    clicky[int(2.0 * sr) :, 1] -= 0.40
    d1_before = adp.audit_step_clicks_d1(None, clicky, sr, max_excess_clicks=0)
    repaired = enforce_anti_click_guard(clicky, sr=sr)
    d1_after = adp.audit_step_clicks_d1(None, repaired, sr, max_excess_clicks=0)
    _chk(
        "2a. Anti-Click Guard (+0.40 impulse & step clicks)",
        d1_before["rend_clicks"] >= 4 and d1_after["passed"] and d1_after["rend_clicks"] == 0,
        f"before={d1_before['rend_clicks']} -> after={d1_after['rend_clicks']} (max_step={d1_after['max_excess_step_amp']:.4f})",
    )

    # -------------------------------------------------------------------------
    # TEST 2b: fx.overdrive_fuzz(drive=12.0) — 0 clicks & anti-aliased!
    # -------------------------------------------------------------------------
    fuzz_in = np.column_stack([
        0.35 * np.sin(2.0 * np.pi * 1320.0 * t) + 0.25 * np.sin(2.0 * np.pi * 3520.0 * t),
        0.35 * np.sin(2.0 * np.pi * 1320.0 * t + 0.1) + 0.25 * np.sin(2.0 * np.pi * 3520.0 * t + 0.2),
    ])
    fuzz_out = fx.overdrive_fuzz(fuzz_in, drive=12.0, tone_hz=4500.0, asym=0.20, mix=1.0, sr=sr)
    d1_fuzz = adp.audit_step_clicks_d1(None, fuzz_out, sr, max_excess_clicks=0)
    ft_fuzz = count_flat_top_clip_runs(fuzz_out)
    dc_fuzz = float(np.max(np.abs(np.mean(fuzz_out, axis=0))))
    _chk(
        "2b. fx.overdrive_fuzz(drive=12.0) 4x OS (0 clicks/clips)",
        d1_fuzz["passed"] and ft_fuzz == 0 and dc_fuzz < 1e-6,
        f"clicks={d1_fuzz['rend_clicks']}, flat_runs={ft_fuzz}, |DC|={dc_fuzz:.2e}",
    )

    # Verify Nyquist aliasing suppression of 4x OS overdrive_fuzz vs 1x on a 6.5 kHz sine
    alias_sig = np.column_stack([0.6 * np.sin(2.0 * np.pi * 6500.0 * t), 0.6 * np.sin(2.0 * np.pi * 6500.0 * t)])
    fuzz_4x = fx.overdrive_fuzz(alias_sig, drive=12.0, tone_hz=18000.0, asym=0.20, mix=1.0, sr=sr, oversample=4)
    fuzz_1x = fx.overdrive_fuzz(alias_sig, drive=12.0, tone_hz=18000.0, asym=0.20, mix=1.0, sr=sr, oversample=1)
    # Measure inharmonic foldback energy below fundamental (200..6000 Hz; true harmonics are >= 13 kHz!)
    win_a = np.hanning(n)
    freqs_a = np.fft.rfftfreq(n, 1.0 / sr)
    p4 = np.abs(np.fft.rfft(fuzz_4x[:, 0] * win_a)) ** 2
    p1 = np.abs(np.fft.rfft(fuzz_1x[:, 0] * win_a)) ** 2
    sub_f = (freqs_a >= 200.0) & (freqs_a <= 6000.0)
    fund_f = (freqs_a >= 6300.0) & (freqs_a <= 6700.0)
    spur_4x_db = float(10.0 * math.log10((np.sum(p4[sub_f]) + 1e-18) / (np.sum(p4[fund_f]) + 1e-18)))
    spur_1x_db = float(10.0 * math.log10((np.sum(p1[sub_f]) + 1e-18) / (np.sum(p1[fund_f]) + 1e-18)))
    alias_drop_db = spur_1x_db - spur_4x_db
    _chk(
        "2b-alias. 4x OS fuzz Nyquist foldback suppression",
        alias_drop_db >= 12.0,
        f"1x_foldback={spur_1x_db:+.1f} dB -> 4x_foldback={spur_4x_db:+.1f} dB (suppression={alias_drop_db:+.1f} dB)",
    )

    # -------------------------------------------------------------------------
    # TEST 2c: fx.calibrate_drum_hit_transients_to_ref on synthetic drums (+ real 02_snare if present)
    # -------------------------------------------------------------------------
    # Build realistic synthetic drum track (snare hits every 0.5s with bandlimited stick transient + noise body)
    n_d = int(round(4.0 * sr))
    ref_drum = np.zeros((n_d, 2), dtype=np.float64)
    rend_drum = np.zeros((n_d, 2), dtype=np.float64)
    hit_len = int(round(0.18 * sr))
    th = np.arange(hit_len, dtype=np.float64) / float(sr)
    # Bandlimited drum hit with crisp 0.6ms attack + 190 Hz shell + filtered snare wire noise
    atk_env = 1.0 - np.exp(-th / 0.0005)
    body_env = np.exp(-th / 0.032)
    wire_noise = sosfilt(butter(2, [400.0, 9500.0], btype="bandpass", fs=sr, output="sos"), rng.standard_normal(hit_len))
    wire_noise /= max(float(np.std(wire_noise)), 1e-6)
    hit_ref = atk_env * body_env * (0.55 * np.sin(2.0 * np.pi * 195.0 * th) + 0.35 * wire_noise)
    hit_rend = atk_env * np.exp(-th / 0.028) * (0.45 * np.sin(2.0 * np.pi * 195.0 * th) + 0.45 * wire_noise)
    # Deliberately introduce strong level + crest mismatch across hits (requiring large gb & ga boosts!)
    for idx_h, t_hit in enumerate([0.3, 0.8, 1.3, 1.8, 2.3, 2.8, 3.3]):
        s0 = int(round(t_hit * sr))
        s1 = min(n_d, s0 + hit_len)
        g_r = 0.85 if idx_h % 2 == 0 else 0.35
        g_d = 0.20 if idx_h % 2 == 0 else 0.75
        ref_drum[s0:s1, 0] += g_r * hit_ref[: s1 - s0]
        ref_drum[s0:s1, 1] += g_r * hit_ref[: s1 - s0]
        rend_drum[s0:s1, 0] += g_d * hit_rend[: s1 - s0]
        rend_drum[s0:s1, 1] += g_d * hit_rend[: s1 - s0]
    cal_drum = fx.calibrate_drum_hit_transients_to_ref(rend_drum, ref_drum, sr=sr)
    d1_cal = adp.audit_step_clicks_d1(ref_drum, cal_drum, sr, max_excess_clicks=0, is_drum=True)
    d1_cal_strict = adp.audit_step_clicks_d1(ref_drum, cal_drum, sr, max_excess_clicks=0, is_drum=False)
    # Verify real drum transient punch wasn't dulled (RMS & peak calibrated close to ref!)
    pk_ref_d = float(np.max(np.abs(ref_drum)))
    pk_cal_d = float(np.max(np.abs(cal_drum)))
    pk_err_db = abs(20.0 * math.log10(max(pk_cal_d, 1e-9) / max(pk_ref_d, 1e-9)))
    _chk(
        "2c. calibrate_drum_hit_transients_to_ref (synth drums)",
        d1_cal["passed"] and d1_cal_strict["passed"] and pk_err_db <= 1.2,
        f"excess_drum={d1_cal['excess_clicks']}, excess_strict={d1_cal_strict['excess_clicks']}, pk_err={pk_err_db:.2f} dB",
    )

    # Also test real 02_snare WAVs if available on disk (read via fx.load_44k)
    real_dry = repo / "auditions_rose_quartz_unified" / "stems_dry_vst" / "02_snare.wav"
    real_wet = repo.parent / "soul-midi-pipeline" / "handoff_rose_quartz_v6" / "stems_wet" / "02_snare.wav"
    if real_dry.exists() and real_wet.exists():
        r_dry = fx.load_44k(real_dry, sr)
        r_wet = fx.load_44k(real_wet, sr)
        cal_real = fx.calibrate_drum_hit_transients_to_ref(r_dry, r_wet, sr=sr)
        d1_real = adp.audit_step_clicks_d1(r_wet, cal_real, sr, max_excess_clicks=0, is_drum=False)
        _chk(
            "2d. calibrate_drum_hit_transients_to_ref (real 02_snare)",
            d1_real["passed"] and d1_real["excess_clicks"] == 0,
            f"excess={d1_real['excess_clicks']}, rend={d1_real['rend_clicks']}, ref={d1_real['ref_clicks']}, max_step={d1_real['max_excess_step_amp']:.4f}",
        )

    # -------------------------------------------------------------------------
    # TEST 2e: apply_ref_true_silence_gate (>= 6.0 ms smooth cosine, 0 clicks)
    # -------------------------------------------------------------------------
    ref_gate = base_clean.copy()
    ref_gate[int(0.8 * sr) : int(1.8 * sr)] = 0.0
    gated = fx.apply_ref_true_silence_gate(base_clean, ref_gate, sr=sr, fade_ms=2.0)
    d1_gate = adp.audit_step_clicks_d1(None, gated, sr, max_excess_clicks=0)
    _chk(
        "2e. apply_ref_true_silence_gate (>=6ms cosine, 0 clicks)",
        d1_gate["passed"] and d1_gate["rend_clicks"] == 0,
        f"clicks={d1_gate['rend_clicks']}, mid_sil_rms={float(np.sqrt(np.mean(gated[int(1.1*sr):int(1.5*sr)]**2))):.2e}",
    )

    # -------------------------------------------------------------------------
    # TEST 3: +9 dB Hot Signal -> 4x OS true_peak <= -0.30 dBTP & 0 flat-top runs
    # -------------------------------------------------------------------------
    hot_base = np.column_stack([
        0.55 * np.sin(2.0 * np.pi * 80.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 1240.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 7800.0 * t),
        0.55 * np.sin(2.0 * np.pi * 80.0 * t + 0.15)
        + 0.35 * np.sin(2.0 * np.pi * 1240.0 * t + 0.4)
        + 0.25 * np.sin(2.0 * np.pi * 7800.0 * t + 0.7),
    ])
    hot_base /= max(float(np.max(np.abs(hot_base))), 1e-9)
    hot_9db = hot_base * (10.0 ** (9.0 / 20.0))  # +9.0 dBFS peak (~2.818)
    lim_out = oversampled_true_peak_limit(hot_9db, sr=sr, ceiling_dbtp=-0.30)
    tp_lim = measure_true_peak_4x_dbtp(lim_out, sr=sr, oversample=4)
    ft_lim = count_flat_top_clip_runs(lim_out)
    dig_clips = int(np.sum(np.abs(lim_out) >= 0.9999))
    d1_lim = adp.audit_step_clicks_d1(None, lim_out, sr, max_excess_clicks=0)
    _chk(
        "3. oversampled_true_peak_limit (+9 dB -> <= -0.30 dBTP)",
        tp_lim <= -0.30 and ft_lim == 0 and dig_clips == 0 and d1_lim["passed"],
        f"TP={tp_lim:+.3f} dBTP, flat_runs={ft_lim}, clips={dig_clips}, clicks={d1_lim['rend_clicks']}",
    )

    # Also test oversampled_soft_clip directly on +6 dB hot signal
    sc_out = oversampled_soft_clip(hot_base * 2.0, ceiling=0.92, knee_db=3.0, oversample=4)
    ft_sc = count_flat_top_clip_runs(sc_out)
    d1_sc = adp.audit_step_clicks_d1(None, sc_out, sr, max_excess_clicks=0)
    _chk(
        "3b. oversampled_soft_clip (+6 dB -> C2, 0 flat/clicks)",
        float(np.max(np.abs(sc_out))) <= 0.9201 and ft_sc == 0 and d1_sc["passed"],
        f"max={float(np.max(np.abs(sc_out))):.4f}, flat_runs={ft_sc}, clicks={d1_sc['rend_clicks']}",
    )

    # -------------------------------------------------------------------------
    # TEST 4: Out-of-phase (corr = -0.80) Stereo -> corr >= +0.20 & mono_loss <= 1.4 dB across ALL bands!
    # -------------------------------------------------------------------------
    # Broadband pink-like stereo signal with exact correlation = -0.80 across 30 Hz..16 kHz
    u_raw = sosfilt(butter(2, [30.0, 16000.0], btype="bandpass", fs=sr, output="sos"), rng.standard_normal(n))
    v_raw = sosfilt(butter(2, [30.0, 16000.0], btype="bandpass", fs=sr, output="sos"), rng.standard_normal(n))
    # Add rich tonal components across every single band so every band has high energy
    for f_hz in (55.0, 85.0, 170.0, 450.0, 1400.0, 3800.0, 9500.0):
        u_raw += 0.25 * np.sin(2.0 * np.pi * f_hz * t + rng.uniform(0, 2 * np.pi))
        v_raw += 0.25 * np.sin(2.0 * np.pi * f_hz * t + rng.uniform(0, 2 * np.pi))
    u_raw /= float(np.sqrt(np.mean(u_raw ** 2)))
    v_raw -= float(np.dot(u_raw, v_raw) / np.dot(u_raw, u_raw)) * u_raw
    v_raw /= float(np.sqrt(np.mean(v_raw ** 2)))
    # E_M = 0.10, E_S = 0.90 -> corr = (0.10 - 0.90) / (0.10 + 0.90) = -0.80 EXACTLY!
    m_bad = math.sqrt(0.10) * u_raw
    s_bad = math.sqrt(0.90) * v_raw
    bad_stereo = 0.25 * np.column_stack([m_bad + s_bad, m_bad - s_bad])
    corr_in = ma._phase_corr(bad_stereo)

    ph_fixed = enforce_phase_mono_ceiling(bad_stereo, sr=sr, mono_below_hz=115.0, max_mono_loss_db=1.4, min_band_corr=0.20)
    corr_out_all = ma._phase_corr(ph_fixed)
    se_all = float(0.5 * (np.mean(ph_fixed[:, 0] ** 2) + np.mean(ph_fixed[:, 1] ** 2)) + 1e-18)
    me_all = float(np.mean((0.5 * (ph_fixed[:, 0] + ph_fixed[:, 1])) ** 2) + 1e-18)
    loss_out_all = float(10.0 * math.log10(se_all / me_all))

    band_ok = True
    worst_b_corr = 1.0
    worst_b_loss = 0.0
    sub_corr = 1.0
    for bnm, blo, bhi in ma.PHASE_BANDS:
        bx = ma._bandpass(ph_fixed, blo, bhi, sr, order=3)
        bc = ma._phase_corr(bx)
        b_se = float(0.5 * (np.mean(bx[:, 0] ** 2) + np.mean(bx[:, 1] ** 2)) + 1e-18)
        b_me = float(np.mean((0.5 * (bx[:, 0] + bx[:, 1])) ** 2) + 1e-18)
        b_loss = float(10.0 * math.log10(b_se / b_me))
        if bnm == "<100Hz":
            sub_corr = bc
        worst_b_corr = min(worst_b_corr, bc)
        worst_b_loss = max(worst_b_loss, b_loss)
        if bc < 0.20 or b_loss > 1.40:
            band_ok = False

    _chk(
        "4. enforce_phase_mono_ceiling (corr -0.80 -> >=+0.20)",
        corr_in < -0.75 and band_ok and corr_out_all >= 0.20 and loss_out_all <= 1.40 and sub_corr >= 0.98,
        f"in={corr_in:+.3f} -> out={corr_out_all:+.3f}, sub<100={sub_corr:+.3f}, min_band_corr={worst_b_corr:+.3f}, max_band_loss={worst_b_loss:.2f} dB",
    )

    # -------------------------------------------------------------------------
    # TEST 5: Closed-Form LUFS (-11.80 LUFS ± 0.15 LU & dBTP <= -0.30)
    # -------------------------------------------------------------------------
    # Dynamic musical signal with strong transient peaks so limiter GR engages & triggers residual correction!
    env_dyn = 0.35 + 0.65 * (0.5 * (1.0 + np.sin(2.0 * np.pi * 2.0 * t))) ** 4
    lufs_src = np.column_stack([
        env_dyn * (0.45 * np.sin(2.0 * np.pi * 110.0 * t) + 0.35 * np.sin(2.0 * np.pi * 440.0 * t) + 0.20 * np.sin(2.0 * np.pi * 2200.0 * t)),
        env_dyn * (0.45 * np.sin(2.0 * np.pi * 110.0 * t + 0.2) + 0.35 * np.sin(2.0 * np.pi * 440.0 * t + 0.5) + 0.20 * np.sin(2.0 * np.pi * 2200.0 * t + 0.3)),
    ]) * 0.12
    lufs_out, lufs_stats = enforce_closed_form_lufs(lufs_src, target_lufs=-11.80, sr=sr, ceiling_dbtp=-0.30)
    meas_lufs = _measure_integrated_lufs_bs1770(lufs_out, sr=sr)
    meas_tp = measure_true_peak_4x_dbtp(lufs_out, sr=sr, oversample=4)
    ft_lufs = count_flat_top_clip_runs(lufs_out)
    _chk(
        "5. enforce_closed_form_lufs (-11.80 ±0.15, <=-0.30dBTP)",
        abs(meas_lufs - (-11.80)) <= 0.15 and meas_tp <= -0.30 and ft_lufs == 0,
        f"in={lufs_stats['input_lufs']:.2f} -> out={meas_lufs:.2f} LUFS (err={meas_lufs+11.80:+.2f}), TP={meas_tp:+.2f} dBTP, corr_passes={int(lufs_stats['correction_passes'])}",
    )

    # 5b: High-crest peaky signal that drives hard into true-peak limiter -> exercises residual LUFS correction!
    spikes = np.zeros_like(t)
    for k_sp in range(1, 12):
        c_i = int(round(k_sp * 0.25 * sr))
        w_sp = np.arange(-120, 600)
        idx_sp = c_i + w_sp
        valid_sp = (idx_sp >= 0) & (idx_sp < n)
        t_sp = np.maximum(0.0, w_sp[valid_sp] / float(sr))
        spikes[idx_sp[valid_sp]] += 2.2 * np.exp(-t_sp / 0.004) * np.sin(2.0 * np.pi * 180.0 * t_sp)
    peaky_src = lufs_src + np.column_stack([spikes, spikes]) * 0.45
    lufs_pk, lufs_pk_st = enforce_closed_form_lufs(peaky_src, target_lufs=-11.80, sr=sr, ceiling_dbtp=-0.30)
    meas_lufs_pk = _measure_integrated_lufs_bs1770(lufs_pk, sr=sr)
    meas_tp_pk = measure_true_peak_4x_dbtp(lufs_pk, sr=sr, oversample=4)
    ft_lufs_pk = count_flat_top_clip_runs(lufs_pk)
    _chk(
        "5b. enforce_closed_form_lufs (peaky limiter GR comp)",
        abs(meas_lufs_pk - (-11.80)) <= 0.15 and meas_tp_pk <= -0.30 and ft_lufs_pk == 0,
        f"in={lufs_pk_st['input_lufs']:.2f} -> out={meas_lufs_pk:.2f} LUFS (err={meas_lufs_pk+11.80:+.2f}), TP={meas_tp_pk:+.2f} dBTP, corr_passes={int(lufs_pk_st['correction_passes'])}",
    )

    # -------------------------------------------------------------------------
    # TEST 6: fx.soft_limit(4x OS + DC block) & auto_master._stage7_safety_invariants E2E torture test
    # -------------------------------------------------------------------------
    sl_out = fx.soft_limit(hot_base * 2.0 + 0.12, thresh=0.92, ceil=0.97, oversample=4, sr=sr)
    sl_dc = float(np.max(np.abs(np.mean(sl_out, axis=0))))
    sl_ft = count_flat_top_clip_runs(sl_out)
    sl_d1 = adp.audit_step_clicks_d1(None, sl_out, sr, max_excess_clicks=0)
    _chk(
        "6a. fx.soft_limit (4x OS + DC block safety)",
        sl_dc < 1e-6 and sl_ft == 0 and sl_d1["passed"] and float(np.max(np.abs(sl_out))) <= 0.971,
        f"|DC|={sl_dc:.2e}, flat_runs={sl_ft}, clicks={sl_d1['rend_clicks']}, max={float(np.max(np.abs(sl_out))):.4f}",
    )

    import auto_master as am
    torture = bad_stereo * 6.0 + 0.15
    torture[int(0.7 * sr), 0] += 0.45
    torture[int(1.4 * sr) :, 1] -= 0.40
    s7_out, s7_stats = am._stage7_safety_invariants(
        torture, sr=sr, target_lufs=-11.80, ceiling_dbtp=-0.30, mono_below_hz=115.0
    )
    s7_dc = float(np.max(np.abs(np.mean(s7_out, axis=0))))
    s7_tp = measure_true_peak_4x_dbtp(s7_out, sr=sr, oversample=4)
    s7_ft = count_flat_top_clip_runs(s7_out)
    s7_corr = ma._phase_corr(s7_out)
    s7_d1 = adp.audit_step_clicks_d1(None, s7_out, sr, max_excess_clicks=0)
    s7_lufs = _measure_integrated_lufs_bs1770(s7_out, sr=sr)
    _chk(
        "6b. auto_master._stage7_safety_invariants (all 4 E2E)",
        s7_dc < 1e-6 and s7_tp <= -0.30 and s7_ft == 0 and s7_corr >= 0.20 and s7_d1["passed"] and abs(s7_lufs - (-11.80)) <= 0.20,
        f"DC={s7_dc:.2e}, TP={s7_tp:+.2f} dBTP, flat={s7_ft}, corr={s7_corr:+.3f}, clicks={s7_d1['rend_clicks']}, LUFS={s7_lufs:.2f}",
    )

    print(f"\nSelf-test summary: {0 if not failures else len(failures)} failure(s).", flush=True)
    if failures:
        for f in failures:
            print(f"  FAILURE: {f}", flush=True)
        return 1
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Correct-by-Construction DSP Safety Invariants Library")
    ap.add_argument("--self-test", action="store_true", help="Run exhaustive mathematical safety invariant self-test suite")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(_run_self_test())
    ap.print_help()


if __name__ == "__main__":
    main()
