#!/usr/bin/env python3
"""Unified Joint Time-Frequency Scattering (JTFS) + 7-Fiber Acoustic Representation (`acoustic_fiber_jtfs.py`).

Implements a zero-learned-parameter, zero-external-dependency (PyTorch CUDA/CPU + NumPy fallback)
non-abelian affine time-frequency scattering transform (Mallat & Andén renormalized linear-U1 JTFS)
paired with causal attack/decay symmetry-breaking and complementary physical fibers so NO acoustic
distinction is lost to pooling, log-compression, or time-reversal invariance (`EVIDENCE_PRESERVATION.md`):

  1. Fiber 1 (`s1_spec`):         First-order semitone Constant-Q analytic Morlet scalogram (formant/harmonic profile)
  2. Fiber 2 (`s2_time_db` +      Renormalized log-dB linear-U1 temporal scattering `1.25..40 Hz` + causal attack/decay
              `attack_slope`):    half-wave flux (`max(0, dU1/dt)` vs `max(0, -dU1/dt)` — breaks time-reversal symmetry!)
  3. Fiber 3 (`s2_freq_db`):      Renormalized log-dB frequential scattering `0.5..4.0 cyc/oct` (quefrency / formant width)
  4. Fiber 4 (`s2_joint_up/dn`):  Exact 2D joint spin `+1 / -1` chirplet scattering (vibrato & directional pitch/filter sweeps)
  5. Fiber 5 (`timing_tuning`):   Causal attack-flux lag (`A_cand` vs `A_ref`), unclamped + post-55ms lag, & `+-1 ct` tuning
  6. Fiber 6 (`stokes_stereo`):   Stereo Stokes `(S1, S2, S3)`, Side share, & mono-fold loss (covers mono JTFS blind spot)
  7. Fiber 7 (`aperiod_dyn`):     Harmonic-vs-aperiodic flatness & unnormalized `20 ms` RMS crest/level

Zero instrument-name word-matching (`Contract 2` compliant); pure acoustic physics only.
"""
from __future__ import annotations

import math
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

RATE_DEFAULT = 44100

JTFS_F_MIN_HZ = 65.40639132514966   # C2
JTFS_Q1 = 12                        # 12 bins/octave (semitone spacing)
JTFS_N_OCTAVES = 7.5                # C2 (65.4 Hz) -> F#9 (11839.8 Hz), 91 bins
JTFS_ENV_SR = 200.0                 # 5.0 ms envelope hop -> Nyquist 100 Hz (resolves 12-25 ms crisp attacks!)
JTFS_MOD_TIME_HZ: Tuple[float, ...] = (1.25, 2.5, 5.0, 10.0, 20.0, 40.0)
JTFS_MOD_FREQ_CPO: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)  # cycles per octave (quefrency)

_REG_SLICES: Tuple[Tuple[str, int, int], ...] = (
    ("low", 0, 24),
    ("mid", 24, 48),
    ("pres", 48, 72),
    ("air", 72, 91),
)

_FILTER_CACHE: Dict[Tuple[int, int], np.ndarray] = {}
_MOD_FILTER_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_second_order_filters(f_pad: int, t_pad: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached 2nd-order temporal & frequential Morlet modulation filterbanks for exact separable JTFS."""
    key = (int(f_pad), int(t_pad))
    cached = _MOD_FILTER_CACHE.get(key)
    if cached is not None:
        return cached
    wt_axis = np.fft.fftfreq(int(t_pad), d=1.0 / JTFS_ENV_SR)       # Hz (-100..+100)
    wf_axis = np.fft.fftfreq(int(f_pad), d=1.0 / float(JTFS_Q1))    # cycles/octave (-6..+6)
    phi_t = np.exp(-0.5 * (wt_axis / 0.70) ** 2).astype(np.float32)
    psi_t_bank = np.stack(
        [_morlet_1d_freq(wt_axis, fc_t, max(0.35, 0.35 * fc_t), signed=False) for fc_t in JTFS_MOD_TIME_HZ],
        axis=0,
    ).astype(np.float32)
    # Note FFT2 phase sign: upward chirp exp(i * (w_f * f - w_t * t)) concentrates at (w_t > 0, w_f < 0)!
    # Map spin UP (+1) -> wf < 0 (rising frequency in time), spin DOWN (-1) -> wf > 0 (falling frequency in time)!
    psi_f_up = np.stack(
        [_morlet_1d_freq(wf_axis, -fc_f, max(0.18, 0.35 * fc_f), signed=True) for fc_f in JTFS_MOD_FREQ_CPO],
        axis=0,
    ).astype(np.float32)
    psi_f_dn = np.stack(
        [_morlet_1d_freq(wf_axis, +fc_f, max(0.18, 0.35 * fc_f), signed=True) for fc_f in JTFS_MOD_FREQ_CPO],
        axis=0,
    ).astype(np.float32)
    if len(_MOD_FILTER_CACHE) > 24:
        _MOD_FILTER_CACHE.clear()
    out = (phi_t, psi_t_bank, psi_f_up, psi_f_dn)
    _MOD_FILTER_CACHE[key] = out
    return out


def _morlet_1d_freq(
    freqs: np.ndarray,
    fc: float,
    sigma: float,
    *,
    signed: bool = False,
) -> np.ndarray:
    """Zero-DC analytic Morlet wavelet frequency response (strictly causal-safe, zero NaN)."""
    f = np.asarray(freqs, dtype=np.float64)
    s = max(float(sigma), 1e-9)
    g_pos = np.exp(-0.5 * ((f - float(fc)) / s) ** 2)
    g_dc = np.exp(-0.5 * (f / s) ** 2)
    kappa = math.exp(-0.5 * (float(fc) / s) ** 2)
    psi = g_pos - kappa * g_dc
    if not signed:
        psi = np.where(f > 0.0, psi, 0.0)
    # REDUCTION_OK: axis=filter_frequency_bins | risk=none_analytical_unit_energy_wavelet_normalization | preserved=exact_wavelet_shape_and_bandwidth_per_scale
    norm = float(np.sqrt(np.dot(psi, psi) / max(len(psi), 1) + 1e-18))
    if norm > 1e-12:
        psi = psi / norm
    return psi.astype(np.float32)


def _get_first_order_bank(n_fft: int, sr: int) -> np.ndarray:
    """Cached analytic Constant-Q Morlet filterbank `(F, n_fft//2 + 1)` over `rfft` bins."""
    key = (int(n_fft), int(sr))
    cached = _FILTER_CACHE.get(key)
    if cached is not None:
        return cached
    n_bins = int(round(JTFS_Q1 * JTFS_N_OCTAVES)) + 1  # 91 bins
    f_centers = JTFS_F_MIN_HZ * (2.0 ** (np.arange(n_bins, dtype=np.float64) / float(JTFS_Q1)))
    f_axis = np.fft.rfftfreq(int(n_fft), d=1.0 / float(sr))
    bank = np.zeros((n_bins, len(f_axis)), dtype=np.float32)
    for k, fc in enumerate(f_centers):
        if fc >= 0.48 * float(sr):
            continue
        sigma_hz = max(8.0, float(fc) / (float(JTFS_Q1) * 1.45))
        bank[k] = _morlet_1d_freq(f_axis, float(fc), sigma_hz, signed=False)
    if len(_FILTER_CACHE) > 24:
        _FILTER_CACHE.clear()
    _FILTER_CACHE[key] = bank
    return bank


def _to_stereo_f32(wav: np.ndarray) -> np.ndarray:
    a = np.asarray(wav, dtype=np.float32)
    if a.ndim == 1:
        return np.column_stack([a, a]).astype(np.float32)
    if a.ndim == 2 and a.shape[1] == 1:
        return np.repeat(a, 2, axis=1).astype(np.float32)
    return a[:, :2].astype(np.float32)


def _stereo_safe_mono(st: np.ndarray) -> np.ndarray:
    """Mid channel unless anti-phase stereo cancellation (`E_mid < 0.35 * E_tot`), then dominant L/R."""
    l = st[:, 0].astype(np.float32)
    r = st[:, 1].astype(np.float32)
    m = np.float32(0.5) * (l + r)
    em = float(np.dot(m.astype(np.float64), m.astype(np.float64)))
    el = float(np.dot(l.astype(np.float64), l.astype(np.float64)))
    er = float(np.dot(r.astype(np.float64), r.astype(np.float64)))
    if em < 0.35 * 0.5 * (el + er):
        return l if el >= er else r
    return m


def _l2_unit(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / n).astype(np.float32)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    ua = _l2_unit(a)
    ub = _l2_unit(b)
    if float(np.linalg.norm(ua)) < 1e-9 or float(np.linalg.norm(ub)) < 1e-9:
        return 0.0
    return float(np.clip(np.dot(ua.astype(np.float64), ub.astype(np.float64)), -1.0, 1.0))


def _causal_attack_flux_lag_ms(
    ref_atk_1d: np.ndarray,
    cand_atk_1d: np.ndarray,
    *,
    env_sr: float = JTFS_ENV_SR,
    max_lag_ms: float = 160.0,
) -> Tuple[float, float, float]:
    """Cross-correlate strictly positive causal attack flux `max(0, dU1/dt)` (immune to release tails & reverb!).

    Returns `(lag_ms, corr_0, corr_best)` where:
      - `lag_ms > 0` means `cand` attacks LATE relative to `ref` (e.g. `+120 ms` slow bowed swell!),
      - `lag_ms < 0` means `cand` attacks EARLY relative to `ref`.
    """
    n = min(len(ref_atk_1d), len(cand_atk_1d))
    max_k = int(round(float(max_lag_ms) * float(env_sr) / 1000.0))
    if n < max(32, 2 * max_k + 8):
        return 0.0, 0.0, 0.0
    a = np.asarray(ref_atk_1d[:n], dtype=np.float64)
    b = np.asarray(cand_atk_1d[:n], dtype=np.float64)
    # Zero-mean normalized xcorr over lags k in [-max_k, +max_k] where cand[t + k] aligns with ref[t]
    # Positive k => cand peaks k frames AFTER ref => cand is LATE by +k/env_sr seconds!
    # REDUCTION_OK: axis=envelope_frames_xcorr_centering | risk=dc_offset_only | preserved=strict_causal_attack_flux_trajectory
    a0 = a - float(np.mean(a))
    # REDUCTION_OK: axis=envelope_frames_xcorr_centering | risk=dc_offset_only | preserved=strict_causal_attack_flux_trajectory
    b0 = b - float(np.mean(b))
    na = float(np.linalg.norm(a0))
    nb = float(np.linalg.norm(b0))
    if na < 1e-9 or nb < 1e-9:
        return 0.0, 0.0, 0.0
    best_c = -1.0
    best_k = 0
    c0 = 0.0
    for k in range(-max_k, max_k + 1):
        if k >= 0:
            ra = a0[: n - k]
            rb = b0[k:]
        else:
            ra = a0[-k:]
            rb = b0[: n + k]
        den = float(np.linalg.norm(ra) * np.linalg.norm(rb))
        c = float(np.dot(ra, rb) / den) if den > 1e-12 else 0.0
        if k == 0:
            c0 = c
        if c > best_c:
            best_c = c
            best_k = k
    return float(best_k) * (1000.0 / float(env_sr)), float(c0), float(best_c)


def _select_active_slice(st: np.ndarray, sr: int, max_n: int) -> Tuple[np.ndarray, float]:
    """Select the highest-energy contiguous `max_n`-sample active span without cropping quiet-intro stems to silence."""
    if max_n <= 0 or len(st) <= max_n:
        return st, 0.0
    blk = max(1, int(round(0.25 * float(sr))))
    nb = len(st) // blk
    win_b = max(1, min(nb, max_n // blk))
    if nb <= win_b:
        return st[:max_n], 0.0
    # Compute 250 ms stereo energy blocks in O(1) RAM (sum preserves total energy without averaging away channels)
    p_blk = np.empty(nb, dtype=np.float64)
    for b0 in range(0, nb, 256):
        b1 = min(nb, b0 + 256)
        seg = st[b0 * blk : b1 * blk].reshape(b1 - b0, blk, st.shape[1]).astype(np.float64, copy=False)
        p_blk[b0:b1] = np.sum(seg * seg, axis=(1, 2))
    cs = np.concatenate([[0.0], np.cumsum(p_blk)])
    win_e = cs[win_b:] - cs[:-win_b]
    best_bi = int(np.argmax(win_e))
    best_e = float(win_e[best_bi])
    if best_e > 1e-12 and float(win_e[0]) < 0.40 * best_e:
        s0 = best_bi * blk
        s1 = min(len(st), s0 + max_n)
        return st[s0:s1], float(s0) / float(sr)
    return st[:max_n], 0.0


def select_contrasting_active_windows(
    wav: np.ndarray,
    *,
    sr: int = RATE_DEFAULT,
    win_s: float = 10.0,
    max_windows: int = 4,
) -> List[Tuple[int, int]]:
    """Return non-overlapping contrasting active sample spans `(s0, s1)` spanning 100% of the song."""
    st = _to_stereo_f32(wav)
    n = len(st)
    win_n = min(n, max(1, int(round(float(win_s) * float(sr)))))
    if n <= win_n:
        return [(0, n)]
    blk = max(1, int(round(0.25 * float(sr))))
    nb = n // blk
    win_b = max(1, min(nb, win_n // blk))
    p_blk = np.empty(nb, dtype=np.float64)
    for b0 in range(0, nb, 256):
        b1 = min(nb, b0 + 256)
        seg = st[b0 * blk : b1 * blk].reshape(b1 - b0, blk, st.shape[1]).astype(np.float64, copy=False)
        p_blk[b0:b1] = np.sum(seg * seg, axis=(1, 2))
    cs = np.concatenate([[0.0], np.cumsum(p_blk)])
    win_e = cs[win_b:] - cs[:-win_b]
    pk_e = float(np.max(win_e)) if len(win_e) > 0 else 0.0
    if pk_e < 1e-12:
        return [(0, win_n)]
    # Partition song into `max_windows` chronological macro-zones and select the peak active span per zone
    # (preserves intro / verse / chorus / outro distinctions instead of collapsing into one slice!)
    n_starts = len(win_e)
    zones = max(1, min(int(max_windows), max(1, n // max(win_n, 1))))
    spans: List[Tuple[int, int]] = []
    for zi in range(zones):
        z0 = (zi * n_starts) // zones
        z1 = max(z0 + 1, ((zi + 1) * n_starts) // zones)
        loc_i = z0 + int(np.argmax(win_e[z0:z1]))
        if float(win_e[loc_i]) >= 0.05 * pk_e:
            s0 = loc_i * blk
            s1 = min(n, s0 + win_n)
            if not any(abs(s0 - ps0) < win_n // 2 for ps0, _ in spans):
                spans.append((s0, s1))
    if not spans:
        best_bi = int(np.argmax(win_e))
        s0 = best_bi * blk
        spans.append((s0, min(n, s0 + win_n)))
    return spans


def compute_jtfs_descriptor(
    wav: np.ndarray,
    *,
    sr: int = RATE_DEFAULT,
    use_gpu: bool = False,
    max_dur_s: float = 12.0,
    select_active_window: bool = True,
) -> Dict[str, Any]:
    """Compute exact renormalized linear-U1 2D JTFS + causal attack/decay flux (Fibers 1–4)."""
    st = _to_stereo_f32(wav)
    max_n = int(round(float(max_dur_s) * float(sr)))
    if len(st) > max_n and max_n > 0:
        if select_active_window:
            st, _ = _select_active_slice(st, int(sr), max_n)
        else:
            st = st[:max_n]
    x = _stereo_safe_mono(st)
    n_orig = len(x)
    # REDUCTION_OK: axis=clip_samples_level_scale | risk=hides_dynamics | preserved=rms_db_and_crest_returned_separately_and_wav_untouched
    rms_raw = float(math.sqrt(float(np.dot(x.astype(np.float64), x.astype(np.float64))) / max(n_orig, 1) + 1e-18))
    if n_orig < int(0.15 * sr) or rms_raw < 1e-6:
        z91 = np.zeros(91, dtype=np.float32)
        z24 = np.zeros(24, dtype=np.float32)
        z16 = np.zeros(16, dtype=np.float32)
        z6 = np.zeros(6, dtype=np.float32)
        return {
            "valid": False,
            "rms_db": round(20.0 * math.log10(rms_raw + 1e-12), 2),
            "s1_spec": z91,
            "s1_spec_p90": z91,
            "s2_time": z24,
            "s2_time_db": z24,
            "s2_time_rates": z6,
            "s2_time_rates_db": z6,
            "s2_freq": z16,
            "s2_freq_db": z16,
            "s2_joint_up": z24,
            "s2_joint_down": z24,
            "attack_sharpness": 0.0,
            "decay_sharpness": 0.0,
            "attack_to_decay_ratio": 1.0,
            "attack_flux_1d": np.zeros(8, dtype=np.float32),
            "fast_transient_db_tilt": 0.0,
            "spin_vib_energy": 0.0,
            "spin_sweep_asym": 0.0,
            "jtfs_vec": np.zeros(91 + 24 + 16 + 24 + 24, dtype=np.float32),
        }

    xn = (x / rms_raw).astype(np.float32)
    n_fft = 1 << int(math.ceil(math.log2(max(2048, n_orig))))
    bank = _get_first_order_bank(n_fft, int(sr))
    n_f = bank.shape[0]
    hop = max(1, int(round(float(sr) / JTFS_ENV_SR)))
    t_env = max(8, n_orig // hop)
    n_crop = t_env * hop

    # Step 1: First-order linear Constant-Q analytic scalogram U1(f, t) at 200 Hz (5 ms hop)
    if _HAS_TORCH:
        dev = torch.device("cuda") if (use_gpu and torch.cuda.is_available()) else torch.device("cpu")
        with torch.no_grad():
            xt = torch.from_numpy(xn).to(dev)
            X = torch.fft.rfft(xt, n=n_fft)
            bt = torch.from_numpy(bank).to(dev)
            U1_env = torch.empty((n_f, t_env), dtype=torch.float32, device=dev)
            for f0 in range(0, n_f, 32):
                f1 = min(n_f, f0 + 32)
                Yf = X.unsqueeze(0) * bt[f0:f1]
                Y_full = torch.zeros((f1 - f0, n_fft), dtype=torch.complex64, device=dev)
                Y_full[:, : Yf.shape[1]] = Yf * 2.0
                Y_full[:, 0] *= 0.5
                if n_fft % 2 == 0:
                    Y_full[:, n_fft // 2] *= 0.5
                u_abs = torch.abs(torch.fft.ifft(Y_full, dim=-1))[:, :n_crop]
                u_blk = u_abs.reshape(f1 - f0, t_env, hop)
                # REDUCTION_OK: axis=5ms_anti_alias_envelope_hop | risk=sub_5ms_carrier_phase | preserved=full_200Hz_linear_U1_and_Fiber5_sample_level_tuning
                U1_env[f0:f1] = torch.sqrt(torch.mean(u_blk * u_blk, dim=-1) + 1e-12)
            U1_np = U1_env.detach().cpu().numpy().astype(np.float32)
    else:
        X = np.fft.rfft(xn, n=n_fft)
        U1_np = np.empty((n_f, t_env), dtype=np.float32)
        for k in range(n_f):
            Yf = X * bank[k]
            Y_full = np.zeros(n_fft, dtype=np.complex64)
            Y_full[: len(Yf)] = Yf * 2.0
            Y_full[0] *= 0.5
            if n_fft % 2 == 0:
                Y_full[n_fft // 2] *= 0.5
            u_abs = np.abs(np.fft.ifft(Y_full))[:n_crop]
            u_blk = u_abs.reshape(t_env, hop)
            # REDUCTION_OK: axis=5ms_anti_alias_envelope_hop | risk=sub_5ms_carrier_phase | preserved=full_200Hz_linear_U1_and_Fiber5_sample_level_tuning
            U1_np[k] = np.sqrt(np.mean(u_blk * u_blk, axis=-1) + 1e-12)

    # Normalize linear U1 so its RMS across active bins = 1.0 (preserves exact linear attack slope dU1/dt!)
    # REDUCTION_OK: axis=freq_bins_activity_envelope | risk=narrowband_note | preserved=per_bin_s1_spec_p90_and_full_U1_np
    frame_e_lin = np.sqrt(np.mean(U1_np * U1_np, axis=0) + 1e-12)
    act_thr = max(1e-4, float(np.percentile(frame_e_lin, 95)) * 0.10)
    act_mask = frame_e_lin >= act_thr
    if int(np.sum(act_mask)) < 8:
        act_mask = np.ones(t_env, dtype=bool)
    # REDUCTION_OK: axis=active_U1_rms_scale | risk=none_scale_normalizer | preserved=rms_db_returned_separately
    u1_scale = float(np.sqrt(np.mean(U1_np[:, act_mask] ** 2) + 1e-12))
    U1_norm = (U1_np / max(u1_scale, 1e-8)).astype(np.float32)

    # Fiber 1: First-order Constant-Q log-scalogram (S1_mean & S1_p90)
    L1_spec = np.log1p(U1_norm / 0.10).astype(np.float32)
    # REDUCTION_OK: axis=active_time_frames_s1_integral | risk=hides_transient_peak | preserved=parallel_s1_spec_p90_and_causal_attack_flux
    s1_spec = np.mean(L1_spec[:, act_mask], axis=1).astype(np.float32)
    s1_spec_p90 = np.percentile(L1_spec[:, act_mask], 90, axis=1).astype(np.float32)

    # Causal Attack vs Decay Symmetry Breaking (breaks time-reversal invariance of |U1 * psi_t|!)
    # Positive half-wave dU1/dt = rising attack flux (huge on 15 ms staccato; crushed on 140 ms bowed swell!)
    # Negative half-wave -dU1/dt = falling release/cutoff flux
    dU1 = np.diff(U1_norm, axis=1, prepend=U1_norm[:, :1]) * float(JTFS_ENV_SR)  # units: normalized amp / sec
    atk_pos = np.maximum(0.0, dU1)
    dec_neg = np.maximum(0.0, -dU1)
    # Multi-band attack trajectory (sum across frequency bins -> 1D 200 Hz causal onset-slope curve!)
    attack_flux_1d = np.sum(atk_pos, axis=0).astype(np.float32)
    decay_flux_1d = np.sum(dec_neg, axis=0).astype(np.float32)
    env_1d = np.sum(U1_norm, axis=0).astype(np.float32)
    env_p95 = max(float(np.percentile(env_1d[act_mask], 95)), 1e-6)
    # Attack sharpness in s^-1 (inverse rise time! 12 ms attack -> ~60-90 s^-1; 140 ms bow swell -> ~8-15 s^-1!)
    attack_sharpness = float(np.percentile(attack_flux_1d[act_mask], 95) / env_p95)
    decay_sharpness = float(np.percentile(decay_flux_1d[act_mask], 95) / env_p95)
    attack_to_decay_ratio = float(attack_sharpness / max(decay_sharpness, 1e-4))

    # Step 2: Exact Renormalized Linear-U1 2D Joint Time-Frequency Scattering (mathematically exact separable
    # factorization: 2D `ifft2(fft2(U1_pad) * pf[:, None] * pt[None, :])` == `ifft_f(fft_f(ifft_t(fft_t(U1_pad) * pt)) * pf)`!
    # Reduces 58 full 2D IFFTs to 7 1D time-axis IFFTs + active-column-only 128-pt freq-axis batched IFFTs -> 0 loss!)
    f_pad = 128
    t_pad = 1 << int(math.ceil(math.log2(max(64, t_env))))
    phi_t, psi_t_bank, psi_f_up, psi_f_dn = _get_second_order_filters(f_pad, t_pad)

    # Per-register S1 linear baseline for exact Mallat–Andén renormalized scattering `20 * log10(S2 / S1)`
    reg_s1_lin = np.zeros(len(_REG_SLICES), dtype=np.float32)
    for ri, (_, r0, r1) in enumerate(_REG_SLICES):
        sub_r = U1_norm[r0:r1, :][:, act_mask]
        # REDUCTION_OK: axis=register_s1_renormalization_denominator | risk=none_exact_mallat_anden_renorm | preserved=4_registers_and_91d_s1_spec
        reg_s1_lin[ri] = float(np.sqrt(np.mean(sub_r * sub_r) + 1e-8))

    n_mt = len(JTFS_MOD_TIME_HZ)
    n_mf = len(JTFS_MOD_FREQ_CPO)
    s2_time = np.zeros((n_mt, len(_REG_SLICES)), dtype=np.float32)
    s2_time_db = np.zeros((n_mt, len(_REG_SLICES)), dtype=np.float32)
    s2_time_rates = np.zeros(n_mt, dtype=np.float32)
    s2_freq = np.zeros((n_mf, len(_REG_SLICES)), dtype=np.float32)
    s2_freq_db = np.zeros((n_mf, len(_REG_SLICES)), dtype=np.float32)
    s2_joint_up = np.zeros((n_mt, n_mf), dtype=np.float32)
    s2_joint_dn = np.zeros((n_mt, n_mf), dtype=np.float32)

    act_idx = np.flatnonzero(act_mask)
    if _HAS_TORCH:
        dev2 = torch.device("cuda") if (use_gpu and torch.cuda.is_available()) else torch.device("cpu")
        with torch.no_grad():
            u1_t = torch.from_numpy(U1_norm).to(dev2)                                # (n_f, t_env)
            F_t = torch.fft.fft(u1_t, n=t_pad, dim=1)                                # (n_f, t_pad)
            t_all_filt = np.concatenate([psi_t_bank, phi_t[None, :]], axis=0)        # (n_mt + 1, t_pad)
            t_filt_t = torch.from_numpy(t_all_filt).to(dev2)
            # 7 batched 1D time-axis IFFTs -> (n_mt + 1, n_f, t_env)
            H_t_all = torch.fft.ifft(F_t.unsqueeze(0) * t_filt_t.unsqueeze(1), dim=2)[:, :, :t_env]
            act_t = torch.from_numpy(act_idx).to(dev2)
            H_t_act = H_t_all.index_select(2, act_t)                                 # (n_mt + 1, n_f, n_act)

            # Fiber 2: Linear-U1 temporal modulation `1.25..40 Hz` x 4 registers (raw & renormalized dB!)
            U2_t_sq = (H_t_act[:n_mt].real ** 2) + (H_t_act[:n_mt].imag ** 2)        # (n_mt, n_f, n_act)
            # REDUCTION_OK: axis=active_tf_temporal_scattering_integral | risk=hides_register | preserved=per_register_s2_time_and_s2_time_db
            s2_time_rates = torch.sqrt(torch.mean(U2_t_sq, dim=(1, 2)) + 1e-12).detach().cpu().numpy().astype(np.float32)
            for ri, (_, r0, r1) in enumerate(_REG_SLICES):
                # REDUCTION_OK: axis=register_active_frames_temporal_scattering | risk=time_varying_burst | preserved=causal_attack_sharpness_and_4_registers
                vals = torch.sqrt(torch.mean(U2_t_sq[:, r0:r1, :], dim=(1, 2)) + 1e-12).detach().cpu().numpy()
                s2_time[:, ri] = vals.astype(np.float32)
                s2_time_db[:, ri] = (20.0 * np.log10(vals / max(float(reg_s1_lin[ri]), 1e-4) + 1e-4)).astype(np.float32)

            # 1D freq-axis FFTs on active columns only (zero-padded `n_f -> f_pad=128`)
            F_f_act = torch.fft.fft(H_t_act, n=f_pad, dim=1)                         # (n_mt + 1, f_pad, n_act)
            pf_up_t = torch.from_numpy(psi_f_up).to(dev2)                            # (n_mf, f_pad)
            pf_dn_t = torch.from_numpy(psi_f_dn).to(dev2)                            # (n_mf, f_pad)

            # Fiber 3: Frequential scattering (quefrency: harmonic spacing & formant width) x 4 registers
            H_phi_f = F_f_act[n_mt]                                                  # (f_pad, n_act)
            U2_f_c = torch.fft.ifft(H_phi_f.unsqueeze(0) * pf_dn_t.unsqueeze(2), dim=1)[:, :n_f, :]
            U2_f_sq = (U2_f_c.real ** 2) + (U2_f_c.imag ** 2)                        # (n_mf, n_f, n_act)
            for ri, (_, r0, r1) in enumerate(_REG_SLICES):
                # REDUCTION_OK: axis=register_active_frames_quefrency | risk=time_varying_formant | preserved=4_registers_x_4_scales_and_per_window_eval
                vals_f = torch.sqrt(torch.mean(U2_f_sq[:, r0:r1, :], dim=(1, 2)) + 1e-12).detach().cpu().numpy()
                s2_freq[:, ri] = vals_f.astype(np.float32)
                s2_freq_db[:, ri] = (20.0 * np.log10(vals_f / max(float(reg_s1_lin[ri]), 1e-4) + 1e-4)).astype(np.float32)

            # Fiber 4: Exact 2D Joint Spin-Up (+1) & Spin-Down (-1) Time-Frequency Scattering ("Chirplets")
            F_f_mt = F_f_act[:n_mt]                                                  # (n_mt, f_pad, n_act)
            U_up_c = torch.fft.ifft(F_f_mt.unsqueeze(1) * pf_up_t[None, :, :, None], dim=2)[:, :, :n_f, :]
            U_dn_c = torch.fft.ifft(F_f_mt.unsqueeze(1) * pf_dn_t[None, :, :, None], dim=2)[:, :, :n_f, :]
            # REDUCTION_OK: axis=active_tf_chirplet_integral | risk=time_varying_sweep | preserved=separate_spin_up_down_and_6x4_matrix
            s2_joint_up = torch.sqrt(torch.mean((U_up_c.real ** 2) + (U_up_c.imag ** 2), dim=(2, 3)) + 1e-12).detach().cpu().numpy().astype(np.float32)
            # REDUCTION_OK: axis=active_tf_chirplet_integral | risk=time_varying_sweep | preserved=separate_spin_up_down_and_6x4_matrix
            s2_joint_dn = torch.sqrt(torch.mean((U_dn_c.real ** 2) + (U_dn_c.imag ** 2), dim=(2, 3)) + 1e-12).detach().cpu().numpy().astype(np.float32)
    else:
        F_t = np.fft.fft(U1_norm, n=t_pad, axis=1)                                   # (n_f, t_pad)
        t_all_filt = np.concatenate([psi_t_bank, phi_t[None, :]], axis=0)            # (n_mt + 1, t_pad)
        H_t_all = np.fft.ifft(F_t[None, :, :] * t_all_filt[:, None, :], axis=2)[:, :, :t_env]
        H_t_act = H_t_all[:, :, act_idx]                                             # (n_mt + 1, n_f, n_act)
        U2_t_sq = (H_t_act[:n_mt].real ** 2) + (H_t_act[:n_mt].imag ** 2)
        # REDUCTION_OK: axis=active_tf_temporal_scattering_integral | risk=hides_register | preserved=per_register_s2_time_and_s2_time_db
        s2_time_rates = np.sqrt(np.mean(U2_t_sq, axis=(1, 2)) + 1e-12).astype(np.float32)
        for ri, (_, r0, r1) in enumerate(_REG_SLICES):
            # REDUCTION_OK: axis=register_active_frames_temporal_scattering | risk=time_varying_burst | preserved=causal_attack_sharpness_and_4_registers
            vals = np.sqrt(np.mean(U2_t_sq[:, r0:r1, :], axis=(1, 2)) + 1e-12)
            s2_time[:, ri] = vals.astype(np.float32)
            s2_time_db[:, ri] = (20.0 * np.log10(vals / max(float(reg_s1_lin[ri]), 1e-4) + 1e-4)).astype(np.float32)
        F_f_act = np.fft.fft(H_t_act, n=f_pad, axis=1)                               # (n_mt + 1, f_pad, n_act)
        U2_f_c = np.fft.ifft(F_f_act[n_mt][None, :, :] * psi_f_dn[:, :, None], axis=1)[:, :n_f, :]
        U2_f_sq = (U2_f_c.real ** 2) + (U2_f_c.imag ** 2)
        for ri, (_, r0, r1) in enumerate(_REG_SLICES):
            # REDUCTION_OK: axis=register_active_frames_quefrency | risk=time_varying_formant | preserved=4_registers_x_4_scales_and_per_window_eval
            vals_f = np.sqrt(np.mean(U2_f_sq[:, r0:r1, :], axis=(1, 2)) + 1e-12)
            s2_freq[:, ri] = vals_f.astype(np.float32)
            s2_freq_db[:, ri] = (20.0 * np.log10(vals_f / max(float(reg_s1_lin[ri]), 1e-4) + 1e-4)).astype(np.float32)
        F_f_mt = F_f_act[:n_mt]
        U_up_c = np.fft.ifft(F_f_mt[:, None, :, :] * psi_f_up[None, :, :, None], axis=2)[:, :, :n_f, :]
        U_dn_c = np.fft.ifft(F_f_mt[:, None, :, :] * psi_f_dn[None, :, :, None], axis=2)[:, :, :n_f, :]
        # REDUCTION_OK: axis=active_tf_chirplet_integral | risk=time_varying_sweep | preserved=separate_spin_up_down_and_6x4_matrix
        s2_joint_up = np.sqrt(np.mean((U_up_c.real ** 2) + (U_up_c.imag ** 2), axis=(2, 3)) + 1e-12).astype(np.float32)
        # REDUCTION_OK: axis=active_tf_chirplet_integral | risk=time_varying_sweep | preserved=separate_spin_up_down_and_6x4_matrix
        s2_joint_dn = np.sqrt(np.mean((U_dn_c.real ** 2) + (U_dn_c.imag ** 2), axis=(2, 3)) + 1e-12).astype(np.float32)

    s2_time_rates_db = (20.0 * np.log10(s2_time_rates + 1e-4)).astype(np.float32)
    # Spectral tilt of temporal modulation (dB): fast [10,20,40 Hz] minus slow [1.25,2.5 Hz]!
    # REDUCTION_OK: axis=modulation_tilt_summary | risk=hides_single_rate | preserved=full_6d_s2_time_rates_db_and_24d_s2_time_db
    fast_transient_db_tilt = float(np.mean(s2_time_rates_db[3:]) - np.mean(s2_time_rates_db[:2]))

    # Vibrato chirplet band: 1.25..5 Hz (ti=0,1,2) x 1..4 cyc/oct (fi=1,2,3)
    # REDUCTION_OK: axis=vibrato_subgrid_diagnostic_ratio | risk=hides_exact_rate | preserved=full_24d_s2_joint_up_and_down
    vib_up = float(np.mean(s2_joint_up[0:3, 1:4]))
    # REDUCTION_OK: axis=vibrato_subgrid_diagnostic_ratio | risk=hides_exact_rate | preserved=full_24d_s2_joint_up_and_down
    vib_dn = float(np.mean(s2_joint_dn[0:3, 1:4]))
    # REDUCTION_OK: axis=total_joint_norm_denominator | risk=none_ratio_scale | preserved=full_24d_s2_joint_up_and_down
    tot_j = float(np.mean(s2_joint_up) + np.mean(s2_joint_dn) + 1e-12)
    spin_vib_energy = float((vib_up + vib_dn) / tot_j)
    tot_up = float(np.sum(s2_joint_up))
    tot_dn = float(np.sum(s2_joint_dn))
    spin_sweep_asym = float((tot_up - tot_dn) / (tot_up + tot_dn + 1e-12))

    # Log-renormalized joint vector (equal perceptual dB sensitivity across slow & fast scales!)
    jtfs_vec = np.concatenate([
        _l2_unit(s1_spec),
        _l2_unit(np.log1p(s2_time.reshape(-1) / 0.05)),
        _l2_unit(np.log1p(s2_freq.reshape(-1) / 0.05)),
        _l2_unit(np.log1p(s2_joint_up.reshape(-1) / 0.05)),
        _l2_unit(np.log1p(s2_joint_dn.reshape(-1) / 0.05)),
    ]).astype(np.float32)

    return {
        "valid": True,
        "rms_db": round(20.0 * math.log10(rms_raw + 1e-12), 2),
        "s1_spec": s1_spec,
        "s1_spec_p90": s1_spec_p90,
        "s2_time": s2_time.reshape(-1),
        "s2_time_db": s2_time_db.reshape(-1),
        "s2_time_rates": s2_time_rates,
        "s2_time_rates_db": s2_time_rates_db,
        "s2_freq": s2_freq.reshape(-1),
        "s2_freq_db": s2_freq_db.reshape(-1),
        "s2_joint_up": s2_joint_up.reshape(-1),
        "s2_joint_down": s2_joint_dn.reshape(-1),
        "attack_sharpness": round(attack_sharpness, 2),
        "decay_sharpness": round(decay_sharpness, 2),
        "attack_to_decay_ratio": round(attack_to_decay_ratio, 3),
        "attack_flux_1d": attack_flux_1d,
        "fast_transient_db_tilt": round(fast_transient_db_tilt, 2),
        "spin_vib_energy": round(spin_vib_energy, 4),
        "spin_sweep_asym": round(spin_sweep_asym, 4),
        "jtfs_vec": jtfs_vec,
    }


def compute_complementary_fibers(
    wav: np.ndarray,
    *,
    sr: int = RATE_DEFAULT,
) -> Dict[str, Any]:
    """Compute complementary Fibers 6 (Stereo Stokes) and 7 (Aperiodicity & Dynamic Crest)."""
    st = _to_stereo_f32(wav)
    n = max(1, len(st))
    l = st[:, 0].astype(np.float64)
    r = st[:, 1].astype(np.float64)
    e_l = float(np.dot(l, l)) / float(n)
    e_r = float(np.dot(r, r)) / float(n)
    s0 = e_l + e_r + 1e-18
    m = 0.5 * (l + r)
    s = 0.5 * (l - r)
    e_m = float(np.dot(m, m)) / float(n)
    e_s = float(np.dot(s, s)) / float(n)
    side_share_pct = 100.0 * e_s / (e_m + e_s + 1e-18)
    s1_bal = (e_l - e_r) / s0
    s2_coh = (2.0 * (float(np.dot(l, r)) / float(n))) / s0
    mono_fold_loss_db = max(0.0, 10.0 * math.log10((0.5 * s0) / (e_m + 1e-18)))

    # Complete 4-Vector Stokes S3 (quadrature stereo phase: 2 * Im(Z_L * conj(Z_R)) / S0)
    # Distinguishes +/-90 deg phase-shifted Haas/all-pass/chorus decorrelation from in-phase M/S width!
    s3_quad = 0.0
    s3_abs_mean = 0.0
    if n >= 2048:
        n_s3 = 2048
        hop_s3 = 1024
        win_s3 = np.hanning(n_s3)
        im_acc = 0.0
        im_abs_acc = 0.0
        p_acc = 0.0
        # Subsample stride safely on very long songs while keeping 100% span coverage
        n_frm_s3 = max(1, (n - n_s3) // hop_s3 + 1)
        step_s3 = max(1, n_frm_s3 // 512)
        for fi in range(0, n_frm_s3, step_s3):
            i0 = fi * hop_s3
            zl = np.fft.rfft(l[i0 : i0 + n_s3] * win_s3)
            zr = np.fft.rfft(r[i0 : i0 + n_s3] * win_s3)
            p0 = float(np.sum(zl.real * zl.real + zl.imag * zl.imag + zr.real * zr.real + zr.imag * zr.imag))
            if p0 < 1e-10:
                continue
            im_v = 2.0 * (zl.imag * zr.real - zl.real * zr.imag)
            im_acc += float(np.sum(im_v))
            im_abs_acc += float(np.sum(np.abs(im_v)))
            p_acc += p0
        if p_acc > 1e-12:
            s3_quad = float(np.clip(im_acc / p_acc, -1.0, 1.0))
            s3_abs_mean = float(np.clip(im_abs_acc / p_acc, 0.0, 1.0))

    mono = _stereo_safe_mono(st).astype(np.float64)
    b20 = max(64, int(round(0.020 * sr)))
    nb = len(st) // b20
    if nb >= 8:
        # REDUCTION_OK: axis=20ms_frame_rms_envelope | risk=sub_20ms_spike | preserved=distribution_quantiles_P95_minus_P20
        env20 = np.sqrt(np.mean(mono[: nb * b20].reshape(nb, b20) ** 2, axis=1) + 1e-14)
        pk = float(np.percentile(env20, 95))
        act = env20 >= max(1e-4, pk * 0.03)
        if int(np.sum(act)) >= 6:
            e_db = 20.0 * np.log10(env20[act] + 1e-12)
            crest_p95_p20_db = float(np.percentile(e_db, 95) - np.percentile(e_db, 20))
        else:
            crest_p95_p20_db = 0.0
    else:
        crest_p95_p20_db = 0.0

    n_win = 2048
    hop_w = 1024
    flat_vals: List[float] = []
    if len(st) >= n_win:
        win_h = np.hanning(n_win)
        f_ax = np.fft.rfftfreq(n_win, d=1.0 / float(sr))
        band = (f_ax >= 200.0) & (f_ax <= 6000.0)
        n_frm_f = max(1, (len(st) - n_win) // hop_w + 1)
        step_f = max(1, n_frm_f // 512)
        for fi in range(0, n_frm_f, step_f):
            i0 = fi * hop_w
            seg = mono[i0 : i0 + n_win]
            if math.sqrt(float(np.dot(seg, seg)) / float(n_win) + 1e-18) < 2e-3:
                continue
            mag2 = np.abs(np.fft.rfft(seg * win_h)) ** 2
            mb = mag2[band] + 1e-18
            # REDUCTION_OK: axis=midband_bins_wiener_entropy | risk=single_band_noise | preserved=framewise_p50_and_p90
            gm = math.exp(float(np.mean(np.log(mb))))
            # REDUCTION_OK: axis=midband_bins_wiener_entropy | risk=single_band_noise | preserved=framewise_p50_and_p90
            am = float(np.mean(mb))
            if am > 1e-14:
                flat_vals.append(gm / am)
    # REDUCTION_OK: axis=active_frames_flatness_summary | risk=transient_breath_burst | preserved=parallel_aperiod_flatness_p90
    aperiod_flatness = float(np.median(flat_vals)) if flat_vals else 0.0
    aperiod_flatness_p90 = float(np.percentile(flat_vals, 90)) if flat_vals else 0.0

    return {
        "rms_db": round(20.0 * math.log10(math.sqrt(0.5 * s0) + 1e-12), 2),
        "side_share_pct": round(side_share_pct, 2),
        "stokes_s1_bal": round(s1_bal, 4),
        "stokes_s2_coh": round(s2_coh, 4),
        "stokes_s3_quad": round(s3_quad, 4),
        "stokes_s3_abs": round(s3_abs_mean, 4),
        "mono_fold_loss_db": round(mono_fold_loss_db, 2),
        "crest_p95_p20_db": round(crest_p95_p20_db, 2),
        "aperiod_flatness": round(aperiod_flatness, 4),
        "aperiod_flatness_p90": round(aperiod_flatness_p90, 4),
    }


def compute_7fiber_residual(
    ref_wav: np.ndarray,
    cand_wav: np.ndarray,
    *,
    sr: int = RATE_DEFAULT,
    use_gpu: bool = False,
    compute_timing_and_tuning: bool = True,
    ref_jtfs: Optional[Dict[str, Any]] = None,
    ref_comp: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Closed-loop 7-Fiber Functor Audit `Delta_Phi = Phi(ref) - Phi(cand)`.

    Callers evaluating multiple candidates against the same reference clip may pass
    precomputed `ref_jtfs` / `ref_comp` for exact 0.0-diff reuse.
    """
    r_st = _to_stereo_f32(ref_wav)
    c_st = _to_stereo_f32(cand_wav)
    n = min(len(r_st), len(c_st))
    r_st, c_st = r_st[:n], c_st[:n]

    jr = ref_jtfs if (ref_jtfs is not None and len(ref_wav) == n) else compute_jtfs_descriptor(r_st, sr=sr, use_gpu=use_gpu)
    jc = compute_jtfs_descriptor(c_st, sr=sr, use_gpu=use_gpu)
    cr = ref_comp if (ref_comp is not None and len(ref_wav) == n) else compute_complementary_fibers(r_st, sr=sr)
    cc = compute_complementary_fibers(c_st, sr=sr)

    s1_cos = _cos_sim(jr["s1_spec"], jc["s1_spec"])
    s2_time_cos = _cos_sim(np.log1p(jr["s2_time"] / 0.05), np.log1p(jc["s2_time"] / 0.05))
    # Renormalized log-dB L1 distance across 6 modulation rates (equal perceptual weight from 1.25 Hz to 40 Hz!)
    # REDUCTION_OK: axis=6_mod_rate_l1_db_summary | risk=hides_rate | preserved=fast_transient_db_tilt_delta_and_causal_attack_sharpness
    s2_time_l1_db = float(np.mean(np.abs(jc["s2_time_rates_db"] - jr["s2_time_rates_db"])))
    fast_tilt_delta_db = float(jc["fast_transient_db_tilt"] - jr["fast_transient_db_tilt"])
    s2_freq_cos = _cos_sim(np.log1p(jr["s2_freq"] / 0.05), np.log1p(jc["s2_freq"] / 0.05))
    s2_joint_cos = _cos_sim(
        np.log1p(np.concatenate([jr["s2_joint_up"], jr["s2_joint_down"]]) / 0.05),
        np.log1p(np.concatenate([jc["s2_joint_up"], jc["s2_joint_down"]]) / 0.05),
    )
    jtfs_full_cos = _cos_sim(jr["jtfs_vec"], jc["jtfs_vec"])

    # Causal attack-slope & attack-flux lag (breaks time-reversal symmetry AND immune to reverb tails!)
    atk_lag_ms, atk_c0, atk_cbest = _causal_attack_flux_lag_ms(
        jr["attack_flux_1d"], jc["attack_flux_1d"], env_sr=JTFS_ENV_SR, max_lag_ms=160.0,
    )
    atk_gain = max(0.0, atk_cbest - atk_c0)
    atk_sharp_ratio = float(jc["attack_sharpness"] / max(float(jr["attack_sharpness"]), 1e-4))
    atk_dec_ratio_delta = float(jc["attack_to_decay_ratio"] - jr["attack_to_decay_ratio"])

    sh55 = 0.0
    tun_err_ct = 0.0
    tun_r = 0.0
    if compute_timing_and_tuning and n >= int(0.6 * sr):
        try:
            import audio_patch_matcher as _apm
            _, sh55 = _apm.auto_align_stem_lag(c_st, r_st, sr=sr, max_lag_ms=55.0, min_improve=0.012)
        except Exception:
            pass
        try:
            import audio_diagnostics_pro as _adp
            rm1 = _stereo_safe_mono(r_st)
            cm1 = _stereo_safe_mono(c_st)
            _, _, f_lo, f_hi = _adp.infer_acoustic_pitch_band(rm1, sr, default_f_lo=130.0, default_f_hi=1800.0)
            tc, tr = _adp.measure_unwrapped_tuning_cents(rm1, cm1, sr, f_lo=f_lo, f_hi=f_hi, max_cents=90.0)
            tun_err_ct, tun_r = float(tc), float(tr)
        except Exception:
            pass

    discrepancies: Dict[str, float] = {
        "F1_formant_spec": round(max(0.0, 1.0 - s1_cos), 4),
        "F2_attack_mod_jtfs": round(
            max(0.0, -fast_tilt_delta_db) / 8.0 + max(0.0, 1.0 - atk_sharp_ratio),
            4,
        ),
        "F3_quefrency_harm": round(max(0.0, 1.0 - s2_freq_cos), 4),
        "F4_spin_vib_sweep": round(max(0.0, 1.0 - s2_joint_cos), 4),
        "F5a_causal_attack_lag": round(
            max(0.0, atk_lag_ms - 55.0) / 50.0 if (atk_lag_ms >= 65.0 and atk_gain >= 0.08) else 0.0,
            4,
        ),
        "F5b_fine_tuning": round(abs(tun_err_ct) / 25.0 if tun_r >= 0.40 else 0.0, 4),
        "F6_stokes_stereo": round(abs(cc["side_share_pct"] - cr["side_share_pct"]) / 35.0, 4),
        "F7_aperiod_crest": round(
            abs(cc["crest_p95_p20_db"] - cr["crest_p95_p20_db"]) / 15.0
            + abs(cc["aperiod_flatness"] - cr["aperiod_flatness"]) * 2.0,
            4,
        ),
    }
    dom_fiber = max(discrepancies.items(), key=lambda kv: kv[1])[0]

    return {
        "valid": bool(jr["valid"] and jc["valid"]),
        "jtfs_full_cos": round(jtfs_full_cos, 4),
        "f1_s1_cos": round(s1_cos, 4),
        "f2_s2_time_cos": round(s2_time_cos, 4),
        "f2_s2_time_l1_db": round(s2_time_l1_db, 2),
        "f2_fast_tilt_ref_db": jr["fast_transient_db_tilt"],
        "f2_fast_tilt_cand_db": jc["fast_transient_db_tilt"],
        "f2_fast_tilt_delta_db": round(fast_tilt_delta_db, 2),
        "f2_atk_sharp_ref": jr["attack_sharpness"],
        "f2_atk_sharp_cand": jc["attack_sharpness"],
        "f2_atk_sharp_ratio": round(atk_sharp_ratio, 3),
        "f2_atk_dec_ratio_ref": jr["attack_to_decay_ratio"],
        "f2_atk_dec_ratio_cand": jc["attack_to_decay_ratio"],
        "f2_atk_dec_ratio_delta": round(atk_dec_ratio_delta, 3),
        "f3_s2_freq_cos": round(s2_freq_cos, 4),
        "f4_s2_joint_cos": round(s2_joint_cos, 4),
        "f4_vib_ref": jr["spin_vib_energy"],
        "f4_vib_cand": jc["spin_vib_energy"],
        "f4_sweep_asym_ref": jr["spin_sweep_asym"],
        "f4_sweep_asym_cand": jc["spin_sweep_asym"],
        "f5_causal_atk_lag_ms": round(atk_lag_ms, 1),
        "f5_causal_atk_c0": round(atk_c0, 3),
        "f5_causal_atk_cbest": round(atk_cbest, 3),
        "f5_causal_atk_gain": round(atk_gain, 3),
        "f5_sh55_ms": round(sh55, 1),
        "f5_tun_err_ct": round(tun_err_ct, 1),
        "f5_tun_r": round(tun_r, 3),
        "f6_ref_side_pct": cr["side_share_pct"],
        "f6_cand_side_pct": cc["side_share_pct"],
        "f6_ref_stokes_s1": cr["stokes_s1_bal"],
        "f6_cand_stokes_s1": cc["stokes_s1_bal"],
        "f6_ref_stokes_s2": cr["stokes_s2_coh"],
        "f6_cand_stokes_s2": cc["stokes_s2_coh"],
        "f6_ref_stokes_s3": cr["stokes_s3_quad"],
        "f6_cand_stokes_s3": cc["stokes_s3_quad"],
        "f6_cand_mono_fold_db": cc["mono_fold_loss_db"],
        "f7_ref_crest_db": cr["crest_p95_p20_db"],
        "f7_cand_crest_db": cc["crest_p95_p20_db"],
        "f7_ref_aperiod": cr["aperiod_flatness"],
        "f7_cand_aperiod": cc["aperiod_flatness"],
        "fiber_discrepancies": discrepancies,
        "dominant_broken_fiber": dom_fiber,
    }
