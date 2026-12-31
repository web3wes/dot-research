#!/usr/bin/env python3
"""`G06-S1` Complex-Stereo Front-End & Bug-Fixed `Internal A-I` Perceptual Modes (`R71-Branch-G`).

Implements `studies/G06_S1_upstream_rep/G06_S1_PROTOCOL.md v1.1` (`2b63fdec...`) sections 2 and 3,
carrying all `D-E085-4(a-c)` fixes outside byte-frozen `run_g06_s0_funnel.py`:
- Pure import (`AST top_expr == []`), LF `cr=0`, `0` literal at-signs, `0` edits to `13/13` frozen observers.
- Native `float64` stereo / `complex128`, exact degree-`0` gain invariance (`x -> c x` for `c > 0`,
  `max|delta| <= 1e-12` via homogeneous `c^2` `p_ref = mean(wav**2)` regularization and zero-guards),
  exact `L <-> R` symmetry/equivariance, dynamic Nyquist guard `f_nyq = 0.5 * sr`, zero `NaN`/`Inf`.
- `PACSWBank`: dual-Q (`N_cyc in {4, 10}`, `L in [24, 280] ms`) pitch-adaptive complex stereo-whitened
  bank covering `97` keys (`MIDI [12, 108]`, `h = 1..9`), Parseval density `2 / (nfft * sum(w**2))`,
  `nfft >= 32768` for `L >= 160 ms`, `+/-38 ct` peak integration, guarded background masks (dropping
  out-of-range sidebands), exact `tr(C) = C_LL + C_RR` (fixing `g01_s3:L450` `2x` `I` vs `P_tot` strictly
  inside this new module), real `f_peak_h1` & `h1_is_peak`, uniform `5 ms` demod hop for IF `delta_f`
  (clamped/flagged above `3,412.7 Hz` [`MIDI 104.5`]), and Parseval-matched `S1-0-cal` adapter for
  `g04_s3.infer_frame_g04s3`.
- Dynamic `r_oe` (`E84-G5`): odd-interpolated ratio over valid `m in {1..4}` with `(2m+1)*f_k < f_nyq`,
  emitting `r_oe_valid_m` and `None` + `r_oe_unobs = True` if `0` valid `m` remain.
- `I_erb_smr` (`sec 3a`), `F_hpl` & Kim-Powers `F_1mb2` / `F_1mb2_deb` (`sec 3b`), `E_mod_plv` (`0.32 s`),
  `C_gd_scat` (energy-weighted stereo GD + 2nd-order 3-scale Morlet `{4, 8, 16} Hz`), `B_frft_ridge`
  (pitch-scaled `{-10, -5, 0, +5, +10} st/s`), and isolated non-causal `G_recurrence` (`|dt| > 0.5 s`,
  `MIDI [12, 108]`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO_97 = 12
MIDI_HI_97 = 108
N_KEYS_97 = 97
MIDI_LO_88 = 21
N_KEYS_88 = 88
N_HARM_MAX = 9
ETA_PA_CSW = 1e-3
DEMOD_HOP_S = 0.005
IF_ALIAS_HZ_5MS = 3412.7  # 100 Hz / (2**(50/1200) - 1) -> MIDI 104.5
FS_REF = 32768.0
LN2_OVER_12 = math.log(2.0) / 12.0


def midi_to_hz(k: float) -> float:
    return 440.0 * (2.0 ** ((float(k) - 69.0) / 12.0))


def hz_to_erb(f_hz: np.ndarray) -> np.ndarray:
    return 21.4 * np.log10(1.0 + 0.00437 * np.maximum(np.asarray(f_hz, dtype=np.float64), 0.0))


def erb_to_hz(e: np.ndarray) -> np.ndarray:
    return (np.power(10.0, np.asarray(e, dtype=np.float64) / 21.4) - 1.0) / 0.00437


def signal_power_ref(wav: np.ndarray) -> float:
    """Exact homogeneous `c^2` reference power `mean(wav**2)` (`0.0` iff identically silent)."""
    if wav.size == 0:
        return 0.0
    p = float(np.mean(wav[:, 0] * wav[:, 0] + wav[:, 1] * wav[:, 1])) * 0.5
    return p if (math.isfinite(p) and p > 0.0) else 0.0


def cov_to_bloch6(C: np.ndarray) -> np.ndarray:
    """Map `2x2` Hermitian covariance `(..., 2, 2)` to `6`-ch Bloch with `P6[0]+P6[1] == tr(C)`."""
    pl = np.real(C[..., 0, 0])
    pr = np.real(C[..., 1, 1])
    re_lr = np.real(C[..., 0, 1])
    im_lr = np.imag(C[..., 0, 1])
    pm = 0.5 * (pl + pr + 2.0 * re_lr)
    ps = 0.5 * (pl + pr - 2.0 * re_lr)
    pcp = 0.5 * (pl + pr + 2.0 * im_lr)
    pcm = 0.5 * (pl + pr - 2.0 * im_lr)
    return np.stack([pl, pr, pm, ps, pcp, pcm], axis=-1)


def eigvals_2x2_herm(cLL: np.ndarray, cRR: np.ndarray, cLR: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form sorted eigenvalues `(lam_max, lam_min)` for vectorized `2x2` Hermitian matrices."""
    tr = cLL + cRR
    diff = cLL - cRR
    abs2 = cLR.real * cLR.real + cLR.imag * cLR.imag
    disc = np.sqrt(np.maximum(diff * diff + 4.0 * abs2, 0.0))
    l1 = np.maximum(0.5 * (tr + disc), 0.0)
    l2 = np.maximum(0.5 * (tr - disc), 0.0)
    return l1, l2


def snr_sp_2x2_batch(
    cLL: np.ndarray, cRR: np.ndarray, cLR: np.ndarray,
    bLL: np.ndarray, bRR: np.ndarray, bLR: np.ndarray,
    p_ref: float, eta: float = ETA_PA_CSW,
) -> np.ndarray:
    """Vectorized exact degree-`0` `10 log10 lambda_max(B_reg^{-1/2} C B_reg^{-1/2})`.

    Uses `reg = eta * max(tr_b, tr_c) + 1e-8 * p_ref` (exact `c^2` homogeneous, preserves
    `lambda_max <= 1/eta = +30 dB`, lowers global broadband floor from `-30 dB` to `-80 dB`
    so quiet `-24..-36 dB` bass notes such as `M9_09` are not artificially capped).
    """
    if p_ref <= 0.0:
        return np.zeros_like(cLL, dtype=np.float64)
    tr_c = cLL + cRR
    tr_b = bLL + bRR
    reg = eta * np.maximum(tr_b, tr_c) + 1e-8 * p_ref
    reg = np.maximum(reg, 1e-30 * p_ref)
    a00 = bLL + reg
    a11 = bRR + reg
    a01 = bLR
    det_b = np.maximum(a00 * a11 - (a01.real * a01.real + a01.imag * a01.imag), 1e-24 * reg * reg)
    # B_reg^{-1} * C has trace T and det D = det(C)/det(B)
    inv00 = a11 / det_b
    inv11 = a00 / det_b
    inv01 = -a01 / det_b
    tr_m = inv00 * cLL + inv11 * cRR + 2.0 * (inv01.real * cLR.real + inv01.imag * cLR.imag)
    det_c = np.maximum(cLL * cRR - (cLR.real * cLR.real + cLR.imag * cLR.imag), 0.0)
    det_m = det_c / det_b
    disc = np.sqrt(np.maximum(tr_m * tr_m - 4.0 * det_m, 0.0))
    lam_max = np.maximum(0.5 * (tr_m + disc), 1e-20)
    out = np.where((tr_c <= 0.0) & (tr_b <= 0.0), 0.0, 10.0 * np.log10(lam_max))
    return out


def snr_sp_from_cov(C: np.ndarray, B: np.ndarray, p_ref: float, eta: float = ETA_PA_CSW) -> float:
    """Scalar exact degree-`0` `10 log10 lambda_max(B_reg^{-1/2} C B_reg^{-1/2})`."""
    val = snr_sp_2x2_batch(
        np.asarray([float(np.real(C[0, 0]))]),
        np.asarray([float(np.real(C[1, 1]))]),
        np.asarray([complex(C[0, 1])]),
        np.asarray([float(np.real(B[0, 0]))]),
        np.asarray([float(np.real(B[1, 1]))]),
        np.asarray([complex(B[0, 1])]),
        p_ref=p_ref, eta=eta,
    )
    return float(val[0])


def stokes_unit(C: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Return `(u_3d, tr_C, rho_2)` where `rho_2 = lam_min / (lam_max + lam_min) in [0, 0.5]`."""
    c00 = float(np.real(C[0, 0]))
    c11 = float(np.real(C[1, 1]))
    c01 = complex(C[0, 1])
    tr = c00 + c11
    if tr <= 0.0:
        return np.zeros(3, dtype=np.float64), 0.0, 0.0
    u = np.array([(c00 - c11) / tr, 2.0 * c01.real / tr, 2.0 * c01.imag / tr], dtype=np.float64)
    l1, l2 = eigvals_2x2_herm(np.asarray([c00]), np.asarray([c11]), np.asarray([c01]))
    denom = float(l1[0] + l2[0])
    rho2 = float(l2[0] / denom) if denom > 0.0 else 0.0
    return u, tr, rho2


def stokes_distance(u1: np.ndarray, u2: np.ndarray) -> float:
    """`L <-> R` invariant geodesic chord distance `0.5 * ||u1 - u2||_2` in `[0, 1]`."""
    return float(0.5 * np.linalg.norm(u1 - u2))


def compute_r_oe_from_powers(
    h_pow: np.ndarray,
    h_valid: np.ndarray,
    f_k: float,
    f_nyq: float,
    p_ref: float,
) -> Tuple[Optional[float], int, bool]:
    """Dynamic Nyquist-guarded odd-interpolated `r_oe` (`E84-G5`, `h_pow` len `>= 9`, zero-based `h - 1`).

    Evaluates `m in {1..4}` (even `2m` vs geometric-mean neighbors `sqrt(E_{2m-1} * E_{2m+1})`,
    `G06_CONTRACT.md:L129`) strictly when `(2m + 1) * f_k < f_nyq - 1 Hz`.
    Returns `(r_oe_or_None, valid_m_count, r_oe_unobs)`.
    """
    if p_ref <= 0.0:
        vm = sum(
            1 for m in (1, 2, 3, 4)
            if (2 * m + 1) * f_k < f_nyq - 1.0 and (2 * m) < len(h_pow)
            and bool(h_valid[2 * m - 1] and h_valid[2 * m - 2] and h_valid[2 * m])
        )
        return (0.0, vm, False) if vm > 0 else (None, 0, True)
    eps = 1e-12 * p_ref
    vals: List[float] = []
    for m in (1, 2, 3, 4):
        if (2 * m + 1) * f_k >= f_nyq - 1.0:
            continue
        i_e = 2 * m - 1
        i_lo = 2 * m - 2
        i_hi = 2 * m
        if i_hi >= len(h_pow):
            continue
        if not (h_valid[i_e] and h_valid[i_lo] and h_valid[i_hi]):
            continue
        pe = max(float(h_pow[i_e]), 0.0)
        po = math.sqrt(max(float(h_pow[i_lo]), 0.0) * max(float(h_pow[i_hi]), 0.0))
        vals.append(math.log((pe + eps) / (po + eps)))
    if not vals:
        return None, 0, True
    return float(sum(vals) / len(vals)), len(vals), False


def cluster_probe_centers(tc: float, t_nxt: float, dur_total: float, sr: int, n_frames: int = 5) -> np.ndarray:
    """Build `n_frames >= 2` probe centers strictly inside `[tc + 0.025, t_hi]`."""
    dur = max(0.05, t_nxt - tc)
    t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
    lo_t = min(tc + 0.025, max(0.0, dur_total - 0.01))
    hi_t = max(lo_t, min(t_hi, max(0.0, dur_total - 0.01)))
    if hi_t - lo_t >= 0.020:
        ts = np.linspace(lo_t, hi_t, n_frames)
    else:
        mid = 0.5 * (lo_t + hi_t)
        ts = np.clip(mid + (np.arange(n_frames) - n_frames // 2) * DEMOD_HOP_S, 0.0, max(0.0, dur_total - 0.005))
    return np.clip(np.round(ts * sr).astype(np.int64), 0, max(0, int(round(dur_total * sr)) - 1))


def cluster_probe_centers_5ms(tc: float, t_nxt: float, dur_total: float, sr: int, n_frames: int = 5) -> np.ndarray:
    """Exact `5 ms`-spaced probe centers for uniform IF `delta_f` estimation (`MIDI 104.5` Nyquist)."""
    n_s = max(1, int(round(dur_total * sr)))
    hop = max(1, int(round(DEMOD_HOP_S * sr)))
    t0 = min(tc + 0.030, max(0.0, min(t_nxt - 0.005, dur_total - 0.005)))
    c0 = int(round(t0 * sr))
    cs = c0 + np.arange(n_frames, dtype=np.int64) * hop
    return np.clip(cs, 0, n_s - 1)


def _slice_windows_stereo(wav: np.ndarray, centers: np.ndarray, win: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract windowed `(M, L)` stereo buffers with zero-padding at clip boundaries."""
    n_s = int(wav.shape[0])
    L = int(len(win))
    half = L // 2
    M = int(len(centers))
    bufL = np.zeros((M, L), dtype=np.float64)
    bufR = np.zeros((M, L), dtype=np.float64)
    for mi in range(M):
        s0 = int(centers[mi]) - half
        s1 = s0 + L
        if s0 >= 0 and s1 <= n_s:
            bufL[mi] = wav[s0:s1, 0] * win
            bufR[mi] = wav[s0:s1, 1] * win
        else:
            a0 = max(0, s0)
            a1 = min(n_s, s1)
            if a1 > a0:
                o0 = a0 - s0
                o1 = o0 + (a1 - a0)
                bufL[mi, o0:o1] = wav[a0:a1, 0] * win[o0:o1]
                bufR[mi, o0:o1] = wav[a0:a1, 1] * win[o0:o1]
    return bufL, bufR


def _next_pow2(n: int) -> int:
    return 1 << int(math.ceil(math.log2(max(2, int(n)))))


def _build_band_masks(
    fcs: np.ndarray,
    sr: int,
    L_samp: int,
    nfft: int,
    wide_bg: bool = False,
    wide_flags: Optional[Sequence[bool]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """Build Parseval-matched `+/-38 ct` signal mask `Mh` and guarded background mask `Mb`.

    Drops out-of-range sidebands (`<= 0` or `>= nbins - 1`). Matches `g01_s3_observer.py:L217-255`.
    Returns `(Mh, Mb, center_bins, sig_bin_lists)`.
    """
    df = float(sr) / float(nfft)
    nb = nfft // 2 + 1
    semi_ratio = 2.0 ** (1.0 / 12.0) - 1.0
    vib_in_ratio = 2.0 ** (38.0 / 1200.0) - 1.0
    vib_bg_ratio = 2.0 ** (45.0 / 1200.0) - 1.0
    lobe_clear_hz = 1.85 * float(sr) / float(L_samp)
    K = len(fcs)
    Mh = np.zeros((K, nb), dtype=np.float64)
    Mb = np.zeros((K, nb), dtype=np.float64)
    cbins = np.zeros(K, dtype=np.int64)
    slists: List[np.ndarray] = []
    for i in range(K):
        fc = float(fcs[i])
        cbins[i] = int(np.clip(round(fc / df), 1, nb - 2))
        semi_gap = fc * semi_ratio
        hw = min(max(df * 1.15, fc * vib_in_ratio), 0.42 * semi_gap)
        lo = max(1, int(math.floor((fc - hw) / df)))
        hi = min(nb - 2, int(math.ceil((fc + hw) / df)))
        if hi < lo:
            lo = hi = cbins[i]
        Mh[i, lo : hi + 1] = 1.0
        slists.append(np.arange(lo, hi + 1, dtype=np.int64))
        n_h = float(hi - lo + 1)

        bg_in = max(lobe_clear_hz, fc * vib_bg_ratio, 1.35 * hw)
        use_wide = bool(wide_flags[i]) if wide_flags is not None else bool(wide_bg)
        if use_wide:
            bg_out = max(bg_in + df * 4.0, 3.8 * float(sr) / float(L_samp), 1.6 * semi_gap)
        else:
            bg_out = min(bg_in + max(df * 2.5, 0.030 * fc), max(bg_in + df * 2.0, 0.72 * semi_gap))
        b1_lo = int(math.floor((fc - bg_out) / df))
        b1_hi = int(math.floor((fc - bg_in) / df))
        b2_lo = int(math.ceil((fc + bg_in) / df))
        b2_hi = int(math.ceil((fc + bg_out) / df))
        bg_mask = np.zeros(nb, dtype=bool)
        if b1_hi >= b1_lo and b1_hi < lo and b1_hi >= 1:
            bg_mask[max(1, b1_lo) : b1_hi + 1] = True
        if b2_hi >= b2_lo and b2_lo > hi and b2_lo <= nb - 2:
            bg_mask[b2_lo : min(nb - 2, b2_hi) + 1] = True
        n_bg = int(np.sum(bg_mask))
        if n_bg < 2:
            fb_lo = max(hi + 2, int(math.ceil((fc + lobe_clear_hz) / df)))
            fb_hi = min(nb - 2, fb_lo + 3)
            if fb_hi >= fb_lo:
                bg_mask[fb_lo : fb_hi + 1] = True
                n_bg = int(np.sum(bg_mask))
        if n_bg < 2:
            fb_hi2 = min(lo - 2, int(math.floor((fc - lobe_clear_hz) / df)))
            fb_lo2 = max(1, fb_hi2 - 3)
            if fb_hi2 >= fb_lo2:
                bg_mask[fb_lo2 : fb_hi2 + 1] = True
                n_bg = int(np.sum(bg_mask))
        if n_bg > 0:
            Mb[i, bg_mask] = n_h / float(n_bg)
    return Mh, Mb, cbins, slists


class WinCache:
    """Thread/process-local cache of Hann windows with peak-amplitude & Parseval norms."""

    def __init__(self) -> None:
        self._d: Dict[int, Tuple[np.ndarray, float]] = {}

    def get(self, L: int) -> Tuple[np.ndarray, float]:
        v = self._d.get(L)
        if v is None:
            w = np.hanning(L).astype(np.float64)
            sw = max(float(np.sum(w)), 1e-30)
            v = (w, math.sqrt(2.0) / sw)
            self._d[L] = v
        return v


def demod_frames(wav: np.ndarray, sr: int, centers: np.ndarray, freq_hz: float, L_samp: int, win: np.ndarray, w_norm: float) -> np.ndarray:
    """Return complex128 `(M, 2)` demodulated envelopes (`|Z|^2 = A^2 / 2` for `A cos(2 pi f t + phi)`)."""
    idx_rel = np.arange(L_samp, dtype=np.float64) - (L_samp // 2)
    osc = np.exp((-2j * math.pi * freq_hz / float(sr)) * idx_rel) * w_norm
    bufL, bufR = _slice_windows_stereo(wav, centers, win)
    zL = np.matmul(bufL, osc)
    zR = np.matmul(bufR, osc)
    return np.stack([zL, zR], axis=1)


def demod_strip_5ms(wav: np.ndarray, sr: int, freq_hz: float, t_start: float, n_frames: int, L_s: float, wcache: WinCache) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform `5 ms`-hop demodulation returning strictly in-bounds `(Z (M, 2), centers (M,))` (zero clamping)."""
    n_s = int(wav.shape[0])
    if n_s <= 0 or n_frames <= 0:
        return np.zeros((0, 2), dtype=np.complex128), np.zeros(0, dtype=np.int64)
    hop = max(1, int(round(DEMOD_HOP_S * sr)))
    c0 = int(round(t_start * sr))
    raw_c = c0 + np.arange(n_frames, dtype=np.int64) * hop
    centers = raw_c[(raw_c >= 0) & (raw_c < n_s)]
    M = int(len(centers))
    if M == 0:
        return np.zeros((0, 2), dtype=np.complex128), centers
    L_samp = max(16, int(round(L_s * sr)))
    win, w_norm = wcache.get(L_samp)
    idx_rel = np.arange(L_samp, dtype=np.float64) - (L_samp // 2)
    osc = (win * np.exp((-2j * math.pi * freq_hz / float(sr)) * idx_rel)) * w_norm
    half = L_samp // 2
    Z = np.zeros((M, 2), dtype=np.complex128)
    for mi in range(M):
        s0 = int(centers[mi]) - half
        s1 = s0 + L_samp
        if s0 >= 0 and s1 <= n_s:
            seg = wav[s0:s1]
            Z[mi, 0] = np.dot(seg[:, 0], osc)
            Z[mi, 1] = np.dot(seg[:, 1], osc)
        else:
            a0 = max(0, s0)
            a1 = min(n_s, s1)
            if a1 > a0:
                o0 = a0 - s0
                o1 = o0 + (a1 - a0)
                seg = wav[a0:a1]
                Z[mi, 0] = np.dot(seg[:, 0], osc[o0:o1])
                Z[mi, 1] = np.dot(seg[:, 1], osc[o0:o1])
    return Z, centers


class PACSWBank:
    """Parseval-matched bucketed `PA-CSW` bank for `97` keys (`MIDI [12, 108]`, `h = 1..9`)."""

    def __init__(self, sr: int, n_cyc: float = 10.0) -> None:
        self.sr = int(sr)
        self.f_nyq = 0.5 * float(sr)
        self.n_cyc = float(n_cyc)
        self.f0_97 = np.array([midi_to_hz(MIDI_LO_97 + i) for i in range(N_KEYS_97)], dtype=np.float64)
        # Flatten unique (k, h) targets with h * f0 < f_nyq - 1.0
        kh_freqs: List[float] = []
        kh_h: List[int] = []
        kh_f0: List[float] = []
        kh_map = np.full((N_KEYS_97, N_HARM_MAX), -1, dtype=np.int32)
        for ki in range(N_KEYS_97):
            f0_k = float(self.f0_97[ki])
            for hi in range(N_HARM_MAX):
                f = f0_k * float(hi + 1)
                if 8.0 < f < self.f_nyq - 1.0:
                    kh_map[ki, hi] = len(kh_freqs)
                    kh_freqs.append(f)
                    kh_h.append(hi)
                    kh_f0.append(f0_k)
        self.kh_freqs = np.asarray(kh_freqs, dtype=np.float64)
        self.kh_h = np.asarray(kh_h, dtype=np.int32)
        self.kh_f0 = np.asarray(kh_f0, dtype=np.float64)
        self.kh_map = kh_map
        self.n_kh = len(kh_freqs)

        grid_L = np.geomspace(0.024, 0.280, 19)
        L_raw = np.clip(self.n_cyc / np.maximum(self.kh_freqs, 1.0), 0.024, 0.280)
        b_assign = np.argmin(np.abs(np.log(L_raw[:, None] / grid_L[None, :])), axis=1)
        self.buckets: List[Dict[str, Any]] = []
        for bi in sorted(set(int(x) for x in b_assign)):
            idxs = np.flatnonzero(b_assign == bi)
            if len(idxs) == 0:
                continue
            L_s = float(grid_L[bi])
            L_samp = max(16, int(round(L_s * sr)))
            nfft = max(4096, _next_pow2(4 * L_samp))
            if L_s >= 0.16:
                nfft = max(nfft, 32768)
            win = np.hanning(L_samp).astype(np.float64)
            scale = 2.0 / (float(nfft) * float(np.sum(win * win)))
            fcs = self.kh_freqs[idxs]
            # Restrict FFT slice to max needed bin for speed
            df = float(sr) / float(nfft)
            # Enable wide_bg on h=1 or whenever 3.8/L_s < 0.85*f0_parent (so h+-1 of bass/tenor never swamp Mb)
            w_span = 3.8 * float(sr) / float(L_samp)
            w_flags = [
                (int(self.kh_h[gi]) == 0) or (w_span < 0.85 * float(self.kh_f0[gi]))
                for gi in idxs
            ]
            Mh, Mb, cbins, _ = _build_band_masks(fcs, sr, L_samp, nfft, wide_flags=w_flags)
            nb_use = min(nfft // 2 + 1, int(np.max(np.flatnonzero(np.any((Mh > 0) | (Mb > 0), axis=0)))) + 2)
            bg_lists = [np.flatnonzero(Mb[r, :nb_use] > 0.0) for r in range(len(idxs))]
            n_h_arr = np.sum(Mh[:, :nb_use] > 0.0, axis=1).astype(np.float64)
            self.buckets.append({
                "idxs": idxs,
                "fcs": fcs.copy(),
                "L_s": L_s,
                "L_samp": L_samp,
                "nfft": nfft,
                "df": df,
                "win": win,
                "scale": scale,
                "nb_use": nb_use,
                "Mh": Mh[:, :nb_use].copy(),
                "Mb": Mb[:, :nb_use].copy(),
                "bg_lists": bg_lists,
                "w_flags": w_flags,
                "n_h_arr": n_h_arr,
                "cbins": cbins,
            })

    def extract_cluster_scm(self, wav: np.ndarray, centers: np.ndarray, p_ref: float) -> Dict[str, Any]:
        """Extract `(97, 9)` `2x2` Hermitian signal/bg SCMs, early/late powers, `SNR_sp`, and `rho_2`."""
        cLL = np.zeros(self.n_kh, dtype=np.float64)
        cRR = np.zeros(self.n_kh, dtype=np.float64)
        cLR = np.zeros(self.n_kh, dtype=np.complex128)
        bLL = np.zeros(self.n_kh, dtype=np.float64)
        bRR = np.zeros(self.n_kh, dtype=np.float64)
        bLR = np.zeros(self.n_kh, dtype=np.complex128)
        pE = np.zeros(self.n_kh, dtype=np.float64)
        pLt = np.zeros(self.n_kh, dtype=np.float64)
        f_pk = np.zeros(self.n_kh, dtype=np.float64)
        is_pk = np.zeros(self.n_kh, dtype=bool)
        l_kh_flat = np.zeros(self.n_kh, dtype=np.float64)
        M = int(len(centers))
        m_mid = max(1, M // 2)
        if p_ref > 0.0 and M > 0:
            for bk in self.buckets:
                bufL, bufR = _slice_windows_stereo(wav, centers, bk["win"])
                nb_u = bk["nb_use"]
                ZL = np.fft.rfft(bufL, n=bk["nfft"], axis=1)[:, :nb_u]
                ZR = np.fft.rfft(bufR, n=bk["nfft"], axis=1)[:, :nb_u]
                sc = bk["scale"]
                pLf = (ZL.real * ZL.real + ZL.imag * ZL.imag) * sc
                pRf = (ZR.real * ZR.real + ZR.imag * ZR.imag) * sc
                pL = np.mean(pLf, axis=0)
                pR = np.mean(pRf, axis=0)
                x_re = np.mean(ZL.real * ZR.real + ZL.imag * ZR.imag, axis=0) * sc
                x_im = np.mean(ZL.imag * ZR.real - ZL.real * ZR.imag, axis=0) * sc
                xLR = x_re + 1j * x_im
                pTf = pLf + pRf
                pe_b = np.mean(pTf[:m_mid], axis=0)
                pl_b = np.mean(pTf[m_mid:], axis=0) if M >= 2 else pe_b
                Mh = bk["Mh"]
                idxs = bk["idxs"]
                l_kh_flat[idxs] = bk["L_s"]
                cLL[idxs] = np.matmul(Mh, pL)
                cRR[idxs] = np.matmul(Mh, pR)
                cLR[idxs] = np.matmul(Mh, xLR)
                # Robust lower-50%-trimmed stereo background SCM (exact c^2, L <-> R invariant;
                # prevents adjacent close-voiced chord tones from inflating B; scales fac for M < 5)
                pt = pL + pR
                bg_lists = bk["bg_lists"]
                w_flags_b = bk["w_flags"]
                n_h_arr = bk["n_h_arr"]
                # Exact F-quantile scaling for M < 5 (F_0.999(12,12)/F_0.999(20,20) = 1.63 ~ 5/3; M >= 5 -> 1.0)
                m_scale = 5.0 / float(min(max(M, 1), 5))
                fac_m = 1.65 * m_scale
                for ri, g_idx in enumerate(idxs):
                    bgi = bg_lists[ri]
                    nbg = len(bgi)
                    if nbg == 0:
                        continue
                    if w_flags_b[ri] and nbg >= 8:
                        nk = max(4, nbg // 2)
                        ord_b = np.argpartition(pt[bgi], nk - 1)[:nk]
                        sel_b = bgi[ord_b]
                        fac = fac_m * float(n_h_arr[ri]) / float(nk)
                    else:
                        sel_b = bgi
                        fac = m_scale * float(n_h_arr[ri]) / float(nbg)
                    bLL[g_idx] = float(np.sum(pL[sel_b])) * fac
                    bRR[g_idx] = float(np.sum(pR[sel_b])) * fac
                    bLR[g_idx] = complex(np.sum(xLR[sel_b])) * fac
                pE[idxs] = np.matmul(Mh, pe_b)
                pLt[idxs] = np.matmul(Mh, pl_b)
                # Peak frequency & Voronoi-guarded local-maximum flag inside each band on pL + pR
                masked = (Mh > 0.0) * pt[None, :]
                pk_i = np.argmax(masked, axis=1)
                p_c = pt[pk_i]
                p_m = pt[np.maximum(pk_i - 1, 0)]
                p_p = pt[np.minimum(pk_i + 1, nb_u - 1)]
                denom = p_m - 2.0 * p_c + p_p
                delta = np.where((pk_i > 0) & (pk_i < nb_u - 1) & (denom < -1e-24 * p_ref), 0.5 * (p_m - p_p) / np.where(np.abs(denom) > 1e-24 * p_ref, denom, 1.0), 0.0)
                delta = np.clip(delta, -0.5, 0.5)
                f_pk_i = (pk_i.astype(np.float64) + delta) * bk["df"]
                f_pk[idxs] = f_pk_i
                lo_i = np.argmax(Mh > 0.0, axis=1)
                hi_i = (Mh.shape[1] - 1) - np.argmax((Mh > 0.0)[:, ::-1], axis=1)
                in_vor = (f_pk_i > 0.0) & (np.abs(f_pk_i - bk["fcs"]) <= bk["fcs"] * (2.0 ** (55.0 / 1200.0) - 1.0))
                is_pk[idxs] = (p_c > 0.0) & in_vor & (p_c >= p_m) & (p_c >= p_p) & ((pk_i > lo_i) | (p_c > p_m)) & ((pk_i < hi_i) | (p_c > p_p))
        else:
            for bk in self.buckets:
                l_kh_flat[bk["idxs"]] = bk["L_s"]

        # Map into (97, 9) tensors (exact tr(C) = cLL + cRR; no 0.5 factor mismatch!)
        C_LL = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
        C_RR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
        C_LR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.complex128)
        B_LL = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
        B_RR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
        B_LR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.complex128)
        P_early = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
        P_late = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
        is_pk_kh = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=bool)
        L_kh = np.full((N_KEYS_97, N_HARM_MAX), 0.024, dtype=np.float64)
        valid = self.kh_map >= 0
        vi = self.kh_map[valid]
        C_LL[valid] = cLL[vi]
        C_RR[valid] = cRR[vi]
        C_LR[valid] = cLR[vi]
        B_LL[valid] = bLL[vi]
        B_RR[valid] = bRR[vi]
        B_LR[valid] = bLR[vi]
        P_early[valid] = pE[vi]
        P_late[valid] = pLt[vi]
        is_pk_kh[valid] = is_pk[vi]
        L_kh[valid] = l_kh_flat[vi]
        snr_kh = np.full((N_KEYS_97, N_HARM_MAX), -100.0, dtype=np.float64)
        snr_kh[valid] = snr_sp_2x2_batch(cLL[vi], cRR[vi], cLR[vi], bLL[vi], bRR[vi], bLR[vi], p_ref=p_ref)
        f_pk_h1 = self.f0_97.copy()
        v0 = self.kh_map[:, 0] >= 0
        if p_ref > 0.0:
            f_pk_h1[v0] = f_pk[self.kh_map[v0, 0]]
        P_tot = C_LL + C_RR
        B_tot = B_LL + B_RR
        l1, l2 = eigvals_2x2_herm(C_LL, C_RR, C_LR)
        rho2_kh = np.where((l1 + l2) > 0.0, l2 / np.where((l1 + l2) > 0.0, l1 + l2, 1.0), 0.0)
        return {
            "C_LL": C_LL, "C_RR": C_RR, "C_LR": C_LR,
            "B_LL": B_LL, "B_RR": B_RR, "B_LR": B_LR,
            "P_tot": P_tot, "B_tot": B_tot,
            "P_early": P_early, "P_late": P_late,
            "snr_sp_db": snr_kh, "rho2": rho2_kh,
            "is_pk": is_pk_kh, "L_kh": L_kh,
            "valid": valid, "f_pk_h1": f_pk_h1,
            "f0_97": self.f0_97, "f_nyq": self.f_nyq,
            "p_ref": float(p_ref), "n_frames": M,
            "t_span": float(centers[-1] - centers[0]) / float(self.sr) if M >= 2 else 0.0,
        }


class PACSWF3CalBank:
    """Parseval-matched `PA-CSW` adapter feeding `g04_s3.infer_frame_g04s3` (`S1-0-cal`).

    Fixes all `4` `run_g06_s0_funnel.py:L719-814` mismatches:
    1. Parseval density `2 / (nfft * sum(w**2))` (instead of `2 / (sum(w))**2`).
    2. `+/-38 ct` peak integration mask `Mh` (instead of single FFT bin).
    3. Guarded `Mb` background mask outside `max(1.85/L, 45 ct, 1.35*hw)` (dropping out-of-range sidebands).
    4. Real `f_peak_h1`, real `h1_is_peak`, and real `mod_band_db` (instead of hard-coded `True`/`0`).
    """

    def __init__(self, sr: int, centers_hz: np.ndarray, key_h_band: np.ndarray, n_cyc: float = 10.0) -> None:
        self.sr = int(sr)
        self.f_nyq = 0.5 * float(sr)
        self.centers_hz = np.asarray(centers_hz, dtype=np.float64)
        self.key_h_band = np.asarray(key_h_band, dtype=np.int32)
        self.n_b = int(len(self.centers_hz))
        self.h1_hz = np.array([midi_to_hz(MIDI_LO_88 + i) for i in range(N_KEYS_88)], dtype=np.float64)

        grid_L = np.geomspace(0.024, 0.280, 19)
        L_raw = np.clip(float(n_cyc) / np.maximum(self.centers_hz, 1.0), 0.024, 0.280)
        b_assign = np.argmin(np.abs(np.log(L_raw[:, None] / grid_L[None, :])), axis=1)
        self.buckets: List[Dict[str, Any]] = []
        for bi in sorted(set(int(x) for x in b_assign)):
            idxs = np.flatnonzero((b_assign == bi) & (self.centers_hz < self.f_nyq - 1.0))
            if len(idxs) == 0:
                continue
            L_s = float(grid_L[bi])
            L_samp = max(16, int(round(L_s * sr)))
            nfft = max(2048, _next_pow2(2 * L_samp))
            if L_s >= 0.16:
                nfft = max(nfft, 32768)
            win = np.hanning(L_samp).astype(np.float64)
            scale = 2.0 / (float(nfft) * float(np.sum(win * win)))
            df = float(sr) / float(nfft)
            Mh, Mb, cbins, _ = _build_band_masks(self.centers_hz[idxs], sr, L_samp, nfft)
            nb_use = min(nfft // 2 + 1, int(np.max(np.flatnonzero(np.any((Mh > 0) | (Mb > 0), axis=0)))) + 2)
            self.buckets.append({
                "idxs": idxs, "fcs": self.centers_hz[idxs].copy(), "L_samp": L_samp, "nfft": nfft, "df": df,
                "win": win, "scale": scale, "nb_use": nb_use,
                "Mh": Mh[:, :nb_use].copy(), "Mb": Mb[:, :nb_use].copy(), "cbins": cbins,
            })

    def extract_cluster(self, wav: np.ndarray, centers: np.ndarray, p_ref: float) -> Dict[str, Any]:
        M = int(len(centers))
        v6 = np.zeros((6, 2 * self.n_b), dtype=np.float64)
        mod_db = np.zeros(self.n_b, dtype=np.float64)
        f_pk_b = self.centers_hz.copy()
        is_pk_b = np.zeros(self.n_b, dtype=bool)
        # Scale wav homogeneously so p_ref maps to fixed (FS_REF * 0.05)^2 matching g01_s3 calibration
        gain = (FS_REF * 0.05) / math.sqrt(p_ref) if p_ref > 0.0 else 0.0
        if gain > 0.0:
            ws = wav * gain
            for bk in self.buckets:
                bufL, bufR = _slice_windows_stereo(ws, centers, bk["win"])
                nb_u = bk["nb_use"]
                ZL = np.fft.rfft(bufL, n=bk["nfft"], axis=1)[:, :nb_u]
                ZR = np.fft.rfft(bufR, n=bk["nfft"], axis=1)[:, :nb_u]
                sc = bk["scale"]
                pLf = (ZL.real * ZL.real + ZL.imag * ZL.imag) * sc  # (M, nb_u)
                pRf = (ZR.real * ZR.real + ZR.imag * ZR.imag) * sc
                pL = np.mean(pLf, axis=0)
                pR = np.mean(pRf, axis=0)
                x_re = np.mean(ZL.real * ZR.real + ZL.imag * ZR.imag, axis=0) * sc
                x_im = np.mean(ZL.imag * ZR.real - ZL.real * ZR.imag, axis=0) * sc
                xLR = x_re + 1j * x_im
                Mh = bk["Mh"]
                Mb = bk["Mb"]
                idxs = bk["idxs"]
                # Match g01_s3 P6[0]+P6[1] = tr(C) = cLL + cRR
                C_arr = np.zeros((len(idxs), 2, 2), dtype=np.complex128)
                B_arr = np.zeros((len(idxs), 2, 2), dtype=np.complex128)
                C_arr[:, 0, 0] = np.matmul(Mh, pL)
                C_arr[:, 1, 1] = np.matmul(Mh, pR)
                c_lr = np.matmul(Mh, xLR)
                C_arr[:, 0, 1] = c_lr
                C_arr[:, 1, 0] = np.conj(c_lr)
                B_arr[:, 0, 0] = np.matmul(Mb, pL)
                B_arr[:, 1, 1] = np.matmul(Mb, pR)
                b_lr = np.matmul(Mb, xLR)
                B_arr[:, 0, 1] = b_lr
                B_arr[:, 1, 0] = np.conj(b_lr)
                v6[:, idxs] = cov_to_bloch6(C_arr).T
                v6[:, self.n_b + idxs] = cov_to_bloch6(B_arr).T
                # Real per-band temporal modulation depth (std in dB across M frames)
                if M >= 2:
                    pt_f = np.matmul((pLf + pRf), Mh.T)  # (M, K)
                    pm_mean = np.mean(pt_f, axis=0)
                    eps_m = np.maximum(1e-12 * pm_mean, 1e-300)
                    db_f = 10.0 * np.log10(np.maximum(pt_f, eps_m[None, :]))
                    mod_db[idxs] = np.where(pm_mean > 0.0, np.std(db_f, axis=0), 0.0)
                # Real peak frequency & interior-peak check inside Mh
                pt = pL + pR
                masked = (Mh > 0.0) * pt[None, :]
                pk_i = np.argmax(masked, axis=1)
                p_c = pt[pk_i]
                p_m = pt[np.maximum(pk_i - 1, 0)]
                p_p = pt[np.minimum(pk_i + 1, nb_u - 1)]
                p_ref_s = (FS_REF * 0.05) * (FS_REF * 0.05)
                denom_b = p_m - 2.0 * p_c + p_p
                delta_b = np.where((pk_i > 0) & (pk_i < nb_u - 1) & (denom_b < -1e-24 * p_ref_s), 0.5 * (p_m - p_p) / np.where(np.abs(denom_b) > 1e-24 * p_ref_s, denom_b, 1.0), 0.0)
                delta_b = np.clip(delta_b, -0.5, 0.5)
                f_pk_i = (pk_i.astype(np.float64) + delta_b) * bk["df"]
                f_pk_b[idxs] = f_pk_i
                # True Voronoi-guarded local maximum inside Mh (allows edge bin only when falling strictly outside & within +-55 ct)
                lo_i = np.argmax(Mh > 0.0, axis=1)
                hi_i = (Mh.shape[1] - 1) - np.argmax((Mh > 0.0)[:, ::-1], axis=1)
                in_vor_b = (f_pk_i > 0.0) & (np.abs(f_pk_i - bk["fcs"]) <= bk["fcs"] * (2.0 ** (55.0 / 1200.0) - 1.0))
                is_interior = (p_c > 0.0) & in_vor_b & (p_c >= p_m) & (p_c >= p_p) & ((pk_i > lo_i) | (p_c > p_m)) & ((pk_i < hi_i) | (p_c > p_p))
                is_pk_b[idxs] = is_interior

        tot_h = v6[0, :self.n_b] + v6[1, :self.n_b]
        tot_b = v6[0, self.n_b:] + v6[1, self.n_b:]
        p_raw_db = np.full((N_KEYS_88, 12), -200.0, dtype=np.float64)
        tbcr_db = np.full((N_KEYS_88, 12), -20.0, dtype=np.float64)
        f_peak_h1 = self.h1_hz.copy()
        h1_is_peak = np.zeros(N_KEYS_88, dtype=bool)
        if gain > 0.0:
            for ki in range(N_KEYS_88):
                b0 = int(self.key_h_band[ki, 0])
                if b0 >= 0:
                    f_peak_h1[ki] = float(f_pk_b[b0])
                    h1_is_peak[ki] = bool(is_pk_b[b0])
                for hi in range(min(12, self.key_h_band.shape[1])):
                    bj = int(self.key_h_band[ki, hi])
                    if bj >= 0:
                        ph = float(tot_h[bj])
                        pb = float(tot_b[bj])
                        if ph > 0.0:
                            p_raw_db[ki, hi] = 10.0 * math.log10(max(ph / (2.0 * FS_REF * FS_REF), 1e-20))
                            tbcr_db[ki, hi] = 10.0 * math.log10(max(ph / max(pb, 1e-12 * ph), 1e-20))
        t_sp = float(centers[-1] - centers[0]) / float(self.sr) if M >= 2 else 0.0
        return {
            "v6": v6,
            "p_raw_db": p_raw_db,
            "tbcr_db": tbcr_db,
            "f_peak_h1": f_peak_h1,
            "h1_is_peak": h1_is_peak,
            "mod_band_db": mod_db,
            "n_frames": max(1, M),
            "t_span": t_sp,
        }


# ---------------------------------------------------------------------------
# Family I: Slope-Fixed, Sub-E0 Binaural ERB-SMR (`G06_S1_PROTOCOL.md sec 3a`)
# ---------------------------------------------------------------------------
class ErbSmrBank:
    """`42`-band Glasberg-Moore ERB bank (`15.0 Hz .. min(16000, f_nyq - 10)`), flipped slopes."""

    def __init__(self, sr: int, n_erb: int = 42, f_lo: float = 15.0) -> None:
        self.sr = int(sr)
        self.f_nyq = 0.5 * float(sr)
        self.n_erb = int(n_erb)
        self.f_lo = float(f_lo)
        self.f_hi = min(16000.0, self.f_nyq - 10.0)
        self.erb_c = np.linspace(float(hz_to_erb(np.asarray(self.f_lo))), float(hz_to_erb(np.asarray(self.f_hi))), self.n_erb)
        self.f_c = erb_to_hz(self.erb_c)
        # Flipped slopes (`sec 3a`): -12 dB/ERB shallow upward, -24 dB/ERB steep downward, -200 dB self
        diff_e = self.erb_c[:, None] - self.erb_c[None, :]
        spread_db = np.where(diff_e > 0.0, -12.0 * diff_e, np.where(diff_e < 0.0, 24.0 * diff_e, -200.0))
        self.S_mat = np.power(10.0, spread_db / 10.0)
        assert np.all(np.diag(self.S_mat) < 1e-19)
        for m in range(1, self.n_erb - 1):
            assert self.S_mat[m + 1, m] > self.S_mat[m - 1, m]

        # Dual-resolution FFT bins: >= 280 ms nfft >= 32768 for bands < 180 Hz, 46 ms nfft = 4096 for >= 180 Hz
        self.L_lo = max(32, int(round(0.280 * sr)))
        self.nfft_lo = max(32768, _next_pow2(2 * self.L_lo))
        self.win_lo = np.hanning(self.L_lo).astype(np.float64)
        self.sc_lo = 2.0 / (float(self.nfft_lo) * float(np.sum(self.win_lo * self.win_lo)))

        self.L_hi = max(32, int(round(0.046 * sr)))
        self.nfft_hi = max(4096, _next_pow2(2 * self.L_hi))
        self.win_hi = np.hanning(self.L_hi).astype(np.float64)
        self.sc_hi = 2.0 / (float(self.nfft_hi) * float(np.sum(self.win_hi * self.win_hi)))

        edges_e = np.linspace(self.erb_c[0] - 0.5 * (self.erb_c[1] - self.erb_c[0]), self.erb_c[-1] + 0.5 * (self.erb_c[1] - self.erb_c[0]), self.n_erb + 1)
        edges_f = erb_to_hz(np.maximum(edges_e, 0.0))
        df_lo = float(sr) / float(self.nfft_lo)
        df_hi = float(sr) / float(self.nfft_hi)
        nb_lo = self.nfft_lo // 2 + 1
        nb_hi = self.nfft_hi // 2 + 1
        self.is_lo_band = self.f_c < 180.0
        self.bins: List[np.ndarray] = []
        for b in range(self.n_erb):
            df = df_lo if self.is_lo_band[b] else df_hi
            nb = nb_lo if self.is_lo_band[b] else nb_hi
            i0 = max(1, int(math.floor(edges_f[b] / df)))
            i1 = min(nb - 2, int(math.ceil(edges_f[b + 1] / df)))
            if i1 < i0:
                ic = int(np.clip(round(self.f_c[b] / df), 1, nb - 2))
                i0 = i1 = ic
            self.bins.append(np.arange(i0, i1 + 1, dtype=np.int64))
            assert len(self.bins[-1]) >= 1, f"Empty ERB band {b}"

        # Key-to-ERB-band lookup for MIDI [12, 108]
        self.key_erb = np.array([int(np.argmin(np.abs(self.erb_c - float(hz_to_erb(np.asarray(midi_to_hz(MIDI_LO_97 + i))))))) for i in range(N_KEYS_97)], dtype=np.int32)

    def extract_erb_scm(self, wav: np.ndarray, centers: np.ndarray, p_ref: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(cLL, cRR, cLR)` each shape `(42,)`."""
        cLL = np.zeros(self.n_erb, dtype=np.float64)
        cRR = np.zeros(self.n_erb, dtype=np.float64)
        cLR = np.zeros(self.n_erb, dtype=np.complex128)
        if p_ref <= 0.0:
            return cLL, cRR, cLR
        bL0, bR0 = _slice_windows_stereo(wav, centers, self.win_lo)
        Z0L = np.fft.rfft(bL0, n=self.nfft_lo, axis=1)
        Z0R = np.fft.rfft(bR0, n=self.nfft_lo, axis=1)
        p0L = np.mean(Z0L.real * Z0L.real + Z0L.imag * Z0L.imag, axis=0) * self.sc_lo
        p0R = np.mean(Z0R.real * Z0R.real + Z0R.imag * Z0R.imag, axis=0) * self.sc_lo
        x0 = (np.mean(Z0L.real * Z0R.real + Z0L.imag * Z0R.imag, axis=0) + 1j * np.mean(Z0L.imag * Z0R.real - Z0L.real * Z0R.imag, axis=0)) * self.sc_lo

        bL1, bR1 = _slice_windows_stereo(wav, centers, self.win_hi)
        Z1L = np.fft.rfft(bL1, n=self.nfft_hi, axis=1)
        Z1R = np.fft.rfft(bR1, n=self.nfft_hi, axis=1)
        p1L = np.mean(Z1L.real * Z1L.real + Z1L.imag * Z1L.imag, axis=0) * self.sc_hi
        p1R = np.mean(Z1R.real * Z1R.real + Z1R.imag * Z1R.imag, axis=0) * self.sc_hi
        x1 = (np.mean(Z1L.real * Z1R.real + Z1L.imag * Z1R.imag, axis=0) + 1j * np.mean(Z1L.imag * Z1R.real - Z1L.real * Z1R.imag, axis=0)) * self.sc_hi

        for b in range(self.n_erb):
            idx = self.bins[b]
            if self.is_lo_band[b]:
                cLL[b] = float(np.sum(p0L[idx]))
                cRR[b] = float(np.sum(p0R[idx]))
                cLR[b] = complex(np.sum(x0[idx]))
            else:
                cLL[b] = float(np.sum(p1L[idx]))
                cRR[b] = float(np.sum(p1R[idx]))
                cLR[b] = complex(np.sum(x1[idx]))
        return cLL, cRR, cLR

    def smr_for_band(
        self,
        sig_LL: np.ndarray, sig_RR: np.ndarray, sig_LR: np.ndarray,
        mask_LL: np.ndarray, mask_RR: np.ndarray, mask_LR: np.ndarray,
        b_idx: int, p_ref: float,
    ) -> Tuple[float, float, float, float]:
        """Return `(smr_binaural_db, smr_L_db, smr_R_db, spatial_release_db)` (exact `c^0`, `L <-> R`)."""
        if p_ref <= 0.0:
            return 0.0, 0.0, 0.0, 0.0
        eps_e = 1e-6 * p_ref
        row = self.S_mat[b_idx]
        mL = float(np.dot(row, mask_LL))
        mR = float(np.dot(row, mask_RR))
        mLR = complex(np.dot(row, mask_LR))
        sL = float(sig_LL[b_idx])
        sR = float(sig_RR[b_idx])
        sLR = complex(sig_LR[b_idx])
        smr_l = 10.0 * math.log10(max(sL, eps_e) / max(mL, eps_e))
        smr_r = 10.0 * math.log10(max(sR, eps_e) / max(mR, eps_e))
        C = np.array([[sL, sLR], [np.conj(sLR), sR]], dtype=np.complex128)
        M = np.array([[mL, mLR], [np.conj(mLR), mR]], dtype=np.complex128)
        sr_db = snr_sp_from_cov(C, M, p_ref=p_ref, eta=ETA_PA_CSW)
        return max(smr_l, smr_r), smr_l, smr_r, sr_db


# ---------------------------------------------------------------------------
# Family F: Per-Anchor Non-Interleaved `F_hpl` & Kim-Powers `F_1mb2` (`sec 3b`)
# ---------------------------------------------------------------------------
def compute_f_bicoh_hpl(
    wav: np.ndarray,
    sr: int,
    f1: float,
    tc_list: Sequence[float],
    dur_total: float,
    wcache: WinCache,
    max_span_s: float = 0.60,
    harm_ratio: int = 2,
    strict_bounds: bool = False,
) -> Dict[str, Any]:
    """Per-anchor non-interleaved `F_hpl` (`n_valid_a >= 4`) & Kim-Powers `F_b2` / `F_1mb2_deb`.

    `tc_list[0]` is the local anchor; `tc_list[1:]` (if any) are additional recurrent anchors.
    `harm_ratio` (`2` for `(f1, 2*f1)` octave / quadratic bicoherence; `3` for `(f1, 3*f1)`
    twelfth `z1^3 z3^*` normalized polycoherence; `4` for `(f1, 4*f1)`).
    When `strict_bounds=True`, requires full Hann window support `c - half + L <= min(n_s, i_end)`
    so zero post-offset audio enters short-note evaluations.
    """
    out: Dict[str, Any] = {
        "F_b2_loc": None, "F_b2_pool": None,
        "F_1mb2": None, "F_1mb2_deb": None,
        "F_hpl_loc": None, "F_hpl_pool": None,
        "F_hpl_n3": None, "F_nseg": 0, "F_nseg_loc": 0, "F_hpl_nvalid": 0,
    }
    hr = int(harm_ratio)
    if hr < 2 or hr > 4:
        return out
    f_nyq = 0.5 * float(sr)
    f2 = float(hr) * float(f1)
    if f1 <= 10.0 or f2 >= f_nyq - 1.0 or not tc_list or wav.size == 0:
        return out
    span_eff = max(0.0, float(max_span_s))
    if span_eff <= 0.0:
        return out
    n_s = int(wav.shape[0])
    L_s = float(np.clip(8.0 / f1, 0.040, 0.160))
    L = max(32, int(round(L_s * sr)))
    if L > n_s:
        return out
    win, w_norm = wcache.get(L)
    hop_b2 = max(16, L // 2)
    hop_hpl = max(16, int(round(DEMOD_HOP_S * sr)))
    half = L // 2

    def _kim_powers(z1: np.ndarray, z2: np.ndarray) -> Optional[float]:
        # z1, z2 shape (N, 2); normalize by max(|a|), max(|b|) before raising to power `hr` (no overflow/underflow)
        vals: List[float] = []
        wts: List[float] = []
        for ch in (0, 1):
            a = z1[:, ch]
            b = z2[:, ch]
            ma = np.abs(a)
            mb = np.abs(b)
            sa = float(np.max(ma)) if len(ma) else 0.0
            sb = float(np.max(mb)) if len(mb) else 0.0
            if sa <= 0.0 or sb <= 0.0:
                continue
            an = a / sa
            bn = b / sb
            an_h = an * an if hr == 2 else (an * an * an if hr == 3 else (an * an) * (an * an))
            a2h = an_h.real * an_h.real + an_h.imag * an_h.imag
            b2n = bn.real * bn.real + bn.imag * bn.imag
            denom = float(np.mean(a2h)) * float(np.mean(b2n))
            if denom <= 0.0:
                continue
            num_c = complex(np.mean(an_h * np.conj(bn)))
            val = min(1.0, max(0.0, (num_c.real * num_c.real + num_c.imag * num_c.imag) / denom))
            vals.append(val)
            wts.append(float(np.mean(ma * mb)))
        sw = sum(wts)
        if not vals or sw <= 0.0:
            return None
        return float(sum(v * w for v, w in zip(vals, wts)) / sw)

    # 1. Kim-Powers normalized polycoherence segments (50% overlap per anchor, non-duplicate)
    z1_all: List[np.ndarray] = []
    z2_all: List[np.ndarray] = []
    z1_loc_a: Optional[np.ndarray] = None
    z2_loc_a: Optional[np.ndarray] = None
    seen_b2: Set[int] = set()
    for ai, t_a in enumerate(tc_list[:4]):
        i_start = int(round(max(0.0, float(t_a)) * sr))
        min_lim = i_start if strict_bounds else 0
        c_start = int(round(max(0.0, float(t_a) + 0.02) * sr))
        t_lim = min(dur_total, float(t_a) + span_eff)
        i_lim = min(n_s, int(round(t_lim * sr)))
        c_end = int(round(min(dur_total - 0.01, t_lim) * sr))
        cs: List[int] = []
        c = max(c_start, min_lim + half) if strict_bounds else c_start
        max_lim = i_lim if strict_bounds else n_s
        while c <= c_end and len(cs) < 20:
            if c - half >= min_lim and c - half + L <= max_lim:
                bk = c // hop_b2
                if bk not in seen_b2:
                    seen_b2.add(bk)
                    cs.append(c)
            c += hop_b2
        if cs:
            c_arr = np.asarray(cs, dtype=np.int64)
            za = demod_frames(wav, sr, c_arr, f1, L, win, w_norm)
            zb = demod_frames(wav, sr, c_arr, f2, L, win, w_norm)
            if ai == 0:
                z1_loc_a, z2_loc_a = za, zb
            z1_all.append(za)
            z2_all.append(zb)
    if z1_loc_a is not None and z2_loc_a is not None:
        out["F_nseg_loc"] = int(len(z1_loc_a))
        if len(z1_loc_a) >= 4:
            out["F_b2_loc"] = _kim_powers(z1_loc_a, z2_loc_a)
    if z1_all:
        Z1p = np.vstack(z1_all)
        Z2p = np.vstack(z2_all)
        n_seg = int(len(Z1p))
        out["F_nseg"] = n_seg
        if n_seg >= 4:
            b2p = _kim_powers(Z1p, Z2p)
            out["F_b2_pool"] = b2p
            if b2p is not None:
                out["F_1mb2"] = float(1.0 - b2p)
                b2_deb = max(0.0, (n_seg * b2p - 1.0) / float(n_seg - 1))
                out["F_1mb2_deb"] = float(1.0 - b2_deb)

    # 2. Per-anchor non-interleaved F_hpl (strictly separate sorted anchors, uniform 5 ms hop)
    hpl_mags_4: List[float] = []
    hpl_wts_4: List[float] = []
    hpl_mags_3: List[float] = []
    hpl_wts_3: List[float] = []
    tot_valid = 0
    for ai, t_a in enumerate(tc_list[:4]):
        i_start = int(round(max(0.0, float(t_a)) * sr))
        min_lim = i_start if strict_bounds else 0
        c_start = int(round(max(0.0, float(t_a) + 0.02) * sr))
        t_lim_h = min(dur_total, float(t_a) + min(0.30, span_eff))
        i_lim_h = min(n_s, int(round(t_lim_h * sr)))
        c_end = int(round(min(dur_total - 0.01, t_lim_h) * sr))
        c0_h = max(c_start, min_lim + half) if strict_bounds else c_start
        max_lim_h = i_lim_h if strict_bounds else n_s
        cs_h = [c for c in range(c0_h, c_end + 1, hop_hpl) if c - half >= min_lim and c - half + L <= max_lim_h][:32]
        if len(cs_h) < 3:
            continue
        c_arr = np.asarray(sorted(cs_h), dtype=np.int64)
        za = demod_frames(wav, sr, c_arr, f1, L, win, w_norm)
        zb = demod_frames(wav, sr, c_arr, f2, L, win, w_norm)
        loc_m: List[float] = []
        loc_w: List[float] = []
        for ch in (0, 1):
            a = za[:, ch]
            b = zb[:, ch]
            ma = np.abs(a)
            mb = np.abs(b)
            ok = (ma > 0.0) & (mb > 0.0)
            nv = int(np.sum(ok))
            if nv < 3:
                continue
            cv = c_arr[ok]
            av = a[ok]
            bv = b[ok]
            mav = ma[ok]
            mbv = mb[ok]
            # True integer hop index via round (never //)
            m_idx = np.round((cv - cv[0]).astype(np.float64) / float(hop_hpl)).astype(np.int64)
            # Strictly gap-free contiguous pairs m_{j+1} - m_j == 1
            contig = np.flatnonzero((m_idx[1:] - m_idx[:-1]) == 1)
            if len(contig) < 2:
                continue
            ua = av / mav
            ub = bv / mbv
            ua_h = ua * ua if hr == 2 else (ua * ua * ua if hr == 3 else (ua * ua) * (ua * ua))
            u = ua_h * np.conj(ub)
            prod = np.sum(u[contig + 1] * np.conj(u[contig]))
            w_a = float(np.angle(prod)) if abs(prod) > 0.0 else 0.0
            u_det = u * np.exp((-1j * w_a) * m_idx.astype(np.float64))
            mag = float(abs(np.mean(u_det)))
            wt = float(np.mean(mav * mbv))
            if wt <= 0.0:
                continue
            if nv >= 4 and len(contig) >= 3:
                hpl_mags_4.append(mag)
                hpl_wts_4.append(wt)
                tot_valid += nv
                if ai == 0:
                    loc_m.append(mag)
                    loc_w.append(wt)
            elif len(contig) >= 2:
                hpl_mags_3.append(mag)
                hpl_wts_3.append(wt)
        if ai == 0 and loc_m and sum(loc_w) > 0.0:
            out["F_hpl_loc"] = float(sum(m * w for m, w in zip(loc_m, loc_w)) / sum(loc_w))
    out["F_hpl_nvalid"] = int(tot_valid)
    if hpl_mags_4 and sum(hpl_wts_4) > 0.0:
        out["F_hpl_pool"] = float(sum(m * w for m, w in zip(hpl_mags_4, hpl_wts_4)) / sum(hpl_wts_4))
    if hpl_mags_3 and sum(hpl_wts_3) > 0.0:
        out["F_hpl_n3"] = float(sum(m * w for m, w in zip(hpl_mags_3, hpl_wts_3)) / sum(hpl_wts_3))
    return out


# ---------------------------------------------------------------------------
# Family E: Hann-Windowed Detrended `E_mod_plv` (`0.32 s`, `sec 3c`)
# ---------------------------------------------------------------------------
def compute_e_mod_plv(
    wav: np.ndarray,
    sr: int,
    f_k: float,
    tc: float,
    dur_total: float,
    wcache: WinCache,
    n_frames: int = 64,
) -> Dict[str, Any]:
    """Local `0.32 s` (`64 x 5 ms`) amplitude-weighted `PLV_mod` over `[2, 18] Hz` (strictly in-bounds)."""
    f_nyq = 0.5 * float(sr)
    caus = f"local_window_{n_frames * DEMOD_HOP_S:.2f}s"
    if f_k <= 10.0 or f_k >= f_nyq - 1.0 or wav.size == 0 or n_frames < 16:
        return {"causality": caus, "plv_mod": None, "mod_frac": None, "mod_cv": 0.0, "n_harm": 0}
    hop = max(1, int(round(DEMOD_HOP_S * sr)))
    dt_hop = float(hop) / float(sr)
    t_start = max(0.0, min(tc + 0.01, max(0.0, dur_total - 0.02)))
    specs: List[np.ndarray] = []
    fracs: List[float] = []
    cvs: List[float] = []
    nf_cache: Dict[int, Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = {}
    for h in range(1, 6):
        fh = f_k * float(h)
        if fh >= f_nyq - 1.0:
            break
        L_h = float(np.clip(6.0 / fh, 0.032, 0.160))
        Z, _ = demod_strip_5ms(wav, sr, fh, t_start, n_frames, L_h, wcache)
        nf = int(len(Z))
        if nf < 16:
            continue
        if nf not in nf_cache:
            wh = np.hanning(nf).astype(np.float64)
            ta = np.arange(nf, dtype=np.float64)
            ta = ta - np.mean(ta)
            td = max(float(np.sum(ta * ta)), 1.0)
            fm = np.fft.rfftfreq(nf, d=dt_hop)
            nf_cache[nf] = (wh, ta, td, (fm >= 2.0) & (fm <= 18.0), fm > 0.0)
        win_h, t_ax, t_den, band_m, ac_m = nf_cache[nf]
        if not np.any(band_m):
            continue
        env = np.sqrt(Z[:, 0].real ** 2 + Z[:, 0].imag ** 2 + Z[:, 1].real ** 2 + Z[:, 1].imag ** 2)
        em = float(np.mean(env))
        if em <= 0.0:
            continue
        cvs.append(float(np.std(env)) / em)
        g = np.log(env + 1e-4 * em)
        g = g - np.mean(g)
        slope = float(np.dot(g, t_ax)) / t_den
        g = (g - slope * t_ax) * win_h
        G = np.fft.rfft(g)
        p_ac = float(np.sum(np.abs(G[ac_m]) ** 2))
        if p_ac <= 0.0:
            continue
        p_bm = float(np.sum(np.abs(G[band_m]) ** 2))
        fracs.append(p_bm / p_ac)
        specs.append(G[band_m])
    mod_frac = float(np.mean(fracs)) if fracs else None
    mod_cv = float(np.mean(cvs)) if cvs else 0.0
    if len(specs) < 2:
        return {"causality": caus, "plv_mod": None, "mod_frac": mod_frac, "mod_cv": mod_cv, "n_harm": len(specs)}
    plvs: List[float] = []
    for i in range(len(specs)):
        for j in range(i + 1, len(specs)):
            a, b = specs[i], specs[j]
            ma, mb = np.abs(a), np.abs(b)
            w = ma * mb
            sw = float(np.sum(w))
            if sw <= 0.0:
                continue
            cross = a * np.conj(b)
            plvs.append(float(abs(np.sum(cross)) / sw))
    plv = float(np.mean(plvs)) if plvs else None
    return {"causality": caus, "plv_mod": plv, "mod_frac": mod_frac, "mod_cv": mod_cv, "n_harm": len(specs)}


# ---------------------------------------------------------------------------
# Family C: Stereo `C_gd_scat` + 2nd-Order 3-Scale Morlet (`sec 3c`)
# ---------------------------------------------------------------------------
def compute_c_gd_scat(
    wav: np.ndarray,
    sr: int,
    f_k: float,
    tc: float,
    dur_total: float,
    wcache: WinCache,
) -> Dict[str, Any]:
    """Energy-weighted cross-frequency GD coherence (`run_g06_s0_funnel.py:L1122-1129`, `sec 3c`)
    plus Hann-windowed detrended 2nd-order 3-scale Morlet `{4, 8, 16} Hz` scattering."""
    f_nyq = 0.5 * float(sr)
    n_s = int(wav.shape[0])
    if f_k <= 10.0 or f_k >= f_nyq - 1.0 or n_s == 0:
        return {"gd_coh": 0.0, "scat_4": 0.0, "scat_8": 0.0, "scat_16": 0.0, "scat_sum": 0.0, "n_frames_valid": 0}
    avail_s = max(0.0, float(n_s) / float(sr) - float(tc))
    # 1. Cross-frequency group-delay coherence (-dphi/df) on centered Hann rfft (`>= 60 ms` required)
    min_gd_s = 0.060
    gd_coh = 0.0
    if avail_s >= min_gd_s and n_s >= max(512, int(round(min_gd_s * sr))):
        L_gd = max(512, min(n_s, int(round(min(0.120, avail_s) * sr))))
        nfft_gd = _next_pow2(max(2 * L_gd, 4096))
        win_gd, _ = wcache.get(L_gd)
        c_gd = int(round((float(tc) + min(0.060, 0.5 * avail_s)) * sr))
        bL_g, bR_g = _slice_windows_stereo(wav, np.asarray([c_gd], dtype=np.int64), win_gd)
        zL_g = np.fft.rfft(bL_g[0], n=nfft_gd)
        zR_g = np.fft.rfft(bR_g[0], n=nfft_gd)
        df_gd = float(sr) / float(nfft_gd)
        nb_gd = len(zL_g)
        b_idx = int(round(f_k / df_gd))
        step_gd = max(1, int(round(float(nfft_gd) / float(L_gd))))
        if 2 * step_gd <= b_idx <= nb_gd - 1 - 2 * step_gd:
            sl_L = zL_g[b_idx - 2 * step_gd : b_idx + 2 * step_gd + 1 : step_gd]
            sl_R = zR_g[b_idx - 2 * step_gd : b_idx + 2 * step_gd + 1 : step_gd]
            eL_g = float(np.sum(sl_L.real * sl_L.real + sl_L.imag * sl_L.imag))
            eR_g = float(np.sum(sl_R.real * sl_R.real + sl_R.imag * sl_R.imag))
            def _spec_gd(sl: np.ndarray) -> float:
                m = np.abs(sl)
                den = float(np.sum(m[1:] * m[:-1]))
                if den <= 0.0:
                    return 0.0
                return float(abs(np.sum(sl[1:] * np.conj(sl[:-1]))) / den)
            gdL = _spec_gd(sl_L) if eL_g > 0.0 else 0.0
            gdR = _spec_gd(sl_R) if eR_g > 0.0 else 0.0
            e_tot_g = eL_g + eR_g
            gd_coh = float((eL_g * gdL + eR_g * gdR) / e_tot_g) if e_tot_g > 0.0 else 0.0

    # 2. 2nd-order 3-scale zero-mean normalized Morlet scattering on strictly in-bounds Hann-windowed envelope
    L_s = float(np.clip(6.0 / f_k, 0.032, 0.160))
    n_fr = 64
    hop = max(1, int(round(DEMOD_HOP_S * sr)))
    dt_hop = float(hop) / float(sr)
    t_start = max(0.0, float(tc) + 0.01)
    Z, _ = demod_strip_5ms(wav, sr, f_k, t_start, n_fr, L_s, wcache)
    nf = int(len(Z))
    scats: Dict[int, float] = {4: 0.0, 8: 0.0, 16: 0.0}
    if nf >= 16:
        env = np.sqrt(Z[:, 0].real ** 2 + Z[:, 0].imag ** 2 + Z[:, 1].real ** 2 + Z[:, 1].imag ** 2)
        s1 = float(np.mean(env))
        if s1 > 0.0:
            env_n = env - s1
            t_ax = np.arange(nf, dtype=np.float64)
            t_ax = t_ax - np.mean(t_ax)
            t_den = max(float(np.sum(t_ax * t_ax)), 1.0)
            env_n = (env_n - (float(np.dot(env_n, t_ax)) / t_den) * t_ax) * np.hanning(nf).astype(np.float64)
            fs_m = 1.0 / dt_hop
            E_fft = np.fft.fft(env_n)
            freqs = np.fft.fftfreq(nf, d=dt_hop)
            for lam2 in (4, 8, 16):
                sig = max(0.35 * float(lam2), 0.8)
                psi = np.exp(-0.5 * ((freqs - float(lam2)) / sig) ** 2)
                psi_dc = math.exp(-0.5 * (float(lam2) / sig) ** 2)
                psi = psi - psi_dc * np.exp(-0.5 * (freqs / sig) ** 2)
                pn = float(np.sqrt(np.mean(psi * psi)))
                if pn > 0.0 and float(lam2) < 0.5 * fs_m:
                    psi = psi / pn
                    conv = np.fft.ifft(E_fft * psi)
                    scats[lam2] = float(np.mean(np.abs(conv)) / s1)
    else:
        gd_coh = 0.0
    return {
        "gd_coh": gd_coh,
        "scat_4": scats[4], "scat_8": scats[8], "scat_16": scats[16],
        "scat_sum": float(scats[4] + scats[8] + scats[16]),
        "n_frames_valid": nf,
    }


# ---------------------------------------------------------------------------
# Family B: Pitch-Scaled Semitone Chirp `B_frft_ridge` (`sec 3c`)
# ---------------------------------------------------------------------------
def compute_b_frft_ridge(
    wav: np.ndarray,
    sr: int,
    f_k: float,
    tc: float,
    wcache: WinCache,
    center_offset_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Octave-invariant semitone chirp ridge `alpha(f_k, r) = r * f_k * (ln 2 / 12)`.

    Scores dechirped peak power `max_r |z(f_k, r)|^2` against off-frequency flank/background
    power outside the Hann main lobe (`3..5 / L_s`, dB, exact `c^0`, `L <-> R` symmetric,
    matching `run_g06_s0_funnel.py:L1110-1120`), retaining chirp-rate sharpness `ridge_sharp`
    (`max(es)/mean(es) - 1 in [0, 4]`) and `best_r_st_s` separately.
    """
    f_nyq = 0.5 * float(sr)
    n_s = int(wav.shape[0])
    if f_k <= 10.0 or f_k >= f_nyq - 1.0 or n_s == 0:
        return {"ridge_db": 0.0, "ridge_sharp": 0.0, "best_r_st_s": 0.0}
    avail_s = max(0.0, float(n_s) / float(sr) - float(tc))
    L_s = float(np.clip(8.0 / f_k, 0.040, 0.200))
    if avail_s > 0.0:
        L_s = min(L_s, max(0.024, avail_s))
    L = max(32, int(round(L_s * sr)))
    win, w_norm = wcache.get(L)
    c_off = float(center_offset_s) if center_offset_s is not None else min(max(0.04, 0.5 * L_s), 0.5 * avail_s)
    c = int(round((float(tc) + c_off) * sr))
    bufL, bufR = _slice_windows_stereo(wav, np.asarray([c], dtype=np.int64), win)
    xL, xR = bufL[0], bufR[0]
    e_seg = float(np.sum(xL * xL + xR * xR))
    if e_seg <= 0.0:
        return {"ridge_db": 0.0, "ridge_sharp": 0.0, "best_r_st_s": 0.0}
    t_rel = (np.arange(L, dtype=np.float64) - (L // 2)) / float(sr)
    df_null = float(sr) / float(L)
    # 3 center probe bins (0, +-0.25/L) and 6 flank probes outside +-2.8/L Hann main lobe
    f_cands = np.array([f_k - 0.25 * df_null, f_k, f_k + 0.25 * df_null], dtype=np.float64)
    f_cands = f_cands[(f_cands > 4.0) & (f_cands < f_nyq - 1.0)]
    if len(f_cands) == 0:
        f_cands = np.array([f_k], dtype=np.float64)
    flank_offs = np.array([-4.6, -3.7, -2.9, 2.9, 3.7, 4.6], dtype=np.float64) * df_null
    f_flanks = f_k + flank_offs
    f_flanks = f_flanks[(f_flanks > 4.0) & (f_flanks < f_nyq - 1.0)]
    if len(f_flanks) == 0:
        return {"ridge_db": 0.0, "ridge_sharp": 0.0, "best_r_st_s": 0.0}
    f_all = np.concatenate([f_cands, f_flanks])
    n_c = len(f_cands)
    dft_mat = np.exp((-2j * math.pi) * np.outer(f_all, t_rel)) * w_norm  # (F_p, L)
    # Homogeneous floor proportional to window energy (exact c^2)
    bg_floor = 1e-10 * e_seg * (w_norm * w_norm)
    rates = (-10.0, -5.0, 0.0, 5.0, 10.0)
    pk_list: List[float] = []
    db_list: List[float] = []
    for r in rates:
        alpha = r * f_k * LN2_OVER_12
        if alpha == 0.0:
            yL, yR = xL, xR
        else:
            dechirp = np.exp((-1j * math.pi * alpha) * (t_rel * t_rel))
            yL = xL * dechirp
            yR = xR * dechirp
        zL = np.matmul(dft_mat, yL)
        zR = np.matmul(dft_mat, yR)
        pw = (zL.real * zL.real + zL.imag * zL.imag) + (zR.real * zR.real + zR.imag * zR.imag)
        pk = float(np.max(pw[:n_c]))
        bg = float(np.mean(pw[n_c:])) + bg_floor
        pk_list.append(pk)
        db_list.append(float(10.0 * math.log10(max(pk / bg, 1e-10))) if pk > 0.0 else 0.0)
    bi = int(np.argmax(db_list))
    em = sum(pk_list) / float(len(pk_list))
    sharp = (max(pk_list) / em - 1.0) if em > 0.0 else 0.0
    return {"ridge_db": float(db_list[bi]), "ridge_sharp": float(sharp), "best_r_st_s": float(rates[bi])}


# ---------------------------------------------------------------------------
# Family G: Strictly Isolated Non-Causal Recurrence (`MIDI [12, 108]`, `|dt| > 0.5 s`)
# ---------------------------------------------------------------------------
def build_clip_recurrence_97(wav: np.ndarray, sr: int) -> Dict[str, Any]:
    """`50 ms`-hop `97`-key `[12, 108]` degree-`0` `L <-> R` symmetric log-energy embeddings."""
    hop = max(1, int(round(0.050 * sr)))
    n_s = int(wav.shape[0])
    n_fr = max(1, n_s // hop)
    times = (np.arange(n_fr, dtype=np.float64) * hop + hop // 2) / float(sr)
    p_ref = signal_power_ref(wav)
    if p_ref <= 0.0 or n_fr < 2:
        return {"times": times, "emb_u": np.zeros((n_fr, N_KEYS_97), dtype=np.float64), "z_norm": np.zeros((n_fr, N_KEYS_97), dtype=np.float64)}
    f_nyq = 0.5 * float(sr)
    f0 = np.array([midi_to_hz(MIDI_LO_97 + i) for i in range(N_KEYS_97)], dtype=np.float64)
    # Use nfft = 32768 for crisp sub-A0 (k < 36, df = 1.35 Hz at 44.1 kHz) and 4096 for k >= 36
    L_lo = min(32768, max(64, int(round(0.280 * sr))))
    win_lo = np.hanning(L_lo).astype(np.float64)
    sc_lo = 2.0 / (32768.0 * float(np.sum(win_lo * win_lo)))
    df_lo = float(sr) / 32768.0
    b1_lo = np.clip(np.round(f0[:24] / df_lo).astype(np.int64), 1, 16382)
    b2_lo = np.clip(np.round((2.0 * f0[:24]) / df_lo).astype(np.int64), 1, 16382)
    b3_lo = np.clip(np.round((3.0 * f0[:24]) / df_lo).astype(np.int64), 1, 16382)
    b4_lo = np.clip(np.round((4.0 * f0[:24]) / df_lo).astype(np.int64), 1, 16382)

    L_hi = min(4096, max(64, int(round(0.092 * sr))))
    win_hi = np.hanning(L_hi).astype(np.float64)
    sc_hi = 2.0 / (4096.0 * float(np.sum(win_hi * win_hi)))
    df_hi = float(sr) / 4096.0
    b1_hi = np.clip(np.round(f0[24:] / df_hi).astype(np.int64), 1, 2046)
    b2_hi = np.clip(np.round((2.0 * f0[24:]) / df_hi).astype(np.int64), 1, 2046)
    has2_hi = (2.0 * f0[24:]) < (f_nyq - 1.0)

    centers = (np.arange(n_fr, dtype=np.int64) * hop + hop // 2)
    bL0, bR0 = _slice_windows_stereo(wav, centers, win_lo)
    Z0L = np.fft.rfft(bL0, n=32768, axis=1)
    Z0R = np.fft.rfft(bR0, n=32768, axis=1)
    p0 = (Z0L.real ** 2 + Z0L.imag ** 2 + Z0R.real ** 2 + Z0R.imag ** 2) * sc_lo

    bL1, bR1 = _slice_windows_stereo(wav, centers, win_hi)
    Z1L = np.fft.rfft(bL1, n=4096, axis=1)
    Z1R = np.fft.rfft(bR1, n=4096, axis=1)
    p1 = (Z1L.real ** 2 + Z1L.imag ** 2 + Z1R.real ** 2 + Z1R.imag ** 2) * sc_hi

    E = np.zeros((n_fr, N_KEYS_97), dtype=np.float64)
    E[:, :24] = p0[:, b1_lo] + p0[:, b2_lo] + p0[:, b3_lo] + p0[:, b4_lo]
    E[:, 24:] = p1[:, b1_hi] + np.where(has2_hi[None, :], p1[:, b2_hi], 0.0)
    # Frame-relative exact degree-0 log-energy
    f_max = np.max(E, axis=1, keepdims=True)
    eps_f = np.maximum(1e-8 * f_max, 1e-12 * p_ref)
    L_mat = np.log(E + eps_f) - np.log(np.maximum(f_max, 1e-12 * p_ref))
    mu = np.mean(L_mat, axis=1, keepdims=True)
    sd = np.std(L_mat, axis=1, keepdims=True)
    z_norm = np.where((sd > 1e-12) & (f_max > 0.0), (L_mat - mu) / np.where(sd > 1e-12, sd, 1.0), 0.0)
    enorm = np.linalg.norm(z_norm, axis=1, keepdims=True)
    emb_u = np.where(enorm > 0.0, z_norm / np.where(enorm > 0.0, enorm, 1.0), 0.0)
    return {"times": times, "emb_u": emb_u, "z_norm": z_norm}


def query_recurrence_97(
    rec_cache: Dict[str, Any],
    tc: float,
    min_dt_s: float = 0.50,
    min_cos: float = 0.35,
    top_k: int = 3,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Return `(scores_97, support_ptrs)` strictly from anchors with `|t - tc| > min_dt_s`."""
    times = rec_cache["times"]
    emb_u = rec_cache["emb_u"]
    z_norm = rec_cache["z_norm"]
    if len(times) < 2:
        return np.zeros(N_KEYS_97, dtype=np.float64), []
    qi = int(np.argmin(np.abs(times - float(tc))))
    q = emb_u[qi]
    if float(np.linalg.norm(q)) <= 0.0:
        return np.zeros(N_KEYS_97, dtype=np.float64), []
    sims = np.matmul(emb_u, q)
    far = np.abs(times - float(tc)) > float(min_dt_s)
    sims = np.where(far, sims, -1.0)
    cands = np.flatnonzero(sims >= float(min_cos))
    if len(cands) == 0:
        return np.zeros(N_KEYS_97, dtype=np.float64), []
    order = cands[np.argsort(-sims[cands])]
    # Non-maximum suppression across anchors (>= 0.25 s apart)
    picked: List[int] = []
    for idx in order:
        ii = int(idx)
        if all(abs(float(times[ii]) - float(times[pj])) >= 0.25 for pj in picked):
            picked.append(ii)
            if len(picked) >= top_k:
                break
    if not picked:
        return np.zeros(N_KEYS_97, dtype=np.float64), []
    wts = np.array([float(sims[ii]) for ii in picked], dtype=np.float64)
    wts = wts / max(float(np.sum(wts)), 1e-12)
    sc = np.zeros(N_KEYS_97, dtype=np.float64)
    ptrs: List[Dict[str, float]] = []
    for ii, w in zip(picked, wts):
        sc += w * np.maximum(z_norm[ii], 0.0)
        ptrs.append({"anchor_t_s": round(float(times[ii]), 4), "cos_sim": round(float(sims[ii]), 4)})
    return sc, ptrs


def rest_probe_centers(rest_windows: Sequence[Sequence[float]], dur_total: float, sr: int) -> List[Tuple[float, float, np.ndarray]]:
    """Build rest-window probe center arrays matching `eval_g04_s2.py:L417-436`."""
    out: List[Tuple[float, float, np.ndarray]] = []
    n_s = max(1, int(round(dur_total * sr)))
    for rw in rest_windows:
        t0r, t1r = float(rw[0]), float(rw[1])
        tt = t0r + 0.12
        while tt <= t1r - 0.12:
            t_hi = min(tt + 0.24, t1r - 0.02)
            if t_hi > tt + 0.02:
                c_pts = np.unique(np.clip(np.linspace(tt, t_hi, 3), 0.0, max(0.0, dur_total - 0.01)) * sr).astype(np.int64)
                c_pts = np.clip(c_pts, 0, n_s - 1)
                if len(c_pts) > 0:
                    out.append((t0r, t1r, c_pts))
            tt += 0.25
    return out


def compute_e_mod_plv_pair(
    wav: np.ndarray,
    sr: int,
    f_lo: float,
    f_hi: float,
    tc: float,
    dur_total: float,
    wcache: WinCache,
    n_frames: int = 64,
    max_span_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Cross-note amplitude-weighted `PLV_mod` (`[2, 18] Hz`) between disjoint `f_lo` and `f_hi` harmonics."""
    f_nyq = 0.5 * float(sr)
    caus = f"local_window_{n_frames * DEMOD_HOP_S:.2f}s"
    if f_lo <= 10.0 or f_hi <= 10.0 or f_hi >= f_nyq - 1.0 or wav.size == 0 or n_frames < 16:
        return {"causality": caus, "plv_cross": None, "mod_frac_hi": None, "mod_cv_hi": 0.0, "mod_cv_lo": 0.0}
    hop = max(1, int(round(DEMOD_HOP_S * sr)))
    dt_hop = float(hop) / float(sr)
    n_req = int(n_frames)
    if max_span_s is not None:
        n_req = min(n_req, max(0, int(math.floor(max(0.0, float(max_span_s)) / dt_hop))))
        if n_req < 16:
            return {"causality": caus, "plv_cross": None, "mod_frac_hi": None, "mod_cv_hi": 0.0, "mod_cv_lo": 0.0}
    t_start = max(0.0, float(tc) + 0.01)
    nf_cache: Dict[int, Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = {}

    def _spec_at(fh: float) -> Tuple[Optional[np.ndarray], float, float]:
        if fh >= f_nyq - 1.0:
            return None, 0.0, 0.0
        L_h = float(np.clip(6.0 / fh, 0.032, 0.160))
        Z, _ = demod_strip_5ms(wav, sr, fh, t_start, n_req, L_h, wcache)
        nf = int(len(Z))
        if nf < 16:
            return None, 0.0, 0.0
        if nf not in nf_cache:
            wh = np.hanning(nf).astype(np.float64)
            ta = np.arange(nf, dtype=np.float64)
            ta = ta - np.mean(ta)
            td = max(float(np.sum(ta * ta)), 1.0)
            fm = np.fft.rfftfreq(nf, d=dt_hop)
            nf_cache[nf] = (wh, ta, td, (fm >= 2.0) & (fm <= 18.0), fm > 0.0)
        win_h, t_ax, t_den, band_m, ac_m = nf_cache[nf]
        if not np.any(band_m):
            return None, 0.0, 0.0
        env = np.sqrt(Z[:, 0].real ** 2 + Z[:, 0].imag ** 2 + Z[:, 1].real ** 2 + Z[:, 1].imag ** 2)
        em = float(np.mean(env))
        if em <= 0.0:
            return None, 0.0, 0.0
        cv = float(np.std(env)) / em
        g = np.log(env + 1e-4 * em)
        g = g - np.mean(g)
        slope = float(np.dot(g, t_ax)) / t_den
        g = (g - slope * t_ax) * win_h
        G = np.fft.rfft(g)
        p_ac = float(np.sum(np.abs(G[ac_m]) ** 2))
        if p_ac <= 0.0:
            return None, 0.0, cv
        return G[band_m], float(np.sum(np.abs(G[band_m]) ** 2)) / p_ac, cv

    # Exclude any `f_lo` harmonic within +/-50 ct of any `f_hi` harmonic (prevents 3*f_lo == 1*f_hi self-correlation on +19)
    hi_fs = [f_hi * float(h) for h in (1, 2) if f_hi * float(h) < f_nyq - 1.0]
    lo_fs: List[float] = []
    for h in (1, 3, 2, 5, 7):
        fh = f_lo * float(h)
        if fh >= f_nyq - 1.0:
            continue
        if all(abs(1200.0 * math.log2(fh / fhb)) > 50.0 for fhb in hi_fs):
            lo_fs.append(fh)
            if len(lo_fs) >= 2:
                break
    lo_res = [(fh, *_spec_at(fh)) for fh in lo_fs]
    hi_res = [(fh, *_spec_at(fh)) for fh in hi_fs]
    lo_sp = [(fh, s) for fh, s, _, _ in lo_res if s is not None]
    hi_sp = [(fh, s) for fh, s, _, _ in hi_res if s is not None]
    hi_fr = [fr for _, s, fr, _ in hi_res if s is not None]
    cv_lo = max((c for _, s, _, c in lo_res if s is not None), default=0.0)
    cv_hi = max((c for _, s, _, c in hi_res if s is not None), default=0.0)
    mf_hi = float(np.mean(hi_fr)) if hi_fr else None
    if not lo_sp or not hi_sp:
        return {"causality": caus, "plv_cross": None, "mod_frac_hi": mf_hi, "mod_cv_hi": cv_hi, "mod_cv_lo": cv_lo}
    plvs: List[float] = []
    for fh_a, a in lo_sp:
        for fh_b, b in hi_sp:
            if abs(fh_a - fh_b) / max(fh_a, fh_b) < 0.03:
                continue
            w = np.abs(a) * np.abs(b)
            sw = float(np.sum(w))
            if sw > 0.0:
                plvs.append(float(abs(np.sum(a * np.conj(b))) / sw))
    return {"causality": caus, "plv_cross": float(np.mean(plvs)) if plvs else None, "mod_frac_hi": mf_hi, "mod_cv_hi": cv_hi, "mod_cv_lo": cv_lo}


def compute_5ms_if_delta_hz(wav: np.ndarray, sr: int, tc: float, f_k: float, wcache: WinCache) -> Tuple[float, bool]:
    """Uniform `5 ms`-hop instantaneous-frequency offset `delta_f` (Nyquist `+/-100 Hz`)."""
    f_nyq = 0.5 * float(sr)
    aliased = bool(f_k > IF_ALIAS_HZ_5MS)
    if f_k <= 10.0 or f_k >= f_nyq - 1.0 or wav.size == 0:
        return 0.0, aliased
    L_s = float(np.clip(6.0 / f_k, 0.024, 0.160))
    Z, _ = demod_strip_5ms(wav, sr, f_k, max(0.0, tc + 0.02), 5, L_s, wcache)
    if len(Z) < 2:
        return 0.0, aliased
    # L <-> R symmetric phase increment
    num = np.sum(Z[1:, 0] * np.conj(Z[:-1, 0]) + Z[1:, 1] * np.conj(Z[:-1, 1]))
    if abs(num) <= 0.0:
        return 0.0, aliased
    dt_hop = float(max(1, int(round(DEMOD_HOP_S * sr)))) / float(sr)
    dphi = float(np.angle(num))
    df_hz = dphi / (2.0 * math.pi * dt_hop)
    df_hz = float(np.clip(df_hz, -100.0, 100.0))
    return df_hz, aliased
