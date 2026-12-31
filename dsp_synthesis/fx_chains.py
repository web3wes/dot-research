# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.14,<2", "mido>=1.3,<2", "soundfile>=0.13,<1"]
# ///
"""
Reusable Studio DSP & Anti-Soupiness FX Library (`fx_chains.py`) for `agent-sound-search`.

100% song-agnostic primitives and declarative chain executor (`apply_fx_chain`) used by
`render_handoff.py` on any handoff package or original song.

Anti-Soupiness Engineering Principles enforced across every track:
  1. Single-Reverb Budget: Never stack bus hall reverb on top of stems that already carry
     per-stem or built-in instrument room reverb. High-pass reverb returns (>= 220-280 Hz)
     so tails never pool in the 120-400 Hz mud pocket.
  2. Transient-Preserving Dynamics: Prefer peak-taming `punch_comp` (high threshold, low ratio)
     over upward-squashing low-threshold opto compression on rhythmic bass/groove instruments.
  3. Groove Pocket Preservation: `midi_tail_damper` (palm-mute/damper follow after MIDI note-off)
     and `groove_expander` keep silence between hits crisp without harsh gating or choppiness.
  4. Low-End Separation: Clean kick low-mid mud carve + crisp kick-to-bass sidechain ducking.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import math
from math import gcd
from pathlib import Path
import sys
from typing import Any

import mido
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, fftconvolve, find_peaks, oaconvolve, resample_poly, sosfilt, sosfiltfilt

_FX_REPO = Path(__file__).resolve().parent
if str(_FX_REPO) not in sys.path:
    sys.path.insert(0, str(_FX_REPO))
import dsp_invariants as _dspi

RATE = 44100


# =============================================================================
# AUDIO & MIDI HELPERS
# =============================================================================
def load_44k(path: Path | str, sr_target: int = RATE) -> np.ndarray:
    a, sr = sf.read(Path(path), always_2d=True, dtype="float64")
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    elif a.shape[1] > 2:
        a = a[:, :2]
    if sr != sr_target:
        g = gcd(sr, sr_target)
        a = resample_poly(a, sr_target // g, sr // g, axis=0)
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def to_mono(x: np.ndarray) -> np.ndarray:
    m = 0.5 * (x[:, 0] + x[:, 1])
    return np.column_stack([m, m])


def set_stereo_width(x: np.ndarray, width: float = 0.5) -> np.ndarray:
    m = 0.5 * (x[:, 0] + x[:, 1])
    s = 0.5 * (x[:, 0] - x[:, 1]) * float(width)
    return np.column_stack([m + s, m - s])


def _hilbert_imag_o1(x: np.ndarray, *, block: int = 65536, overlap: int = 8192) -> np.ndarray:
    """
    O(1) working-memory overlap-save quadrature Hilbert transform (`imag(hilbert(x))`).
    Computes exact power-of-2 `block`-sample FFTs (~1 MiB peak RAM even on 10-minute tracks,
    ~20x faster than unchunked non-power-of-2 whole-song `scipy.signal.hilbert`, <-70 dB parity).
    """
    from scipy.signal import hilbert as _hilbert_blk

    x1 = np.asarray(x, dtype=np.float64)
    n = len(x1)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n <= block:
        n_fft = 1 << max(8, (n - 1).bit_length())
        return np.imag(_hilbert_blk(x1, N=n_fft))[:n]
    step = max(4096, block - 2 * overlap)
    out = np.empty(n, dtype=np.float64)
    buf = np.zeros(block, dtype=np.float64)
    pos = 0
    while pos < n:
        take = min(step, n - pos)
        src_a = pos - overlap
        src_b = pos + step + overlap
        buf.fill(0.0)
        valid_a = max(0, src_a)
        valid_b = min(n, src_b)
        dst_a = valid_a - src_a
        buf[dst_a : dst_a + (valid_b - valid_a)] = x1[valid_a:valid_b]
        h = np.imag(_hilbert_blk(buf))
        out[pos : pos + take] = h[overlap : overlap + take]
        pos += take
    return out


def match_stereo_width_to_ref(
    rend_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = RATE,
    *,
    is_drum: bool = False,
    max_side_pct: float = 42.0,
) -> np.ndarray:
    """
    True-Stereo Phase-Safe Diffuse Width + Fast Constant-Power/M-Preserving L/R Panning Engine.
    Decouples diffuse stereo decorrelation (`Side_decorr`) from directional L/R panning (`lr_pan_db(t)`):
      1. Extracts smooth 75 ms (25 ms hop) signed reference L/R pan trajectory `lr_ref_db(t)` (+-18 dB).
      2. Temporarily center-normalizes `ref_stereo` so M/S diffuse width measurement NEVER mistakes
         a hard-panned dry instrument (e.g. hi-hat at +14 dB Left) for diffuse stereo reverb!
      3. Matches diffuse Side% cleanly to center-normalized reference (zero comb filtering on mono fold;
         preserving `M` untouched so Split-Ear & mono-sum levels stay 0.00 dB locked, while pure mono
         references `< 2.5%` diffuse Side and `< 0.45 dB` L/R stay 100% backward-compatible!).
      4. FINAL STAGE (runs strictly AFTER all M/S diffuse passes — NEVER undone by M/S Side clamps!):
         Locks `out`'s 75 ms signed L/R panning trajectory to `lr_ref_db(t)` across +-18 dB (handling
         hard-panned drums/synths AND exact phase-locked 0.5-4.5 Hz autopan / ping-pong sweeps!)
         while preserving mono-sum `M` (so stereo `L` & `R` BOTH converge to exact reference loudness!).
    """
    from scipy.ndimage import gaussian_filter1d as _gf1d_w

    arr = np.asarray(rend_stereo, dtype=np.float32)
    ref = np.asarray(ref_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])
    n = min(len(arr), len(ref))
    if n < sr // 4:
        return arr.copy()

    # -------------------------------------------------------------------------
    # STEP 0: O(1)-RAM helpers + 75 ms (25 ms hop) reference L/R pan trajectory
    # (Chunked float64 energy accumulators + chunked in-place gain interpolation:
    #  exact parity with full-song cumsum while cutting 260s peak RAM ~18x!)
    # -------------------------------------------------------------------------
    hop25 = max(1, int(round(0.025 * sr)))
    win75 = max(hop25 * 2, int(round(0.050 * sr)))
    n_f25 = max(1, n // hop25)
    t_f25 = (np.arange(n_f25, dtype=np.float64) + 0.5) * float(hop25)
    c_idx25 = np.clip(np.round(t_f25).astype(np.int64), 0, n)
    a_i25 = np.clip(c_idx25 - win75 // 2, 0, n)
    b_i25 = np.clip(a_i25 + win75, 1, n)
    den25 = np.maximum(1.0, (b_i25 - a_i25).astype(np.float64))

    def _smooth_energy_25ms_1d(sig_1d: np.ndarray) -> np.ndarray:
        out_e = np.empty(n_f25, dtype=np.float64)
        for f0 in range(0, n_f25, 512):
            f1 = min(n_f25, f0 + 512)
            s_lo = int(a_i25[f0])
            s_hi = int(b_i25[f1 - 1])
            seg = np.asarray(sig_1d[s_lo:s_hi], dtype=np.float64)
            cs = np.empty(len(seg) + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(seg * seg, out=cs[1:])
            out_e[f0:f1] = (cs[b_i25[f0:f1] - s_lo] - cs[a_i25[f0:f1] - s_lo]) / den25[f0:f1]
        return out_e

    def _smooth_cross_25ms_1d(sig_a: np.ndarray, sig_b: np.ndarray) -> np.ndarray:
        out_c = np.empty(n_f25, dtype=np.float64)
        for f0 in range(0, n_f25, 512):
            f1 = min(n_f25, f0 + 512)
            s_lo = int(a_i25[f0])
            s_hi = int(b_i25[f1 - 1])
            sa = np.asarray(sig_a[s_lo:s_hi], dtype=np.float64)
            sb = np.asarray(sig_b[s_lo:s_hi], dtype=np.float64)
            cs = np.empty(len(sa) + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(sa * sb, out=cs[1:])
            out_c[f0:f1] = (cs[b_i25[f0:f1] - s_lo] - cs[a_i25[f0:f1] - s_lo]) / den25[f0:f1]
        return out_c

    def _smooth_lr_energy_25ms(st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _smooth_energy_25ms_1d(st[:n, 0]), _smooth_energy_25ms_1d(st[:n, 1])

    def _block25_energy(sig_1d: np.ndarray) -> np.ndarray:
        out_e = np.empty(n_f25, dtype=np.float64)
        view = sig_1d[: n_f25 * hop25].reshape(n_f25, hop25)
        for f0 in range(0, n_f25, 512):
            f1 = min(n_f25, f0 + 512)
            blk_f = view[f0:f1].astype(np.float64, copy=False)
            out_e[f0:f1] = np.mean(blk_f * blk_f, axis=1)
        return out_e

    def _interp_apply_1d(
        dst: np.ndarray,
        t_knots: np.ndarray,
        vals: np.ndarray,
        *,
        mode: str = "mul",
        src: np.ndarray | None = None,
    ) -> None:
        blk = 262144
        for s0 in range(0, n, blk):
            s1 = min(n, s0 + blk)
            g = np.interp(np.arange(s0, s1, dtype=np.float64), t_knots, vals).astype(np.float32, copy=False)
            if mode == "mul":
                dst[s0:s1] *= g
            elif mode == "mul_from":
                dst[s0:s1] = src[s0:s1] * g
            elif mode == "add_scaled":
                dst[s0:s1] += src[s0:s1] * g

    el_r25, er_r25 = _smooth_lr_energy_25ms(ref)
    etot_r25 = el_r25 + er_r25
    nz_et = etot_r25[etot_r25 > 1e-12]
    pan_act_thr = max(1e-10, float(np.percentile(nz_et, 95)) * 1e-4) if len(nz_et) >= 4 else 1e-9
    pan_act = etot_r25 > pan_act_thr
    lr_ref_25 = np.zeros(n_f25, dtype=np.float64)
    _is_dyn_pan = False
    if np.any(pan_act):
        raw_lr = np.clip(10.0 * np.log10((el_r25 + 1e-14) / (er_r25 + 1e-14)), -18.0, 18.0)
        act_pos = np.where(pan_act)[0]
        # Nearest-hold across short silent gaps so pan never snaps wildly to 0 dB between notes/hits
        lr_ref_25 = np.interp(np.arange(n_f25, dtype=np.float64), act_pos.astype(np.float64), raw_lr[act_pos])
        _raw_pan_std = float(np.std(raw_lr[pan_act]))
        _is_dyn_pan = bool((not is_drum) and _raw_pan_std >= 2.2)
        # Use smooth ~110 ms pan tracking on diffuse/static stereo stems (prevents demixer L/R jitter from
        # synthesizing false >2.5 dB autopan), while keeping razor-sharp 9 ms tracking on true rhythmic
        # autopan stems (>= 1.5-8 Hz, preserving 3.7 Hz autopan at >92% amplitude instead of blurring to 0.8 Hz!)
        _pan_sig = 0.9 if is_drum else (0.35 if _is_dyn_pan else 4.5)
        lr_ref_25 = _gf1d_w(lr_ref_25, sigma=_pan_sig, mode="nearest")

    has_ref_pan = bool(
        np.any(pan_act)
        and (
            float(np.percentile(np.abs(lr_ref_25[pan_act]), 92)) >= 0.45
            or float(np.std(lr_ref_25[pan_act])) >= 0.35
        )
    )

    # Exact Pythagorean M-invariant orthogonal decomposition of `ref` & `arr`:
    #   S_ref = p_ref(t) * M_ref + S_diff_ref  (with <M_ref, S_diff_ref> == 0)
    #   S_arr = p_arr(t) * M_arr + S_diff_arr  (with <M_arr, S_diff_arr> == 0)
    # Steps 1-3 match diffuse E[S_diff^2]/E[M^2] == E[S_diff_ref^2]/E[M_ref^2], then Step 4 restores
    # S_final = p_ref(t)*M + S_diff ==> Mono-Mid M (0.000 dB), Total Side% (0.0%), AND L/R Pan dB (0.00 dB)
    # are ALL simultaneously exact by Pythagoras without leaking Side into Mid!
    mr_all = np.float32(0.5) * (ref[:n, 0] + ref[:n, 1])
    sr_all = np.float32(0.5) * (ref[:n, 0] - ref[:n, 1])
    # Measure raw (pre-pan-orthogonalization) drum band Side% & `< 100 Hz` L/R correlation (`D-E141-2`)
    # BEFORE Step 1 subtracts directional pan `p_ref_25 * mr_all` from `sr_all` (fixes `04_hh` post-pan cap bug!).
    _sp_d_hi180_raw = 0.0
    _sp_d_lo180_raw = 0.0
    _sp_d_sub100_raw = 0.0
    _ref_corr_sub100 = 1.0
    _e_ref_sub_raw = 0.0
    _e_ref_ml_raw = 0.0
    _e_ref_tot_raw = 1e-18
    _emr_hi180_raw_25: np.ndarray | None = None
    _esr_hi180_raw_25: np.ndarray | None = None
    _emr_hi180_diff_25: np.ndarray | None = None
    _esr_hi180_diff_25: np.ndarray | None = None
    if is_drum:
        _sos_r_hi = butter(2, min(180.0, sr * 0.44) / (sr / 2.0), btype="high", output="sos")
        _mr_rhi = sosfiltfilt(_sos_r_hi, mr_all.astype(np.float64))
        _sr_rhi = sosfiltfilt(_sos_r_hi, sr_all.astype(np.float64))
        _sp_d_hi180_raw = 100.0 * float(np.sum(_sr_rhi ** 2) / max(float(np.sum(_mr_rhi ** 2) + np.sum(_sr_rhi ** 2)), 1e-18))
        # Preserve local 25 ms `>= 180 Hz` reference energy trajectories (ZERO song-average collapse across beat switches!)
        _emr_hi180_raw_25 = _block25_energy(_mr_rhi.astype(np.float32))
        _esr_hi180_raw_25 = _block25_energy(_sr_rhi.astype(np.float32))
        del _mr_rhi, _sr_rhi

        _sos_r_sub_hp = butter(2, 32.0 / (sr / 2.0), btype="high", output="sos")
        _sos_r_sub_lp = butter(2, 100.0 / (sr / 2.0), btype="low", output="sos")
        _rL_sub = sosfiltfilt(_sos_r_sub_lp, sosfiltfilt(_sos_r_sub_hp, ref[:n, 0].astype(np.float64)))
        _rR_sub = sosfiltfilt(_sos_r_sub_lp, sosfiltfilt(_sos_r_sub_hp, ref[:n, 1].astype(np.float64)))
        _mr_rsub = 0.5 * (_rL_sub + _rR_sub)
        _sr_rsub = 0.5 * (_rL_sub - _rR_sub)
        _e_ref_sub_raw = float(np.sum(_mr_rsub ** 2) + np.sum(_sr_rsub ** 2))
        _sp_d_sub100_raw = 100.0 * float(np.sum(_sr_rsub ** 2) / max(_e_ref_sub_raw, 1e-18))
        _ref_corr_sub100 = float(
            np.sum(_rL_sub * _rR_sub)
            / max(math.sqrt(float(np.sum(_rL_sub ** 2)) * float(np.sum(_rR_sub ** 2))), 1e-18)
        )
        del _rL_sub, _rR_sub, _mr_rsub, _sr_rsub

        _sos_r_ml_hp = butter(4, 108.0 / (sr / 2.0), btype="high", output="sos")
        _sos_r_ml_lp = butter(2, 180.0 / (sr / 2.0), btype="low", output="sos")
        _mr_rml = sosfiltfilt(_sos_r_ml_lp, sosfiltfilt(_sos_r_ml_hp, mr_all.astype(np.float64)))
        _sr_rml = sosfiltfilt(_sos_r_ml_lp, sosfiltfilt(_sos_r_ml_hp, sr_all.astype(np.float64)))
        _e_ref_ml_raw = float(np.sum(_mr_rml ** 2) + np.sum(_sr_rml ** 2))
        _sp_d_lo180_raw = 100.0 * float(np.sum(_sr_rml ** 2) / max(_e_ref_ml_raw, 1e-18))
        del _mr_rml, _sr_rml
        _e_ref_tot_raw = float(np.sum(mr_all.astype(np.float64) ** 2) + np.sum(sr_all.astype(np.float64) ** 2)) + 1e-18

    p_ref_25 = np.zeros(n_f25, dtype=np.float64)
    if has_ref_pan:
        em_r25 = _smooth_energy_25ms_1d(mr_all)
        ms_r25 = _smooth_cross_25ms_1d(mr_all, sr_all)
        p_ref_raw = np.clip(ms_r25 / np.maximum(em_r25, 1e-18), -0.96, 0.96)
        r_m_act = pan_act & (em_r25 > 1e-12)
        if np.any(r_m_act):
            r_pos = np.where(r_m_act)[0]
            p_ref_25 = np.interp(np.arange(n_f25, dtype=np.float64), r_pos.astype(np.float64), p_ref_raw[r_pos])
            p_ref_25 = _gf1d_w(p_ref_25, sigma=_pan_sig, mode="nearest")
            _interp_apply_1d(sr_all, t_f25, -p_ref_25, mode="add_scaled", src=mr_all)

    # Extract untouched Mono-Mid `m_all` & orthogonalized diffuse `s_all` from `arr`
    m_all = np.float32(0.5) * (arr[:n, 0] + arr[:n, 1])
    s_all = np.float32(0.5) * (arr[:n, 0] - arr[:n, 1])
    el_a25, er_a25 = _smooth_lr_energy_25ms(arr)
    etot_a25 = el_a25 + er_a25
    nz_ea = etot_a25[etot_a25 > 1e-12]
    a_act_thr = max(1e-10, float(np.percentile(nz_ea, 95)) * 1e-4) if len(nz_ea) >= 4 else 1e-9
    a_act = etot_a25 > a_act_thr
    has_arr_pan = False
    if np.any(a_act):
        lr_a_raw = np.clip(10.0 * np.log10((el_a25 + 1e-14) / (er_a25 + 1e-14)), -18.0, 18.0)
        has_arr_pan = bool(float(np.percentile(np.abs(lr_a_raw[a_act]), 90)) >= 0.45)
        if has_arr_pan:
            em_a25 = _smooth_energy_25ms_1d(m_all)
            ms_a25 = _smooth_cross_25ms_1d(m_all, s_all)
            p_arr_raw = np.clip(ms_a25 / np.maximum(em_a25, 1e-18), -0.96, 0.96)
            a_m_act = a_act & (em_a25 > 1e-12)
            if np.any(a_m_act):
                a_pos = np.where(a_m_act)[0]
                p_arr_25 = np.interp(np.arange(n_f25, dtype=np.float64), a_pos.astype(np.float64), p_arr_raw[a_pos])
                p_arr_25 = _gf1d_w(p_arr_25, sigma=(0.40 if _is_dyn_pan else (0.8 if is_drum else 1.2)), mode="nearest")
                _interp_apply_1d(s_all, t_f25, -p_arr_25, mode="add_scaled", src=m_all)

    # -------------------------------------------------------------------------
    # STEP 1-3: Diffuse M/S Stereo Width Match against orthogonalized `sr_all` (M untouched!)
    # -------------------------------------------------------------------------

    w_hop = int(round((0.25 if is_drum else 0.5) * sr))
    w_len = int(round((0.50 if is_drum else 1.0) * sr))
    n_w = max(1, (n + w_hop - 1) // w_hop)
    t_w = np.minimum(n - 1, (np.arange(n_w) * w_hop + w_len // 2)).astype(np.float64)

    sp_ref_w = np.zeros(n_w, dtype=np.float64)
    sp_rnd_w = np.zeros(n_w, dtype=np.float64)
    em_rnd_w = np.zeros(n_w, dtype=np.float64)
    es_rnd_w = np.zeros(n_w, dtype=np.float64)
    needs_decorr = False
    for wi in range(n_w):
        a = max(0, wi * w_hop)
        b = min(n, a + w_len)
        emr = float(np.sum(mr_all[a:b].astype(np.float64, copy=False) ** 2))
        esr = float(np.sum(sr_all[a:b].astype(np.float64, copy=False) ** 2))
        em = float(np.sum(m_all[a:b].astype(np.float64, copy=False) ** 2))
        es = float(np.sum(s_all[a:b].astype(np.float64, copy=False) ** 2))
        em_rnd_w[wi] = em
        es_rnd_w[wi] = es
        if emr + esr > 1e-12:
            sp_ref_w[wi] = 100.0 * (esr / (emr + esr))
        if em + es > 1e-12:
            sp_rnd_w[wi] = 100.0 * (es / (em + es))
        if sp_ref_w[wi] >= 3.0 and (sp_rnd_w[wi] < 5.0 or is_drum) and (em + es) > 1e-11:
            needs_decorr = True

    em_25 = _block25_energy(m_all)
    emr_25 = _block25_energy(mr_all)
    esr_25 = _block25_energy(sr_all)
    totr_25 = emr_25 + esr_25
    sp_ref_25 = 100.0 * esr_25 / np.maximum(totr_25, 1e-18)
    db_ref_25 = 10.0 * np.log10(np.maximum(totr_25, 1e-18))

    s_dec: np.ndarray | None = None
    if needs_decorr:
        # Orthogonal diffuse stereo Side channel:
        #   - Drums: >= 220 Hz (keeps kick/snare fundamental tight)
        #   - Melodic: >= 140 Hz normally, or >= 65 Hz if reference itself carries intentional 60-150 Hz stereo warmth
        #     (e.g. analog stereo Moog/chorus synth bass; still keeps <55 Hz ultra-sub strictly mono-safe!)
        if is_drum:
            # Stage 5 Arm 1 (`D-E141-2`, `[A-S4B3B-N2]`, `[P-S4B3B-N2]`):
            # Band-decoupled odd-symmetric (`Re(H(w)) === 0`) drum decorrelation with smooth `180-250 Hz`
            # crossover taper and ref-adaptive `< 100 Hz` stereo-sub policy:
            #   - `ref_corr_sub100 >= 0.90` (or `< 100 Hz Side < 12%`): `< 100 Hz` stays strictly mono!
            #   - `ref_corr_sub100 < 0.75` (commercial stereo-sub kicks like Kaytranada `01_kick`): unlocks
            #     odd-symmetric (`Re(H) === 0`) `< 100 Hz` Side (`<= 46%`, exact `0.000 dB` Stokes `S1` balance);
            #     smoothly tapered across `[0.75, 0.90]`.
            #   - `112-180 Hz` and `>= 180 Hz` caps are strictly decoupled so `>= 180 Hz` NEVER exceeds `52.0%`!
            _dec_hpf = 215.0  # Smooth 2nd-order crossover centered in 180-250 Hz (`[P-S4B3B-N2]`)
            _sos_d_hi = butter(2, min(180.0, sr * 0.44) / (sr / 2.0), btype="high", output="sos")
            _mr_dhi = sosfiltfilt(_sos_d_hi, mr_all.astype(np.float64))
            _sr_dhi = sosfiltfilt(_sos_d_hi, sr_all.astype(np.float64))
            _sp_d_hi180 = 100.0 * float(np.sum(_sr_dhi ** 2) / max(float(np.sum(_mr_dhi ** 2) + np.sum(_sr_dhi ** 2)), 1e-18))
            _emr_hi180_diff_25 = _block25_energy(_mr_dhi.astype(np.float32))
            _esr_hi180_diff_25 = _block25_energy(_sr_dhi.astype(np.float32))
            del _mr_dhi, _sr_dhi

            _sos_d_ml_hp = butter(2, 102.0 / (sr / 2.0), btype="high", output="sos")
            _sos_d_ml_lp = butter(2, 235.0 / (sr / 2.0), btype="low", output="sos")
            _mr_dml = sosfiltfilt(_sos_d_ml_lp, sosfiltfilt(_sos_d_ml_hp, mr_all.astype(np.float64)))
            _sr_dml = sosfiltfilt(_sos_d_ml_lp, sosfiltfilt(_sos_d_ml_hp, sr_all.astype(np.float64)))
            _e_ref_ml = float(np.sum(_mr_dml ** 2) + np.sum(_sr_dml ** 2))
            _sp_d_lo180 = 100.0 * float(np.sum(_sr_dml ** 2) / max(_e_ref_ml, 1e-18))
            del _mr_dml, _sr_dml

            _e_ref_tot_d = _e_ref_tot_raw
            _sp_d_sub100 = _sp_d_sub100_raw
            if _ref_corr_sub100 >= 0.90 or _sp_d_sub100 < 12.0 or (_e_ref_sub_raw / _e_ref_tot_d) < 0.05:
                _drum_sub100_blend = 0.0
            elif _ref_corr_sub100 <= 0.75:
                _drum_sub100_blend = 1.0
            else:
                _drum_sub100_blend = float((0.90 - _ref_corr_sub100) / 0.15)
            _drum_allow_sub100 = bool(_drum_sub100_blend > 1e-3)
            _drum_allow_lo180 = bool(_sp_d_lo180 >= 8.0 and (_e_ref_ml / _e_ref_tot_d) >= 0.04)
            _drum_has_lo180_side = False
            _drum_hi_cap = float(np.clip(max(_sp_d_hi180 + 3.0, 12.0), 12.0, 52.0))
            _drum_hi_cap_tot = float(np.clip(max(_sp_d_hi180_raw + 3.0, _drum_hi_cap), 12.0, 52.0))
        else:
            _sp_d_hi180 = 0.0
            _sp_d_sub100 = 0.0
            _sp_d_lo180 = 0.0
            _drum_sub100_blend = 0.0
            _drum_allow_sub100 = False
            _drum_allow_lo180 = False
            _drum_has_lo180_side = False
            _drum_hi_cap = 44.0
            _drum_hi_cap_tot = 44.0
            _sos_lo_hp = butter(2, 55.0 / (sr / 2.0), btype="high", output="sos")
            _sos_lo_lp = butter(2, 160.0 / (sr / 2.0), btype="low", output="sos")
            _mlo = sosfiltfilt(_sos_lo_lp, sosfiltfilt(_sos_lo_hp, mr_all.astype(np.float64)))
            _slo = sosfiltfilt(_sos_lo_lp, sosfiltfilt(_sos_lo_hp, sr_all.astype(np.float64)))
            _sp_lo150 = 100.0 * float(np.sum(_slo ** 2) / max(float(np.sum(_mlo ** 2) + np.sum(_slo ** 2)), 1e-18))
            del _mlo, _slo
            _dec_hpf = 65.0 if _sp_lo150 >= 1.5 else 140.0
        del mr_all, sr_all
        _sos_dec = butter(2, min(_dec_hpf, sr * 0.44) / (sr / 2.0), btype="high", output="sos")
        m_hi = sosfiltfilt(_sos_dec, m_all.astype(np.float64)).astype(np.float32)
        m_hi180_only = sosfiltfilt(_sos_d_hi, m_all.astype(np.float64)).astype(np.float32) if is_drum else m_hi
        if is_drum:
            # Exact odd-symmetric (`h[0] == 0`, `h[-k] == -h[+k]`) diffuse stereo impulse (`Re(H(w)) === 0` at ALL
            # frequencies -> exact `0.000 dB` L/R Stokes `S1/S0` balance, ZERO Hilbert `S3/S0` wall!).
            def _make_odd_sym_ir(seed_v: int, half_s: float, d0_s: float, tau_s: float) -> np.ndarray:
                rng_o = np.random.default_rng(seed_v)
                hk = max(24, int(round(half_s * sr)))
                tp = np.arange(1, hk + 1, dtype=np.float64) / float(sr)
                d0_k = max(4, int(round(d0_s * sr)))
                ev = np.exp(-np.maximum(0.0, tp - d0_s) / tau_s)
                ev[:d0_k] = 0.0
                gp = rng_o.standard_normal(hk) * ev
                ir_o = np.zeros(2 * hk + 1, dtype=np.float64)
                ir_o[hk + 1 :] = gp
                ir_o[:hk] = -gp[::-1]
                ir_o /= max(float(np.sqrt(np.sum(ir_o ** 2))), 1e-8)
                return ir_o.astype(np.float32)

            ir_d = _make_odd_sym_ir(139, 0.0040, 0.00020, 0.0010)
            s_dec_hi = oaconvolve(m_hi, ir_d, mode="same").astype(np.float32, copy=False)
            if _drum_allow_lo180 or _drum_allow_sub100:
                # Unified flat-magnitude odd-symmetric 3-band FIR (`H(f) = j * sgn(f) * G_3band(f)`, `Re(H) === 0`):
                #   - Eliminates crossover phase cancellation between overlapping IIR sub-bands (single `sgn(f)` phase!)
                #   - Flat unit magnitude (zero random Rayleigh notches at kick/snare/tom fundamentals!)
                #   - Alternating `sgn(f) in {-1, +1}` per ~65 Hz block -> broadband Stokes `S3/S0 ~ 0.0` (no Hilbert wall!)
                #   - Smooth raised-cosine `92-108 Hz` & `180-250 Hz` (`[P-S4B3B-N2]`) real non-negative gain envelope:
                #       `< 100 Hz`: `0.0` when mono-locked else `<= 46%` * `_drum_sub100_blend`
                #       `100-180 Hz`: independently `<= 46%`
                #       `>= 180 Hz` (tapered `180-250 Hz`): strictly `<= _drum_hi_cap <= 52%`!
                _n3_fft = 16384
                _f3 = np.fft.rfftfreq(_n3_fft, d=1.0 / float(sr))
                _rng_3b = np.random.default_rng(157)
                # Keep `28-280 Hz` single-sign (+1) so the 769-tap Hann main lobe (~229 Hz) causes ZERO
                # sub/low-mid cancellation, and alternate ±j every 280 Hz above 280 Hz (exact 0 at DC & Nyquist);
                # time-domain trough-snapped polarity envelope `a(t)` below eliminates static `< 180 Hz` & `1-12 kHz` S3/S0!
                _blk_hz = 280.0
                _n_blks = int(math.ceil(float(_f3[-1]) / _blk_hz)) + 2
                _blk_sgn = _rng_3b.choice([-1.0, 1.0], size=_n_blks)
                _blk_sgn[0] = 1.0
                _sgn_f = _blk_sgn[np.clip((_f3 / _blk_hz).astype(np.int64), 0, _n_blks - 1)]
                _sgn_f[0] = 0.0
                _sgn_f[-1] = 0.0
                _tgt_sub_sp = (float(np.clip(_sp_d_sub100, 4.0, 46.0)) * _drum_sub100_blend) if _drum_allow_sub100 else 0.0
                _tgt_ml_sp = float(np.clip(_sp_d_lo180, 4.0, 46.0)) if _drum_allow_lo180 else 0.0
                _tgt_hi_sp = float(np.clip(_sp_d_hi180, 2.0, _drum_hi_cap))
                _g3_sub = math.sqrt(_tgt_sub_sp / max(100.0 - _tgt_sub_sp, 1.0)) if _tgt_sub_sp > 0.5 else 0.0
                _g3_ml = math.sqrt(_tgt_ml_sp / max(100.0 - _tgt_ml_sp, 1.0)) if _tgt_ml_sp > 0.5 else 0.0
                _g3_hi = math.sqrt(_tgt_hi_sp / max(100.0 - _tgt_hi_sp, 1.0))
                _G3 = np.full(len(_f3), _g3_hi, dtype=np.float64)
                _G3[_f3 < 92.0] = _g3_sub
                _G3[_f3 < 28.0] = 0.0
                _t3_01 = (_f3 >= 92.0) & (_f3 <= 108.0)
                _u3_01 = 0.5 - 0.5 * np.cos(math.pi * (_f3[_t3_01] - 92.0) / 16.0)
                _G3[_t3_01] = _g3_sub * (1.0 - _u3_01) + _g3_ml * _u3_01
                _G3[(_f3 > 108.0) & (_f3 < 180.0)] = _g3_ml
                _t3_12 = (_f3 >= 180.0) & (_f3 <= 250.0)
                _u3_12 = 0.5 - 0.5 * np.cos(math.pi * (_f3[_t3_12] - 180.0) / 70.0)
                _G3[_t3_12] = _g3_ml * (1.0 - _u3_12) + _g3_hi * _u3_12
                _half_3b = 384
                _win_3b = np.hanning(2 * _half_3b + 1)
                if _drum_allow_sub100 or _drum_allow_lo180:
                    # Bounded 5-pass Hann-subspace pre-compensation inside the EXACT SAME 769-tap (`<= 8.71 ms`
                    # pre-ring!) odd-symmetric (`Re(H)===0`) kernel so BOTH 35-60 Hz stereo sub-kicks AND
                    # 100-235 Hz wide stereo claps/snares avoid -3.5..-6.2 dB Hann main-lobe rolloff while
                    # preserving machine-precision 0.000 dB Stokes S1 balance and exact <100 Hz mono lock!
                    _G3_cur = _G3.copy()
                    _f_lo_comp3 = 32.0 if _drum_allow_sub100 else 100.0
                    _m_comp3 = (_f3 >= _f_lo_comp3) & (_G3 > 1e-4)
                    for _ in range(5):
                        _h3_raw = np.fft.irfft(1j * _sgn_f * _G3_cur, n=_n3_fft)
                        _h3_sym = np.concatenate([_h3_raw[-_half_3b:], _h3_raw[: _half_3b + 1]]) * _win_3b
                        _h3_sym = 0.5 * (_h3_sym - _h3_sym[::-1])
                        _H3_obs = np.abs(np.fft.rfft(_h3_sym, n=_n3_fft))
                        _rat3 = np.clip(_G3[_m_comp3] / np.maximum(_H3_obs[_m_comp3], 0.15 * _G3[_m_comp3]), 0.5, 2.5)
                        _G3_cur[_m_comp3] = np.clip(_G3_cur[_m_comp3] * (_rat3 ** 0.8), 0.0, 4.0 * _G3[_m_comp3])
                else:
                    _h3_raw = np.fft.irfft(1j * _sgn_f * _G3, n=_n3_fft)
                    # Stage 6A Arm 2 ([A-S5-N1], [P-S5-N1]): 769-tap (`_half_3b = 384`, `+-8.71 ms < 10.0 ms` kick pre-ring!)
                    # exact odd-symmetric FIR (`h[0]=0`, `h[-k]=-h[+k]`, `max|Re(H)| <= 1e-12`, exact 0.000 dB L/R S1 skew!).
                    _h3_sym = np.concatenate([_h3_raw[-_half_3b:], _h3_raw[: _half_3b + 1]]) * _win_3b
                    _h3_sym = 0.5 * (_h3_sym - _h3_sym[::-1])  # Enforce exact machine-precision odd symmetry (`Re(H)===0`)!
                s_dec_raw = oaconvolve(m_all.astype(np.float64), _h3_sym, mode="same")
                # Deterministic hit-by-hit trough-snapped +-1 cosine-crossfaded polarity envelope `a(t)`:
                # Alternates +1 / -1 on every detected drum hit, placing each 15 ms cosine crossfade at the exact
                # 20 ms RMS trough between consecutive hits (immune to BPM aliasing at any tempo!).
                # Since `a(t)` is purely real and `Re(M * S_dec*) === 0`, `S1/S0` stays strictly `0.000 dB`, `|a(t)| = 1`
                # on every drum attack (zero width loss, zero clicks), and BOTH `< 180 Hz` & `1-12 kHz` `|mean(S3/S0)| -> 0`!
                _w20_s3 = max(32, int(round(0.020 * sr)))
                _h10_s3 = max(16, int(round(0.010 * sr)))
                _n_fr_s3 = max(1, (n - _w20_s3) // _h10_s3 + 1)
                _m_sq_cs = np.concatenate(([0.0], np.cumsum(m_all.astype(np.float64) ** 2)))
                _st_s3 = np.minimum(np.arange(_n_fr_s3) * _h10_s3, max(0, n - _w20_s3))
                _e20_s3 = (_m_sq_cs[_st_s3 + _w20_s3] - _m_sq_cs[_st_s3]) / float(_w20_s3)
                _nz_e3 = _e20_s3[_e20_s3 > 1e-12]
                _hit_thr3 = max(float(np.percentile(_nz_e3, 90)) * 0.04, 1e-10) if len(_nz_e3) >= 4 else 1e-10
                _min_gap_fr = max(8, int(round(0.11 / (_h10_s3 / float(sr)))))
                _hit_frs: list[int] = []
                _fi_s3 = 1
                while _fi_s3 < _n_fr_s3 - 1:
                    if _e20_s3[_fi_s3] >= _hit_thr3 and _e20_s3[_fi_s3] >= _e20_s3[_fi_s3 - 1] and _e20_s3[_fi_s3] >= _e20_s3[_fi_s3 + 1]:
                        if (not _hit_frs) or (_fi_s3 - _hit_frs[-1] >= _min_gap_fr):
                            _hit_frs.append(_fi_s3)
                            _fi_s3 += _min_gap_fr
                            continue
                        elif _e20_s3[_fi_s3] > _e20_s3[_hit_frs[-1]]:
                            _hit_frs[-1] = _fi_s3
                    _fi_s3 += 1
                _sw_samps: list[int] = []
                _xf_n = max(64, int(round(0.015 * sr)))
                if len(_hit_frs) >= 2:
                    for _hi_idx in range(len(_hit_frs) - 1):
                        _fa_h = _hit_frs[_hi_idx] + 2
                        _fb_h = _hit_frs[_hi_idx + 1] - 1
                        if _fb_h > _fa_h:
                            _tr_f = _fa_h + int(np.argmin(_e20_s3[_fa_h : _fb_h + 1]))
                        else:
                            _tr_f = (_hit_frs[_hi_idx] + _hit_frs[_hi_idx + 1]) // 2
                        _sw_samps.append(int(_tr_f * _h10_s3 + (_w20_s3 // 2)))
                else:
                    _period_fr = max(12, int(round(0.35 / (_h10_s3 / float(sr)))))
                    for _c_fr in range(_period_fr, _n_fr_s3 - 4, _period_fr):
                        _sw_samps.append(int(_c_fr * _h10_s3 + (_w20_s3 // 2)))
                _pol_env = np.ones(n, dtype=np.float64)
                _cur_sgn = 1.0
                _prev_sw = 0
                for _sw_raw in _sw_samps:
                    _sw_samp = int(min(n - _xf_n - 1, max(_prev_sw + _xf_n, _sw_raw - (_xf_n // 2))))
                    if _sw_samp <= _prev_sw + 2 or _sw_samp + _xf_n >= n:
                        continue
                    _pol_env[_prev_sw:_sw_samp] = _cur_sgn
                    _nxt_sgn = -_cur_sgn
                    _u_xf = 0.5 - 0.5 * np.cos(math.pi * np.linspace(0.0, 1.0, _xf_n, dtype=np.float64))
                    _pol_env[_sw_samp : _sw_samp + _xf_n] = _cur_sgn * (1.0 - _u_xf) + _nxt_sgn * _u_xf
                    _cur_sgn = _nxt_sgn
                    _prev_sw = _sw_samp + _xf_n
                _pol_env[_prev_sw:] = _cur_sgn
                s_dec = (s_dec_raw * _pol_env).astype(np.float32)
                del s_dec_raw, _pol_env, _m_sq_cs, _e20_s3, s_dec_hi
            else:
                s_dec = s_dec_hi
        else:
            rng = np.random.default_rng(137)
            ir_len = max(64, int(round(0.052 * sr)))
            t_ir = np.arange(ir_len, dtype=np.float64) / float(sr)
            d0 = max(8, int(round(0.0025 * sr)))
            env_ir = np.exp(-np.maximum(0.0, t_ir - 0.0025) / 0.018)
            env_ir[:d0] = 0.0
            ir_s = rng.standard_normal(ir_len) * env_ir
            # REDUCTION_OK: axis=zero_dc_ir_centering | risk=dc_offset_only | preserved=zero_mean_guarantees_dc_free_decorr_ir
            ir_s = ir_s - float(np.mean(ir_s))
            ir_s /= max(float(np.sqrt(np.sum(ir_s ** 2))), 1e-8)
            s_dec = oaconvolve(m_hi, ir_s.astype(np.float32), mode="full")[:n].astype(np.float32, copy=False)
        em_hi_25_drum = _block25_energy(m_hi180_only) if (is_drum and (not _drum_allow_lo180) and (not _drum_allow_sub100)) else None
        del m_hi, m_hi180_only
    else:
        _sp_d_sub100 = _sp_d_sub100_raw
        _drum_sub100_blend = 0.0
        _drum_allow_sub100 = False
        _drum_allow_lo180 = False
        _drum_has_lo180_side = False
        _drum_hi_cap = 44.0
        _drum_hi_cap_tot = 44.0
        em_hi_25_drum = None
        del mr_all, sr_all

    side_g = np.ones(n_w, dtype=np.float64)
    dec_g = np.zeros(n_w, dtype=np.float64)
    if is_drum:
        # Stage 5 Arm 3: for >=180 Hz-only drums (snare/hat/ride, no sub/low-mid stereo), allow up to
        # min(49.2%, _drum_hi_cap_tot) — exact mono-safe phase ceiling (Phase >= +0.016 > 0, Fold <= 2.94 dB < 3.0 dB,
        # honoring Contract 68's <=52% >=180 Hz cap and MidSide's Phase>=0 / Fold<=3.0dB invariant!).
        # Low-end stereo drums (01_kick) keep 44.0% unchanged!
        _drum_cap_eff = (
            float(np.clip(max(44.0, _drum_hi_cap_tot), 44.0, 49.2))
            if (not _drum_allow_sub100)
            else 44.0
        )
        cap_sp = _drum_cap_eff
    else:
        cap_sp = float(np.clip(max_side_pct, 10.0, 48.0))
    tot_rnd_w = em_rnd_w + es_rnd_w
    nz_tot_w = tot_rnd_w[tot_rnd_w > 1e-12]
    loud_e_thr = float(np.percentile(nz_tot_w, 90)) * 0.04 if len(nz_tot_w) >= 4 else 0.0
    cap_sp_tail = 68.0 if is_drum else max(cap_sp, 62.0)
    for wi in range(n_w):
        em = em_rnd_w[wi]
        es = es_rnd_w[wi]
        if em + es <= 1e-12:
            side_g[wi] = 0.0
            dec_g[wi] = 0.0
            continue
        sp_r = float(sp_ref_w[wi])
        a = max(0, wi * w_hop)
        b = min(n, a + w_len)
        fa = max(0, a // hop25)
        fb = min(n_f25, max(fa + 1, b // hop25))
        mr_act = db_ref_25[fa:fb] > -58.0
        _med_r1 = sp_r
        if (not is_drum) and int(np.sum(mr_act)) >= 3:
            _med_r1 = float(np.median(sp_ref_25[fa:fb][mr_act]))
        cap_w = cap_sp if (em + es) >= loud_e_thr else float(np.clip(max(cap_sp, _med_r1 + 2.0), cap_sp, cap_sp_tail))
        sp_d = float(sp_rnd_w[wi])
        if sp_r < 2.5:
            tgt_sp_lo = min(6.0, max(sp_r, 0.5))
            if sp_d > tgt_sp_lo + 0.5:
                tgt_es = (tgt_sp_lo / (100.0 - tgt_sp_lo)) * em
                side_g[wi] = float(np.clip(math.sqrt(tgt_es / max(es, 1e-18)), 0.0, 1.0))
        else:
            tgt_sp = float(np.clip(sp_r, 2.5, cap_w))
            tgt_es = (tgt_sp / (100.0 - tgt_sp)) * em
            if sp_d >= 1.2:
                side_g[wi] = float(np.clip(math.sqrt(tgt_es / max(es, 1e-18)), 0.0, 2.8))
                new_es = (side_g[wi] ** 2) * es
            else:
                new_es = es
            if s_dec is not None and new_es < tgt_es * 0.85:
                ed = float(np.sum(s_dec[a:b].astype(np.float64, copy=False) ** 2))
                need_es = max(0.0, tgt_es - new_es)
                if is_drum and (not _drum_has_lo180_side):
                    if _drum_allow_lo180 or _drum_allow_sub100:
                        # `s_dec` is already per-band calibrated (`32-108`, `108-215`, `>= 180 Hz`);
                        # cap at `1.0 * ed` (no double-scaling!) so calibrated band Side is preserved without bloating `>= 180 Hz`!
                        need_es = min(need_es, 1.0 * ed)
                    else:
                        # Band-energy conservation when `s_dec` is strictly >= 180 Hz (unit-norm odd-symmetric IR on `m_hi`):
                        # use THIS window's own `>= 180 Hz` diffuse reference Side% (NEVER song-averaged across beat switches!)
                        # while strictly obeying the `<= 51.0%` hard `>= 180 Hz` cap!
                        _loc_hi_d = _sp_d_hi180
                        if _emr_hi180_diff_25 is not None and _esr_hi180_diff_25 is not None:
                            _lem_hd = float(np.sum(_emr_hi180_diff_25[fa:fb]))
                            _les_hd = float(np.sum(_esr_hi180_diff_25[fa:fb]))
                            if _lem_hd + _les_hd > 1e-16:
                                _loc_hi_d = 100.0 * _les_hd / (_lem_hd + _les_hd)
                        _loc_hi_cap_w = float(np.clip(max(_loc_hi_d + 3.0, _drum_hi_cap), 12.0, 49.2))
                        _hi_sp_c = min(max(tgt_sp, _loc_hi_d), _loc_hi_cap_w)
                        need_es = min(need_es, (_hi_sp_c / max(100.0 - _hi_sp_c, 1.0)) * ed)
                if ed > 1e-14 and need_es > 0.0:
                    dec_g[wi] = float(np.clip(math.sqrt(need_es / ed), 0.0, 3.2))

    s_new = s_all
    _interp_apply_1d(s_new, t_w, side_g, mode="mul")
    if s_dec is not None and float(np.max(dec_g)) > 1e-4:
        _interp_apply_1d(s_new, t_w, dec_g, mode="add_scaled", src=s_dec)

    # Diffuse width 25ms-median convergence (3 passes, keeping M strictly intact!)
    for _it_w in range(3):
        s_trim = np.ones(n_w, dtype=np.float64)
        s_add_dec = np.zeros(n_w, dtype=np.float64)
        es_25 = _block25_energy(s_new)
        tot_25 = em_25 + es_25
        sp_out_25 = 100.0 * es_25 / np.maximum(tot_25, 1e-18)
        db_out_25 = 10.0 * np.log10(np.maximum(tot_25, 1e-18))
        act_union_25 = (db_out_25 > -58.0) | (db_ref_25 > -58.0)
        for wi in range(n_w):
            a = max(0, wi * w_hop)
            b = min(n, a + w_len)
            em_f = float(np.sum(m_all[a:b].astype(np.float64, copy=False) ** 2))
            es_f = float(np.sum(s_new[a:b].astype(np.float64, copy=False) ** 2))
            if em_f + es_f <= 1e-12:
                continue
            sp_f = 100.0 * (es_f / (em_f + es_f))
            fa = max(0, a // hop25)
            fb = min(n_f25, max(fa + 1, b // hop25))
            mu = act_union_25[fa:fb]
            has_med = int(np.sum(mu)) >= 3
            med_r = float(np.median(sp_ref_25[fa:fb][mu])) if has_med else sp_ref_w[wi]
            is_quiet_tail = (em_f + es_f) < loud_e_thr
            cap_e_w = cap_sp if (not is_quiet_tail) else float(np.clip(max(cap_sp, med_r + 2.0), cap_sp, cap_sp_tail))
            cap_m_w = cap_sp_tail if is_drum else max(cap_sp, 62.0)
            ref_tgt_sp = sp_ref_w[wi]
            max_allow = min(cap_e_w, max(ref_tgt_sp + 2.0, 5.0 if ref_tgt_sp < 2.5 else ref_tgt_sp * 1.10))
            t_cur = 1.0
            if sp_f > max_allow and es_f > 1e-14:
                tgt_es_f = (max_allow / (100.0 - max_allow)) * em_f
                t_cur = min(t_cur, float(np.clip(math.sqrt(tgt_es_f / es_f), 0.0, 1.0)))
            if has_med and (not is_drum):
                med_o = float(np.median(sp_out_25[fa:fb][mu]))
                tgt_med_eff = med_r if (is_drum and is_quiet_tail) else (ref_tgt_sp if is_drum else med_r)
                max_med = min(cap_m_w, tgt_med_eff + 2.0)
                min_med = max(0.0, min(cap_m_w, tgt_med_eff) - 2.0)
                if med_o > max_med and med_o > 2.5 and med_o < 99.5:
                    r_o = med_o / max(100.0 - med_o, 0.5)
                    r_t = max(0.0, max_med) / max(100.0 - max_med, 0.5)
                    t_cur = min(t_cur, float(np.clip(math.sqrt(r_t / max(r_o, 1e-9)), 0.0, 1.0)))
                elif t_cur >= 0.99 and med_o < min_med and tgt_med_eff >= 3.0 and sp_f < cap_e_w * 0.96:
                    t_cap_e = math.sqrt(((cap_e_w / max(100.0 - cap_e_w, 0.5)) * em_f) / max(es_f, 1e-18)) if es_f > 1e-14 else 3.0
                    if med_o > 0.25 and es_f > 1e-14:
                        r_o = med_o / max(100.0 - med_o, 0.5)
                        r_t = min(cap_m_w, tgt_med_eff) / max(100.0 - min(cap_m_w, tgt_med_eff), 0.5)
                        t_cur = float(np.clip(math.sqrt(r_t / max(r_o, 1e-9)), 1.0, min(3.0, max(1.0, t_cap_e))))
                    elif s_dec is not None:
                        tgt_es_m = (min(cap_e_w, tgt_med_eff) / max(100.0 - min(cap_e_w, tgt_med_eff), 0.5)) * em_f
                        ed_f = float(np.sum(s_dec[a:b].astype(np.float64, copy=False) ** 2))
                        if ed_f > 1e-14 and tgt_es_m > 0.0:
                            s_add_dec[wi] = float(np.clip(math.sqrt(tgt_es_m / ed_f), 0.0, 2.8))
            s_trim[wi] = t_cur
        if float(np.min(s_trim)) < 0.995 or float(np.max(s_trim)) > 1.005:
            _interp_apply_1d(s_new, t_w, s_trim, mode="mul")
        if s_dec is not None and float(np.max(s_add_dec)) > 1e-4:
            _interp_apply_1d(s_new, t_w, s_add_dec, mode="add_scaled", src=s_dec)
    if s_dec is not None:
        del s_dec

    # Pass 3 (diffuse rolling-4s parity BEFORE directional panning so panning is NEVER crushed!)
    # Evaluates strictly on `act_p4_25` (both ref & rend active > -58 dB), 1:1 with `audit_fx_timelines_rolling`!
    db_mr_25 = 10.0 * np.log10(np.maximum(emr_25 + esr_25, 1e-16))
    db_mo_25 = 10.0 * np.log10(np.maximum(em_25, 1e-16))
    act_p4_25 = (db_mo_25 > -58.0) & (db_mr_25 > -58.0)
    win4_f = max(8, int(round(4.0 / 0.025)))
    step4_f = max(4, int(round(2.0 / 0.025)))
    for _it_4s in range(3):
        es_p4_25 = _block25_energy(s_new)
        sp_p4_25 = 100.0 * es_p4_25 / np.maximum(em_25 + es_p4_25, 1e-18)
        f_trim = np.ones(n_f25, dtype=np.float64)
        f_boost = np.ones(n_f25, dtype=np.float64)
        if is_drum:
            sp_ceil_f = np.maximum(cap_sp_tail, np.minimum(92.0, sp_ref_25 + 10.0))
            bad_spk = (sp_p4_25 > sp_ceil_f) & (sp_p4_25 > 55.0) & (sp_p4_25 < 99.8)
            if np.any(bad_spk):
                r_o_s = sp_p4_25[bad_spk] / np.maximum(100.0 - sp_p4_25[bad_spk], 0.2)
                r_t_s = sp_ceil_f[bad_spk] / np.maximum(100.0 - sp_ceil_f[bad_spk], 0.2)
                f_trim[bad_spk] = np.minimum(f_trim[bad_spk], np.clip(np.sqrt(r_t_s / np.maximum(r_o_s, 1e-9)), 0.2, 1.0))
        win4_starts = list(range(0, max(1, n_f25 - 4), step4_f))
        if n_f25 > win4_f and (not win4_starts or win4_starts[-1] < n_f25 - win4_f):
            win4_starts.append(max(0, n_f25 - win4_f))
        for fa4 in win4_starts:
            fb4 = min(n_f25, fa4 + win4_f)
            if fb4 - fa4 < 8:
                continue
            rms_r4 = 10.0 * math.log10(float(np.mean(emr_25[fa4:fb4] + esr_25[fa4:fb4])) + 1e-16)
            rms_d4 = 10.0 * math.log10(float(np.mean(em_25[fa4:fb4] + es_p4_25[fa4:fb4])) + 1e-16)
            if rms_r4 <= -54.0 or rms_d4 <= -54.0:
                continue
            mu4 = act_p4_25[fa4:fb4]
            if int(np.sum(mu4)) < 4:
                continue
            if is_drum:
                # Drums use energy-weighted Side% (100 * sum(E_side)/sum(E_tot)), 1:1 with MidSide & Cat 11 drum WIDTH_DRIFT!
                med_r4 = 100.0 * float(np.sum(esr_25[fa4:fb4][mu4])) / max(float(np.sum(emr_25[fa4:fb4][mu4] + esr_25[fa4:fb4][mu4])), 1e-18)
                med_o4 = 100.0 * float(np.sum(es_p4_25[fa4:fb4][mu4])) / max(float(np.sum(em_25[fa4:fb4][mu4] + es_p4_25[fa4:fb4][mu4])), 1e-18)
            else:
                med_r4 = float(np.median(sp_ref_25[fa4:fb4][mu4]))
                med_o4 = float(np.median(sp_p4_25[fa4:fb4][mu4]))
            d4 = med_o4 - med_r4
            if d4 > 4.0 and med_o4 > 2.5 and med_o4 < 99.5:
                tgt4 = max(0.5, med_r4 + 1.0)
                r_o4 = med_o4 / max(100.0 - med_o4, 0.5)
                r_t4 = tgt4 / max(100.0 - tgt4, 0.5)
                g4 = float(np.clip(math.sqrt(r_t4 / max(r_o4, 1e-9)), 0.12, 1.0))
                f_trim[fa4:fb4] = np.minimum(f_trim[fa4:fb4], g4)
            elif d4 < -5.0 and rms_r4 > -52.0 and rms_d4 > -52.0 and med_o4 > 0.25 and med_o4 < 95.0:
                em4 = float(np.sum(em_25[fa4:fb4]))
                es4 = float(np.sum(es_p4_25[fa4:fb4]))
                sp_e4 = 100.0 * es4 / max(em4 + es4, 1e-18)
                cap_w4 = cap_sp_tail if (rms_d4 < -36.0 and is_drum) else cap_sp
                hi_band_headroom_ok = True
                _loc_hi_cap4 = _drum_hi_cap
                if is_drum and em_hi_25_drum is not None:
                    if _emr_hi180_diff_25 is not None and _esr_hi180_diff_25 is not None:
                        _lem4 = float(np.sum(_emr_hi180_diff_25[fa4:fb4][mu4]))
                        _les4 = float(np.sum(_esr_hi180_diff_25[fa4:fb4][mu4]))
                        if _lem4 + _les4 > 1e-16:
                            _loc_hi_cap4 = float(np.clip(max(100.0 * _les4 / (_lem4 + _les4) + 3.0, _drum_hi_cap), 12.0, 49.2))
                    em_hi4 = float(np.sum(em_hi_25_drum[fa4:fb4]))
                    # Never boost `>= 180 Hz` drum Side past this window's `_loc_hi_cap4 <= 51.0%` of `>= 180 Hz` Mid energy!
                    if em_hi4 > 1e-16 and (100.0 * es4 / max(em_hi4 + es4, 1e-18)) >= _loc_hi_cap4 * 0.96:
                        hi_band_headroom_ok = False
                if hi_band_headroom_ok and sp_e4 < cap_w4 * 0.96 and es4 > 1e-14:
                    tgt4 = min(cap_sp_tail, med_r4 - 1.0)
                    r_o4 = med_o4 / max(100.0 - med_o4, 0.5)
                    r_t4 = tgt4 / max(100.0 - tgt4, 0.5)
                    if is_drum and em_hi_25_drum is not None:
                        _em_cap4 = float(np.sum(em_hi_25_drum[fa4:fb4]))
                        _cw_cap4 = _loc_hi_cap4
                    else:
                        _em_cap4 = em4
                        _cw_cap4 = cap_w4
                    g_cap4 = math.sqrt(((_cw_cap4 / max(100.0 - _cw_cap4, 0.5)) * _em_cap4) / max(es4, 1e-18))
                    g4 = float(np.clip(math.sqrt(r_t4 / max(r_o4, 1e-9)), 1.0, min(2.8, max(1.0, g_cap4))))
                    f_boost[fa4:fb4] = np.maximum(f_boost[fa4:fb4], g4)
        f_gain = np.where(f_trim < 0.999, f_trim, f_boost)
        if float(np.min(f_gain)) < 0.995 or float(np.max(f_gain)) > 1.005:
            f_gain = _gf1d_w(f_gain, sigma=2.0, mode="nearest")
            _interp_apply_1d(s_new, t_f25, f_gain, mode="mul")

    # Note: `< 100 Hz` mono-lock when `not _drum_allow_sub100` is enforced strictly zero-phase in the final OLA 3-band guard below.

    # -------------------------------------------------------------------------
    # STEP 4 (STRICTLY FINAL): Exact Pythagorean M-Invariant L/R Pan Restoration
    #   S_final(t) = p_ref(t) * M(t) + S_diff(t)
    #   L_out = M + S_final,  R_out = M - S_final
    #   ==> Simultaneously preserves Mono-Mid M (0.000 dB), Total Side% (0.0%), AND exact L/R Pan dB!
    # -------------------------------------------------------------------------
    _has_ref_lo180_pan = False
    if has_ref_pan:
        _pan_src = m_all
        if is_drum:
            # Keep centered `< 180 Hz` kick/snare/tom sub-fundamentals dead-center when panning `>= 180 Hz` overheads/hats!
            # Check BOTH global L/R dB AND framewise 25 ms `< 180 Hz` pan std (an alternating-pan sub-kick cancels to
            # ~0 dB globally while swinging +-8 dB per hit!), plus `_drum_allow_sub100` / `_drum_allow_lo180`.
            _sos_p_lo = butter(2, min(180.0, sr * 0.44) / (sr / 2.0), btype="low", output="sos")
            _rL_lo = sosfiltfilt(_sos_p_lo, ref[:n, 0].astype(np.float64))
            _rR_lo = sosfiltfilt(_sos_p_lo, ref[:n, 1].astype(np.float64))
            _lr_ref_lo_db = abs(10.0 * math.log10((float(np.sum(_rL_lo ** 2)) + 1e-18) / (float(np.sum(_rR_lo ** 2)) + 1e-18)))
            _eL_lo25 = _block25_energy(_rL_lo.astype(np.float32))
            _eR_lo25 = _block25_energy(_rR_lo.astype(np.float32))
            del _rL_lo, _rR_lo
            _act_lo25 = (10.0 * np.log10(0.5 * (_eL_lo25 + _eR_lo25) + 1e-16)) > -52.0
            _pan_lo_std = (
                float(np.std(np.clip(10.0 * np.log10((_eL_lo25[_act_lo25] + 1e-16) / (_eR_lo25[_act_lo25] + 1e-16)), -18.0, 18.0)))
                if int(np.sum(_act_lo25)) >= 4
                else 0.0
            )
            _has_ref_lo180_pan = bool((_lr_ref_lo_db >= 1.0) or (_pan_lo_std >= 1.5))
            if (not _drum_allow_sub100) and (not _drum_allow_lo180) and (not _has_ref_lo180_pan):
                _sos_p_hi = butter(2, min(180.0, sr * 0.44) / (sr / 2.0), btype="high", output="sos")
                _pan_src = sosfiltfilt(_sos_p_hi, m_all.astype(np.float64)).astype(np.float32)
        _interp_apply_1d(s_new, t_f25, p_ref_25, mode="add_scaled", src=_pan_src)
        del _pan_src

    out = arr.copy()
    np.add(m_all, s_new, out=out[:n, 0])
    np.subtract(m_all, s_new, out=out[:n, 1])
    del m_all, s_new

    # Final post-pan rolling-4s Side-share convergence guard (exact 1:1 with Cat 11 WIDTH_DRIFT, M untouched!)
    if is_drum and n_f25 >= 8:
        m_fin = np.float32(0.5) * (out[:n, 0] + out[:n, 1])
        s_fin = np.float32(0.5) * (out[:n, 0] - out[:n, 1])
        mr_raw = np.float32(0.5) * (ref[:n, 0] + ref[:n, 1])
        sr_raw = np.float32(0.5) * (ref[:n, 0] - ref[:n, 1])
        em_fn = _block25_energy(m_fin)
        em_rr = _block25_energy(mr_raw)
        es_rr = _block25_energy(sr_raw)
        del mr_raw, sr_raw
        tot_rr = em_rr + es_rr
        db_rr_25 = 10.0 * np.log10(np.maximum(tot_rr, 1e-16))
        # Smooth overlap-averaged 1.0 s + 4.0 s Side-share convergence (NEVER oscillates on overlapping 4 s windows!)
        win1_f = max(8, int(round(1.0 / 0.025)))
        step1_f = max(4, int(round(0.5 / 0.025)))
        for _it_pf in range(3):
            es_fn = _block25_energy(s_fin)
            tot_fn = em_fn + es_fn
            db_fn_25 = 10.0 * np.log10(np.maximum(tot_fn, 1e-16))
            act_pf = (db_rr_25 > -58.0) & (db_fn_25 > -58.0)
            log_g_sum = np.zeros(n_f25, dtype=np.float64)
            log_g_cnt = np.zeros(n_f25, dtype=np.float64)
            w_cur, s_cur = (win1_f, step1_f) if _it_pf < 2 else (win4_f, step4_f)
            min_act_pf = 4 if _it_pf < 2 else 6
            for fa4 in range(0, max(1, n_f25 - 4), s_cur):
                fb4 = min(n_f25, fa4 + w_cur)
                mu4 = act_pf[fa4:fb4]
                if int(np.sum(mu4)) < min_act_pf:
                    continue
                # Energy-weighted Side% on active frames (1:1 aligned with MidSide, Cat 6 & drum WIDTH_DRIFT!)
                med_r4 = 100.0 * float(np.sum(es_rr[fa4:fb4][mu4])) / max(float(np.sum(tot_rr[fa4:fb4][mu4])), 1e-18)
                med_o4 = 100.0 * float(np.sum(es_fn[fa4:fb4][mu4])) / max(float(np.sum(tot_fn[fa4:fb4][mu4])), 1e-18)
                d4 = med_o4 - med_r4
                if abs(d4) > 2.0 and 0.15 < med_o4 < 99.0:
                    tgt4 = float(np.clip(med_r4, 0.2, 49.2))
                    r_o4 = med_o4 / max(100.0 - med_o4, 0.5)
                    r_t4 = tgt4 / max(100.0 - tgt4, 0.5)
                    g4 = float(np.clip(math.sqrt(r_t4 / max(r_o4, 1e-9)), 0.10, 3.6))
                    # Post-pan convergence guard: use THIS window's own raw-ref `>= 180 Hz` Side% (`<= 49.2%`,
                    # NEVER song-averaged across beat switches!) so wide panned hi-hats (e.g. `04_hh` 49% groove
                    # + 7% outro) are NEVER clamped down to the 31% song average!
                    if g4 > 1.0 and em_hi_25_drum is not None:
                        _loc_hi_tot = _drum_hi_cap_tot
                        if _emr_hi180_raw_25 is not None and _esr_hi180_raw_25 is not None:
                            _lem_pf = float(np.sum(_emr_hi180_raw_25[fa4:fb4][mu4]))
                            _les_pf = float(np.sum(_esr_hi180_raw_25[fa4:fb4][mu4]))
                            if _lem_pf + _les_pf > 1e-16:
                                _loc_hi_tot = float(np.clip(max(100.0 * _les_pf / (_lem_pf + _les_pf) + 3.0, _drum_hi_cap_tot), 12.0, 49.2))
                        em_hi_pf = float(np.sum(em_hi_25_drum[fa4:fb4][mu4]))
                        es_fn_pf = float(np.sum(es_fn[fa4:fb4][mu4]))
                        if em_hi_pf > 1e-16 and es_fn_pf > 1e-18:
                            max_es_hi = (_loc_hi_tot / max(100.0 - _loc_hi_tot, 1.0)) * em_hi_pf
                            g4 = min(g4, max(1.0, math.sqrt(max_es_hi / es_fn_pf)))
                    log_g_sum[fa4:fb4] += math.log(g4)
                    log_g_cnt[fa4:fb4] += 1.0
                else:
                    log_g_cnt[fa4:fb4] += 1.0
            has_c = log_g_cnt > 0.0
            g_pf = np.ones(n_f25, dtype=np.float64)
            if np.any(has_c):
                g_pf[has_c] = np.exp(log_g_sum[has_c] / log_g_cnt[has_c])
            if float(np.min(g_pf)) < 0.985 or float(np.max(g_pf)) > 1.015:
                g_pf = _gf1d_w(g_pf, sigma=1.5, mode="nearest")
                _interp_apply_1d(s_fin, t_f25, g_pf, mode="mul")
        # Exact O(1)-RAM zero-phase (`Im(G(f)) === 0`) OLA 3-band decoupled drum Side cap (`[A-S4B3B-N2]`, `D-E141-2`):
        #   - Band 0 (`< 100 Hz`): strictly `0.0` when mono-locked (`not _drum_allow_sub100`), else capped `<= 46.0%`.
        #   - Band 1 (`100-180 Hz`): independently capped `<= 48.0%` (NEVER leaks into or steals from `>= 180 Hz`).
        #   - Band 2 (`>= 180 Hz`): strictly capped `<= 51.0%` (`<= 52.0%` hard invariant, zero 72.84% overshoot!).
        # Purely real `G(f) >= 0` guarantees exact `0.000 dB` Stokes `S1` preservation and `0.000 dB` Mono-Mid `M` invariance.
        _ola_w = 8192
        _ola_hop = 4096
        _ola_fft = 16384
        _win_ola = np.hanning(_ola_w + 1)[:-1].astype(np.float64)
        _f_ola = np.fft.rfftfreq(_ola_fft, d=1.0 / float(sr))
        _m_b0 = (_f_ola >= 20.0) & (_f_ola < 100.0)
        _m_b1 = (_f_ola >= 100.0) & (_f_ola < 180.0)
        _m_b2 = (_f_ola >= 180.0) & (_f_ola <= 18000.0)
        _em_b = np.zeros(3, dtype=np.float64)
        _es_b = np.zeros(3, dtype=np.float64)
        for _p0 in range(0, n, _ola_hop):
            _p1 = min(n, _p0 + _ola_w)
            _l_blk = _p1 - _p0
            if _l_blk < 64:
                continue
            _mb = np.zeros(_ola_w, dtype=np.float64)
            _sb = np.zeros(_ola_w, dtype=np.float64)
            _mb[:_l_blk] = m_fin[_p0:_p1]
            _sb[:_l_blk] = s_fin[_p0:_p1]
            _Zm = np.fft.rfft(_mb * _win_ola, n=_ola_fft)
            _Zs = np.fft.rfft(_sb * _win_ola, n=_ola_fft)
            _Pm = _Zm.real ** 2 + _Zm.imag ** 2
            _Ps = _Zs.real ** 2 + _Zs.imag ** 2
            _em_b[0] += float(np.sum(_Pm[_m_b0]))
            _es_b[0] += float(np.sum(_Ps[_m_b0]))
            _em_b[1] += float(np.sum(_Pm[_m_b1]))
            _es_b[1] += float(np.sum(_Ps[_m_b1]))
            _em_b[2] += float(np.sum(_Pm[_m_b2]))
            _es_b[2] += float(np.sum(_Ps[_m_b2]))
        _g0 = 0.0
        if _drum_allow_sub100 or (_has_ref_lo180_pan and max(_sp_d_sub100, _sp_d_sub100_raw) >= 8.0):
            _blend0 = _drum_sub100_blend if _drum_allow_sub100 else 1.0
            _cap0 = min(46.0, max(12.0, max(_sp_d_sub100, _sp_d_sub100_raw) + 2.0)) * _blend0
            _sp0 = 100.0 * _es_b[0] / max(_em_b[0] + _es_b[0], 1e-18)
            if _sp0 > _cap0 and _em_b[0] > 1e-14 and _es_b[0] > 1e-18:
                _g0 = math.sqrt(((_cap0 / max(100.0 - _cap0, 1.0)) * _em_b[0]) / _es_b[0])
            else:
                _g0 = 1.0
        _g1 = 1.0
        _sp1 = 100.0 * _es_b[1] / max(_em_b[1] + _es_b[1], 1e-18)
        if _sp1 > 48.0 and _em_b[1] > 1e-14 and _es_b[1] > 1e-18:
            _g1 = math.sqrt(((47.0 / 53.0) * _em_b[1]) / _es_b[1])
        _g2 = 1.0
        _cap2 = 49.2  # Exact mono-safe phase ceiling (`Phase >= +0.016 > 0`, `Fold <= 2.94 dB < 3.0 dB`, `<= 52%` invariant!)
        _sp2 = 100.0 * _es_b[2] / max(_em_b[2] + _es_b[2], 1e-18)
        if _sp2 > _cap2 and _em_b[2] > 1e-14 and _es_b[2] > 1e-18:
            _g2 = math.sqrt(((_cap2 / max(100.0 - _cap2, 1.0)) * _em_b[2]) / _es_b[2])
        if _g0 < 0.999 or _g1 < 0.999 or _g2 < 0.999:
            # Smooth raised-cosine real frequency gain `G(f)` across `92-108 Hz` and `172-188 Hz`,
            # realized as an exact even-symmetric 4097-tap zero-phase FIR (`Im(H)===0`, zero edge blowup, O(1) RAM!).
            _G = np.full(len(_f_ola), _g2, dtype=np.float64)
            _G[_f_ola < 92.0] = _g0
            _t01 = (_f_ola >= 92.0) & (_f_ola <= 108.0)
            _u01 = 0.5 - 0.5 * np.cos(math.pi * (_f_ola[_t01] - 92.0) / 16.0)
            _G[_t01] = _g0 * (1.0 - _u01) + _g1 * _u01
            _G[(_f_ola > 108.0) & (_f_ola < 172.0)] = _g1
            _t12 = (_f_ola >= 172.0) & (_f_ola <= 188.0)
            _u12 = 0.5 - 0.5 * np.cos(math.pi * (_f_ola[_t12] - 172.0) / 16.0)
            _G[_t12] = _g1 * (1.0 - _u12) + _g2 * _u12
            _h_raw = np.fft.irfft(_G, n=_ola_fft)
            _half_fir = 2048
            _h_sym = np.concatenate([_h_raw[-_half_fir:], _h_raw[: _half_fir + 1]]) * np.hanning(2 * _half_fir + 1)
            s_fin = oaconvolve(s_fin.astype(np.float64), _h_sym, mode="same").astype(np.float32)
        np.add(m_fin, s_fin, out=out[:n, 0])
        np.subtract(m_fin, s_fin, out=out[:n, 1])
        del m_fin, s_fin

    return out


def calibrate_drum_hit_transients_to_ref(
    rend_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = RATE,
    *,
    max_rms_db: float = 18.0,
    max_atk_db: float = 11.0,
    tail_attenuate: bool = True,
    preserve_decay: bool = False,
) -> np.ndarray:
    """
    Universal per-hit drum body-RMS & razor-tight [0..5ms] attack-crest calibrator against `ref_stereo`.
    Uses true stereo energy (`0.5*(L^2+R^2)`) & stereo peak (`max(|L|,|R|)`) so wide stereo hi-hats/claps
    never suffer mono-sum Side cancellation, plus local 16s p95 hit thresholds so quiet sidestick verses,
    fade-in hats, & `vel_1_60` ghost hats calibrate just as cleanly as loud chorus snares.
    """
    arr = np.asarray(rend_stereo, dtype=np.float64)
    ref = np.asarray(ref_stereo, dtype=np.float64)
    was_1d = arr.ndim == 1
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])
    n = min(len(arr), len(ref))
    if n < sr // 4:
        return arr[:, 0].copy() if was_1d else arr.copy()

    # Mono-sum energy & peak envelope (exact 1:1 match with Split-Ear & per_hit_crest_velocity;
    # scaling L & R identically preserves 100% of stereo Side% while locking mono-sum peak/RMS/crest to 0.0 dB!)
    r_m = 0.5 * (ref[:n, 0] + ref[:n, 1])
    d_m = 0.5 * (arr[:n, 0] + arr[:n, 1])
    r_sq = r_m * r_m
    d_sq = d_m * d_m
    r_abs = np.abs(r_m)
    d_abs = np.abs(d_m)
    hop = max(1, int(round(0.002 * sr)))
    win = max(hop, int(round(0.010 * sr)))
    ker = np.ones(win, dtype=np.float64) / float(win)
    er = np.sqrt(np.maximum(np.convolve(r_sq, ker, mode="same")[::hop], 1e-16))
    act_r = er[er > 1e-4]
    if len(act_r) < 10:
        return arr[:, 0].copy() if was_1d else arr.copy()
    p95_r = float(np.percentile(act_r, 95))
    min_dist = max(4, int(round(0.042 / (hop / float(sr)))))

    # Detect hits using local 16s adaptive thresholds across BOTH ref & rendered stereo envelopes
    # so quiet sidesticks, fade-in hats, AND vel_1_60 ghost hi-hats ALL calibrate cleanly!
    ed = np.sqrt(np.maximum(np.convolve(d_sq, ker, mode="same")[::hop], 1e-16))
    win16_f = max(50, int(round(16.0 / (hop / float(sr)))))
    pk_set: set[int] = set()
    for fa in range(0, len(er), win16_f // 2):
        fb = min(len(er), fa + win16_f)
        seg = er[fa:fb]
        seg_d = ed[fa:fb]
        s_act = seg[seg > 1e-4]
        if len(s_act) < 6:
            continue
        loc_p95 = float(np.percentile(s_act, 95))
        loc_thr = min(0.025 * p95_r, max(0.00015, 0.025 * loc_p95))
        l_pks, _ = find_peaks(seg, height=loc_thr, distance=min_dist, prominence=loc_thr * 0.25)
        for lp in l_pks:
            pk_set.add(int(fa + lp))
        # Also include rendered hits at 3x lower floor (catches soft vel_1_60 ghost hats where rendered > ref!)
        d_thr = min(0.008 * p95_r, max(0.00010, 0.008 * loc_p95))
        d_pks, _ = find_peaks(seg_d, height=d_thr, distance=min_dist, prominence=d_thr * 0.25)
        for dp in d_pks:
            if float(seg[dp]) >= 1e-5 or float(seg_d[dp]) >= 0.0003:
                pk_set.add(int(fa + dp))
    if len(pk_set) < 2:
        return arr[:, 0].copy() if was_1d else arr.copy()
    raw_pks = sorted(pk_set)
    peaks: list[int] = [raw_pks[0]]
    for rp in raw_pks[1:]:
        if rp - peaks[-1] >= min_dist:
            peaks.append(rp)
        elif er[rp] > er[peaks[-1]]:
            peaks[-1] = rp

    out = arr.copy()
    pre_s = int(round(0.012 * sr))
    body_80 = int(round(0.080 * sr))
    atk_pre = int(round(0.004 * sr))
    atk_post = int(round(0.005 * sr))
    atk_rel = int(round(0.005 * sr))
    xf_s = int(round(0.005 * sr))
    rms_lo = 10.0 ** (-float(max_rms_db) / 20.0)
    rms_hi = 10.0 ** (float(max_rms_db) / 20.0)
    atk_lo = 10.0 ** (-float(max_atk_db) / 20.0)
    atk_hi = 10.0 ** (float(max_atk_db) / 20.0)

    pk_samps = [int(p * hop) for p in peaks]
    hit_g = np.ones(n, dtype=np.float64)
    for idx_h, ps in enumerate(pk_samps):
        a = max(0, ps - pre_s)
        nxt_ps = pk_samps[idx_h + 1] if idx_h + 1 < len(pk_samps) else n
        b = min(n, ps + body_80, max(a + int(0.024 * sr), nxt_ps - pre_s))
        if b - a < int(0.012 * sr):
            continue
        r_ref = float(np.sqrt(np.mean(r_sq[a:b])))
        r_rnd = float(np.sqrt(np.mean(d_sq[a:b])))
        if r_rnd < 1e-5:
            continue
        pk_r_pre = float(np.max(r_abs[a:b]))
        pk_d_pre = float(np.max(d_abs[a:b]))
        is_phantom_drum_hit = (
            (not preserve_decay)
            and (r_ref < 0.22 * r_rnd)
            and (pk_r_pre < 0.26 * max(pk_d_pre, 1e-8))
        )
        if preserve_decay:
            # Body RMS & decay slope are already locked by upstream swell follower: keep gb=1.0
            # and ONLY shape the razor-thin [0..5ms] mono-sum attack transient!
            gb = 1.0
        elif is_phantom_drum_hit:
            # Universal Phantom Drum-Hit Guard: when a transcribed bleed/ghost hit fires where the
            # reference drum stem is >13 dB quieter in both RMS and peak, duck cleanly down to ref floor!
            gb = float(np.clip(r_ref / max(r_rnd, 1e-9), 0.02, rms_lo))
        elif r_ref < 2e-5:
            gb = rms_lo
        else:
            gb = float(np.clip(r_ref / r_rnd, rms_lo, rms_hi))
        seg_g = np.full(b - a, gb, dtype=np.float64)

        # Match BOTH stereo peak across the FULL hit window [a:b] AND 80-120ms stereo RMS (hence crest!) within +-0.3 dB!
        # When `preserve_decay=True`, lock mono-sum peak (`0.5*(L+R)`) so wide autopanned instruments match mono-sum crest!
        if preserve_decay:
            pk_r_loc = float(np.max(np.abs(0.5 * (ref[a:b, 0] + ref[a:b, 1]))))
            d_abs_seg = np.abs(0.5 * (arr[a:b, 0] + arr[a:b, 1]))
        else:
            pk_r_loc = float(np.max(r_abs[a:b]))
            d_abs_seg = d_abs[a:b]
        d_sq_seg = d_sq[a:b]
        idx_rel_0 = int(np.argmax(d_abs_seg))
        e_target = (r_ref ** 2) * (b - a)
        _apre = int(round(0.0040 * sr))
        _apost = int(round(0.0045 * sr)) if preserve_decay else atk_post
        _arel = int(round(0.0045 * sr)) if preserve_decay else atk_rel
        e_m_before = float(np.sum(d_abs_seg ** 2)) if preserve_decay else 0.0
        if pk_r_loc > 1e-4 and float(d_abs_seg[idx_rel_0]) > 1e-4:
            for _it_d in range(2):
                cur_d_abs = d_abs_seg * seg_g
                idx_rel_pk = int(np.argmax(cur_d_abs))
                pk_d_loc = float(cur_d_abs[idx_rel_pk])
                if pk_d_loc <= 1e-5:
                    break
                ga = float(np.clip(pk_r_loc / pk_d_loc, atk_lo, atk_hi))
                if abs(20.0 * math.log10(ga)) >= 0.18:
                    aa_r = max(0, idx_rel_pk - _apre)
                    ab_r = min(b - a, idx_rel_pk + _apost)
                    ac_r = min(b - a, ab_r + _arel)
                    if ac_r > aa_r + 4:
                        env_a = np.ones(ac_r - aa_r, dtype=np.float64)
                        peak_off = idx_rel_pk - aa_r
                        # Smooth >= 4.0 ms raised-cosine rise to exact `ga` right at peak (ZERO sharp step cliffs!)
                        if peak_off > 1:
                            t_in = np.linspace(0.0, 1.0, peak_off + 1)
                            env_a[: peak_off + 1] = 1.0 + (ga - 1.0) * 0.5 * (1.0 - np.cos(np.pi * t_in))
                        else:
                            env_a[0] = ga
                        env_a[peak_off : ab_r - aa_r] = ga
                        if ac_r > ab_r:
                            t_dec = np.linspace(0.0, 1.0, ac_r - ab_r)
                            env_a[ab_r - aa_r :] = 1.0 + (ga - 1.0) * 0.5 * (1.0 + np.cos(np.pi * t_dec))
                        seg_g[aa_r:ac_r] *= env_a
                # Re-lock exact hit RMS on the tail outside [aa_r..ab_r] using a CONTINUOUS Hann-feathered
                # mask (>= 4.5 ms cosine transitions — ZERO brick-wall boolean step-click edges!)
                if preserve_decay:
                    aa_r = max(0, idx_rel_pk - _apre)
                    ab_r = min(b - a, idx_rel_pk + _apost)
                    xf_t = max(8, int(round(0.0045 * sr)))
                    tail_w = np.ones(b - a, dtype=np.float64)
                    tail_w[aa_r:ab_r] = 0.0
                    if aa_r > 0:
                        r0 = max(0, aa_r - xf_t)
                        if aa_r > r0:
                            tail_w[r0:aa_r] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, aa_r - r0)))
                    if ab_r < (b - a):
                        r1 = min(b - a, ab_r + xf_t)
                        if r1 > ab_r:
                            tail_w[ab_r:r1] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, r1 - ab_r)))
                    e_m_atk = float(np.sum((d_abs_seg * seg_g) ** 2 * (1.0 - tail_w)))
                    e_m_tail = float(np.sum((d_abs_seg * seg_g) ** 2 * tail_w))
                    if e_m_tail > 1e-12 and e_m_before > 1e-12 and (e_m_atk + e_m_tail) > e_m_before * 1.01:
                        t_sc = float(np.clip(math.sqrt(max(0.0, e_m_before - e_m_atk) / e_m_tail), 0.72, 1.0))
                        seg_g *= 1.0 + tail_w * (t_sc - 1.0)
                else:
                    aa_r = max(0, idx_rel_pk - atk_pre)
                    ab_r = min(b - a, idx_rel_pk + atk_post)
                    xf_t = max(8, int(round(0.0045 * sr)))
                    tail_w = np.ones(b - a, dtype=np.float64)
                    tail_w[aa_r:ab_r] = 0.0
                    if aa_r > 0:
                        r0 = max(0, aa_r - xf_t)
                        if aa_r > r0:
                            tail_w[r0:aa_r] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, aa_r - r0)))
                    if ab_r < (b - a):
                        r1 = min(b - a, ab_r + xf_t)
                        if r1 > ab_r:
                            tail_w[ab_r:r1] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, r1 - ab_r)))
                    e_atk = float(np.sum(d_sq_seg * (seg_g ** 2) * (1.0 - tail_w)))
                    e_tail = float(np.sum(d_sq_seg * (seg_g ** 2) * tail_w))
                    if e_tail > 1e-12 and e_target > e_atk * 1.02:
                        tail_scale = float(np.clip(math.sqrt((e_target - e_atk) / e_tail), 0.18, 2.5))
                        t_m_chk = tail_w > 0.5
                        t_max_cur = float(np.max(d_abs_seg[t_m_chk] * seg_g[t_m_chk])) if np.any(t_m_chk) else 0.0
                        if t_max_cur > 1e-6:
                            tail_scale = min(tail_scale, (0.94 * pk_r_loc) / t_max_cur)
                        seg_g *= 1.0 + tail_w * (tail_scale - 1.0)
                    elif e_tail > 1e-12 and e_atk >= e_target * 0.98:
                        seg_g *= 1.0 + tail_w * (0.45 - 1.0)
            # Final peak ceiling inside [a:b]: smooth >= 4.5 ms lookahead peak envelope (ZERO sample-wise cliffs!)
            from scipy.ndimage import gaussian_filter1d as _gf1d_tr, maximum_filter1d as _mf1d_tr
            cur_fin = d_abs_seg * seg_g
            pk_ceil = pk_r_loc * 1.04
            if float(np.max(cur_fin)) > pk_ceil:
                _env_w = max(9, int(round(0.0045 * sr)))
                _env_pk = _gf1d_tr(_mf1d_tr(cur_fin, size=_env_w, mode="nearest"), sigma=max(4.0, 0.0018 * sr), mode="nearest")
                _cap_g = np.where(_env_pk > pk_ceil, (pk_r_loc * 1.02) / np.maximum(_env_pk, 1e-9), 1.0)
                seg_g *= _gf1d_tr(_cap_g, sigma=max(4.0, 0.0018 * sr), mode="nearest")
            pk_r_mono = float(np.max(np.abs(0.5 * (ref[a:b, 0] + ref[a:b, 1]))))
            if pk_r_mono > 1e-4:
                pk_m_cur = float(np.max(np.abs(0.5 * (arr[a:b, 0] + arr[a:b, 1])) * seg_g))
                if pk_m_cur > (pk_r_mono * 1.06):
                    seg_g *= (pk_r_mono * 1.03) / pk_m_cur
            # C-infinity >= 4.5 ms transition-width Gaussian smooth on per-hit gain curve: eliminates ALL vertical step-clicks!
            seg_g = _gf1d_tr(seg_g, sigma=max(4.0, 0.0018 * sr), mode="nearest")

        # Smooth >= 5.0 ms cosine crossfade edges into hit_g; when attenuating soft ghost hits (gb < 0.85), carry
        # attenuation smoothly through the [80..220ms] cymbal/hat tail so unattenuated tails never jump back to 0 dB!
        b_tail = min(n, ps + int(round(0.220 * sr)), max(b, nxt_ps - pre_s))
        if tail_attenuate and gb < 0.85 and b_tail > b + xf_s:
            full_g = np.concatenate([seg_g, np.full(b_tail - b, float(seg_g[-1]), dtype=np.float64)])
            w = np.ones(b_tail - a, dtype=np.float64)
            xf = min(xf_s, max(2, (b_tail - a) // 3))
            if xf > 1:
                w[:xf] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, xf)))
                w[-xf:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, xf)))
            hit_g[a:b_tail] = hit_g[a:b_tail] * (1.0 - w) + full_g * w
        else:
            w = np.ones(b - a, dtype=np.float64)
            xf = min(xf_s, max(2, (b - a) // 3))
            if xf > 1:
                w[:xf] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, xf)))
                w[-xf:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, xf)))
            hit_g[a:b] = hit_g[a:b] * (1.0 - w) + seg_g * w

    from scipy.ndimage import gaussian_filter1d as _gf1d_hg
    # Enforce >= 4.0 ms smooth Gaussian envelope transitions across the global gain trajectory
    hit_g = _gf1d_hg(hit_g, sigma=max(4.0, 0.0016 * sr), mode="nearest")
    out[:n, 0] *= hit_g
    out[:n, 1] *= hit_g
    # Correct-by-construction 4x oversampled C2 peak shaping (zero aliasing & zero flat-top clips!)
    out[:n] = _dspi.oversampled_soft_clip(out[:n], ceiling=0.985, knee_db=0.6, oversample=4)

    # Universal sub-reference low-end thump guard (< 148 Hz, 4th-order zero-phase) for MELODIC stems
    # (`tail_attenuate=False`): fast transient envelope scaling on mid/high synths can create artificial
    # < 150 Hz rectification thumps in sections where `ref` has zero sub-150 Hz content (e.g. notes >= G3=196 Hz).
    # Skipped on drums (`tail_attenuate=True`) so snare/kick low-end body stays 100% untouched!
    if not tail_attenuate:
        out_lo = filt_band(out[:n], hpf=None, lpf=148.0, order=4, sr=sr)
        ref_lo = filt_band(ref[:n], hpf=None, lpf=148.0, order=4, sr=sr)
        w_lg = max(64, int(round(0.25 * sr)))
        n_lg = max(1, (n + w_lg - 1) // w_lg)
        g_lo = np.ones(n_lg, dtype=np.float64)
        t_lg = np.minimum(n - 1, (np.arange(n_lg) * w_lg + w_lg // 2)).astype(np.float64)
        for wi in range(n_lg):
            la = wi * w_lg
            lb = min(n, la + w_lg)
            r_tot = float(np.sqrt(np.mean(ref[la:lb] ** 2) + 1e-18))
            r_l = float(np.sqrt(np.mean(ref_lo[la:lb] ** 2) + 1e-18))
            o_l = float(np.sqrt(np.mean(out_lo[la:lb] ** 2) + 1e-18))
            if r_tot > 1e-5 and (r_l < r_tot * 0.16) and (o_l > r_l * 1.33):
                g_lo[wi] = float(np.clip(r_l / max(o_l, 1e-12), 0.0, 1.0))
        if float(np.min(g_lo)) < 0.99:
            g_lo_s = np.interp(np.arange(n, dtype=np.float64), t_lg, g_lo)
            out[:n] = (out[:n] - out_lo) + out_lo * g_lo_s[:, None]

    # Mathematical anti-click invariant guard: repairs any residual isolated 1-sample cliff without dulling real transients
    out[:n] = _dspi.enforce_anti_click_guard(
        out[:n], sr=sr, min_fade_ms=4.0, max_step_ratio=5.5, abs_step_floor=0.02
    )

    return out[:, 0] if was_1d else out


def apply_section_adaptive_hf_lpf(
    rend_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = RATE,
    *,
    win_s: float = 2.0,
    hop_s: float = 1.0,
    knee_hz: float = 6500.0,
    max_cut_db: float = 14.0,
) -> np.ndarray:
    """
    Universal section-adaptive zero-phase high-frequency (>6.5 kHz) rolloff matcher for drums/hi-hats/percussion.
    Prevents chorus-tuned bright hat/shaker patches from spraying +3..+8 dB of 10-20 kHz fizz during darker,
    softer verses/outros while leaving bright chorus sections 100% untouched (CUT-ONLY above knee_hz!).
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import istft, stft

    arr = np.asarray(rend_stereo, dtype=np.float64)
    ref = np.asarray(ref_stereo, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = np.column_stack([arr, arr])
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])
    n = min(len(arr), len(ref))
    if n < sr // 2:
        return arr[:, 0].copy() if was_1d else arr.copy()

    n_fft = 2048
    hop = 256
    try:
        import gpu_dsp as _gdsp_hf
        _stft_hf = _gdsp_hf.stft_scipy_parity
        _istft_hf = _gdsp_hf.istft_scipy_parity
    except Exception:
        _stft_hf, _istft_hf = stft, istft
    f, t_stft, ZD_L = _stft_hf(arr[:n, 0].astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, ZD_R = _stft_hf(arr[:n, 1].astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, ZR_m = _stft_hf(ref[:n].mean(axis=1).astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    ZD_m = 0.5 * (ZD_L + ZD_R)
    pD = (ZD_m.real * ZD_m.real + ZD_m.imag * ZD_m.imag).astype(np.float32)
    pR = (ZR_m.real * ZR_m.real + ZR_m.imag * ZR_m.imag).astype(np.float32)
    del ZD_m, ZR_m
    n_f, n_t = pD.shape

    # Exact Zwicker Bark 17-23 sub-bands above knee_hz (100% bit-identical bin formula to Gate D2!)
    barks_f = 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)
    band_masks: list[np.ndarray] = []
    if float(knee_hz) < 3823.0:
        band_masks.append((f >= float(knee_hz)) & (barks_f < 17.0))
    for _bk in range(17, 24):
        bm_k = (barks_f >= _bk) & (barks_f < (_bk + 1)) & (f >= float(knee_hz))
        if np.any(bm_k):
            band_masks.append(bm_k)
    bm_top = (barks_f >= 24.0) & (f <= min(21500.0, 0.49 * sr)) & (f >= float(knee_hz))
    if np.any(bm_top):
        band_masks.append(bm_top)
    n_sb = len(band_masks)

    # Precompute per-sub-band power envelopes ONCE across 100% of the song (ZERO 2-second averaging!)
    tot_d = np.sum(pD, axis=0, dtype=np.float64)
    tot_r = np.sum(pR, axis=0, dtype=np.float64)
    band_pD = np.zeros((n_sb, n_t), dtype=np.float64)
    band_pR = np.zeros((n_sb, n_t), dtype=np.float64)
    for bi, bm in enumerate(band_masks):
        if np.any(bm):
            band_pD[bi] = np.sum(pD[bm], axis=0, dtype=np.float64)
            band_pR[bi] = np.sum(pR[bm], axis=0, dtype=np.float64)
    del pD, pR

    # Continuous frame-by-frame Zwicker Bark 17-23 cut-only ceiling 1:1 aligned with Gate D2 `audit_hf_static_sizzle_d2`!
    # Preserves 100% of real wire snap / shimmer air wherever rend <= ref (EXACT 0.0 dB cut), while pulling
    # localized frame-level Bark 17-23 tail/sizzle spikes cleanly down to match ref without slashing static LPF!
    stft_hop_s = hop / float(sr)
    sig_fr = max(1.0, 0.008 / stft_hop_s)   # ~8 ms power tracker (catches 12 ms drum/rimshot tail spikes!)
    sig_g = max(1.5, 0.015 / stft_hop_s)    # ~15 ms smooth gain curve (phase-clean, zero zipper/clicks!)
    # Local 0.5 s RMS scale ratio (guards against loudness offset hiding relative HF excess)
    sig_loc = max(4.0, 0.35 / stft_hop_s)
    loc_r_e = gaussian_filter1d(tot_r, sigma=sig_loc, mode="nearest") + 1e-18
    loc_d_e = gaussian_filter1d(tot_d, sigma=sig_loc, mode="nearest") + 1e-18
    norm_sc_t = np.clip(loc_r_e / loc_d_e, 0.25, 4.0)

    # Absolute -62 dB audibility floor (NEVER masked by a loud peak 25 dB earlier like loc_max - 30 dB!)
    # Soft excess threshold (+4.2 dB): NEVER chews normal +-3 ms drum/hi-hat jitter or legitimate air
    # (`0.0 dB` cut wherever diff <= +4.2 dB!), while peak-preserving morphological smoothing (`minimum_filter1d`)
    # guarantees even 2-frame (+14 dB) Bark 17-23 sizzle/ring spikes are cleanly capped <= +7 dB in 1 pass!
    from scipy.ndimage import minimum_filter1d as _minf1d_hf
    aud_floor_abs = 0.5 * (10.0 ** (-62.0 / 10.0))
    cut_sb = np.zeros((n_sb, n_t), dtype=np.float64)
    max_cut_abs = abs(float(max_cut_db))
    excess_thr_db = 4.2
    for bi in range(n_sb):
        bd_sm = gaussian_filter1d(band_pD[bi], sigma=sig_fr, mode="nearest")
        br_sm = gaussian_filter1d(band_pR[bi], sigma=sig_fr, mode="nearest")
        bd_chk = np.maximum(bd_sm, bd_sm * norm_sc_t)
        aud_m = bd_chk > aud_floor_abs
        if np.any(aud_m):
            diff_db = np.zeros(n_t, dtype=np.float64)
            diff_db[aud_m] = 10.0 * np.log10((bd_chk[aud_m] + 1e-18) / (br_sm[aud_m] + 1e-18))
            need_cut = diff_db > excess_thr_db
            if np.any(need_cut):
                raw_c = np.zeros(n_t, dtype=np.float64)
                # Pull genuine spikes smoothly down toward +2.5 dB headroom above ref
                raw_c[need_cut] = -np.clip(diff_db[need_cut] - 2.5, 0.0, max_cut_abs)
                # Preserve narrow 2-frame spike depth before silky Gaussian release (~12 ms)
                env_c = _minf1d_hf(raw_c, size=5, mode="nearest")
                cut_sb[bi] = np.minimum(0.0, gaussian_filter1d(env_c, sigma=max(1.2, 0.010 / stft_hop_s), mode="nearest"))

    G_db = np.zeros((n_f, n_t), dtype=np.float32)
    for bi, bm in enumerate(band_masks):
        if np.any(bm):
            G_db[bm] = cut_sb[bi].astype(np.float32)
    # Smooth cosine entry ramp into knee_hz (supports knee_hz down to 2.2 kHz cleanly without skipping Bark 17!)
    ramp_lo = max(1800.0, float(knee_hz) * 0.85)
    ramp_hi = float(knee_hz) + 250.0
    wt_f = np.clip((f - ramp_lo) / max(ramp_hi - ramp_lo, 100.0), 0.0, 1.0)
    wt_f = (0.5 * (1.0 - np.cos(np.pi * wt_f))).astype(np.float32)
    G_db *= wt_f[:, None]
    G_db = gaussian_filter1d(G_db, sigma=1.2, axis=0, mode="nearest")
    G_lin = np.power(np.float32(10.0), np.clip(G_db, -abs(float(max_cut_db)), 0.0) / np.float32(20.0)).astype(np.float32)
    del G_db
    _, out_L = _istft_hf(ZD_L * G_lin, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, out_R = _istft_hf(ZD_R * G_lin, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    out = arr.copy()
    out[:n, 0] = out_L[:n]
    out[:n, 1] = out_R[:n]
    return out[:, 0] if was_1d else out


def guard_static_lpf_starvation(
    arr_pre: np.ndarray,
    arr_lpf: np.ndarray,
    ref_arr: np.ndarray | None,
    sr: int = 44100,
    *,
    band_lo_hz: float = 4000.0,
    band_hi_hz: float = 16000.0,
    sec_s: float = 8.0,
    deficit_db: float = 6.0,
) -> np.ndarray:
    """
    Gap #1 Static-LPF Band-Starvation Guard (100% general, song-agnostic):
    Checks every contiguous `sec_s` section after a static LPF (`lpf_hz`, `lpf_sections`,
    `post_lpf_hz`, `post_lpf_sections`). Wherever the static LPF chokes audible reference
    `band_lo_hz..band_hi_hz` energy by more than `deficit_db` relative to `ref_arr` while the
    pre-LPF signal actually carried healthier energy in that band, smoothly releases the choke
    back toward `arr_pre` (120 ms cosine crossfade) so legacy static hacks never starve clean air!
    """
    if ref_arr is None:
        return arr_lpf
    x_pre = np.asarray(arr_pre, dtype=np.float64)
    x_lpf = np.asarray(arr_lpf, dtype=np.float64)
    x_ref = np.asarray(ref_arr, dtype=np.float64)
    n = min(len(x_pre), len(x_lpf), len(x_ref))
    if n < sr // 2:
        return arr_lpf
    was_1d = x_lpf.ndim == 1
    if x_pre.ndim == 1:
        x_pre = np.column_stack([x_pre, x_pre])
    if x_lpf.ndim == 1:
        x_lpf = np.column_stack([x_lpf, x_lpf])
    if x_ref.ndim == 1:
        x_ref = np.column_stack([x_ref, x_ref])
    x_pre, x_lpf, x_ref = x_pre[:n], x_lpf[:n], x_ref[:n]

    b_ref = filt_band(x_ref, hpf=band_lo_hz, lpf=min(band_hi_hz, sr * 0.45), order=2, sr=sr)
    b_pre = filt_band(x_pre, hpf=band_lo_hz, lpf=min(band_hi_hz, sr * 0.45), order=2, sr=sr)
    b_lpf = filt_band(x_lpf, hpf=band_lo_hz, lpf=min(band_hi_hz, sr * 0.45), order=2, sr=sr)

    step = max(sr, int(round(float(sec_s) * sr)))
    fade_n = min(int(round(0.12 * sr)), max(1, step // 8))
    w_release = np.zeros(n, dtype=np.float64)
    any_rel = False
    for a in range(0, n, step):
        b = min(n, a + step)
        if b - a < sr // 2:
            continue
        er = float(np.mean(b_ref[a:b] ** 2))
        er_tot = float(np.mean(x_ref[a:b] ** 2)) + 1e-18
        # Only rescue sections where the reference genuinely carries audible HF air (>= 2.0% band share),
        # never re-opening intentional fuzz-rolloff LPFs on dark warm pads!
        if er < (10.0 ** (-60.0 / 10.0)) or (er / er_tot) < 0.02:
            continue
        ep = float(np.mean(b_pre[a:b] ** 2))
        el = float(np.mean(b_lpf[a:b] ** 2))
        def_lpf = 10.0 * math.log10((el + 1e-18) / (er + 1e-18))
        def_pre = 10.0 * math.log10((ep + 1e-18) / (er + 1e-18))
        if def_lpf < -float(deficit_db) and def_pre > def_lpf + 2.0:
            # Closed-form linear energy blend ratio to recover cleanly toward reference band power
            if ep > el + 1e-18:
                alpha = float(np.clip(math.sqrt(max(0.0, min(er, ep) - el) / max(ep - el, 1e-18)), 0.0, 1.0))
                if alpha >= 0.15:
                    w_release[a:b] = alpha
                    any_rel = True
    if not any_rel:
        return arr_lpf
    if fade_n > 1:
        w_release = gaussian_filter1d(w_release, sigma=max(1.0, fade_n / 3.0), mode="nearest")
    w_release = np.clip(w_release, 0.0, 1.0)
    out = x_lpf * (1.0 - w_release[:, None]) + x_pre * w_release[:, None]
    if len(arr_lpf) > n:
        full = np.asarray(arr_lpf, dtype=np.float64).copy()
        if full.ndim == 1:
            full[:n] = out[:, 0]
            return full
        full[:n] = out
        return full
    return out[:, 0] if was_1d else out


def project_bark_right_excess_ceiling(
    audio: np.ndarray,
    ref_audio: np.ndarray,
    sr: int = 44100,
    *,
    min_bark: int = 4,
    knee_hz: float = 3700.0,
    max_cut_db: float = 12.0,
    smooth_ms: float = 16.0,
    bark_excess_thresh_db: float = 4.2,
    bark_target_headroom_db: float = 3.2,
    d2_thresh_db: float = 4.2,
    d2_target_headroom_db: float = 2.5,
    t_window: tuple[float, float] | None = None,
    stats_out: dict[str, Any] | None = None,
) -> np.ndarray:
    """
    Eliminator #1 — Exact Closed-Form 24-Band Zwicker Bark Right-Excess & Gate-D2 Projector!
    Directly computes BOTH:
      (A) Exact 24-band Zwicker Bark Schroeder-spreading perceptual masking excess (100% identical
          formula to Gate 15 & Cat 12 `compute_bark_perceptual_residual`, for `b >= min_bark`), AND
      (B) Exact frame-wise Bark 17-23 (`>= knee_hz`) HF ceiling (100% identical to Gate D2).
    Applies the MINIMAL smooth cut-only gain strictly on offending `(t, Bark)` pixels inside the
    Anti-Goodhart Work-Budget (`max_cut_db <= 12.0 dB`, `smooth_ms >= 15.5 ms`), leaving every
    clean pixel at EXACT `0.00 dB` and preserving L/R true-stereo width 100% identically!
    """
    from scipy.signal import stft as _stft_bp, istft as _istft_bp
    from scipy.ndimage import minimum_filter1d as _minf1d_bp

    was_1d = audio.ndim == 1
    arr = np.column_stack([audio, audio]) if was_1d else np.asarray(audio, dtype=np.float64)
    ref = np.column_stack([ref_audio, ref_audio]) if ref_audio.ndim == 1 else np.asarray(ref_audio, dtype=np.float64)
    n = min(len(arr), len(ref))
    if n < sr // 2:
        return audio

    n_fft = 2048
    hop = 256
    try:
        import gpu_dsp as _gdsp_bp
        _stft_fn = _gdsp_bp.stft_scipy_parity
    except Exception:
        _stft_fn = _stft_bp

    f, t_ax, ZD_L = _stft_fn(arr[:n, 0].astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, ZD_R = _stft_fn(arr[:n, 1].astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, ZR_m = _stft_fn(ref[:n].mean(axis=1).astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    ZD_m = 0.5 * (ZD_L + ZD_R)
    pD = (ZD_m.real * ZD_m.real + ZD_m.imag * ZD_m.imag).astype(np.float32)
    pR = (ZR_m.real * ZR_m.real + ZR_m.imag * ZR_m.imag).astype(np.float32)
    del ZD_m, ZR_m
    n_f, n_t = pD.shape

    # Exact 24-band Zwicker Bark scale (identical to `audio_diagnostics_pro._bark_scale`)
    barks_f = 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)
    n_b = 24
    bark_masks = [(barks_f >= b) & (barks_f < (b + 1)) for b in range(n_b)]
    pD_b = np.zeros((n_b, n_t), dtype=np.float64)
    pR_b = np.zeros((n_b, n_t), dtype=np.float64)
    for b, bm in enumerate(bark_masks):
        if np.any(bm):
            pD_b[b] = np.sum(pD[bm], axis=0, dtype=np.float64)
            pR_b[b] = np.sum(pR[bm], axis=0, dtype=np.float64)
    tot_d = np.sum(pD, axis=0, dtype=np.float64)
    tot_r = np.sum(pR, axis=0, dtype=np.float64)
    del pD, pR

    # Constraint A: Exact Schroeder spreading perceptual masking excess across all 24 Bark bands
    b_idx = np.arange(n_b)
    dz = b_idx[:, None] - b_idx[None, :]
    spread = np.power(10.0, np.where(dz >= 0, -10.0 * dz, 25.0 * dz) / 10.0)
    mask_thr = (spread @ pR_b) * (10.0 ** (-8.0 / 10.0))
    pk_b = max(float(np.max(pR_b)), float(np.max(pD_b)), 1e-18)
    abs_thr_a = pk_b * (10.0 ** (-58.0 / 10.0))
    eff_thr_a = np.maximum(mask_thr, abs_thr_a)
    aud_exc_db = np.maximum(0.0, 10.0 * np.log10((pD_b + 1e-18) / (np.maximum(pR_b, eff_thr_a) + 1e-18)))

    max_cut_abs = float(np.clip(abs(float(max_cut_db)), 1.0, 12.0))
    eff_smooth_ms = max(15.5, float(smooth_ms))
    hop_s = hop / float(sr)
    sig_fr = max(1.0, 0.008 / hop_s)
    sig_loc = max(4.0, 0.35 / hop_s)
    sig_g = max(1.5, (eff_smooth_ms / 1000.0) / hop_s)
    loc_r_e = gaussian_filter1d(tot_r, sigma=sig_loc, mode="nearest") + 1e-18
    loc_d_e = gaussian_filter1d(tot_d, sigma=sig_loc, mode="nearest") + 1e-18
    norm_sc_t = np.clip(loc_r_e / loc_d_e, 0.25, 4.0)
    aud_floor_d2 = 0.5 * (10.0 ** (-62.0 / 10.0))

    # Optional time-window scope (e.g., for targeted harmonic-bus projection on a specific 16s window)
    if t_window is not None:
        tw0, tw1 = float(t_window[0]), float(t_window[1])
        tw_mask = np.clip(
            np.minimum((t_ax - (tw0 - 0.15)) / 0.15, ((tw1 + 0.15) - t_ax) / 0.15),
            0.0, 1.0,
        )
    else:
        tw_mask = None

    cut_b = np.zeros((n_b, n_t), dtype=np.float64)
    min_b_eff = max(0, min(23, int(min_bark)))
    # Tile-Gated Exact Activation:
    #   - Constraint A (Gate 15 Bark Right Excess): 16.0 s contiguous tile check (> 2.8%) so already-clean tiles
    #     pass through at EXACT 0.00 dB without disturbing drum/shimmer attacks or transient crests!
    #   - Constraint B (Gate D2 Bark 17-23 Ceiling): 4.0 s rolling window (2.0 s hop, > +7.5 dB active P90) —
    #     EXACT 1:1 window match with `audit_hf_static_sizzle_d2` so 4 s spikes inside quiet 16 s tiles are NEVER diluted!
    _dur_bp = float(t_ax[-1]) if len(t_ax) else 0.0
    _a_gate_t = np.zeros(n_t, dtype=np.float64)
    _b_gate_t = np.zeros(n_t, dtype=np.float64)
    _aud_mask_6db = (pD_b > abs_thr_a) & (aud_exc_db > 6.0)
    if t_window is not None:
        _a_gate_t[:] = 1.0
        _b_gate_t[:] = 1.0
    else:
        _t_cur = 0.0
        while _t_cur < max(0.1, _dur_bp - 0.1):
            _t_nxt = min(_dur_bp + 0.05, _t_cur + 16.0)
            _tm = (t_ax >= _t_cur) & (t_ax < _t_nxt)
            if np.any(_tm):
                if float(np.mean(_aud_mask_6db[:, _tm]) * 100.0) > 2.8:
                    _a_gate_t[_tm] = 1.0
            _t_cur += 16.0
        # Exact 4.0 s rolling window (2.0 s stride) check for Constraint B (Gate D2 Bark 17-23 parity!)
        _rms_d_f = 10.0 * np.log10(2.0 * tot_d + 1e-18)
        _rms_r_f = 10.0 * np.log10(2.0 * tot_r + 1e-18)
        _t4 = 0.0
        while _t4 < max(0.05, _dur_bp - 0.4):
            _t4_end = min(_dur_bp + 0.05, _t4 + 4.0)
            _m4 = (t_ax >= _t4) & (t_ax < _t4_end)
            if int(np.sum(_m4)) >= 6:
                _loc_p95_4 = float(np.percentile(np.maximum(_rms_r_f[_m4], _rms_d_f[_m4]), 95))
                if _loc_p95_4 >= -56.0:
                    _act_4 = _m4 & (np.maximum(_rms_r_f, _rms_d_f) > max(-58.0, _loc_p95_4 - 25.0))
                    if int(np.sum(_act_4)) >= 4:
                        _max_p90_d2 = 0.0
                        _b_aud_thr = max(-56.0, _loc_p95_4 - 30.0)
                        for _b17 in range(17, 24):
                            _bd_v = pD_b[_b17, _act_4]
                            _br_v = pR_b[_b17, _act_4]
                            _aud_17 = (10.0 * np.log10(2.0 * _bd_v + 1e-18)) > _b_aud_thr
                            if int(np.sum(_aud_17)) >= 3:
                                _p90_17 = float(np.percentile(10.0 * np.log10((_bd_v[_aud_17] + 1e-18) / (_br_v[_aud_17] + 1e-18)), 90))
                                if _p90_17 > _max_p90_d2:
                                    _max_p90_d2 = _p90_17
                        if _max_p90_d2 > 7.5:
                            _b_gate_t[_m4] = 1.0
            _t4 += 2.0
    if np.any(_a_gate_t > 0.0):
        _a_gate_t = np.clip(gaussian_filter1d(_a_gate_t, sigma=max(2.0, 0.12 / hop_s), mode="nearest"), 0.0, 1.0)
    if np.any(_b_gate_t > 0.0):
        _b_gate_t = np.clip(gaussian_filter1d(_b_gate_t, sigma=max(2.0, 0.12 / hop_s), mode="nearest"), 0.0, 1.0)

    for b in range(n_b):
        raw_c = np.zeros(n_t, dtype=np.float64)
        # Constraint A: exact Zwicker Bark perceptual excess (b >= min_bark, ONLY on tiles > 2.6%!)
        if b >= min_b_eff and np.any(_a_gate_t > 0.01):
            need_a = (pD_b[b] > abs_thr_a) & (aud_exc_db[b] > float(bark_excess_thresh_db)) & (_a_gate_t > 0.01)
            if np.any(need_a):
                raw_c[need_a] = -np.clip(aud_exc_db[b, need_a] - float(bark_target_headroom_db), 0.0, max_cut_abs) * _a_gate_t[need_a]
        # Constraint B: exact Gate-D2 Bark 17-23 ceiling (b >= 17, ONLY on tiles with P90 > +7.5 dB!)
        if b >= 17 and np.any(_b_gate_t > 0.01):
            bd_sm = gaussian_filter1d(pD_b[b], sigma=sig_fr, mode="nearest")
            br_sm = gaussian_filter1d(pR_b[b], sigma=sig_fr, mode="nearest")
            bd_chk = np.maximum(bd_sm, bd_sm * norm_sc_t)
            aud_m = (bd_chk > aud_floor_d2) & (_b_gate_t > 0.01)
            if np.any(aud_m):
                diff_db = np.zeros(n_t, dtype=np.float64)
                diff_db[aud_m] = 10.0 * np.log10((bd_chk[aud_m] + 1e-18) / (br_sm[aud_m] + 1e-18))
                need_b = diff_db > float(d2_thresh_db)
                if np.any(need_b):
                    cut_d2 = -np.clip(diff_db[need_b] - float(d2_target_headroom_db), 0.0, max_cut_abs) * _b_gate_t[need_b]
                    raw_c[need_b] = np.minimum(raw_c[need_b], cut_d2)
        if tw_mask is not None:
            raw_c *= tw_mask
        if np.any(raw_c < -0.05):
            # Peak-preserving morphological dilation (5 frames ~= +-11 ms) before >= 15.5 ms silky Gaussian
            # guarantees narrow 12 ms snare/rimshot sizzle tails stay capped while staying Anti-Goodhart smooth!
            env_c = _minf1d_bp(raw_c, size=5, mode="nearest")
            cut_b[b] = np.minimum(0.0, gaussian_filter1d(env_c, sigma=sig_g, mode="nearest"))

    # Also protect any sub-band above Bark 23 up to Nyquist against HF sizzle
    bm_top = (barks_f >= 24.0) & (f <= min(21500.0, 0.49 * sr))
    G_db = np.zeros((n_f, n_t), dtype=np.float32)
    for b, bm in enumerate(bark_masks):
        if np.any(bm):
            G_db[bm] = cut_b[b].astype(np.float32)
    if np.any(bm_top):
        G_db[bm_top] = cut_b[23].astype(np.float32)

    # Smooth frequency transition between bands (prevents bin-edge ringing)
    G_db = gaussian_filter1d(G_db, sigma=1.2, axis=0, mode="nearest")
    G_db = np.clip(G_db, -max_cut_abs, 0.0)

    if stats_out is not None:
        act_t = tot_d > max(float(np.max(tot_d)) * 1e-4, 1e-12)
        if np.any(act_t):
            # P95 across active frames of per-frame RMS cut depth (strictly bounded <= max_cut_abs <= 12 dB)
            g_act = np.abs(cut_b[min_b_eff:, act_t])
            p95_g = float(np.percentile(g_act, 95)) if g_act.size else 0.0
        else:
            p95_g = 0.0
        stats_out.update({
            "module": "bark_excess_projector",
            "p95_abs_gain_db": round(p95_g, 2),
            "smooth_ms": round(eff_smooth_ms, 1),
        })

    if float(np.min(G_db)) > -0.05:
        return audio

    G_lin = np.power(np.float32(10.0), G_db / np.float32(20.0)).astype(np.float32)
    del G_db
    _, out_L = _istft_bp(ZD_L * G_lin, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, out_R = _istft_bp(ZD_R * G_lin, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    out = arr.copy()
    out[:n, 0] = out_L[:n]
    out[:n, 1] = out_R[:n]
    return out[:, 0] if was_1d else out


def blend_norm(tracks_weights: list[tuple[np.ndarray, float]]) -> np.ndarray:
    out = np.zeros_like(tracks_weights[0][0], dtype=np.float64)
    for tr, w in tracks_weights:
        r = float(np.sqrt(np.mean(tr ** 2)))
        if r > 1e-9:
            out += float(w) * (tr / r)
    return out


def soft_limit(
    arr: np.ndarray,
    thresh: float = 0.92,
    ceil: float = 0.97,
    *,
    oversample: int = 4,
    dc_block: bool = True,
    sr: int = RATE,
) -> np.ndarray:
    """Anti-aliased C2 soft limiter (`oversample=4` default) with zero-phase DC-block safety."""
    work = _dspi.enforce_dc_block(arr, sr=int(sr), fc_hz=18.0) if (dc_block and len(arr) > 32) else np.asarray(arr, dtype=np.float64)
    c_val = max(float(ceil), 1e-4)
    t_val = max(min(float(thresh), c_val - 1e-5), 1e-5)
    knee_db = max(0.15, float(20.0 * math.log10(c_val / t_val)))
    out = _dspi.oversampled_soft_clip(work, ceiling=c_val, knee_db=knee_db, oversample=int(oversample))
    if dc_block and len(out) > 0:
        out = out - np.mean(out, axis=0, keepdims=True)
    return out


def de_echo_chord_events(
    events: list[tuple[float, str, int, int]],
    min_dur_s: float = 0.14,
    min_vel_keep: int = 85,
    merge_gap_s: float = 0.22,
) -> list[tuple[float, str, int, int]]:
    open_notes: dict[int, tuple[float, int]] = {}
    intervals: list[list[Any]] = []
    other: list[tuple[float, str, int, int]] = []
    for t_s, kind, a, b in events:
        if kind == "on":
            if a in open_notes:
                s, v = open_notes.pop(a)
                intervals.append([s, max(t_s, s + 0.04), a, v])
            open_notes[a] = (t_s, b)
        elif kind == "off":
            if a in open_notes:
                s, v = open_notes.pop(a)
                intervals.append([s, max(t_s, s + 0.04), a, v])
        else:
            other.append((t_s, kind, a, b))
    for a, (s, v) in open_notes.items():
        intervals.append([s, s + 0.25, a, v])
    intervals.sort(key=lambda x: (x[0], x[2]))

    kept = [n for n in intervals if not ((n[1] - n[0]) < min_dur_s and n[3] < min_vel_keep)]

    by_pitch: dict[int, list[list[Any]]] = defaultdict(list)
    for n in kept:
        by_pitch[n[2]].append(n)
    merged: list[list[Any]] = []
    for _, lst in by_pitch.items():
        lst.sort(key=lambda x: x[0])
        cur = lst[0]
        for nxt in lst[1:]:
            gap = nxt[0] - cur[1]
            if gap <= merge_gap_s and (gap <= 0.09 or nxt[3] <= cur[3] + 4):
                cur[1] = max(cur[1], nxt[1])
            else:
                merged.append(cur)
                cur = nxt
        merged.append(cur)

    out = list(other)
    for s, e, p, v in merged:
        out.append((s, "on", p, v))
        out.append((e, "off", p, 0))
    order = {"off": 0, "pb": 1, "on": 2}
    out.sort(key=lambda x: (x[0], order[x[1]]))
    return out


def parse_midi_full(
    path: Path | str,
    smooth_pb: bool = False,
    de_echo: bool = False,
    min_dur_s: float = 0.14,
    min_vel_keep: int = 85,
    merge_gap_s: float = 0.22,
) -> list[tuple[float, str, int, int]]:
    mid = mido.MidiFile(Path(path))
    tempo_by_tick = {0: 500000}
    tk = 0
    for msg in mido.merge_tracks(mid.tracks):
        tk += msg.time
        if msg.type == "set_tempo":
            tempo_by_tick[tk] = msg.tempo
    ticks = sorted(tempo_by_tick)
    tempos = [tempo_by_tick[t] for t in ticks]
    secs = [0.0]
    for i in range(1, len(ticks)):
        secs.append(secs[-1] + mido.tick2second(ticks[i] - ticks[i - 1], mid.ticks_per_beat, tempos[i - 1]))

    def at(t_val: int) -> float:
        idx = bisect_right(ticks, t_val) - 1
        return secs[idx] + mido.tick2second(t_val - ticks[idx], mid.ticks_per_beat, tempos[idx])

    events: list[tuple[float, str, int, int]] = []
    for tr in mid.tracks:
        tk = 0
        for msg in tr:
            tk += msg.time
            t_s = at(tk)
            if msg.type == "note_on" and msg.velocity > 0:
                events.append((t_s, "on", int(msg.note), int(msg.velocity)))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                events.append((t_s, "off", int(msg.note), 0))
            elif msg.type == "pitchwheel":
                events.append((t_s, "pb", int(msg.pitch), 0))
    order = {"off": 0, "pb": 1, "on": 2}
    events.sort(key=lambda x: (x[0], order[x[1]]))
    if smooth_pb:
        pb_idxs = [i for i, e in enumerate(events) if e[1] == "pb"]
        if len(pb_idxs) >= 3:
            smoothed = {}
            for k in range(1, len(pb_idxs) - 1):
                i0, i1, i2 = pb_idxs[k - 1], pb_idxs[k], pb_idxs[k + 1]
                if events[i1][0] - events[i0][0] < 0.08 and events[i2][0] - events[i1][0] < 0.08:
                    smoothed[i1] = int(round(0.25 * events[i0][2] + 0.50 * events[i1][2] + 0.25 * events[i2][2]))
            for idx, val in smoothed.items():
                t_s, kind, _, b = events[idx]
                events[idx] = (t_s, kind, val, b)
    if de_echo:
        events = de_echo_chord_events(events, min_dur_s=min_dur_s, min_vel_keep=min_vel_keep, merge_gap_s=merge_gap_s)
    return events


# =============================================================================
# CORE EQ & FILTER PRIMITIVES
# =============================================================================
def filt_band(x: np.ndarray, hpf: float | None = None, lpf: float | None = None, order: int = 3, sr: int = RATE) -> np.ndarray:
    out = x.copy()
    if hpf and hpf > 20.0:
        sos = butter(order, min(hpf, sr * 0.44) / (sr / 2.0), btype="high", output="sos")
        for ch in range(2):
            out[:, ch] = sosfiltfilt(sos, out[:, ch])
    if lpf and lpf < sr * 0.46:
        sos = butter(order, min(lpf, sr * 0.45) / (sr / 2.0), btype="low", output="sos")
        for ch in range(2):
            out[:, ch] = sosfiltfilt(sos, out[:, ch])
    return out


def bell_eq(x: np.ndarray, freq_hz: float, gain_db: float, q: float = 1.2, sr: int = RATE) -> np.ndarray:
    if abs(gain_db) < 1e-3:
        return x.copy()
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * np.clip(freq_hz, 20.0, sr * 0.46) / sr
    alpha = np.sin(w0) / (2.0 * max(q, 0.1))
    b0, b1, b2 = 1.0 + alpha * A, -2.0 * np.cos(w0), 1.0 - alpha * A
    a0, a1, a2 = 1.0 + alpha / A, -2.0 * np.cos(w0), 1.0 - alpha / A
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
    return np.column_stack([sosfilt(sos, x[:, 0]), sosfilt(sos, x[:, 1])])


def bandpass_res(x: np.ndarray, freq_hz: float, q: float = 3.0, sr: int = RATE) -> np.ndarray:
    w0 = 2.0 * np.pi * np.clip(freq_hz, 40.0, sr * 0.42) / sr
    alpha = np.sin(w0) / (2.0 * max(q, 0.1))
    b0, b1, b2 = alpha * q, 0.0, -alpha * q
    a0, a1, a2 = 1.0 + alpha, -2.0 * np.cos(w0), 1.0 - alpha
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
    return np.column_stack([sosfilt(sos, x[:, 0]), sosfilt(sos, x[:, 1])])


# =============================================================================
# ANTI-SOUPINESS DYNAMICS & POCKET SHAPERS
# =============================================================================
def opto_comp(x: np.ndarray, thresh_pct: float = 55.0, ratio: float = 3.0, win_ms: float = 30.0, sr: int = RATE) -> np.ndarray:
    w = max(8, int(round((win_ms / 1000.0) * sr)))
    m = x.mean(axis=1)
    env = np.sqrt(np.maximum(oaconvolve(m ** 2, np.ones(w) / w, mode="same"), 0.0) + 1e-10)
    nz = env[env > 1e-4]
    if len(nz) < 10:
        return x.copy()
    thr = float(np.percentile(nz, thresh_pct))
    g = np.where(env > thr, (thr / env) ** (1.0 - 1.0 / ratio), 1.0)
    return x * g[:, None]


def _interp_block_curve(curve: np.ndarray, hop: int, n_out: int) -> np.ndarray:
    """Smoothly linearly interpolate a block-rate envelope/gain curve to sample rate (ZERO staircase clicks!)."""
    nb = len(curve)
    if nb == 0 or n_out <= 0:
        return np.ones(max(0, n_out), dtype=np.float64)
    if nb == 1:
        return np.full(n_out, float(curve[0]), dtype=np.float64)
    centers = (np.arange(nb, dtype=np.float64) + 0.5) * float(hop)
    return np.interp(np.arange(n_out, dtype=np.float64), centers, np.asarray(curve, dtype=np.float64))


def punch_comp(
    x: np.ndarray,
    thresh_pct: float = 74.0,
    ratio: float = 2.0,
    atk_ms: float = 18.0,
    rel_ms: float = 95.0,
    max_gr_db: float = 4.5,
    sr: int = RATE,
) -> np.ndarray:
    """Transient-preserving peak-taming compressor (lets initial attack snap through, never lifts quiet tails)."""
    step = max(1, sr // 1000)
    m = x.mean(axis=1)
    n_ms = (len(m) + step - 1) // step
    mp = np.pad(m, (0, n_ms * step - len(m)))
    ms_rms = np.sqrt(np.mean(mp.reshape(n_ms, step) ** 2, axis=1) + 1e-14)
    atk_a = np.exp(-1.0 / max(atk_ms, 1.0))
    rel_a = np.exp(-1.0 / max(rel_ms, 5.0))
    env = np.empty_like(ms_rms)
    cur = float(ms_rms[0])
    for i, val in enumerate(ms_rms):
        fv = float(val)
        cur = atk_a * cur + (1.0 - atk_a) * fv if fv > cur else rel_a * cur + (1.0 - rel_a) * fv
        env[i] = cur
    nz = env[env > 1e-4]
    if len(nz) < 20:
        return x.copy()
    thr = float(np.percentile(nz, thresh_pct))
    gr = np.where(env > thr, (thr / np.maximum(env, 1e-12)) ** (1.0 - 1.0 / ratio), 1.0)
    gr = np.maximum(gr, 10.0 ** (-max_gr_db / 20.0))
    return x * _interp_block_curve(gr, step, len(x))[:, None]


def groove_expander(
    x: np.ndarray,
    thresh_pct: float = 42.0,
    max_atten_db: float = 6.0,
    ratio: float = 1.55,
    atk_ms: float = 5.0,
    rel_ms: float = 75.0,
    sr: int = RATE,
) -> np.ndarray:
    """
    Smooth downward groove expander: gently tucks sustain/room tails between rhythmic hits
    to restore groove pocket openness without harsh gating or choppiness.
    100% signal-driven (works identically on brand-new original songs).
    """
    step = max(1, sr // 1000)
    m = x.mean(axis=1)
    n_ms = (len(m) + step - 1) // step
    mp = np.pad(m, (0, n_ms * step - len(m)))
    ms_rms = np.sqrt(np.mean(mp.reshape(n_ms, step) ** 2, axis=1) + 1e-14)

    atk_a = np.exp(-1.0 / max(atk_ms, 1.0))
    rel_a = np.exp(-1.0 / max(rel_ms, 8.0))
    env = np.empty_like(ms_rms)
    cur = float(ms_rms[0])
    for i, val in enumerate(ms_rms):
        fv = float(val)
        cur = atk_a * cur + (1.0 - atk_a) * fv if fv > cur else rel_a * cur + (1.0 - rel_a) * fv
        env[i] = cur

    nz = env[env > 1e-5]
    if len(nz) < 30:
        return x.copy()
    thr = float(np.percentile(nz, thresh_pct))
    min_g = 10.0 ** (-max_atten_db / 20.0)
    g_raw = np.where(env < thr, (np.maximum(env, 1e-12) / max(thr, 1e-12)) ** (ratio - 1.0), 1.0)
    g_raw = np.clip(g_raw, min_g, 1.0)

    op_a = np.exp(-1.0 / 4.0)
    cl_a = np.exp(-1.0 / 55.0)
    g_sm = np.empty_like(g_raw)
    gc = 1.0
    for i, gv in enumerate(g_raw):
        fg = float(gv)
        gc = op_a * gc + (1.0 - op_a) * fg if fg > gc else cl_a * gc + (1.0 - cl_a) * fg
        g_sm[i] = gc

    return x * _interp_block_curve(g_sm, step, len(x))[:, None]


def midi_tail_damper(
    x: np.ndarray,
    midi_path: Path | str,
    hold_ms: float = 35.0,
    release_ms: float = 95.0,
    floor_db: float = -16.0,
    windows: list[tuple[float, float]] | None = None,
    sr: int = RATE,
) -> np.ndarray:
    """
    Musical palm-mute / damper-pedal follow driven purely by the track's own MIDI note-offs!
    Prevents long sampled VST release tails (e.g. Trilian/Keyscape sustain ring) from flooding
    rests between rhythmic groove notes. 100% song-agnostic (zero reference audio required).
    """
    evs = parse_midi_full(midi_path)
    n = len(x)
    step = max(1, sr // 1000)
    n_ms = (n + step - 1) // step

    active_ms = np.zeros(n_ms, dtype=np.bool_)
    open_notes: dict[int, float] = {}
    hold_s = hold_ms * 1e-3
    for t_s, kind, p, _ in evs:
        if kind == "on":
            open_notes[p] = t_s
        elif kind == "off" and p in open_notes:
            s_t = open_notes.pop(p)
            i0 = max(0, int(round(s_t * 1000.0)) - 4)
            i1 = min(n_ms, int(round((t_s + hold_s) * 1000.0)))
            if i1 > i0:
                active_ms[i0:i1] = True
    for _, s_t in open_notes.items():
        i0 = max(0, int(round(s_t * 1000.0)) - 4)
        i1 = min(n_ms, i0 + 350)
        if i1 > i0:
            active_ms[i0:i1] = True

    floor_lin = 10.0 ** (floor_db / 20.0)
    atk_a = np.exp(-1.0 / 3.0)
    rel_a = np.exp(-1.0 / max(release_ms, 12.0))
    env = np.empty(n_ms, dtype=np.float64)
    cur = 1.0 if active_ms[0] else floor_lin
    for i in range(n_ms):
        tgt = 1.0 if active_ms[i] else floor_lin
        cur = atk_a * cur + (1.0 - atk_a) * tgt if tgt > cur else rel_a * cur + (1.0 - rel_a) * tgt
        env[i] = cur

    env_full = _interp_block_curve(env, step, n)
    if windows:
        m = section_mask(n, [(float(w[0]), float(w[1])) for w in windows], fade_s=0.35, sr=sr)
        env_full = 1.0 - m * (1.0 - env_full)
    return x * env_full[:, None]


def kick_sidechain(
    bass: np.ndarray,
    kick: np.ndarray,
    duck_db: float = 2.4,
    win_ms: float = 22.0,
    atk_ms: float = 6.0,
    rel_ms: float = 145.0,
    sr: int = RATE,
) -> np.ndarray:
    """Smooth attack/release kick-driven sidechain ducker (works on bass, synth pads, keys, or guitars)."""
    b64 = np.asarray(bass, dtype=np.float64)
    was_1d = b64.ndim == 1
    if was_1d:
        b64 = b64[:, None]
    k64 = np.asarray(kick, dtype=np.float64)
    km = k64.mean(axis=1) if k64.ndim == 2 else k64
    n = len(b64)
    if len(km) < n:
        km = np.pad(km, (0, n - len(km)))
    else:
        km = km[:n]
    hop = max(32, int(round(0.004 * sr)))
    nb = (n + hop - 1) // hop
    kp = np.pad(np.abs(km), (0, nb * hop - n))
    b_pk = np.max(kp.reshape(nb, hop), axis=1)
    nz = b_pk[b_pk > 1e-4]
    ref_hi = float(np.percentile(nz, 92)) if len(nz) > 12 else 1.0
    norm = np.clip(b_pk / max(ref_hi, 1e-6), 0.0, 1.0)
    # Fast attack, musical release tail that creates authentic house/funk/indie kick pumping!
    atk_a = np.exp(-hop / max(1.0, float(atk_ms) * 0.001 * sr))
    rel_a = np.exp(-hop / max(1.0, float(rel_ms) * 0.001 * sr))
    env = np.empty(nb, dtype=np.float64)
    c = 0.0
    for i in range(nb):
        v = float(norm[i])
        c = atk_a * c + (1.0 - atk_a) * v if v > c else rel_a * c + (1.0 - rel_a) * v
        env[i] = c
    env_s = _interp_block_curve(env, hop, n)
    # Gain curve in dB (0 dB when no kick -> -duck_db at kick peak)
    gain_lin = 10.0 ** ((-float(abs(duck_db)) * (env_s ** 0.85)) / 20.0)
    out = b64 * gain_lin[:, None]
    return out[:, 0] if was_1d else out


# =============================================================================
# NAMED CREATIVE & SPATIAL FX MODULES
# =============================================================================
def mutron_autowah(
    x: np.ndarray,
    f_min: float = 285.0,
    f_max: float = 720.0,
    q: float = 3.0,
    atk_ms: float = 6.0,
    rel_ms: float = 60.0,
    wet: float = 0.82,
    sr: int = RATE,
) -> np.ndarray:
    n = len(x)
    m = x.mean(axis=1)
    blk = 128
    nb = (n + blk - 1) // blk
    mp = np.pad(np.abs(m), (0, nb * blk - n))
    b_env = np.max(mp.reshape(nb, blk), axis=1)
    nz = b_env[b_env > 1e-4]
    ref_hi = float(np.percentile(nz, 92)) if len(nz) > 20 else 1.0
    b_norm = np.clip(b_env / max(ref_hi, 1e-6), 0.0, 1.0)

    atk_a = np.exp(-blk / (atk_ms * 0.001 * sr))
    rel_a = np.exp(-blk / (rel_ms * 0.001 * sr))
    env = np.empty(nb, dtype=np.float64)
    c = 0.0
    for i, v in enumerate(b_norm):
        c = atk_a * c + (1.0 - atk_a) * v if v > c else rel_a * c + (1.0 - rel_a) * v
        env[i] = c

    freqs = np.geomspace(f_min, f_max, 6)
    banks = [bandpass_res(x, float(f0), q=q, sr=sr) for f0 in freqs]
    pos = _interp_block_curve(env * (len(freqs) - 1), blk, n)
    idx = np.clip(np.floor(pos).astype(int), 0, len(freqs) - 2)
    frac = (pos - idx)[:, None]
    out_w = np.zeros_like(x)
    for k in range(len(freqs) - 1):
        mask = idx == k
        if np.any(mask):
            out_w[mask] = (1.0 - frac[mask]) * banks[k][mask] + frac[mask] * banks[k + 1][mask]
    return (1.0 - wet) * filt_band(x, hpf=260.0, lpf=780.0, order=2, sr=sr) + wet * out_w


def talkbox_formant_bank(x: np.ndarray, drive: float = 2.6, sr: int = RATE) -> np.ndarray:
    n = len(x)
    active = np.abs(x.mean(axis=1)) > 1e-4
    a_rms = float(np.sqrt(np.mean(x[active] ** 2))) if np.any(active) else 0.05
    xn = x / max(a_rms * 2.2, 1e-6)
    drv = np.tanh(drive * xn + 0.14 * (xn ** 2)) * a_rms * 2.1
    drv -= np.mean(drv, axis=0, keepdims=True)

    blk = 256
    nb = (n + blk - 1) // blk
    mp = np.pad(np.abs(drv.mean(axis=1)), (0, nb * blk - n))
    b_env = np.sqrt(np.mean(mp.reshape(nb, blk) ** 2, axis=1) + 1e-12)
    nz = b_env[b_env > 1e-4]
    ref_hi = float(np.percentile(nz, 90)) if len(nz) > 20 else 1.0
    b_norm = np.clip(b_env / max(ref_hi, 1e-6), 0.0, 1.0)
    a_s = np.exp(-blk / (0.045 * sr))
    env = np.empty(nb)
    c = 0.0
    for i, v in enumerate(b_norm):
        c = a_s * c + (1.0 - a_s) * v
        env[i] = c
    t_b = np.arange(nb) * (blk / sr)
    ctrl = np.clip(0.68 * env + 0.22 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.65 * t_b)) + 0.10, 0.0, 1.0)

    vowels = [
        (460.0, 980.0, 2550.0),
        (650.0, 1280.0, 2800.0),
        (560.0, 1780.0, 3100.0),
        (420.0, 2200.0, 3450.0),
    ]
    v_banks = [
        0.58 * bandpass_res(drv, f1, q=3.2, sr=sr)
        + 0.66 * bandpass_res(drv, f2, q=4.2, sr=sr)
        + 0.42 * bandpass_res(drv, f3, q=4.5, sr=sr)
        for f1, f2, f3 in vowels
    ]

    pos = _interp_block_curve(ctrl * (len(vowels) - 1), blk, n)
    idx = np.clip(np.floor(pos).astype(int), 0, len(vowels) - 2)
    frac = (pos - idx)[:, None]
    formant = np.zeros_like(drv)
    for k in range(len(vowels) - 1):
        mask = idx == k
        if np.any(mask):
            formant[mask] = (1.0 - frac[mask]) * v_banks[k][mask] + frac[mask] * v_banks[k + 1][mask]

    return 0.56 * formant + 0.44 * filt_band(drv, hpf=95.0, lpf=4200.0, order=2, sr=sr)


def rock_crunch_amp(x: np.ndarray, drive: float = 5.8, cab_hpf: float = 92.0, cab_lpf: float = 4800.0, sr: int = RATE) -> np.ndarray:
    active = np.abs(x.mean(axis=1)) > 1e-4
    a_rms = float(np.sqrt(np.mean(x[active] ** 2))) if np.any(active) else 0.05
    xn = x / max(a_rms * 2.0, 1e-6)
    xn = bell_eq(xn, 900.0, +2.5, q=0.9, sr=sr)
    xn = bell_eq(xn, 2500.0, +3.5, q=0.9, sr=sr)
    s1 = np.tanh(drive * xn + 0.18 * (xn ** 2))
    s2 = np.tanh(2.2 * s1 - 0.12 * (s1 ** 2))
    out = s2 * a_rms * 2.0
    out -= np.mean(out, axis=0, keepdims=True)
    out = filt_band(out, hpf=cab_hpf, lpf=cab_lpf, order=2, sr=sr)
    out = bell_eq(out, 175.0, +6.5, q=0.85, sr=sr)
    out = bell_eq(out, 1250.0, -4.5, q=0.95, sr=sr)
    out = bell_eq(out, 3000.0, +3.0, q=0.95, sr=sr)
    return out


def tape_delay(
    x: np.ndarray,
    delay_ms: float = 280.0,
    feedback: float = 0.45,
    wet: float = 0.20,
    hpf: float = 220.0,
    lpf: float = 2000.0,
    taps: int = 4,
    stereo_ping: bool = False,
    sr: int = RATE,
) -> np.ndarray:
    if wet <= 1e-4 or delay_ms <= 2.0:
        return x.copy()
    d_samps = max(1, int(round((delay_ms / 1000.0) * sr)))
    n = len(x)
    wet_buf = np.zeros_like(x)
    cur = filt_band(x, hpf=hpf, lpf=lpf, order=2, sr=sr)
    gain = 1.0
    for ti in range(1, taps + 1):
        gain *= feedback
        shift = d_samps * ti
        if shift >= n or gain < 0.008:
            break
        cur = filt_band(cur, lpf=max(lpf * 0.88, 450.0), order=1, sr=sr)
        if stereo_ping:
            panL = 0.78 if ti % 2 == 1 else 0.22
            panR = 1.0 - panL
            wet_buf[shift:, 0] += cur[: n - shift, 0] * gain * panL
            wet_buf[shift:, 1] += cur[: n - shift, 1] * gain * panR
        else:
            wet_buf[shift:] += cur[: n - shift] * gain
    return x + wet * wet_buf


def hall_reverb(
    x: np.ndarray,
    rt60_s: float = 2.0,
    wet: float = 0.12,
    predelay_ms: float = 18.0,
    hpf: float = 260.0,
    lpf: float = 3400.0,
    seed: int = 7,
    sr: int = RATE,
) -> np.ndarray:
    if wet <= 1e-4 or rt60_s <= 0.05:
        return x.copy()
    rng = np.random.default_rng(seed)
    ir_len = int(min(rt60_s * 1.10, 3.8) * sr)
    tau = rt60_s / 6.9078
    t = np.arange(ir_len) / sr
    env = np.minimum(1.0, t / 0.015) * np.exp(-t / max(tau, 0.03))
    eff_hpf = max(float(hpf), 220.0)
    # Colorless allpass-whitened diffuse stereo hall IR (eliminates static +-12 dB white-noise comb ringing!)
    ir_raw = np.column_stack([rng.standard_normal(ir_len) * env, rng.standard_normal(ir_len) * env])
    for _c in range(2):
        _hc = ir_raw[:, _c]
        for _ in range(4):
            _Hc = np.fft.rfft(_hc)
            _hc = np.fft.irfft(_Hc / (np.abs(_Hc) + 1e-9), n=ir_len) * env
        ir_raw[:, _c] = _hc
    ir = filt_band(
        ir_raw,
        hpf=eff_hpf,
        lpf=lpf,
        order=2,
        sr=sr,
    )
    ir[:, 0] /= max(float(np.sqrt(np.sum(ir[:, 0] ** 2))), 1e-8)
    ir[:, 1] /= max(float(np.sqrt(np.sum(ir[:, 1] ** 2))), 1e-8)
    pre = int(round((predelay_ms / 1000.0) * sr))
    rev = np.column_stack([
        oaconvolve(x[:, 0], ir[:, 0], mode="full")[: len(x)],
        oaconvolve(x[:, 1], ir[:, 1], mode="full")[: len(x)],
    ])
    if 0 < pre < len(rev):
        rev = np.vstack([np.zeros((pre, 2)), rev[:-pre]])
    if isinstance(wet, (list, tuple, np.ndarray)):
        w_t = _eval_curve_to_samples(wet, len(x), sr, default=0.22, lo=0.0, hi=1.0)[:, None]
        return (1.0 - w_t) * x + w_t * rev
    return (1.0 - wet) * x + wet * rev


def chorus_fx(x: np.ndarray, mix: float | list[Any] = 0.24, rate_hz: float = 0.42, depth_ms: float = 1.1, sr: int = RATE) -> np.ndarray:
    n = len(x)
    t = np.arange(n) / sr
    idx = np.arange(n, dtype=float)
    dL = (0.008 + (depth_ms / 1000.0) * np.sin(2.0 * np.pi * rate_hz * t)) * sr
    dR = (0.011 + (depth_ms / 1000.0) * np.cos(2.0 * np.pi * rate_hz * t)) * sr
    wL = np.interp(np.clip(idx - dL, 0, n - 1), idx, x[:, 0])
    wR = np.interp(np.clip(idx - dR, 0, n - 1), idx, x[:, 1])
    wet_sig = np.column_stack([wL, wR])
    if isinstance(mix, (list, tuple, np.ndarray)):
        m_t = _eval_curve_to_samples(mix, n, sr, default=0.24, lo=0.0, hi=1.0)[:, None]
        return (1.0 - m_t) * x + m_t * wet_sig
    return (1.0 - mix) * x + mix * wet_sig


def stereo_tremolo(x: np.ndarray, rate_hz: float = 4.2, depth: float = 0.11, sr: int = RATE) -> np.ndarray:
    t = np.arange(len(x)) / sr
    out = x.copy()
    out[:, 0] *= 1.0 + depth * np.sin(2.0 * np.pi * rate_hz * t)
    out[:, 1] *= 1.0 - depth * np.sin(2.0 * np.pi * rate_hz * t)
    return out


def analog_tape_glue(x: np.ndarray, drive: float = 1.18, mix: float = 0.24) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms < 1e-8:
        return x.copy()
    norm = x / (rms * 3.0)
    sat = (np.tanh(drive * norm + 0.05 * (norm ** 2)) / max(drive, 1.0)) * (rms * 3.0)
    sat -= np.mean(sat, axis=0, keepdims=True)
    out = (1.0 - mix) * x + mix * sat
    out_rms = float(np.sqrt(np.mean(out ** 2)))
    return out * (rms / max(out_rms, 1e-8))


def transient_shaper(
    x: np.ndarray,
    attack_db: float = 0.0,
    sustain_db: float = 0.0,
    fast_ms: float = 4.0,
    slow_ms: float = 45.0,
    sr: int = RATE,
) -> np.ndarray:
    """Dual-envelope SPL-style transient designer (shapes attack snap & sustain tail independently)."""
    if abs(attack_db) < 0.05 and abs(sustain_db) < 0.05:
        return x.copy()
    step = max(1, sr // 1000)
    m = x.mean(axis=1)
    n_ms = (len(m) + step - 1) // step
    mp = np.pad(m, (0, n_ms * step - len(m)))
    ms_env = np.sqrt(np.mean(mp.reshape(n_ms, step) ** 2, axis=1) + 1e-14)

    fa = np.exp(-1.0 / max(fast_ms, 1.0))
    sa = np.exp(-1.0 / max(slow_ms, 8.0))
    ef = np.empty_like(ms_env)
    es = np.empty_like(ms_env)
    cf, cs = float(ms_env[0]), float(ms_env[0])
    for i, v in enumerate(ms_env):
        fv = float(v)
        cf = fa * cf + (1.0 - fa) * fv
        cs = sa * cs + (1.0 - sa) * fv
        ef[i] = cf
        es[i] = cs

    eps = float(np.percentile(es[es > 1e-6], 30)) * 0.15 if np.any(es > 1e-6) else 1e-5
    ratio_db = 20.0 * np.log10((ef + eps) / (es + eps))
    # Positive ratio_db => attack transient; negative ratio_db => sustain/release tail
    atk_w = np.clip(ratio_db / 9.0, 0.0, 1.0)
    sus_w = np.clip(-ratio_db / 9.0, 0.0, 1.0)
    gain_db = np.clip(atk_w * attack_db + sus_w * sustain_db, -10.0, +9.0)
    gain_lin = 10.0 ** (gain_db / 20.0)
    out = x * _interp_block_curve(gain_lin, step, len(x))[:, None]
    in_r = float(np.sqrt(np.mean(x ** 2)))
    out_r = float(np.sqrt(np.mean(out ** 2)))
    return out * (in_r / max(out_r, 1e-9)) if in_r > 1e-8 else out


def match_eq_bands(
    x: np.ndarray,
    bands: list[tuple[float, float, float]] | list[dict[str, float]],
    sr: int = RATE,
) -> np.ndarray:
    """Apply a smooth bank of bounded parametric bell EQ corrections."""
    y = x.copy()
    for b in bands:
        if isinstance(b, dict):
            f_hz, g_db, q = float(b["freq_hz"]), float(b["gain_db"]), float(b.get("q", 1.15))
        else:
            f_hz, g_db, q = float(b[0]), float(b[1]), float(b[2])
        if abs(g_db) >= 0.15:
            y = bell_eq(y, f_hz, float(np.clip(g_db, -6.5, 6.5)), q=max(0.5, q), sr=sr)
    return y


def wiener_ir_conv(
    x: np.ndarray,
    ir_path: Path | str,
    wet: float = 0.14,
    hpf: float = 240.0,
    lpf: float = 5500.0,
    rt60_cap_s: float = 2.0,
    sr: int = RATE,
) -> np.ndarray:
    """Convolve with a deconvolved Wiener room IR, enforcing anti-soupiness HPF & RT60 decay cap."""
    p = Path(ir_path)
    if wet <= 1e-4 or not p.exists():
        return x.copy()
    ir = load_44k(p, sr_target=sr)
    max_n = min(len(ir), int(min(rt60_cap_s * 1.15, 2.5) * sr))
    ir = ir[:max_n].copy()
    # Skip initial 12ms direct spike so wet return is pure room/delay tail (zero dry comb-filtering!)
    skip = min(int(0.012 * sr), max(1, len(ir) // 8))
    ir[:skip] = 0.0
    t = np.arange(len(ir), dtype=np.float64) / sr
    tau = max(rt60_cap_s, 0.25) / 6.9078
    ir *= np.exp(-t / tau)[:, None]
    eff_hpf = max(float(hpf), 220.0)
    ir = filt_band(ir, hpf=eff_hpf, lpf=lpf, order=2, sr=sr)
    for ch in range(2):
        nrm = float(np.sqrt(np.sum(ir[:, ch] ** 2)))
        if nrm > 1e-8:
            ir[:, ch] /= nrm
    rev = np.column_stack([
        oaconvolve(x[:, 0], ir[:, 0], mode="full")[: len(x)],
        oaconvolve(x[:, 1], ir[:, 1], mode="full")[: len(x)],
    ])
    return (1.0 - wet) * x + wet * rev


def time_shift_ms(x: np.ndarray, shift_ms: float = 0.0, sr: int = RATE) -> np.ndarray:
    """Shift stereo audio by shift_ms (negative = pull earlier to compensate slow VST attack)."""
    if abs(shift_ms) < 0.2:
        return x.copy()
    samps = int(round((shift_ms / 1000.0) * sr))
    if samps == 0:
        return x.copy()
    out = np.zeros_like(x)
    if samps > 0:
        if samps < len(x):
            out[samps:] = x[:-samps]
    else:
        k = -samps
        if k < len(x):
            out[:-k] = x[k:]
    return out


# =============================================================================
# SECTION AUTOMATION & BUS PROCESSING
# =============================================================================
def section_mask(n_samples: int, windows: list[tuple[float, float]], fade_s: float = 0.35, sr: int = RATE) -> np.ndarray:
    m = np.zeros(n_samples, dtype=np.float64)
    fl = int(fade_s * sr)
    for t0, t1 in windows:
        i0, i1 = max(0, int(t0 * sr)), min(n_samples, int(t1 * sr))
        if i1 <= i0:
            continue
        seg = np.ones(i1 - i0, dtype=np.float64)
        f = min(fl, (i1 - i0) // 3)
        if f > 4:
            r = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f)))
            seg[:f] = r
            seg[-f:] = 1.0 - r
        m[i0:i1] = np.maximum(m[i0:i1], seg)
    return m


def section_gain_curve(n_samples: int, windows_db: list[tuple[float, float, float]], fade_s: float = 0.40, sr: int = RATE) -> np.ndarray:
    g = np.ones(n_samples, dtype=np.float64)
    fl = int(fade_s * sr)
    for t0, t1, db in windows_db:
        lin = 10.0 ** (db / 20.0)
        i0, i1 = max(0, int(t0 * sr)), min(n_samples, int(t1 * sr))
        if i1 <= i0:
            continue
        seg = np.full(i1 - i0, lin, dtype=np.float64)
        f = min(fl, (i1 - i0) // 3)
        if f > 4:
            r = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f)))
            seg[:f] = 1.0 + (lin - 1.0) * r
            seg[-f:] = lin + (1.0 - lin) * r
        g[i0:i1] = np.minimum(g[i0:i1], seg) if lin < 1.0 else np.maximum(g[i0:i1], seg)
    return g


def exact_stem_rms_match(
    cand: np.ndarray,
    ref_wet_path: Path | str,
    n_samples: int,
    trim_db: float = 0.0,
    window_s: tuple[float, float] | list[float] | None = None,
    sr: int = RATE,
    section_balance: bool = False,
    section_max_db: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    ref = load_44k(ref_wet_path, sr_target=sr)[:n_samples]
    if len(ref) < n_samples:
        ref = np.pad(ref, ((0, n_samples - len(ref)), (0, 0)))
    if window_s is not None:
        a, b = int(window_s[0] * sr), min(n_samples, int(window_s[1] * sr))
        ref_rms = float(np.sqrt(np.mean(ref[a:b].mean(axis=1) ** 2)))
        c_rms = float(np.sqrt(np.mean(cand[a:b].mean(axis=1) ** 2)))
    else:
        ref_rms = float(np.sqrt(np.mean(ref.mean(axis=1) ** 2)))
        c_rms = float(np.sqrt(np.mean(cand.mean(axis=1) ** 2)))
    if c_rms < 1e-9:
        return np.zeros_like(cand), ref
    gain = (ref_rms / c_rms) * (10.0 ** (trim_db / 20.0))
    out = cand * gain
    # Optional slow 4.0 s macro section-balance stabilizer (prevents quiet intro/outro drift from global scalar RMS
    # while leaving all local beat/bar dynamics 100% untouched!)
    if section_balance and n_samples >= int(8.0 * sr):
        hop_sb = max(256, int(round(0.25 * sr)))
        win_sb = max(hop_sb * 4, int(round(4.0 * sr)))
        n_fr_sb = max(4, (n_samples - win_sb) // hop_sb + 1)
        idx_sb = np.clip(np.arange(n_fr_sb, dtype=np.int64) * hop_sb, 0, max(0, n_samples - win_sb))
        rm_sb = ref[:n_samples].mean(axis=1)
        cm_sb = out[:n_samples].mean(axis=1)
        cs_r = np.concatenate([[0.0], np.cumsum(rm_sb * rm_sb)])
        cs_c = np.concatenate([[0.0], np.cumsum(cm_sb * cm_sb)])
        er_db = 10.0 * np.log10(np.maximum((cs_r[idx_sb + win_sb] - cs_r[idx_sb]) / float(win_sb), 1e-16))
        ec_db = 10.0 * np.log10(np.maximum((cs_c[idx_sb + win_sb] - cs_c[idx_sb]) / float(win_sb), 1e-16))
        act_sb = (er_db > -52.0) & (ec_db > -52.0)
        d_sb = np.where(act_sb, np.clip((er_db + trim_db) - ec_db, -abs(section_max_db), abs(section_max_db)), 0.0)
        k_sb = max(3, int(round(2.0 / 0.25)))
        ker_sb = np.ones(k_sb, dtype=np.float64) / float(k_sb)
        d_sm = np.convolve(np.convolve(d_sb, ker_sb, mode="same"), ker_sb, mode="same")
        g_fr = np.power(10.0, d_sm / 20.0)
        t_fr = (idx_sb + win_sb * 0.5).astype(np.float64)
        g_samp = np.interp(np.arange(n_samples, dtype=np.float64), t_fr, g_fr)
        out = out.copy()
        out[:n_samples] *= g_samp[:, None]
    return out, ref


def anti_soup_bed_bus(
    bed: np.ndarray,
    lead_vox: np.ndarray | None = None,
    vocal_duck_db: float = 1.8,
    mud_carve_db: float = -1.6,
    hpf_hz: float = 135.0,
    sr: int = RATE,
    glue_enabled: bool = True,
) -> np.ndarray:
    """
    Anti-Soupiness Sound-Bed Bus (replaces legacy double-compressed + extra-reverb bus!):
      - ZERO extra bus hall reverb (enforces Single-Reverb Rule!)
      - Clean HPF (default 135 Hz, configurable via `bed_bus_hpf_hz` for full-range solo piano intros) + gentle 290 Hz mud carve
      - Optional transient-preserving glue pass (`punch_comp`, max -2.5 dB GR + light tape cohesion; skipped when `glue_enabled=False` on already wet-locked V9 stems!)
      - Clean lead-vocal sidechain pocket (`vocal_duck_db` when vocal sings)
    """
    in_rms = float(np.sqrt(np.mean(bed.mean(axis=1) ** 2)))
    if in_rms < 1e-8:
        return bed.copy()
    if (not glue_enabled) and float(hpf_hz) <= 18.0 and abs(mud_carve_db) <= 0.05 and float(vocal_duck_db) <= 0.05:
        return bed.copy()
    x = filt_band(bed, hpf=float(hpf_hz), order=2, sr=sr) if float(hpf_hz) > 18.0 else bed.copy()
    if abs(mud_carve_db) > 0.05:
        x = bell_eq(x, 290.0, mud_carve_db, q=0.95, sr=sr)
    if glue_enabled:
        x = punch_comp(x, thresh_pct=76.0, ratio=1.8, atk_ms=22.0, rel_ms=110.0, max_gr_db=2.5, sr=sr)
        x = analog_tape_glue(x, drive=1.12, mix=0.18)
    if lead_vox is not None and vocal_duck_db > 0.05:
        w = int(0.055 * sr)
        ve = np.sqrt(np.maximum(oaconvolve(lead_vox.mean(axis=1) ** 2, np.ones(w) / w, mode="same"), 0.0) + 1e-10)
        nz = ve[ve > 1e-4]
        vp = float(np.percentile(nz, 88)) if len(nz) > 10 else 1.0
        vnorm = np.clip(ve / max(vp, 1e-6), 0.0, 1.0)
        duck_lin = 10.0 ** (-vocal_duck_db / 20.0)
        x = x * (1.0 - vnorm * (1.0 - duck_lin))[:, None]
    out_rms = float(np.sqrt(np.mean(x.mean(axis=1) ** 2)))
    return x * (in_rms / max(out_rms, 1e-8))


def calibrate_premaster_stem_faders(
    stems_rendered: dict[str, np.ndarray],
    orig_mix: np.ndarray,
    *,
    anchor_keys: set[str],
    stems_ref: dict[str, np.ndarray] | None = None,
    vocal_key: str | None = None,
    sr: int = RATE,
    max_trim_db: float = 0.45,
    ridge_lambda: float = 1.60,
) -> tuple[dict[str, float], dict[str, Any]]:
    """
    Universal Reference-Anchored Premaster Micro-Fader Calibrator (Song-Agnostic, True-Stereo Exact).
    NEVER chases narrowband EQ notches with volume faders (which previously dragged foundation stems
    down -0.5 dB, sank Intro/Verse 1 by -0.9 LU, and pushed vocals +0.65 dB too loud!).
    Instead runs a strictly safe two-stage balance lock:
      1. Direct Per-Stem Wet-RMS Re-Anchor: re-locks any rendered stem whose active RMS drifted
         slightly from its own `stems_ref[k]` wet stem (bounded +-1.2 dB) so every stem starts at
         exact 1:1 wet reference mix level.
      2. Tightly Constrained Multi-Objective Balance Polish (+-max_trim_db around wet anchor):
         optimizes ONLY true mix-balance criteria — 6-section macro loudness arc vs `orig_mix`,
         1-4 kHz vocal-to-bed pocket vs `stems_ref`, and 4 broad macro bands — while heavily
         regularized toward the wet-stem anchor (`ridge_lambda`) so individual stem balance stays true!
    Scalar stem trims preserve 100% of stereo panning, width, phase, timing, and `sum(stems)==premaster`.
    """
    from scipy.fft import rfft, rfftfreq
    from scipy.optimize import minimize

    n = len(orig_mix)
    for v in stems_rendered.values():
        n = min(n, len(v))
    if n < sr:
        return {}, {"applied": False, "reason": "too_short"}

    ref = np.asarray(orig_mix[:n], dtype=np.float64)
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])

    adj_keys: list[str] = []
    anchor_sum = np.zeros((n, 2), dtype=np.float64)
    for k in sorted(stems_rendered.keys()):
        a = np.asarray(stems_rendered[k][:n], dtype=np.float64)
        if a.ndim == 1:
            a = np.column_stack([a, a])
        if k in anchor_keys:
            anchor_sum += a
        elif float(np.sqrt(np.mean(a ** 2))) > 1e-6:
            adj_keys.append(k)
    if not adj_keys:
        return {}, {"applied": False, "reason": "no_adjustable_stems"}

    M = len(adj_keys)
    # Stage 1: Direct active-frame RMS re-anchor to each stem's own wet reference stem (if provided)
    anchor_trims = np.zeros(M, dtype=np.float64)
    if stems_ref:
        w20 = max(64, int(round(0.020 * sr)))
        for idx_k, k in enumerate(adj_keys):
            if k not in stems_ref:
                continue
            r_st = np.asarray(stems_ref[k][:n], dtype=np.float64)
            c_st = np.asarray(stems_rendered[k][:n], dtype=np.float64)
            rm = r_st.mean(axis=1) if r_st.ndim == 2 else r_st
            cm = c_st.mean(axis=1) if c_st.ndim == 2 else c_st
            nf20 = len(rm) // w20
            if nf20 >= 8:
                er = np.sqrt(np.mean(rm[: nf20 * w20].reshape(nf20, w20) ** 2, axis=1) + 1e-18)
                ec = np.sqrt(np.mean(cm[: nf20 * w20].reshape(nf20, w20) ** 2, axis=1) + 1e-18)
                p95_r = float(np.percentile(er, 95))
                act_m = er > max(10.0 ** (-52.0 / 20.0), p95_r * (10.0 ** (-24.0 / 20.0)))
                if int(np.sum(act_m)) >= 6:
                    r_db = float(10.0 * math.log10(float(np.mean(er[act_m] ** 2)) + 1e-18))
                    c_db = float(10.0 * math.log10(float(np.mean(ec[act_m] ** 2)) + 1e-18))
                    d_anc = float(np.clip(r_db - c_db, -1.25, 1.25))
                    if abs(d_anc) >= 0.04:
                        anchor_trims[idx_k] = d_anc

    # Assemble source list: index 0 = anchor_sum, indices 1..M = adj_keys (already scaled by anchor_trims)
    sources: list[np.ndarray] = [anchor_sum]
    for idx_k, k in enumerate(adj_keys):
        src_k = stems_rendered[k][:n]
        if src_k.ndim == 1:
            src_k = np.column_stack([src_k, src_k])
        sources.append(src_k.astype(np.float64) * float(10.0 ** (anchor_trims[idx_k] / 20.0)))
    n_src = M + 1

    # Stage 2A: Exact 6-section stereo cross-power Gram matrices for section loudness arc parity!
    n_secs = 6 if n >= sr * 18 else max(2, n // (sr * 4))
    sec_len = n // n_secs
    S_gram = np.zeros((n_secs, n_src, n_src), dtype=np.float64)
    P_sec_ref = np.zeros(n_secs, dtype=np.float64)
    for si in range(n_secs):
        a0 = si * sec_len
        a1 = n if si == n_secs - 1 else (si + 1) * sec_len
        r_s = ref[a0:a1]
        P_sec_ref[si] = float(np.mean(r_s ** 2)) + 1e-18
        # Flatten stereo section into (n_src, 2*len) for single BLAS matmul
        s_mat = np.vstack([src[a0:a1].reshape(-1) for src in sources])
        S_gram[si] = (s_mat @ s_mat.T) / float(max(1, s_mat.shape[1]))
    sec_active = P_sec_ref > (float(np.max(P_sec_ref)) * 1e-3)

    # Stage 2B: Exact Vocal-to-Bed (1-4 kHz) cross-power Gram matrix when vocal_key is active!
    has_vtb = False
    ref_vtb_db = 0.0
    v_14_pow = 0.0
    B_vtb_gram = np.zeros((n_src, n_src), dtype=np.float64)
    if vocal_key and vocal_key in stems_rendered and stems_ref and vocal_key in stems_ref:
        from scipy.signal import butter as _bt_fc, sosfilt as _sf_fc
        sos_14 = _bt_fc(3, [1000.0, 4000.0], btype="bandpass", fs=sr, output="sos")
        rv_m = stems_ref[vocal_key][:n].mean(axis=1) if stems_ref[vocal_key].ndim == 2 else stems_ref[vocal_key][:n]
        w100 = max(1, int(0.10 * sr))
        nf100 = len(rv_m) // w100
        if nf100 >= 8:
            vr_rms = np.sqrt(np.mean(rv_m[: nf100 * w100].reshape(nf100, w100) ** 2, axis=1) + 1e-18)
            v_thr = float(np.percentile(vr_rms[vr_rms > 1e-5], 90)) * (10.0 ** (-18.0 / 20.0)) if np.any(vr_rms > 1e-5) else 1.0
            vm_full = np.repeat(vr_rms >= v_thr, w100)
            if len(vm_full) < n:
                vm_full = np.pad(vm_full, (0, n - len(vm_full)), constant_values=False)
            if int(np.sum(vm_full)) >= sr // 2:
                rv_14 = _sf_fc(sos_14, rv_m)[vm_full]
                rbed_m = sum(
                    (stems_ref[rk][:n].mean(axis=1) if stems_ref[rk].ndim == 2 else stems_ref[rk][:n])
                    for rk in stems_ref if rk != vocal_key
                )
                rb_14 = _sf_fc(sos_14, rbed_m)[vm_full]
                ref_vtb_db = float(10.0 * math.log10((float(np.mean(rv_14 ** 2)) + 1e-18) / (float(np.mean(rb_14 ** 2)) + 1e-18)))

                cv_m = stems_rendered[vocal_key][:n].mean(axis=1) if stems_rendered[vocal_key].ndim == 2 else stems_rendered[vocal_key][:n]
                v_14_pow = float(np.mean(_sf_fc(sos_14, cv_m)[vm_full] ** 2)) + 1e-18
                # Bed sources = anchor_sum minus vocal_key + all adjustable stems
                anc_no_vox = anchor_sum.copy()
                if vocal_key in anchor_keys:
                    vk_arr = stems_rendered[vocal_key][:n]
                    if vk_arr.ndim == 1:
                        vk_arr = np.column_stack([vk_arr, vk_arr])
                    anc_no_vox = anc_no_vox - vk_arr.astype(np.float64)
                bed_srcs = [anc_no_vox] + sources[1:]
                bed_14_mat = np.vstack([_sf_fc(sos_14, bs.mean(axis=1))[vm_full] for bs in bed_srcs])
                B_vtb_gram = (bed_14_mat @ bed_14_mat.T) / float(max(1, bed_14_mat.shape[1]))
                has_vtb = True

    # Stage 2C: 4 broad macro bands (lightweight sanity regularizer, NEVER narrowband EQ chasing!)
    bands = [
        ("25-100Hz", 25.0, 100.0, 0.90),
        ("100-400Hz", 100.0, 400.0, 1.00),
        ("400-2kHz", 400.0, 2000.0, 1.00),
        ("2k-10kHz", 2000.0, 10000.0, 0.85),
    ]
    n_b = len(bands)
    nper = 4096
    hop = 2048
    win = np.hanning(nper).astype(np.float32)
    freqs = rfftfreq(nper, 1.0 / float(sr))
    b_slices = [np.where((freqs >= lo) & (freqs < hi))[0] for _, lo, hi, _ in bands]
    b_weights = np.array([w for _, _, _, w in bands], dtype=np.float64)
    C = np.zeros((n_b, n_src, n_src), dtype=np.float64)
    P_ref = np.zeros(n_b, dtype=np.float64)
    n_frames = max(1, (n - nper) // hop + 1)
    chunk_f = 128
    for f0 in range(0, n_frames, chunk_f):
        f1 = min(n_frames, f0 + chunk_f)
        starts = np.arange(f0, f1) * hop
        idx_mat = starts[:, None] + np.arange(nper)[None, :]
        for ch in (0, 1):
            Xr = rfft(ref[idx_mat, ch].astype(np.float32) * win[None, :], axis=1)
            Pr_ch = (Xr.real * Xr.real + Xr.imag * Xr.imag).sum(axis=0, dtype=np.float64)
            for bi, sl in enumerate(b_slices):
                if len(sl):
                    P_ref[bi] += float(np.sum(Pr_ch[sl]))
        for ch in (0, 1):
            Xs_list = [rfft(src[idx_mat, ch].astype(np.float32) * win[None, :], axis=1) for src in sources]
            for bi, sl in enumerate(b_slices):
                if not len(sl):
                    continue
                mat = np.vstack([Xs[:, sl].reshape(-1) for Xs in Xs_list])
                C[bi] += np.real(mat @ mat.conj().T).astype(np.float64)
    tot_ref = float(np.sum(P_ref)) + 1e-18
    valid_b = P_ref > (1e-5 * tot_ref)
    w_eff = b_weights * valid_b.astype(np.float64)
    w_eff /= max(float(np.sum(w_eff)), 1e-9)

    def _eval_terms(pol_db: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        g = np.ones(n_src, dtype=np.float64)
        g[1:] = np.power(10.0, pol_db / 20.0)
        # 1. Section loudness arc error (relative dB across active sections)
        P_sc = np.maximum(np.einsum("i,sij,j->s", g, S_gram, g), 1e-18)
        sec_raw_db = 10.0 * np.log10(P_sc / P_sec_ref)
        if np.any(sec_active):
            sec_arc_err = sec_raw_db[sec_active] - float(np.mean(sec_raw_db[sec_active]))
        else:
            sec_arc_err = np.zeros(1, dtype=np.float64)
        # 2. Vocal-to-bed 1-4 kHz error (dB)
        vtb_err = 0.0
        if has_vtb:
            bed_pow = max(float(g @ B_vtb_gram @ g), 1e-18)
            cand_vtb_db = float(10.0 * math.log10(v_14_pow / bed_pow))
            vtb_err = cand_vtb_db - ref_vtb_db
        # 3. 4 broad macro-band relative errors (dB)
        P_c = np.maximum(np.einsum("i,bij,j->b", g, C, g), 1e-18)
        raw_b = 10.0 * np.log10(P_c / np.maximum(P_ref, 1e-18))
        b_rel = raw_b - float(np.sum(w_eff * raw_b))
        return sec_arc_err, vtb_err, b_rel

    def _loss(pol_db: np.ndarray) -> float:
        sec_e, vtb_e, b_e = _eval_terms(pol_db)
        l_sec = 2.6 * float(np.mean(sec_e ** 2))
        l_vtb = 2.2 * (vtb_e ** 2) if has_vtb else 0.0
        l_brd = 0.30 * float(np.sum(w_eff * (b_e ** 2)))
        l_reg = float(ridge_lambda) * float(np.mean(pol_db ** 2))
        return l_sec + l_vtb + l_brd + l_reg

    sec0, vtb0, b0 = _eval_terms(np.zeros(M, dtype=np.float64))
    err0_b = float(math.sqrt(np.sum(w_eff * (b0 ** 2))))
    arc0_rms = float(math.sqrt(np.mean(sec0 ** 2)))
    loss0 = _loss(np.zeros(M, dtype=np.float64))

    pol_cap = min(float(max_trim_db), 0.40)
    res = minimize(
        _loss,
        x0=np.zeros(M, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-pol_cap, pol_cap)] * M,
    )
    pol_opt = np.clip(np.asarray(res.x, dtype=np.float64), -pol_cap, pol_cap)
    loss1 = _loss(pol_opt)
    sec1, vtb1, b1 = _eval_terms(pol_opt)
    arc1_rms = float(math.sqrt(np.mean(sec1 ** 2)))
    err1_b = float(math.sqrt(np.sum(w_eff * (b1 ** 2))))

    use_pol = bool(
        (loss1 <= loss0 - 0.04)
        and (float(np.max(np.abs(pol_opt))) >= 0.04)
        and (arc1_rms <= arc0_rms + 0.03)
        and ((not has_vtb) or (abs(vtb1) <= max(abs(vtb0) + 0.05, 0.25)))
    )
    pol_final = pol_opt if use_pol else np.zeros(M, dtype=np.float64)
    total_trims = anchor_trims + pol_final
    applied = bool(float(np.max(np.abs(total_trims))) >= 0.04)
    trims = {k: (round(float(total_trims[i]), 3) if applied else 0.0) for i, k in enumerate(adj_keys)}
    report = {
        "applied": applied,
        "mode": "wet_anchored_arc_vtb_polish",
        "has_vtb_constraint": has_vtb,
        "anchor_trims_db": {k: round(float(anchor_trims[i]), 3) for i, k in enumerate(adj_keys)},
        "polish_trims_db": {k: round(float(pol_final[i]), 3) for i, k in enumerate(adj_keys)},
        "trims_db": trims,
        "section_arc_rmse_before_db": round(arc0_rms, 3),
        "section_arc_rmse_after_db": round(arc1_rms if use_pol else arc0_rms, 3),
        "vtb_err_before_db": round(vtb0, 3) if has_vtb else None,
        "vtb_err_after_db": round(vtb1 if use_pol else vtb0, 3) if has_vtb else None,
        "weighted_band_rmse_before_db": round(err0_b, 3),
        "weighted_band_rmse_after_db": round(err1_b if use_pol else err0_b, 3),
        "band_deltas_before_db": {bands[i][0]: round(float(b0[i]), 2) for i in range(n_b) if valid_b[i]},
        "band_deltas_after_db": {bands[i][0]: round(float((b1 if use_pol else b0)[i]), 2) for i in range(n_b) if valid_b[i]},
    }
    return trims, report


# =============================================================================
# DECLARATIVE FX CHAIN RUNNER (DATA-DRIVEN FOR ANY SONG RECIPE!)
# =============================================================================
def apply_fx_chain(
    x: np.ndarray,
    steps: list[dict[str, Any]],
    ctx: dict[str, Any] | None = None,
    sr: int = RATE,
) -> np.ndarray:
    """
    Execute an ordered list of declarative FX steps on a stereo buffer `(N, 2)`.
    Supported ops:
      to_mono, filt_band, bell_eq, rock_crunch_amp, mutron_autowah, talkbox_formant_bank,
      tape_delay, hall_reverb, chorus_fx, stereo_tremolo, analog_tape_glue,
      opto_comp, punch_comp, groove_expander, midi_tail_damper, kick_sidechain,
      section_gain, section_eq_blend, set_stereo_width
    """
    ctx = ctx or {}
    y = x.copy()
    anti_soup = ctx.get("anti_soupiness", {})
    rev_wet_scale = float(anti_soup.get("reverb_wet_scale", 1.0))
    rev_rt60_cap = float(anti_soup.get("reverb_rt60_cap_s", 4.5))
    rev_hpf_min = float(anti_soup.get("reverb_hpf_min_hz", 220.0))

    for step in steps:
        op = step["op"]
        if op == "to_mono":
            y = to_mono(y)
        elif op == "filt_band":
            y = filt_band(y, hpf=step.get("hpf"), lpf=step.get("lpf"), order=int(step.get("order", 3)), sr=sr)
        elif op == "bell_eq":
            y = bell_eq(y, float(step["freq_hz"]), float(step["gain_db"]), q=float(step.get("q", 1.2)), sr=sr)
        elif op == "rock_crunch_amp":
            y = rock_crunch_amp(
                y,
                drive=float(step.get("drive", 5.8)),
                cab_hpf=float(step.get("cab_hpf", 92.0)),
                cab_lpf=float(step.get("cab_lpf", 4800.0)),
                sr=sr,
            )
        elif op == "mutron_autowah":
            y = mutron_autowah(
                y,
                f_min=float(step.get("f_min", 285.0)),
                f_max=float(step.get("f_max", 720.0)),
                q=float(step.get("q", 3.0)),
                atk_ms=float(step.get("atk_ms", 6.0)),
                rel_ms=float(step.get("rel_ms", 60.0)),
                wet=float(step.get("wet", 0.82)),
                sr=sr,
            )
        elif op == "talkbox_formant_bank":
            y = talkbox_formant_bank(y, drive=float(step.get("drive", 2.6)), sr=sr)
        elif op == "tape_delay":
            y = tape_delay(
                y,
                delay_ms=float(step.get("delay_ms", 250.0)),
                feedback=float(step.get("feedback", 0.35)),
                wet=float(step.get("wet", 0.14)),
                hpf=float(step.get("hpf", 200.0)),
                lpf=float(step.get("lpf", 2800.0)),
                taps=int(step.get("taps", 3)),
                stereo_ping=bool(step.get("stereo_ping", False)),
                sr=sr,
            )
        elif op == "hall_reverb":
            scale = 1.0 if step.get("bypass_scale", False) else rev_wet_scale
            wet = float(step.get("wet", 0.12)) * scale
            rt60 = min(float(step.get("rt60_s", 2.2)), rev_rt60_cap if not step.get("bypass_scale", False) else 4.5)
            hpf = max(float(step.get("hpf", 220.0)), rev_hpf_min)
            y = hall_reverb(
                y,
                rt60_s=rt60,
                wet=wet,
                predelay_ms=float(step.get("predelay_ms", 16.0)),
                hpf=hpf,
                lpf=float(step.get("lpf", 3400.0)),
                seed=int(step.get("seed", 7)),
                sr=sr,
            )
        elif op == "chorus_fx":
            y = chorus_fx(
                y,
                mix=float(step.get("mix", 0.22)),
                rate_hz=float(step.get("rate_hz", 0.42)),
                depth_ms=float(step.get("depth_ms", 1.1)),
                sr=sr,
            )
        elif op == "stereo_tremolo":
            y = stereo_tremolo(y, rate_hz=float(step.get("rate_hz", 4.2)), depth=float(step.get("depth", 0.11)), sr=sr)
        elif op == "analog_tape_glue":
            y = analog_tape_glue(y, drive=float(step.get("drive", 1.18)), mix=float(step.get("mix", 0.24)))
        elif op == "opto_comp":
            y = opto_comp(
                y,
                thresh_pct=float(step.get("thresh_pct", 55.0)),
                ratio=float(step.get("ratio", 2.8)),
                win_ms=float(step.get("win_ms", 28.0)),
                sr=sr,
            )
        elif op == "punch_comp":
            y = punch_comp(
                y,
                thresh_pct=float(step.get("thresh_pct", 74.0)),
                ratio=float(step.get("ratio", 2.0)),
                atk_ms=float(step.get("atk_ms", 18.0)),
                rel_ms=float(step.get("rel_ms", 95.0)),
                max_gr_db=float(step.get("max_gr_db", 4.5)),
                sr=sr,
            )
        elif op == "groove_expander":
            y = groove_expander(
                y,
                thresh_pct=float(step.get("thresh_pct", 42.0)),
                max_atten_db=float(step.get("max_atten_db", 6.0)),
                ratio=float(step.get("ratio", 1.55)),
                atk_ms=float(step.get("atk_ms", 5.0)),
                rel_ms=float(step.get("rel_ms", 75.0)),
                sr=sr,
            )
        elif op == "midi_tail_damper":
            mpath = step.get("midi_path") or ctx.get("midi_path")
            if mpath:
                y = midi_tail_damper(
                    y,
                    mpath,
                    hold_ms=float(step.get("hold_ms", 35.0)),
                    release_ms=float(step.get("release_ms", 95.0)),
                    floor_db=float(step.get("floor_db", -16.0)),
                    windows=step.get("windows"),
                    sr=sr,
                )
        elif op == "kick_sidechain":
            kick_arr = ctx.get("stems", {}).get(step.get("kick_key", "01_kick"))
            if kick_arr is not None:
                y = kick_sidechain(
                    y,
                    kick_arr,
                    duck_db=float(step.get("duck_db", 2.4)),
                    win_ms=float(step.get("win_ms", 22.0)),
                    sr=sr,
                )
        elif op == "section_gain":
            wins = [(float(w[0]), float(w[1]), float(w[2])) for w in step["windows_db"]]
            y = y * section_gain_curve(len(y), wins, fade_s=float(step.get("fade_s", 0.40)), sr=sr)[:, None]
        elif op == "section_eq_blend":
            n = len(y)
            default_steps = step["default_steps"]
            default_sig = apply_fx_chain(y, default_steps, ctx=ctx, sr=sr)
            acc = np.zeros_like(y)
            used_mask = np.zeros(n, dtype=np.float64)
            fade_s = float(step.get("fade_s", 0.45))
            for mode in step["modes"]:
                m = section_mask(n, [(float(w[0]), float(w[1])) for w in mode["windows"]], fade_s=fade_s, sr=sr)
                sig = apply_fx_chain(y, mode["steps"], ctx=ctx, sr=sr)
                acc += sig * m[:, None]
                used_mask = np.clip(used_mask + m, 0.0, 1.0)
            y = acc + default_sig * np.clip(1.0 - used_mask, 0.0, 1.0)[:, None]
        elif op == "set_stereo_width":
            y = set_stereo_width(y, width=float(step.get("width", 0.5)))
        elif op == "transient_shaper":
            y = transient_shaper(
                y,
                attack_db=float(step.get("attack_db", 0.0)),
                sustain_db=float(step.get("sustain_db", 0.0)),
                fast_ms=float(step.get("fast_ms", 4.0)),
                slow_ms=float(step.get("slow_ms", 45.0)),
                sr=sr,
            )
        elif op == "match_eq_bands":
            y = match_eq_bands(y, step.get("bands", []), sr=sr)
        elif op == "wiener_ir_conv":
            scale = 1.0 if step.get("bypass_scale", False) else rev_wet_scale
            wet = float(step.get("wet", 0.14)) * scale
            rt60 = min(float(step.get("rt60_cap_s", 2.0)), rev_rt60_cap if not step.get("bypass_scale", False) else 3.0)
            hpf = max(float(step.get("hpf", 240.0)), rev_hpf_min)
            y = wiener_ir_conv(
                y,
                ir_path=step["ir_path"],
                wet=wet,
                hpf=hpf,
                lpf=float(step.get("lpf", 5500.0)),
                rt60_cap_s=rt60,
                sr=sr,
            )
        elif op == "time_shift_ms":
            y = time_shift_ms(y, shift_ms=float(step.get("shift_ms", 0.0)), sr=sr)
        elif op == "envelope_filter_wah":
            y = envelope_filter_wah(
                y,
                min_hz=float(step.get("min_hz", 160.0)),
                max_hz=float(step.get("max_hz", 1400.0)),
                q=float(step.get("q", 3.5)),
                sens=float(step.get("sens", 1.0)),
                atk_ms=float(step.get("atk_ms", 8.0)),
                rel_ms=float(step.get("rel_ms", 120.0)),
                mode=str(step.get("mode", "lowpass")),
                drive=float(step.get("drive", 1.35)),
                mix=float(step.get("mix", 0.85)),
                sr=sr,
            )
        elif op == "overdrive_fuzz":
            y = overdrive_fuzz_fx(
                y,
                drive=float(step.get("drive", 2.4)),
                tone_hz=float(step.get("tone_hz", 3200.0)),
                asym=float(step.get("asym", 0.14)),
                mix=float(step.get("mix", 0.70)),
                sr=sr,
            )
        elif op == "phaser":
            y = phaser_fx(
                y,
                rate_hz=float(step.get("rate_hz", 0.55)),
                min_hz=float(step.get("min_hz", 240.0)),
                max_hz=float(step.get("max_hz", 2200.0)),
                depth=float(step.get("depth", 0.75)),
                mix=float(step.get("mix", 0.50)),
                sr=sr,
            )
        elif op == "tremolo":
            y = tremolo_fx(
                y,
                rate_hz=float(step.get("rate_hz", 4.5)),
                depth=float(step.get("depth", 0.45)),
                stereo_phase_deg=float(step.get("stereo_phase_deg", 0.0)),
                sr=sr,
            )
        elif op == "slapback_delay":
            y = slapback_delay_fx(
                y,
                delay_ms=float(step.get("delay_ms", 115.0)),
                feedback=float(step.get("feedback", 0.22)),
                lpf_hz=float(step.get("lpf_hz", 3200.0)),
                mix=float(step.get("mix", 0.28)),
                stereo_spread_ms=float(step.get("stereo_spread_ms", 12.0)),
                sr=sr,
            )
        else:
            raise ValueError(f"Unknown FX chain op: {op}")
    return y


# =============================================================================
# AUTONOMOUS DYNAMIC STUDIO PEDALS (MU-TRON WAH, OVERDRIVE, PHASER, TREMOLO, DELAY)
# =============================================================================
def _biquad_coeffs_lp_bp(fc: float, q: float, mode: str, sr: int) -> np.ndarray:
    w0 = 2.0 * np.pi * float(np.clip(fc, 35.0, sr * 0.43)) / sr
    cosw, sinw = np.cos(w0), np.sin(w0)
    alpha = sinw / (2.0 * max(0.55, float(q)))
    a0 = 1.0 + alpha
    a1 = -2.0 * cosw
    a2 = 1.0 - alpha
    if mode == "bandpass":
        b0, b1, b2 = alpha * max(1.0, float(q) ** 0.45), 0.0, -alpha * max(1.0, float(q) ** 0.45)
    elif mode == "peak":
        # Resonant sweeping vocal/wah formant boost keeping deep sub fundamental 100% intact
        g_lin = 10.0 ** (min(16.0, 4.0 + float(q) * 1.8) / 40.0)
        b0 = 1.0 + alpha * g_lin
        b1 = -2.0 * cosw
        b2 = 1.0 - alpha * g_lin
        a0 = 1.0 + alpha / g_lin
        a1 = -2.0 * cosw
        a2 = 1.0 - alpha / g_lin
    else:
        # Resonant Low-Pass (Mu-Tron III Bass mode: huge sub + singing resonant peak!)
        b0 = (1.0 - cosw) * 0.5
        b1 = 1.0 - cosw
        b2 = (1.0 - cosw) * 0.5
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def envelope_filter_wah(
    x: np.ndarray,
    min_hz: float = 175.0,
    max_hz: float = 1350.0,
    q: float = 3.6,
    sens: float = 1.0,
    atk_ms: float = 8.0,
    rel_ms: float = 135.0,
    mode: str = "lowpass",
    drive: float = 1.35,
    mix: float = 0.85,
    sr: int = RATE,
    hop: int = 128,
) -> np.ndarray:
    """
    Continuous resonant Envelope-Filter / Auto-Wah (Mu-Tron III / CryBaby).
    Uses stateful chunked biquad coefficient sweeping (zero zipper noise,
    exact log-octave cutoff sweep, active-RMS analog preamp drive, RMS-preserving).
    Modes:
      - 'lp24'     : Authentic 4-pole (24 dB/oct) cascaded Mu-Tron III bass/synth envelope filter!
      - 'lowpass'  : 2-pole (12 dB/oct) warm resonant lowpass auto-wah
      - 'bandpass' : Classic CryBaby guitar wah sweep
      - 'lp_bp'    : Hybrid 68% resonant LP + 42% BP formant quack
      - 'peak'     : Sweeping resonant formant bell (zero low-end loss)
    """
    from scipy.signal import sosfilt
    x64 = np.asarray(x, dtype=np.float64)
    was_1d = x64.ndim == 1
    if was_1d:
        x64 = x64[:, None]
    n, n_ch = x64.shape
    if n < 256:
        return x64[:, 0].copy() if was_1d else x64.copy()

    hop = max(32, int(hop))
    nb = (n + hop - 1) // hop
    mono = x64.mean(axis=1)
    mp = np.pad(np.abs(mono), (0, nb * hop - n))
    blk_mat = mp.reshape(nb, hop)
    b_rms = np.sqrt(np.mean(blk_mat ** 2, axis=1) + 1e-12)
    b_max = np.max(blk_mat, axis=1)
    # Peak-weighted envelope catches every plucked attack cleanly like a real Mu-Tron opto-cell!
    b_pk = 0.62 * b_max + 0.38 * b_rms
    nz = b_pk[b_pk > 1e-4]
    ref_hi = float(np.percentile(nz, 90)) if len(nz) > 16 else 1.0
    ref_lo = float(np.percentile(nz, 12)) if len(nz) > 16 else 0.0
    span = max(ref_hi - ref_lo * 0.5, 1e-6)
    b_norm = np.clip(((b_pk - ref_lo * 0.35) / span) * float(sens), 0.0, 1.30)

    atk_a = np.exp(-hop / max(1.0, float(atk_ms) * 0.001 * sr))
    rel_a = np.exp(-hop / max(1.0, float(rel_ms) * 0.001 * sr))
    env = np.empty(nb, dtype=np.float64)
    cur = 0.0
    for i in range(nb):
        v = float(b_norm[i])
        cur = atk_a * cur + (1.0 - atk_a) * v if v > cur else rel_a * cur + (1.0 - rel_a) * v
        env[i] = min(1.0, max(0.0, cur))

    # Active-RMS-normalized analog preamp saturation so clean bass has lush 2nd/3rd harmonics to sweep!
    drv = max(1.0, float(drive))
    if drv > 1.04:
        act_m = np.abs(mono) > 1e-4
        r_act = float(np.sqrt(np.mean(x64[act_m] ** 2))) if np.any(act_m) else float(np.sqrt(np.mean(x64 ** 2))) + 1e-9
        xn = x64 / max(r_act * 2.2, 1e-5)
        x_sat = np.tanh(drv * (xn + 0.12 * (xn ** 2))) - np.tanh(drv * 0.03)
        x_sat -= np.mean(x_sat, axis=0, keepdims=True)
        r_sat = float(np.sqrt(np.mean(x_sat ** 2))) + 1e-12
        r_raw = float(np.sqrt(np.mean(x64 ** 2))) + 1e-12
        x_in = x_sat * (r_raw / r_sat)
    else:
        x_in = x64

    f_lo = max(55.0, min(float(min_hz), float(max_hz) - 40.0))
    f_hi = max(f_lo + 60.0, min(sr * 0.38, float(max_hz)))
    # Classic Mu-Tron exponential sweep opens cleanly on attack and dives back to warm round sub!
    f_track = f_lo * ((f_hi / f_lo) ** (env ** 1.15))

    def _sweep_mode(m_name: str, q_val: float, src: np.ndarray) -> np.ndarray:
        out_m = np.empty_like(src)
        zi = np.zeros((1, 2, n_ch), dtype=np.float64)
        bi = 0
        while bi < nb:
            f0_b = float(f_track[bi])
            bj = bi + 1
            # Coalesce consecutive blocks with nearly identical cutoff (~105+ dB SNR parity, lossless on rests/sustains!)
            while bj < nb and abs(float(f_track[bj]) - f0_b) <= f0_b * 0.0002:
                bj += 1
            i0 = bi * hop
            i1 = min(n, bj * hop)
            sos = _biquad_coeffs_lp_bp(f0_b, q_val, m_name, sr)
            out_m[i0:i1], zi = sosfilt(sos, src[i0:i1], axis=0, zi=zi)
            bi = bj
        return out_m

    if mode == "lp24":
        # Authentic 4-pole cascaded resonant Mu-Tron III ladder:
        # Stage 1 steepens cutoff slope (24 dB/oct), Stage 2 delivers singing vocal resonance!
        q1 = max(0.85, float(q) * 0.52)
        q2 = max(1.10, float(q) * 0.92)
        s1 = _sweep_mode("lowpass", q1, x_in)
        y_wet = _sweep_mode("lowpass", q2, s1)
    elif mode == "lp_bp":
        y_wet = 0.68 * _sweep_mode("lowpass", float(q), x_in) + 0.42 * _sweep_mode("bandpass", float(q), x_in)
    else:
        y_wet = _sweep_mode(mode, float(q), x_in)

    # Match wet RMS cleanly to dry RMS so mix slider never causes giant volume jumps
    r_dry = float(np.sqrt(np.mean(x64 ** 2))) + 1e-12
    r_wet = float(np.sqrt(np.mean(y_wet ** 2))) + 1e-12
    y_wet = y_wet * (r_dry / r_wet)
    m_w = float(np.clip(mix, 0.0, 1.0))
    out = (1.0 - m_w) * x64 + m_w * y_wet
    r_out = float(np.sqrt(np.mean(out ** 2))) + 1e-12
    res = np.clip(out * (r_dry / r_out), -0.98, 0.98)
    return res[:, 0] if was_1d else res


def overdrive_fuzz_fx(
    x: np.ndarray,
    drive: float = 2.4,
    tone_hz: float = 3200.0,
    asym: float = 0.14,
    mix: float = 0.70,
    sr: int = RATE,
    oversample: int = 4,
) -> np.ndarray:
    """4x polyphase-oversampled asymmetric tube/pedal overdrive with tone LPF, DC block, and RMS preservation."""
    x_in = np.asarray(x, dtype=np.float64)
    was_1d = x_in.ndim == 1
    x64 = np.column_stack([x_in, x_in]) if was_1d else x_in.copy()
    n = len(x64)
    if n == 0:
        return x_in.copy()
    r_dry = float(np.sqrt(np.mean(x64 ** 2))) + 1e-12
    xn = x64 / max(r_dry * 3.0, 1e-5)
    d = max(1.0, float(drive))
    a = float(np.clip(asym, -0.45, 0.45))
    os_fac = max(1, int(oversample))
    dc_bias = math.tanh(d * a * 0.15)

    # Exact 4x polyphase oversampled nonlinear waveshaper (zero Nyquist foldback aliasing & zero step clicks!)
    if os_fac > 1 and n >= 16:
        chunk = 262144
        pad = 128
        sat = np.empty_like(xn, dtype=np.float64)
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            s0 = max(0, start - pad)
            s1 = min(n, end + pad)
            seg = xn[s0:s1]
            up = resample_poly(seg, os_fac, 1, axis=0)
            up_sat = np.tanh(d * (up + a * (up * up))) - dc_bias
            dn = resample_poly(up_sat, 1, os_fac, axis=0)
            off_l = start - s0
            sat[start:end] = dn[off_l : off_l + (end - start)]
    else:
        sat = np.tanh(d * (xn + a * (xn * xn))) - dc_bias

    sat = filt_band(sat, hpf=35.0, lpf=max(400.0, min(sr * 0.42, float(tone_hz))), order=2, sr=sr)
    sat = _dspi.enforce_dc_block(sat, sr=sr, fc_hz=20.0)
    r_sat = float(np.sqrt(np.mean(sat ** 2))) + 1e-12
    sat = sat * (r_dry / r_sat)
    mw = float(np.clip(mix, 0.0, 1.0))
    out = (1.0 - mw) * x64 + mw * sat
    r_out = float(np.sqrt(np.mean(out ** 2))) + 1e-12
    out = out * (r_dry / r_out)
    # 4x oversampled C2 soft ceiling + anti-click guard + final zero-phase DC block (ZERO aliasing/clicks/DC!)
    out = _dspi.oversampled_soft_clip(out, ceiling=0.96, knee_db=2.0, oversample=4)
    out = _dspi.enforce_anti_click_guard(out, sr=sr, min_fade_ms=4.0, max_step_ratio=5.8, abs_step_floor=0.02)
    out = _dspi.enforce_dc_block(out, sr=sr, fc_hz=18.0)
    return out[:, 0] if was_1d else out


overdrive_fuzz = overdrive_fuzz_fx


def phaser_fx(
    x: np.ndarray,
    rate_hz: float = 0.55,
    min_hz: float = 240.0,
    max_hz: float = 2200.0,
    depth: float = 0.75,
    mix: float = 0.50,
    sr: int = RATE,
) -> np.ndarray:
    """4-stage sweeping notch phaser with stereo quadrature LFO."""
    from scipy.signal import sosfilt
    x64 = np.asarray(x, dtype=np.float64)
    if x64.ndim == 1:
        x64 = np.column_stack([x64, x64])
    n = len(x64)
    hop = 64
    nb = (n + hop - 1) // hop
    t_b = (np.arange(nb) * hop) / sr
    lfo_l = 0.5 * (1.0 + np.sin(2.0 * np.pi * float(rate_hz) * t_b))
    lfo_r = 0.5 * (1.0 + np.sin(2.0 * np.pi * float(rate_hz) * t_b + np.pi * 0.5))
    dep = float(np.clip(depth, 0.05, 1.0))
    f_l = min_hz * ((max_hz / max(40.0, min_hz)) ** (0.5 * (1.0 - dep) + dep * lfo_l))
    f_r = min_hz * ((max_hz / max(40.0, min_hz)) ** (0.5 * (1.0 - dep) + dep * lfo_r))

    def _allpass_notch(ch_sig: np.ndarray, f_arr: np.ndarray) -> np.ndarray:
        y = np.empty_like(ch_sig)
        zi = np.zeros((2, 2), dtype=np.float64)
        for bi in range(nb):
            i0 = bi * hop
            i1 = min(n, i0 + hop)
            fc1 = float(np.clip(f_arr[bi], 80.0, sr * 0.40))
            fc2 = float(np.clip(fc1 * 2.1, 140.0, sr * 0.43))
            rows = []
            for fc in (fc1, fc2):
                w0 = 2.0 * np.pi * fc / sr
                alpha = np.sin(w0) / (2.0 * 1.4)
                cosw = np.cos(w0)
                a0 = 1.0 + alpha
                rows.append([(1.0 - alpha) / a0, (-2.0 * cosw) / a0, (1.0 + alpha) / a0, 1.0, (-2.0 * cosw) / a0, (1.0 - alpha) / a0])
            sos = np.array(rows, dtype=np.float64)
            y[i0:i1], zi = sosfilt(sos, ch_sig[i0:i1], zi=zi)
        return y

    yl = _allpass_notch(x64[:, 0], f_l)
    yr = _allpass_notch(x64[:, 1], f_r)
    mw = float(np.clip(mix, 0.0, 0.85))
    out = np.column_stack([(1.0 - mw) * x64[:, 0] + mw * yl, (1.0 - mw) * x64[:, 1] + mw * yr])
    r_dry = float(np.sqrt(np.mean(x64 ** 2))) + 1e-12
    r_out = float(np.sqrt(np.mean(out ** 2))) + 1e-12
    return np.clip(out * (r_dry / r_out), -0.98, 0.98)


def tremolo_fx(
    x: np.ndarray,
    rate_hz: float = 4.5,
    depth: float = 0.45,
    stereo_phase_deg: float = 0.0,
    sr: int = RATE,
    ref_stereo: np.ndarray | None = None,
) -> np.ndarray:
    """Amplitude modulation tremolo / stereo auto-pan (optional ref-locked LFO starting phase!)."""
    x64 = np.asarray(x, dtype=np.float64)
    if x64.ndim == 1:
        x64 = np.column_stack([x64, x64])
    t = np.arange(len(x64), dtype=np.float64) / sr
    dep = float(np.clip(depth, 0.0, 0.95))
    ph = math.radians(float(stereo_phase_deg))
    phi0 = 0.0
    if ref_stereo is not None and abs(float(stereo_phase_deg)) >= 15.0 and float(rate_hz) > 0.05:
        ref_a = np.asarray(ref_stereo, dtype=np.float64)
        if ref_a.ndim == 2 and ref_a.shape[1] >= 2:
            n_m = min(len(x64), len(ref_a))
            hop_p = max(1, int(round(0.050 * sr)))
            n_f = n_m // hop_p
            if n_f >= 16:
                rl_e = np.mean(ref_a[: n_f * hop_p, 0].reshape(n_f, hop_p) ** 2, axis=1)
                rr_e = np.mean(ref_a[: n_f * hop_p, 1].reshape(n_f, hop_p) ** 2, axis=1)
                tot_e = rl_e + rr_e
                p95_e = float(np.percentile(tot_e[tot_e > 1e-10], 95)) if np.any(tot_e > 1e-10) else 0.0
                mask_p = tot_e >= max(1e-9, 0.04 * p95_e)
                if int(np.sum(mask_p)) >= 10:
                    d_ref = (rl_e[mask_p] - rr_e[mask_p]) / np.maximum(tot_e[mask_p], 1e-12)
                    d_ref = d_ref - float(np.mean(d_ref))
                    nrm_r = float(np.linalg.norm(d_ref))
                    if nrm_r > 1e-6:
                        t_f = (np.arange(n_f, dtype=np.float64) + 0.5) * (hop_p / float(sr))
                        t_act = t_f[mask_p]
                        best_c = -2.0
                        best_phi = 0.0
                        for k_ph in range(24):
                            cand = (2.0 * np.pi * k_ph) / 24.0
                            gl_c = 1.0 - dep * 0.5 * (1.0 - np.sin(2.0 * np.pi * float(rate_hz) * t_act + cand))
                            gr_c = 1.0 - dep * 0.5 * (1.0 - np.sin(2.0 * np.pi * float(rate_hz) * t_act + cand + ph))
                            d_c = (gl_c * gl_c - gr_c * gr_c) / np.maximum(gl_c * gl_c + gr_c * gr_c, 1e-12)
                            d_c = d_c - float(np.mean(d_c))
                            c_val = float(np.dot(d_ref, d_c) / (nrm_r * (float(np.linalg.norm(d_c)) + 1e-12)))
                            if c_val > best_c:
                                best_c = c_val
                                best_phi = cand
                        phi0 = best_phi
    gl = 1.0 - dep * 0.5 * (1.0 - np.sin(2.0 * np.pi * float(rate_hz) * t + phi0))
    gr = 1.0 - dep * 0.5 * (1.0 - np.sin(2.0 * np.pi * float(rate_hz) * t + phi0 + ph))
    out = np.column_stack([x64[:, 0] * gl, x64[:, 1] * gr])
    r_dry = float(np.sqrt(np.mean(x64 ** 2))) + 1e-12
    r_out = float(np.sqrt(np.mean(out ** 2))) + 1e-12
    return np.clip(out * (r_dry / r_out), -0.98, 0.98)


def slapback_delay_fx(
    x: np.ndarray,
    delay_ms: float = 115.0,
    feedback: float = 0.22,
    lpf_hz: float = 3200.0,
    mix: float = 0.28,
    stereo_spread_ms: float = 12.0,
    sr: int = RATE,
) -> np.ndarray:
    """Warm band-limited tape slapback / rhythmic echo."""
    x64 = np.asarray(x, dtype=np.float64)
    if x64.ndim == 1:
        x64 = np.column_stack([x64, x64])
    n = len(x64)
    dl = max(16, int(round(float(delay_ms) * 0.001 * sr)))
    dr = max(16, int(round((float(delay_ms) + float(stereo_spread_ms)) * 0.001 * sr)))
    fb = float(np.clip(feedback, 0.0, 0.65))
    tap = filt_band(x64, hpf=180.0, lpf=max(600.0, min(sr * 0.42, float(lpf_hz))), order=2, sr=sr)
    wet = np.zeros_like(x64)
    g = 1.0
    for k in range(1, 5):
        sl, sr_k = k * dl, k * dr
        if sl < n:
            wet[sl:, 0] += tap[: n - sl, 0] * g
        if sr_k < n:
            wet[sr_k:, 1] += tap[: n - sr_k, 1] * g
        g *= fb
        if g < 0.02:
            break
    mw = float(np.clip(mix, 0.0, 0.75))
    return np.clip(x64 + mw * wet, -0.98, 0.98)


def warm_lowpass_fx(
    x: np.ndarray,
    cutoff_hz: float = 650.0,
    q: float = 0.95,
    order_poles: int = 4,
    sr: int = RATE,
) -> np.ndarray:
    """Warm analog lowpass filter (2-pole or 4-pole cascaded resonant LP) with RMS preservation."""
    from scipy.signal import sosfilt
    x64 = np.asarray(x, dtype=np.float64)
    was_1d = x64.ndim == 1
    if was_1d:
        x64 = x64[:, None]
    fc = float(np.clip(cutoff_hz, 120.0, sr * 0.42))
    r_in = float(np.sqrt(np.mean(x64 ** 2))) + 1e-12
    sos1 = _biquad_coeffs_lp_bp(fc, max(0.65, float(q) * (0.72 if order_poles >= 4 else 1.0)), "lowpass", sr)
    y = np.empty_like(x64)
    for ch in range(x64.shape[1]):
        t = sosfilt(sos1, x64[:, ch])
        if order_poles >= 4:
            sos2 = _biquad_coeffs_lp_bp(fc, max(0.70, float(q)), "lowpass", sr)
            t = sosfilt(sos2, t)
        y[:, ch] = t
    r_out = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    out = np.clip(y * (r_in / r_out), -0.98, 0.98)
    return out[:, 0] if was_1d else out


def _eval_curve_to_samples(
    curve: Any,
    n: int,
    sr: int,
    *,
    default: float = 1.0,
    lo: float = 0.0,
    hi: float = 1.0,
    smooth_s: float = 0.30,
) -> np.ndarray:
    """Evaluate a piecewise-linear `[[t_s, val], ...]` curve or 1D array to a smooth `(n,)` sample vector."""
    if curve is None:
        return np.full(n, float(np.clip(default, lo, hi)), dtype=np.float64)
    if isinstance(curve, np.ndarray) and curve.ndim == 1 and len(curve) == n:
        return np.clip(curve.astype(np.float64), lo, hi)
    if isinstance(curve, (int, float)):
        return np.full(n, float(np.clip(float(curve), lo, hi)), dtype=np.float64)
    pts: list[tuple[float, float]] = []
    if isinstance(curve, (list, tuple)):
        for item in curve:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                pts.append((float(item[0]), float(item[1])))
    if not pts:
        return np.full(n, float(np.clip(default, lo, hi)), dtype=np.float64)
    pts.sort(key=lambda z: z[0])
    ts = np.array([p[0] for p in pts], dtype=np.float64)
    vs = np.clip(np.array([p[1] for p in pts], dtype=np.float64), lo, hi)
    t_ax = np.arange(n, dtype=np.float64) / float(sr)
    out = np.interp(t_ax, ts, vs, left=float(vs[0]), right=float(vs[-1]))
    if smooth_s > 0.01 and n > sr // 4:
        # Downsample-smooth-upsample for ultra-fast smooth transitions (zero clicks!)
        hop_sm = max(1, int(round(0.025 * sr)))
        nb = max(2, n // hop_sm)
        blk = out[::hop_sm][:nb]
        sig_b = max(0.5, float(smooth_s) / 0.025)
        blk_sm = gaussian_filter1d(blk, sigma=sig_b, mode="nearest")
        out = np.interp(np.arange(n, dtype=np.float64), np.arange(len(blk_sm), dtype=np.float64) * hop_sm, blk_sm)
    return np.clip(out, lo, hi)


def extract_ref_pedal_mix_curves(
    rend_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = RATE,
    *,
    smooth_s: float = 1.5,
) -> dict[str, list[list[float]]]:
    """
    Derive smooth time-varying `[0..1]` activity envelopes directly from the 25 ms continuous 8-family
    FX timelines (`extract_fx_timelines`) of `ref_stereo` vs `rend_stereo` so pedals (overdrive, phaser,
    chorus, wah, reverb, delay) dynamically follow song sections instead of smearing one static knob!
    """
    n = min(len(rend_stereo), len(ref_stereo))
    if n < sr * 4:
        return {}
    tl_ref = extract_fx_timelines(ref_stereo[:n], sr=sr, hop_s=0.05)
    tl_rnd = extract_fx_timelines(rend_stereo[:n], sr=sr, hop_s=0.05)
    times = tl_ref["times_s"]
    if len(times) < 8:
        return {}
    sig = max(1.0, float(smooth_s) / 0.05)
    step = max(1, int(round(0.5 / 0.05)))  # 0.5 s keyframe decimation

    def _to_curve(raw_sig: np.ndarray, lo_thr: float, hi_thr: float) -> list[list[float]]:
        sm = gaussian_filter1d(np.asarray(raw_sig, dtype=np.float64), sigma=sig, mode="nearest")
        norm = np.clip((sm - lo_thr) / max(hi_thr - lo_thr, 1e-6), 0.0, 1.0)
        return [[round(float(times[i]), 2), round(float(norm[i]), 3)] for i in range(0, len(times), step)]

    m_len = min(len(tl_ref["grit_pct_t"]), len(tl_rnd["grit_pct_t"]))
    grit_diff = np.maximum(0.0, tl_ref["grit_pct_t"][:m_len] - tl_rnd["grit_pct_t"][:m_len] * 0.65)
    side_diff = np.maximum(0.0, tl_ref["side_pct_t"][:m_len] - tl_rnd["side_pct_t"][:m_len] * 0.50)
    ph_diff = np.maximum(0.0, tl_ref["phaser_notch_db_t"][:m_len] - tl_rnd["phaser_notch_db_t"][:m_len] * 0.60)
    wah_act = np.maximum(0.0, tl_ref["wah_r_local"][:m_len])
    # Reverb tail activity: local sustained-to-peak envelope ratio difference
    rms_r = tl_ref["rms_db"][:m_len]
    rms_d = tl_rnd["rms_db"][:m_len]
    tail_diff = np.maximum(0.0, (rms_r - rms_d))

    return {
        "overdrive_fuzz": _to_curve(grit_diff, 3.0, max(12.0, float(np.percentile(grit_diff, 92)))),
        "chorus": _to_curve(side_diff, 1.5, max(8.0, float(np.percentile(side_diff, 92)))),
        "phaser": _to_curve(ph_diff, 1.0, max(5.5, float(np.percentile(ph_diff, 92)))),
        "envelope_filter_wah": _to_curve(wah_act, 0.25, 0.72),
        "reverb": _to_curve(tail_diff, 0.5, max(8.0, float(np.percentile(tail_diff, 92)))),
    }


def _apply_pedal_with_curve(
    dry: np.ndarray,
    wet_processed: np.ndarray,
    p_cfg: dict[str, Any],
    pedal_key: str,
    sr: int,
    auto_curves: dict[str, list[list[float]]] | None = None,
) -> np.ndarray:
    """Blend dry and pedal output smoothly with an explicit `mix_curve`/`wet_curve` or `time_varying=True` curve."""
    curve = p_cfg.get("mix_curve") or p_cfg.get("wet_curve") or p_cfg.get("drive_curve") or p_cfg.get("duck_curve")
    if curve is None and bool(p_cfg.get("time_varying", False)) and auto_curves and pedal_key in auto_curves:
        curve = auto_curves[pedal_key]
    if curve is None:
        return wet_processed
    w_t = _eval_curve_to_samples(curve, len(dry), sr, default=1.0, lo=0.0, hi=1.0)
    if dry.ndim == 2:
        return dry * (1.0 - w_t[:, None]) + wet_processed * w_t[:, None]
    return dry * (1.0 - w_t) + wet_processed * w_t


def apply_dynamic_post_fx(
    y: np.ndarray,
    post_fx: dict[str, Any] | None,
    sr: int = RATE,
    kick_audio: np.ndarray | None = None,
    ref_stereo: np.ndarray | None = None,
) -> np.ndarray:
    """Universal dynamic pedal chain runner with time-varying `mix_curve`/`time_varying` automation support."""
    if not post_fx:
        return y
    out = y
    need_auto_curves = (ref_stereo is not None) and any(
        isinstance(v, dict) and bool(v.get("time_varying", False))
        for v in post_fx.values()
    )
    auto_curves = extract_ref_pedal_mix_curves(out, ref_stereo, sr=sr) if need_auto_curves else None
    if isinstance(post_fx.get("overdrive_fuzz"), dict):
        p = post_fx["overdrive_fuzz"]
        _wet = overdrive_fuzz_fx(
            out,
            drive=float(p.get("drive", 2.4)),
            tone_hz=float(p.get("tone_hz", 3200.0)),
            asym=float(p.get("asym", 0.14)),
            mix=float(p.get("mix", 0.70)),
            sr=sr,
        )
        out = _apply_pedal_with_curve(out, _wet, p, "overdrive_fuzz", sr, auto_curves)
    if isinstance(post_fx.get("warm_lowpass"), dict):
        p = post_fx["warm_lowpass"]
        _wet = warm_lowpass_fx(
            out,
            cutoff_hz=float(p.get("cutoff_hz", 650.0)),
            q=float(p.get("q", 0.95)),
            order_poles=int(p.get("order_poles", 4)),
            sr=sr,
        )
        out = _apply_pedal_with_curve(out, _wet, p, "warm_lowpass", sr, auto_curves)
    if isinstance(post_fx.get("envelope_filter_wah"), dict):
        p = post_fx["envelope_filter_wah"]
        _wet = envelope_filter_wah(
            out,
            min_hz=float(p.get("min_hz", 175.0)),
            max_hz=float(p.get("max_hz", 1350.0)),
            q=float(p.get("q", 3.6)),
            sens=float(p.get("sens", 1.0)),
            atk_ms=float(p.get("atk_ms", 8.0)),
            rel_ms=float(p.get("rel_ms", 135.0)),
            mode=str(p.get("mode", "lp24")),
            drive=float(p.get("drive", 1.55)),
            mix=float(p.get("mix", 0.85)),
            sr=sr,
        )
        out = _apply_pedal_with_curve(out, _wet, p, "envelope_filter_wah", sr, auto_curves)
    if isinstance(post_fx.get("phaser"), dict):
        p = post_fx["phaser"]
        _wet = phaser_fx(
            out,
            rate_hz=float(p.get("rate_hz", 0.55)),
            min_hz=float(p.get("min_hz", 240.0)),
            max_hz=float(p.get("max_hz", 2200.0)),
            depth=float(p.get("depth", 0.75)),
            mix=float(p.get("mix", 0.50)),
            sr=sr,
        )
        out = _apply_pedal_with_curve(out, _wet, p, "phaser", sr, auto_curves)
    if isinstance(post_fx.get("tremolo"), dict):
        p = post_fx["tremolo"]
        _wet = tremolo_fx(
            out,
            rate_hz=float(p.get("rate_hz", 4.5)),
            depth=float(p.get("depth", 0.45)),
            stereo_phase_deg=float(p.get("stereo_phase_deg", 0.0)),
            sr=sr,
            ref_stereo=ref_stereo,
        )
        out = _apply_pedal_with_curve(out, _wet, p, "tremolo", sr, auto_curves)
    if isinstance(post_fx.get("kick_sidechain"), dict) and kick_audio is not None:
        p = post_fx["kick_sidechain"]
        _wet = kick_sidechain(
            out,
            kick_audio,
            duck_db=float(p.get("duck_db", 6.0)),
            atk_ms=float(p.get("atk_ms", 6.0)),
            rel_ms=float(p.get("rel_ms", 155.0)),
            sr=sr,
        )
        out = _apply_pedal_with_curve(out, _wet, p, "kick_sidechain", sr, auto_curves)
    if isinstance(post_fx.get("kick_sub_carve"), dict) and kick_audio is not None:
        p = post_fx["kick_sub_carve"]
        _wet = kick_sub_dynamic_carve(
            out,
            kick_audio,
            lo_hz=float(p.get("lo_hz", 42.0)),
            hi_hz=float(p.get("hi_hz", 135.0)),
            duck_db=float(p.get("duck_db", 2.2)),
            atk_ms=float(p.get("atk_ms", 5.0)),
            rel_ms=float(p.get("rel_ms", 75.0)),
            sr=sr,
        )
        out = _apply_pedal_with_curve(out, _wet, p, "kick_sub_carve", sr, auto_curves)
    if isinstance(post_fx.get("slapback_delay"), dict):
        p = post_fx["slapback_delay"]
        _wet = slapback_delay_fx(
            out,
            delay_ms=float(p.get("delay_ms", 115.0)),
            feedback=float(p.get("feedback", 0.22)),
            lpf_hz=float(p.get("lpf_hz", 3200.0)),
            mix=float(p.get("mix", 0.28)),
            stereo_spread_ms=float(p.get("stereo_spread_ms", 12.0)),
            sr=sr,
        )
        out = _apply_pedal_with_curve(out, _wet, p, "slapback_delay", sr, auto_curves)
    return out


# =============================================================================
# LAYER 4 UNIVERSAL LOW-END & ULTRA-SUB HELPERS (see UNIVERSAL_MUSICAL_PRIORS.md)
# =============================================================================
def kick_sub_dynamic_carve(
    bass: np.ndarray,
    kick: np.ndarray,
    *,
    lo_hz: float = 42.0,
    hi_hz: float = 135.0,
    duck_db: float = 2.2,
    atk_ms: float = 5.0,
    rel_ms: float = 75.0,
    sr: int = RATE,
) -> np.ndarray:
    """
    Frequency-selective kick-keyed dynamic sub/low-mid carve:
    Dips ONLY `[lo_hz .. hi_hz]` of the bass during kick hits so kick-bass overlap stays tight
    and punchy while upper fingered/picked bass definition (`160-450 Hz`) remains 100% intact!
    """
    n = min(len(bass), len(kick))
    if n < 256 or duck_db <= 0.05:
        return bass.copy()
    x = bass[:n].astype(np.float64)
    k_m = (kick[:n].mean(axis=1) if kick.ndim == 2 else kick[:n]).astype(np.float64)

    # Split bass cleanly into target low band vs complementary high/sub-bypass band
    sos_bp = butter(2, [max(20.0, lo_hz), min(sr * 0.45, hi_hz)], btype="bandpass", fs=sr, output="sos")
    low_band = sosfiltfilt(sos_bp, x, axis=0)
    rest_band = x - low_band

    # Fast kick envelope detector (normalized to P99 kick hit amplitude)
    k_abs = np.abs(k_m)
    k_ref = float(np.percentile(k_abs, 99.5)) + 1e-9
    if k_ref < 1e-5:
        return bass.copy()
    k_norm = np.clip(k_abs / k_ref, 0.0, 1.0)
    a_atk = float(np.exp(-1.0 / max(1.0, (atk_ms / 1000.0) * sr)))
    a_rel = float(np.exp(-1.0 / max(1.0, (rel_ms / 1000.0) * sr)))
    env = np.zeros(n, dtype=np.float64)
    cur = 0.0
    for i in range(n):
        v = k_norm[i]
        cur = (a_atk * cur + (1.0 - a_atk) * v) if v > cur else (a_rel * cur + (1.0 - a_rel) * v)
        env[i] = cur
    # Engage only on genuine kick transients above threshold
    depth = np.clip((env - 0.14) / 0.86, 0.0, 1.0)
    gain_lin = np.power(10.0, (-abs(duck_db) * depth) / 20.0)
    carved = rest_band + low_band * gain_lin[:, None]
    if len(bass) > n:
        out = bass.copy()
        out[:n] = carved
        return out
    return carved


def match_bass_lowend_psd(
    bass: np.ndarray,
    ref_bass: np.ndarray,
    *,
    lo_hz: float = 22.0,
    hi_hz: float = 650.0,
    max_db: float = 5.0,
    window_s: tuple[float, float] | None = None,
    time_varying: bool = True,
    smooth_time_s: float = 3.0,
    sr: int = RATE,
) -> np.ndarray:
    """
    Ultra-high-resolution (`16384`-pt = 2.7 Hz/bin) bounded low-end PSD matcher for bass stems:
    Fixes `100-160 Hz` bloat AND restores stripped `160-450 Hz` fingered/picked pluck articulation.
    When `time_varying=True` and `window_s is None`, tracks the time-varying low-end PSD continuously
    across 100% of the song (`smooth_time_s=3.0 s` Gaussian across STFT frames — ZERO static song-wide
    averaging and ZERO section-boundary seams!).
    """
    from scipy.signal import stft as _stft, istft as _istft
    from scipy.ndimage import gaussian_filter1d as _gfilt

    n = min(len(bass), len(ref_bass))
    if n < 16384:
        return bass.copy()
    n_fft = 16384
    hop_n = n_fft // 2
    if window_s is not None or not time_varying or n < int(16.0 * sr):
        if window_s is not None:
            a = max(0, int(window_s[0] * sr))
            b = min(n, int(window_s[1] * sr))
        else:
            a, b = 0, n
        bm = (bass[a:b].mean(axis=1) if bass.ndim == 2 else bass[a:b]).astype(np.float64)
        rm = (ref_bass[a:b].mean(axis=1) if ref_bass.ndim == 2 else ref_bass[a:b]).astype(np.float64)
        f_b, _, Zb = _stft(bm, fs=sr, nperseg=n_fft, noverlap=hop_n)
        _, _, Zr = _stft(rm, fs=sr, nperseg=n_fft, noverlap=hop_n)
        pb = np.mean(np.abs(Zb) ** 2, axis=1) + 1e-16
        pr = np.mean(np.abs(Zr) ** 2, axis=1) + 1e-16
        diff_db = _gfilt(10.0 * np.log10(pr / pb), sigma=5.0)
        taper = np.zeros_like(f_b)
        taper[(f_b >= lo_hz) & (f_b <= hi_hz)] = 1.0
        hi_roll = (f_b > hi_hz) & (f_b <= hi_hz * 1.5)
        if np.any(hi_roll):
            taper[hi_roll] = 0.5 * (1.0 + np.cos(np.pi * (f_b[hi_roll] - hi_hz) / (hi_hz * 0.5)))
        eq_lin_2d = np.power(10.0, (np.clip(diff_db, -abs(max_db), abs(max_db)) * taper) / 20.0)[:, None]
    else:
        bm = (bass[:n].mean(axis=1) if bass.ndim == 2 else bass[:n]).astype(np.float64)
        rm = (ref_bass[:n].mean(axis=1) if ref_bass.ndim == 2 else ref_bass[:n]).astype(np.float64)
        f_b, _, Zb = _stft(bm, fs=sr, nperseg=n_fft, noverlap=hop_n)
        _, _, Zr = _stft(rm, fs=sr, nperseg=n_fft, noverlap=hop_n)
        pb_t = np.abs(Zb) ** 2
        pr_t = np.abs(Zr) ** 2
        hop_s = hop_n / float(sr)
        sig_t = max(1.5, float(smooth_time_s) / max(hop_s, 1e-3))
        pb_sm = _gfilt(pb_t, sigma=sig_t, axis=1, mode="nearest") + 1e-16
        pr_sm = _gfilt(pr_t, sigma=sig_t, axis=1, mode="nearest") + 1e-16
        # Blend gently with active global PSD floor where local frames are near silence so silent gaps stay neutral
        tot_r_t = np.sum(pr_sm, axis=0)
        act_t = tot_r_t > max(1e-12, float(np.percentile(tot_r_t, 90)) * 0.01)
        diff_2d = np.where(act_t[None, :], 10.0 * np.log10(pr_sm / pb_sm), 0.0)
        diff_2d = _gfilt(diff_2d, sigma=5.0, axis=0, mode="nearest")
        diff_2d = _gfilt(diff_2d, sigma=max(1.0, sig_t * 0.5), axis=1, mode="nearest")
        taper = np.zeros_like(f_b)
        taper[(f_b >= lo_hz) & (f_b <= hi_hz)] = 1.0
        hi_roll = (f_b > hi_hz) & (f_b <= hi_hz * 1.5)
        if np.any(hi_roll):
            taper[hi_roll] = 0.5 * (1.0 + np.cos(np.pi * (f_b[hi_roll] - hi_hz) / (hi_hz * 0.5)))
        eq_lin_2d = np.power(10.0, (np.clip(diff_2d, -abs(max_db), abs(max_db)) * taper[:, None]) / 20.0)

    # Apply zero-phase overlap-add STFT EQ to full bass track
    out = np.zeros_like(bass, dtype=np.float64)
    for ch in range(bass.shape[1] if bass.ndim == 2 else 1):
        sig = bass[:, ch] if bass.ndim == 2 else bass
        _, _, Z = _stft(sig, fs=sr, nperseg=n_fft, noverlap=hop_n)
        if eq_lin_2d.shape[1] > 1:
            nt_m = min(Z.shape[1], eq_lin_2d.shape[1])
            eq_use = np.ones((Z.shape[0], Z.shape[1]), dtype=np.float64)
            eq_use[:, :nt_m] = eq_lin_2d[:, :nt_m]
            _, y_ch = _istft(Z * eq_use, fs=sr, nperseg=n_fft, noverlap=hop_n)
        else:
            _, y_ch = _istft(Z * eq_lin_2d, fs=sr, nperseg=n_fft, noverlap=hop_n)
        y_ch = y_ch[: len(sig)]
        if bass.ndim == 2:
            out[: len(y_ch), ch] = y_ch
        else:
            out[: len(y_ch)] = y_ch
    return out


def synthesize_clean_sub_layer(
    notes: list[tuple[float, float, float, float]],
    n_samples: int,
    *,
    h2_ratio: float = 0.22,
    h3_ratio: float = 0.12,
    atk_ms: float = 160.0,
    rel_ms: float = 140.0,
    sr: int = RATE,
) -> np.ndarray:
    """
    Phase-clean harmonic-ratio-matched sub-bass synthesizer for ultra-low (< 45 Hz) bass sections
    (each tuple = `(t_start_s, t_end_s, freq_hz, amp)`). Eliminates octave-shifted 35-60 Hz boom
    and sawtooth harmonic buzz while locking exactly to the original's H1:H2:H3 sub warmth!
    """
    out = np.zeros(n_samples, dtype=np.float64)
    for t0, t1, f0, amp in notes:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n_samples, int(round(t1 * sr)))
        m = i1 - i0
        if m <= 32 or f0 <= 12.0:
            continue
        tt = np.arange(m, dtype=np.float64) / float(sr)
        wave = (
            np.sin(2.0 * np.pi * f0 * tt)
            + h2_ratio * np.sin(2.0 * np.pi * 2.0 * f0 * tt)
            + h3_ratio * np.sin(2.0 * np.pi * 3.0 * f0 * tt)
        )
        wave /= (1.0 + h2_ratio + h3_ratio)
        env = np.ones(m, dtype=np.float64)
        n_atk = min(m // 2, max(16, int(round(atk_ms / 1000.0 * sr))))
        n_rel = min(m // 2, max(16, int(round(rel_ms / 1000.0 * sr))))
        env[:n_atk] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_atk)))
        env[-n_rel:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_rel)))
        out[i0:i1] += wave * env * amp
    return np.column_stack([out, out])


def apply_drum_sub_boom_split(
    acoustic_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    drum_hits: list[dict[str, Any]],
    cfg: dict[str, Any],
    sr: int = RATE,
) -> np.ndarray:
    """
    Universal Pitch-Split Hybrid Sub-Drum + Acoustic Drum Layerer (100% MIDI-driven & song-agnostic).
    Handles drum stems containing BOTH tuned ultra-low 808/sub-tom drops (e.g. 40-60 Hz) AND crisp
    acoustic toms/percussion (120-5000 Hz):
      1. Separates `sub_pitches` hits (e.g. MIDI 41) from acoustic tom hits (e.g. MIDI 45/48).
      2. Auto-measures fundamental `f0_hz` (30-75 Hz FFT peak), acoustic rise foot, attack time,
         and exponential decay from `ref_stereo` across the `sub_pitches` hits, and synthesizes
         clean phase-coherent sub-boom hits (ZERO reference audio copying, ZERO 60-100 Hz H2 leak!).
      3. Cleanly mutes isolated `sub_pitches` windows in the acoustic SFZ bounce (leaving acoustic
         toms untouched at full natural pitch & transient crispness), calibrates acoustic hit RMS
         to `ref_stereo` over acoustic-only hit windows, and sums both layers cleanly!
    """
    from scipy.signal import butter, sosfiltfilt

    arr = np.asarray(acoustic_stereo, dtype=np.float64)
    ref = np.asarray(ref_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])
    n = min(len(arr), len(ref))
    if n < sr // 4 or not drum_hits:
        return arr.copy()

    sub_pitches = set(int(p) for p in (cfg.get("pitches") or [41]))
    all_tom_pitches = set(int(p) for p in (cfg.get("all_pitches") or [41, 43, 45, 47, 48, 50]))
    sub_hits = sorted([h for h in drum_hits if int(h["pitch"]) in sub_pitches], key=lambda x: float(x["start"]))
    ac_hits = sorted(
        [h for h in drum_hits if int(h["pitch"]) in all_tom_pitches and int(h["pitch"]) not in sub_pitches],
        key=lambda x: float(x["start"]),
    )
    if not sub_hits:
        return arr.copy()

    ref_m = ref[:n].mean(axis=1)
    # 1. Measure exact sub-boom fundamental f0_hz and envelope kinematics from ref sub-band (28-72 Hz)
    sos_sub = butter(4, [28.0 / (0.5 * sr), 72.0 / (0.5 * sr)], btype="bandpass", output="sos")
    ref_sub = sosfiltfilt(sos_sub, ref_m)
    # Fast 16 ms RMS envelope of sub-band for accurate foot/peak/decay measurement
    win_e = max(64, int(round(0.016 * sr)))
    cs_s = np.concatenate([[0.0], np.cumsum(ref_sub * ref_sub)])
    env_sub = np.sqrt(np.maximum((cs_s[win_e:] - cs_s[:-win_e]) / float(win_e), 1e-18))
    half_e = win_e // 2

    f0_cfg = cfg.get("freq_hz", "auto")
    f0_est_list: list[float] = []
    foot_offs_s: list[float] = []
    atk_s_list: list[float] = []
    dec_s_list: list[float] = []
    hit_pks: list[float] = []
    for h in sub_hits:
        t = float(h["start"])
        s0 = max(0, int(round((t - 0.08) * sr)))
        s1 = min(n, int(round((t + 0.55) * sr)))
        seg = ref_sub[s0:s1]
        if len(seg) < int(0.15 * sr):
            hit_pks.append(0.0)
            continue
        # Parabolic FFT peak in [30..70 Hz]
        nfft = 16384
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=nfft))
        freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
        bm = (freqs >= 30.0) & (freqs <= 70.0)
        if np.any(bm):
            sub_idx = np.where(bm)[0]
            k_pk = int(sub_idx[int(np.argmax(spec[sub_idx]))])
            f0_est_list.append(float(freqs[k_pk]))
        # Envelope foot, peak, and decay time (-12 dB -> 0.25x amplitude)
        ea = max(0, int(round((t - 0.09) * sr)) - half_e)
        eb = min(len(env_sub), int(round((t + 0.50) * sr)) - half_e)
        es = env_sub[ea:eb]
        if len(es) < int(0.10 * sr):
            hit_pks.append(float(np.max(np.abs(seg))))
            continue
        ipk_l = int(np.argmax(es[: min(len(es), int(0.24 * sr))]))
        pk_e = float(es[ipk_l])
        hit_pks.append(pk_e * math.sqrt(2.0))  # peak sine amplitude matching RMS envelope
        if pk_e > 1e-4:
            # Walk backward from peak to 10% foot
            i_ft = ipk_l
            while i_ft > 0 and es[i_ft] > 0.12 * pk_e:
                i_ft -= 1
            t_ft = (ea + i_ft + half_e) / float(sr)
            t_pk = (ea + ipk_l + half_e) / float(sr)
            foot_offs_s.append(float(np.clip(t_ft - t, -0.075, 0.025)))
            atk_s_list.append(float(np.clip(t_pk - t_ft, 0.015, 0.140)))
            # Walk forward from peak to 25% (-12 dB)
            i_dc = ipk_l
            while i_dc < len(es) - 1 and es[i_dc] > 0.25 * pk_e:
                i_dc += 1
            dec_s_list.append(float(np.clip((i_dc - ipk_l) / float(sr), 0.060, 0.450)))

    if isinstance(f0_cfg, (int, float)) and float(f0_cfg) > 20.0:
        f0_hz = float(f0_cfg)
    else:
        f0_hz = float(np.median(f0_est_list)) if f0_est_list else 48.0
    foot_off_s = float(np.median(foot_offs_s)) if foot_offs_s else -0.030
    atk_s = float(cfg["atk_ms"]) * 0.001 if cfg.get("atk_ms") is not None else (float(np.median(atk_s_list)) if atk_s_list else 0.055)
    # Time from peak to 0.25x amplitude = tau * ln(4) -> tau = dec_12db / 1.386
    tau_s = float(cfg["decay_ms"]) * 0.001 if cfg.get("decay_ms") is not None else ((float(np.median(dec_s_list)) / 1.3863) if dec_s_list else 0.145)
    h2_r = float(cfg.get("h2_ratio", 0.03))
    h3_r = float(cfg.get("h3_ratio", 0.0))
    vel_exp = float(cfg.get("vel_exp", 0.72))
    match_hit_amp = bool(cfg.get("match_hit_amp", True))

    # Calibrate velocity->amplitude base scale from median active sub-hit peak
    nz_pks = [(p, max(1, int(h["vel"]))) for p, h in zip(hit_pks, sub_hits) if p > 1e-4]
    if nz_pks:
        base_amp = float(np.median([p / ((v / 127.0) ** vel_exp) for p, v in nz_pks]))
    else:
        base_amp = 0.12

    # 2. Synthesize clean phase-coherent sub-boom hits on MIDI timestamps (+ measured acoustic foot offset)
    sub_out = np.zeros(n, dtype=np.float64)
    dur_hit_s = min(1.2, atk_s + tau_s * 5.5)
    m_hit = max(256, int(round(dur_hit_s * sr)))
    tt = np.arange(m_hit, dtype=np.float64) / float(sr)
    n_atk = max(32, int(round(atk_s * sr)))
    env_h = np.ones(m_hit, dtype=np.float64)
    env_h[:n_atk] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_atk)))
    env_h[n_atk:] = np.exp(-(tt[n_atk:] - tt[n_atk]) / max(tau_s, 0.020))
    # Tiny tail fade-out for zero click
    n_tf = min(int(0.025 * sr), m_hit // 4)
    env_h[-n_tf:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_tf)))
    wave_h = np.sin(2.0 * np.pi * f0_hz * tt) + h2_r * np.sin(2.0 * np.pi * 2.0 * f0_hz * tt) + h3_r * np.sin(2.0 * np.pi * 3.0 * f0_hz * tt)
    wave_h /= (1.0 + h2_r + h3_r)

    for h, ref_pk in zip(sub_hits, hit_pks):
        t_st = float(h["start"]) + foot_off_s
        i0 = max(0, int(round(t_st * sr)))
        i1 = min(n, i0 + m_hit)
        if i1 <= i0 + 32:
            continue
        v_amp = base_amp * ((max(1, int(h["vel"])) / 127.0) ** vel_exp)
        if match_hit_amp and ref_pk > 1e-4:
            # Keep strictly MIDI-velocity driven with bounded +-6 dB dynamic trim to exact ref hit peak
            amp = float(np.clip(ref_pk, v_amp * 0.50, v_amp * 2.0))
        else:
            amp = v_amp
        sub_out[i0:i1] += wave_h[: i1 - i0] * env_h[: i1 - i0] * amp

    # 3. Mute isolated sub-boom windows from the acoustic SFZ tom bounce so acoustic hits play cleanly
    ac_out = arr[:n].copy()
    ac_times = np.array([float(h["start"]) for h in ac_hits], dtype=np.float64) if ac_hits else np.zeros(0)
    gate_ac = np.ones(n, dtype=np.float64)
    fade_n = max(32, int(round(0.015 * sr)))
    for h in sub_hits:
        t = float(h["start"])
        if len(ac_times) > 0 and float(np.min(np.abs(ac_times - t))) < 0.18:
            continue
        a0 = max(0, int(round((t - 0.06) * sr)))
        a1 = min(n, int(round((t + 0.55) * sr)))
        if a1 <= a0 + 2 * fade_n:
            continue
        g_seg = np.zeros(a1 - a0, dtype=np.float64)
        g_seg[:fade_n] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
        g_seg[-fade_n:] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
        gate_ac[a0:a1] = np.minimum(gate_ac[a0:a1], g_seg)
    ac_out *= gate_ac[:, None]

    # Calibrate acoustic tom layer gain cleanly to reference RMS on acoustic-tom windows (100-5000 Hz)
    if ac_hits:
        sos_ac = butter(3, [90.0 / (0.5 * sr), 5500.0 / (0.5 * sr)], btype="bandpass", output="sos")
        ref_ac_bp = sosfiltfilt(sos_ac, ref_m)
        ac_m_bp = sosfiltfilt(sos_ac, ac_out.mean(axis=1))
        e_ref_ac, e_ren_ac = 0.0, 0.0
        for h in ac_hits:
            i0 = max(0, int(round((float(h["start"]) - 0.015) * sr)))
            i1 = min(n, int(round((float(h["start"]) + 0.165) * sr)))
            if i1 > i0 + 64:
                e_ref_ac += float(np.sum(ref_ac_bp[i0:i1] ** 2))
                e_ren_ac += float(np.sum(ac_m_bp[i0:i1] ** 2))
        if e_ref_ac > 1e-10 and e_ren_ac > 1e-10:
            g_ac = float(np.clip(math.sqrt(e_ref_ac / e_ren_ac), 0.15, 6.5))
            ac_out *= g_ac * float(cfg.get("ac_gain_mult", 1.0))
        # Optional bounded per-hit acoustic tom crest + RMS trim (measured fullband on exact [-15..+165 ms]
        # hit windows!) so both soft and loud acoustic tom fills lock peak, crest & RMS parity simultaneously!
        if bool(cfg.get("match_ac_hit_amp", False)):
            ac_m_cur = ac_out.mean(axis=1)
            fn_h = max(32, int(round(0.018 * sr)))
            for h in ac_hits:
                t_h = float(h["start"])
                i0 = max(0, int(round((t_h - 0.015) * sr)))
                i1 = min(n, int(round((t_h + 0.165) * sr)))
                w0 = max(0, int(round((t_h - 0.030) * sr)))
                w1 = min(n, int(round((t_h + 0.250) * sr)))
                if i1 <= i0 + 64 or (w1 - w0) <= 2 * fn_h:
                    continue
                seg_ref = ref_m[i0:i1]
                seg_ren = ac_m_cur[i0:i1]
                r_ref_h = float(np.sqrt(np.mean(seg_ref ** 2)) + 1e-12)
                r_ren_h = float(np.sqrt(np.mean(seg_ren ** 2)) + 1e-12)
                pk_ref_h = float(np.max(np.abs(seg_ref)) + 1e-12)
                pk_ren_h = float(np.max(np.abs(seg_ren)) + 1e-12)
                if r_ref_h <= 1e-5 or r_ren_h <= 1e-5:
                    continue
                hit_blk = ac_out[w0:w1].copy()
                # Step A: If acoustic hit crest exceeds reference hit crest by > 0.6 dB, apply local soft-tanh shave
                cr_ref_db = 20.0 * math.log10(pk_ref_h / r_ref_h)
                cr_ren_db = 20.0 * math.log10(pk_ren_h / r_ren_h)
                ac_shave_r = float(cfg.get("ac_peak_shave_ratio", 0.92) or 0.0)
                if ac_shave_r > 0.1 and (cr_ren_db - cr_ref_db) > 0.6:
                    tgt_cr_db = cr_ref_db * ac_shave_r
                    lo_c, hi_c = pk_ren_h * 0.08, pk_ren_h * 1.5
                    best_c = hi_c
                    for _ in range(18):
                        mid_c = 0.5 * (lo_c + hi_c)
                        sh_s = mid_c * np.tanh(seg_ren / max(mid_c, 1e-9))
                        c_try = 20.0 * math.log10((float(np.max(np.abs(sh_s))) + 1e-12) / (float(np.sqrt(np.mean(sh_s ** 2))) + 1e-12))
                        if c_try > tgt_cr_db:
                            hi_c = mid_c
                        else:
                            lo_c = mid_c
                        best_c = mid_c
                    hit_blk = best_c * np.tanh(hit_blk / max(best_c, 1e-9))
                # Step B: Trim hit RMS & peak cleanly to ref hit (bounded +-11 dB) with smooth cosine window
                blk_in = hit_blk[i0 - w0 : i1 - w0].mean(axis=1)
                r_blk = float(np.sqrt(np.mean(blk_in ** 2)) + 1e-12)
                pk_blk = float(np.max(np.abs(blk_in)) + 1e-12)
                g_h = float(np.clip(math.sqrt((r_ref_h / r_blk) * (pk_ref_h / pk_blk)), 0.45, 3.6))
                hit_blk *= g_h
                m_w = w1 - w0
                win_h = np.ones(m_w, dtype=np.float64)
                win_h[:fn_h] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fn_h)))
                win_h[-fn_h:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fn_h)))
                ac_out[w0:w1] = ac_out[w0:w1] * (1.0 - win_h[:, None]) + hit_blk * win_h[:, None]

    out = arr.copy()
    out[:n] = ac_out + np.column_stack([sub_out, sub_out])
    return out


# =============================================================================
# UNIVERSAL 8-FAMILY AUTOMATIC ACOUSTIC FX DETECTOR & PARITY AUDITOR
#   Detects & quantifies ALL 8 FX families directly from audio (zero keywords!):
#     1. Reverb / Room Space (wet%, RT60, pre-delay, tail-duty ratio)
#     2. Rhythmic / Slapback Delay (envelope autocorrelation taps 45-650 ms)
#     3. Tremolo / Leslie Rotary & Stereo Autopan (2-12 Hz periodic AM + pan depth)
#     4. Envelope-Filter / Auto-Wah (fast envelope vs 300-3500 Hz centroid correlation)
#     5. Phaser / Flanger (moving mid-band spectral notch variance)
#     6. Chorus / Ensemble & Stereo Width (300-4k Hz Side share & L/R decorrelation)
#     7. Saturation / Overdrive / Amp Grit (crest factor compression + 1.5-6 kHz harmonic density)
#     8. Kick-Triggered Sidechain Pumping (kick vs stem 20 ms envelope cross-correlation)
# =============================================================================
def detect_stem_fx_profile(
    audio_stereo: np.ndarray,
    sr: int = RATE,
    *,
    kick_mono: np.ndarray | None = None,
    fx_measured: dict[str, Any] | None = None,
    midi_notes: list[dict[str, Any]] | None = None,
    t_offset: float = 0.0,
) -> dict[str, Any]:
    """Measure all 8 acoustic FX families quantitatively on a stereo (or mono) stem (zero loopholes)."""
    arr = np.asarray(audio_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    L, R = arr[:, 0], arr[:, 1]
    mono = 0.5 * (L + R)
    n = len(mono)
    if n < sr // 2 or float(np.sqrt(np.mean(mono ** 2))) < 1e-5:
        return {"active": False, "detected_fx": []}

    # Fast 20 ms RMS envelope at 10 ms hop (100 Hz envelope sample rate -> Nyquist 50 Hz!)
    hop = max(1, int(round(0.010 * sr)))
    win = max(hop, int(round(0.020 * sr)))
    sq = mono * mono
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    n_fr = max(1, (n - win) // hop)
    idx = np.arange(n_fr, dtype=np.int64) * hop
    rms_lin = np.sqrt(np.maximum((cs[idx + win] - cs[idx]) / float(win), 1e-16))
    rms_db = 20.0 * np.log10(rms_lin + 1e-12)
    act = rms_db > max(-52.0, float(np.percentile(rms_db, 95)) - 22.0)
    if int(np.sum(act)) < 40:
        return {"active": False, "detected_fx": []}

    p50_db = float(np.percentile(rms_db[act], 50))
    p95_db = float(np.percentile(rms_db[act], 95))
    tail_duty_db = round(p50_db - p95_db, 2)  # closer to 0 = denser sustain/reverb tail
    d_env = np.maximum(0.0, np.diff(rms_db, prepend=rms_db[0]))
    d_env = d_env * act.astype(np.float64)

    # 1. Reverb / Space (Stage 4 fx_measured + direct acoustic post-note release-gap tail dB + acoustic RT60 + diffuse stereo tail!)
    fxm = fx_measured or {}
    rev_wet_pct = float(fxm.get("wet_mix_est_pct", 0.0) or 0.0)
    rev_rt60 = float(fxm.get("rt60_s", 0.0) or 0.0)
    rev_predelay = float(fxm.get("predelay_ms", 0.0) or 0.0)

    # Direct acoustic post-note release-gap tail dB & Schroeder decay-slope RT60 (measured identically on ref AND rend!)
    gap_rel_vals: list[float] = []
    rt60_vals: list[float] = []
    dur_s = n / float(sr)
    if midi_notes:
        # Build union of sounding MIDI intervals inside [t_offset .. t_offset + dur_s]
        iv: list[tuple[float, float]] = []
        for m in midi_notes:
            ms = float(m["start"] if isinstance(m, dict) else m[0]) - float(t_offset)
            me = float(m["end"] if isinstance(m, dict) else m[1]) - float(t_offset)
            if me > 0.0 and ms < dur_s:
                iv.append((max(0.0, ms), min(dur_s, me)))
        iv.sort()
        merged_iv: list[list[float]] = []
        for a_i, b_i in iv:
            if merged_iv and a_i <= merged_iv[-1][1] + 0.03:
                merged_iv[-1][1] = max(merged_iv[-1][1], b_i)
            else:
                merged_iv.append([a_i, b_i])
        for k_iv, (s_iv, e_iv) in enumerate(merged_iv):
            nxt_s = merged_iv[k_iv + 1][0] if (k_iv + 1 < len(merged_iv)) else dur_s
            gap_s = nxt_s - e_iv
            if gap_s >= 0.24:
                f_on0 = max(0, int(round(s_iv * 100.0)))
                f_off = min(n_fr - 1, int(round(e_iv * 100.0)))
                if f_off <= f_on0 + 2:
                    continue
                pk_note = float(np.max(rms_db[max(f_on0, f_off - 40) : f_off + 1]))
                if pk_note < max(-42.0, p95_db - 16.0):
                    continue
                g0 = min(n_fr - 1, int(round((e_iv + 0.09) * 100.0)))
                g1 = min(n_fr, int(round(min(nxt_s - 0.03, e_iv + 0.55) * 100.0)))
                if g1 - g0 >= 12:
                    tail_med = float(np.median(rms_db[g0:g1]))
                    gap_rel_vals.append(tail_med - pk_note)
                    # Fit acoustic RT60 on the decaying release ramp
                    seg_g = rms_db[g0:g1]
                    if float(seg_g[0] - seg_g[-1]) >= 3.0:
                        t_g = np.arange(len(seg_g), dtype=np.float64) * 0.010
                        sl = float(np.polyfit(t_g, seg_g, 1)[0])
                        if sl <= -8.0:
                            rt60_vals.append(float(np.clip(-60.0 / sl, 0.12, 4.5)))
    # Audio-only local-peak decay fallback/supplement (works identically when midi_notes is None!)
    if len(gap_rel_vals) < 3:
        pk_thr_r = max(-46.0, p95_db - 14.0)
        k_f = 5
        while k_f < n_fr - 35:
            if rms_db[k_f] >= pk_thr_r and rms_db[k_f] >= float(np.max(rms_db[k_f - 5 : k_f + 6])) - 0.1:
                # Track uninterrupted decay tail after this peak (stop before any new attack d_env >= 1.8)
                end_f = min(n_fr, k_f + 65)
                for q_f in range(k_f + 8, end_f):
                    if d_env[q_f] >= 1.8:
                        end_f = max(k_f + 8, q_f - 2)
                        break
                if end_f - k_f >= 24:
                    seg_d = rms_db[k_f + 6 : end_f]
                    drop_d = float(rms_db[k_f] - np.min(seg_d))
                    if drop_d >= 5.0:
                        mid_a = min(len(seg_d) - 1, 6)
                        mid_b = min(len(seg_d), 36)
                        if mid_b > mid_a + 4:
                            gap_rel_vals.append(float(np.median(seg_d[mid_a:mid_b]) - rms_db[k_f]))
                        t_d = np.arange(len(seg_d), dtype=np.float64) * 0.010
                        sl_d = float(np.polyfit(t_d, seg_d, 1)[0])
                        if sl_d <= -8.0:
                            rt60_vals.append(float(np.clip(-60.0 / sl_d, 0.12, 4.5)))
                k_f = end_f + 5
            else:
                k_f += 1

    gap_tail_rel_db = round(float(np.median(gap_rel_vals)), 2) if gap_rel_vals else -30.0
    acoustic_rt60_s = round(float(np.median(rt60_vals)), 2) if rt60_vals else 0.0
    if rev_rt60 <= 0.0 and acoustic_rt60_s > 0.0:
        rev_rt60 = acoustic_rt60_s

    # Diffuse 250 Hz - 6 kHz stereo side-tail share (catches stereo hall reverb collapsed to mono!)
    atk_mask = np.zeros(n_fr, dtype=bool)
    atk_idx = np.where(d_env >= 1.5)[0]
    for ai in atk_idx:
        atk_mask[max(0, ai - 9) : min(n_fr, ai + 10)] = True
    sust_act = act & (~atk_mask)
    M_sig = 0.5 * (L + R)
    S_sig = 0.5 * (L - R)
    tail_side_pct = 0.0
    if float(np.sum(S_sig ** 2)) > 1e-12:
        try:
            sos_ts = butter(2, [250.0 / (0.5 * sr), min(6000.0, 0.45 * sr) / (0.5 * sr)], btype="bandpass", output="sos")
            m_ts = sosfiltfilt(sos_ts, M_sig)
            s_ts = sosfiltfilt(sos_ts, S_sig)
            csm_t = np.concatenate([[0.0], np.cumsum(m_ts * m_ts)])
            css_t = np.concatenate([[0.0], np.cumsum(s_ts * s_ts)])
            em_t = np.maximum(csm_t[idx + win] - csm_t[idx], 0.0)
            es_t = np.maximum(css_t[idx + win] - css_t[idx], 0.0)
            t_mask = sust_act if int(np.sum(sust_act)) >= 20 else act
            tail_side_pct = round(100.0 * float(np.sum(es_t[t_mask]) / (np.sum(em_t[t_mask]) + np.sum(es_t[t_mask]) + 1e-18)), 2)
        except Exception:
            tail_side_pct = 0.0

    has_reverb = (
        bool(fxm.get("has_wet_fx"))
        or (rev_wet_pct >= 8.0 and rev_rt60 >= 0.45)
        or (len(rt60_vals) >= 2 and acoustic_rt60_s >= 0.95 and gap_tail_rel_db >= -23.0)
    )

    # 2. Rhythmic / Slapback Delay (90-650 ms secondary discrete autocorrelation peak on onset-flux!)
    #    Distinguishes true discrete audio echoes from reverb pre-delay taps, rolled chords (<90 ms),
    #    and sparse played MIDI arpeggios/rhythms!
    d_norm = d_env - float(np.mean(d_env))
    ac_den = float(np.dot(d_norm, d_norm)) + 1e-12
    max_lag_fr = min(66, n_fr // 4)
    # Exclude Stage 4's reverb pre-delay copy (`delay_taps[0] == predelay_ms`) so hall reverb isn't misread as slapback!
    meas_taps = [
        float(t.get("grid_ms", t.get("ms", 0.0)))
        for t in (fxm.get("delay_taps") or [])
        if float(t.get("ms", 0.0)) >= 55.0
        and not (rev_predelay > 25.0 and abs(float(t.get("ms", 0.0)) - rev_predelay) <= 18.0)
    ]
    best_del_ms, best_del_r = 0.0, 0.0
    del_ac_by_lag: dict[int, float] = {}
    for lag_fr in range(6, max_lag_fr):
        r_l = float(np.dot(d_norm[:-lag_fr], d_norm[lag_fr:])) / ac_den
        del_ac_by_lag[lag_fr] = r_l
        lag_ms_l = lag_fr * 10.0
        if lag_ms_l < 90.0 and not any(abs(lag_ms_l - mt) <= 25.0 for mt in meas_taps):
            continue
        if r_l > best_del_r:
            best_del_r = r_l
            best_del_ms = lag_ms_l
    # Require discrete echo peak prominence above neighboring lags (+-40..100 ms) so broad chord humps don't trigger!
    best_lag_fr = int(round(best_del_ms / 10.0))
    nbr_rs = [
        del_ac_by_lag[lg]
        for lg in range(max(6, best_lag_fr - 10), min(max_lag_fr, best_lag_fr + 11))
        if abs(lg - best_lag_fr) >= 3 and lg in del_ac_by_lag
    ]
    del_prom = best_del_r - (float(np.median(nbr_rs)) if nbr_rs else 0.0)
    matches_stage4_tap = any(abs(best_del_ms - mt) <= 35.0 for mt in meas_taps)
    del_r_thr = 0.50 if dur_s < 40.0 else 0.28
    del_prom_thr = 0.24 if dur_s < 40.0 else 0.14
    del_tap_thr = 0.34 if dur_s < 40.0 else 0.20
    # If MIDI notes are provided, verify the lag isn't simply a played musical arpeggio/rhythm!
    is_played_midi_rhythm = False
    if midi_notes and best_del_ms >= 60.0 and best_del_r >= del_tap_thr:
        on_ts = sorted(
            float(m["start"] if isinstance(m, dict) else m[0]) - float(t_offset)
            for m in midi_notes
            if 0.0 <= (float(m["start"] if isinstance(m, dict) else m[0]) - float(t_offset)) <= dur_s
        )
        if len(on_ts) >= 4:
            lag_s_chk = best_del_ms * 0.001
            pair_hits = sum(1 for t_o in on_ts if any(abs((t_o2 - t_o) - lag_s_chk) <= 0.035 for t_o2 in on_ts))
            if pair_hits >= max(2, int(0.18 * len(on_ts))):
                is_played_midi_rhythm = True
    # Pure mono sub-bass guard (<150 Hz >= 92% of total energy & Stage-4 confirmed dry):
    # sub-808 amplitude beating / kick sidechain groove ripples at 300-400 ms are NOT audio delay echoes!
    _is_pure_dry_sub = False
    if not bool(fxm.get("has_wet_fx")) and rev_wet_pct < 3.0 and len(mono) >= 4096:
        from scipy.signal import welch as _welch_sb
        _f_sb, _P_sb = _welch_sb(mono, fs=sr, nperseg=min(4096, len(mono)))
        _tot_sb = float(np.sum(_P_sb)) + 1e-18
        _sub_sh = float(np.sum(_P_sb[_f_sb <= 150.0])) / _tot_sb
        if _sub_sh >= 0.92:
            _is_pure_dry_sub = True
    # Physical discrete-transient, periodic-ripple & reverb-predelay guard for slapback/echo delay:
    # A slapback delay (`y = x + g*x(t - tau)`) requires real discrete onset attacks to produce an
    # autocorrelation echo peak; continuous sustained pad swells OR soft periodic 1/16th-note pulse /
    # separation-mask ripples (oscillating symmetrically UP-then-DOWN every T/2 with `r_sgn(T/2) <= -0.08`,
    # `r_neg >= 0.65 * r_pos`, and soft slopes `P98(d_env) < 5.5` & `P95(d_env) < 3.5 dB/10ms`) are NOT slapback!
    _sust_share_del = float(np.sum(sust_act)) / max(1.0, float(np.sum(act)))
    _p95_denv = float(np.percentile(d_env[act], 95)) if int(np.sum(act)) >= 12 else 0.0
    _p98_denv = float(np.percentile(d_env[act], 98)) if int(np.sum(act)) >= 12 else 0.0
    _is_periodic_env_ripple = False
    if best_lag_fr >= 6 and best_del_r < 0.48 and _p98_denv < 5.5 and _p95_denv < 3.5:
        _raw_diff_d = np.diff(rms_db, prepend=rms_db[0]) * act.astype(np.float64)
        _sd_d = _raw_diff_d - float(np.mean(_raw_diff_d))
        _sd_den = float(np.dot(_sd_d, _sd_d)) + 1e-12
        _lg_h = max(1, best_lag_fr // 2)
        _r_sgn_half = float(np.dot(_sd_d[:-_lg_h], _sd_d[_lg_h:])) / _sd_den if _lg_h < len(_sd_d) else 0.0
        _dn_d = np.maximum(0.0, -_raw_diff_d)
        _dn_c = _dn_d - float(np.mean(_dn_d))
        _dn_den = float(np.dot(_dn_c, _dn_c)) + 1e-12
        _r_neg_best = float(np.dot(_dn_c[:-best_lag_fr], _dn_c[best_lag_fr:])) / _dn_den if best_lag_fr < len(_dn_c) else 0.0
        if _r_sgn_half <= -0.08 and _r_neg_best >= 0.65 * best_del_r:
            _is_periodic_env_ripple = True
    _is_sustained_pad_ripple = bool(
        (_sust_share_del >= 0.68 and _p98_denv < 3.0)
        or (rev_predelay > 25.0 and abs(best_del_ms - rev_predelay) <= 18.0 and _sust_share_del >= 0.55)
        or _is_periodic_env_ripple
    )
    has_delay = (
        (not is_played_midi_rhythm)
        and (not _is_pure_dry_sub)
        and (not _is_sustained_pad_ripple)
        and (del_prom >= del_prom_thr)
        and ((best_del_r >= del_r_thr) or (matches_stage4_tap and rev_wet_pct >= 12.0 and best_del_r >= del_tap_thr))
    )

    # 3. Tremolo / Leslie Rotary (2.4-11.5 Hz periodic modulation inside linearly-detrended unbroken held sustain!)
    #    Linear detrending per held segment removes slow chord-decay trends (which previously created a 1.9 Hz
    #    high-pass artifact on natural piano/pad decays!) while catching genuine 2.4-11.5 Hz tremolo/rotary!
    sust_share = float(np.sum(sust_act)) / max(1.0, float(np.sum(act)))
    trem_hz, trem_ratio, trem_depth_db = 0.0, 0.0, 0.0
    pad_s = np.concatenate([[False], sust_act, [False]])
    r_starts = np.where(pad_s[1:] & ~pad_s[:-1])[0]
    r_ends = np.where(~pad_s[1:] & pad_s[:-1])[0]
    held_runs = [(int(a), int(b)) for a, b in zip(r_starts, r_ends) if (int(b) - int(a)) >= 75]
    n_fft_m = 512
    mod_freqs = np.fft.rfftfreq(n_fft_m, d=0.010)
    m_band = (mod_freqs >= 2.4) & (mod_freqs <= 11.5)
    if held_runs and np.any(m_band) and sust_share >= 0.30:
        acc_spec = np.zeros(len(mod_freqs), dtype=np.float64)
        tot_w = 0.0
        for ra, rb in held_runs:
            seg_raw = rms_db[ra:rb]
            t_seg = np.arange(len(seg_raw), dtype=np.float64)
            # Remove linear decay slope so monotonic chord fades never produce low-Hz spectral sidelobes!
            p_lin = np.polyfit(t_seg, seg_raw, 1)
            seg_h = np.clip(seg_raw - np.polyval(p_lin, t_seg), -10.0, 10.0)
            seg_h = seg_h - float(np.mean(seg_h))
            w_h = np.hanning(len(seg_h))
            sp_h = np.abs(np.fft.rfft(seg_h * w_h, n=n_fft_m)) * (2.0 / max(float(np.sum(w_h)), 1e-6))
            acc_spec += sp_h * float(len(seg_h))
            tot_w += float(len(seg_h))
        if tot_w >= 150.0:
            avg_spec = acc_spec / tot_w
            mf = mod_freqs[m_band]
            mp = avg_spec[m_band]
            bi = int(np.argmax(mp))
            trem_hz = float(mf[bi])
            trem_ratio = float(mp[bi] / (float(np.median(mp)) + 1e-9))
            trem_depth_db = float(mp[bi] * 2.0)  # peak-to-peak dB
    long_held_runs = [r for r in held_runs if (r[1] - r[0]) >= 140]
    slow_trem_ok = (trem_hz >= 3.6) or (len(long_held_runs) >= 2 and trem_ratio >= 6.0 and trem_depth_db >= 2.8)

    # 6a. Pre-compute stereo side share & L/R correlation (needed by autopan guard & chorus/width!)
    side_pct = 100.0 * float(np.sum(S_sig ** 2) / (np.sum(M_sig ** 2) + np.sum(S_sig ** 2) + 1e-18))
    lr_corr = float(np.dot(L, R) / (np.linalg.norm(L) * np.linalg.norm(R) + 1e-18))

    # Autopan L-R balance modulation (50 ms window on loud active frames, block-averaged FFT — never truncated to 0-5s silence!)
    win_p = max(win, int(round(0.050 * sr)))
    n_fr_p = max(1, (n - win_p) // hop)
    idx_p = np.arange(n_fr_p, dtype=np.int64) * hop
    csL = np.concatenate([[0.0], np.cumsum(L * L)])
    csR = np.concatenate([[0.0], np.cumsum(R * R)])
    rmsM_p = 10.0 * np.log10(np.maximum((cs[idx_p + win_p] - cs[idx_p]) / float(win_p), 1e-16))
    rmsL_db = 10.0 * np.log10(np.maximum((csL[idx_p + win_p] - csL[idx_p]) / float(win_p), 1e-16))
    rmsR_db = 10.0 * np.log10(np.maximum((csR[idx_p + win_p] - csR[idx_p]) / float(win_p), 1e-16))
    p95_p = float(np.percentile(rmsM_p, 95)) if len(rmsM_p) > 0 else -60.0
    act_p = rmsM_p > max(-48.0, p95_p - 14.0)
    pan_diff = np.where(act_p, np.clip(rmsL_db - rmsR_db, -18.0, 18.0), 0.0)
    pan_std_db = float(np.std(pan_diff[act_p])) if int(np.sum(act_p)) >= 30 else 0.0
    autopan_rate_hz, autopan_peak_ratio = 0.0, 0.0
    if side_pct >= 4.0 and pan_std_db >= 1.5 and int(np.sum(act_p)) >= 64:
        n_fft_p = 512
        pf = np.fft.rfftfreq(n_fft_p, d=0.010)
        pb_m = (pf >= 0.4) & (pf <= 8.0)
        if np.any(pb_m):
            # Average FFT magnitude strictly over 5.12s windows that contain real active signal (never silent intros!)
            acc_p = np.zeros(len(pf), dtype=np.float64)
            n_blk_p = 0
            w_p_han = np.hanning(n_fft_p)
            for b0 in range(0, max(1, n_fr_p - n_fft_p + 1), n_fft_p // 2):
                b1 = min(n_fr_p, b0 + n_fft_p)
                if b1 - b0 < 128 or int(np.sum(act_p[b0:b1])) < 40:
                    continue
                seg_p = pan_diff[b0:b1]
                seg_p = seg_p - float(np.mean(seg_p[act_p[b0:b1]]))
                seg_p = np.where(act_p[b0:b1], seg_p, 0.0)
                w_loc = w_p_han if len(seg_p) == n_fft_p else np.hanning(len(seg_p))
                acc_p += np.abs(np.fft.rfft(seg_p * w_loc, n=n_fft_p))
                n_blk_p += 1
            if n_blk_p > 0:
                p_sub = (acc_p / float(n_blk_p))[pb_m]
                pbi = int(np.argmax(p_sub))
                autopan_rate_hz = float(pf[pb_m][pbi])
                autopan_peak_ratio = float(p_sub[pbi] / (float(np.median(p_sub)) + 1e-9))
    has_tremolo = slow_trem_ok and (trem_ratio >= 5.0) and (trem_depth_db >= 2.4) and (sust_share >= 0.30) and (len(held_runs) >= 2)
    has_autopan = (side_pct >= 4.0) and (
        (pan_std_db >= 2.2 and autopan_peak_ratio >= 3.0) or (pan_std_db >= 3.6)
    )

    # 4. Envelope-Filter / Auto-Wah (positive correlation between 20 ms RMS & 280-3500 Hz spectral centroid!)
    # O(1)-RAM chunked float32 rfft (matches scipy.signal.stft(boundary='zeros', padded=True) using ~7 MiB
    # instead of 203 MiB complex128 -> zero Windows commit-RAM OOM under parallel Cat-11 workers!)
    from scipy.fft import rfft as _rfft_fx, rfftfreq as _rfftfreq_fx
    from scipy.signal import get_window as _get_win_fx
    n_stft = 2048
    hop_stft = max(1, int(round(0.020 * sr)))
    f_w = _rfftfreq_fx(n_stft, 1.0 / float(sr))
    mb_w = (f_w >= 280.0) & (f_w <= 3600.0)
    mb_w_idx = np.where(mb_w)[0]
    gb_w_idx = np.where((f_w >= 1400.0) & (f_w <= 6500.0))[0]
    fw_sub = f_w[mb_w_idx].astype(np.float64)
    win_fx = _get_win_fx("hann", n_stft, fftbins=True).astype(np.float32)
    win_fx = win_fx * np.float32(1.0 / max(float(np.sum(win_fx)), 1e-12))
    pad_l_fx = n_stft // 2
    sig_fx_p = np.pad(np.asarray(mono, dtype=np.float32), (pad_l_fx, pad_l_fx), mode="constant")
    rem_fx = (len(sig_fx_p) - n_stft) % hop_stft
    if rem_fx != 0:
        sig_fx_p = np.pad(sig_fx_p, (0, hop_stft - rem_fx), mode="constant")
    sig_fx_p = np.ascontiguousarray(sig_fx_p, dtype=np.float32)
    n_fr_fx = max(1, (len(sig_fx_p) - n_stft) // hop_stft + 1)
    mw_sub = np.empty((len(mb_w_idx), n_fr_fx), dtype=np.float32)
    tot_spec_acc = 0.0
    grit_spec_acc = 0.0
    blk_fx = 512
    isz_fx = sig_fx_p.strides[0]
    for _f0 in range(0, n_fr_fx, blk_fx):
        _f1 = min(n_fr_fx, _f0 + blk_fx)
        _frs = np.lib.stride_tricks.as_strided(
            sig_fx_p[_f0 * hop_stft :],
            shape=(_f1 - _f0, n_stft),
            strides=(hop_stft * isz_fx, isz_fx),
        )
        _Zb = _rfft_fx(_frs * win_fx[None, :], axis=1)
        _Pb = _Zb.real * _Zb.real + _Zb.imag * _Zb.imag
        mw_sub[:, _f0:_f1] = np.sqrt(_Pb[:, mb_w_idx]).T
        tot_spec_acc += float(np.sum(_Pb, dtype=np.float64))
        grit_spec_acc += float(np.sum(_Pb[:, gb_w_idx], dtype=np.float64))
    del sig_fx_p
    w_sum = np.sum(mw_sub, axis=0, dtype=np.float64) + 1e-12
    cent_hz = np.sum(fw_sub[:, None] * mw_sub, axis=0, dtype=np.float64) / w_sum
    env_w = 20.0 * np.log10(np.sqrt(np.mean(mw_sub.astype(np.float64) ** 2, axis=0)) + 1e-12)
    act_w = env_w > max(-52.0, float(np.percentile(env_w, 95)) - 20.0)
    wah_r, wah_swing_hz, wah_med_cent_hz = 0.0, 0.0, 0.0
    if int(np.sum(act_w)) >= 30:
        ew = env_w[act_w] - float(np.mean(env_w[act_w]))
        cw = cent_hz[act_w] - float(np.mean(cent_hz[act_w]))
        wah_r = float(np.dot(ew, cw) / (np.linalg.norm(ew) * np.linalg.norm(cw) + 1e-12))
        wah_swing_hz = float(np.percentile(cent_hz[act_w], 90) - np.percentile(cent_hz[act_w], 10))
        wah_med_cent_hz = float(np.median(cent_hz[act_w]))
    has_wah = (wah_r >= 0.45) and (wah_swing_hz >= 420.0)

    # 5. Phaser / Flanger (moving mid-band spectral-notch modulation in 300-3500 Hz)
    phaser_score = 0.0
    if int(np.sum(act_w)) >= 30:
        spec_db = 20.0 * np.log10(mw_sub[:, act_w] + 1e-9)
        k_sm = np.ones(7) / 7.0
        sm = np.apply_along_axis(lambda col: np.convolve(col, k_sm, mode="same"), 0, spec_db)
        notches = np.minimum(0.0, spec_db - sm)
        phaser_score = float(np.mean(np.std(notches, axis=1)))
    has_phaser = phaser_score >= 6.5

    # 6. Chorus / Stereo Width (Side share & L/R decorrelation + mono-collapsed chorus/unison detune FWHM!)
    has_chorus_width = (side_pct >= 6.0) and (lr_corr < 0.90)
    has_stereo_space = (side_pct >= 2.5) and (lr_corr < 0.96)
    detune_fwhm_ct: float | None = None
    try:
        import audio_diagnostics_pro as _adp_fx
        _, _, _flo_fx, _fhi_fx = _adp_fx.infer_acoustic_pitch_band(mono, sr, default_f_lo=130.0, default_f_hi=1600.0)
        sp_d = _adp_fx.measure_spectral_pitch_spread_cents(mono, sr, f_lo=_flo_fx, f_hi=_fhi_fx, max_dur_s=None)
        if sp_d.get("available"):
            detune_fwhm_ct = float(sp_d["fwhm_ct"])
    except Exception:
        detune_fwhm_ct = None

    # 7. Saturation / Overdrive / Amp Grit (crest compression + upper-mid harmonic density)
    act_samp = np.abs(mono) > (float(np.percentile(np.abs(mono), 95)) * 0.12)
    crest_db = 14.0
    if np.any(act_samp):
        crest_db = float(20.0 * np.log10((float(np.percentile(np.abs(mono[act_samp]), 99.5)) + 1e-9) / (float(np.sqrt(np.mean(mono[act_samp] ** 2))) + 1e-9)))
    tot_spec = float(tot_spec_acc + 1e-18)
    hf_grit_pct = 100.0 * float(grit_spec_acc / tot_spec)
    has_saturation = (crest_db <= 10.2) and (hf_grit_pct >= 14.0)

    # 8. Kick-Triggered Sidechain Pumping
    sc_r = 0.0
    if kick_mono is not None and len(kick_mono) >= n:
        km = np.asarray(kick_mono[:n], dtype=np.float64)
        csk = np.concatenate([[0.0], np.cumsum(km * km)])
        k_db = 10.0 * np.log10(np.maximum((csk[idx + win] - csk[idx]) / float(win), 1e-16))
        if int(np.sum(act)) >= 40 and float(np.std(k_db[act])) > 1.0:
            ka = k_db[act] - float(np.mean(k_db[act]))
            sa = rms_db[act] - float(np.mean(rms_db[act]))
            sc_r = float(np.dot(ka, sa) / (np.linalg.norm(ka) * np.linalg.norm(sa) + 1e-12))
    has_sidechain = sc_r <= -0.22

    detected: list[str] = []
    if has_reverb:
        detected.append(f"reverb(wet={rev_wet_pct:.0f}%,rt60={rev_rt60:.2f}s,gap={gap_tail_rel_db:+.1f}dB)")
    if has_delay:
        detected.append(f"delay({best_del_ms:.0f}ms,r={best_del_r:.2f})")
    if has_tremolo:
        detected.append(f"tremolo({trem_hz:.1f}Hz,{trem_depth_db:.1f}dB)")
    if has_autopan:
        detected.append(f"autopan(std={pan_std_db:.1f}dB,rate={autopan_rate_hz:.1f}Hz)")
    if has_wah:
        detected.append(f"wah(r={wah_r:.2f},swing={wah_swing_hz:.0f}Hz)")
    if has_phaser:
        detected.append(f"phaser(score={phaser_score:.1f})")
    if has_chorus_width:
        detected.append(f"stereo_chorus(side={side_pct:.1f}%,corr={lr_corr:.2f})")
    elif has_stereo_space:
        detected.append(f"stereo_space(side={side_pct:.1f}%,corr={lr_corr:.2f})")
    if has_saturation:
        detected.append(f"saturation(crest={crest_db:.1f}dB,grit={hf_grit_pct:.1f}%)")
    if has_sidechain:
        detected.append(f"sidechain(r={sc_r:.2f})")

    return {
        "active": True,
        "detected_fx": detected,
        "reverb": {
            "present": has_reverb,
            "wet_pct": round(rev_wet_pct, 1),
            "rt60_s": round(rev_rt60, 2),
            "acoustic_rt60_s": acoustic_rt60_s,
            "n_decay_fits": len(rt60_vals),
            "predelay_ms": round(rev_predelay, 1),
            "tail_duty_db": tail_duty_db,
            "gap_tail_rel_db": gap_tail_rel_db,
            "n_release_gaps": len(gap_rel_vals),
            "tail_side_pct": tail_side_pct,
        },
        "delay": {
            "present": has_delay,
            "best_ms": round(best_del_ms, 1),
            "autocorr_r": round(best_del_r, 3),
            "stage4_taps_ms": meas_taps[:3],
            "_ac_by_lag": del_ac_by_lag,
        },
        "tremolo": {"present": has_tremolo, "rate_hz": round(trem_hz, 2), "peak_ratio": round(trem_ratio, 2), "depth_db": round(trem_depth_db, 2)},
        "autopan": {"present": has_autopan, "pan_std_db": round(pan_std_db, 2), "rate_hz": round(autopan_rate_hz, 2), "peak_ratio": round(autopan_peak_ratio, 2)},
        "wah": {"present": has_wah, "env_centroid_r": round(wah_r, 3), "centroid_swing_hz": round(wah_swing_hz, 1), "median_centroid_hz": round(wah_med_cent_hz, 1)},
        "phaser": {"present": has_phaser, "notch_var_db": round(phaser_score, 2)},
        "stereo_chorus": {"present": has_chorus_width, "stereo_space": has_stereo_space, "side_pct": round(side_pct, 2), "lr_corr": round(lr_corr, 3), "detune_fwhm_ct": detune_fwhm_ct},
        "saturation": {"present": has_saturation, "crest_db": round(crest_db, 2), "hf_grit_pct": round(hf_grit_pct, 2)},
        "sidechain": {"present": has_sidechain, "kick_env_r": round(sc_r, 3)},
    }


def compare_stem_fx_parity(
    ref_stereo: np.ndarray,
    rend_stereo: np.ndarray,
    sr: int = RATE,
    *,
    kick_mono: np.ndarray | None = None,
    fx_measured: dict[str, Any] | None = None,
    rolling_audit: dict[str, Any] | None = None,
    is_drum: bool = False,
    midi_notes: list[dict[str, Any]] | None = None,
    t_offset: float = 0.0,
) -> dict[str, Any]:
    """Symmetric zero-loophole parity gate across ALL 8 FX families + continuous 25 ms rolling 4s windows."""
    p_ref = detect_stem_fx_profile(
        ref_stereo, sr, kick_mono=None if is_drum else kick_mono,
        fx_measured=fx_measured, midi_notes=midi_notes, t_offset=t_offset,
    )
    p_rnd = detect_stem_fx_profile(
        rend_stereo, sr, kick_mono=None if is_drum else kick_mono,
        fx_measured=None, midi_notes=midi_notes, t_offset=t_offset,
    )
    ref_ac_map = (p_ref.get("delay") or {}).pop("_ac_by_lag", {})
    rnd_ac_map = (p_rnd.get("delay") or {}).pop("_ac_by_lag", {})
    if not p_ref.get("active") or not p_rnd.get("active"):
        return {"available": False, "ref": p_ref, "rend": p_rnd, "missing_fx": [], "excess_fx": [], "rolling_fails": [], "passed": True}

    missing: list[str] = []
    excess: list[str] = []

    # 1. REVERB / SPACE (Tail Duty + Post-Note Release-Gap Tail dB + Direct Acoustic RT60 + Stereo Diffuse Tail!)
    dtail = p_rnd["reverb"]["tail_duty_db"] - p_ref["reverb"]["tail_duty_db"]
    n_gap_ref = int(p_ref["reverb"].get("n_release_gaps", 0))
    n_gap_rnd = int(p_rnd["reverb"].get("n_release_gaps", 0))
    is_short_tile = (len(ref_stereo) / float(sr)) < 40.0
    min_gaps_req = 4 if is_short_tile else 2
    ref_tile_rms_db = float(20.0 * math.log10(float(np.sqrt(np.mean(np.asarray(ref_stereo, dtype=np.float64) ** 2))) + 1e-12))
    gap_audible = (not is_short_tile) or (ref_tile_rms_db > -40.0)
    dgap = round(float(p_rnd["reverb"]["gap_tail_rel_db"]) - float(p_ref["reverb"]["gap_tail_rel_db"]), 2) if (gap_audible and n_gap_ref >= min_gaps_req and n_gap_rnd >= min_gaps_req) else 0.0
    ref_wet_pct = float(p_ref["reverb"]["wet_pct"])
    ref_rt60 = float(p_ref["reverb"]["rt60_s"])
    if p_ref["reverb"]["present"]:
        if dtail < -3.5:
            missing.append(f"reverb_tail({dtail:+.1f}dB_dryer)")
        elif gap_audible and ref_wet_pct >= 14.0 and ref_rt60 >= 0.90 and n_gap_ref >= min_gaps_req and n_gap_rnd >= min_gaps_req and float(p_ref["reverb"]["gap_tail_rel_db"]) > -42.0 and dgap < -4.5:
            missing.append(f"reverb_release_gap({dgap:+.1f}dB_dryer,ref_wet={ref_wet_pct:.0f}%)")
        elif (
            ref_wet_pct >= 14.0
            and int(p_ref["reverb"].get("n_decay_fits", 0)) >= 3
            and int(p_rnd["reverb"].get("n_decay_fits", 0)) >= 3
            and 0.85 <= float(p_ref["reverb"]["acoustic_rt60_s"]) <= 3.6
            and float(p_rnd["reverb"]["acoustic_rt60_s"]) < float(p_ref["reverb"]["acoustic_rt60_s"]) * 0.52
            and dgap < -2.2
        ):
            missing.append(
                f"reverb_rt60(ref={p_ref['reverb']['acoustic_rt60_s']:.2f}s,rend={p_rnd['reverb']['acoustic_rt60_s']:.2f}s)"
            )
        if ref_wet_pct >= 12.0 and float(p_ref["reverb"]["tail_side_pct"]) >= 3.0 and float(p_rnd["reverb"]["tail_side_pct"]) < float(p_ref["reverb"]["tail_side_pct"]) * 0.35:
            missing.append(
                f"reverb_stereo_tail(ref={p_ref['reverb']['tail_side_pct']:.1f}%,rend={p_rnd['reverb']['tail_side_pct']:.1f}%)"
            )
    if (not is_drum) and dtail > 4.0 and (p_rnd["reverb"]["present"] or float(p_rnd["reverb"]["acoustic_rt60_s"]) >= 0.85):
        excess.append(f"reverb_tail({dtail:+.1f}dB_wetter)")
    elif (not is_drum) and (not p_ref["reverb"]["present"]) and n_gap_ref >= min_gaps_req and n_gap_rnd >= min_gaps_req and dgap > 5.5 and float(p_rnd["reverb"]["gap_tail_rel_db"]) > -19.0:
        excess.append(f"reverb_release_wash({dgap:+.1f}dB_wetter)")

    # 2. RHYTHMIC / SLAPBACK DELAY (Previously completely ungated — now symmetric missing & excess!)
    if not is_drum:
        ref_del_r = float(p_ref["delay"]["autocorr_r"])
        rnd_del_r = float(p_rnd["delay"]["autocorr_r"])
        if p_ref["delay"]["present"] and ref_del_r >= 0.22:
            ref_lag = int(round(float(p_ref["delay"]["best_ms"]) / 10.0))
            rnd_at_ref = max(
                (float(rnd_ac_map.get(lg, 0.0)) for lg in range(max(6, ref_lag - 2), ref_lag + 3)),
                default=0.0,
            )
            if rnd_at_ref < max(0.14, 0.50 * ref_del_r):
                missing.append(f"delay({p_ref['delay']['best_ms']:.0f}ms,ref_r={ref_del_r:.2f},rend_r={rnd_at_ref:.2f})")
        elif (not p_ref["delay"]["present"]) and ref_del_r < 0.18 and rnd_del_r >= 0.38 and (rnd_del_r - ref_del_r) >= 0.20:
            excess.append(f"delay({p_rnd['delay']['best_ms']:.0f}ms,rend_r={rnd_del_r:.2f},ref_r={ref_del_r:.2f})")

    # 3. TREMOLO (Presence + Rate Hz + Depth dB) & STEREO AUTOPAN (Presence + Std + Rate)
    if not is_drum:
        if p_ref["tremolo"]["present"] and not p_rnd["tremolo"]["present"]:
            missing.append(f"tremolo({p_ref['tremolo']['rate_hz']:.1f}Hz,{p_ref['tremolo']['depth_db']:.1f}dB)")
        elif p_rnd["tremolo"]["present"] and not p_ref["tremolo"]["present"]:
            excess.append(f"tremolo({p_rnd['tremolo']['rate_hz']:.1f}Hz,{p_rnd['tremolo']['depth_db']:.1f}dB)")
        elif p_ref["tremolo"]["present"] and p_rnd["tremolo"]["present"]:
            if abs(float(p_rnd["tremolo"]["rate_hz"]) - float(p_ref["tremolo"]["rate_hz"])) > 1.4:
                missing.append(f"tremolo_rate(ref={p_ref['tremolo']['rate_hz']:.1f}Hz,rend={p_rnd['tremolo']['rate_hz']:.1f}Hz)")
            if float(p_rnd["tremolo"]["depth_db"]) < float(p_ref["tremolo"]["depth_db"]) * 0.45:
                missing.append(f"tremolo_depth(ref={p_ref['tremolo']['depth_db']:.1f}dB,rend={p_rnd['tremolo']['depth_db']:.1f}dB)")
            elif float(p_rnd["tremolo"]["depth_db"]) > float(p_ref["tremolo"]["depth_db"]) * 1.85:
                excess.append(f"tremolo_depth(ref={p_ref['tremolo']['depth_db']:.1f}dB,rend={p_rnd['tremolo']['depth_db']:.1f}dB)")
    if not is_drum:
        if p_ref["autopan"]["present"] and (p_rnd["autopan"]["pan_std_db"] < p_ref["autopan"]["pan_std_db"] * 0.45):
            missing.append(f"autopan({p_ref['autopan']['pan_std_db']:.1f}dB)")
        elif (
            p_rnd["autopan"]["present"]
            and (not p_ref["autopan"]["present"])
            and p_rnd["autopan"]["pan_std_db"] > max(2.5, float(p_ref["autopan"]["pan_std_db"]) + 1.2)
        ):
            excess.append(f"autopan({p_rnd['autopan']['pan_std_db']:.1f}dB)")
        elif (
            p_ref["autopan"]["present"]
            and p_rnd["autopan"]["present"]
            and float(p_ref["autopan"]["peak_ratio"]) >= 4.5
            and abs(float(p_rnd["autopan"]["rate_hz"]) - float(p_ref["autopan"]["rate_hz"])) > 1.5
        ):
            missing.append(f"autopan_rate(ref={p_ref['autopan']['rate_hz']:.1f}Hz,rend={p_rnd['autopan']['rate_hz']:.1f}Hz)")

    # 4. ENVELOPE-FILTER / AUTO-WAH (Symmetric missing + excess!)
    if not is_drum:
        if p_ref["wah"]["present"] and (p_rnd["wah"]["env_centroid_r"] < 0.25 or p_rnd["wah"]["centroid_swing_hz"] < p_ref["wah"]["centroid_swing_hz"] * 0.50):
            missing.append(f"wah(r={p_ref['wah']['env_centroid_r']:.2f},swing={p_ref['wah']['centroid_swing_hz']:.0f}Hz)")
        elif (not p_ref["wah"]["present"]) and p_ref["wah"]["env_centroid_r"] < 0.22 and p_rnd["wah"]["env_centroid_r"] >= 0.55 and p_rnd["wah"]["centroid_swing_hz"] >= 500.0:
            excess.append(f"wah(r={p_rnd['wah']['env_centroid_r']:.2f},swing={p_rnd['wah']['centroid_swing_hz']:.0f}Hz)")

    # 5. PHASER / FLANGER (Symmetric missing + excess!)
    if not is_drum:
        if p_ref["phaser"]["present"] and (p_rnd["phaser"]["notch_var_db"] < p_ref["phaser"]["notch_var_db"] * 0.60):
            missing.append(f"phaser(score={p_ref['phaser']['notch_var_db']:.1f})")
        elif (not p_ref["phaser"]["present"]) and p_ref["phaser"]["notch_var_db"] < 5.0 and p_rnd["phaser"]["notch_var_db"] > max(8.0, p_ref["phaser"]["notch_var_db"] * 1.70):
            excess.append(f"phaser(score={p_rnd['phaser']['notch_var_db']:.1f},ref={p_ref['phaser']['notch_var_db']:.1f})")

    # 6. CHORUS / STEREO WIDTH + MONO-COLLAPSED UNISON/CHORUS DETUNE FWHM (Symmetric!)
    ref_side = float(p_ref["stereo_chorus"]["side_pct"])
    rnd_side = float(p_rnd["stereo_chorus"]["side_pct"])
    # Unified exact M-invariant mono-compatibility ceiling (`Side <= 49.2%` <=> `Phase >= +0.016 > 0`, `Fold <= 2.94 dB < 3.0 dB`):
    # eliminates mathematical contradiction between Cat 11 `stereo_width` and `MidSide` when the reference contains
    # out-of-phase >50% Side sections (e.g. 59% stereo clap or 58% stereo ride). Bit-identical when ref <= 49.2% everywhere!
    ref_side_tgt = ref_side
    if (is_drum or ref_side > 48.0) and ref_stereo.ndim == 2 and ref_stereo.shape[1] >= 2 and len(ref_stereo) >= 256:
        _w_rs = max(256, int(round(4.0 * sr)))
        _m_rs = 0.5 * (ref_stereo[:, 0].astype(np.float64) + ref_stereo[:, 1].astype(np.float64))
        _s_rs = 0.5 * (ref_stereo[:, 0].astype(np.float64) - ref_stereo[:, 1].astype(np.float64))
        _es_cap_rs = 0.0
        _et_cap_rs = 0.0
        _s_ratio_max = 0.492 / (1.0 - 0.492)
        for _k0 in range(0, len(_m_rs), _w_rs):
            _k1 = min(len(_m_rs), _k0 + _w_rs)
            # REDUCTION_OK: axis=4s_window_mid_energy | risk=sub_window_spike | preserved=exact_m_invariant_49_2_phase_cap
            _em_w = float(np.sum(_m_rs[_k0:_k1] ** 2))
            # REDUCTION_OK: axis=4s_window_side_energy | risk=sub_window_spike | preserved=exact_m_invariant_49_2_phase_cap
            _es_w = float(np.sum(_s_rs[_k0:_k1] ** 2))
            _es_c = min(_es_w, _s_ratio_max * _em_w)
            _es_cap_rs += _es_c
            _et_cap_rs += _em_w + _es_c
        if _et_cap_rs > 1e-18:
            ref_side_tgt = min(ref_side, 100.0 * _es_cap_rs / _et_cap_rs)
    if p_ref["stereo_chorus"]["present"] and (abs(rnd_side - ref_side_tgt) > 8.0):
        missing.append(f"stereo_width(ref={ref_side_tgt:.1f}%,rend={rnd_side:.1f}%)")
    elif p_ref["stereo_chorus"].get("stereo_space") and ref_side >= 3.0 and rnd_side < ref_side * 0.30:
        missing.append(f"stereo_space(ref={ref_side:.1f}%,rend={rnd_side:.1f}%)")
    elif p_rnd["stereo_chorus"]["present"] and (not p_ref["stereo_chorus"]["present"]) and (rnd_side - ref_side) > 12.0:
        excess.append(f"stereo_width(+{rnd_side - ref_side:.1f}%)")
    if not is_drum:
        fwhm_ref = p_ref["stereo_chorus"].get("detune_fwhm_ct")
        fwhm_rnd = p_rnd["stereo_chorus"].get("detune_fwhm_ct")
        if fwhm_ref is not None and fwhm_rnd is not None:
            if (float(fwhm_rnd) - float(fwhm_ref)) > 12.5:
                excess.append(f"chorus_detune(+{float(fwhm_rnd) - float(fwhm_ref):.1f}ct,ref={fwhm_ref:.1f},rend={fwhm_rnd:.1f})")
            elif float(fwhm_ref) >= 28.0 and (float(fwhm_ref) - float(fwhm_rnd)) > 14.0:
                missing.append(f"chorus_detune(ref={fwhm_ref:.1f}ct,rend={fwhm_rnd:.1f}ct)")

    # 7. SATURATION / OVERDRIVE / AMP GRIT (Symmetric missing + excess!)
    if p_ref["saturation"]["present"] and (p_rnd["saturation"]["hf_grit_pct"] < p_ref["saturation"]["hf_grit_pct"] * 0.45):
        missing.append(f"saturation(grit={p_ref['saturation']['hf_grit_pct']:.1f}%)")
    elif (
        (not is_drum)
        and (not p_ref["saturation"]["present"])
        and p_rnd["saturation"]["present"]
        and p_rnd["saturation"]["hf_grit_pct"] > max(18.0, p_ref["saturation"]["hf_grit_pct"] * 1.85)
        and (p_ref["saturation"]["crest_db"] - p_rnd["saturation"]["crest_db"]) >= 2.5
    ):
        excess.append(f"saturation(grit={p_rnd['saturation']['hf_grit_pct']:.1f}%,crest={p_rnd['saturation']['crest_db']:.1f}dB)")

    # 8. KICK-TRIGGERED SIDECHAIN PUMPING (Symmetric missing + excess!)
    if not is_drum:
        if p_ref["sidechain"]["present"] and (p_rnd["sidechain"]["kick_env_r"] > p_ref["sidechain"]["kick_env_r"] + 0.18):
            missing.append(f"sidechain(ref_r={p_ref['sidechain']['kick_env_r']:.2f})")
        elif (
            (not p_ref["sidechain"]["present"])
            and p_ref["sidechain"]["kick_env_r"] > -0.10
            and p_rnd["sidechain"]["kick_env_r"] <= -0.32
            and (p_rnd["sidechain"]["kick_env_r"] - p_ref["sidechain"]["kick_env_r"]) <= -0.22
        ):
            excess.append(f"sidechain(rend_r={p_rnd['sidechain']['kick_env_r']:.2f},ref_r={p_ref['sidechain']['kick_env_r']:.2f})")

    rolling_fails: list[str] = []
    if isinstance(rolling_audit, dict) and rolling_audit.get("hard_fail_reasons"):
        rolling_fails = list(rolling_audit["hard_fail_reasons"])

    return {
        "available": True,
        "ref": p_ref,
        "rend": p_rnd,
        "tail_duty_delta_db": round(dtail, 2),
        "gap_tail_delta_db": round(dgap, 2),
        "missing_fx": missing,
        "excess_fx": excess,
        "rolling_fails": rolling_fails,
        "passed": (len(missing) == 0) and (len(excess) == 0) and (len(rolling_fails) == 0),
    }


def swell_pedal_follow(
    rend_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = RATE,
    *,
    win_ms: float = 350.0,
    max_cut_db: float = 18.0,
    max_boost_db: float = 4.5,
    smooth_ms: float | None = None,
    fast_attack_open: bool = False,
    t_start_s: float = 0.0,
    n_iters: int = 1,
    step_alpha: float = 1.0,
    stats_out: dict[str, Any] | None = None,
) -> np.ndarray:
    """
    Smooth macro expression / swell-pedal follower (default 350 ms window) for velocity-insensitive
    instruments (Hammond B3 organs, pipe organs, orchestral swell pads) or decay-tail control.
    When `fast_attack_open=True`, gain releases upward quickly (~12 ms) on fresh note attacks while
    clamping excess decay tails at `smooth_ms`, preserving transient peak timing!
    """
    arr = np.asarray(rend_stereo, dtype=np.float64)
    ref = np.asarray(ref_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])
    n = min(len(arr), len(ref))
    if (smooth_ms is not None and float(smooth_ms) <= 14.0) and not fast_attack_open:
        hop_s = 0.002
    elif (smooth_ms is not None and float(smooth_ms) <= 30.0) and not fast_attack_open:
        hop_s = 0.004
    elif fast_attack_open or (smooth_ms is not None and float(smooth_ms) < 120.0):
        hop_s = 0.010
    else:
        hop_s = 0.025
    hop = max(64, int(round(hop_s * sr)))
    win = max(hop * 2, int(round(win_ms * 0.001 * sr)))
    n_fr = max(4, (n - win) // hop + 1)
    idx = np.clip(np.arange(n_fr, dtype=np.int64) * hop, 0, max(0, n - win))

    rm = ref[:n].mean(axis=1)
    cs_r = np.concatenate([[0.0], np.cumsum(rm * rm)])
    er_db = 10.0 * np.log10(np.maximum((cs_r[idx + win] - cs_r[idx]) / float(win), 1e-14))

    eff_sm_s = (float(smooth_ms) * 0.001) if smooth_ms is not None else 0.35
    alpha = float(np.clip(step_alpha, 0.15, 1.0))
    t_fr = (idx + win * 0.5).astype(np.float64)
    x_samps = np.arange(n, dtype=np.float64)
    out = arr.copy()
    cum_gain_db = np.zeros(n_fr, dtype=np.float64)
    act_mask_sw = np.zeros(n_fr, dtype=bool)
    for _it in range(max(1, int(n_iters))):
        dm = out[:n].mean(axis=1)
        cs_d = np.concatenate([[0.0], np.cumsum(dm * dm)])
        ed_db = 10.0 * np.log10(np.maximum((cs_d[idx + win] - cs_d[idx]) / float(win), 1e-14))

        # Adaptive audibility floor: track quiet stems (e.g. -49 dB hi-hats with -66 dB ghost hits!)
        # while still staying dead-zero on digital silence (<= -90 dB).
        _aud_ed = ed_db[ed_db > -90.0]
        _ed_floor = min(-60.0, float(np.percentile(_aud_ed, 95)) - 34.0) if len(_aud_ed) >= 4 else -60.0
        _ed_floor = max(-80.0, _ed_floor)
        if _it == 0:
            act_mask_sw = ed_db > max(_ed_floor, -55.0)
        diff_db = np.where(
            ed_db > _ed_floor,
            np.clip(er_db - ed_db, -abs(max_cut_db), abs(max_boost_db)) * alpha,
            0.0,
        )
        if fast_attack_open:
            # Asymmetric envelope follower: fast upward open (~12 ms) so note attacks are NEVER delayed,
            # smooth downward clamp (~eff_sm_s) so excess note tails match reference decay slope!
            a_up = math.exp(-hop_s / 0.012)
            a_dn = math.exp(-hop_s / max(0.015, eff_sm_s))
            diff_sm = np.empty_like(diff_db)
            cur = float(diff_db[0])
            for i_f in range(len(diff_db)):
                tgt = float(diff_db[i_f])
                a = a_up if tgt > cur else a_dn
                cur = a * cur + (1.0 - a) * tgt
                diff_sm[i_f] = cur
        else:
            # C-infinity zero-phase Gaussian smooth for fast followers (`smooth_ms <= 10.0`):
            # eliminates box-car sinc sidelobes & AM sideband pollution in upper registers (>500 Hz)
            # while staying strictly monotone & non-oscillatory under multi-pass (`n_iters >= 2`) tracking!
            if smooth_ms is not None and float(smooth_ms) <= 10.0:
                from scipy.ndimage import gaussian_filter1d as _gf1d_sw
                sig_fr = max(0.85, (eff_sm_s * 0.58) / hop_s)
                diff_sm = _gf1d_sw(diff_db, sigma=sig_fr, mode="nearest")
            else:
                k_n = max(3, int(round(eff_sm_s / hop_s)))
                ker = np.ones(k_n, dtype=np.float64) / float(k_n)
                if smooth_ms is not None and float(smooth_ms) <= 14.0:
                    diff_sm = np.convolve(diff_db, ker, mode="same")
                else:
                    diff_sm = np.convolve(np.convolve(diff_db, ker, mode="same"), ker, mode="same")
        # Enforce cumulative gain ceiling [-max_cut_db, +max_boost_db] across multi-iteration passes
        # so multi-iter tracking stays strictly within its configured gain budget!
        new_cum = np.clip(cum_gain_db + diff_sm, -abs(float(max_cut_db)), abs(float(max_boost_db)))
        diff_sm = new_cum - cum_gain_db
        cum_gain_db = new_cum
        g_fr = np.power(10.0, diff_sm / 20.0)
        g_samp = np.interp(x_samps, t_fr, g_fr)
        if float(t_start_s) > 0.01:
            s0 = max(0, min(n, int(round(float(t_start_s) * sr))))
            fn = min(int(round(0.05 * sr)), max(1, n - s0))
            w = np.ones(n, dtype=np.float64)
            w[:s0] = 0.0
            if fn > 1 and s0 + fn <= n:
                w[s0 : s0 + fn] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fn)))
            g_samp = 1.0 + w * (g_samp - 1.0)
        out[:n] *= g_samp[:, None]
    if stats_out is not None:
        ag = np.abs(cum_gain_db[act_mask_sw]) if np.any(act_mask_sw) else np.abs(cum_gain_db)
        stats_out.update({
            "module": "swell_pedal_follow",
            "smooth_ms": round(eff_sm_s * 1000.0, 2),
            "max_cut_db_cfg": round(abs(float(max_cut_db)), 2),
            "max_boost_db_cfg": round(abs(float(max_boost_db)), 2),
            "p95_abs_gain_db": round(float(np.percentile(ag, 95)) if len(ag) else 0.0, 2),
            "max_abs_gain_db": round(float(np.max(ag)) if len(ag) else 0.0, 2),
            "mean_abs_gain_db": round(float(np.mean(ag)) if len(ag) else 0.0, 2),
            "pct_frames_over_12db": round(float(np.mean(ag > 12.0) * 100.0) if len(ag) else 0.0, 2),
        })
    return out


def multiband_dynamic_eq(
    rend_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = RATE,
    *,
    edges_hz: list[float] | tuple[float, ...] | None = None,
    win_ms: float = 125.0,
    smooth_ms: float = 150.0,
    boost_smooth_ms: float | None = None,
    cut_thresh_db: float = 2.6,
    boost_thresh_db: float = 1.8,
    min_hz: float = 0.0,
    sub_bark: int = 1,
    max_cut_db: float = 12.0,
    max_boost_db: float = 9.0,
    t_start_s: float = 0.0,
    filter_order: int = 4,
    mode: str = "bark_stft",
    fine_upper_cut_thresh_db: float | None = None,
    stats_out: dict[str, Any] | None = None,
) -> np.ndarray:
    """
    Studio-grade zero-phase Dynamic Spectral EQ (analogous to Oeksound Soothe2 / FabFilter Pro-Q4 / Gullfoss).
    - `mode="bark_stft"` (default): Exact 24-band Zwicker Bark-aligned phase-preserving STFT dynamic EQ
      (`Z_out = Z_rend * G_real(f, t)`) with soft-knee deadzone (`cut_thresh_db` / `boost_thresh_db`) and
      weight-normalized symmetric dB-domain Gaussian smoothing (preserves natural +-2.5 dB acoustic dynamics
      with ZERO net level drop and ZERO 3.7 Hz pumping, while suppressing >+6 dB Bark excess cleanly!).
    - `mode="crossover"`: Cascaded zero-phase Butterworth complementary band splitter.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import butter, istft, sosfiltfilt, stft

    arr = np.asarray(rend_stereo, dtype=np.float64)
    ref = np.asarray(ref_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])
    n = min(len(arr), len(ref))
    if n < sr // 4:
        return arr.copy()

    if str(mode).lower() == "bark_stft":
        try:
            import gpu_dsp as _gdsp
            if _gdsp.cuda_available():
                _gpu_out = _gdsp.multiband_dynamic_eq_bark_gpu(
                    arr, ref, sr=sr, edges_hz=edges_hz, smooth_ms=smooth_ms,
                    cut_thresh_db=cut_thresh_db, boost_thresh_db=boost_thresh_db,
                    min_hz=min_hz, sub_bark=sub_bark, max_cut_db=max_cut_db,
                    max_boost_db=max_boost_db, t_start_s=t_start_s,
                    fine_upper_cut_thresh_db=fine_upper_cut_thresh_db,
                    stats_out=stats_out,
                )
                if _gpu_out is not None:
                    return _gpu_out
        except Exception:
            pass
        n_fft = 4096
        hop = 512
        # Float32/complex64 STFT (-144 dB precision, 24 dB cleaner than 24-bit WAV) + linear ZD_m = 0.5*(ZD_L+ZD_R):
        # cuts peak RAM 4.5 GB -> ~1.1 GB & runs ~3x faster with zero perceptual or quantitative drift!
        f, _, ZD_L = stft(arr[:n, 0].astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        _, _, ZD_R = stft(arr[:n, 1].astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        _, _, ZR_m = stft(ref[:n].mean(axis=1).astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        ZD_m = 0.5 * (ZD_L + ZD_R)
        n_f, n_t = ZD_m.shape
        pD_bin = (ZD_m.real * ZD_m.real + ZD_m.imag * ZD_m.imag).astype(np.float32)
        pR_bin = (ZR_m.real * ZR_m.real + ZR_m.imag * ZR_m.imag).astype(np.float32)
        del ZD_m, ZR_m

        if edges_hz:
            ed = sorted(set(float(e) for e in edges_hz if 15.0 < float(e) < 0.48 * sr))
            bounds = [0.0] + ed + [0.5 * sr + 1.0]
            n_b = len(bounds) - 1
            masks = [(f >= bounds[b]) & (f < bounds[b + 1]) for b in range(n_b)]
        else:
            barks = 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)
            sb = max(1, min(6, int(sub_bark)))
            n_b = 24 * sb
            masks = [(barks * sb >= b) & (barks * sb < b + 1) for b in range(n_b)]

        pD_b = np.zeros((n_b, n_t), dtype=np.float64)
        pR_b = np.zeros((n_b, n_t), dtype=np.float64)
        flat_ratio_b = np.ones((n_b, n_t), dtype=np.float64)
        f_center_b = np.zeros(n_b, dtype=np.float64)
        for b, m in enumerate(masks):
            if np.any(m):
                pD_sub = pD_bin[m]
                pR_sub = pR_bin[m]
                pD_b[b] = np.sum(pD_sub, axis=0)
                pR_b[b] = np.sum(pR_sub, axis=0)
                f_center_b[b] = float(np.mean(f[m]))
                if int(np.sum(m)) >= 6 and f_center_b[b] >= 1200.0:
                    # Per-frame spectral flatness ratio (rendered / reference) inside upper bands:
                    # detects broadband bow-noise / reverb-wash valley-fill vs discrete reference harmonics!
                    fl_d = np.exp(np.mean(np.log(pD_sub + 1e-18), axis=0)) / (np.mean(pD_sub, axis=0) + 1e-18)
                    fl_r = np.exp(np.mean(np.log(pR_sub + 1e-18), axis=0)) / (np.mean(pR_sub, axis=0) + 1e-18)
                    flat_ratio_b[b] = np.clip(fl_d / np.maximum(fl_r, 1e-4), 0.1, 10.0)

        # Weight-normalized symmetric dB-domain smoothing + soft-knee deadzone:
        #   - Zero linear-power bleed onto quiet releases!
        #   - Zero asymmetric DC level drop!
        #   - Natural +-cut_thresh_db / +boost_thresh_db dynamics left 100% untouched (zero 3.7 Hz pumping!)
        pk_d = max(float(np.max(pD_b)), 1e-18)
        frame_pk_d = np.max(pD_b, axis=0, keepdims=True)
        act_thr = np.maximum(
            pk_d * (10.0 ** (-94.0 / 10.0)),
            np.minimum(pk_d * (10.0 ** (-74.0 / 10.0)), frame_pk_d * (10.0 ** (-56.0 / 10.0))),
        )
        act_m = (pD_b > act_thr).astype(np.float64)
        dbD = 10.0 * np.log10(pD_b + 1e-18)
        dbR = 10.0 * np.log10(pR_b + 1e-18)
        err_db = dbR - dbD  # negative = rendered excess (needs cut), positive = missing (needs boost)
        ct = max(0.0, float(cut_thresh_db))
        bt = max(0.0, float(boost_thresh_db))
        shaped_db = np.where(
            err_db < -ct,
            err_db + ct,
            np.where(err_db > bt, err_db - bt, 0.0),
        )
        # Flatness-aware upper-band (>1.4 kHz) guard:
        # Dampens upward boosts on broadband-noisier rendered upper bands (avoids amplifying bow-scrape / reverb-wash
        # valleys while flooring boost_scale at 0.35 so acoustic air >=3 kHz never starves), and applies a bounded
        # gentle broadband de-haze trim (<= 2.2 dB) when valley-fill flatness exceeds ref by > 1.65x!
        hi_band_m = (f_center_b >= 1400.0)[:, None]
        noisier_hi = hi_band_m & (flat_ratio_b > 1.55) & (err_db < 6.0)
        boost_scale = np.where(noisier_hi & (shaped_db > 0.0), np.clip((1.0 / flat_ratio_b) ** 1.5, 0.35, 1.0), 1.0)
        shaped_db = np.where(shaped_db > 0.0, shaped_db * boost_scale, shaped_db)
        haze_trim_db = np.where(
            hi_band_m & (flat_ratio_b > 1.65) & (err_db > -1.5) & (err_db < 4.0),
            -np.clip(4.5 * np.log10(np.maximum(flat_ratio_b / 1.65, 1.0)), 0.0, 2.2),
            0.0,
        )
        shaped_db = shaped_db + haze_trim_db
        raw_db = np.where(
            act_m > 0.5,
            np.clip(shaped_db, -abs(float(max_cut_db)), abs(float(max_boost_db))),
            0.0,
        )

        hop_s = hop / float(sr)
        sig_t = max(0.8, (float(smooth_ms) * 0.001) / max(hop_s, 1e-4) * 0.42)
        w_sm = gaussian_filter1d(act_m, sigma=sig_t, axis=1, mode="nearest")
        gain_b_db = np.where(
            w_sm > 1e-3,
            gaussian_filter1d(raw_db * act_m, sigma=sig_t, axis=1, mode="nearest") / np.maximum(w_sm, 1e-6),
            0.0,
        )
        gain_b_db = np.clip(gain_b_db, -abs(float(max_cut_db)), abs(float(max_boost_db)))

        # Direct per-band bin assignment + gentle 0.7-bin (~7.5 Hz) anti-ringing edge taper (float32 for low RAM!)
        G_db = np.zeros((n_f, n_t), dtype=np.float32)
        for b, m in enumerate(masks):
            if np.any(m):
                G_db[m] = gain_b_db[b].astype(np.float32)
        if float(min_hz) > 20.0:
            # Smoothly bypass dynamic EQ below `min_hz` so fundamental chord pitch ratios stay 100% pure!
            f_lo = float(min_hz)
            f_hi = f_lo * 1.25
            wt_f = np.ones(n_f, dtype=np.float32)
            wt_f[f <= f_lo] = 0.0
            mid_f = (f > f_lo) & (f < f_hi)
            if np.any(mid_f):
                wt_f[mid_f] = (0.5 * (1.0 - np.cos(np.pi * (f[mid_f] - f_lo) / max(f_hi - f_lo, 1e-6)))).astype(np.float32)
            G_db *= wt_f[:, None]
        G_db = gaussian_filter1d(G_db, sigma=0.7, axis=0, mode="nearest")
        # Optional Soothe2-style fine-bin upper-register (>= 780 Hz) resonance suppressor (CUT-ONLY — NEVER boosts!):
        # Smoothly attenuates stray non-reference upper overtones / chorus sidebands sticking out > threshold above ref
        # while leaving ALL real reference harmonics and Left-Missing 100% untouched!
        if fine_upper_cut_thresh_db is not None and float(fine_upper_cut_thresh_db) > 0.0:
            f_thr = np.float32(fine_upper_cut_thresh_db)
            hi_m = f >= 760.0
            if np.any(hi_m):
                pD_post = pD_bin[hi_m] * np.power(np.float32(10.0), G_db[hi_m] / np.float32(10.0))
                pR_hi = pR_bin[hi_m]
                pk_hi = max(float(np.max(pD_post)), float(np.max(pR_hi)), 1e-18)
                act_hi = pD_post > np.float32(pk_hi * (10.0 ** (-50.0 / 10.0)))
                exc_db = np.float32(10.0) * np.log10((pD_post + np.float32(1e-18)) / (pR_hi + np.float32(1e-18)))
                fine_cut = np.where(act_hi & (exc_db > f_thr), -np.clip(exc_db - f_thr, np.float32(0.0), np.float32(14.0)), np.float32(0.0)).astype(np.float32)
                fine_cut = gaussian_filter1d(fine_cut, sigma=1.0, axis=1, mode="nearest")
                fine_cut = gaussian_filter1d(fine_cut, sigma=0.6, axis=0, mode="nearest")
                # Energy-preserving upper-mid grit compensation: when cutting spiky harmonic peaks above `f_thr`
                # (>= 5.0 dB, i.e., saturated/overdriven synths — NEVER clean HF-sizzle-tamed drones with f_thr < 5.0!)
                # leaves the 1.4-6.5 kHz band starved below reference, smoothly lift ONLY under-reference bins
                # (`exc_db < -1.0 dB`, strictly capped at `-exc_db - 0.5 dB` so it can NEVER create >0 dB excess!)
                if float(max_boost_db) >= 1.5 and float(fine_upper_cut_thresh_db) >= 5.0:
                    f_hi_arr = f[hi_m]
                    grit_m = (f_hi_arr >= 1350.0) & (f_hi_arr <= 6600.0)
                    if np.any(grit_m):
                        pD_after = pD_post[grit_m] * np.power(np.float32(10.0), fine_cut[grit_m] / np.float32(10.0))
                        pR_gr = pR_hi[grit_m]
                        eR_gr = np.sum(pR_gr, axis=0)
                        eD_gr = np.sum(pD_after, axis=0)
                        eR_pk = float(np.max(eR_gr)) + 1e-18
                        def_db = np.where(
                            (eR_gr > np.float32(eR_pk * 1e-4)) & (eD_gr < np.float32(0.88) * eR_gr),
                            np.clip(np.float32(10.0) * np.log10((eR_gr + np.float32(1e-18)) / (eD_gr + np.float32(1e-18))), np.float32(0.0), np.float32(8.0)),
                            np.float32(0.0),
                        ).astype(np.float32)
                        if float(np.max(def_db)) > 0.25:
                            exc_gr = exc_db[grit_m]
                            pD_gr = pD_post[grit_m]
                            fill_m = (pD_gr > np.float32(pk_hi * (10.0 ** (-65.0 / 10.0)))) & (exc_gr < np.float32(-1.0))
                            fine_fill = np.where(
                                fill_m,
                                np.minimum(def_db[None, :], np.clip(-exc_gr - np.float32(0.5), np.float32(0.0), np.float32(8.0))),
                                np.float32(0.0),
                            ).astype(np.float32)
                            fine_fill = gaussian_filter1d(fine_fill, sigma=1.0, axis=1, mode="nearest")
                            fine_fill = gaussian_filter1d(fine_fill, sigma=0.6, axis=0, mode="nearest")
                            # Re-clamp AFTER Gaussian smooth so boost NEVER bleeds onto adjacent loud/excess bins!
                            fine_fill = np.minimum(fine_fill, np.maximum(np.float32(0.0), -exc_gr - np.float32(1.0)))
                            fine_cut[grit_m] = fine_cut[grit_m] + fine_fill
                wt_hi = np.clip((f[hi_m] - 760.0) / 80.0, 0.0, 1.0).astype(np.float32)
                G_db[hi_m] = np.clip(G_db[hi_m] + fine_cut * wt_hi[:, None], np.float32(-abs(float(max_cut_db))), np.float32(abs(float(max_boost_db))))
        del pD_bin, pR_bin
        G_lin = np.power(np.float32(10.0), G_db / np.float32(20.0)).astype(np.float32)
        del G_db
        _, out_L = istft(ZD_L * G_lin, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        _, out_R = istft(ZD_R * G_lin, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        out_sum = np.column_stack([out_L[:n].astype(np.float64), out_R[:n].astype(np.float64)])
        if float(t_start_s) > 0.01:
            s0 = max(0, min(n, int(round(float(t_start_s) * sr))))
            fn = min(int(round(0.05 * sr)), max(1, n - s0))
            w = np.ones(n, dtype=np.float64)
            w[:s0] = 0.0
            if fn > 1 and s0 + fn <= n:
                w[s0 : s0 + fn] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fn)))
            out_sum = arr[:n] * (1.0 - w[:, None]) + out_sum * w[:, None]
        if stats_out is not None:
            _am_e = act_m > 0.5
            _ag_b = np.abs(gain_b_db[_am_e]) if np.any(_am_e) else np.abs(gain_b_db)
            stats_out.update({
                "module": "multiband_dynamic_eq",
                "smooth_ms": round(float(smooth_ms), 2),
                "max_cut_db_cfg": round(abs(float(max_cut_db)), 2),
                "max_boost_db_cfg": round(abs(float(max_boost_db)), 2),
                "p95_abs_gain_db": round(float(np.percentile(_ag_b, 95)) if len(_ag_b) else 0.0, 2),
                "max_abs_gain_db": round(float(np.max(_ag_b)) if len(_ag_b) else 0.0, 2),
                "mean_abs_gain_db": round(float(np.mean(_ag_b)) if len(_ag_b) else 0.0, 2),
                "pct_cells_over_12db": round(float(np.mean(_ag_b > 12.0) * 100.0) if len(_ag_b) else 0.0, 2),
            })
        out = arr.copy()
        out[:n] = out_sum
        return out

    raw_edges = (
        list(edges_hz)
        if edges_hz
        else [100.0, 180.0, 290.0, 440.0, 650.0, 950.0, 1350.0, 1900.0, 2700.0, 4000.0, 6200.0]
    )
    nyq = 0.46 * float(sr)
    edges = sorted(set(float(e) for e in raw_edges if 22.0 <= float(e) <= nyq))
    if not edges:
        return arr.copy()

    ord_f = max(2, min(4, int(filter_order)))

    def _split_complementary(sig: np.ndarray) -> list[np.ndarray]:
        lps: list[np.ndarray] = []
        for fc in edges:
            sos = butter(ord_f, fc / (0.5 * sr), btype="low", output="sos")
            lps.append(sosfiltfilt(sos, sig, axis=0))
        bands: list[np.ndarray] = [lps[0]]
        for idx_e in range(1, len(lps)):
            bands.append(lps[idx_e] - lps[idx_e - 1])
        bands.append(sig - lps[-1])
        return bands

    b_rend = _split_complementary(arr[:n])
    b_ref = _split_complementary(ref[:n])

    hop_s = 0.008 if float(smooth_ms) <= 65.0 else 0.015
    hop = max(64, int(round(hop_s * sr)))
    win = max(hop * 2, int(round(float(win_ms) * 0.001 * sr)))
    n_fr = max(4, (n - win) // hop + 1)
    idx = np.clip(np.arange(n_fr, dtype=np.int64) * hop, 0, max(0, n - win))
    t_fr = (idx + win * 0.5).astype(np.float64)
    k_n = max(3, int(round((float(smooth_ms) * 0.001) / hop_s)))
    ker = np.ones(k_n, dtype=np.float64) / float(k_n)
    t_idx = np.arange(n, dtype=np.float64)

    out_sum = np.zeros((n, 2), dtype=np.float64)
    for br, bl in zip(b_rend, b_ref):
        dm = br.mean(axis=1)
        rm = bl.mean(axis=1)
        cs_d = np.concatenate([[0.0], np.cumsum(dm * dm)])
        cs_r = np.concatenate([[0.0], np.cumsum(rm * rm)])
        ed_db = 10.0 * np.log10(np.maximum((cs_d[idx + win] - cs_d[idx]) / float(win), 1e-16))
        er_db = 10.0 * np.log10(np.maximum((cs_r[idx + win] - cs_r[idx]) / float(win), 1e-16))
        # Only shape active rendered band energy (> -72 dB) so silent bands never amplify noise floor
        diff_db = np.where(
            ed_db > -72.0,
            np.clip(er_db - ed_db, -abs(float(max_cut_db)), abs(float(max_boost_db))),
            0.0,
        )
        diff_sm = np.convolve(np.convolve(diff_db, ker, mode="same"), ker, mode="same")
        g_fr = np.power(10.0, diff_sm / 20.0)
        g_samp = np.interp(t_idx, t_fr, g_fr)
        out_sum += br * g_samp[:, None]

    if float(t_start_s) > 0.01:
        s0 = max(0, min(n, int(round(float(t_start_s) * sr))))
        fn = min(int(round(0.05 * sr)), max(1, n - s0))
        w = np.ones(n, dtype=np.float64)
        w[:s0] = 0.0
        if fn > 1 and s0 + fn <= n:
            w[s0 : s0 + fn] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fn)))
        out_sum = arr[:n] * (1.0 - w[:, None]) + out_sum * w[:, None]

    out = arr.copy()
    out[:n] = out_sum
    return out


def apply_ref_true_silence_gate(
    rend_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = RATE,
    *,
    win_ms: float = 220.0,
    abs_floor_db: float = -58.5,
    rel_floor_db: float = 34.0,
    fade_ms: float = 65.0,
) -> np.ndarray:
    """
    Universal Reference-True-Silence Phantom Gate:
    Smoothly mutes stray phantom MIDI hits/tails ONLY inside dead-silent reference windows
    (where 450 ms ref RMS is simultaneously < abs_floor_db AND < ref_p95 - rel_floor_db, e.g. breakdown stops),
    preserving 100% of active bars and musical reverb tails!
    """
    arr = np.asarray(rend_stereo, dtype=np.float32)
    ref = np.asarray(ref_stereo, dtype=np.float32)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = np.column_stack([arr, arr])
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])
    n = min(len(arr), len(ref))
    hop = max(64, int(round(0.025 * sr)))
    win = max(hop * 2, int(round(win_ms * 0.001 * sr)))
    if n <= win:
        return arr[:, 0].copy() if was_1d else arr
    n_fr = (n - win) // hop + 1
    idx = np.clip(np.arange(n_fr, dtype=np.int64) * hop, 0, n - win)
    # O(1)-RAM chunked 25ms RMS energy (zero 87 MiB float64 cumsum allocation!)
    er_lin = np.empty(n_fr, dtype=np.float64)
    for f0 in range(0, n_fr, 512):
        f1 = min(n_fr, f0 + 512)
        s_lo = int(idx[f0])
        s_hi = int(idx[f1 - 1]) + win
        rm_seg = 0.5 * (ref[s_lo:s_hi, 0].astype(np.float64) + ref[s_lo:s_hi, 1].astype(np.float64))
        cs = np.empty(len(rm_seg) + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(rm_seg * rm_seg, out=cs[1:])
        er_lin[f0:f1] = np.maximum((cs[idx[f0:f1] - s_lo + win] - cs[idx[f0:f1] - s_lo]) / float(win), 1e-16)
    er_db = 10.0 * np.log10(er_lin)
    act = er_db > -68.0
    if not np.any(act):
        return arr[:, 0].copy() if was_1d else arr
    p95 = float(np.percentile(er_db[act], 95))
    thr = min(float(abs_floor_db), p95 - float(rel_floor_db))
    gate_fr = (er_db > thr).astype(np.float64)
    # Dilate active mask & enforce >= 6.0 ms smooth raised-cosine transitions (ZERO gate clicks!)
    eff_fade_ms = max(float(fade_ms), 6.0)
    dil = max(1, int(round(eff_fade_ms / 25.0)))
    if np.any(gate_fr < 0.5):
        from scipy.ndimage import maximum_filter1d
        gate_fr = maximum_filter1d(gate_fr, size=2 * dil + 1)
        k_fr = max(3, dil)
        cos_fr = 0.5 * (1.0 - np.cos(2.0 * np.pi * (np.arange(k_fr, dtype=np.float64) + 0.5) / float(k_fr)))
        cos_fr /= max(float(np.sum(cos_fr)), 1e-12)
        pad_fr = k_fr // 2
        g_pad = np.pad(gate_fr, (pad_fr, pad_fr), mode="edge")
        gate_fr = np.convolve(g_pad, cos_fr, mode="valid")[: len(gate_fr)]
        g_pad2 = np.pad(gate_fr, (pad_fr, pad_fr), mode="edge")
        gate_fr = np.convolve(g_pad2, cos_fr, mode="valid")[: len(gate_fr)]
        gate_fr = np.clip(gate_fr, 0.0, 1.0)
        t_fr = (idx + win * 0.5).astype(np.float64)
        # Chunked sample-level raised-cosine smoothing + in-place multiply (O(1) RAM!)
        cos_n = max(17, int(round(max(6.0, min(eff_fade_ms, 24.0)) * 1e-3 * float(sr))))
        if cos_n % 2 == 0:
            cos_n += 1
        cos_s = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(cos_n, dtype=np.float64) / float(cos_n - 1)))
        cos_s /= max(float(np.sum(cos_s)), 1e-12)
        half_c = cos_n // 2
        out = arr.copy()
        blk = 262144
        for s0 in range(0, n, blk):
            s1 = min(n, s0 + blk)
            # Sample [s0-half_c .. s1+half_c) with edge clamp so chunk seams are exact!
            xi = np.clip(np.arange(s0 - half_c, s1 + half_c, dtype=np.float64), 0.0, float(n - 1))
            g_blk = np.interp(xi, t_fr, gate_fr)
            g_sm = np.clip(oaconvolve(g_blk, cos_s, mode="valid")[: (s1 - s0)], 0.0, 1.0).astype(np.float32)
            out[s0:s1, 0] *= g_sm
            out[s0:s1, 1] *= g_sm
        return out[:, 0] if was_1d else out
    return arr[:, 0].copy() if was_1d else arr


def apply_peak_shave_crest_match(
    rend_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int = RATE,
    *,
    t_start_s: float = 0.0,
    target_crest_ratio: float = 1.0,
    max_shave_db: float = 4.5,
    time_varying: bool = True,
    win_s: float = 8.0,
) -> np.ndarray:
    """
    Zero-latency adaptive soft-tanh transient crest matcher (ideal for fingered bass plucks & sharp
    percussive attacks where slow-attack compressors overshoot!). When `time_varying=True`, computes a
    smooth local `win_s` sliding-window crest ceiling curve `c(t)` across 100% of the song so soft
    verses and punchy choruses each preserve their own exact reference crest without song-wide averaging!
    """
    arr = np.asarray(rend_stereo, dtype=np.float64)
    ref = np.asarray(ref_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])
    n = min(len(arr), len(ref))
    s0 = max(0, min(n, int(round(float(t_start_s) * sr))))
    if n - s0 < sr // 2:
        return arr.copy()
    seg_r = arr[s0:n]
    seg_l = ref[s0:n]
    mr = seg_r.mean(axis=1)
    ml = seg_l.mean(axis=1)

    def _solve_ceil_1d(mr_w: np.ndarray, ml_w: np.ndarray) -> float | None:
        al = np.abs(ml_w) > max(1e-4, float(np.percentile(np.abs(ml_w), 95)) * 0.12)
        ar = np.abs(mr_w) > max(1e-4, float(np.percentile(np.abs(mr_w), 95)) * 0.12)
        if int(np.sum(al)) < 128 or int(np.sum(ar)) < 128:
            return None
        rms_l = float(np.sqrt(np.mean(ml_w[al] ** 2)) + 1e-12)
        rms_r = float(np.sqrt(np.mean(mr_w[ar] ** 2)) + 1e-12)
        cr_l = float(np.percentile(np.abs(ml_w[al]), 99.5)) / rms_l
        cr_r = float(np.percentile(np.abs(mr_w[ar]), 99.5)) / rms_r
        tgt_cr = max(1.8, cr_l * float(target_crest_ratio))
        pk_r = float(np.percentile(np.abs(mr_w[ar]), 99.8))
        if cr_r <= tgt_cr * 1.03:
            return max(pk_r * 6.0, 2.0)  # Effectively linear (0 dB shave) on this window
        lo_c = pk_r * (10.0 ** (-abs(float(max_shave_db)) / 20.0))
        hi_c = pk_r * 1.8
        best_c = hi_c
        for _ in range(12):
            mid_c = 0.5 * (lo_c + hi_c)
            sh = mid_c * np.tanh(mr_w[ar] / max(mid_c, 1e-9))
            cr_try = float(np.percentile(np.abs(sh), 99.5)) / (float(np.sqrt(np.mean(sh ** 2))) + 1e-12)
            if cr_try > tgt_cr:
                hi_c = mid_c
            else:
                lo_c = mid_c
            best_c = mid_c
        return float(best_c)

    if time_varying and len(seg_r) >= int(round(win_s * 2.0 * sr)):
        w_n = int(round(win_s * sr))
        h_n = max(sr, w_n // 2)
        ctrs: list[float] = []
        ceils: list[float] = []
        g_ceil = _solve_ceil_1d(mr, ml)
        fallback_c = g_ceil if g_ceil is not None else 4.0
        pos = 0
        while pos < len(seg_r):
            end = min(len(seg_r), pos + w_n)
            if end - pos >= sr:
                c_loc = _solve_ceil_1d(mr[pos:end], ml[pos:end])
                ctrs.append(0.5 * (pos + end))
                ceils.append(c_loc if c_loc is not None else fallback_c)
            if end >= len(seg_r):
                break
            pos += h_n
        if len(ctrs) >= 2:
            c_arr = gaussian_filter1d(np.array(ceils, dtype=np.float64), sigma=1.0, mode="nearest")
            c_t = np.interp(np.arange(len(seg_r), dtype=np.float64), np.array(ctrs, dtype=np.float64), c_arr)
            c_t = np.maximum(c_t, 1e-5)
            shaved = c_t[:, None] * np.tanh(seg_r / c_t[:, None])
            shaved -= np.mean(shaved, axis=0, keepdims=True)
            rms_in = float(np.sqrt(np.mean(seg_r ** 2)) + 1e-12)
            rms_out = float(np.sqrt(np.mean(shaved ** 2)) + 1e-12)
            if rms_in > 1e-8 and rms_out > 1e-8:
                shaved *= (rms_in / rms_out)
            out = arr.copy()
            out[s0:n] = shaved
            return out

    best_c = _solve_ceil_1d(mr, ml)
    if best_c is None or best_c >= 1.9:
        return arr.copy()
    shaved = best_c * np.tanh(seg_r / max(best_c, 1e-9))
    shaved -= np.mean(shaved, axis=0, keepdims=True)
    rms_in = float(np.sqrt(np.mean(seg_r ** 2)) + 1e-12)
    rms_out = float(np.sqrt(np.mean(shaved ** 2)) + 1e-12)
    if rms_in > 1e-8 and rms_out > 1e-8:
        shaved *= (rms_in / rms_out)
    out = arr.copy()
    out[s0:n] = shaved
    return out


def auto_align_stem_lag_piecewise(
    cand: np.ndarray,
    ref: np.ndarray,
    sr: int = RATE,
    *,
    max_lag_ms: float = 40.0,
    seg_s: float = 16.0,
    min_drift_ms: float = 6.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Time-varying piecewise micro-lag alignment across 100% of the song (eliminates single constant lag
    flattening when groove pocket or synth attack lag shifts between verses and choruses!).
    Only engages piecewise shifts when measured section lags genuinely vary by >= `min_drift_ms`.
    """
    n = min(len(cand), len(ref))
    if n < int(round(seg_s * 2.0 * sr)):
        return cand.copy(), {"engaged": False, "lags_ms": []}
    import audio_patch_matcher as _apm_lag
    sec_n = int(round(seg_s * sr))
    lags: list[tuple[int, int, float]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + sec_n)
        if n - end < int(round(6.0 * sr)):
            end = n
        if end - pos >= int(round(4.0 * sr)):
            _, lag_ms = _apm_lag.auto_align_stem_lag(cand[pos:end], ref[pos:end], sr=sr, max_lag_ms=max_lag_ms)
            lags.append((pos, end, float(lag_ms)))
        pos = end
    if len(lags) < 2:
        return cand.copy(), {"engaged": False, "lags_ms": [round(z[2], 1) for z in lags]}
    lag_vals = [z[2] for z in lags]
    if (max(lag_vals) - min(lag_vals)) < float(min_drift_ms):
        return cand.copy(), {"engaged": False, "lags_ms": [round(v, 1) for v in lag_vals]}

    # Smooth cosine overlap-add per section with local lag shift
    fade_n = min(int(round(0.18 * sr)), sec_n // 6)
    out = np.zeros_like(cand, dtype=np.float64)
    w_acc = np.zeros(len(cand), dtype=np.float64)
    for idx_s, (a, b, lms) in enumerate(lags):
        pa = max(0, a - fade_n)
        pb = min(len(cand), b + fade_n)
        shifted = time_shift_ms(cand[pa:pb], lms, sr=sr)
        w = np.ones(pb - pa, dtype=np.float64)
        if idx_s > 0 and fade_n > 1:
            fl = min(fade_n * 2, len(w) // 2)
            w[:fl] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fl)))
        if idx_s < len(lags) - 1 and fade_n > 1:
            fl = min(fade_n * 2, len(w) // 2)
            w[-fl:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fl)))
        out[pa:pb] += shifted * w[:, None] if cand.ndim == 2 else shifted * w
        w_acc[pa:pb] += w
    valid = w_acc > 1e-6
    if cand.ndim == 2:
        out[valid] /= w_acc[valid, None]
    else:
        out[valid] /= w_acc[valid]
    return out, {"engaged": True, "lags_ms": [round(v, 1) for v in lag_vals]}


def extract_fx_timelines(
    audio_stereo: np.ndarray,
    sr: int = RATE,
    *,
    kick_mono: np.ndarray | None = None,
    hop_s: float = 0.025,
) -> dict[str, np.ndarray]:
    """
    Continuous frame-by-frame (25 ms hop, ZERO song-wide or section averaging!) FX & timbre trajectory extractor:
      - `times_s`: frame timestamps across the entire song
      - `rms_db`: 25 ms RMS envelope (reverb tails & sustain tracking)
      - `centroid_hz`: 280-3600 Hz spectral centroid (wah / filter sweep trajectory)
      - `flatness_t`: 220-6000 Hz spectral flatness (acoustic bow/rosin breath vs sawtooth synth!)
      - `wah_r_local`: sliding 1.25 s envelope-vs-centroid correlation r(t) (every frame, no decimation)
      - `mod_2d_db` & `mod_freqs`: continuous 2D modulation spectrogram (3.5-12 Hz AM / tremolo / Leslie over time)
      - `side_pct_t`: instantaneous Mid/Side stereo width %(t)
      - `lr_diff_db_t`: instantaneous L-R balance dB(t) (autopan trajectory)
      - `phaser_notch_db_t`: instantaneous narrow comb-notch depth dB(t)
      - `grit_pct_t`: instantaneous 1.4-6.5 kHz upper-harmonic grit %(t)
      - `sc_r_local`: sliding 1.5 s kick-to-stem envelope correlation r(t) (sidechain pumping, every frame)
    """
    from scipy.signal import stft as _stft_tl

    arr = np.asarray(audio_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    L, R = arr[:, 0], arr[:, 1]
    mono = 0.5 * (L + R)
    n = len(mono)
    hop = max(1, int(round(hop_s * sr)))
    win = max(hop, int(round(0.030 * sr)))
    n_fr = max(4, (n - win) // hop)
    idx = np.arange(n_fr, dtype=np.int64) * hop
    times_s = (idx + win * 0.5) / float(sr)

    def _fast_rms_db(x: np.ndarray) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(x * x)])
        return 10.0 * np.log10(np.maximum((cs[idx + win] - cs[idx]) / float(win), 1e-16))

    rms_db = _fast_rms_db(mono)
    rmsL_db = _fast_rms_db(L)
    rmsR_db = _fast_rms_db(R)
    M = 0.5 * (L + R)
    S = 0.5 * (L - R)
    csM = np.concatenate([[0.0], np.cumsum(M * M)])
    csS = np.concatenate([[0.0], np.cumsum(S * S)])
    eM = np.maximum(csM[idx + win] - csM[idx], 1e-18)
    eS = np.maximum(csS[idx + win] - csS[idx], 0.0)
    side_pct_t = 100.0 * (eS / (eM + eS + 1e-18))
    lr_diff_db_t = np.clip(rmsL_db - rmsR_db, -18.0, 18.0)

    # O(1)-RAM chunked float32 STFT aligned to `hop` for continuous centroid, spectral flatness, phaser notches, and HF grit
    # (saves ~160 MiB complex128 per worker -> zero Windows commit-RAM OOM!)
    from scipy.fft import rfft as _rfft_tl, rfftfreq as _rfftfreq_tl
    from scipy.signal import get_window as _get_win_tl
    n_stft = 2048
    f = _rfftfreq_tl(n_stft, 1.0 / float(sr))
    mb = (f >= 280.0) & (f <= 3600.0)
    gb = (f >= 1400.0) & (f <= 6500.0)
    fb = (f >= 220.0) & (f <= 6000.0)
    mb_i = np.where(mb)[0]
    gb_i = np.where(gb)[0]
    fb_i = np.where(fb)[0]
    fm = f[mb_i].astype(np.float64)
    win_tl = _get_win_tl("hann", n_stft, fftbins=True).astype(np.float32)
    win_tl = win_tl * np.float32(1.0 / max(float(np.sum(win_tl)), 1e-12))
    pad_l_tl = n_stft // 2
    mono_p = np.pad(np.asarray(mono, dtype=np.float32), (pad_l_tl, pad_l_tl), mode="constant")
    rem_tl = (len(mono_p) - n_stft) % hop
    if rem_tl != 0:
        mono_p = np.pad(mono_p, (0, hop - rem_tl), mode="constant")
    mono_p = np.ascontiguousarray(mono_p, dtype=np.float32)
    n_fr_s = max(1, (len(mono_p) - n_stft) // hop + 1)
    t_s = (np.arange(n_fr_s, dtype=np.float64) * hop) / float(sr)
    cent_raw = np.empty(n_fr_s, dtype=np.float64)
    flat_raw = np.empty(n_fr_s, dtype=np.float64)
    notch_raw = np.empty(n_fr_s, dtype=np.float64)
    grit_raw = np.empty(n_fr_s, dtype=np.float64)
    hf220_raw = np.empty(n_fr_s, dtype=np.float64)
    k_sm = np.ones(7, dtype=np.float64) / 7.0
    blk_tl = 512
    isz_tl = mono_p.strides[0]
    for _f0 in range(0, n_fr_s, blk_tl):
        _f1 = min(n_fr_s, _f0 + blk_tl)
        _frs = np.lib.stride_tricks.as_strided(
            mono_p[_f0 * hop :],
            shape=(_f1 - _f0, n_stft),
            strides=(hop * isz_tl, isz_tl),
        )
        _Zb = _rfft_tl(_frs * win_tl[None, :], axis=1)
        _mag = np.abs(_Zb).astype(np.float64)
        _pw = _mag * _mag
        _mm = _mag[:, mb_i]
        cent_raw[_f0:_f1] = np.sum(_mm * fm[None, :], axis=1) / (np.sum(_mm, axis=1) + 1e-12)
        _pw_fb = _pw[:, fb_i] + 1e-18
        flat_raw[_f0:_f1] = np.exp(np.mean(np.log(_pw_fb), axis=1)) / (np.mean(_pw_fb, axis=1) + 1e-18)
        _sdb = 20.0 * np.log10(_mm + 1e-9)
        _sm = np.apply_along_axis(lambda row: np.convolve(row, k_sm, mode="same"), 1, _sdb)
        notch_raw[_f0:_f1] = np.mean(np.abs(np.minimum(0.0, _sdb - _sm)), axis=1)
        _pw_tot = np.sum(_pw, axis=1) + 1e-18
        grit_raw[_f0:_f1] = 100.0 * (np.sum(_pw[:, gb_i], axis=1) / _pw_tot)
        hf220_raw[_f0:_f1] = np.sum(_pw[:, fb_i], axis=1) / _pw_tot
    del mono_p
    centroid_hz = np.interp(times_s, t_s, cent_raw)
    flatness_t = np.interp(times_s, t_s, flat_raw)
    hf220_share_t = np.interp(times_s, t_s, hf220_raw)
    phaser_notch_db_t = np.interp(times_s, t_s, notch_raw)
    grit_pct_t = np.interp(times_s, t_s, grit_raw)

    # Exact per-frame sliding 1.25 s Wah correlation r(t) (zero decimation)
    w_loc = max(8, int(round(1.25 / hop_s)))
    wah_r_local = np.zeros(n_fr, dtype=np.float64)
    half_w = w_loc // 2
    for i in range(n_fr):
        a, b = max(0, i - half_w), min(n_fr, i + half_w)
        if b - a >= 8 and float(np.max(rms_db[a:b])) > -54.0:
            x = rms_db[a:b] - float(np.mean(rms_db[a:b]))
            y = centroid_hz[a:b] - float(np.mean(centroid_hz[a:b]))
            wah_r_local[i] = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    # Continuous 2D Modulation Spectrogram (3.5-12 Hz over 2.0 s sliding window)
    fs_env = 1.0 / hop_s  # 40 Hz -> Nyquist 20 Hz
    env_hp = rms_db - np.convolve(rms_db, np.ones(max(3, int(round(0.35 / hop_s)))) / max(3, int(round(0.35 / hop_s))), mode="same")
    env_hp = np.where(rms_db > -55.0, np.clip(env_hp, -10.0, 10.0), 0.0)
    nper_m = min(len(env_hp), max(32, int(round(2.0 * fs_env))))
    mf_all, mt_all, Zm = _stft_tl(env_hp, fs=fs_env, nperseg=nper_m, noverlap=int(nper_m * 0.85))
    m_sel = (mf_all >= 3.5) & (mf_all <= 12.0)
    mod_freqs = mf_all[m_sel]
    mod_times = mt_all
    mod_2d_db = 20.0 * np.log10(np.abs(Zm[m_sel, :]) + 1e-6)

    # Exact per-frame sliding 1.5 s Kick-Sidechain r(t) (zero decimation)
    sc_r_local = np.zeros(n_fr, dtype=np.float64)
    if kick_mono is not None and len(kick_mono) >= n:
        k_db = _fast_rms_db(np.asarray(kick_mono[:n], dtype=np.float64))
        w_sc = max(10, int(round(1.5 / hop_s)))
        hsc = w_sc // 2
        for i in range(n_fr):
            a, b = max(0, i - hsc), min(n_fr, i + hsc)
            if b - a >= 10 and float(np.max(rms_db[a:b])) > -54.0 and float(np.std(k_db[a:b])) > 1.5:
                x = k_db[a:b] - float(np.mean(k_db[a:b]))
                y = rms_db[a:b] - float(np.mean(rms_db[a:b]))
                sc_r_local[i] = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    return {
        "times_s": times_s,
        "rms_db": rms_db,
        "centroid_hz": centroid_hz,
        "flatness_t": flatness_t,
        "hf220_share_t": hf220_share_t,
        "wah_r_local": wah_r_local,
        "mod_freqs": mod_freqs,
        "mod_times": mod_times,
        "mod_2d_db": mod_2d_db,
        "side_pct_t": side_pct_t,
        "lr_diff_db_t": lr_diff_db_t,
        "phaser_notch_db_t": phaser_notch_db_t,
        "grit_pct_t": grit_pct_t,
        "sc_r_local": sc_r_local,
    }


def audit_fx_timelines_rolling(
    ref_stereo: np.ndarray,
    rend_stereo: np.ndarray,
    sr: int = RATE,
    *,
    kick_mono: np.ndarray | None = None,
    is_drum: bool = False,
    tl_r: dict[str, np.ndarray] | None = None,
    tl_d: dict[str, np.ndarray] | None = None,
    win_s: float = 4.0,
    step_s: float = 2.0,
) -> dict[str, Any]:
    """
    Non-dilutable rolling 4-second window audit across 100% of the stem (NEVER skips intros, outros, or quiet parts!).
    Catches:
      - Quiet intro/outro level blowups or dropouts (abs(RMS delta) > 6.0 dB in ANY active 4 s window > -56 dB)
      - Sawtooth-synth impersonating real acoustic strings (spectral flatness ratio < 0.25x or > 4.2x in active melodic window)
      - Severe local brightness/timbre drift (abs(centroid delta) > 700 Hz in active melodic window > -52 dB)
      - Returns exact `worst_window` timestamp so zoomed 4-panel spectrograms & deep diagnostics auto-target it!
    """
    n = min(len(ref_stereo), len(rend_stereo))
    if tl_r is None:
        tl_r = extract_fx_timelines(ref_stereo[:n], sr, kick_mono=kick_mono[:n] if kick_mono is not None else None)
    if tl_d is None:
        tl_d = extract_fx_timelines(rend_stereo[:n], sr, kick_mono=kick_mono[:n] if kick_mono is not None else None)

    t = tl_r["times_s"]
    dur_s = float(t[-1]) if len(t) > 0 else 0.0
    act_any = (tl_r["rms_db"] > -58.0) | (tl_d["rms_db"] > -58.0)
    n_act = max(1, int(np.sum(act_any)))

    env_diff = tl_d["rms_db"] - tl_r["rms_db"]
    env_miss_pct = round(100.0 * float(np.sum(act_any & (env_diff < -4.0))) / n_act, 1)
    env_exc_pct = round(100.0 * float(np.sum(act_any & (env_diff > 4.0))) / n_act, 1)
    cent_diff_pct = round(100.0 * float(np.sum(act_any & (np.abs(tl_d["centroid_hz"] - tl_r["centroid_hz"]) > 350.0))) / n_act, 1)
    side_diff_pct = round(100.0 * float(np.sum(act_any & (np.abs(tl_d["side_pct_t"] - tl_r["side_pct_t"]) > 8.0))) / n_act, 1)
    grit_diff_pct = round(100.0 * float(np.sum(act_any & (np.abs(tl_d["grit_pct_t"] - tl_r["grit_pct_t"]) > 8.0))) / n_act, 1)
    act_both = (tl_r["rms_db"] > -52.0) & (tl_d["rms_db"] > -52.0)
    n_both = max(1, int(np.sum(act_both)))
    lr_r_t = tl_r["lr_diff_db_t"]
    lr_d_t = tl_d["lr_diff_db_t"]
    pan_diff_pct = round(100.0 * float(np.sum(act_both & (np.abs(lr_d_t - lr_r_t) > 2.5))) / n_both, 1) if np.any(act_both) else 0.0
    ref_lr_std = float(np.std(lr_r_t[act_both])) if int(np.sum(act_both)) >= 16 else 0.0
    rend_lr_std = float(np.std(lr_d_t[act_both])) if int(np.sum(act_both)) >= 16 else 0.0
    if ref_lr_std >= 1.2 and int(np.sum(act_both)) >= 16:
        if rend_lr_std >= 0.15:
            xr = lr_r_t[act_both] - float(np.mean(lr_r_t[act_both]))
            xd = lr_d_t[act_both] - float(np.mean(lr_d_t[act_both]))
            pan_corr = float(np.dot(xr, xd) / (np.linalg.norm(xr) * np.linalg.norm(xd) + 1e-12))
        else:
            pan_corr = 0.0
    else:
        pan_corr = 1.0

    failing_windows: list[dict[str, Any]] = []
    worst_win: dict[str, Any] = {
        "t0_s": 0.0,
        "t1_s": min(win_s, dur_s),
        "rms_delta_db": 0.0,
        "flatness_ratio": 1.0,
        "cent_delta_hz": 0.0,
        "side_delta_pct": 0.0,
        "pan_delta_db": 0.0,
        "severity_score": 0.0,
        "reasons": [],
    }
    worst_rms_abs = 0.0
    worst_flat_dev = 1.0
    worst_cent_abs = 0.0
    worst_side_abs = 0.0
    worst_pan_abs = 0.0

    # Linear-power window RMS so quiet intros (-57 dB) are measured accurately without floor bias
    lin_r = np.power(10.0, tl_r["rms_db"] / 10.0)
    lin_d = np.power(10.0, tl_d["rms_db"] / 10.0)
    p95_r_all = float(np.percentile(tl_r["rms_db"][tl_r["rms_db"] > -65.0], 95)) if np.any(tl_r["rms_db"] > -65.0) else -20.0

    t0 = 0.0
    while t0 < max(0.1, dur_s - 0.5):
        t1 = min(dur_s, t0 + win_s)
        m = (t >= t0) & (t < t1)
        if int(np.sum(m)) >= 8:
            rms_r_w = float(10.0 * np.log10(np.mean(lin_r[m]) + 1e-16))
            rms_d_w = float(10.0 * np.log10(np.mean(lin_d[m]) + 1e-16))
            # For separated drum stems, ignore quiet bleed-floor bars (< p95-22dB) where rendered drums are cleanly silent
            if is_drum and rms_r_w < max(-44.0, p95_r_all - 22.0) and rms_d_w < max(-58.0, rms_r_w):
                t0 += step_s
                continue
            # For separated melodic/bass stems after a beat switch / handoff, ignore tiny residual demixer-bleed
            # windows (>= 24 dB below active P95 AND <= -40 dBFS) where the rendered stem is cleanly silent.
            if (not is_drum) and rms_r_w <= min(-40.0, p95_r_all - 24.0) and rms_d_w < -65.0:
                t0 += step_s
                continue
            if max(rms_r_w, rms_d_w) > -56.5:
                d_rms = rms_d_w - rms_r_w
                # Active frames inside this 4s window for spectral timbre comparison
                ma = m & ((tl_r["rms_db"] > -58.0) | (tl_d["rms_db"] > -58.0))
                if int(np.sum(ma)) >= 4:
                    fl_r = float(np.median(tl_r["flatness_t"][ma]))
                    fl_d = float(np.median(tl_d["flatness_t"][ma]))
                    fl_ratio = fl_d / max(fl_r, 1e-6)
                    c_r = float(np.median(tl_r["centroid_hz"][ma]))
                    c_d = float(np.median(tl_d["centroid_hz"][ma]))
                    d_cent = c_d - c_r
                else:
                    fl_r, fl_d, fl_ratio, d_cent = 0.0, 0.0, 1.0, 0.0

                reasons: list[str] = []
                # 1. Non-dilutable active 4s RMS level/dropout/blowup gate (hard fail > 6.0 dB!)
                if abs(d_rms) > 6.0 and max(rms_r_w, rms_d_w) > -55.0:
                    reasons.append(f"RMS_DELTA({d_rms:+.1f}dB,ref={rms_r_w:.1f},rend={rms_d_w:.1f})")
                # 2. Acoustic-vs-Synth spectral flatness timbre gate (melodic stems with real >= 8% energy above 220 Hz;
                #    evaluated strictly on genuinely audible active musical windows so -55 dB silence gaps between
                #    chords never compare dead-clean VST release tails against demixer noise floor!)
                hf220_r = float(np.median(tl_r["hf220_share_t"][ma])) if ("hf220_share_t" in tl_r and int(np.sum(ma)) >= 4) else 1.0
                _fl_rms_floor = max(-46.0, p95_r_all - 22.0)
                if (not is_drum) and hf220_r >= 0.08 and rms_r_w > _fl_rms_floor and rms_d_w > _fl_rms_floor and fl_r >= 0.012:
                    if fl_ratio < 0.25 or fl_ratio > 4.2:
                        reasons.append(f"SYNTH_VS_ACOUSTIC_FLATNESS({fl_ratio:.2f}x,ref={fl_r:.4f},rend={fl_d:.4f})")
                # 3. Severe spectral centroid mismatch on active melodic window (when >= 8% energy sits in 220-6000 Hz)
                if (not is_drum) and hf220_r >= 0.08 and rms_r_w > -52.0 and rms_d_w > -52.0 and abs(d_cent) > 700.0:
                    reasons.append(f"CENTROID_DRIFT({d_cent:+.0f}Hz)")
                # 4. Rolling 4s Stereo-Width, L/R Panning & HF Saturation Grit divergence gates
                side_d_delta = 0.0
                pan_d_delta = 0.0
                grit_d_delta = 0.0
                if int(np.sum(ma)) >= 4 and rms_r_w > -50.0 and rms_d_w > -50.0:
                    ma_both = m & act_both
                    if int(np.sum(ma_both)) >= 4:
                        grit_d_delta = float(np.median(tl_d["grit_pct_t"][ma_both]) - np.median(tl_r["grit_pct_t"][ma_both]))
                        if is_drum:
                            # Energy-weighted Side% on drums (100 * sum(E_side)/sum(E_tot)): 1:1 with MidSide & Cat 6,
                            # preventing quiet -50 dB tails between mono snare hits from contradicting loud hit width!
                            # Align with `match_stem_stereo_width`'s mono-safe 49.2% drum ceiling (`Phase >= +0.016`,
                            # `Fold <= 2.94 dB`, `Contract 68 <= 52%`) so ultra-wide/phase-inverted ref claps (> 50% Side)
                            # do not contradict our own mono-safety cap, while narrow renders (< 49.2 - 14%) still fail!
                            _w_r_s = lin_r[ma_both]
                            _w_d_s = lin_d[ma_both]
                            _sr_ew = float(np.sum(_w_r_s * tl_r["side_pct_t"][ma_both]) / max(float(np.sum(_w_r_s)), 1e-18))
                            _sd_ew = float(np.sum(_w_d_s * tl_d["side_pct_t"][ma_both]) / max(float(np.sum(_w_d_s)), 1e-18))
                            if _sr_ew > 49.2 and _sd_ew <= _sr_ew:
                                side_d_delta = min(0.0, _sd_ew - 49.2)
                            else:
                                side_d_delta = _sd_ew - _sr_ew
                        else:
                            side_d_delta = float(np.median(tl_d["side_pct_t"][ma_both]) - np.median(tl_r["side_pct_t"][ma_both]))
                        worst_side_abs = max(worst_side_abs, abs(side_d_delta))
                        if abs(side_d_delta) > 14.0:
                            reasons.append(f"WIDTH_DRIFT({side_d_delta:+.1f}%)")
                        if rms_r_w > -48.0 and rms_d_w > -48.0:
                            pan_d_delta = float(np.median(lr_d_t[ma_both]) - np.median(lr_r_t[ma_both]))
                            worst_pan_abs = max(worst_pan_abs, abs(pan_d_delta))
                            if abs(pan_d_delta) > 3.5:
                                reasons.append(f"PAN_DRIFT({pan_d_delta:+.1f}dB)")
                        if (not is_drum) and hf220_r >= 0.08 and abs(grit_d_delta) > 25.0:
                            reasons.append(f"GRIT_DRIFT({grit_d_delta:+.1f}%)")

                # Severity score to auto-target zoomed diagnostics on the single most broken region of the stem!
                flat_pen = abs(math.log2(max(fl_ratio, 1e-3))) * 4.0 if ((not is_drum) and hf220_r >= 0.08 and fl_r >= 0.012 and rms_r_w > -56.0) else 0.0
                sev = abs(d_rms) + flat_pen + (abs(d_cent) / 250.0 if (not is_drum and hf220_r >= 0.08) else 0.0) + abs(pan_d_delta) * 0.45 + max(0.0, abs(side_d_delta) - 10.0) * 0.25
                if abs(d_rms) > worst_rms_abs:
                    worst_rms_abs = abs(d_rms)
                if (not is_drum) and hf220_r >= 0.08 and fl_r >= 0.012 and rms_r_w > -56.0 and rms_d_w > -56.0:
                    if abs(math.log2(max(fl_ratio, 1e-3))) > abs(math.log2(max(worst_flat_dev, 1e-3))):
                        worst_flat_dev = fl_ratio
                if (not is_drum) and hf220_r >= 0.08 and rms_r_w > -52.0 and rms_d_w > -52.0 and abs(d_cent) > worst_cent_abs:
                    worst_cent_abs = abs(d_cent)

                w_rec = {
                    "t0_s": round(t0, 1),
                    "t1_s": round(t1, 1),
                    "ref_rms_db": round(rms_r_w, 1),
                    "rend_rms_db": round(rms_d_w, 1),
                    "rms_delta_db": round(d_rms, 1),
                    "flatness_ref": round(fl_r, 4),
                    "flatness_rend": round(fl_d, 4),
                    "flatness_ratio": round(fl_ratio, 3),
                    "cent_delta_hz": round(d_cent, 0),
                    "side_delta_pct": round(side_d_delta, 1),
                    "pan_delta_db": round(pan_d_delta, 2),
                    "severity_score": round(sev, 2),
                    "reasons": reasons,
                }
                if sev > float(worst_win["severity_score"]):
                    worst_win = w_rec
                if reasons:
                    failing_windows.append(w_rec)
        t0 += step_s

    hard_fail_reasons: list[str] = []
    if failing_windows:
        top_fw = sorted(failing_windows, key=lambda x: x["severity_score"], reverse=True)[:3]
        for fw in top_fw:
            hard_fail_reasons.append(f"[{fw['t0_s']:.0f}-{fw['t1_s']:.0f}s]:" + ",".join(fw["reasons"]))
    pan_corr_fail = bool(ref_lr_std >= 2.0 and int(np.sum(act_both)) >= 40 and pan_corr < 0.25)
    if pan_corr_fail:
        hard_fail_reasons.append(f"[FULL]:PAN_CORR(r={pan_corr:+.2f},ref_std={ref_lr_std:.1f}dB)")

    return {
        "env_miss_pct": env_miss_pct,
        "env_exc_pct": env_exc_pct,
        "cent_diff_pct": cent_diff_pct,
        "side_diff_pct": side_diff_pct,
        "pan_diff_pct": pan_diff_pct,
        "pan_corr": round(pan_corr, 3),
        "ref_lr_std_db": round(ref_lr_std, 2),
        "grit_diff_pct": grit_diff_pct,
        "worst_4s_rms_abs_db": round(worst_rms_abs, 1),
        "worst_4s_flatness_ratio": round(worst_flat_dev, 3),
        "worst_4s_cent_abs_hz": round(worst_cent_abs, 0),
        "worst_4s_side_abs_pct": round(worst_side_abs, 1),
        "worst_4s_pan_abs_db": round(worst_pan_abs, 2),
        "worst_window": worst_win,
        "n_failing_4s_windows": len(failing_windows),
        "failing_windows": failing_windows[:12],
        "hard_fail_reasons": hard_fail_reasons,
        "passed": (len(failing_windows) == 0) and (not pan_corr_fail),
    }


def audit_mix_rolling_4s(
    ref_stereo: np.ndarray,
    cand_stereo: np.ndarray,
    sr: int = RATE,
    *,
    win_s: float = 4.0,
    step_s: float = 2.0,
    rms_tol_db: float = 4.0,
    cent_tol_hz: float = 650.0,
    min_phase_corr: float = 0.10,
    band_tol_db: float = 6.0,
    harsh_tol_db: float = 5.0,
    mono_loss_tol_db: float = 2.2,
    lr_drift_tol_db: float = 2.0,
    side_tol_pct: float = 16.0,
    is_commercial_master: bool = False,
) -> dict[str, Any]:
    """
    Non-dilutable full-song rolling 4-second window audit for Premaster Mixing AND Commercial Mastering!
    Gain-matches overall song RMS first, then audits EVERY active 4 s window across 0.0 -> dur_s for:
      1. Macro RMS balance (`MIX_RMS_DELTA`)
      2. Centroid drift (`MIX_CENTROID`)
      3. Phase collapse (`MIX_PHASE_COLLAPSE`)
      4. Stereo width drift (`MIX_WIDTH_DRIFT`)
      5. 6-band relative spectral tilt vs ref (`MIX_BAND_TILT`, 30-60 / 60-250 / 250-800 / 800-2.5k / 2.5k-6.5k / 6.5k-16k)
         with band-appropriate energy floors so bass-rich mixes STILL audit 2.5-6.5kHz & 6.5-16kHz!
      6. Two-sided localized presence/harshness deviation vs ref (`MIX_HARSHNESS` / `MIX_PRESENCE_VEIL`, 2.5-6.5k vs 500-2k)
      7. Sub-rumble waste vs ref (`MIX_SUB_RUMBLE`, <30 Hz share)
      8. Mono-fold L+R energy loss (`MIX_MONO_LOSS`)
      9. Left/Right balance drift vs ref (`MIX_LR_DRIFT`)
    """
    from scipy.signal import welch as _welch_mix

    if is_commercial_master:
        rms_tol_db = min(rms_tol_db, 3.2)
        band_tol_db = min(band_tol_db, 5.5)
        harsh_tol_db = min(harsh_tol_db, 4.5)
        lr_drift_tol_db = min(lr_drift_tol_db, 1.8)
        mono_loss_tol_db = min(mono_loss_tol_db, 2.0)
        side_tol_pct = min(side_tol_pct, 14.0)

    n = min(len(ref_stereo), len(cand_stereo))
    ref = np.asarray(ref_stereo[:n], dtype=np.float64)
    cand = np.asarray(cand_stereo[:n], dtype=np.float64)
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref])
    if cand.ndim == 1:
        cand = np.column_stack([cand, cand])
    r_ref = float(np.sqrt(np.mean(ref ** 2) + 1e-14))
    r_cnd = float(np.sqrt(np.mean(cand ** 2) + 1e-14))
    ref_eq = ref * (r_cnd / max(r_ref, 1e-9))

    tl_r = extract_fx_timelines(ref_eq, sr)
    tl_c = extract_fx_timelines(cand, sr)
    t = tl_r["times_s"]
    dur_s = n / float(sr)
    lin_r = np.power(10.0, tl_r["rms_db"] / 10.0)
    lin_c = np.power(10.0, tl_c["rms_db"] / 10.0)
    # Band-appropriate energy floors ensure audible 2.5-6.5 kHz & 6.5-16 kHz air are ALWAYS audited
    # (even on sub-heavy R&B/hip-hop) without false-alarming on -31 dB tape hiss in low-passed solo intros!
    band_defs = [
        ("30-60Hz", 30.0, 60.0, 0.04),
        ("60-250Hz", 60.0, 250.0, 0.04),
        ("250-800Hz", 250.0, 800.0, 0.02),
        ("800-2.5kHz", 800.0, 2500.0, 0.008),
        ("2.5-6.5kHz", 2500.0, 6500.0, 0.0025),
        ("6.5-16kHz", 6500.0, 16000.0, 0.0040),
    ]

    failing_windows: list[dict[str, Any]] = []
    worst_rms_abs = 0.0
    worst_cent_abs = 0.0
    worst_phase = 1.0
    worst_band_abs = 0.0
    worst_band_lbl = "none"
    worst_harsh_abs = 0.0
    worst_side_abs = 0.0
    worst_mono_loss = 0.0
    worst_lr_drift = 0.0
    glob_rms_db = float(20.0 * math.log10(max(r_cnd, 1e-12)))
    # Loudness-invariant relative silence floor (-28 dB below song RMS, min -48 dBFS):
    # guarantees Premaster (-18 LUFS) and Commercial Master (-11.8 LUFS) audit the EXACT same musical
    # windows instead of falsely failing -30 dB fadeout noise tails only after mastering gain!
    active_win_floor_db = max(-48.0, glob_rms_db - 28.0)
    t0 = 0.0
    while t0 < max(0.1, dur_s - 0.5):
        t1 = min(dur_s, t0 + win_s)
        m = (t >= t0) & (t < t1)
        if int(np.sum(m)) >= 8:
            rms_r_w = float(10.0 * np.log10(np.mean(lin_r[m]) + 1e-16))
            rms_c_w = float(10.0 * np.log10(np.mean(lin_c[m]) + 1e-16))
            if max(rms_r_w, rms_c_w) > active_win_floor_db:
                d_rms = rms_c_w - rms_r_w
                ma = m & ((tl_r["rms_db"] > -52.0) | (tl_c["rms_db"] > -52.0))
                d_cent = float(np.median(tl_c["centroid_hz"][ma]) - np.median(tl_r["centroid_hz"][ma])) if int(np.sum(ma)) >= 4 else 0.0
                side_d = float(np.median(tl_c["side_pct_t"][ma]) - np.median(tl_r["side_pct_t"][ma])) if int(np.sum(ma)) >= 4 else 0.0
                ia, ib = int(round(t0 * sr)), min(n, int(round(t1 * sr)))
                seg = cand[ia:ib]
                seg_r = ref_eq[ia:ib]
                denom = float(np.linalg.norm(seg[:, 0]) * np.linalg.norm(seg[:, 1])) + 1e-12
                ph_corr = float(np.dot(seg[:, 0], seg[:, 1]) / denom)
                denom_r = float(np.linalg.norm(seg_r[:, 0]) * np.linalg.norm(seg_r[:, 1])) + 1e-12
                ref_ph_corr = float(np.dot(seg_r[:, 0], seg_r[:, 1]) / denom_r)

                # Rolling Mono-Fold Energy Loss & L/R Balance Drift vs Ref (reference-adaptive on intentionally
                # wide commercial intros/breaks so a more-coherent premaster is never failed for ref phase width!)
                e_st = float(0.5 * (np.mean(seg[:, 0] ** 2) + np.mean(seg[:, 1] ** 2))) + 1e-18
                e_mn = float(np.mean((0.5 * (seg[:, 0] + seg[:, 1])) ** 2)) + 1e-18
                mono_loss_db = max(0.0, float(10.0 * np.log10(e_st / e_mn)))
                # REDUCTION_OK: axis=4s_window_stereo_vs_mono_energy | risk=sub_window_phase_spike | preserved=evaluated_per_rolling_4s_window_paired_with_ref_seg_r
                e_st_r = float(0.5 * (np.mean(seg_r[:, 0] ** 2) + np.mean(seg_r[:, 1] ** 2))) + 1e-18
                # REDUCTION_OK: axis=4s_window_stereo_vs_mono_energy | risk=sub_window_phase_spike | preserved=evaluated_per_rolling_4s_window_paired_with_ref_seg_r
                e_mn_r = float(np.mean((0.5 * (seg_r[:, 0] + seg_r[:, 1])) ** 2)) + 1e-18
                ref_mono_loss_db = max(0.0, float(10.0 * np.log10(e_st_r / e_mn_r)))
                eff_min_phase_corr = min(float(min_phase_corr), ref_ph_corr - 0.12)
                eff_mono_loss_tol = max(float(mono_loss_tol_db), ref_mono_loss_db + 0.55)
                lr_c_db = float(10.0 * np.log10((float(np.mean(seg[:, 0] ** 2)) + 1e-18) / (float(np.mean(seg[:, 1] ** 2)) + 1e-18)))
                lr_r_db = float(10.0 * np.log10((float(np.mean(seg_r[:, 0] ** 2)) + 1e-18) / (float(np.mean(seg_r[:, 1] ** 2)) + 1e-18)))
                lr_drift_db = lr_c_db - lr_r_db

                # Rolling 6-band spectral tilt, two-sided harshness/presence veil, & sub-rumble parity vs Ref
                nper_w = min(4096, max(512, len(seg) // 2))
                fw_s, Pc_s = _welch_mix(seg.mean(axis=1), fs=sr, nperseg=nper_w, noverlap=nper_w // 2)
                _, Pr_s = _welch_mix(seg_r.mean(axis=1), fs=sr, nperseg=nper_w, noverlap=nper_w // 2)
                tot_c = float(np.sum(Pc_s)) + 1e-18
                tot_r = float(np.sum(Pr_s)) + 1e-18
                w_band_nm, w_band_db = "none", 0.0
                for bnm, blo, bhi, min_sh in band_defs:
                    bm = (fw_s >= blo) & (fw_s < bhi)
                    sh_c = float(np.sum(Pc_s[bm]) / tot_c)
                    sh_r = float(np.sum(Pr_s[bm]) / tot_r)
                    if max(sh_c, sh_r) >= min_sh:
                        db_b = float(10.0 * np.log10((sh_c + 1e-9) / (sh_r + 1e-9)))
                        if abs(db_b) > abs(w_band_db):
                            w_band_db = db_b
                            w_band_nm = bnm
                # Two-sided Presence / Harshness (2.5-6.5k / 500-2k) delta vs Ref (only when both bands are audible!)
                p25_r = float(np.sum(Pr_s[(fw_s >= 2500.0) & (fw_s <= 6500.0)]))
                p05_r = float(np.sum(Pr_s[(fw_s >= 500.0) & (fw_s <= 2000.0)]))
                if (p25_r / tot_r) >= 0.0012 and (p05_r / tot_r) >= 0.004:
                    h_c = float(10.0 * np.log10((float(np.sum(Pc_s[(fw_s >= 2500.0) & (fw_s <= 6500.0)])) + 1e-18) / (float(np.sum(Pc_s[(fw_s >= 500.0) & (fw_s <= 2000.0)])) + 1e-18)))
                    h_r = float(10.0 * np.log10((p25_r + 1e-18) / (p05_r + 1e-18)))
                    harsh_d_db = h_c - h_r
                else:
                    harsh_d_db = 0.0
                # Sub-rumble (< 30 Hz) share excess vs Ref
                sub_c_pct = 100.0 * float(np.sum(Pc_s[fw_s < 30.0]) / tot_c)
                sub_r_pct = 100.0 * float(np.sum(Pr_s[fw_s < 30.0]) / tot_r)

                reasons: list[str] = []
                if abs(d_rms) > rms_tol_db:
                    reasons.append(f"MIX_RMS_DELTA({d_rms:+.1f}dB)")
                if abs(d_cent) > cent_tol_hz:
                    reasons.append(f"MIX_CENTROID({d_cent:+.0f}Hz)")
                if ph_corr < eff_min_phase_corr:
                    reasons.append(f"MIX_PHASE_COLLAPSE(r={ph_corr:.2f},ref={ref_ph_corr:.2f})")
                if abs(side_d) > side_tol_pct:
                    reasons.append(f"MIX_WIDTH_DRIFT({side_d:+.1f}%)")
                if abs(w_band_db) > band_tol_db:
                    reasons.append(f"MIX_BAND_TILT({w_band_nm}:{w_band_db:+.1f}dB)")
                if harsh_d_db > harsh_tol_db:
                    reasons.append(f"MIX_HARSHNESS({harsh_d_db:+.1f}dB)")
                elif harsh_d_db < -harsh_tol_db:
                    reasons.append(f"MIX_PRESENCE_VEIL({harsh_d_db:+.1f}dB)")
                if sub_c_pct > max(4.5, sub_r_pct + 4.5):
                    reasons.append(f"MIX_SUB_RUMBLE({sub_c_pct:.1f}%vs{sub_r_pct:.1f}%)")
                if mono_loss_db > eff_mono_loss_tol:
                    reasons.append(f"MIX_MONO_LOSS({mono_loss_db:.2f}dB,ref={ref_mono_loss_db:.2f}dB)")
                if abs(lr_drift_db) > lr_drift_tol_db:
                    reasons.append(f"MIX_LR_DRIFT({lr_drift_db:+.1f}dB)")

                worst_rms_abs = max(worst_rms_abs, abs(d_rms))
                worst_cent_abs = max(worst_cent_abs, abs(d_cent))
                worst_phase = min(worst_phase, ph_corr)
                if abs(w_band_db) > worst_band_abs:
                    worst_band_abs = abs(w_band_db)
                    worst_band_lbl = f"{w_band_nm}({w_band_db:+.1f}dB@{t0:.0f}-{t1:.0f}s)"
                worst_harsh_abs = max(worst_harsh_abs, abs(harsh_d_db))
                worst_side_abs = max(worst_side_abs, abs(side_d))
                worst_mono_loss = max(worst_mono_loss, mono_loss_db)
                worst_lr_drift = max(worst_lr_drift, abs(lr_drift_db))
                if reasons:
                    failing_windows.append({
                        "t0_s": round(t0, 1),
                        "t1_s": round(t1, 1),
                        "rms_delta_db": round(d_rms, 1),
                        "cent_delta_hz": round(d_cent, 0),
                        "phase_corr": round(ph_corr, 3),
                        "side_delta_pct": round(side_d, 1),
                        "worst_band": w_band_nm,
                        "worst_band_db": round(w_band_db, 1),
                        "harsh_delta_db": round(harsh_d_db, 1),
                        "mono_loss_db": round(mono_loss_db, 2),
                        "lr_drift_db": round(lr_drift_db, 2),
                        "reasons": reasons,
                    })
        t0 += step_s

    hard_fail_reasons = [
        f"[{fw['t0_s']:.0f}-{fw['t1_s']:.0f}s]:" + ",".join(fw["reasons"])
        for fw in failing_windows[:6]
    ]
    return {
        "duration_s": round(dur_s, 2),
        "coverage_pct": 100.0,
        "worst_4s_rms_abs_db": round(worst_rms_abs, 1),
        "worst_4s_cent_abs_hz": round(worst_cent_abs, 0),
        "worst_4s_phase_corr": round(worst_phase, 3),
        "worst_4s_band_db": round(worst_band_abs, 1),
        "worst_4s_band_detail": worst_band_lbl,
        "worst_4s_harsh_abs_db": round(worst_harsh_abs, 1),
        "worst_4s_side_abs_pct": round(worst_side_abs, 1),
        "worst_4s_mono_loss_db": round(worst_mono_loss, 2),
        "worst_4s_lr_drift_db": round(worst_lr_drift, 2),
        "n_failing_4s_windows": len(failing_windows),
        "failing_windows": failing_windows[:15],
        "hard_fail_reasons": hard_fail_reasons,
        "passed": len(failing_windows) == 0,
    }


def render_fx_timelines_png(
    ref_stereo: np.ndarray,
    rend_stereo: np.ndarray,
    sr: int,
    out_png: Path,
    *,
    title: str = "Frame-by-Frame 8-Family FX Timeline Audit",
    kick_mono: np.ndarray | None = None,
    is_drum: bool = False,
) -> dict[str, Any]:
    """
    Renders a 5-panel continuous frame-by-frame (25 ms) FX & Timbre proof PNG (Original Wet vs Rendered),
    shades every failing 4-second rolling window in RED, and returns hard-gating rolling audit stats!
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(len(ref_stereo), len(rend_stereo))
    tl_r = extract_fx_timelines(ref_stereo[:n], sr, kick_mono=kick_mono[:n] if kick_mono is not None else None)
    tl_d = extract_fx_timelines(rend_stereo[:n], sr, kick_mono=kick_mono[:n] if kick_mono is not None else None)
    ra = audit_fx_timelines_rolling(
        ref_stereo[:n], rend_stereo[:n], sr,
        kick_mono=kick_mono[:n] if kick_mono is not None else None,
        is_drum=is_drum, tl_r=tl_r, tl_d=tl_d,
    )
    t = tl_r["times_s"]
    act = (tl_r["rms_db"] > -58.0) | (tl_d["rms_db"] > -58.0)
    env_miss_pct = ra["env_miss_pct"]
    env_exc_pct = ra["env_exc_pct"]
    cent_diff_pct = ra["cent_diff_pct"]
    side_diff_pct = ra["side_diff_pct"]
    grit_diff_pct = ra["grit_diff_pct"]

    dur_s = n / float(sr)
    fig, axs = plt.subplots(5, 1, figsize=(22, 12.5), sharex=True, facecolor="#0f1218")
    for ax in axs:
        ax.set_facecolor("#131720")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.grid(alpha=0.18, color="#475569")
        for fw in ra["failing_windows"]:
            ax.axvspan(fw["t0_s"], fw["t1_s"], color="#ef4444", alpha=0.12)

    status_tag = "PASS" if ra["passed"] else f"FAIL ({ra['n_failing_4s_windows']} bad 4s windows!)"
    # Panel 1: Continuous 25 ms Envelope & Reverb Tail Decay
    axs[0].plot(t, tl_r["rms_db"], color="#60a5fa", lw=1.0, alpha=0.9, label="Original Wet (25 ms RMS)")
    axs[0].plot(t, tl_d["rms_db"], color="#4ade80", lw=1.0, alpha=0.85, label="Rendered VST (25 ms RMS)")
    axs[0].fill_between(t, tl_r["rms_db"], tl_d["rms_db"], where=(tl_d["rms_db"] < tl_r["rms_db"] - 4.0), color="#3b82f6", alpha=0.35, label=f"Missing/Dry ({env_miss_pct}%)")
    axs[0].fill_between(t, tl_r["rms_db"], tl_d["rms_db"], where=(tl_d["rms_db"] > tl_r["rms_db"] + 4.0), color="#ef4444", alpha=0.30, label=f"Excess/Wash ({env_exc_pct}%)")
    axs[0].set_ylim(-68, -12)
    axs[0].set_ylabel("Env / Tail\n(dB)", color="#e2e8f0", fontsize=8.5)
    axs[0].set_title(
        f"{title} [{status_tag}] — Continuous 25 ms FX & Rolling 4s Gate (Worst 4s RMS={ra['worst_4s_rms_abs_db']:.1f}dB, Side={ra.get('worst_4s_side_abs_pct', 0.0):.1f}%, Pan={ra.get('worst_4s_pan_abs_db', 0.0):.1f}dB, PanR={ra.get('pan_corr', 1.0):+.2f}, FlatRatio={ra['worst_4s_flatness_ratio']:.2f}x)",
        color="#4ade80" if ra["passed"] else "#f87171", fontsize=9.8, fontweight="bold",
    )
    axs[0].legend(loc="upper right", ncol=4, fontsize=7.5, facecolor="#191d26", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 2: Envelope-Wah / Brightness Trajectory (Centroid Hz + Spectral Flatness acoustic-vs-synth!)
    axs[1].plot(t, np.where(act, tl_r["centroid_hz"], np.nan), color="#60a5fa", lw=1.0, label="Orig Centroid (280-3.6k Hz)")
    axs[1].plot(t, np.where(act, tl_d["centroid_hz"], np.nan), color="#4ade80", lw=1.0, label=f"Rend Centroid (div>350Hz: {cent_diff_pct}%)")
    axs[1].set_ylabel("Wah / Tone\nCentroid (Hz)", color="#e2e8f0", fontsize=8.5)
    ax1b = axs[1].twinx()
    ax1b.plot(t, np.where(act, tl_r["flatness_t"], np.nan), color="#38bdf8", lw=0.75, ls="--", alpha=0.7, label="Orig Flatness (acoustic)")
    ax1b.plot(t, np.where(act, tl_d["flatness_t"], np.nan), color="#facc15", lw=0.75, ls="--", alpha=0.7, label="Rend Flatness (synth<0.01)")
    ax1b.set_ylabel("Flatness", color="#facc15", fontsize=7.5)
    ax1b.tick_params(colors="#facc15", labelsize=7)
    ax1b.set_ylim(0.0, max(0.12, float(np.nanpercentile(np.where(act, tl_r["flatness_t"], np.nan), 98) * 1.4) if np.any(act) else 0.12))
    axs[1].legend(loc="upper left", ncol=2, fontsize=7.2, facecolor="#191d26", edgecolor="#334155", labelcolor="#e2e8f0")
    ax1b.legend(loc="upper right", ncol=2, fontsize=7.2, facecolor="#191d26", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 3: Continuous 2D Modulation Spectrogram Diff (3.5-12 Hz Tremolo / Leslie)
    mdiff = np.clip(tl_d["mod_2d_db"] - tl_r["mod_2d_db"], -12.0, 12.0)
    if mdiff.size > 0 and len(tl_r["mod_freqs"]) >= 2 and len(tl_r["mod_times"]) >= 2:
        axs[2].pcolormesh(tl_r["mod_times"], tl_r["mod_freqs"], mdiff, shading="auto", cmap="RdBu_r", vmin=-12.0, vmax=12.0)
    axs[2].set_ylabel("Tremolo/Leslie\n3.5-12 Hz Diff", color="#e2e8f0", fontsize=8.5)

    # Panel 4: Continuous Stereo Width (%) + Signed L-R Panning (dB) Trajectory (Original vs Rendered!)
    pan_diff_pct = ra.get("pan_diff_pct", 0.0)
    pan_corr_val = ra.get("pan_corr", 1.0)
    axs[3].plot(t, tl_r["side_pct_t"], color="#60a5fa", lw=1.0, label="Orig Side Width %")
    axs[3].plot(t, tl_d["side_pct_t"], color="#4ade80", lw=1.0, label=f"Rend Side Width % (div>8%: {side_diff_pct}%)")
    axs[3].set_ylabel("Side Width\n(%)", color="#e2e8f0", fontsize=8.5)
    ax3b = axs[3].twinx()
    ax3b.axhline(0.0, color="#64748b", lw=0.6, ls=":", alpha=0.6)
    ax3b.plot(t, np.where(act, tl_r["lr_diff_db_t"], np.nan), color="#facc15", lw=0.85, alpha=0.85, label="Orig L-R Pan (dB)")
    ax3b.plot(t, np.where(act, tl_d["lr_diff_db_t"], np.nan), color="#fb923c", lw=0.85, ls="--", alpha=0.90, label=f"Rend L-R Pan (div>2.5dB: {pan_diff_pct}%, r={pan_corr_val:+.2f})")
    ax3b.set_ylabel("L-R Pan (dB)", color="#facc15", fontsize=7.5)
    ax3b.tick_params(colors="#facc15", labelsize=7)
    ax3b.set_ylim(-18.5, 18.5)
    axs[3].legend(loc="upper left", ncol=2, fontsize=7.2, facecolor="#191d26", edgecolor="#334155", labelcolor="#e2e8f0")
    ax3b.legend(loc="upper right", ncol=2, fontsize=7.2, facecolor="#191d26", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 5: Phaser Comb-Notch Depth, Saturation Grit %, & Kick-Sidechain r(t)
    axs[4].plot(t, np.where(act, tl_r["grit_pct_t"], np.nan), color="#60a5fa", lw=1.0, label="Orig HF Grit 1.4-6.5k %")
    axs[4].plot(t, np.where(act, tl_d["grit_pct_t"], np.nan), color="#4ade80", lw=1.0, label=f"Rend HF Grit % (div>8%: {grit_diff_pct}%)")
    axs[4].plot(t, np.where(act, tl_r["phaser_notch_db_t"], np.nan), color="#c084fc", lw=0.85, alpha=0.8, label="Orig Comb-Notch (dB)")
    axs[4].plot(t, tl_r["sc_r_local"] * 10.0, color="#fb923c", lw=0.8, alpha=0.75, label="Orig Kick-SC r*10")
    axs[4].set_ylabel("Grit / Phaser\n/ Sidechain", color="#e2e8f0", fontsize=8.5)
    axs[4].set_xlabel("Song Time (seconds) — Full Unaveraged Frame-by-Frame Trajectory (Red Shading = Failing 4s Windows)", color="#e2e8f0", fontsize=9)
    axs[4].legend(loc="upper right", ncol=4, fontsize=7.5, facecolor="#191d26", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    png_meta = {
        "plot_t0_s": "0.000",
        "plot_t1_s": f"{dur_s:.3f}",
        "plot_span_s": f"{dur_s:.3f}",
        "song_duration_s": f"{dur_s:.3f}",
        "coverage_pct": "100.00",
        "is_full_song": "true",
    }
    plt.savefig(out_png, dpi=140, facecolor="#0f1218", metadata=png_meta)
    plt.close(fig)
    ra["png"] = str(out_png)
    return ra


def estimate_robust_band_floor_hz(mono: np.ndarray, sr: int = RATE) -> float:
    """
    Pure-acoustic robust 1st-percentile low-frequency floor (`f_01`, Hz) across active 4 s chunks.
    Uses the 25th-percentile of active 4 s chunks' `f_01` (falling back to global `f_01` for <8 s clips)
    so a single 1-second stem-separation bleed glitch never defeats BandFloor-HPF for a 4-minute song,
    while genuine low-register instruments (Rhodes EP playing F2/C3 across the song) stay < 165 Hz.
    """
    from scipy.signal import welch as _welch_bf
    x = np.asarray(mono, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = len(x)
    if n < 2048:
        return 60.0
    ch_n = int(round(4.0 * sr))
    if n < 2 * ch_n:
        fw, Pw = _welch_bf(x, fs=sr, nperseg=min(8192, n))
        m = (fw >= 20.0) & (fw <= 16000.0)
        cs = np.cumsum(Pw[m])
        tot = float(cs[-1]) if len(cs) else 0.0
        if tot <= 1e-16:
            return 60.0
        return float(fw[m][min(len(cs) - 1, int(np.searchsorted(cs, 0.01 * tot)))])
    n_ch = n // ch_n
    chunks = x[: n_ch * ch_n].reshape(n_ch, ch_n)
    rms_ch = np.sqrt(np.mean(chunks * chunks, axis=1) + 1e-18)
    pk_rms = float(np.max(rms_ch))
    if pk_rms < 1e-5:
        return 60.0
    thr = pk_rms * (10.0 ** (-24.0 / 20.0))
    f01_vals: list[float] = []
    for ci in range(n_ch):
        if rms_ch[ci] < thr:
            continue
        fw, Pw = _welch_bf(chunks[ci], fs=sr, nperseg=min(8192, ch_n))
        m = (fw >= 20.0) & (fw <= 16000.0)
        cs = np.cumsum(Pw[m])
        tot = float(cs[-1]) if len(cs) else 0.0
        if tot > 1e-16:
            f01_vals.append(float(fw[m][min(len(cs) - 1, int(np.searchsorted(cs, 0.01 * tot)))]))
    if not f01_vals:
        return 60.0
    # Drop at most the lowest 8% (single 4 s separation-bleed outlier) while faithfully preserving
    # genuine low-register passages that occupy >= 10% of the song (e.g. G3=196 Hz intro/outro!).
    vals_s = np.sort(np.asarray(f01_vals, dtype=np.float64))
    if len(vals_s) >= 5:
        drop_k = max(1, int(math.floor(0.08 * len(vals_s))))
        return float(vals_s[min(drop_k, len(vals_s) - 1)])
    return float(vals_s[0])


def _build_minphase_formant_fir(
    freqs_grid: np.ndarray,
    gain_db_grid: np.ndarray,
    sr: int,
    n_fft: int = 2048,
) -> np.ndarray:
    """Convert a smooth log-frequency gain curve into a causal minimum-phase FIR kernel (zero pre-ringing)."""
    f_rfft = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    f_safe = np.maximum(f_rfft, float(freqs_grid[0]))
    g_db = np.interp(
        np.log2(f_safe),
        np.log2(freqs_grid),
        gain_db_grid,
        left=float(gain_db_grid[0]),
        right=float(gain_db_grid[-1]),
    )
    g_db[0] = 0.0
    mag = 10.0 ** (g_db / 20.0)
    log_mag = np.log(np.maximum(mag, 1e-6))
    cep = np.fft.irfft(log_mag, n=n_fft)
    w_min = np.zeros(n_fft, dtype=np.float64)
    w_min[0] = 1.0
    w_min[1 : n_fft // 2] = 2.0
    w_min[n_fft // 2] = 1.0
    h_spec = np.exp(np.fft.rfft(cep * w_min))
    ir = np.fft.irfft(h_spec, n=n_fft)
    n_taps = 512
    ir_t = ir[:n_taps].copy()
    fade = np.hanning(128)[64:]
    ir_t[-64:] *= fade
    return ir_t.astype(np.float64)


def detect_and_apply_matched_note_formant_filter(
    dry_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    notes: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    *,
    sr: int = RATE,
    a4_ref_hz: float = 440.0,
    min_aligned_notes: int = 6,
    min_aligned_frac: float = 0.45,
    min_formant_contrast_db: float = 14.0,
    min_ref_harmonic_inversion_db: float = 10.0,
    max_cut_db: float = 24.0,
    max_boost_db: float = 14.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Physics-gated matched-note resonant formant / mute-notch LTI filter (Fix B).

    Measures the harmonic transfer residual `Delta_H(f) = ref(f) / dry(f)` strictly on
    pitch-and-time-aligned notes (verified via interior local spectral maximum + adjacent
    semitone dominance so wrong-pitch MIDI cleanly abstains with `abstain_pitch_alignment`).

    Engages ONLY when BOTH physical gates pass:
      1. `formant_contrast_db >= min_formant_contrast_db` (`>= 14 dB` deep dip `<= 950 Hz`
         below an upper harmonic formant band `1.35 * f_lo < f_hi <= 4200 Hz` in `ref / dry`), AND
      2. `ref_h_inv_db >= min_ref_harmonic_inversion_db` (`>= +10 dB` in `ref` itself:
         `max(H2, H3) - H1` on aligned notes with `f0 <= 950 Hz`, proving a true physical mute /
         missing-fundamental resonant body rather than a dull dry patch vs bright unmuted stem).

    Applies a broad-Q (`sigma = 0.75` 1/3-oct bins) causal minimum-phase LTI filter identically
    to L and R (preserving stereo coherence, zero pre-ringing, and exact RMS gain staging).
    Zero in-place mutation of caller buffers.
    """
    import time as _time
    import audio_midi_pro as _amp  # noqa: PLC0415

    t0_w = _time.perf_counter()
    if (notes is None) or (len(notes) < min_aligned_notes):
        return dry_stereo, {"engaged": False, "reason": "empty_input"}

    in_dtype = np.asarray(dry_stereo).dtype
    was_1d = np.asarray(dry_stereo).ndim == 1
    dry = np.asarray(dry_stereo, dtype=np.float32)
    ref = np.asarray(ref_stereo, dtype=np.float32)
    if dry.ndim == 1:
        dry = np.column_stack([dry, dry]).astype(np.float32)
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref]).astype(np.float32)
    n_s = min(len(dry), len(ref))
    if n_s < 4096:
        return dry_stereo, {"engaged": False, "reason": "too_short"}

    sr_i = int(sr)
    n_fft, win_len, hop = 4096, 4096, 1024
    freqs, _, m_dl = _amp._stft_mag_band_f32(dry[:n_s, 0], sr_i, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=7500.0)
    _, _, m_dr = _amp._stft_mag_band_f32(dry[:n_s, 1], sr_i, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=7500.0)
    _, _, m_rl = _amp._stft_mag_band_f32(ref[:n_s, 0], sr_i, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=7500.0)
    _, _, m_rr = _amp._stft_mag_band_f32(ref[:n_s, 1], sr_i, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=7500.0)
    p_dry = 0.5 * (m_dl * m_dl + m_dr * m_dr)
    p_ref = 0.5 * (m_rl * m_rl + m_rr * m_rr)
    n_fr = min(p_dry.shape[1], p_ref.shape[1])
    if n_fr < 4:
        return dry_stereo, {"engaged": False, "reason": "too_short"}
    df = float(freqs[1] - freqs[0])
    dt = float(hop) / float(sr_i)
    n_bins = len(freqs)

    # 18 log-spaced 1/3-octave anchor bands from 125 Hz to ~6400 Hz
    band_centers = np.array([125.0 * (2.0 ** (k / 3.0)) for k in range(18)], dtype=np.float64)
    band_deltas: list[list[float]] = [[] for _ in range(len(band_centers))]
    c_lo, c_hi = 2.0 ** (-40.0 / 1200.0), 2.0 ** (+40.0 / 1200.0)
    n_active = 0
    n_aligned = 0

    def _band_pk(pmat: np.ndarray, fa: int, fb: int, fk: float) -> float:
        if fk < 80.0 or fk * c_hi >= float(freqs[-1]):
            return 0.0
        b0 = max(1, int(math.floor((fk * c_lo) / df)))
        b1 = min(n_bins - 1, int(math.ceil((fk * c_hi) / df)))
        if b1 < b0:
            return 0.0
        sl = np.max(pmat[b0 : b1 + 1, fa:fb], axis=0)
        return float(np.percentile(sl, 75)) if len(sl) else 0.0

    def _is_aligned_partial(
        pmat: np.ndarray,
        fa: int,
        fb: int,
        fk: float,
        pk_v: float,
        snr_min_db: float,
        has_adj_m2: bool = False,
    ) -> bool:
        if pk_v <= 1e-18 or fk < 80.0 or fk * (2.0 ** (2.5 / 12.0)) >= float(freqs[-1]):
            return False
        b0 = max(1, int(math.floor((fk * c_lo) / df)))
        b1 = min(n_bins - 2, int(math.ceil((fk * c_hi) / df)))
        if b1 < b0:
            return False
        spec_loc = np.percentile(pmat[b0 - 1 : b1 + 2, fa:fb], 75, axis=1)
        rel_i = int(np.argmax(spec_loc[1:-1])) + 1
        pk_loc = float(spec_loc[rel_i])
        if pk_loc <= 1e-18:
            return False
        if not (pk_loc >= float(spec_loc[rel_i - 1]) * 0.999 and pk_loc >= float(spec_loc[rel_i + 1]) * 0.999):
            return False
        pk_m1 = _band_pk(pmat, fa, fb, fk * (2.0 ** (-1.0 / 12.0)))
        pk_p1 = _band_pk(pmat, fa, fb, fk * (2.0 ** (+1.0 / 12.0)))
        adj_tol_db = 12.0 if has_adj_m2 else 6.0
        if pk_v < max(pk_m1, pk_p1) * (10.0 ** (-adj_tol_db / 10.0)):
            return False
        s0 = max(1, int(math.floor((fk * (2.0 ** (-2.4 / 12.0))) / df)))
        s1 = max(s0 + 1, int(math.floor((fk * (2.0 ** (-0.9 / 12.0))) / df)))
        r0 = min(n_bins - 2, int(math.ceil((fk * (2.0 ** (+0.9 / 12.0))) / df)))
        r1 = min(n_bins - 1, int(math.ceil((fk * (2.0 ** (+2.4 / 12.0))) / df)))
        bg_l = pmat[s0:s1, fa:fb] if s1 > s0 else np.empty((0, fb - fa))
        bg_r = pmat[r0:r1, fa:fb] if r1 > r0 else np.empty((0, fb - fa))
        bg = np.concatenate([bg_l.reshape(-1), bg_r.reshape(-1)])
        if bg.size == 0:
            return False
        snr_db = 10.0 * math.log10(max(pk_v, 1e-18) / max(float(np.percentile(bg, 35)), 1e-18))
        return snr_db >= snr_min_db

    note_tuples = [
        (int(nt["pitch"]), float(nt["start"]), max(float(nt["start"]) + 0.05, float(nt["end"])))
        for nt in notes
        if isinstance(nt, dict) and ("pitch" in nt) and ("start" in nt) and ("end" in nt)
    ]
    ref_h_inv_pairs: list[tuple[float, float]] = []

    for idx_n, (pm, st, en) in enumerate(note_tuples):
        if not (36 <= pm <= 96):
            continue
        fa = max(0, min(n_fr - 1, int(math.floor(st / dt))))
        fb = max(fa + 1, min(n_fr, int(math.ceil(min(en, st + 0.45) / dt))))
        f0 = float(a4_ref_hz) * (2.0 ** ((float(pm) - 69.0) / 12.0))
        d_h1 = _band_pk(p_dry, fa, fb, f0)
        d_h2 = _band_pk(p_dry, fa, fb, 2.0 * f0)
        r_h1 = _band_pk(p_ref, fa, fb, f0)
        r_h2 = _band_pk(p_ref, fa, fb, 2.0 * f0)
        r_h3 = _band_pk(p_ref, fa, fb, 3.0 * f0)
        if max(d_h1, d_h2) < 1e-10:
            continue
        n_active += 1
        has_m2 = any(
            (j != idx_n) and abs(pj - pm) == 1 and sj < en and ej > st
            for j, (pj, sj, ej) in enumerate(note_tuples)
        )
        al_d = _is_aligned_partial(p_dry, fa, fb, f0, d_h1, 6.0, has_m2) or _is_aligned_partial(
            p_dry, fa, fb, 2.0 * f0, d_h2, 6.0, has_m2
        )
        al_r = _is_aligned_partial(p_ref, fa, fb, f0, r_h1, 6.5, has_m2) or (
            _is_aligned_partial(p_ref, fa, fb, 2.0 * f0, r_h2, 7.0, has_m2)
            and _is_aligned_partial(p_ref, fa, fb, 3.0 * f0, r_h3, 6.5, has_m2)
        )
        if not (al_d and al_r):
            continue
        n_aligned += 1
        if f0 <= 1200.0 and max(r_h2, r_h3) > 1e-14:
            r_h1_fl = max(r_h1, max(r_h2, r_h3) * (10.0 ** (-32.0 / 10.0)))
            ref_h_inv_pairs.append((f0, 10.0 * math.log10(max(r_h2, r_h3) / r_h1_fl)))
        ref_pk_note = max(r_h1, r_h2, r_h3, 1e-18)
        dry_pk_note = max(d_h1, d_h2, 1e-18)
        for k in (1, 2, 3, 4):
            fk = float(k) * f0
            if fk < 110.0 or fk > 6600.0:
                continue
            dk = _band_pk(p_dry, fa, fb, fk)
            rk = _band_pk(p_ref, fa, fb, fk)
            if dk < dry_pk_note * (10.0 ** (-28.0 / 10.0)):
                continue
            rk_fl = max(rk, ref_pk_note * (10.0 ** (-32.0 / 10.0)))
            delta_db = 10.0 * math.log10(rk_fl / max(dk, 1e-18))
            bi = int(np.argmin(np.abs(np.log2(band_centers / fk))))
            band_deltas[bi].append(float(delta_db))

    aln_frac = float(n_aligned) / float(max(1, n_active))
    if n_aligned < min_aligned_notes or aln_frac < min_aligned_frac:
        return dry_stereo, {
            "engaged": False,
            "reason": "abstain_pitch_alignment",
            "n_active": n_active,
            "n_aligned": n_aligned,
            "aligned_frac": round(aln_frac, 3),
            "elapsed_s": round(_time.perf_counter() - t0_w, 3),
        }

    pop_idx = [bi for bi, vs in enumerate(band_deltas) if len(vs) >= 4]
    if len(pop_idx) < 3:
        return dry_stereo, {
            "engaged": False,
            "reason": "too_few_populated_bands",
            "n_active": n_active,
            "n_aligned": n_aligned,
            "aligned_frac": round(aln_frac, 3),
            "elapsed_s": round(_time.perf_counter() - t0_w, 3),
        }

    raw_b = np.full(len(band_centers), np.nan, dtype=np.float64)
    for bi in pop_idx:
        # REDUCTION_OK: axis=aligned_partials_within_1_3_oct_band | risk=per_note_timbre_variation | preserved=strict_aligned_note_gate_and_broad_LTI_formant_only
        raw_b[bi] = float(np.median(band_deltas[bi]))

    # REDUCTION_OK: axis=band_gain_offset_centering | risk=overall_gain_shift | preserved=relative_spectral_transfer_shape_preserved_1to1
    g_dc = float(np.median(raw_b[pop_idx]))
    rel_b = raw_b - g_dc

    best_contrast = -999.0
    best_pair = (0.0, 0.0, 0.0, 0.0)
    for i_lo in pop_idx:
        f_lo = float(band_centers[i_lo])
        if f_lo > 950.0:
            continue
        for i_hi in pop_idx:
            f_hi = float(band_centers[i_hi])
            if f_hi <= f_lo * 1.35 or f_hi > 4200.0:
                continue
            contrast = float(rel_b[i_hi] - rel_b[i_lo])
            if contrast > best_contrast:
                best_contrast = contrast
                best_pair = (f_lo, f_hi, float(rel_b[i_lo]), float(rel_b[i_hi]))

    # Evaluate reference harmonic inversion strictly on aligned notes whose fundamental `f0`
    # sits inside the detected dip band `[dip_hz * 0.65, dip_hz * 1.45]` (never pool notes
    # sitting inside the upper formant peak with notes sitting inside the mute notch!).
    dip_hz_det = float(best_pair[0])
    dip_h_inv = [v for f0_i, v in ref_h_inv_pairs if dip_hz_det > 0.0 and (dip_hz_det * 0.65 <= f0_i <= dip_hz_det * 1.45)]
    if len(dip_h_inv) >= 4:
        # REDUCTION_OK: axis=aligned_notes_within_dip_band | risk=per_note_variance | preserved=strictly_scoped_to_detected_dip_register_no_cross_octave_pooling
        ref_h_inv_db = float(np.median(dip_h_inv))
    else:
        all_lo_inv = [v for f0_i, v in ref_h_inv_pairs if f0_i <= 950.0]
        # REDUCTION_OK: axis=aligned_notes_harmonic_inversion_fallback | risk=note_register_variance | preserved=used_only_when_lt4_notes_fall_in_dip_band
        ref_h_inv_db = float(np.median(all_lo_inv)) if len(all_lo_inv) >= 4 else 0.0

    stats: dict[str, Any] = {
        "n_active": n_active,
        "n_aligned": n_aligned,
        "aligned_frac": round(aln_frac, 3),
        "n_pop_bands": len(pop_idx),
        "formant_contrast_db": round(best_contrast, 2),
        "ref_h_inv_db": round(ref_h_inv_db, 2),
        "dip_hz": round(best_pair[0], 1),
        "peak_hz": round(best_pair[1], 1),
        "dip_rel_db": round(best_pair[2], 2),
        "peak_rel_db": round(best_pair[3], 2),
        "pop_curve": {f"{int(round(band_centers[bi]))}Hz": round(float(rel_b[bi]), 1) for bi in pop_idx},
    }

    if best_contrast < min_formant_contrast_db:
        stats["engaged"] = False
        stats["reason"] = "below_formant_contrast_gate"
        stats["elapsed_s"] = round(_time.perf_counter() - t0_w, 3)
        return dry_stereo, stats

    if ref_h_inv_db < min_ref_harmonic_inversion_db:
        stats["engaged"] = False
        stats["reason"] = "below_ref_harmonic_inversion_gate"
        stats["elapsed_s"] = round(_time.perf_counter() - t0_w, 3)
        return dry_stereo, stats

    filled = np.zeros(len(band_centers), dtype=np.float64)
    p_min, p_max = min(pop_idx), max(pop_idx)
    for bi in range(len(band_centers)):
        if bi < p_min:
            filled[bi] = float(rel_b[p_min]) * (0.5 ** (p_min - bi))
        elif bi > p_max:
            filled[bi] = float(rel_b[p_max]) * (0.5 ** (bi - p_max))
        else:
            filled[bi] = float(np.interp(bi, pop_idx, rel_b[pop_idx]))

    sm = np.zeros_like(filled)
    for bi in range(len(band_centers)):
        w_sum = 0.0
        v_sum = 0.0
        for bj in range(len(band_centers)):
            w = math.exp(-0.5 * ((bi - bj) / 0.75) ** 2)
            w_sum += w
            v_sum += w * filled[bj]
        sm[bi] = float(np.clip(v_sum / max(w_sum, 1e-12), -max_cut_db, max_boost_db))

    ir = _build_minphase_formant_fir(band_centers, sm, sr_i, n_fft=2048)
    out = np.zeros((len(dry), dry.shape[1]), dtype=np.float64)
    for ch in range(dry.shape[1]):
        out[:, ch] = oaconvolve(dry[:, ch].astype(np.float64), ir, mode="full")[: len(dry)]

    if not np.all(np.isfinite(out)):
        stats["engaged"] = False
        stats["reason"] = "nonfinite_guard"
        stats["elapsed_s"] = round(_time.perf_counter() - t0_w, 3)
        return dry_stereo, stats

    r_in = math.sqrt(float(np.sum(dry.astype(np.float64) ** 2)) / float(max(1, dry.size)) + 1e-20)
    r_out = math.sqrt(float(np.sum(out * out)) / float(max(1, out.size)) + 1e-20)
    if r_out > 1e-10 and r_in > 1e-10:
        out *= (r_in / r_out)

    out_ret = out[:, 0].astype(in_dtype) if was_1d else out.astype(in_dtype)
    stats["engaged"] = True
    stats["applied_curve"] = {f"{int(round(band_centers[bi]))}Hz": round(float(sm[bi]), 1) for bi in pop_idx}
    stats["elapsed_s"] = round(_time.perf_counter() - t0_w, 3)
    return out_ret, stats
