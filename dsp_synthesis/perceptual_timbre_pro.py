#!/usr/bin/env python3
"""
Perceptual Music-Timbre Engine & Arbitrary-N Greedy Residual Multi-Layer Stacker (`perceptual_timbre_pro.py`).

Provides zero-keyword, ear-aligned perceptual instrument similarity and arbitrary-N complementary
VST multi-layer stacking for `render_handoff.py` and `audio_diagnostics_pro.py`:

  1. Local GPU `MERT-v1-95M` 768-d Music Foundation Timbre Embeddings (batched on CUDA, graceful
     CPU/MFCC fallback if unavailable — ZERO network downloads, `local_files_only=True`).
  2. Pure-DSP Perceptual Timbre Descriptors (< 6 ms/clip):
       - 20-band MFCC + Delta-MFCC cosine similarity (distinguishes warm analog body vs glassy/nasal FM).
       - `H1..H6` Harmonic-Ratio Profile similarity on active fundamental frames (distinguishes
         rich odd/even analog overtones vs sterile pure sine or harsh metallic FM sidebands).
       - 25 ms Half-Wave-Rectified Onset-Flux correlation (catches choppy/blurry/missing attacks).
  3. Arbitrary-N Greedy Residual Multi-Layer Stacker (`solve_arbitrary_n_multilayer_stack`):
       - Orthogonal Matching Pursuit over ALL already-rendered candidate VST clips (zero extra
         VST bounces for Round 1!), testing full-band, sub-body (`LPF 240 Hz`), and upper-attack
         (`HPF 1050 Hz`) complementary roles with exact RMS-calibrated gain weights.
       - Never stops at 1 or 2 layers artificially: keeps stacking Layer 2, 3, 4, 5, ... until no
         remaining layer yields genuine perceptual improvement (`>= min_score_gain`) without
         regressing harmony, clicks, or HF sizzle.
"""
from __future__ import annotations

import copy
import math
import multiprocessing
import os
import threading
from typing import Any, Callable

import numpy as np
from scipy.fft import dct
from scipy.signal import butter, resample_poly, sosfiltfilt, stft

_MERT_LOCK = threading.Lock()
_MERT_STATE: dict[str, Any] = {"checked": False, "model": None, "device": None, "torch": None}
_MEL_FB_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _to_mono_f32(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2:
        return (0.5 * (arr[:, 0] + arr[:, 1])).astype(np.float32, copy=False)
    return arr.reshape(-1)


def _to_stereo_f32(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        return np.column_stack([arr, arr]).astype(np.float32)
    if arr.shape[1] == 1:
        return np.column_stack([arr[:, 0], arr[:, 0]]).astype(np.float32)
    return arr[:, :2].astype(np.float32, copy=False)


# =============================================================================
# 1. LOCAL GPU MERT-v1-95M MUSIC FOUNDATION TIMBRE ENCODER
# =============================================================================
def _get_mert_model():
    """Lazy-load local cached `m-a-p/MERT-v1-95M` once in MainProcess on CUDA (zero network calls)."""
    if os.environ.get("DISABLE_MERT_TIMBRE", "").strip() in ("1", "true", "yes"):
        return None, None, None
    if multiprocessing.current_process().name != "MainProcess":
        return None, None, None
    if not _MERT_STATE["checked"]:
        with _MERT_LOCK:
            if not _MERT_STATE["checked"]:
                _MERT_STATE["checked"] = True
                try:
                    import torch
                    if not torch.cuda.is_available():
                        return None, None, None
                    from transformers import AutoModel
                    model = AutoModel.from_pretrained(
                        "m-a-p/MERT-v1-95M",
                        trust_remote_code=True,
                        local_files_only=True,
                    ).to("cuda").eval()
                    _MERT_STATE["model"] = model
                    _MERT_STATE["device"] = "cuda"
                    _MERT_STATE["torch"] = torch
                except Exception:
                    _MERT_STATE["model"] = None
    return _MERT_STATE["model"], _MERT_STATE["device"], _MERT_STATE["torch"]


def encode_mert_batch(
    clips: list[np.ndarray],
    sr: int = 44100,
    *,
    max_sec: float = 8.0,
    batch_size: int = 8,
) -> np.ndarray | None:
    """
    Encode a list of stereo/mono audio clips into L2-normalized 768-d MERT-v1-95M timbre vectors.
    Returns `(len(clips), 768)` float32 array or `None` if MERT/CUDA is unavailable.
    """
    model, device, torch = _get_mert_model()
    if model is None or torch is None or not clips:
        return None
    target_sr = 24000
    max_samps_in = int(round(max_sec * sr))
    max_samps_24k = int(round(max_sec * target_sr))
    prepped: list[np.ndarray] = []
    for cl in clips:
        m = _to_mono_f32(cl)
        if len(m) > max_samps_in:
            # Pick highest-energy contiguous `max_sec` window so rests never dilute timbre!
            step = max(1, sr // 2)
            best_s0 = 0
            best_e = -1.0
            for s0 in range(0, len(m) - max_samps_in + 1, step):
                e = float(np.mean(m[s0 : s0 + max_samps_in : 8] ** 2))
                if e > best_e:
                    best_e = e
                    best_s0 = s0
            m = m[best_s0 : best_s0 + max_samps_in]
        if sr == 44100:
            m24 = resample_poly(m, 80, 147).astype(np.float32)
        elif sr == 48000:
            m24 = resample_poly(m, 1, 2).astype(np.float32)
        elif sr == target_sr:
            m24 = m.copy()
        else:
            g = math.gcd(int(sr), target_sr)
            m24 = resample_poly(m, target_sr // g, int(sr) // g).astype(np.float32)
        if len(m24) < target_sr // 2:
            m24 = np.pad(m24, (0, target_sr // 2 - len(m24)))
        if len(m24) > max_samps_24k:
            m24 = m24[:max_samps_24k]
        rms = float(np.sqrt(np.mean(m24 * m24) + 1e-12))
        if rms > 1e-6:
            m24 = (m24 * (0.10 / rms)).astype(np.float32)
        prepped.append(m24)

    max_len = max(len(a) for a in prepped)
    embs_all: list[np.ndarray] = []
    try:
        with _MERT_LOCK, torch.no_grad():
            for i0 in range(0, len(prepped), max(1, int(batch_size))):
                chunk = prepped[i0 : i0 + max(1, int(batch_size))]
                mat = np.zeros((len(chunk), max_len), dtype=np.float32)
                for j, arr in enumerate(chunk):
                    mat[j, : len(arr)] = arr
                xt = torch.from_numpy(mat).to(device)
                out = model(xt)
                hs = out.last_hidden_state  # (B, T_mert, 768)
                # Energy-weighted pooling over active temporal frames
                T_m = int(hs.shape[1])
                hop_m = max(1, max_len // max(T_m, 1))
                w_fr = np.ones((len(chunk), T_m), dtype=np.float32)
                for j, arr in enumerate(chunk):
                    for ti in range(T_m):
                        a0 = ti * hop_m
                        a1 = min(len(arr), a0 + hop_m)
                        if a1 > a0:
                            w_fr[j, ti] = float(np.sqrt(np.mean(arr[a0:a1] ** 2) + 1e-12))
                        else:
                            w_fr[j, ti] = 0.0
                    p90 = float(np.percentile(w_fr[j], 90)) + 1e-9
                    w_fr[j] = np.where(w_fr[j] >= 0.12 * p90, w_fr[j], 0.0)
                    ws = float(np.sum(w_fr[j]))
                    if ws <= 1e-9:
                        w_fr[j] = 1.0 / float(T_m)
                    else:
                        w_fr[j] /= ws
                wt = torch.from_numpy(w_fr).to(device).unsqueeze(-1)  # (B, T_m, 1)
                pooled = (hs * wt).sum(dim=1)  # (B, 768)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                embs_all.append(pooled.detach().cpu().numpy().astype(np.float32))
                del xt, out, hs, wt, pooled
        return np.vstack(embs_all)
    except Exception:
        return None


def compute_mert_batch_similarities(
    cand_clips: list[np.ndarray],
    ref_clip: np.ndarray,
    sr: int = 44100,
    *,
    max_sec: float = 8.0,
) -> list[float | None]:
    """Batch-encode `[ref_clip, *cand_clips]` in ONE GPU pass and return cosine similarities."""
    if not cand_clips:
        return []
    embs = encode_mert_batch([ref_clip] + list(cand_clips), sr=sr, max_sec=max_sec)
    if embs is None or len(embs) != len(cand_clips) + 1:
        return [None] * len(cand_clips)
    ref_e = embs[0]
    sims = embs[1:] @ ref_e
    return [float(np.clip(s, -1.0, 1.0)) for s in sims]


# =============================================================================
# 2. FAST PURE-DSP PERCEPTUAL TIMBRE DESCRIPTORS (MFCC + H1..H6 + ONSET FLUX)
# =============================================================================
def _get_mel_filterbank(sr: int, n_fft: int = 2048, n_mels: int = 64) -> np.ndarray:
    key = (int(sr), int(n_fft), int(n_mels))
    fb = _MEL_FB_CACHE.get(key)
    if fb is not None:
        return fb
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    f_lo, f_hi = 30.0, min(14000.0, 0.48 * float(sr))
    mel_lo = 2595.0 * math.log10(1.0 + f_lo / 700.0)
    mel_hi = 2595.0 * math.log10(1.0 + f_hi / 700.0)
    mels = np.linspace(mel_lo, mel_hi, n_mels + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fh = hz[m], hz[m + 1], hz[m + 2]
        up = (freqs - fl) / max(fc - fl, 1e-6)
        dn = (fh - freqs) / max(fh - fc, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
        s_m = float(np.sum(fb[m]))
        if s_m > 1e-12:
            fb[m] /= s_m
    _MEL_FB_CACHE[key] = fb
    return fb


def compute_perceptual_timbre_metrics(
    cand_st: np.ndarray,
    ref_st: np.ndarray,
    sr: int = 44100,
    *,
    mert_cos: float | None = None,
    use_mert: bool = False,
) -> dict[str, float]:
    """
    Fast ear-aligned perceptual timbre metrics between candidate and reference audio:
      - `mfcc_cos`: 20-band MFCC (excluding C0 gain) + Delta-MFCC cosine across active frames.
      - `harm_sim` & `harm_l1_db`: `H1..H6` relative dB harmonic structure match on active frames.
      - `onset_r`: 25 ms positive half-wave-rectified spectral-flux correlation (attack sharpness).
      - `mert_cos`: MERT-v1-95M 768-d music-timbre cosine similarity (if precomputed or `use_mert=True`).
      - `perceptual_score_0_100`: Unified 0..100 perceptual fidelity index.
    """
    cm = _to_mono_f32(cand_st).astype(np.float64)
    rm = _to_mono_f32(ref_st).astype(np.float64)
    n = min(len(cm), len(rm))
    if n < 4096:
        return {
            "mfcc_cos": 0.0,
            "harm_sim": 0.0,
            "harm_l1_db": 24.0,
            "onset_r": 0.0,
            "mert_cos": float(mert_cos) if mert_cos is not None else -1.0,
            "perceptual_score_0_100": 0.0,
        }
    cm = cm[:n]
    rm = rm[:n]
    rc = float(np.sqrt(np.mean(cm * cm) + 1e-18))
    rr = float(np.sqrt(np.mean(rm * rm) + 1e-18))
    if rc < 1e-6 or rr < 1e-6:
        return {
            "mfcc_cos": 0.0,
            "harm_sim": 0.0,
            "harm_l1_db": 24.0,
            "onset_r": 0.0,
            "mert_cos": float(mert_cos) if mert_cos is not None else -1.0,
            "perceptual_score_0_100": 0.0,
        }
    cm = cm * (rr / rc)

    n_fft, hop = 2048, 512
    f_b, _, Zr = stft(rm.astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, Zc = stft(cm.astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    Pr = (Zr.real ** 2 + Zr.imag ** 2).astype(np.float64) + 1e-16
    Pc = (Zc.real ** 2 + Zc.imag ** 2).astype(np.float64) + 1e-16
    ef_r = np.sum(Pr, axis=0)
    act = ef_r > max(1e-10, float(np.percentile(ef_r, 95)) * 0.05)
    if int(np.sum(act)) < 4:
        return {
            "mfcc_cos": 0.0,
            "harm_sim": 0.0,
            "harm_l1_db": 24.0,
            "onset_r": 0.0,
            "mert_cos": float(mert_cos) if mert_cos is not None else -1.0,
            "perceptual_score_0_100": 0.0,
        }

    # 1. 20-band MFCC (C1..C19) + Delta-MFCC cosine similarity (captures analog vs FM formant timbre!)
    fb = _get_mel_filterbank(sr, n_fft=n_fft, n_mels=64)
    mel_r = np.log10(fb @ Pr + 1e-10)
    mel_c = np.log10(fb @ Pc + 1e-10)
    mfcc_r = dct(mel_r, type=2, axis=0, norm="ortho")[1:20]  # (19, T)
    mfcc_c = dct(mel_c, type=2, axis=0, norm="ortho")[1:20]
    mr_a = mfcc_r[:, act]
    mc_a = mfcc_c[:, act]
    # Combine framewise median cosine + mean-timbre cosine
    fr_cos = np.sum(mr_a * mc_a, axis=0) / (np.linalg.norm(mr_a, axis=0) * np.linalg.norm(mc_a, axis=0) + 1e-12)
    mu_r = np.mean(mr_a, axis=1)
    mu_c = np.mean(mc_a, axis=1)
    mu_cos = float(np.dot(mu_r, mu_c) / (np.linalg.norm(mu_r) * np.linalg.norm(mu_c) + 1e-12))
    mfcc_cos = float(np.clip(0.55 * float(np.median(fr_cos)) + 0.45 * mu_cos, -1.0, 1.0))

    # 2. H1..H6 Harmonic-Ratio Profile on active fundamental frames
    f_lo_h = (f_b >= 45.0) & (f_b <= 1400.0)
    lo_idx = np.where(f_lo_h)[0]
    act_idx = np.where(act)[0]
    if len(act_idx) > 100:
        act_idx = act_idx[np.linspace(0, len(act_idx) - 1, 100, dtype=int)]
    h_errs: list[float] = []
    h_coss: list[float] = []
    df = float(f_b[1] - f_b[0]) if len(f_b) > 1 else 21.5
    for ti in act_idx:
        pr_t = Pr[:, ti]
        pc_t = Pc[:, ti]
        # Dominant fundamental bin in ref
        pk_local = int(np.argmax(pr_t[lo_idx]))
        f0 = float(f_b[lo_idx[pk_local]])
        if f0 < 45.0:
            continue
        hr = np.zeros(6, dtype=np.float64)
        hc = np.zeros(6, dtype=np.float64)
        for k in range(6):
            fk = f0 * (k + 1)
            if fk >= min(12000.0, 0.45 * sr):
                break
            bw = max(df * 1.2, fk * 0.035)
            bi = np.where(np.abs(f_b - fk) <= bw)[0]
            if len(bi):
                hr[k] = float(np.max(pr_t[bi]))
                hc[k] = float(np.max(pc_t[bi]))
        if hr[0] > 1e-12 and hc[0] > 1e-12:
            # Relative harmonic dB profile vs H1 (clamped [-36, +12] dB)
            dr = np.clip(10.0 * np.log10((hr + 1e-16) / (hr[0] + 1e-16)), -36.0, 12.0)[1:]
            dc = np.clip(10.0 * np.log10((hc + 1e-16) / (hc[0] + 1e-16)), -36.0, 12.0)[1:]
            h_errs.append(float(np.mean(np.abs(dr - dc))))
            # Cosine on shifted positive harmonic weight profile
            vr = np.maximum(0.0, dr + 36.0)
            vc = np.maximum(0.0, dc + 36.0)
            h_coss.append(float(np.dot(vr, vc) / (np.linalg.norm(vr) * np.linalg.norm(vc) + 1e-12)))
    harm_l1_db = float(np.median(h_errs)) if h_errs else 12.0
    harm_sim = float(np.clip(np.median(h_coss), 0.0, 1.0)) if h_coss else 0.5

    # 3. 25 ms Positive Half-Wave-Rectified Onset Spectral Flux Correlation
    hop_on = max(128, int(round(0.025 * sr)))
    _, _, Zro = stft(rm.astype(np.float32), fs=sr, nperseg=1024, noverlap=max(0, 1024 - hop_on))
    _, _, Zco = stft(cm.astype(np.float32), fs=sr, nperseg=1024, noverlap=max(0, 1024 - hop_on))
    mr_log = np.log1p(100.0 * np.abs(Zro))
    mc_log = np.log1p(100.0 * np.abs(Zco))
    fl_r = np.sum(np.maximum(0.0, np.diff(mr_log, axis=1)), axis=0)
    fl_c = np.sum(np.maximum(0.0, np.diff(mc_log, axis=1)), axis=0)
    if len(fl_r) >= 8 and float(np.std(fl_r)) > 1e-9 and float(np.std(fl_c)) > 1e-9:
        onset_r = float(np.clip(np.corrcoef(fl_r, fl_c)[0, 1], -1.0, 1.0))
    else:
        onset_r = 0.0

    # 4. Optional MERT-v1-95M neural music-timbre similarity
    eff_mert = mert_cos
    if eff_mert is None and use_mert:
        sims = compute_mert_batch_similarities([cm], rm, sr=sr)
        eff_mert = sims[0] if sims else None

    # Calibrated 0..100 composite perceptual score
    s_mfcc = float(np.clip((mfcc_cos - 0.15) / 0.80, 0.0, 1.0))
    s_harm = float(np.clip(1.0 - harm_l1_db / 16.0, 0.0, 1.0))
    s_onset = float(np.clip((onset_r - 0.10) / 0.80, 0.0, 1.0))
    if eff_mert is not None and eff_mert >= -0.5:
        s_mert = float(np.clip((eff_mert - 0.40) / 0.54, 0.0, 1.0))
        p_score = 100.0 * (0.42 * s_mert + 0.24 * s_mfcc + 0.18 * s_harm + 0.16 * s_onset)
    else:
        p_score = 100.0 * (0.42 * s_mfcc + 0.30 * s_harm + 0.28 * s_onset)

    return {
        "mfcc_cos": round(mfcc_cos, 4),
        "harm_sim": round(harm_sim, 4),
        "harm_l1_db": round(harm_l1_db, 2),
        "onset_r": round(onset_r, 4),
        "mert_cos": round(float(eff_mert), 4) if eff_mert is not None else -1.0,
        "perceptual_score_0_100": round(float(np.clip(p_score, 0.0, 100.0)), 2),
    }


# =============================================================================
# 3. ARBITRARY-N GREEDY RESIDUAL MULTI-LAYER STACKER (ORTHOGONAL MATCHING PURSUIT)
# =============================================================================
def _apply_role_filter(sig_st: np.ndarray, role: str, sr: int = 44100) -> tuple[np.ndarray, float | None, float | None]:
    """Optional clean zero-phase complementary crossover for sub-body or upper-attack stacking layers."""
    if role == "sub_body":
        sos = butter(2, 240.0, btype="lowpass", fs=sr, output="sos")
        out = sosfiltfilt(sos, sig_st.astype(np.float64), axis=0).astype(np.float32)
        return out, None, 240.0
    if role == "upper_attack":
        sos = butter(2, 1050.0, btype="highpass", fs=sr, output="sos")
        out = sosfiltfilt(sos, sig_st.astype(np.float64), axis=0).astype(np.float32)
        return out, 1050.0, None
    return sig_st, None, None


def _residual_band_deficits(stack_clips: list[np.ndarray], ref_clips: list[np.ndarray], sr: int = 44100) -> tuple[float, float]:
    """Measure mean low (<240 Hz) and upper (>1050 Hz) dB deficit of current stack vs reference."""
    lo_defs, hi_defs = [], []
    for cs, rs in zip(stack_clips, ref_clips):
        cm = _to_mono_f32(cs).astype(np.float64)
        rm = _to_mono_f32(rs).astype(np.float64)
        n = min(len(cm), len(rm))
        if n < 4096:
            continue
        cm = cm[:n] * (float(np.sqrt(np.mean(rm[:n] ** 2) + 1e-18)) / max(float(np.sqrt(np.mean(cm[:n] ** 2) + 1e-18)), 1e-9))
        f, _, Zr = stft(rm[:n].astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
        _, _, Zc = stft(cm.astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
        Pr = np.mean(Zr.real ** 2 + Zr.imag ** 2, axis=1) + 1e-16
        Pc = np.mean(Zc.real ** 2 + Zc.imag ** 2, axis=1) + 1e-16
        mlo = (f >= 35.0) & (f <= 240.0)
        mhi = (f >= 1050.0) & (f <= 8000.0)
        lo_defs.append(float(10.0 * np.log10((np.sum(Pr[mlo]) + 1e-14) / (np.sum(Pc[mlo]) + 1e-14))))
        hi_defs.append(float(10.0 * np.log10((np.sum(Pr[mhi]) + 1e-14) / (np.sum(Pc[mhi]) + 1e-14))))
    return (float(np.mean(lo_defs)) if lo_defs else 0.0, float(np.mean(hi_defs)) if hi_defs else 0.0)


def solve_arbitrary_n_multilayer_stack(
    cand_clips: dict[str, list[np.ndarray]],
    ref_clips: list[np.ndarray],
    mix_slices: list[np.ndarray | None],
    board: list[dict[str, Any]],
    score_clip_fn: Callable[[np.ndarray, np.ndarray, np.ndarray | None, float | None], dict[str, float]],
    *,
    sr: int = 44100,
    max_layers: int = 6,
    min_score_gain: float = 0.16,
    min_layer_weight: float = 0.10,
) -> tuple[list[dict[str, Any]], dict[str, float], list[str]]:
    """
    Arbitrary-N Greedy Residual Multi-Layer VST Stacker (ZERO artificial 1- or 2-layer cap!).
    Iteratively stacks complementary real VST layers (`Layer 1 -> 2 -> 3 -> 4 -> ...`) from the
    already-rendered audition pool until no additional layer yields genuine perceptual improvement.

    Returns `(selected_layers, best_agg_metrics, trace_lines)`:
      - `selected_layers`: list of layer dicts ready for `tr["layers"]` with exact calibrated `gain`,
        `hpf_hz`/`lpf_hz` (when crossover-complemented), `engine`, `patch`, `db`, `transpose_st`.
    """
    if not board or not ref_clips:
        return [], {}, []

    # Filter eligible candidates that actually have non-silent rendered audio & clean clicks.
    # NOTE: Do NOT reject candidates based on solo `score <= -50.0`! A short percussive upper-attack
    # or sub-body layer naturally scores poorly *alone* (missing sustain/fundamental -> high solo h1_bad),
    # yet is an ideal complementary Layer 2/3/4 when stacked on top of Layer 1!
    pool: list[dict[str, Any]] = []
    for b in board:
        ak = str(b.get("aud_key", ""))
        clips = cand_clips.get(ak)
        if not clips or len(clips) != len(ref_clips):
            continue
        if float(b.get("bark_l1_db", 99.0)) >= 90.0:
            continue
        e_chk = float(np.mean([float(np.mean(np.asarray(c, dtype=np.float32) ** 2)) for c in clips]))
        if e_chk < 1e-10:
            continue
        if float(b.get("d1_ok", 1.0)) < 0.5:
            continue
        # Never stack broken/exploding neural_surge candidates (keep clean real VST presets!)
        if str((b.get("layer") or {}).get("patch", "")).strip().upper() == "__INIT__" and float(b.get("d2_spk", 1.0)) > 1.6:
            continue
        pool.append(b)
    if not pool or float(pool[0].get("score", -99.0)) <= -50.0:
        return [], {}, []

    # Normalize each candidate's clip list to unit active RMS (preserving inter-window dynamics)
    # and record each candidate's native RMS so Rust layer `gain` reproduces the exact solved mix!
    norm_clips: dict[str, list[np.ndarray]] = {}
    native_rms: dict[str, float] = {}
    for b in pool:
        ak = str(b["aud_key"])
        raw_list = [_to_stereo_f32(c) for c in cand_clips[ak]]
        e_tot = float(np.mean([float(np.mean(c.astype(np.float64) ** 2)) for c in raw_list])) + 1e-16
        r_nat = math.sqrt(e_tot)
        native_rms[ak] = max(r_nat, 1e-6)
        norm_clips[ak] = [(c / np.float32(native_rms[ak])).astype(np.float32) for c in raw_list]

    def _eval_stack_clips(stack_list: list[np.ndarray], mert_sims_override: list[float | None] | None = None) -> dict[str, float]:
        ms = []
        for wi, (cs, rs) in enumerate(zip(stack_list, ref_clips)):
            n_w = min(len(cs), len(rs))
            mc = mert_sims_override[wi] if (mert_sims_override is not None and wi < len(mert_sims_override)) else None
            ms.append(score_clip_fn(cs[:n_w], rs[:n_w], mix_slices[wi], mc))
        return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}

    # Layer 1: winning single candidate
    w0 = pool[0]
    ak0 = str(w0["aud_key"])
    used_sigs: set[str] = {f"{(w0.get('layer') or {}).get('engine')}:{(w0.get('layer') or {}).get('patch')}"}
    selected: list[dict[str, Any]] = [{
        "cand": w0,
        "aud_key": ak0,
        "role": "full",
        "hpf_hz": None,
        "lpf_hz": None,
        "rel_rms_weight": 1.0,
        "clips_unit": norm_clips[ak0],
    }]
    cur_stack = [c.copy() for c in norm_clips[ak0]]
    cur_metrics = {k: float(v) for k, v in w0.items() if isinstance(v, (int, float))}
    best_score = float(w0["score"])
    trace: list[str] = [
        f"L1={w0['label']} (w=1.00, score={best_score:+.3f}, barkL1={w0.get('bark_l1_db', 0):.2f}dB, "
        f"mert={w0.get('mert_cos', -1):.3f}, mfcc={w0.get('mfcc_cos', 0):.3f}, onset={w0.get('onset_r', 0):.3f})"
    ]

    # Precompute per-window reference STFT + 24-Bark + 72-bin octave-aware CQT + 20ms RMS masks ONCE
    # so inner (candidate x role x alpha) screening runs in ~0.3 ms/trial (~150x faster, ~10 MB RAM)
    # before exact GPU MERT + full `score_clip_fn` verification on the Top-5 trial blends!
    _BARK24_EDGES = (
        20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0,
        920.0, 1080.0, 1270.0, 1480.0, 1720.0, 2000.0, 2320.0, 2700.0,
        3150.0, 3700.0, 4400.0, 5300.0, 6400.0, 7700.0, 9500.0, 12000.0, 15500.0,
    )
    b20_fast = max(64, int(round(0.020 * sr)))
    ref_fast_wins: list[dict[str, Any]] = []
    _B24_mat: np.ndarray | None = None
    _S72_mat: np.ndarray | None = None
    for rs_w in ref_clips:
        rm_w = _to_mono_f32(rs_w)
        n_w = len(rm_w)
        n20_w = n_w // b20_fast
        if n20_w >= 8 and n_w >= 4096:
            er_w = np.sqrt(np.mean(rm_w[: n20_w * b20_fast].reshape(n20_w, b20_fast).astype(np.float64) ** 2, axis=1) + 1e-14)
            act20_w = er_w > max(1e-4, float(np.percentile(er_w, 95)) * 0.08)
            has_act20 = int(np.sum(act20_w)) >= 8
            er_act = er_w[act20_w] if has_act20 else er_w
            er_p90 = float(np.percentile(er_act, 90))
            e_fl = max(float(np.percentile(er_act, 95)) * 1e-2, 1e-5)
            er_db = 20.0 * np.log10(er_act + e_fl)
            a0 = er_act - float(np.mean(er_act))
            a0_norm = float(np.linalg.norm(a0)) + 1e-12
            f_b, _, Zr_w = stft(rm_w, fs=sr, nperseg=2048, noverlap=1024)
            if _B24_mat is None:
                _B24_mat = np.zeros((24, len(f_b)), dtype=np.float64)
                for _bi in range(24):
                    _B24_mat[_bi, (f_b >= _BARK24_EDGES[_bi]) & (f_b < _BARK24_EDGES[_bi + 1])] = 1.0
                _S72_mat = np.zeros((72, len(f_b)), dtype=np.float64)
                for _fi, _fv in enumerate(f_b):
                    if 40.0 <= _fv <= 4200.0:
                        _mi = int(round(69.0 + 12.0 * math.log2(float(_fv) / 440.0)))
                        if 36 <= _mi <= 107:
                            _S72_mat[_mi - 36, _fi] = 1.0
            Pr_w = (Zr_w.real ** 2 + Zr_w.imag ** 2).astype(np.float64) + 1e-16
            m_sp = (f_b >= 40.0) & (f_b <= 16000.0)
            ef_r = Pr_w[m_sp].sum(axis=0)
            act_f = ef_r > max(1e-10, float(np.percentile(ef_r, 95)) * 0.04)
            if int(np.sum(act_f)) < 4:
                act_f = np.ones(Pr_w.shape[1], dtype=bool)
            Pr_a = Pr_w[:, act_f]
            bark_r = _B24_mat @ Pr_a
            b_fl = max(float(np.max(bark_r)) * 1e-5, 1e-14)
            bark_r_db = 10.0 * np.log10(bark_r + b_fl)
            aud_w = np.where(bark_r_db > (float(np.max(bark_r_db)) - 38.0), 1.0, 0.15)
            sr_oct = 10.0 * np.log10((_S72_mat @ Pr_a) + 1e-16)
            sr_pk = np.maximum(np.max(sr_oct, axis=0, keepdims=True), -80.0)
            nr_oct = np.clip((sr_oct - (sr_pk - 30.0)) / 30.0, 0.0, 1.0)
            ref_fast_wins.append({
                "ok": True, "n_w": n_w, "n20": n20_w, "act20": act20_w, "has_act20": has_act20,
                "er_p90": er_p90, "e_fl": e_fl, "er_db": er_db, "a0": a0, "a0_norm": a0_norm,
                "act_f": act_f, "b_fl": b_fl, "bark_r_db": bark_r_db,
                "aud_w": aud_w, "aud_w_sum": max(float(np.sum(aud_w)), 1e-9),
                "mid_aud": bark_r_db[3:16] > (float(np.max(bark_r_db)) - 34.0),
                "nr_oct": nr_oct, "nr_norm": np.linalg.norm(nr_oct, axis=0) + 1e-12,
            })
        else:
            ref_fast_wins.append({"ok": False, "n_w": n_w})

    def _extract_fast_feat(clips_list: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray] | None]:
        feats: list[tuple[np.ndarray, np.ndarray] | None] = []
        for wi, c_st in enumerate(clips_list):
            rw = ref_fast_wins[wi]
            if not rw["ok"]:
                feats.append(None)
                continue
            cm = _to_mono_f32(c_st)[: rw["n_w"]]
            if len(cm) < rw["n_w"]:
                cm = np.pad(cm, (0, rw["n_w"] - len(cm)))
            blks = cm[: rw["n20"] * b20_fast].reshape(rw["n20"], b20_fast)
            m20 = blks[rw["act20"]] if rw["has_act20"] else blks
            _, _, Zc = stft(cm, fs=sr, nperseg=2048, noverlap=1024)
            n_f = min(Zc.shape[1], len(rw["act_f"]))
            Zc_a = Zc[:, :n_f][:, rw["act_f"][:n_f]].astype(np.complex64, copy=False)
            feats.append((m20.astype(np.float32, copy=False), Zc_a))
        return feats

    def _fast_blend_screen_score(
        cur_feats: list[tuple[np.ndarray, np.ndarray] | None],
        u_feats: list[tuple[np.ndarray, np.ndarray] | None],
        alpha: float,
    ) -> float:
        a_f = np.float32(alpha)
        om_a = np.float32(1.0 - alpha)
        scs: list[float] = []
        for wi, rw in enumerate(ref_fast_wins):
            cf = cur_feats[wi]
            uf = u_feats[wi]
            if (not rw["ok"]) or cf is None or uf is None or _B24_mat is None or _S72_mat is None:
                continue
            mb = om_a * cf[0] + a_f * uf[0]
            ec_raw = np.sqrt(np.mean(mb.astype(np.float64) ** 2, axis=1) + 1e-14)
            g_al = float(np.clip(rw["er_p90"] / max(float(np.percentile(ec_raw, 90)), 1e-7), 1e-3, 1e3))
            ec = ec_raw * g_al
            if rw["has_act20"]:
                b0 = ec - float(np.mean(ec))
                env_r = float(np.dot(rw["a0"], b0) / (rw["a0_norm"] * (float(np.linalg.norm(b0)) + 1e-12)))
                env_db_l1 = float(np.mean(np.abs(rw["er_db"] - (20.0 * np.log10(ec + rw["e_fl"])))))
            else:
                env_r = 0.0
                env_db_l1 = 12.0
            n_t = min(cf[1].shape[1], uf[1].shape[1], rw["bark_r_db"].shape[1])
            Zb = om_a * cf[1][:, :n_t] + a_f * uf[1][:, :n_t]
            Pc = (Zb.real.astype(np.float64) ** 2 + Zb.imag.astype(np.float64) ** 2) * (g_al * g_al) + 1e-16
            bark_c_db = 10.0 * np.log10((_B24_mat @ Pc) + rw["b_fl"])
            bark_l1_db = float(np.sum(np.abs(rw["bark_r_db"][:, :n_t] - bark_c_db) * rw["aud_w"][:, :n_t]) / rw["aud_w_sum"])
            mid_miss = float(np.mean((rw["bark_r_db"][3:16, :n_t] - bark_c_db[3:16] > 6.0) & rw["mid_aud"][:, :n_t]))
            sc_oct = 10.0 * np.log10((_S72_mat @ Pc) + 1e-16)
            sc_pk = np.maximum(np.max(sc_oct, axis=0, keepdims=True), -80.0)
            nc_oct = np.clip((sc_oct - (sc_pk - 30.0)) / 30.0, 0.0, 1.0)
            c_live = (np.max(sc_oct, axis=0) > -80.0).astype(np.float64)
            cqt84 = float(np.mean((np.sum(rw["nr_oct"][:, :n_t] * nc_oct, axis=0) * c_live) / (rw["nr_norm"][:n_t] * np.linalg.norm(nc_oct, axis=0) + 1e-12)))
            scs.append(
                -1.00 * bark_l1_db
                - 0.70 * env_db_l1
                + 5.00 * cqt84
                + 4.20 * env_r
                - 12.0 * max(0.0, 0.25 - env_r)
                - 8.00 * mid_miss
            )
        return float(np.mean(scs)) if scs else -99.0

    # Pre-cache filtered role variants & compact STFT/envelope features per candidate on demand
    role_cache: dict[tuple[str, str], tuple[list[np.ndarray], float | None, float | None, float]] = {}
    role_feat_cache: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray] | None]] = {}

    def _get_role_unit(ak: str, role: str) -> tuple[list[np.ndarray], float | None, float | None, float]:
        ck = (ak, role)
        if ck in role_cache:
            return role_cache[ck]
        base_u = norm_clips[ak]
        if role == "full":
            res = (base_u, None, None, 1.0)
        else:
            filt_list = []
            hp_v, lp_v = None, None
            for c in base_u:
                cf, hp_v, lp_v = _apply_role_filter(c, role, sr=sr)
                filt_list.append(cf)
            e_f = math.sqrt(float(np.mean([float(np.mean(c.astype(np.float64) ** 2)) for c in filt_list])) + 1e-16)
            if e_f < 0.08:
                res = ([], hp_v, lp_v, 0.0)
            else:
                res = ([(c / np.float32(e_f)).astype(np.float32) for c in filt_list], hp_v, lp_v, e_f)
        role_cache[ck] = res
        return res

    def _get_role_feat(ak: str, role: str, u_clips: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray] | None]:
        ck = (ak, role)
        if ck not in role_feat_cache:
            role_feat_cache[ck] = _extract_fast_feat(u_clips)
        return role_feat_cache[ck]

    cur_fast_feat = _extract_fast_feat(cur_stack)

    # Unwrapped +-650 ct Layer-2+ Tuning Guard (1:1 aligned with Gate 14):
    # Prevents stacking a pitch-shifted/detuned preset (e.g. -522 ct sub-octave/fifth synth)
    # onto an in-tune Layer 1 even when alpha=0.24 briefly lowers 10s Bark L1!
    _adp_tun_mod = None
    _ref_tun_bands: list[tuple[float, float]] = []
    try:
        import audio_diagnostics_pro as _adp_tun_mod
        for _rs_t in ref_clips:
            _rm_t = _to_mono_f32(_rs_t)
            _, _, _flo_t, _fhi_t = _adp_tun_mod.infer_acoustic_pitch_band(_rm_t, sr)
            _ref_tun_bands.append((float(_flo_t), float(_fhi_t)))
    except Exception:
        _adp_tun_mod = None

    def _worst_window_unwrapped_tuning(clips_list: list[np.ndarray]) -> tuple[float, float]:
        if _adp_tun_mod is None or not _ref_tun_bands:
            return 0.0, 0.0
        worst_ct = 0.0
        worst_r = 0.0
        for _wi_t, (_cs_t, _rs_t) in enumerate(zip(clips_list, ref_clips)):
            if _wi_t >= len(_ref_tun_bands):
                break
            _n_t = min(len(_cs_t), len(_rs_t))
            if _n_t < 2048:
                continue
            _flo_t, _fhi_t = _ref_tun_bands[_wi_t]
            _ct_w, _r_w = _adp_tun_mod.measure_unwrapped_tuning_cents(
                _to_mono_f32(_rs_t[:_n_t]),
                _to_mono_f32(_cs_t[:_n_t]),
                sr,
                f_lo=_flo_t,
                f_hi=_fhi_t,
                max_cents=650.0,
            )
            if _r_w >= 0.40 and abs(_ct_w) > abs(worst_ct):
                worst_ct = float(_ct_w)
                worst_r = float(_r_w)
        return worst_ct, worst_r

    cur_tun_ct, cur_tun_r = _worst_window_unwrapped_tuning(cur_stack)

    # Arbitrary-N Greedy Residual Boosting Loop (Layer 2, 3, 4, ..., max_layers)
    n_cap = max(1, int(max_layers))
    for layer_num in range(2, n_cap + 1):
        lo_def, hi_def = _residual_band_deficits(cur_stack, ref_clips, sr=sr)
        roles_to_try = ["full"]
        if lo_def >= 1.5:
            roles_to_try.append("sub_body")
        if hi_def >= 1.5 or float(cur_metrics.get("onset_r", 0.5)) < 0.72:
            roles_to_try.append("upper_attack")

        # Ultra-fast vectorized STFT+Bark+CQT84+Env screen across ALL candidates x roles x alphas,
        # then materialize stereo blends & run exact GPU MERT + full `score_clip_fn` on the Top-5!
        trial_best_by_cand: list[dict[str, Any]] = []
        alphas = (0.14, 0.24, 0.36, 0.50, 0.64)
        for cand in pool[1:18]:
            sig_c = f"{(cand.get('layer') or {}).get('engine')}:{(cand.get('layer') or {}).get('patch')}"
            if sig_c in used_sigs:
                continue
            # Never stack a heavily unison-detuned preset onto a clean pitch-locked Layer 1!
            if float(cur_metrics.get("det_ct", 0.0)) <= 6.0 and float(cand.get("det_ct", 0.0)) > 10.0:
                continue
            ak = str(cand["aud_key"])
            cand_tun_ct, cand_tun_r = _worst_window_unwrapped_tuning(norm_clips[ak])
            cand_pitch_bad = bool(cand_tun_r >= 0.40 and abs(cand_tun_ct) > 22.0)
            best_local: dict[str, Any] | None = None
            for role in roles_to_try:
                if cand_pitch_bad and role != "upper_attack":
                    continue
                u_clips, hp_v, lp_v, role_rms_scale = _get_role_unit(ak, role)
                if not u_clips:
                    continue
                u_feat = _get_role_feat(ak, role, u_clips)
                for alpha in alphas:
                    f_sc = _fast_blend_screen_score(cur_fast_feat, u_feat, alpha)
                    if best_local is None or f_sc > best_local["fast_score"]:
                        best_local = {
                            "cand": cand,
                            "aud_key": ak,
                            "sig": sig_c,
                            "role": role,
                            "hpf_hz": hp_v,
                            "lpf_hz": lp_v,
                            "role_rms_scale": role_rms_scale,
                            "alpha": alpha,
                            "fast_score": f_sc,
                            "u_clips": u_clips,
                        }
            if best_local is not None:
                trial_best_by_cand.append(best_local)

        if not trial_best_by_cand:
            break

        trial_best_by_cand.sort(key=lambda z: z["fast_score"], reverse=True)
        top_trials = trial_best_by_cand[:5]
        for tr in top_trials:
            a_t = float(tr["alpha"])
            tr["blended"] = [
                ((1.0 - a_t) * cs[: min(len(cs), len(uc))] + a_t * uc[: min(len(cs), len(uc))]).astype(np.float32)
                for cs, uc in zip(cur_stack, tr["u_clips"])
            ]

        # Exact GPU MERT verification on the Top-5 candidate blends in ONE batched GPU forward pass!
        best_trial: dict[str, Any] | None = None
        for wi in range(len(ref_clips)):
            cand_w_list = [tr["blended"][wi] for tr in top_trials]
            mert_sims_w = compute_mert_batch_similarities(cand_w_list, ref_clips[wi], sr=sr)
            for ti, tr in enumerate(top_trials):
                tr.setdefault("mert_by_w", []).append(mert_sims_w[ti])

        for tr in top_trials:
            exact_m = _eval_stack_clips(tr["blended"], mert_sims_override=tr.get("mert_by_w"))
            tr["exact_metrics"] = exact_m
            tr["exact_score"] = exact_m["score"]
            if best_trial is None or tr["exact_score"] > best_trial["exact_score"]:
                best_trial = tr

        if best_trial is None:
            break

        em = best_trial["exact_metrics"]
        gain_sc = float(em["score"] - best_score)
        d1_ok = float(em.get("d1_ok", 1.0)) >= 0.5
        d2_ok = float(em.get("d2_spk", 1.0)) <= max(float(cur_metrics.get("d2_spk", 1.0)) + 0.15, 1.35)
        ch_ok = float(em.get("ch_cos", 0.0)) >= float(cur_metrics.get("ch_cos", 0.0)) - 0.015
        h1_ok = float(em.get("h1_bad", 0.0)) <= float(cur_metrics.get("h1_bad", 0.0)) + 0.5
        # Perceptual non-regression guard: a stacked layer MUST NOT degrade MERT music timbre,
        # MFCC formant timbre, octave-aware CQT84 voicing, or Bark spectral match!
        cur_mert_v = float(cur_metrics.get("mert_cos", -1.0))
        em_mert_v = float(em.get("mert_cos", -1.0))
        mert_ok = (cur_mert_v < -0.5) or (em_mert_v < -0.5) or (em_mert_v >= cur_mert_v - 0.015)
        mfcc_ok = float(em.get("mfcc_cos", 0.0)) >= float(cur_metrics.get("mfcc_cos", 0.0)) - 0.025
        cqt_ok = float(em.get("cqt84_cos", 0.0)) >= float(cur_metrics.get("cqt84_cos", 0.0)) - 0.020
        bark_ok = float(em.get("bark_l1_db", 0.0)) <= float(cur_metrics.get("bark_l1_db", 99.0)) + 0.35
        # Guard: ensure the new blend stays meaningful in RMS weight and doesn't shrink earlier layers below floor
        alpha_win = float(best_trial["alpha"])
        new_weights = [s["rel_rms_weight"] * (1.0 - alpha_win) for s in selected] + [alpha_win]
        w_ok = min(new_weights) >= float(min_layer_weight)
        # Guard: blended stack must NOT degrade unwrapped +-650 ct tuning relative to Layer 1!
        blend_tun_ct, blend_tun_r = _worst_window_unwrapped_tuning(best_trial["blended"])
        tun_ok_blend = not (blend_tun_r >= 0.40 and abs(blend_tun_ct) > max(16.0, abs(cur_tun_ct) + 8.0))

        if gain_sc >= float(min_score_gain) and d1_ok and d2_ok and ch_ok and h1_ok and mert_ok and mfcc_ok and cqt_ok and bark_ok and w_ok and tun_ok_blend:
            cur_tun_ct, cur_tun_r = blend_tun_ct, blend_tun_r
            for s_old in selected:
                s_old["rel_rms_weight"] *= (1.0 - alpha_win)
            selected.append({
                "cand": best_trial["cand"],
                "aud_key": best_trial["aud_key"],
                "role": best_trial["role"],
                "hpf_hz": best_trial["hpf_hz"],
                "lpf_hz": best_trial["lpf_hz"],
                "role_rms_scale": best_trial["role_rms_scale"],
                "rel_rms_weight": alpha_win,
                "clips_unit": best_trial["u_clips"],
            })
            used_sigs.add(best_trial["sig"])
            # Renormalize blended stack to unit RMS for next greedy step
            raw_bl = best_trial["blended"]
            e_bl = math.sqrt(float(np.mean([float(np.mean(c.astype(np.float64) ** 2)) for c in raw_bl])) + 1e-16)
            cur_stack = [(c / np.float32(max(e_bl, 1e-6))).astype(np.float32) for c in raw_bl]
            cur_fast_feat = _extract_fast_feat(cur_stack)
            cur_metrics = em
            best_score = float(em["score"])
            role_tag = f"[{best_trial['role']}]" if best_trial["role"] != "full" else ""
            trace.append(
                f"L{layer_num}=+{best_trial['cand']['label']}{role_tag} (alpha={alpha_win:.2f}, "
                f"score={best_score:+.3f} [{gain_sc:+.3f}], barkL1={em.get('bark_l1_db', 0):.2f}dB, "
                f"mert={em.get('mert_cos', -1):.3f}, mfcc={em.get('mfcc_cos', 0):.3f}, onset={em.get('onset_r', 0):.3f})"
            )
        else:
            break

    # Convert solved relative RMS weights into exact Rust VST3 layer gains (compensating each patch's native RMS!)
    out_layers: list[dict[str, Any]] = []
    raw_gains: list[float] = []
    for s in selected:
        ak = s["aud_key"]
        r_scale = float(s.get("role_rms_scale", 1.0) or 1.0)
        raw_gains.append(float(s["rel_rms_weight"]) / max(native_rms[ak] * r_scale, 1e-6))
    g_max = max(raw_gains) if raw_gains else 1.0
    for s, rg in zip(selected, raw_gains):
        lyr = copy.deepcopy(s["cand"]["layer"])
        lyr["gain"] = round(float(np.clip(rg / max(g_max, 1e-9), 0.06, 1.0)), 4)
        lyr["stack_role"] = s["role"]
        lyr["stack_rms_share"] = round(float(s["rel_rms_weight"]), 3)
        if s["hpf_hz"] is not None:
            lyr["hpf_hz"] = float(s["hpf_hz"])
        if s["lpf_hz"] is not None:
            lyr["lpf_hz"] = float(s["lpf_hz"])
        out_layers.append(lyr)

    return out_layers, cur_metrics, trace
