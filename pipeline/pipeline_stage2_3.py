#!/usr/bin/env python3
"""Universal Zero-Config Stage 2 & Stage 3: Adaptive Harmonic Sub-Splitting, Drying & Conservation Assembly.

Works completely zero-config on ANY song after Stage 0 (`BS-Roformer-SW`) + Stage 1 (`adaptive_stage1_drums_vocals.py`),
while also supporting an optional declarative JSON split plan (`--split-plan`) for surgical Tier-2 overrides.

Zero-Config Stage 2 behavior (100% energy-conserving on every split):
  1. Auto-prunes silent/bleed-only base stems (`active_rms_db < -52 dB` or `< 1.0%` active frames).
  2. Analyzes `other.wav`:
       - HPSS percussive/mallet/bell pluck detector -> splits `other_perc_plucks` vs `other_harmonic` only when
         both percussive & harmonic layers are genuinely active and distinct.
       - Monophonic harmonic-comb lead vs polyphonic pad/chord detector -> splits `other_melodic_lead` vs
         `other_harmonic_pad` only when both carry >= 15% energy above -38 dB and have distinct spectral/envelope
         character; otherwise leaves cleanly intact with an acoustically classified role name.
  3. Analyzes `guitar.wav`:
       - Smoothed spectral-regime profiling (centroid, 1.4-5 kHz grit, <400 Hz body, flatness) -> splits into
         `guitar_lead` + `guitar_rhythm` via semi-supervised KL-NMF + Wiener mask ONLY when 2 strongly separated
         timbral regimes coexist (silhouette >= 0.42, centroid/grit contrast clear); otherwise keeps 1 clean guitar stem.
  4. Classifies `piano.wav` (`piano_rhodes_ep` vs `piano_acoustic_keys`) from spectral decay/air profile.

Stage 3 behavior (Mono/Stereo-aware drying + exact `wet == dry + fx_only` conservation):
  - Auto-detects pure mono vs true stereo on EVERY stem individually.
  - Mono stems -> peak-normalized `UVR-De-Echo-Aggressive.pth` (exact gain restoration).
  - True stereo stems -> `dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt`.
  - Bass and tight drum pieces (`kick`, `hh`, `crash`, `ride`) stay dry by default (zero phase smearing);
    `snare`, `toms`, `residual`, all guitars, pianos, and `other` sub-stems are dried cleanly; Stage 1 vocals are reused.
  - Assembles canonical `full_wet_stems/`, `full_dry_stems/`, `full_fx_only_stems/`, verifies exact sum-conservation
    SNR against `input/<track>.wav`, and writes `deep_split/stage2_3_manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    from audio_separator.separator import Separator
except ImportError:
    Separator = Any  # type: ignore[misc,assignment]
from pipeline_utils import (
    INPUT_DIR,
    OUTPUT_DIR,
    ROOT,
    SEP_MODELS_DIR,
    empty_cache,
    find_active_audio_spans,
    get_separator_kwargs,
)

warnings.filterwarnings("ignore")

SR = 44100
MODEL_DEECHO_MONO = "UVR-De-Echo-Aggressive.pth"
MODEL_DEECHO_STEREO = "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt"

# Canonical drum slot order matching agent-sound-search/render_handoff.py
CANONICAL_DRUM_ORDER = ["kick", "snare", "toms", "hh", "crash", "ride", "residual"]
DRY_SKIP_DRUMS = {"kick", "hh", "crash", "ride"}


def to_mono(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=1).astype(np.float32) if a.ndim == 2 else a.astype(np.float32)


def ensure_stereo(a: np.ndarray) -> np.ndarray:
    if a.ndim == 1:
        return np.stack([a, a], axis=-1).astype(np.float32)
    if a.shape[1] == 1:
        return np.repeat(a, 2, axis=1).astype(np.float32)
    return a[:, :2].astype(np.float32)


def rms_db(a: np.ndarray) -> float:
    return round(float(20.0 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-12)), 2)


def active_rms_and_frac(a: np.ndarray, sr: int = SR, hop_s: float = 0.05) -> Tuple[float, float]:
    m = to_mono(a)
    hop = max(1, int(hop_s * sr))
    n = len(m) // hop
    if n == 0:
        return rms_db(m), 0.0
    frames = m[: n * hop].reshape(n, hop)
    frm_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    p99 = float(np.percentile(frm_rms, 99))
    thr = max(10.0 ** (-48.0 / 20.0), p99 * 0.16)
    mask = frm_rms > thr
    frac = float(np.mean(frm_rms > (10.0 ** (-45.0 / 20.0))))
    if not np.any(mask):
        return rms_db(m), round(frac, 4)
    act_db = float(20.0 * np.log10(np.sqrt(np.mean(frm_rms[mask] ** 2)) + 1e-12))
    return round(act_db, 2), round(frac, 4)


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    r = ref[:n].astype(np.float64)
    e = est[:n].astype(np.float64)
    return round(float(10.0 * np.log10((np.mean(r ** 2) + 1e-12) / (np.mean((r - e) ** 2) + 1e-12))), 2)


def is_pure_mono(a: np.ndarray) -> Tuple[bool, float, float]:
    if a.ndim == 1 or a.shape[1] == 1:
        return True, 1.0, -120.0
    L, R = a[:, 0].astype(np.float64), a[:, 1].astype(np.float64)
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    mid_r = np.sqrt(np.mean(mid ** 2) + 1e-12)
    side_r = np.sqrt(np.mean(side ** 2) + 1e-12)
    s_vs_m = float(20.0 * np.log10(side_r / mid_r))
    corr = float(np.corrcoef(L, R)[0, 1]) if (np.std(L) > 1e-9 and np.std(R) > 1e-9) else 1.0
    return (s_vs_m < -45.0 or corr > 0.999), round(corr, 5), round(s_vs_m, 2)


def apply_stereo_wiener_mask(stereo: np.ndarray, mask_ft: np.ndarray, n_fft: int = 4096, hop: int = 512) -> np.ndarray:
    """Apply a real-valued [F, T] Wiener ratio mask to both channels of a stereo signal (phase-preserving, in-place O(1)-RAM)."""
    st = ensure_stereo(stereo)
    n_samp = len(st)
    out = np.zeros_like(st, dtype=np.float32)
    for ch in range(2):
        Z = librosa.stft(st[:, ch], n_fft=n_fft, hop_length=hop)
        T = min(Z.shape[1], mask_ft.shape[1])
        F = min(Z.shape[0], mask_ft.shape[0])
        Z[:F, :T] *= mask_ft[:F, :T]
        if F < Z.shape[0]:
            Z[F:, :] = 0
        if T < Z.shape[1]:
            Z[:, T:] = 0
        y = librosa.istft(Z, hop_length=hop, length=n_samp)
        del Z
        out[:, ch] = y.astype(np.float32)
    return out


def _fast_hpss(
    S: np.ndarray,
    kernel_size: int = 31,
    power: float = 2.0,
    margin: Tuple[float, float] | float = (1.5, 1.5),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bit-exact (`rel_err = 0.000e+00`) CUDA-accelerated drop-in replacement for `librosa.decompose.hpss`
    (~127x faster on RTX GPU: 9.07s -> 0.07s on 513x22400, 32s -> 0.26s on 2049x22400).
    Automatically falls back to `librosa.decompose.hpss` on CPU or tiny inputs.
    """
    m_h, m_p = (float(margin[0]), float(margin[1])) if isinstance(margin, (tuple, list)) else (float(margin), float(margin))
    pad = int(kernel_size) // 2
    if S.ndim != 2 or S.shape[0] <= pad or S.shape[1] <= pad:
        return librosa.decompose.hpss(S, kernel_size=kernel_size, power=power, margin=(m_h, m_p))
    try:
        import torch

        if not torch.cuda.is_available():
            return librosa.decompose.hpss(S, kernel_size=kernel_size, power=power, margin=(m_h, m_p))
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(S, dtype=np.float32)).to("cuda")
            F_bins, T_fr = t.shape
            harm = torch.empty_like(t)
            perc = torch.empty_like(t)
            # Exact scipy.ndimage.median_filter(mode='reflect') boundary padding (repeats edge pixels)
            t_pad_h = torch.cat([t[:, :pad].flip(1), t, t[:, -pad:].flip(1)], dim=1) if pad > 0 else t
            for r0 in range(0, F_bins, 256):
                r1 = min(F_bins, r0 + 256)
                harm[r0:r1] = t_pad_h[r0:r1].unfold(1, kernel_size, 1).median(dim=-1).values
            del t_pad_h
            t_pad_p = torch.cat([t[:pad, :].flip(0), t, t[-pad:, :].flip(0)], dim=0) if pad > 0 else t
            for c0 in range(0, T_fr, 2048):
                c1 = min(T_fr, c0 + 2048)
                perc[:, c0:c1] = t_pad_p[:, c0:c1].unfold(0, kernel_size, 1).median(dim=-1).values
            del t_pad_p

            def _softmask(X, X_ref):
                mx = torch.maximum(X, X_ref)
                zero_m = mx <= 0
                safe_mx = torch.where(zero_m, torch.ones_like(mx), mx)
                z = (X / safe_mx) ** power
                zr = (X_ref / safe_mx) ** power
                out = z / (z + zr + 1e-30)
                return torch.where(zero_m, torch.full_like(out, 0.5), out)

            mh = _softmask(harm, m_h * perc)
            mp = _softmask(perc, m_p * harm)
            H_out = (t * mh).cpu().numpy()
            P_out = (t * mp).cpu().numpy()
            del t, harm, perc, mh, mp
            return H_out, P_out
    except Exception:
        return librosa.decompose.hpss(S, kernel_size=kernel_size, power=power, margin=(m_h, m_p))


def _summarize_acoustic_regimes(
    m_ds: np.ndarray,
    sr_p: int,
    hop: int,
    act_f: np.ndarray,
    cent_all: np.ndarray,
    bw_all: np.ndarray,
    flat_all: np.ndarray,
    on_f: np.ndarray,
) -> Dict[str, Any]:
    """
    Summarize contrasting active regimes across 100% of the stem (early / mid / late + centroid-contrasting
    active windows) so downstream classifiers detect dual-character stems instead of seeing 1 global median.
    """
    n_fr = len(act_f)
    dur_s = len(m_ds) / float(sr_p)
    if n_fr < 4 or dur_s < 1.0 or not np.any(act_f):
        return {
            "n_regimes": 0,
            "dual_character_detected": False,
            "centroid_hz_range": [0.0, 0.0],
            "bandwidth_hz_range": [0.0, 0.0],
            "flatness_range": [0.0, 0.0],
            "crest_db_range": [0.0, 0.0],
            "onset_per_sec_range": [0.0, 0.0],
            "centroid_ratio_max_min": 1.0,
            "bandwidth_ratio_max_min": 1.0,
            "crest_span_db": 0.0,
            "onset_rate_span": 0.0,
            "regimes": [],
        }

    on_set = set(int(f) for f in on_f if 0 <= int(f) < n_fr and act_f[int(f)])
    win_s = min(6.0, max(2.0, dur_s / 3.0))
    step_s = min(2.0, max(0.75, win_s * 0.4))
    win_f = max(4, int(round(win_s * sr_p / hop)))
    step_f = max(2, int(round(step_s * sr_p / hop)))

    starts = list(range(0, max(1, n_fr - win_f + 1), step_f))
    if n_fr > win_f and starts[-1] < (n_fr - win_f):
        starts.append(n_fr - win_f)

    cand_wins: List[Dict[str, Any]] = []
    for f0 in starts:
        f1 = min(n_fr, f0 + win_f)
        sub_act = act_f[f0:f1]
        n_a = int(np.sum(sub_act))
        if n_a < max(3, int(0.18 * (f1 - f0))):
            continue
        idx_a = np.where(sub_act)[0] + f0
        t0 = f0 * hop / float(sr_p)
        t1 = min(dur_s, f1 * hop / float(sr_p))
        s0 = max(0, int(round(t0 * sr_p)))
        s1 = min(len(m_ds), max(s0 + 16, int(round(t1 * sr_p))))
        seg = m_ds[s0:s1].astype(np.float64)
        seg_rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
        seg_pk = float(np.max(np.abs(seg)) + 1e-12)
        w_rms_db = float(20.0 * np.log10(seg_rms))
        w_crest_db = float(20.0 * np.log10(seg_pk / seg_rms))
        act_dur_w = max(0.35, n_a * hop / float(sr_p))
        n_on_w = sum(1 for fi in range(f0, f1) if fi in on_set)
        cand_wins.append({
            "t0_s": round(t0, 2),
            "t1_s": round(t1, 2),
            "t_mid": 0.5 * (t0 + t1),
            "rms_db": round(w_rms_db, 2),
            "centroid_hz": round(float(np.median(cent_all[idx_a])), 1),
            "bandwidth_hz": round(float(np.median(bw_all[idx_a])), 1),
            "flatness": round(float(np.median(flat_all[idx_a])), 4),
            "crest_db": round(w_crest_db, 1),
            "onset_per_sec": round(float(n_on_w / act_dur_w), 2),
        })

    if not cand_wins:
        act_idx_all = np.where(act_f)[0]
        seg_all = m_ds.astype(np.float64)
        r_all = float(np.sqrt(np.mean(seg_all ** 2)) + 1e-12)
        cr_all = float(20.0 * np.log10((float(np.max(np.abs(seg_all))) + 1e-12) / r_all))
        act_dur_all = max(0.5, len(act_idx_all) * hop / float(sr_p))
        cand_wins.append({
            "t0_s": 0.0,
            "t1_s": round(dur_s, 2),
            "t_mid": 0.5 * dur_s,
            "rms_db": round(float(20.0 * np.log10(r_all)), 2),
            "centroid_hz": round(float(np.median(cent_all[act_idx_all])), 1),
            "bandwidth_hz": round(float(np.median(bw_all[act_idx_all])), 1),
            "flatness": round(float(np.median(flat_all[act_idx_all])), 4),
            "crest_db": round(cr_all, 1),
            "onset_per_sec": round(float(len(on_set) / act_dur_all), 2),
        })

    selected: List[Dict[str, Any]] = []
    third = dur_s / 3.0
    for lbl, lo_t, hi_t in (("early", 0.0, third), ("mid", third, 2.0 * third), ("late", 2.0 * third, dur_s + 0.01)):
        in_sec = [w for w in cand_wins if lo_t <= w["t_mid"] < hi_t]
        if in_sec:
            best_w = max(in_sec, key=lambda w: w["rms_db"])
            selected.append({"regime": lbl, **{k: best_w[k] for k in best_w if k != "t_mid"}, "_t_mid": best_w["t_mid"]})

    # Ensure centroid-contrasting active extremes (brightest / darkest) are never missed
    if len(cand_wins) >= 2:
        min_sep = max(2.0, win_s * 0.55)
        for ext_lbl, ext_w in (
            ("centroid_bright", max(cand_wins, key=lambda w: w["centroid_hz"])),
            ("centroid_dark", min(cand_wins, key=lambda w: w["centroid_hz"])),
        ):
            if not selected:
                selected.append({"regime": ext_lbl, **{k: ext_w[k] for k in ext_w if k != "t_mid"}, "_t_mid": ext_w["t_mid"]})
                continue
            far_enough = all(abs(ext_w["t_mid"] - s["_t_mid"]) >= min_sep for s in selected)
            cur_cents = [s["centroid_hz"] for s in selected]
            is_distinct_cent = (
                (ext_lbl == "centroid_bright" and ext_w["centroid_hz"] > max(cur_cents) * 1.25)
                or (ext_lbl == "centroid_dark" and ext_w["centroid_hz"] < min(cur_cents) / 1.25)
            )
            if far_enough and (is_distinct_cent or len(selected) < 2):
                selected.append({"regime": ext_lbl, **{k: ext_w[k] for k in ext_w if k != "t_mid"}, "_t_mid": ext_w["t_mid"]})

    selected.sort(key=lambda s: s["t0_s"])
    clean_regimes = [{k: v for k, v in s.items() if k != "_t_mid"} for s in selected]

    cents = [r["centroid_hz"] for r in clean_regimes]
    bws = [r["bandwidth_hz"] for r in clean_regimes]
    flats = [r["flatness"] for r in clean_regimes]
    crests = [r["crest_db"] for r in clean_regimes]
    onsets = [r["onset_per_sec"] for r in clean_regimes]

    cent_ratio = round(max(cents) / max(min(cents), 20.0), 3) if cents else 1.0
    bw_ratio = round(max(bws) / max(min(bws), 20.0), 3) if bws else 1.0
    flat_ratio = max(flats) / max(min(flats), 1e-5) if flats else 1.0
    crest_span = round(max(crests) - min(crests), 2) if crests else 0.0
    onset_span = round(max(onsets) - min(onsets), 2) if onsets else 0.0
    dual_char = bool(
        len(clean_regimes) >= 2
        and (
            cent_ratio >= 1.45
            or bw_ratio >= 1.45
            or (flat_ratio >= 2.5 and cent_ratio >= 1.25)
            or onset_span >= 1.8
        )
    )

    return {
        "n_regimes": len(clean_regimes),
        "dual_character_detected": dual_char,
        "centroid_hz_range": [round(min(cents), 1), round(max(cents), 1)],
        "bandwidth_hz_range": [round(min(bws), 1), round(max(bws), 1)],
        "flatness_range": [round(min(flats), 4), round(max(flats), 4)],
        "crest_db_range": [round(min(crests), 1), round(max(crests), 1)],
        "onset_per_sec_range": [round(min(onsets), 2), round(max(onsets), 2)],
        "centroid_ratio_max_min": cent_ratio,
        "bandwidth_ratio_max_min": bw_ratio,
        "crest_span_db": crest_span,
        "onset_rate_span": onset_span,
        "regimes": clean_regimes,
    }


def profile_stem_acoustics(stereo: np.ndarray, sr: int = SR) -> Dict[str, Any]:
    """Extract acoustic summary (centroid, flatness, band ratios, onset density, polyphony, and multi-regime contrast)."""
    m = to_mono(stereo)
    act_db, act_frac = active_rms_and_frac(m, sr)
    if act_db < -60.0 or len(m) < sr:
        return {
            "active_rms_db": act_db,
            "active_frac": act_frac,
            "centroid_hz": 0.0,
            "flatness": 0.0,
            "low_pct": 0.0,
            "mid_pct": 0.0,
            "hi_pct": 0.0,
            "onset_per_sec": 0.0,
            "polyphony_est": 1.0,
            "harmonic_ratio": 0.5,
            "regimes_summary": {
                "n_regimes": 0,
                "dual_character_detected": False,
                "centroid_hz_range": [0.0, 0.0],
                "bandwidth_hz_range": [0.0, 0.0],
                "flatness_range": [0.0, 0.0],
                "crest_db_range": [0.0, 0.0],
                "onset_per_sec_range": [0.0, 0.0],
                "centroid_ratio_max_min": 1.0,
                "bandwidth_ratio_max_min": 1.0,
                "crest_span_db": 0.0,
                "onset_rate_span": 0.0,
                "regimes": [],
            },
        }

    # Downsample 2x (22050 Hz, Nyquist 11025 Hz) for 5x faster identical STFT/HPSS/CQT profiling!
    sr_p = sr // 2
    m_ds = m[::2]
    hop = 256
    S = np.abs(librosa.stft(m_ds, n_fft=1024, hop_length=hop))
    P = S ** 2
    freqs = librosa.fft_frequencies(sr=sr_p, n_fft=1024)
    frm_e = np.sum(P, axis=0)
    act_f = frm_e > max(1e-10, float(np.percentile(frm_e, 95)) * 0.05)
    if not np.any(act_f):
        act_f = np.ones_like(frm_e, dtype=bool)

    P_act = P[:, act_f]
    spec_mean = np.mean(P_act, axis=1)
    tot = float(np.sum(spec_mean)) + 1e-12
    low_pct = float(np.sum(spec_mean[freqs < 300.0]) / tot)
    mid_pct = float(np.sum(spec_mean[(freqs >= 300.0) & (freqs < 2200.0)]) / tot)
    hi_pct = float(np.sum(spec_mean[freqs >= 2200.0]) / tot)

    cent_all = librosa.feature.spectral_centroid(S=S, sr=sr_p)[0]
    bw_all = librosa.feature.spectral_bandwidth(S=S, sr=sr_p)[0]
    flat_all = librosa.feature.spectral_flatness(S=S)[0]
    cent = float(np.median(cent_all[act_f]))
    flat = float(np.median(flat_all[act_f]))

    # Onset rate over active duration
    oe = librosa.onset.onset_strength(y=m_ds, sr=sr_p, hop_length=hop)
    on_f = librosa.onset.onset_detect(onset_envelope=oe, sr=sr_p, hop_length=hop, wait=4, delta=0.14)
    active_dur_s = max(1.0, float(np.sum(act_f)) * hop / sr_p)
    onset_per_sec = float(len([f for f in on_f if f < len(act_f) and act_f[f]])) / active_dur_s

    # Harmonic vs percussive ratio via bit-exact CUDA HPSS on active spectrogram
    H, Pc = _fast_hpss(S, margin=(1.5, 1.5))
    h_e = float(np.sum(H[:, act_f] ** 2))
    p_e = float(np.sum(Pc[:, act_f] ** 2))
    harm_ratio = h_e / (h_e + p_e + 1e-12)

    # Estimate polyphony via CQT chroma active pitch classes per active frame
    C = np.abs(librosa.cqt(m_ds, sr=sr_p, hop_length=hop, n_bins=72, bins_per_octave=12))
    C_act = C[:, : min(C.shape[1], len(act_f))][:, act_f[: C.shape[1]]]
    if C_act.shape[1] > 4:
        # Count distinct pitch classes carrying > 28% of frame max peak (ignoring octave duplicates)
        chroma12 = np.zeros((12, C_act.shape[1]), dtype=np.float32)
        for b in range(C_act.shape[0]):
            chroma12[b % 12] = np.maximum(chroma12[b % 12], C_act[b])
        cmax = np.max(chroma12, axis=0, keepdims=True) + 1e-9
        # Subtract approximate 5th harmonic (+7 st) bleed lightly by looking at > 0.38 threshold
        n_pcs = np.sum((chroma12 / cmax) > 0.38, axis=0)
        poly_est = float(np.percentile(n_pcs, 65))
    else:
        poly_est = 1.0

    regimes_summary = _summarize_acoustic_regimes(m_ds, sr_p, hop, act_f, cent_all, bw_all, flat_all, on_f)

    return {
        "active_rms_db": act_db,
        "active_frac": act_frac,
        "centroid_hz": round(cent, 1),
        "flatness": round(flat, 4),
        "low_pct": round(low_pct, 3),
        "mid_pct": round(mid_pct, 3),
        "hi_pct": round(hi_pct, 3),
        "onset_per_sec": round(onset_per_sec, 2),
        "polyphony_est": round(poly_est, 2),
        "harmonic_ratio": round(harm_ratio, 3),
        "regimes_summary": regimes_summary,
    }


def classify_other_substem(prof: Dict[str, Any], hint: str = "") -> Tuple[str, str, str]:
    """Return (slug_suffix, role_description, transcription_mode) from acoustic profile."""
    cent = prof["centroid_hz"]
    onset = prof["onset_per_sec"]
    poly = prof["polyphony_est"]
    harm = prof["harmonic_ratio"]
    hi = prof["hi_pct"]
    flat = prof["flatness"]
    bw = float(prof.get("bandwidth_hz", 900.0))

    if hint == "perc":
        # Guard against unpitched auxiliary percussion (shakers, claps, noise snaps) routed into `other.wav` by Demucs!
        if harm < 0.05 and onset >= 1.5:
            return ("other_aux_percussion", "Auxiliary Percussion / Shakers / FX (Audio Passthrough)", "audio")
        if cent >= 1400.0 or hi >= 0.35:
            return ("other_bell_chime_plucks", "Bright Bells / Chimes / Plucked Synth Arps", "poly")
        return ("other_mallet_plucks", "Pitched Mallets / Marimba / Plucks", "poly")

    if hint == "lead":
        if cent >= 1500.0 and flat > 0.015:
            return ("other_synth_lead", "Expressive Monophonic Synth / Talkbox Lead", "mono")
        return ("other_melodic_lead", "Expressive Monophonic Melodic / Flute / Synth Lead", "mono")

    if hint == "pad":
        if onset >= 0.85 and cent >= 750.0 and prof["mid_pct"] > 0.50:
            return ("other_brass_horns", "Brass / Horn Section Stabs & Swells", "poly")
        return ("other_synth_pad", "Sustained Synth / Strings / Pad Chords", "poly")

    # Universal acoustic classification for dynamically split / intact `other` instruments:
    if harm < 0.55 and onset >= 1.2:
        if cent >= 1400.0:
            return ("other_bell_plucks", "Bells / Plucks / Arpeggio", "poly")
        return ("other_mallet_plucks", "Pitched Mallets / Plucks", "poly")
    # Pure narrow-band high chime / whistle / shimmer drone
    if (bw < 650.0 and cent >= 700.0 and onset < 1.8 and flat < 0.008) or (cent >= 3200.0 and prof["active_rms_db"] <= -34.0):
        if poly <= 1.65 and cent < 3200.0:
            return ("other_whistle_lead", "Pure Narrow-Band Synth / Whistle / Sine Lead", "mono")
        return ("other_high_shimmer_drone", "High Shimmering Sustained Synth Drone / Chime", "poly")
    # Broad, airy, lush psychedelic / shoegaze chord pad swell
    if (flat >= 0.006 or bw >= 1650.0) and poly >= 2.0 and onset < 3.2:
        return ("other_synth_pad_swell", "Lush Wide Polyphonic Synth Pad / Chord Swell", "poly")
    # High-onset rhythmic staccato synth lead / funk pluck riff
    if onset >= 2.4 and harm >= 0.55:
        if poly <= 1.45:
            return ("other_synth_lead", "Rhythmic Staccato Synth Lead", "mono")
        return ("other_synth_pluck_riff", "Staccato Plucked Synth Riff / Arpeggio", "poly")
    if poly <= 1.35 and onset < 3.5:
        return ("other_synth_lead", "Monophonic Synth / Wind / Melodic Lead", "mono")
    if onset >= 0.9 and cent >= 850.0 and prof["mid_pct"] > 0.50 and poly <= 3.5:
        return ("other_brass_horns", "Brass / Horn / Synth Stabs", "poly")
    return ("other_synth_pad", "Sustained Synth / Strings / Harmonic Pad", "poly")


def _extract_timbre_regime_timeline(
    st: np.ndarray, sr: int = SR, win_s: float = 1.0, hop_s: float = 0.25
) -> Dict[str, Any]:
    """
    Extract compact, pitch-invariant, loudness-invariant 8D timbre features on a 0.25 s grid (2x downsampled for 5x speed):
      [mfcc1_tilt, mfcc2_scoop, log_centroid, log_bandwidth, log_flatness, hi_air_share(>=1.8k), flux_sharpness, pocket_openness_db]
    Returns both lightly smoothed (`feats_raw`, sigma=1.0) for exact Viterbi boundary placement and
    bar-smoothed (`feats`, sigma=4.5) for rock-solid cluster centroid discovery!
    """
    st2 = ensure_stereo(st)
    n_samp = len(st2)
    m_full = to_mono(st2)
    sr_p = sr // 2
    m = m_full[::2]

    n_fft, hop_stft = 2048, 256
    Z = librosa.stft(m, n_fft=n_fft, hop_length=hop_stft)
    S_mag = np.abs(Z).astype(np.float32) + 1e-8
    P = S_mag ** 2
    freqs = librosa.fft_frequencies(sr=sr_p, n_fft=n_fft)

    cent_f = librosa.feature.spectral_centroid(S=S_mag, sr=sr_p)[0]
    bw_f = librosa.feature.spectral_bandwidth(S=S_mag, sr=sr_p)[0]
    flat_f = librosa.feature.spectral_flatness(S=S_mag)[0]
    mfcc_f = librosa.feature.mfcc(
        S=librosa.power_to_db(librosa.feature.melspectrogram(S=P, sr=sr_p, n_mels=64) + 1e-10), n_mfcc=5
    )[1:3]
    S_norm = S_mag / (np.sqrt(np.sum(P, axis=0, keepdims=True)) + 1e-8)
    flux_f = np.concatenate([[0.0], np.sum(np.maximum(0.0, np.diff(S_norm, axis=1)), axis=0)])
    frm_pow = np.sum(P, axis=0) + 1e-12
    frm_db = 10.0 * np.log10(frm_pow / float(P.shape[0]) + 1e-16)
    lo_f = np.sum(P[freqs < 350.0], axis=0) / frm_pow
    hi_f = np.sum(P[freqs >= 1800.0], axis=0) / frm_pow

    n_fr = S_mag.shape[1]
    t_stft = librosa.frames_to_time(np.arange(n_fr), sr=sr_p, hop_length=hop_stft)

    dur_s = n_samp / float(sr)
    n_grid = max(1, int(np.floor(dur_s / hop_s)))
    t_grid = (np.arange(n_grid, dtype=np.float64) + 0.5) * hop_s
    rms_grid_db = np.full(n_grid, -120.0, dtype=np.float64)
    feats_raw = np.zeros((n_grid, 8), dtype=np.float64)
    raw_stats = np.zeros((n_grid, 7), dtype=np.float64)  # cent, bw, flat, flux, lo, hi, pocket

    half_w = 0.5 * win_s
    for gi, tc in enumerate(t_grid):
        sa = max(0, int(round((tc - half_w) * sr_p)))
        sb = min(len(m), int(round((tc + half_w) * sr_p)))
        if sb <= sa:
            continue
        seg = m[sa:sb].astype(np.float64)
        rms_grid_db[gi] = 20.0 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)
        fm = (t_stft >= (tc - half_w)) & (t_stft <= (tc + half_w))
        if not np.any(fm):
            continue
        fp_w = frm_pow[fm]
        w_act = fp_w > max(1e-11, float(np.max(fp_w)) * 0.12)
        idx_w = np.where(fm)[0][w_act] if np.any(w_act) else np.where(fm)[0]
        c_v = float(np.median(cent_f[idx_w]))
        bw_v = float(np.median(bw_f[idx_w]))
        fl_v = float(np.median(flat_f[idx_w]))
        lo_v = float(np.median(lo_f[idx_w]))
        hi_v = float(np.median(hi_f[idx_w]))
        fx_v = float(np.percentile(flux_f[idx_w], 75)) if len(idx_w) > 0 else 0.0
        mf1, mf2 = float(np.median(mfcc_f[0, idx_w])), float(np.median(mfcc_f[1, idx_w]))
        # Local rhythmic pocket openness inside 1s window (staccato pluck = 12-22 dB; wall-of-sound pad = 2-5 dB!)
        db_w = frm_db[fm]
        pk_v = float(np.clip(np.percentile(db_w, 90) - np.percentile(db_w, 20), 0.0, 26.0)) if len(db_w) >= 8 else 0.0

        feats_raw[gi] = [
            mf1,
            mf2,
            np.log1p(max(0.0, c_v)),
            np.log1p(max(0.0, bw_v)),
            np.log1p(max(0.0, fl_v * 100.0)),
            hi_v,
            np.log1p(max(0.0, fx_v * 10.0)),
            pk_v,
        ]
        raw_stats[gi] = [c_v, bw_v, fl_v, fx_v, lo_v, hi_v, pk_v]

    # Active mask captures primary instruments AND quieter solo sections (-42 dB outro drones) while excluding silence
    audible = rms_grid_db > -62.0
    p95_db = float(np.percentile(rms_grid_db[audible], 95)) if np.any(audible) else -80.0
    act_thr = max(-52.0, p95_db - 22.0)
    act_grid = rms_grid_db > act_thr

    # Bar-level smoothing (~1.25s sigma inside contiguous active runs) for cluster centroids;
    # light 0.25s smoothing (`feats_viterbi`) for exact Viterbi section boundary placement!
    feats_sm = feats_raw.copy()
    feats_vit = feats_raw.copy()
    if np.any(act_grid):
        pad_a = np.concatenate([[False], act_grid, [False]])
        starts = np.where(pad_a[1:] & ~pad_a[:-1])[0]
        ends = np.where(~pad_a[1:] & pad_a[:-1])[0]
        for a_i, b_i in zip(starts, ends):
            if b_i - a_i >= 4:
                for col in range(feats_raw.shape[1]):
                    feats_sm[a_i:b_i, col] = gaussian_filter1d(feats_raw[a_i:b_i, col], sigma=5.0)
                    feats_vit[a_i:b_i, col] = gaussian_filter1d(feats_raw[a_i:b_i, col], sigma=1.2)

    return {
        "t_grid": t_grid,
        "hop_s": hop_s,
        "rms_grid_db": rms_grid_db,
        "act_grid": act_grid,
        "feats": feats_sm,
        "feats_raw": feats_vit,
        "raw_stats": raw_stats,
    }


def _viterbi_smooth_regimes(
    X_seq: np.ndarray, centers: np.ndarray, switch_penalty: float = 28.0
) -> np.ndarray:
    """
    Exact optimal Viterbi dynamic programming label assignment over `centers` (`[K, D]`).
    Eliminates rapid flip-flopping on minor within-instrument filter/phrasing changes while
    snapping cleanly to exact musical section boundaries when a genuinely new instrument enters!
    """
    T, _ = X_seq.shape
    K = centers.shape[0]
    if T == 0 or K <= 1:
        return np.zeros(T, dtype=np.int32)
    # Squared Euclidean emission cost [T, K]
    diff = X_seq[:, None, :] - centers[None, :, :]
    cost = np.sum(diff * diff, axis=2)
    dp = np.zeros((T, K), dtype=np.float64)
    ptr = np.zeros((T, K), dtype=np.int32)
    dp[0] = cost[0]
    for t in range(1, T):
        for k in range(K):
            trans = dp[t - 1] + switch_penalty
            trans[k] = dp[t - 1, k]
            best_prev = int(np.argmin(trans))
            dp[t, k] = trans[best_prev] + cost[t, k]
            ptr[t, k] = best_prev
    path = np.zeros(T, dtype=np.int32)
    path[T - 1] = int(np.argmin(dp[T - 1]))
    for t in range(T - 2, -1, -1):
        path[t] = ptr[t + 1, path[t + 1]]
    return path


def _morphological_clean_labels(
    labels_full: np.ndarray, act_grid: np.ndarray, min_run_steps: int = 6
) -> np.ndarray:
    """Absorb brief < min_run_steps glitches inside active runs into their surrounding regime."""
    out = labels_full.copy()
    act_idx = np.where(act_grid)[0]
    if len(act_idx) < min_run_steps * 2:
        return out
    seq = out[act_idx].copy()
    for _ in range(3):
        changed = False
        i = 0
        n_s = len(seq)
        while i < n_s:
            j = i + 1
            while j < n_s and seq[j] == seq[i]:
                j += 1
            run_len = j - i
            if run_len < min_run_steps:
                left_lbl = seq[i - 1] if i > 0 else -1
                right_lbl = seq[j] if j < n_s else -1
                if left_lbl >= 0 and right_lbl >= 0:
                    fill = left_lbl if left_lbl == right_lbl else (left_lbl if (i >= n_s - j) else right_lbl)
                    seq[i:j] = fill
                    changed = True
                elif left_lbl >= 0:
                    seq[i:j] = left_lbl
                    changed = True
                elif right_lbl >= 0:
                    seq[i:j] = right_lbl
                    changed = True
            i = j
        if not changed:
            break
    out[act_idx] = seq
    return out


def detect_multitimbre_regimes(
    st: np.ndarray, sr: int = SR, max_k: int = 3, min_sil: float = 0.34
) -> Dict[str, Any]:
    """
    Universal song-agnostic Multi-Instrument Timbre-Regime Detector & Purity Auditor.
    Evaluates k=2..max_k on pure-timbre features (MFCC shape, centroid, bandwidth, flatness,
    band balance, onset sharpness, stereo width) with strict pairwise physical instrument
    separation gates so one expressive instrument (e.g. soft->loud Rhodes) NEVER fragments!
    """
    tl = _extract_timbre_regime_timeline(st, sr=sr)
    act = tl["act_grid"]
    n_act = int(np.sum(act))
    hop_s = float(tl["hop_s"])
    if n_act < 24:  # < 6.0 s active audio
        return {
            "pure": True,
            "best_k": 1,
            "silhouette": 0.0,
            "active_dur_s": round(n_act * hop_s, 2),
            "timeline": tl,
            "labels_full": np.zeros(len(act), dtype=np.int32),
            "cluster_stats": [],
            "reason": "short_active_duration",
        }

    X_act = tl["feats"][act]
    # Weight compact 8D timbre axes: prioritize envelope/density/bandwidth/flatness over minor filter brightness drift
    # [mfcc1, mfcc2, log_cent, log_bw, log_flat, hi_share, flux, pocket_db]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_act)
    col_weights = np.array([0.85, 0.75, 1.25, 1.50, 1.55, 0.85, 1.55, 1.45])
    Xsw = Xs * col_weights[None, :]
    Xraw_sw = scaler.transform(tl["feats_raw"]) * col_weights[None, :]
    raw_act = tl["raw_stats"][act]
    rms_act = tl["rms_grid_db"][act]

    # Guard against over-fragmenting short quiet solo tails/outros (< 22s and < -35 dB)
    act_rms_overall = float(10.0 * np.log10(np.mean(10.0 ** (rms_act / 10.0)) + 1e-16))
    if (n_act * hop_s) < 24.0 and act_rms_overall < -35.0:
        return {
            "pure": True,
            "best_k": 1,
            "silhouette": 0.0,
            "active_dur_s": round(n_act * hop_s, 2),
            "timeline": tl,
            "labels_full": np.zeros(len(act), dtype=np.int32),
            "cluster_stats": [],
            "reason": "quiet_solo_tail_intact",
        }

    best_cand: Optional[Dict[str, Any]] = None
    best_any_sil = 0.0

    for k in range(2, max_k + 1):
        if n_act < k * 14:
            continue
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        km.fit(Xsw)
        # Viterbi DP on lightly-smoothed frames (`Xraw_sw`) eliminates mid-phrase flip-flopping
        # while placing regime switches accurately on true musical section boundaries!
        act_idx_r = np.where(act)[0]
        vit_path = _viterbi_smooth_regimes(Xraw_sw[act_idx_r], km.cluster_centers_, switch_penalty=68.0)
        labels_full = np.full(len(act), -1, dtype=np.int32)
        labels_full[act_idx_r] = vit_path
        labels_clean = _morphological_clean_labels(labels_full, act, min_run_steps=16)
        lab_c = labels_clean[act]
        uniq = sorted(set(int(v) for v in lab_c))
        if len(uniq) < 2:
            continue
        # Remap to contiguous 0..k_eff-1
        remap = {u: idx for idx, u in enumerate(uniq)}
        lab_c = np.array([remap[int(v)] for v in lab_c], dtype=np.int32)
        labels_clean[act] = lab_c
        k_eff = len(uniq)

        sil = float(silhouette_score(Xsw, lab_c))
        best_any_sil = max(best_any_sil, sil)
        if sil < min_sil:
            continue

        # Collect per-cluster stats & check minimum active duration/RMS
        c_stats: List[Dict[str, Any]] = []
        valid_clusters = True
        for cid in range(k_eff):
            cm = lab_c == cid
            cnt = int(np.sum(cm))
            dur_c = cnt * hop_s
            rms_c = float(10.0 * np.log10(np.mean(10.0 ** (rms_act[cm] / 10.0)) + 1e-16))
            if cnt < 12 or rms_c < -47.0:  # >= 3.0 s active instrument & above bleed floor
                valid_clusters = False
                break
            c_stats.append({
                "cid": cid,
                "dur_s": round(dur_c, 2),
                "rms_db": round(rms_c, 2),
                "cent_hz": round(float(np.median(raw_act[cm, 0])), 1),
                "bw_hz": round(float(np.median(raw_act[cm, 1])), 1),
                "flat": round(float(np.median(raw_act[cm, 2])), 5),
                "flux": round(float(np.median(raw_act[cm, 3])), 4),
                "lo": round(float(np.median(raw_act[cm, 4])), 3),
                "hi": round(float(np.median(raw_act[cm, 5])), 3),
                "pocket_db": round(float(np.median(raw_act[cm, 6])), 2),
                "mfcc_std": np.median(Xs[cm, 0:2], axis=0),
            })
        if not valid_clusters:
            continue

        # Pairwise Genuine Physical Instrument Separation Test (EVERY pair must be truly different!)
        all_pairs_distinct = True
        pair_details: List[str] = []
        for i in range(k_eff):
            for j in range(i + 1, k_eff):
                a, b = c_stats[i], c_stats[j]
                cent_r = max(a["cent_hz"], b["cent_hz"]) / max(min(a["cent_hz"], b["cent_hz"]), 25.0)
                bw_r = max(a["bw_hz"], b["bw_hz"]) / max(min(a["bw_hz"], b["bw_hz"]), 25.0)
                flat_r = max(a["flat"], b["flat"]) / max(min(a["flat"], b["flat"]), 1e-5)
                flux_r = max(a["flux"], b["flux"]) / max(min(a["flux"], b["flux"]), 0.01)
                mfcc_d = float(np.linalg.norm(a["mfcc_std"] - b["mfcc_std"]))
                hi_d = abs(a["hi"] - b["hi"])
                lo_d = abs(a["lo"] - b["lo"])
                pk_d = abs(a["pocket_db"] - b["pocket_db"])

                # Decay-tail / quiet-gap guard: NEVER split a stem into its loud body and its own -12 dB quieter
                # reverb/bleed tail when centroid matches the same instrument!
                rms_gap_db = abs(a["rms_db"] - b["rms_db"])
                if rms_gap_db >= 12.0 and cent_r < 1.38:
                    all_pairs_distinct = False
                    break
                # Identical spectral-timbre guard: same centroid + same bandwidth + same flatness = ONE instrument!
                if cent_r < 1.30 and bw_r < 1.30 and flat_r < 2.2:
                    all_pairs_distinct = False
                    break

                axes = [
                    cent_r >= 1.38,
                    bw_r >= 1.38,
                    flat_r >= 2.20,
                    flux_r >= 1.45,
                    mfcc_d >= 1.65,
                    hi_d >= 0.14,
                    lo_d >= 0.14,
                    pk_d >= 4.5,
                ]
                n_strong = int(sum(axes))
                has_extreme = (flat_r >= 3.8) or (cent_r >= 1.95) or (bw_r >= 1.85) or (flux_r >= 2.2) or (mfcc_d >= 2.4)
                if not (n_strong >= 2 or has_extreme):
                    all_pairs_distinct = False
                    break
                pair_details.append(
                    f"({i}v{j}:cent={cent_r:.2f}x,bw={bw_r:.2f}x,flat={flat_r:.1f}x,pk={pk_d:.1f}dB)"
                )
            if not all_pairs_distinct:
                break

        if not all_pairs_distinct:
            continue

        cand = {
            "pure": False,
            "best_k": k_eff,
            "silhouette": round(sil, 3),
            "active_dur_s": round(n_act * hop_s, 2),
            "timeline": tl,
            "labels_full": labels_clean,
            "cluster_stats": [
                {kk: vv for kk, vv in cs.items() if kk != "mfcc_std"} for cs in c_stats
            ],
            "pair_details": pair_details,
            "reason": f"multitimbre_detected(k={k_eff},sil={sil:.3f})",
        }
        # Prefer higher valid k when silhouette stays strong (>= 0.34 and within 0.12 of best)
        if best_cand is None or (
            k_eff > best_cand["best_k"] and sil >= max(min_sil, best_cand["silhouette"] - 0.12)
        ) or (k_eff == best_cand["best_k"] and sil > best_cand["silhouette"]):
            best_cand = cand

    if best_cand is not None:
        return best_cand

    return {
        "pure": True,
        "best_k": 1,
        "silhouette": round(best_any_sil, 3),
        "active_dur_s": round(n_act * hop_s, 2),
        "timeline": tl,
        "labels_full": np.zeros(len(act), dtype=np.int32),
        "cluster_stats": [],
        "reason": "single_instrument_pure",
    }


def split_stem_by_regimes_conserving(
    st: np.ndarray,
    regime_info: Dict[str, Any],
    parent_name: str,
    sr: int = SR,
    fade_s: float = 0.06,
) -> List[Dict[str, Any]]:
    """
    100%-energy-conserving temporal/timbral regime splitter (`sum(children) == parent` bit-exact!).
    Assigns silent/reverb-tail gaps to their nearest active regime, snaps cut boundaries to the
    lowest-energy valley within +-0.25 s, and applies normalized raised-cosine crossfades.
    """
    st2 = ensure_stereo(st)
    n_samp = len(st2)
    m = to_mono(st2)
    tl = regime_info["timeline"]
    act = tl["act_grid"]
    hop_s = float(tl["hop_s"])
    labels_g = regime_info["labels_full"].copy()
    k_eff = int(regime_info["best_k"])

    # Fill inactive gaps with nearest active cluster label (keeps reverb/delay tails attached to their own instrument!)
    act_idx = np.where(act)[0]
    for gi in range(len(labels_g)):
        if not act[gi]:
            pos = int(np.searchsorted(act_idx, gi))
            if pos == 0:
                labels_g[gi] = labels_g[act_idx[0]]
            elif pos >= len(act_idx):
                labels_g[gi] = labels_g[act_idx[-1]]
            else:
                # Prefer preceding instrument for up to 1.5s (its natural release/reverb tail!)
                d_prev = gi - act_idx[pos - 1]
                d_next = act_idx[pos] - gi
                labels_g[gi] = labels_g[act_idx[pos - 1]] if (d_prev <= 6 or d_prev <= d_next) else labels_g[act_idx[pos]]

    # Build contiguous segments and snap each boundary to lowest 25ms RMS valley within +-0.25s
    segs: List[Tuple[int, int, int]] = []  # (s0, s1, cid)
    i = 0
    n_g = len(labels_g)
    while i < n_g:
        j = i + 1
        while j < n_g and labels_g[j] == labels_g[i]:
            j += 1
        s0 = 0 if i == 0 else int(round(i * hop_s * sr))
        s1 = n_samp if j >= n_g else int(round(j * hop_s * sr))
        segs.append((s0, s1, int(labels_g[i])))
        i = j

    # Snap internal boundaries to minimum energy valley within +-0.22 s
    win_v = max(128, int(round(0.025 * sr)))
    step_v = max(64, win_v // 2)
    snapped: List[Tuple[int, int, int]] = [segs[0]]
    for idx_s in range(1, len(segs)):
        prev_s0, prev_s1, prev_c = snapped[-1]
        cur_s0, cur_s1, cur_c = segs[idx_s]
        b_ctr = cur_s0
        lo_b = max(prev_s0 + int(0.25 * sr), b_ctr - int(0.22 * sr))
        hi_b = min(cur_s1 - int(0.25 * sr), b_ctr + int(0.22 * sr))
        best_b = b_ctr
        if hi_b > lo_b + win_v:
            best_e = float("inf")
            for cand_b in range(lo_b, hi_b - win_v, step_v):
                e_loc = float(np.mean(m[cand_b : cand_b + win_v].astype(np.float64) ** 2))
                if e_loc < best_e:
                    best_e = e_loc
                    best_b = cand_b + win_v // 2
        snapped[-1] = (prev_s0, best_b, prev_c)
        snapped.append((best_b, cur_s1, cur_c))

    # Synthesize smooth raised-cosine masks normalized so sum_c M_c == 1.0 everywhere
    masks = np.zeros((k_eff, n_samp), dtype=np.float32)
    for s0, s1, cid in snapped:
        masks[cid, s0:s1] = 1.0

    # Smooth boundary transitions with raised-cosine kernel of width `fade_s`
    fn = max(32, int(round(fade_s * sr)))
    if fn % 2 == 0:
        fn += 1
    hann_k = np.hanning(fn).astype(np.float64)
    hann_k /= np.sum(hann_k)
    from scipy.signal import fftconvolve as _fftconv_s2

    for cid in range(k_eff):
        masks[cid] = np.clip(_fftconv_s2(masks[cid].astype(np.float64), hann_k, mode="same"), 0.0, 1.0).astype(np.float32)
    mask_sum = np.sum(masks, axis=0, keepdims=True) + 1e-12
    masks /= mask_sum

    # Emit children ordered by total energy descending (primary instrument first!)
    children: List[Dict[str, Any]] = []
    for cid in range(k_eff):
        child_st = (st2 * masks[cid][:, None]).astype(np.float32)
        prof = profile_stem_acoustics(child_st, sr)
        # Enrich profile with median bandwidth for better acoustic naming
        cm_act = (regime_info["labels_full"] == cid) & act
        if np.any(cm_act):
            prof["bandwidth_hz"] = round(float(np.median(tl["raw_stats"][cm_act, 1])), 1)
        if parent_name == "piano":
            is_rh = prof["centroid_hz"] < 850.0 and prof["hi_pct"] < 0.08
            slug = "piano_rhodes_ep" if is_rh else ("piano_synth_keys" if prof["flatness"] > 0.008 else "piano_acoustic_keys")
            role = "Warm Rhodes / Electric Piano Keys" if is_rh else ("Bright Synth Keys / Pad" if prof["flatness"] > 0.008 else "Acoustic Piano / Keys")
            mode = "poly"
        elif parent_name == "guitar":
            is_cr = prof["centroid_hz"] > 1350.0 and prof["flatness"] > 0.012
            slug = "guitar_lead_crunch" if is_cr else "guitar_clean_rhythm"
            role = "Lead / Crunch / Bright Electric Guitar" if is_cr else "Clean / Warm Rhythm & Arpeggio Guitar"
            mode = "mono" if prof["polyphony_est"] <= 1.35 else "poly"
        else:
            slug, role, mode = classify_other_substem(prof, hint="")
        win_list = [
            [round(s0 / float(sr), 2), round(s1 / float(sr), 2)]
            for s0, s1, c in snapped
            if c == cid and (s1 - s0) >= int(0.5 * sr)
        ]
        children.append({
            "slug": slug,
            "role": role,
            "mode": mode,
            "audio": child_st,
            "profile": prof,
            "parent": parent_name,
            "dry_needed": True,
            "split_method": f"dynamic_multitimbre_k{k_eff}(sil={regime_info['silhouette']})",
            "active_windows_s": win_list,
            "_energy": float(np.sum(child_st.astype(np.float64) ** 2)),
        })

    children.sort(key=lambda x: x["_energy"], reverse=True)
    for c in children:
        c.pop("_energy", None)
    return children


def _auto_split_other_simultaneous(other_st: np.ndarray, sr: int = SR, allow_pyin: bool = True) -> List[Dict[str, Any]]:
    """Simultaneous co-playing instrument split (HPSS percussive/mallet + optional pyin mono lead vs poly pad)."""
    st = ensure_stereo(other_st)
    prof_all = profile_stem_acoustics(st, sr)
    if prof_all["active_rms_db"] < -52.0 or prof_all["active_frac"] < 0.01:
        return []

    n_fft, hop = 4096, 512
    m = to_mono(st)
    Z = librosa.stft(m, n_fft=n_fft, hop_length=hop)
    V = np.abs(Z).astype(np.float32) + 1e-8

    results: List[Dict[str, Any]] = []

    # Step A: Check whether a distinct percussive/mallet/bell pluck layer coexists with harmonic bed
    H_mag, P_mag = _fast_hpss(V, margin=(2.2, 2.2))
    perc_frac = float(np.sum(P_mag ** 2) / (np.sum(H_mag ** 2) + np.sum(P_mag ** 2) + 1e-12))
    remaining_st = st

    if 0.16 <= perc_frac <= 0.76:
        w_p = (P_mag ** 2) / (H_mag ** 2 + P_mag ** 2 + 1e-12)
        cand_perc = apply_stereo_wiener_mask(st, w_p, n_fft=n_fft, hop=hop)
        cand_harm = st - cand_perc  # Exact conservation!
        p_prof = profile_stem_acoustics(cand_perc, sr)
        h_prof = profile_stem_acoustics(cand_harm, sr)
        if (
            p_prof["active_rms_db"] > -38.0
            and h_prof["active_rms_db"] > -38.0
            and p_prof["onset_per_sec"] >= 0.35
            and abs(p_prof["centroid_hz"] - h_prof["centroid_hz"]) >= 180.0
        ):
            slug, role, mode = classify_other_substem(p_prof, hint="perc")
            print(
                f"  [other -> auto HPSS split] {slug}: act={p_prof['active_rms_db']} dB, "
                f"cent={p_prof['centroid_hz']} Hz, share={perc_frac*100:.1f}%",
                flush=True,
            )
            results.append({
                "slug": slug, "role": role, "mode": mode, "audio": cand_perc,
                "profile": p_prof, "parent": "other", "dry_needed": True, "split_method": "auto_hpss",
            })
            remaining_st = cand_harm

    # Step B: Check whether a monophonic melodic lead coexists with a polyphonic pad/brass bed
    rem_prof = profile_stem_acoustics(remaining_st, sr)
    did_lead_split = False
    if allow_pyin and rem_prof["active_rms_db"] > -38.0 and rem_prof["polyphony_est"] >= 1.85 and rem_prof["onset_per_sec"] < 2.8:
        m_rem = to_mono(remaining_st)
        # Run pyin at 22050 Hz (hop 512 = same 23.2ms grid, 3x faster!)
        hop_py = 1024
        Z_r = librosa.stft(m_rem, n_fft=n_fft, hop_length=hop_py)
        V_r = np.abs(Z_r).astype(np.float32) + 1e-8
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        # Prefer CUDA torchfcpe (~0.8s, higher neural accuracy) over slow single-threaded CPU librosa.pyin (~120s)
        f0 = None
        vprob = None
        try:
            import torch
            import torchfcpe
            if torch.cuda.is_available():
                m16 = librosa.resample(m_rem.astype(np.float32), orig_sr=sr, target_sr=16000)
                fcpe = torchfcpe.spawn_bundled_infer_model(device="cuda")
                n_frames_tgt = int(V_r.shape[1])
                chunk_samps = 16000 * 60
                f0_chunks = []
                with torch.no_grad():
                    for c0 in range(0, len(m16), chunk_samps):
                        seg = m16[c0 : min(len(m16), c0 + chunk_samps)]
                        if len(seg) < 1600:
                            seg = np.pad(seg, (0, 1600 - len(seg)))
                        tgt_len = max(1, int(round(len(seg) / 16000.0 * sr / hop_py)))
                        wt = torch.from_numpy(seg)[None, :, None].to("cuda")
                        f_out = fcpe.infer(
                            wt, sr=16000, decoder_mode="local_argmax", threshold=0.006,
                            f0_min=110.0, f0_max=1600.0, interp_uv=False, output_interp_target_length=tgt_len,
                        )
                        f0_chunks.append(f_out.squeeze().detach().cpu().numpy().astype(np.float64))
                del fcpe
                torch.cuda.empty_cache()
                f0_raw = np.concatenate(f0_chunks) if f0_chunks else np.zeros(n_frames_tgt, dtype=np.float64)
                if len(f0_raw) < n_frames_tgt:
                    f0_raw = np.pad(f0_raw, (0, n_frames_tgt - len(f0_raw)))
                f0_raw = f0_raw[:n_frames_tgt]
                f0 = np.where((f0_raw >= 110.0) & (f0_raw <= 1600.0), f0_raw, np.nan)
                vprob = np.where(~np.isnan(f0), 0.85, 0.0)
        except Exception:
            f0 = None
        if f0 is None:
            f0, _, vprob = librosa.pyin(
                m_rem[::2], fmin=110.0, fmax=1600.0, sr=sr // 2, frame_length=1024, hop_length=hop_py // 2, fill_na=np.nan
            )
        T = min(V_r.shape[1], len(f0))
        comb_mask = np.zeros((V_r.shape[0], T), dtype=np.float32)
        for t in range(T):
            if np.isnan(f0[t]) or vprob[t] < 0.35:
                continue
            f_base = float(f0[t])
            w_conf = float(np.clip((vprob[t] - 0.30) / 0.55, 0.0, 1.0))
            for k in range(1, 8):
                fk = f_base * k
                if fk >= sr * 0.45:
                    break
                bw = max(24.0, fk * 0.035)
                idx = np.where(np.abs(freqs - fk) <= bw)[0]
                if len(idx) > 0:
                    comb_mask[idx, t] = np.maximum(comb_mask[idx, t], w_conf * (0.92 ** (k - 1)))

        comb_mask = gaussian_filter1d(comb_mask, sigma=1.2, axis=1)
        lead_e_share = float(np.sum((V_r[:, :T] * comb_mask) ** 2) / (np.sum(V_r[:, :T] ** 2) + 1e-12))

        if 0.18 <= lead_e_share <= 0.72:
            cand_lead = apply_stereo_wiener_mask(remaining_st, comb_mask, n_fft=n_fft, hop=hop_py)
            cand_pad = remaining_st - cand_lead  # Exact conservation!
            l_prof = profile_stem_acoustics(cand_lead, sr)
            d_prof = profile_stem_acoustics(cand_pad, sr)
            if (
                l_prof["active_rms_db"] > -38.0
                and d_prof["active_rms_db"] > -38.0
                and l_prof["active_frac"] >= 0.04
                and d_prof["active_frac"] >= 0.06
                and (d_prof["polyphony_est"] - l_prof["polyphony_est"] >= 0.35 or abs(l_prof["centroid_hz"] - d_prof["centroid_hz"]) >= 220.0)
            ):
                slug_l, role_l, mode_l = classify_other_substem(l_prof, hint="lead")
                slug_p, role_p, mode_p = classify_other_substem(d_prof, hint="pad")
                print(
                    f"  [other -> auto Lead/Pad split] {slug_l} (act={l_prof['active_rms_db']} dB, share={lead_e_share*100:.1f}%) "
                    f"+ {slug_p} (act={d_prof['active_rms_db']} dB)",
                    flush=True,
                )
                results.append({
                    "slug": slug_l, "role": role_l, "mode": mode_l, "audio": cand_lead,
                    "profile": l_prof, "parent": "other", "dry_needed": True, "split_method": "auto_pyin_lead",
                })
                results.append({
                    "slug": slug_p, "role": role_p, "mode": mode_p, "audio": cand_pad,
                    "profile": d_prof, "parent": "other", "dry_needed": True, "split_method": "auto_pyin_pad",
                })
                did_lead_split = True

    if not did_lead_split:
        hint = "pad" if results else ""
        slug, role, mode = classify_other_substem(rem_prof, hint=hint)
        results.append({
            "slug": slug, "role": role, "mode": mode, "audio": remaining_st,
            "profile": rem_prof, "parent": "other", "dry_needed": True,
            "split_method": "auto_hpss_complement" if results else "intact",
        })
    return results


def auto_split_other_zero_config(other_st: np.ndarray, sr: int = SR) -> List[Dict[str, Any]]:
    """
    Universal Zero-Config 100%-energy-conserving dynamic multi-instrument splitter for `other.wav`:
      1. Detects distinct sequential/timbral instrument regimes (k=1..3 via pure-timbre KMeans+Silhouette+physical gate).
      2. On each resulting regime (or intact stem), checks for simultaneous co-playing instruments (HPSS / pyin).
    """
    st = ensure_stereo(other_st)
    prof_all = profile_stem_acoustics(st, sr)
    if prof_all["active_rms_db"] < -52.0 or prof_all["active_frac"] < 0.01:
        print(f"  [other] PRUNED (silent/bleed: active={prof_all['active_rms_db']} dB, frac={prof_all['active_frac']})", flush=True)
        return []

    reg = detect_multitimbre_regimes(st, sr=sr, max_k=3)
    if not reg["pure"] and int(reg["best_k"]) >= 2:
        children = split_stem_by_regimes_conserving(st, reg, parent_name="other", sr=sr)
        print(
            f"  [other -> DYNAMIC MULTI-TIMBRE SPLIT k={reg['best_k']} (sil={reg['silhouette']})] "
            + " | ".join(
                f"{c['slug']}(act={c['profile']['active_rms_db']}dB,cent={c['profile']['centroid_hz']}Hz,"
                f"bw={c['profile'].get('bandwidth_hz', 0)}Hz,on={c['profile']['onset_per_sec']}/s,wins={c.get('active_windows_s')})"
                for c in children
            ),
            flush=True,
        )
        # Allow fast simultaneous HPSS check (skip slow pyin!) on any loud child if total children <= 4
        final_out: List[Dict[str, Any]] = []
        for idx_c, ch in enumerate(children):
            rem_after = len(children) - idx_c - 1
            if (len(final_out) + rem_after) < 3 and ch["profile"]["active_rms_db"] > -36.0:
                sub = _auto_split_other_simultaneous(ch["audio"], sr=sr, allow_pyin=False)
                if len(sub) > 1 and (len(final_out) + len(sub) + rem_after <= 4):
                    final_out.extend(sub)
                    continue
            final_out.append(ch)
        return final_out

    out_sim = _auto_split_other_simultaneous(st, sr=sr)
    if len(out_sim) == 1:
        r0 = out_sim[0]
        print(f"  [other -> intact (pure sil={reg['silhouette']})] {r0['slug']}: act={r0['profile']['active_rms_db']} dB, cent={r0['profile']['centroid_hz']} Hz, mode={r0['mode']}", flush=True)
    return out_sim


def auto_split_guitar_zero_config(gtr_st: np.ndarray, sr: int = SR) -> List[Dict[str, Any]]:
    """Zero-config 100%-energy-conserving adaptive split of `guitar.wav` (keeps 1 stem unless 2 clear timbres coexist)."""
    st = ensure_stereo(gtr_st)
    prof_all = profile_stem_acoustics(st, sr)
    if prof_all["active_rms_db"] < -52.0 or prof_all["active_frac"] < 0.01:
        print(f"  [guitar] PRUNED (silent/bleed: active={prof_all['active_rms_db']} dB, frac={prof_all['active_frac']})", flush=True)
        return []

    n_fft, hop = 4096, 512
    m = to_mono(st)
    Z = librosa.stft(m, n_fft=n_fft, hop_length=hop)
    V = np.abs(Z).astype(np.float32) + 1e-7
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    frm_pow = np.sum(V ** 2, axis=0) + 1e-12
    frm_db = 10.0 * np.log10(frm_pow / V.shape[0])
    lo_frac = np.sum(V[freqs < 400.0] ** 2, axis=0) / frm_pow
    grit_frac = np.sum(V[(freqs >= 1400.0) & (freqs < 5000.0)] ** 2, axis=0) / frm_pow
    cent_f = librosa.feature.spectral_centroid(S=V, sr=sr)[0]
    flat_f = librosa.feature.spectral_flatness(S=V)[0]

    # Smooth over ~1.2s (~100 frames) to evaluate sustained regime differences
    db_sm = gaussian_filter1d(frm_db, sigma=36.0)
    lo_sm = gaussian_filter1d(lo_frac, sigma=36.0)
    grit_sm = gaussian_filter1d(grit_frac, sigma=36.0)
    cent_sm = gaussian_filter1d(cent_f, sigma=36.0)
    flat_sm = gaussian_filter1d(flat_f, sigma=36.0)

    p95 = float(np.percentile(db_sm, 95))
    act_idx = np.where(db_sm > max(-68.0, p95 - 22.0))[0]

    if len(act_idx) >= 240:  # At least ~2.8s of active guitar
        # Subsample every 6 frames (~70ms) for fast clustering
        sub_idx = act_idx[::6]
        X = np.column_stack([
            np.log1p(cent_sm[sub_idx]),
            lo_sm[sub_idx],
            grit_sm[sub_idx],
            np.log1p(flat_sm[sub_idx] * 100.0),
        ])
        Xs = StandardScaler().fit_transform(X)
        km = KMeans(n_clusters=2, n_init=15, random_state=42)
        lab = km.fit_predict(Xs)
        sil = float(silhouette_score(Xs, lab)) if len(set(lab)) == 2 else 0.0

        c0_cent = float(np.median(cent_sm[sub_idx[lab == 0]]))
        c1_cent = float(np.median(cent_sm[sub_idx[lab == 1]]))
        c0_grit = float(np.median(grit_sm[sub_idx[lab == 0]]))
        c1_grit = float(np.median(grit_sm[sub_idx[lab == 1]]))
        share0 = float(np.mean(lab == 0))
        share1 = 1.0 - share0
        cent_ratio = max(c0_cent, c1_cent) / (min(c0_cent, c1_cent) + 1e-6)
        grit_diff = abs(c0_grit - c1_grit)

        if sil >= 0.42 and min(share0, share1) >= 0.16 and (cent_ratio >= 1.55 or grit_diff >= 0.14):
            # Regime with higher grit/centroid = Lead/Crunch; lower = Clean/Rhythm
            hi_id = 0 if (c0_cent + 1800.0 * c0_grit) > (c1_cent + 1800.0 * c1_grit) else 1
            hi_frames = sub_idx[lab == hi_id]
            lo_frames = sub_idx[lab != hi_id]

            # Semi-supervised KL-NMF dictionaries learned from each pure regime (fast & exact-conserving!)
            n_comp = 10
            W_hi = NMF(n_components=n_comp, beta_loss="kullback-leibler", solver="mu", max_iter=80, random_state=42).fit_transform(
                V[:, hi_frames]
            )
            W_lo = NMF(n_components=n_comp, beta_loss="kullback-leibler", solver="mu", max_iter=80, random_state=42).fit_transform(
                V[:, lo_frames]
            )
            W_both = np.hstack([W_hi, W_lo]).astype(np.float32) + 1e-7
            # Project full V onto fixed [W_hi | W_lo] via 40 multiplicative KL updates
            H_both = np.ones((2 * n_comp, V.shape[1]), dtype=np.float32) * 0.1
            W_sum = np.sum(W_both, axis=0, keepdims=True).T + 1e-7
            for _ in range(40):
                WH = W_both @ H_both + 1e-7
                H_both *= (W_both.T @ (V / WH)) / W_sum

            V_hi = W_hi @ H_both[:n_comp, :]
            V_lo = W_lo @ H_both[n_comp:, :]
            mask_hi = (V_hi ** 2) / (V_hi ** 2 + V_lo ** 2 + 1e-12)
            cand_hi = apply_stereo_wiener_mask(st, mask_hi, n_fft=n_fft, hop=hop)
            cand_lo = st - cand_hi  # Exact conservation!

            p_hi = profile_stem_acoustics(cand_hi, sr)
            p_lo = profile_stem_acoustics(cand_lo, sr)
            if p_hi["active_rms_db"] > -38.0 and p_lo["active_rms_db"] > -38.0:
                hi_mode = "mono" if p_hi["polyphony_est"] <= 1.35 else "poly"
                print(
                    f"  [guitar -> auto KL-NMF 2-regime split (sil={sil:.2f})] "
                    f"guitar_lead_crunch (act={p_hi['active_rms_db']} dB, cent={p_hi['centroid_hz']} Hz) + "
                    f"guitar_clean_rhythm (act={p_lo['active_rms_db']} dB, cent={p_lo['centroid_hz']} Hz)",
                    flush=True,
                )
                return [
                    {
                        "slug": "guitar_lead_crunch",
                        "role": "Lead / Crunch / Bright Electric Guitar",
                        "mode": hi_mode,
                        "audio": cand_hi,
                        "profile": p_hi,
                        "parent": "guitar",
                    },
                    {
                        "slug": "guitar_clean_rhythm",
                        "role": "Clean / Warm Rhythm & Arpeggio Guitar",
                        "mode": "poly",
                        "audio": cand_lo,
                        "profile": p_lo,
                        "parent": "guitar",
                    },
                ]

    # Single clean guitar stem
    is_crunch = prof_all["centroid_hz"] > 1350.0 and prof_all["flatness"] > 0.012
    slug = "guitar_electric_crunch" if is_crunch else "guitar_clean_electric"
    role = "Electric / Crunch Guitar" if is_crunch else "Clean Electric / Acoustic Guitar"
    mode = "mono" if prof_all["polyphony_est"] <= 1.35 else "poly"
    print(f"  [guitar -> intact] {slug}: act={prof_all['active_rms_db']} dB, cent={prof_all['centroid_hz']} Hz, mode={mode}", flush=True)
    return [{"slug": slug, "role": role, "mode": mode, "audio": st, "profile": prof_all, "parent": "guitar"}]


def purify_drum_buckets_zero_config(
    filtered_drums: List[Tuple[str, np.ndarray]], sr: int = SR
) -> List[Tuple[str, np.ndarray]]:
    """
    Zero-config 100%-energy-conserving deep split for drum buckets!
    MDX23C-DrumSep only has 6 rock-kit slots, so pitched hand percussion (congas/bongos)
    and high rack toms frequently contaminate `snare.wav`.
    Detects bimodal pure-tonal membrane hits inside `snare` (hi>2kHz < 1.2% vs snare >= 8x brighter)
    and smoothly crossfade-routes them into `toms` with exact `snare_clean + moved == snare_orig`.
    """
    sn_idx = next((i for i, (b, _) in enumerate(filtered_drums) if b == "snare"), None)
    if sn_idx is None:
        return filtered_drums

    _, sn_st = filtered_drums[sn_idx]
    m = to_mono(sn_st)
    n_samp = len(m)
    hop = max(1, int(0.008 * sr))
    n_fr = n_samp // hop
    if n_fr < 40:
        return filtered_drums

    env = np.sqrt(np.mean(m[: n_fr * hop].reshape(n_fr, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    env_db = 20.0 * np.log10(env)
    p99 = float(np.percentile(env_db, 99.2))
    thr = 10.0 ** (max(-38.0, p99 - 20.0) / 20.0)
    pks, _ = find_peaks(env, height=thr, distance=max(2, int(0.08 / 0.008)), prominence=thr * 0.35)
    if len(pks) < 20:
        return filtered_drums

    hi_shares, tonal_shares, hit_times = [], [], []
    for pi in pks:
        t = float(pi * hop / sr)
        a = max(0, int((t - 0.010) * sr))
        b = min(n_samp, int((t + 0.095) * sr))
        w = m[a:b]
        if len(w) < 256:
            continue
        S = np.abs(np.fft.rfft(w * np.hanning(len(w)), n=4096)) ** 2
        f = np.fft.rfftfreq(4096, 1.0 / sr)
        tot = float(np.sum(S)) + 1e-12
        hi2k = float(np.sum(S[f >= 2000.0]) / tot)
        b_ton = (f >= 100.0) & (f <= 750.0)
        ton12 = float(np.sum(np.sort(S[b_ton])[-12:]) / tot)
        hi_shares.append(hi2k)
        tonal_shares.append(ton12)
        hit_times.append(t)

    if len(hi_shares) < 20:
        return filtered_drums

    hi_arr = np.array(hi_shares, dtype=np.float64)
    ton_arr = np.array(tonal_shares, dtype=np.float64)
    t_arr = np.array(hit_times, dtype=np.float64)

    # Pure tonal drum-skin hits (congas/bongos/toms) vs snare/clap/rimshot hits
    is_tom = (hi_arr < 0.035) & (ton_arr > 0.50)
    is_snare = ~is_tom
    n_tom = int(np.sum(is_tom))
    n_snare = int(np.sum(is_snare))
    tom_share = n_tom / max(1, len(hi_arr))

    if n_tom < 12 or n_snare < 8 or tom_share < 0.15:
        return filtered_drums

    med_tom_hi = float(np.median(hi_arr[is_tom]))
    med_sn_hi = float(np.median(hi_arr[is_snare]))

    # Bimodal safety gate: never split soft acoustic snare ghost notes (e.g. venom_symphony)
    if med_tom_hi >= 0.012 or med_sn_hi < max(0.06, med_tom_hi * 8.0):
        return filtered_drums

    # Build smooth click-free time-domain routing mask for every non-snare tonal hit
    snare_times = np.sort(t_arr[is_snare])
    tom_times = np.sort(t_arr[is_tom])
    move_mask = np.zeros(n_samp, dtype=np.float32)

    fade_in = int(0.008 * sr)
    fade_out = int(0.016 * sr)
    for tt in tom_times:
        # Check distance to nearest real snare before & after so we NEVER chop a real snare transient!
        j = int(np.searchsorted(snare_times, tt))
        prev_sn = float(snare_times[j - 1]) if j > 0 else -10.0
        next_sn = float(snare_times[j]) if j < len(snare_times) else (n_samp / sr + 10.0)

        t0 = max(0.0, tt - 0.025, prev_sn + 0.090)
        # Walk forward until decay or 16ms before next real snare hit
        t1_max = min(n_samp / sr, tt + 0.360, next_sn - 0.016)
        if t1_max <= t0 + 0.030:
            continue

        # Trim tail cleanly once 10ms RMS drops -28 dB below local hit peak
        s0 = int(round(t0 * sr))
        s1_lim = int(round(t1_max * sr))
        seg_m = m[s0:s1_lim]
        pk_local = float(np.max(np.abs(seg_m)) + 1e-12)
        s1 = s1_lim
        step_n = int(0.010 * sr)
        pk_off = int(np.argmax(np.abs(seg_m)))
        for k in range(pk_off + int(0.045 * sr), len(seg_m) - step_n, step_n):
            r_loc = float(np.sqrt(np.mean(seg_m[k : k + step_n] ** 2)))
            if r_loc < pk_local * 0.035:
                s1 = s0 + k + step_n
                break

        seg_len = s1 - s0
        if seg_len < 64:
            continue
        w = np.ones(seg_len, dtype=np.float32)
        fi = min(fade_in, seg_len // 4)
        fo = min(fade_out, seg_len // 3)
        if fi > 1:
            w[:fi] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32)))
        if fo > 1:
            w[-fo:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32)))
        move_mask[s0:s1] = np.maximum(move_mask[s0:s1], w)

    moved_audio = (sn_st * move_mask[:, None]).astype(np.float32)
    sn_clean = (sn_st - moved_audio).astype(np.float32)

    out_drums = list(filtered_drums)
    out_drums[sn_idx] = ("snare", sn_clean)

    tm_idx = next((i for i, (b, _) in enumerate(out_drums) if b == "toms"), None)
    if tm_idx is not None:
        _, tm_st = out_drums[tm_idx]
        n_m = min(len(tm_st), len(moved_audio))
        merged = tm_st.copy()
        merged[:n_m] += moved_audio[:n_m]
        out_drums[tm_idx] = ("toms", merged)
    else:
        out_drums.insert(sn_idx + 1, ("toms", moved_audio))

    print(
        f"  [drum/deep-split purifier] Rescued {n_tom}/{len(hi_arr)} ({tom_share*100:.1f}%) tonal tom/conga hits "
        f"(med >2kHz={med_tom_hi*100:.2f}% vs snare {med_sn_hi*100:.1f}%) from snare -> toms (100% energy-conserving!)",
        flush=True,
    )
    return out_drums


def auto_classify_piano(piano_st: np.ndarray, sr: int = SR) -> List[Dict[str, Any]]:
    """Zero-config adaptive piano/keys splitter: keeps 1 clean stem if pure, splits if 2 distinct keyboard instruments share `piano.wav`."""
    st = ensure_stereo(piano_st)
    prof = profile_stem_acoustics(st, sr)
    if prof["active_rms_db"] < -52.0 or prof["active_frac"] < 0.01:
        print(f"  [piano] PRUNED (silent/bleed: active={prof['active_rms_db']} dB, frac={prof['active_frac']})", flush=True)
        return []
    reg = detect_multitimbre_regimes(st, sr=sr, max_k=2, min_sil=0.38)
    if not reg["pure"] and int(reg["best_k"]) >= 2:
        children = split_stem_by_regimes_conserving(st, reg, parent_name="piano", sr=sr)
        print(
            f"  [piano -> DYNAMIC MULTI-TIMBRE SPLIT k={reg['best_k']} (sil={reg['silhouette']})] "
            + " | ".join(f"{c['slug']}(act={c['profile']['active_rms_db']}dB,cent={c['profile']['centroid_hz']}Hz)" for c in children),
            flush=True,
        )
        return children
    is_rhodes = prof["centroid_hz"] < 850.0 and prof["hi_pct"] < 0.08
    slug = "piano_rhodes_ep" if is_rhodes else "piano_acoustic_keys"
    role = "Warm Rhodes / Electric Piano Keys" if is_rhodes else "Acoustic Piano / Keys"
    print(f"  [piano -> intact (pure sil={reg['silhouette']})] {slug}: act={prof['active_rms_db']} dB, cent={prof['centroid_hz']} Hz", flush=True)
    return [{"slug": slug, "role": role, "mode": "poly", "audio": st, "profile": prof, "parent": "piano", "split_method": "intact", "_cached_reg": {(2, 0.38): reg}}]


def audit_and_refine_instrument_purity(
    harmonic_items: List[Dict[str, Any]],
    stage1_report: Dict[str, Any],
    sr: int = SR,
    max_depth: int = 7,
    max_per_parent: int = 24,
    allow_refine: bool = True,
    cluster_backend: str = "legacy_clap",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Universal Arbitrary-N Closed-Loop 1-Instrument-Per-Track Peeling & Fail-Closed Dual-Axis Purity Gate.
    Delegates to `stage2_neural_splitter.recursive_peel_and_audit_arbitrary_n` (`legacy_clap` or `r71_h1_v8`).
    """
    from stage2_neural_splitter import recursive_peel_and_audit_arbitrary_n

    return recursive_peel_and_audit_arbitrary_n(
        harmonic_items=harmonic_items,
        stage1_report=stage1_report,
        profile_fn=profile_stem_acoustics,
        classify_other_fn=classify_other_substem,
        fast_hpss_fn=_fast_hpss,
        wiener_mask_fn=apply_stereo_wiener_mask,
        fallback_temporal_split_fn=split_stem_by_regimes_conserving,
        sr=sr,
        max_depth=max_depth,
        max_per_parent=max_per_parent,
        allow_refine=allow_refine,
        cluster_backend=cluster_backend,
    )


def apply_declarative_split_plan(
    parent_name: str, parent_st: np.ndarray, specs: List[Dict[str, Any]], sr: int = SR
) -> List[Dict[str, Any]]:
    """Tier-2 optional declarative split executor (time_window, band_split, hpss_split, clapsep, complement)."""
    st = ensure_stereo(parent_st)
    n_samp = len(st)
    remaining = st.copy()
    out: List[Dict[str, Any]] = []
    clapsep_engine = None

    for spec in specs:
        op = spec.get("op", "whole").lower()
        slug = spec["slug"]
        role = spec.get("role", slug)
        mode = spec.get("mode", "auto")

        if op == "whole":
            audio = remaining.copy()
            remaining[:] = 0.0
        elif op == "complement":
            audio = remaining.copy()
            remaining[:] = 0.0
        elif op == "time_window":
            mask = np.zeros(n_samp, dtype=np.float32)
            fade = int(float(spec.get("fade_s", 0.08)) * sr)
            for t0, t1 in spec.get("windows", []):
                s0 = max(0, int(round(t0 * sr)))
                s1 = min(n_samp, int(round(t1 * sr)))
                if s1 <= s0:
                    continue
                seg = np.ones(s1 - s0, dtype=np.float32)
                f = min(fade, len(seg) // 4)
                if f > 1:
                    seg[:f] = np.linspace(0.0, 1.0, f, dtype=np.float32)
                    seg[-f:] = np.linspace(1.0, 0.0, f, dtype=np.float32)
                mask[s0:s1] = np.maximum(mask[s0:s1], seg)
            audio = remaining * mask[:, None]
            remaining = remaining - audio
        elif op == "band_split":
            lo = spec.get("hpf_hz")
            hi = spec.get("lpf_hz")
            audio = remaining.copy()
            if lo:
                sos = butter(4, float(lo), btype="highpass", fs=sr, output="sos")
                audio = sosfiltfilt(sos, audio, axis=0).astype(np.float32)
            if hi:
                sos = butter(4, float(hi), btype="lowpass", fs=sr, output="sos")
                audio = sosfiltfilt(sos, audio, axis=0).astype(np.float32)
            remaining = remaining - audio
        elif op == "hpss_split":
            n_fft, hop = 4096, 512
            V = np.abs(librosa.stft(to_mono(remaining), n_fft=n_fft, hop_length=hop)) + 1e-8
            H, P = _fast_hpss(V, margin=(2.0, 2.0))
            w = (P ** 2) / (H ** 2 + P ** 2 + 1e-12) if spec.get("part", "perc") == "perc" else (H ** 2) / (H ** 2 + P ** 2 + 1e-12)
            audio = apply_stereo_wiener_mask(remaining, w, n_fft=n_fft, hop=hop)
            remaining = remaining - audio
        elif op == "clapsep_query":
            if clapsep_engine is None:
                from clapsep_peel import CLAPSepEngine

                clapsep_engine = CLAPSepEngine()
            peeled = clapsep_engine.separate(
                remaining,
                pos_text=spec.get("pos_text", ""),
                neg_text=spec.get("neg_text", ""),
                hop_sec=float(spec.get("hop_sec", 5.0)),
                tag=slug,
            )
            audio = ensure_stereo(peeled)[:n_samp]
            remaining = remaining - audio
        else:
            raise ValueError(f"Unsupported split-plan op '{op}' on {parent_name}/{slug}")

        prof = profile_stem_acoustics(audio, sr)
        if mode == "auto":
            mode = "mono" if prof["polyphony_est"] <= 1.35 else "poly"
        out.append({"slug": slug, "role": role, "mode": mode, "audio": audio, "profile": prof, "parent": parent_name})

    if clapsep_engine is not None:
        del clapsep_engine
        empty_cache()

    return out


def _measure_overdry_stats(wet_st: np.ndarray, dry_st: np.ndarray, sr: int = SR) -> Tuple[float, float, float]:
    """Measure global RMS loss (dB), fraction of active 0.5s windows losing >8.5 dB, and P90 active drop (dB)."""
    w_m = to_mono(wet_st)
    d_m = to_mono(dry_st)
    n = min(len(w_m), len(d_m))
    w_m, d_m = w_m[:n], d_m[:n]
    global_drop_db = rms_db(w_m) - rms_db(d_m)

    hop = max(1, int(0.5 * sr))
    nf = n // hop
    if nf < 2:
        return global_drop_db, 0.0, max(0.0, global_drop_db)

    w_rms = np.sqrt(np.mean(w_m[: nf * hop].reshape(nf, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    d_rms = np.sqrt(np.mean(d_m[: nf * hop].reshape(nf, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    w_db = 20.0 * np.log10(w_rms)
    d_db = 20.0 * np.log10(d_rms)
    p95 = float(np.percentile(w_db, 95))
    act = w_db > max(-48.0, p95 - 18.0)
    if not np.any(act):
        return global_drop_db, 0.0, max(0.0, global_drop_db)
    drops = w_db[act] - d_db[act]
    collapsed_frac = float(np.mean(drops > 8.5))
    p90_drop = float(np.percentile(drops, 90))
    return round(float(global_drop_db), 2), round(collapsed_frac, 4), round(p90_drop, 2)


def _apply_overdry_section_rescue(
    wet_st: np.ndarray, dry_st: np.ndarray, sr: int = SR, max_drop_db: float = 5.5
) -> Tuple[np.ndarray, float]:
    """
    Smoothly rescue active passages where neural dereverb wiped out sustained/chorused core signal
    (drop > max_drop_db), preserving exact wet == dry + fx_only conservation with zero clicks.
    """
    n_samp = min(len(wet_st), len(dry_st))
    w_m = to_mono(wet_st[:n_samp])
    d_m = to_mono(dry_st[:n_samp])
    hop = max(1, int(0.25 * sr))
    nf = n_samp // hop
    if nf < 2:
        return dry_st[:n_samp].astype(np.float32), 0.0

    w_rms = np.sqrt(np.mean(w_m[: nf * hop].reshape(nf, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    d_rms = np.sqrt(np.mean(d_m[: nf * hop].reshape(nf, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    w_db = 20.0 * np.log10(w_rms)
    d_db = 20.0 * np.log10(d_rms)
    p95 = float(np.percentile(w_db, 95))
    act = w_db > max(-52.0, p95 - 24.0)

    target_ratio = 10.0 ** (-max_drop_db / 20.0)
    alpha_f = np.zeros(nf, dtype=np.float64)
    need = act & ((w_db - d_db) > max_drop_db)
    if np.any(need):
        target_d = w_rms[need] * target_ratio
        alpha_f[need] = np.clip((target_d - d_rms[need]) / (w_rms[need] - d_rms[need] + 1e-9), 0.0, 1.0)
        alpha_f = gaussian_filter1d(alpha_f, sigma=1.5)
        alpha_f = np.clip(alpha_f, 0.0, 1.0)

    rescued_frac = float(np.mean(alpha_f > 0.05))
    if rescued_frac <= 0.0:
        return dry_st[:n_samp].astype(np.float32), 0.0

    # Linearly upsample frame blend envelope to sample rate (click-free)
    f_centers = (np.arange(nf, dtype=np.float64) + 0.5) * hop
    alpha_s = np.interp(np.arange(n_samp, dtype=np.float64), f_centers, alpha_f).astype(np.float32)
    dry_rescued = dry_st[:n_samp] + alpha_s[:, None] * (wet_st[:n_samp] - dry_st[:n_samp])
    return dry_rescued.astype(np.float32), round(rescued_frac, 4)


def _separate_dry_with_active_spans(
    st: np.ndarray,
    sep: Separator,
    tmp_in: Path,
    tmp_dir: Path,
    sr: int = SR,
    gain: float = 1.0,
) -> np.ndarray:
    """Run neural dereverb only on padded (+-2.5s) active spans for sparse stems (0.00 dB loss on active audio)."""
    n = len(st)
    spans = find_active_audio_spans(st, sr=sr, thresh_db=-62.0, pad_s=2.5, merge_gap_s=4.0, min_span_s=4.0, max_active_frac=0.72)

    def _run_slice(seg: np.ndarray, tag: str) -> np.ndarray:
        seg_in = tmp_in.with_name(f"{tmp_in.stem}_{tag}.wav")
        sf.write(str(seg_in), (seg * gain).astype(np.float32), sr, subtype="PCM_16")
        outs = sep.separate(str(seg_in))
        dry_f = None
        for f in outs:
            fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
            low = fp.name.lower()
            if "(dry)" in low or "(no reverb)" in low or "(no echo)" in low:
                dry_f = fp
        if dry_f is None:
            dry_f = Path(outs[0]) if Path(outs[0]).is_absolute() else tmp_dir / outs[0]
        dry_raw, _ = sf.read(str(dry_f), dtype="float32", always_2d=True)
        dry_seg = ensure_stereo(dry_raw[: len(seg)]) / gain
        for f in outs:
            fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
            fp.unlink(missing_ok=True)
        seg_in.unlink(missing_ok=True)
        if len(dry_seg) < len(seg):
            dry_seg = np.pad(dry_seg, ((0, len(seg) - len(dry_seg)), (0, 0)))
        return dry_seg[: len(seg)].astype(np.float32)

    if not spans:
        return _run_slice(st, "full")

    dry_full = np.zeros_like(st, dtype=np.float32)
    fade_n = min(int(round(0.05 * sr)), 2205)
    for si, (s0, s1) in enumerate(spans):
        seg_dry = _run_slice(st[s0:s1], f"sp{si}")
        # Smooth 50ms cosine edges only on interior cuts (which are already >= 2.5s into digital silence)
        if s0 > 0 and len(seg_dry) > 2 * fade_n:
            w_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))).astype(np.float32)[:, None]
            seg_dry[:fade_n] *= w_in
        if s1 < n and len(seg_dry) > 2 * fade_n:
            w_out = (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))).astype(np.float32)[:, None]
            seg_dry[-fade_n:] *= w_out
        dry_full[s0:s1] = seg_dry
    return dry_full


def _run_deecho_mono_pass(
    st: np.ndarray,
    tmp_in: Path,
    tmp_dir: Path,
    sep_mono: Optional[Separator],
    sr: int = SR,
) -> Tuple[np.ndarray, Separator]:
    if sep_mono is None:
        sep_mono = Separator(**get_separator_kwargs(tmp_dir, SEP_MODELS_DIR))
        sep_mono.load_model(model_filename=MODEL_DEECHO_MONO)
    pk = float(np.max(np.abs(st)) + 1e-12)
    gain = 0.89 / pk
    dry_st = _separate_dry_with_active_spans(st, sep_mono, tmp_in, tmp_dir, sr=sr, gain=gain)
    return dry_st[: len(st)].astype(np.float32), sep_mono


def dry_stem_mono_or_stereo(
    wet_st: np.ndarray,
    dry_path: Path,
    fx_path: Path,
    tmp_dir: Path,
    sep_mono: Optional[Separator],
    sep_stereo: Optional[Separator],
    sr: int = SR,
) -> Tuple[np.ndarray, np.ndarray, str, Optional[Separator], Optional[Separator]]:
    """Dry a stem safely using peak-normalized mono VR-Arch OR stereo RoFormer dereverb, with Over-Drying Guard preserving wet = dry + fx."""
    st = ensure_stereo(wet_st)
    mono_flag, _, _ = is_pure_mono(st)
    act_db, _ = active_rms_and_frac(st, sr)
    if act_db < -58.0:
        dry_st = st.copy()
        fx_st = np.zeros_like(st)
        sf.write(str(dry_path), dry_st, sr, subtype="PCM_16")
        return dry_st, fx_st, "skipped_quiet", sep_mono, sep_stereo

    tmp_in = tmp_dir / f"_in_{dry_path.stem}.wav"
    if mono_flag:
        dry_st, sep_mono = _run_deecho_mono_pass(st, tmp_in, tmp_dir, sep_mono, sr)
        method = MODEL_DEECHO_MONO
    else:
        if sep_stereo is None:
            sep_stereo = Separator(**get_separator_kwargs(tmp_dir, SEP_MODELS_DIR))
            sep_stereo.load_model(model_filename=MODEL_DEECHO_STEREO)
        dry_st = _separate_dry_with_active_spans(st, sep_stereo, tmp_in, tmp_dir, sr=sr, gain=1.0)
        method = MODEL_DEECHO_STEREO

        # Over-Drying Guard (general, song-agnostic):
        # Stereo dereverb models frequently mistake wide chorused analog Rhodes/synths/pads
        # for diffuse room reverb and erase 10-50 dB of core musical chords.
        g_drop, c_frac, p90_drop = _measure_overdry_stats(st, dry_st, sr)
        if g_drop > 6.5 or c_frac > 0.22:
            print(
                f"  [OVER-DRY GUARD {dry_path.stem}] stereo dereverb dropped {g_drop:+.1f} dB "
                f"(collapsed={c_frac*100:.0f}%, P90={p90_drop:+.1f} dB) -> trying gentle {MODEL_DEECHO_MONO}",
                flush=True,
            )
            dry_fb, sep_mono = _run_deecho_mono_pass(st, tmp_in, tmp_dir, sep_mono, sr)
            fb_drop, fb_cfrac, fb_p90 = _measure_overdry_stats(st, dry_fb, sr)
            if fb_drop < g_drop - 1.5 or fb_cfrac < c_frac - 0.10:
                dry_st, g_drop, c_frac, p90_drop = dry_fb, fb_drop, fb_cfrac, fb_p90
                method = f"{MODEL_DEECHO_MONO}[overdry_fallback]"
                print(
                    f"  [OVER-DRY GUARD {dry_path.stem}] fallback result: drop={g_drop:+.1f} dB "
                    f"(collapsed={c_frac*100:.0f}%, P90={p90_drop:+.1f} dB)",
                    flush=True,
                )

    # Final section-level Over-Dry Safety Net (protects sustained bridge swells & lush pads on ANY model)
    g_drop_fin, c_frac_fin, p90_drop_fin = _measure_overdry_stats(st, dry_st, sr)
    if g_drop_fin > 8.5 or c_frac_fin > 0.35:
        dry_st = st.copy()
        method = f"{method}+kept_wet_overdry_guard"
        print(
            f"  [OVER-DRY GUARD {dry_path.stem}] stem still over-dried ({g_drop_fin:+.1f} dB, collapsed={c_frac_fin*100:.0f}%) "
            f"-> keeping wet core intact to protect sustained chords/chorus!",
            flush=True,
        )
    elif c_frac_fin > 0.06 or p90_drop_fin > 7.5:
        dry_st, r_frac = _apply_overdry_section_rescue(st, dry_st, sr, max_drop_db=5.5)
        if r_frac > 0.0:
            method = f"{method}+section_rescue({int(r_frac*100)}pct)"
            g2, c2, _ = _measure_overdry_stats(st, dry_st, sr)
            print(
                f"  [OVER-DRY RESCUE {dry_path.stem}] rescued {r_frac*100:.0f}% frames -> "
                f"drop={g2:+.1f} dB (collapsed={c2*100:.0f}%)",
                flush=True,
            )

    tmp_in.unlink(missing_ok=True)
    if len(dry_st) < len(st):
        dry_st = np.pad(dry_st, ((0, len(st) - len(dry_st)), (0, 0)))
    dry_st = dry_st[: len(st)].astype(np.float32)
    fx_st = (st - dry_st).astype(np.float32)  # Exact wet == dry + fx_only conservation!

    sf.write(str(dry_path), dry_st, sr, subtype="PCM_16")
    sf.write(str(fx_path), fx_st, sr, subtype="PCM_16")
    return dry_st, fx_st, method, sep_mono, sep_stereo


def run_stage2_3(
    track_name: str,
    split_plan_path: Optional[Path] = None,
    disable_auto_split: bool = False,
    dry_run_splits: bool = False,
    stage2_cluster_backend: str = "legacy_clap",
) -> Optional[Path]:
    t0 = time.time()
    base = OUTPUT_DIR / track_name
    stems_dir = base / "stems"
    deep_dir = base / "deep_split"
    stage1_rep_path = deep_dir / "stage1_adaptive_report.json"
    if not stage1_rep_path.exists():
        raise FileNotFoundError(f"Stage 1 report missing: {stage1_rep_path}. Run Stage 0 + Stage 1 first.")
    stage1 = json.loads(stage1_rep_path.read_text(encoding="utf-8"))

    orig_path = INPUT_DIR / f"{track_name}.wav"
    orig_mix, sr = sf.read(str(orig_path), dtype="float32", always_2d=True)
    orig_mix = ensure_stereo(orig_mix)
    n_samp = len(orig_mix)
    orig_mono, orig_corr, orig_svm = is_pure_mono(orig_mix)

    split_plan: Dict[str, Any] = {}
    if split_plan_path is not None:
        split_plan = json.loads(Path(split_plan_path).read_text(encoding="utf-8"))
        print(f"=== [STAGE 2+3] Loaded optional Tier-2 split plan: {split_plan_path} ===", flush=True)
    else:
        print(f"=== [STAGE 2+3] Running ZERO-CONFIG Adaptive Harmonic Split & Drying for '{track_name}' ===", flush=True)

    wet_dir = deep_dir / "full_wet_stems"
    dry_dir = deep_dir / "full_dry_stems"
    fx_dir = deep_dir / "full_fx_only_stems"
    tmp_dir = deep_dir / "_tmp_stage3_dry"
    if not dry_run_splits:
        for d in (wet_dir, dry_dir, fx_dir, tmp_dir):
            if d.exists():
                import os, stat

                def _rm_ro(func, path, _exc):
                    try:
                        os.chmod(path, stat.S_IWRITE)
                        func(path)
                    except OSError:
                        pass

                for attempt in range(4):
                    try:
                        shutil.rmtree(d, onerror=_rm_ro)
                        break
                    except OSError:
                        if attempt == 3:
                            for f in d.rglob("*"):
                                if f.is_file():
                                    try:
                                        f.unlink()
                                    except OSError:
                                        pass
                        else:
                            time.sleep(0.5)
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Collect active adaptive drum stems from Stage 1
    # ------------------------------------------------------------------
    drums_dir = deep_dir / "drums_adaptive"
    active_buckets = list(stage1.get("drums_adaptive", {}).get("active_buckets", []))
    if not active_buckets:
        active_buckets = [b for b in CANONICAL_DRUM_ORDER if (drums_dir / f"{b}.wav").exists()]

    ordered_drums = [b for b in CANONICAL_DRUM_ORDER if b in active_buckets and (drums_dir / f"{b}.wav").exists()]
    # Prune dead/bleed drum buckets (including silent ride/crash or < -36 dB residual)
    filtered_drums = []
    for b in ordered_drums:
        arr, _ = sf.read(str(drums_dir / f"{b}.wav"), dtype="float32", always_2d=True)
        act_db, frac = active_rms_and_frac(arr, sr)
        if b == "residual" and (act_db < -36.0 or frac < 0.02):
            continue
        if act_db < -50.0 or frac < 0.005:
            print(f"  [drum/{b}] PRUNED (silent/bleed: active={act_db} dB, frac={frac})", flush=True)
            continue
        filtered_drums.append((b, ensure_stereo(arr)[:n_samp]))

    # Deep-split drum purifier: rescue misrouted tonal toms/congas/bongos out of snare -> toms!
    if not disable_auto_split:
        filtered_drums = purify_drum_buckets_zero_config(filtered_drums, sr)

    # ------------------------------------------------------------------
    # 2. Discover / split harmonic stems (Zero-Config Auto OR Tier-2 Plan)
    # ------------------------------------------------------------------
    harmonic_items: List[Dict[str, Any]] = []

    # Bass (always kept intact if active)
    bass_path = stems_dir / "bass.wav"
    if bass_path.exists():
        bass_st = ensure_stereo(sf.read(str(bass_path), dtype="float32", always_2d=True)[0])[:n_samp]
        b_prof = profile_stem_acoustics(bass_st, sr)
        if b_prof["active_rms_db"] >= -52.0 and b_prof["active_frac"] >= 0.01:
            harmonic_items.append({
                "slug": "bass",
                "role": "Electric / Synth Bass",
                "mode": "mono",
                "audio": bass_st,
                "profile": b_prof,
                "parent": "bass",
                "dry_needed": False,
            })

    # Guitar
    gtr_path = stems_dir / "guitar.wav"
    if gtr_path.exists():
        gtr_st = ensure_stereo(sf.read(str(gtr_path), dtype="float32", always_2d=True)[0])[:n_samp]
        if "guitar" in split_plan:
            g_list = apply_declarative_split_plan("guitar", gtr_st, split_plan["guitar"], sr)
        else:
            gp = profile_stem_acoustics(gtr_st, sr)
            if gp["active_rms_db"] < -52.0 or gp["active_frac"] < 0.01:
                print(f"  [guitar] PRUNED (silent/bleed: active={gp['active_rms_db']} dB, frac={gp['active_frac']})", flush=True)
                g_list = []
            else:
                is_cr = gp["centroid_hz"] > 1350.0 and gp["flatness"] > 0.012
                g_list = [{
                    "slug": "guitar_electric_crunch" if is_cr else "guitar_clean_electric",
                    "role": "Electric / Crunch Guitar" if is_cr else "Clean Electric / Acoustic Guitar",
                    "mode": "mono" if gp["polyphony_est"] <= 1.35 else "poly",
                    "audio": gtr_st,
                    "profile": gp,
                    "parent": "guitar",
                    "split_method": "intact",
                }]
        for item in g_list:
            item["dry_needed"] = True
            harmonic_items.append(item)

    # Piano / Keys
    pno_path = stems_dir / "piano.wav"
    if pno_path.exists():
        pno_st = ensure_stereo(sf.read(str(pno_path), dtype="float32", always_2d=True)[0])[:n_samp]
        if "piano" in split_plan:
            p_list = apply_declarative_split_plan("piano", pno_st, split_plan["piano"], sr)
        else:
            pp = profile_stem_acoustics(pno_st, sr)
            if pp["active_rms_db"] < -52.0 or pp["active_frac"] < 0.01:
                print(f"  [piano] PRUNED (silent/bleed: active={pp['active_rms_db']} dB, frac={pp['active_frac']})", flush=True)
                p_list = []
            else:
                is_rh = pp["centroid_hz"] < 850.0 and pp["hi_pct"] < 0.08
                p_list = [{
                    "slug": "piano_rhodes_ep" if is_rh else "piano_acoustic_keys",
                    "role": "Warm Rhodes / Electric Piano Keys" if is_rh else "Acoustic Piano / Keys",
                    "mode": "poly",
                    "audio": pno_st,
                    "profile": pp,
                    "parent": "piano",
                    "split_method": "intact",
                }]
        for item in p_list:
            item["dry_needed"] = True
            harmonic_items.append(item)

    # Other (synths, leads, bells, mallets, brass, pads — fed intact to arbitrary-N neural peeler!)
    oth_path = stems_dir / "other.wav"
    if oth_path.exists():
        oth_st = ensure_stereo(sf.read(str(oth_path), dtype="float32", always_2d=True)[0])[:n_samp]
        if "other" in split_plan:
            o_list = apply_declarative_split_plan("other", oth_st, split_plan["other"], sr)
        else:
            op = profile_stem_acoustics(oth_st, sr)
            if op["active_rms_db"] < -52.0 or op["active_frac"] < 0.01:
                print(f"  [other] PRUNED (silent/bleed: active={op['active_rms_db']} dB, frac={op['active_frac']})", flush=True)
                o_list = []
            else:
                o_slug, o_role, o_mode = classify_other_substem(op, hint="")
                o_list = [{
                    "slug": o_slug,
                    "role": o_role,
                    "mode": o_mode,
                    "audio": oth_st,
                    "profile": op,
                    "parent": "other",
                    "split_method": "intact",
                }]
        for item in o_list:
            item["dry_needed"] = True
            harmonic_items.append(item)

    # ------------------------------------------------------------------
    # 3. Collect Stage 1 Vocals (Lead intact + Backing Harmonies eligible for role sub-splitting!)
    # ------------------------------------------------------------------
    vox_dir = deep_dir / "vocals_split"
    lead_vocal_items: List[Dict[str, Any]] = []
    backing_vocal_seeds: List[Dict[str, Any]] = []
    for vtag, vrole, vmode in [
        ("lead_vocal", "Lead Vocal (Audio Stem + Monophonic Melody Guide)", "mono"),
        ("backing_harmonies", "Backing Harmonies / Choir (Audio Stem + Poly Guide)", "poly"),
    ]:
        vp = vox_dir / f"{vtag}.wav"
        if not vp.exists():
            continue
        va = ensure_stereo(sf.read(str(vp), dtype="float32", always_2d=True)[0])[:n_samp]
        v_prof = profile_stem_acoustics(va, sr)
        if v_prof["active_rms_db"] < -50.0 or v_prof["active_frac"] < 0.008:
            print(f"  [vocal/{vtag}] PRUNED (silent/bleed: active={v_prof['active_rms_db']} dB)", flush=True)
            continue
        rec_v = {
            "slug": vtag,
            "role": vrole,
            "mode": vmode,
            "audio": va,
            "dry_existing": vox_dir / f"{vtag}_dry.wav",
            "fx_existing": vox_dir / f"{vtag}_fx_only.wav",
            "profile": v_prof,
            "parent": "vocals_lead" if vtag == "lead_vocal" else "vocals_backing",
            "split_method": "intact",
        }
        if vtag == "lead_vocal":
            lead_vocal_items.append(rec_v)
        else:
            backing_vocal_seeds.append(rec_v)

    # Snapshot Stage-2 pre-peel parent tensors for exact float64 Stage-2 split-residual verification ([M-S5-N2])
    pre_peel_parents = [
        {"parent": str(it.get("parent", "")), "audio": np.asarray(it["audio"][:n_samp], dtype=np.float64).copy()}
        for it in (harmonic_items + backing_vocal_seeds)
    ]

    # Closed-Loop Universal Arbitrary-N Multi-Instrument & Backing-Vocal Role Peeling + Fail-Closed Dual-Axis Purity Gate
    # Note: `lead_vocal` stays 100% intact; `backing_harmonies` (`parent="vocals_backing"`) shares the same
    # Music-CLAP + torchfcpe session to separate distinct backing vocal roles (chops vs ad-lib vs choir swells)!
    combined_peel_leaves, purity_audit = audit_and_refine_instrument_purity(
        harmonic_items + backing_vocal_seeds,
        stage1,
        sr=sr,
        max_depth=7,
        max_per_parent=24,
        allow_refine=(not disable_auto_split) and (not bool(split_plan)),
        cluster_backend=stage2_cluster_backend,
    )
    stage2_split_residuals = compute_stage2_split_residuals(pre_peel_parents, combined_peel_leaves)
    del pre_peel_parents
    harmonic_items = [it for it in combined_peel_leaves if str(it.get("parent", "")) != "vocals_backing"]
    backing_vocal_leaves = [it for it in combined_peel_leaves if str(it.get("parent", "")) == "vocals_backing"]
    # If backing_harmonies was split into 2+ role stems, clear `dry_existing` so Stage 3 dries each role stem cleanly!
    backing_was_split = (len(backing_vocal_leaves) != 1) or (backing_vocal_leaves[0].get("split_method", "intact") != "intact")
    for bv in backing_vocal_leaves:
        if backing_was_split:
            bv["dry_existing"] = None
            bv["fx_existing"] = None
        else:
            bv["slug"] = "backing_harmonies"
            bv["dry_existing"] = vox_dir / "backing_harmonies_dry.wav"
            bv["fx_existing"] = vox_dir / "backing_harmonies_fx_only.wav"
        bv["parent"] = "vocals"
    vocal_items: List[Dict[str, Any]] = lead_vocal_items + backing_vocal_leaves

    if dry_run_splits:
        print(
            f"\n=== [DRY-RUN SPLITS '{track_name}'] Harmonic={len(harmonic_items)} | "
            f"Vocals={len(vocal_items)} (Backing={len(backing_vocal_leaves)}) | "
            f"Purity={'PASS' if purity_audit['overall_purity_passed'] else 'FAIL'} | "
            f"Refinements={purity_audit['refinement_splits_applied']} | elapsed={time.time()-t0:.1f}s ===",
            flush=True,
        )
        return None
    (deep_dir / "instrument_purity_audit.json").write_text(json.dumps(purity_audit, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. Stage 3: Dry required stems & assemble numbered canonical folders
    # ------------------------------------------------------------------
    print(f"\n=== [STAGE 3] Drying wet stems & assembling canonical stem folders ===", flush=True)
    empty_cache()
    sep_mono: Optional[Separator] = None
    sep_stereo: Optional[Separator] = None
    stem_records: List[Dict[str, Any]] = []
    wet_sum = np.zeros((n_samp, 2), dtype=np.float64)
    dry_sum = np.zeros((n_samp, 2), dtype=np.float64)
    idx_num = 1

    # 4a. Drums
    for piece, wet_st in filtered_drums:
        cname = f"{idx_num:02d}_{piece}"
        idx_num += 1
        w_out = wet_dir / f"{cname}.wav"
        d_out = dry_dir / f"{cname}.wav"
        f_out = fx_dir / f"{cname}_fx_only.wav"
        sf.write(str(w_out), wet_st, sr, subtype="PCM_16")
        if piece in DRY_SKIP_DRUMS:
            dry_st = wet_st
            sf.write(str(d_out), dry_st, sr, subtype="PCM_16")
            dry_method = "kept_dry_transient"
            has_fx_file = False
        else:
            dry_st, fx_st, dry_method, sep_mono, sep_stereo = dry_stem_mono_or_stereo(
                wet_st, d_out, f_out, tmp_dir, sep_mono, sep_stereo, sr
            )
            has_fx_file = f_out.exists()
        wet_sum += wet_st[:n_samp]
        dry_sum += dry_st[:n_samp]
        prof = profile_stem_acoustics(wet_st, sr)
        print(f"  [{cname:28s}] drum/{piece:8s} | act={prof['active_rms_db']:+6.1f} dB | dry={dry_method}", flush=True)
        stem_records.append({
            "cname": cname,
            "category": "drum",
            "drum_piece": piece,
            "slug": piece,
            "role": f"Drum Piece ({piece})",
            "mode": "drum",
            "parent": "drums",
            "wet_file": f"{cname}.wav",
            "dry_file": f"{cname}.wav",
            "fx_only_file": f"{cname}_fx_only.wav" if has_fx_file else None,
            "dry_method": dry_method,
            "profile": prof,
        })

    # 4b. Harmonic stems (Bass, Guitars, Piano, Other)
    seen_slugs: Dict[str, int] = {}
    for item in harmonic_items:
        base_slug = item["slug"]
        seen_slugs[base_slug] = seen_slugs.get(base_slug, 0) + 1
        slug = base_slug if seen_slugs[base_slug] == 1 else f"{base_slug}_{seen_slugs[base_slug]}"
        cname = f"{idx_num:02d}_{slug}"
        idx_num += 1
        wet_st = item["audio"][:n_samp]
        w_out = wet_dir / f"{cname}.wav"
        d_out = dry_dir / f"{cname}.wav"
        f_out = fx_dir / f"{cname}_fx_only.wav"
        sf.write(str(w_out), wet_st, sr, subtype="PCM_16")
        if not item.get("dry_needed", True):
            dry_st = wet_st
            sf.write(str(d_out), dry_st, sr, subtype="PCM_16")
            dry_method = "kept_dry_bass"
            has_fx_file = False
        else:
            dry_st, fx_st, dry_method, sep_mono, sep_stereo = dry_stem_mono_or_stereo(
                wet_st, d_out, f_out, tmp_dir, sep_mono, sep_stereo, sr
            )
            has_fx_file = f_out.exists()
        wet_sum += wet_st[:n_samp]
        dry_sum += dry_st[:n_samp]
        print(
            f"  [{cname:28s}] {item['parent']:7s} | act={item['profile']['active_rms_db']:+6.1f} dB | "
            f"mode={item['mode']:4s} | dry={dry_method}",
            flush=True,
        )
        stem_records.append({
            "cname": cname,
            "category": "audio_fx" if item["mode"] == "audio" else "melodic",
            "slug": slug,
            "role": item["role"],
            "mode": item["mode"],
            "parent": item["parent"],
            "wet_file": f"{cname}.wav",
            "dry_file": f"{cname}.wav",
            "fx_only_file": f"{cname}_fx_only.wav" if has_fx_file else None,
            "dry_method": dry_method,
            "profile": item["profile"],
        })

    # 4c. Vocals (reuse Stage 1 dry/fx_only if intact, or dry each sub-split backing vocal role cleanly!)
    seen_vox_slugs: Dict[str, int] = {}
    for item in vocal_items:
        base_vslug = item["slug"]
        seen_vox_slugs[base_vslug] = seen_vox_slugs.get(base_vslug, 0) + 1
        vslug = base_vslug if seen_vox_slugs[base_vslug] == 1 else f"{base_vslug}_{seen_vox_slugs[base_vslug]}"
        cname = f"{idx_num:02d}_{vslug}"
        idx_num += 1
        wet_st = item["audio"][:n_samp]
        w_out = wet_dir / f"{cname}.wav"
        d_out = dry_dir / f"{cname}.wav"
        f_out = fx_dir / f"{cname}_fx_only.wav"
        sf.write(str(w_out), wet_st, sr, subtype="PCM_16")
        dry_ex = item.get("dry_existing")
        if dry_ex is not None and Path(dry_ex).exists():
            dry_st = ensure_stereo(sf.read(str(dry_ex), dtype="float32", always_2d=True)[0])[:n_samp]
            if len(dry_st) < n_samp:
                dry_st = np.pad(dry_st, ((0, n_samp - len(dry_st)), (0, 0)))
            fx_st = (wet_st - dry_st).astype(np.float32)
            sf.write(str(d_out), dry_st, sr, subtype="PCM_16")
            sf.write(str(f_out), fx_st, sr, subtype="PCM_16")
            dry_method = "reused_stage1_vocal_dry"
            has_fx_file = True
        else:
            dry_st, fx_st, dry_method, sep_mono, sep_stereo = dry_stem_mono_or_stereo(
                wet_st, d_out, f_out, tmp_dir, sep_mono, sep_stereo, sr
            )
            has_fx_file = f_out.exists()
        wet_sum += wet_st[:n_samp]
        dry_sum += dry_st[:n_samp]
        print(
            f"  [{cname:28s}] vocal   | act={item['profile']['active_rms_db']:+6.1f} dB | "
            f"mode={item['mode']:4s} | dry={dry_method}",
            flush=True,
        )
        stem_records.append({
            "cname": cname,
            "category": "vocal",
            "slug": vslug,
            "role": item["role"],
            "mode": item["mode"],
            "parent": "vocals",
            "wet_file": f"{cname}.wav",
            "dry_file": f"{cname}.wav",
            "fx_only_file": f"{cname}_fx_only.wav" if has_fx_file else None,
            "dry_method": dry_method,
            "profile": item["profile"],
        })

    if sep_mono is not None:
        del sep_mono
    if sep_stereo is not None:
        del sep_stereo
    empty_cache()
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 5. Conservation mixes & manifest
    # ------------------------------------------------------------------
    n_stems = len(stem_records)
    wet_mix_name = f"full_wet_mix_{n_stems}stems.wav"
    dry_mix_name = f"full_dry_mix_{n_stems}stems.wav"
    sf.write(str(deep_dir / wet_mix_name), np.clip(wet_sum, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(deep_dir / dry_mix_name), np.clip(dry_sum, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
    cons_snr = snr_db(orig_mix, wet_sum)

    # Also compute conservation including drum residual if residual was excluded
    res_path = drums_dir / "drums_residual.wav"
    if res_path.exists() and not any(r.get("drum_piece") == "residual" for r in stem_records):
        res_st = ensure_stereo(sf.read(str(res_path), dtype="float32", always_2d=True)[0])[:n_samp]
        cons_with_res = snr_db(orig_mix, wet_sum + res_st)
    else:
        cons_with_res = cons_snr

    manifest = {
        "track_name": track_name,
        "sample_rate": sr,
        "duration_s": round(n_samp / sr, 2),
        "original_mix_pure_mono": orig_mono,
        "original_mix_lr_corr": orig_corr,
        "original_mix_side_vs_mid_db": orig_svm,
        "split_mode": "tier2_declarative" if split_plan else ("no_subsplit" if disable_auto_split else "zero_config_auto"),
        "stage2_cluster_backend": str(stage2_cluster_backend),
        "n_stems": n_stems,
        "wet_mix_file": wet_mix_name,
        "dry_mix_file": dry_mix_name,
        "conservation_snr_db": cons_snr,
        "conservation_snr_with_drums_residual_db": cons_with_res,
        "stage2_max_abs_split_residual": stage2_split_residuals["stage2_max_abs_split_residual"],
        "stage2_split_residual_pass_1e6": stage2_split_residuals["stage2_split_residual_pass_1e6"],
        "stage2_split_residuals": stage2_split_residuals,
        "instrument_purity_audit": purity_audit,
        "stems": stem_records,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json = deep_dir / "stage2_3_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n=== STAGE 2+3 COMPLETE: {n_stems} active stems | Conservation SNR = {cons_snr:.2f} dB "
        f"(with drum residual: {cons_with_res:.2f} dB) | {manifest['elapsed_s']}s -> {out_json} ===",
        flush=True,
    )
    return out_json


def compute_stage2_split_residuals(
    parent_items: List[Dict[str, Any]],
    leaf_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute exact float64 Stage-2 parent-vs-sum(leaves) algebraic conservation residual ([M-S5-N2]).

    Logged separately in `stage2_3_manifest.json` from end-to-end Stage 1+2+3 `conservation_snr_db`
    so Stage-2 masking/peeling exactness (`stage2_max_abs_split_residual <= 1e-6`) is independently
    verifiable per parent stem without being conflated with Stage-1 BS-RoFormer or Stage-3 drying!
    """
    parent_by_key: Dict[str, np.ndarray] = {}
    for it in parent_items:
        pk = str(it.get("parent", "") or "unknown")
        arr = np.asarray(it["audio"], dtype=np.float64)
        if arr.ndim == 1:
            arr = np.column_stack([arr, arr])
        if pk not in parent_by_key:
            parent_by_key[pk] = arr.copy()
        else:
            n_min = min(len(parent_by_key[pk]), len(arr))
            parent_by_key[pk] = parent_by_key[pk][:n_min] + arr[:n_min]

    leaf_by_key: Dict[str, List[np.ndarray]] = {}
    for it in leaf_items:
        pk = str(it.get("parent", "") or "unknown")
        arr = np.asarray(it["audio"], dtype=np.float64)
        if arr.ndim == 1:
            arr = np.column_stack([arr, arr])
        leaf_by_key.setdefault(pk, []).append(arr)

    per_parent: Dict[str, Dict[str, Any]] = {}
    max_abs_all = 0.0
    worst_parent = ""
    for pk in sorted(parent_by_key.keys()):
        p_arr = parent_by_key[pk]
        leaves = leaf_by_key.get(pk, [])
        if not leaves:
            continue
        n_min = min([len(p_arr)] + [len(x) for x in leaves])
        leaf_sum = np.zeros((n_min, p_arr.shape[1]), dtype=np.float64)
        for x in leaves:
            leaf_sum += x[:n_min, : p_arr.shape[1]]
        diff = p_arr[:n_min] - leaf_sum
        max_abs = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
        n_el = max(1, int(diff.size))
        rms_diff = float(np.sqrt(float(np.sum(diff * diff)) / float(n_el) + 1e-30))
        rms_ref = float(np.sqrt(float(np.sum(p_arr[:n_min] * p_arr[:n_min])) / float(n_el) + 1e-30))
        rms_res_db = float(20.0 * np.log10((rms_diff + 1e-18) / (rms_ref + 1e-18)))
        per_parent[pk] = {
            "n_leaves": int(len(leaves)),
            "n_samples": int(n_min),
            "max_abs_diff": max_abs,
            "rms_residual_db": round(rms_res_db, 3),
            "pass_1e6": bool(max_abs <= 1e-6),
        }
        if max_abs >= max_abs_all:
            max_abs_all = max_abs
            worst_parent = pk

    return {
        "per_parent": per_parent,
        "stage2_max_abs_split_residual": float(max_abs_all),
        "stage2_worst_parent": worst_parent,
        "stage2_split_residual_pass_1e6": bool(max_abs_all <= 1e-6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Zero-Config Stage 2 & 3 Harmonic Split + Drying.")
    ap.add_argument("track_name", help="Track slug under output/<track_name>/ (matching input/<track_name>.wav)")
    ap.add_argument("--split-plan", type=Path, default=None, help="Optional Tier-2 declarative JSON split plan")
    ap.add_argument("--no-auto-split", action="store_true", help="Keep 6-stem harmonic tracks unsplit (only prune dead stems)")
    ap.add_argument("--dry-run-splits", action="store_true", help="Run Stage 2 dynamic splitting + purity gate only (no Stage 3 drying/disk writes)")
    ap.add_argument(
        "--stage2-cluster-backend",
        choices=["legacy_clap", "r71_h1_v8", "r71_h1_v8_6b"],
        default="legacy_clap",
        help="Stage-2 clustering backend: legacy_clap (Music-CLAP/CLAPSep), frozen r71_h1_v8, or Stage 6B clean r71_h1_v8_6b",
    )
    args = ap.parse_args()
    run_stage2_3(
        args.track_name,
        split_plan_path=args.split_plan,
        disable_auto_split=args.no_auto_split,
        dry_run_splits=args.dry_run_splits,
        stage2_cluster_backend=args.stage2_cluster_backend,
    )


if __name__ == "__main__":
    main()
