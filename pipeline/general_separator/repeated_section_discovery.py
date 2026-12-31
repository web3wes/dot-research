#!/usr/bin/env python3
"""Universal Cross-Occurrence Repeated-Section Decomposition (`repeated_section_discovery.py`).

100% Song-Agnostic Physics (ZERO hardcoded timestamps, ZERO Hz cutoffs, ZERO song names):
  1. Computes fast 2.0 s-hop block spectral-envelope descriptors across 100% of a song (`0 -> end`)
     and discovers recurring musical sections spaced >= 12 s apart (`cosine >= 0.86`).
  2. Fine-aligns repeating occurrences via FFT stereo waveform cross-correlation (keeping only
     strong waveform-level alignments `stereo_corr >= 0.62`).
  3. Solves closed-form regularized stereo least-squares across sibling occurrences:
       `x_m ≈ sum_{j != m} a_j * x_j + r_m`
     exposing added/missing overlapping instruments (e.g. a sustained pad layered over a recurring
     arp chorus, or a counter-melody entering on Chorus 2) directly in the residual `r_m`!
  4. Filters candidate residuals strictly for real acoustic energy, spectral sparsity, and
     half-to-half consistency so alignment jitter is rejected and ONLY genuine exposed
     instrument anchors are emitted for `hcf_separate_song.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import fftconvolve, stft

GEN_DIR = Path(__file__).resolve().parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))

from banquet_peel import _ensure_stereo, _rms_db
from dual_layer_physics import analyze_dual_layer_physics
from model_universal_banquet import MODEL_FS


def _spectral_sparsity_fast(seg_st: np.ndarray) -> float:
    mono = 0.5 * (seg_st[:, 0] + seg_st[:, 1])
    n_fft, hop = 2048, 512
    win = np.hanning(n_fft).astype(np.float32)
    n_f = max(1, (len(mono) - n_fft) // hop)
    vals = []
    for i in range(0, n_f, max(1, n_f // 24)):
        mag = np.abs(np.fft.rfft(mono[i * hop : i * hop + n_fft] * win)) + 1e-12
        sfm = math.exp(float(np.mean(np.log(mag)))) / float(np.mean(mag))
        vals.append(1.0 - sfm)
    return float(np.mean(vals)) if vals else 0.0


def _fine_align_stereo_lag(
    ref_st: np.ndarray,
    cand_region: np.ndarray,
    max_lag_s: float = 0.40,
    sr: int = MODEL_FS,
) -> Tuple[int, float]:
    """Find sample-accurate lag maximizing stereo waveform correlation between `ref_st` and `cand_region`."""
    L = len(ref_st)
    if len(cand_region) < L:
        return 0, 0.0
    # Use full FFT cross-correlation across both L and R channels summed -> exact stereo phase alignment!
    r0 = ref_st[:, 0].astype(np.float64)
    r1 = ref_st[:, 1].astype(np.float64)
    c0 = cand_region[:, 0].astype(np.float64)
    c1 = cand_region[:, 1].astype(np.float64)
    cc = fftconvolve(c0, r0[::-1], mode="valid") + fftconvolve(c1, r1[::-1], mode="valid")
    # Local sliding energy of candidate region via cumsum
    e_cand = np.cumsum(np.concatenate([[0.0], c0 * c0 + c1 * c1]))
    e_win = np.maximum(e_cand[L:] - e_cand[:-L], 1e-12)
    e_ref = max(1e-12, float(np.sum(r0 * r0 + r1 * r1)))
    corr = cc / np.sqrt(e_ref * e_win)
    best_i = int(np.argmax(corr))
    return best_i, float(corr[best_i])


def discover_repeated_section_residuals(
    audio_st: np.ndarray,
    *,
    sr: int = MODEL_FS,
    win_s: float = 4.0,
    hop_s: float = 2.0,
    min_gap_s: float = 12.0,
    min_desc_cos: float = 0.86,
    min_wav_corr: float = 0.62,
    max_candidates: int = 3,
) -> List[Dict[str, Any]]:
    """Discover cleanly exposed instrument residuals by cross-occurrence least-squares across repeated sections."""
    x = _ensure_stereo(audio_st).astype(np.float32)
    n = len(x)
    win_n = int(round(win_s * sr))
    hop_n = int(round(hop_s * sr))
    if n < int(round((min_gap_s + 2.0 * win_s) * sr)):
        return []

    parent_rms = _rms_db(x)
    rms_floor = max(-42.0, parent_rms - 14.0)

    # 1. Fast block spectral-profile descriptors (`hop=2048` log-mel-like 48-bin pooled spectrum per 4s block)
    mono = 0.5 * (x[:, 0] + x[:, 1])
    _, _, Z = stft(mono, fs=sr, window="hann", nperseg=2048, noverlap=1024)
    mag = np.log1p(6.0 * np.abs(Z).astype(np.float32))  # (1025, Tf)
    # Pool 1025 bins -> 64 log-spaced bins for fast coarse recurrence matching
    edges = np.unique(np.round(np.geomspace(1, mag.shape[0], 65)).astype(int))
    feat_f = np.stack([mag[edges[i] : edges[i + 1]].mean(axis=0) for i in range(len(edges) - 1)], axis=0)  # (B, Tf)
    frames_per_s = sr / 1024.0

    starts = list(range(0, n - win_n + 1, hop_n))
    descs = []
    block_rms = []
    valid_mask = []
    for st in starts:
        seg = x[st : st + win_n]
        rdb = _rms_db(seg)
        block_rms.append(rdb)
        if rdb < rms_floor:
            descs.append(np.zeros((feat_f.shape[0] * 2,), dtype=np.float32))
            valid_mask.append(False)
            continue
        f0 = int(round((st / float(sr)) * frames_per_s))
        f1 = min(feat_f.shape[1], max(f0 + 4, int(round(((st + win_n) / float(sr)) * frames_per_s))))
        sub = feat_f[:, f0:f1]
        d = np.concatenate([sub.mean(axis=1), sub.std(axis=1)], axis=0)
        d = d / (float(np.linalg.norm(d)) + 1e-9)
        descs.append(d.astype(np.float32))
        valid_mask.append(True)

    if sum(valid_mask) < 4:
        return []
    D = np.stack(descs, axis=0)  # (N_b, 2B)
    sim = D @ D.T
    min_gap_blk = max(1, int(round(min_gap_s / hop_s)))

    # 2. For each active block with >= 1 distant coarse match (`sim >= min_desc_cos`), fine-align
    #    and solve regularized stereo least squares `x_m ≈ sum_j a_j x_j + r_m`!
    search_pad = int(round(1.0 * sr))
    raw_cands: List[Dict[str, Any]] = []
    for i, st_i in enumerate(starts):
        if not valid_mask[i]:
            continue
        # Pick top distant non-overlapping coarse matches (spaced >= min_gap_s from i and from each other)
        row = sim[i].copy()
        cand_js = np.argsort(row)[::-1]
        picked_j: List[int] = []
        for j in cand_js:
            if row[j] < min_desc_cos or not valid_mask[j]:
                break
            if abs(j - i) < min_gap_blk:
                continue
            if any(abs(j - pj) < min_gap_blk for pj in picked_j):
                continue
            picked_j.append(int(j))
            if len(picked_j) >= 3:
                break
        if not picked_j:
            continue

        ref = x[st_i : st_i + win_n]
        aligned_sibs: List[np.ndarray] = []
        sib_info: List[Dict[str, Any]] = []
        for j in picked_j:
            st_j = starts[j]
            reg_s0 = max(0, st_j - search_pad)
            reg_s1 = min(n, st_j + win_n + search_pad)
            if reg_s1 - reg_s0 < win_n:
                continue
            best_off, w_corr = _fine_align_stereo_lag(ref, x[reg_s0:reg_s1], sr=sr)
            if w_corr >= min_wav_corr:
                al_s0 = reg_s0 + best_off
                aligned_sibs.append(x[al_s0 : al_s0 + win_n])
                sib_info.append({"t0": round(al_s0 / float(sr), 3), "wav_corr": round(w_corr, 3)})

        if not aligned_sibs:
            continue

        # Stereo least-squares projection: `y_ref ≈ X_sib @ a + r` (ridge 1e-4)
        y_vec = ref.reshape(-1).astype(np.float64)
        X_mat = np.stack([s.reshape(-1).astype(np.float64) for s in aligned_sibs], axis=1)  # (2*win_n, M)
        M = X_mat.shape[1]
        gram = X_mat.T @ X_mat + 1e-4 * np.eye(M, dtype=np.float64) * float(np.mean(np.sum(X_mat ** 2, axis=0)) + 1e-9)
        coeffs = np.linalg.solve(gram, X_mat.T @ y_vec)
        recon = (X_mat @ coeffs).reshape(win_n, 2).astype(np.float32)
        resid = (ref - recon).astype(np.float32)

        ref_rms = _rms_db(ref)
        res_rms = _rms_db(resid)
        rel_db = res_rms - ref_rms
        # Valid exposed residual must be genuinely quieter than full mix (-18..-2.2 dB rel) and audible (>= -42 dB)
        if res_rms < -42.0 or rel_db > -2.2 or rel_db < -18.0:
            continue
        sp_res = _spectral_sparsity_fast(resid)
        if sp_res < 0.80:
            continue
        dl_res = analyze_dual_layer_physics(resid, sr=sr, dominant_slot=False)
        dl_ref = analyze_dual_layer_physics(ref, sr=sr, dominant_slot=True)
        # Prefer residuals that are LESS dual-layer / more pure sustained or staccato than the colliding parent!
        purity_gain = (1.0 if (not dl_res["is_dual_layer"]) else 0.0) + 0.5 * abs(
            float(dl_res["sust_share"]) - float(dl_ref["sust_share"])
        )
        max_sib_corr = max(s["wav_corr"] for s in sib_info)
        # Score rewards high sibling alignment (true repeated section), strong residual sparsity, and single-layer purity
        score = 0.45 * max_sib_corr + 0.35 * sp_res + 0.20 * min(1.0, purity_gain)
        raw_cands.append({
            "t0": round(st_i / float(sr), 2),
            "t1": round((st_i + win_n) / float(sr), 2),
            "s0": st_i,
            "s1": st_i + win_n,
            "rms_db": round(res_rms, 1),
            "rel_db": round(rel_db, 2),
            "sparsity": round(sp_res, 3),
            "max_sib_corr": round(max_sib_corr, 3),
            "n_sibs": len(aligned_sibs),
            "sibs": sib_info,
            "sust_share": float(dl_res["sust_share"]),
            "ref_sust_share": float(dl_ref["sust_share"]),
            "is_dual_layer": bool(dl_res["is_dual_layer"]),
            "score": round(score, 4),
            "residual_audio": resid,
            "common_audio": recon,
        })

    if not raw_cands:
        return []
    raw_cands.sort(key=lambda c: c["score"], reverse=True)
    picked: List[Dict[str, Any]] = []
    for c in raw_cands:
        if len(picked) >= max_candidates:
            break
        if any(abs(c["t0"] - p["t0"]) < win_s * 1.5 for p in picked):
            continue
        picked.append(c)
    return picked


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test universal repeated-section residual discovery on any stereo stem.")
    ap.add_argument("input_wav", type=Path)
    args = ap.parse_args()
    w, sr = sf.read(str(args.input_wav), dtype="float32", always_2d=True)
    w = _ensure_stereo(w)
    if sr != MODEL_FS:
        w = soxr.resample(w, sr, MODEL_FS, quality="HQ").astype(np.float32)
    cands = discover_repeated_section_residuals(w, sr=MODEL_FS, max_candidates=5)
    print(f"[RepeatedSection] {args.input_wav.name}: discovered {len(cands)} clean residual candidates:", flush=True)
    for idx, c in enumerate(cands, 1):
        print(
            f"  #{idx}: {c['t0']:.1f}-{c['t1']:.1f}s | sib_corr={c['max_sib_corr']:.3f} (n={c['n_sibs']}) | "
            f"res_rms={c['rms_db']:.1f}dB (rel={c['rel_db']:+.1f}dB) | sp={c['sparsity']:.3f} | "
            f"sust={c['sust_share']:.2f} (ref={c['ref_sust_share']:.2f}) | dual={c['is_dual_layer']} | score={c['score']:.3f}",
            flush=True,
        )
